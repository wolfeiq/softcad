"""Controlled verdicts verify propagation, not physical accuracy.

The real shipped-budget numerical regression remains separately in test_api.py.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api.app import app
from softcad.materials.model import preset
from softcad.sim import AppliedLoad, FixedSupport, Selector
from softcad.sim.animate import Animation, FrameSolve, dynamic, ramp
from softcad.sim.compare import AnimatedComparison
from softcad.sim.tetmesh import TetMesh


def _mesh():
    return TetMesh(
        vertices=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
        tets=np.array([[0, 1, 2, 3]]), youngs_modulus=np.array([69000.]),
        density=np.array([1000.]), poisson_ratio=np.array([0.45]),
    )


def _bcs():
    return [FixedSupport(Selector("all", {})), AppliedLoad(Selector("all", {}), force=(1, 0, 0))]


def _animation(verdicts=(True, True, True)):
    mesh = _mesh()
    frames = [mesh.vertices.copy() + index * 0.01 for index in range(3)]
    return Animation(
        mesh=mesh, faces=np.array([[0, 1, 2]]), frames=frames,
        displacement=[np.linalg.norm(frame - mesh.vertices, axis=1) for frame in frames],
        mode="ramp", peak_displacement=0.04, labels=["0% load", "50% load", "100% load"],
        display_vertices=mesh.vertices,
        frame_solves=None if verdicts is None else [FrameSolve(verdict, 25, 25) for verdict in verdicts],
    )


def _comparison(verdicts=(True, True, True)):
    return AnimatedComparison(
        materials=[preset("ecoflex_00_30"), preset("dragon_skin_30")],
        animations=[_animation(verdicts), _animation()],
        load_description="controlled numerical verdicts", peak_displacement=0.04,
    )


@pytest.mark.parametrize("display_surface", [False, True])
def test_ramp_retains_every_frame_verdict_and_budget_in_both_display_paths(monkeypatch, display_surface):
    from softcad.sim import animate

    mesh = _mesh()
    results = iter([(True, 24), (False, 25), (True, 24)])
    seen_caps = []

    class ControlledSolver:
        def __init__(self, mesh, bcs, **kwargs):
            self.positions = mesh.vertices.copy() * 1e-3

        def solve_to_rest(self, max_steps):
            seen_caps.append(max_steps)
            verdict, steps = next(results)
            self.positions += 1e-5
            return SimpleNamespace(positions=self.positions / 1e-3, converged=verdict, iterations=steps)

    monkeypatch.setattr(animate, "XPBDSolver", ControlledSolver)
    monkeypatch.setattr(animate, "_display_surface", lambda *args, **kwargs: None)
    display = None
    if display_surface:
        display = (SimpleNamespace(vertices=mesh.vertices, faces=np.array([[0, 1, 2]])),
                   np.arange(4)[:, None], np.ones((4, 1)))
    animation = ramp(None, _bcs(), mesh=mesh, frames=2, max_steps=25, display=display)

    assert animation.frame_solves == [FrameSolve(True, 24, 25), FrameSolve(False, 25, 25), FrameSolve(True, 24, 25)]
    assert animation.converged is False, "a successful final frame must not hide a failed middle frame"
    assert seen_caps == [25, 25, 25]
    assert "1 of 3" in " ".join(animation.notes)
    assert "25-step" in " ".join(animation.notes)
    assert not np.array_equal(animation.frames[0], animation.frames[-1])


@pytest.mark.parametrize("verdicts,expected", [(None, None), ([], None), ([True], None),
                                             ([True, False, True], False), ([True] * 3, True)])
def test_animation_convergence_requires_complete_explicit_checks(verdicts, expected):
    animation = _animation(verdicts)
    assert animation.converged is expected
    assert replace(animation, mode="dynamic").converged is None


def test_dynamic_does_not_acquire_a_quasistatic_verdict(monkeypatch):
    from softcad.sim import animate

    class ControlledMotion:
        def __init__(self, mesh, bcs, **kwargs):
            self.positions = mesh.vertices.copy() * 1e-3
            self.dt = 1 / 60

        def advance(self, steps):
            self.positions += steps * 1e-5

    monkeypatch.setattr(animate, "XPBDSolver", ControlledMotion)
    monkeypatch.setattr(animate, "_display_surface", lambda *args, **kwargs: None)
    animation = dynamic(None, _bcs(), mesh=_mesh(), frames=2)
    assert animation.converged is None
    assert animation.frame_solves is None
    assert "damping" in " ".join(animation.notes)


def test_nonfinite_ramp_geometry_is_rejected_before_becoming_a_payload(monkeypatch):
    from softcad.sim import animate

    class NonfiniteSolver:
        def __init__(self, *args, **kwargs):
            pass

        def solve_to_rest(self, **kwargs):
            return SimpleNamespace(positions=np.array([[np.nan, 0, 0]]), converged=True, iterations=25)

    monkeypatch.setattr(animate, "XPBDSolver", NonfiniteSolver)
    with pytest.raises(ValueError, match="non-finite"):
        ramp(None, _bcs(), mesh=_mesh(), frames=2)


@pytest.mark.parametrize("verdicts,qualified", [([True] * 3, True), ([True, False, True], False), (None, False), ([True], False)])
def test_animated_comparison_table_and_aggregate_keep_the_same_verdict(verdicts, qualified):
    comparison = _comparison(verdicts)
    assert comparison.converged is qualified
    assert ("Not qualified" in comparison.table()) is (not qualified)
    if not qualified:
        assert "ratios are not a material ranking" in comparison.table()


def _client(tmp_path, monkeypatch):
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr("softcad.api.routes.store", fresh)
    monkeypatch.setattr("softcad.api.ws.store", fresh)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "qualification", "seed": "loaded_finger"}).json()
    return client, project["id"]


def _wire(client, pid, request):
    with client.websocket_connect(f"/ws/{pid}") as ws:
        assert ws.receive_json()["type"] == "document"
        assert ws.receive_json()["type"] == "mesh"
        ws.send_json(request)
        message = ws.receive_json()
        while message["type"] in {"comparison_started", "animation_started", "animation_progress"}:
            message = ws.receive_json()
        return message


@pytest.mark.parametrize("verdicts,qualified", [([True] * 3, True), ([True, False, True], False), (None, False), ([True], False)])
def test_comparison_wire_carries_complete_diagnostics_and_fails_closed(tmp_path, monkeypatch, verdicts, qualified):
    comparison = _comparison(verdicts)
    monkeypatch.setattr("softcad.api.ws._run_comparison", lambda *args, **kwargs: comparison)
    client, pid = _client(tmp_path, monkeypatch)
    message = _wire(client, pid, {"type": "compare_materials", "frames": 2})
    assert message["type"] == "material_comparison", message
    assert message["certifiable"] is qualified
    first = message["materials"][0]
    assert first["converged"] is comparison.animations[0].converged
    if verdicts is None:
        assert first["frameSolves"] is None
        assert "unavailable" in " ".join(message["notes"])
    else:
        assert [frame["converged"] for frame in first["frameSolves"]] == verdicts
        assert all(frame["maxSteps"] == 25 for frame in first["frameSolves"])


def test_completed_frames_do_not_override_an_untrusted_fit(tmp_path, monkeypatch):
    monkeypatch.setattr("softcad.api.ws._run_comparison", lambda *args, **kwargs: _comparison())
    monkeypatch.setattr("softcad.api.ws._resolve_materials", lambda *args: (
        [preset("ecoflex_00_30"), preset("dragon_skin_30")], ["Fixture fit failed its checks"], ["batch A"]))
    client, pid = _client(tmp_path, monkeypatch)
    message = _wire(client, pid, {"type": "compare_materials", "frames": 2})
    assert message["type"] == "material_comparison", message
    assert message["certifiable"] is False
    assert "Fixture fit failed" in " ".join(message["notes"])


@pytest.mark.parametrize("mode", ["ramp", "dynamic"])
def test_standalone_animation_wire_preserves_the_mode_verdict(tmp_path, monkeypatch, mode):
    animation = replace(_animation([True, False, True]), mode=mode)
    if mode == "dynamic":
        animation.frame_solves = None
    monkeypatch.setattr("softcad.api.ws._run_animation", lambda *args, **kwargs: animation)
    client, pid = _client(tmp_path, monkeypatch)
    message = _wire(client, pid, {"type": "animate", "mode": mode, "frames": 2})
    assert message["type"] == "animation", message
    assert message["converged"] is (False if mode == "ramp" else None)
    assert (message["frameSolves"] is None) is (mode == "dynamic")
