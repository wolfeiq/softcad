"""How much more it deflects per kPa — the adjoint's first user.

`sim/adjoint.py` has been correct and unreachable since it was written.
PROBLEMS.md D1b lists it among the last rows where a subsystem exists and
nothing in the app can call it, and `modulus_gradient` is still in that
position: it computes `dJ/dk` for material stiffness and no route reaches it.
This is the same machinery pointed at the parameters a designer actually turns.

**The claim being tested is a saving, not just a number.** Loads enter the
Tier 2 potential only through `work = sum(forces * u)` and are built on the
rest mesh, so the potential is exactly linear in each load parameter, `dR/dp`
is a constant vector, and one adjoint solve against the stiffness the solver
already built gives every load's derivative at once. What that replaces is a
`2N`-solve finite-difference sweep. So the test that matters is the one that
runs the sweep anyway and checks the two agree.

Measured on the beam below, 250 nodes at 8 kPa:

    adjoint  dJ/d(kPa) = 66.2758
    central difference, h=2%   66.3269    0.077% apart
    central difference, h=5%   66.5969    0.482% apart

The disagreement GROWING with step size is the evidence that the adjoint is
right rather than coincidentally close: that is finite-difference truncation
against a nonlinear response. A wrong gradient would sit at a roughly constant
offset as h shrank. The 0.29 relative noise floor this project quotes for
sweeps does not apply — that is remeshing noise from a geometry sweep, and a
load parameter leaves the mesh bit-identical, so the only floor here is solver
convergence.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api.app import app


def _fresh_store(tmp_path, monkeypatch):
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr("softcad.api.routes.store", fresh)
    monkeypatch.setattr("softcad.api.ws.store", fresh)
    return fresh


def _loaded_beam():
    """A pressurised cantilever, small enough to solve twice in a test."""
    import softcad as sc
    from softcad.materials import Material
    from softcad.materials import field as mfield

    return sc.box((12.0, 12.0, 40.0), center=(0.0, 0.0, 20.0)).with_material(
        mfield.uniform(Material(name="soft", E=2.0e5, nu=0.45, rho=1070.0)))


def _bcs_at(kilopascals: float):
    from softcad.sim import AppliedPressure, FixedSupport, Selector

    return [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 3.0, "side": "below"})),
        AppliedPressure(Selector("half_space", {"axis": "z", "value": 30.0, "side": "above"}),
                        kilopascals=kilopascals),
    ]


def _document_with_pressure():
    """A document whose boundary conditions match `_bcs_at(8.0)`.

    The route reads loads from the DOCUMENT and the state from the snapshot,
    so a test that injects one must supply the other — mismatch them and the
    gradient would be of a load the solve never saw.
    """
    from softcad.tree.document import Document
    from softcad.tree.nodes import (AppliedPressureNode, BoxNode,
                                    FixedSupportNode, MaterialAssignNode)

    doc = Document()
    beam = doc.add(BoxNode(name="Beam", params={"size": [12.0, 12.0, 40.0],
                                                "center": [0.0, 0.0, 20.0]}), set_root=False)
    soft = doc.add(MaterialAssignNode(name="Soft", params={"preset": "ecoflex_00_30"},
                                      inputs=[doc.get_node(beam)]), set_root=False)
    held = doc.add(FixedSupportNode(
        name="Base",
        params={"selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 3.0, "side": "below"}},
        inputs=[doc.get_node(soft)]), set_root=False)
    doc.add(AppliedPressureNode(
        name="Push",
        params={"kilopascals": 8.0, "selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 30.0, "side": "above"}},
        inputs=[doc.get_node(held)]))
    return doc


def _await_type(ws, *wanted: str) -> dict:
    """Read until one of `wanted` arrives, skipping whatever else the server says.

    Written after both over-the-wire tests here failed on `solve_started` — a
    frame the solve path sends first and which a hand-rolled
    `while msg["type"] in (...)` loop did not list. Enumerating the frames to
    SKIP means the test breaks whenever a new one is added, and breaks by
    asserting against the wrong message rather than by timing out, which is
    how this presented: `assert 'solve_started' == 'solve'`.

    Waiting for what is wanted inverts that. `error` is accepted alongside the
    expected type on purpose — a route that refuses is a real outcome here,
    and swallowing it would hang until the socket closed.
    """
    seen = []
    for _ in range(64):
        message = ws.receive_json()
        seen.append(message.get("type"))
        if message.get("type") in wanted:
            return message
    raise AssertionError(f"never saw {wanted}; frames were {seen}")


class TestTheGradientIsTheOneTheSweepWouldHaveFound:

    @pytest.mark.solve
    def test_the_adjoint_agrees_with_a_central_difference(self):
        """The whole feature in one assertion.

        If this disagrees, the analysis is a confident wrong number about the
        most consequential question a designer asks of it — whether to raise
        the pressure — and no amount of plumbing makes that worth shipping.
        """
        import jax.numpy as jnp

        from softcad.sim.tier2 import (_assemble, conforming_tetmesh,
                                       load_gradient, solve_static)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mesh = conforming_tetmesh(_loaded_beam(), surface_resolution=8,
                                      target_elements=300, quality=True)
        base = 8.0

        def response(u_free):
            return jnp.sqrt(jnp.sum(u_free * u_free))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = solve_static(mesh, _bcs_at(base), max_iterations=400)
            assert result.converged, "premise: the base solve must converge"
            gradients, contributions, report = load_gradient(
                mesh, _bcs_at(base), result, response)

        assert len(contributions) == 1
        assert contributions[0].kind == "AppliedPressure"
        assert contributions[0].unit == "kPa"
        assert report.at_equilibrium and report.trustworthy

        def response_at(kilopascals: float) -> float:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                solved = solve_static(mesh, _bcs_at(kilopascals), max_iterations=400)
                built = _assemble(mesh, _bcs_at(kilopascals), "auto", None, 0.45)
            u = np.asarray(solved.displacement, dtype=np.float64) * 1e-3
            return float(np.sqrt(np.sum((u[built.free].ravel() / built.u_scale) ** 2)))

        h = base * 0.02
        central = (response_at(base + h) - response_at(base - h)) / (2.0 * h)
        disagreement = abs(central - gradients[0]) / abs(central)
        assert disagreement < 0.01, (
            f"adjoint {gradients[0]:.6g} against central difference {central:.6g} "
            f"— {disagreement:.3%} apart, measured at 0.077% when this was written")

    def test_every_load_gets_its_own_derivative_in_its_own_unit(self):
        """`_assemble` sums all loads into one array, so the naive mirror of
        `modulus_gradient` yields ONE lumped load-scale gradient. Three loads
        must give three numbers, each in the unit of the parameter a user
        would change."""
        from softcad.sim import Gravity
        from softcad.sim.tier2 import conforming_tetmesh, load_contributions

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mesh = conforming_tetmesh(_loaded_beam(), surface_resolution=8,
                                      target_elements=300, quality=True)
        bcs = _bcs_at(8.0) + [Gravity(magnitude=9.81, direction=(0.0, 0.0, -1.0))]
        contributions = load_contributions(mesh, bcs)

        by_kind = {c.kind: c for c in contributions}
        assert set(by_kind) == {"AppliedPressure", "Gravity"}, (
            "FixedSupport is not a load and must not appear")
        assert by_kind["AppliedPressure"].unit == "kPa"
        assert by_kind["AppliedPressure"].scale == pytest.approx(8.0)
        assert by_kind["Gravity"].unit == "m/s^2"
        assert by_kind["Gravity"].scale == pytest.approx(9.81)

    def test_the_contributions_sum_to_what_the_solver_assembles(self):
        """The refactor's whole safety property. `_Assembly`'s docstring
        records that rebuilding the solver's state separately is the
        copy-paste divergence that has bitten this project four times, so the
        split must leave exactly one place where a load becomes a force."""
        from softcad.sim.tier2 import _assemble, conforming_tetmesh, load_contributions

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mesh = conforming_tetmesh(_loaded_beam(), surface_resolution=8,
                                      target_elements=300, quality=True)
            bcs = _bcs_at(8.0)
            built = _assemble(mesh, bcs, "auto", None, 0.45)
            contributions = load_contributions(mesh, bcs, built.volumes)

        summed = np.zeros_like(np.asarray(built.forces))
        for contribution in contributions:
            summed += contribution.forces
        assert np.allclose(summed, np.asarray(built.forces), rtol=0, atol=0), (
            "the per-load arrays must sum to the solver's forces exactly, not "
            "approximately — they are the same computation")


class TestItReachesTheApp:
    """PROBLEMS.md D1b's row for `sim/adjoint.py` is the point of this task:
    a gradient nothing can call is not a capability."""

    @pytest.mark.solve
    def test_load_sensitivity_over_the_wire_costs_no_extra_solve(self, tmp_path, monkeypatch):
        """The route, on a snapshot this test solves itself.

        It does NOT solve over the wire, and that is deliberate rather than a
        shortcut. `_run_tier2` never passes `surface_resolution`, so every
        wire solve meshes at `solve_accurate`'s default of 64 — and
        `conforming_tetmesh` warns in its own text that `target_elements`
        cannot overrule quality refinement, so asking for 150 elements does
        not get you a small mesh. Measured: that path took ten minutes and
        ~5 GB and had the gate OS-killed twice.

        What this asserts is the route's contract — given a retained `tier2`
        snapshot, a derivative reaches the browser with a basis attached — and
        that is fully exercised by a snapshot solved at a resolution this test
        chooses. The accuracy of the number is the finite-difference test's
        job, and the wire solve itself is covered by the solve tests that
        already exist.
        """
        from softcad.api.store import SolveSnapshot
        from softcad.sim.tier2 import conforming_tetmesh, solve_static

        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": "loads"}).json()
        record = fresh.get(project["id"])

        # the same beam the gradient test uses, and a real Tier 2 solve of it
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mesh = conforming_tetmesh(_loaded_beam(), surface_resolution=8,
                                      target_elements=300, quality=True)
            result = solve_static(mesh, _bcs_at(8.0), max_iterations=400)
        assert result.converged, "premise: the snapshot must be a converged solve"

        record.document = _document_with_pressure()
        record.last_solve = SolveSnapshot(
            mesh=mesh, result=result, quality="tier2",
            document_json=record.document.to_json())

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()   # document
            ws.receive_json()   # mesh
            ws.send_json({"type": "run_analysis", "kind": "load_sensitivity",
                          "request_id": "loads", "params": {}})
            msg = _await_type(ws, "analysis", "error")

        assert msg["type"] == "analysis", msg
        assert msg["kind"] == "load_sensitivity"
        assert msg["quantities"], "no derivative reached the browser"
        for quantity in msg["quantities"]:
            assert quantity["basis"].strip(), "a number without a basis is a float"
            assert "dead loads" in quantity["basis"], (
                "the basis must say the model treats pressure as a dead load, "
                "because that is the limit of what the number covers")
            assert "kPa" in quantity["unit"]
        joined = " ".join(msg["notes"])
        assert "without re-solving" in joined

    def test_a_p2_solve_is_refused_by_name(self, tmp_path, monkeypatch):
        """The guard is a label check, so this pins the label check.

        The first version of this test ran a real `tier2_p2` solve purely to
        produce a snapshot the route would then REFUSE — ten minutes and 5 GB
        to assert an error string, on a laptop where the gate has been killed
        for memory five times. The P2 physics is not what is under test; the
        branch that reads `snapshot.quality` is.

        `mesh` and `result` are None deliberately, and that is the sharper
        half: the guard must fire BEFORE anything touches them. Move it below
        a mesh access and this fails with an AttributeError instead of
        passing, which is exactly the regression worth catching — a guard that
        runs too late does not guard.
        """
        from softcad.api.store import SolveSnapshot

        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": "p2", "seed": "loaded_finger"}).json()
        record = fresh.get(project["id"])
        record.last_solve = SolveSnapshot(
            mesh=None, result=None, quality="tier2_p2",
            document_json=record.document.to_json())

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "run_analysis", "kind": "load_sensitivity",
                          "request_id": "loads", "params": {}})
            msg = _await_type(ws, "analysis", "error")

        assert msg["type"] == "error", msg
        assert "tier2_p2" in msg["message"], "the message must name what was retained"
        assert "tier2" in msg["message"], "and what to re-run"

    def test_an_unsolved_project_is_refused(self, tmp_path, monkeypatch):
        _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": "cold", "seed": "loaded_finger"}).json()

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "run_analysis", "kind": "load_sensitivity",
                          "request_id": "loads", "params": {}})
            msg = _await_type(ws, "analysis", "error")

        assert msg["type"] == "error", msg
        assert "solve first" in msg["message"]

    def test_the_app_can_launch_it(self):
        """Registry and launcher, checked against the source: the frontend has
        no component test runner, and #1 and #2 were both rewritten for
        landing at the Python layer."""
        from pathlib import Path

        frontend = Path(__file__).resolve().parents[1] / "frontend" / "src"
        store = (frontend / "store.ts").read_text(encoding="utf-8")
        panel = (frontend / "components" / "SweepPanel.tsx").read_text(encoding="utf-8")
        assert "kind: 'load_sensitivity'" in store, "nothing in the app sends the request"
        assert "runLoadSensitivity" in panel, "the panel has no launcher"
        assert "load_sensitivity: 'Load sensitivity'" in panel, (
            "the retained-report list would show the raw kind name")

    def test_the_route_is_registered_and_dispatched(self):
        """A kind in ANALYSIS_KINDS with no dispatch branch falls through to
        the parameter-sweep path and raises KeyError on `node_id` — an
        unknown-analysis error would at least have been honest."""
        from softcad.api import ws

        assert "load_sensitivity" in ws.ANALYSIS_KINDS
        source = (ws.__file__ and open(ws.__file__, encoding="utf-8").read()) or ""
        assert 'if kind == "load_sensitivity":' in source
        assert "_run_load_sensitivity(websocket, record, params, request_id)" in source
