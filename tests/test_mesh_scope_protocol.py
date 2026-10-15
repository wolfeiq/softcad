"""Scope transport and exports with fixed tiny meshes, no numerical solves."""
import asyncio
import gc
import json
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import batches, export, jobs, routes, store as storage, ws
from softcad.api.app import app
from softcad.report import Quantity
from softcad.sim import AppliedLoad, FixedSupport, Selector
from softcad.sim.animate import Animation, FrameSolve
from softcad.sim.compare import AnimatedComparison
from softcad.sim.mesh_scope import capture_mesh_scope, current_mesh_diagnostics, observe_mesh, scope_notes
from softcad.sim.tetmesh import ComponentSelection, TetMesh, outer_surface_faces
from softcad.tree import Document
from softcad.tree.nodes import BoxNode


def _selection(removed=True):
    return ComponentSelection(
        component_count=2 if removed else 1, candidate_tet_count=2 if removed else 1,
        retained_tet_count=1, discarded_tet_count=int(removed),
        candidate_volume_mm3=1 / 3 if removed else 1 / 6,
        retained_volume_mm3=1 / 6, discarded_volume_mm3=1 / 6 if removed else 0.)


def _mesh(selection):
    return TetMesh(
        vertices=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
        tets=np.array([[0, 1, 2, 3]]), youngs_modulus=np.array([69000.]),
        density=np.array([1000.]), poisson_ratio=np.array([0.45]), component_selection=selection)


def test_scope_is_request_local_compact_and_preserves_unknown():
    mesh = _mesh(_selection())
    reference = weakref.ref(mesh)
    with capture_mesh_scope() as scope:
        observe_mesh(mesh)
        observe_mesh(mesh)
        asyncio.run(jobs.run_in_worker(observe_mesh, mesh))
        assert len(scope.to_dict()["meshes"]) == 1
        del mesh
        gc.collect()
        assert reference() is None, "scope capture must not retain numerical meshes"
        with capture_mesh_scope():
            assert current_mesh_diagnostics()["meshes"] == []
            observe_mesh(_mesh(None))
            assert current_mesh_diagnostics()["unknown_mesh_count"] == 1
        assert current_mesh_diagnostics()["any_components_removed"] is True
    assert current_mesh_diagnostics() is None
    with pytest.raises(RuntimeError), capture_mesh_scope():
        raise RuntimeError("worker failed")
    assert current_mesh_diagnostics() is None


def test_multi_mesh_notes_do_not_sum_distinct_meshes_or_infer_coverage():
    with capture_mesh_scope():
        observe_mesh(_mesh(_selection()))
        observe_mesh(_mesh(_selection(False)))
        observe_mesh(_mesh(None))
        evidence = current_mesh_diagnostics()
    notes = scope_notes(evidence)
    assert len(notes) == 3
    assert "retained 1 of 2" in notes[0]
    assert "retained 1 of 1" in notes[1]
    assert "not recorded" in notes[2]
    assert "complete authored-geometry coverage" in notes[0]
    assert "No observed tetrahedra were removed" in notes[1]
    assert evidence["unknown_mesh_count"] == 1


@pytest.fixture
def protocol_client(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws, batches):
        monkeypatch.setattr(module, "store", fresh)
    monkeypatch.setattr(Document, "compile", lambda self: SimpleNamespace(material=None))
    monkeypatch.setattr(Document, "node_notes", lambda self: {})
    monkeypatch.setattr(Document, "inclusions", lambda self: [])
    monkeypatch.setattr(Document, "boundary_conditions", lambda self: [
        FixedSupport(Selector("all", {})), AppliedLoad(Selector("all", {}), force=(1, 0, 0))])
    async def no_preview(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})
    monkeypatch.setattr(ws, "_send_mesh", no_preview)
    document = Document()
    document.add(BoxNode(params={"size": [10, 10, 10]}))
    record = fresh.create("Observed mesh scope", document)
    with TestClient(app) as client:
        yield client, record


def _wire(client, record, command):
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        socket.receive_json()
        socket.receive_json()
        socket.send_json(command)
        while True:
            message = socket.receive_json()
            if message["type"] in {"solve", "animation", "material_comparison", "analysis", "error"}:
                return message


@pytest.mark.parametrize("mode", ["solve", "animate", "compare_materials"])
def test_actual_wire_discloses_known_removal_without_changing_convergence(protocol_client, monkeypatch, mode):
    client, record = protocol_client
    mesh = _mesh(_selection())
    displacement = np.ones_like(mesh.vertices) * 0.01
    result = SimpleNamespace(positions=mesh.vertices + displacement, displacement=displacement,
                             max_displacement=float(np.linalg.norm(displacement, axis=1).max()),
                             converged=True, iterations=2)
    animation = Animation(mesh=mesh, faces=outer_surface_faces(mesh.vertices, mesh.tets),
                          frames=[result.positions], displacement=[np.linalg.norm(displacement, axis=1)],
                          mode="ramp", peak_displacement=result.max_displacement, labels=["100% load"],
                          display_vertices=mesh.vertices, frame_solves=[FrameSolve(True, 2, 25)])
    monkeypatch.setattr(ws, "_run_tier1", lambda *args, **kwargs: (mesh, result))
    monkeypatch.setattr(ws, "_run_animation", lambda *args, **kwargs: animation)
    comparison = AnimatedComparison(materials=[SimpleNamespace(name="controlled", E=69000.)],
                                     animations=[animation], load_description="controlled", peak_displacement=result.max_displacement)
    monkeypatch.setattr(ws, "_run_comparison", lambda *args, **kwargs: comparison)
    message = _wire(client, record, {"type": mode, "mode": "ramp"})
    assert message["type"] != "error", message
    assert message["meshDiagnostics"]["meshes"] == [mesh.component_selection.to_dict()]
    assert message["certifiable"] is False
    assert "COMPONENTS OMITTED" in " ".join(message["notes"])
    if mode == "compare_materials":
        assert message["materials"][0]["converged"] is True
    else:
        assert message["converged"] is True


def test_scope_guard_reaches_quantities_and_retained_reports_after_warning_limit(protocol_client, monkeypatch):
    client, record = protocol_client
    async def controlled_analysis(socket, working, message):
        mesh = _mesh(_selection())
        await jobs.run_in_worker(observe_mesh, mesh)
        quantities = [Quantity("peak", 2.5, "mm", "controlled retained-mesh result", trustworthy=True)]
        notes = [f"Ordinary note {index}" for index in range(ws.SOLVER_NOTE_LIMIT + 5)]
        ws._retain_report(working, "Scope protocol", "tier1", quantities, notes, kind="strain_margin")
        await socket.send_json({"type": "analysis", "kind": "strain_margin", "quantities": [q.to_dict() for q in quantities],
                                "certifiable": True, "notes": notes, "series": [], "overlays": []})
    monkeypatch.setattr(ws, "_run_analysis", controlled_analysis)
    message = _wire(client, record, {"type": "run_analysis", "kind": "strain_margin"})
    assert message["certifiable"] is False
    quantity = message["quantities"][0]
    assert quantity["value"] == 2.5 and quantity["unit"] == "mm"
    assert quantity["qualified"] is False and quantity["trustworthy"] is False
    assert "UNVERIFIED" in quantity["mark"]
    assert "retained mesh geometry" in quantity["basis"]
    assert "COMPONENTS OMITTED" in message["notes"][-1]
    for extension in ("html", "md"):
        response = client.get(f"/export/{record.id}/report.{extension}", params={
            "kind": "strain_margin", "expected_revision_id": record.revision_id})
        assert response.status_code == 200
        assert "COMPONENTS OMITTED" in response.text and "UNVERIFIED" in response.text
        assert "retained 1 of 2 tetrahedra" in response.text
        assert response.headers["X-Design-Revision"] == record.revision_id


def test_an_unrelated_analysis_does_not_inherit_the_previous_jobs_mesh_scope(protocol_client, monkeypatch):
    client, record = protocol_client
    async def controlled_analysis(socket, working, message):
        if message["params"]["observe"]:
            observe_mesh(_mesh(_selection()))
        await socket.send_json({"type": "analysis", "kind": "mass_properties", "quantities": [],
                                "certifiable": False, "notes": []})
    monkeypatch.setattr(ws, "_run_analysis", controlled_analysis)
    first = _wire(client, record, {"type": "run_analysis", "kind": "mass_properties", "params": {"observe": True}})
    second = _wire(client, record, {"type": "run_analysis", "kind": "mass_properties", "params": {"observe": False}})
    assert first["meshDiagnostics"]["any_components_removed"] is True
    assert "meshDiagnostics" not in second and second["notes"] == []


@pytest.mark.parametrize("kind", ["fraction_sensitivity", "load_sensitivity"])
def test_retained_snapshot_scope_is_carried_without_remeshing(protocol_client, monkeypatch, kind):
    client, record = protocol_client
    mesh = _mesh(_selection())
    result = SimpleNamespace(positions=mesh.vertices, constitutive=lambda: ("neo_hookean", {}))
    record.last_solve = storage.SolveSnapshot(mesh=mesh, result=result, quality="tier2",
                                            document_json=record.document.to_json(), revision_id=record.revision_id)
    report = SimpleNamespace(trustworthy=True, at_equilibrium=True, linear_residual=0., iterations=1,
                             residual_norm=0., load_scale=1.)
    monkeypatch.setattr("softcad.sim.tier2.fraction_gradient", lambda *args, **kwargs: (np.array([2.]), report))
    contribution = SimpleNamespace(parameter="force", label="controlled", unit="N")
    monkeypatch.setattr("softcad.sim.tier2.load_gradient", lambda *args, **kwargs: (np.array([2.]), [contribution], report))
    message = _wire(client, record, {"type": "run_analysis", "kind": kind})
    assert message["type"] == "analysis", message
    assert message["certifiable"] is False
    assert message["meshDiagnostics"]["meshes"] == [mesh.component_selection.to_dict()]
    assert message["quantities"] and all(not quantity["qualified"] for quantity in message["quantities"])
    response = client.get(f"/export/{record.id}/report.md", params={"kind": kind})
    assert response.status_code == 200 and "COMPONENTS OMITTED" in response.text


@pytest.mark.parametrize("solved", [False, True])
def test_actual_usd_export_keeps_omission_even_when_exported_volumes_agree(protocol_client, monkeypatch, solved):
    pytest.importorskip("pxr")
    from softcad.fab.usd import read_stage_text
    client, record = protocol_client
    mesh = _mesh(_selection())
    # The surface and simulation both contain only the retained unit tet.
    # Their ratio is one; it cannot reveal the second, omitted unit tet.
    faces = outer_surface_faces(mesh.vertices, mesh.tets)
    monkeypatch.setattr(export, "marching_cubes", lambda *args, **kwargs: SimpleNamespace(vertices=mesh.vertices, faces=faces))
    monkeypatch.setattr(export.repair, "clean", lambda mesh: mesh)
    monkeypatch.setattr("softcad.sim.tetmesh.tetrahedralize", lambda *args, **kwargs: mesh)
    if solved:
        record.last_solve = storage.SolveSnapshot(mesh=mesh, result=SimpleNamespace(positions=mesh.vertices),
                                                quality="preview", document_json=record.document.to_json(), revision_id=record.revision_id)
    with pytest.warns(RuntimeWarning, match="discarded"):
        response = client.get(f"/export/{record.id}/usd", headers={"X-Design-Revision": record.revision_id})
    assert response.status_code == 200, response.text
    _, _, _, metadata = read_stage_text(response.text)
    assert metadata["softcad:configuration"] == ("solved" if solved else "nominal")
    assert metadata["softcad:simulationVolumeRatio"] == pytest.approx(1.)
    assert metadata["softcad:componentSelectionStatus"] == "recorded"
    assert json.loads(metadata["softcad:componentSelection"]) == mesh.component_selection.to_dict()
    assert response.headers["X-Design-Revision"] == record.revision_id


def test_usd_unknown_selection_cannot_be_overridden_by_extra_metadata():
    pytest.importorskip("pxr")
    from softcad.fab.usd import usd_stage_text, read_stage_text
    mesh = _mesh(None)
    faces = outer_surface_faces(mesh.vertices, mesh.tets)
    text = usd_stage_text(mesh.vertices, faces, configuration="nominal")
    _, _, _, metadata = read_stage_text(text)
    assert metadata["softcad:componentSelectionStatus"] == "unknown"
    assert json.loads(metadata["softcad:componentSelection"]) is None
    for key in ("softcad:componentSelectionStatus", "softcad:componentSelection", "softcad:componentSelectionCoordinates"):
        with pytest.raises(ValueError, match="stage-critical"):
            usd_stage_text(mesh.vertices, faces, configuration="nominal", extra_metadata={key: "forged"})
