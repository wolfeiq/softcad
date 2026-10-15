"""Complete authored bounds and small grid gaps do not verify integration error."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import batches, export, routes, store as storage, ws
from softcad.api.app import app
from softcad.fields import box
from softcad.measure import mass_properties
from softcad.sim.tetmesh import tight_bounds
from softcad.tree import Document
from softcad.tree.nodes import BooleanNode, BoxNode, MaterialAssignNode


def _shifted_strut():
    body = box((60, 10, 10))
    strut = box((100, 0.15, 0.15), center=(20, -1.875, -1.875))
    return body, body | strut


@pytest.mark.parametrize("resolution", [64, 96])
def test_complete_bounds_can_miss_the_same_positive_strut_volume_on_both_grids(resolution):
    body, combined = _shifted_strut()
    bounds = tight_bounds(combined)
    lo, hi = np.asarray(bounds)
    # Independently known endpoints of the 100 mm strut are enclosed.
    assert lo[0] <= -30 and hi[0] >= 70
    assert lo[1] < -1.95 and hi[1] > -1.8

    # The bounding length is 100 mm: h64=1.5625, h96=1.041666... .
    # The strut axis at y=z=-1.875 is a grid boundary in both cases; its
    # nearest transverse centres are h/2 away. The field fraction is zero
    # because sqrt(2)*(h/2-0.075)>h/2 at both pitches.
    h = 100.0 / resolution
    assert np.sqrt(2) * (h / 2 - 0.075) > h / 2
    bare = mass_properties(body, resolution=resolution, bounds=bounds)
    sampled = mass_properties(combined, resolution=resolution, bounds=bounds)
    assert bare.contained and sampled.contained
    assert sampled.volume_mm3 == pytest.approx(bare.volume_mm3, abs=1e-7)
    assert sampled.centroid_mm == pytest.approx(bare.centroid_mm, abs=1e-7)
    # The exact added volume is positive, independent of either integrator.
    assert (100 - 60) * 0.15 * 0.15 == pytest.approx(0.9)


@pytest.fixture
def project_store(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws, batches):
        monkeypatch.setattr(module, "store", fresh)

    async def no_preview(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})

    monkeypatch.setattr(ws, "_send_mesh", no_preview)
    monkeypatch.setattr(ws, "_node_notes", lambda record: {})
    with TestClient(app) as client:
        yield client, fresh


def _document():
    document = Document()
    body = BoxNode(name="Body", params={"size": [60, 10, 10]})
    strut = BoxNode(name="Subcell strut", params={
        "size": [100, 0.15, 0.15], "center": [20, -1.875, -1.875],
    })
    document.add(body, set_root=False)
    document.add(strut, set_root=False)
    joined = BooleanNode(params={"op": "union"}, inputs=[body, strut])
    document.add(joined)
    document.add(MaterialAssignNode(params={"preset": "ecoflex_00_30"}, inputs=[joined]))
    return document


def test_sampled_mass_is_not_verified_by_complete_bounds_and_agreeing_grids(project_store):
    client, fresh = project_store
    record = fresh.create("Unresolved strut", _document())
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        socket.receive_json()
        socket.receive_json()
        socket.send_json({"type": "run_analysis", "kind": "mass_properties",
                          "request_id": "mass-strut", "params": {}})
        message = socket.receive_json()
        while message["type"] == "analysis_progress":
            message = socket.receive_json()
    assert message["type"] == "analysis", message
    assert message["certifiable"] is False, (
        "both grids miss the same positive strut volume; agreement and an empty shell do not verify accuracy")
    named = {quantity["name"]: quantity for quantity in message["quantities"]}
    assert named["volume"]["value"] > 0
    assert named["mass"]["value"] > 0
    assert all(quantity["trustworthy"] is False and quantity["qualified"] is False
               for quantity in named.values())
    assert all(quantity["uncertainty"] is None for quantity in named.values())

    qualification = message["qualification"]
    assert qualification["accuracy_verified"] is False
    assert qualification["physical_validation"] == "unknown"
    assert qualification["sampled_grid_converged"] is True
    assert qualification["sampled_shell_clear"] is True
    assert qualification["grid_gap_is_total_uncertainty"] is False
    assert qualification["grid_gaps"]["volume_mm3"] >= 0
    assert qualification["grid_gaps"]["mass_g"] >= 0
    assert [grid["resolution"] for grid in qualification["grids"]] == [64, 96]
    assert all(grid["cell_mm"] > 0 for grid in qualification["grids"])
    assert "not a total uncertainty" in " ".join(message["notes"]).lower()
    assert message["envelope"]["low"] is None and message["envelope"]["high"] is None
    assert "no established accuracy band" in message["envelope"]["summary"]

    for extension in ("html", "md"):
        response = client.get(f"/export/{record.id}/report.{extension}", params={
            "kind": "mass_properties", "expected_revision_id": record.revision_id,
        })
        assert response.status_code == 200, response.text
        assert response.headers["X-Design-Revision"] == record.revision_id
        assert "UNVERIFIED" in response.text
        assert "not a total uncertainty" in response.text.lower()
        assert "grid-to-grid" in response.text.lower()


@pytest.mark.parametrize("differing", [False, True], ids=["matching-clear", "different-clipped"])
def test_mass_qualification_protocol_retains_exact_estimates_gaps_and_report_scope(
        project_store, monkeypatch, differing):
    """Only transport/report logic: neither geometry nor grid is evaluated."""
    from softcad import measure
    from softcad.measure import MassProperties

    client, fresh = project_store
    record = fresh.create("Protocol evidence", _document())
    monkeypatch.setattr(Document, "compile", lambda self: object())
    coarse = MassProperties(
        volume_mm3=900.0 if differing else 1000.0, centroid_mm=(0, 0, 0),
        resolution=64, contained=not differing, cell_mm=1.25,
        mass_g=0.9 if differing else 2.0,
        centre_of_mass_mm=(0, 0, 0) if differing else (3, 4, 0),
        mean_density_kg_m3=1000.0 if differing else 2000.0,
    )
    fine = MassProperties(
        volume_mm3=1000.0, centroid_mm=(0, 0, 0), resolution=96,
        contained=True, cell_mm=0.8, mass_g=2.0,
        centre_of_mass_mm=(3, 4, 0), mean_density_kg_m3=2000.0,
    )
    calls = []

    def sampled(_field, *, resolution, bounds):
        calls.append((resolution, bounds))
        return {64: coarse, 96: fine}[resolution]

    monkeypatch.setattr(measure, "mass_properties", sampled)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        socket.receive_json()
        socket.receive_json()
        socket.send_json({"type": "run_analysis", "kind": "mass_properties",
                          "request_id": "mass-protocol", "params": {}})
        message = socket.receive_json()
        while message["type"] == "analysis_progress":
            message = socket.receive_json()
    assert message["type"] == "analysis", message
    assert calls == [(64, None), (96, None)]
    assert message["certifiable"] is False
    named = {quantity["name"]: quantity for quantity in message["quantities"]}
    expected = {"volume": (1000.0, "mm^3"), "mass": (2.0, "g"),
                "mean density": (2000.0, "kg/m^3"),
                "centre of mass x": (3.0, "mm"),
                "centre of mass y": (4.0, "mm"),
                "centre of mass z": (0.0, "mm")}
    assert set(named) == set(expected)
    for name, (value, unit) in expected.items():
        assert named[name]["value"] == value and named[name]["unit"] == unit
        assert named[name]["uncertainty"] is None
        assert named[name]["trustworthy"] is False and named[name]["qualified"] is False
    assert named["centre of mass x"]["location"] == [3.0, 4.0, 0.0]
    qualification = message["qualification"]
    assert qualification["sampled_grid_converged"] is (not differing)
    assert qualification["sampled_shell_clear"] is (not differing)
    assert qualification["accuracy_verified"] is False
    assert qualification["physical_validation"] == "unknown"
    assert qualification["grid_gap_is_total_uncertainty"] is False
    gaps = {"volume_mm3": 100.0, "mass_g": 1.1,
            "mean_density_kg_m3": 1000.0, "centre_of_mass_distance_mm": 5.0}
    if not differing:
        gaps = dict.fromkeys(gaps, 0.0)
    assert qualification["grid_gaps"] == pytest.approx(gaps)
    assert qualification["grids"] == [
        {"resolution": 64, "cell_mm": 1.25, "sampled_shell_clear": not differing},
        {"resolution": 96, "cell_mm": 0.8, "sampled_shell_clear": True},
    ]
    assert message["envelope"]["low"] is None and message["envelope"]["high"] is None
    notes = " ".join(message["notes"]).lower()
    assert ("sampled box shell check failed" in notes) is differing
    for extension in ("html", "md"):
        response = client.get(f"/export/{record.id}/report.{extension}", params={
            "kind": "mass_properties", "expected_revision_id": record.revision_id,
        })
        assert response.status_code == 200, response.text
        assert response.headers["X-Design-Revision"] == record.revision_id
        text = response.text.lower()
        assert "unverified" in text and "not a total uncertainty" in text
        assert "no established accuracy band" in text
        assert "1.000 of closed form" not in text
        assert f"volume grid-to-grid gap: {gaps['volume_mm3']:.12g} mm^3" in text
        assert f"mass grid-to-grid gap: {gaps['mass_g']:.12g} g" in text
        assert f"mean-density gap: {gaps['mean_density_kg_m3']:.12g} kg/m^3" in text
        assert f"displacement between grids: {gaps['centre_of_mass_distance_mm']:.12g} mm" in text
