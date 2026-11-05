"""Signed sampling evidence must survive the live route and retained exports."""

from dataclasses import replace
import json

import pytest
from fastapi.testclient import TestClient

import softcad as sc
from softcad.api import export, routes, store as storage, ws
from softcad.api.app import app
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.tree.document import Document
from softcad.waterline import waterline


def _box(rho):
    return sc.box((30., 30., 40.)).with_material(
        mfield.uniform(Material(name="reference", E=2e5, nu=0.45, rho=rho)))


def _run(tmp_path, monkeypatch, part, pair=None, bounds=None):
    fresh = storage.ProjectStore(tmp_path)
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    monkeypatch.setattr(ws, "LIVE_RESOLUTION", (12, 12, 12))
    monkeypatch.setattr(Document, "compile", lambda self: part)
    if pair is not None:
        import importlib
        module = importlib.import_module("softcad.waterline")
        monkeypatch.setattr(module, "waterline", lambda *args, resolution, **kwargs:
                            pair[0] if resolution == 32 else pair[1])
    with TestClient(app) as client:
        pid = client.post("/projects", json={"name": "signed sampling"}).json()["id"]
        with client.websocket_connect(f"/ws/{pid}") as socket:
            socket.receive_json()
            socket.receive_json()
            socket.send_json({"type": "run_analysis", "kind": "waterline",
                              "request_id": "sampling", "params": {"resolutions": [32, 48], "bounds":bounds}})
            while True:
                # Python's json parser otherwise accepts the nonstandard NaN/Infinity
                # tokens which the browser rejects. Test the actual wire text.
                def invalid_constant(value):
                    raise AssertionError(f"non-JSON number on the wire: {value}")
                result = json.loads(socket.receive_text(), parse_constant=invalid_constant)
                if result["type"] != "analysis_progress":
                    break
            assert result["type"] == "analysis", result
            documents = {}
            for fmt in ("html", "md"):
                response = client.get(f"/export/{pid}/report.{fmt}?kind=waterline")
                assert response.status_code == 200, response.text
                documents[fmt] = response.text
            return result, documents


def _quantity(result, name):
    return next(quantity for quantity in result["quantities"] if quantity["name"] == name)


def test_negative_clearance_is_signed_unqualified_and_explained_in_both_exports(tmp_path, monkeypatch, near_neutral_sampling_bounds):
    result, documents = _run(tmp_path, monkeypatch, _box(995.), bounds=near_neutral_sampling_bounds)
    clearance = _quantity(result, "freeboard")
    draft = _quantity(result, "draft")
    assert clearance["value"] < 0
    assert draft["value"] > 40, "the near-neutral fixture actually errs deep"
    assert clearance["qualified"] is False
    assert clearance["uncertainty"] is None
    assert draft["trustworthy"] is False
    assert "either shallow or deep" in draft["basis"]
    notes = " ".join(result["notes"])
    assert "No above-water clearance is verified" in notes
    assert "proud" not in notes
    sampling = result["sampling"]
    assert sampling["clearance"] == "non_positive"
    assert sampling["freeboardMm"][0] <= clearance["value"] <= sampling["freeboardMm"][1]
    assert sampling["rangeIsPhysicalBound"] is False
    for body in documents.values():
        assert "Observed freeboard range" in body
        assert "not a physical error bound" in body
        assert "No above-water clearance is verified" in body
        assert "Separate grid-to-grid changes" in body
        assert "UNVERIFIED" in body
        assert "proud" not in body
        for endpoint in sampling["freeboardMm"]:
            assert f"{endpoint:.6g}" in body


def test_positive_samples_do_not_manufacture_a_physical_error_bound(tmp_path, monkeypatch):
    result, documents = _run(tmp_path, monkeypatch, _box(500.))
    assert _quantity(result, "freeboard")["value"] > 15
    assert result["sampling"]["clearance"] == "sampled_positive"
    assert result["sampling"]["gridChangeMm"]["top"] is not None
    for name in ("freeboard", "draft", "waterline height"):
        quantity = _quantity(result, name)
        assert quantity["qualified"] is False
        assert quantity["uncertainty"] is None
        assert "total physical uncertainty is unknown" in quantity["basis"]
    assert result["certifiable"] is False
    assert all("above-water clearance remains unverified" in body for body in documents.values())


@pytest.fixture(scope="module")
def recorded():
    return waterline(_box(500.), resolution=24)


@pytest.mark.parametrize("missing", ["sampled_top_mm", "sampled_bottom_mm", "band_low_mm"])
def test_missing_coarse_evidence_never_reads_as_two_positive_grids(recorded, missing):
    evidence = ws._waterline_sampling(replace(recorded, **{missing: float("nan")}), recorded)
    assert evidence["clearance"] == "unresolved"
    assert any("Complete extent/root evidence is unavailable" in note for note in evidence["limitations"])
    json.dumps(evidence, allow_nan=False)


def test_root_ranges_and_grid_changes_are_separate_observations(recorded):
    coarse = replace(recorded, sampled_top_mm=30., sampled_bottom_mm=-20.,
                     waterline_mm=10., band_low_mm=8., band_high_mm=12.,
                     freeboard_mm=20., draft_mm=30., root_is_interval=True)
    fine = replace(coarse, sampled_top_mm=31., sampled_bottom_mm=-21.,
                   waterline_mm=11., band_low_mm=10., band_high_mm=13.,
                   freeboard_mm=20., draft_mm=32.)
    sampling = ws._waterline_sampling(coarse, fine)
    assert sampling["freeboardMm"] == [18., 22.]
    assert sampling["draftMm"] == [28., 34.]
    assert sampling["waterlineMm"] == [8., 13.]
    assert sampling["gridChangeMm"] == {"freeboard": 0., "draft": 2., "waterline": 1., "top": 1., "bottom": 1.}
    assert sampling["clearance"] == "unresolved"


@pytest.mark.parametrize("changes, explanation", [
    ({"sampling_shell_clear": False}, "sampled shell check failed"),
    ({"extent_source": "partial_cells"}, "Partial-cell centres"),
    ({"root_is_interval": True}, "near-flat root band"),
])
def test_unresolved_sampling_reasons_reach_wire_and_reports(recorded, tmp_path, monkeypatch, changes, explanation):
    uncertain = replace(recorded, **changes)
    result, documents = _run(tmp_path, monkeypatch, _box(500.), pair=(uncertain, uncertain))
    assert result["sampling"]["clearance"] == "unresolved"
    assert result["sampling"]["gridChangeMm"]["freeboard"] == 0
    assert _quantity(result, "freeboard")["qualified"] is False
    assert explanation in " ".join(result["notes"])
    assert all(explanation in body for body in documents.values())


def test_disagreement_about_floating_reaches_browser_without_nan(recorded, tmp_path, monkeypatch):
    sinking = replace(recorded, floats=False, waterline_mm=float("nan"),
                      freeboard_mm=float("nan"), draft_mm=float("nan"),
                      horizontal_offset_mm=float("nan"))
    result, documents = _run(tmp_path, monkeypatch, _box(500.), pair=(sinking, recorded))
    assert result["sampling"]["clearance"] == "unresolved"
    assert result["sampling"]["grids"][0]["waterlineMm"] is None
    assert result["sampling"]["gridChangeMm"]["freeboard"] is None
    offset = _quantity(result, "horizontal offset, centre of buoyancy to centre of mass")
    assert offset["uncertainty"] is None
    assert offset["qualified"] is False
    assert all("Horizontal-offset grid comparison is unavailable" in body for body in documents.values())
