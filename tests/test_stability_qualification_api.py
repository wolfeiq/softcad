"""Independent hydrostatic answers and their scope survive wire and reports."""

import json
import math

import pytest
from fastapi.testclient import TestClient

import softcad as sc
from softcad.api import export, routes, store as storage, ws
from softcad.api.app import app
from softcad.fields.core import Field
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.tree.document import Document


def _material(rho):
    return mfield.uniform(Material(name="stability reference", E=2e5, nu=.45, rho=rho))


def _run(tmp_path, monkeypatch, part, *, water="fresh", flooded=False):
    fresh = storage.ProjectStore(tmp_path)
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    monkeypatch.setattr(ws, "LIVE_RESOLUTION", (12, 12, 12))
    monkeypatch.setattr(Document, "compile", lambda self: part)

    def invalid_constant(value):
        raise AssertionError(f"non-JSON number on wire: {value}")

    with TestClient(app) as client:
        pid = client.post("/projects", json={"name": "stability scope"}).json()["id"]
        with client.websocket_connect(f"/ws/{pid}") as socket:
            socket.receive_json()
            socket.receive_json()
            socket.send_json({"type": "run_analysis", "kind": "waterline",
                              "request_id": "stability", "params": {
                                  "resolutions": [32, 48], "water": water,
                                  "cavities_flooded": flooded}})
            while True:
                result = json.loads(socket.receive_text(), parse_constant=invalid_constant)
                if result["type"] != "analysis_progress":
                    break
            assert result["type"] == "analysis", result
            reports = []
            for fmt in ("html", "md"):
                report = client.get(f"/export/{pid}/report.{fmt}?kind=waterline")
                assert report.status_code == 200, report.text
                reports.append(report.text)
            return result, reports


def _gm(result):
    return next(q for q in result["quantities"] if q["name"] == "metacentric height GM")


@pytest.mark.parametrize("rho", [250., 350., 450.])
@pytest.mark.parametrize("water,rho_water", [("fresh", 998.2), ("sea", 1025.)])
def test_v_hull_signed_gm_is_qualified_only_for_the_supported_model(
        tmp_path, monkeypatch, rho, water, rho_water):
    # Below the diamond's chine, submerged cross-section is a triangle:
    # A=d^2, KB=-h+2d/3, BM=2d/3, and KG=0.
    part = sc.rotate(sc.box((100., 40., 40.)), "x", 45.).with_material(_material(rho))
    depth = 40. / math.sqrt(2.) * math.sqrt(2. * rho / rho_water)
    expected = -40. / math.sqrt(2.) + 4. * depth / 3.
    result, reports = _run(tmp_path, monkeypatch, part, water=water)
    gm = _gm(result)
    assert gm["value"] == pytest.approx(expected, abs=2e-5)
    assert gm["trustworthy"] is True
    assert gm["uncertainty"] is None
    stability = result["stability"]
    assert stability["method"] == "polyhedral_uniform"
    assert stability["magnitudeQualified"] is True
    assert stability["physicalCapsizeValidated"] is False
    assert result["certifiable"] is False
    assert stability["modelWaterlineMm"] == pytest.approx(depth - 40. / math.sqrt(2.), abs=2e-5)
    terms = stability["terms"]
    assert terms["displacementMm3"] == pytest.approx(160000. * rho / rho_water, rel=2e-6)
    assert terms["kbMm"] == pytest.approx(-40. / math.sqrt(2.) + 2. * depth / 3., abs=2e-5)
    assert terms["bmMm"] == pytest.approx(2. * depth / 3., abs=2e-5)
    assert terms["kgMm"] == pytest.approx(0., abs=2e-5)
    assert terms["iMinMm4"] == pytest.approx(100. * (2. * depth) ** 3 / 12., rel=2e-6)
    for report in reports:
        assert "qualified for the supported rigid model" in report
        assert "Physical capsize resistance has not been validated" in report
        assert "Supported-model waterline for GM" in report
        assert "separately from the sampled waterline" in report
        assert "not a total uncertainty" in report


def test_matching_grids_and_legacy_guard_cannot_qualify_an_unknown_field(tmp_path, monkeypatch):
    box = sc.box((60., 60., 12.)).with_material(_material(500.))
    # Identical sampled geometry, but no authored-domain contract survives an
    # arbitrary callable. A passing legacy guard cannot supply that evidence.
    unknown = Field(lambda points: box(points), material=box.material)
    result, reports = _run(tmp_path, monkeypatch, unknown)
    gm = _gm(result)
    assert gm["value"] > 0
    assert gm["trustworthy"] is False
    assert gm["uncertainty"] is None
    stability = result["stability"]
    assert stability["legacyGuardPassed"] is True
    assert stability["sampledSign"] == "positive"
    assert stability["magnitudeQualified"] is False
    assert stability["physicalCapsizeValidated"] is False
    assert stability["modelWaterlineMm"] is None
    assert stability["method"] == "sampled_field"
    for report in reports:
        assert "sampled GM magnitude remains unverified" in report
        assert "Observed GM range" in report
        assert "UNVERIFIED" in report


@pytest.mark.parametrize("rho", [505., 506.])
def test_narrow_stalk_wrong_magnitude_remains_unqualified(tmp_path, monkeypatch, rho):
    lower = sc.box((30., 30., 10.), center=(0., 0., -20.))
    upper = sc.box((30., 30., 10.), center=(0., 0., 20.))
    part = (lower | upper | sc.cylinder(1.5, 30.)).with_material(_material(rho))
    result, reports = _run(tmp_path, monkeypatch, part)
    # Independent slab integration at fresh-water density. Required volume
    # passes the stalk top and enters the upper box, whose waterplane is 900.
    stalk_volume = math.pi * 1.5 ** 2 * 30.
    required = (18000. + stalk_volume) * rho / 998.2
    upper_depth = (required - 9000. - stalk_volume) / 900.
    assert upper_depth > 0
    kb = (-20. * 9000. + 900. * upper_depth * (15. + upper_depth / 2.)) / required
    exact_gm = kb + (30. ** 4 / 12.) / required
    gm = _gm(result)
    assert abs(gm["value"] - exact_gm) > 5., "fixture must expose the old wrong-section result"
    assert gm["trustworthy"] is False
    assert result["stability"]["magnitudeQualified"] is False
    assert result["stability"]["legacyGuardPassed"] is False
    assert result["stability"]["physicalCapsizeValidated"] is False
    for report in reports:
        assert "unqualified sampled field" in report
        assert "not physical validation" in report


@pytest.mark.parametrize("flooded", [False, True])
def test_cavity_readings_remain_available_without_polyhedral_solid_qualification(
        tmp_path, monkeypatch, flooded):
    shell = (sc.box((40., 40., 40.)) - sc.box((30., 30., 30.))).with_material(_material(500.))
    result, reports = _run(tmp_path, monkeypatch, shell, flooded=flooded)
    assert result["stability"]["method"] == "sampled_field"
    assert result["stability"]["magnitudeQualified"] is False
    assert result["stability"]["physicalCapsizeValidated"] is False
    assert _gm(result)["trustworthy"] is False
    assert all(("FLOODED" if flooded else "SEALED") in report for report in reports)
