"""Explicit-center scalar regressions; no automatic bounds, meshes or solves."""

import numpy as np
import pytest

from softcad.fab.shrinkage import compensate, compensation, cure
from softcad.fields.primitives import sphere
from softcad.fields.ops import offset
from softcad.fields.transform import scale, translate
from softcad.materials.field import MaterialField
from softcad.materials.model import Material


@pytest.mark.parametrize("kind,fraction", [("linear", .01), ("volumetric", .03)])
@pytest.mark.parametrize("operation", ["compensate", "cure"])
def test_distant_explicit_center_preserves_resolved_sphere_occupancy(kind, fraction, operation):
    about = np.asarray([1e8, -2e8, 0.])
    factors = compensation(fraction, kind)
    factor = factors.factor if operation == "compensate" else 1-factors.linear
    center = about*(1-factor)
    # Desired source points, then the actual representable world points.
    source = np.asarray([[4., 0, 0], [7., 0, 0], [9., 0, 0], [0, 9., 0]])
    world = (source*factor + center).astype(np.float32)
    ideal_source = (world.astype(np.float64)-center)/factor
    expected = (np.linalg.norm(ideal_source, axis=1)-8)*factor-.2
    transform = compensate if operation == "compensate" else cure
    actual = np.asarray(offset(transform(sphere(8), fraction, kind, about=about), .2)(world))
    assert np.array_equal(actual < 0, expected < 0), (actual, expected)
    assert actual == pytest.approx(expected, abs=.15), (actual, expected)
    # Show these points remain separated on the final float32 world grid.
    assert np.max(np.abs(np.spacing(world))) <= .25


def test_audited_saved_offset_counterexample_is_outside_not_inside():
    world = np.asarray([[-1010087., 0, 0]], dtype=np.float32)
    factor = 1/.99
    expected = ((world[0, 0]-1e8*(1-factor))/factor-8)*factor-.2
    actual = float(offset(compensate(sphere(8), .01, "linear", about=[1e8, 0, 0]), .2)(world)[0])
    assert expected > 5.7 and actual > 5.7
    assert actual == pytest.approx(expected, abs=.07)


def test_material_coordinates_and_authored_bounds_follow_stable_affine_geometry():
    import jax.numpy as jnp

    palette = [Material("low", 100., .3, 1000.), Material("high", 200., .3, 1000.)]
    material = MaterialField(palette, lambda p: jnp.stack([1-p[..., 0]/20, p[..., 0]/20], axis=-1))
    source = sphere(8).with_material(material)
    factor, about = 1/.99, np.asarray([1e8, 0., 0.])
    center = about*(1-factor)
    transformed = compensate(source, .01, "linear", about=about)
    world = np.asarray([center + [4*factor, 0, 0]], dtype=np.float32)
    expected_x = (world[0, 0]-center[0])/factor
    assert float(transformed.material.youngs_modulus(world)[0]) == pytest.approx(100+5*expected_x, abs=.4)
    assert np.asarray(transformed.authored_domain.bounds()) == pytest.approx(
        np.asarray([center-8*factor, center+8*factor]), abs=.07)


@pytest.mark.parametrize("operation", [compensate, cure])
def test_zero_explicit_transform_preserves_small_geometry_even_with_remote_center(operation):
    source = sphere(.125)
    probes = np.asarray([[0., 0, 0], [.12, 0, 0], [.13, 0, 0]], dtype=np.float32)
    result = operation(source, 0, "linear", about=[1e8, 0, 0])
    assert np.array_equal(np.asarray(result(probes)), np.asarray(source(probes)))


def test_ordinary_explicit_center_agrees_with_legacy_composition_within_float32_resolution():
    source = sphere(8, center=[12, -7, 5])
    about, factor = np.asarray([2., -3, 1]), 1/.97
    points = np.asarray([[20., -7, 5], [12., -7, 5], [2., -3, 1], [0., 0, 0]], dtype=np.float32)
    legacy = translate(scale(translate(source, -about), factor), about)
    stable = compensate(source, .03, "linear", about=about)
    assert np.asarray(stable(points)) == pytest.approx(np.asarray(legacy(points)), abs=3e-6)


def test_saved_recipe_http_uses_stable_remote_center_without_mutating_source(mold_project, monkeypatch):
    import io
    import json
    import zipfile
    from fastapi.testclient import TestClient
    from softcad.api import export
    from softcad.api.app import app
    from softcad.fab import mold
    from softcad.fab.mold import SeatReport, UndercutReport
    from test_mold_compensation_geometry import _settings

    record, fresh = mold_project
    saved = _settings("linear", .01)
    factor = 1/.99
    center = np.asarray([1e8*(1-factor), 0, 0])
    saved["mold"].update(axis="x", position_mm=float(center[0]), channels=[], cavity_offset_mm=.2)
    saved["mold"]["pins"]["centres_uv_mm"] = []
    saved["mold"]["compensation"]["about_xyz_mm"] = [1e8, 0, 0]
    fresh.set_fabrication_settings(record.id, saved, record.revision_id)
    source = record.document.to_json()
    point = np.asarray([center+[9*factor, 0, 0]], dtype=np.float32)
    monkeypatch.setattr(mold, "_part_bounds", lambda field: (center-8*factor, center+8*factor))
    monkeypatch.setattr(export, "detect_undercuts", lambda *a, **k: UndercutReport(0, np.empty((0, 3)), 0))
    monkeypatch.setattr(export, "seat_reachability", lambda *a, **k: SeatReport())
    # Controlled member bytes carry actual constructed-field evaluations.
    monkeypatch.setattr(export, "_stl_bytes", lambda field, resolution: str(float(field(point)[0])).encode())
    with TestClient(app) as client:
        response = client.post(f"/export/{record.id}/mold-recipe", json={},
                               headers={"X-Design-Revision": record.revision_id})
    assert response.status_code == 200, response.text
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert float(archive.read(f"{record.id}_cavity.stl")) < -.5
    manifest = json.loads(archive.read("manifest.json"))
    assert manifest["saved_recipe"]["compensation"]["about_xyz_mm"] == [1e8, 0, 0]
    assert manifest["revision_id"] == response.headers["X-Design-Revision"] == record.revision_id
    assert record.document.to_json() == source


# Reuse only the real project/store fixture; it does not sample or solve.
from test_mold_recipe_geometry import mold_project
