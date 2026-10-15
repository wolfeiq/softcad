"""Analytic point checks plus separate actual mesh acceptance for compensation.

The point check supplies independent sphere bounds and disables samplers/meshing;
the slow case exercises automatic bounds and real STL extraction. Neither is a
measurement of physical curing, fit, channel flow or release.
"""

import io

import numpy as np
import pytest

from softcad.api import export
from softcad.fab import mold
from softcad.fab.mold import SeatReport, UndercutReport

from test_mold_recipe_geometry import mold_project, _recipe, _zip, _inside_by_solid_angle


def _settings(kind="linear", fraction=.03):
    recipe = _recipe(plane=5)
    recipe["cavity_offset_mm"] = .4
    recipe["pins"] = {"centres_uv_mm": [[24, -7]], "radius_mm": .25,
                      "height_mm": 8, "clearance_mm": .05}
    recipe["channels"] = [{"id": "1" * 32, "label": "Manual bore", "role": "vent",
                           "axis": "z", "center_xyz_mm": [25, -7, 5],
                           "radius_mm": .3, "total_length_mm": 40}]
    recipe["compensation"] = {"kind": kind, "shrinkage": fraction, "about_xyz_mm": [2, -3, 1]}
    return {"schema_version": 4, "mold": recipe}


@pytest.mark.parametrize("kind,fraction,factor", [("linear", .03, 1/.97),
                                                ("volumetric", .12, .88 ** (-1/3))])
def test_compensated_cavity_offset_and_fixed_world_pins_channels_at_analytic_points(
        mold_project, monkeypatch, kind, fraction, factor):
    record, fresh = mold_project
    record.document.set_param("sphere", "center", [12, -7, 5])
    saved = _settings(kind, fraction)
    fresh.set_fabrication_settings(record.id, saved, record.revision_id)
    about = np.asarray([2, -3, 1])
    center = about + (np.asarray([12, -7, 5]) - about) * factor
    radius = 8 * factor
    # Fixed analytic support avoids any numerical worker/grid. Automatic
    # bounds are exercised separately by the real-geometry slow test below.
    monkeypatch.setattr(mold, "_part_bounds", lambda field: (center-radius, center+radius))
    fields = []
    monkeypatch.setattr(export, "_stl_bytes", lambda field, resolution: fields.append(field) or b"point check")
    monkeypatch.setattr(export, "detect_undercuts", lambda *a, **k: UndercutReport(0, np.empty((0, 3)), 0))
    monkeypatch.setattr(export, "seat_reachability", lambda *a, **k: SeatReport())
    response = export._build_saved_mold(record.id)
    core, cavity = fields
    # Offset is 0.4 mm AFTER scale. Scaling an already-offset sphere instead
    # would move this boundary by 0.4*(factor-1); probe within that difference.
    surface = center + [radius + .4, 0, 0]
    delta = .003
    probes = np.asarray([surface-[delta, 0, 0], surface+[delta, 0, 0],
                         [24, -7, 8], [24.4, -7, 8],
                         [25, -7, 8], [25.5, -7, 8]], dtype=np.float32)
    upper = np.asarray(cavity(probes))
    lower = np.asarray(core(probes))
    assert upper[0] > 0 and upper[1] < 0, upper
    assert lower[2] < 0 and upper[2] > 0, (lower, upper)
    assert lower[3] > 0 and upper[3] < 0, (lower, upper)
    assert upper[4] > 0 and upper[5] < 0, upper
    _, manifest = _zip(response)
    assert manifest["compensation"]["factor"] == pytest.approx(factor)


@pytest.mark.slow
def test_real_compensated_zip_has_enlarged_cavity_and_regenerated_block(mold_project):
    import trimesh

    record, fresh = mold_project
    saved = _settings("linear", .05)
    saved["mold"].update(position_mm=0, cavity_offset_mm=.2, channels=[], resolution=64)
    saved["mold"]["pins"]["centres_uv_mm"] = []
    saved["mold"]["compensation"]["about_xyz_mm"] = [0, 0, 0]
    fresh.set_fabrication_settings(record.id, saved, record.revision_id)
    archive, manifest = _zip(export._build_saved_mold(record.id))
    meshes = [trimesh.load(io.BytesIO(archive.read(f"{record.id}_{name}.stl")), file_type="stl")
              for name in ("core", "cavity")]
    core, cavity = meshes
    radius = 8/.95
    half_width = radius + 6
    assert all(mesh.is_watertight for mesh in meshes)
    assert np.allclose(core.bounds, [[-half_width]*3, [half_width, half_width, 0]], atol=.5)
    assert np.allclose(cavity.bounds, [[-half_width, -half_width, 0], [half_width]*3], atol=.5)
    # Radius 8.4 lies outside the nominal offset sphere (8.2), but inside
    # the compensated cavity (8/.95 + .2). A radial probe avoids the split.
    point = np.asarray([8.4, 0, 1.])
    assert not _inside_by_solid_angle(cavity, point)
    assert _inside_by_solid_angle(cavity, [9.2, 0, 1.])
    assert manifest["kind"] == "cure_compensated_two_part_mold"
    assert manifest["qualification"]["physical_shrinkage"] == "unknown"
