"""Pin orientation through the export builder, plus a separate real ZIP check.

Scalar checks deliberately replace meshing and sampled diagnostics. The slow
case uses actual STL extraction and independently checks exported occupancy.
Neither test establishes fabrication fit or physical mold release.
"""

import asyncio
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import batches, export, routes, store as storage, ws
from softcad.api.app import app
from softcad.fab.mold import SeatReport, UndercutReport
from softcad.tree import Document
from softcad.tree.nodes import SphereNode


def _recipe(axis="z", plane=0):
    return {"axis": axis, "position_mm": plane, "wall_mm": 6,
            "cavity_offset_mm": 0, "resolution": 48, "seat_clearance_mm": .15,
            "pins": {"centres_uv_mm": [[11, 0]], "radius_mm": 2,
                     "height_mm": 8, "clearance_mm": .15}}


@pytest.fixture
def mold_project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws, batches):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    document.add(SphereNode(id="sphere", params={"radius": 8}))
    record = fresh.create("Pin geometry", document)
    return record, fresh


def _zip(response):
    async def consume():
        return b"".join([chunk async for chunk in response.body_iterator])

    archive = zipfile.ZipFile(io.BytesIO(asyncio.run(consume())))
    return archive, json.loads(archive.read("manifest.json"))


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("plane", [0, 1.5])
@pytest.mark.parametrize("source", ["saved", "request"])
def test_pin_and_socket_geometry_uses_requested_axis_and_plane(mold_project, monkeypatch, axis, plane, source):
    record, fresh = mold_project
    recipe = _recipe(axis, plane)
    fresh.set_fabrication_settings(record.id, {"schema_version": 2, "mold": recipe}, record.revision_id)
    fields = []

    def capture(field, resolution):
        assert resolution == (48, 48, 48)
        fields.append(field)
        return b"captured nominal field"

    monkeypatch.setattr(export, "_stl_bytes", capture)
    monkeypatch.setattr(export, "detect_undercuts", lambda *a, **k: UndercutReport(0, np.empty((0, 3)), 0))
    monkeypatch.setattr(export, "seat_reachability", lambda *a, **k: SeatReport())
    normal = "xyz".index(axis)
    in_plane = [index for index in range(3) if index != normal]
    center = np.zeros(3)
    center[normal] = plane
    center[in_plane[0]] = 11
    if source == "saved":
        response = export._build_saved_mold(record.id)
    else:
        response = export._build_mold(record.id, export.MoldRequest(
            axis=axis, value=plane, wall=6, shrink=0, resolution=48,
            pin_positions=[tuple(center)], pin_radius=2, pin_height=8, pin_clearance=.15))
    assert len(fields) == 2
    core, cavity = fields
    proud = center.copy()
    proud[normal] += 3
    annulus = proud.copy()
    annulus[in_plane[1]] += 2.05
    outside_socket = proud.copy()
    outside_socket[in_plane[1]] += 2.3
    probes = np.asarray([proud, annulus, outside_socket], dtype=np.float32)
    core_values = np.asarray(core(probes))
    cavity_values = np.asarray(cavity(probes))
    # The first point is three mm from a wrongly z-oriented x/y pin's
    # axis, exceeding its two-mm radius. These checks catch adapter omission.
    assert core_values[0] < -.5, core_values
    assert core_values[1] > 0, core_values
    assert cavity_values[0] > .5, cavity_values
    assert cavity_values[1] > 0, cavity_values
    assert cavity_values[2] < 0, cavity_values
    _, manifest = _zip(response)
    assert manifest["recipe_source"] == source
    assert manifest["effective_recipe"]["pins"]["centres_xyz_mm"] == [center.tolist()]
    assert manifest["effective_recipe"]["axis"] == axis
    assert manifest["effective_recipe"]["position_mm"] == plane


@pytest.mark.parametrize("fraction", [0, .005, .25])
def test_undercut_summary_preserves_flag_but_never_claims_release(fraction):
    report = UndercutReport(fraction, np.empty((0, 3)), .75)
    assert report.is_moldable is (fraction < .01)
    summary = report.summary()
    assert "physical release and complete coverage remain unknown" in summary
    assert "Sampling may be empty" in summary
    assert "not a surface-area fraction or measured obstruction depth" in summary
    assert "normal/grid-spacing indicator 0.75 mm" in summary


def _inside_by_solid_angle(mesh, point):
    """Independent triangle winding test; no optional spatial-index dependency."""
    a, b, c = np.asarray(mesh.triangles, dtype=np.float64).transpose(1, 0, 2) - point
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc
                   + np.einsum("ij,ij->i", b, c) * la
                   + np.einsum("ij,ij->i", c, a) * lb)
    winding = np.sum(2 * np.arctan2(numerator, denominator)) / (4 * np.pi)
    return bool(abs(winding) > .5)


@pytest.mark.slow
def test_saved_recipe_real_zip_preserves_half_geometry_and_member_hashes(mold_project):
    import trimesh

    record, fresh = mold_project
    fresh.set_fabrication_settings(record.id, {"schema_version": 2, "mold": _recipe()}, record.revision_id)
    admitted = (record.revision_id, record.revision, record.active_variant_id)
    with TestClient(app) as client:
        response = client.post(f"/export/{record.id}/mold-recipe", json={},
                               headers={"X-Design-Revision": record.revision_id})
    assert response.status_code == 200, response.text
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    manifest = json.loads(archive.read("manifest.json"))
    assert (manifest["revision_id"], manifest["project_revision"], manifest["active_variant_id"]) == admitted
    assert response.headers["X-Design-Revision"] == admitted[0]
    assert set(archive.namelist()) == {f"{record.id}_core.stl", f"{record.id}_cavity.stl", "undercut_report.txt", "manifest.json"}
    for member in manifest["members"]:
        actual = archive.read(member["name"])
        assert member["size_bytes"] == len(actual)
        assert member["sha256"] == hashlib.sha256(actual).hexdigest()
    meshes = [trimesh.load(io.BytesIO(archive.read(f"{record.id}_{name}.stl")), file_type="stl")
              for name in ("core", "cavity")]
    core, cavity = meshes
    assert all(mesh.is_watertight for mesh in meshes)
    # Bounds are extraction evidence with an explicit tolerance, not exact
    # manufacturing dimensions. The authored sphere plus wall is +/-14 mm.
    assert np.allclose(core.bounds, [[-14, -14, -14], [14, 14, 4]], atol=.7)
    assert np.allclose(cavity.bounds, [[-14, -14, 0], [14, 14, 14]], atol=.7)
    assert _inside_by_solid_angle(core, [11, 0, 3])
    assert not _inside_by_solid_angle(cavity, [11, 0, 3])
    assert not _inside_by_solid_angle(core, [11, 3, 3])
    assert _inside_by_solid_angle(cavity, [11, 3, 3])
    assert _inside_by_solid_angle(core, [11, 0, -3])
    assert not _inside_by_solid_angle(core, [0, 0, -3])
    assert not _inside_by_solid_angle(cavity, [0, 0, 3])
    assert manifest["qualification"] == {"certifiable": False, "physical_release": "unknown", "physical_fit": "unknown"}
