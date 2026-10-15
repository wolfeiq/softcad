"""Independent void/solid probes for saved channels and a real ZIP acceptance case."""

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


def _channel(axis="z", role="sprue", center=(11, 0, 0), radius=1.5, length=40):
    return {"id": "0123456789abcdef0123456789abcdef", "label": "Manual bore",
            "role": role, "axis": axis, "center_xyz_mm": list(center),
            "radius_mm": radius, "total_length_mm": length}


def _recipe(channels, pins=False):
    return {"axis": "z", "position_mm": 0, "wall_mm": 6,
            "cavity_offset_mm": 0, "resolution": 48, "seat_clearance_mm": .15,
            "pins": {"centres_uv_mm": [[11, 0]] if pins else [], "radius_mm": 2,
                     "height_mm": 8, "clearance_mm": .15}, "channels": channels}


@pytest.fixture
def channel_project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws, batches):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    document.add(SphereNode(id="sphere", params={"radius": 8}))
    return fresh.create("Manual mold channels", document), fresh


def _capture(channel_project, monkeypatch, channels, pins=False):
    record, fresh = channel_project
    fresh.set_fabrication_settings(record.id, {"schema_version": 3, "mold": _recipe(channels, pins)}, record.revision_id)
    fields = []

    def capture(field, resolution):
        assert resolution == (48, 48, 48)
        fields.append(field)
        return b"captured nominal field"

    monkeypatch.setattr(export, "_stl_bytes", capture)
    monkeypatch.setattr(export, "detect_undercuts", lambda *a, **k: UndercutReport(0, np.empty((0, 3)), 0))
    monkeypatch.setattr(export, "seat_reachability", lambda *a, **k: SeatReport())
    response = export._build_saved_mold(record.id)

    async def consume():
        return b"".join([chunk async for chunk in response.body_iterator])

    archive = zipfile.ZipFile(io.BytesIO(asyncio.run(consume())))
    return fields, json.loads(archive.read("manifest.json"))


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("role", ["sprue", "vent"])
def test_saved_channel_opens_both_halves_and_preserves_surrounding_wall(channel_project, monkeypatch, axis, role):
    # x/y bores straddle the parting plane; z runs normally through both halves.
    center = (11, 0, 0) if axis == "z" else (0, 0, 0)
    channel = _channel(axis, role, center)
    (core, cavity), manifest = _capture(channel_project, monkeypatch, [channel])
    if axis == "x":
        holes = [[12, 0, -.5], [12, 0, .5], [-12, 0, -.5], [-12, 0, .5]]
        walls = [[12, 3, -.5], [12, 3, .5]]
    elif axis == "y":
        holes = [[0, 12, -.5], [0, 12, .5], [0, -12, -.5], [0, -12, .5]]
        walls = [[3, 12, -.5], [3, 12, .5]]
    else:
        holes = [[11, 0, -12], [11, 0, 12]]
        walls = [[11, 3, -12], [11, 3, 12]]
    for point in holes:
        field = core if point[2] < 0 else cavity
        assert float(field(np.asarray([point], dtype=np.float32))[0]) > .5
    assert float(core(np.asarray([walls[0]], dtype=np.float32))[0]) < -.25
    assert float(cavity(np.asarray([walls[1]], dtype=np.float32))[0]) < -.25
    assert manifest["schema_version"] == 2
    assert manifest["effective_recipe"]["channels"] == [channel]


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_channel_uses_its_own_axis_center_and_total_length(channel_project, monkeypatch, axis):
    center = np.array([11., 0., -3.])
    channel = _channel(axis=axis, center=center, radius=.8, length=4)
    (core, _), _manifest = _capture(channel_project, monkeypatch, [channel])
    inner = center.copy()
    inner["xyz".index(axis)] += 1.5
    probes = [center, inner]
    for sign in (-1, 1):
        point = center.copy()
        point["xyz".index(axis)] += sign * 2.5
        probes.append(point)
    values = np.asarray(core(np.asarray(probes, dtype=np.float32)))
    assert values[0] > .5
    assert values[1] > .25, "the bore follows its own axis, independently of the parting normal"
    assert np.all(values[2:] < -.25), "full length 4 must end two mm from its center"


def test_channel_subtraction_happens_after_registration_pin_addition(channel_project, monkeypatch):
    (core, _), _manifest = _capture(channel_project, monkeypatch,
                                  [_channel(radius=.75)], pins=True)
    values = np.asarray(core(np.asarray([[11, 0, 3], [12.5, 0, 3]], dtype=np.float32)))
    assert values[0] > .5, "the declared bore must also cut any overlapping pin"
    assert values[1] < -.25, "surrounding pin material remains"


def test_multiple_roles_union_all_declared_bores(channel_project, monkeypatch):
    first = _channel()
    second = _channel(role="vent", center=(-11, 0, 0))
    second["id"] = "fedcba9876543210fedcba9876543210"
    (core, cavity), _manifest = _capture(channel_project, monkeypatch, [first, second])
    for field, z in ((core, -3), (cavity, 3)):
        values = np.asarray(field(np.asarray([[11, 0, z], [-11, 0, z], [0, 11, z]], dtype=np.float32)))
        assert np.all(values[:2] > .5), "neither declared bore may be dropped"
        assert values[2] < -.25


def _inside_by_solid_angle(mesh, point):
    a, b, c = np.asarray(mesh.triangles, dtype=np.float64).transpose(1, 0, 2) - point
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc
                   + np.einsum("ij,ij->i", b, c) * la
                   + np.einsum("ij,ij->i", c, a) * lb)
    return bool(abs(np.sum(2 * np.arctan2(numerator, denominator)) / (4 * np.pi)) > .5)


@pytest.mark.slow
def test_real_saved_channel_zip_contains_open_bores_and_exact_member_hashes(channel_project):
    import trimesh

    record, fresh = channel_project
    channel = _channel(role="vent")
    fresh.set_fabrication_settings(record.id, {"schema_version": 3, "mold": _recipe([channel])}, record.revision_id)
    admitted = (record.revision_id, record.revision, record.active_variant_id)
    with TestClient(app) as client:
        response = client.post(f"/export/{record.id}/mold-recipe", json={},
                               headers={"X-Design-Revision": record.revision_id})
    assert response.status_code == 200, response.text
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    manifest = json.loads(archive.read("manifest.json"))
    assert manifest["schema_version"] == 2
    assert (manifest["revision_id"], manifest["project_revision"], manifest["active_variant_id"]) == admitted
    assert manifest["effective_recipe"]["channels"] == [channel]
    for member in manifest["members"]:
        data = archive.read(member["name"])
        assert member["size_bytes"] == len(data)
        assert member["sha256"] == hashlib.sha256(data).hexdigest()
    for name, z in (("core", -10), ("cavity", 10)):
        mesh = trimesh.load(io.BytesIO(archive.read(f"{record.id}_{name}.stl")), file_type="stl")
        assert mesh.is_watertight
        assert not _inside_by_solid_angle(mesh, [11, 0, z])
        assert _inside_by_solid_angle(mesh, [11, 3, z])
    assert manifest["qualification"]["certifiable"] is False
    assert manifest["qualification"]["physical_release"] == "unknown"
    assert manifest["qualification"]["physical_fit"] == "unknown"
    assert all(manifest["qualification"][key] == "unknown"
               for key in ("channel_connectivity", "channel_flow", "channel_sizing"))
