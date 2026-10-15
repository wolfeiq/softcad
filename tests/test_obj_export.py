"""OBJ serialization uses independent parsing; protocol fixtures use fixed meshes."""
import hashlib
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from softcad.api import export, routes, store as storage, ws
from softcad.api.app import app
from softcad.mesh.obj import geometry_obj
from softcad.tree import Document
from softcad.tree.nodes import BoxNode
from test_mold_recipe_workflow import command, receive, reply


def two_shells():
    first = trimesh.creation.box(extents=[2.5, 4.25, 6.125])
    first.apply_translation([10.125, -3.75, 2.5])
    second = first.copy()
    second.apply_translation([20, 0, 0])
    return trimesh.util.concatenate([first, second])


def parse(data):
    text = data.decode("ascii")
    vertices = np.asarray([[float(v) for v in line.split()[1:]] for line in text.splitlines() if line.startswith("v ")])
    faces = np.asarray([[int(v) - 1 for v in line.split()[1:]] for line in text.splitlines() if line.startswith("f ")])
    meta = json.loads(next(line.removeprefix("# softcad_provenance ") for line in text.splitlines()
                           if line.startswith("# softcad_provenance ")))
    return vertices, faces, meta


def test_geometry_obj_roundtrips_two_shells_without_material_or_name_directives():
    mesh = two_shells()
    mesh.metadata["name"] = "bad\nf 999 998 997\nmtllib external.mtl"
    mesh.visual.vertex_colors = [10, 20, 30, 255]
    supplied = {"note": "bad\nv 0 0 0\nUnicode \u2028 \u96ea"}
    data = geometry_obj(mesh, supplied)
    vertices, faces, meta = parse(data)
    np.testing.assert_array_equal(vertices, mesh.vertices)
    np.testing.assert_array_equal(faces, mesh.faces)
    assert meta == supplied
    assert all(line.startswith(("#", "v ", "f ")) for line in data.decode().splitlines())
    loaded = trimesh.load(io.BytesIO(data), file_type="obj", force="mesh", process=False)
    np.testing.assert_allclose(loaded.bounds, mesh.bounds, rtol=0, atol=1e-14)
    assert len(loaded.split(only_watertight=False)) == 2
    assert loaded.is_watertight


def test_obj_decimal_precision_does_not_collapse_tiny_distinct_coordinates():
    mesh = SimpleNamespace(vertices=np.array([[1e-30, 0, 0], [2e-30, 0, 0], [1e-30, 3e-30, 0]]),
                           faces=np.array([[0, 1, 2]]))
    vertices, faces, _ = parse(geometry_obj(mesh, {}))
    np.testing.assert_array_equal(vertices, mesh.vertices)
    np.testing.assert_array_equal(faces, mesh.faces)


@pytest.mark.parametrize("vertices,faces", [
    ([], []), ([[0, 0, float("nan")]], [[0, 0, 0]]),
    ([[0, 0, 0]], []), ([[0, 0, 0]], [[0, 1, 0]]),
    ([[0, 0, 0]], [[-1, 0, 0]]), ([[0, 0, 0]], [[0., 0., 0.]]),
    ([[0, 0, 0]], [[0, 0]]),
])
def test_invalid_geometry_cannot_be_serialized(vertices, faces):
    with pytest.raises(ValueError):
        geometry_obj(SimpleNamespace(vertices=np.asarray(vertices), faces=np.asarray(faces)), {})


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    document.add(BoxNode(id="box", params={"size": [2.5, 4.25, 6.125]}))
    record = fresh.create("OBJ\ncomment injection", document)
    mesh = two_shells()
    monkeypatch.setattr(export, "marching_cubes", lambda *args, **kwargs: mesh.copy())
    # Compilation is exercised, but no field evaluations or grid kernels run.
    async def send_mesh(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})
    monkeypatch.setattr(ws, "_send_mesh", send_mesh)
    monkeypatch.setattr(ws, "_node_notes", lambda record: {})
    with TestClient(app) as client:
        yield client, record, fresh, mesh


def download(client, record, **headers):
    return client.get(f"/export/{record.id}/obj", headers={
        "X-Design-Revision": record.revision_id, "X-Project-Revision": str(record.revision), **headers})


def test_http_obj_preserves_nominal_geometry_and_admitted_identity(project):
    client, record, _, mesh = project
    record.last_solve = SimpleNamespace(vertices=np.full((8, 3), 99999.))
    response = download(client, record)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("model/obj")
    assert response.headers["content-disposition"].endswith(f'{record.id}.obj"')
    vertices, faces, meta = parse(response.content)
    assert len(vertices) == len(mesh.vertices) and len(faces) == len(mesh.faces)
    np.testing.assert_allclose(np.sort(vertices, axis=0), np.sort(mesh.vertices, axis=0), atol=1e-14)
    assert meta["configuration"] == "nominal" and meta["units"] == "mm" and meta["up_axis"] == "Z"
    assert meta["design_revision_id"] == response.headers["X-Design-Revision"] == record.revision_id
    assert meta["variant_id"] == record.active_variant_id
    source = json.dumps(json.loads(record.document.to_json()), sort_keys=True,
                        separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    assert meta["source_sha256"] == hashlib.sha256(source).hexdigest()
    assert meta["resolution"] == [96, 96, 96]
    assert meta["physical_validation"] == "unknown"


def test_empty_project_and_stale_revision_refuse_export(project):
    client, record, fresh, _ = project
    assert download(client, record, **{"X-Design-Revision": "0" * 32}).status_code == 409
    empty = fresh.create("Empty")
    assert download(client, empty).status_code == 400
    assert client.get("/export/absent/obj").status_code == 404


@pytest.mark.parametrize("stage", ["extraction", "repair"])
def test_nonfinite_or_empty_mesh_refused_at_both_boundaries(project, monkeypatch, stage):
    client, record, _, _ = project
    invalid = SimpleNamespace(vertices=np.array([[float("inf"), 0, 0]]), faces=np.array([[0, 0, 0]]))
    if stage == "extraction":
        monkeypatch.setattr(export, "marching_cubes", lambda *a, **k: invalid)
    else:
        monkeypatch.setattr(export.repair, "clean", lambda mesh: invalid)
    response = download(client, record)
    assert response.status_code == 400
    assert "finite XYZ" in response.text


@pytest.mark.parametrize("action", ["edit", "cancel", "switch"])
def test_obj_snapshot_isolated_and_stale_or_cancelled_result_refused(project, monkeypatch, action):
    client, record, fresh, _ = project
    main = record.active_variant_id
    fresh.create_variant(record.id, "Alternative", "current", record.revision_id)
    admitted = record.revision_id, record.active_variant_id, record.document.to_json()
    entered, release = threading.Event(), threading.Event()
    observed = []
    original = export._build_obj
    def blocked(pid):
        snapshot = export._record(pid)
        observed.append((snapshot.revision_id, snapshot.active_variant_id, snapshot.document.to_json()))
        entered.set()
        assert release.wait(8)
        result = original(pid)
        observed.append((snapshot.revision_id, snapshot.active_variant_id, snapshot.document.to_json()))
        return result
    monkeypatch.setattr(export, "_build_obj", blocked)
    with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
        reply(socket)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(download, client, record)
            try:
                assert entered.wait(5)
                job = receive(socket, "job_state", lambda msg: msg["job"] is not None)["job"]
                assert job["kind"] == "export_obj"
                if action == "cancel":
                    socket.send_json({"type": "cancel", "job_id": job["id"]})
                    receive(socket, "job_state", lambda msg: msg["job"] and msg["job"]["state"] == "cancelling")
                elif action == "edit":
                    command(socket, record, "set_param", node_id="box", key="size", value=[3, 4, 5])
                else:
                    target = next(v for v in fresh.list_variants(record.id)["variants"] if v["id"] == main)
                    command(socket, record, "switch_variant", variant_id=main,
                            expected_target_revision_id=target["head_revision_id"])
                assert download(client, record).status_code == 409
            finally:
                release.set()
            assert pending.result(timeout=5).status_code == 409
        assert observed == [admitted, admitted]


@pytest.mark.slow
def test_real_http_obj_mesh_matches_authored_separated_boxes(tmp_path, monkeypatch):
    from softcad.tree.nodes import LinearPatternNode
    fresh = storage.ProjectStore(tmp_path / "projects")
    monkeypatch.setattr(export, "store", fresh)
    document = Document()
    box = BoxNode(id="box", params={"size": [4, 6, 8]})
    document.add(box)
    document.add(LinearPatternNode(id="copies", inputs=[box], params={"count": 2, "direction": [1, 0, 0], "spacing": 12}))
    record = fresh.create("Real OBJ geometry", document)
    with TestClient(app) as client:
        response = download(client, record)
    assert response.status_code == 200, response.text
    mesh = trimesh.load(io.BytesIO(response.content), file_type="obj", force="mesh", process=True)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert len(mesh.split()) == 2
    np.testing.assert_allclose(mesh.bounds, [[-2, -3, -4], [14, 3, 4]], atol=.3, rtol=0)
