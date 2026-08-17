"""M1 backend: project CRUD over REST + the live edit loop over WebSocket."""

from fastapi.testclient import TestClient

from softcad.api.app import app
from softcad.api.store import store


def _fresh_store(tmp_path, monkeypatch):
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr("softcad.api.routes.store", fresh)
    monkeypatch.setattr("softcad.api.ws.store", fresh)
    return fresh


def test_create_list_get_project(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    resp = client.post("/projects", json={"name": "my finger"})
    assert resp.status_code == 200
    project = resp.json()
    assert project["name"] == "my finger"

    resp = client.get("/projects")
    ids = [p["id"] for p in resp.json()]
    assert project["id"] in ids

    resp = client.get(f"/projects/{project['id']}")
    assert resp.status_code == 200
    assert resp.json()["nodes"] == []


def test_seeded_project_has_gripper_finger_nodes(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    resp = client.post("/projects", json={"name": "finger", "seed": "gripper_finger"})
    project = resp.json()
    resp = client.get(f"/projects/{project['id']}")
    node_types = {n["type"] for n in resp.json()["nodes"]}
    assert node_types == {"Box", "SketchExtrude", "SmoothUnion"}


def test_materials_endpoint_lists_presets_softest_first(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    materials = client.get("/materials").json()
    keys = [m["key"] for m in materials]
    assert "ecoflex_00_30" in keys and "pla" in keys
    moduli = [m["E"] for m in materials]
    assert moduli == sorted(moduli)


def test_ws_streams_stiffness_only_when_material_is_authored(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    plain = client.post("/projects", json={"name": "plain", "seed": "gripper_finger"}).json()
    with client.websocket_connect(f"/ws/{plain['id']}") as ws:
        ws.receive_json()  # document
        mesh = ws.receive_json()
        assert mesh["stiffness"] == []

    graded = client.post("/projects", json={"name": "graded", "seed": "graded_finger"}).json()
    with client.websocket_connect(f"/ws/{graded['id']}") as ws:
        ws.receive_json()  # document
        mesh = ws.receive_json()
        assert len(mesh["stiffness"]) == len(mesh["vertices"]) // 3
        assert all(0.0 <= s <= 1.0 for s in mesh["stiffness"])
        # a graded part must actually span a range of stiffness, not be flat
        assert max(mesh["stiffness"]) - min(mesh["stiffness"]) > 0.1


def test_solve_requires_an_anchor(tmp_path, monkeypatch):
    """An unanchored body just accelerates as a rigid body, so its
    'deflection' is meaningless — refuse rather than return a number."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    project = client.post("/projects", json={"name": "loose", "seed": "graded_finger"}).json()
    with client.websocket_connect(f"/ws/{project['id']}") as ws:
        ws.receive_json()  # document
        ws.receive_json()  # mesh
        ws.send_json({"type": "solve"})
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "FixedSupport" in msg["message"]


def test_solve_streams_a_deformed_surface(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    project = client.post("/projects", json={"name": "loaded", "seed": "loaded_finger"}).json()
    with client.websocket_connect(f"/ws/{project['id']}") as ws:
        doc = ws.receive_json()
        assert {"FixedSupport", "AppliedLoad"} <= {n["type"] for n in doc["nodes"]}
        ws.receive_json()  # mesh

        ws.send_json({"type": "solve", "quality": "preview", "resolution": 6, "max_steps": 12})
        started = ws.receive_json()
        assert started["type"] == "solve_started"

        result = ws.receive_json()
        assert result["type"] == "solve"
        assert len(result["vertices"]) > 0
        assert len(result["faces"]) > 0
        assert len(result["displacement"]) == len(result["vertices"]) // 3
        assert result["maxDisplacement"] > 0
        assert all(0.0 <= d <= 1.0 for d in result["displacementNormalized"])
        assert all(f < len(result["vertices"]) // 3 for f in result["faces"])


def test_ws_live_edit_loop_streams_mesh_and_persists_on_commit(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    project = client.post("/projects", json={"name": "finger", "seed": "gripper_finger"}).json()

    with client.websocket_connect(f"/ws/{project['id']}") as ws:
        doc_msg = ws.receive_json()
        assert doc_msg["type"] == "document"
        mesh_msg = ws.receive_json()
        assert mesh_msg["type"] == "mesh"
        assert len(mesh_msg["vertices"]) > 0
        assert len(mesh_msg["faces"]) > 0

        smooth_union_id = next(n["id"] for n in doc_msg["nodes"] if n["type"] == "SmoothUnion")

        # mid-drag: not committed, shouldn't persist to disk
        ws.send_json({"type": "set_param", "node_id": smooth_union_id, "key": "k", "value": 0.5, "commit": False})
        mesh_msg = ws.receive_json()
        assert mesh_msg["type"] == "mesh"

        on_disk = (tmp_path / f"{project['id']}.json").read_text()
        assert '"k": 3.0' in on_disk

        # drag released: commits
        ws.send_json({"type": "set_param", "node_id": smooth_union_id, "key": "k", "value": 0.5, "commit": True})
        ws.receive_json()

        on_disk = (tmp_path / f"{project['id']}.json").read_text()
        assert '"k": 0.5' in on_disk

        ws.send_json({"type": "undo"})
        doc_msg = ws.receive_json()
        assert doc_msg["type"] == "document"
        ws.receive_json()  # mesh
        undone = next(n for n in doc_msg["nodes"] if n["id"] == smooth_union_id)
        assert undone["params"]["k"] == 3.0
