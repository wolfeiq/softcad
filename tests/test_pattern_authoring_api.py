"""Pattern editing/picking/persistence over real routes, without meshing or solves."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import export, routes, store as storage, ws
from softcad.api.app import app
from softcad.tree import Document
from softcad.tree.nodes import MaterialGradientNode, SphereNode


PARAMS = {
    "LinearPattern": {"count": 3, "spacing": 10, "direction": [1, 0, 0]},
    "CircularPattern": {"count": 4, "center": [0, 0, 0], "axis": "z"},
}
CENTERS = np.array([[10, 0, 0], [20, 0, 0], [30, 0, 0]], dtype=float)


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    source = SphereNode(id="source", name="Source bead", params={"radius": 1, "center": [10, 0, 0]})
    document.add(source)
    document.add(MaterialGradientNode(id="graded", params={
        "from_preset": "ecoflex_00_30", "to_preset": "dragon_skin_10",
        "start": 9, "end": 11, "axis": "x", "mixing": "reuss",
    }, inputs=[source]))
    document.add(SphereNode(id="inactive", params={"radius": 100}), set_root=False)
    record = fresh.create("Pattern authoring fixture", document)

    async def mesh(socket, record):
        samples = np.asarray(record.document.compile()(CENTERS)).tolist()
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": [],
                                "samples": samples})

    monkeypatch.setattr(ws, "_send_mesh", mesh)
    monkeypatch.setattr(ws, "_node_notes", lambda record: {})
    with TestClient(app) as client:
        yield client, record, fresh


def receive(socket, kind):
    for _ in range(40):
        message = socket.receive_json()
        if message["type"] == kind:
            return message
        if kind == "error":
            assert message["type"] not in {"document", "mesh"}, message
        assert message["type"] != "error", message
    raise AssertionError(f"no {kind} reply")


def reply(socket):
    document, mesh = receive(socket, "document"), receive(socket, "mesh")
    assert document["revision_id"] == mesh["revision_id"]
    return document, mesh


def command(socket, record, kind, **values):
    socket.send_json({"type": kind, "request_id": kind,
                      "expected_variant_activation_id": record.variant_activation_id, **values})
    return reply(socket)


def add_pattern(socket, record, kind="LinearPattern", source="graded", **overrides):
    payload, mesh = command(socket, record, "add_node", node_type=kind,
                            params={**PARAMS[kind], **overrides}, input_ids=[source])
    return payload["root"], mesh


def pick(client, record, point, **extra):
    response = client.post(f"/projects/{record.id}/pick", json={
        "point": list(point), "expected_revision_id": record.revision_id, **extra,
    })
    assert response.status_code == 200, response.text
    assert response.json()["revision_id"] == record.revision_id
    return response.json()


@pytest.mark.parametrize("kind", PARAMS)
def test_pattern_wire_edit_history_variants_checkpoints_and_restart(project, kind):
    client, record, fresh = project
    main = record.active_variant_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        node_id, _ = add_pattern(socket, record, kind)
        saved = fresh.save_revision(record.id, "Original repetitions", record.revision_id)
        command(socket, record, "set_param", node_id=node_id, key="count", value=2)
        command(socket, record, "undo")
        assert record.document.get_node(node_id).params["count"] == PARAMS[kind]["count"]
        command(socket, record, "redo")
        command(socket, record, "create_variant", name="Single copy", source="current",
                expected_revision_id=record.revision_id)
        alternative = record.active_variant_id
        command(socket, record, "set_param", node_id=node_id, key="count", value=1)
        target = next(item for item in fresh.list_variants(record.id)["variants"] if item["id"] == main)
        command(socket, record, "switch_variant", variant_id=main, expected_revision_id=record.revision_id,
                expected_target_revision_id=target["head_revision_id"])
        assert record.document.get_node(node_id).params["count"] == 2
        command(socket, record, "restore_revision", revision_id=saved["id"], expected_revision_id=record.revision_id)
        assert record.document.get_node(node_id).params["count"] == PARAMS[kind]["count"]
        command(socket, record, "undo")
        assert record.document.get_node(node_id).params["count"] == 2
    restarted = storage.ProjectStore(fresh.directory).get(record.id)
    assert restarted.document.to_json() == record.document.to_json()
    assert restarted.revision_id == record.revision_id
    assert restarted.document.compile().material.mixing == "reuss"
    alternate = next(item for item in restarted.variants if item.id == alternative)
    assert Document.from_json(alternate.document_json).get_node(node_id).params["count"] == 1


def test_nested_pattern_pick_selects_one_occurrence_or_all_source_copies_over_wire(project):
    client, record, fresh = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        linear, _ = add_pattern(socket, record, count=2)
        circular, _ = add_pattern(socket, record, "CircularPattern", source=linear)
        hit = pick(client, record, [0, 20, 0])
        path = [{"pattern_id": circular, "index": 1}, {"pattern_id": linear, "index": 1}]
        assert hit["node_id"] == "source"
        assert hit["inside"] is True
        assert hit["occurrence_path"] == path
        payload, _ = command(socket, record, "add_node", node_type="FixedSupport", input_ids=[circular],
                             params={"selector_kind": "provenance", "selector_params": {
                                 "node_id": hit["node_id"], "occurrence_path": path}})
        support = payload["root"]
        points = np.array([[10, 0, 0], [20, 0, 0], [0, 10, 0], [0, 20, 0], [-20, 0, 0]])
        assert record.document.boundary_conditions()[0].selector.mask(points).tolist() == [False, False, False, True, False]
        command(socket, record, "set_param", node_id=support, key="selector_params", value={"node_id": "source"})
        assert record.document.boundary_conditions()[0].selector.mask(points).tolist() == [True] * 5
        command(socket, record, "set_param", node_id=support, key="selector_params",
                value={"node_id": "source", "occurrence_path": path})
        command(socket, record, "set_param", node_id=linear, key="count", value=1)
        with pytest.raises(ValueError):
            record.document.boundary_conditions()[0].selector.mask(points)
        assert record.document.get_node(support).params["selector_params"]["occurrence_path"] == path
        command(socket, record, "undo")
        assert record.document.boundary_conditions()[0].selector.mask(points).tolist() == [False, False, False, True, False]
    restored = storage.ProjectStore(fresh.directory).get(record.id)
    assert restored.document.boundary_conditions()[0].selector.mask(points).tolist() == [False, False, False, True, False]


def test_pick_rejects_changed_input_identity_but_preserves_legacy_read_only_queries(project):
    client, record, _ = project
    before = record.revision_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        node_id, _ = add_pattern(socket, record)
    response = client.post(f"/projects/{record.id}/pick", json={"point": [20, 0, 0], "expected_revision_id": before})
    assert response.status_code == 409
    legacy = client.post(f"/projects/{record.id}/pick", json={"point": [20, 0, 0]})
    assert legacy.status_code == 200
    assert legacy.json()["occurrence_path"] == [{"pattern_id": node_id, "index": 1}]
    assert legacy.json()["revision_id"] == record.revision_id


@pytest.mark.parametrize("kind,key,value", [
    ("LinearPattern", "count", 0), ("LinearPattern", "count", True),
    ("CircularPattern", "count", 2.5), ("CircularPattern", "count", "3"),
    ("LinearPattern", "direction", [0, 0, 0]), ("LinearPattern", "spacing", 1e300),
    ("CircularPattern", "center", [1e300, 0, 0]), ("CircularPattern", "axis", "w"),
    ("LinearPattern", "count", 1000000000), ("CircularPattern", "count", 1000000000),
])
@pytest.mark.parametrize("operation", ["add", "edit"])
def test_invalid_pattern_wire_requests_leave_document_results_and_disk_intact(project, kind, key, value, operation):
    client, record, fresh = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        node_id, _ = add_pattern(socket, record, kind)
        retained = object()
        record.last_solve = record.last_report = retained
        before = (record.document.to_json(), record.revision_id, list(record._history), record._index, fresh.source(record.id))
        message = ({"type": "add_node", "node_type": kind, "input_ids": ["graded"],
                    "params": {**PARAMS[kind], key: value}} if operation == "add" else
                   {"type": "set_param", "node_id": node_id, "key": key, "value": value})
        socket.send_json({**message, "request_id": "refused", "expected_variant_activation_id": record.variant_activation_id})
        assert receive(socket, "error")["message"]
        assert (record.document.to_json(), record.revision_id, list(record._history), record._index, fresh.source(record.id)) == before
        assert record.last_solve is record.last_report is retained


def test_inner_count_edit_cannot_bypass_ancestor_interactive_budget(project):
    client, record, fresh = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        inner, _ = add_pattern(socket, record, count=4)
        add_pattern(socket, record, "CircularPattern", source=inner, count=4)
        before = (record.document.to_json(), record.revision_id, list(record._history), fresh.source(record.id))
        socket.send_json({"type": "set_param", "node_id": inner, "key": "count", "value": 32, "request_id": "too-many"})
        message = receive(socket, "error")["message"]
        assert "64" in message
        assert (record.document.to_json(), record.revision_id, list(record._history), fresh.source(record.id)) == before


def test_plain_boolean_add_cannot_exceed_pattern_budget_over_wire(project):
    client, record, fresh = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        first, _ = add_pattern(socket, record, count=32)
        second, _ = add_pattern(socket, record, "CircularPattern", count=33)
        before = record.document.to_json(), record.revision_id, fresh.source(record.id)
        socket.send_json({"type": "add_node", "node_type": "Boolean", "params": {"op": "union"},
                          "input_ids": [first, second], "request_id": "combined-budget"})
        assert "64" in receive(socket, "error")["message"]
        assert (record.document.to_json(), record.revision_id, fresh.source(record.id)) == before


@pytest.mark.parametrize("kind", PARAMS)
def test_pattern_refuses_source_boundary_metadata_but_keeps_source_unchanged(project, kind):
    client, record, fresh = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        payload, _ = command(socket, record, "add_node", node_type="FixedSupport", params={}, input_ids=["graded"])
        before = record.document.to_json(), fresh.source(record.id)
        socket.send_json({"type": "add_node", "node_type": kind, "params": PARAMS[kind],
                          "input_ids": [payload["root"]], "request_id": "unsupported-metadata"})
        assert receive(socket, "error")["message"]
        assert (record.document.to_json(), fresh.source(record.id)) == before


@pytest.mark.parametrize("kind", PARAMS)
def test_pattern_export_uses_repeated_geometry_material_coordinates_and_current_identity(project, monkeypatch, kind):
    client, record, _ = project
    seen = []
    source_points = np.array([[9.5, 0, 0], [10.5, 0, 0]])
    reference = np.asarray(record.document.compile().material.weights(source_points))
    points = source_points + [10, 0, 0] if kind == "LinearPattern" else np.array([[0, 9.5, 0], [0, 10.5, 0]])

    def surface(field, resolution):
        np.testing.assert_allclose(field(points), [-0.5, -0.5], atol=2e-6)
        np.testing.assert_allclose(field.material.weights(points), reference, atol=2e-6)
        assert field.material.mixing == "reuss"
        assert field.hydrostatic_model is None
        seen.append(True)
        return b"checked pattern input; surface extraction is mocked"

    monkeypatch.setattr(export, "_stl_bytes", surface)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        add_pattern(socket, record, kind)
    response = client.get(f"/export/{record.id}/stl", headers={"X-Design-Revision": record.revision_id})
    assert response.status_code == 200
    assert response.headers["X-Design-Revision"] == record.revision_id
    assert response.content == b"checked pattern input; surface extraction is mocked"
    assert seen == [True]


@pytest.mark.parametrize("kind", PARAMS)
def test_invalid_persisted_pattern_retains_original_source_for_recovery(project, kind):
    client, record, fresh = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        node_id, _ = add_pattern(socket, record, kind)
    envelope = json.loads(fresh.source(record.id))
    next(node for node in envelope["document"]["nodes"] if node["id"] == node_id)["params"]["count"] = 0
    raw = json.dumps(envelope).encode()
    fresh._path(record.id).write_bytes(raw)
    fresh._records.pop(record.id)
    response = client.get(f"/projects/{record.id}")
    assert response.status_code == 409
    assert record.id not in fresh._records
    assert client.get(response.json()["recovery_url"]).content == raw
