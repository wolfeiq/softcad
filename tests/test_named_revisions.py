"""Named document history through real storage/HTTP/WS, with no numerics."""

import asyncio
import copy
import json
from pathlib import Path
import threading

import pytest
from fastapi.testclient import TestClient

from softcad.api import export, jobs, routes, store as storage, ws
from softcad.api.app import app
from softcad.design_brief import empty_brief
from softcad.revisions import NamedRevision
from softcad.tree.document import Document
from softcad.tree.nodes import BoxNode


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    document.add(BoxNode(id="body/one~old", params={"size": [10, 20, 30],
                                                  "custom": {"nullable": None, "enabled": False}}))
    document.set_brief({**empty_brief(), "morphology": "swimmer", "water": "sea", "depth_m": 2,
                        "targets": {"swim_speed": {"value": 42, "unit": "mm/s"}}})
    record = fresh.create("named revision fixture", document)

    async def mesh(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})

    monkeypatch.setattr(ws, "_send_mesh", mesh)
    monkeypatch.setattr(ws, "_node_notes", lambda record: {})
    with TestClient(app) as client:
        yield client, record, fresh


def receive(socket, kind):
    for _ in range(40):
        message = socket.receive_json()
        if message["type"] == kind:
            return message
        assert message["type"] != "error", message
    raise AssertionError(f"no {kind} in 40 messages")


def initial(socket):
    document = receive(socket, "document")
    receive(socket, "mesh")
    return document


def save(client, record, name="checkpoint"):
    response = client.post(f"/projects/{record.id}/revisions",
                           json={"name": name, "expected_revision_id": record.revision_id})
    assert response.status_code == 200, response.text
    return response.json()


def restore(socket, record, saved_id, request_id="restore"):
    socket.send_json({"type": "restore_revision", "revision_id": saved_id,
                      "expected_revision_id": record.revision_id, "request_id": request_id})
    document = receive(socket, "document")
    mesh = receive(socket, "mesh")
    assert document["revision_id"] == mesh["revision_id"]
    assert document["request_id"] == mesh["request_id"] == request_id
    return document


def edit(socket, record, size, *, commit=True):
    socket.send_json({"type": "set_param", "node_id": record.document.root_id,
                      "key": "size", "value": [size, 20, 30], "commit": commit,
                      "request_id": f"edit-{size}"})
    result = receive(socket, "document")
    receive(socket, "mesh")
    return result


def live_state(record):
    return (record.document, record.document.to_json(), record.revision_id, record.revision,
            list(record._history), record._index, record.named_revisions,
            record.last_solve, record.last_report, dict(record.reports), record.active_job)


def test_saved_snapshots_survive_restart_and_do_not_change_inputs_results_or_jobs(project):
    client, record, fresh = project
    retained = object()
    record.last_solve = record.last_report = retained
    record.reports["waterline"] = retained
    execution = jobs.admit(record, "solve", "running-calculation")
    before = live_state(record)
    first = save(client, record, "  same label  ")
    second = save(client, record, "same label")
    assert first["name"] == second["name"] == "same label"
    assert first["id"] != second["id"]
    assert first["automatic"] is second["automatic"] is False
    assert first["source_revision_id"] == second["source_revision_id"] == record.revision_id
    assert live_state(record)[:6] == before[:6]
    assert live_state(record)[7:] == before[7:]
    assert jobs.current(record, execution)
    listing = client.get(f"/projects/{record.id}/revisions").json()
    assert [item["id"] for item in listing["revisions"]] == [second["id"], first["id"]]
    assert listing["revision_id"] == record.revision_id
    listing["revisions"][0]["name"] = "local mutation"
    assert fresh.revisions(record.id)["revisions"][0]["name"] == "same label"
    restarted = storage.ProjectStore(fresh.directory)
    assert restarted.revisions(record.id) == fresh.revisions(record.id)
    envelope = json.loads(fresh.source(record.id))
    assert envelope["schema_version"] == storage.PROJECT_SCHEMA_VERSION
    assert envelope["document"]["schema_version"] == envelope["document"]["brief"]["schema_version"] == 1
    assert len(envelope["revisions"]) == 2
    source = client.get(f"/projects/{record.id}/revisions/{first['id']}/source")
    assert source.status_code == 200
    assert source.json()["document"] == json.loads(before[1])
    assert source.json()["source_revision_id"] == before[2]
    record.active_job = None


@pytest.mark.parametrize("body,status", [
    ({"name": ""}, 400), ({"name": "  "}, 400), ({"name": "line\nbreak"}, 400),
    ({"name": "control\x7f"}, 400), ({"name": 12}, 422), ({"name": None}, 422),
    ({"name": "valid", "extra": 1}, 422),
    ({"name": "valid", "expected_revision_id": "bad"}, 400),
    ({"name": "valid", "expected_revision_id": "0" * 32}, 409),
])
def test_save_rejects_invalid_or_stale_metadata_without_changing_project(project, body, status):
    client, record, fresh = project
    before, persisted = live_state(record), fresh.source(record.id)
    response = client.post(f"/projects/{record.id}/revisions",
                           json={"expected_revision_id": record.revision_id, **body})
    assert response.status_code == status, response.text
    assert live_state(record) == before
    assert fresh.source(record.id) == persisted


def test_saving_requires_an_expected_identity_and_preserves_long_labels(project):
    client, record, _ = project
    assert client.post(f"/projects/{record.id}/revisions", json={"name": "missing identity"}).status_code == 422
    label = "Detailed design note " * 80
    assert save(client, record, label)["name"] == label.strip()


def test_comparison_covers_feature_identity_parameters_brief_root_order_and_missing_values(project):
    client, record, fresh = project
    base = save(client, record, "before")
    before = client.get(f"/projects/{record.id}/revisions/{base['id']}/source").json()["document"]
    node = record.document.get_node("body/one~old")
    node.params["size"] = [25, 20, 30]
    del node.params["custom"]["nullable"]
    node.params["custom"]["enabled"] = 0  # distinguish boolean from numeric zero
    node.params["new_null"] = None
    node.name = "edited body"
    extra = BoxNode(id="added", params={"size": [1, 2, 3]})
    record.document.add(extra)
    record.document._order.reverse()
    brief = record.document.brief
    brief["targets"] = {}
    brief["notes"] = "new requirement"
    record.document.set_brief(brief)
    record.invalidate_solve()
    fresh.save(record.id)
    target = save(client, record, "after")
    current = client.get(f"/projects/{record.id}/revisions/compare", params={"base": base["id"]}).json()
    saved = client.get(f"/projects/{record.id}/revisions/compare",
                       params={"base": base["id"], "target": target["id"]}).json()
    assert current["changes"] == saved["changes"]
    assert current["target"] == {"id": "current", "name": "Current design", "source_revision_id": record.revision_id}
    changes = {item["path"]: item for item in current["changes"]}
    assert changes["/nodes/body~1one~0old/params/size"]["before"] == [10, 20, 30]
    assert changes["/nodes/body~1one~0old/params/size"]["after"] == [25, 20, 30]
    assert changes["/nodes/body~1one~0old/params/custom/nullable"] == {
        "path": "/nodes/body~1one~0old/params/custom/nullable", "before_present": True,
        "after_present": False, "before": None, "after": None}
    assert changes["/nodes/body~1one~0old/params/new_null"]["before_present"] is False
    assert changes["/nodes/body~1one~0old/params/new_null"]["after_present"] is True
    assert changes["/nodes/body~1one~0old/params/custom/enabled"]["before"] is False
    assert changes["/nodes/added"]["after"]["id"] == "added"
    assert changes["/root"]["after"] == "added"
    assert changes["/order"]["after"] == ["added", "body/one~old"]
    assert changes["/brief/targets/swim_speed"]["after_present"] is False
    assert changes["/brief/notes"]["after"] == "new requirement"
    assert all(not path.startswith("/nodes/0") for path in changes)
    # Editing and comparison cannot change the immutable saved source.
    assert client.get(f"/projects/{record.id}/revisions/{base['id']}/source").json()["document"] == before
    same = client.get(f"/projects/{record.id}/revisions/compare",
                      params={"base": target["id"], "target": target["id"]}).json()
    assert same["changes"] == []


def test_restore_broadcasts_to_both_viewers_and_undo_keeps_uncommitted_current_edits(project):
    client, record, fresh = project
    saved = save(client, record, "original")
    saved_source = client.get(f"/projects/{record.id}/revisions/{saved['id']}/source").json()["document"]
    with client.websocket_connect(f"/ws/{record.id}") as owner:
        initial(owner)
        edit(owner, record, 15)
        edit(owner, record, 20)
        owner.send_json({"type": "undo", "request_id": "earlier"})
        receive(owner, "document")
        receive(owner, "mesh")
        edit(owner, record, 17, commit=False)
        preview, preview_identity = record.document.to_json(), record.revision_id
        assert preview != record._history[record._index]
        retained = object()
        record.last_solve = record.last_report = retained
        record.reports["waterline"] = retained
        with client.websocket_connect(f"/ws/{record.id}") as other:
            initial(other)
            restored = restore(owner, record, saved["id"])
            observed = receive(other, "document")
            receive(other, "mesh")
            assert restored["revision_id"] == observed["revision_id"] == record.revision_id
            assert restored["revision_id"] not in {saved["source_revision_id"], preview_identity}
            for key, value in saved_source.items():
                assert restored[key] == value
            assert record.last_solve is record.last_report is None
            assert record.reports == {}
        backup = fresh.revisions(record.id)["revisions"][0]
        assert backup["automatic"] is True
        assert backup["source_revision_id"] == preview_identity
        assert backup["name"] == "Before restoring original"
        assert json.loads(fresh.revision_source(record.id, backup["id"]))["document"] == json.loads(preview)
        owner.send_json({"type": "undo", "request_id": "undo-restore"})
        undone = receive(owner, "document")
        receive(owner, "mesh")
        assert record.document.to_json() == preview
        assert undone["revision_id"] != preview_identity
        owner.send_json({"type": "redo", "request_id": "redo-restore"})
        receive(owner, "document")
        receive(owner, "mesh")
        assert json.loads(record.document.to_json()) == saved_source
    reopened = storage.ProjectStore(fresh.directory).get(record.id)
    assert reopened.document.to_json() == record.document.to_json()
    assert reopened.revision_id == record.revision_id
    assert len(reopened.named_revisions) == 2


@pytest.mark.parametrize("identity,expected,error", [
    ("bad", "current", "32 lowercase"), ("0" * 32, "current", "not found"),
    ("saved", "0" * 32, "revision changed"), ("saved", None, "requires expected"),
])
def test_restore_refuses_bad_or_stale_ids_without_backup_or_mutation(project, identity, expected, error):
    client, record, fresh = project
    saved = save(client, record)
    before, persisted = live_state(record), fresh.source(record.id)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        initial(socket)
        socket.send_json({"type": "restore_revision", "revision_id": saved["id"] if identity == "saved" else identity,
                          "expected_revision_id": record.revision_id if expected == "current" else expected,
                          "request_id": "refused"})
        refused = receive(socket, "error")
        assert error in refused["message"]
        assert refused["request_id"] == "refused"
    assert live_state(record) == before
    assert fresh.source(record.id) == persisted


@pytest.mark.parametrize("operation", ["save", "restore"])
@pytest.mark.parametrize("failure", ["write", "replace"])
def test_disk_failure_leaves_document_identity_history_snapshots_results_and_jobs_intact(project, monkeypatch, operation, failure):
    client, record, fresh = project
    saved = save(client, record, "restore target")
    record.document.set_param(record.document.root_id, "size", [88, 20, 30])
    record.invalidate_solve()  # current uncommitted edits must survive
    retained = object()
    record.last_solve = record.last_report = retained
    record.reports["waterline"] = retained
    execution = jobs.admit(record, "solve", "still-running")
    before, persisted = live_state(record), fresh.source(record.id)
    original = Path.write_text if failure == "write" else Path.replace

    def fail(path, *args, **kwargs):
        if path.parent == fresh.directory and path.suffix == ".tmp":
            raise OSError("simulated disk failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text" if failure == "write" else "replace", fail)
    if operation == "save":
        response = client.post(f"/projects/{record.id}/revisions",
                               json={"name": "failed save", "expected_revision_id": record.revision_id})
        assert response.status_code == 503
        assert "not changed" in response.json()["detail"]
    else:
        with client.websocket_connect(f"/ws/{record.id}") as socket:
            initial(socket)
            socket.send_json({"type": "restore_revision", "revision_id": saved["id"],
                              "expected_revision_id": record.revision_id, "request_id": "failed-restore"})
            assert "simulated disk failure" in receive(socket, "error")["message"]
    assert live_state(record) == before
    assert fresh.source(record.id) == persisted
    assert jobs.current(record, execution)
    assert execution["cancelled"] is False
    assert list(fresh.directory.glob("*.tmp")) == []
    record.active_job = None


def test_restore_cancels_running_job_and_suppresses_late_result(project, monkeypatch):
    client, record, _ = project
    saved = save(client, record)
    entered = threading.Event()

    async def solve(socket, working, message):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await socket.send_json({"type": "solve", "sentinel": "stale result"})

    monkeypatch.setattr(ws, "_send_solve", solve)
    with client.websocket_connect(f"/ws/{record.id}?jobs=1") as owner:
        initial(owner)
        owner.send_json({"type": "solve", "request_id": "old-job"})
        assert entered.wait(3)
        execution = record.active_job
        old_identity = record.revision_id
        owner.send_json({"type": "restore_revision", "revision_id": saved["id"],
                         "expected_revision_id": old_identity, "request_id": "restore-job"})
        messages = []
        seen_mesh = seen_idle = False
        while not (seen_mesh and seen_idle):
            message = owner.receive_json()
            messages.append(message)
            assert message["type"] != "error", message
            seen_mesh |= message["type"] == "mesh" and message.get("request_id") == "restore-job"
            seen_idle |= message["type"] == "job_state" and message["job"] is None
        assert execution["cancelled"] is True
        assert record.revision_id != old_identity
        assert not any(message["type"] == "solve" for message in messages)
        assert record.active_job is None


@pytest.mark.parametrize("damage", ["new-project-version", "v1-history", "duplicate-id", "bad-id", "name",
                                    "timestamp", "automatic", "unknown-field", "future-document", "bad-brief",
                                    "legacy-nan", "legacy-infinity", "legacy-exponent", "current-exponent"])
def test_corrupt_saved_history_is_recoverable_without_dropping_snapshots_or_other_projects(project, damage):
    client, record, fresh = project
    save(client, record)
    healthy = fresh.create("healthy", Document())
    envelope = json.loads(fresh.source(record.id))
    entry = envelope["revisions"][0]
    if damage == "new-project-version":
        envelope["schema_version"] = storage.PROJECT_SCHEMA_VERSION + 1
    elif damage == "v1-history":
        envelope["schema_version"] = 1
    elif damage == "duplicate-id":
        envelope["revisions"].append(copy.deepcopy(entry))
    elif damage == "bad-id":
        entry["id"] = "../escape"
    elif damage == "name":
        entry["name"] = "bad\nname"
    elif damage == "timestamp":
        entry["created_at"] = "2026-01-01T00:00:00+02:00"
    elif damage == "automatic":
        entry["automatic"] = 1
    elif damage == "unknown-field":
        entry["unknown"] = "cannot silently discard"
    elif damage == "future-document":
        entry["document"]["schema_version"] = 2
    elif damage == "bad-brief":
        entry["document"]["brief"]["depth_m"] = -1
    elif damage in {"legacy-nan", "legacy-infinity", "legacy-exponent", "current-exponent"}:
        if damage.startswith("legacy"):
            envelope = {"name": envelope["name"], "document": envelope["document"]}
        envelope["document"]["nodes"][0]["params"]["size"][0] = "__NONFINITE__"
    raw = json.dumps(envelope)
    token = {"legacy-nan": "NaN", "legacy-infinity": "Infinity", "legacy-exponent": "1e400",
             "current-exponent": "1e400"}.get(damage)
    if token is not None:
        raw = raw.replace('"__NONFINITE__"', token)
    original = raw.encode()
    fresh._path(record.id).write_bytes(original)
    fresh._records.pop(record.id)
    listing = client.get("/projects")
    assert listing.status_code == 200
    entries = {item["id"]: item for item in listing.json()}
    assert "load_error" not in entries[healthy.id]
    assert "load_error" in entries[record.id]
    assert client.get(f"/projects/{record.id}/revisions").status_code == 409
    recovered = client.get(entries[record.id]["recovery_url"])
    assert recovered.content == original == fresh.source(record.id)
    assert record.id not in fresh._records


def test_v1_project_migrates_on_save_without_replacing_current_identity_or_features(project):
    client, record, fresh = project
    envelope = json.loads(fresh.source(record.id))
    envelope["schema_version"] = 1
    envelope.pop("material_catalog")
    envelope.pop("revisions")
    envelope.pop("variants")
    envelope.pop("active_variant_id")
    fresh._path(record.id).write_text(json.dumps(envelope), encoding="utf-8")
    fresh._records.pop(record.id)
    loaded = fresh.get(record.id)
    assert loaded.revision_id == envelope["revision_id"]
    assert json.loads(loaded.document.to_json()) == envelope["document"]
    assert client.get(f"/projects/{record.id}/revisions").json()["revisions"] == []
    save(client, loaded)
    migrated = json.loads(fresh.source(record.id))
    assert migrated["schema_version"] == storage.PROJECT_SCHEMA_VERSION
    assert migrated["revision_id"] == envelope["revision_id"]
    assert migrated["document"] == envelope["document"]


def test_saved_history_is_not_truncated_at_session_undo_limit(project):
    _, record, fresh = project
    snapshots = tuple(NamedRevision.capture(record.document, record.revision_id, f"saved {i}") for i in range(105))
    record.named_revisions = snapshots
    fresh.save(record.id)
    restarted = storage.ProjectStore(fresh.directory)
    restored = restarted.get(record.id)
    assert [item.to_dict() for item in restored.named_revisions] == [item.to_dict() for item in snapshots]
    restarted.restore_revision(record.id, snapshots[0].id, restored.revision_id)
    assert len(restored.named_revisions) == 106
    assert [item.id for item in restored.named_revisions[:105]] == [item.id for item in snapshots]
