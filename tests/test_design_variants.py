"""Variant storage and real HTTP/WS journeys; geometry workers are replaced."""

import asyncio
import copy
import json
from pathlib import Path
import threading

import pytest
from fastapi.responses import Response
from fastapi.testclient import TestClient

from softcad.api import export, jobs, routes, store as storage, ws
from softcad.api.app import app
from softcad.design_brief import empty_brief
from softcad.report import Report
from softcad.tree.document import Document
from softcad.tree.nodes import BoxNode


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    document.add(BoxNode(id="body/a~b", params={"size": [10, 20, 30], "nullable": None, "flag": False}))
    document.set_brief({**empty_brief(), "morphology": "swimmer", "water": "sea", "depth_m": 2,
                        "targets": {"swim_speed": {"value": 42, "unit": "mm/s"}}})
    record = fresh.create("variant fixture", document)

    async def mesh(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})

    monkeypatch.setattr(ws, "_send_mesh", mesh)
    monkeypatch.setattr(ws, "_node_notes", lambda record: {})
    with TestClient(app) as client:
        yield client, record, fresh


def receive(socket, kind):
    for _ in range(60):
        message = socket.receive_json()
        if message["type"] == kind:
            return message
        if kind == "error":
            assert message["type"] not in {"document", "mesh"}, (
                "a command expected to be refused was acknowledged", message)
        assert message["type"] != "error", message
    raise AssertionError(f"no {kind} in 60 messages")


def document_reply(socket):
    document, mesh = receive(socket, "document"), receive(socket, "mesh")
    assert document["revision_id"] == mesh["revision_id"]
    return document


def mutate(socket, record, kind, **values):
    socket.send_json({"type": kind, "request_id": kind,
                      "expected_variant_activation_id": record.variant_activation_id, **values})
    return document_reply(socket)


def create(socket, record, name="Alternative", source="current"):
    return mutate(socket, record, "create_variant", name=name, source=source,
                  expected_revision_id=record.revision_id)


def switch(socket, record, fresh, identity):
    target = next(item for item in fresh.list_variants(record.id)["variants"] if item["id"] == identity)
    return mutate(socket, record, "switch_variant", variant_id=identity,
                  expected_revision_id=record.revision_id,
                  expected_target_revision_id=target["head_revision_id"])


def edit(socket, record, value, commit=True):
    return mutate(socket, record, "set_param", node_id="body/a~b", key="size",
                  value=[value, 20, 30], commit=commit)


def state(record):
    return (record.document, record.document.to_json(), record.revision_id, record.revision,
            record.active_variant_id, record.variant_activation_id, record.requires_variant_activation,
            record.variants, copy.deepcopy(record._variant_histories), list(record._history), record._index,
            record.named_revisions, record.last_solve, record.last_report, dict(record.reports), record.active_job)


def test_create_from_current_preserves_preview_and_stable_lineage_across_restart(project):
    client, record, fresh = project
    main, original_identity = record.active_variant_id, record.revision_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        initial = document_reply(socket)
        assert initial["active_variant_id"] == main
        edit(socket, record, 17, commit=False)
        preview, source_id = record.document.to_json(), record.revision_id
        created = create(socket, record, "  Second design  ")
        other = created["active_variant_id"]
        assert other != main
        assert created["variant_activation_id"] != initial["variant_activation_id"]
        assert record.revision_id not in {original_identity, source_id}
        assert record.document.to_json() == preview
        listing = client.get(f"/projects/{record.id}/variants").json()
        assert listing["revision_id"] == record.revision_id
        assert listing["active_variant_id"] == other
        by_id = {item["id"]: item for item in listing["variants"]}
        assert by_id[main]["name"] == "Main"
        assert by_id[main]["head_revision_id"] == source_id
        assert by_id[other]["source_variant_id"] == main
        assert by_id[other]["source_checkpoint_id"] is None
        assert by_id[other]["source_revision_id"] == source_id
        assert by_id[other]["name"] == "Second design"
        # Mutation of a response cannot mutate the saved metadata.
        by_id[other]["name"] = "local only"
        assert fresh.list_variants(record.id)["variants"][1]["name"] == "Second design"
    restarted = storage.ProjectStore(fresh.directory)
    reopened = restarted.get(record.id)
    assert restarted.list_variants(record.id) == fresh.list_variants(record.id)
    assert reopened.document.to_json() == preview
    assert reopened.variant_activation_id != record.variant_activation_id
    source = json.loads(fresh.source(record.id))
    assert source["schema_version"] == storage.PROJECT_SCHEMA_VERSION
    assert source["document"]["schema_version"] == source["document"]["brief"]["schema_version"] == 1
    assert all("reports" not in head and "fitted_materials" not in head for head in source["variants"])


def test_create_from_checkpoint_preserves_outgoing_inputs_and_global_checkpoints(project):
    client, record, fresh = project
    saved = fresh.save_revision(record.id, "Original", record.revision_id)
    saved_source = fresh.revision_source(record.id, saved["id"])
    main = record.active_variant_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        document_reply(socket)
        edit(socket, record, 28, commit=False)
        before = record.document.to_json()
        create(socket, record, "From checkpoint", saved["id"])
        branch = fresh.list_variants(record.id)["variants"][-1]
        assert branch["source_variant_id"] is None
        assert branch["source_checkpoint_id"] == saved["id"]
        assert branch["source_revision_id"] == saved["source_revision_id"]
        assert record.document.get_node("body/a~b").params["size"][0] == 10
        assert record.document.brief["targets"]["swim_speed"] == {"value": 42, "unit": "mm/s"}
        switch(socket, record, fresh, main)
        assert record.document.to_json() == before
    assert fresh.revision_source(record.id, saved["id"]) == saved_source


def test_switch_preserves_each_variants_undo_redo_and_actual_preview(project):
    client, record, fresh = project
    main = record.active_variant_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        document_reply(socket)
        edit(socket, record, 15)
        edit(socket, record, 20)
        mutate(socket, record, "undo")
        assert record.document.get_node("body/a~b").params["size"][0] == 15
        create(socket, record)
        other = record.active_variant_id
        # The new branch starts a new stack: Undo cannot cross into Main.
        mutate(socket, record, "undo")
        assert record.document.get_node("body/a~b").params["size"][0] == 15
        edit(socket, record, 31)
        switch(socket, record, fresh, main)
        mutate(socket, record, "redo")  # Main's redo tail survived leaving at index 1.
        assert record.document.get_node("body/a~b").params["size"][0] == 20
        mutate(socket, record, "undo")
        edit(socket, record, 17, commit=False)
        preview = record.document.to_json()
        switch(socket, record, fresh, other)
        assert record.document.get_node("body/a~b").params["size"][0] == 31
        mutate(socket, record, "undo")
        assert record.document.get_node("body/a~b").params["size"][0] == 15
        switch(socket, record, fresh, main)
        assert record.document.to_json() == preview
        mutate(socket, record, "redo")  # Preview invalidated only Main's obsolete redo tail.
        assert record.document.to_json() == preview
        mutate(socket, record, "undo")
        assert record.document.get_node("body/a~b").params["size"][0] == 15
        mutate(socket, record, "redo")
        assert record.document.to_json() == preview


def test_checkpoint_restore_updates_only_active_variant_and_undo_survives_switch(project):
    client, record, fresh = project
    saved = fresh.save_revision(record.id, "Old", record.revision_id)
    main = record.active_variant_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        document_reply(socket)
        edit(socket, record, 19)
        create(socket, record)
        other = record.active_variant_id
        edit(socket, record, 35, commit=False)
        mutate(socket, record, "restore_revision", revision_id=saved["id"], expected_revision_id=record.revision_id)
        assert record.document.get_node("body/a~b").params["size"][0] == 10
        switch(socket, record, fresh, main)
        assert record.document.get_node("body/a~b").params["size"][0] == 19
        switch(socket, record, fresh, other)
        mutate(socket, record, "undo")
        assert record.document.get_node("body/a~b").params["size"][0] == 35
    assert len(record.named_revisions) == 2
    assert record.named_revisions[-1].automatic is True


def test_complete_variant_differences_and_guarded_head_download(project):
    client, record, fresh = project
    main = record.active_variant_id
    fresh.create_variant(record.id, "Changed", "current", record.revision_id)
    changed = record.active_variant_id
    node = record.document.get_node("body/a~b")
    node.params["flag"] = 0
    del node.params["nullable"]
    node.params["new_null"] = None
    node.params["size"] = [40, 20, 30]
    record.document.add(BoxNode(id="added", params={"size": [1, 2, 3]}))
    record.document._order.reverse()
    brief = record.document.brief
    brief["targets"] = {}
    brief["notes"] = "Needs a longer tail"
    record.document.set_brief(brief)
    record.invalidate_solve()
    # Read APIs must include live preview inputs even before a disk save.
    response = client.get(f"/projects/{record.id}/variants/compare", params={"base": main})
    assert response.status_code == 200
    comparison = response.json()
    assert comparison["target"]["id"] == changed
    assert comparison["target"]["head_revision_id"] == record.revision_id
    changes = {item["path"]: item for item in comparison["changes"]}
    assert changes["/nodes/body~1a~0b/params/size"]["after"] == [40, 20, 30]
    assert changes["/nodes/body~1a~0b/params/flag"]["before"] is False
    assert changes["/nodes/body~1a~0b/params/nullable"]["after_present"] is False
    assert changes["/nodes/body~1a~0b/params/new_null"]["before_present"] is False
    assert changes["/nodes/added"]["after"]["id"] == "added"
    assert changes["/root"]["after"] == "added"
    assert changes["/order"]["after"] == ["added", "body/a~b"]
    assert changes["/brief/targets/swim_speed"]["after_present"] is False
    assert changes["/brief/notes"]["after"] == "Needs a longer tail"
    url = f"/projects/{record.id}/variants/{changed}/source"
    reviewed = comparison["target"]["head_revision_id"]
    source = client.get(url, params={"expected_target_revision_id": reviewed})
    assert source.status_code == 200
    assert source.json()["document"] == json.loads(record.document.to_json())
    assert source.json()["head_revision_id"] == reviewed
    assert client.get(url).status_code == 422
    record.document.set_param("body/a~b", "size", [41, 20, 30])
    record.invalidate_solve()
    assert client.get(url, params={"expected_target_revision_id": reviewed}).status_code == 409
    assert client.get(url, params={"expected_target_revision_id": "bad"}).status_code == 400
    assert client.get(f"/projects/{record.id}/variants/compare", params={"base": changed, "target": changed}).json()["changes"] == []


@pytest.mark.parametrize("body,error", [
    ({"name": ""}, "nonblank"), ({"name": 4}, "nonblank"), ({"name": "bad\nname"}, "control"),
    ({"source": "missing"}, "32 lowercase"), ({"source": "0" * 32}, "not found"),
    ({"expected_revision_id": None}, "32 lowercase"),
    ({"expected_revision_id": "0" * 32}, "revision changed"),
])
def test_invalid_creation_is_atomic(project, body, error):
    client, record, fresh = project
    before, persisted = state(record), fresh.source(record.id)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        document_reply(socket)
        socket.send_json({"type": "create_variant", "name": "Good", "source": "current",
                          "expected_revision_id": record.revision_id, "request_id": "invalid", **body})
        assert error in receive(socket, "error")["message"]
    assert state(record) == before
    assert fresh.source(record.id) == persisted


def test_duplicate_and_long_names_are_distinct_variants(project):
    _, record, fresh = project
    label = "Named alternative " * 90
    one = fresh.create_variant(record.id, label, "current", record.revision_id)
    two = fresh.create_variant(record.id, label, "current", record.revision_id)
    assert one["name"] == two["name"] == label.strip()
    assert one["id"] != two["id"]
    assert two["source_variant_id"] == one["id"]
    assert len(fresh.list_variants(record.id)["variants"]) == 3


@pytest.mark.parametrize("fault,error", [("current", "revision changed"), ("target", "target variant changed"),
                                        ("missing-target", "32 lowercase"), ("same", "already active")])
def test_switch_refuses_stale_current_or_reviewed_target_and_keeps_results(project, fault, error):
    client, record, fresh = project
    main = record.active_variant_id
    fresh.create_variant(record.id, "Other", "current", record.revision_id)
    retained = object()
    record.last_solve = record.last_report = retained
    record.reports["waterline"] = retained
    target = fresh.list_variants(record.id)["variants"][0]
    values = {"variant_id": main, "expected_revision_id": record.revision_id,
              "expected_target_revision_id": target["head_revision_id"]}
    if fault == "current":
        values["expected_revision_id"] = "0" * 32
    elif fault == "target":
        values["expected_target_revision_id"] = "0" * 32
    elif fault == "missing-target":
        values.pop("expected_target_revision_id")
    else:
        values.update(variant_id=record.active_variant_id, expected_target_revision_id=record.revision_id)
    before, persisted = state(record), fresh.source(record.id)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        document_reply(socket)
        socket.send_json({"type": "switch_variant", "expected_variant_activation_id": record.variant_activation_id,
                          "request_id": "refused", **values})
        assert error in receive(socket, "error")["message"]
    assert state(record) == before
    assert fresh.source(record.id) == persisted


@pytest.mark.parametrize("operation", ["create", "switch"])
@pytest.mark.parametrize("failure", ["write", "replace"])
def test_failed_variant_writes_preserve_all_heads_history_results_and_running_job(project, monkeypatch, operation, failure):
    client, record, fresh = project
    main = record.active_variant_id
    fresh.create_variant(record.id, "Other", "current", record.revision_id)
    record.document.set_param("body/a~b", "size", [77, 20, 30])
    record.invalidate_solve()
    retained = object()
    record.last_solve = record.last_report = retained
    record.reports["waterline"] = retained
    execution = jobs.admit(record, "solve", "still-running")
    before, persisted = state(record), fresh.source(record.id)
    original = Path.write_text if failure == "write" else Path.replace

    def fail(path, *args, **kwargs):
        if path.parent == fresh.directory and path.suffix == ".tmp":
            raise OSError("simulated variant disk failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text" if failure == "write" else "replace", fail)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        document_reply(socket)
        values = ({"type": "create_variant", "name": "Fail", "source": "current"} if operation == "create" else
                  {"type": "switch_variant", "variant_id": main,
                   "expected_target_revision_id": fresh.list_variants(record.id)["variants"][0]["head_revision_id"]})
        socket.send_json({**values, "expected_revision_id": record.revision_id,
                          "expected_variant_activation_id": record.variant_activation_id, "request_id": "failed"})
        assert "simulated variant disk failure" in receive(socket, "error")["message"]
    assert state(record) == before
    assert fresh.source(record.id) == persisted
    assert jobs.current(record, execution)
    assert execution["cancelled"] is False
    assert not list(fresh.directory.glob("*.tmp"))
    record.active_job = None


@pytest.mark.parametrize("command", ["set_param", "undo", "redo", "add_node", "set_root", "set_brief", "restore_revision"])
def test_delayed_other_viewer_commands_cannot_mutate_a_different_activation(project, command):
    client, record, fresh = project
    main = record.active_variant_id
    saved = fresh.save_revision(record.id, "Old", record.revision_id)
    with client.websocket_connect(f"/ws/{record.id}") as owner, client.websocket_connect(f"/ws/{record.id}") as other:
        initial, _ = document_reply(owner), document_reply(other)
        old_token = initial["variant_activation_id"]
        create(owner, record)
        changed = document_reply(other)
        assert changed["active_variant_id"] == record.active_variant_id
        assert changed["revision_id"] == record.revision_id
        switch(owner, record, fresh, main)  # Same ID as before, different activation.
        document_reply(other)
        before = state(record)
        request = {"type": command, "request_id": "delayed", "expected_variant_activation_id": old_token,
                   "node_id": "body/a~b", "key": "size", "value": [999, 20, 30],
                   "node_type": "Box", "brief": empty_brief(), "revision_id": saved["id"],
                   "expected_revision_id": record.revision_id}
        other.send_json(request)
        assert "active variant changed" in receive(other, "error")["message"]
        assert state(record) == before
        # Omitting the token cannot bypass the guard after any activation.
        request.pop("expected_variant_activation_id")
        other.send_json(request)
        assert "expected_variant_activation_id" in receive(other, "error")["message"]
        assert state(record) == before


def test_activation_token_stays_stable_for_pipelined_edits_and_legacy_main_still_works(project):
    client, record, _ = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        initial = document_reply(socket)
        socket.send_json({"type": "set_param", "node_id": "body/a~b", "key": "size",
                          "value": [11, 20, 30], "request_id": "legacy"})
        legacy = document_reply(socket)
        assert legacy["variant_activation_id"] == initial["variant_activation_id"]
        create(socket, record)
        token = record.variant_activation_id
        for number in (12, 13, 14):
            socket.send_json({"type": "set_param", "node_id": "body/a~b", "key": "size",
                              "value": [number, 20, 30], "expected_variant_activation_id": token,
                              "request_id": str(number)})
        for number in (12, 13, 14):
            reply = document_reply(socket)
            assert reply["request_id"] == str(number)
            assert reply["variant_activation_id"] == token
        assert record.document.get_node("body/a~b").params["size"][0] == 14


@pytest.mark.parametrize("command", ["create", "switch"])
def test_activation_cancels_old_jobs_and_never_publishes_late_results(project, monkeypatch, command):
    client, record, fresh = project
    main = record.active_variant_id
    fresh.create_variant(record.id, "Other", "current", record.revision_id)
    entered = threading.Event()

    async def solve(socket, working, message):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await socket.send_json({"type": "solve", "sentinel": "obsolete"})

    monkeypatch.setattr(ws, "_send_solve", solve)
    with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
        document_reply(socket)
        socket.send_json({"type": "solve", "expected_revision_id": record.revision_id, "request_id": "old-job"})
        assert entered.wait(3)
        execution = record.active_job
        retained = object()
        record.last_solve = record.last_report = retained
        record.reports["waterline"] = retained
        values = ({"type": "create_variant", "name": "New", "source": "current"} if command == "create" else
                  {"type": "switch_variant", "variant_id": main,
                   "expected_target_revision_id": fresh.list_variants(record.id)["variants"][0]["head_revision_id"]})
        socket.send_json({**values, "expected_variant_activation_id": record.variant_activation_id,
                          "expected_revision_id": record.revision_id, "request_id": "activate"})
        messages, seen_mesh, seen_idle = [], False, False
        while not (seen_mesh and seen_idle):
            message = socket.receive_json()
            messages.append(message)
            assert message["type"] != "error", message
            seen_mesh |= message["type"] == "mesh" and message.get("request_id") == "activate"
            seen_idle |= message["type"] == "job_state" and message["job"] is None
        assert not any(message["type"] == "solve" for message in messages)
        assert execution["cancelled"] is True
        assert record.active_job is None
        assert record.last_solve is record.last_report is None
        assert record.reports == {}


def test_unbound_legacy_jobs_and_http_exports_fail_closed_after_switch(project, monkeypatch):
    client, record, fresh = project
    calls = []

    def stl(*args):
        calls.append("stl")
        return Response(b"test mesh", media_type="application/octet-stream")

    monkeypatch.setattr(export, "_build_stl", stl)
    assert client.get(f"/export/{record.id}/stl").status_code == 200
    fresh.create_variant(record.id, "Other", "current", record.revision_id)
    assert client.get(f"/export/{record.id}/stl").status_code == 409
    assert calls == ["stl"]
    assert client.get(f"/export/{record.id}/stl", headers={"X-Design-Revision": record.revision_id}).status_code == 200
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        document_reply(socket)
        for kind in ws.LONG_RUNNING:
            socket.send_json({"type": kind, "request_id": "legacy"})
            assert "expected_revision_id" in receive(socket, "error")["message"]
            assert record.active_job is None


@pytest.mark.parametrize("fmt", ["html", "md"])
@pytest.mark.parametrize("identity", ["query", "header", "both", "stale-query", "stale-header",
                                      "conflicting", "missing", "bad-query", "bad-header"])
def test_variant_report_downloads_accept_pinned_links_and_refuse_stale_or_conflicting_identities(project, fmt, identity):
    client, record, fresh = project
    old_identity = record.revision_id
    fresh.create_variant(record.id, "Report design", "current", record.revision_id)
    report = Report(title="Retained waterline", tier="geometry", quantities=[],
                    notes=["No numerical calculation was run in this fixture."],
                    provenance={"project_id": record.id, "revision_id": record.revision_id})
    record.last_report = record.reports["waterline"] = report
    headers, params = {}, {"kind": "waterline"}
    if identity in {"query", "both", "conflicting"}:
        params["expected_revision_id"] = record.revision_id
    if identity in {"header", "both"}:
        headers["X-Design-Revision"] = record.revision_id
    if identity == "stale-query":
        params["expected_revision_id"] = old_identity
    if identity in {"stale-header", "conflicting"}:
        headers["X-Design-Revision"] = old_identity
    if identity == "bad-query":
        params["expected_revision_id"] = "malformed"
    if identity == "bad-header":
        headers["X-Design-Revision"] = "malformed"
    response = client.get(f"/export/{record.id}/report.{fmt}", params=params, headers=headers)
    if identity in {"query", "header", "both"}:
        assert response.status_code == 200, response.text
        assert response.text == (report.to_html() if fmt == "html" else report.to_markdown())
        assert response.headers["X-Design-Revision"] == record.revision_id
    else:
        assert response.status_code == 409, response.text
        assert "Retained waterline" not in response.text
        if identity == "conflicting":
            assert "disagree" in response.json()["detail"]


@pytest.mark.parametrize("fmt", ["html", "md"])
def test_legacy_main_report_links_work_and_current_links_cannot_select_stale_reports(project, fmt):
    client, record, fresh = project
    report = Report(title="Original report", tier="geometry", quantities=[],
                    provenance={"project_id": record.id, "revision_id": record.revision_id})
    record.last_report = report
    legacy = client.get(f"/export/{record.id}/report.{fmt}")
    assert legacy.status_code == 200
    assert legacy.text == (report.to_html() if fmt == "html" else report.to_markdown())
    fresh.create_variant(record.id, "Different inputs", "current", record.revision_id)
    record.last_report = report  # Simulate an incorrectly retained old report.
    response = client.get(f"/export/{record.id}/report.{fmt}",
                          params={"expected_revision_id": record.revision_id})
    assert response.status_code == 409
    assert "earlier design revision" in response.json()["detail"]


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_migration_persists_main_once_and_retains_checkpoint_data(project, version):
    _, record, fresh = project
    if version == 2:
        fresh.save_revision(record.id, "Saved before upgrade", record.revision_id)
    envelope = json.loads(fresh.source(record.id))
    envelope["schema_version"] = version
    envelope.pop("material_catalog")
    envelope.pop("variants")
    envelope.pop("active_variant_id")
    if version == 1:
        envelope.pop("revisions")
    fresh._path(record.id).write_text(json.dumps(envelope), encoding="utf-8")
    first = storage.ProjectStore(fresh.directory).get(record.id)
    second = storage.ProjectStore(fresh.directory).get(record.id)
    assert first.active_variant_id == second.active_variant_id
    assert first.revision_id == second.revision_id == envelope["revision_id"]
    assert first.document.to_json() == second.document.to_json() == record.document.to_json()
    assert len(first.named_revisions) == (1 if version == 2 else 0)
    assert json.loads(fresh.source(record.id))["schema_version"] == storage.PROJECT_SCHEMA_VERSION


def test_failed_legacy_migration_does_not_cache_or_rewrite_source(project, monkeypatch):
    client, record, fresh = project
    envelope = json.loads(fresh.source(record.id))
    envelope["schema_version"] = 2
    envelope.pop("material_catalog")
    envelope.pop("variants")
    envelope.pop("active_variant_id")
    original = json.dumps(envelope).encode()
    fresh._path(record.id).write_bytes(original)
    fresh._records.pop(record.id)
    original_replace = Path.replace

    def fail(path, *args, **kwargs):
        if path.parent == fresh.directory and path.suffix == ".tmp":
            raise OSError("migration disk failure")
        return original_replace(path, *args, **kwargs)

    monkeypatch.setattr(Path, "replace", fail)
    reply = client.get(f"/projects/{record.id}/variants")
    assert reply.status_code == 409
    assert "migration disk failure" in reply.json()["detail"]
    assert record.id not in fresh._records
    assert fresh.source(record.id) == original
    assert not list(fresh.directory.glob("*.tmp"))


@pytest.mark.parametrize("damage", ["future", "empty", "duplicate", "missing-active", "head-identity", "head-inputs",
                                    "unknown-field", "bad-name", "bad-time", "missing-parent", "cycle",
                                    "missing-checkpoint", "checkpoint-lineage", "nonfinite", "invalid-brief"])
def test_invalid_variant_envelopes_keep_original_source_and_other_projects_available(project, damage):
    client, record, fresh = project
    checkpoint = fresh.save_revision(record.id, "Old", record.revision_id)
    fresh.create_variant(record.id, "Other", checkpoint["id"], record.revision_id)
    healthy = fresh.create("healthy")
    envelope = json.loads(fresh.source(record.id))
    active, main = envelope["variants"][-1], envelope["variants"][0]
    if damage == "future":
        envelope["schema_version"] = storage.PROJECT_SCHEMA_VERSION + 1
    elif damage == "empty":
        envelope["variants"] = []
    elif damage == "duplicate":
        envelope["variants"].append(copy.deepcopy(main))
    elif damage == "missing-active":
        envelope["active_variant_id"] = "0" * 32
    elif damage == "head-identity":
        active["head_revision_id"] = "0" * 32
    elif damage == "head-inputs":
        active["document"]["nodes"][0]["params"]["flag"] = 0  # False and 0 cannot count as matching.
    elif damage == "unknown-field":
        main["unknown"] = True
    elif damage == "bad-name":
        main["name"] = "bad\nname"
    elif damage == "bad-time":
        main["created_at"] = "2026-01-01T00:00:00+02:00"
    elif damage == "missing-parent":
        main["source_variant_id"] = "0" * 32
    elif damage == "cycle":
        main["source_variant_id"] = main["id"]
    elif damage == "missing-checkpoint":
        active["source_checkpoint_id"] = "0" * 32
    elif damage == "checkpoint-lineage":
        active["source_revision_id"] = "0" * 32
    elif damage == "nonfinite":
        main["document"]["nodes"][0]["params"]["size"][0] = float("inf")
    elif damage == "invalid-brief":
        main["document"]["brief"]["depth_m"] = -1
    original = json.dumps(envelope).encode()
    fresh._path(record.id).write_bytes(original)
    fresh._records.pop(record.id)
    listing = {item["id"]: item for item in client.get("/projects").json()}
    assert "load_error" in listing[record.id]
    assert "load_error" not in listing[healthy.id]
    assert client.get(f"/projects/{record.id}/variants").status_code == 409
    assert client.get(listing[record.id]["recovery_url"]).content == original
    assert fresh.source(record.id) == original
    assert record.id not in fresh._records
