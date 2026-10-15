"""Persistent authored intent and input identity, without numerical solves.

These tests exercise real storage and HTTP/WebSocket admission. Meshes and
calculations are replaced; no assertion treats saved intent as achieved physics.
"""

import copy
import asyncio
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError

import pytest
from fastapi.responses import Response
from fastapi.testclient import TestClient

from softcad.api import export, jobs, routes, store as storage, ws
from softcad.api.app import app
from softcad.design_brief import empty_brief, validate_brief
from softcad.report import Quantity
from softcad.tree.document import Document
from softcad.tree.nodes import BoxNode


def authored_brief():
    return {**empty_brief(), "morphology": "swimmer", "environment": "submerged",
            "fabrication": "cast", "targets": {"swim_speed": {"value": 75, "unit": "mm/s"},
                                                "tip_deflection": {"value": -2, "unit": "mm"}},
            "tether": True, "tether_length_m": 2.5, "water": "sea", "depth_m": 3.25,
            "current_m_s": [0.1, -0.2, 0], "mission_duration_s": 120, "notes": "Keep the tether."}


def box_document():
    document = Document()
    document.add(BoxNode(params={"size": [10, 20, 30]}))
    return document


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    record = fresh.create("brief fixture", box_document())

    async def quick_mesh(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})

    monkeypatch.setattr(ws, "_send_mesh", quick_mesh)
    monkeypatch.setattr(ws, "_node_notes", lambda record: {})
    with TestClient(app) as client:
        yield client, record, fresh


def receive(socket, kind):
    for _ in range(30):
        message = socket.receive_json()
        if message["type"] == kind:
            return message
        assert message["type"] != "error", message
    raise AssertionError(f"no {kind} among 30 messages")


def initial(socket):
    document = receive(socket, "document")
    receive(socket, "mesh")
    return document


def edit_brief(socket, identity, brief, request_id="brief-edit"):
    socket.send_json({"type": "set_brief", "request_id": request_id,
                      "expected_revision_id": identity, "brief": brief})
    ack = receive(socket, "document")
    mesh = receive(socket, "mesh")
    assert mesh["revision_id"] == ack["revision_id"]
    assert mesh["request_id"] == request_id
    return ack


def test_document_roundtrip_keeps_geometry_and_typed_brief_detached():
    document = box_document()
    geometry = json.loads(document.to_json())["nodes"]
    original = authored_brief()
    document.set_brief(original)
    original["targets"]["swim_speed"]["value"] = 999
    document.brief["targets"]["swim_speed"]["value"] = 111
    restored = Document.from_json(document.to_json())
    assert restored.brief == authored_brief()
    assert json.loads(restored.to_json())["nodes"] == geometry
    assert json.loads(restored.to_json())["schema_version"] == 1


@pytest.mark.parametrize("change", [
    {"schema_version": 2}, {"schema_version": True}, {"unknown": 1},
    {"water": "brine"}, {"morphology": "made-up"}, {"tether": 1},
    {"depth_m": -0.1}, {"depth_m": float("nan")}, {"depth_m": True},
    {"tether_length_m": float("inf")}, {"mission_duration_s": -1},
    {"current_m_s": [1, 2]}, {"current_m_s": [0, float("inf"), 0]},
    {"notes": ["not text"]}, {"targets": {"unknown": {"value": 1, "unit": "mm"}}},
    {"targets": {"reach": {"value": 1, "unit": "m"}}},
    {"targets": {"reach": {"value": float("nan"), "unit": "mm"}}},
    {"targets": {"reach": {"value": True, "unit": "mm"}}},
    {"depth_m": 10**400}, {"tether_length_m": 10**400}, {"mission_duration_s": 10**400},
    {"current_m_s": [0, 10**400, 0]}, {"targets": {"reach": {"value": 10**400, "unit": "mm"}}},
])
def test_invalid_brief_cannot_replace_valid_requirements(change):
    document = box_document()
    document.set_brief(authored_brief())
    before = document.to_json()
    with pytest.raises(ValueError):
        document.set_brief({**authored_brief(), **change})
    assert document.to_json() == before


def test_zero_conditions_and_signed_current_are_real_inputs():
    brief = validate_brief({**empty_brief(), "tether": False, "tether_length_m": 0,
                            "depth_m": 0, "mission_duration_s": 0, "current_m_s": [-1, 0, 2]})
    assert brief["tether"] is False
    assert brief["depth_m"] == 0
    assert brief["tether_length_m"] == 0
    assert brief["mission_duration_s"] == 0
    assert brief["current_m_s"] == [-1, 0, 2]


def test_describe_creates_persistent_requirements_without_claiming_targets(project, monkeypatch):
    client, _, fresh = project
    monkeypatch.setitem(routes.SEEDS, "swimmer", box_document)
    body = {"name": "my swimmer", "morphology": "swimmer", "environment": "submerged",
            "fabrication": "cast", "targets": {"swim_speed": 75}, "tether": False,
            "tether_length_m": 0, "water": "sea", "depth_m": 4,
            "current_m_s": [0, -0.5, 0], "mission_duration_s": 90, "notes": "test intent"}
    feasibility = client.post("/describe", json=body)
    assert feasibility.status_code == 200
    assert feasibility.json()["targets"][0]["verdict"] == "unmodelled"
    created = client.post("/describe/project", json=body)
    assert created.status_code == 200, created.text
    pid = created.json()["id"]
    saved = client.get(f"/projects/{pid}").json()
    restored = storage.ProjectStore(fresh.directory).get(pid)
    assert restored.document.brief == saved["brief"]
    assert restored.revision_id == saved["revision_id"]
    assert restored.document.brief["targets"] == {"swim_speed": {"value": 75, "unit": "mm/s"}}
    for key in ("tether", "tether_length_m", "water", "depth_m", "current_m_s", "mission_duration_s", "notes"):
        assert restored.document.brief[key] == body[key]


def test_legacy_migration_preserves_features_and_mints_identity_once(tmp_path):
    pid = "a" * 12
    document = json.loads(box_document().to_json())
    document.pop("schema_version")
    document.pop("brief")
    path = tmp_path / f"{pid}.json"
    path.write_text(json.dumps({"name": "legacy", "document": document}), encoding="utf-8")
    first = storage.ProjectStore(tmp_path).get(pid)
    second = storage.ProjectStore(tmp_path).get(pid)
    assert first.document.brief == empty_brief()
    assert json.loads(first.document.to_json())["nodes"] == document["nodes"]
    assert re.fullmatch("[0-9a-f]{32}", first.revision_id)
    assert second.revision_id == first.revision_id
    assert json.loads(path.read_text(encoding="utf-8"))["revision_id"] == first.revision_id


def test_concurrent_first_readers_share_one_migrated_record_and_saved_identity(tmp_path, monkeypatch):
    pid = "c" * 12
    path = tmp_path / f"{pid}.json"
    path.write_text(json.dumps({"name": "legacy", "document": json.loads(box_document().to_json())}), encoding="utf-8")
    fresh = storage.ProjectStore(tmp_path)
    first_entered, second_started, release = threading.Event(), threading.Event(), threading.Event()
    original_load = fresh._load
    loads = []

    def controlled_load(project_id):
        loads.append(project_id)
        if len(loads) == 1:
            first_entered.set()
            assert release.wait(5), "test did not release first load"
        return original_load(project_id)

    def second_reader():
        second_started.set()
        return fresh.get(pid)

    monkeypatch.setattr(fresh, "_load", controlled_load)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(fresh.get, pid)
        try:
            assert first_entered.wait(3)
            second = pool.submit(second_reader)
            assert second_started.wait(3)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.1)
        finally:
            release.set()
        a, b = first.result(timeout=3), second.result(timeout=3)
    assert a is b
    assert loads == [pid]
    assert json.loads(path.read_text(encoding="utf-8"))["revision_id"] == a.revision_id


@pytest.mark.parametrize("damage", ["project-version", "document-version", "brief-version", "invalid-unit",
                                    "overflow-depth", "overflow-target", "cycle", "bad-json"])
def test_unreadable_project_keeps_original_source_and_does_not_hide_healthy_projects(project, damage):
    client, healthy, fresh = project
    pid = "b" * 12
    data = {"schema_version": 1, "name": "keep original", "revision_id": "1" * 32,
            "document": json.loads(box_document().to_json())}
    if damage == "project-version":
        data["schema_version"] = 99
    elif damage == "document-version":
        data["document"]["schema_version"] = 99
    elif damage == "brief-version":
        data["document"]["brief"]["schema_version"] = 99
    elif damage == "invalid-unit":
        data["document"]["brief"]["targets"] = {"reach": {"value": 1, "unit": "m"}}
    elif damage == "overflow-depth":
        data["document"]["brief"]["depth_m"] = 10**400
    elif damage == "overflow-target":
        data["document"]["brief"]["targets"] = {"reach": {"value": 10**400, "unit": "mm"}}
    elif damage == "cycle":
        node = data["document"]["nodes"][0]
        node["inputs"] = [node["id"]]
    original = b"{unfinished" if damage == "bad-json" else json.dumps(data).encode()
    path = fresh.directory / f"{pid}.json"
    path.write_bytes(original)
    listing = client.get("/projects")
    assert listing.status_code == 200
    entries = {item["id"]: item for item in listing.json()}
    assert healthy.id in entries
    assert "load_error" not in entries[healthy.id]
    assert entries[pid]["recovery_url"] == f"/projects/{pid}/source"
    assert "not changed" in entries[pid]["load_error"]
    assert client.get(f"/projects/{pid}").status_code == 409
    with client.websocket_connect(f"/ws/{pid}") as socket:
        error = socket.receive_json()
        assert error["type"] == "error"
        assert error["recovery_url"] == entries[pid]["recovery_url"]
    recovered = client.get(entries[pid]["recovery_url"])
    assert recovered.status_code == 200
    assert recovered.content == original == path.read_bytes()
    assert pid not in fresh._records


def test_project_get_keeps_identity_and_document_coherent_during_ws_edit(project, monkeypatch):
    _, record, _ = project
    original_identity = record.revision_id
    original_json = record.document.to_json
    old_brief, new_brief = record.document.brief, authored_brief()
    edited = threading.Event()
    edit_messages = []

    class Socket:
        async def send_json(self, payload):
            edit_messages.append(payload)

        async def send_text(self, text):
            await self.send_json(json.loads(text))

    async def scenario():
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        scheduled = False
        edit_task = None

        async def edit():
            try:
                await ws._handle_message(ws._ResponseSocket(Socket(), record, "concurrent-edit"), record,
                                         {"type": "set_brief", "request_id": "concurrent-edit",
                                          "expected_revision_id": original_identity, "brief": new_brief})
            finally:
                edited.set()

        def begin_edit():
            nonlocal edit_task
            edit_task = asyncio.create_task(edit())

        def serialize_with_competing_edit():
            nonlocal scheduled
            if not scheduled:
                scheduled = True
                loop.call_soon_threadsafe(begin_edit)
                if threading.get_ident() != loop_thread:
                    # The historical sync GET runs in a worker. Ensure its
                    # competing WS edit lands after identity read but before
                    # document serialization, exposing the mixed response.
                    assert edited.wait(3), "competing edit did not finish"
            return original_json()

        monkeypatch.setattr(record.document, "to_json", serialize_with_competing_edit)
        responses = []

        async def incoming():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def outgoing(message):
            responses.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "GET", "scheme": "http", "path": f"/projects/{record.id}",
                 "raw_path": f"/projects/{record.id}".encode(), "query_string": b"",
                 "headers": [], "server": ("test", 80), "client": ("test", 1234), "root_path": ""}
        await asyncio.wait_for(app(scope, incoming, outgoing), timeout=5)
        async with asyncio.timeout(3):
            while edit_task is None:
                await asyncio.sleep(0)
            await edit_task
        assert responses[0]["status"] == 200
        return json.loads(b"".join(message.get("body", b"") for message in responses))

    payload = asyncio.run(scenario())
    assert edited.is_set()
    assert record.document.brief == new_brief
    assert record.revision_id != original_identity
    assert not any(message["type"] == "error" for message in edit_messages)
    expected = {original_identity: old_brief, record.revision_id: new_brief}
    assert payload["brief"] == expected[payload["revision_id"]]


def test_brief_edit_undo_redo_and_restart_keep_requirements_and_rotate_identity(project):
    client, record, fresh = project
    nodes = json.loads(record.document.to_json())["nodes"]
    identities = [record.revision_id]
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        assert initial(socket)["brief"] == empty_brief()
        ack = edit_brief(socket, identities[-1], authored_brief())
        identities.append(ack["revision_id"])
        assert ack["brief"] == authored_brief()
        assert ack["nodes"] == nodes
        for command, expected in (("undo", empty_brief()), ("redo", authored_brief())):
            socket.send_json({"type": command, "request_id": command})
            ack = receive(socket, "document")
            receive(socket, "mesh")
            assert ack["brief"] == expected
            assert ack["nodes"] == nodes
            identities.append(ack["revision_id"])
            reopened = storage.ProjectStore(fresh.directory).get(record.id)
            assert reopened.document.brief == expected
            assert reopened.revision_id == identities[-1]
    assert len(set(identities)) == 4


def test_stale_or_invalid_brief_edits_cannot_overwrite_newer_requirements(project):
    client, record, _ = project
    original_identity = record.revision_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        initial(socket)
        edit_brief(socket, original_identity, authored_brief())
        source = record.document.to_json()
        for request in ({"expected_revision_id": original_identity, "brief": empty_brief()},
                        {"brief": empty_brief()},
                        {"expected_revision_id": record.revision_id, "brief": {"depth_m": -1}}):
            socket.send_json({"type": "set_brief", "request_id": "refused", **request})
            error = receive(socket, "error")
            assert error["request_id"] == "refused"
            assert error["revision_id"] == record.revision_id
            assert record.document.to_json() == source


def test_job_snapshots_inherit_durable_identity_and_detect_identity_only_changes(project):
    _, record, _ = project
    record.document.set_brief(authored_brief())
    execution = jobs.admit(record, "solve", "fixture")
    assert execution["working"].revision_id == execution["revision_id"] == record.revision_id
    assert execution["working"].document.brief == authored_brief()
    assert jobs.state(record)["job"]["revision_id"] == record.revision_id
    assert jobs.current(record, execution)
    record.revision_id = "f" * 32
    assert not jobs.current(record, execution)
    record.active_job = None


@pytest.mark.parametrize("kind", ["solve", "animate", "compare_materials", "run_analysis"])
def test_every_long_job_refuses_stale_durable_identity_before_calculation(project, monkeypatch, kind):
    client, record, _ = project
    seen = []

    async def calculation(*args):
        seen.append(kind)

    monkeypatch.setattr(ws, "_handle_message", calculation)
    with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
        initial(socket)
        socket.send_json({"type": kind, "request_id": "old", "expected_revision_id": "0" * 32})
        error = receive(socket, "error")
        assert "revision changed" in error["message"]
        assert error["revision_id"] == record.revision_id
    assert seen == []
    assert record.active_job is None


@pytest.mark.parametrize("kind", ["buoyancy", "ballast_trim", "waterline", "level_trim", "depth_envelope", "cavity_load"])
def test_saved_environment_defaults_reach_analysis_and_retained_report_with_visible_origin(project, monkeypatch, kind):
    client, record, fresh = project
    record.document.set_brief(authored_brief())
    fresh.save(record.id)
    seen = []

    async def analysis(socket, working, message):
        seen.append(copy.deepcopy(message["params"]))
        ws._retain_report(working, "controlled result", "geometry", [], [], kind=kind)
        await socket.send_json({"type": "analysis", "kind": kind, "quantities": [], "notes": []})

    monkeypatch.setattr(ws, "_run_analysis", analysis)
    with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
        initial(socket)
        socket.send_json({"type": "run_analysis", "kind": kind, "request_id": "defaults",
                          "expected_revision_id": record.revision_id, "params": {}})
        result = receive(socket, "analysis")
        expected = {"water": "sea"}
        if kind in {"depth_envelope", "cavity_load"}:
            expected["depth_m"] = 3.25
        assert seen == [expected]
        assert result["input_defaults"] == expected
        assert result["revision_id"] == record.revision_id
        assert "Saved design brief" in result["notes"][-1]
        receive(socket, "job_state")
    report = record.reports[kind]
    assert "Saved design brief" in report.notes[-1]
    assert report.provenance == {"project_id": record.id, "revision_id": record.revision_id}
    for fmt in ("html", "md"):
        response = client.get(f"/export/{record.id}/report.{fmt}?kind={kind}")
        assert response.status_code == 200, response.text
        assert response.headers["x-design-revision"] == record.revision_id
        assert record.revision_id in response.text
        assert "Saved design brief" in response.text


@pytest.mark.parametrize("params", [{"water": "fresh", "depth_m": 0},
                                    {"water_density_kg_m3": 1100, "depth_m": 1},
                                    {"water": None, "depth_m": None}])
def test_explicit_analysis_overrides_are_not_replaced_by_saved_defaults(project, monkeypatch, params):
    client, record, _ = project
    record.document.set_brief(authored_brief())
    seen = []

    async def analysis(socket, working, message):
        seen.append(message["params"])
        await socket.send_json({"type": "analysis", "kind": "cavity_load", "notes": []})

    monkeypatch.setattr(ws, "_run_analysis", analysis)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        initial(socket)
        socket.send_json({"type": "run_analysis", "kind": "cavity_load", "params": params})
        assert "input_defaults" not in receive(socket, "analysis")
    assert seen == [params]


def test_http_identity_survives_restart_and_rejects_old_inputs_with_same_session_counter(project, monkeypatch):
    client, record, fresh = project
    original = record.revision_id
    record.document.set_brief(authored_brief())
    record.invalidate_solve()
    fresh.save(record.id)
    restarted = storage.ProjectStore(fresh.directory)
    monkeypatch.setattr(export, "store", restarted)
    restored = restarted.get(record.id)
    assert restored.revision == 0  # same session number as before the edit
    seen = []

    def build(pid):
        snapshot = export._record(pid)
        seen.append((snapshot.revision_id, snapshot.document.brief))
        return Response(b"fixture artifact", media_type="model/stl")

    monkeypatch.setattr(export, "_build_stl", build)
    path = f"/export/{record.id}/stl"
    stale = client.get(path, headers={"X-Design-Revision": original, "X-Project-Revision": "0"})
    assert stale.status_code == 409
    assert seen == []
    assert client.get(path, headers={"X-Design-Revision": "invalid"}).status_code == 400
    response = client.get(path, headers={"X-Design-Revision": restored.revision_id})
    assert response.status_code == 200
    assert response.content == b"fixture artifact"
    assert response.headers["x-design-revision"] == restored.revision_id
    assert seen == [(restored.revision_id, authored_brief())]
    assert client.get(path).status_code == 200  # existing untagged API clients


def test_report_identity_prevents_retained_result_from_being_relabelled_after_edit(project):
    client, record, _ = project
    ws._retain_report(record, "old geometry", "geometry",
                      [Quantity("probe", 2, "mm", "controlled fixture", trustworthy=False)],
                      [], kind="waterline")
    old_report = record.last_report
    old_identity = record.revision_id
    assert old_identity in old_report.to_html()
    assert old_identity in old_report.to_markdown()
    record.invalidate_solve()
    record.reports["waterline"] = old_report  # simulate a missed invalidation elsewhere
    record.last_report = old_report
    response = client.get(f"/export/{record.id}/report.md")
    assert response.status_code == 409
    assert "earlier design revision" in response.json()["detail"]


@pytest.mark.parametrize("fmt", ["html", "md"])
@pytest.mark.parametrize("selected_kind", [None, "waterline"])
def test_report_export_keeps_requested_revision_when_ws_replaces_retained_report(project, monkeypatch, fmt, selected_kind):
    _, record, _ = project
    original_identity = record.revision_id
    ws._retain_report(record, "Report for original inputs", "geometry",
                      [Quantity("probe", 2, "mm", "controlled fixture", trustworthy=False)],
                      [], kind="waterline")
    original_check = jobs.check_revision
    replaced = threading.Event()
    edit_messages = []

    class Socket:
        async def send_json(self, payload):
            edit_messages.append(payload)

        async def send_text(self, text):
            await self.send_json(json.loads(text))

    async def controlled_analysis(socket, working, message):
        ws._retain_report(working, "Report for replacement inputs", "geometry",
                          [Quantity("probe", 7, "mm", "controlled fixture", trustworthy=False)],
                          [], kind="waterline")
        await socket.send_json({"type": "analysis", "kind": "waterline", "notes": []})

    monkeypatch.setattr(ws, "_run_analysis", controlled_analysis)

    async def scenario():
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        scheduled = False
        edit_task = None

        async def edit_and_replace_report():
            try:
                response = ws._ResponseSocket(Socket(), record, "replace-report")
                await ws._handle_message(response, record,
                                         {"type": "set_brief", "expected_revision_id": original_identity,
                                          "brief": authored_brief(), "request_id": "replace-report"})
                await ws._handle_message(response, record,
                                         {"type": "run_analysis", "kind": "waterline", "params": {}})
            finally:
                replaced.set()

        def begin_edit():
            nonlocal edit_task
            edit_task = asyncio.create_task(edit_and_replace_report())

        def check_then_schedule_replacement(current_record, expected):
            nonlocal scheduled
            original_check(current_record, expected)
            if not scheduled:
                scheduled = True
                loop.call_soon_threadsafe(begin_edit)
                if threading.get_ident() != loop_thread:
                    # Historical sync export runs in a worker: force the edit
                    # and next result to land after validating A, before the
                    # route selects the retained report. Async cannot interleave.
                    assert replaced.wait(3), "replacement report did not publish"

        monkeypatch.setattr(jobs, "check_revision", check_then_schedule_replacement)
        responses = []

        async def incoming():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def outgoing(message):
            responses.append(message)

        path = f"/export/{record.id}/report.{fmt}"
        query = b"" if selected_kind is None else f"kind={selected_kind}".encode()
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "GET", "scheme": "http", "path": path, "raw_path": path.encode(),
                 "query_string": query, "headers": [(b"x-design-revision", original_identity.encode())],
                 "server": ("test", 80), "client": ("test", 1234), "root_path": ""}
        await asyncio.wait_for(app(scope, incoming, outgoing), timeout=5)
        async with asyncio.timeout(3):
            while edit_task is None:
                await asyncio.sleep(0)
            await edit_task
        assert responses[0]["status"] == 200
        return dict(responses[0]["headers"]), b"".join(message.get("body", b"") for message in responses).decode()

    headers, body = asyncio.run(scenario())
    assert replaced.is_set()
    assert record.revision_id != original_identity
    assert record.last_report.title == "Report for replacement inputs"
    assert not any(message["type"] == "error" for message in edit_messages)
    assert headers[b"x-design-revision"].decode() == original_identity
    assert "Report for original inputs" in body
    assert "Report for replacement inputs" not in body
    assert original_identity in body
