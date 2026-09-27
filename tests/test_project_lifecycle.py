"""Project files and asynchronous results stay attached to the right design."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import export, routes, store as storage, ws
from softcad.api.app import app
from softcad.api.seeds import loaded_finger
from softcad.tree.document import Document
from softcad.tree.nodes import BoxNode


class Socket:
    def __init__(self):
        self.messages = []

    async def send_json(self, payload):
        self.messages.append(payload)

    async def send_text(self, text):
        self.messages.append(json.loads(text))


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    doc = Document()
    doc.add(BoxNode(params={"size": [10, 10, 10]}))
    record = fresh.create("lifecycle", doc)

    async def quick_mesh(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})

    # These tests exercise persistence/transport ordering, not meshing.
    monkeypatch.setattr(ws, "_send_mesh", quick_mesh)
    return fresh, record


def receive(socket, kind):
    for _ in range(30):
        message = socket.receive_json()
        if message["type"] == kind:
            return message
        assert message["type"] != "error", message
    raise AssertionError(f"no {kind} response")


@pytest.mark.parametrize("bad_id", ["..\\outside", "../outside", "/outside", "C:\\outside",
                                      "abc", "", "a" * 13, "A" * 12])
def test_storage_rejects_paths_even_when_cached(project, tmp_path, bad_id):
    fresh, record = project
    outside = tmp_path / "outside.json"
    outside.write_text("keep me", encoding="utf-8")
    fresh._records[bad_id] = record
    for operation in (fresh.get, fresh.save, fresh.delete, fresh._load):
        with pytest.raises(FileNotFoundError):
            operation(bad_id)
    assert outside.read_text(encoding="utf-8") == "keep me"
    assert bad_id in fresh._records


def test_delete_cannot_escape_projects_over_http(project, tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text("keep me", encoding="utf-8")
    client = TestClient(app)
    assert client.delete("/projects/..%5coutside").status_code == 404
    assert client.get("/projects/..%5coutside").status_code == 404
    assert client.post("/projects/..%5coutside/pick", json={"point": [0, 0, 0]}).status_code == 404
    assert outside.read_text(encoding="utf-8") == "keep me"


def test_storage_rejects_a_symlink_outside_its_directory(project, tmp_path):
    fresh, record = project
    outside = tmp_path / "outside.json"
    outside.write_text("keep me", encoding="utf-8")
    path = fresh.directory / "abcdefabcdef.json"
    try:
        path.symlink_to(outside)
    except OSError:
        pytest.skip("this Windows account cannot create file symlinks")
    for operation in (fresh.get, fresh.save, fresh.delete):
        with pytest.raises(FileNotFoundError):
            operation("abcdefabcdef")
    assert outside.read_text(encoding="utf-8") == "keep me"


def test_undo_redo_survive_reopening_and_acknowledge_revision(project):
    fresh, record = project
    client = TestClient(app)
    node = record.document.root_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        assert receive(socket, "document")["revision"] == 0
        receive(socket, "mesh")
        for command, size, revision in [
            ({"type": "set_param", "node_id": node, "key": "size", "value": [20, 10, 10]}, 20, 1),
            ({"type": "undo"}, 10, 2), ({"type": "redo"}, 20, 3),
        ]:
            request = f"edit-{revision}"
            socket.send_json({**command, "request_id": request})
            ack = receive(socket, "document")
            assert (ack["revision"], ack["request_id"]) == (revision, request)
            receive(socket, "mesh")
            reopened = storage.ProjectStore(fresh.directory).get(record.id)
            assert reopened.document.get_node(node).params["size"][0] == size
        socket.send_json({"type": "redo", "request_id": "noop"})
        assert receive(socket, "document")["request_id"] == "noop"


def test_edits_are_broadcast_to_other_project_connections(project):
    _, record = project
    with TestClient(app) as client, client.websocket_connect(f"/ws/{record.id}") as first:
        receive(first, "document")
        receive(first, "mesh")
        with client.websocket_connect(f"/ws/{record.id}") as second:
            receive(second, "document")
            receive(second, "mesh")
            first.send_json({"type": "set_param", "node_id": record.document.root_id,
                             "key": "size", "value": [30, 10, 10], "request_id": "other-edit"})
            for socket in (first, second):
                ack = receive(socket, "document")
                assert ack["revision"] == 1
                assert ack["request_id"] == "other-edit"
                assert ack["nodes"][0]["params"]["size"][0] == 30


def test_cancelled_job_uses_a_clone_and_cannot_publish_after_an_edit(project, monkeypatch):
    _, record = project
    first, second = Socket(), Socket()
    record.connections.update([first, second])
    original = record.document.to_json()

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def delayed(socket, working, msg):
            assert working is not record
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                # Simulate a late callback from native work after cancellation.
                await release.wait()
            assert working.document.to_json() == original
            working.last_report = object()
            working.reports["waterline"] = working.last_report
            await socket.send_json({"type": "analysis_progress", "done": 1, "total": 1})
            await socket.send_json({"type": "analysis", "kind": "waterline"})

        monkeypatch.setattr(ws, "_run_analysis", delayed)
        job = {}
        await ws._start_job(first, record, {"type": "run_analysis", "request_id": "old"}, job)
        await entered.wait()
        other_job = {}
        await ws._start_job(second, record, {"type": "solve", "request_id": "second"}, other_job)
        assert second.messages[-1]["type"] == "error"
        assert second.messages[-1]["request_id"] == "second"
        await ws._handle_message(second, record, {"type": "set_param", "node_id": record.document.root_id,
                                                 "key": "size", "value": [20, 10, 10], "request_id": "edit"})
        await asyncio.sleep(0)
        release.set()
        await job["task"]
        assert record.last_report is None and record.reports == {}
        assert not any(m["type"] in {"analysis", "analysis_progress"} for m in first.messages)
        cancellation = next(m for m in first.messages if m["type"] == "cancelled")
        assert cancellation["request_id"] == "old"
        assert record.active_job is None

    asyncio.run(scenario())


def test_successful_job_is_retained_before_its_reply(project, monkeypatch):
    _, record = project
    report = object()

    class ExportingSocket(Socket):
        async def send_json(self, payload):
            if payload["type"] == "analysis":
                assert record.last_report is report
                assert record.reports["waterline"] is report
            await super().send_json(payload)

    socket = ExportingSocket()

    async def analysis(response, working, msg):
        working.last_report = report
        working.reports["waterline"] = report
        await response.send_json({"type": "analysis", "kind": "waterline"})

    monkeypatch.setattr(ws, "_run_analysis", analysis)

    async def scenario():
        job = {}
        await ws._start_job(socket, record, {"type": "run_analysis", "request_id": "new"}, job)
        await job["task"]

    asyncio.run(scenario())
    assert socket.messages[-1]["request_id"] == "new"
    assert socket.messages[-1]["revision"] == 0


def test_direct_solve_does_not_stamp_old_results_with_new_geometry(monkeypatch):
    record = storage.ProjectRecord("test", "test", loaded_finger())
    socket = Socket()

    async def worker(*args, **kwargs):
        record.document.set_param(record.document.node_ids[0], "size", [99, 12, 20])
        record.invalidate_solve()
        points = np.zeros((4, 3))
        return (SimpleNamespace(vertices=points, tets=np.array([[0, 1, 2, 3]])),
                SimpleNamespace(positions=points)), []

    monkeypatch.setattr(ws, "_run_in_worker", worker)
    asyncio.run(ws._send_solve(socket, record, {"quality": "preview"}))
    assert record.last_solve is None
    assert socket.messages[-1]["type"] == "error"
    assert "changed" in socket.messages[-1]["message"]


def test_empty_project_solve_is_a_clear_refusal():
    record = storage.ProjectRecord("test", "empty", Document())
    socket = Socket()
    asyncio.run(ws._send_solve(socket, record, {}))
    assert socket.messages == [{"type": "error", "message": "nothing to solve: add geometry and a FixedSupport first"}]


def test_late_cancel_cannot_stop_a_newer_request(project, monkeypatch):
    _, record = project
    socket = Socket()

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def solve(response, working, msg):
            entered.set()
            await release.wait()

        monkeypatch.setattr(ws, "_send_solve", solve)
        job = {}
        await ws._start_job(socket, record, {"type": "solve", "request_id": "A"}, job)
        await entered.wait()
        await ws._cancel_job(ws._ResponseSocket(socket, record, "A"), job)
        with pytest.raises(asyncio.CancelledError):
            await job["task"]
        entered.clear()
        await ws._start_job(socket, record, {"type": "solve", "request_id": "B"}, job)
        await entered.wait()
        await ws._cancel_job(ws._ResponseSocket(socket, record, "A"), job)
        assert not job["task"].done()
        assert not job["execution"]["cancelled"]
        assert socket.messages[-1]["was_running"] is False
        release.set()
        await job["task"]

    asyncio.run(scenario())
