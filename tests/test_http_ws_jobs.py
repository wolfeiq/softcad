"""Exports and calculations share admission, snapshots and cancellation.

Controlled workers exercise the real HTTP/WebSocket routes without solving a
physical model. Worker event waits are bounded, and cleanup releases blocked workers.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading

import pytest
from fastapi.testclient import TestClient

from softcad.api import export, routes, store as storage, ws
from softcad.api.app import app
from softcad.tree.document import Document
from softcad.tree.nodes import BoxNode


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    document.add(BoxNode(params={"size": [10, 10, 10]}))
    record = fresh.create("shared jobs", document)

    async def quick_mesh(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})

    monkeypatch.setattr(ws, "_send_mesh", quick_mesh)
    with TestClient(app) as client:
        yield client, record, fresh


def receive(socket, kind, predicate=lambda message: True):
    for _ in range(40):
        message = socket.receive_json()
        if message["type"] == kind and predicate(message):
            return message
    raise AssertionError(f"no matching {kind} among 40 messages")


def connect(client, record):
    return client.websocket_connect(f"/ws/{record.id}?jobs=1")


def initial(socket):
    document = receive(socket, "document")
    receive(socket, "mesh")
    return document


@contextmanager
def blocked_stl(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    seen = []

    def build(field, resolution):
        seen.append(field)
        entered.set()
        assert release.wait(8), "test did not release export worker"
        return b"controlled STL"

    monkeypatch.setattr(export, "_stl_bytes", build)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            yield pool, entered, release, seen
        finally:
            release.set()


EXPORTS = [
    ("GET", "stl", None), ("GET", "usd", None),
    ("POST", "undercuts", {}), ("POST", "mold", {}),
    ("POST", "volume", {"mode": "labels"}),
    ("POST", "wall", {}),
    ("POST", "shrinkage", {"shrinkage": 0.02, "kind": "linear"}),
]


@pytest.mark.parametrize("method,endpoint,body", EXPORTS)
def test_http_job_blocks_every_other_computational_export(project, monkeypatch, method, endpoint, body):
    client, record, _ = project
    with blocked_stl(monkeypatch) as (pool, entered, release, seen):
        first = pool.submit(client.get, f"/export/{record.id}/stl")
        assert entered.wait(5)
        second = client.request(method, f"/export/{record.id}/{endpoint}", json=body)
        assert second.status_code == 409, second.text
        assert "running" in second.json()["detail"]
        assert len(seen) == 1
        release.set()
        result = first.result(timeout=5)
    assert result.status_code == 200
    assert result.content == b"controlled STL"
    assert result.headers["content-disposition"] == f'attachment; filename="{record.id}.stl"'
    assert result.headers["x-project-revision"] == "0"
    assert result.headers["x-job-id"]


def test_http_job_blocks_ws_and_is_visible_to_existing_and_new_viewers(project, monkeypatch):
    client, record, _ = project
    with connect(client, record) as first:
        initial(first)
        with blocked_stl(monkeypatch) as (pool, entered, release, _):
            request = pool.submit(client.get, f"/export/{record.id}/stl",
                                  headers={"X-Request-ID": "export-A", "X-Project-Revision": "0"})
            assert entered.wait(5)
            state = receive(first, "job_state")
            assert state["job"]["request_id"] == "export-A"
            assert state["job"]["state"] == "running"
            with connect(client, record) as second:
                document = initial(second)
                assert document["job"] == state["job"]
                assert document["generation"] == state["generation"]
                second.send_json({"type": "solve", "request_id": "blocked"})
                error = receive(second, "error")
                assert error["request_id"] == "blocked"
                assert "already running" in error["message"]
                release.set()
                result = request.result(timeout=5)
                for viewer in (first, second):
                    idle = receive(viewer, "job_state", lambda m: m["job"] is None)
                    assert idle["generation"] > state["generation"]
            assert result.status_code == 200


def test_ws_job_blocks_http_and_cancel_drains_before_accepting_replacement(project, monkeypatch):
    client, record, _ = project
    entered, release = threading.Event(), threading.Event()

    def calculate():
        entered.set()
        assert release.wait(8)

    async def solve(socket, working, message):
        await ws._run_in_worker(calculate)
        await socket.send_json({"type": "solve", "sentinel": "must not publish"})

    monkeypatch.setattr(ws, "_send_solve", solve)
    monkeypatch.setattr(export, "_stl_bytes", lambda *args: b"new export")
    try:
        with connect(client, record) as first, connect(client, record) as second:
            initial(first)
            initial(second)
            first.send_json({"type": "solve", "request_id": "solve-A"})
            assert entered.wait(5)
            state = receive(second, "job_state")
            conflict = client.get(f"/export/{record.id}/stl")
            assert conflict.status_code == 409
            second.send_json({"type": "cancel", "job_id": state["job"]["id"]})
            cancelling = receive(second, "job_state", lambda m: m["job"] and m["job"]["state"] == "cancelling")
            assert cancelling["job"]["id"] == state["job"]["id"]
            # A second cancel cannot abandon a native worker still draining.
            second.send_json({"type": "cancel", "job_id": state["job"]["id"]})
            assert client.get(f"/export/{record.id}/stl").status_code == 409
            release.set()
            receive(second, "job_state", lambda m: m["job"] is None)
            messages = []
            while True:
                message = first.receive_json()
                messages.append(message)
                if message["type"] == "job_state" and message["job"] is None:
                    break
            assert all(message["type"] != "solve" for message in messages)
            assert client.get(f"/export/{record.id}/stl").status_code == 200
    finally:
        release.set()


def test_other_viewer_can_cancel_http_job_and_late_cancel_cannot_stop_next_job(project, monkeypatch):
    client, record, _ = project
    with connect(client, record) as socket:
        initial(socket)
        with blocked_stl(monkeypatch) as (pool, entered, release, _):
            request = pool.submit(client.get, f"/export/{record.id}/stl", headers={"X-Request-ID": "A"})
            assert entered.wait(5)
            old = receive(socket, "job_state")["job"]
            socket.send_json({"type": "cancel", "job_id": old["id"]})
            receive(socket, "job_state", lambda m: m["job"] and m["job"]["state"] == "cancelling")
            assert client.get(f"/export/{record.id}/stl").status_code == 409
            release.set()
            assert request.result(timeout=5).status_code == 409
            receive(socket, "job_state", lambda m: m["job"] is None)

        with blocked_stl(monkeypatch) as (pool, entered, release, _):
            request = pool.submit(client.get, f"/export/{record.id}/stl", headers={"X-Request-ID": "B"})
            assert entered.wait(5)
            current = receive(socket, "job_state")["job"]
            assert current["id"] != old["id"]
            socket.send_json({"type": "cancel", "job_id": old["id"]})
            acknowledgement = receive(socket, "cancelled")
            assert acknowledgement["was_running"] is False
            assert acknowledgement["job"]["id"] == current["id"]
            assert acknowledgement["generation"] == record.job_generation
            release.set()
            assert request.result(timeout=5).status_code == 200


def test_edit_then_undo_invalidates_export_even_when_geometry_matches(project, monkeypatch):
    client, record, _ = project
    original = record.document.to_json()
    with connect(client, record) as socket:
        initial(socket)
        with blocked_stl(monkeypatch) as (pool, entered, release, seen):
            request = pool.submit(client.get, f"/export/{record.id}/stl")
            assert entered.wait(5)
            receive(socket, "job_state")
            socket.send_json({"type": "set_param", "node_id": record.document.root_id,
                              "key": "size", "value": [20, 10, 10], "request_id": "edit"})
            assert receive(socket, "document")["revision"] == 1
            socket.send_json({"type": "undo", "request_id": "undo"})
            assert receive(socket, "document")["revision"] == 2
            assert record.document.to_json() == original
            # The compiled snapshot still describes the initial 10 mm box.
            import numpy as np
            assert float(np.asarray(seen[0](np.array([[6., 0., 0.]])))[0]) == pytest.approx(1.)
            release.set()
            response = request.result(timeout=5)
            assert response.status_code == 409
            assert "STL" not in response.text


def test_stale_revision_is_rejected_before_worker_and_errors_release_admission(project, monkeypatch):
    client, record, _ = project
    calls = []

    def fail(*args):
        calls.append(True)
        raise ValueError("controlled failure")

    monkeypatch.setattr(export, "_stl_bytes", fail)
    response = client.get(f"/export/{record.id}/stl", headers={"X-Project-Revision": "9"})
    assert response.status_code == 409
    assert calls == []
    # Export's established error mapping remains independently covered by its
    # route tests; this check concerns release after an uncaught worker error.
    with pytest.raises(ValueError, match="controlled failure"):
        client.get(f"/export/{record.id}/stl")
    assert record.active_job is None
    monkeypatch.setattr(export, "_stl_bytes", lambda *args: b"recovered")
    assert client.get(f"/export/{record.id}/stl").content == b"recovered"


def test_different_projects_queue_on_one_worker(project, monkeypatch):
    client, first, fresh = project
    second = fresh.create("another project", Document.from_json(first.document.to_json()))
    with blocked_stl(monkeypatch) as (pool, entered, release, seen):
        first_request = pool.submit(client.get, f"/export/{first.id}/stl")
        assert entered.wait(5)
        with connect(client, second) as socket:
            initial(socket)
            second_request = pool.submit(client.get, f"/export/{second.id}/stl")
            receive(socket, "job_state")
            assert len(seen) == 1, "a second numerical worker ran concurrently"
            release.set()
            assert first_request.result(timeout=5).status_code == 200
            assert second_request.result(timeout=5).status_code == 200
            assert len(seen) == 2


def test_cancelling_a_queued_export_discards_it_before_computation(project, monkeypatch):
    client, first, fresh = project
    second = fresh.create("queued project", Document.from_json(first.document.to_json()))
    with blocked_stl(monkeypatch) as (pool, entered, release, seen):
        first_request = pool.submit(client.get, f"/export/{first.id}/stl")
        assert entered.wait(5)
        with connect(client, second) as socket:
            initial(socket)
            queued_request = pool.submit(client.get, f"/export/{second.id}/stl")
            queued = receive(socket, "job_state")["job"]
            socket.send_json({"type": "cancel", "job_id": queued["id"]})
            receive(socket, "cancelled")
            release.set()
            assert first_request.result(timeout=5).status_code == 200
            assert queued_request.result(timeout=5).status_code == 409
            assert len(seen) == 1, "cancelled queued export still computed"


def test_disconnecting_ws_owner_suppresses_result_and_keeps_worker_admission(project, monkeypatch):
    client, record, _ = project
    entered, release = threading.Event(), threading.Event()

    def calculate():
        entered.set()
        assert release.wait(8)

    async def solve(socket, working, message):
        await ws._run_in_worker(calculate)
        working.last_report = object()
        await socket.send_json({"type": "analysis", "kind": "sentinel"})

    monkeypatch.setattr(ws, "_send_solve", solve)
    try:
        with connect(client, record) as observer:
            initial(observer)
            with connect(client, record) as owner:
                initial(owner)
                owner.send_json({"type": "solve", "request_id": "disconnect-me"})
                assert entered.wait(5)
                receive(observer, "job_state")
            receive(observer, "job_state", lambda m: m["job"] and m["job"]["state"] == "cancelling")
            assert client.get(f"/export/{record.id}/stl").status_code == 409
            release.set()
            receive(observer, "job_state", lambda m: m["job"] is None)
            assert record.last_report is None
    finally:
        release.set()


def test_http_disconnect_marks_cancelling_until_native_work_exits(project, monkeypatch):
    _, record, _ = project
    entered, release = threading.Event(), threading.Event()

    def build(*args):
        entered.set()
        assert release.wait(8)
        return b"must not deliver disconnected export"

    monkeypatch.setattr(export, "_stl_bytes", build)

    async def scenario():
        disconnected = asyncio.Event()
        sent_request = False
        responses = []

        async def incoming():
            nonlocal sent_request
            if not sent_request:
                sent_request = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def outgoing(message):
            responses.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "GET", "scheme": "http", "path": f"/export/{record.id}/stl",
                 "raw_path": f"/export/{record.id}/stl".encode(), "query_string": b"",
                 "headers": [], "server": ("test", 80), "client": ("test", 1234), "root_path": ""}
        request = asyncio.create_task(app(scope, incoming, outgoing))

        async def until(predicate):
            async with asyncio.timeout(3):
                while not predicate():
                    await asyncio.sleep(0.01)

        try:
            await until(entered.is_set)
            disconnected.set()
            await until(lambda: record.active_job and record.active_job["cancelled"])
            assert record.active_job["state"] == "cancelling"
            release.set()
            await asyncio.wait_for(request, timeout=5)
            await until(lambda: record.active_job is None)
            assert not any(message.get("body") == b"must not deliver disconnected export" for message in responses)
        finally:
            release.set()
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)

    asyncio.run(scenario())


def test_cancel_can_arrive_before_http_admission_without_cancelling_another_request(project, monkeypatch):
    client, record, _ = project
    calls = []

    def build(*args):
        calls.append(True)
        return b"fresh request"

    monkeypatch.setattr(export, "_stl_bytes", build)
    with connect(client, record) as socket:
        initial(socket)
        socket.send_json({"type": "cancel", "request_id": "not-arrived-yet"})
        acknowledgement = receive(socket, "cancelled")
        assert acknowledgement["was_running"] is False
        assert acknowledgement["job"] is None
        assert acknowledgement["generation"] == 0
        response = client.get(f"/export/{record.id}/stl", headers={"X-Request-ID": "not-arrived-yet"})
        assert response.status_code == 409
        assert calls == []
        response = client.get(f"/export/{record.id}/stl", headers={"X-Request-ID": "fresh"})
        assert response.status_code == 200
        assert calls == [True]


def test_unrelated_viewer_disconnect_does_not_cancel_export(project, monkeypatch):
    client, record, _ = project
    with blocked_stl(monkeypatch) as (pool, entered, release, _):
        request = pool.submit(client.get, f"/export/{record.id}/stl")
        assert entered.wait(5)
        with connect(client, record) as viewer:
            assert initial(viewer)["job"] is not None
        assert not record.active_job["cancelled"]
        release.set()
        assert request.result(timeout=5).status_code == 200


def test_worker_compiles_its_reserved_document_even_after_live_edit(project, monkeypatch):
    client, record, _ = project
    entered, release = threading.Event(), threading.Event()
    original_compile = export._compile
    distances = []

    def delayed_compile(project_id):
        entered.set()
        assert release.wait(8)
        return original_compile(project_id)

    def build(field, resolution):
        import numpy as np
        distances.append(float(np.asarray(field(np.array([[6., 0., 0.]])))[0]))
        return b"obsolete snapshot"

    monkeypatch.setattr(export, "_compile", delayed_compile)
    monkeypatch.setattr(export, "_stl_bytes", build)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with connect(client, record) as socket:
                initial(socket)
                request = pool.submit(client.get, f"/export/{record.id}/stl")
                assert entered.wait(5)
                socket.send_json({"type": "set_param", "node_id": record.document.root_id,
                                  "key": "size", "value": [20, 10, 10], "request_id": "change"})
                assert receive(socket, "document")["revision"] == 1
                release.set()
                assert request.result(timeout=5).status_code == 409
                assert distances == pytest.approx([1.]), "worker compiled the edited 20 mm box"
        finally:
            release.set()
