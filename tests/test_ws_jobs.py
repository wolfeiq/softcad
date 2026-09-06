"""Long jobs run off the receive loop, so the socket can still be talked to.

`handle_ws` was a single `while True: receive_text()` awaiting
`_handle_message` inline. The CPU work was already offloaded with
`asyncio.to_thread`, so the event loop was never blocked — but the loop did
not reach `receive_text()` again until the job finished, so **no message
could arrive during one**. A sweep is 2N solves; cancel was structurally
impossible rather than merely unimplemented.

These use a controllable stand-in for the slow work rather than a real solve:
a timing test against a genuine solve is flaky, and what is being tested is
the dispatch, not the solver.
"""

import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

from softcad.api import ws as ws_module
from softcad.api.app import app


@pytest.fixture()
def project(tmp_path, monkeypatch):
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr(ws_module, "store", fresh)
    from softcad.api import routes as routes_module

    monkeypatch.setattr(routes_module, "store", fresh)

    client = TestClient(app)
    made = client.post("/projects", json={"name": "jobs", "seed": "loaded_finger"})
    return client, made.json()["id"]


def _drain_until(sock, wanted, limit=40):
    """Read messages until one of `wanted` arrives, returning it."""
    for _ in range(limit):
        msg = sock.receive_json()
        if msg.get("type") in wanted:
            return msg
    raise AssertionError(f"none of {wanted} arrived in {limit} messages")


def test_the_socket_answers_while_a_long_job_is_running(project, monkeypatch):
    """The invariance that was impossible before.

    A `solve` is dispatched, then a cheap `request_mesh` is sent while it is
    still running. The mesh must come back *before* the solve does — which it
    cannot if the receive loop is awaiting the solve inline.
    """
    client, pid = project
    release = threading.Event()

    async def slow_solve(websocket, record, msg):
        await websocket.send_json({"type": "solve_started"})
        await asyncio.to_thread(release.wait)
        await websocket.send_json({"type": "solve", "maxDisplacement": 1.0,
                                   "converged": True, "steps": 1, "quality": "preview",
                                   "vertices": [], "faces": [], "displacement": []})

    monkeypatch.setattr(ws_module, "_send_solve", slow_solve)

    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()          # document
        sock.receive_json()          # mesh

        sock.send_json({"type": "solve", "quality": "preview"})
        assert _drain_until(sock, {"solve_started"})["type"] == "solve_started"

        # the job is now in flight; the socket must still serve this
        sock.send_json({"type": "request_mesh"})
        mesh = _drain_until(sock, {"mesh", "solve"})
        assert mesh["type"] == "mesh", "the solve replied first — still serialised"

        release.set()
        assert _drain_until(sock, {"solve"})["type"] == "solve"


def test_cancel_stops_a_running_job(project, monkeypatch):
    """Cancel is the point of the dispatch, so it gets its own check."""
    client, pid = project
    release = threading.Event()
    finished = {"value": False}

    async def slow_solve(websocket, record, msg):
        await websocket.send_json({"type": "solve_started"})
        await asyncio.to_thread(release.wait)
        finished["value"] = True
        await websocket.send_json({"type": "solve"})

    monkeypatch.setattr(ws_module, "_send_solve", slow_solve)

    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "solve", "quality": "preview"})
        _drain_until(sock, {"solve_started"})

        sock.send_json({"type": "cancel"})
        cancelled = _drain_until(sock, {"cancelled"})
        assert cancelled["was_running"] is True
        assert cancelled["kind"] == "solve"

        # the job never completed, and the socket is still usable
        assert finished["value"] is False
        sock.send_json({"type": "request_mesh"})
        assert _drain_until(sock, {"mesh"})["type"] == "mesh"

        # Release the stand-in's worker thread *before* the socket closes.
        # Cancelling the task does not stop the thread `to_thread` waits on,
        # and closing the socket joins the executor — so a still-blocked
        # thread deadlocks the teardown rather than merely delaying it. Real
        # handlers offload work that finishes on its own; this one does not.
        release.set()


def test_cancelling_nothing_says_so_rather_than_erroring(project):
    client, pid = project
    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "cancel"})
        msg = _drain_until(sock, {"cancelled"})
        assert msg["was_running"] is False


def test_a_second_concurrent_job_is_refused_not_raced(project, monkeypatch):
    """Two jobs share one `record.document`.

    The second would recompile it under the first, and the symptom is a solve
    of a shape that never existed — a plausible wrong answer, which is the
    failure mode this project keeps finding. Refused rather than queued, so
    the user is told rather than left waiting twice as long.
    """
    client, pid = project
    release = threading.Event()

    async def slow_solve(websocket, record, msg):
        await websocket.send_json({"type": "solve_started"})
        await asyncio.to_thread(release.wait)

    monkeypatch.setattr(ws_module, "_send_solve", slow_solve)

    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "solve", "quality": "preview"})
        _drain_until(sock, {"solve_started"})

        sock.send_json({"type": "solve", "quality": "preview"})
        err = _drain_until(sock, {"error"})
        assert "already running" in err["message"]

        release.set()


def test_short_messages_stay_inline_so_their_order_is_kept(project):
    """Only long jobs are dispatched.

    `set_param` after `add_node` must still apply to the node that was just
    added; running the cheap messages concurrently would let one overtake the
    other and edit a node the document does not have yet.
    """
    assert "set_param" not in ws_module.LONG_RUNNING
    assert "add_node" not in ws_module.LONG_RUNNING
    # Exact, not a subset check: a cheap message added to this set silently
    # loses its ordering guarantee, which is the failure this test exists for.
    assert ws_module.LONG_RUNNING == frozenset(
        {"solve", "animate", "compare_materials", "run_analysis"})

    client, pid = project
    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "add_node", "node_type": "Box",
                        "params": {"size": [10, 10, 10]}, "set_root": True})
        doc = _drain_until(sock, {"document"})
        node_id = doc["order"][-1]

        # `set_param` replies with a mesh, and would reply with an *error* if
        # it had overtaken the `add_node` — the node id would not exist yet.
        # So "a mesh, not an error" is the ordering assertion.
        sock.send_json({"type": "set_param", "node_id": node_id,
                        "key": "size", "value": [20, 20, 20], "commit": True})
        assert _drain_until(sock, {"mesh", "error"})["type"] == "mesh"

    stored = client.get(f"/projects/{pid}").json()
    sized = [n for n in stored["nodes"] if n["id"] == node_id][0]
    assert sized["params"]["size"] == [20, 20, 20]
