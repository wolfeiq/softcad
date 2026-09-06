"""One transport for every analysis: `run_analysis` in, `analysis` out.

Two message types rather than ten, so adding an analysis is a registry entry
instead of a protocol change. What is tested here is the *wire*, not the
sweep — `test_harness.py` and `test_sweep.py` already check that the numbers
are right, and running a real sweep here would be 2N solves to verify a JSON
shape.

The field that matters is `certifiable`, and it is deliberately not the same
as "the job finished". A sweep whose trend does not clear its own
discretisation noise ran perfectly and means nothing.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import ws as ws_module
from softcad.api.app import app
from softcad.report import TIER_ENVELOPES
from softcad.sim import harness as harness_module
from softcad.sim.sweep import SweepResult

VALUES = np.array([8.0, 12.0, 16.0, 22.0])


def _strong_trend():
    """A real trend: response moves 3x while the two resolutions agree to ~2%."""
    responses = np.array([8.0, 3.0, 1.6, 1.0])
    return SweepResult(parameter="size", values=VALUES, responses=responses,
                       alternate=responses * 1.02)


def _noise_dominated():
    """A flat response whose two resolutions disagree by more than it moves."""
    responses = np.array([1.00, 1.01, 0.99, 1.00])
    return SweepResult(parameter="size", values=VALUES, responses=responses,
                       alternate=responses * 1.30)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    from softcad.api import routes as routes_module
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr(ws_module, "store", fresh)
    monkeypatch.setattr(routes_module, "store", fresh)
    client = TestClient(app)
    made = client.post("/projects", json={"name": "analysis", "seed": "loaded_finger"})
    return client, made.json()["id"]


def _run(client, pid, monkeypatch, result, **overrides):
    monkeypatch.setattr(harness_module, "sweep_document",
                        lambda *a, **k: result)
    params = {"node_id": "n", "parameter": "size", "values": list(VALUES)}
    params.update(overrides)
    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()          # document
        sock.receive_json()          # mesh
        sock.send_json({"type": "run_analysis", "kind": "parameter_sweep",
                        "request_id": "r1", "params": params})
        seen = []
        for _ in range(20):
            msg = sock.receive_json()
            seen.append(msg)
            if msg.get("type") in {"analysis", "error"}:
                return msg, seen
    raise AssertionError("no analysis or error arrived")


def test_a_real_trend_comes_back_certifiable_with_both_traces(project, monkeypatch):
    client, pid = project
    msg, seen = _run(client, pid, monkeypatch, _strong_trend())

    assert msg["type"] == "analysis"
    assert msg["request_id"] == "r1"
    assert msg["certifiable"] is True

    # progress arrives before the result, and counts both resolutions
    progress = [m for m in seen if m["type"] == "analysis_progress"]
    assert progress and progress[0]["total"] == 2 * len(VALUES)

    # both traces travel, so the gap between them — which IS the noise floor —
    # can be drawn rather than collapsed into a flag
    assert len(msg["series"]) == 2
    assert "alternate" in msg["series"][1]["name"]
    assert len(msg["series"][0]["ys"]) == len(VALUES)


def test_a_noise_dominated_sweep_is_not_certifiable(project, monkeypatch):
    """It ran, it returned numbers, and it is not an answer.

    This is the distinction the whole reporting layer exists for: `certifiable`
    keys on whether the trend clears the sweep's own discretisation noise, not
    on whether the job completed.
    """
    client, pid = project
    result = _noise_dominated()
    assert result.trustworthy is False        # the premise of the test

    msg, _ = _run(client, pid, monkeypatch, result)
    assert msg["type"] == "analysis"
    assert msg["certifiable"] is False
    assert any("does not clear" in n for n in msg["notes"])

    # the number still travels — suppressing it would hide the evidence — but
    # its quantity carries the failed check
    assert msg["quantities"][0]["trustworthy"] is False
    assert msg["quantities"][0]["mark"], "an unverified number must carry a mark"


def test_every_quantity_on_the_wire_carries_a_basis(project, monkeypatch):
    """`Quantity.__post_init__` refuses an empty basis, and `to_dict` is the
    only way one reaches the client — so the guarantee travels for free.

    The frontend must never construct one: constructing it is what enforces
    the rule, and a client free to build its own could pick the flattering
    `trustworthy` flag.
    """
    client, pid = project
    msg, _ = _run(client, pid, monkeypatch, _strong_trend())
    assert msg["quantities"]
    for q in msg["quantities"]:
        assert q["basis"].strip(), q
        assert set(q) >= {"name", "value", "unit", "basis", "trustworthy",
                          "uncertainty", "location", "qualified", "mark", "rendered"}


def test_the_envelope_travels_with_the_result(project, monkeypatch):
    """A number without its envelope is the thing `report.py` exists to stop."""
    client, pid = project
    msg, _ = _run(client, pid, monkeypatch, _strong_trend())
    env = msg["envelope"]
    assert env["summary"] == TIER_ENVELOPES["tier1"].summary()
    assert env["caveats"], "an envelope with no caveats is not this project's"
    assert 0.0 < env["low"] <= env["high"] <= 1.0


def test_an_unknown_analysis_kind_is_refused(project, monkeypatch):
    client, pid = project
    monkeypatch.setattr(harness_module, "sweep_document", lambda *a, **k: _strong_trend())
    with client.websocket_connect(f"/ws/{pid}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "run_analysis", "kind": "vibes",
                        "request_id": "r2", "params": {}})
        for _ in range(10):
            msg = sock.receive_json()
            if msg["type"] == "error":
                assert "unknown analysis kind" in msg["message"]
                assert msg["request_id"] == "r2"
                return
    raise AssertionError("an unknown kind was not refused")


def test_an_analysis_is_cancellable_like_any_other_long_job():
    """A sweep is 2N solves; it has to be interruptible.

    C3 made long jobs cancellable by dispatching them off the receive loop.
    An analysis that was not in that set would block the socket for minutes
    and reintroduce exactly the problem C3 removed.
    """
    assert "run_analysis" in ws_module.LONG_RUNNING


def test_the_geometry_envelope_exists_so_tier_never_becomes_optional():
    """An analysis reporting pure geometry still has to name an envelope.

    Making `tier` optional for those would quietly end "no report without a
    stated envelope" for a whole class of results.
    """
    geometry = TIER_ENVELOPES["geometry"]
    assert geometry.fraction_of_closed_form == (1.0, 1.0)   # exact in the continuum
    assert geometry.caveats                                  # but not unqualified
    assert "no solver" in geometry.basis
