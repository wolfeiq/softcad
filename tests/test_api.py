"""M1 backend: project CRUD over REST + the live edit loop over WebSocket."""

import pytest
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


@pytest.mark.solve  # measured 245s
def test_material_comparison_shares_one_scale_and_one_surface(tmp_path, monkeypatch):
    """The payload's shape carries the guarantee: geometry and labels are sent
    once because they are identical by construction, and every displacement
    array is normalized against the peak across ALL materials.

    Per-material normalization is the failure to avoid here. It would paint
    the stiffest part in exactly the same colours as the softest and make a
    17x difference in deflection look like no difference at all — which is
    the false equivalence a stiffness-slider animation tool produces, and the
    reason this feature exists.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    project = client.post("/projects", json={"name": "compare", "seed": "loaded_finger"}).json()
    with client.websocket_connect(f"/ws/{project['id']}") as ws:
        ws.receive_json()  # document
        ws.receive_json()  # mesh

        ws.send_json({
            "type": "compare_materials",
            "materials": ["ecoflex_00_30", "dragon_skin_30"],
            "frames": 2,
            "resolution": 5,
        })
        started = ws.receive_json()
        assert started["type"] == "comparison_started"
        assert started["materials"] == ["ecoflex_00_30", "dragon_skin_30"]

        msg = ws.receive_json()
        while msg["type"] == "animation_progress":
            msg = ws.receive_json()
        assert msg["type"] == "material_comparison", msg

    assert len(msg["materials"]) == 2
    soft, stiff = msg["materials"]
    assert soft["youngsModulus"] < stiff["youngsModulus"]

    # geometry sent once, not per material
    assert msg["faces"] and msg["restVertices"] and msg["labels"]
    for entry in msg["materials"]:
        assert "faces" not in entry and "restVertices" not in entry
        assert len(entry["frames"]) == len(msg["labels"])

    # the softer material must actually move further
    assert soft["peak"] > stiff["peak"]

    # and the shared scale must show it: normalized against the global peak,
    # the soft part reaches ~1.0 and the stiff one lands well below
    assert msg["peakDisplacement"] == max(m["peak"] for m in msg["materials"])
    assert max(soft["displacement"][-1]) > max(stiff["displacement"][-1])


def test_material_comparison_needs_something_driving_it(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    project = client.post("/projects", json={"name": "static", "seed": "gripper_finger"}).json()
    with client.websocket_connect(f"/ws/{project['id']}") as ws:
        ws.receive_json()
        ws.receive_json()
        ws.send_json({"type": "compare_materials"})
        msg = ws.receive_json()
        assert msg["type"] == "error"


def test_quadratic_quality_routes_to_p2_and_coarsens_the_mesh(tmp_path, monkeypatch):
    """`quality="tier2_p2"` has to actually reach the quadratic solver.

    A quality string that silently fell through to the linear path would
    return a converged, plausible answer roughly 40% short of closed form
    (0.505 vs 0.873 measured on the analytic cantilever) with nothing in the
    output to say so — this project's characteristic failure.

    The element budget must also drop with the order rather than stay put.
    P2 carries ten nodes per element instead of four, and it is accurate at
    far coarser meshes, so keeping the count would pay for resolution twice.
    """
    _fresh_store(tmp_path, monkeypatch)

    from softcad.api import ws as ws_module

    # The spy does NOT call through. A real P2 solve on a conforming mesh of
    # a seed part costs hours of CPU — measured at 175 CPU-minutes when this
    # test first ran — because tetgen's quality refinement produces tens of
    # thousands of elements whatever budget is asked for, and P2 puts ten
    # nodes on each. Routing is what is under test, so the solver is stubbed
    # out and the socket's error path carries the request to completion.
    seen = {}

    def spy(field, bcs, target_elements, max_iterations=40, order=1):
        seen["target_elements"] = target_elements
        seen["order"] = order
        raise ValueError("stubbed: routing recorded")

    monkeypatch.setattr(ws_module, "_run_tier2", spy)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "p2", "seed": "loaded_finger"}).json()

    with client.websocket_connect(f"/ws/{project['id']}") as sock:
        sock.receive_json()  # document
        sock.receive_json()  # mesh
        sock.send_json({"type": "solve", "quality": "tier2_p2", "max_iterations": 5})
        started = sock.receive_json()
        assert started["type"] == "solve_started"
        assert started["tier"] == 2
        msg = sock.receive_json()
        assert msg["type"] == "error" and "stubbed" in msg["message"]

    assert seen["order"] == 2, "tier2_p2 must reach the quadratic solver"
    assert seen["target_elements"] == ws_module.TIER2_P2_ELEMENTS
    assert seen["target_elements"] < ws_module.TIER2_ELEMENTS


def test_linear_tier2_still_routes_to_order_one(tmp_path, monkeypatch):
    """The guard's other half: the existing option must not have moved."""
    _fresh_store(tmp_path, monkeypatch)

    from softcad.api import ws as ws_module

    seen = {}

    def spy(field, bcs, target_elements, max_iterations=40, order=1):
        seen["order"] = order
        seen["target_elements"] = target_elements
        raise ValueError("stubbed: routing recorded")

    monkeypatch.setattr(ws_module, "_run_tier2", spy)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "p1", "seed": "loaded_finger"}).json()

    with client.websocket_connect(f"/ws/{project['id']}") as sock:
        sock.receive_json()
        sock.receive_json()
        sock.send_json({"type": "solve", "quality": "tier2", "max_iterations": 5})
        sock.receive_json()
        sock.receive_json()

    assert seen["order"] == 1
    assert seen["target_elements"] == ws_module.TIER2_ELEMENTS


def test_the_accuracy_envelope_is_reachable_from_the_browser():
    """A number's envelope is part of the number.

    `TIER_ENVELOPES` has held measured accuracy bands for every tier since M4
    and `TierEnvelope.summary()` already formatted them — there was simply no
    way for the UI to ask, so the envelope lived in the README while the
    number it qualifies appeared in the app.
    """
    from softcad.report import TIER_ENVELOPES

    resp = TestClient(app).get("/envelopes")
    assert resp.status_code == 200
    payload = {e["key"]: e for e in resp.json()}

    assert set(payload) == set(TIER_ENVELOPES), "endpoint and registry disagree"
    for key, env in TIER_ENVELOPES.items():
        got = payload[key]
        assert got["summary"] == env.summary()
        low, high = env.fraction_of_closed_form
        assert got["low"] == pytest.approx(low)
        assert got["high"] == pytest.approx(high)
        # every tier under-predicts; an envelope claiming otherwise would be
        # the bug this whole project exists to catch
        assert 0.0 < got["low"] <= got["high"] <= 1.0, key


@pytest.mark.solve
def test_the_dynamic_caveat_reaches_the_browser(tmp_path, monkeypatch):
    """A caveat that stops at the API boundary is the bug, not the fix.

    PROBLEMS.md A4 is not that `sim/animate.py` is unaware of its own limits —
    its docstring states them precisely. It is that the browser renders a
    per-frame millisecond figure and the docstring reaches no one who is
    reading it. This asserts the note survives the wire, which is the only
    place the claim can be checked; the module-level tests in
    `test_animate.py` cannot see the payload.

    `ramp` is asserted in the same test on purpose. The distinction is the
    point — a caveat on both modes would say the trustworthy one is as
    untrustworthy as the other, and that difference is why both exist.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    project = client.post("/projects", json={"name": "clock", "seed": "loaded_finger"}).json()

    def _animate(mode: str) -> dict:
        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()  # document
            ws.receive_json()  # mesh
            ws.send_json({"type": "animate", "mode": mode, "frames": 2, "resolution": 5})
            msg = ws.receive_json()
            while msg["type"] in ("animation_started", "animation_progress"):
                msg = ws.receive_json()
            assert msg["type"] == "animation", msg
            return msg

    dynamic_msg = _animate("dynamic")
    assert dynamic_msg["notes"], "dynamic reached the browser with no caveat"
    note = " ".join(dynamic_msg["notes"])
    assert "material" in note and "damping" in note
    # the frames still carry their millisecond labels; the note is what says
    # which clock those milliseconds belong to
    assert any("ms" in label for label in dynamic_msg["labels"])

    assert _animate("ramp")["notes"] == []
