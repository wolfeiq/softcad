"""M1 backend: project CRUD over REST + the live edit loop over WebSocket."""

import math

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


# --- Stage 4 · chamber fill over the wire ------------------------------------
#
# `sim/pneumatic.py` has had this whole model since it was written and none of
# it was reachable from the app. PRODUCT.md calls it "the cheapest high-value
# item on the list". These tests are about the transport and the unit boundary,
# not the physics -- `test_pneumatic.py` owns the physics.


def _pressurised_shell(fresh) -> str:
    """A project holding a hollow sphere driven by a cavity pressure.

    Built server-side rather than through `add_node` over the socket: this
    file already covers node creation, and what these tests are about is the
    analysis transport. Building it in Python keeps them from failing for a
    reason that has nothing to do with chamber fill.

    Built at all -- rather than taken from `seeds.py` -- because no seed is
    pressure-driven. `closing_gripper` says so in its own docstring, and the
    validation seeds are load-driven so their deflections stay in the range
    where beam theory applies. A fill time needs a sealed cavity, so this is
    the smallest one whose volume has a closed form.

    No support, deliberately: a sealed shell under internal pressure is in
    equilibrium with itself, which is the one closed-form pressure case this
    project can run on the dynamic tier (see the `outside` note in
    `boundary.Selector`).
    """
    from softcad.tree.document import Document
    from softcad.tree.nodes import (AppliedPressureNode, BooleanNode,
                                    MaterialAssignNode, SphereNode)

    doc = Document()
    outer = doc.add(SphereNode(name="Outer", params={"radius": 10.0}), set_root=False)
    inner = doc.add(SphereNode(name="Cavity", params={"radius": 6.0}), set_root=False)
    shell = doc.add(
        BooleanNode(name="Shell", params={"op": "subtract"},
                    inputs=[doc.get_node(outer), doc.get_node(inner)]),
        set_root=False)
    soft = doc.add(
        MaterialAssignNode(name="Ecoflex", params={"preset": "ecoflex_00_30"},
                           inputs=[doc.get_node(shell)]),
        set_root=False)
    doc.add(
        AppliedPressureNode(
            name="Chamber",
            params={
                "kilopascals": 8.0,
                # The cavity wall, geometrically: every node inside a radius
                # just outside the void is the inner shell surface.
                "selector_kind": "sphere",
                "selector_params": {"center": [0.0, 0.0, 0.0], "radius": 7.0},
            },
            inputs=[doc.get_node(soft)],
        ))
    return fresh.create("shell", doc).id


def _chamber_fill(client, pid: str, **params) -> dict:
    with client.websocket_connect(f"/ws/{pid}") as ws:
        ws.receive_json()  # document
        ws.receive_json()  # mesh
        ws.send_json({"type": "run_analysis", "kind": "chamber_fill",
                      "request_id": "fill", "params": params})
        msg = ws.receive_json()
        while msg["type"] == "analysis_progress":
            msg = ws.receive_json()
        return msg


@pytest.mark.solve
def test_chamber_fill_reaches_the_browser(tmp_path, monkeypatch):
    """The capability, end to end: a pressurised part in, a fill time out."""
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _pressurised_shell(fresh)

    msg = _chamber_fill(client, pid, target_pressure=8.0,
                        tube_length=2000.0, tube_diameter=2.0,
                        source_pressure=150.0, source_flow=2.0, resolution=10)
    assert msg["type"] == "analysis", msg
    assert msg["kind"] == "chamber_fill"

    names = {q["name"] for q in msg["quantities"]}
    assert "fill time (lower bound)" in names
    assert "vent time" in names
    assert "chamber compliance dV/dP" in names
    assert "cavity volume at rest" in names

    # Every number carries its basis -- the guarantee `report.Quantity` exists
    # for, checked here because this is a new producer of them.
    assert all(q["basis"].strip() for q in msg["quantities"])


@pytest.mark.solve
def test_the_fill_is_never_certifiable_on_tier_1(tmp_path, monkeypatch):
    """`cavity_compliance` ends with "use it to compare chambers, not to quote
    an absolute fill time", and that is not modesty.

    PROBLEMS.md C2 records Tier 1 at 0.09-0.13 of closed form under pressure,
    so a compliance measured there inherits an 8-11x under-prediction. The model
    on top of it can be perfectly well-posed -- laminar, unchoked, a clean
    plateau -- and the answer still is not a number to size a pump against.
    Certifying it would be exactly the failure the reporting layer exists to
    prevent, so this is asserted rather than left to whether a solve converged.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _pressurised_shell(fresh)

    msg = _chamber_fill(client, pid, target_pressure=8.0,
                        source_pressure=150.0, source_flow=2.0, resolution=10)
    assert msg["certifiable"] is False
    joined = " ".join(msg["notes"])
    assert "0.09-0.13" in joined and "compare" in joined


@pytest.mark.solve
def test_the_cavity_volume_comes_from_the_solver_not_the_caller(tmp_path, monkeypatch):
    """The difference between this and a spreadsheet.

    A hollow sphere of radii 6 and 10 has a closed-form cavity of
    (4/3)pi*6^3 = 904.8 mm^3. The reported rest volume must be that shape's,
    within what a tet mesh of it can resolve -- not a number the request
    supplied, because the request never supplied one.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _pressurised_shell(fresh)

    msg = _chamber_fill(client, pid, target_pressure=8.0, resolution=12)
    volume = next(q for q in msg["quantities"] if q["name"] == "cavity volume at rest")
    exact = 4.0 / 3.0 * math.pi * 6.0 ** 3
    # A coarse tet mesh under-fills a sphere; 25% is loose enough to survive
    # remeshing and tight enough to fail if the units or the shell were wrong.
    assert volume["value"] == pytest.approx(exact, rel=0.25), (
        f"cavity volume {volume['value']:.1f} mm^3 against a closed form of "
        f"{exact:.1f} mm^3"
    )


@pytest.mark.solve
def test_a_part_with_no_pressure_says_so_rather_than_solving(tmp_path, monkeypatch):
    """A fill time is the time to pressurise a cavity. Without a pressure
    boundary condition there is no question being asked, and the honest answer
    is to say that rather than to solve something and report a number for it."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "solid", "seed": "loaded_finger"}).json()

    msg = _chamber_fill(client, project["id"], target_pressure=8.0, resolution=8)
    assert msg["type"] == "error", msg
    assert "pressure boundary condition" in msg["message"]


def test_the_si_conversions_are_what_pneumatic_expects():
    """`pneumatic` is SI and the rest of this project is mm and kPa.

    Its own docstring says this is where the errors live: a volume passed in
    mm^3 is wrong by 10^9 and still returns a plausible-looking number of
    seconds. `fill_report` guards the volume, but nothing guards a tube
    diameter handed over in millimetres -- 2 mm read as 2 m is a resistance
    10^12 too small and a fill that looks instant. So the factors are named
    constants and this pins them.
    """
    from softcad.api import ws

    assert ws.MM_TO_M == 1e-3
    assert ws.MM3_TO_M3 == 1e-9
    assert ws.KPA_TO_PA == 1e3
    # 2 L/min of free air, the pump this project measured against
    assert ws.LPM_TO_M3_PER_S * 2.0 == pytest.approx(2.0 / 60000.0)
    # and the mm^3 factor must be the cube of the mm factor, which is the
    # relationship a hand-typed literal gets wrong
    assert ws.MM3_TO_M3 == pytest.approx(ws.MM_TO_M ** 3)


def test_chamber_fill_is_a_retainable_report_kind():
    """`_retain_report` refuses a kind outside `ANALYSIS_KINDS`, so an analysis
    that forgot to register would be retained nowhere and be unexportable --
    silently, since the analysis itself would still render."""
    from softcad.api import ws

    assert "chamber_fill" in ws.ANALYSIS_KINDS
