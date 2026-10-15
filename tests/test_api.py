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
        if env.fraction_of_closed_form is None:
            assert got["low"] is None and got["high"] is None
            assert "no established accuracy band" in got["summary"]
            continue
        low, high = env.fraction_of_closed_form
        assert got["low"] == pytest.approx(low)
        assert got["high"] == pytest.approx(high)
        # every tier under-predicts; an envelope claiming otherwise would be
        # the bug this whole project exists to catch
        # No upper cap: see `test_every_tier_envelope_is_self_consistent`. A
        # rod can exceed closed form when under-iterated, and a band capped at
        # 1.0 would misreport which way that tier is wrong.
        assert 0.0 < got["low"] <= got["high"], key


@pytest.mark.solve
def test_the_dynamic_caveat_reaches_the_browser(tmp_path, monkeypatch):
    """A caveat that stops at the API boundary is the bug, not the fix.

    PROBLEMS.md A4 is not that `sim/animate.py` is unaware of its own limits —
    its docstring states them precisely. It is that the browser renders a
    per-frame millisecond figure and the docstring reaches no one who is
    reading it. This asserts the note survives the wire, which is the only
    place the claim can be checked; the module-level tests in
    `test_animate.py` cannot see the payload.

    `ramp` is asserted in the same test because its convergence qualification
    must not claim the integrator clock of dynamic motion.

    **It no longer asserts `ramp`'s notes are empty, and that is a finding
    rather than a concession.** It could assert that only while the solve ran
    unwrapped and its warnings were discarded (#60). Wrapped, `ramp` on the
    seed part returns two real warnings, because `loaded_finger` carries the
    3.5 GPa rigid mount Stage 3 added: *"material modulus 3500.0 MPa is above
    Tier 1's ~1 MPa ceiling"* and a spatial-coherence warning about the peak.
    Those are true of the part in either mode and have nothing to do with the
    clock. What must stay one-sided is the MODE caveat, so that is what is
    asserted — emptiness was a proxy for it that stopped being available the
    moment the warnings started arriving.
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

    ramp_notes = _animate("ramp")["notes"]
    ramp_joined = " ".join(ramp_notes)
    assert "damping" not in ramp_joined, (
        f"ramp load fractions carry no dynamic clock: {ramp_notes}")
    # and the solver's warnings about the part reach BOTH modes, since the part
    # is the same one — this is what emptiness used to stand in for, and it is
    # the half that proves the wrap in #60 is live on this path
    assert any("ceiling" in n for n in ramp_notes), (
        f"the seed part is 3.5 GPa in Tier 1 and ramp said nothing: {ramp_notes}")
    assert any("ceiling" in n for n in dynamic_msg["notes"])


@pytest.mark.solve  # a real animation solve
def test_a_stiff_material_warns_the_browser_it_is_past_the_tier_ceiling(
        tmp_path, monkeypatch):
    """The other bare solve site, and the count that named it wrong.

    `6bfa531` wrapped the material comparison in `_capturing_solver_notes` and
    said it was "the one solve site of thirteen" left bare. It was one of two:
    `_send_animation` ran `_run_animation` bare, so Tier 1's stiffness-ceiling
    warning -- *"the solve will under-stiffen it and report too much deflection
    (measured 5x too much at 26 MPa)"* -- reached the server log and stopped.
    That is a warning about the only number this path produces: the transport
    prints a millimetre figure per frame.

    `tpu_95a` is chosen because it is 26 MPa, the modulus the warning quotes
    its own measurement at, and 26x Tier 1's 1 MPa ceiling. Nothing about the
    part is unusual -- the point is that a preset shipped in the library puts
    the solve outside the band it was characterised in, and until now said so
    to nobody. `ramp` rather than `dynamic`, so the assertion cannot pass on
    the dynamic-clock caveat that mode carries anyway.
    """
    from softcad.tree.document import Document
    from softcad.tree.nodes import (AppliedLoadNode, BoxNode, FixedSupportNode,
                                    MaterialAssignNode)

    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    doc = Document()
    beam = doc.add(BoxNode(name="Beam", params={"size": [14.0, 10.0, 60.0],
                                                "center": [0.0, 0.0, 30.0]}),
                   set_root=False)
    stiff = doc.add(MaterialAssignNode(name="TPU", params={"preset": "tpu_95a"},
                                       inputs=[doc.get_node(beam)]), set_root=False)
    held = doc.add(FixedSupportNode(
        name="Base",
        params={"selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 4.0, "side": "below"}},
        inputs=[doc.get_node(stiff)]), set_root=False)
    doc.add(AppliedLoadNode(
        name="Tip",
        params={"selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 54.0, "side": "above"},
                "force": [0.02, 0.0, 0.0]},
        inputs=[doc.get_node(held)]))
    record = fresh.create("stiff", doc)

    from softcad.materials.model import preset
    assert preset("tpu_95a").E > 1.0e6, "premise: the preset must be past the ceiling"

    with client.websocket_connect(f"/ws/{record.id}") as ws:
        ws.receive_json()  # document
        ws.receive_json()  # mesh
        ws.send_json({"type": "animate", "mode": "ramp", "frames": 2, "resolution": 5})
        msg = ws.receive_json()
        while msg["type"] in ("animation_started", "animation_progress"):
            msg = ws.receive_json()
        assert msg["type"] == "animation", msg

    joined = " ".join(msg["notes"])
    assert "ceiling" in joined, (
        f"the stiffness-ceiling warning did not reach the browser: {msg['notes']}")
    assert "MPa" in joined and "under-stiffen" in joined
    # and the animation still reports the deflection the warning is about, so
    # the two are read together rather than the note replacing the number.
    # `> 0`, not `>= 0`: a magnitude is non-negative by construction, so the
    # weaker bound excluded only NaN and said nothing about the claim above it.
    assert msg["peakDisplacement"] > 0.0, (
        "the part did not move, so there is no deflection for the warning to "
        "be about")


# --- Stage 4 · chamber fill over the wire ------------------------------------
#
# `sim/pneumatic.py` has had this whole model since it was written and none of
# it was reachable from the app. PRODUCT.md calls it "the cheapest high-value
# item on the list". These tests are about the transport and the unit boundary,
# not the physics -- `test_pneumatic.py` owns the physics.


def _pressurised_shell(fresh, kilopascals=(8.0,)) -> str:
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
    for index, kpa in enumerate(kilopascals):
        soft = _add_chamber(doc, soft, f"Chamber {index}", kpa)
    return fresh.create("shell", doc).id


def _add_chamber(doc, parent, name, kilopascals):
    """One `AppliedPressure` on the cavity wall, at whatever sign is asked for.

    SIGNED, because nothing in the repo rejects a negative one: `sim/xpbd.py`,
    `sim/tier2.py` and `sim/p2.py` all apply an `AppliedPressure` as a signed
    linear traction, `sim/boundary.py`'s dataclass has no validator, and
    `tree/nodes.py` has no sign guard. #230 and #234 are both handlers that
    took the magnitude of it and answered a question the user did not ask.
    """
    from softcad.tree.nodes import AppliedPressureNode

    return doc.add(
        AppliedPressureNode(
            name=name,
            params={
                "kilopascals": kilopascals,
                # The cavity wall, geometrically: every node inside a radius
                # just outside the void is the inner shell surface.
                "selector_kind": "sphere",
                "selector_params": {"center": [0.0, 0.0, 0.0], "radius": 7.0},
            },
            inputs=[doc.get_node(parent)],
        ),
        set_root=True)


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


class TestTheFillRouteDoesNotMirrorTheDocumentsSign:
    """#234. `_run_chamber_fill` defaulted its target to
    `max(abs(bc.kilopascals) ...)`, so a chamber authored at -20 kPa got a fill
    time for pressurising it to +20 -- the opposite operation -- and the
    `target_kpa <= 0` guard written to catch exactly that could never fire,
    because `abs()` ran one line above it.

    NOT MARKED `solve`. Both refusals land before the mesh is built, which is
    the point: the route says no without spending nine seconds first.

    THE THIRD INSTANCE OF ONE ASSUMPTION. #230 was the same `abs()` in
    `_run_depth_envelope` and #236 is `_run_curl_curve` overwriting the sign
    outright. Triage declined to convert this into a design question -- the
    answer differs per handler, so it produces prose rather than a commit --
    and the convention is recorded in `_run_analysis`'s docstring instead.
    """

    def test_a_suction_chamber_is_refused_rather_than_inflated(
            self, tmp_path, monkeypatch):
        """The defect, end to end. -20 kPa used to default to +20."""
        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        pid = _pressurised_shell(fresh, kilopascals=(-20.0,))

        msg = _chamber_fill(client, pid)
        assert msg["type"] == "error", msg
        assert "EVACUATED, not filled" in msg["message"], msg["message"]
        assert "-20 kPa gauge" in msg["message"], msg["message"]

    def test_the_refusal_says_what_the_other_problem_is(
            self, tmp_path, monkeypatch):
        """A refusal that does not name the other problem is a dead end. This
        one says why a fill and an evacuation differ, that `vent_report` is not
        the answer either -- it is self-driven blowdown with no pump term --
        and which route does report a suction chamber honestly."""
        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        pid = _pressurised_shell(fresh, kilopascals=(-20.0,))

        message = _chamber_fill(client, pid)["message"]
        assert "vacuum pump" in message
        assert "one atmosphere" in message
        assert "vent_report" in message and "blowdown" in message
        assert "depth_envelope" in message

    def test_a_mixed_part_defaults_to_a_pressure_it_is_actually_driven_at(
            self, tmp_path, monkeypatch):
        """(-50, +20) used to default to 50 kPa -- a pressure NO chamber on the
        part is driven at, produced by taking the magnitude of one and the sign
        of neither. The signed largest magnitude is -50, which is a real
        chamber, and it routes to the refusal that explains."""
        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        pid = _pressurised_shell(fresh, kilopascals=(-50.0, 20.0))

        msg = _chamber_fill(client, pid)
        assert msg["type"] == "error", msg
        assert "the target is -50 kPa gauge" in msg["message"], msg["message"]

    def test_an_explicit_positive_target_still_refuses_the_compliance_mirror(
            self, tmp_path, monkeypatch):
        """THE HALF THAT SURVIVES A FIXED DEFAULT. `volume_at` holds EVERY
        chamber at the sample pressure, so an explicit `target_pressure=20` on
        a part with a chamber authored at -50 measures dV/dP by inflating a
        chamber the document evacuates. The number would be real and about the
        wrong part."""
        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        pid = _pressurised_shell(fresh, kilopascals=(-50.0, 20.0))

        msg = _chamber_fill(client, pid, target_pressure=20.0, resolution=8)
        assert msg["type"] == "error", msg
        assert "below ambient" in msg["message"], msg["message"]
        assert "would be real and about the wrong part" in msg["message"]

    def test_an_all_positive_part_reaches_the_solve_untouched(
            self, tmp_path, monkeypatch):
        """The guards must not cost the ordinary case anything, and this drives
        the DEFAULTING path -- no `target_pressure` -- which is where the
        magnitude used to be taken.

        The evidence arrives early -- both refusals and the first
        `analysis_progress` are sent before `measure()` reaches a thread -- but
        closing the socket does NOT skip the rest: `websocket_connect`'s context
        manager blocks on exit until the handler returns, so the compliance
        solve runs either way. At the default `max_steps` that cost 41 seconds,
        unmarked, in the fast suite. `max_steps=1` keeps the route intact and
        the solve trivial: 4.5 seconds. The solve's real behaviour is covered by
        the `solve`-marked tests above.
        """
        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        pid = _pressurised_shell(fresh, kilopascals=(8.0, 12.0))

        with client.websocket_connect(f"/ws/{pid}") as ws_conn:
            ws_conn.receive_json()      # document
            ws_conn.receive_json()      # mesh
            ws_conn.send_json({"type": "run_analysis", "kind": "chamber_fill",
                               "request_id": "fill",
                               "params": {"resolution": 6, "max_steps": 1}})
            first = ws_conn.receive_json()

        assert first["type"] == "analysis_progress", first


def test_the_sign_convention_is_written_where_a_handler_author_reads_it():
    """#234 was the THIRD handler to take the magnitude of a signed pressure.
    Triage refused to file a design question for it, on the evidence that #184
    -- a rule-10 design question filed when churn read 10 -- is still `todo` at
    churn 16, sitting 49th in the severity-first order it would have to climb.
    The convention is therefore recorded
    in the dispatcher every handler is added beside, where re-deriving it is
    harder than reading it.

    Asserted rather than trusted, because a convention nobody can find is the
    same as no convention.
    """
    import inspect

    from softcad.api import ws

    doc = inspect.getdoc(ws._run_analysis)
    assert "NEVER SILENTLY MIRROR THE DOCUMENT'S SIGN" in doc
    # The three instances, so a reader can check whether it is still true.
    for task in ("#230", "#234", "#236"):
        assert task in doc, task
    # And both honest exits, so it is a rule rather than a complaint.
    assert "REFUSES BY NAME" in doc
    assert "load_doubling_depth" in doc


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


# --- Stage 6 · convergence over the wire --------------------------------------


def _analysis(client, pid: str, kind: str, **params) -> dict:
    with client.websocket_connect(f"/ws/{pid}") as ws:
        ws.receive_json()  # document
        ws.receive_json()  # mesh
        ws.send_json({"type": "run_analysis", "kind": kind,
                      "request_id": kind, "params": params})
        msg = ws.receive_json()
        while msg["type"] == "analysis_progress":
            msg = ws.receive_json()
        return msg


def test_mass_properties_reach_the_browser(tmp_path, monkeypatch):
    """A capability that stops at the Python layer is the bug most of this
    project's recent work has been about, so the readout is asserted here
    rather than only in tests/test_measure.py.

    No `@pytest.mark.solve`: nothing solves. Two grid integrations of the seed
    part run in about a second, which is the point of a readout — it answers
    while you are still drawing.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "mass", "seed": "graded_finger"}).json()

    msg = _analysis(client, project["id"], "mass_properties")

    assert msg["type"] == "analysis"
    assert msg["kind"] == "mass_properties"
    assert msg["envelope"]["name"] == "Mass properties (sampled estimates)"
    assert msg["envelope"]["low"] is None and msg["envelope"]["high"] is None

    named = {q["name"]: q for q in msg["quantities"]}
    assert "volume" in named and "mass" in named and "mean density" in named
    assert named["volume"]["unit"] == "mm^3"
    assert named["mass"]["unit"] == "g"
    assert named["volume"]["value"] > 0.0
    assert named["mass"]["value"] > 0.0

    # Observed agreement remains visible, without becoming verified accuracy
    # or a total uncertainty bound for this sampled integration.
    assert named["volume"]["uncertainty"] is None
    assert msg["certifiable"] is False
    assert msg["qualification"]["sampled_grid_converged"] is True
    assert msg["qualification"]["grid_gaps"]["volume_mm3"] >= 0
    assert msg["qualification"]["accuracy_verified"] is False
    assert msg["qualification"]["physical_validation"] == "unknown"
    assert all(quantity["qualified"] is False for quantity in named.values())

    # the centre of mass is reported per axis and carries the part's own frame
    assert "centre of mass x" in named
    assert named["centre of mass x"]["location"] is not None

    # `retained` is the list of kinds still exportable, and every other handler
    # sends one. This shipped as `True`, which the panel renders by calling
    # `.filter` on it — a TypeError that takes down the whole results view,
    # including the quantities just computed. Asserted with `in` rather than an
    # isinstance check because `in` on a bool raises, so the wrong type fails
    # here loudly instead of passing a shape test.
    assert "mass_properties" in msg["retained"]

    joined = " ".join(msg["notes"]).lower()
    assert "rest configuration" in joined, "the centre of mass is not deformation-invariant"
    assert "cost" in joined, "the missing cost data must be stated, not silently dropped"


def test_a_part_whose_bounds_clip_it_says_so_over_the_wire(tmp_path, monkeypatch):
    """The failure mode the integrator exists to prevent, asserted end to end.

    Explicit deliberately clipped bounds preserve the shell-warning behavior.
    Automatic authored bounds now include the fin; they are not this fixture.
    The estimates remain unverified and the warning must reach the browser.
    """
    from softcad.tree.document import Document
    from softcad.tree.nodes import BooleanNode, BoxNode

    doc = Document()
    body = doc.add(BoxNode(name="Body", params={"size": [60.0, 10.0, 10.0],
                                                "center": [0.0, 0.0, 0.0]}), set_root=False)
    fin = doc.add(BoxNode(name="Fin", params={"size": [100.0, 0.4, 10.0],
                                              "center": [20.0, 0.0, 0.0]}), set_root=False)
    doc.add(BooleanNode(name="Finned", params={"op": "union"},
                        inputs=[doc.get_node(body), doc.get_node(fin)]))

    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    record = fresh.create("finned", doc)

    msg = _analysis(client, record.id, "mass_properties",
                    bounds=((-32, -6, -6), (32, 6, 6)))

    assert msg["type"] == "analysis"
    assert msg["certifiable"] is False, (
        "the supplied box clips the fin; no whole-part accuracy is verified")
    assert msg["qualification"]["sampled_shell_clear"] is False
    joined = " ".join(msg["notes"]).lower()
    assert "sampled box shell check failed" in joined
    assert "bounds" in joined


def test_a_strut_the_grid_cannot_see_is_not_certified_over_the_wire(tmp_path, monkeypatch):
    """The wire half of the containment fix.

    A deliberately clipped explicit box leaves the two-axis-thin strut's tip
    outside it. The distance-based sampled-shell warning must still reach the
    user, without relying on the obsolete automatic-bounds omission.
    """
    from softcad.tree.document import Document
    from softcad.tree.nodes import BooleanNode, BoxNode

    doc = Document()
    body = doc.add(BoxNode(name="Body", params={"size": [60.0, 10.0, 10.0],
                                                "center": [0.0, 0.0, 0.0]}), set_root=False)
    strut = doc.add(BoxNode(name="Strut", params={"size": [100.0, 0.15, 0.15],
                                                  "center": [20.0, 0.0, 0.0]}), set_root=False)
    doc.add(BooleanNode(name="Strutted", params={"op": "union"},
                        inputs=[doc.get_node(body), doc.get_node(strut)]))

    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    record = fresh.create("strutted", doc)

    msg = _analysis(client, record.id, "mass_properties",
                    bounds=((-32, -6, -6), (32, 6, 6)))

    assert msg["type"] == "analysis"
    assert msg["certifiable"] is False, (
        "the supplied region clips the strut; no whole-part accuracy is verified")
    assert msg["qualification"]["sampled_shell_clear"] is False

    joined = " ".join(msg["notes"]).lower()
    assert "sampled box shell check failed" in joined
    # the resolvability condition has to reach the reader, since no signal
    # inside the grid can tell them a feature was missed
    assert "not measured" in joined and "mm" in joined


@pytest.mark.solve
def test_a_convergence_study_reaches_the_browser(tmp_path, monkeypatch):
    """Every accuracy figure in this project is quoted against a closed form,
    which works only where one exists. For a real part there is none, and this
    is the honest substitute -- reachable from Python since it was written and
    never from the app."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "conv", "seed": "loaded_finger"}).json()

    msg = _analysis(client, project["id"], "convergence", resolutions=[5, 7, 9])
    assert msg["type"] == "analysis", msg
    assert msg["kind"] == "convergence"

    names = {q["name"] for q in msg["quantities"]}
    assert any("at the finest mesh" in n for n in names)
    assert "Richardson extrapolation to zero mesh size" in names

    # the study is a curve, so it ships as one
    assert len(msg["series"]) == 1
    series = msg["series"][0]
    assert series["xs"] == [5.0, 7.0, 9.0]
    assert len(series["ys"]) == 3
    assert all(q["basis"].strip() for q in msg["quantities"])


@pytest.mark.solve
def test_convergence_says_a_converged_answer_is_not_a_correct_one(tmp_path, monkeypatch):
    """The caveat is the point of the whole analysis.

    A systematically wrong formulation converges beautifully to the wrong
    number, and this project has produced several. Shipping a green
    "converged" without that sentence would turn a discretisation check into
    an accuracy claim, which is the one thing it is not.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "conv", "seed": "loaded_finger"}).json()

    msg = _analysis(client, project["id"], "convergence", resolutions=[5, 7])
    joined = " ".join(msg["notes"])
    assert "not a correct one" in joined
    assert "necessary, not sufficient" in joined


def test_convergence_refuses_resolutions_that_do_not_increase(tmp_path, monkeypatch):
    """The report is entirely about what happens as the mesh refines. An
    unsorted sequence still produces `changes`, and they mean nothing -- so
    this is refused rather than computed."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "conv", "seed": "loaded_finger"}).json()

    msg = _analysis(client, project["id"], "convergence", resolutions=[10, 6])
    assert msg["type"] == "error", msg
    assert "strictly increase" in msg["message"]

    single = _analysis(client, project["id"], "convergence", resolutions=[8])
    assert single["type"] == "error"


def test_convergence_refuses_a_response_it_does_not_have(tmp_path, monkeypatch):
    """`harness.RESPONSES` is the list, and naming one outside it is a typo
    rather than a request. Answering it with a default would silently study a
    different quantity than the one asked for."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "conv", "seed": "loaded_finger"}).json()

    msg = _analysis(client, project["id"], "convergence", response="tip_force")
    assert msg["type"] == "error", msg
    assert "unknown response" in msg["message"]


def test_the_default_resolutions_are_geometric():
    """`ConvergenceReport.order` reads the observed order on the premise that
    each refinement halves `h`, and `extrapolated` divides by `ratio**p - 1`.
    A default that was not geometric would make both numbers quietly weaker on
    every run nobody bothered to configure.

    Three of them, because two values give no successive differences to
    compare, so `order` is nan and the implausible-order guard cannot fire --
    and that guard is the one catching a sequence that reversed and made its
    last difference small by cancellation.
    """
    from softcad.api.ws import DEFAULT_CONVERGENCE_RESOLUTIONS as res

    assert len(res) >= 3
    ratios = [b / a for a, b in zip(res, res[1:])]
    assert len(set(ratios)) == 1, f"not geometric: {ratios}"
    assert ratios[0] == 2.0


@pytest.mark.solve
def test_a_negative_order_is_not_marked_verified(tmp_path, monkeypatch):
    """`plausible_order` only tests the ceiling, so a negative order passes it.

    A negative observed order means the successive differences are *growing* --
    the mesh is diverging, not converging -- and "order of convergence" is only
    a property of a sequence that converges. Measured on this project's own
    `loaded_finger` seed at resolutions 5/10/20: values 2.03, 2.09, 2.89, order
    -3.76, comfortably under the ceiling of 4.

    Marking that trustworthy would put a clean unmarked number next to a
    sequence the same report calls wandering, which is the one combination this
    reporting layer exists to prevent.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "conv", "seed": "loaded_finger"}).json()

    msg = _analysis(client, project["id"], "convergence", resolutions=[5, 10, 20])
    assert msg["certifiable"] is False

    order = next((q for q in msg["quantities"]
                  if q["name"] == "observed order of convergence"), None)
    if order is None:
        pytest.skip("no order reported for this sequence")
    if order["value"] <= 0:
        assert order["trustworthy"] is False, (
            f"order {order['value']:.2f} is negative -- the differences are "
            "growing -- and was marked verified anyway"
        )


# --- Stage 6 · curl curve over the wire ---------------------------------------


@pytest.mark.solve
def test_a_curl_curve_reaches_the_browser(tmp_path, monkeypatch):
    """`sim/curvature.py` is the largest module in the project at 1415 lines
    and has never been reachable from the app."""
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _pressurised_shell(fresh)

    msg = _analysis(client, pid, "curl_curve", pressures=[4.0, 8.0], resolution=8)
    assert msg["type"] == "analysis", msg
    assert msg["kind"] == "curl_curve"

    names = {q["name"] for q in msg["quantities"]}
    assert "plateau spread" in names
    assert "load-independent fraction" in names
    assert any("sweep angle at" in n for n in names)

    # both traces ship: the angle and the response that tests whether it is real
    assert {s["name"] for s in msg["series"]} == {"sweep angle (deg)",
                                                  "curvature per kPa"}
    assert all(q["basis"].strip() for q in msg["quantities"])


@pytest.mark.solve
def test_a_curl_is_never_certifiable_without_a_symmetric_control(tmp_path, monkeypatch):
    """`MIN_FLOOR_RATIO` exists because a curl can sit below its own artifact
    while every other check passes.

    The control is the same part with the asymmetry removed -- a different
    document -- so the server cannot synthesise one from what it was given.
    `noise_floor=None` therefore means nobody checked, and this project already
    knows the cost: on the finger the machinery was built for, the signal
    measured 0.86 of its own floor and it took five sessions to notice.

    So this is asserted rather than derived from whether the sweep behaved.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _pressurised_shell(fresh)

    msg = _analysis(client, pid, "curl_curve", pressures=[4.0, 8.0], resolution=8)
    assert msg["certifiable"] is False

    joined = " ".join(msg["notes"])
    assert "NO SYMMETRIC CONTROL WAS RUN" in joined
    assert "unmeasured floor is not a small one" in joined

    # and the sweep angle itself must never carry a clean mark
    sweep = next(q for q in msg["quantities"] if "sweep angle at" in q["name"])
    assert sweep["trustworthy"] is False


@pytest.mark.solve
def test_the_curl_curve_averages_both_cell_splits(tmp_path, monkeypatch):
    """Two solves per pressure, not one.

    Curl is signed and small compared with the deformation carrying it, which
    is where mesh chirality wins: the raw answer on the reference finger was
    10.5x artifact. The progress total is what pins this -- if it ever reported
    one solve per pressure, the debiasing would have been dropped.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _pressurised_shell(fresh)

    pressures = [4.0, 8.0]
    with client.websocket_connect(f"/ws/{pid}") as ws:
        ws.receive_json()
        ws.receive_json()
        ws.send_json({"type": "run_analysis", "kind": "curl_curve",
                      "request_id": "curl",
                      "params": {"pressures": pressures, "resolution": 8}})
        totals = []
        msg = ws.receive_json()
        while msg["type"] == "analysis_progress":
            totals.append(msg["total"])
            msg = ws.receive_json()

    assert totals and set(totals) == {2 * len(pressures)}
    joined = " ".join(msg["notes"])
    assert "solved twice" in joined


def test_a_curl_curve_needs_a_pressure_and_a_sweep(tmp_path, monkeypatch):
    """One pressure cannot check the property that separates a curl from an
    artifact -- that it scales with the load -- and a part with no pressure at
    all is not a bending actuator."""
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _pressurised_shell(fresh)

    one = _analysis(client, pid, "curl_curve", pressures=[10.0])
    assert one["type"] == "error", one
    assert "at least two positive gauge values" in one["message"]

    zero = _analysis(client, pid, "curl_curve", pressures=[0.0, 10.0])
    assert zero["type"] == "error"

    unpressurised = client.post(
        "/projects", json={"name": "solid", "seed": "loaded_finger"}).json()
    none = _analysis(client, unpressurised["id"], "curl_curve", pressures=[4.0, 8.0])
    assert none["type"] == "error"
    assert "pressure boundary condition" in none["message"]


def test_the_default_curl_sweep_can_test_load_scaling():
    """Two checks separate a curl from an artifact and both need a sweep:
    `plateau_spread` asks whether curvature-per-kPa is flat, and
    `load_independent_fraction` asks whether the curl scales with the load at
    all. A one-pressure default would make every curl look reportable."""
    from softcad.api.ws import DEFAULT_CURL_PRESSURES as p

    assert len(p) >= 2
    assert all(v > 0 for v in p)
    assert list(p) == sorted(p)


# --- Stage 7 · inverse design over the wire -----------------------------------


def _thick_box(fresh) -> tuple:
    """A cantilever whose section thickness is a sweepable vector component.

    `size[0]` on a Box is the thickness the whole project checks against beam
    theory, and it is the one inverse-design case with an analytic shape to its
    response -- deflection falls as thickness cubed, so the response is steeply
    monotone and bisection has something real to bite on.
    """
    from softcad.tree.document import Document
    from softcad.tree.nodes import (AppliedLoadNode, BoxNode, FixedSupportNode,
                                    MaterialAssignNode)

    doc = Document()
    beam = doc.add(BoxNode(name="Beam", params={"size": [14.0, 10.0, 60.0],
                                                "center": [0.0, 0.0, 30.0]}),
                   set_root=False)
    soft = doc.add(MaterialAssignNode(name="Ecoflex", params={"preset": "ecoflex_00_30"},
                                      inputs=[doc.get_node(beam)]), set_root=False)
    held = doc.add(FixedSupportNode(
        name="Base",
        params={"selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 4.0, "side": "below"}},
        inputs=[doc.get_node(soft)]), set_root=False)
    doc.add(AppliedLoadNode(
        name="Tip",
        params={"selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 54.0, "side": "above"},
                "force": [0.02, 0.0, 0.0]},
        inputs=[doc.get_node(held)]))
    record = fresh.create("beam", doc)
    return record.id, beam


@pytest.mark.solve
def test_inverse_design_reaches_the_browser(tmp_path, monkeypatch):
    """The question a designer actually has, where a sweep answers the one they
    had to ask instead."""
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid, beam = _thick_box(fresh)

    # Measured on this beam at resolution 6: thickness 8/14/22 mm gives peak
    # displacements of 15.08/4.61/1.58 mm, so 5.0 sits comfortably inside the
    # bracket. Chosen from a measurement rather than guessed -- a target outside
    # the achievable range makes this test skip, and a skipped test verifies
    # nothing while still reading green.
    msg = _analysis(client, pid, "inverse_design", node_id=beam, parameter="size",
                    component=0, target=5.0, bounds=[8.0, 22.0], resolution=6,
                    max_evaluations=8)
    assert msg["type"] == "analysis", msg

    assert msg["kind"] == "inverse_design"
    assert msg["quantities"], msg
    assert all(q["basis"].strip() for q in msg["quantities"])
    joined = " ".join(msg["notes"])
    assert "Bisection over" in joined

    # 5.0 mm sits between the 4.61 measured at 14 mm and the 15.08 at 8 mm, so
    # the recovered thickness has to land just under 14. Asserting the value
    # and not merely the shape of the payload: a search that returned an
    # endpoint, or the midpoint of its bracket, would satisfy everything above.
    found = msg["quantities"][0]["value"]
    assert 11.0 < found < 14.5, f"recovered thickness {found:.2f} mm is not near 14"


@pytest.mark.solve
def test_an_unreachable_target_says_what_is_reachable(tmp_path, monkeypatch):
    """`solve_for_target` refuses rather than returning an endpoint dressed as a
    solution, and the message carries the achievable range.

    That range is the useful half of the answer -- "this design cannot get
    there, and here is how far it goes" is actionable where a bare failure is
    not -- so it must survive the trip to the browser rather than being
    flattened into a generic error.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid, beam = _thick_box(fresh)

    msg = _analysis(client, pid, "inverse_design", node_id=beam, parameter="size",
                    component=0, target=1e6, bounds=[8.0, 22.0], resolution=6,
                    max_evaluations=6)
    assert msg["type"] == "error", msg
    assert "not achievable" in msg["message"]
    assert "the response spans only" in msg["message"]


@pytest.mark.solve
def test_a_root_without_a_noise_floor_is_never_certifiable(tmp_path, monkeypatch):
    """`InverseResult.trustworthy` returns False on a non-finite
    `response_noise`, and the reason is worth carrying to the user: a root
    quoted without a tolerance implies one it has not earned.

    The note also has to say where a floor comes from -- a parameter sweep over
    the same parameter -- or the mark is a dead end rather than an instruction.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid, beam = _thick_box(fresh)

    msg = _analysis(client, pid, "inverse_design", node_id=beam, parameter="size",
                    component=0, target=5.0, bounds=[8.0, 22.0], resolution=6,
                    max_evaluations=8)
    assert msg["type"] == "analysis", msg
    assert msg["certifiable"] is False
    joined = " ".join(msg["notes"])
    assert "NO RESPONSE NOISE WAS GIVEN" in joined
    assert "parameter sweep" in joined
    assert "unmeasured uncertainty is not a small one" in joined


def test_inverse_design_needs_a_bracket(tmp_path, monkeypatch):
    """Both ends are solved before anything else, so the request must carry
    them. Defaulting a bracket would pick a search range on the caller's behalf
    and report whatever it happened to contain."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "inv", "seed": "loaded_finger"}).json()

    msg = _analysis(client, project["id"], "inverse_design", parameter="size",
                    target=1.0)
    assert msg["type"] == "error", msg
    assert "bounds" in msg["message"]


def test_inverse_design_refuses_a_response_it_does_not_have(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "inv", "seed": "loaded_finger"}).json()

    msg = _analysis(client, project["id"], "inverse_design", node_id="x",
                    parameter="size", target=1.0, bounds=[1.0, 2.0],
                    response="tip_force")
    assert msg["type"] == "error", msg
    assert "unknown response" in msg["message"]


# --- Stage 1 · Describe over HTTP ---------------------------------------------


def test_describe_options_serves_both_registries(tmp_path, monkeypatch):
    """Served rather than hard-coded in the client.

    The analysis kinds are a tuple in Python and strings in TypeScript with
    nothing but a test between them, and that test has already caught a real
    mismatch this session. Here the client asks instead, so there are not two
    lists to drift apart.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    body = client.get("/describe/options").json()
    assert {m["key"] for m in body["morphologies"]}
    assert all(m["summary"] for m in body["morphologies"])
    # every environment states whether it is modelled, because that is the
    # field the panel turns into a warning
    assert all("modelled" in e for e in body["environments"])
    assert all(t["unit"] for t in body["targets"])


def test_describe_is_side_effect_free(tmp_path, monkeypatch):
    """The honest answer is often "most of what you want is unmodelled here",
    and that should not leave a project behind. Asking whether the tool can
    help is not the same as committing to it."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    before = len(client.get("/projects").json())
    r = client.post("/describe", json={
        "morphology": "swimmer", "environment": "submerged",
        "targets": {"thrust": 0.05, "swim_speed": 50.0}})
    assert r.status_code == 200
    assert len(client.get("/projects").json()) == before


def test_a_submerged_swimmer_is_told_what_is_not_modelled(tmp_path, monkeypatch):
    """The verdict that earns Stage 1, over the wire.

    Nothing in this codebase computes drag or added mass, so a submerged design
    is SOLVED exactly as a design in air. Finding that out before building is the
    whole value; finding it out after is expensive.

    Buoyancy is measured since #174, as a static readout beside the solve rather
    than inside it, so this verdict is unchanged -- added mass is the dominant
    term for a soft body accelerating in water and is still missing.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    body = client.post("/describe", json={
        "morphology": "swimmer", "environment": "submerged", "fabrication": "cast",
        "targets": {"reach": 80.0, "thrust": 0.05, "swim_speed": 50.0,
                    "cycle_count": 100000}}).json()

    assert body["environmentModelled"] is False
    assert "added mass" in body["environmentNote"]
    assert body["answerable"] == 1 and body["stated"] == 4

    verdicts = {t["target"]: t for t in body["targets"]}
    assert verdicts["thrust"]["verdict"] == "unmodelled"
    assert verdicts["swim_speed"]["verdict"] == "unmodelled"
    assert verdicts["cycle_count"]["verdict"] == "unmodelled"
    assert verdicts["reach"]["verdict"] == "reachable"
    # and no verdict may arrive without the measurement behind it
    assert all(t["basis"].strip() for t in body["targets"])


def test_a_closing_gripper_is_told_it_cannot_close(tmp_path, monkeypatch):
    """PROBLEMS.md C1 over HTTP, before any geometry exists. `library.gripper`
    already warns at build time; this says it at the point the target is
    stated, which is where it can still change the design."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    body = client.post("/describe", json={
        "morphology": "gripper",
        "targets": {"sweep_angle": 90.0, "reach": 60.0}}).json()

    sweep = next(t for t in body["targets"] if t["target"] == "sweep_angle")
    assert sweep["verdict"] == "out_of_reach"
    assert sweep["answerable"] is True, (
        "being told a design cannot get there IS an answer, and a useful one")
    assert "441" in sweep["basis"]


def test_creating_from_an_intent_seeds_where_a_seed_fits(tmp_path, monkeypatch):
    """`PRODUCT.md`: emits a parametric model, never a dead-end wizard output.
    So the project that comes back is an ordinary editable feature tree."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    created = client.post("/describe/project",
                          json={"morphology": "gripper", "name": "grip"}).json()
    doc = client.get(f"/projects/{created['id']}").json()
    assert doc["nodes"], "a seeded morphology came back with an empty tree"

    # Swimmers now have their own editable, material-assigned hollow hull.
    swimmer = client.post("/describe/project",
                          json={"morphology": "swimmer", "name": "jelly"}).json()
    nodes = client.get(f"/projects/{swimmer['id']}").json()["nodes"]
    assert any(n["name"] == "Sealed air cavity (mm)" for n in nodes)
    assert any(n["type"] == "MaterialAssign" for n in nodes)
    crawler = client.post("/describe/project",
                          json={"morphology": "crawler", "name": "crawler"}).json()
    assert client.get(f"/projects/{crawler['id']}").json()["nodes"] == []


def test_an_unknown_field_is_a_400_not_a_500(tmp_path, monkeypatch):
    """A target this tool has never heard of would be collected, displayed
    beside the ones that ARE checked, and never checked."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)

    for payload in ({"morphology": "jellyfish"},
                    {"morphology": "finger", "environment": "vacuum"},
                    {"morphology": "finger", "targets": {"wingspan": 2.0}}):
        r = client.post("/describe", json=payload)
        assert r.status_code == 400, (payload, r.status_code)
        assert "unknown" in r.json()["detail"]


# --- Stage 3 · interface strain over the wire ---------------------------------


def _solve_then(client, pid: str, kind: str, **params) -> dict:
    """Solve, then run an analysis that needs the retained solve."""
    with client.websocket_connect(f"/ws/{pid}") as ws:
        ws.receive_json()  # document
        ws.receive_json()  # mesh
        ws.send_json({"type": "solve", "quality": "preview", "resolution": 8})
        msg = ws.receive_json()
        while msg["type"] != "solve":
            msg = ws.receive_json()
        ws.send_json({"type": "run_analysis", "kind": kind,
                      "request_id": kind, "params": params})
        msg = ws.receive_json()
        while msg["type"] == "analysis_progress":
            msg = ws.receive_json()
        return msg


@pytest.mark.solve
def test_interface_strain_reaches_the_browser(tmp_path, monkeypatch):
    """Stage 3, on the seed that has a real soft-rigid boundary.

    `graded_finger` puts a PLA base under an Ecoflex tip, which is the joint
    `library.gripper` warns about in prose: a rigid palm meeting a compliant
    finger is where a soft robot tears first.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects",
                          json={"name": "iface", "seed": "loaded_finger"}).json()

    msg = _solve_then(client, project["id"], "interface_strain")
    assert msg["type"] == "analysis", msg
    assert msg["kind"] == "interface_strain"

    names = {q["name"] for q in msg["quantities"]}
    assert "peak strain at an interface" in names
    assert "share of the part's own peak" in names
    assert "worst modulus contrast" in names
    assert all(q["basis"].strip() for q in msg["quantities"])

    # the location is the half that survives every caveat, so it must be sent
    peak = next(q for q in msg["quantities"]
                if q["name"] == "peak strain at an interface")
    assert peak["location"] is not None and len(peak["location"]) == 3


@pytest.mark.solve
def test_the_smearing_caveat_travels_with_the_number(tmp_path, monkeypatch):
    """The caveat is the reason the number is safe to show.

    A linear tet spanning a modulus jump carries one constant strain across a
    field that is genuinely discontinuous, so it reports a smear of both sides
    and under-states the soft one. Refining never removes that -- every mesh has
    elements on the boundary. Without the sentence, this is a confident
    under-estimate of the thing most likely to break.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects",
                          json={"name": "iface", "seed": "loaded_finger"}).json()

    msg = _solve_then(client, project["id"], "interface_strain")
    joined = " ".join(msg["notes"])
    assert "cannot represent a strain discontinuity" in joined
    assert "never removes the smearing" in joined
    # and the blend-width caveat, which is the one most easily forgotten
    assert "width this project chose" in joined


@pytest.mark.solve
def test_a_severe_contrast_says_the_smear_is_most_of_the_answer(tmp_path, monkeypatch):
    """PLA into Ecoflex is ~10^4, far past the 100x where the stiff side is
    effectively rigid. Past that the smear stops being a correction."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects",
                          json={"name": "iface", "seed": "loaded_finger"}).json()

    msg = _solve_then(client, project["id"], "interface_strain")
    contrast = next(q for q in msg["quantities"]
                    if q["name"] == "worst modulus contrast")
    assert contrast["value"] > 100
    assert "most of the answer" in " ".join(msg["notes"])


def test_interface_strain_needs_a_solve_first(tmp_path, monkeypatch):
    """It reads element connectivity, which never goes on the wire, so it runs
    against the retained solve or not at all."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects",
                          json={"name": "iface", "seed": "loaded_finger"}).json()

    with client.websocket_connect(f"/ws/{project['id']}") as ws:
        ws.receive_json()
        ws.receive_json()
        ws.send_json({"type": "run_analysis", "kind": "interface_strain",
                      "request_id": "iface", "params": {}})
        msg = ws.receive_json()
    assert msg["type"] == "error"
    assert "solve first" in msg["message"]


# --- Stage 2 · material fit over the wire -------------------------------------


def _yeoh_curve(c10=2.0e4, c20=-1.0e3, c30=4.0e2, n=24, top=2.6):
    """A synthetic uniaxial curve from a known Yeoh law.

    Generated rather than measured, because Mary has no tensile data -- which
    is the whole reason PROBLEMS.md E says `fit.py` stays a Python API. A
    synthetic curve is the only way to test the transport at all, and it also
    means the recovered coefficients have a right answer to be checked against.
    """
    import numpy as np

    L = np.linspace(1.05, top, n)
    i1 = L ** 2 + 2.0 / L
    s = 2.0 * (L - 1.0 / L ** 2) * (c10 + 2 * c20 * (i1 - 3) + 3 * c30 * (i1 - 3) ** 2)
    return [float(v) for v in L], [float(v) for v in s]


def test_a_material_fit_reaches_the_browser(tmp_path, monkeypatch):
    """`materials/fit.py` is 819 lines, tested, and has never been reachable
    from the app. It is the step that makes every other number mean something:
    without it each preset carries a datasheet modulus, which describes silicone
    at small strain while these parts run past 100%."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve()
    msg = _analysis(client, project["id"], "material_fit",
                    stretch=stretch, stress=stress, model="yeoh", name="batch A")
    assert msg["type"] == "analysis", msg
    assert msg["kind"] == "material_fit"

    names = {q["name"] for q in msg["quantities"]}
    assert "relative residual" in names
    assert "Young's modulus implied by the fit" in names
    assert "max stretch in the data" in names
    assert {"C10", "C20", "C30"} <= names, "the coefficients themselves must ship"
    assert all(q["basis"].strip() for q in msg["quantities"])


def test_the_fit_recovers_the_law_it_was_generated_from(tmp_path, monkeypatch):
    """Asserting a value, not the shape of the payload. A route that returned
    well-formed zeros would satisfy every structural check above."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve(c10=2.0e4)
    msg = _analysis(client, project["id"], "material_fit",
                    stretch=stretch, stress=stress, model="yeoh")

    c10 = next(q for q in msg["quantities"] if q["name"] == "C10")
    assert c10["value"] == pytest.approx(2.0e4, rel=0.05)

    # E = 6*C10 for an incompressible solid, not 2*C10 -- a factor of three
    # that is easy to lose and silently triples every stiffness.
    modulus = next(q for q in msg["quantities"]
                   if q["name"] == "Young's modulus implied by the fit")
    assert modulus["value"] == pytest.approx(6.0 * 2.0e4, rel=0.06)

    residual = next(q for q in msg["quantities"] if q["name"] == "relative residual")
    assert residual["value"] < 1e-6, "a noiseless fit to its own law should be exact"


def test_an_uncovered_mode_is_named_rather_than_left_implied(tmp_path, monkeypatch):
    """The measurement that justifies the whole trust layer: a Yeoh fit to
    uniaxial data alone reproduces uniaxial to 1.7% and equibiaxial to 16.2%,
    while passing every other check in the module. A caller handed coefficients
    with a clean residual would use them for a pressurised membrane."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve()
    msg = _analysis(client, project["id"], "material_fit",
                    stretch=stretch, stress=stress, model="yeoh")

    joined = " ".join(msg["notes"])
    assert "equibiaxial" in joined and "planar" in joined
    assert "16.2%" in joined
    assert "extrapolation across deformation space" in joined


def test_small_strain_data_cannot_certify_a_fit(tmp_path, monkeypatch):
    """Below `MIN_USEFUL_STRETCH` every hyperelastic law is linear, so a fit to
    small-strain data alone is fitting one number and inventing the rest. The
    residual will be excellent, which is exactly the trap."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve(top=1.15)
    msg = _analysis(client, project["id"], "material_fit",
                    stretch=stretch, stress=stress, model="yeoh")

    assert msg["certifiable"] is False
    reach = next(q for q in msg["quantities"] if q["name"] == "max stretch in the data")
    assert reach["trustworthy"] is False
    residual = next(q for q in msg["quantities"] if q["name"] == "relative residual")
    assert residual["trustworthy"] is True, (
        "premise: the curve IS reproduced -- that is what makes this a trap")


def test_persisting_puts_the_material_on_the_record(tmp_path, monkeypatch):
    """The step that makes fitting worth doing: without it a fit is a number on
    a screen and every solve still runs on a datasheet modulus."""
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve()
    msg = _analysis(client, project["id"], "material_fit", stretch=stretch,
                    stress=stress, model="yeoh", name="batch A", persist=True)

    assert msg["persisted"] == "batch A"
    record = fresh.get(project["id"])
    assert "batch A" in record.fitted_materials
    fitted = record.fitted_materials["batch A"]
    assert fitted.material.E == pytest.approx(6.0 * 2.0e4, rel=0.06)
    # a real silicone's, not the solver's working cap of 0.45
    assert fitted.material.nu == pytest.approx(0.499)
    # the modes ride alongside, because `Material` has nowhere to put them and
    # a law reproduces the modes it saw far better than the ones it did not
    assert fitted.modes == ("uniaxial",)
    assert "equibiaxial" in fitted.uncovered


def test_a_fit_without_data_says_what_it_needs(tmp_path, monkeypatch):
    """Stretch is L = 1 + strain and stress is engineering stress in pascals.
    Both are easy to get wrong and neither is guessable from an empty request,
    so the error states them rather than saying a field is missing."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    msg = _analysis(client, project["id"], "material_fit")
    assert msg["type"] == "error", msg
    assert "L = 1 + strain" in msg["message"]
    assert "ORIGINAL cross-section" in msg["message"]


def test_an_unknown_deformation_mode_is_refused(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    msg = _analysis(client, project["id"], "material_fit",
                    modes={"torsion": {"stretch": [1.5], "stress": [1.0]}})
    assert msg["type"] == "error", msg
    assert "unknown deformation mode" in msg["message"]




def test_a_material_fit_does_not_ship_the_solver_envelope(tmp_path, monkeypatch):
    """Auditor finding #27. A fit runs no solve — it is one least-squares
    solve — so the Tier 1 XPBD envelope described nothing about it.

    Shipped under `tier1` the reader was told the result was 0.36-0.56 of
    closed form against an analytic cantilever, with caveats about substep
    counts and stair-stepped boundaries, for a fit whose measured residual was
    1e-16. `Report.__post_init__` refuses a tier outside `TIER_ENVELOPES`
    precisely so an analysis has to name the band it sits in; naming the wrong
    one satisfies the check and defeats the purpose.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve()
    msg = _analysis(client, project["id"], "material_fit",
                    stretch=stretch, stress=stress, model="yeoh")

    envelope = msg["envelope"]
    assert "no solve" in envelope["name"], envelope["name"]
    assert "0.36" not in envelope["summary"], "still shipping the XPBD band"
    assert "cantilever" not in envelope["summary"]

    joined = " ".join(envelope["caveats"])
    # the caveats have to be about fitting, not about meshing or substeps
    assert "coefficients are determined" in joined
    assert "equibiaxial" in joined
    assert "substep" not in joined and "marching-cubes" not in joined


def test_the_fit_envelope_says_its_band_is_reported_per_fit(tmp_path, monkeypatch):
    """A fit has no fixed accuracy to quote — how well the law reproduces the
    data is `relative_residual`, which varies per fit. A band of 1.0 would be a
    lie if it were read as an accuracy claim, so the basis says where the real
    number is."""
    from softcad.report import TIER_ENVELOPES

    envelope = TIER_ENVELOPES["fit"]
    assert envelope.fraction_of_closed_form == (1.0, 1.0)
    assert "relative residual" in envelope.basis
    assert "rather than as a band" in envelope.basis


@pytest.mark.solve
def test_a_persisted_fit_changes_what_a_comparison_solves(tmp_path, monkeypatch):
    """Auditor finding #26, and the claim that made it high severity.

    The route told the user "Persisted as `batch A`" while nothing read the
    dict — every solve still resolved through `materials.model.PRESETS`, so
    every number they then acted on was still the datasheet modulus. The
    docstring said persisting was "the step that makes fitting worth doing:
    without it every solve still runs on a datasheet modulus", and with it,
    every solve still ran on a datasheet modulus.

    This asserts the fitted law actually reaches the solver: a material fitted
    an order of magnitude stiffer than Ecoflex must deflect measurably less.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()
    pid = project["id"]

    # ~10x stiffer than Ecoflex 00-30's 68.9 kPa: E = 6*C10 = 6e5 Pa
    stretch, stress = _yeoh_curve(c10=1.0e5)
    fit = _analysis(client, pid, "material_fit", stretch=stretch, stress=stress,
                    model="yeoh", name="batch A", persist=True)
    assert fit["persisted"] == "batch A"

    stiff = fresh.get(pid).fitted_materials["batch A"].material
    assert stiff.E == pytest.approx(6.0e5, rel=0.06)

    table = _analysis(client, pid, "material_table",
                      materials=["ecoflex_00_30", "batch A"], resolution=6)
    assert table["type"] == "analysis", table

    # THE ASSERTION THAT MATTERS, and the one the first version of this test
    # was missing. It checked two substrings of notes that `_resolve_materials`
    # emits BEFORE any solve happens, and discarded `quantities` entirely -- so
    # it verified that a name was substituted, not that the substituted
    # stiffness reached the solver. It would have passed with E wrong by the
    # exact factor of three this module warns about (6*C10 against 2*C10).
    peaks = {q["name"]: q["value"] for q in table["quantities"]
             if "peak deflection" in q["name"]}
    assert len(peaks) == 2, f"expected a deflection per material, got {peaks}"
    fitted = next(v for k, v in peaks.items() if "batch A" in k)
    datasheet = next(v for k, v in peaks.items() if "batch A" not in k)
    # E = 6e5 Pa against Ecoflex 00-30's 68.9e3: the fitted column must be
    # several times stiffer, so it deflects several times less.
    assert fitted < datasheet / 3.0, (
        f"fitted material deflected {fitted:.4g} mm against the datasheet's "
        f"{datasheet:.4g} mm -- the fitted stiffness did not reach the solver")

    joined = " ".join(table["notes"])
    assert "batch A" in joined, "the comparison never mentions the fitted material"
    assert "fitted material" in joined

    # --- the other side of #39 -------------------------------------------
    #
    # A TRUSTED fitted material must NOT poison the ratio. Without this, the
    # whole suite passes when `_run_material_table` is mis-wired to pass
    # `used` instead of `untrusted` — they are adjacent variables on the same
    # line of `_resolve_materials`, and `used` holds every fitted name whether
    # it passed or failed. That mutation marks this row unverified for the
    # wrong reason, and #39's own test could not see it: its only fitted
    # material is the failing one.
    ratios = {q["name"]: q for q in table["quantities"] if "vs softest" in q["name"]}
    assert ratios, "no ratio rows to check"
    for name, row in ratios.items():
        assert row["trustworthy"] is True, (
            f"`batch A` passed every fit check, so {name!r} is a ratio to a law "
            f"that does follow its data: {row}")
        assert not row["mark"].strip()
        assert "NOT a ratio to that material" not in row["basis"]


@pytest.mark.solve
def test_a_fitted_material_carries_its_uncovered_modes_into_the_comparison(
        tmp_path, monkeypatch):
    """The caveat has to survive persistence. It is stripped at exactly the
    moment the numbers become usable otherwise — and a pressurised chamber wall
    is equibiaxial, which a uniaxial-only fit reproduces to 16.2%."""
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()
    pid = project["id"]

    stretch, stress = _yeoh_curve(c10=1.0e5)
    _analysis(client, pid, "material_fit", stretch=stretch, stress=stress,
              model="yeoh", name="batch A", persist=True)

    table = _analysis(client, pid, "material_table",
                      materials=["ecoflex_00_30", "batch A"], resolution=6)
    joined = " ".join(table["notes"])
    assert "not fitted to" in joined
    assert "equibiaxial" in joined and "16.2%" in joined


@pytest.mark.solve  # measured 250s
def test_the_animated_comparison_carries_its_notes_and_its_trust_mark(
        tmp_path, monkeypatch):
    """Three warnings on one path, and not one of them reached a browser.

    `_send_material_comparison` sent `notes` on `comparison_started`, where
    `ComparisonStartedMessage` declared no such field and the store branch read
    only `materials` and `frames`, so the key was discarded; it unpacked the
    untrusted set as `_untrusted` and never read it again, and sent no
    `certifiable` mark, so a law that failed its own fit checks produced no
    user-visible signal at all; and it was the one solve site of thirteen not
    wrapped in `_capturing_solver_notes`. This repo's rule, quoted inside that
    very function: *a warning that reaches no user is not a warning.*

    The count in the previous paragraph was wrong when it was written and is
    corrected here: the comparison was one of TWO bare sites, not the last one.
    `_send_animation` was the other, and `test_a_stiff_material_warns_the_
    browser_it_is_past_the_tier_ceiling` below covers it. Auditor finding #60.

    **The fixture has to earn all three, and two of its numbers are load-bearing.**
    `c10=3e5` puts the fitted law at E = 6*c10 = 1.8 MPa, above Tier 1's 1 MPa
    ceiling — that is what makes the solver warn at all. The fixture the
    neighbouring tests use is 0.6 MPa, *below* the ceiling, and with it the
    third assertion passes against the bug. `top=1.15` is what makes the fit
    fail its own checks, and it fails on stretch range rather than residual,
    so the note must name that reason and not the residual.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "compare", "seed": "loaded_finger"}).json()
    pid = project["id"]

    stretch, stress = _yeoh_curve(c10=3.0e5, top=1.15)
    fit = _analysis(client, pid, "material_fit", stretch=stretch, stress=stress,
                    model="yeoh", name="batch A", persist=True, strict=False)
    assert fit["persisted"] == "batch A", fit
    held = fresh.get(pid).fitted_materials["batch A"]
    assert held.trustworthy is False, "premise: the fit must have failed its checks"
    assert held.material.E > 1.0e6, "premise: it must be above Tier 1's ceiling"

    with client.websocket_connect(f"/ws/{pid}") as ws:
        ws.receive_json()  # document
        ws.receive_json()  # mesh
        ws.send_json({
            "type": "compare_materials",
            "materials": ["ecoflex_00_30", "batch A"],
            "frames": 2,
            "resolution": 5,
        })
        started = ws.receive_json()
        assert started["type"] == "comparison_started"
        # The key is gone rather than declared: nothing renders during the busy
        # state but a progress bar, and the solver notes do not exist yet.
        assert "notes" not in started, (
            "notes on comparison_started have no reader and never had one")

        msg = ws.receive_json()
        while msg["type"] == "animation_progress":
            msg = ws.receive_json()
        assert msg["type"] == "material_comparison", msg

    joined = " ".join(msg["notes"])

    # (1) the fitted caveats — the equibiaxial one is the text the finding named,
    # and this is the one path in the tool that animates a pressurised part
    assert "batch A" in joined, "the comparison never names the fitted material"
    assert "equibiaxial" in joined and "16.2%" in joined

    # (2) the trust mark, and the reason stated rather than assumed
    assert msg["certifiable"] is False, (
        "an untrusted fitted law is in the set and the comparison certified itself")
    assert "failing its own fit checks" in joined
    assert "stretch 1.15" in joined, (
        "the note must name the check that actually failed, not the residual")

    # (3) the solver's own warning, which reached the log and stopped there
    assert "ceiling" in joined and "MPa" in joined, (
        f"the stiffness-ceiling warning did not reach the browser: {msg['notes']}")


@pytest.mark.solve  # a real two-material comparison, same cost as the one above
def test_preset_comparison_reports_its_unfinished_frames_at_the_shipped_budget(tmp_path, monkeypatch):
    """Run the real shipped 25-step route, without replacing any solver.

    Datasheet presets do not prove that a frame reached numerical rest. This
    fixture was formerly declared trustworthy solely because no fitted law
    failed, although its ramp exhausted the cap. Keep that real regression;
    the controlled all-converged wire case lives in test_animation_qualification.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "compare", "seed": "loaded_finger"}).json()

    with client.websocket_connect(f"/ws/{project['id']}") as ws:
        ws.receive_json()
        ws.receive_json()
        ws.send_json({"type": "compare_materials",
                      "materials": ["ecoflex_00_30", "dragon_skin_30"],
                      "frames": 2, "resolution": 5})
        assert ws.receive_json()["type"] == "comparison_started"
        msg = ws.receive_json()
        while msg["type"] == "animation_progress":
            msg = ws.receive_json()

    assert msg["type"] == "material_comparison", msg
    diagnostics = [frame for material in msg["materials"] for frame in material["frameSolves"]]
    assert all(len(material["frameSolves"]) == len(material["frames"]) for material in msg["materials"])
    assert all(frame["maxSteps"] == 25 and 0 < frame["steps"] <= 25 for frame in diagnostics)
    assert any(frame["converged"] is False for frame in diagnostics), "fixture must exercise an unfinished solve"
    assert msg["certifiable"] is False
    assert "25-step" in " ".join(msg["notes"])
    assert "did not reach numerical rest" in " ".join(msg["notes"])
    assert not any("deprecated in NumPy" in note for note in msg["notes"])


def test_the_persist_note_no_longer_claims_every_solve_uses_the_fit(
        tmp_path, monkeypatch):
    """Half the original claim stays untrue until the measurement-ingest loop
    exists, so the note has to say where a fitted material CAN be used rather
    than implying it is used everywhere."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve()
    msg = _analysis(client, project["id"], "material_fit", stretch=stretch,
                    stress=stress, model="yeoh", name="batch A", persist=True)

    joined = " ".join(msg["notes"])
    assert "Name it in a material comparison" in joined
    assert "MaterialAssign` node still resolves presets" in joined


def test_persisting_without_a_name_is_refused(tmp_path, monkeypatch):
    """`name` defaulted to "fitted material", so every unnamed fit replaced the
    last one while the response reported it as persisted. A fitted law is a
    claim about one batch; quietly overwriting one with another is the exact
    confusion this module exists to end."""
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve()
    msg = _analysis(client, project["id"], "material_fit", stretch=stretch,
                    stress=stress, model="yeoh", persist=True)
    assert msg["type"] == "error", msg
    assert "needs a `name`" in msg["message"]

    # and an unnamed fit that is NOT persisted still works
    ok = _analysis(client, project["id"], "material_fit", stretch=stretch,
                   stress=stress, model="yeoh")
    assert ok["type"] == "analysis"


def test_replacing_a_persisted_fit_says_so(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve()
    _analysis(client, project["id"], "material_fit", stretch=stretch, stress=stress,
              model="yeoh", name="batch A", persist=True)
    second = _analysis(client, project["id"], "material_fit", stretch=stretch,
                       stress=stress, model="yeoh", name="batch A", persist=True)
    assert "Replaced the fit previously persisted as `batch A`" in " ".join(second["notes"])


@pytest.mark.solve
def test_an_untrustworthy_fit_cannot_certify_a_comparison(tmp_path, monkeypatch):
    """Auditor finding #34.

    `material_from_fit` refuses to build a Material from a failing fit on the
    grounds that "the resulting Material would be indistinguishable from a good
    one downstream" — and offers `strict=False` to override, which is reachable
    from the wire. Overridden, it really was indistinguishable: `FittedMaterial`
    carried only the material and its modes, so a law that failed its own checks
    became a stiffness ranking marked certifiable, under a note asserting it
    "carries its measured curve" when the defining failure is that it does not.

    Small-strain data is the cleanest way in: every hyperelastic law is linear
    near the origin, so the residual is excellent and `max_stretch` fails.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()
    pid = project["id"]

    stretch, stress = _yeoh_curve(c10=1.0e5, top=1.15)
    fit = _analysis(client, pid, "material_fit", stretch=stretch, stress=stress,
                    model="yeoh", name="bad batch", persist=True, strict=False)
    assert fit["persisted"] == "bad batch", fit
    assert fit["certifiable"] is False
    assert "PERSISTED DESPITE FAILING ITS OWN CHECKS" in " ".join(fit["notes"])

    stored = fresh.get(pid).fitted_materials["bad batch"]
    assert stored.trustworthy is False, "the mark did not survive persistence"

    table = _analysis(client, pid, "material_table",
                      materials=["ecoflex_00_30", "bad batch"], resolution=6)
    assert table["certifiable"] is False, (
        "a comparison certified a ranking against a law that does not follow "
        "the data it was fitted to")
    joined = " ".join(table["notes"])
    assert "failing its own fit checks" in joined
    assert "not the material's" in joined

    # --- #39: the half of #34 that gating `certifiable` did not fix --------
    #
    # The per-quantity mark is what this repo treats as authoritative, and the
    # RATIO is the row this analysis calls "the result, not the millimetres".
    # It was computed from convergence alone, so it shipped trustworthy=True
    # with an empty mark on the same message that says certifiable=False.
    # Measured before the fix: value=7.7082, trustworthy=True, mark=''.
    #
    # Asserted on the quantity a user acts on rather than on the message flag,
    # because the message flag was already correct and the row was not.
    rows = {q["name"]: q for q in table["quantities"]}
    ratio = next(q for name, q in rows.items()
                 if "bad batch" in name and "vs softest" in name)
    assert ratio["trustworthy"] is False, (
        f"the ratio built on a failed law shipped trustworthy: {ratio}")
    assert ratio["mark"].strip(), (
        "an unmarked row is presentable without a caveat, which is the whole "
        "harm — the message-level certifiable was already False and did not "
        "stop this")

    # and the OTHER material's ratio is marked too: a ratio is a statement
    # about the pair, and this set is anchored on the softest, so an untrusted
    # member poisons every row rather than only its own
    anchor = next(q for name, q in rows.items()
                  if "ecoflex" in name.lower() and "vs softest" in name)
    assert anchor["trustworthy"] is False, (
        "the anchor row is a ratio against the same poisoned set")


def test_a_fit_cannot_be_persisted_under_a_preset_name(tmp_path, monkeypatch):
    """Auditor finding #35.

    `_resolve_materials` consults fitted materials before presets, and both UI
    entry points compare with no argument, so the server uses
    `DEFAULT_COMPARE_MATERIALS`. Persisting a fit as `ecoflex_00_30` — the
    natural thing to do after measuring your own batch of Ecoflex — would make
    the fitted law win in the default comparison, and the user who clicked
    "Compare materials" expecting three datasheet silicones would get a batch
    law in one column with a one-character-class difference in the label.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve()
    msg = _analysis(client, project["id"], "material_fit", stretch=stretch,
                    stress=stress, model="yeoh", name="ecoflex_00_30", persist=True)
    assert msg["type"] == "error", msg
    assert "is a preset key" in msg["message"]
    assert "ecoflex_00_30-batch-1" in msg["message"], "the error must suggest a way out"

    # and the batch-suffixed name it suggests is accepted
    ok = _analysis(client, project["id"], "material_fit", stretch=stretch,
                   stress=stress, model="yeoh",
                   name="ecoflex_00_30-batch-1", persist=True)
    assert ok["persisted"] == "ecoflex_00_30-batch-1"


# --- Stage 5 · rod mode over the wire -----------------------------------------


def _slender(fresh):
    """A tentacle: length dominating its cross-section, which is the only
    regime the rod reduction is valid in."""
    from softcad.tree.document import Document
    from softcad.tree.nodes import (AppliedLoadNode, BoxNode, FixedSupportNode,
                                    MaterialAssignNode)

    doc = Document()
    rod = doc.add(BoxNode(name="Tentacle", params={"size": [10.0, 10.0, 120.0],
                                                   "center": [0.0, 0.0, 60.0]}),
                  set_root=False)
    soft = doc.add(MaterialAssignNode(name="Ecoflex", params={"preset": "ecoflex_00_30"},
                                      inputs=[doc.get_node(rod)]), set_root=False)
    held = doc.add(FixedSupportNode(
        name="Base",
        params={"selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 12.0, "side": "below"}},
        inputs=[doc.get_node(soft)]), set_root=False)
    doc.add(AppliedLoadNode(
        name="Tip",
        params={"selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 110.0, "side": "above"},
                "force": [0.01, 0.0, 0.0]},
        inputs=[doc.get_node(held)]))
    return fresh.create("tentacle", doc).id


@pytest.mark.solve
def test_rod_mode_reaches_the_browser(tmp_path, monkeypatch):
    """339 tested lines, Python-only until now.

    Shipped as an analysis rather than a quality tier because a rod returns a
    centreline with no faces and no tets: the viewport draws an indexed mesh,
    so it would render nothing, and `record.last_solve` would carry no
    `mesh.tets` for `strain_margin` or `interface_strain` to run on.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _slender(fresh)

    msg = _analysis(client, pid, "rod", axis="z")
    assert msg["type"] == "analysis", msg
    assert msg["kind"] == "rod"

    names = {q["name"] for q in msg["quantities"]}
    assert {"tip deflection", "peak deflection", "bending stiffness EI"} <= names
    assert all(q["basis"].strip() for q in msg["quantities"])

    # deflection along the length is the shape of answer a rod gives, and the
    # one the viewport cannot draw
    assert len(msg["series"]) == 1
    series = msg["series"][0]
    assert len(series["xs"]) == len(series["ys"]) > 2
    assert series["xs"][0] == 0.0 and series["xs"][-1] > series["xs"][0], (
        "arc length must run from the root along the centreline")


@pytest.mark.solve
def test_rod_mode_does_not_inherit_tier_2s_envelope(tmp_path, monkeypatch):
    """The reason this is not a quality string.

    Both the server and the toolbar classify a quality as tier1 when it is
    `preview` or `accurate` and tier2 otherwise, so an unrecognised `rod`
    quality would have been reported under Tier 2's measured band — an
    accuracy claim for a solver that was never measured against it.
    """
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _slender(fresh)

    msg = _analysis(client, pid, "rod", axis="z")
    envelope = msg["envelope"]
    assert "Rod" in envelope["name"], envelope["name"]
    assert "0.58" not in envelope["summary"], "shipping Tier 2's band"

    joined = " ".join(envelope["caveats"])
    assert "TWIST IS NOT MODELLED" in joined
    assert "1.85x" in joined, "the iteration-count measurement must travel"


@pytest.mark.solve
def test_rod_mode_says_it_is_a_mode_and_not_an_optimisation(tmp_path, monkeypatch):
    """`sim/rod.py` is explicit that switching silently "would quietly discard
    exactly the behaviour some parts are designed around (a bellows that
    balloons, a chamber that bulges)". That has to reach the user who chose it,
    not stay in a docstring."""
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _slender(fresh)

    joined = " ".join(_analysis(client, pid, "rod", axis="z")["notes"])
    assert "never an automatic optimisation" in joined
    assert "balloons" in joined
    assert "Twist is not modelled" in joined


def test_rod_mode_refuses_an_axis_it_cannot_use(tmp_path, monkeypatch):
    """The reduction takes an explicit axis and does not find a curved
    centreline, so a bad axis is a question it cannot answer rather than a
    default it should pick."""
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    pid = _slender(fresh)

    msg = _analysis(client, pid, "rod", axis="diagonal")
    assert msg["type"] == "error", msg
    assert "which way the part is long" in msg["message"]


def test_rod_mode_needs_boundary_conditions(tmp_path, monkeypatch):
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "bare", "seed": "gripper_finger"}).json()

    msg = _analysis(client, project["id"], "rod", axis="z")
    assert msg["type"] == "error", msg
    assert "no equilibrium to find" in msg["message"]


def test_the_transports_segment_count_matches_the_modules():
    """The envelope's band is measured at 25 nodes, so the default segment
    count is part of what the band describes. Duplicated so a change to either
    is visible as a change."""
    from softcad.api.ws import ROD_SEGMENTS
    from softcad.sim.rod import DEFAULT_SEGMENTS

    assert ROD_SEGMENTS == DEFAULT_SEGMENTS


def test_a_short_rod_run_returns_its_own_curve_and_qualification(tmp_path, monkeypatch):
    fresh = _fresh_store(tmp_path, monkeypatch)
    pid = _slender(fresh)
    msg = _analysis(TestClient(app), pid, "rod", axis="z", segments=12, max_steps=2)
    assert msg["type"] == "analysis", msg
    assert msg["kind"] == "rod" and "Rod" in msg["envelope"]["name"]
    assert len(msg["series"][0]["xs"]) == len(msg["series"][0]["ys"]) == 13
    assert msg["series"][0]["ys"][-1] > 0
    assert msg["certifiable"] is False, "two steps do not establish equilibrium"
    assert {q["name"] for q in msg["quantities"]} >= {"tip deflection", "peak deflection", "bending stiffness EI"}
    assert "Twist is not modelled" in " ".join(msg["notes"])


@pytest.mark.parametrize("node_type,params,label", [
    ("AppliedPressure", {"selector_kind": "all", "kilopascals": 5}, "AppliedPressure"),
    ("ObstacleContact", {"obstacle": {"kind": "plane", "normal": [0, 0, 1], "offset": 0}}, "Contact"),
    ("SelfContact", {}, "SelfContact"),
])
def test_rod_refuses_boundary_conditions_it_would_ignore(tmp_path, monkeypatch, node_type, params, label):
    from softcad.tree.nodes import NODE_TYPES

    fresh = _fresh_store(tmp_path, monkeypatch)
    pid = _slender(fresh)
    doc = fresh.get(pid).document
    doc.add(NODE_TYPES[node_type](name="Unsupported rod BC", params=params,
                                  inputs=[doc.get_node(doc.root_id)]))
    # A sentinel prevents a historical implementation from spending minutes
    # computing a plausible answer with this boundary condition discarded.
    def should_not_solve(*args, **kwargs):
        raise ValueError("solver reached before boundary-condition refusal")
    monkeypatch.setattr("softcad.sim.rod.solve_as_rod", should_not_solve)

    msg = _analysis(TestClient(app), pid, "rod")
    assert msg["type"] == "error", msg
    assert "rod mode cannot apply" in msg["message"] and label in msg["message"]
    assert msg["request_id"] == "rod"


@pytest.mark.parametrize("name,value", [
    ("segments", 1), ("segments", 3.5), ("segments", True),
    ("max_steps", 0), ("max_steps", -1), ("max_steps", 2.5),
    ("max_steps", None), ("max_steps", "not a number"),
])
def test_rod_rejects_invalid_discretization_before_solving(tmp_path, monkeypatch, name, value):
    fresh = _fresh_store(tmp_path, monkeypatch)
    pid = _slender(fresh)
    def should_not_solve(*args, **kwargs):
        raise ValueError("solver reached before input refusal")
    monkeypatch.setattr("softcad.sim.rod.solve_as_rod", should_not_solve)

    msg = _analysis(TestClient(app), pid, "rod", **{name: value})
    assert msg["type"] == "error", msg
    assert f"{name} must be a whole number" in msg["message"]
    assert msg["request_id"] == "rod"


@pytest.mark.parametrize("missing", ["FixedSupport", "AppliedLoad"])
def test_rod_requires_a_support_and_drive(tmp_path, monkeypatch, missing):
    fresh = _fresh_store(tmp_path, monkeypatch)
    pid = _slender(fresh)
    doc = fresh.get(pid).document
    # Keep the geometry connected while bypassing exactly one BC feature.
    nodes = [doc.get_node(node_id) for node_id in doc.node_ids]
    target = next(node for node in nodes if node.node_type == missing)
    for node in nodes:
        node.inputs = [target.inputs[0] if entry is target else entry for entry in node.inputs]
    if doc.root_id == target.id:
        doc.set_root(target.inputs[0].id)
    def should_not_solve(*args, **kwargs):
        raise ValueError("solver reached without support and drive")
    monkeypatch.setattr("softcad.sim.rod.solve_as_rod", should_not_solve)

    msg = _analysis(TestClient(app), pid, "rod")
    assert msg["type"] == "error", msg
    assert "FixedSupport and an AppliedLoad or Gravity" in msg["message"]


def test_ogden_works_on_a_single_curve(tmp_path, monkeypatch):
    """Auditor finding #30. The plain stretch/stress path is the shape this
    route's docstring makes the headline case, and `model="ogden"` failed on it
    with "unsupported model" — which reads as "this project has no Ogden" when
    `fit_ogden` exists and is exactly the uniaxial Ogden entry point.

    That put `start_agreement` and the degenerate/at-bounds/redundant notes out
    of reach for the only data shape anyone has, while the docstring cites
    Ogden's eleven local minima as the headline justification for the whole
    trust layer.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    stretch, stress = _yeoh_curve()
    msg = _analysis(client, project["id"], "material_fit", stretch=stretch,
                    stress=stress, model="ogden", starts=8)
    assert msg["type"] == "analysis", msg

    names = {q["name"] for q in msg["quantities"]}
    assert any(n.startswith("mu") for n in names), f"no Ogden coefficients: {names}"
    # the restart-consensus note is only reachable on the Ogden path, and it is
    # the reason the trust layer exists
    assert "random restarts" in " ".join(msg["notes"])


def test_a_failing_fit_names_the_check_that_failed(tmp_path, monkeypatch):
    """Auditor finding #29, and the measurement behind it.

    `material_from_fit` picked its reason with a ternary on `max_stretch`, so
    all four Ogden-only failures were reported as residual failures. Measured on
    a real fit: a two-term Ogden of a clean neo-Hookean curve reproduces it to
    `relative_residual` ~6e-10 and fails on restart consensus — and was told
    "relative residual 0.000 exceeds 0.05, so the law does not follow the data".

    The six failures have different fixes — pull the sample further, change the
    model, raise `starts`, fit fewer terms — so naming the wrong one sends the
    caller to change the wrong thing.
    """
    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()

    # a clean neo-Hookean curve fitted as 2-term Ogden: excellent residual,
    # failing on the restart/degeneracy checks
    import numpy as np
    L = np.linspace(1.05, 2.6, 24)
    stress = [float(v) for v in 2.0 * (L - 1.0 / L ** 2) * 2.0e4]
    msg = _analysis(client, project["id"], "material_fit",
                    stretch=[float(v) for v in L], stress=stress,
                    model="ogden", starts=8, name="batch A", persist=True)

    joined = " ".join(msg["notes"])
    residual = next(q for q in msg["quantities"] if q["name"] == "relative residual")
    assert residual["value"] < 1e-6, "premise: the curve IS reproduced"

    if msg["persisted"] is None:
        # refused, and the refusal must not blame the residual
        assert "Not persisted" in joined
        assert "does not follow the data" not in joined, (
            f"blamed the residual for a fit reproducing its data to "
            f"{residual['value']:.2g}")


def test_a_persisted_failing_fit_carries_its_real_reason(tmp_path, monkeypatch):
    """Closes queued #40. The comparison note asserted the residual explanation
    for every failure because `FittedMaterial` had nowhere to put the real one —
    its own `why` said "FittedMaterial did not gain max_stretch so the note
    cannot state it"."""
    fresh = _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": "fit", "seed": "loaded_finger"}).json()
    pid = project["id"]

    # An OGDEN failure, deliberately, not a small-strain one. The first version
    # of this test used small-strain data — and that is the one case the broken
    # two-way ternary gets RIGHT, since its first branch keys on `max_stretch`.
    # It passed with the bug restored. The ternary is only wrong for the four
    # Ogden-only exits, so the test has to use one of those.
    import numpy as np
    L = np.linspace(1.05, 2.6, 24)
    stress = [float(v) for v in 2.0 * (L - 1.0 / L ** 2) * 2.0e4]
    fit = _analysis(client, pid, "material_fit", stretch=[float(v) for v in L],
                    stress=stress, model="ogden", starts=8,
                    name="bad batch", persist=True, strict=False)
    assert fit["persisted"] == "bad batch", fit

    residual = next(q for q in fit["quantities"] if q["name"] == "relative residual")
    assert residual["value"] < 1e-6, "premise: the curve IS reproduced"

    stored = fresh.get(pid).fitted_materials["bad batch"]
    assert stored.failure_reason, "the reason did not survive persistence"
    reason = stored.failure_reason
    assert "does not follow the data" not in reason, (
        f"blamed the residual for a fit reproducing its data to "
        f"{residual['value']:.2g}: {reason}")
    assert "restarts" in reason or "terms" in reason, (
        f"the real Ogden failure was never named: {reason}")

    table = _analysis(client, pid, "material_table",
                      materials=["ecoflex_00_30", "bad batch"], resolution=6)
    joined = " ".join(table["notes"])
    assert "does not follow the data" not in joined, (
        "the comparison blamed the residual for an Ogden restart/degeneracy "
        "failure")
    assert ("restarts" in joined or "terms" in joined), (
        f"the comparison never states the real reason: {joined[:300]}")
