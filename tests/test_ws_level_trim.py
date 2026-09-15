"""The `level_trim` route over the wire.

RULE 9 REQUIRES THIS AND THE REASON IS THIS PROJECT'S OWN HISTORY: a capability
that stops at the Python layer is the bug most of its recent work has been
about. `test_leveltrim.py` drives `level_trim()` directly; nothing there would
notice a route that never dispatched, sent the wrong message type, or dropped
the payload fields the panel reads. One of those was real while this was being
written -- the handler sent `"type": "analysis_result"` where every other route
sends `"analysis"`, so the browser would have waited forever.
"""

import pytest


def _fresh_store(tmp_path, monkeypatch):
    """All three bindings, or the POST lands in a different store from the
    socket and the connection closes on an unknown project."""
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr("softcad.api.routes.store", fresh)
    monkeypatch.setattr("softcad.api.ws.store", fresh)
    return fresh


def _await_type(ws, *wanted):
    seen = []
    for _ in range(64):
        message = ws.receive_json()
        seen.append(message.get("type"))
        if message.get("type") in wanted:
            return message
    raise AssertionError(f"never saw any of {wanted}; saw {seen}")


def _run(tmp_path, monkeypatch, name, params=None, seed="loaded_finger"):
    from fastapi.testclient import TestClient

    from softcad.api.app import app

    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": name, "seed": seed}).json()
    with client.websocket_connect(f"/ws/{project['id']}") as ws:
        ws.receive_json()
        ws.receive_json()
        ws.send_json({"type": "run_analysis", "kind": "level_trim",
                      "request_id": "lt", "params": params or {}})
        return _await_type(ws, "analysis", "error")


class TestTheRouteReachesTheBrowser:

    def test_it_dispatches_at_all(self, tmp_path, monkeypatch):
        """`level_trim` must be a kind the server answers, not just a module.

        A missing dispatch arm falls through to the parameter-sweep path and
        raises `KeyError: node_id`, which is why this asserts on the kind
        rather than merely on not-an-error.
        """
        msg = _run(tmp_path, monkeypatch, "lt-dispatch", {"resolutions": [16, 24]})
        assert msg["type"] in ("analysis", "error"), msg
        if msg["type"] == "analysis":
            assert msg["kind"] == "level_trim"
        else:
            # A seed that sinks or is already level still answers in this
            # route's own words rather than crashing.
            assert "node_id" not in msg["message"]

    def test_it_is_a_listed_kind(self):
        from softcad.api import ws

        assert "level_trim" in ws.ANALYSIS_KINDS


#: ONE OF THE TWO shipped seeds that float with a comfortably resolved offset,
#: and the one these tests use. Measured at 24/32: offset 0.11906mm against a
#: grid-to-grid gap of 0.01287mm, so `offset_resolved` passes by 9.3x, and the
#: solid reaches 24.715mm along the offset direction.
#:
#: THE OTHER SIX, measured rather than assumed, because an earlier version of
#: this comment got the count and the verdict wrong. THREE sink outright
#: (`floppy_tentacle`, `graded_finger`, `loaded_finger`). `gripper_finger`
#: carries no material at all and RAISES rather than sinking, which is a
#: different refusal. `pneumatic_gripper` floats and resolves by 7.2x, so it
#: would serve here too. `pneunet_finger` floats and resolves by 1.06x -- it
#: CLEARS the gate, by 6%, rather than being refused by it, which is the
#: opposite of what this comment said; it is unusable here because a margin
#: that thin is meaningless, not because the route turns it away.
#:
#: Named rather than inlined because if it ever stops floating these tests must
#: fail loudly rather than quietly skip.
FLOATING_SEED = "closing_gripper"


class TestTheAnswerOnAPartThatNeedsIt:
    """A part with a real, resolved offset, driven end to end.

    NO `pytest.skip` IN THIS CLASS, DELIBERATELY. An earlier draft skipped when
    the seed sank, which meant the assertions that matter -- the payload shape
    and the level-is-not-stable note -- never ran at all and the file reported
    green. A test that skips on the only input it was written for is not a
    test.
    """

    def test_the_readout_carries_a_basis_on_every_number(self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "lt-basis", {"resolutions": [24, 32]},
                   seed=FLOATING_SEED)
        assert msg["type"] == "analysis", msg
        assert msg["quantities"], "no readout reached the browser"
        names = [q["name"] for q in msg["quantities"]]
        assert any("levelling ballast" in n for n in names), names
        assert any("after ballast" in n for n in names), (
            "the residual must be a NUMBER on the panel, not prose in a note: "
            "it is the figure that says how far from level the part still is")
        for quantity in msg["quantities"]:
            assert quantity["basis"].strip(), "a number without a basis is a float"

    def test_the_payload_has_the_shape_the_panel_reads(self, tmp_path, monkeypatch):
        """Every other analysis sends these, and the panel reads them by name.

        A route that omits `retained` drops the export list, and one that omits
        `certifiable` reads as uncertified regardless of what it measured.
        """
        msg = _run(tmp_path, monkeypatch, "lt-shape", {"resolutions": [24, 32]},
                   seed=FLOATING_SEED)
        assert msg["type"] == "analysis", msg
        for field in ("kind", "quantities", "series", "overlays", "envelope",
                      "certifiable", "notes", "retained"):
            assert field in msg, f"the panel reads `{field}` and it is missing"
        assert "level_trim" in msg["retained"], (
            "the analysis must be retained under its own kind or it is "
            "exportable only as whatever ran last")

    def test_it_says_level_is_not_stable(self, tmp_path, monkeypatch):
        """The one claim this route must never let a reader assume.

        A zero trimming moment makes the drawn attitude an EQUILIBRIUM. It says
        nothing about whether the part stays there, which is GM's question --
        and a part can be perfectly level and capsize at the first nudge.
        """
        msg = _run(tmp_path, monkeypatch, "lt-stable", {"resolutions": [24, 32]},
                   seed=FLOATING_SEED)
        assert msg["type"] == "analysis", msg
        joined = " ".join(msg["notes"])
        assert "LEVEL IS NOT THE SAME AS STABLE" in joined
        assert "metacentric" in joined


class TestThePlacePositionIsInsideThePart:
    """#275, over the wire: the note names a point, and it must be in the part.

    The route prints "PLACE x g AT (a, b, c) mm". Before #275 that point was
    `com + station * offset_direction`, which had no containment property at
    all -- +10.90mm outside on this very seed, inside on `pneunet_finger`,
    depending on the shape and the grid. Nothing in either test file noticed,
    because the only test with "inside" in its name asserted a range on a
    scalar.

    This drives the real route and evaluates the real field at the real
    coordinates the user is shown.
    """

    @staticmethod
    def _place_position(notes):
        import re

        for note in notes:
            found = re.search(
                r"PLACE .*? AT \(([-0-9.e+]+), ([-0-9.e+]+), ([-0-9.e+]+)\) mm",
                note)
            if found:
                return tuple(float(g) for g in found.groups())
        raise AssertionError(f"no PLACE note in: {notes}")

    def test_the_coordinates_the_user_is_given_are_in_the_solid(
            self, tmp_path, monkeypatch):
        import numpy as np

        from softcad.api.seeds import SEEDS

        msg = _run(tmp_path, monkeypatch, "lt-inside", {"resolutions": [24, 32]},
                   seed=FLOATING_SEED)
        assert msg["type"] == "analysis", msg
        position = self._place_position(msg["notes"])
        part = SEEDS[FLOATING_SEED]().compile()
        sdf = float(np.asarray(part(np.array([position], dtype=float)))[0])
        assert sdf <= 0.0, (
            f"the route told the user to put ballast at {position}, which is "
            f"{sdf:.4g}mm OUTSIDE the solid")

    def test_it_says_the_position_moves_with_resolution(
            self, tmp_path, monkeypatch):
        """The cost of the fix, stated rather than hidden.

        The position is a cell of the grid, so it changes when the grid does --
        by 45.8mm between the two grids on this seed, landing on opposite sides
        of the palm rim. (An earlier version of this docstring said "a
        different finger"; rule 11 measured both picks as inside the palm
        cylinder and 8.2mm to 35.9mm clear of every finger.) That is an honest
        grid-dependent answer where before there was one with no containment
        property at all, and the note has to say so.
        """
        msg = _run(tmp_path, monkeypatch, "lt-moves", {"resolutions": [24, 32]},
                   seed=FLOATING_SEED)
        joined = " ".join(msg["notes"])
        assert "MOVES WITH RESOLUTION" in joined
        assert "not as a drilling coordinate" in joined


class TestTheUnresolvedOffsetBranch:
    """The route declining to invent a correction, driven over the wire.

    THIS BRANCH HAD NO TEST UNTIL A MUTATION SURVIVED. Corrupting the `kind`
    it sends left the suite green, because every other test in this file uses
    a resolution pair on which the offset IS resolved and so never reaches
    here. An untested branch in the arm that produces a USER-FACING REFUSAL is
    the worst place to have one: it is the path a reader meets when the tool is
    being careful, and it would have shipped sending a kind no panel knows.
    """

    #: `closing_gripper` at 32/48: offset 0.03869mm against a grid-to-grid gap
    #: of 0.08037mm, so the offset is inside its own uncertainty and there is
    #: nothing this grid can honestly correct.
    UNRESOLVED = {"resolutions": [32, 48]}

    def test_it_refuses_to_invent_a_correction(self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "lt-unresolved", self.UNRESOLVED,
                   seed=FLOATING_SEED)
        assert msg["type"] == "analysis", msg
        assert msg["kind"] == "level_trim"
        assert msg["quantities"] == [], (
            "a ballast computed from an offset indistinguishable from zero is "
            "noise with a unit on it, and must not be reported as a number")
        assert msg["certifiable"] is False
        joined = " ".join(msg["notes"])
        assert "NOTHING TO CORRECT" in joined
        # AND IT MUST NOT CLAIM THE PART IS LEVEL. Declining to measure and
        # measuring zero are different answers, and this route has repeatedly
        # been the place that blurs them.
        assert "NOT a claim that the part floats level" in joined

    def test_it_is_still_retained_and_shaped_like_the_others(self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "lt-unresolved-shape", self.UNRESOLVED,
                   seed=FLOATING_SEED)
        for field in ("kind", "quantities", "series", "overlays", "envelope",
                      "certifiable", "notes", "retained"):
            assert field in msg, f"the panel reads `{field}` and it is missing"
        assert "level_trim" in msg["retained"]


class TestTheRefusals:
    """Each one is a refusal rather than a number, and says which."""

    def test_a_bad_resolution_pair_is_refused(self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "lt-res", {"resolutions": [96, 64]})
        assert msg["type"] == "error"
        assert "must rise" in msg["message"]

    def test_a_negative_station_is_refused_with_the_reason(self, tmp_path, monkeypatch):
        """Ballast on the far side makes the trim worse, so a sign slip has to
        be an error rather than a silently terrible answer."""
        msg = _run(tmp_path, monkeypatch, "lt-station",
                   {"resolutions": [16, 24], "station_mm": -5.0})
        assert msg["type"] == "error"
        assert "must be positive" in msg["message"]
        assert "worse" in msg["message"]

    def test_a_non_numeric_station_is_refused(self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "lt-nan",
                   {"resolutions": [16, 24], "station_mm": "far"})
        assert msg["type"] == "error"
        assert "must be a number" in msg["message"]

    def test_disagreeing_water_arguments_are_refused(self, tmp_path, monkeypatch):
        """The shared parser is the point: `waterline` already refuses this,
        and the two routes must not drift apart on what they accept."""
        msg = _run(tmp_path, monkeypatch, "lt-water",
                   {"resolutions": [16, 24], "water": "sea",
                    "water_density_kg_m3": 998.2})
        assert msg["type"] == "error"
        assert "disagree" in msg["message"]


class TestTheSharedParser:
    """`_water_params` is shared by FIVE routes, so prove they all use it.

    THIS HARNESS PREDATES THE UNIFICATION AND IS WHY IT WAS CHEAP. It already
    asserted two routes produce BYTE-IDENTICAL error text, which is exactly the
    invariant one parser establishes -- so #295 extended the list rather than
    inventing a way to check.

    WHAT IT DEFENDS, measured before the fix: three of the five routes silently
    substituted fresh water for what the caller asked. `cavity_load` ignored
    `water_density_kg_m3` and shipped a head 2.61% low marked trustworthy;
    `buoyancy` and `ballast_trim` ignored `water`, so a request for sea water
    BY NAME returned fresh, and `water="brine"` was accepted without comment.
    The three pointed in different directions, which is why reading any one
    route did not reveal the pattern -- only driving them against the same
    inputs did.

    `depth_envelope` IS THE SIXTH AND IS DELIBERATELY NOT HERE. It validates a
    pressure boundary condition and a depth BEFORE any water parsing, so it
    cannot be driven from this file's fixture; `tests/test_depth.py` covers it
    on a pressurised part. Its text is the one the shared parser adopted.

    ONE ORDERING CONSTRAINT, and it is load-bearing: the routes do not all
    check water first. `_flotation_params`, `buoyancy` and `ballast_trim` parse
    resolutions before water; `cavity_load` parses water first. So these tests
    send bad WATER with VALID resolutions. Sending both bad would reach
    different messages and the byte-identity assertion would fail for a reason
    that has nothing to do with the parser.
    """

    #: Every route that takes water and can be driven from this fixture.
    WATER_ROUTES = ("waterline", "level_trim", "cavity_load", "buoyancy",
                    "ballast_trim")

    def _drive_all(self, tmp_path, monkeypatch, params):
        from fastapi.testclient import TestClient

        from softcad.api.app import app

        _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects",
                              json={"name": "shared", "seed": "loaded_finger"}).json()
        messages = {}
        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            for kind in self.WATER_ROUTES:
                sent = dict(params)
                if kind == "cavity_load":
                    sent.setdefault("depth_m", 10.0)
                ws.send_json({"type": "run_analysis", "kind": kind,
                              "request_id": kind, "params": sent})
                messages[kind] = _await_type(ws, "analysis", "error")
        return messages

    def test_every_water_route_refuses_a_non_positive_density(
            self, tmp_path, monkeypatch):
        """Zero is the one that hides: `or` treats it as absent.

        `ws.py` carries two written post-mortems for that exact slip, and
        `cavity_load` shipped a third version of it.
        """
        for bad in (0.0, -5.0):
            messages = self._drive_all(tmp_path, monkeypatch,
                                       {"water_density_kg_m3": bad})
            for kind, message in messages.items():
                assert message["type"] == "error", f"{kind} accepted {bad}"
                assert "must be positive" in message["message"], kind

    def test_every_water_route_refuses_an_unknown_fluid(
            self, tmp_path, monkeypatch):
        """`buoyancy` and `ballast_trim` accepted `brine` silently."""
        messages = self._drive_all(tmp_path, monkeypatch, {"water": "brine"})
        for kind, message in messages.items():
            assert message["type"] == "error", f"{kind} accepted brine"
            assert "must be one of" in message["message"], kind

    def test_every_water_route_refuses_a_contradiction(
            self, tmp_path, monkeypatch):
        """A name and a density that disagree are the same field said twice."""
        messages = self._drive_all(
            tmp_path, monkeypatch,
            {"water": "sea", "water_density_kg_m3": 998.2})
        for kind, message in messages.items():
            assert message["type"] == "error", f"{kind} accepted the pair"
            assert "disagree" in message["message"], kind

    def test_the_refusal_is_byte_identical_across_all_five(
            self, tmp_path, monkeypatch):
        """ONE PARSER MEANS ONE MESSAGE, and that is checkable.

        This began as a two-route assertion. Extending it to five is what
        makes the unification provable rather than asserted: five routes
        cannot produce identical text by coincidence.
        """
        messages = self._drive_all(tmp_path, monkeypatch,
                                   {"water_density_kg_m3": -1.0})
        texts = {kind: m["message"] for kind, m in messages.items()}
        distinct = set(texts.values())
        assert len(distinct) == 1, (
            "two routes parsing the same argument differently is a defect "
            f"waiting on someone to notice the answers disagree: {texts}")

    def test_the_text_tells_the_caller_what_to_send_instead(
            self, tmp_path, monkeypatch):
        """The reason the parser unified UP rather than down.

        `depth_envelope`'s was the only one of the five that named the two
        shipped densities, so adopting any other text would have cost every
        route that sentence.
        """
        messages = self._drive_all(tmp_path, monkeypatch, {"water": "brine"})
        for kind, message in messages.items():
            assert "water_density_kg_m3" in message["message"], kind

    def test_both_routes_refuse_the_same_bad_input(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        from softcad.api.app import app

        _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects",
                              json={"name": "both", "seed": "loaded_finger"}).json()
        messages = {}
        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            for kind in ("waterline", "level_trim"):
                ws.send_json({"type": "run_analysis", "kind": kind,
                              "request_id": kind,
                              "params": {"water_density_kg_m3": -1.0}})
                messages[kind] = _await_type(ws, "analysis", "error")
        assert messages["waterline"]["type"] == "error"
        assert messages["level_trim"]["type"] == "error"
        assert messages["waterline"]["message"] == messages["level_trim"]["message"], (
            "two routes parsing the same arguments differently is a defect "
            "waiting on someone to notice the answers disagree")
