"""Which sealed void takes what load at depth — and what this must not claim.

THE SPLIT THIS FEATURE RESTS ON. `PRODUCT.md` Stage 3 lists sealed-cavity
flagging as unbuilt and `depth.py` records why it stopped: whether a wall
crushes needs a measured modulus, and this project has none. But "will it
survive" and "what load does it see" are different questions. Only the first
needs material data. These tests pin the second and pin that the first stays
refused.

THE NUMBER CAME FROM THE REPO'S OWN CONSTANTS AND NOT FROM GENERIC PHYSICS,
which is the whole of `depth.py`'s standing rule ("No coefficient enters a
reported number"). One atmosphere of differential is 10.3474m in fresh water
and 10.0768m in sea, from `FRESH_WATER_KG_M3 = 998.2`, `SEA_WATER_KG_M3 =
1025.0`, `GRAVITY_M_S2 = 9.81` and `ATMOSPHERIC_PRESSURE = 101325.0`. The
textbook "10.2m per atmosphere" is 1 bar per 1000 kg/m^3 -- neither constant is
this repo's -- and a draft of this feature was going to report it.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.buoyancy import FRESH_WATER_KG_M3, GRAVITY_M_S2, SEA_WATER_KG_M3
from softcad.depth import hydrostatic_pressure
from softcad.measure import displaced_volume
from softcad.sim.pneumatic import ATMOSPHERIC_PRESSURE


def jacket_and_chamber():
    """A void wrapping a second void — the shape the extent exists for.

    `wall_unresolved`'s own note says "A hollow swimmer is that shape by
    construction", and a swimmer is this project's target morphology.
    """
    part = sc.subtract(sc.box((40.0, 40.0, 40.0)), sc.box((30.0, 30.0, 30.0)))
    part = sc.union(part, sc.box((16.0, 16.0, 16.0)))
    return sc.subtract(part, sc.box((8.0, 8.0, 8.0)))


class TestTheHeadComesFromThisRepositorysConstants:

    def test_one_atmosphere_is_not_ten_point_two_metres(self):
        """The figure a draft of this feature was going to report.

        10.2m is `1 bar / (1000 kg/m^3 * 9.81)`. This repo holds neither that
        atmosphere nor that density, and `depth.py`'s header forbids a
        coefficient entering a reported number.
        """
        fresh = ATMOSPHERIC_PRESSURE / hydrostatic_pressure(1.0, FRESH_WATER_KG_M3)
        sea = ATMOSPHERIC_PRESSURE / hydrostatic_pressure(1.0, SEA_WATER_KG_M3)
        assert fresh == pytest.approx(10.3474, abs=5e-4)
        assert sea == pytest.approx(10.0768, abs=5e-4)
        # And the two differ by more than the rounding that hides the error.
        assert fresh - sea > 0.2

    def test_the_head_is_rho_g_d_exactly(self):
        """The atmospheres cancel, so the differential is the hydrostatic head.

        A void sealed at one atmosphere sees `atm + rho*g*D` outside against
        `atm` inside. Pinned against the constants rather than a literal so a
        change to either density is caught here.
        """
        for rho in (FRESH_WATER_KG_M3, SEA_WATER_KG_M3):
            for depth in (0.0, 1.0, 10.0, 137.5):
                assert hydrostatic_pressure(depth, rho) == pytest.approx(
                    rho * GRAVITY_M_S2 * depth, rel=1e-12)

    def test_the_surface_is_a_real_input_and_loads_nothing(self):
        assert hydrostatic_pressure(0.0, FRESH_WATER_KG_M3) == 0.0


class TestTheExtentTellsTwoVoidsApart:
    """#294's reason for touching `measure.Cavity` at all."""

    def test_two_nested_cavities_share_a_centroid(self):
        """THE DEFECT THE EXTENT FIXES, measured rather than argued.

        Volume and centroid were the only handles on a cavity. On a jacket
        wrapping a chamber both centroids land on the same point, so two rows
        of a report would have been indistinguishable by position.
        """
        found = displaced_volume(jacket_and_chamber(), resolution=48)
        assert len(found.cavities) == 2
        first, second = found.cavities
        assert np.allclose(first.centroid_mm, second.centroid_mm, atol=0.05)

    def test_and_their_extents_do_not(self):
        found = displaced_volume(jacket_and_chamber(), resolution=48)
        spans = []
        for cavity in found.cavities:
            lo, hi = cavity.bounds_mm
            spans.append(max(h - l for l, h in zip(lo, hi)))
        assert spans[0] > 3.0 * spans[1], (
            f"the extents do not separate the two voids: {spans}")

    def test_the_inner_cavitys_box_contains_its_own_centroid(self):
        """A convex void's centroid is inside its own box.

        NAMED FOR THE INNER ONE, which is what it tests: `cavities` is sorted
        by descending volume, so index 1 is the small chamber. An earlier name
        said "outer" while the body read `cavities[1]` -- rule 11 caught the
        mismatch. The jacket is the interesting case and it is NOT this one:
        its centroid lies in the chamber it wraps, not in itself.
        """
        found = displaced_volume(jacket_and_chamber(), resolution=48)
        inner = found.cavities[1]
        lo, hi = inner.bounds_mm
        for axis in range(3):
            assert lo[axis] <= inner.centroid_mm[axis] <= hi[axis]

    def test_the_jackets_centroid_is_not_in_the_jacket(self):
        """The non-convex case, measured rather than asserted.

        The jacket's centre of mass lands in the CHAMBER it wraps. That is why
        a centroid cannot identify a row and the extent had to be added -- and
        a draft of this work claimed the point sat in the SOLID, which the
        field falsifies.
        """
        part = jacket_and_chamber()
        found = displaced_volume(part, resolution=48)
        jacket = found.cavities[0]
        at_centroid = float(np.asarray(
            part(np.array([jacket.centroid_mm], dtype=float)))[0])
        # Positive is outside the solid, so the point is in a void -- and the
        # jacket's own box does not reach the middle, so it is the other void.
        assert at_centroid > 0.0
        chamber = found.cavities[1]
        lo, hi = chamber.bounds_mm
        for axis in range(3):
            assert lo[axis] <= jacket.centroid_mm[axis] <= hi[axis]

    def test_the_box_is_contained_by_the_cavity_not_the_other_way(self):
        """The direction of the extent error, pinned.

        Cell centres, so the box is SHORT on every face. The shipped comment
        said the box "always CONTAINS the cavity" two lines above saying it is
        short -- both cannot be true, and this is which.
        """
        found = displaced_volume(jacket_and_chamber(), resolution=48)
        lo, hi = found.cavities[0].bounds_mm
        # The jacket void runs to +/-15mm by construction.
        assert hi[0] < 15.0
        assert lo[0] > -15.0

    def test_a_single_cavity_still_reports_a_box(self):
        part = sc.subtract(sc.box((30.0, 30.0, 30.0)), sc.box((10.0, 10.0, 10.0)))
        found = displaced_volume(part, resolution=40)
        assert len(found.cavities) == 1
        lo, hi = found.cavities[0].bounds_mm
        assert all(h > l for l, h in zip(lo, hi))


def _fresh_store(tmp_path, monkeypatch):
    """All three bindings, or the POST and the socket use different stores."""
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


def _run(tmp_path, monkeypatch, name, params=None, seed="pneunet_finger"):
    from fastapi.testclient import TestClient

    from softcad.api.app import app

    _fresh_store(tmp_path, monkeypatch)
    client = TestClient(app)
    project = client.post("/projects", json={"name": name, "seed": seed}).json()
    with client.websocket_connect(f"/ws/{project['id']}") as ws:
        ws.receive_json()
        ws.receive_json()
        ws.send_json({"type": "run_analysis", "kind": "cavity_load",
                      "request_id": "cl", "params": params or {}})
        return _await_type(ws, "analysis", "error")


class TestItReachesTheBrowser:
    """Rule 9: a capability that stops at the API boundary is the bug.

    Every module-level test above drives `displaced_volume` and
    `hydrostatic_pressure` directly. None of them would notice a route that
    never dispatched, sent a message type no panel reads, or dropped a payload
    field.

    THAT IS NOT HYPOTHETICAL IN THIS REPO: `level_trim` shipped its first draft
    sending `"type": "analysis_result"` where every other route sends
    `"analysis"`, so the browser would have waited forever, and it was caught
    by a wire test rather than by any of its twenty-odd module tests. (An
    earlier version of this docstring said that happened "within the last three
    commits", which is false -- the last three commits touch only the queue.)
    """

    def test_it_is_a_listed_kind(self):
        from softcad.api import ws

        assert "cavity_load" in ws.ANALYSIS_KINDS

    def test_the_readout_reaches_the_browser_with_a_basis(
            self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "cl-basis",
                   {"depth_m": 50.0, "resolutions": [24, 32]})
        assert msg["type"] == "analysis", msg
        assert msg["kind"] == "cavity_load"
        assert msg["quantities"], "no readout reached the browser"
        for quantity in msg["quantities"]:
            assert quantity["basis"].strip(), "a number without a basis is a float"
        for field in ("kind", "quantities", "series", "overlays", "envelope",
                      "certifiable", "notes", "retained"):
            assert field in msg, f"the panel reads `{field}` and it is missing"
        assert "cavity_load" in msg["retained"]

    def test_the_head_on_the_panel_is_the_shipped_constant(
            self, tmp_path, monkeypatch):
        """The number the whole route exists to report, checked end to end.

        Pinned against `hydrostatic_pressure` rather than a literal, so the
        textbook figure cannot creep back in through the handler.
        """
        msg = _run(tmp_path, monkeypatch, "cl-head",
                   {"depth_m": 50.0, "resolutions": [24, 32]})
        assert msg["type"] == "analysis", msg
        head = [q for q in msg["quantities"] if q["name"] == "external head at depth"]
        assert head, [q["name"] for q in msg["quantities"]]
        expected = hydrostatic_pressure(50.0, FRESH_WATER_KG_M3) / 1000.0
        assert head[0]["value"] == pytest.approx(expected, rel=1e-12)

    def test_a_requested_density_is_honoured(self, tmp_path, monkeypatch):
        """#295: this route read `water` and never `water_density_kg_m3`.

        A caller asking for sea water BY DENSITY got a fresh-water head 2.61%
        low, marked trustworthy, with a basis line naming 998.2 -- so the
        payload stated the substitution and gave no reason to doubt the figure
        beside it. The test that existed drove `water`, which is the path that
        worked.
        """
        msg = _run(tmp_path, monkeypatch, "cl-density",
                   {"depth_m": 50.0, "water_density_kg_m3": SEA_WATER_KG_M3,
                    "resolutions": [24, 32]})
        assert msg["type"] == "analysis", msg
        head = [q for q in msg["quantities"]
                if q["name"] == "external head at depth"][0]
        expected = hydrostatic_pressure(50.0, SEA_WATER_KG_M3) / 1000.0
        assert head["value"] == pytest.approx(expected, rel=1e-12)
        # And the basis names the density the caller asked for, not the default.
        assert "1025" in head["basis"]

    def test_sea_water_gives_a_different_head(self, tmp_path, monkeypatch):
        """If `water` were ignored the two would match, and the route would be
        quoting fresh-water loads for a sea-going part."""
        fresh = _run(tmp_path, monkeypatch, "cl-fresh",
                     {"depth_m": 50.0, "resolutions": [24, 32]})
        sea = _run(tmp_path, monkeypatch, "cl-sea",
                   {"depth_m": 50.0, "water": "sea", "resolutions": [24, 32]})
        def head(msg):
            return [q for q in msg["quantities"]
                    if q["name"] == "external head at depth"][0]["value"]
        assert head(sea) > head(fresh)
        assert head(sea) / head(fresh) == pytest.approx(
            SEA_WATER_KG_M3 / FRESH_WATER_KG_M3, rel=1e-12)


class TestWhatItMustNeverClaim:
    """The refusals are the feature, not decoration on it."""

    def test_it_refuses_the_survival_question_in_words(
            self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "cl-survival",
                   {"depth_m": 50.0, "resolutions": [24, 32]})
        joined = " ".join(msg["notes"])
        assert "WHETHER A WALL SURVIVES IS NOT ANSWERED" in joined
        assert "measured modulus" in joined

    def test_it_says_load_is_not_risk(self, tmp_path, monkeypatch):
        """A list of voids with a pressure beside each reads as a ranking. It
        is not one, and the route has to say so where the list is."""
        msg = _run(tmp_path, monkeypatch, "cl-risk",
                   {"depth_m": 50.0, "resolutions": [24, 32]})
        joined = " ".join(msg["notes"])
        assert ("THAT IS THE LOAD, NOT THE RISK" in joined
                or "NO SEALED CAVITY WAS FOUND" in joined)

    def test_it_admits_it_cannot_spot_a_pressurised_chamber(
            self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "cl-chamber",
                   {"depth_m": 50.0, "resolutions": [24, 32]})
        joined = " ".join(msg["notes"])
        assert "CANNOT TELL A PRESSURISED CHAMBER FROM A PLAIN VOID" in joined
        assert "depth_envelope" in joined

    def test_agreeing_grids_are_not_sold_as_a_complete_list(
            self, tmp_path, monkeypatch):
        """#185: a wall of one to two cells closes up under BOTH masks at once,
        so both gates stay silent and agree on the wrong answer."""
        msg = _run(tmp_path, monkeypatch, "cl-complete",
                   {"depth_m": 50.0, "resolutions": [24, 32]})
        joined = " ".join(msg["notes"])
        assert ("not as 'this is every void'" in joined
                or "THE TWO GRIDS DISAGREE" in joined
                or "A WALL IS UNRESOLVED" in joined
                or "NO SEALED CAVITY WAS FOUND" in joined)


class TestTheDepthLimitReversesTheBound:
    """Past ~225m `rho*g*D` stops being an upper bound, and the route says so.

    `depth.py` states it: water is compressible, so the real column is heavier
    than the formula says and the formula UNDER-predicts.
    `incompressible_depth_limit` is 224.67m fresh and 218.79m sea.

    THE ROUTE SHIPPED WITHOUT THIS GUARD. Every sentence it prints calls the
    differential an upper bound, and past the limit that direction reverses --
    the unsafe way round. `_run_depth_envelope` already gated on exactly this
    constant; this route did not, and no test asked. Rule 11 found it.
    """

    def test_a_shallow_depth_is_trusted_and_called_an_upper_bound(
            self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "cl-shallow",
                   {"depth_m": 50.0, "resolutions": [24, 32]})
        head = [q for q in msg["quantities"]
                if q["name"] == "external head at depth"][0]
        assert head["trustworthy"] is True
        assert "An UPPER BOUND" in head["basis"]

    def test_past_the_limit_the_bound_is_withdrawn(self, tmp_path, monkeypatch):
        from softcad.depth import incompressible_depth_limit

        beyond = incompressible_depth_limit(FRESH_WATER_KG_M3) + 100.0
        msg = _run(tmp_path, monkeypatch, "cl-deep",
                   {"depth_m": beyond, "resolutions": [24, 32]})
        assert msg["type"] == "analysis", msg
        head = [q for q in msg["quantities"]
                if q["name"] == "external head at depth"][0]
        assert head["trustworthy"] is False
        assert "NOT an upper bound" in head["basis"]
        assert "UNDER-predicts" in head["basis"]
        assert msg["certifiable"] is False
        assert "UNDER-REPORTS" in " ".join(msg["notes"])

    def test_the_limit_is_density_dependent(self):
        from softcad.depth import incompressible_depth_limit

        fresh = incompressible_depth_limit(FRESH_WATER_KG_M3)
        sea = incompressible_depth_limit(SEA_WATER_KG_M3)
        assert fresh > sea
        assert fresh == pytest.approx(224.67, abs=0.01)
        assert sea == pytest.approx(218.79, abs=0.01)


class TestTheRefusals:

    def test_a_negative_depth_is_refused(self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "cl-neg", {"depth_m": -5.0})
        assert msg["type"] == "error"
        assert "at or below the surface" in msg["message"]

    def test_the_surface_is_accepted(self, tmp_path, monkeypatch):
        """Zero is a real input: no load, not a degenerate case."""
        msg = _run(tmp_path, monkeypatch, "cl-zero",
                   {"depth_m": 0.0, "resolutions": [24, 32]})
        assert msg["type"] == "analysis", msg
        head = [q for q in msg["quantities"]
                if q["name"] == "external head at depth"][0]
        assert head["value"] == 0.0

    def test_an_unknown_water_is_refused(self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "cl-water", {"water": "brine"})
        assert msg["type"] == "error"
        assert "must be one of" in msg["message"]

    def test_a_bad_resolution_pair_is_refused(self, tmp_path, monkeypatch):
        msg = _run(tmp_path, monkeypatch, "cl-res", {"resolutions": [32, 24]})
        assert msg["type"] == "error"
        assert "must rise" in msg["message"]
