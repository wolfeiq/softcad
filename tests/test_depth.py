"""What the water takes back from a pneumatic actuator, checked against closed form.

#228. `sim/pneumatic.py` is gauge-referenced to ATMOSPHERE throughout, and
until this existed nothing in the project knew about depth -- so every fill
time and valve size the app reported was a dry-air figure, silently, for a
project whose target morphology is a swimmer (Mary, 2026-09-13).

THE NUMBER THESE TESTS EXIST FOR is the cancellation depth, and it is small
enough to be the point: a chamber at 20 kPa gauge -- the condition
`library/actuators.py` quotes its headline figures at -- has nothing left to
inflate it with at 2.04 m in fresh water. That is wading depth: an actuator
this project can build stops working before it is two body-lengths under, the
longest part the library draws being a 60mm finger.

The sign is the thing most likely to ship backwards, so it is pinned in both
directions: above the cancellation depth the effective gauge is positive and
falling, below it the value is NEGATIVE rather than clamped at zero, because a
clamp would hide exactly the case this module exists to expose.
"""

from __future__ import annotations

import math

import pytest

from softcad.depth import (ATMOSPHERIC_PRESSURE, FRESH_WATER_KG_M3,
                           MAX_DENSITY_DRIFT, SEA_WATER_KG_M3,
                           WATER_BULK_MODULUS_PA, ambient_at_depth,
                           cancellation_depth, depth_envelope, effective_gauge,
                           hydrostatic_pressure, incompressible_depth_limit)

#: The pressure this project's own actuator figures are quoted at.
DESIGN_PA = 20.0e3


class TestTheArithmeticIsTheOneInThePhysicsBook:
    """`rho*g*h`, and nothing else. Pinned to the digit."""

    def test_a_twenty_kilopascal_chamber_is_cancelled_at_wading_depth(self):
        """The headline number, both fluids.

        Recomputed from `g = 9.81` and the two densities in `buoyancy.py`:
        `20e3 / (998.2 * 9.81)` and `20e3 / (1025.0 * 9.81)`. Quoted here to
        more digits than the report prints, so a change of constant shows up
        as a failure rather than as a rounding.
        """
        assert cancellation_depth(DESIGN_PA, FRESH_WATER_KG_M3) == pytest.approx(
            2.04241232587669, rel=1e-12)
        assert cancellation_depth(DESIGN_PA, SEA_WATER_KG_M3) == pytest.approx(
            1.9890107157952313, rel=1e-12)

    def test_sea_water_cancels_shallower_by_exactly_its_density_ratio(self):
        """Not "about the same". The 2.7% between the fluids is larger than
        several effects this project reports, which is why `buoyancy.py` carries
        them as two named constants rather than one called `water`."""
        fresh = cancellation_depth(DESIGN_PA, FRESH_WATER_KG_M3)
        sea = cancellation_depth(DESIGN_PA, SEA_WATER_KG_M3)
        assert sea < fresh
        assert fresh / sea == pytest.approx(SEA_WATER_KG_M3 / FRESH_WATER_KG_M3, rel=1e-12)

    def test_the_column_matches_the_table_the_task_was_filed_on(self):
        """The four depths in #228's own filing, in fresh water, in kPa."""
        expected = {0.5: 4.896171, 1.0: 9.792342, 2.0: 19.584684, 5.0: 48.96171}
        for depth_m, kpa in expected.items():
            assert hydrostatic_pressure(depth_m) / 1e3 == pytest.approx(kpa, rel=1e-9)

    def test_at_the_surface_the_ambient_is_atmosphere_exactly(self):
        """What makes this safe to hand `fill_report`'s `ambient` parameter: at
        zero depth it reduces to the dry-air case rather than changing the
        answer for a part on a bench."""
        assert ambient_at_depth(0.0) == ATMOSPHERIC_PRESSURE
        assert ambient_at_depth(0.0, SEA_WATER_KG_M3) == ATMOSPHERIC_PRESSURE

    def test_ambient_is_absolute_and_the_gauge_is_not(self):
        """Two different pressures with the same units, which is the confusion
        this whole module is about. At 2 m the surroundings are at about 121 kPa
        ABSOLUTE while the chamber has about 0.4 kPa GAUGE left."""
        ambient = ambient_at_depth(2.0)
        assert ambient == pytest.approx(ATMOSPHERIC_PRESSURE + 19584.684, rel=1e-9)
        assert effective_gauge(DESIGN_PA, 2.0) == pytest.approx(415.316, rel=1e-6)


class TestTheSignIsTheAnswer:
    """Below the cancellation depth the number goes negative and stays a number."""

    def test_below_the_cancellation_depth_the_gauge_is_negative_not_clamped(self):
        deep = cancellation_depth(DESIGN_PA) * 2.0
        left = effective_gauge(DESIGN_PA, deep)
        assert left < 0.0, "a clamp at zero would hide the case this exists to show"
        # Exactly one design pressure below, because at 2x the cancellation
        # depth the column is 2x the design gauge.
        assert left == pytest.approx(-DESIGN_PA, rel=1e-12)

    def test_at_the_cancellation_depth_itself_it_counts_as_cancelled(self):
        """`<= 0`, so the boundary is on the cancelled side: at exactly that
        depth chamber and surroundings are at the same pressure and there is no
        net push either way."""
        env = depth_envelope(DESIGN_PA, cancellation_depth(DESIGN_PA))
        assert env.effective_gauge_pa == pytest.approx(0.0, abs=1e-9)
        assert env.cancelled is True
        assert env.fraction_remaining == pytest.approx(0.0, abs=1e-12)

    def test_the_fraction_remaining_is_one_at_the_surface(self):
        env = depth_envelope(DESIGN_PA, 0.0)
        assert env.fraction_remaining == 1.0
        assert env.cancelled is False


class TestTheOneAssumptionThatCanFail:
    """Constant density with depth -- bounded, stated, and tested."""

    def test_the_limit_is_where_the_density_has_drifted_by_a_tenth_of_a_percent(self):
        limit = incompressible_depth_limit(FRESH_WATER_KG_M3)
        assert limit == pytest.approx(
            MAX_DENSITY_DRIFT * WATER_BULK_MODULUS_PA
            / (FRESH_WATER_KG_M3 * 9.81), rel=1e-12)
        # About 225 m fresh and 219 m sea -- far past anything a soft actuator
        # sees, which is the point: the assumption is bounded rather than left
        # implicit.
        assert limit == pytest.approx(224.665, rel=1e-5)
        assert incompressible_depth_limit(SEA_WATER_KG_M3) == pytest.approx(
            218.791, rel=1e-5)

    def test_trustworthiness_turns_on_depth_and_nothing_else(self):
        """No mesh, no solve, no material -- so there is exactly one thing to
        test, and it is a property of the depth rather than of the part."""
        limit = incompressible_depth_limit()
        assert depth_envelope(DESIGN_PA, limit - 1.0).trustworthy is True
        assert depth_envelope(DESIGN_PA, limit + 1.0).trustworthy is False
        # Two very different chambers at one depth agree, because the chamber
        # is not part of the question.
        shallow = depth_envelope(1.0e3, 10.0)
        strong = depth_envelope(500.0e3, 10.0)
        assert shallow.trustworthy is strong.trustworthy is True


class TestItRefusesRatherThanReturningSomethingPlausible:

    def test_a_depth_above_the_surface_is_not_a_depth(self):
        with pytest.raises(ValueError, match="above the surface"):
            hydrostatic_pressure(-1.0)

    def test_a_chamber_at_or_below_atmosphere_is_not_being_filled(self):
        """The same guard `fill_report` applies to its own target."""
        with pytest.raises(ValueError, match="must be positive"):
            cancellation_depth(0.0)
        with pytest.raises(ValueError, match="must be positive"):
            effective_gauge(-1.0, 1.0)

    def test_water_is_not_a_specification(self):
        with pytest.raises(ValueError, match="must be positive"):
            hydrostatic_pressure(1.0, 0.0)


def _pressurised(kilopascals=(20.0,)):
    """A document with chambers and nothing else that matters.

    No solve and no mesh: the handler reads boundary conditions and does
    arithmetic, so the geometry only has to exist. A sphere with a void is the
    cheapest thing that carries an `AppliedPressure` honestly.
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
    node = doc.add(
        MaterialAssignNode(name="Ecoflex", params={"preset": "ecoflex_00_30"},
                           inputs=[doc.get_node(shell)]),
        set_root=False)
    for i, kpa in enumerate(kilopascals):
        node = doc.add(
            AppliedPressureNode(
                name=f"Chamber {i}",
                params={
                    "kilopascals": kpa,
                    "selector_kind": "sphere",
                    "selector_params": {"center": [0.0, 0.0, 0.0], "radius": 7.0},
                },
                inputs=[doc.get_node(node)]),
            set_root=(i == len(kilopascals) - 1))
    return doc


class TestTheDepthEnvelopeReachesTheBrowser:
    """The capability over the real websocket.

    The plan requires a wire test for every analysis kind, because a capability
    that stops at the Python layer is the defect this phase exists to fix --
    `sim/pneumatic.py` had a complete fill model unreachable from the app for
    the whole of M4, and `trim()` was correct and unreachable for two cycles.
    """

    def _fresh_store(self, tmp_path, monkeypatch):
        from softcad.api import store as store_module

        fresh = store_module.ProjectStore(tmp_path)
        monkeypatch.setattr(store_module, "store", fresh)
        monkeypatch.setattr("softcad.api.routes.store", fresh)
        monkeypatch.setattr("softcad.api.ws.store", fresh)
        return fresh

    def _run(self, tmp_path, monkeypatch, params, kilopascals=(20.0,)):
        from fastapi.testclient import TestClient

        from softcad.api.app import app

        fresh = self._fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        pid = fresh.create("depth", _pressurised(kilopascals)).id
        with client.websocket_connect(f"/ws/{pid}") as ws:
            ws.receive_json()          # document
            ws.receive_json()          # mesh
            ws.send_json({"type": "run_analysis", "kind": "depth_envelope",
                          "request_id": "depth", "params": params})
            msg = ws.receive_json()
            while msg["type"] == "analysis_progress":
                msg = ws.receive_json()
            return msg

    def _quantity(self, msg, fragment):
        found = [q for q in msg["quantities"] if fragment in q["name"]]
        assert len(found) == 1, [q["name"] for q in msg["quantities"]]
        return found[0]

    def test_the_cancellation_depth_arrives_as_a_number(self, tmp_path, monkeypatch):
        msg = self._run(tmp_path, monkeypatch, {"depth_m": 1.0, "water": "fresh"})
        assert msg["type"] == "analysis", msg
        assert msg["kind"] == "depth_envelope"

        cancel = self._quantity(msg, "cancellation depth")
        assert cancel["unit"] == "m"
        assert cancel["value"] == pytest.approx(2.04241232587669, rel=1e-9)

        left = self._quantity(msg, "effective gauge")
        assert left["unit"] == "kPa"
        # 20 kPa less the 9.792342 kPa column at 1 m.
        assert left["value"] == pytest.approx(10.207658, rel=1e-6)

        ambient = self._quantity(msg, "ambient pressure")
        assert ambient["value"] == pytest.approx(111.117342, rel=1e-6)

        # Every number carries its basis -- the guarantee `report.Quantity`
        # exists for, checked here because this is a new producer of them.
        assert all(q["basis"].strip() for q in msg["quantities"])

    def test_it_is_certifiable_without_a_solve_or_a_second_grid(
            self, tmp_path, monkeypatch):
        """The first kind whose `certifiable` turns on neither. There is no
        integral here to have converged -- `rho*g*h` is closed form in three
        stated numbers -- so a two-resolution gate would have nothing to
        measure and a hardcoded False would understate what this is worth."""
        msg = self._run(tmp_path, monkeypatch, {"depth_m": 1.0})
        assert msg["certifiable"] is True
        assert msg["envelope"]["name"] == "Hydrostatic (closed form)"
        assert all(q["trustworthy"] is True for q in msg["quantities"])

    def test_past_the_density_limit_it_says_so_instead(self, tmp_path, monkeypatch):
        """Deeper than `incompressible_depth_limit`, the constant-density
        assumption has drifted and the numbers stop being certifiable. The
        arithmetic is unchanged; what changed is whether it describes water."""
        msg = self._run(tmp_path, monkeypatch, {"depth_m": 400.0})
        assert msg["type"] == "analysis", msg
        assert msg["certifiable"] is False
        assert any("constant-density" in n for n in msg["notes"]), msg["notes"]
        assert all(q["trustworthy"] is False for q in msg["quantities"])

    def test_sea_water_is_named_rather_than_sent_as_a_density(
            self, tmp_path, monkeypatch):
        """The UI says which fluid; the server owns the number. A density
        literal in the frontend would be a second copy of a datasheet constant
        across a language boundary no test crosses."""
        fresh = self._run(tmp_path, monkeypatch, {"depth_m": 1.0, "water": "fresh"})
        sea = self._run(tmp_path, monkeypatch, {"depth_m": 1.0, "water": "sea"})
        assert (self._quantity(sea, "cancellation depth")["value"]
                < self._quantity(fresh, "cancellation depth")["value"])
        assert self._quantity(sea, "cancellation depth")["value"] == pytest.approx(
            1.9890107157952313, rel=1e-9)

    def test_a_fluid_said_twice_and_differently_is_refused(self, tmp_path, monkeypatch):
        """Not resolved by preferring one. They are the same field said twice,
        and picking a winner would put a density in the basis line that the
        caller never asked for."""
        msg = self._run(tmp_path, monkeypatch,
                        {"depth_m": 1.0, "water": "sea", "water_density_kg_m3": 998.2})
        assert msg["type"] == "error", msg
        assert "disagree" in msg["message"]

    def test_there_is_no_default_depth(self, tmp_path, monkeypatch):
        """The one input the tool cannot guess. A default would put a number
        this program invented at the top of a report about the user's part."""
        msg = self._run(tmp_path, monkeypatch, {})
        assert msg["type"] == "error", msg
        assert "depth_m" in msg["message"] and "no default" in msg["message"]

    def test_zero_depth_is_accepted_and_means_the_surface(self, tmp_path, monkeypatch):
        """`0.0` is falsy, and the buoyancy handler shipped a bug where `or`
        swallowed a requested zero. A refused zero here would mean the surface
        could not be asked for at all."""
        msg = self._run(tmp_path, monkeypatch, {"depth_m": 0})
        assert msg["type"] == "analysis", msg
        assert self._quantity(msg, "effective gauge")["value"] == pytest.approx(20.0)
        assert self._quantity(msg, "water column")["value"] == 0.0

    def test_a_depth_above_the_surface_is_refused(self, tmp_path, monkeypatch):
        msg = self._run(tmp_path, monkeypatch, {"depth_m": -1.0})
        assert msg["type"] == "error", msg
        assert "above the surface" in msg["message"]

    def test_a_part_with_no_chamber_says_so_rather_than_answering(
            self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        from softcad.api.app import app

        self._fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects",
                              json={"name": "solid", "seed": "loaded_finger"}).json()
        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "run_analysis", "kind": "depth_envelope",
                          "request_id": "depth", "params": {"depth_m": 1.0}})
            msg = ws.receive_json()
            while msg["type"] == "analysis_progress":
                msg = ws.receive_json()
        assert msg["type"] == "error", msg
        assert "pressure boundary condition" in msg["message"]

    def test_two_chambers_at_two_pressures_get_two_envelopes(
            self, tmp_path, monkeypatch):
        """Reported per distinct design pressure. Two chambers at the SAME
        pressure share one envelope -- printing it twice would read as two
        findings -- and the note says the lowest cancels first."""
        msg = self._run(tmp_path, monkeypatch, {"depth_m": 1.0},
                        kilopascals=(20.0, 50.0, 20.0))
        assert msg["type"] == "analysis", msg
        names = [q["name"] for q in msg["quantities"]]
        assert "cancellation depth at 20 kPa" in names, names
        assert "cancellation depth at 50 kPa" in names, names
        assert len([n for n in names if n.startswith("cancellation")]) == 2, names
        assert any("cancels first" in n for n in msg["notes"]), msg["notes"]

    def test_the_note_names_the_dry_air_figures_it_does_not_correct(
            self, tmp_path, monkeypatch):
        """It must not quietly retrofit `chamber_fill`. Folding a correction
        into a different kind would leave the wrong number on screen under the
        old name, so the gap is stated and filed instead."""
        msg = self._run(tmp_path, monkeypatch, {"depth_m": 1.0})
        joined = " ".join(msg["notes"])
        assert "DRY-AIR" in joined and "chamber_fill" in joined

    def test_it_never_says_whether_the_part_survives(self, tmp_path, monkeypatch):
        """`PRODUCT.md:120`'s sealed-cavity collapse flagging is NOT built, and
        a pressure readout that drifted into a survival verdict would be the
        one thing this was told not to do."""
        msg = self._run(tmp_path, monkeypatch, {"depth_m": 100.0})
        joined = " ".join(msg["notes"]).lower()
        assert "never whether the part survives" in joined
        for word in ("collapse", "crushes", "buckles", "fails"):
            # "crushes" appears once, inside the sentence that refuses the
            # verdict. Nothing may assert one.
            assert f"the part {word}" not in joined, joined

    def test_it_is_a_retainable_report_kind(self, tmp_path, monkeypatch):
        """`_retain_report` refuses a kind outside `ANALYSIS_KINDS` and a tier
        outside `TIER_ENVELOPES`, so retention is what proves both are
        registered rather than merely dispatched."""
        from softcad.api import ws

        assert "depth_envelope" in ws.ANALYSIS_KINDS
        msg = self._run(tmp_path, monkeypatch, {"depth_m": 1.0})
        assert "depth_envelope" in msg["retained"], msg["retained"]


def test_no_second_copy_of_atmospheric_pressure():
    """`depth.py` re-exports `sim/pneumatic.py`'s constant rather than defining
    one. Two atmospheres in one repo is how a gauge pressure and an absolute
    one end up differing by a number nobody can find."""
    from softcad.sim import pneumatic

    assert ATMOSPHERIC_PRESSURE is pneumatic.ATMOSPHERIC_PRESSURE
    assert math.isclose(ATMOSPHERIC_PRESSURE, 101325.0)
