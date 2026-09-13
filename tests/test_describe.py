"""Stage 1: does this tool answer the question you are about to ask it?

`PRODUCT.md` files Stage 1 as "all build. Nothing exists to wrap." The geometry
half of that is a wizard, and a wizard is worth very little -- the feature tree
can already be built by hand. The half that earns the stage is `feasibility`:
checking a stated target against what this project has *measured*, so a designer
finds out in the first ten seconds rather than after a week.

These tests are mostly about the verdicts being honest in the direction that
costs something. A tool that overstates what it can do is worse than one that
says nothing, because the number it produces looks exactly like a real one.
"""

from __future__ import annotations

import pytest

from softcad.describe import (ENVIRONMENTS, MORPHOLOGIES, OUT_OF_REACH,
                              REACHABLE, TARGET_UNITS, UNMODELLED, UNVERIFIED,
                              Intent, feasibility, starting_point, summary)
from softcad.library.actuators import BEST_MEASURED_CURVATURE


class TestTheRegistriesRefuseWhatTheyCannotCheck:
    """Free text here would be collected, displayed next to the checked
    targets, and never checked. That is worse than refusing it."""

    def test_an_unknown_morphology_is_refused(self):
        with pytest.raises(ValueError, match="unknown morphology"):
            Intent(morphology="jellyfish")

    def test_an_unknown_environment_is_refused(self):
        with pytest.raises(ValueError, match="unknown environment"):
            Intent(morphology="finger", environment="vacuum")

    def test_an_unknown_target_is_refused(self):
        with pytest.raises(ValueError, match="unknown target"):
            Intent(morphology="finger", targets={"wingspan": 3.0})

    def test_every_target_has_a_unit(self):
        """A bare number in a targets table reads as whatever the reader
        assumes. 20 could be kPa or PSI, and they differ by 7x."""
        assert all(u.strip() for u in TARGET_UNITS.values())


class TestWaterIsNotModelledAndSaysSo:
    """The verdict that earns this stage.

    Searching this codebase for drag, added mass or a Reynolds number outside
    the pneumatic tube model finds nothing. A submerged part is therefore SOLVED
    exactly as a part in air, and every number the solve produces is the dry one
    -- silently, unless something says otherwise.

    Buoyancy is the exception since #174 and does not change that: it is
    measured as a static readout beside the solve, not inside it, so the
    verdicts below are unmoved. Added mass is the dominant term for a soft body
    accelerating in water and is still absent.
    """

    def test_submerged_is_marked_unmodelled(self):
        assert ENVIRONMENTS["submerged"]["modelled"] is False
        note = ENVIRONMENTS["submerged"]["note"]
        assert "added mass" in note and "drag" in note and "buoyancy" in note

    def test_thrust_and_swim_speed_are_unmodelled_in_any_environment(self):
        """Not merely unverified. There is nothing here to compute them from:
        thrust is a property of the fluid the body moves through, and this tool
        has no fluid. Reporting them as `unverified` would imply a number
        exists that simply has not been checked."""
        for environment in ("air", "submerged"):
            verdicts = {v.target: v for v in feasibility(Intent(
                morphology="swimmer", environment=environment,
                targets={"thrust": 0.05, "swim_speed": 50.0}))}
            assert verdicts["thrust"].verdict == UNMODELLED
            assert verdicts["swim_speed"].verdict == UNMODELLED
            assert not verdicts["thrust"].answerable

    def test_a_submerged_swimmer_is_told_most_of_it_is_unanswerable(self):
        """The whole point, on the case that motivates it. A swimmer asking for
        thrust, speed and cycle life gets three unmodelled verdicts, and finding
        that out before designing is the value."""
        intent = Intent(morphology="swimmer", environment="submerged",
                        targets={"reach": 80.0, "thrust": 0.05,
                                 "swim_speed": 50.0, "cycle_count": 100_000})
        report = summary(intent)
        assert report["environmentModelled"] is False
        assert report["answerable"] == 1
        assert report["stated"] == 4

    def test_a_submerged_cycle_time_is_the_dry_one(self):
        """Fill timing IS modelled, so the naive answer is `reachable`. But the
        chamber it inflates is pushing against water this tool does not model,
        and quoting a dry cycle time for a swimmer is precisely the confident
        wrong number."""
        dry = {v.target: v for v in feasibility(Intent(
            morphology="finger", targets={"cycle_time": 0.5}))}
        wet = {v.target: v for v in feasibility(Intent(
            morphology="swimmer", environment="submerged",
            targets={"cycle_time": 0.5}))}
        assert dry["cycle_time"].verdict == REACHABLE
        assert wet["cycle_time"].verdict == UNMODELLED


class TestTheSweepVerdictUsesTheMeasuredCurvature:
    """C1 in PROBLEMS.md: curl is measured 15x short of what a PneuNet needs.
    Stage 1 is where that should be said, before the design exists."""

    def test_a_closing_gripper_target_is_out_of_reach(self):
        verdicts = {v.target: v for v in feasibility(Intent(
            morphology="gripper", targets={"sweep_angle": 90.0, "reach": 60.0}))}
        sweep = verdicts["sweep_angle"]
        assert sweep.verdict == OUT_OF_REACH
        # and it must say how much actuator the target would actually need
        assert "441 mm" in sweep.basis or "441" in sweep.basis

    def test_a_modest_sweep_on_the_same_length_is_reachable(self):
        verdicts = {v.target: v for v in feasibility(Intent(
            morphology="finger", targets={"sweep_angle": 8.0, "reach": 60.0}))}
        assert verdicts["sweep_angle"].verdict == REACHABLE

    def test_the_bound_is_the_generous_one(self):
        """`BEST_MEASURED_CURVATURE` is the asymmetric bellows at its optimum,
        not `finger_actuator`, which measured 0.0875 deg/mm. Using the generous
        bound means a target that fails here fails against anything this
        project has built -- the verdict is conservative in the direction that
        matters."""
        length = 60.0
        boundary = length * BEST_MEASURED_CURVATURE
        under = feasibility(Intent(morphology="finger",
                                   targets={"sweep_angle": boundary * 0.9,
                                            "reach": length}))[0]
        over = feasibility(Intent(morphology="finger",
                                  targets={"sweep_angle": boundary * 1.1,
                                           "reach": length}))[0]
        assert under.verdict == REACHABLE
        assert over.verdict == OUT_OF_REACH

    def test_a_longer_actuator_moves_the_boundary(self):
        """Sweep is curvature times length, so the verdict has to depend on the
        stated reach. A fixed threshold would call the same angle unreachable on
        a 500 mm tentacle as on a 20 mm finger."""
        short = feasibility(Intent(morphology="finger",
                                   targets={"sweep_angle": 30.0, "reach": 60.0}))[0]
        long = feasibility(Intent(morphology="tentacle",
                                  targets={"sweep_angle": 30.0, "reach": 400.0}))[0]
        assert short.verdict == OUT_OF_REACH
        assert long.verdict == REACHABLE


class TestPayloadStaysDeferred:
    def test_payload_is_unverified_not_reachable(self):
        """`grip_envelope` exists, and section E of PROBLEMS.md says do not ship
        an absolute payload figure: its own docstring records every size
        reporting `holding`, including a 30 mm bar in a 24 mm gap. Stage 1 must
        not quietly promise what the roadmap deliberately withheld."""
        verdict = feasibility(Intent(morphology="gripper",
                                     targets={"payload": 0.5}))[0]
        assert verdict.verdict == UNVERIFIED
        assert "30 mm bar in a 24 mm gap" in verdict.basis

    def test_cycle_count_is_unmodelled(self):
        """No damage model, no Mullins effect, no cyclic softening anywhere."""
        verdict = feasibility(Intent(morphology="finger",
                                     targets={"cycle_count": 50_000}))[0]
        assert verdict.verdict == UNMODELLED


class TestTheStartingPointIsHonestAboutHavingNone:
    def test_a_seeded_morphology_names_its_seed(self):
        seed, how = starting_point(Intent(morphology="gripper"))
        from softcad.api.seeds import SEEDS
        assert seed in SEEDS
        assert "editable" in how

    def test_a_morphology_with_no_seed_returns_none(self):
        """Handing a swimmer the nearest seed -- a gripper -- would be edited
        into shape by someone who assumed the tool had understood them, and the
        geometry would carry a provenance that never matched the intent."""
        seed, how = starting_point(Intent(morphology="swimmer"))
        assert seed is None
        assert "authored from primitives" in how

    def test_every_named_seed_actually_exists(self):
        """A registry pointing at a seed that was renamed would fail at project
        creation, after the user had already answered every question."""
        from softcad.api.seeds import SEEDS
        for name, spec in MORPHOLOGIES.items():
            if spec.get("seed"):
                assert spec["seed"] in SEEDS, f"{name} names a missing seed"
