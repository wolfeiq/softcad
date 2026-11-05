"""The ballast that makes a drawn attitude an equilibrium, and what it achieves.

THE FIXTURE IS THE POINT OF HALF THIS FILE. #248 records that
`horizontal_offset_mm` is effectively untested -- "a version of `waterline()`
that always returned an offset of 0.0 would pass the entire suite" -- because
the one asymmetry test in `test_waterline.py` reaches for `mfield.blend`, which
does not exist, and falls back to a UNIFORM material. A uniform part has its
centre of mass in the middle of its own solid, which is very close to where the
submerged centroid is, so the offset it produces is at the noise floor.

`sponson()` below fixes that with GEOMETRY instead: a hull with a pod hung off
one side and a cavity cut off-centre, which puts real distance between the two
centres. On the current authored enclosure the 64/96 pair gives 0.269676 mm and
0.274685 mm. The gap is 0.005009 mm, so the fine offset exceeds it by 54.8x.
That is what makes every assertion here about the trim rather than about noise.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.leveltrim import level_trim
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.waterline import PointBallast, waterline

#: Datasheet-style, not measured -- this project has no measured materials
#: (Mary, 2026-09-13). Denser than fresh water, like every shipped preset, so
#: this part floats on its sealed cavity and not on its material.
SILICONE = Material(name="silicone-ish", E=2.0e5, nu=0.45, rho=1100.0)

# Explicit grids for the historical numerical experiments. Recovered from
# the sampled tight_bounds implementation before authored enclosures.
SPONSON_GRID = ([-20.425531914893618,-10.310030395136776,-15.454238432961834],
                [35.858156028368796,10.31003039513677,15.454238432961834])
GRIPPER_GRID = ([-25.05099628503883,-26.78014184397163,-4.085106382978722],
                [25.87234042553191,26.780141843971634,60.239108409321155])


def sponson(material=SILICONE):
    """A hull with a pod on one side and an off-centre cavity."""
    hull = sc.union(sc.box((40.0, 20.0, 30.0)),
                    sc.translate(sc.box((18.0, 12.0, 12.0)), (26.0, 0.0, -6.0)))
    return sc.subtract(hull, sc.box((30.0, 12.0, 20.0))).with_material(
        mfield.uniform(material))


class TestTheFixtureItself:
    """#248's missing fixture: a part with an offset a grid can actually see."""

    def test_the_offset_is_far_above_the_two_grid_gap(self):
        coarse = waterline(sponson(), resolution=64)
        fine = waterline(sponson(), resolution=96)
        gap = abs(fine.horizontal_offset_mm - coarse.horizontal_offset_mm)
        assert fine.floats and coarse.floats
        # The comparison `ws.py` makes, and it must pass by a wide margin or
        # nothing else in this file is measuring the trim.
        assert abs(fine.horizontal_offset_mm) > gap
        assert fine.horizontal_offset_mm / gap > 50.0

    def test_a_uniform_symmetric_part_has_a_far_smaller_offset(self):
        """The control, and the reason the sponson needs its pod.

        Without this the test above proves nothing: an assertion that one part
        has a big offset is only interesting beside a part that does not.

        NOT "has no resolvable offset", which is what this was called until
        rule 11 measured it. The symmetric part reads 0.00614mm at res 64
        against a two-grid gap of 0.00046mm, so by `offset_resolved` -- the
        definition of resolved used everywhere else in this work -- its offset
        IS resolved, by 14x. It is simply 50x smaller than the sponson's. The
        honest claim is the ratio, not a threshold that sounds like a verdict.
        """
        box = sc.subtract(sc.box((40.0, 20.0, 30.0)),
                          sc.box((30.0, 12.0, 20.0))).with_material(
            mfield.uniform(SILICONE))
        fine = waterline(box, resolution=96)
        assert fine.floats
        assert fine.horizontal_offset_mm < 0.05
        assert (waterline(sponson(), resolution=96).horizontal_offset_mm
                > 20.0 * fine.horizontal_offset_mm)


class TestTheBallastParameter:
    """`waterline(ballast=...)` -- mass and centre move, displacement does not."""

    #: Every reported figure of the UNBALLASTED solve at resolution 64,
    #: measured against the module as it stood BEFORE the `ballast` parameter
    #: existed (`git show HEAD:softcad/waterline.py`, compared field by field
    #: at resolutions 48, 64 and 96). They agreed exactly, and these are the
    #: values from that comparison.
    #:
    #: GOLDEN VALUES, DELIBERATELY. A test that compares two fresh calls to
    #: each other pins only determinism and would pass however this path
    #: changed -- which is exactly what the previous version of this class did
    #: while its name promised bit-identity. Pinning the numbers is the only
    #: form of the claim that can fail.
    PRE_BALLAST_AT_64 = {
        "waterline_mm": 8.555988391987025,
        "mass_g": 20.87892275927881,
        "horizontal_offset_mm": 0.3270881955783202,
        "draft_mm": 22.691077888778644,
        "freeboard_mm": 6.3301987069660335,
        "displacing_mm3": 26075.71343986137,
        "submerged_mm3": 20916.572589940704,
    }

    def test_the_unballasted_path_still_gives_the_recorded_figures(self):
        """Adding the parameter must not move the answer it did not touch."""
        plain = waterline(sponson(), resolution=64, bounds=SPONSON_GRID)
        assert plain.ballast_g == 0.0
        assert plain.ballast_position_mm is None
        for field, expected in self.PRE_BALLAST_AT_64.items():
            assert getattr(plain, field) == expected, field

    def test_two_identical_calls_agree(self):
        """Determinism only, and it says so.

        Kept beside the golden test rather than instead of it: if the golden
        values ever fail, this one separates "the solve moved" from "the solve
        is not reproducible", which are different bugs with different fixes.
        """
        plain = waterline(sponson(), resolution=64)
        again = waterline(sponson(), resolution=64)
        assert plain.waterline_mm == again.waterline_mm
        assert plain.mass_g == again.mass_g
        assert plain.horizontal_offset_mm == again.horizontal_offset_mm

    def test_ballast_adds_mass_but_no_displacement(self):
        """The asymmetry that makes the sink refusal reachable."""
        part = sponson()
        plain = waterline(part, resolution=64)
        loaded = waterline(part, resolution=64, ballast=PointBallast(
            mass_g=1.0, position_mm=plain.centre_of_mass_mm))
        assert loaded.mass_g == pytest.approx(plain.mass_g + 1.0)
        assert loaded.ballast_g == 1.0
        # The whole body displaces exactly what it did: a point pushes no
        # water aside. This is what lets ballast sink a part that floated.
        assert loaded.displacing_mm3 == plain.displacing_mm3
        # More weight, so it sits deeper.
        assert loaded.draft_mm > plain.draft_mm

    def test_ballast_at_the_centre_of_mass_does_not_move_it(self):
        part = sponson()
        plain = waterline(part, resolution=64)
        loaded = waterline(part, resolution=64, ballast=PointBallast(
            mass_g=2.0, position_mm=plain.centre_of_mass_mm))
        assert loaded.centre_of_mass_mm == pytest.approx(
            plain.centre_of_mass_mm, abs=1e-9)

    def test_ballast_moves_the_centre_of_mass_toward_itself(self):
        part = sponson()
        plain = waterline(part, resolution=64)
        where = np.asarray(plain.centre_of_mass_mm) + np.array([20.0, 0.0, 0.0])
        loaded = waterline(part, resolution=64, ballast=PointBallast(
            mass_g=5.0, position_mm=tuple(where)))
        # m*d/(M+m) along x, exactly -- the lever arm this module's closed
        # form inverts.
        expected = plain.centre_of_mass_mm[0] + 5.0 * 20.0 / (plain.mass_g + 5.0)
        assert loaded.centre_of_mass_mm[0] == pytest.approx(expected, rel=1e-9)

    def test_a_negative_ballast_is_refused(self):
        with pytest.raises(ValueError, match="must be positive"):
            waterline(sponson(), resolution=32,
                      ballast=PointBallast(mass_g=-1.0, position_mm=(0, 0, 0)))


class TestTheOffsetDirection:
    """The sign the closed form needs, which the norm alone cannot supply."""

    def test_it_is_a_unit_vector_in_the_horizontal_plane(self):
        fine = waterline(sponson(), resolution=64)
        direction = np.asarray(fine.offset_direction)
        assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-12)
        # `up` is +z by default, so a horizontal direction has no z.
        assert direction[2] == pytest.approx(0.0, abs=1e-12)

    def test_it_points_from_the_centre_of_mass_toward_buoyancy(self):
        """The direction ballast has to go, and getting it backwards is the
        difference between levelling a part and capsizing it."""
        fine = waterline(sponson(), resolution=64)
        separation = (np.asarray(fine.centre_of_buoyancy_mm)
                      - np.asarray(fine.centre_of_mass_mm))
        separation[2] = 0.0
        assert np.dot(separation, np.asarray(fine.offset_direction)) > 0.0

    def test_ballast_along_it_reduces_the_offset(self):
        """The direction's whole justification, measured rather than argued."""
        part = sponson()
        plain = waterline(part, resolution=64)
        toward = np.asarray(plain.centre_of_mass_mm) + 10.0 * np.asarray(
            plain.offset_direction)
        away = np.asarray(plain.centre_of_mass_mm) - 10.0 * np.asarray(
            plain.offset_direction)
        better = waterline(part, resolution=64, ballast=PointBallast(
            mass_g=0.7, position_mm=tuple(toward)))
        worse = waterline(part, resolution=64, ballast=PointBallast(
            mass_g=0.7, position_mm=tuple(away)))
        assert better.horizontal_offset_mm < plain.horizontal_offset_mm
        assert worse.horizontal_offset_mm > plain.horizontal_offset_mm


class TestTheStationLimit:
    """How far the solid reaches the way the ballast has to go."""

    def test_it_is_a_positive_distance_no_larger_than_the_part(self):
        """A bound on the SCALAR, and that is all it ever was.

        This was called `test_it_is_inside_the_part`, which is what a reader
        would have trusted and is not what it checks: `0 < limit < 80` is a
        range check on a number, not a containment check on a point. #275 was
        filed because the position built from this figure was outside the
        solid on every floating part in the repo, and this test passed
        throughout. `TestTheBallastIsInsideTheSolid` below is the real one.
        """
        fine = waterline(sponson(), resolution=64)
        assert 0.0 < fine.station_limit_mm < 80.0

    def test_it_follows_the_offset_direction_rather_than_an_axis(self):
        """A reach along a DIRECTION, so changing the direction changes it.

        The previous version of this test passed `up=(0, 0, 1)` -- the default
        -- called the result `opposite`, and asserted it equalled the first.
        That is one part compared with itself: a tautology that would have held
        if `station_limit_mm` were a bounding-box half-width, or a constant.
        Rule 11 caught it. Tilting `up` to +y genuinely moves the offset
        direction, because what counts as horizontal changes with it, and the
        reach moves with the direction.
        """
        upright = waterline(sponson(), resolution=64)
        tilted = waterline(sponson(), resolution=64, up=(0.0, 1.0, 0.0))
        assert upright.floats and tilted.floats
        # Two different horizontal planes, so two different directions.
        assert upright.offset_direction[2] == pytest.approx(0.0, abs=1e-12)
        assert tilted.offset_direction[1] == pytest.approx(0.0, abs=1e-12)
        assert abs(tilted.offset_direction[2]) > 0.1
        # And two different reaches: 23.705mm against 25.628mm, measured.
        assert upright.station_limit_mm != pytest.approx(
            tilted.station_limit_mm, rel=1e-3)
        assert abs(np.asarray(upright.offset_direction)[0]) > 0.9  # pod is on x


class TestTheBallastIsInsideTheSolid:
    """#275: the property that was claimed, never checked, and false.

    The default placement used to be `com + station * direction`, a point on
    the ray through the centre of mass. `station_limit_mm` is the furthest any
    solid cell PROJECTS onto that direction -- a supporting-plane distance,
    attained at a corner off the ray -- so the ray ran past the solid and out
    the side. Measured before the fix: +0.53mm outside on the sponson at
    resolution 64, +10.90mm on `closing_gripper`.

    THE OLD PLACEMENT WAS NOT ALWAYS OUTSIDE, and saying so is the honest form
    of this. `pneunet_finger`'s ray point lands INSIDE at every resolution
    tried, and the sponson's own does at resolution 96. That is precisely the
    complaint: whether the point was in the part depended on the shape and the
    grid rather than on anything the code guaranteed. The new placement is a
    solid cell, so it is inside by construction.
    """

    @staticmethod
    def _sdf(part, point):
        return float(np.asarray(part(np.array([point], dtype=float)))[0])

    def test_the_default_position_is_inside_the_sponson(self):
        part = sponson()
        trim = level_trim(part, resolution=64)
        assert trim.ballast_position_mm is not None
        assert self._sdf(part, trim.ballast_position_mm) <= 0.0

    def test_the_default_position_is_inside_a_shipped_seed(self):
        """The sponson alone is not enough: it is a fixture written for this
        work, and the defect showed up far worse on a real part."""
        from softcad.api.seeds import SEEDS

        part = SEEDS["closing_gripper"]().compile()
        trim = level_trim(part, resolution=32)
        assert trim.ballast_position_mm is not None
        assert self._sdf(part, trim.ballast_position_mm) <= 0.0

    def test_the_ray_point_it_replaced_is_outside(self):
        """The other half of the claim, and the one that makes this a fix.

        Without this, a placement that happened to be inside would look like a
        pass; this pins that the OLD construction is genuinely outside, so the
        test above is measuring the change rather than a coincidence.

        PINNED AT RESOLUTION 64 ON PURPOSE, and it would FAIL at 96, where the
        same ray point reads -0.43mm and is inside. That is not a weakness in
        the fix -- it is the reason the fix exists. The old construction had no
        containment property at all, so a test of it can only name a case, and
        this is the case the finding was filed on.
        """
        part = sponson()
        drawn = waterline(part, resolution=64)
        on_the_ray = (np.asarray(drawn.centre_of_mass_mm)
                      + drawn.station_limit_mm
                      * np.asarray(drawn.offset_direction))
        assert self._sdf(part, tuple(on_the_ray)) > 0.0

    def test_the_station_point_is_an_occupied_cell_of_the_grid(self):
        """Which is WHY it is inside, and it is worth pinning separately from
        the sdf: the sdf could pass by luck, this cannot."""
        drawn = waterline(sponson(), resolution=64)
        point = np.asarray(drawn.station_point_mm)
        # It attains the reported lever arm, to the bit.
        arm = float((point - np.asarray(drawn.centre_of_mass_mm))
                    @ np.asarray(drawn.offset_direction))
        assert arm == pytest.approx(drawn.station_limit_mm, rel=1e-12)


class TestThePlacementIsChosenNotRuled:
    """#279. Two placements shipped before this, each picked by ONE RULE.

    The first took the point at `station_limit_mm` along the ray from the
    centre of mass. That has no containment property: outside the solid on two
    shipped seeds, inside on a third, depending on shape and grid.

    The second (#275) took the solid cell attaining the maximum projection.
    Inside by construction -- but the residual is IDENTICALLY that cell's
    transverse-to-along ratio, and a maximum projection bounds nothing about
    the transverse arm. On `pneunet_finger` it tripled the offset.

    This one optimises instead: every solid cell ranked by the offset its
    ballast is predicted to leave. The tests below pin the three properties
    that were each false at some point in that history.
    """

    def test_pneunet_finger_is_improved_rather_than_tripled(self):
        """THE REGRESSION #279 WAS FILED FOR, at the grid pair the wire tests
        drive. Before this it read 316.8% with improved=False."""
        from softcad.api.seeds import SEEDS

        part = SEEDS["pneunet_finger"]().compile()
        for resolution in (24, 32):
            trim = level_trim(part, resolution=resolution)
            assert trim.improved, f"res {resolution} made the trim worse"
            assert trim.residual_fraction < 0.5, (
                f"res {resolution} left {100 * trim.residual_fraction:.1f}% of "
                f"the offset; the placement is not levelling the part")

    def test_the_sponson_still_floats_under_the_chosen_ballast(self):
        """THE SINK THE RESERVE BOUND EXISTS TO PREVENT, and the test that
        catches the units slip.

        The predicted residual is SCALE-FREE in the lever arm, so unbounded
        the search prefers a short well-aligned arm and demands a huge mass --
        7.58g at resolution 24 against 5.00g of reserve buoyancy, which sinks
        a part that floated. The bound is `displacing * rho * 1e-6 - mass_g`,
        in GRAMS. Written without the `1e-6` it is a million times too large,
        never binds, and silently restores this sink: that is what this test
        is really defending, because the wrong form looks entirely plausible.
        """
        trim = level_trim(sponson(), resolution=24)
        assert not trim.sank
        assert trim.ballasted is not None and trim.ballasted.floats
        reserve = (trim.drawn.displacing_mm3 * trim.drawn.water_density_kg_m3
                   * 1.0e-6 - trim.drawn.mass_g)
        assert trim.ballast_g < reserve, (
            f"{trim.ballast_g:.4g}g against {reserve:.4g}g of reserve buoyancy")

    def test_the_chosen_cell_is_a_solid_cell_of_the_grid(self):
        """The containment property #275 bought must not be given back.

        Asserted against the SHIPPED mask rather than by evaluating the field,
        which is the point of carrying `occupied` on `CoarseGrid`: the test
        checks the same notion of 'inside' the selection used, instead of a
        second one that could agree by luck.
        """
        for resolution in (24, 64):
            trim = level_trim(sponson(), resolution=resolution)
            grid = trim.drawn.grid
            assert grid.occupied is not None
            solid = grid.centres[grid.occupied]
            chosen = np.asarray(trim.ballast_position_mm)
            assert (solid == chosen).all(axis=1).any(), (
                "the ballast is not at any solid cell of the grid it was "
                "chosen from")

    def test_the_mass_is_not_the_station_closed_form(self):
        """The default path stopped using `m = M*offset/(station-offset)`.

        The two differ by a factor cos^2(theta) between the lever arm and the
        offset direction, which is an order of magnitude on a real part. This
        pins that the route is genuinely optimising rather than dressing the
        old formula in new prose -- and it is why the `levelling ballast`
        basis had to become path-dependent.
        """
        trim = level_trim(sponson(), resolution=32)
        station_form = (trim.drawn.mass_g * trim.offset_before_mm
                        / (trim.station_mm - trim.offset_before_mm))
        assert trim.ballast_g != pytest.approx(station_form, rel=0.05)

    def test_the_prediction_can_understate_the_residual_by_orders(self):
        """WHY THE RE-SOLVE IS KEPT, measured rather than argued.

        `transverse/along` is the first-order prediction of what the ballast
        leaves, and it holds the centre of buoyancy STILL. Where that is a
        good assumption the prediction is excellent -- 1.0x at every
        `pneunet_finger` resolution. Where it is not, it fails badly: the
        sponson reads 0.61% against a measured 18.6% at resolution 24, and
        0.09% against 12.3% at 64 -- 30x and 133x understated.

        IT IS NOT A PROPERTY OF THE PART. An earlier version of this docstring
        said the prediction lands within 1.0-1.5x on the fingers, and rule 11
        measured that false: `closing_gripper` reads 1.0x at resolution 24,
        5.1x at 32 and 290.8x at 96 -- worse than any sponson reading. What
        governs it is whether the ballast moves the centre of buoyancy, which
        varies with part, resolution, and the mass the chosen cell needs.

        SO THE PREDICTION IS A RANKING AND NEVER AN ESTIMATE. It is good
        enough to choose between cells, which is all the selection asks of it,
        and it must never be shown to a user as the answer. This test exists
        to make that concrete: an earlier draft asserted the two agree in
        order of magnitude, and the sponson falsified it immediately.
        """
        trim = level_trim(sponson(), resolution=64)
        predicted = trim.transverse_mm / trim.along_mm
        assert predicted > 0.0
        assert trim.residual_fraction > 0.0
        # The gap is real and large, and pinning it stops anyone quietly
        # substituting the cheap figure for the measured one.
        assert trim.residual_fraction > 10.0 * predicted, (
            "the first-order prediction no longer understates on the sponson; "
            "if that is a real improvement, the module docstring's account of "
            "why the re-solve is kept needs rewriting with it")

    def test_the_prediction_is_not_reliable_on_any_one_part(self):
        """The generalisation rule 11 caught, pinned so it cannot come back.

        "Good on the fingers, bad on the hull" is the tempting summary and it
        is wrong: one seed spans 1.0x to 290.8x across resolutions. Written as
        a test rather than a comment because a comment would not have stopped
        the summary being written twice, which is what happened.
        """
        from softcad.api.seeds import SEEDS

        part = SEEDS["closing_gripper"]().compile()
        ratios = []
        for resolution in (24, 96):
            trim = level_trim(part, resolution=resolution, bounds=GRIPPER_GRID)
            predicted = trim.transverse_mm / trim.along_mm
            ratios.append(trim.residual_fraction / predicted)
        close, far = ratios
        assert close < 2.0, "resolution 24 used to predict well on this seed"
        assert far > 50.0, (
            "resolution 96 used to understate by two orders of magnitude on "
            "this seed; if that has changed, the module's account of when the "
            "prediction can be trusted needs re-measuring")

    def test_a_supplied_station_keeps_the_closed_form(self):
        """The caller-supplied path is UNCHANGED, and that is deliberate.

        A caller naming a distance along the direction gets exactly that, with
        the station closed form and a zero transverse arm by construction.
        """
        trim = level_trim(sponson(), resolution=32, station_mm=12.0)
        expected = (trim.drawn.mass_g * trim.offset_before_mm
                    / (12.0 - trim.offset_before_mm))
        assert trim.ballast_g == pytest.approx(expected, rel=1e-12)
        assert trim.transverse_mm == 0.0
        assert trim.along_mm == pytest.approx(12.0)


class TestTheTieBreak:
    """The projection ignores height, so a whole column ties exactly."""

    def test_the_tie_is_structural_not_incidental(self):
        """`offset_direction` is horizontal, so with an axis-aligned `up` its
        vertical component is BITWISE zero and the projection cannot depend on
        height. That is why `np.argmax` alone would pick by array order."""
        drawn = waterline(sponson(), resolution=64)
        assert drawn.offset_direction[2] == 0.0  # exact, not approx

    def test_the_chosen_cell_is_the_tied_one_nearest_the_centre_of_mass(self):
        """Written against the TIE SET rather than a coordinate.

        Asserting a z value would pass under plain `argmax` on any grid where
        array order happens to agree, which is the bug this defends against
        wearing a disguise.
        """
        part = sponson()
        drawn = waterline(part, resolution=64)
        # Rebuild the tie set from the shipped answer: every occupied cell
        # whose projection equals the reported limit.
        com = np.asarray(drawn.centre_of_mass_mm)
        direction = np.asarray(drawn.offset_direction)
        centres = drawn.grid.centres
        projection = (centres - com) @ direction
        tied = centres[projection == drawn.station_limit_mm]
        assert len(tied) > 1, "no tie to break — the fixture has stopped exercising this"
        chosen = np.asarray(drawn.station_point_mm)
        heights = np.abs(tied[:, 2] - com[2])
        assert abs(chosen[2] - com[2]) == pytest.approx(heights.min(), abs=1e-12)
        # And the tie really did span a range worth breaking.
        assert tied[:, 2].max() - tied[:, 2].min() > 20.0


class TestLevelTrim:
    """The route's answer: a mass, a place, and the residual it leaves."""

    def test_it_reduces_the_offset_and_says_by_how_much(self):
        trim = level_trim(sponson(), resolution=96, station_mm=10.0, bounds=SPONSON_GRID)
        assert trim.feasible and not trim.sank and trim.improved
        assert trim.ballast_g == pytest.approx(0.7137, abs=5e-4)
        assert trim.offset_after_mm < trim.offset_before_mm
        # THE RESIDUAL IS REAL AND IS NOT ROUNDING. Pinned as a band rather
        # than a point so a grid change does not fail it spuriously, but the
        # band excludes zero, which is the claim that matters.
        assert 0.2 < trim.residual_fraction < 0.4

    def test_the_closed_form_is_the_lever_arm_it_claims_to_be(self):
        """`m = M * offset / (station - offset)`, against the shipped mass."""
        part = sponson()
        drawn = waterline(part, resolution=64)
        trim = level_trim(part, resolution=64, station_mm=10.0)
        expected = drawn.mass_g * drawn.horizontal_offset_mm / (
            10.0 - drawn.horizontal_offset_mm)
        assert trim.ballast_g == pytest.approx(expected, rel=1e-12)

    def test_the_default_station_is_the_reach_limit(self):
        part = sponson()
        drawn = waterline(part, resolution=64)
        trim = level_trim(part, resolution=64)
        assert trim.station_mm == pytest.approx(drawn.station_limit_mm)

    def test_the_furthest_station_needs_the_least_ballast(self):
        """Why the default is the limit, measured rather than asserted."""
        near = level_trim(sponson(), resolution=64, station_mm=5.0)
        far = level_trim(sponson(), resolution=64, station_mm=20.0)
        assert far.ballast_g < near.ballast_g
        # And it is also the more accurate answer, because it perturbs less.
        assert far.residual_fraction < near.residual_fraction

    def test_a_close_station_overshoots_and_is_reported_as_worse(self):
        """The failure the `improved` field exists for.

        The closed form holds the centre of buoyancy still. At a close station
        the ballast needed is large, the draft change is large, B moves, and
        the answer lands FURTHER from level than it started. A route that
        reported the mass and stopped would hand this over as a fix.
        """
        trim = level_trim(sponson(), resolution=96, station_mm=2.0)
        assert trim.feasible and not trim.sank
        assert not trim.improved
        assert trim.residual_fraction > 1.0
        assert trim.offset_after_mm > trim.offset_before_mm

    def test_ballast_can_sink_the_part(self):
        """Reachable precisely because a point ballast displaces nothing."""
        # Choose a lever arm close enough to the offset to demand ten body
        # masses, irrespective of which grid estimated the original offset.
        part = sponson()
        drawn = waterline(part, resolution=96)
        trim = level_trim(part, resolution=96, station_mm=1.1 * drawn.horizontal_offset_mm)
        assert trim.feasible and trim.sank
        assert trim.ballasted is not None and not trim.ballasted.floats
        assert not np.isfinite(trim.offset_after_mm)
        assert not np.isfinite(trim.residual_fraction)
        assert not trim.improved

    def test_a_station_inside_the_offset_is_infeasible(self):
        """`station <= offset` is where the closed form diverges and then
        changes sign, so it is refused rather than returned as a small mass."""
        drawn = waterline(sponson(), resolution=64)
        trim = level_trim(sponson(), resolution=64,
                          station_mm=drawn.horizontal_offset_mm * 0.5)
        assert not trim.feasible
        assert trim.ballast_g is None
        assert trim.ballasted is None

    def test_an_offset_inside_the_floor_is_left_alone(self):
        """A ballast computed from noise is noise with a unit on it."""
        trim = level_trim(sponson(), resolution=64, offset_floor_mm=10.0)
        assert trim.already_level
        assert trim.ballast_g is None
        assert trim.ballasted is None
        assert not np.isfinite(trim.residual_fraction)

    def test_a_sinking_part_has_no_attitude_to_level(self):
        solid = sc.box((40.0, 20.0, 30.0)).with_material(mfield.uniform(SILICONE))
        trim = level_trim(solid, resolution=48)
        assert not trim.drawn.floats
        assert not trim.feasible and not trim.already_level
        assert trim.ballast_g is None

    def test_the_ballast_sits_where_the_answer_says_it_does(self):
        """The reported position must be the one the re-solve actually used,
        or the panel is describing a different part from the one it measured.

        A SUPPLIED STATION KEEPS THE ON-RAY PLACEMENT, AND THAT POINT IS
        OUTSIDE THE SOLID HERE. Deliberate, and not the #275 defect: the ray
        does not enter the sponson until 18.17mm, so this test's 12mm station
        -- like the 10mm, 2mm and 1.5mm stations elsewhere in this file -- puts
        the ballast in the sealed cavity. A caller who names a distance along
        the direction gets exactly that, because they may be asking what an
        external weight would do; the route reports containment rather than
        refusing. Only the DEFAULT placement is guaranteed inside, and
        `TestTheBallastIsInsideTheSolid` is where that is pinned.
        """
        trim = level_trim(sponson(), resolution=64, station_mm=12.0)
        assert trim.ballasted is not None
        assert trim.ballasted.ballast_position_mm == trim.ballast_position_mm
        assert trim.ballasted.ballast_g == pytest.approx(trim.ballast_g)
        drawn = trim.drawn
        offset_vector = (np.asarray(trim.ballast_position_mm)
                         - np.asarray(drawn.centre_of_mass_mm))
        assert np.linalg.norm(offset_vector) == pytest.approx(12.0, rel=1e-9)
        # Horizontal, so it changes KG by nothing.
        assert offset_vector[2] == pytest.approx(0.0, abs=1e-9)
