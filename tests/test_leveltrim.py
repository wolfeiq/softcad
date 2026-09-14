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
centres. Measured at the production 64/96 pair: 0.327088mm and 0.330886mm, a
grid-to-grid gap of 0.003798mm, so `offset_resolved`'s comparison passes by 87x.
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
        plain = waterline(sponson(), resolution=64)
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

    def test_it_is_inside_the_part(self):
        fine = waterline(sponson(), resolution=64)
        # The hull runs to x=+35 with the pod, and the limit is measured from
        # the centre of mass, so it cannot exceed the part's own extent.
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


class TestLevelTrim:
    """The route's answer: a mass, a place, and the residual it leaves."""

    def test_it_reduces_the_offset_and_says_by_how_much(self):
        trim = level_trim(sponson(), resolution=96, station_mm=10.0)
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
        trim = level_trim(sponson(), resolution=96, station_mm=1.5)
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
        or the panel is describing a different part from the one it measured."""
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
