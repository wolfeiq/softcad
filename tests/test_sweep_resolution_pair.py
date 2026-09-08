"""Why the sweep's second mesh is 20 and not 10.

`SweepResult.exponent_shift` — the disagreement between the two meshes' fitted
slopes — is the only thing standing between a reported exponent and an
unexamined one. Session 157 found it under-reports: two resolutions close
together agree with each other while both are wrong.

Measured on a 60 x 10 x t cantilever, t = 6..12, against the composite
bending+shear expectation of about -2.9. The exponent at resolution 8 is
-2.347, which is 19.1% from it:

    pair      shift   bounds the 19.1% error?   sweep cost
    8 / 10     7.2%   no                          688 s  (1.00x)
    8 / 12    12.0%   no                          814 s  (1.18x)
    8 / 16    17.2%   no                          964 s  (1.40x)
    8 / 20    21.3%   yes                         979 s  (1.42x)

Only the widest pair produces a shift that brackets the error it exists to
detect, and it costs 1.42x — the primary solves are unchanged, and resolution
20 turned out barely slower than 16 (161.7s against 158.1s for 25% more
elements).
"""

import numpy as np
import pytest

from softcad.sim.harness import ALTERNATE_RESOLUTION, DEFAULT_RESOLUTION
from softcad.sim.sweep import EXPONENT_RESOLVED_SHIFT

#: `resolution -> fitted exponent`, sessions 156-157, one beam and one load.
EXPONENTS = {5: -1.941, 8: -2.347, 10: -2.515, 12: -2.629, 20: -2.848}

#: Composite bending+shear expectation for this sweep.
THEORY = -2.9

#: `resolution -> measured solve seconds`, session 158, same machine and part.
SOLVE_SECONDS = {8: 82.91, 10: 89.00, 12: 120.70, 16: 158.14, 20: 161.7}


def _shift(primary, alternate):
    return abs(EXPONENTS[alternate] - EXPONENTS[primary]) / abs(EXPONENTS[primary])


def _error(resolution):
    return abs(EXPONENTS[resolution] - THEORY) / abs(THEORY)


def _sweep_cost(primary, alternate, values=4):
    return values * (SOLVE_SECONDS[primary] + SOLVE_SECONDS[alternate])


class TestTheNarrowPairUnderReported:
    def test_the_old_default_did_not_bound_its_own_error(self):
        """The finding that forced this change."""
        assert _shift(8, 10) < _error(8)
        assert _shift(8, 10) == pytest.approx(0.072, abs=0.005)
        assert _error(8) == pytest.approx(0.191, abs=0.005)

    def test_widening_the_gap_tightens_the_bound(self):
        """Monotone: the further apart the meshes, the more of the error the
        diagnostic can see."""
        shifts = [_shift(8, a) for a in (10, 12, 20)]
        assert shifts == sorted(shifts), shifts

    def test_only_the_chosen_pair_brackets_the_error(self):
        assert _shift(8, ALTERNATE_RESOLUTION) >= _error(8)
        for alternate in (10, 12):
            assert _shift(8, alternate) < _error(8), alternate


class TestTheChosenPair:
    def test_the_default_is_the_measured_one(self):
        assert DEFAULT_RESOLUTION == 8
        assert ALTERNATE_RESOLUTION == 20

    def test_the_pair_is_distinct(self):
        """`_require_distinct_resolutions` exists because an alternate equal
        to the primary measures nothing while looking like it measures
        something."""
        from softcad.sim.harness import _require_distinct_resolutions

        _require_distinct_resolutions(DEFAULT_RESOLUTION, ALTERNATE_RESOLUTION)
        with pytest.raises(ValueError):
            _require_distinct_resolutions(8, 8)

    def test_the_cost_is_what_was_recorded(self):
        ratio = _sweep_cost(8, 20) / _sweep_cost(8, 10)
        assert ratio == pytest.approx(1.42, abs=0.03)

    def test_it_is_cheaper_than_raising_the_primary(self):
        """Raising `DEFAULT_RESOLUTION` to 12 would improve the answer and
        leave the diagnostic still under-reporting, at more cost."""
        assert _sweep_cost(8, 20) < _sweep_cost(12, 20)
        assert _shift(12, 20) < _error(12), (
            "12/20 now bounds its error, which would make raising the primary "
            "the better trade and this comment wrong")


class TestWhatItChangesForTheApplication:
    def test_the_default_sweep_now_reads_unresolved(self):
        """The behaviour change, stated rather than discovered later. The
        exponent *is* 19% from closed form; marking it unverified is the
        correct outcome, not a regression."""
        assert _shift(8, ALTERNATE_RESOLUTION) > EXPONENT_RESOLVED_SHIFT

    def test_it_would_have_read_resolved_before(self):
        assert _shift(8, 10) < EXPONENT_RESOLVED_SHIFT

    def test_the_strain_margin_got_its_own_constant(self):
        """This fire left the strain margin at 10 as unmeasured; 2.57 measured
        it and chose **16**, not the 20 used here.

        Kept as a test rather than deleted, because the two constants
        disagreeing is the point: peak strain does not converge, so its
        sequence turns around at 16 and resolution 20 reports *less* spread
        while being no closer to the answer. Wider is better only for a
        quantity that converges, and one shared constant would have hidden
        that.
        """
        from softcad.api.ws import STRAIN_ALTERNATE_RESOLUTION

        assert STRAIN_ALTERNATE_RESOLUTION == 16
        assert ALTERNATE_RESOLUTION == 20
        assert STRAIN_ALTERNATE_RESOLUTION != ALTERNATE_RESOLUTION


class TestTheRecordedNumbersAreSelfConsistent:
    """The tables above are evidence only while their arithmetic holds."""

    def test_the_exponents_converge_toward_theory(self):
        by_resolution = sorted(EXPONENTS)
        errors = [_error(r) for r in by_resolution]
        assert errors == sorted(errors, reverse=True), (
            f"error does not fall with resolution: {list(zip(by_resolution, errors))}")

    def test_solve_cost_rises_with_resolution(self):
        costs = [SOLVE_SECONDS[r] for r in sorted(SOLVE_SECONDS)]
        assert costs == sorted(costs), costs

    def test_resolution_20_is_barely_dearer_than_16(self):
        """The reason the widest pair was affordable — recorded because it is
        surprising and a later machine may not reproduce it."""
        assert SOLVE_SECONDS[20] / SOLVE_SECONDS[16] < 1.1
