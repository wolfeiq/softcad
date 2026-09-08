"""The sweep measured the spread in its inputs and not in its answer.

`SweepResult.noise_floor` is the largest relative disagreement between the two
mesh resolutions' **responses**, and `trustworthy` asks whether the trend
beats it. Neither touches the **slope**, which is the number a sweep exists to
report. Two meshes can agree closely on every response and still fit
noticeably different lines through them.

Measured on a 60 x 10 x t cantilever, sweeping t over 6, 8, 10, 12:

    resolution 20   max cell elongation 2.01   exponent -2.848
    resolution 12   max cell elongation 3.35   exponent -2.629
    resolution  5   max cell elongation 8.03   exponent -1.941

The first two are both *inside* the characterised cell-elongation range, and
their exponents differ by 8.3%. That refutes the assumption behind the sweep
note added in session 156 — staying inside the range bounds the deflection
ratio and does not bound the exponent.

So the sweep now fits the slope at both resolutions it already solved, and
reports the disagreement as the uncertainty on its own answer.
"""

import numpy as np
import pytest

from softcad.report import EXPONENT_RESOLVED_SHIFT as REPORT_SHIFT
from softcad.report import sweep_quantities
from softcad.sim.sweep import EXPONENT_RESOLVED_SHIFT, SweepResult

VALUES = np.array([6.0, 8.0, 10.0, 12.0])

#: `(resolution, max cell elongation, fitted exponent)` — sessions 156-157.
MEASURED = (
    (20, 2.01, -2.848),
    (12, 3.35, -2.629),
    (5, 8.03, -1.941),
)

#: The composite bending+shear expectation this project already verified.
EXPECTED_EXPONENT = -2.9


#: Where the two curves are pinned to the same value.
#:
#: Two mesh resolutions of one part do not differ by a constant factor of
#: three — they land near each other and fit different *slopes* through
#: nearly the same points. Building the synthetic pair with a shared scale
#: instead makes the responses disagree so wildly that the span test fails,
#: and the test would then be measuring the fixture. Anchoring both at the
#: sweep's midpoint reproduces what a real alternate resolution looks like.
ANCHOR = float(np.exp(np.mean(np.log(VALUES))))


def _power_law(exponent, at_anchor=1.0):
    return at_anchor * (VALUES / ANCHOR) ** exponent


def _result(primary, alternate=None):
    return SweepResult("t", VALUES, _power_law(primary),
                       alternate=None if alternate is None else _power_law(alternate))


class TestTheExponentMovesInsideTheCharacterisedRange:
    """The measurement that made this fire necessary."""

    def test_the_two_in_range_exponents_differ_materially(self):
        in_range = [(e, x) for _, e, x in MEASURED if e <= 4.0]
        assert len(in_range) == 2, in_range
        (_, coarse), (_, fine) = sorted(in_range, key=lambda p: -p[0])
        shift = abs(fine - coarse) / abs(coarse)
        assert shift > 0.05, (
            f"the in-range exponents agree to {shift:.1%}; if that is now true "
            "the elongation-range guard alone would be sufficient and this "
            "whole measurement is unnecessary")

    def test_finer_cells_move_toward_the_closed_form(self):
        """Not merely different — converging. A shift that wandered would be
        noise rather than under-resolution."""
        errors = [(elongation, abs(x - EXPECTED_EXPONENT) / abs(EXPECTED_EXPONENT))
                  for _, elongation, x in MEASURED]
        errors.sort()                      # by elongation, least stretched first
        assert errors == sorted(errors, key=lambda p: p[1]), (
            f"error does not fall as cells become cubic: {errors}")
        assert errors[0][1] < 0.03, "the finest mesh should be near theory"

    def test_the_range_guard_alone_would_have_passed_this(self):
        """Why the note added in 156 was not enough: both these sweeps sit
        inside the characterised range and disagree by 8.3%."""
        from softcad.report import sweep_elongation_note

        for _, elongation, _ in MEASURED[:2]:
            assert sweep_elongation_note([elongation]) is None


class TestExponentShift:
    def test_it_measures_the_disagreement_in_the_slope(self):
        result = _result(-2.629, -2.848)
        assert result.exponent == pytest.approx(-2.629, abs=1e-6)
        assert result.exponent_alternate == pytest.approx(-2.848, abs=1e-6)
        assert result.exponent_shift == pytest.approx(0.0833, abs=0.002)

    def test_it_is_relative_to_the_number_being_reported(self):
        """An absolute shift means nothing without the exponent beside it: 0.2
        is small on -3 and enormous on -0.3."""
        small = _result(-0.3, -0.5)
        large = _result(-3.0, -3.2)
        assert small.exponent_shift > large.exponent_shift

    def test_without_a_second_resolution_it_is_not_a_number(self):
        result = _result(-2.629)
        assert not np.isfinite(result.exponent_shift)
        assert result.exponent_resolved is False, (
            "an unmeasured spread must not read as a small one")

    def test_it_appears_in_the_string_form(self):
        text = str(_result(-2.629, -2.848))
        assert "exponent_alt" in text and "resolved" in text


class TestTheQuantityCarriesIt:
    def test_a_disagreeing_slope_is_not_trustworthy(self):
        """Even when the span test passes — they check different things."""
        result = _result(-2.629, -1.941)          # the out-of-range pair
        assert result.trustworthy, "the span test should still pass here"
        assert not result.exponent_resolved
        assert sweep_quantities(result)[0].trustworthy is False

    def test_an_agreeing_slope_is(self):
        result = _result(-2.629, -2.66)
        assert sweep_quantities(result)[0].trustworthy is True

    def test_the_basis_quotes_both_fits_and_the_shift(self):
        quantity = sweep_quantities(_result(-2.629, -2.848))[0]
        assert "-2.848" in quantity.basis
        assert "8.3%" in quantity.basis

    def test_the_basis_says_so_when_there_is_no_second_resolution(self):
        quantity = sweep_quantities(_result(-2.629))[0]
        assert "unmeasured" in quantity.basis
        assert quantity.trustworthy is False

    def test_both_conditions_are_required(self):
        """A sweep that fails the span test is untrustworthy however well the
        two meshes agree on the slope."""
        flat = SweepResult("t", VALUES, np.full(4, 1.0),
                           alternate=np.full(4, 1.0001))
        assert not flat.trustworthy
        assert sweep_quantities(flat)[0].trustworthy is False


class TestTheThresholdsAgree:
    def test_report_mirrors_sim(self):
        assert EXPONENT_RESOLVED_SHIFT == REPORT_SHIFT

    def test_the_bar_admits_the_in_range_pair_and_rejects_the_out_of_range_one(self):
        """The calibration, pinned. resolution 20 sits 1.8% from theory,
        resolution 12 sits 9.3%, resolution 5 sits 33%."""
        in_range = abs(-2.848 - -2.629) / 2.629
        out_of_range = abs(-1.941 - -2.629) / 2.629
        assert in_range <= EXPONENT_RESOLVED_SHIFT < out_of_range


class TestTheShiftUnderReportsTheError:
    """The correction that matters most here, and it is against my own bar.

    A between-resolution shift is a *lower bound* on the exponent's error, not
    an estimate of it: two coarse meshes can agree with each other and both be
    wrong. Measured against the composite bending+shear expectation of -2.9:

        meshes         exponent   shift    distance from -2.9
        res 12 vs 20    -2.629    8.33%     9.3%
        res  8 vs 10    -2.347    7.14%    19.0%

    The second row is the application's own default configuration.
    """

    #: `(label, exponent, shift, distance from theory)`.
    PAIRS = (
        ("res 12 vs 20", -2.629, 0.0833, 0.093),
        ("res 8 vs 10", -2.347, 0.0714, 0.190),
    )

    def test_a_smaller_shift_accompanies_a_larger_error(self):
        """The whole point. If shift tracked error, it could be read as an
        error bar; it does not, so it cannot."""
        (_, _, shift_a, error_a), (_, _, shift_b, error_b) = self.PAIRS
        assert shift_b < shift_a and error_b > error_a, self.PAIRS

    def test_the_recorded_distances_follow_from_the_exponents(self):
        """Arithmetic, pinned, so the table cannot drift from its own claim."""
        for label, exponent, _shift, distance in self.PAIRS:
            computed = abs(exponent - EXPECTED_EXPONENT) / abs(EXPECTED_EXPONENT)
            assert computed == pytest.approx(distance, abs=0.005), label

    def test_the_default_configuration_passes_both_tests_while_being_19_percent_off(self):
        """Recorded rather than fixed. The bar rejects obvious
        non-convergence and does not certify accuracy, and the application's
        defaults sit inside it at 19% from theory."""
        _, exponent, shift, distance = self.PAIRS[1]
        assert shift < EXPONENT_RESOLVED_SHIFT
        assert distance > 0.15
        result = _result(exponent, exponent * (1 + shift))
        assert result.exponent_resolved is True
        assert sweep_quantities(result)[0].trustworthy is True

    def test_the_basis_warns_that_agreement_is_not_accuracy(self):
        basis = sweep_quantities(_result(-2.629, -2.848))[0].basis
        assert "lower bound" in basis
        assert "both be wrong" in basis
        assert "19%" in basis
