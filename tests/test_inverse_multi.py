"""Several parameters against several targets.

`solve_for_target` brackets and bisects, which is robust and does not
generalise past one dimension. This is the gradient version, and it brings
two failure modes bisection never had: a problem can be *under-determined*,
and the parameters can trade off so that only a combination of them is
pinned while two confident numbers come back.
"""

import numpy as np
import pytest

from softcad.sim.inverse import (
    MAX_JACOBIAN_CONDITION,
    MAX_RELATIVE_UNCERTAINTY,
    solve_for_target,
    solve_for_targets,
)


def test_recovers_a_known_two_parameter_solution():
    """`f = [a*b, a/b]` at `[6, 1.5]` has the exact solution `a=3, b=2`, and
    the two responses separate the parameters well."""
    result = solve_for_targets(lambda p: [p[0] * p[1], p[0] / p[1]],
                               targets=[6.0, 1.5], guess=[1.0, 1.0],
                               parameters=("a", "b"), response_noise=0.001)

    assert result.values == pytest.approx([3.0, 2.0], abs=1e-9)
    assert result.achieved == pytest.approx([6.0, 1.5], rel=1e-9)
    assert result.condition < MAX_JACOBIAN_CONDITION
    assert result.trustworthy


def test_it_agrees_with_bisection_where_both_apply():
    """The check the roadmap held this feature back for: bisection came
    first so a gradient result would have something trustworthy to be
    measured against. On a one-dimensional problem the two must land in the
    same place, and the difference must sit inside bisection's own band.
    """
    response = lambda t: 5.0 / t ** 3          # noqa: E731
    target = 5.0 / 4.0 ** 3

    bisected = solve_for_target(response, target, (1.7, 11.3),
                                response_noise=0.002, tolerance=0.002)
    # Bounded away from zero: the response is 5/t**3 and an unbounded
    # optimiser probes t=0 on its way. Worth the bound even though it costs
    # a little accuracy -- passing bounds switches scipy from
    # Levenberg-Marquardt to trust-region-reflective, which lands on
    # 3.9999979 rather than 4.0000000 -- because a real `solve_at` called at
    # a nonsense parameter is a crash, not a warning.
    gradient = solve_for_targets(lambda p: [response(p[0])], targets=[target],
                                 guess=[8.0], response_noise=0.002,
                                 bounds=([0.1], [np.inf]))

    assert gradient.values[0] == pytest.approx(4.0, abs=1e-5)
    assert abs(gradient.values[0] - bisected.value) < bisected.uncertainty


def test_fewer_targets_than_parameters_is_refused():
    """The failure bisection could not have: with a family of solutions the
    optimiser returns one, hits every target exactly, and nothing about it
    looks wrong. There is no honest number to give, so this raises rather
    than reporting."""
    with pytest.raises(ValueError, match="under-determined"):
        solve_for_targets(lambda p: [p[0] + p[1]], targets=[5.0],
                          guess=[1.0, 1.0])

    message = ""
    try:
        solve_for_targets(lambda p: [p[0] + p[1]], targets=[5.0], guess=[1.0, 1.0])
    except ValueError as error:
        message = str(error)
    assert "family of solutions" in message
    assert "Add targets" in message          # says what to do about it


def test_more_targets_than_parameters_is_allowed():
    """Over-determined is fine — it is least squares, and the residual
    stops being zero, which is informative rather than wrong."""
    result = solve_for_targets(lambda p: [p[0], 2 * p[0], 3 * p[0]],
                               targets=[2.0, 4.0, 6.0], guess=[1.0],
                               response_noise=0.001)
    assert result.values[0] == pytest.approx(2.0, abs=1e-9)


def test_trading_parameters_are_caught_by_the_conditioning():
    """The multi-dimensional flat response.

    `[a+b, a+1.0001b]` pins `a+b` sharply and their difference barely at
    all. The solve still returns two numbers; the Jacobian's condition
    number (4e+04) is what says only a combination of them is determined.
    """
    result = solve_for_targets(lambda p: [p[0] + p[1], p[0] + 1.0001 * p[1]],
                               targets=[5.0, 5.0001], guess=[1.0, 1.0],
                               parameters=("a", "b"), response_noise=0.001)

    assert result.condition > MAX_JACOBIAN_CONDITION
    assert not result.trustworthy


def test_uncertainty_tracks_conditioning_rather_than_contradicting_it():
    """A self-consistency check that caught a real bug while writing this.

    The first version solved `J du = dr` for one chosen noise vector, and on
    the ill-conditioned problem it reported a relative uncertainty of 0.001
    beside a condition number of 4e+04 — because the vector picked happened
    to lie along the well-conditioned direction. Noise is a ball, not a
    direction, so the tolerance is the worst case over it.

    Same noise, two problems: the ill-conditioned one must report a large
    uncertainty and the well-conditioned one a small one.
    """
    ill = solve_for_targets(lambda p: [p[0] + p[1], p[0] + 1.0001 * p[1]],
                            targets=[5.0, 5.0001], guess=[1.0, 1.0],
                            response_noise=0.001)
    well = solve_for_targets(lambda p: [p[0] * p[1], p[0] / p[1]],
                             targets=[6.0, 1.5], guess=[1.0, 1.0],
                             response_noise=0.001)

    assert np.max(ill.relative_uncertainty) > 1.0        # 100%+ and worse
    assert np.max(well.relative_uncertainty) < 0.01
    # the ratio of uncertainties should be of the order of the ratio of
    # condition numbers, not unrelated to it
    assert np.max(ill.relative_uncertainty) / np.max(well.relative_uncertainty) > 100


def test_without_a_noise_floor_nothing_is_trustworthy():
    """Same discipline as everywhere else here: unmeasured is not small."""
    result = solve_for_targets(lambda p: [p[0] * p[1], p[0] / p[1]],
                               targets=[6.0, 1.5], guess=[1.0, 1.0])
    assert not np.isfinite(result.uncertainty).any()
    assert not result.trustworthy
    assert result.values == pytest.approx([3.0, 2.0], abs=1e-9)   # still solved


def test_achieved_is_measured_at_the_returned_values():
    """`values` is inferred; `achieved` is what the responses actually were
    there, so a caller can see the residual rather than trust it."""
    seen = []

    def response(p):
        seen.append(tuple(p))
        return [p[0] * p[1], p[0] / p[1]]

    result = solve_for_targets(response, targets=[6.0, 1.5], guess=[1.0, 1.0],
                               response_noise=0.001)
    assert tuple(result.values) == seen[-1]


def test_parameter_names_must_match_the_guess():
    with pytest.raises(ValueError, match="parameter names"):
        solve_for_targets(lambda p: [p[0], p[1]], targets=[1.0, 2.0],
                          guess=[1.0, 1.0], parameters=("only_one",))


def test_the_thresholds_are_where_they_are_documented():
    assert MAX_JACOBIAN_CONDITION == 100.0
    assert MAX_RELATIVE_UNCERTAINTY == 0.10
