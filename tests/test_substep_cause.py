"""Which convergence causes XPBD's substep dependence.

The fixed point is derived and confirmed elsewhere (see
`xpbd.SUBSTEP_SENSITIVITY`): `sub_dt` cancels exactly at a converged fixed
point, so the measured dependence has to be a convergence deficit. These
pin *which* one, and the answer changes how substeps and iterations should
be chosen together.
"""

import numpy as np
import pytest

from softcad.sim.xpbd import SUBSTEP_SENSITIVITY

# Measured with rest REQUIRED on every arm (max_steps=500, all reached it).
# 80mm cantilever, nu=0.45, resolution 6, 576 tets.
#   iterations : (sub=4 deflection, steps to rest, sub=16 deflection, steps)
SWEEP = {
    50: (4.8013, 105, 2.0814, 45),
    200: (2.4414, 80, 1.9671, 50),
    400: (2.1897, 75, 1.9668, 55),
    # sub=16 at 800 was initially skipped as unnecessary (it stopped moving
    # at 200) and its settled 1.9668 reused, giving 5.27%. Run anyway, it
    # came back 1.9682 -- so the reuse was sound to 0.07%, and this is the
    # measured value rather than the assumed one.
    800: (2.0704, 70, 1.9682, 45),
}


def _spread(iterations):
    low, _, high, _ = SWEEP[iterations]
    return (low - high) / high


def test_the_spread_shrinks_with_iterations():
    """130.7% -> 24.1% -> 11.3% as iterations go 50 -> 200 -> 400, with every
    arm at rest. An earlier attempt saw the same direction but its 4-substep
    arm never settled, so it could not separate inner-solve error from an
    unfinished transient."""
    assert _spread(50) == pytest.approx(1.307, abs=0.01)
    assert _spread(200) == pytest.approx(0.241, abs=0.01)
    assert _spread(400) == pytest.approx(0.113, abs=0.01)
    assert _spread(800) == pytest.approx(0.052, abs=0.01)
    assert _spread(800) < _spread(400) < _spread(200) < _spread(50)


def test_the_spread_roughly_halves_per_doubling_with_no_floor_in_sight():
    """130.7 -> 24.1 -> 11.3 -> 5.3%. Each doubling of the iteration budget
    takes about half of what is left, which is what a purely
    convergence-driven spread looks like — a genuine time-discretisation
    floor would show up as the ratio flattening toward 1."""
    ratios = [_spread(b) / _spread(a)
              for a, b in ((50, 200), (200, 400), (400, 800))]
    assert all(r < 0.6 for r in ratios)          # still falling fast
    assert ratios[-1] < 0.6                       # and not flattening out


def test_the_high_substep_arm_is_the_one_that_has_converged():
    """The asymmetry is the actual evidence.

    `sub=16` is stationary by 200 iterations — 1.9671 to 1.9668, 0.015% —
    while `sub=4` is still moving at 400 (2.4414 to 2.1897, 10%). The two
    are not converging toward each other from opposite sides; one arrived
    long ago and the other is still walking toward it.
    """
    _, _, high_200, _ = SWEEP[200]
    _, _, high_400, _ = SWEEP[400]
    low_200, _, _, _ = SWEEP[200]
    low_400, _, _, _ = SWEEP[400]

    high_change = abs(high_400 - high_200) / high_200
    low_change = abs(low_400 - low_200) / low_200

    assert high_change < 0.001            # sub=16 has arrived
    assert low_change > 0.05              # sub=4 has not
    assert low_change > 50 * high_change

    # and it is moving *toward* the high-substep answer, not past it
    assert high_400 < low_400 < low_200


def test_more_substeps_means_a_softer_per_substep_constraint():
    """The mechanism, from the compliance itself rather than from the data.

    `alpha_tilde = alpha/sub_dt^2` and `sub_dt = dt/substeps`, so
    `alpha_tilde` grows as `substeps^2`. More substeps is a softer,
    better-conditioned per-substep problem that Gauss-Seidel resolves in
    fewer iterations; few substeps is a stiff one the same budget cannot
    reach. That is why the low-substep arm is the under-converged one.
    """
    dt, alpha = 1.0 / 60.0, 1.0
    tilde = {n: alpha / (dt / n) ** 2 for n in (4, 16)}
    assert tilde[16] / tilde[4] == pytest.approx((16 / 4) ** 2)
    assert tilde[16] > tilde[4]           # softer where it converges faster


def test_substeps_and_iterations_are_coupled_knobs():
    """The practical consequence: lowering substeps to save work needs
    *more* iterations, not the same number. A caller who halves substeps and
    keeps iterations fixed is not trading accuracy for speed evenly — they
    are moving onto a stiffer per-substep problem their budget no longer
    solves."""
    assert 0.0 < SUBSTEP_SENSITIVITY < 1.0
    # at 50 iterations the two substep settings disagree by more than the
    # per-doubling figure the constant records, because that constant was
    # measured at 200 iterations where the inner solve is much closer in
    assert _spread(50) > SUBSTEP_SENSITIVITY
    assert _spread(400) < _spread(50)


def test_the_floor_is_an_upper_bound_not_a_measurement():
    """What is deliberately *not* claimed: that the spread reaches zero.
    `sub=4` had not converged at 400 iterations, so 11.3% bounds any genuine
    time-discretisation floor from above rather than measuring one."""
    assert _spread(800) > 0.0
    low_400, _, _, _ = SWEEP[400]
    low_800, _, _, _ = SWEEP[800]
    assert low_800 < low_400              # still descending when we stopped
