"""Gradients of a converged solve, without differentiating the solver.

The roadmap proposed an analytic Jacobian for inverse design on the grounds
that "Tier 2 is differentiable". These pin what is actually true: the energy
is, the solution map is not, and the implicit function theorem is what
bridges the gap.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from softcad.sim.adjoint import (  # noqa: E402
    MAX_RESIDUAL_FRACTION,
    adjoint_gradient,
)

jax.config.update("jax_enable_x64", True)

N = 6
FORCE = 0.8
STIFFNESS = np.array([1.0, 1.3, 0.8, 1.1, 0.95, 1.2])


def _energy(u, k):
    """A genuinely nonlinear chain: `k (s^2/2 + s^4/4)` per spring, pulled
    by a tip load. Nonlinear so the adjoint is not trivially exact."""
    x = jnp.concatenate([jnp.zeros(1), u])
    s = jnp.diff(x)
    return jnp.sum(k * (s ** 2 / 2.0 + s ** 4 / 4.0)) - FORCE * x[-1]


def _solve(k):
    k = np.asarray(k, dtype=float)

    def value(u):
        return float(_energy(jnp.asarray(u), jnp.asarray(k)))

    def gradient(u):
        return np.asarray(jax.grad(_energy, argnums=0)(jnp.asarray(u),
                                                       jnp.asarray(k)), dtype=float)

    def hessp(u, v):
        return np.asarray(
            jax.jvp(lambda z: jax.grad(_energy, argnums=0)(z, jnp.asarray(k)),
                    (jnp.asarray(u),), (jnp.asarray(v),))[1], dtype=float)

    found = minimize(value, np.zeros(N), jac=gradient, hessp=hessp,
                     method="trust-ncg", options={"gtol": 1e-15, "maxiter": 2000})
    return found.x


def _tip(u):
    return u[-1]


@pytest.fixture(scope="module")
def converged():
    return _solve(STIFFNESS)


@pytest.fixture(scope="module")
def gradient(converged):
    return adjoint_gradient(_energy, converged, STIFFNESS, _tip, load_scale=FORCE)


def test_the_solution_map_is_not_differentiable_through_the_solver():
    """The claim this feature was proposed on, corrected.

    The energy is differentiable — that is how the solver gets its gradient
    and Hessian-vector products — but `p -> u(p)` runs through scipy, and
    `jax.grad` applied to it raises because scipy calls `__array__` on a
    traced array. Pinned here so the distinction is not lost again.
    """
    def through_the_solver(k):
        return _tip(jnp.asarray(_solve(k)))

    with pytest.raises(Exception) as excinfo:
        jax.grad(through_the_solver)(jnp.asarray(STIFFNESS))
    assert "Tracer" in type(excinfo.value).__name__ or "Tracer" in str(excinfo.value)


def test_the_adjoint_matches_finite_differences_at_the_optimal_step(gradient):
    """Verified against re-solving, which is the only honest check for a
    gradient obtained without re-solving. Agreement 8e-11 at the step where
    finite differences are most accurate."""
    finite = np.zeros(N)
    for i in range(N):
        h = 1e-5 * STIFFNESS[i]
        up, down = STIFFNESS.copy(), STIFFNESS.copy()
        up[i] += h
        down[i] -= h
        finite[i] = (_tip(_solve(up)) - _tip(_solve(down))) / (2 * h)

    relative = np.abs(gradient.gradient - finite) / np.abs(finite)
    assert relative.max() < 1e-8
    assert gradient.trustworthy


def test_the_disagreement_is_the_finite_difference_side(gradient):
    """Worth establishing rather than assuming, since agreement to 7e-5 at a
    badly chosen step could equally mean the adjoint is 7e-5 wrong.

    Sweeping the step gives the textbook U: truncation dominates above
    1e-5, roundoff below it, and the minimum sits at 8e-11. An adjoint that
    was itself inexact would floor the curve at its own error instead.
    """
    errors = {}
    for exponent in (-4, -5, -7):
        finite = np.zeros(N)
        for i in range(N):
            h = (10.0 ** exponent) * STIFFNESS[i]
            up, down = STIFFNESS.copy(), STIFFNESS.copy()
            up[i] += h
            down[i] -= h
            finite[i] = (_tip(_solve(up)) - _tip(_solve(down))) / (2 * h)
        errors[exponent] = float(
            np.max(np.abs(gradient.gradient - finite) / np.abs(finite)))

    assert errors[-5] < 1e-8          # the sweet spot
    assert errors[-4] > errors[-5]    # truncation above it
    assert errors[-7] > errors[-5]    # roundoff below it
    assert errors[-7] > 1e-3          # and badly so


def test_a_state_that_is_not_an_equilibrium_is_refused(converged, gradient):
    """The identity begins "at equilibrium the residual is zero". Handed a
    state 10% away from the solution it returns a gradient that is wrong by
    about 5% — plausible, not obviously broken, which is why the residual is
    measured rather than assumed."""
    off = adjoint_gradient(_energy, converged * 0.9, STIFFNESS, _tip,
                           load_scale=FORCE)

    assert not off.at_equilibrium
    assert not off.trustworthy
    assert off.residual_norm > MAX_RESIDUAL_FRACTION * FORCE

    wrong = np.abs(off.gradient - gradient.gradient) / np.abs(gradient.gradient)
    assert 0.01 < wrong.max() < 0.20      # wrong, and quietly so


def test_the_converged_state_passes_the_same_guard(gradient):
    assert gradient.at_equilibrium
    assert gradient.residual_norm < MAX_RESIDUAL_FRACTION * FORCE
    assert gradient.linear_residual < 1e-6


def test_one_linear_solve_covers_every_parameter(gradient):
    """The saving. Finite differences need two nonlinear solves per
    parameter; the adjoint needs one linear solve regardless of how many
    there are."""
    assert len(gradient.gradient) == N
    assert gradient.iterations <= N + 2       # CG converges in <= n steps
    assert gradient.iterations < 2 * N        # against 12 nonlinear solves


def test_the_gradient_has_the_physically_right_sign(gradient):
    """Stiffening any spring must reduce the tip displacement — every
    component negative. A sign error here would still match finite
    differences if both were wrong, so this is a separate check."""
    assert np.all(gradient.gradient < 0)


def test_the_threshold_is_the_same_bar_the_solver_uses():
    from softcad.sim.tier2 import CONVERGED_RESIDUAL_FRACTION

    assert MAX_RESIDUAL_FRACTION == CONVERGED_RESIDUAL_FRACTION
