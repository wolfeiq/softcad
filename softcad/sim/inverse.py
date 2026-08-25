"""Run the design loop backwards: "what thickness gives 1mm of tip deflection?"

A sweep asks what a parameter does. Inverse design asks what parameter to
use, which is the question an engineer actually has — and it is far more
dangerous to answer, because **a root-finder always returns a number**. It
cannot fail loudly. Given an unreachable target it walks to an endpoint;
given a noisy response it reports sixteen significant digits on a quantity
known to two; given a non-monotone response it finds one root out of several
and says nothing about the others. All three render as a clean answer.

So this module returns a root *and* the three things that say whether the
root means anything:

**1. Was the target bracketed?** If the response at both bounds sits on the
same side of the target, no value in range achieves it, and there is no
answer to give. This raises rather than returning, and names the achievable
range in the message — "between 0.33 and 5.19" is actionable where a
silently clamped endpoint is not.

**2. How well is the root determined?** The response carries discretisation
noise — `sweep.noise_floor` measures exactly this, ~0.29 relative on a
remeshing thickness sweep — and a root is only as sharp as `noise /
sensitivity`. Bisection will happily narrow a bracket far below that, which
manufactures precision rather than finding it. `uncertainty` converts the
response noise into a parameter tolerance, and the search stops once the
bracket is noise-limited instead of pretending to go further.

**3. Is the response monotone?** Bisection assumes one root. Every midpoint
evaluation is checked against its bracket, so a response that turns around
inside the interval is caught with evaluations already paid for.

**Why bisection rather than Newton or secant.** Each evaluation is a full
solve, so the temptation is a method with better convergence order. But
secant and Newton divide by a *difference of noisy values*, and at this
project's noise levels that step is unstable in exactly the regime — a flat
response — where the answer is least determined to begin with. Bisection
converges linearly and cannot be thrown by noise. Robustness is worth more
than evaluation count when a wrong answer looks like a right one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

#: Relative parameter uncertainty above which an inverse result is not a
#: design. At ±10% of the value itself, "use 14.0mm" and "use 12.6mm" are
#: the same statement, and quoting the first implies a precision the solve
#: does not have.
MAX_RELATIVE_UNCERTAINTY = 0.10


@dataclass
class InverseResult:
    parameter: str
    #: The parameter value found.
    value: float
    #: The response actually achieved there — reported because it is the
    #: thing that was measured, where `value` is inferred from it.
    achieved: float
    target: float
    #: Final bracket. Its width is the search's own resolution, before
    #: noise is accounted for.
    bracket: Tuple[float, float]
    evaluations: int
    #: d(response)/d(parameter) across the final bracket. The lever that
    #: converts response noise into parameter uncertainty — a flat response
    #: means the parameter is barely determined however tight the bracket.
    sensitivity: float
    #: Response noise in the same units as the response, or nan if the
    #: caller did not supply one.
    response_noise: float = float("nan")
    #: False if any midpoint evaluation fell outside its own bracket's
    #: values, which means the response turned around and bisection's
    #: single-root assumption does not hold.
    monotone: bool = True
    #: True if the search stopped because further bisection would have been
    #: narrower than the noise permits, rather than because it ran out of
    #: evaluations.
    noise_limited: bool = False

    @property
    def uncertainty(self) -> float:
        """Parameter tolerance implied by the response noise, `noise /
        |sensitivity|`.

        **This is the number to quote, not `value`.** A bracket can be
        bisected to any width; what the noise permits is a separate
        question, and it is usually the binding one. Half the final bracket
        is added because the search's own resolution is also real.
        """
        if not np.isfinite(self.response_noise):
            return float("nan")
        if not np.isfinite(self.sensitivity) or self.sensitivity == 0.0:
            return float("inf")
        half_bracket = 0.5 * abs(self.bracket[1] - self.bracket[0])
        return abs(self.response_noise / self.sensitivity) + half_bracket

    @property
    def relative_uncertainty(self) -> float:
        u = self.uncertainty
        return u / max(abs(self.value), 1e-30)

    @property
    def trustworthy(self) -> bool:
        """Whether this is a design answer or a number.

        Requires a measured noise floor, a root determined to better than
        `MAX_RELATIVE_UNCERTAINTY` of itself, and a monotone response.
        Without a noise floor this is False rather than True, on the same
        reasoning as `SweepResult.trustworthy`: an unmeasured uncertainty is
        not a small one.
        """
        if not np.isfinite(self.response_noise):
            return False
        return bool(self.monotone and self.relative_uncertainty < MAX_RELATIVE_UNCERTAINTY)

    def __str__(self) -> str:
        u = self.uncertainty
        band = f" +/- {u:.4g}" if np.isfinite(u) else " +/- unmeasured"
        return (
            f"{self.parameter} = {self.value:.6g}{band}\n"
            f"  target {self.target:.6g}, achieved {self.achieved:.6g}\n"
            f"  bracket [{self.bracket[0]:.6g}, {self.bracket[1]:.6g}]  "
            f"sensitivity {self.sensitivity:.4g}  evaluations {self.evaluations}\n"
            f"  monotone={self.monotone}  noise_limited={self.noise_limited}  "
            f"trustworthy={self.trustworthy}"
        )


def solve_for_target(
    solve_at: Callable[[float], float],
    target: float,
    bounds: Tuple[float, float],
    parameter: str = "parameter",
    response_noise: Optional[float] = None,
    tolerance: float = 0.01,
    max_evaluations: int = 24,
) -> InverseResult:
    """Find the parameter value whose response equals `target`.

    `solve_at(value)` builds and solves at that parameter and returns the
    scalar being aimed at. `bounds` is the range to search, and both ends
    are evaluated first: if they do not straddle the target, this raises
    rather than returning an endpoint dressed as a solution.

    `response_noise` is the response's own uncertainty **as a fraction of
    the target** — pass `SweepResult.noise_floor` from a sweep over the same
    parameter, which is measured in exactly those terms. Without it the
    search still runs and `trustworthy` is False, because a root quoted
    without a tolerance implies one it has not earned.

    **Pass the largest local disagreement, not the one at the root.**
    Discretisation error is a *bias*, not scatter: a coarse mesh is stiffer
    than a fine one everywhere, so the inverse search does not wander around
    the true parameter, it sits consistently to one side of it. Measured on
    a cantilever whose target came from resolution 10 while the search ran
    at resolution 8, the recovered thickness was 13.25 against a true 14.0 —
    low, because a stiffer solver needs a thinner beam to reach the same
    deflection. The band covered it, but with 22% margin using the largest
    nearby disagreement (0.182) and only 9% using the value at the root
    (0.148). A conservative noise figure is doing real work here; a
    best-case one leaves nothing for the bias.

    `tolerance` is the relative bracket width to stop at, but it is a floor
    and not a promise: the search also stops once the response across the
    bracket falls below the noise, since bisecting past that point narrows
    the interval without learning anything.
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (hi > lo):
        raise ValueError(f"bounds must increase, got ({lo}, {hi})")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")

    f_lo = float(solve_at(lo))
    f_hi = float(solve_at(hi))
    evaluations = 2

    # Absolute noise, from the relative figure a sweep reports.
    noise = (
        abs(float(response_noise) * target)
        if response_noise is not None
        else float("nan")
    )

    # 1. Bracketing. An unreachable target has no answer, and the achievable
    #    range is the useful thing to say about it.
    if (f_lo - target) * (f_hi - target) > 0:
        achievable = (min(f_lo, f_hi), max(f_lo, f_hi))
        raise ValueError(
            f"target {target:.6g} is not achievable for {parameter} in "
            f"[{lo:.6g}, {hi:.6g}]: the response spans only "
            f"[{achievable[0]:.6g}, {achievable[1]:.6g}]. Widen the bounds, or "
            f"accept that this design cannot reach the target."
        )

    monotone = True
    noise_limited = False
    rising = f_hi > f_lo

    while evaluations < max_evaluations:
        # Stop when the bracket is tighter than asked...
        if abs(hi - lo) <= tolerance * max(abs(lo), abs(hi), 1e-30):
            break
        # ...or when the response across it has dropped into the noise.
        # Bisecting further narrows the interval without distinguishing its
        # ends, which is precision manufactured rather than found.
        if np.isfinite(noise) and abs(f_hi - f_lo) <= noise:
            noise_limited = True
            break

        mid = 0.5 * (lo + hi)
        f_mid = float(solve_at(mid))
        evaluations += 1

        # A midpoint outside its own bracket's values means the response
        # turned around in here, so there is more than one root and
        # bisection is picking between them arbitrarily.
        if not (min(f_lo, f_hi) - 1e-12 <= f_mid <= max(f_lo, f_hi) + 1e-12):
            monotone = False

        if (f_mid > target) == rising:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid

    # Report the bracket end that actually got closest, rather than the
    # midpoint: it is a value the solver was really run at, so `achieved`
    # is measured rather than interpolated.
    if abs(f_lo - target) <= abs(f_hi - target):
        value, achieved = lo, f_lo
    else:
        value, achieved = hi, f_hi

    width = hi - lo
    sensitivity = (f_hi - f_lo) / width if width != 0 else float("inf")

    return InverseResult(
        parameter=parameter,
        value=float(value),
        achieved=float(achieved),
        target=float(target),
        bracket=(float(lo), float(hi)),
        evaluations=evaluations,
        sensitivity=float(sensitivity),
        response_noise=noise,
        monotone=monotone,
        noise_limited=noise_limited,
    )


#: Jacobian condition number above which the parameters are trading off
#: rather than being determined separately.
#:
#: The multi-parameter analogue of a flat response. In one dimension a root
#: is only as sharp as `noise / sensitivity`; in several, the sensitivity is
#: a matrix and its *conditioning* decides whether the individual parameters
#: are pinned or only some combination of them is. A design where thickening
#: the wall and shortening the beam do nearly the same thing to the response
#: has a well-determined product and two undetermined factors -- and the
#: solver will still return two confident numbers.
#:
#: Set from the same reasoning as `MAX_RELATIVE_UNCERTAINTY`: at a condition
#: number of 100, a 1% response error becomes a 100% parameter error, which
#: is the point at which "use 14.0mm and 60mm" stops being a design.
MAX_JACOBIAN_CONDITION = 100.0


@dataclass
class MultiInverseResult:
    """Several parameters solved against several targets at once."""
    parameters: Tuple[str, ...]
    #: Parameter values found, in the order given.
    values: np.ndarray
    #: Responses achieved there -- measured, where `values` is inferred.
    achieved: np.ndarray
    targets: np.ndarray
    evaluations: int
    #: d(response_i)/d(parameter_j) at the solution.
    jacobian: np.ndarray
    #: Response noise as a fraction of each target, or nan if unmeasured.
    response_noise: float = float("nan")

    @property
    def condition(self) -> float:
        """Condition number of the Jacobian.

        How much the parameter answer amplifies response error. 1 is
        perfectly separated; large means the parameters trade off and only
        some combination of them is determined.
        """
        if self.jacobian.size == 0:
            return float("inf")
        try:
            return float(np.linalg.cond(self.jacobian))
        except np.linalg.LinAlgError:
            return float("inf")

    @property
    def uncertainty(self) -> np.ndarray:
        """Per-parameter tolerance implied by the response noise.

        The multi-dimensional `noise / sensitivity`, taken **worst case over
        noise direction**. `du = J^-1 dr`, and the response error `dr` is a
        ball of radius `noise` rather than one particular vector, so each
        parameter's tolerance is the row-sum `sum_i |J^-1_ji| * eps_i`.

        Solving for a single chosen `dr` instead is a trap I walked into
        writing this: on a deliberately ill-conditioned problem (condition
        4e+04) it reported a relative uncertainty of 0.001, because the
        noise vector I picked happened to lie along the well-conditioned
        direction. Two reported quantities contradicting each other -- a
        huge condition number beside a tiny uncertainty -- is what caught
        it.

        **Read this and not `values`** -- it is the conditioning, not the
        residual, that says whether the numbers mean anything separately.
        """
        if not np.isfinite(self.response_noise):
            return np.full(len(self.values), np.nan)
        magnitude = np.abs(self.response_noise * self.targets)
        try:
            inverse = np.linalg.pinv(self.jacobian)
        except np.linalg.LinAlgError:
            return np.full(len(self.values), np.inf)
        return np.abs(inverse) @ magnitude

    @property
    def relative_uncertainty(self) -> np.ndarray:
        return self.uncertainty / np.maximum(np.abs(self.values), 1e-30)

    @property
    def trustworthy(self) -> bool:
        """Whether these are design numbers or a fitted combination.

        Requires a measured noise floor, every parameter determined to
        better than `MAX_RELATIVE_UNCERTAINTY`, and a Jacobian conditioned
        well enough that they are separated rather than traded off. As in
        one dimension, an unmeasured noise floor is not a small one.
        """
        if not np.isfinite(self.response_noise):
            return False
        if self.condition > MAX_JACOBIAN_CONDITION:
            return False
        relative = self.relative_uncertainty
        return bool(np.all(np.isfinite(relative))
                    and np.all(relative < MAX_RELATIVE_UNCERTAINTY))

    def __str__(self) -> str:
        rows = []
        relative = self.relative_uncertainty
        for i, name in enumerate(self.parameters):
            band = (f" +/- {self.uncertainty[i]:.4g}"
                    if np.isfinite(self.uncertainty[i]) else " +/- unmeasured")
            rows.append(f"  {name} = {self.values[i]:.6g}{band}"
                        f"   ({100 * relative[i]:.1f}%)"
                        if np.isfinite(relative[i]) else
                        f"  {name} = {self.values[i]:.6g}{band}")
        return ("\n".join(rows)
                + f"\n  condition {self.condition:.3g}  "
                  f"evaluations {self.evaluations}  "
                  f"trustworthy={self.trustworthy}")


def solve_for_targets(
    solve_at,
    targets,
    guess,
    parameters: Optional[Sequence[str]] = None,
    bounds: Optional[Tuple] = None,
    response_noise: Optional[float] = None,
    tolerance: float = 1e-8,
    max_evaluations: int = 200,
) -> MultiInverseResult:
    """Solve several parameters against several targets simultaneously.

    `solve_at(values)` takes the parameter vector and returns the response
    vector. `targets` is what those responses should equal.

    **There must be at least as many targets as parameters.** With fewer,
    the problem has a *family* of solutions and any single one of them is an
    arbitrary pick from that family -- the optimiser will return one, it
    will hit every target exactly, and nothing about it will look wrong.
    That is refused rather than reported, because unlike an unreachable
    target there is no honest number to give.

    **Conditioning is the thing to read.** In one dimension `solve_for_target`
    converts response noise into a parameter tolerance through the
    sensitivity; here the sensitivity is a matrix, and if it is
    ill-conditioned the parameters trade off so that only a combination of
    them is pinned. Two confident numbers come back either way. See
    `MAX_JACOBIAN_CONDITION`.

    Gradient-based (Levenberg-Marquardt via `least_squares`) rather than the
    bisection `solve_for_target` uses, because bracketing does not
    generalise to several dimensions. The cost is the usual one: a starting
    guess that matters and local minima to land in. Checked against
    bisection on one-dimensional problems, where both apply.
    """
    from scipy.optimize import least_squares

    targets = np.asarray(targets, dtype=float).ravel()
    guess = np.asarray(guess, dtype=float).ravel()
    names = tuple(parameters) if parameters is not None else tuple(
        f"p{i}" for i in range(len(guess)))
    if len(names) != len(guess):
        raise ValueError(
            f"{len(names)} parameter names for {len(guess)} starting values")
    if len(targets) < len(guess):
        raise ValueError(
            f"under-determined: {len(guess)} parameters against {len(targets)} "
            "targets leaves a family of solutions, and any one of them hits "
            "every target exactly while being an arbitrary pick from that "
            "family. Add targets, or hold parameters fixed."
        )

    calls = {"n": 0}

    def residual(values):
        calls["n"] += 1
        return np.asarray(solve_at(values), dtype=float).ravel() - targets

    kwargs = {"max_nfev": max_evaluations, "xtol": tolerance, "ftol": tolerance}
    if bounds is not None:
        kwargs["bounds"] = bounds
    found = least_squares(residual, guess, **kwargs)

    values = np.asarray(found.x, dtype=float)
    achieved = np.asarray(solve_at(values), dtype=float).ravel()

    return MultiInverseResult(
        parameters=names,
        values=values,
        achieved=achieved,
        targets=targets,
        evaluations=calls["n"],
        jacobian=np.atleast_2d(np.asarray(found.jac, dtype=float)),
        response_noise=(float("nan") if response_noise is None
                        else float(response_noise)),
    )
