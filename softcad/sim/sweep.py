"""Vary a design parameter and see what the part does — the actual design activity.

`compare_materials` varies the material on one fixed mesh, so the mesh
cannot contribute to the difference. A *geometry* sweep cannot do that: change
a wall thickness and the mesh changes with it, so part of any trend is
discretisation rather than design.

That is the trap this module exists to handle. A sweep that reports a smooth
rising curve is persuasive whether or not the rise exceeds its own numerical
noise, and this project has already been caught several times by a trend that
was real-looking and measuring something else. So a sweep reports the
**log-log slope** of the response, and — when asked — a noise floor obtained
by re-solving each point at a different mesh resolution.

**Why the log-log slope.** Structural responses are power laws far more often
than they are linear: a beam's deflection goes as `t^-3` in thickness, a
plate's as `t^-3`, a pressure vessel's hoop stress as `t^-1`. An exponent is
therefore checkable against theory where a raw curve is not, and a slope that
lands near a known exponent is real evidence rather than a shape that looks
plausible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np


#: Relative disagreement between the exponents fitted at the two mesh
#: resolutions, above which the exponent is not resolved by this sweep.
#:
#: `noise_floor` measures the spread in the **responses**. That is not the
#: same quantity as the spread in the **slope**, and the slope is what a sweep
#: reports. Measured on a 60 x 10 x t cantilever, sweeping t over 6..12:
#:
#:      resolution 20   max cell elongation 2.01   exponent -2.848
#:      resolution 12   max cell elongation 3.35   exponent -2.629
#:      resolution  5   max cell elongation 8.03   exponent -1.941
#:
#: The first two are both **inside** the characterised cell-elongation range,
#: and their exponents still differ by 8.3%. So staying inside that range
#: bounds the deflection ratio and does not bound the exponent — which was the
#: assumption behind the sweep note added in 2.54, and it was wrong.
#:
#: **The shift is a lower bound on the error, not an estimate of it**, and
#: that is the first thing to know about it. Two coarse meshes can agree with
#: each other while both are wrong. Measured against the composite
#: bending+shear expectation of about -2.9:
#:
#:      meshes        exponent   shift    distance from -2.9
#:      res 12 vs 20   -2.629    8.33%     9.3%
#:      res  8 vs 10   -2.347    7.14%    **19.0%**
#:
#: The app's own defaults are the second row: a *smaller* shift accompanying
#: more than twice the error, because resolutions 8 and 10 are close together
#: and both coarse. So `exponent_resolved` means "the two meshes agree", and
#: it does not mean "the exponent is right".
#:
#: 10% is therefore a floor on obvious non-convergence rather than a
#: certificate. It rejects the resolution-5 sweep (26% shift, 33% from theory)
#: and admits both rows above — one of which is 19% off.
EXPONENT_RESOLVED_SHIFT_IS_A_LOWER_BOUND = True
EXPONENT_RESOLVED_SHIFT = 0.10


@dataclass
class SweepResult:
    parameter: str
    values: np.ndarray            # the design parameter
    responses: np.ndarray         # what the part did
    #: Response at a second mesh resolution, when one was requested. The
    #: spread between the two is the sweep's own numerical noise.
    alternate: Optional[np.ndarray] = None

    @property
    def exponent(self) -> float:
        """Log-log slope: `response ~ value^exponent`.

        Checkable against theory where a raw curve is not — a cantilever's
        deflection goes as `t^-3` in thickness, so a slope near -3 is
        evidence and a slope near -1 is a different physics than intended.
        """
        positive = (self.values > 0) & (self.responses > 0)
        if positive.sum() < 2:
            return float("nan")
        return float(np.polyfit(np.log(self.values[positive]),
                                np.log(self.responses[positive]), 1)[0])

    @property
    def exponent_alternate(self) -> float:
        """The same slope fitted to the second resolution's responses.

        Free: the sweep already solved these. `nan` without an alternate,
        which is the honest answer rather than a copy of the primary.
        """
        if self.alternate is None:
            return float("nan")
        positive = (self.values > 0) & (self.alternate > 0)
        if positive.sum() < 2:
            return float("nan")
        return float(np.polyfit(np.log(self.values[positive]),
                                np.log(self.alternate[positive]), 1)[0])

    @property
    def exponent_shift(self) -> float:
        """How far the exponent moved between the two mesh resolutions.

        Relative to the primary, so it reads as a fraction of the number
        being reported. This is the uncertainty on the *answer*; `noise_floor`
        is the uncertainty on the inputs, and they are not interchangeable —
        two meshes can agree on every response and still disagree on the slope
        through them.
        """
        other = self.exponent_alternate
        mine = self.exponent
        if not (np.isfinite(other) and np.isfinite(mine)) or mine == 0.0:
            return float("nan")
        return float(abs(other - mine) / abs(mine))

    @property
    def exponent_resolved(self) -> bool:
        """Whether the two resolutions agree on the slope well enough to quote
        it. `False` without a second resolution: unmeasured is not small."""
        shift = self.exponent_shift
        if not np.isfinite(shift):
            return False
        return shift <= EXPONENT_RESOLVED_SHIFT

    @property
    def noise_floor(self) -> float:
        """Largest relative disagreement between the two mesh resolutions.

        `nan` when no second resolution was run — which is itself the honest
        answer, since without it the sweep cannot say whether its trend
        exceeds its own discretisation error.
        """
        if self.alternate is None:
            return float("nan")
        scale = np.maximum(np.abs(self.responses), 1e-30)
        return float(np.max(np.abs(self.alternate - self.responses) / scale))

    @property
    def span(self) -> float:
        """How much the response moved across the sweep, relative to its
        smallest value."""
        lo, hi = float(np.min(self.responses)), float(np.max(self.responses))
        return abs(hi - lo) / max(abs(lo), 1e-30)

    @property
    def trustworthy(self) -> bool:
        """Whether the trend is bigger than the sweep's own noise.

        Requires the response to span at least five times the noise floor.
        Without a second resolution this is `False` rather than `True`:
        an unmeasured noise floor is not a small one, and a sweep whose
        trend might be entirely discretisation should not read as a design
        result.
        """
        floor = self.noise_floor
        if not np.isfinite(floor):
            return False
        return self.span > 5.0 * floor

    def __str__(self) -> str:
        rows = [f"  {self.parameter:>10}  response" + ("   alternate" if self.alternate is not None else "")]
        for i, (v, r) in enumerate(zip(self.values, self.responses)):
            alt = f" {self.alternate[i]:11.4f}" if self.alternate is not None else ""
            rows.append(f"  {v:10.3f} {r:9.4f}{alt}")
        rows.append(
            f"exponent={self.exponent:+.2f}  span={self.span:.2f}  "
            f"noise={self.noise_floor:.4f}  trustworthy={self.trustworthy}\n"
            f"exponent_alt={self.exponent_alternate:+.2f}  "
            f"shift={self.exponent_shift:.3f}  resolved={self.exponent_resolved}"
        )
        return "\n".join(rows)


def parameter_sweep(
    solve_at: Callable[[float], float],
    values: Sequence[float],
    parameter: str = "parameter",
    alternate_solve: Optional[Callable[[float], float]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> SweepResult:
    """Sweep a design parameter and report the response.

    `solve_at(value)` builds and solves the part at that parameter and
    returns the scalar being watched.

    `alternate_solve` should do the same at a **different mesh resolution**.
    Pass it. Without it the sweep cannot distinguish a design trend from a
    meshing trend, and `trustworthy` will say so by returning False — a
    geometry sweep changes the mesh at every point, which is exactly the
    confound `compare_materials` avoids by holding one mesh fixed and a
    geometry sweep cannot.
    """
    values = np.asarray(list(values), dtype=float)
    if len(values) < 2:
        raise ValueError("a sweep needs at least two values")

    # `on_progress(done, total)` fires after each solve, counting both
    # resolutions. A sweep is 2N solves and can run for minutes; without this
    # a caller can only report 0 until it finishes, and a bar frozen at 0 is
    # indistinguishable from a hang — which is indistinguishable, from the
    # outside, from being broken.
    total = len(values) * (2 if alternate_solve is not None else 1)
    done = 0

    def step(value: float, solve: Callable[[float], float]) -> float:
        nonlocal done
        out = float(solve(value))
        done += 1
        if on_progress is not None:
            on_progress(done, total)
        return out

    responses = np.array([step(float(v), solve_at) for v in values], dtype=float)
    alternate = (
        np.array([step(float(v), alternate_solve) for v in values], dtype=float)
        if alternate_solve is not None
        else None
    )
    return SweepResult(parameter=parameter, values=values,
                       responses=responses, alternate=alternate)
