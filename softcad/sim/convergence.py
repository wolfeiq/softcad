"""Refine until the answer stops moving, and report that rather than asserting it.

Every accuracy figure in this project is quoted against a closed-form
solution, which works only where one exists. For a real part there is none,
and the honest substitute is a convergence study: solve the same problem at
several mesh densities and watch whether the answer settles.

**What it can and cannot tell you.** A converged answer is not necessarily a
correct one — a systematically wrong formulation converges beautifully to
the wrong number, and this project has already produced several. What
convergence rules out is *discretisation* error, which is one of the two
things that can be wrong. Treat it as necessary, not sufficient.

**Why the ratio of successive changes matters more than the changes
themselves.** A sequence whose steps shrink by a constant factor is
converging geometrically and can be extrapolated; one whose steps shrink
erratically is not converging, it is wandering, and its last value carries no
more authority than its first. Reporting only the final difference hides
that distinction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

#: Successive relative change below which the answer counts as settled.
#: Coarse enough to be reachable on a stair-stepped mesh, tight enough that
#: the remaining discretisation error is smaller than this tier's known
#: modelling error (Tier 1 reaches 0.36-0.56 of closed form, so chasing
#: sub-percent mesh convergence would be measuring the wrong thing).
CONVERGED_CHANGE = 0.02

#: Observed order above which the sequence is not converging fast, it is
#: doing something else.
#:
#: A displacement element converges at order `p+1` in displacement for
#: degree-`p` shape functions — 2 for linear tets, 3 for quadratic — and
#: *lower* than that for a quantity derived from its gradient, which strain
#: is. An observed order above 4 is therefore not achievable by refinement;
#: it means the sequence turned around and made the last difference small by
#: cancellation rather than by settling.
#:
#: Twice measured, both times on a peak-strain study whose values reverse:
#:
#:      Tier 1 peak   0.00775 0.01047 0.01226 0.01148   order 4.53
#:      P2 p95        0.0457  0.0298  0.0282  0.0286    order 8.94
#:
#: The second reported `converged=True` on a 1.4% final change — arrived at
#: by the value going down, then up. Requiring a plausible order catches
#: that, where requiring the *changes* to shrink does not: they did.
ORDER_PLAUSIBILITY_CEILING = 4.0


@dataclass
class ConvergenceReport:
    resolutions: np.ndarray
    values: np.ndarray
    #: |v[i] - v[i-1]| / |v[i]|, one shorter than `values`.
    changes: np.ndarray

    @property
    def converged(self) -> bool:
        """Settled *and* settling — both, deliberately.

        Testing only the last change passes a sequence that wandered and
        happened to land twice in the same place. Measured on a constructed
        one — values 5.0, 9.0, 5.2, 5.21, changes 0.44, 0.73, 0.002 — the
        final change clears any reasonable threshold while the sequence
        plainly is not converging. That reads as a settled answer and is the
        failure this module exists to catch, so `monotone` is part of the
        definition rather than a separate advisory.
        """
        if not len(self.changes):
            return False
        settled = self.changes[-1] < CONVERGED_CHANGE
        # two changes are enough to see a trend; with only one there is no
        # trend to see, so a single small change is taken at face value
        trending = len(self.changes) < 2 or self.monotone
        return bool(settled and trending and self.plausible_order)

    @property
    def plausible_order(self) -> bool:
        """Whether the observed order is one refinement could produce.

        An order above `ORDER_PLAUSIBILITY_CEILING` is not fast convergence;
        it is a sequence that reversed direction and made its last
        difference small by cancellation. Measured twice on peak-strain
        studies whose values go down then up — 4.53 and 8.94 — the second of
        which otherwise reported a settled 1.4% change.

        This catches what `monotone` cannot: those changes *were* shrinking.
        It is the values that turned around, and the order is where that
        shows up.
        """
        order = self.order
        if not np.isfinite(order):
            return True          # too few points to judge, not evidence against
        return bool(order <= ORDER_PLAUSIBILITY_CEILING)

    @property
    def monotone(self) -> bool:
        """Whether successive changes are actually shrinking.

        The distinction that matters. A settled *last* change can happen by
        luck on a wandering sequence — two refinements that happen to land
        near each other — and it reads exactly like convergence. Requiring
        the changes to fall makes that much harder to fake.
        """
        return bool(len(self.changes) >= 2 and np.all(np.diff(self.changes) <= 1e-12))

    @property
    def order(self) -> float:
        """Observed order of convergence, from the last three values.

        For error ~ h^p with each refinement halving h, successive
        differences fall by 2^p. Reported because it is a check on the
        formulation rather than on the mesh: linear elements should show
        roughly p=2 on a smooth problem, and a p far from that means the
        answer is limited by something other than element size — a
        stair-stepped boundary, say, which no amount of refining fixes.
        """
        if len(self.values) < 3:
            return float("nan")
        d1 = abs(self.values[-2] - self.values[-3])
        d2 = abs(self.values[-1] - self.values[-2])
        if d2 <= 0 or d1 <= 0:
            return float("nan")
        ratio = float(self.resolutions[-1]) / float(self.resolutions[-2])
        if ratio <= 1:
            return float("nan")
        return float(np.log(d1 / d2) / np.log(ratio))

    @property
    def extrapolated(self) -> float:
        """Richardson extrapolation to zero mesh size.

        Only meaningful when the sequence is converging geometrically, so it
        returns the last value unchanged when it is not — an extrapolation
        from a wandering sequence is a confident number with nothing behind
        it, which is the exact failure this module exists to avoid. An
        implausible order means exactly that, so it is refused here too.
        """
        if not self.monotone or not self.plausible_order or len(self.values) < 3:
            return float(self.values[-1])
        p = self.order
        if not np.isfinite(p) or p <= 0:
            return float(self.values[-1])
        ratio = float(self.resolutions[-1]) / float(self.resolutions[-2])
        denominator = ratio ** p - 1.0
        if abs(denominator) < 1e-12:
            return float(self.values[-1])
        return float(self.values[-1] + (self.values[-1] - self.values[-2]) / denominator)

    def __str__(self) -> str:
        rows = ["  res      value      change"]
        for i, (r, v) in enumerate(zip(self.resolutions, self.values)):
            change = "     —" if i == 0 else f"{self.changes[i - 1]:10.4f}"
            rows.append(f"{r:5.0f} {v:10.4f} {change}")
        rows.append(
            f"converged={self.converged}  monotone={self.monotone}  "
            f"order={self.order:.2f}"
            f"{'' if self.plausible_order else ' (IMPLAUSIBLE)'}"
            f"  extrapolated={self.extrapolated:.4f}"
        )
        return "\n".join(rows)


def convergence_study(
    solve_at: Callable[[int], float],
    resolutions: Sequence[int],
) -> ConvergenceReport:
    """Solve at each resolution and report whether the answer settles.

    `solve_at(resolution)` returns the scalar being watched — a tip
    deflection, a peak stress, whatever the design decision rests on.

    Resolutions must increase, because the whole report is about what
    happens as the mesh refines and an unsorted sequence would produce
    "changes" that mean nothing.
    """
    resolutions = np.asarray(list(resolutions), dtype=float)
    if len(resolutions) < 2:
        raise ValueError("a convergence study needs at least two resolutions")
    if np.any(np.diff(resolutions) <= 0):
        raise ValueError("resolutions must strictly increase")

    values = np.array([float(solve_at(int(r))) for r in resolutions], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        changes = np.abs(np.diff(values)) / np.maximum(np.abs(values[1:]), 1e-30)

    return ConvergenceReport(resolutions=resolutions, values=values, changes=changes)
