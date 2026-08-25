"""Does peak strain converge on P2, and the order guard that came out of it.

ROADMAP 3.3 records fatigue as blocked because cycles-to-failure needs a
converged strain *magnitude*, which Tier 1 does not give — and says it
"waits on either P2 or a conforming mesh clearing the convergence bar".
That was asserted and never measured. This measures it.
"""

import numpy as np
import pytest

from softcad.sim.convergence import (
    CONVERGED_CHANGE,
    ORDER_PLAUSIBILITY_CEILING,
    ConvergenceReport,
)


def _report(values, resolutions):
    values = np.asarray(values, dtype=float)
    resolutions = np.asarray(resolutions, dtype=float)
    changes = np.abs(np.diff(values)) / np.maximum(np.abs(values[1:]), 1e-30)
    return ConvergenceReport(resolutions=resolutions, values=values,
                             changes=changes)


# Measured on a 60mm cantilever, neo-Hookean C10=2.5e4, 0.05 N tip load,
# grid mesh refined 4/5/6/7 (384 to 672 tets). Every solve converged.
P2_PEAK = ([0.05323, 0.04432, 0.04619, 0.04738], [4, 5, 6, 7])
P2_P95 = ([0.04572, 0.02979, 0.02820, 0.02860], [4, 5, 6, 7])
LINEAR_PEAK = ([0.01471, 0.01739, 0.01981, 0.02248], [4, 5, 6, 7])
# from session 24, Tier 1 on its own cantilever
TIER1_PEAK = ([0.00775, 0.01047, 0.01226, 0.01148], [6, 8, 10, 12])


def test_linear_tets_do_not_converge_in_peak_strain_at_all():
    """The comparison that makes P2's result meaningful.

    Tier 2's linear elements climb 12% per refinement with the changes
    barely shrinking (0.154, 0.122, 0.119) and an observed order of **-0.63**
    — a negative order meaning the differences are not decreasing. That is
    the stress-singularity behaviour at a clamped edge: refining resolves
    more of a peak that has no finite limit.
    """
    report = _report(*LINEAR_PEAK)
    assert report.order < 0
    assert not report.converged
    assert report.changes[-1] > 0.10                 # still moving 12%
    assert report.changes[-1] > 0.7 * report.changes[0]   # barely slowing


def test_p2_is_dramatically_better_but_still_misses_the_bar():
    """P2's changes fall 0.201 -> 0.040 -> 0.025 with a plausible order of
    2.88, against linear's 0.154 -> 0.122 -> 0.119. Nearly converged, and
    still 2.5% at the finest pair against a 2% bar — so fatigue stays
    blocked, but on a much narrower margin than the roadmap assumed."""
    p2 = _report(*P2_PEAK)
    linear = _report(*LINEAR_PEAK)

    assert p2.plausible_order
    assert p2.order == pytest.approx(2.93, abs=0.2)
    assert p2.changes[-1] < 0.5 * linear.changes[-1]     # far better
    assert p2.changes[-1] > CONVERGED_CHANGE             # and still not there
    assert not p2.converged


def test_the_p95_reports_converged_and_should_not_be_believed():
    """The reason `ORDER_PLAUSIBILITY_CEILING` exists.

    P2's p95 settles to a 1.4% final change — inside the bar — and the
    changes shrink monotonically, so `monotone` passes too. But the values
    go 0.0298 down to 0.0282 then back up to 0.0286, and that reversal makes
    the last difference small by cancellation rather than by settling. The
    observed order of **8.94** is where it shows: no displacement element
    converges that fast, least of all in a quantity derived from its
    gradient.
    """
    report = _report(*P2_P95)

    assert report.changes[-1] < CONVERGED_CHANGE     # looks settled
    assert report.monotone                            # changes do shrink
    assert report.order > ORDER_PLAUSIBILITY_CEILING  # but this cannot happen
    assert not report.plausible_order
    assert not report.converged                       # so it is refused

    # and the tell is visible in the values themselves
    values = np.asarray(P2_P95[0])
    assert values[2] < values[1] and values[3] > values[2]     # down, then up


def test_the_same_artifact_was_seen_before_on_tier_1():
    """Session 24 measured order 4.53 on a Tier 1 peak-strain study whose
    values also reversed, and recorded that an implausibly good order is a
    warning. Two independent occurrences is why it is now a guard rather
    than a note."""
    report = _report(*TIER1_PEAK)
    assert report.order > ORDER_PLAUSIBILITY_CEILING
    assert not report.plausible_order
    assert not report.converged


def test_genuine_convergence_is_untouched_by_the_guard():
    """An `h^2` error recovers order 2.00, stays plausible, and still
    extrapolates exactly — the guard must not cost anything real."""
    values = [1.0 + 4.0 / n ** 2 for n in (2, 4, 8, 16)]
    report = _report(values, [2, 4, 8, 16])

    assert report.order == pytest.approx(2.0, abs=0.02)
    assert report.plausible_order
    assert report.extrapolated == pytest.approx(1.0, abs=1e-9)


def test_extrapolation_refuses_an_implausible_order_too():
    """Richardson from a reversing sequence is a confident number with
    nothing behind it, which is what the module exists to avoid."""
    report = _report(*P2_P95)
    assert report.extrapolated == report.values[-1]    # falls back, no guess


def test_too_few_points_is_not_evidence_against():
    """With fewer than three values there is no order to judge, so the
    guard must abstain rather than refuse."""
    report = _report([1.0, 1.001], [4, 8])
    assert not np.isfinite(report.order)
    assert report.plausible_order                      # abstains
    assert report.converged                            # single small change


def test_the_ceiling_is_where_it_is_documented():
    """4 because a degree-p displacement element converges at order p+1 at
    best — 3 for quadratic — and a strain is a gradient of that, so lower
    still."""
    assert ORDER_PLAUSIBILITY_CEILING == 4.0
