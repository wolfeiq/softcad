"""Minimum wall thickness, and the limits of being able to measure it.

The measurement is medial-axis sampling of the SDF. The interesting content
is what it cannot do: a feature thinner than the sampling is not reported as
thin, it is absent, and absence looks exactly like a thick part.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.fab.wall import MIN_RESOLVABLE_SPACINGS, minimum_wall

BOUNDS_FIN = ((-8, -17, -17), (8, 17, 37))


def _fin_on_block(fin_thickness):
    """A 12 mm block with a thin fin welded on — the case where a missed
    feature is dangerous, because the block sets the reported minimum."""
    return sc.box((12, 30, 30)) | sc.box((fin_thickness, 30, 20), center=(0, 0, 25))


@pytest.mark.parametrize("part,bounds,truth", [
    (sc.box((3, 40, 40)), ((-4, -22, -22), (4, 22, 22)), 3.0),
    (sc.box((8, 40, 40)), ((-6, -22, -22), (6, 22, 22)), 8.0),
    (sc.box((20, 20, 20)), ((-12, -12, -12), (12, 12, 12)), 20.0),
    (sc.sphere(5.0), ((-6, -6, -6), (6, 6, 6)), 10.0),
])
def test_against_closed_form_thicknesses(part, bounds, truth):
    """A slab's thickness, a cube's, a sphere's diameter — all exact, so the
    only error should be grid quantisation of the ridge location."""
    report = minimum_wall(part, bounds=bounds, resolution=64)
    assert report.min_wall == pytest.approx(truth, abs=2.0 * report.spacing)
    # and it errs *low*, which is the safe direction for a manufacturability
    # check: it claims the part is thinner than it is
    assert report.min_wall <= truth


def test_the_error_is_first_order_in_spacing():
    """Not just "converges" — the residual is a fixed fraction of the grid
    spacing, which is what quantisation of the ridge position predicts."""
    ratios = []
    for resolution in (32, 48, 64, 96, 128):
        report = minimum_wall(sc.box((3, 40, 40)), bounds=((-4, -22, -22), (4, 22, 22)),
                              resolution=resolution)
        ratios.append((report.min_wall - 3.0) / report.spacing)
    assert np.ptp(ratios) < 1e-6            # identical at every resolution
    assert -0.5 < ratios[0] < 0.0           # and biased low


def test_the_axis_only_neighbourhood_fails_on_every_convex_edge():
    """Why the ridge test is over 26 neighbours and not 6.

    An edge's bisector plane is a maximum of the distance *along one axis*
    while still rising toward the interior, so an axis-only test reports the
    near-zero distances beside every convex edge. Measured on a 20 mm cube:
    19.62 with 26 neighbours, 0.571 with 6.
    """
    from itertools import product

    bounds = ((-12, -12, -12), (12, 12, 12))
    resolution = 64
    low = np.asarray(bounds[0], float)
    high = np.asarray(bounds[1], float)
    axes = [np.linspace(low[d], high[d], resolution) for d in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    distance = (-np.asarray(sc.box((20, 20, 20))(points))).reshape([resolution] * 3)

    def smallest_ridge(offsets):
        neighbour_max = np.full_like(distance, -np.inf)
        for offset in offsets:
            neighbour_max = np.maximum(
                neighbour_max, np.roll(distance, offset, axis=(0, 1, 2))
            )
        ridge = (distance > 0) & (distance >= neighbour_max - 1e-9)
        return 2.0 * float(distance[ridge].min())

    all_26 = [o for o in product((-1, 0, 1), repeat=3) if o != (0, 0, 0)]
    axis_6 = [o for o in all_26 if sum(abs(v) for v in o) == 1]

    assert smallest_ridge(all_26) == pytest.approx(19.62, abs=0.05)
    assert smallest_ridge(axis_6) < 1.0          # the convex-edge failure


def test_a_feature_thinner_than_the_grid_is_absent_not_thin():
    """The dangerous failure, measured.

    A 0.25 mm fin on a 12 mm block at 0.86 mm spacing reports **11.7 mm** —
    the fin is invisible and the block sets the minimum, declaring the part
    47x thicker than it is. Smooth, plausible, and wrong.
    """
    report = minimum_wall(_fin_on_block(0.25), bounds=BOUNDS_FIN, resolution=64)
    assert report.min_wall > 11.0            # the block, not the fin
    assert not report.certifies(0.25)        # but it refuses to certify


def test_stability_under_refinement_does_not_establish_correctness():
    """The reason a two-resolution check is not enough here.

    The missed fin gives 11.660 then 11.746 at successive refinements —
    agreeing to 0.7% — before collapsing at the next. A convergence check
    comparing two meshes would have read that as settled.
    """
    coarse = minimum_wall(_fin_on_block(0.25), bounds=BOUNDS_FIN, resolution=48)
    finer = minimum_wall(_fin_on_block(0.25), bounds=BOUNDS_FIN, resolution=64)
    relative_change = abs(finer.min_wall - coarse.min_wall) / coarse.min_wall
    assert relative_change < 0.02            # looks converged
    assert coarse.min_wall > 11.0 and finer.min_wall > 11.0   # and both wrong


def test_certifies_refuses_when_the_process_limit_is_below_the_resolution():
    """A check that cannot see a feature at the limit it is checking against
    has not performed the check."""
    report = minimum_wall(_fin_on_block(0.25), bounds=BOUNDS_FIN, resolution=64)
    assert 0.25 < report.resolvable_below
    assert not report.certifies(0.25)
    assert "inconclusive" in report.explain(0.25)
    assert "Raise the resolution" in report.explain(0.25)


def test_certifies_passes_a_part_that_genuinely_clears():
    report = minimum_wall(sc.box((3, 40, 40)), bounds=((-4, -22, -22), (4, 22, 22)),
                          resolution=64)
    assert report.resolvable_below < 1.5
    assert report.certifies(1.5)
    assert report.measurable


def test_a_pass_is_conditional_and_says_so():
    """The blind spot that no resolution closes, pinned as known.

    A 0.25 mm fin on a 12 mm block returns True against a 2 mm process
    minimum: the process limit clears the resolvable floor so the guard does
    not fire, while the violating feature is eight times finer than the
    grid. Proving no wall thinner than P exists would require resolving
    every size below P, so this asymmetry is inherent — a False is
    conclusive, a True is not.

    Pinned rather than fixed. If someone closes this, the assertion fails
    and they will find the reasoning here.
    """
    report = minimum_wall(_fin_on_block(0.25), bounds=BOUNDS_FIN, resolution=64)
    assert report.certifies(2.0) is True         # the known false pass
    explanation = report.explain(2.0)
    assert "NOT a clearance" in explanation
    assert "absence of evidence" in explanation


def test_measurable_rejects_a_result_below_its_own_resolution_floor():
    report = minimum_wall(_fin_on_block(0.25), bounds=BOUNDS_FIN, resolution=96)
    assert report.min_wall < report.resolvable_below
    assert not report.measurable


def test_the_threshold_is_where_it_is_documented():
    """Conservative against a measured best case of 0.30 spacings, because
    that constant only holds for a grid-aligned feature."""
    assert MIN_RESOLVABLE_SPACINGS == 2.0
    report = minimum_wall(sc.box((3, 40, 40)), bounds=((-4, -22, -22), (4, 22, 22)),
                          resolution=64)
    assert report.resolvable_below == pytest.approx(2.0 * report.spacing)


def test_rejects_a_resolution_too_coarse_to_have_a_ridge():
    with pytest.raises(ValueError, match="cannot resolve"):
        minimum_wall(sc.box((3, 40, 40)), resolution=4)


def test_reports_location_so_the_thin_spot_can_be_found():
    report = minimum_wall(_fin_on_block(2.0), bounds=BOUNDS_FIN, resolution=96)
    assert report.min_wall == pytest.approx(2.0, abs=2.0 * report.spacing)
    assert report.location[2] > 14.0        # up in the fin, not in the block
    assert report.ridge_samples > 0
