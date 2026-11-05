"""Why the strain margin's second mesh is 16 — and not the sweep's 20.

Session 158 widened the *sweep's* alternate resolution to 20 because a wider
pair made its shift bound the exponent's error, and recorded that whether the
same holds for peak strain was unmeasured. Measured, it does not, and the
answer inverts.

Peak strain on a 60 x 10 x 8 Ecoflex cantilever, against the surface closed
form `eps = F L (H/2) / (E I)` = 0.01470:

    res   peak strain   / closed form
      8      0.00701        0.477
     10      0.00824        0.561
     12      0.00918        0.625
     16      0.01030        0.701
     20      0.00984        0.670

The sequence **turns around at 16** — `sim.strain` already documents that peak
and p95 both fail to converge and reverse at the same refinement, and this
reproduces it on a different part.

`StrainReport.peak` is an element-**centroid** maximum while the closed form is
a **surface** strain, so there is a geometric ceiling below 1.0. Measured, not
derived: the outermost tet centroid sits at 3.5278mm against a half-thickness
of 4.0, giving 0.8819, identical at every resolution because `min_cells` holds
the through-thickness count at 4.
"""

import numpy as np
import pytest

from softcad.api.ws import STRAIN_ALTERNATE_RESOLUTION
from softcad.fields import primitives as prim
from softcad.sim.harness import ALTERNATE_RESOLUTION
from softcad.sim.tetmesh import tetrahedralize

#: `resolution -> peak strain`, session 159, one beam and one load.
PEAK = {8: 0.00701, 10: 0.00824, 12: 0.00918, 16: 0.01030, 20: 0.00984}

#: Surface closed form for that beam and load.
CLOSED_FORM = 0.01470

#: Fraction of the surface strain an element-centroid maximum can reach.
CENTROID_CEILING = 0.8819

#: `resolution -> alternate solve seconds`, same machine and part.
SOLVE_SECONDS = {8: 83.7, 10: 88.3, 12: 120.5, 16: 157.3, 20: 160.9}

ACHIEVABLE = CLOSED_FORM * CENTROID_CEILING


def _shift(primary, alternate):
    return abs(PEAK[alternate] - PEAK[primary]) / abs(PEAK[primary])


def _error(resolution):
    return abs(PEAK[resolution] - ACHIEVABLE) / ACHIEVABLE


class TestThePeakDoesNotConverge:
    """Reproducing a documented property on a different part, because the
    decision below depends entirely on it."""

    def test_the_sequence_turns_around(self):
        by_resolution = [PEAK[r] for r in sorted(PEAK)]
        assert by_resolution != sorted(by_resolution), (
            f"peak strain now rises monotonically ({by_resolution}); if it "
            "converges, the widest pair becomes the best one and this "
            "constant should be re-derived")

    def test_it_turns_between_16_and_20(self):
        assert PEAK[16] > PEAK[20]
        assert PEAK[12] < PEAK[16]

    def test_no_resolution_reaches_the_achievable_ceiling(self):
        for resolution in PEAK:
            assert PEAK[resolution] < ACHIEVABLE, resolution


class TestTheCentroidCeiling:
    """The correction that stops a sampling artefact reading as solver error.

    Without it the error at resolution 8 reads 52.3% against the surface
    closed form; the statistic cannot reach that value at any resolution.
    """

    def test_the_ceiling_is_measured_from_the_mesh(self):
        half_thickness = 4.0
        outermost = []
        for resolution in (8, 12, 20):
            # The recorded peak series and its centroid correction must use
            # the same extents. These came from the original tight_bounds.
            mesh = tetrahedralize(prim.box((60.0, 10.0, 8.0)), resolution=resolution,
                                  bounds=([-30.28368794326241,-5.0476190476190474,-4.031746031746033],
                                          [30.283687943262404,5.047619047619044,4.031746031746033]))
            vertices = np.asarray(mesh.vertices)
            centroids = vertices[np.asarray(mesh.tets)].mean(axis=1)
            outermost.append(float(np.abs(centroids[:, 2]).max()))
        assert outermost == pytest.approx([3.5278] * 3, abs=0.01)
        assert outermost[0] / half_thickness == pytest.approx(CENTROID_CEILING,
                                                              abs=0.002)

    def test_it_does_not_move_with_resolution(self):
        """Because `min_cells` floors the through-thickness count at 4, so it
        is a constant factor rather than a resolution-dependent one."""
        counts = []
        for resolution in (8, 12, 20):
            mesh = tetrahedralize(prim.box((60.0, 10.0, 8.0)), resolution=resolution)
            zs = np.unique(np.round(np.asarray(mesh.vertices)[:, 2], 6))
            counts.append(len(zs) - 1)
        assert counts == [4, 4, 4], counts

    def test_correcting_for_it_changes_the_verdict(self):
        """8 / 16 bounds the corrected error and not the raw one — so the
        correction is what picks the constant, and it must be stated."""
        raw = abs(PEAK[8] - CLOSED_FORM) / CLOSED_FORM
        corrected = _error(8)
        assert _shift(8, 16) < raw
        assert _shift(8, 16) >= corrected


class TestWiderIsNotBetterHere:
    """The result that inverts the sweep's answer."""

    def test_the_current_pair_bounds_the_error(self):
        assert _shift(8, STRAIN_ALTERNATE_RESOLUTION) >= _error(8)

    def test_the_old_pair_did_not(self):
        assert _shift(8, 10) < _error(8)

    def test_the_sweeps_wider_pair_does_not_either(self):
        """20 sits back down the far side of the turn: it reports *less*
        spread than 16 while being no closer to the ceiling."""
        assert _shift(8, 20) < _shift(8, 16)
        assert _shift(8, 20) < _error(8)

    def test_the_two_analyses_deliberately_disagree(self):
        """Reusing one constant for both would have been tidier and wrong."""
        assert STRAIN_ALTERNATE_RESOLUTION != ALTERNATE_RESOLUTION
        assert STRAIN_ALTERNATE_RESOLUTION == 16
        assert ALTERNATE_RESOLUTION == 20

    def test_the_extra_cost_is_one_solve(self):
        """A strain margin reuses the retained primary and adds only the
        alternate, so this is 69 s once rather than per swept value."""
        extra = SOLVE_SECONDS[STRAIN_ALTERNATE_RESOLUTION] - SOLVE_SECONDS[10]
        assert extra == pytest.approx(69.0, abs=1.0)


class TestTheRouteUsesIt:
    def test_the_default_is_the_constant(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        source = (root / "softcad" / "api" / "ws.py").read_text(encoding="utf-8")
        assert 'params.get("alternate_resolution",\n' in source or \
               'params.get("alternate_resolution",' in source
        assert "STRAIN_ALTERNATE_RESOLUTION" in source
        assert 'params.get("alternate_resolution", 10)' not in source

    def test_a_caller_can_still_override_it(self):
        """The constant is a default, not a clamp — a user investigating
        convergence needs to choose the second mesh."""
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        source = (root / "softcad" / "api" / "ws.py").read_text(encoding="utf-8")
        assert 'params.get("alternate_resolution"' in source
