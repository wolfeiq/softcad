"""Why refining Tier 2's surface makes its answer worse — measured, not guessed.

2.62 found that raising `surface_resolution` at a fixed `target_elements`
moved the stubby cantilever *away* from the closed form — 0.6213 at 9521
elements (sr32), 0.5828 at 17601 (sr48) — against the tier's own claim that it
approaches from the stiff side as the mesh refines. It offered an explanation
and labelled it as one: that `surface_resolution` changes the decimated
surface's *shape*, so the two meshes were of different solids and the coarser
was simply more compliant.

**That explanation is wrong.** The geometry converges toward the exact box as
the surface refines, so it predicts the finer mesh is *stiffer* by 0.6% —
`I(48)/I(32) = 1.0059` against a measured deflection ratio of 1.0661. It
accounts for 9% of the effect and has the sign of a correction, not a cause.
Non-convergence is not it either: both solves converged in 15 iterations.

**The cause is where the elements go.** A finer surface at a fixed element
budget buys a boundary skin over a coarse core, and the core is where a beam's
bending energy is. The confirming cross-check needs no new solve:
`QUALITY_RATIO_ACCURACY[1.4]` is the *same sr48 surface* with the interior
refilled — 28557 elements reading 0.619, recovering sr32's 0.6213.

So the actionable rule, which is the opposite of the intuitive one: to make a
Tier 2 answer better, tighten `quality_ratio`. Raising `surface_resolution` is
the one refinement measured to make it worse.
"""

import warnings

import numpy as np
import pytest

import softcad as sc
from softcad.materials import Material
from softcad.materials import field as mfield
from softcad.sim.tetmesh import tetrahedralize
from softcad.sim.tier2 import (
    MEASURED_VOLUME_CONCENTRATION,
    MESH_GRADING_WARN,
    QUALITY_RATIO_ACCURACY,
    SURFACE_GEOMETRY_FIDELITY,
    SURFACE_REFINEMENT_PAIR,
    conforming_tetmesh,
    volume_concentration,
)

#: The reference cantilever: 12 (x) x 20 (y) x 80 (z), loaded in +x.
EXACT_VOLUME = 12.0 * 20.0 * 80.0


def _beam():
    return sc.box((12, 20, 80), center=(0, 0, 40)).with_material(
        mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    )


class TestTheGeometricExplanationIsRefuted:
    """The hypothesis 2.62 wrote into the module, and its arithmetic."""

    def test_the_geometry_converges_toward_the_exact_box(self):
        """If the coarse surface were a different, thinner solid, its volume
        and second moment would not both march toward exact."""
        by_resolution = sorted(SURFACE_GEOMETRY_FIDELITY.items())
        volumes = [v for _, (v, _) in by_resolution]
        moments = [i for _, (_, i) in by_resolution]
        assert volumes == sorted(volumes), volumes
        assert moments == sorted(moments), moments
        assert all(v < 1.0 for v in volumes)

    def test_it_predicts_the_wrong_sign(self):
        """Geometry says the finer mesh is stiffer — a *smaller* deflection
        fraction — which is a correction to the effect, not its cause."""
        i32 = SURFACE_GEOMETRY_FIDELITY[32][1]
        i48 = SURFACE_GEOMETRY_FIDELITY[48][1]
        assert i48 > i32, "the finer mesh has the larger second moment"

    def test_it_explains_under_a_tenth_of_the_measured_gap(self):
        """1.0059 predicted against 1.0661 measured."""
        (_, _, coarse), (_, _, fine) = SURFACE_REFINEMENT_PAIR
        measured = coarse / fine
        predicted = SURFACE_GEOMETRY_FIDELITY[48][1] / SURFACE_GEOMETRY_FIDELITY[32][1]

        assert measured == pytest.approx(1.066, abs=0.002)
        assert predicted == pytest.approx(1.006, abs=0.002)
        assert (predicted - 1) / (measured - 1) < 0.15


class TestTheGradingExplanationHolds:
    def test_the_mesh_gets_more_skewed_as_the_surface_refines(self):
        by_resolution = sorted(MEASURED_VOLUME_CONCENTRATION.items())
        concentrations = [c for _, c in by_resolution]
        assert concentrations == sorted(concentrations, reverse=True), concentrations

    def test_refilling_the_interior_recovers_the_accuracy(self):
        """The cross-check that makes this a cause rather than a correlation.

        `QUALITY_RATIO_ACCURACY[1.4]` is the same sr48 surface with a tighter
        radius-edge bound, so the extra elements go into the *interior*. It
        reads 0.619 against sr32's 0.6213 — recovered, at 3x the elements of
        the sr32 mesh and 1.6x the sr48 one.
        """
        _, _, refilled = QUALITY_RATIO_ACCURACY[1.4]
        _, _, starved = QUALITY_RATIO_ACCURACY[1.8]
        coarse_but_even = SURFACE_REFINEMENT_PAIR[0][2]

        assert starved == pytest.approx(0.583, abs=0.002)
        assert refilled == pytest.approx(coarse_but_even, abs=0.005)
        assert refilled > starved

    def test_more_elements_did_not_mean_a_better_answer(self):
        """The headline, and the reason element count is not a quality metric
        for this tier."""
        (_, coarse_n, coarse_f), (_, fine_n, fine_f) = SURFACE_REFINEMENT_PAIR
        assert fine_n > 1.8 * coarse_n
        assert fine_f < coarse_f


@pytest.mark.slow
class TestTheMetricMeasuresWhatItClaims:
    def test_a_uniform_mesh_scores_about_a_half(self):
        """The control. Without this the metric could be returning anything
        small and the warning would fire on every mesh."""
        grid = tetrahedralize(_beam(), resolution=10)
        assert volume_concentration(grid.vertices, grid.tets) == pytest.approx(0.5, abs=0.05)

    @pytest.mark.parametrize("surface_resolution", sorted(MEASURED_VOLUME_CONCENTRATION))
    def test_it_reproduces_the_recorded_concentration(self, surface_resolution):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mesh = conforming_tetmesh(_beam(), surface_resolution=surface_resolution,
                                      target_elements=500, quality=True)
        measured = volume_concentration(mesh.vertices, mesh.tets)
        assert measured == pytest.approx(
            MEASURED_VOLUME_CONCENTRATION[surface_resolution], abs=0.002)

    def test_the_finer_surface_warns_and_the_coarser_does_not(self):
        """The threshold sits between the two measured meshes on purpose."""
        def _grading_warnings(surface_resolution):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                conforming_tetmesh(_beam(), surface_resolution=surface_resolution,
                                   target_elements=500, quality=True)
            return [str(w.message) for w in caught if "largest" in str(w.message)]

        assert not _grading_warnings(32)
        assert _grading_warnings(48)

    def test_the_warning_says_to_tighten_the_ratio_instead(self):
        """A warning that names no way out trains people to ignore it."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            conforming_tetmesh(_beam(), surface_resolution=64,
                               target_elements=500, quality=True)
        grading = next(str(w.message) for w in caught if "largest" in str(w.message))
        assert "quality_ratio" in grading
        assert "surface_resolution" in grading
        assert "two parts" in grading, "the metric's own limit must travel with it"


class TestTheThresholdIsWhereTheMeasurementsPutIt:
    def test_it_separates_the_two_measured_meshes(self):
        assert MEASURED_VOLUME_CONCENTRATION[48] < MESH_GRADING_WARN
        assert MEASURED_VOLUME_CONCENTRATION[32] > MESH_GRADING_WARN

    def test_an_empty_mesh_does_not_raise(self):
        """The warning path must not be the thing that crashes a solve."""
        assert volume_concentration(np.zeros((0, 3)), np.zeros((0, 4), dtype=int)) == 0.0
