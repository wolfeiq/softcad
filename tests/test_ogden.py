"""Ogden fitting — where the residual stops certifying the answer.

Neo-Hookean and Yeoh are linear in their coefficients, so each is one
least-squares solve with one minimum and the residual settles it. Ogden is
not, and that difference is the whole content of these tests: a nonlinear
search has local minima, and on this problem they all sit comfortably inside
the residual threshold while carrying wrong coefficients.
"""

import numpy as np
import pytest

from softcad.materials.fit import (
    MAX_RELATIVE_RESIDUAL,
    MIN_START_AGREEMENT,
    OGDEN_ALPHA_BOUNDS,
    OGDEN_REDUNDANT_FRACTION,
    fit_ogden,
    fit_uniaxial,
    uniaxial_stress,
)

TWO_TERM = {"mu1": 6.0e3, "alpha1": 4.2, "mu2": 2.4e4, "alpha2": 1.6}
STRETCH = np.linspace(1.02, 3.0, 40)


def _clean():
    return STRETCH, uniaxial_stress("ogden", TWO_TERM, STRETCH)


# Each Ogden fit runs 24 restarts and costs ~11s, and several of these tests
# want the *same* fit. Sharing it keeps the fast tier fast without changing
# what is measured -- the alternative, cutting `starts`, would change the
# very landscape sampling these tests are about.
@pytest.fixture(scope="module")
def clean_fit():
    stretch, stress = _clean()
    return fit_ogden(stretch, stress, terms=2, starts=24)


@pytest.fixture(scope="module")
def noisy_fit():
    stretch, stress = _clean()
    rng = np.random.default_rng(3)
    return fit_ogden(stretch, stress * (1.0 + 0.02 * rng.normal(size=len(stress))),
                     terms=2)


def test_recovers_known_coefficients_from_clean_data(clean_fit):
    fit = clean_fit
    assert fit.relative_residual < 1e-9
    assert fit.coeffs["mu1"] == pytest.approx(6.0e3, rel=1e-4)
    assert fit.coeffs["alpha1"] == pytest.approx(4.2, rel=1e-4)
    assert fit.coeffs["mu2"] == pytest.approx(2.4e4, rel=1e-4)
    assert fit.coeffs["alpha2"] == pytest.approx(1.6, rel=1e-4)
    assert fit.is_trustworthy


def test_terms_come_back_ordered_so_a_fit_is_reproducible(clean_fit):
    """The optimiser's term order is arbitrary, so it is sorted by descending
    alpha. Without that, two runs of the same fit disagree on which
    coefficient is which."""
    assert clean_fit.coeffs["alpha1"] > clean_fit.coeffs["alpha2"]


def test_ogden_agrees_with_the_neo_hookean_path_at_alpha_two():
    """A cross-check between two independently written code paths.

    Neo-Hookean is Ogden with a single term at `alpha = 2`, so fitting the
    same neo-Hookean curve both ways must give `alpha = 2`, `mu = 2*C10`,
    and the *same* Young's modulus — `E = 1.5*sum(mu*alpha)` on one side
    against `E = 6*C10` on the other. Those two expressions share no code.
    """
    stretch = np.linspace(1.05, 2.5, 30)
    stress = uniaxial_stress("neo_hookean", {"C10": 2.5e4}, stretch)

    ogden = fit_ogden(stretch, stress, terms=1)
    neo = fit_uniaxial(stretch, stress, model="neo_hookean")

    assert ogden.coeffs["alpha1"] == pytest.approx(2.0, rel=1e-5)
    assert ogden.coeffs["mu1"] == pytest.approx(2.0 * 2.5e4, rel=1e-5)
    assert ogden.youngs_modulus == pytest.approx(neo.youngs_modulus, rel=1e-6)


def test_a_local_minimum_passes_the_residual_guard():
    """The reason `MIN_START_AGREEMENT` exists.

    These coefficients are an actual local minimum found by a random restart
    on this exact data. Its relative residual is 0.0143 — inside
    `MAX_RELATIVE_RESIDUAL` — while `mu` reads [14778, 346] against a true
    [6000, 24000]. For a linear fit the residual certifies the answer. Here
    it does not, and nothing about the curve looks wrong.
    """
    stretch, stress = _clean()
    local_minimum = {"mu1": 14778.0, "alpha1": 3.541,
                     "mu2": 346.3, "alpha2": 1.744}
    predicted = uniaxial_stress("ogden", local_minimum, stretch)

    relative = float(np.sqrt(np.mean((predicted - stress) ** 2))
                     / np.sqrt(np.mean(stress ** 2)))

    assert relative < MAX_RELATIVE_RESIDUAL          # passes the guard
    assert local_minimum["mu1"] / TWO_TERM["mu1"] > 2.0       # and is wrong
    assert local_minimum["mu2"] / TWO_TERM["mu2"] < 0.05


def test_the_landscape_really_does_have_local_minima(clean_fit):
    """Not all restarts agree even on clean, exactly-representable data —
    which is why a single-start Ogden fit is a coin flip."""
    assert clean_fit.start_agreement < 1.0           # some starts miss it
    assert clean_fit.start_agreement >= MIN_START_AGREEMENT


def test_noise_leaves_the_curve_and_destroys_the_coefficients(noisy_fit):
    """The recurring lesson, and `well_determined` is what carries it.

    With 2% noise the curve is reproduced to 2.1%, the restarts agree, and
    nothing is degenerate or at a bound — so `is_trustworthy` is True. The
    coefficients are nonetheless `mu = [10400, -6001]` against a true
    `[6000, 24000]`, and `well_determined` marks three of four as
    undetermined.

    This test previously asserted `at_bounds` and `not is_trustworthy`.
    That held only because the search could not reach negative exponents and
    pinned itself on the lower bound — an accidental guard, removed when the
    negative branch was allowed. The curve/coefficient distinction was
    always the real one.
    """
    fit = noisy_fit
    assert fit.relative_residual < MAX_RELATIVE_RESIDUAL   # curve is fine
    determined = fit.well_determined
    assert sum(determined.values()) <= 1                   # coefficients are not
    assert not determined["mu1"] and not determined["mu2"]


def test_alpha_bounds_are_on_magnitude_and_keep_the_fit_off_the_singularity():
    """`OGDEN_ALPHA_BOUNDS` bounds |alpha|, since the sign is free.

    The lower bound is a singularity guard: the strain energy carries
    `mu/alpha`, so `alpha = 0` is infinite energy while the *stress* stays
    finite there and the optimiser will happily walk in. Measured with a
    plain two-sided box: `alpha2 = 0.0000` with `mu2 = 5.9e10`.
    """
    lo, hi = OGDEN_ALPHA_BOUNDS
    assert 0.0 < lo < hi

    stretch = np.linspace(1.02, 3.0, 40)
    fit = fit_ogden(stretch, uniaxial_stress("ogden", TWO_TERM, stretch), terms=2)
    for key, value in fit.coeffs.items():
        if key.startswith("alpha"):
            assert lo <= abs(value) <= hi
        else:
            index = key.replace("mu", "")
            # Drucker stability: mu and alpha share a sign per term
            assert value * fit.coeffs[f"alpha{index}"] > 0


def test_a_redundant_term_is_refused():
    """Fitting single-term data with two terms drives `mu2` to zero, which
    is correct for the curve and leaves `alpha2` meaning nothing — any value
    predicts the same stress. Reported rather than quoted."""
    stretch = np.linspace(1.05, 2.8, 35)
    stress = uniaxial_stress("ogden", {"mu1": 4.0e4, "alpha1": 2.6}, stretch)

    over = fit_ogden(stretch, stress, terms=2)
    assert over.relative_residual < 1e-9            # fits perfectly
    assert over.redundant_terms
    assert not over.is_trustworthy

    exact = fit_ogden(stretch, stress, terms=1)
    assert exact.coeffs["mu1"] == pytest.approx(4.0e4, rel=1e-4)
    assert exact.coeffs["alpha1"] == pytest.approx(2.6, rel=1e-4)
    assert exact.is_trustworthy


def test_youngs_modulus_is_one_and_a_half_sum_mu_alpha(clean_fit):
    """`2G = sum(mu*alpha)` and `E = 3G` for an incompressible solid."""
    fit = clean_fit
    expected = 1.5 * (6.0e3 * 4.2 + 2.4e4 * 1.6)
    assert fit.youngs_modulus == pytest.approx(expected, rel=1e-4)


def test_small_strain_data_is_refused_like_the_other_laws():
    stretch = np.linspace(1.001, 1.1, 20)
    stress = uniaxial_stress("ogden", TWO_TERM, stretch)
    fit = fit_ogden(stretch, stress, terms=1)
    assert fit.max_stretch < 1.3
    assert not fit.is_trustworthy


def test_uniaxial_stress_round_trips_through_the_ogden_form(clean_fit):
    stretch, stress = _clean()
    assert np.allclose(uniaxial_stress("ogden", clean_fit.coeffs, stretch), stress,
                       rtol=1e-6)


def test_rejects_malformed_input():
    stretch, stress = _clean()
    with pytest.raises(ValueError, match="at least one term"):
        fit_ogden(stretch, stress, terms=0)
    with pytest.raises(ValueError, match="must match in length"):
        fit_ogden(stretch, stress[:-1], terms=2)
    with pytest.raises(ValueError, match="must be positive"):
        fit_ogden(-stretch, stress, terms=2)
    with pytest.raises(ValueError, match="at least that many points"):
        fit_ogden(stretch[:3], stress[:3], terms=2)


def test_the_thresholds_are_where_they_are_documented():
    assert MIN_START_AGREEMENT == 0.25
    assert OGDEN_REDUNDANT_FRACTION == 1e-3
    assert OGDEN_ALPHA_BOUNDS == (0.1, 10.0)


def test_an_ogden_fit_now_reaches_the_solver(clean_fit):
    """This refusal existed for one fire and is now lifted.

    Tier 2 had no Ogden energy, and its unknown-model branch fell back to
    neo-Hookean *silently* — carrying the same E, so it agreed to 4.7% at
    stretch 1.2 and was 2.66x off at stretch 3.0. Rather than keep refusing,
    the energy was implemented (`tier2._ogden_energy`), so a fitted Ogden
    law now reaches the solver as itself.
    """
    from softcad.materials.fit import material_from_fit

    material = material_from_fit(clean_fit, name="fitted")
    assert material.model == "ogden"
    assert material.coeffs["mu1"] == pytest.approx(clean_fit.coeffs["mu1"])
    assert material.E == pytest.approx(clean_fit.youngs_modulus)


def test_the_fallback_that_made_the_refusal_necessary_is_still_real():
    """Kept because it is why the energy had to be written rather than the
    model quietly downgraded: an unrecognised law still falls back to
    neo-Hookean, and that fallback carries the same E so it agrees where
    nothing is at stake and diverges where it matters."""
    youngs = 1.5 * (6.0e3 * 4.2 + 2.4e4 * 1.6)
    fallback_c10 = (youngs / 3.0) / 2.0
    stretch = np.array([1.2, 3.0])

    ogden = uniaxial_stress("ogden", TWO_TERM, stretch)
    neo = uniaxial_stress("neo_hookean", {"C10": fallback_c10}, stretch)

    assert ogden[0] / neo[0] == pytest.approx(1.047, abs=0.01)   # agrees small
    assert ogden[1] / neo[1] == pytest.approx(2.663, abs=0.02)   # not large
