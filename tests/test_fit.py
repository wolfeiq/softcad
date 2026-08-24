"""Fitting a hyperelastic law to measured test data.

The preset library carries datasheet moduli, which describe silicone at
*small* strain. These parts run past 100% strain where the curve's shape
dominates and a single modulus says almost nothing — Ecoflex 00-30's quoted
68.9 kPa is a tangent at the origin.
"""

import numpy as np
import pytest

from softcad.materials.fit import (
    MAX_RELATIVE_RESIDUAL,
    MIN_USEFUL_STRETCH,
    fit_uniaxial,
    uniaxial_stress,
)

TRUE = {"C10": 17000.0, "C20": -600.0, "C30": 90.0}


def _curve(stretch_max=3.0, n=60, noise=0.0, seed=0, coeffs=None):
    L = np.linspace(1.02, stretch_max, n)
    s = uniaxial_stress("yeoh", coeffs or TRUE, L)
    if noise:
        s = s + np.random.default_rng(seed).normal(0, noise * np.abs(s).max(), s.shape)
    return L, s


def test_recovers_known_coefficients_exactly():
    """Both laws are linear in their coefficients once the stretch terms are
    evaluated, so this is one least-squares solve — no starting guess to get
    wrong, no local minimum to fall into."""
    L, s = _curve()
    fit = fit_uniaxial(L, s, model="yeoh")

    for key, value in TRUE.items():
        assert fit.coeffs[key] == pytest.approx(value, rel=1e-9)
    assert fit.relative_residual < 1e-9
    assert fit.is_trustworthy


def test_youngs_modulus_uses_six_c10_not_two():
    """E = 2G(1+nu) with G = 2*C10 and nu = 0.5 gives E = 6*C10. Using 2*C10
    would report a third of the true stiffness while looking entirely
    reasonable — the kind of factor that survives review."""
    L, s = _curve()
    fit = fit_uniaxial(L, s, model="yeoh")
    assert fit.youngs_modulus == pytest.approx(6.0 * TRUE["C10"], rel=1e-9)


def test_a_law_that_cannot_follow_the_curve_is_rejected():
    """The threshold is set from measurement, not taste. Neo-Hookean fitting
    a Yeoh curve lands at 0.095 relative residual, so a 0.10 threshold would
    have passed the wrong model — which is the failure that matters."""
    L, s = _curve()
    wrong = fit_uniaxial(L, s, model="neo_hookean")

    assert wrong.relative_residual > MAX_RELATIVE_RESIDUAL
    assert not wrong.is_trustworthy
    # while the right law on the same data is essentially exact
    assert fit_uniaxial(L, s, model="yeoh").is_trustworthy


def test_a_good_residual_does_not_mean_good_coefficients():
    """The finding that made `uncertainty` necessary.

    With 2% measurement noise the Yeoh fit reproduces the curve to 3% while
    C20 is 44% wrong and C30 25% wrong — the higher-order terms are nearly
    collinear over any finite stretch range. The *curve* is the result; the
    individual coefficients often are not, and quoting C20 as a measured
    material property would be wrong.
    """
    L, s = _curve(noise=0.02)
    fit = fit_uniaxial(L, s, model="yeoh")

    assert fit.relative_residual < MAX_RELATIVE_RESIDUAL      # curve reproduced
    assert fit.is_trustworthy

    determined = fit.well_determined
    assert determined["C10"]                                   # ... but only C10
    assert not determined["C20"]
    assert not determined["C30"]

    # and the uncertainty really does bracket how wrong they are
    assert abs(fit.coeffs["C20"] - TRUE["C20"]) > fit.uncertainty["C20"]


def test_small_strain_data_cannot_determine_the_curve_shape():
    """Every hyperelastic law is linear near the origin, so fitting
    small-strain data alone is fitting one number and inventing the rest.
    The residual looks perfect, which is exactly why it cannot be the only
    check."""
    L, s = _curve(stretch_max=1.15, n=30)
    fit = fit_uniaxial(L, s, model="yeoh")

    assert fit.relative_residual < 1e-9        # fits beautifully ...
    assert fit.max_stretch < MIN_USEFUL_STRETCH
    assert not fit.is_trustworthy              # ... and must still be refused


def test_fit_rejects_malformed_input():
    L, s = _curve(n=10)
    with pytest.raises(ValueError, match="match in length"):
        fit_uniaxial(L, s[:5])
    with pytest.raises(ValueError, match="positive"):
        fit_uniaxial([-1.0, 1.5, 2.0], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="unsupported model"):
        fit_uniaxial(L, s, model="ogden")
    with pytest.raises(ValueError, match="at least that many"):
        fit_uniaxial([1.5, 2.0], [1.0, 2.0], model="yeoh")


def test_neo_hookean_recovers_its_own_curve():
    """A sanity check in the other direction: the simpler law must fit data
    generated from itself, or the design matrix is wrong."""
    L = np.linspace(1.02, 2.5, 40)
    s = uniaxial_stress("neo_hookean", {"C10": 12000.0}, L)
    fit = fit_uniaxial(L, s, model="neo_hookean")

    assert fit.coeffs["C10"] == pytest.approx(12000.0, rel=1e-9)
    assert fit.is_trustworthy
    assert fit.well_determined["C10"]
