"""Residual-based coefficient diagnostics retain their stress dimensions."""

import numpy as np
import pytest

from softcad.materials.fit import fit_modes


def test_one_mode_one_coefficient_sigma_matches_scalar_regression():
    stretch = np.array([1.05, 1.2, 1.4, 1.6, 1.8, 2.0])
    basis = 2 * (stretch - stretch ** -2)
    measured = 17000 * basis + np.array([30, -120, 90, 160, -80, 50])
    coefficient = float(np.dot(basis, measured) / np.dot(basis, basis))
    residuals = measured - coefficient * basis
    expected_sigma = np.sqrt(np.dot(residuals, residuals) / (len(stretch) - 1)
                             / np.dot(basis, basis))
    fit = fit_modes({"uniaxial": (stretch, measured)}, model="neo_hookean")
    assert fit.coeffs["C10"] == pytest.approx(coefficient)
    assert fit.uncertainty["C10"] == pytest.approx(expected_sigma)


@pytest.mark.parametrize("model", ["neo_hookean", "yeoh"])
def test_stress_scaling_changes_sigma_linearly_and_preserves_identifiability(model):
    stretch = np.linspace(1.05, 2.5, 20)
    basis = 2 * (stretch - stretch ** -2)
    invariant = stretch ** 2 + 2 / stretch - 3
    measured = basis * (17000 + 400 * invariant + 30 * invariant ** 2)
    measured += 25 * np.sin(np.arange(len(stretch)))
    original = fit_modes({"uniaxial": (stretch, measured)}, model=model)
    for factor in (0.001, 1000):
        scaled = fit_modes({"uniaxial": (stretch, factor * measured)}, model=model)
        for key in original.coeffs:
            assert scaled.coeffs[key] == pytest.approx(factor * original.coeffs[key], rel=1e-8)
            assert scaled.uncertainty[key] == pytest.approx(factor * original.uncertainty[key], rel=1e-8)
        assert scaled.residual == pytest.approx(factor * original.residual, rel=1e-8)
        assert scaled.relative_residual == pytest.approx(original.relative_residual, rel=1e-8)
        assert scaled.well_determined == original.well_determined
