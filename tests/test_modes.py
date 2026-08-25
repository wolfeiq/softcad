"""Biaxial and planar data — and what uniaxial-only fitting hides.

`fit.py` fitted uniaxial pulls only, while a pressurised chamber wall is a
membrane. These pin the other two modes, and the measured cost of not
having them.
"""

import warnings

import numpy as np
import pytest

from softcad.materials.fit import (
    DEFORMATION_MODES,
    MAX_RELATIVE_RESIDUAL,
    UNIAXIAL_EXTRAPOLATION_ERROR,
    fit_modes,
    fit_uniaxial,
    material_from_fit,
    stress,
)

# A three-term Ogden standing in for real rubber. Truth is deliberately NOT
# the law being fitted: fitting a law to data generated from itself recovers
# it exactly in every mode and would prove nothing about extrapolation.
RUBBER = {"mu1": 1.2e5, "alpha1": 1.3, "mu2": 2.0e3, "alpha2": 5.0,
          "mu3": -8.0e3, "alpha3": -2.0}
L_UNI = np.linspace(1.05, 3.0, 30)
L_BI = np.linspace(1.05, 2.2, 25)
L_PL = np.linspace(1.05, 2.5, 25)
COMPARE = np.linspace(1.05, 2.2, 20)


def _err(coeffs, mode):
    truth = stress("ogden", RUBBER, COMPARE, mode)
    predicted = stress("yeoh", coeffs, COMPARE, mode)
    return float(np.mean(np.abs(predicted - truth) / np.abs(truth)))


@pytest.mark.parametrize("mode", DEFORMATION_MODES)
def test_every_law_agrees_at_its_common_special_case(mode):
    """Ogden with one term at `alpha=2`, neo-Hookean with `C10`, and Yeoh
    with the higher terms zeroed are the same material. Three laws, three
    modes, nine independent closed forms — they must coincide exactly."""
    stretch = np.linspace(1.05, 2.5, 20)
    c10 = 2.5e4
    neo = stress("neo_hookean", {"C10": c10}, stretch, mode)
    ogden = stress("ogden", {"mu1": 2 * c10, "alpha1": 2.0}, stretch, mode)
    yeoh = stress("yeoh", {"C10": c10, "C20": 0.0, "C30": 0.0}, stretch, mode)

    assert np.allclose(ogden, neo, rtol=1e-12)
    assert np.allclose(yeoh, neo, rtol=1e-12)


def test_the_modes_are_distinct():
    """A guard against the modes being wired to the same expression: at a
    given stretch a membrane carries more stress than a pull."""
    stretch = np.array([2.0])
    coeffs = {"C10": 2.5e4}
    uni = float(stress("neo_hookean", coeffs, stretch, "uniaxial")[0])
    planar = float(stress("neo_hookean", coeffs, stretch, "planar")[0])
    biaxial = float(stress("neo_hookean", coeffs, stretch, "equibiaxial")[0])
    assert uni < planar < biaxial


def test_a_uniaxial_fit_predicts_the_membrane_mode_badly():
    """The measured cost of uniaxial-only data. It passes every other check
    in the module while being 16% wrong where it matters."""
    fit = fit_uniaxial(L_UNI, stress("ogden", RUBBER, L_UNI, "uniaxial"), model="yeoh")

    assert fit.relative_residual < 0.01        # looks excellent
    assert fit.is_trustworthy                  # and passes

    assert _err(fit.coeffs, "uniaxial") == pytest.approx(0.017, abs=0.005)
    assert _err(fit.coeffs, "planar") == pytest.approx(0.061, abs=0.01)
    assert _err(fit.coeffs, "equibiaxial") == pytest.approx(0.162, abs=0.02)
    # the ordering is the point: worst in the mode a PneuNet runs in
    assert _err(fit.coeffs, "equibiaxial") > 5 * _err(fit.coeffs, "uniaxial")


def test_the_recorded_extrapolation_errors_match_what_is_measured():
    fit = fit_uniaxial(L_UNI, stress("ogden", RUBBER, L_UNI, "uniaxial"), model="yeoh")
    for mode, expected in UNIAXIAL_EXTRAPOLATION_ERROR.items():
        assert _err(fit.coeffs, mode) == pytest.approx(expected, abs=0.02)


def test_multi_mode_fitting_recovers_an_adequate_law_exactly():
    """The control, and it is what makes the next test meaningful: when the
    law *can* span the modes, fitting across them is exact and stays one
    least-squares solve."""
    truth = {"C10": 4.0e4, "C20": -1.5e3, "C30": 4.0e2}
    fit = fit_modes({
        "uniaxial": (L_UNI, stress("yeoh", truth, L_UNI, "uniaxial")),
        "equibiaxial": (L_BI, stress("yeoh", truth, L_BI, "equibiaxial")),
    }, model="yeoh")

    assert fit.relative_residual < 1e-9
    assert fit.is_trustworthy
    for key, value in truth.items():
        assert fit.coeffs[key] == pytest.approx(value, rel=1e-6)


def test_multi_mode_data_exposes_a_law_that_single_mode_data_hid():
    """The finding.

    The same Yeoh law against the same rubber: fitted to uniaxial alone it
    reports a relative residual of 0.006 and `is_trustworthy` True. Fitted
    to uniaxial *and* equibiaxial it reports 0.09 and False — because a
    three-parameter Yeoh cannot satisfy both modes at once, which the
    single-mode data had no way to reveal.

    So the value of biaxial data is not a better fit. It is finding out that
    the law is not good enough — and at the same magnitude of residual
    (0.095) that set `MAX_RELATIVE_RESIDUAL` for a neo-Hookean fit to a Yeoh
    curve.
    """
    single = fit_uniaxial(L_UNI, stress("ogden", RUBBER, L_UNI, "uniaxial"),
                          model="yeoh")
    both = fit_modes({
        "uniaxial": (L_UNI, stress("ogden", RUBBER, L_UNI, "uniaxial")),
        "equibiaxial": (L_BI, stress("ogden", RUBBER, L_BI, "equibiaxial")),
    }, model="yeoh")

    assert single.is_trustworthy
    assert single.relative_residual < MAX_RELATIVE_RESIDUAL
    assert not both.is_trustworthy
    assert both.relative_residual > MAX_RELATIVE_RESIDUAL

    # the membrane mode does improve, but the error is redistributed rather
    # than removed — uniaxial gets worse in exchange
    assert _err(both.coeffs, "equibiaxial") < _err(single.coeffs, "equibiaxial")
    assert _err(both.coeffs, "uniaxial") > _err(single.coeffs, "uniaxial")


def test_covers_reports_which_modes_were_actually_fitted():
    fit = fit_modes({
        "uniaxial": (L_UNI, stress("ogden", RUBBER, L_UNI, "uniaxial")),
        "planar": (L_PL, stress("ogden", RUBBER, L_PL, "planar")),
    }, model="yeoh")
    assert fit.covers("uniaxial") and fit.covers("planar")
    assert not fit.covers("equibiaxial")
    with pytest.raises(ValueError, match="unknown mode"):
        fit.covers("torsion")

    plain = fit_uniaxial(L_UNI, stress("ogden", RUBBER, L_UNI, "uniaxial"))
    assert plain.modes == ("uniaxial",)


def test_building_a_material_from_uniaxial_only_data_warns():
    """Not a refusal — uniaxial-only is the common case and still useful —
    but a pressurised part is a membrane and the caller should know the
    number attached to that."""
    uniaxial = fit_uniaxial(L_UNI, stress("ogden", RUBBER, L_UNI, "uniaxial"),
                            model="yeoh")
    with pytest.warns(RuntimeWarning, match="equibiaxial"):
        material_from_fit(uniaxial, name="x", strict=False)

    truth = {"C10": 4.0e4, "C20": -1.5e3, "C30": 4.0e2}
    covered = fit_modes({
        "uniaxial": (L_UNI, stress("yeoh", truth, L_UNI, "uniaxial")),
        "equibiaxial": (L_BI, stress("yeoh", truth, L_BI, "equibiaxial")),
    }, model="yeoh")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        material_from_fit(covered, name="x", strict=False)


def test_fit_modes_rejects_what_it_cannot_do():
    data = {"uniaxial": (L_UNI, stress("ogden", RUBBER, L_UNI, "uniaxial"))}
    # 'ogden' was rejected here when fit_modes was linear-only; it now routes
    # to the restart search instead, so the refusal is for laws with no path
    with pytest.raises(ValueError, match="unsupported model"):
        fit_modes(data, model="mooney_rivlin")
    with pytest.raises(ValueError, match="at least one mode"):
        fit_modes({}, model="yeoh")
    with pytest.raises(ValueError, match="unknown mode"):
        fit_modes({"torsion": (L_UNI, L_UNI)}, model="yeoh")
    with pytest.raises(ValueError, match="must match in length"):
        fit_modes({"uniaxial": (L_UNI, L_UNI[:-1])}, model="yeoh")


def test_unknown_mode_is_refused_by_stress():
    with pytest.raises(ValueError, match="unknown mode"):
        stress("yeoh", {"C10": 1.0, "C20": 0.0, "C30": 0.0}, np.array([1.5]), "torsion")
    with pytest.raises(ValueError, match="unknown mode"):
        stress("ogden", {"mu1": 1.0, "alpha1": 2.0}, np.array([1.5]), "torsion")
