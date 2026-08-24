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


def test_material_from_fit_carries_the_law_into_a_material():
    """The step that makes fitting worth doing. Without it a fit is a number
    on a screen and every solve still runs on a datasheet modulus."""
    from softcad.materials.fit import material_from_fit

    L, s = _curve()
    material = material_from_fit(fit_uniaxial(L, s), name="measured")

    assert material.model == "yeoh"
    assert material.coeffs["C10"] == pytest.approx(TRUE["C10"], rel=1e-9)
    assert material.E == pytest.approx(6.0 * TRUE["C10"], rel=1e-9)
    # a real silicone's nu, not the solver's working cap of 0.45 -- baking a
    # tier's conditioning workaround into material data would hide that trade
    assert material.nu == pytest.approx(0.499)


def test_material_from_fit_refuses_an_untrustworthy_fit():
    """The resulting Material would be indistinguishable from a good one
    downstream, so the refusal has to happen here or not at all."""
    from softcad.materials.fit import material_from_fit

    L, s = _curve(stretch_max=1.15, n=30)
    weak = fit_uniaxial(L, s)

    with pytest.raises(ValueError, match="untrustworthy fit"):
        material_from_fit(weak, name="small strain only")
    # and the override exists, because sometimes you know what you are doing
    assert material_from_fit(weak, name="anyway", strict=False).model == "yeoh"


@pytest.mark.slow
def test_a_fitted_material_reproduces_its_own_curve_in_a_solve():
    """The closed loop: measured data -> fit -> Material -> solve -> curve.

    Two measurement traps had to be removed before this meant anything, and
    both were mine. Dividing by the *nominal* 20mm cross-section rather than
    the stair-stepped mesh's real 20.73mm overstated stress by 7%; dividing
    by the full span rather than the free gauge between the clamped and
    loaded slabs overstated it by a further 20%. Together they made the loop
    look 64% out when the solver's own error is far smaller.

    What remains is 18-28%, drifting upward with load — consistent with
    volumetric locking in linear tets at nu=0.499, which is a documented
    weakness of this tier rather than a fault in the fit.

    The stronger claim is the *shape*: the ratio varies by under 10% of
    itself across a 13x force sweep, so the solve follows the fitted curve
    rather than matching it at one point by coincidence.
    """
    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.fit import material_from_fit
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.tier2 import solve_static

    size = 20.0
    L, s = _curve()
    material = material_from_fit(fit_uniaxial(L, s), name="measured")
    cube = sc.box((size, size, size)).with_material(mfield.uniform(material))
    mesh = tetrahedralize(cube, resolution=6)

    v = mesh.vertices
    width_x = v[:, 0].max() - v[:, 0].min()
    width_y = v[:, 1].max() - v[:, 1].min()
    area = width_x * width_y * 1e-6                 # the mesh's area, not the nominal one
    clamp, load = -size / 2 + 2, size / 2 - 2
    gauge = load - clamp                            # the part that actually stretches

    ratios = []
    for force in (2.0, 14.0, 26.0):
        bcs = [
            FixedSupport(Selector("half_space", {"axis": "z", "value": clamp, "side": "below"})),
            AppliedLoad(Selector("half_space", {"axis": "z", "value": load, "side": "above"}),
                        force=(0, 0, force)),
        ]
        result = solve_static(mesh, bcs, model="yeoh", coeffs=material.coeffs,
                              poisson_override=0.499, max_iterations=200)
        z, d = v[:, 2], result.displacement[:, 2]
        stretch = 1.0 + (d[z > load].mean() - d[z < clamp].mean()) / gauge
        predicted = float(uniaxial_stress("yeoh", material.coeffs, np.array([stretch]))[0])
        ratios.append((force / area) / predicted)

    ratios = np.array(ratios)
    # the loop closes to within the tier's known volumetric-locking error
    assert np.all(ratios > 1.0) and np.all(ratios < 1.45), f"ratios {ratios}"
    # and the *shape* is followed: the ratio barely moves across a 13x sweep
    assert ratios.max() / ratios.min() < 1.15, f"ratio drifted: {ratios}"


@pytest.mark.slow
def test_quadratic_elements_close_the_loop_almost_exactly():
    """The residual in the P1 closed loop was volumetric locking, and this
    is the test that proves it rather than asserting it.

    Same mesh, same material, same loads — only the element order differs,
    so any difference is attributable:

        force    P1 ratio    P2 ratio
         2.0 N      1.175       1.004
        14.0 N      1.259       1.026
        26.0 N      1.275       1.025

    P2 closes to within 2.6%, and its ratio is **flat** (2.2% spread across a
    13x force range) where P1's drifts from 1.175 to 1.275. Flat is the
    stronger claim: the solve follows the fitted curve's shape rather than
    crossing it at one point.

    The improvement also grows with load, which is what locking predicts —
    it worsens with strain, so removing it should help more at higher force,
    not less. A fix that helped uniformly would suggest a constant scaling
    error instead.
    """
    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.fit import material_from_fit
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.p2 import solve_static_p2
    from softcad.sim.tetmesh import tetrahedralize

    size = 20.0
    L, s = _curve()
    material = material_from_fit(fit_uniaxial(L, s), name="measured")
    cube = sc.box((size, size, size)).with_material(mfield.uniform(material))
    mesh = tetrahedralize(cube, resolution=6)

    v = mesh.vertices
    area = (v[:, 0].max() - v[:, 0].min()) * (v[:, 1].max() - v[:, 1].min()) * 1e-6
    clamp, load = -size / 2 + 2, size / 2 - 2
    gauge = load - clamp

    ratios = []
    for force in (2.0, 14.0, 26.0):
        bcs = [
            FixedSupport(Selector("half_space", {"axis": "z", "value": clamp, "side": "below"})),
            AppliedLoad(Selector("half_space", {"axis": "z", "value": load, "side": "above"}),
                        force=(0, 0, force)),
        ]
        result = solve_static_p2(mesh, bcs, model="yeoh", coeffs=material.coeffs,
                                 poisson_override=0.499, max_iterations=200)
        z, d = v[:, 2], result.displacement[:, 2]
        stretch = 1.0 + (d[z > load].mean() - d[z < clamp].mean()) / gauge
        predicted = float(uniaxial_stress("yeoh", material.coeffs, np.array([stretch]))[0])
        ratios.append((force / area) / predicted)

    ratios = np.array(ratios)
    assert np.all(np.abs(ratios - 1.0) < 0.06), f"P2 should close the loop: {ratios}"
    # and follow the curve's shape, not cross it once
    assert ratios.max() / ratios.min() < 1.05, f"ratio drifted: {ratios}"
