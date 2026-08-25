"""What actually drives a Tier 2 solve, and a law that was solving too stiff.

`_stiffness_scale` re-imposes the material field on laws whose coefficients
are single measured numbers. Two consequences of that normalisation were
undocumented: the coefficients' *magnitude* is discarded entirely, and
Mooney-Rivlin's reference was missing a term.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.sim import AppliedLoad, FixedSupport, Selector
from softcad.sim.tetmesh import tetrahedralize
from softcad.sim.tier2 import _stiffness_scale, solve_static

E = 1.5e5
C10 = 2.5e4
MU = np.array([E / (2 * 1.45)])


def _reference(model, coeffs):
    """The `reference_mu` a model divides by, recovered from the scale."""
    return float(MU[0] / _stiffness_scale(model, coeffs, MU)[0])


# --- the reference each law uses (pure, so fast) ---------------------------


def test_mooney_rivlin_counts_both_terms_in_its_reference():
    """`mu = 2(C10 + C01)` is Mooney-Rivlin's small-strain shear modulus.

    Using only `2*C10` left the C01 term unnormalised, so a part solved
    **stiffer than the E it was given** by roughly `1 + C01/C10` — 12% at
    `C01/C10 = 0.16`, 29% at 0.4, with nothing in the deflection looking
    wrong.
    """
    assert _reference("mooney_rivlin", {"C10": C10, "C01": 0.0}) == pytest.approx(2 * C10)
    assert _reference("mooney_rivlin", {"C10": C10, "C01": 1.0e4}) == pytest.approx(
        2 * (C10 + 1.0e4))


def test_the_other_laws_are_unchanged():
    assert _reference("neo_hookean", {"C10": C10}) == pytest.approx(2 * C10)
    assert _reference("yeoh", {"C10": C10, "C20": -1e3, "C30": 3e2}) == pytest.approx(
        2 * C10)
    # Ogden: 2G = sum(mu*alpha), so the reference is half that
    assert _reference("ogden", {"mu1": 2 * C10, "alpha1": 2.0}) == pytest.approx(2 * C10)


def test_scaling_every_coefficient_leaves_the_reference_proportional():
    """Which is what makes the magnitude cancel: the scale falls exactly as
    the coefficients rise."""
    one = _stiffness_scale("yeoh", {"C10": C10, "C20": -1e3, "C30": 3e2}, MU)[0]
    ten = _stiffness_scale("yeoh", {"C10": 10 * C10, "C20": -1e4, "C30": 3e3}, MU)[0]
    assert one / ten == pytest.approx(10.0)


# --- what that means for a solve ------------------------------------------


def _cantilever(force):
    material = Material(name="m", E=E, nu=0.45, rho=1070.0)
    part = sc.box((10, 20, 60), center=(0, 0, 30)).with_material(
        mfield.uniform(material))
    mesh = tetrahedralize(part, resolution=5)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 54.0, "side": "above"}),
                    force=(force, 0, 0)),
    ]
    return mesh, bcs


@pytest.fixture(scope="module")
def cantilever():
    """Small strain — 1.7 mm on a 60 mm beam — which is where every law must
    coincide."""
    return _cantilever(0.02)


@pytest.fixture(scope="module")
def loaded():
    """Large strain — 22.7 mm — which is the only place a *shape*
    coefficient does anything. Yeoh's higher terms are `C20 d^2` and
    `C30 d^3` with `d = I1 - 3`, so at small strain they are correctly
    negligible."""
    return _cantilever(0.3)


def _deflect(cantilever, model, coeffs):
    mesh, bcs = cantilever
    return solve_static(mesh, bcs, model=model, coeffs=coeffs).max_displacement


@pytest.mark.solve
def test_every_law_agrees_at_small_strain_given_the_same_modulus(cantilever):
    """The closed-form requirement: all of these reduce to the same
    small-strain stiffness, so at small strain they must give the same
    deflection. Before the fix, Mooney with `C01 = 10000` came out at 0.773
    of the others.
    """
    neo = _deflect(cantilever, "neo_hookean", {"C10": C10})

    assert _deflect(cantilever, "ogden", {"mu1": 2 * C10, "alpha1": 2.0}) / neo == \
        pytest.approx(1.0, abs=1e-6)
    assert _deflect(cantilever, "yeoh", {"C10": C10, "C20": 0.0, "C30": 0.0}) / neo == \
        pytest.approx(1.0, abs=1e-6)

    for c01 in (0.0, 4.0e3, 1.0e4, 2.5e4):
        ratio = _deflect(cantilever, "mooney_rivlin", {"C10": C10, "C01": c01}) / neo
        # within 0.02% -- the residual is the genuine I2-vs-I1 difference at
        # finite strain, which is real physics rather than scaling
        assert ratio == pytest.approx(1.0, abs=3e-4), f"C01={c01}"


@pytest.mark.solve
def test_the_absolute_coefficient_magnitude_does_nothing(cantilever):
    """Measured, and undocumented until now: `stiffness_scale` divides the
    coefficients' magnitude back out, so a solve depends on the material's
    E and on the coefficients' *ratios* — never on their scale.

    A caller turning a knob labelled `C10` sees no change and no error.
    """
    baseline = _deflect(cantilever, "neo_hookean", {"C10": C10})
    for factor in (0.4, 2.0, 8.0):
        assert _deflect(cantilever, "neo_hookean", {"C10": C10 * factor}) == \
            pytest.approx(baseline, rel=1e-6)


@pytest.mark.solve
def test_the_shape_of_the_coefficients_does_matter(loaded):
    """The other half of the same fact: ratios survive the normalisation, so
    changing one coefficient alone moves the answer.

    Checked at **large** strain deliberately. An earlier version of this
    test used the small-strain fixture and the effect was 3e-5 relative —
    correctly, because `C20 d^2` with `d = I1 - 3` is negligible at 1.7 mm
    of deflection. A shape term is a large-strain term, and testing it where
    it does nothing would have measured the threshold rather than the law.
    """
    base = {"C10": C10, "C20": -1.2e3, "C30": 3.0e2}
    reference = _deflect(loaded, "yeoh", base)

    scaled = {k: v * 3.0 for k, v in base.items()}
    assert _deflect(loaded, "yeoh", scaled) == pytest.approx(reference, rel=1e-6)

    reshaped = dict(base, C20=+6.0e3)
    assert abs(_deflect(loaded, "yeoh", reshaped) - reference) > 1e-3 * reference
