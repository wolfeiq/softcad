"""The Ogden energy in Tier 2, and the eigendecomposition it needs.

Ogden is written in principal stretches, so unlike every other law here it
cannot be built from `I1`/`I2` — it needs an eigendecomposition inside the
JAX energy. That brings one numerical hazard and one scaling trap, and both
are the content of these tests.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from softcad.sim.tier2 import (          # noqa: E402
    OGDEN_EIGEN_PERTURBATION,
    _deviatoric_energy,
    _invariants,
    _isochoric_stretches,
)

C10 = 2.5e4
TWO_TERM = {"mu1": 2.4e4, "alpha1": 1.6, "mu2": 6.0e3, "alpha2": 4.2}


def _states():
    """Undeformed, uniaxial, and a general triaxial state.

    The first two are *degenerate* — repeated eigenvalues — and they are not
    exotic: the undeformed state is where every solve starts and uniaxial is
    the commonest deformation there is.
    """
    return jnp.array([
        np.eye(3),
        np.diag([1.3, 1 / np.sqrt(1.3), 1 / np.sqrt(1.3)]),
        np.diag([1.8, 1 / np.sqrt(1.8), 1 / np.sqrt(1.8)]),
        np.diag([1.2, 1.1, 1 / (1.2 * 1.1)]),
    ])


def test_isochoric_stretches_are_what_they_claim():
    stretches = np.asarray(_isochoric_stretches(_states()))
    assert stretches[0] == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
    assert sorted(stretches[1]) == pytest.approx([0.877058, 0.877058, 1.3], abs=1e-4)
    # isochoric, so the product is 1
    for row in stretches:
        assert float(np.prod(row)) == pytest.approx(1.0, abs=1e-6)


def test_ogden_at_alpha_two_is_neo_hookean():
    """The closed-form cross-check, between two code paths that share
    nothing: neo-Hookean is computed from `I1_bar`, Ogden from an
    eigendecomposition. `W = (mu/2)(I1-3)` either way when `mu = 2*C10`."""
    F = _states()
    _, _, i1, i2 = _invariants(F)

    ogden = np.asarray(_deviatoric_energy("ogden", {"mu1": 2 * C10, "alpha1": 2.0},
                                          None, 1.0, i1, i2, F=F))
    neo = np.asarray(_deviatoric_energy("neo_hookean", {"C10": C10},
                                        None, 1.0, i1, i2))

    assert np.allclose(ogden, neo, rtol=1e-6, atol=1e-2)


def test_gradient_and_hessian_survive_repeated_eigenvalues():
    """The hazard that makes this more than a transcription job.

    `eigvalsh`'s derivative carries `1/(lam_i - lam_j)`, which is 0/0 at
    repeated eigenvalues — and the *first* derivative survives that while
    the Hessian-vector product does not. Tier 2's Newton-CG is built on
    `hessp`, so a NaN there is fatal rather than cosmetic.
    """
    F = _states()

    def energy(deformation):
        _, _, i1, i2 = _invariants(deformation)
        return jnp.sum(_deviatoric_energy("ogden", TWO_TERM, None, 1.0, i1, i2,
                                          F=deformation))

    gradient = jax.grad(energy)
    direction = jnp.asarray(np.random.default_rng(0).normal(size=F.shape)) * 1e-3

    assert bool(jnp.all(jnp.isfinite(gradient(F))))
    assert bool(jnp.all(jnp.isfinite(jax.jvp(gradient, (F,), (direction,))[1])))


def test_the_perturbation_sits_inside_its_measured_window():
    """Below ~1e-10 subtractive cancellation shows; by 1e-2 the perturbation
    biases the answer. The Hessian-vector product converges rather than
    diverging as it shrinks, which is what says the singularity is an
    autodiff artifact and not physics."""
    assert 1e-10 <= OGDEN_EIGEN_PERTURBATION <= 1e-6


def test_the_coefficients_actually_shape_the_energy():
    """Two laws with the *same* small-strain modulus — equal `sum(mu*alpha)`
    — must agree as stretch goes to 1 and diverge beyond it. Measured 1.008
    at stretch 1.01 against 8.34 at stretch 2.5.

    This is the check that the coefficients reach the energy at all. It has
    to be done at matched small-strain stiffness, because `stiffness_scale`
    normalises every law to the element's own shear modulus and so makes
    them agree at small strain *by construction*.
    """
    soft = {"mu1": 6.0e4 / 1.2, "alpha1": 1.2}
    stiff = {"mu1": 6.0e4 / 6.0, "alpha1": 6.0}
    assert soft["mu1"] * soft["alpha1"] == pytest.approx(stiff["mu1"] * stiff["alpha1"])

    def ratio(stretch):
        F = jnp.array([np.diag([stretch, 1 / np.sqrt(stretch), 1 / np.sqrt(stretch)])])
        _, _, i1, i2 = _invariants(F)
        a = float(_deviatoric_energy("ogden", soft, None, 1.0, i1, i2, F=F)[0])
        b = float(_deviatoric_energy("ogden", stiff, None, 1.0, i1, i2, F=F)[0])
        return b / a

    assert ratio(1.01) == pytest.approx(1.008, abs=0.01)     # agree at small strain
    assert ratio(2.50) == pytest.approx(8.34, rel=0.05)      # diverge at large


def test_ogden_without_the_deformation_gradient_is_refused():
    """It cannot be built from invariants, so a caller who forgets to pass F
    gets told rather than silently getting a different law."""
    F = _states()
    _, _, i1, i2 = _invariants(F)
    with pytest.raises(ValueError, match="principal stretches"):
        _deviatoric_energy("ogden", TWO_TERM, None, 1.0, i1, i2)


@pytest.mark.solve
def test_an_ogden_solve_at_alpha_two_reproduces_the_neo_hookean_solve():
    """The end-to-end equivalence, and the bug it caught.

    Ogden with one term at `alpha=2` and `mu=2*C10` *is* neo-Hookean with
    `C10`, so on the same mesh under the same load the deflections must
    agree to solver tolerance. Measured 5.527534 mm both ways, ratio
    1.00000000.

    It did not, at first. `stiffness_scale` — the per-element factor that
    re-imposes the material field on a law whose coefficients are single
    measured numbers — was computed only for the three invariant-based laws
    and left at 1.0 for anything else, which now included Ogden. On this
    uniform beam the mesh's `mu` was 51724 against a coefficient reference
    of 50000, so the Ogden solve came out **2.4% softer** and reported
    `converged=False`. Both symptoms went away together once the reference
    was derived from Ogden's own small-strain modulus, `2G = sum(mu*alpha)`.

    2.4% is the dangerous size: large enough to be wrong, small enough to
    read as agreement. And on a *graded* part the same bug would have
    discarded the material field entirely.
    """
    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.tier2 import solve_static

    material = Material(name="m", E=6 * C10, nu=0.45, rho=1070.0)
    beam = sc.box((10, 20, 60), center=(0, 0, 30)).with_material(
        mfield.uniform(material))
    mesh = tetrahedralize(beam, resolution=7)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 54.0, "side": "above"}),
                    force=(0.05, 0, 0)),
    ]

    neo = solve_static(mesh, bcs, model="neo_hookean", coeffs={"C10": C10})
    ogden = solve_static(mesh, bcs, model="ogden",
                         coeffs={"mu1": 2 * C10, "alpha1": 2.0})

    assert neo.converged and ogden.converged
    assert ogden.max_displacement == pytest.approx(neo.max_displacement, rel=1e-6)
