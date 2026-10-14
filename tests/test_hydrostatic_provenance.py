"""Optional hydrostatic provenance must preserve the differentiable Field API."""

import math

import jax
import jax.numpy as jnp
import pytest

import softcad as sc
from softcad.hydrostatics import evaluate_polyhedral_hydrostatics
from softcad.materials import field as mfield
from softcad.materials.model import Material


def _material(rho):
    return Material(name="provenance reference", E=2e5, nu=0.45, rho=rho)


@pytest.mark.parametrize("constructor", [
    "box_size", "box_center", "translate", "rotate", "scale",
    "halfspace", "intersection", "density", "warped_density",
])
def test_traced_constructor_parameters_keep_their_analytic_value_and_derivative(constructor):
    point = jnp.array([[4., 0.7, 0.3]])
    base = sc.box((2., 3., 5.))
    # The point is outside only the x face for the box/transform cases below,
    # so their distance and parameter derivatives have elementary oracles.
    if constructor == "box_size":
        fn = lambda x: sc.box(jnp.array([x, 3., 5.]))(point).sum()
        argument, expected, derivative = 2., 3., -0.5
    elif constructor == "box_center":
        fn = lambda x: sc.box((2., 3., 5.), center=jnp.array([x, 0., 0.]))(point).sum()
        argument, expected, derivative = 0.2, 2.8, -1.
    elif constructor == "translate":
        fn = lambda x: sc.translate(base, jnp.array([x, 0., 0.]))(point).sum()
        argument, expected, derivative = 0.2, 2.8, -1.
    elif constructor == "rotate":
        fn = lambda x: sc.rotate(base, "y", x)(point).sum()
        argument = 23.
        theta = math.radians(argument)
        # Existing y-axis remap: q_x = x*cos(theta) + z*sin(theta).
        expected = 4 * math.cos(theta) + 0.3 * math.sin(theta) - 1
        derivative = (-4 * math.sin(theta) + 0.3 * math.cos(theta)) * math.pi / 180
    elif constructor == "scale":
        fn = lambda x: sc.scale(base, x)(point).sum()
        argument, expected, derivative = 1.4, 2.6, -1.
    elif constructor == "halfspace":
        fn = lambda x: sc.half_space(normal=jnp.array([x, 1., 1.]))(point).sum()
        argument = 0.8
        expected = (4 * argument + 1) / math.sqrt(argument**2 + 2)
        derivative = (8 - argument) / (argument**2 + 2)**1.5
    elif constructor == "intersection":
        fn = lambda x: (sc.box(jnp.array([x, 3., 5.])) &
                        sc.half_space(normal=(1., 1., 0.)))(point).sum()
        # The plane wins the hard maximum at this point, independently of x.
        argument, expected, derivative = 2., 4.7 / math.sqrt(2), 0.
    elif constructor == "density":
        fn = lambda x: mfield.uniform(_material(x)).density(point).sum()
        argument, expected, derivative = 500., 500., 1.
    else:
        fn = lambda x: sc.translate(
            base.with_material(mfield.uniform(_material(x))), (1., 0., 0.)
        ).material.density(point).sum()
        argument, expected, derivative = 500., 500., 1.

    assert float(jax.jit(fn)(argument)) == pytest.approx(expected, rel=1e-6, abs=1e-6)
    assert float(jax.jit(jax.grad(fn))(argument)) == pytest.approx(derivative, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("factor", [-1., 0., (1., -1., 1.), (1., 0., 1.)])
def test_nonpositive_scale_cannot_acquire_a_convex_solid_qualification(factor):
    part = sc.box((20.,) * 3).with_material(mfield.uniform(_material(500.)))
    # The existing field multiplies by min(factor): a negative factor flips
    # its inside sign, so treating this as an ordinary reflection is wrong.
    scaled = sc.scale(part, factor)
    assert evaluate_polyhedral_hydrostatics(scaled, 998.2) is None


def test_one_entry_palette_does_not_prove_constant_density():
    material = mfield.MaterialField(
        [_material(500.)],
        lambda p: (1 + 0.1 * p[..., 2])[..., None],
    )
    part = sc.box((20.,) * 3).with_material(material)
    # The constructor accepts custom weights. A palette-count shortcut would
    # silently replace these two distinct densities by the palette's 500.
    measured = material.density(jnp.array([[0., 0., 0.], [0., 0., 1.]]))
    assert measured.tolist() == pytest.approx([500., 550.])
    assert material.constant_density_kg_m3 is None
    assert evaluate_polyhedral_hydrostatics(part, 998.2) is None
