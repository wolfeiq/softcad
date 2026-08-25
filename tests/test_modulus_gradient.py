"""`dJ/dE` for a converged Tier 2 solve, without re-solving.

The solver is not differentiable — it minimises through scipy — so this
differentiates the equilibrium condition instead. What makes it worth having
is that finite differences cost one full nonlinear solve per parameter.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.sim import AppliedLoad, FixedSupport, Selector
from softcad.sim.tetmesh import tetrahedralize
from softcad.sim.tier2 import (
    _assemble,
    free_displacement,
    modulus_gradient,
    solve_static,
)

E = 1.5e5
COEFFS = {"C10": 2.5e4}


def _case(scale=1.0):
    material = Material(name="m", E=E * scale, nu=0.45, rho=1070.0)
    part = sc.box((10, 20, 60), center=(0, 0, 30)).with_material(
        mfield.uniform(material))
    mesh = tetrahedralize(part, resolution=5)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 54.0, "side": "above"}),
                    force=(0.02, 0, 0)),
    ]
    return mesh, bcs


@pytest.fixture(scope="module")
def solved():
    mesh, bcs = _case()
    result = solve_static(mesh, bcs, model="neo_hookean", coeffs=COEFFS)
    built = _assemble(mesh, bcs, "neo_hookean", COEFFS, 0.45)
    tip = int(np.argmax(np.linalg.norm(result.displacement, axis=1)))
    index = free_displacement(mesh, bcs, tip)
    return mesh, bcs, result, built, tip, index


@pytest.fixture(scope="module")
def gradient(solved):
    mesh, bcs, result, _, _, index = solved
    return modulus_gradient(mesh, bcs, result, lambda u: u[3 * index],
                            model="neo_hookean", coeffs=COEFFS)


@pytest.mark.solve
def test_it_matches_the_closed_form_at_small_strain(solved, gradient):
    """Deflection goes as `1/k` while the response is linear, so
    `dJ/dk = -J` at `k = 1`. Measured ratio 0.9983 — the 0.17% shortfall is
    the genuine nonlinearity, since `1/k` is exact only in the linear
    limit."""
    _, _, result, built, tip, _ = solved
    scaled_tip = result.displacement[tip, 0] * 1e-3 / built.u_scale

    assert gradient.gradient[0] / (-scaled_tip) == pytest.approx(1.0, abs=0.01)
    assert gradient.gradient[0] < 0        # stiffer means less deflection


@pytest.mark.solve
def test_it_matches_finite_differences_more_closely_than_the_closed_form(solved,
                                                                        gradient):
    """The tighter check, and it should be tighter: finite differences
    measure the same nonlinear system, where `1/k` assumes exact linearity.
    Measured 0.04% against 0.17%."""
    _, _, result, built, tip, _ = solved

    h = 0.02
    up = solve_static(*_case(1 + h), model="neo_hookean", coeffs=COEFFS)
    down = solve_static(*_case(1 - h), model="neo_hookean", coeffs=COEFFS)
    finite = ((up.displacement[tip, 0] - down.displacement[tip, 0])
              * 1e-3 / built.u_scale / (2 * h))

    assert gradient.gradient[0] / finite == pytest.approx(1.0, abs=2e-3)

    scaled_tip = result.displacement[tip, 0] * 1e-3 / built.u_scale
    closed_form_error = abs(gradient.gradient[0] / (-scaled_tip) - 1.0)
    finite_error = abs(gradient.gradient[0] / finite - 1.0)
    assert finite_error < closed_form_error


@pytest.mark.solve
def test_the_adjoint_solve_is_given_enough_iterations(gradient):
    """A nearly incompressible solid needs most of its degrees of freedom in
    CG iterations — 579 for a 375-DOF mesh, more than the dimension because
    of rounding. `adjoint_gradient`'s default budget of 500 stopped at a
    linear residual of 1.4e-5 and reported `trustworthy=False` on a gradient
    already correct to 5.8e-10.

    A flag that makes a caller discard a good answer is the same failure as
    one that passes a bad answer, so the budget scales with the problem.
    """
    assert gradient.trustworthy
    assert gradient.linear_residual < 1e-6
    assert gradient.at_equilibrium


@pytest.mark.solve
def test_a_fixed_node_has_no_response_index(solved):
    """A clamped node's displacement is a boundary condition, not a
    response. Returning an index would give a gradient of zero that looks
    like physics rather than bookkeeping."""
    mesh, bcs, _, _, _, _ = solved
    fixed = np.zeros(len(mesh.vertices), dtype=bool)
    for bc in bcs:
        if isinstance(bc, FixedSupport):
            fixed |= bc.selector.mask(mesh.vertices)

    clamped = int(np.flatnonzero(fixed)[0])
    assert free_displacement(mesh, bcs, clamped) is None

    free_node = int(np.flatnonzero(~fixed)[0])
    assert free_displacement(mesh, bcs, free_node) is not None


def test_the_assembly_is_shared_with_the_solver():
    """`_assemble` exists so the gradient uses the solver's own energy
    rather than a second copy of it — this project has found four
    copy-paste divergences between two callers of the same logic."""
    import inspect

    from softcad.sim import tier2

    source = inspect.getsource(tier2.solve_static)
    assert "_assemble(mesh, bcs, model, coeffs, poisson_override)" in source
    assert "def _assemble(" in inspect.getsource(tier2)
