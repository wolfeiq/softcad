"""P2 must distinguish its numerical default from explicit material Poisson ratios."""

import numpy as np
import pytest

from softcad.sim.boundary import AppliedLoad, FixedSupport, Selector
from softcad.sim.p2 import solve_static_p2
from softcad.sim.tetmesh import TetMesh
from softcad.sim.xpbd import DEFAULT_POISSON


pytestmark = pytest.mark.solve


def _mesh(ratios):
    tetrahedron = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], dtype=float)
    count = len(ratios)
    return TetMesh(
        vertices=np.concatenate([tetrahedron + [20 * i, 0, 0] for i in range(count)]),
        tets=np.arange(4 * count).reshape(count, 4),
        youngs_modulus=np.full(count, 200_000.0),
        density=np.full(count, 1000.0),
        poisson_ratio=np.asarray(ratios),
    )


def _solve(mesh, **kwargs):
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 10, "side": "above"}),
                    force=(0, 0, 0.01 * mesh.n_tets)),
    ]
    result = solve_static_p2(mesh, bcs, max_iterations=250, tolerance=1e-10, **kwargs)
    assert result.converged
    return result


@pytest.fixture(scope="module")
def material_result():
    mesh = _mesh([0.2, 0.35])
    return mesh, _solve(mesh, poisson_override=None)


def test_explicit_none_preserves_each_elements_material_ratio(material_result):
    mesh, combined = material_result
    # Mechanically disconnected pieces must respond exactly as each piece
    # solved independently at its own authored ratio.
    for index, ratio in enumerate(mesh.poisson_ratio):
        separate = _solve(_mesh([ratio]), poisson_override=float(ratio))
        np.testing.assert_allclose(combined.displacement[4 * index:4 * index + 4],
                                   separate.displacement, rtol=2e-5, atol=1e-8)


def test_omitted_override_retains_shared_default_cap(material_result):
    mesh, physical = material_result
    default = _solve(mesh)
    explicit_cap = _solve(mesh, poisson_override=DEFAULT_POISSON)
    np.testing.assert_allclose(default.displacement, explicit_cap.displacement,
                               rtol=1e-7, atol=1e-9)
    assert not np.allclose(default.displacement, physical.displacement, rtol=0.01, atol=1e-7)
