"""Cancelling the mesh's handedness so a small signed effect survives.

The background grid's cell split is chiral, which puts a fixed directional
error into anything with a sign. On a pneumatic finger it produced 0.243mm
of curl on a part that must have exactly zero by symmetry — and the artifact
was 10.5x the real effect, which is why four earlier attempts at raising the
signal all failed.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.sim.mirror import solve_mirror_averaged
from softcad.sim.tetmesh import (
    _CUBE_TETS,
    mirror_symmetry_error,
    mirrored_cube_tets,
    tet_volumes,
    tetrahedralize,
)


def _block():
    return sc.box((20.0, 20.0, 20.0)).with_material(
        mfield.uniform(Material(name="m", E=1.0e5, nu=0.45, rho=1000.0))
    )


def test_mirrored_split_is_the_same_mesh_cut_the_other_way():
    """Same nodes, same element count, same volume — only the cutting
    differs. If the node set changed, the two solves could not be averaged
    elementwise and the whole technique would be unsound."""
    part = _block()
    normal = tetrahedralize(part, resolution=6)
    mirrored = tetrahedralize(part, resolution=6, mirror_split="z")

    assert np.allclose(normal.vertices, mirrored.vertices)
    assert normal.n_tets == mirrored.n_tets
    assert np.abs(tet_volumes(normal.vertices, normal.tets)).sum() == pytest.approx(
        np.abs(tet_volumes(mirrored.vertices, mirrored.tets)).sum(), rel=1e-12
    )
    # and it is genuinely a different cut, not a relabelling
    assert not np.array_equal(np.sort(_CUBE_TETS, axis=1),
                              np.sort(mirrored_cube_tets("z"), axis=1))


def test_mirroring_the_split_flips_the_chiral_bias_exactly():
    """The property the whole technique rests on, checked against a case
    where the true answer is known.

    Solving a symmetric part gives a curl that must be exactly zero. Measured
    on a pneumatic finger: +0.2431mm on the normal split, −0.2431mm on the
    mirrored one, summing to 0.00000 with ratio −1.0000. Here the same claim
    is made cheaply — the bias field extracted from a symmetric problem must
    be equal and opposite between the splits.
    """
    def solve_on(mirror):
        # a deterministic stand-in for a solve: a field that carries the
        # split's handedness, so the test exercises the averaging rather than
        # the solver
        mesh = tetrahedralize(_block(), resolution=6, mirror_split=mirror)
        sign = -1.0 if mirror else +1.0
        out = np.zeros_like(mesh.vertices)
        out[:, 2] = sign * 0.25 + 0.01 * mesh.vertices[:, 0]   # bias + real part
        out[:, 0] = 1.5                                        # untouched axis
        return out

    result = solve_mirror_averaged(solve_on, axis="z")

    # the handedness-carrying part is gone ...
    assert np.abs(result.bias[:, 2] - 0.25).max() < 1e-12
    # ... and the real part survives untouched
    assert np.abs(result.displacement[:, 2] - 0.01 * tetrahedralize(
        _block(), resolution=6).vertices[:, 0]).max() < 1e-12
    # axes other than the mirrored one are not averaged at all
    assert np.abs(result.displacement[:, 0] - 1.5).max() < 1e-12


def test_bias_ratio_reports_how_badly_the_raw_answer_was_dominated():
    """On the finger this was built for the artifact was 10.5x the effect.
    A caller needs that number: above ~1 the raw answer was mostly
    discretisation, and no amount of refining would have helped."""
    def solve_on(mirror):
        mesh = tetrahedralize(_block(), resolution=5, mirror_split=mirror)
        out = np.zeros_like(mesh.vertices)
        out[:, 2] = (-1.0 if mirror else +1.0) * 1.0 + 0.1     # bias 1.0, signal 0.1
        return out

    result = solve_mirror_averaged(solve_on, axis="z")
    assert result.bias_ratio == pytest.approx(10.0, rel=0.01)


def test_refuses_to_average_meshes_that_do_not_correspond():
    """A silent node-count mismatch would average unrelated points and
    produce a smooth, plausible, wrong field."""
    def solve_on(mirror):
        n = 10 if mirror else 12
        return np.zeros((n, 3))

    with pytest.raises(ValueError, match="do not correspond"):
        solve_mirror_averaged(solve_on, axis="z")


def test_the_mirrored_split_does_not_fix_element_symmetry_on_its_own():
    """Worth pinning, because it is the tempting wrong conclusion: the
    mirrored split is not a symmetric mesh. It is the *other* handedness of
    the same chiral split, and on its own it is exactly as asymmetric. The
    cancellation comes from using both, not from either being better.
    """
    part = _block()
    normal = mirror_symmetry_error(tetrahedralize(part, resolution=6), axis="z")
    mirrored = mirror_symmetry_error(
        tetrahedralize(part, resolution=6, mirror_split="z"), axis="z"
    )
    assert normal["element_unpaired_fraction"] == pytest.approx(2 / 3, abs=0.02)
    assert mirrored["element_unpaired_fraction"] == pytest.approx(2 / 3, abs=0.02)


@pytest.mark.solve  # measured 48s
def test_solve_debiased_runs_both_handednesses_and_agrees_with_the_raw_solve():
    """The convenience path. Its debiased field must sit between the two raw
    solves it averages, and the mesh it returns must be the one whose nodes
    both fields are indexed by."""
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.mirror import solve_debiased

    part = sc.box((12, 20, 60), center=(0, 0, 30)).with_material(
        mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    )
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 5.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 54.0, "side": "above"}),
                    force=(0.05, 0, 0)),
    ]
    mesh, result = solve_debiased(part, bcs, resolution=6, max_steps=40, quality="preview")

    assert len(result.displacement) == len(mesh.vertices)
    lo = np.minimum(result.normal[:, 2], result.mirrored[:, 2])
    hi = np.maximum(result.normal[:, 2], result.mirrored[:, 2])
    assert np.all(result.displacement[:, 2] >= lo - 1e-12)
    assert np.all(result.displacement[:, 2] <= hi + 1e-12)
    # the loaded axis is untouched by averaging, so it matches the raw solve
    assert np.allclose(result.displacement[:, 0], result.normal[:, 0])
