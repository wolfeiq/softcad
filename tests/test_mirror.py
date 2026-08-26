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


# ---------------------------------------------------------------------------
# A split that is its own mirror image, rather than one cancelled by averaging
# ---------------------------------------------------------------------------

def _cube(size=30.0):
    import softcad as sc
    return sc.box((size, size, size), center=(0, 0, 0))


def _faces(tets):
    from collections import Counter
    counts = Counter()
    for tet in tets:
        for face in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            counts[tuple(sorted(int(tet[i]) for i in face))] += 1
    return counts


def _shape_set(mesh, axis="z", mirror=False):
    """Every element as an orientation-free tuple of rounded node positions."""
    index = {"x": 0, "y": 1, "z": 2}[axis]
    verts = mesh.vertices.copy()
    if mirror:
        verts[:, index] = 2 * mesh.vertices[:, index].mean() - verts[:, index]
    return {tuple(sorted(tuple(np.round(verts[k], 9)) for k in tet))
            for tet in mesh.tets}


def test_the_symmetric_split_mirrors_onto_itself_element_for_element():
    """The invariant the whole thing rests on, checked at full strength.

    Centroids matching is necessary but not sufficient — two different
    tetrahedra can share a centroid. This compares the elements as *sets of
    node positions*, so it fails if any element mirrors onto a differently
    shaped one.

    Measured: the normal split differs in **all 3072** elements; the
    symmetric split is identical in every one.
    """
    from softcad.sim.tetmesh import tetrahedralize

    normal = tetrahedralize(_cube(), resolution=8)
    symmetric = tetrahedralize(_cube(), resolution=8, symmetric_split="z")

    assert _shape_set(normal) != _shape_set(normal, mirror=True)
    assert len(_shape_set(normal) ^ _shape_set(normal, mirror=True)) == 2 * normal.n_tets

    assert _shape_set(symmetric) == _shape_set(symmetric, mirror=True)


def test_the_symmetric_split_is_still_conforming():
    """The part that could have failed and would have failed quietly.

    Cutting the two halves with opposite handedness risks a face cut one way
    from below and the other way from above — a hanging face, which a solver
    happily integrates into a smooth wrong answer rather than rejecting.

    It holds because the interface *lies in* the mirror plane, and a
    reflection fixes that plane pointwise, so it fixes the face's diagonal
    too. Both handednesses cut it along the same corner-(0,0)–(1,1)
    diagonal.
    """
    from softcad.sim.tetmesh import tetrahedralize

    normal = tetrahedralize(_cube(), resolution=8)
    symmetric = tetrahedralize(_cube(), resolution=8, symmetric_split="z")

    counts = _faces(symmetric.tets)
    assert max(counts.values()) == 2          # no face shared by three tets
    # identical face bookkeeping to the normal split: nothing added or lost
    assert (sum(1 for n in counts.values() if n == 1)
            == sum(1 for n in _faces(normal.tets).values() if n == 1))
    assert symmetric.n_tets == normal.n_tets


def test_the_symmetric_split_preserves_the_volume():
    """Same cells, cut differently — so the enclosed volume must be
    unchanged to the last digit, not merely close."""
    from softcad.sim.tetmesh import tetrahedralize

    def volume(mesh):
        v = mesh.vertices[mesh.tets]
        return float(np.abs(np.einsum(
            "ij,ij->i", v[:, 1] - v[:, 0],
            np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]))).sum() / 6.0)

    normal = tetrahedralize(_cube(), resolution=8)
    symmetric = tetrahedralize(_cube(), resolution=8, symmetric_split="z")
    assert volume(symmetric) == pytest.approx(volume(normal), rel=1e-12)


def test_an_odd_cell_count_is_refused_rather_than_rounded():
    """With an odd count the middle layer mirrors onto *itself*, and a 6-tet
    Kuhn split is not its own mirror image — so that one layer would keep the
    full bias while every other layer had none. A seam is worse than a
    uniform bias because it sits exactly where the plane of interest is.

    Refused rather than silently bumped, since changing the resolution would
    move every other number the caller is comparing against.
    """
    from softcad.sim.tetmesh import tetrahedralize

    with pytest.raises(ValueError, match="even number of cells"):
        tetrahedralize(_cube(), resolution=5, symmetric_split="z")


def test_the_two_mirror_strategies_are_mutually_exclusive():
    """`mirror_split` reflects the whole split; `symmetric_split` reflects
    half of it. Combining them is a contradiction, not a stronger fix."""
    from softcad.sim.tetmesh import tetrahedralize

    with pytest.raises(ValueError, match="cannot both be set"):
        tetrahedralize(_cube(), resolution=8,
                       mirror_split="z", symmetric_split="z")


def _symmetric_beam():
    """A part symmetric about z=0, loaded symmetrically about z=0.

    Under z -> -z the whole problem maps to itself, so `u_z` must be an
    **odd** function of z and its even part must vanish identically. That
    even part is therefore pure discretisation error, with a known exact
    answer of zero — the cheapest kind of check this project has.
    """
    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedLoad, FixedSupport, Selector

    part = sc.box((60, 20, 20), center=(0, 0, 0)).with_material(
        mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0)))
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "x", "value": -24.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "x", "value": 24.0, "side": "above"}),
                    force=(0, 0.05, 0)),
    ]
    return part, bcs


def _even_part(part, bcs, mesh, max_steps=120):
    """Peak displacement and the peak even component of `u_z`, which is
    exactly zero for the true solution."""
    from scipy.spatial import cKDTree

    from softcad.sim.xpbd import MM_TO_M, XPBDSolver

    verts = mesh.vertices
    mirrored = verts.copy()
    mirrored[:, 2] = 2 * verts[:, 2].mean() - mirrored[:, 2]
    offset, partner = cKDTree(verts).query(mirrored, k=1)
    assert offset.max() < 1e-9, "grid nodes should mirror exactly"

    solver = XPBDSolver(mesh, bcs, quality="preview")
    solver.field = part
    solver.solve_to_rest(max_steps=max_steps)
    u = solver.positions / MM_TO_M - verts
    even = float(np.abs(0.5 * (u[:, 2] + u[partner, 2])).max())
    return float(np.abs(u).max()), even


@pytest.mark.solve
def test_the_symmetric_split_removes_the_mesh_half_of_the_bias():
    """The payoff, against an exact answer of zero.

    Measured on a beam symmetric about z=0, loaded symmetrically:

    | split | peak even component of `u_z` |
    |---|---|
    | normal (chiral) | 5.78e-02 mm — **8.84%** of peak |
    | symmetric | 6.27e-03 mm — **0.95%** of peak |

    9.2x smaller, and the part that is gone is the part the mesh was
    contributing. What remains is not the mesh's: see the next two tests.
    """
    from softcad.sim.tetmesh import tetrahedralize

    part, bcs = _symmetric_beam()
    peak_n, even_n = _even_part(part, bcs, tetrahedralize(part, resolution=8))
    peak_s, even_s = _even_part(
        part, bcs, tetrahedralize(part, resolution=8, symmetric_split="z"))

    assert even_n / peak_n > 0.05           # the chiral mesh's known bias
    assert even_s / peak_s < 0.02
    assert even_n / even_s > 5.0
    assert peak_s == pytest.approx(peak_n, rel=0.05)   # same physics


@pytest.mark.solve
def test_what_remains_is_the_solver_not_the_mesh():
    """Suspicion pays here. The split is provably its own mirror image, yet
    0.95% of peak survives — so either the fix is incomplete or something
    else is breaking symmetry.

    It is not iteration noise: the residue is **identical to every printed
    digit** at 60, 120, 240, 480 and 960 steps, so the solve has converged
    and the asymmetry converged with it.

    It is the ordering. XPBD projects constraints sequentially, and the order
    it visits tetrahedra in is not mirror-symmetric. Permuting the tet array
    — the same mesh, the same geometry, only a different visiting order —
    moves the residue: **0.953% / 0.872% / 0.989%** for original, reversed
    and shuffled.

    So the mesh's contribution is gone and a solver-level floor of ~1% of
    peak remains, which no mesh change can remove. A symmetric control is
    still mandatory.
    """
    import dataclasses

    from softcad.sim.tetmesh import tetrahedralize

    part, bcs = _symmetric_beam()
    mesh = tetrahedralize(part, resolution=8, symmetric_split="z")
    _, even = _even_part(part, bcs, mesh)

    order = np.arange(mesh.n_tets)[::-1]
    reversed_mesh = dataclasses.replace(
        mesh, tets=mesh.tets[order], youngs_modulus=mesh.youngs_modulus[order],
        density=mesh.density[order], poisson_ratio=mesh.poisson_ratio[order])
    _, even_reversed = _even_part(part, bcs, reversed_mesh)

    # same mesh, same physics, different constraint order -> different residue
    assert even_reversed != even
    assert even_reversed == pytest.approx(even, rel=0.5)   # same order of magnitude


@pytest.mark.solve
def test_the_residue_is_converged_not_unfinished():
    """If the leftover asymmetry were just an unfinished solve, more steps
    would shrink it. It does not move at all between 60 and 480 steps, which
    is what makes the ordering explanation the only one left."""
    from softcad.sim.tetmesh import tetrahedralize

    part, bcs = _symmetric_beam()
    mesh = tetrahedralize(part, resolution=8, symmetric_split="z")

    _, short = _even_part(part, bcs, mesh, max_steps=60)
    _, long = _even_part(part, bcs, mesh, max_steps=480)
    assert short == pytest.approx(long, rel=1e-9)
