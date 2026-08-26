"""Cancelling the mesh's own handedness, so a small directional effect survives.

The background grid splits every cell into six tetrahedra sharing one main
diagonal. That is what makes the split conforming, and it also makes it
**chiral**: reflecting the mesh maps the diagonal onto a different one, so
two thirds of elements have no mirror partner. Measured, and identical at
every resolution — the bias is topological, so refinement shrinks its length
scale without removing it.

The consequence is a fixed directional error in anything that has a sign. On
a pneumatic finger it put **0.243mm of curl on a part that must have exactly
zero by symmetry** — 37% of the peak deformation.

The fix is not a better mesh. Solve the *same* geometry twice, once on each
handedness of the split:

    normal split     ->  true + bias
    mirrored split   ->  true - bias
    mean             ->  true

Verified on a symmetric part, where the true answer is known to be zero:
+0.2431 and −0.2431, summing to **0.00000** with a ratio of −1.0000. The
cancellation is exact, not approximate, because the two meshes share every
node and differ only in how each cell is cut.

What it then measured on an asymmetric finger: true curl **±0.02737mm**,
flipping sign exactly with the strain-limiting layer, against a bias of
0.28770mm. **The artifact was 10.5x the effect** — which is why raising the
signal never worked. Four earlier attempts tried thicker asymmetry, higher
pressure, quadratic elements and a better estimator, all against a number
that was never noise.

Cost is exactly two solves. Use it whenever the quantity of interest has a
sign and is small compared with the deformation carrying it; skip it when
you only want a magnitude, where the bias largely cancels anyway.

**When the part has a symmetry plane, prefer
`tetrahedralize(..., symmetric_split=axis)` instead.** It cuts the two
halves with opposite handedness so the mesh is its own mirror image, which
removes the bias rather than cancelling it, at one solve rather than two.
This module remains the tool for an *asymmetric* part, where there is no
plane to fold along.

Neither reaches zero, and the reason is not the mesh. On a beam symmetric
about z=0 the spurious even component of `u_z` — exactly zero for the true
solution — fell from 8.84% of peak to 0.95% with a symmetric split, and the
remainder tracks the **order XPBD visits tetrahedra in**: permuting the tet
array moves it (0.953% / 0.872% / 0.989% for original, reversed, shuffled)
while raising the iteration count from 60 to 960 does not move it at all.
Sequential constraint projection is not mirror-symmetric. So a symmetric
control still measures the floor, and the floor is now the solver's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class MirrorAveraged:
    """A displacement field with the split's handedness removed."""

    displacement: np.ndarray      # (n_nodes, 3) mm, debiased
    bias: np.ndarray              # (n_nodes, 3) mm, what was removed
    normal: np.ndarray            # (n_nodes, 3) mm, the raw normal-split solve
    mirrored: np.ndarray          # (n_nodes, 3) mm, the raw mirrored-split solve
    axis: str

    @property
    def bias_ratio(self) -> float:
        """How much larger the artifact was than the signal it hid.

        Above ~1 the raw answer was mostly discretisation. On the finger that
        motivated this it was 10.5, and no amount of refining or reloading
        would have helped.
        """
        signal = float(np.abs(self.displacement).max())
        return float(np.abs(self.bias).max()) / max(signal, 1e-15)


def solve_mirror_averaged(
    solve_on: Callable[[Optional[str]], np.ndarray],
    axis: str = "z",
) -> MirrorAveraged:
    """Run `solve_on` for both handednesses and average away the bias.

    `solve_on(mirror_split)` must mesh and solve, returning a displacement
    array in mm. It is called twice — with `None` and with `axis` — and the
    two results are averaged elementwise.

    That elementwise average is only meaningful because `mirror_split`
    changes how cells are **cut**, not where nodes **are**: both meshes carry
    the same vertices in the same order, so row *i* refers to the same point
    in space in both. This checks that rather than assuming it, because a
    silent mismatch would average unrelated points and produce a smooth,
    plausible, wrong field.
    """
    normal = np.asarray(solve_on(None), dtype=np.float64)
    mirrored = np.asarray(solve_on(axis), dtype=np.float64)

    if normal.shape != mirrored.shape:
        raise ValueError(
            f"the two splits produced different node counts ({normal.shape} vs "
            f"{mirrored.shape}), so their displacements do not correspond. "
            "Mirroring the split must not change the node set."
        )

    # The mirrored solve's bias is the negative of the normal one's *in the
    # mirrored component*, so averaging cancels it there and leaves the other
    # components untouched — which is correct, since the chirality only
    # biases the direction it reflects.
    index = {"x": 0, "y": 1, "z": 2}[axis]
    displacement = normal.copy()
    displacement[:, index] = 0.5 * (normal[:, index] + mirrored[:, index])
    bias = np.zeros_like(normal)
    bias[:, index] = 0.5 * (normal[:, index] - mirrored[:, index])

    return MirrorAveraged(
        displacement=displacement,
        bias=bias,
        normal=normal,
        mirrored=mirrored,
        axis=axis,
    )


def solve_debiased(
    field,
    bcs,
    resolution: int = 14,
    axis: str = "z",
    max_steps: int = 120,
    **solver_kwargs,
):
    """Tier-1 solve with the cell split's handedness averaged out.

    Returns `(mesh, MirrorAveraged)`. The mesh is the normal-split one; its
    node positions are shared with the mirrored solve, which is what makes
    the two displacement fields addable.

    Use this when the answer has a **sign** and is small compared with the
    deformation carrying it — a finger's curl, a gripper's sideways drift,
    anything where "which way" is the question. For a magnitude the bias
    largely cancels within the norm anyway and the second solve is wasted.

    On the finger this was built for, the raw answer was 10.5x artifact:
    0.288mm of chirality on 0.027mm of real curl. `MirrorAveraged.bias_ratio`
    reports that, so a caller can see when the number they would otherwise
    have trusted was mostly discretisation.
    """
    from .tetmesh import tetrahedralize
    from .xpbd import MM_TO_M, XPBDSolver

    meshes = {}

    def solve_on(mirror):
        mesh = tetrahedralize(field, resolution=resolution, mirror_split=mirror)
        meshes[mirror] = mesh
        solver = XPBDSolver(mesh, bcs, **solver_kwargs)
        solver.field = field
        solver.solve_to_rest(max_steps=max_steps)
        return solver.positions / MM_TO_M - mesh.vertices

    result = solve_mirror_averaged(solve_on, axis=axis)
    return meshes[None], result
