"""The waterplane: the cross-section the water cuts, and its second moment.

**Why this is a dedicated slice and not a layer of the volume grid.** `I ~ r^4`
for a second moment, so the shape of the cross-section matters more here than
anywhere else in the project -- but that is NOT the reason for the slice, and
saying so precisely matters because the first version of this task gave the
wrong one. The recorded justification was a 2.66x discrepancy between the
coarse layer and a fine slice; re-measured, that figure compared the coarse
layer's SOLID-ONLY waterplane against a fine slice's ENVELOPE waterplane -- two
different bodies. Like-for-like, envelope against envelope, the coarse layer
and a 512-sample slice agree to within half a percent on all three floating
seeds. It does not survive.

Two reasons do survive:

  * THE COARSE LAYER IS AT THE WRONG HEIGHT. Cell centres land where the grid
    puts them, not where the waterline is. On `pneunet_finger` the nearest
    centre is at 3.0436mm against a solved waterline of 3.2963mm, a quarter of
    a millimetre off. THAT PART DOES NOT ACTUALLY CARE -- its section is
    bit-identical at both heights, and constant across a 1.5mm sweep -- so this
    reason is a hazard rather than a measured error, and an earlier draft of
    this docstring claimed otherwise. It bites on a part whose cross-section
    changes within a cell, which is exactly the waisted shape
    `MAX_WATERPLANE_DRIFT` exists for.
  * #148's THIN-FEATURE BLINDNESS IS REAL. A wall thinner than a cell falls
    between centres and vanishes from the integral. None of the three seeds
    exhibits it at the waterline, which is exactly why a test built only on
    them would not catch it.

**The cavity classification comes from the COARSE grid's 3D fill, by lookup.**
A slice of the signed distance field sees only the solid, so on a sealed part
it would measure a waterplane full of holes and divide it by a submerged volume
computed on the envelope. The obvious repair -- flood-filling the slice in 2D
-- fails in the unsafe direction, because a 3D-sealed void is always
2D-enclosed and the converse is false: an open-topped cup sliced below its rim
reads 0 enclosed cells in 3D and 256 from a 2D fill, which is invented area,
a larger `BM`, a larger `GM`, and a capsizing part reported stable.

So each fine sample reads the 3D enclosed flag of the coarse cell it falls in.
Measured against a fine-fill/coarse-classify classifier at n=512, this moves
`I_min` by a few percent at most and -- the part that matters -- LOW on all
three seeds under either reading of what "solid" means for the fill, which
understates `BM` and therefore `GM`, and so never calls a capsizing part
stable. The exact percentages depend on how the hybrid is reconstructed and are
deliberately not quoted here; the SAFETY DIRECTION is what this rests on and it
reproduces both ways. It also cannot commit the cup error, because it never
runs a 2D fill at all.

**No convergence gate here, and non-monotonicity is why.** `I_min` against the
sample count does not settle monotonically -- verified at four different volume
resolutions, and at some of them n=128 is closer to n=1024 than n=512 is -- so
no fixed sample count can claim convergence and a two-slice gap would be
reading noise. `SLICE_SAMPLES` is stated rather than justified as converged,
and it is 512 because that is comfortably inside the range where the value
stops moving by more than a fraction of a percent, not because a sequence
proves it. The caller gates `GM` on something else entirely: how much the
answer moves when the SLICE HEIGHT moves by one cell of the volume grid, which
is the uncertainty the waterline itself carries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

__all__ = ["MAX_WATERPLANE_DRIFT", "SLICE_SAMPLES", "Waterplane",
           "metacentric_height", "waterplane_at"]

#: Samples along each axis of the slice.
#:
#: 512. An earlier draft of this design proposed 128 on the strength of "n=128
#: already converges I to four digits", which does not reproduce -- the value
#: does not settle monotonically, and at several volume resolutions n=128 lands
#: CLOSER to n=1024 than n=512 does. So neither number is justified by
#: convergence. 512 is chosen because the value moves by well under a percent
#: across the range above it, and because the cost allows three slices in one
#: analysis: measured 0.085-0.24s each on the floating seeds.
SLICE_SAMPLES = 512

#: How far the waterplane's own second moment may drift across one cell of the
#: volume grid before `GM` stops meaning anything, as a fraction.
#:
#: THIS IS THE TEST THAT CATCHES A NARROW WATERPLANE, and it exists because the
#: obvious test does not. Gating `GM` on `abs(GM) > its own spread` -- the
#: shape the horizontal-offset gate uses -- lets the waisted case straight
#: through: on two 30x30x10 boxes joined by a 3mm stalk the readings are
#: -19.52 / -19.52 / -12.21, so `abs(GM)` is 19.52 against a spread of 7.31 and
#: the flag comes back TRUE for a part whose `BM` is out by four orders of
#: magnitude. The commit that introduced that gate claimed it caught this case;
#: it did not, and rule 11 measured that before it shipped.
#:
#: `I_min` across the same three heights separates them completely. Measured:
#:
#:      waisted stalk      1.7e4 x
#:      60x60x12 raft      1.0000 x
#:      30x30x40 box       1.0000 x
#:
#: Four orders between the failing case and the sound ones, so the threshold is
#: not delicate. 0.25 is chosen well above the largest one-cell drift measured
#: on a real part -- 10.4% on `closing_gripper`, against 0.4% and 0.0% on the
#: other two seeds -- and far below the failure.
MAX_WATERPLANE_DRIFT = 0.25


@dataclass(frozen=True)
class Waterplane:
    """One horizontal cut through a floating part, at one height."""

    #: Height of the cut along `up`, mm.
    height_mm: float
    #: Area of the cut, mm^2. Zero when the plane misses the body entirely --
    #: which is a real case, not an error: see the flat-band note in `ws.py`.
    area_mm2: float
    #: Centroid of that area, mm, in part coordinates.
    centroid_mm: Tuple[float, float, float]
    #: The two PRINCIPAL second moments of area about the waterplane's own
    #: centroid, mm^4, smaller first.
    #:
    #: PRINCIPAL, NOT COORDINATE-AXIS, and that is the whole reason this
    #: returns eigenvalues. The second moment is a 2x2 tensor
    #: `[[I_xx, I_xy], [I_xy, I_yy]]`; when the product of area `I_xy` is
    #: non-zero -- the normal case for a blobby asymmetric part, which is the
    #: only kind this tool makes -- BOTH coordinate-axis moments exceed the
    #: minimum principal moment. Reporting `min(I_xx, I_yy)` therefore gives a
    #: `BM` and a `GM` that are too LARGE, which calls a capsizing part stable.
    #: Confirmed over 20k random positive-semidefinite tensors: the naive
    #: reading never understates the smaller eigenvalue and overstates it
    #: without bound.
    #:
    #: `I_xx` and `I_yy` are deliberately NOT returned. For a non-axis-aligned
    #: `up` they depend on the arbitrary in-plane basis this function picks, so
    #: they are gauge-dependent and mean nothing to a reader; the eigenvalues
    #: and the eigenvector direction are basis-independent and do.
    i_min_mm4: float
    i_max_mm4: float
    #: Direction of the WEAK axis -- the one `i_min_mm4` belongs to -- as a
    #: unit vector in part coordinates. This is the axis the part rolls about
    #: most easily, so it is the one the figure is about.
    weak_axis: Tuple[float, float, float]
    #: Samples along each axis, carried so a reader can see what it was.
    samples: int


def _in_plane_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Two orthonormal directions spanning the plane normal to `axis`.

    Arbitrary by construction -- there is no canonical choice -- which is
    exactly why `I_xx` and `I_yy` in this basis are not reported and only the
    eigenvalues and the eigenvector leave the function.
    """
    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(seed @ axis)) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    u = seed - (seed @ axis) * axis
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def waterplane_at(
    field,
    height_mm: float,
    up: Sequence[float],
    centres: np.ndarray,
    enclosed: np.ndarray,
    cell_mm: float,
    bounds: Tuple[Sequence[float], Sequence[float]],
    samples: int = SLICE_SAMPLES,
) -> Waterplane:
    """Cut the part at `height_mm` and measure the section.

    THE COARSE GRID IS PASSED IN, NOT REBUILT. `centres` and `enclosed` come
    from the `waterline()` call that solved for this height, and the cavity
    classification is a lookup into them. Re-deriving the sampling box here
    would make this function's answer a property of its own arithmetic rather
    than of the one the waterline was solved on -- which is #255, filed against
    a test in this very module's sibling for doing exactly that.

    `bounds` is the part's extent in the plane, used only to size the slice.
    """
    axis = np.asarray(up, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    u, v = _in_plane_basis(axis)

    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0])
                        for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    su, sv = corners @ u, corners @ v
    # One cell of margin so a section that reaches the box edge is not clipped.
    pad = cell_mm
    us = np.linspace(su.min() - pad, su.max() + pad, samples)
    vs = np.linspace(sv.min() - pad, sv.max() + pad, samples)
    du = float(us[1] - us[0])
    dv = float(vs[1] - vs[0])

    grid_u, grid_v = np.meshgrid(us, vs, indexing="ij")
    flat_u = grid_u.reshape(-1)
    flat_v = grid_v.reshape(-1)
    points = (flat_u[:, None] * u + flat_v[:, None] * v
              + float(height_mm) * axis)

    distance = np.asarray(field(points), dtype=np.float64).reshape(-1)
    # THE 2D ANALOGUE OF THE VOLUME GRID'S PARTIAL-CELL FRACTION, and the same
    # form: `clip(0.5 - d/pitch, 0, 1)`, so a sample whose cell straddles the
    # boundary contributes the part of it that is inside. A binary inside test
    # would quantise the section's edge to the sample pitch, and `I ~ r^4`
    # magnifies a boundary error fourfold.
    pitch = 0.5 * (du + dv)
    fraction = np.clip(0.5 - distance / pitch, 0.0, 1.0)

    # CAVITIES BY COARSE LOOKUP. Nearest coarse centre for each sample, then
    # its 3D enclosed flag. A sealed void is part of the displacing body, so it
    # is part of the waterplane too.
    if enclosed.any():
        tree_points = np.ascontiguousarray(centres)
        # Nearest-centre lookup on a regular grid: round the offset from the
        # grid origin to the nearest cell. Cheaper and exact for a lattice,
        # where a general nearest-neighbour search would be neither.
        origin = tree_points.min(axis=0)
        index = np.rint((points - origin) / cell_mm).astype(np.int64)
        shape = np.rint((tree_points.max(axis=0) - origin) / cell_mm).astype(np.int64) + 1
        inside = np.all((index >= 0) & (index < shape), axis=1)
        flat_index = np.zeros(len(points), dtype=np.int64)
        flat_index[inside] = np.ravel_multi_index(index[inside].T, tuple(shape))
        lookup = np.zeros(int(np.prod(shape)), dtype=bool)
        lattice = np.rint((tree_points - origin) / cell_mm).astype(np.int64)
        lookup[np.ravel_multi_index(lattice.T, tuple(shape))] = enclosed
        sealed = np.where(inside, lookup[flat_index], False)
        weight = np.maximum(fraction, sealed.astype(np.float64))
    else:
        weight = fraction

    cell_area = du * dv
    area = float(weight.sum() * cell_area)
    if area <= 0.0:
        return Waterplane(
            height_mm=float(height_mm), area_mm2=0.0,
            centroid_mm=(float("nan"),) * 3,
            i_min_mm4=0.0, i_max_mm4=0.0,
            weak_axis=(float("nan"),) * 3, samples=int(samples))

    mean_u = float((weight * flat_u).sum() / weight.sum())
    mean_v = float((weight * flat_v).sum() / weight.sum())
    ru = flat_u - mean_u
    rv = flat_v - mean_v
    i_uu = float((weight * rv * rv).sum() * cell_area)
    i_vv = float((weight * ru * ru).sum() * cell_area)
    i_uv = float(-(weight * ru * rv).sum() * cell_area)

    tensor = np.array([[i_uu, i_uv], [i_uv, i_vv]])
    values, vectors = np.linalg.eigh(tensor)
    weak = vectors[:, 0]

    centroid = mean_u * u + mean_v * v + float(height_mm) * axis
    return Waterplane(
        height_mm=float(height_mm), area_mm2=area,
        centroid_mm=tuple(float(c) for c in centroid),
        i_min_mm4=float(values[0]), i_max_mm4=float(values[1]),
        weak_axis=tuple(float(c) for c in (weak[0] * u + weak[1] * v)),
        samples=int(samples))


def metacentric_height(section: Waterplane, floating) -> Optional[float]:
    """`GM = KB + BM - KG` for one section and the waterline it was cut at.

    HERE RATHER THAN IN THE HANDLER, and that placement is the whole reason
    this function exists. The first version of #260 assembled GM inline in
    `_run_waterline`, and the mutation round caught what that costs: a test
    that wants to check the assembly has to re-implement it, so flipping the
    sign of `BM` in the handler failed no test at all. That is #255 exactly --
    a test proving a property of its own copy -- committed a second time in the
    commit that cites it. Logic with an answer that can be wrong goes where a
    test can call it.

    `None` when the plane misses the body. That is not an error: a part whose
    waterline is a flat BAND has its surface in empty space between two bodies,
    and the honest answer there is that neither the floating criterion nor the
    submerged one applies -- not `KB - KG`, which is what the arithmetic would
    quietly collapse to with `I` exactly zero.
    """
    if section.area_mm2 <= 0.0:
        return None
    axis = np.asarray(floating.up, dtype=np.float64)
    kb = float(np.asarray(floating.centre_of_buoyancy_mm) @ axis)
    kg = float(np.asarray(floating.centre_of_mass_mm) @ axis)
    bm = section.i_min_mm4 / floating.submerged_mm3
    return kb + bm - kg
