"""Sampled waterplane sections and small-angle hydrostatic diagnostics.

The slice is evaluated at the requested height instead of borrowing the
nearest volume-grid layer. Its cavity classification comes from that grid's
3D fill; filling a slice in 2D would invent sealed volume in an open cup.
Both the partial-cell weights and the cavity lookup are approximations. Their
errors have no established universal direction or physical bound.

``sampled_metacentric_evidence`` keeps grid variation and section sensitivity
visible without treating either as magnitude qualification. The separate
supported polyhedral model in ``hydrostatics`` integrates its own displacement,
centroids and section coherently; it never borrows a sampled waterline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

__all__ = ["MAX_WATERPLANE_DRIFT", "SLICE_SAMPLES", "Waterplane",
           "metacentric_height", "waterplane_at", "sampled_metacentric_evidence"]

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

#: Legacy 25% section-drift diagnostic, retained for Python compatibility.
#: It is not an error bound and does not qualify a sampled GM magnitude.
#: It measures section-height sensitivity, not GM error. Passing it does not
#: establish that the sampled waterline is in the correct section.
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

    `bounds` holds the volume grid's cell-centre extrema, not the part's
    geometric extent or the outer cell faces. It sizes the slice, which adds
    a full-cell margin before sampling.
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

    `None` when the plane misses the body. An empty gap between disconnected
    bodies is one cause; a sampled near-flat root flag alone does not prove
    that geometry. An empty section must not silently collapse GM to KB - KG.
    """
    if section.area_mm2 <= 0.0:
        return None
    axis = np.asarray(floating.up, dtype=np.float64)
    kb = float(np.asarray(floating.centre_of_buoyancy_mm) @ axis)
    kg = float(np.asarray(floating.centre_of_mass_mm) @ axis)
    bm = section.i_min_mm4 / floating.submerged_mm3
    return kb + bm - kg


def sampled_metacentric_evidence(field, coarse, fine) -> dict:
    """Keep four observed readings; none is a bound on physical GM error.

    Each grid's central reading uses its own waterline, displacement and
    centroids. The fine-grid +/- one-pitch probes hold those volume integrals
    fixed, so they measure section sensitivity only, not alternate equilibria.
    Missing readings prevent a statement that all sampled signs agree.
    """
    def at(floating, height):
        if not floating.floats or floating.grid is None or not np.isfinite(height):
            return None, None
        section = waterplane_at(field, height, floating.up, floating.grid.centres,
                                floating.grid.enclosed, floating.cell_mm,
                                floating.grid.bounds)
        gm = metacentric_height(section, floating)
        return (float(gm) if gm is not None and np.isfinite(gm) else None), section

    centre, section = at(fine, fine.waterline_mm)
    low, section_low = at(fine, fine.waterline_mm - fine.cell_mm)
    high, section_high = at(fine, fine.waterline_mm + fine.cell_mm)
    coarse_gm, _ = at(coarse, coarse.waterline_mm)
    readings = [coarse_gm, centre, low, high]
    finite = [value for value in readings if value is not None]
    interval = [min(finite), max(finite)] if finite else None
    if len(finite) != len(readings) or coarse.root_is_interval or fine.root_is_interval:
        sign = "unavailable"
    elif min(finite) > 0:
        sign = "positive"
    elif max(finite) < 0:
        sign = "negative"
    else:
        sign = "mixed_or_zero"
    local = [value for value in (low, centre, high) if value is not None]
    moments = [item.i_min_mm4 for item in (section_low, section, section_high)
               if item is not None and item.area_mm2 > 0]
    legacy_guard = (
        len(local) == 3 and len(moments) == 3 and min(moments) > 0
        and max(moments) / min(moments) <= 1 + MAX_WATERPLANE_DRIFT
        and abs(centre) > max(local) - min(local))
    return {"gm_mm": centre, "section": section, "range_mm": interval,
            "sign": sign, "legacy_guard_passed": bool(legacy_guard),
            "coarse_gm_mm": coarse_gm}
