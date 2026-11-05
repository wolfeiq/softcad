"""Tier-1 tetrahedralization: a coarse tet mesh sampled straight off the
SDF, with no meshing library in the loop.

Method: lay a regular background grid over the field's bounds, split each
cell into 6 tets (the standard Freudenthal/Kuhn subdivision, which tiles
without cracks between neighbouring cells), and keep the tets whose
centroid is inside the field. Material is sampled per-tet at the centroid,
from the same co-located field the geometry came from.

This is deliberately crude — it stair-steps the boundary rather than
conforming to it. That is the accepted Tier-1 tradeoff: it answers
"roughly how does this bend" in milliseconds and never blocks on a mesher.
Tier 2 (M4) uses a real conforming tet mesh when accuracy matters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import warnings

import numpy as np

from . import diagnostics
from .inclusion import inclusion_mask
from ..mesh.marching_cubes import _auto_bounds
from ..fields.domain import outward_bounds

# The 6-tet split of a unit cube. Vertices are indexed by their (i,j,k)
# corner offsets flattened as i*4 + j*2 + k. Every tet includes the cube's
# main diagonal (corner 0 to corner 7), which is what makes the split
# consistent across shared faces.
_CUBE_TETS = np.array(
    [
        [0, 1, 3, 7],
        [0, 1, 5, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
        [0, 2, 6, 7],
        [0, 2, 3, 7],
    ],
    dtype=np.int64,
)


#: Corner-index bit for each axis, given the corner ordering
#: `[[i, j, k] for i in (0,1) for j in (0,1) for k in (0,1)]`, i.e.
#: `index = 4i + 2j + k`. Mirroring an axis flips that bit.
_MIRROR_BIT = {"x": 4, "y": 2, "z": 1}


def mirrored_cube_tets(axis: str) -> np.ndarray:
    """The 6-tet cell split, reflected across `axis`.

    Why this exists. The Kuhn split gives every cell the same main diagonal,
    which is what makes it conforming — and also what makes it *chiral*.
    Reflecting the mesh maps that diagonal onto a different one, so two
    thirds of elements have no mirror partner and the discretisation carries
    a fixed directional bias even when every node is placed symmetrically.
    Measured: 66.7% of elements unpaired, identical at every resolution, so
    refinement cannot remove it.

    Meshing a part and its mirror image on *mirrored splits* makes the two
    biases exact reflections of each other. A quantity that flips sign with
    the geometry can then be differenced against its own mirror and the bias
    cancels identically rather than approximately — which is the only way to
    measure an effect smaller than the bias on an asymmetric part, where
    there is no symmetry to fold a half-model along.

    Reflection reverses handedness, so two corners are swapped to restore
    positive volume; an inverted element would otherwise contribute energy
    with the wrong sign.
    """
    if axis not in _MIRROR_BIT:
        raise ValueError(f"axis must be one of {sorted(_MIRROR_BIT)}, got {axis!r}")
    flipped = _CUBE_TETS ^ _MIRROR_BIT[axis]
    return flipped[:, [0, 2, 1, 3]]


def _symmetric_split_tets(corners, cell_idx, counts, axis: str) -> np.ndarray:
    """Cut each cell so the *element set* is its own mirror image.

    `mirrored_cube_tets` cancels the chirality by solving twice and
    averaging. This removes it instead, in one solve, by cutting the two
    halves with opposite handedness: cells below the mid-plane keep the
    normal split, cells above take the reflected one. Reflection maps cell
    `k` to cell `K-1-k`, so it maps the normal-split half onto the
    reflected-split half and the mesh onto itself.

    **Why this stays conforming**, which is the part that could have failed.
    Two cells meeting across the mid-plane share a face that *lies in* the
    plane, and a reflection fixes that plane pointwise — so it fixes the
    face's diagonal too. Checked rather than argued: the normal split cuts
    its `k=1` face along the corner-(0,0)–(1,1) diagonal, and the reflected
    split cuts its `k=0` face along the same one. Both sides agree on the
    cut, so no face is left hanging.

    **The mid-plane must be a cell boundary**, which means an even cell
    count along `axis`. With an odd count the middle layer maps to *itself*,
    and a 6-tet Kuhn split is not its own mirror image, so that layer would
    carry the full bias while the rest carried none — a mesh that looks
    symmetric everywhere except one seam, which is worse than a uniform
    bias because it is localised where the plane of interest is. Refused
    rather than rounded, since silently changing the resolution would move
    every other number the caller is comparing against.
    """
    index = {"x": 0, "y": 1, "z": 2}[axis]
    count = int(counts[index])
    if count % 2 != 0:
        raise ValueError(
            f"a symmetric split needs an even number of cells along {axis}, "
            f"got {count}: the mid-plane must fall on a cell boundary, or "
            f"the middle layer mirrors onto itself and keeps the full "
            f"chirality bias. Adjust `resolution` or pass explicit `bounds`."
        )

    below = cell_idx[:, index] < count // 2
    mirrored = mirrored_cube_tets(axis)
    tets = np.empty((len(corners), 6, 4), dtype=np.int64)
    tets[below] = corners[below][:, _CUBE_TETS]
    tets[~below] = corners[~below][:, mirrored]
    return tets.reshape(-1, 4)


@dataclass(frozen=True)
class ComponentSelection:
    """Observed background-tet selection, not complete authored-volume evidence.

    Volumes sum absolute tetrahedron determinants divided by six in rest coordinates,
    in mm^3. No removed component is classified as debris or an intended body.
    Zero removal only means all observed candidate tetrahedra were retained;
    centroid sampling can still miss geometry before this record is made.
    """

    component_count: int
    candidate_tet_count: int
    retained_tet_count: int
    discarded_tet_count: int
    candidate_volume_mm3: float
    retained_volume_mm3: float
    discarded_volume_mm3: float

    @property
    def schema_version(self) -> int:
        return 1

    @property
    def policy(self) -> str:
        return "largest_face_connected_by_tet_count"

    @property
    def basis(self) -> str:
        return "centroid-selected background tetrahedra before component filtering"

    @property
    def scope(self) -> str:
        return "retained_component" if self.discarded_tet_count else "all_observed_tetrahedra"

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "policy": self.policy,
            "component_count": self.component_count,
            "candidate_tet_count": self.candidate_tet_count,
            "retained_tet_count": self.retained_tet_count,
            "discarded_tet_count": self.discarded_tet_count,
            "candidate_volume_mm3": self.candidate_volume_mm3,
            "retained_volume_mm3": self.retained_volume_mm3,
            "discarded_volume_mm3": self.discarded_volume_mm3,
            "scope": self.scope,
            "basis": self.basis,
        }


@dataclass
class TetMesh:
    vertices: np.ndarray          # (n_verts, 3)
    tets: np.ndarray              # (n_tets, 4) indices into vertices
    youngs_modulus: np.ndarray    # (n_tets,) Pa, sampled at each tet centroid
    density: np.ndarray           # (n_tets,) kg/m^3
    poisson_ratio: np.ndarray     # (n_tets,)
    #: (n_tets,) bool — is this element inside a DECLARED rigid inclusion?
    #:
    #: `None` means the mesh was built without inclusion information, which is
    #: not the same as "no inclusions": a caller that never threads them
    #: through would otherwise be asserting every element is soft, which it
    #: has no basis for. Consumers must treat `None` as "behave as before"
    #: rather than as an all-False array.
    #:
    #: Defaulted so the three existing construction sites keep working —
    #: this module, `tier2` and `compare`, all of which build a `TetMesh` by
    #: keyword. (`fab/usd.py` also names a TetMesh; it is `UsdGeom.TetMesh`,
    #: an unrelated pxr schema class, and is not a fourth site.)
    inclusion: Optional[np.ndarray] = None
    #: None means selection was not recorded (including manual/external meshes),
    #: not that no components were removed or that authored coverage is complete.
    component_selection: Optional[ComponentSelection] = None

    @property
    def n_verts(self) -> int:
        return len(self.vertices)

    @property
    def n_tets(self) -> int:
        return len(self.tets)


def tight_bounds(field, samples: int = 64) -> tuple:
    """A supported authored enclosure, or a sampled estimate for unknown fields.

    Meshing wants padding so the surface isn't clipped; tetrahedralizing
    wants the opposite, because padding is grid cells that fall outside the
    solid. On a slender part those wasted cells come out of the thin
    direction's budget, which is exactly where elements are needed most.
    Keep a known authored enclosure intact: re-tightening it around occupied
    samples could discard thin or disconnected components. It may be loose,
    especially for CSG; it is not a claim that this grid resolves the solid.
    The unknown-field fallback can miss features and is not a global bound.
    """
    domain = field.sublevel_bounds() if hasattr(field, "sublevel_bounds") else None
    if domain is not None:
        bounds = outward_bounds(domain)
        if bounds is None:
            raise ValueError("authored bounds cannot form a finite float32 sampling grid; rescale the design or pass explicit bounds")
        return bounds
    lo, hi = _auto_bounds(field)
    axes = [np.linspace(lo[d], hi[d], samples) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    values = np.asarray(field(grid.reshape(-1, 3)))
    inside = grid.reshape(-1, 3)[values < 0]
    if len(inside) == 0:
        raise ValueError("field has no interior to tetrahedralize")
    spacing = np.array([axes[d][1] - axes[d][0] for d in range(3)])
    return inside.min(axis=0) - spacing, inside.max(axis=0) + spacing


def _warn_if_part_underresolved(vertices, tets, cell_size) -> None:
    """Warn when the meshed part spans too few cells to be that part.

    Checked against the *occupied* extent, which is the only thing that says
    whether the geometry survived the grid. A part one cell thick has no
    interior node on that axis, so nothing carries a through-thickness
    gradient and a bending solve is not solving bending.
    """
    used = vertices[np.unique(tets)]
    if len(used) == 0:
        return
    occupied = used.max(axis=0) - used.min(axis=0)
    cells = occupied / np.asarray(cell_size, dtype=float)
    thinnest = float(cells.min())
    if thinnest >= MIN_PART_CELLS:
        return
    axis = "xyz"[int(np.argmin(cells))]
    diagnostics.warn(
        f"the meshed part spans {thinnest:.2f} cells along {axis}, below the "
        f"{MIN_PART_CELLS} it needs to be represented at all. `min_cells` "
        "floors the count across the *bounds*; with `bounds` much larger than "
        "the geometry that floor does not reach the part. Measured on a "
        "60x10x8 box, cubic bounds at resolution 8 gave a three-tetrahedron "
        "fragment carrying 6% of the volume — and a solve on it returns "
        "deflections that look entirely reasonable. Pass `bounds=None` to use "
        "`tight_bounds` and its authored enclosure when available, or raise `resolution`.",
        kind=diagnostics.PART_UNDERRESOLVED, value=thinnest,
        # 4 rather than 3: `diagnostics.warn` adds a frame of its own, so this
        # points at the same caller the bare `warnings.warn(..., stacklevel=3)`
        # pointed at. A warning that blames the wrong line is worse than one
        # with no location — the innocent line it names is the one that gets
        # edited.
        stacklevel=4,
    )


def cell_elongation(vertices) -> float:
    """Longest grid cell dimension over the shortest, recovered from a mesh.

    The grid spacing is the median gap between distinct coordinate values on
    each axis, which is exact for the uniform grid this module builds. Public
    because the number belongs to any consumer of a solve, not just to the
    mesher: `report.TIER_ENVELOPES` is characterised on near-cubic cells and
    a caller with only a `TetMesh` in hand has no other way to find out where
    it stands. Verified to reproduce the grid values it is derived from at
    1.63, 2.15, 3.34, 6.01 and 6.67.

    Returns 1.0 for a mesh too degenerate to have a spacing on some axis,
    which is the neutral answer — that mesh has a bigger problem, and
    `MIN_PART_CELLS` is what reports it.
    """
    points = np.asarray(vertices, dtype=float)
    dims = []
    for axis in range(3):
        unique = np.unique(np.round(points[:, axis], 6))
        if len(unique) < 2:
            return 1.0
        dims.append(float(np.median(np.diff(unique))))
    dims = np.asarray(dims)
    if dims.min() <= 0.0:
        return 1.0
    return float(dims.max() / dims.min())


def _warn_if_cells_elongated(cell_size) -> None:
    """Warn when the cells are too stretched for the recorded envelope.

    Reported on the grid rather than on the built tets, because every tet in a
    cell inherits the cell's proportions — measuring the tets would say the
    same thing less directly.
    """
    cell = np.asarray(cell_size, dtype=float)
    if not np.all(cell > 0):
        return
    elongation = float(cell.max() / cell.min())
    if elongation <= CELL_ELONGATION_WARN:
        return
    diagnostics.warn(
        f"tet cells are {elongation:.2f}x longer than they are thin "
        f"({np.round(cell, 2).tolist()} mm). The recorded Tier 1 envelope of "
        "0.36-0.56 of closed form was characterised on near-cubic cells; "
        "measured on an Ecoflex cantilever, the same beam reads 0.517 at "
        "elongation 2.15, 0.409 at 3.34 and 0.237 at 6.01 — the last is 40% "
        "below the band this project quotes. `min_cells` floors the thin axes "
        "and a coarse `resolution` leaves the long one coarse, which is what "
        "stretches them. Raise `resolution` until the cells are nearer cubic, "
        "or treat the deflection as uncharacterised rather than as inside the "
        "envelope.",
        kind=diagnostics.CELL_ELONGATION, value=elongation,
        stacklevel=4,
    )


#: Cell elongation (longest edge / shortest) above which the recorded Tier 1
#: accuracy envelope no longer describes the solve.
#:
#: `tetrahedralize`'s own docstring says proportional counts keep cells
#: "near-cubic", because "anisotropic cells would make the solve stiffer in one
#: direction for no physical reason". `min_cells` then floors the thin axes,
#: which is necessary — and which *creates* the anisotropy it warned about,
#: for any part slender enough or any resolution low enough that the long axis
#: is coarse while the thin ones are held at the floor.
#:
#: Measured as fraction of `FL^3/3EI + FL/kGA` on Ecoflex cantilevers, each on
#: default bounds with a verified plateau over load:
#:
#:      case            cell dims (mm)        elongation   ratio
#:      L=30  res 9     3.35 x 2.60 x 2.05        1.63     0.500
#:      L=60  res 14    4.33 x 2.52 x 2.02        2.15     0.517
#:      L=60  res 9     6.73 x 2.52 x 2.02        3.34     0.409
#:      L=60  res 5    12.11 x 2.52 x 2.02        6.01     0.237
#:      L=120 res 9    13.62 x 2.54 x 2.04        6.67     0.210
#:
#: Monotone in elongation across two geometries and three resolutions, and it
#: is elongation rather than shape: the **same** 60mm beam reads 0.517, 0.409
#: and 0.237 as its cells stretch. The recorded envelope is **0.36-0.56**, so
#: the last two rows sit 40% below the band the project quotes — on the
#: default path, with correct volume, and no other complaint.
#:
#: 4.0 sits between the last in-band row (3.34) and the first out-of-band one
#: (6.01). It warns rather than refuses: an elongated mesh is not wrong, it is
#: outside what has been characterised.
CELL_ELONGATION_WARN = 4.0

#: Cells the *part* must occupy along its thinnest axis before the mesh is
#: reported as describing it.
#:
#: `min_cells` already floors the cell count per axis, and its docstring
#: explains why: one element through a thickness cannot represent the strain
#: gradient that *is* bending, and the beam reads about 30x too compliant. But
#: it floors cells across the **bounds**, not across the **part**, so an
#: explicit `bounds` far larger than the geometry defeats it silently. Nothing
#: checked that the floor it promises actually held.
#:
#: Measured on a 60 x 10 x 8 box drawn at three resolutions:
#:
#:      bounds                  res   meshed extent          volume / nominal
#:      former sampled bounds   8-20  60.57 x 10.10 x 8.06   1.027
#:      authored box bounds     8-20  60.00 x 10.00 x 8.00   1.000
#:      (+/-34, +/-8)           14    58.29 x  8.00 x 8.00   0.777
#:      (+/-34) cubic            8     8.50 x  8.50 x 17.0   **0.064**
#:      (+/-64) cubic            8     -- raises "no tets inside the field"
#:
#: The default path is exact to 3% at every resolution. The third row is a
#: three-tetrahedron fragment carrying 6% of the part, returned as a valid
#: mesh with no complaint — and a solve on it produces deflections that look
#: entirely reasonable. Only when the bounds get loose enough that *nothing*
#: is inside does the existing check fire, which is far too late.
MIN_PART_CELLS = 2

def tetrahedralize(
    field,
    resolution: int = 16,
    bounds=None,
    default_E: float = 1.0e5,
    min_cells: int = 4,
    mirror_split: Optional[str] = None,
    symmetric_split: Optional[str] = None,
    inclusions=None,
) -> TetMesh:
    """Build a coarse tet mesh of `field`'s interior.

    `resolution` is the number of grid cells along the longest axis; the
    other axes get proportional counts so cells stay near-cubic (anisotropic
    cells would make the solve stiffer in one direction for no physical
    reason).

    `symmetric_split` cuts the two halves either side of the mid-plane with
    opposite handedness, so the element set is its own mirror image and the
    Kuhn split's chirality bias is not there to be cancelled. Verified
    element-for-element against node positions, not centroids. Prefer it to
    `mirror_split` when the part has a symmetry plane, since it costs one
    solve rather than two — but read the limit: it removes the **mesh's**
    share of the asymmetry only. On a symmetric beam the spurious even
    component of `u_z` fell from 8.84% of peak to 0.95%, and the remainder
    is XPBD's sequential constraint ordering, which moves when the tet array
    is permuted and does not move with more iterations. **A symmetric
    control is still mandatory**; this lowers the floor, it does not remove
    it. Requires an even cell count along the axis, and refuses otherwise.

    `min_cells` floors every axis' count. Proportional counts alone starve
    slender parts: a 100x10x10 beam at `resolution=20` gets a single element
    through its thickness, and one layer of linear tets cannot represent the
    through-thickness strain gradient that *is* bending — the beam then
    reads as roughly 30x too compliant. A floor of 4 keeps thin directions
    resolvable no matter the aspect ratio.
    """
    if bounds is None:
        bounds = tight_bounds(field)
    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)

    extent = hi - lo
    longest = float(extent.max())
    counts = np.maximum(np.round(extent / longest * resolution).astype(int), min_cells)

    axes = [np.linspace(lo[d], hi[d], counts[d] + 1) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    grid_shape = grid.shape[:3]
    vertices = grid.reshape(-1, 3)

    # cell corner -> flat vertex index
    strides = np.array([grid_shape[1] * grid_shape[2], grid_shape[2], 1])
    cell_idx = np.stack(
        np.meshgrid(*[np.arange(counts[d]) for d in range(3)], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    corner_offsets = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    corners = (cell_idx[:, None, :] + corner_offsets[None, :, :]) @ strides  # (n_cells, 8)

    # `mirror_split` reflects the cell subdivision, which is chiral: see
    # `mirrored_cube_tets`. Node positions are untouched, so the two meshes
    # occupy the same space and differ only in how each cell is cut.
    if symmetric_split is not None:
        if mirror_split is not None:
            raise ValueError(
                "mirror_split and symmetric_split cannot both be set: one "
                "reflects the whole split, the other reflects half of it"
            )
        tets = _symmetric_split_tets(corners, cell_idx, counts, symmetric_split)
    else:
        split = _CUBE_TETS if mirror_split is None else mirrored_cube_tets(mirror_split)
        tets = corners[:, split].reshape(-1, 4)

    centroids = vertices[tets].mean(axis=1)
    inside = np.asarray(field(centroids)) < 0
    tets = tets[inside]
    if len(tets) == 0:
        raise ValueError("no tets inside the field — try a higher `resolution` or explicit `bounds`")
    centroids = centroids[inside]

    keep, component_selection = select_largest_face_connected_component(vertices, tets)
    if component_selection.discarded_tet_count:
        selected = component_selection
        diagnostics.warn(
            f"Automatic component selection retained {selected.retained_tet_count} of "
            f"{selected.candidate_tet_count} observed tetrahedra from "
            f"{selected.component_count} face-connected components, choosing by tet count. "
            f"Discarded {selected.discarded_tet_count} tetrahedra "
            f"({selected.discarded_volume_mm3:.6g} mm^3); retained geometric mesh volume "
            f"is {selected.retained_volume_mm3:.6g} mm^3 of "
            f"{selected.candidate_volume_mm3:.6g} mm^3 observed before filtering. "
            "Structural results describe the retained component, not the whole authored "
            "design. Removed components may be intended bodies or sampling debris; "
            "these sampled mesh volumes do not establish complete geometry coverage.",
            kind=diagnostics.COMPONENT_REMOVAL,
            value=(selected.discarded_volume_mm3 / selected.candidate_volume_mm3
                   if selected.candidate_volume_mm3 > 0 else None),
        )
    tets = tets[keep]
    centroids = centroids[keep]

    # Verify the floor `min_cells` promises, on the result rather than on the
    # bounds it was computed from. See `MIN_PART_CELLS`.
    _warn_if_part_underresolved(vertices, tets, extent / counts)
    _warn_if_cells_elongated(extent / counts)

    # drop now-unreferenced grid vertices and reindex
    used = np.unique(tets)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    tets = remap[tets]
    vertices = vertices[used]
    if field.material is not None:
        E = np.asarray(field.material.youngs_modulus(centroids), dtype=np.float64)
        rho = np.asarray(field.material.density(centroids), dtype=np.float64)
        nu = np.asarray(field.material.poisson_ratio(centroids), dtype=np.float64)
    else:
        E = np.full(len(tets), default_E)
        rho = np.full(len(tets), 1000.0)
        nu = np.full(len(tets), 0.45)

    tets = orient_positively(vertices, tets)
    # Evaluated at the same centroids the three material channels are, and
    # from each insert's OWN sdf rather than from the combined field, which
    # cannot answer it. Deliberately not `provenance.nearest_source`: its rule
    # gives an overlapped point to whichever leaf it is deepest inside, and an
    # insert is by construction the smaller body, so that would label
    # inclusion interiors as the surrounding soft part — backwards, and
    # silently.
    inclusion = inclusion_mask(inclusions, centroids)
    mesh = TetMesh(vertices=vertices, tets=tets, youngs_modulus=E, density=rho,
                   poisson_ratio=nu, inclusion=inclusion,
                   component_selection=component_selection)
    from .mesh_scope import observe_mesh
    observe_mesh(mesh)
    return mesh


#: Normalised element quality below which a tet is a sliver.
#:
#: `tet_quality` scales so a regular tetrahedron is 1.0 and a degenerate one
#: is 0. The background grid produces *near-identical* elements — a Kuhn
#: split measures **0.6568 to 0.6582, a 0.21% spread** across the whole mesh,
#: the spread coming from cells that are not exactly cubic — so this only
#: ever bites on a conforming mesh.
#:
#: It bites there hard. Measured on a grooved bellows:
#:
#:      mesh                  tets    min q    1st pct   median   q < 0.01
#:      grid                  4808   0.6568    0.6568   0.6568          0
#:      conforming           48418   9.0e-04   0.0344   0.6059        141
#:
#: (the grid's min and median agree to four figures; its true spread is
#: 0.6568-0.6582)
#:
#: The median is fine and the tail is not, which is why an average tells you
#: nothing. Those 141 elements stall Tier 2: `solve_static` gives up after 60
#: iterations at a residual force norm of **11.76 N**, against ~1e-07 on a
#: grid mesh of the same part, and raising `max_iterations` from 400 to 2000
#: changes nothing because it is not an iteration budget that runs out.
#:
#: tetgen's quality bound is on the radius-edge ratio, which does not exclude
#: slivers — a documented limitation of Delaunay refinement rather than a
#: setting that was missed.
MIN_TET_QUALITY = 0.01


def tet_quality(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Normalised shape quality per element: 1.0 regular, 0 degenerate.

    `volume / rms_edge^3`, scaled so a regular tetrahedron gives 1.0. Cheap,
    orientation-free, and it separates a sliver from a merely small element —
    which a volume threshold does not, since a fine mesh is all small
    elements.
    """
    p = np.asarray(vertices, dtype=np.float64)[tets]
    volume = np.abs(np.einsum("ij,ij->i", p[:, 1] - p[:, 0],
                              np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))) / 6.0
    edges = [np.linalg.norm(p[:, i] - p[:, j], axis=1)
             for i in range(4) for j in range(i + 1, 4)]
    rms = np.sqrt(np.mean(np.square(np.stack(edges, axis=1)), axis=1))
    return 6.0 * np.sqrt(2.0) * volume / np.maximum(rms ** 3, 1e-30)


def triangle_quality(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Normalised triangle quality: 1.0 equilateral, 0 degenerate.

    `4*sqrt(3)*area / sum(edge^2)`. Used to tell a bad *surface* apart from a
    bad volume fill, which matters because they have different fixes and only
    one of them is reachable.

    Measured on a grooved bellows, the boundary of each mesh:

        surface                triangles    min     1st pct   median  < 0.05
        marching cubes + tetgen    18466   7.0e-03   0.0717   0.8152     117
        background grid             3404   0.8150    0.8146   0.8660       0

    The grid's boundary is stair steps, so every triangle is half a square
    and none is degenerate. The conforming route's is not, and tetgen must
    conform to whatever it is handed.
    """
    p = np.asarray(vertices, dtype=np.float64)[faces]
    a = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    b = np.linalg.norm(p[:, 2] - p[:, 1], axis=1)
    c = np.linalg.norm(p[:, 0] - p[:, 2], axis=1)
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    return 4.0 * np.sqrt(3.0) * area / np.maximum(a ** 2 + b ** 2 + c ** 2, 1e-30)


def orient_positively(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Reorder any negatively-oriented tetrahedron so its volume is positive.

    **The Kuhn split emits half of them inverted, by construction.** The six
    tets of a cell alternate handedness, so three in six have `det < 0` —
    measured at 4346 of 8688 on a PneuNet at resolution 26, which is 50.0%.

    That went unnoticed for a long time because `XPBDSolver.__init__` fixed
    it, and fixed it *in place on the caller's mesh*. So a Tier 2 solve of a
    fresh mesh ran with half its elements inverted, while the same solve run
    after any Tier 1 solver had touched the mesh ran on a corrected one.
    Measured on the same part at 40 kPa: **40.2mm fresh against 1.69mm after
    a Tier 1 solver had been constructed** — a 24x swing with no error, no
    warning, and `converged=True` on both.

    Orienting here means every consumer gets a valid mesh and no solver has
    to mutate its input to get one. Reordering rather than dropping keeps the
    material: swapping two corners flips the sign and leaves the shape alone.
    """
    v = vertices[tets]
    signed = np.einsum("ij,ij->i", v[:, 1] - v[:, 0],
                       np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]))
    flipped = signed < 0
    if flipped.any():
        tets = tets.copy()
        tets[flipped] = tets[flipped][:, [0, 2, 1, 3]]
    return tets


def largest_face_connected_component(tets: np.ndarray) -> np.ndarray:
    """Indices of the tets in the largest face-connected group.

    Keeping a cell whenever its centroid is inside the field leaves debris
    on the stair-stepped boundary: tets joined to the body by a single
    vertex or edge rather than a shared face. Structurally those are
    dangling appendages — their outer vertices belong to one tet only, so
    almost nothing resists moving them, and any applied force flings them
    away from the body. That does not merely look wrong; it silently
    corrupts the reported result, because the deflection a caller reads is a
    maximum over vertices and the debris dominates it. On a coarse gripper
    finger these single-tet vertices reported 12mm of "deflection" while the
    actual structure bent 1.7mm.

    Face connectivity is the right criterion: two tets that share only a
    vertex or an edge can hinge freely about it and transmit no bending, so
    they are not one solid for simulation purposes even though they touch.
    """
    roots, labels, counts = _face_connected_components(tets)
    if not len(counts):
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(roots == labels[np.argmax(counts)])


def _face_connected_components(tets: np.ndarray):
    """Roots and counts using the existing union order and label tie policy."""
    faces = np.concatenate(
        [tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]
    )
    owner = np.tile(np.arange(len(tets)), 4)
    keys = np.sort(faces, axis=1)

    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys, owner = keys[order], owner[order]
    shared = np.all(keys[:-1] == keys[1:], axis=1)
    pairs = np.stack([owner[:-1][shared], owner[1:][shared]], axis=1)

    # union-find over tets, joined only through shared faces
    parent = np.arange(len(tets))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    roots = np.array([find(i) for i in range(len(tets))], dtype=np.int64)
    labels, counts = np.unique(roots, return_counts=True)
    return roots, labels, counts


def select_largest_face_connected_component(vertices: np.ndarray, tets: np.ndarray):
    """Return the legacy retained indices and evidence for exactly this filter.

    Selection remains by tet count, with the same smallest-root-label tie
    behavior as ``largest_face_connected_component``. Volume is reported, not
    used for ranking. Capture before reindexing or dropping candidate tets.
    """
    roots, labels, counts = _face_connected_components(tets)
    keep = (np.flatnonzero(roots == labels[np.argmax(counts)])
            if len(counts) else np.empty(0, dtype=np.int64))
    volumes = np.abs(tet_volumes(np.asarray(vertices, dtype=np.float64), tets))
    retained = np.zeros(len(tets), dtype=bool)
    retained[keep] = True
    selection = ComponentSelection(
        component_count=int(len(counts)),
        candidate_tet_count=int(len(tets)),
        retained_tet_count=int(len(keep)),
        discarded_tet_count=int(len(tets) - len(keep)),
        candidate_volume_mm3=float(volumes.sum()),
        retained_volume_mm3=float(volumes[retained].sum()),
        discarded_volume_mm3=float(volumes[~retained].sum()),
    )
    return keep, selection


def surface_faces(tets: np.ndarray) -> np.ndarray:
    """Triangles on the tet mesh's boundary — those belonging to exactly one
    tet. Interior faces are shared by two, so a simple occurrence count
    separates them.

    **The winding is not reliable.** These local orderings give outward
    normals only when the parent tet is positively oriented, and the Kuhn
    subdivision this mesher uses produces **exactly half** its tets inverted
    — 1536 of 3072 on a box, 15282 of 30564 on a hollow sphere. So half of
    these triangles are wound backwards.

    That was invisible for as long as the only consumer was a double-sided
    renderer, and it is fatal to anything that integrates over the surface:
    the signed volume of a box came out as `-2e-13` instead of 8000, the
    inward and outward halves cancelling almost exactly. Use
    `oriented_surface_faces` where the winding matters.
    """
    faces = np.concatenate(
        [
            tets[:, [0, 2, 1]],
            tets[:, [0, 1, 3]],
            tets[:, [0, 3, 2]],
            tets[:, [1, 2, 3]],
        ]
    )
    _, index, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    return faces[index[counts == 1]]


def oriented_surface_faces(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Boundary triangles wound consistently outward from the solid.

    Same faces as `surface_faces`, with the winding of each one corrected
    against the sign of its parent tet's volume. Needed by anything that
    integrates over the surface — an area-weighted normal, a flux, an
    enclosed volume — where half-inverted triangles cancel instead of
    summing.
    """
    tets = np.asarray(tets)
    if len(tets) == 0:
        return np.empty((0, 3), dtype=int)

    faces = np.concatenate(
        [
            tets[:, [0, 2, 1]],
            tets[:, [0, 1, 3]],
            tets[:, [0, 3, 2]],
            tets[:, [1, 2, 3]],
        ]
    )
    parent = np.tile(np.arange(len(tets)), 4)

    inverted = tet_volumes(vertices, tets) < 0.0
    flip = inverted[parent]
    faces = np.where(flip[:, None], faces[:, [0, 2, 1]], faces)

    _, index, counts = np.unique(np.sort(faces, axis=1), axis=0,
                                 return_index=True, return_counts=True)
    return faces[index[counts == 1]]


def _surface_components(vertices: np.ndarray, tets: np.ndarray):
    """`(faces, roots, outer_label)` for the boundary's connected shells.

    A hollow part's boundary is several closed surfaces — the outer skin and
    one per cavity — which are separate connected components, so the outer
    one is simply the component whose bounding box contains the others.

    Shared by `outer_surface_faces` and `cavity_surface_faces` rather than
    written twice. Duplicated logic between two callers has diverged three
    separate times in this project (`stiffness_scale`, the Ogden shape
    handling, `gradient_norm`), each time silently.
    """
    faces = oriented_surface_faces(vertices, tets)
    if len(faces) == 0:
        return faces, np.empty(0, dtype=int), None

    # union-find over faces joined by a shared edge
    parent = np.arange(len(faces))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]])
    owner = np.tile(np.arange(len(faces)), 3)
    keys = np.sort(edges, axis=1)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    keys, owner = keys[order], owner[order]
    shared = np.all(keys[:-1] == keys[1:], axis=1)
    for a, b in zip(owner[:-1][shared], owner[1:][shared]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    roots = np.array([find(i) for i in range(len(faces))])
    best, best_extent = None, -1.0
    for label in np.unique(roots):
        group = faces[roots == label]
        points = vertices[np.unique(group)]
        extent = float(np.prod(points.max(axis=0) - points.min(axis=0)))
        if extent > best_extent:
            best, best_extent = label, extent
    return faces, roots, best


def outer_surface_faces(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Just the outward-facing shell, dropping internal cavity walls.

    `surface_faces` returns *every* boundary face, which for a hollow part
    includes the walls of each internal cavity. That is what a solver wants —
    pressure acts on those walls — but drawing them puts the chamber
    structure on top of the outer skin, and a PneuNet gripper renders as a
    sawtoothed mess that reads as a broken mesh rather than as a hollow part.
    """
    faces, roots, outer = _surface_components(vertices, tets)
    if outer is None:
        return faces
    return faces[roots == outer]


def cavity_surface_faces(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """The internal cavity walls — every boundary shell except the outer one.

    The complement of `outer_surface_faces`, and what a pneumatic chamber's
    volume is bounded by. Empty for a solid part, which is the honest answer
    rather than an error: a part with no cavity has no cavity volume.
    """
    faces, roots, outer = _surface_components(vertices, tets)
    if outer is None:
        return faces
    return faces[roots != outer]


#: Smallest share of the part's volume a cavity may enclose before the mesh
#: has probably swallowed it.
#:
#: Measured: a bellows at `surface_resolution=32` produced a cavity of **4
#: nodes enclosing 0.0 mm^3** where the design is 924. A non-empty selection
#: is not a usable one.
MIN_CAVITY_VOLUME_FRACTION = 1e-4


def cavity_node_indices(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Indices of the nodes lying on internal cavity walls.

    Built for pressure loading, where the alternative is a hand-tuned box.
    That box decides whether a design is evaluable at all: sweeping seven
    PneuNet geometries, five had **no** box padding and resolution that both
    sealed the cavity and allowed a symmetric split — while one of the five
    had been measured successfully a session earlier with a box that was
    *asymmetric* in z. A parameter that arbitrary should not sit between a
    design and its answer.

    Taking the nodes from `cavity_surface_faces` removes it. The set is
    exactly the cavity wall by construction, so its area vectors cancel and
    `cavity_imbalance` is zero without tuning anything.

    Empty for a solid part, which is the honest answer rather than an error.
    """
    faces = cavity_surface_faces(vertices, tets)
    if len(faces) == 0:
        return np.empty(0, dtype=np.int64)
    nodes = np.unique(faces)

    # A non-empty cavity is not necessarily a usable one, and "did it find
    # anything" is the wrong question.
    #
    # Measured on a bellows meshed at `surface_resolution=32`: the mesh had
    # lost the chamber, and this returned **4 nodes enclosing 0.0 mm^3**
    # against a design volume of 924. Four is not zero, so an emptiness check
    # waved it through; the pressure load was then a no-op, the part did not
    # move at all, and the solve reported a residual of 4.8e-09 — a clean
    # number from a solve that did nothing.
    enclosed = abs(enclosed_volume(vertices, faces))
    body = float(np.abs(tet_volumes(vertices, tets)).sum())
    if body > 0 and enclosed < MIN_CAVITY_VOLUME_FRACTION * body:
        diagnostics.warn(
            f"the cavity found has {len(nodes)} nodes but encloses only "
            f"{enclosed:.4g} mm^3, {enclosed / body:.2%} of the part's "
            f"{body:.4g} mm^3. The mesh has very likely closed it up. "
            "Pressure applied here does almost nothing, and the solve will "
            "converge cleanly to no deformation — check `cavity_volume` "
            "against the volume you designed rather than checking that the "
            "selection is non-empty.",
            kind=diagnostics.CAVITY_COLLAPSED, value=enclosed / body,
        )
    return nodes


def enclosed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Volume enclosed by a closed triangulated surface, by the divergence
    theorem: `V = (1/6) sum (v0 x v1) . v2` over the triangles.

    **Sign carries the orientation and is deliberately not taken away.**
    `surface_faces` winds each triangle outward *from the solid*, which at a
    cavity wall points into the cavity — so a cavity's enclosed volume comes
    back **negative** with those faces, and a positive number means the
    surface is the outer skin. Returning `abs()` would hide a caller who has
    passed the wrong shell, and at a cavity that is the difference between
    inflating a chamber and collapsing it (see the pressure-sign note in
    `xpbd.py`).
    """
    if len(faces) == 0:
        return 0.0
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.einsum("ij,ij->i", np.cross(v0, v1), v2).sum() / 6.0)


def cavity_volume(vertices: np.ndarray, tets: np.ndarray) -> float:
    """Volume of the internal cavities, positive, in the mesh's own units.

    Zero for a solid part.
    """
    faces = cavity_surface_faces(vertices, tets)
    return abs(enclosed_volume(vertices, faces))


def tet_volumes(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    v0, v1, v2, v3 = (vertices[tets[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0) / 6.0


def mirror_symmetry_error(mesh, axis: str = "z") -> dict:
    """How far this mesh is from being mirror-symmetric about a plane.

    Returns `{"mean", "median", "max", "unpaired_fraction", "count_imbalance"}`
    with distances in the mesh's own units (mm).

    **Why this matters more than it sounds.** A part that is symmetric by
    construction must deform symmetrically, so any asymmetric component of
    the answer is error. That makes a symmetric control the cheapest noise
    floor available — but only if you know the mesh is the thing breaking
    the symmetry, and by how much.

    Measured on a mirror-symmetric PneuNet body meshed by marching cubes plus
    tetgen: **95.3% of nodes had no mirror partner within 0.01mm**, mean
    offset 0.411mm, and 9.6% more nodes on one side than the other — while
    the volume either side matched to 0.2%. The geometry was represented
    faithfully and the *discretisation* was not, which put a 0.065mm floor
    under a curl measurement of 0.056mm. The signal was smaller than the
    mesh's own asymmetry, and no element order or solver setting fixes that.

    So: before believing any small directional result from an asymmetric
    mesh, measure this and compare. If the number here is the same order as
    the effect being measured, the effect is not measurable.
    """
    from scipy.spatial import cKDTree

    index = {"x": 0, "y": 1, "z": 2}[axis]
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    mirrored = vertices.copy()
    mirrored[:, index] *= -1.0

    distances, _ = cKDTree(vertices).query(mirrored, k=1)
    coord = vertices[:, index]
    above = int((coord > 1e-9).sum())
    below = int((coord < -1e-9).sum())
    total = max(above + below, 1)

    # Element-level asymmetry, which node positions cannot see.
    #
    # This is the half that was missing and it is the half that mattered. A
    # background grid places nodes symmetrically, but splits each cell into
    # six tetrahedra sharing one main diagonal — and mirroring maps that
    # diagonal onto a *different* one, so the element connectivity is not
    # mirror-symmetric even when every node is.
    #
    # Measured on a PneuNet body symmetric by construction: node asymmetry
    # 0.0007mm, essentially perfect, while the symmetric control still
    # produced 0.243mm of spurious curl on a 0.650mm peak — 37% of the
    # deformation. Reporting only the node figure gave false confidence.
    centroids = vertices[np.asarray(mesh.tets)].mean(axis=1)
    mirrored_centroids = centroids.copy()
    mirrored_centroids[:, index] *= -1.0
    element_distances, _ = cKDTree(centroids).query(mirrored_centroids, k=1)

    return {
        "mean": float(distances.mean()),
        "median": float(np.median(distances)),
        "max": float(distances.max()),
        "unpaired_fraction": float((distances > 0.01).mean()),
        "count_imbalance": abs(above - below) / total,
        #: mean distance from each element's mirrored centroid to the nearest
        #: real element. Non-zero means the *discretisation* is asymmetric
        #: even where the nodes are not, which biases a symmetric part's
        #: answer in a fixed direction.
        "element_mean": float(element_distances.mean()),
        "element_unpaired_fraction": float((element_distances > 0.01).mean()),
    }
