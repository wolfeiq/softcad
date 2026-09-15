"""Where a floating part sits in the water, and whether it floats as drawn.

**The half `buoyancy()` declined, in a note it shipped until this landed.**
That note said a floating part "needs a waterline solve and a metacentric
criterion -- and nothing here does that", and `buoyancy.py`'s own module
docstring said the same. Two sites, not three: `SweepPanel.tsx` contrasts the
submerged stability rule against the floating one but never claims the
calculation is missing. A surface swimmer lives in that half, and the target
morphology is a swimmer (Mary, 2026-09-13). The `ws.py` note now points here
and names what is still absent.

**FLOATING IS A CAVITY PHENOMENON IN THIS TOOL, and that is measured, not
assumed.** Every material preset is denser than fresh water -- `PRESETS` run
1040 to 2700 kg/m^3 against `FRESH_WATER_KG_M3` -- so a solid part of any
shipped material sinks and gets the refusal. Three of the seven seeds float
anyway, under the default SEALED reading, because their chambers are air. That
makes the cell-size leak warning matter more here than it does for a submerged
part: a cavity too thin-walled for the grid to see does not shift a number
here, it changes the verdict from floats to sinks.

**THE METACENTRIC CRITERION IS NOT HERE, deliberately.** `GM = KB + BM - KG`
with `BM = I_waterplane / V_submerged` is the right criterion and it is a
separate task, because the waterplane integral has a problem this module would
otherwise have to guess at: the sealed reading's displacing body is the
ENVELOPE, so its waterplane is the envelope cross-section, while a slice of the
signed distance field can only see the SOLID cross-section. Measured at the
solved waterline on `pneunet_finger`, resolution 48: 430 enclosed-void cells
against 448 part-solid ones. Those are two different bodies, and the obvious
repair -- flood-filling the slice in 2D -- fails in the unsafe direction,
because a 3D-sealed void is always 2D-enclosed but a 2D-enclosed region need
not be sealed. On an open-topped cup sliced below the rim the 3D mask finds no
enclosed cell and a 2D fill finds 256, which is invented waterplane area, hence
a larger `BM`, a larger `GM`, and a capsizing part reported stable.

So this module answers the vertical question completely and does not answer the
rotational one at all. Everything here is a reduction over the same
cell-centred grid `mass_properties` and `displaced_volume` already build.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .buoyancy import FRESH_WATER_KG_M3, GRAVITY_M_S2, SEA_WATER_KG_M3
from .fields.core import Field
from .measure import (MAX_CELLS, MAX_GROWTHS, _cell_size, _counts,
                      _enclosed_mask, _grow_until_contained)

__all__ = [
    "FRESH_WATER_KG_M3",
    "SEA_WATER_KG_M3",
    "PointBallast",
    "Waterline",
    "waterline",
]

#: How flat `V(z)` may be, as a fraction of the part's TOTAL displacement,
#: before the root is called an interval rather than a point. Nothing per-cell
#: enters it: the walk steps by `cell/8` and compares against
#: `FLAT_ROOT_FRACTION * displacing_mm3`.
#:
#: A part in two pieces with a gap -- or any part with an empty layer at the
#: level the water happens to reach -- has a `V(z)` that is exactly constant
#: across that layer, so every height in it satisfies the force balance. The
#: bisection still returns a number, and it is an EDGE of that range rather
#: than its midpoint. The search cannot stop INSIDE the band: `V(mid) <
#: required` has the same answer at every height in it, so one side of the
#: bracket walks the whole way across. That holds whether or not `V_flat`
#: happens to equal `required_mm3` -- if it does, the test is false throughout
#: and `high` descends to the low end; if it does not, the same thing happens
#: from whichever side. An earlier draft of this comment asserted that the two
#: can never be equal in floating point, which is a universal nothing here
#: tests and which the conclusion does not need. This said
#: "it is the midpoint of a range" until #245, which is why the ends are now
#: reported as `band_low_mm` and `band_high_mm` rather than a width and a
#: claim about the centre.
FLAT_ROOT_FRACTION = 1.0e-6


@dataclass(frozen=True)
class PointBallast:
    """A lump of ballast with mass and a position, and NO VOLUME.

    The zero-volume idealisation is the same one `buoyancy.Trim` makes and
    documents, and it fails in the same direction: a real insert displaces
    water, so it adds buoyancy this does not model, and its centroid cannot sit
    exactly where a point can. Both make the mass reported here a LOWER BOUND
    on what a real insert needs. Place it with `RigidInclusion` and re-run to
    check a real one.

    It changes `mass_g`, `centre_of_mass_mm` and therefore `required_mm3` and
    the horizontal offset. It does NOT change `displacing_mm3`, because a point
    pushes no water aside -- which is exactly why the part can SINK under
    ballast that a volumetric insert would float.
    """

    #: Grams. Must be positive; a negative ballast is not "remove material",
    #: it is a different question with a different answer, because removing
    #: material also removes displacement.
    mass_g: float
    #: Where it sits, mm, in the part's own frame. Nothing checks that this is
    #: INSIDE the part, and a caller may legitimately be asking what an
    #: external weight would do.
    #:
    #: `station_limit_mm` IS NOT THE THING TO COMPARE AGAINST, which is what
    #: this comment said until #275 and is how that defect got written: it is a
    #: supporting-plane distance, so a position within it can still be outside
    #: the solid. To know a point is inside, evaluate the field at it.
    position_mm: Tuple[float, float, float]


@dataclass(frozen=True)
class CoarseGrid:
    """The volume grid a `Waterline` was solved on, for a second integrator.

    Deliberately not the whole of `_grow_until_contained`'s output: carrying
    the fractions or the distances would invite a caller to redo the volume
    integral on it, and the volume integral has one home.
    """

    #: Cell centres, (N, 3), mm.
    centres: np.ndarray
    #: Whether each cell is inside an ENCLOSED void, (N,).
    enclosed: np.ndarray
    #: The sampling box, ((lo), (hi)), mm.
    bounds: Tuple[Tuple[float, float, float], Tuple[float, float, float]]
    #: Whether each cell is SOLID, (N,) -- the same mask `draft_mm` and
    #: `freeboard_mm` are measured over, and the same one `station_point_mm`
    #: is chosen from.
    #:
    #: CARRIED FOR #279, so a caller choosing where to put ballast can search
    #: the solid directly instead of being handed a single pre-chosen cell.
    #: The two placements this module has shipped were both one point picked
    #: by one rule -- furthest along the ray, then furthest by projection --
    #: and each was wrong in a regime the other was not. A caller that can see
    #: the whole mask can optimise for what it actually reports.
    #:
    #: `distance <= 0.0`, with the `fraction > 0.0` fallback for a part
    #: thinner than one cell, so on that fallback a cell here can be only
    #: PART solid and its centre can lie just outside the surface. Same
    #: caveat as `station_point_mm`, and for the same reason.
    #:
    #: `None` on the sinking path, where nothing downstream needs it.
    occupied: Optional[np.ndarray] = None


@dataclass(frozen=True)
class Waterline:
    """One part, one fluid, one attitude -- the vertical answer only."""

    #: The fluid, kg/m^3. A datasheet value; nothing here is measured.
    water_density_kg_m3: float
    #: The up axis, normalised. Draft and freeboard are projections on it.
    up: Tuple[float, float, float]
    #: Cells along the longest axis of the sampling box.
    resolution: int
    #: Whether enclosed voids were taken as flooded. `False` -- sealed -- is
    #: what makes a part float at all in this tool.
    cavities_flooded: bool

    #: Whether a waterline exists. False means the part sinks: there is no
    #: height at which it displaces its own weight.
    floats: bool
    #: Height of the water surface along `up`, mm, in the part's own frame.
    #: A COORDINATE, so it means nothing without the part beside it -- which is
    #: why the convergence gate sits on draft and freeboard instead.
    waterline_mm: float
    #: How deep the part sits: waterline less the lowest solid point, mm.
    draft_mm: float
    #: How much stands proud: highest solid point less the waterline, mm.
    freeboard_mm: float

    #: Displacement at the waterline, mm^3, and the whole body for comparison.
    submerged_mm3: float
    displacing_mm3: float
    #: The part's own mass, g.
    mass_g: float

    #: Centroid of the SUBMERGED PORTION ONLY, mm. Not the whole-envelope
    #: centroid `buoyancy()` uses -- that is the sentence this module exists
    #: for.
    centre_of_buoyancy_mm: Tuple[float, float, float]
    #: Centre of mass of the whole part, mm.
    centre_of_mass_mm: Tuple[float, float, float]
    #: Distance between those two IN THE HORIZONTAL PLANE, mm. The bisection
    #: balances vertical force only; a free body also needs B over G in plan,
    #: or it trims until they align and never floats in this attitude.
    horizontal_offset_mm: float
    #: The moment that offset produces, N.mm. `weight * offset`.
    trimming_moment_n_mm: float

    #: The ballast this solve carried, g. `0.0` when none, and then every
    #: figure above is bit-identical to the unballasted solve.
    #:
    #: `mass_g` above is the TOTAL that was balanced, part plus ballast, so the
    #: part's own mass is `mass_g - ballast_g`. Reported this way round because
    #: `mass_g` is what `required_mm3` comes from, and a reader checking the
    #: force balance should find the number that balances.
    ballast_g: float
    #: Where that ballast sat, mm. `None` when there was none.
    ballast_position_mm: Optional[Tuple[float, float, float]]

    #: Unit vector in the horizontal plane pointing from the centre of MASS to
    #: the centre of BUOYANCY -- the direction ballast has to go to level the
    #: part, because ballast pulls G toward itself and G must move toward B.
    #:
    #: `(0.0, 0.0, 0.0)` when the offset is exactly zero and on the sinking
    #: path. A caller must check `horizontal_offset_mm` against its own
    #: two-grid uncertainty before trusting this direction: the norm being
    #: small is precisely when the direction is noise.
    offset_direction: Tuple[float, float, float]
    #: How far the SOLID EXTENDS along `offset_direction`, measured in plan
    #: from the centre of mass, mm -- a supporting-plane distance, NOT the
    #: distance the ray from the centre of mass travels inside the part. The
    #: two differ without bound, and #275 is filed against the version of this
    #: comment that confused them: it said the figure was "SHORT by up to one
    #: cell -- the conservative direction", and it is LONG, by up to tens of
    #: cells, which UNDERSTATES the ballast needed.
    #:
    #: DO NOT BUILD A POSITION OUT OF THIS. `com + station_limit_mm *
    #: offset_direction` has NO GUARANTEE of being inside the part, and that is
    #: the point rather than any particular measurement: it is +0.53mm outside
    #: on the sponson fixture at resolution 64 and 5.4 cells outside on both
    #: shipped seeds that float with a resolved offset at 64/96. It is not
    #: universally outside -- `pneunet_finger`'s lands inside at every
    #: resolution tried, and the sponson's own does at 96. Landing inside is
    #: luck, not construction. `station_point_mm` is the position; this is only
    #: its lever arm.
    #:
    #: A CAP rather than a recommendation: ballast at the limit does the most
    #: work per gram, and a real insert has to sit where a mould can reach.
    #: `nan` on the sinking path.
    station_limit_mm: float
    #: The cell centre that ATTAINS `station_limit_mm`, mm -- an occupied cell,
    #: so it is inside the part, which is the whole point of reporting it.
    #:
    #: ONE CAVEAT ON "INSIDE", and it is a real branch rather than a
    #: formality: `occupied` is `distance <= 0.0`, but falls back to
    #: `fraction > 0.0` when no cell centre is interior at all -- a part
    #: thinner than a cell. On that branch the cell is only PART solid and its
    #: centre can lie outside the surface, measured at +2.30mm (0.40 cells) on
    #: a 0.8mm plate at resolution 10. So: inside by construction on the
    #: `distance <= 0` branch, and within about half a cell on the other.
    #:
    #: (That figure is the SHIPPED one. The plain-argmax cell of the same tied
    #: column reads +2.70mm; quoting it here would have described this field
    #: with a number this code does not produce, which rule 11 caught.)
    #:
    #: TIES ARE BROKEN TOWARD THE CENTRE OF MASS'S OWN HEIGHT. With an
    #: axis-aligned `up` the whole in-plane column ties exactly, and taking the
    #: first would make this a property of array order -- see the computation.
    #:
    #: `None` on the sinking path and when the offset is exactly zero.
    station_point_mm: Optional[Tuple[float, float, float]]

    #: True when `V(z)` is flat at the root, so the waterline is a range.
    root_is_interval: bool
    #: The ENDS of that range, mm, and they are reported rather than a claimed
    #: midpoint. `V(z)` is exactly constant across an empty layer, so
    #: `V_flat` never equals `required_mm3` in floating point and the bisection
    #: walks THROUGH the band to one of its edges, because `V(mid) < required`
    #: has the same answer everywhere in it -- measured on the two-body
    #: fixture, `band_high_mm` came back bit-identical to `waterline_mm`, i.e.
    #: not one step was taken upward. `interval_mm` was therefore right while
    #: the position was half a width out, and a reader told "the figure is the
    #: middle" reconstructed the band half its own width away.
    #:
    #: Equal to `waterline_mm` on both sides when the root is a point.
    band_low_mm: float
    band_high_mm: float
    #: The width of that range, mm. Zero when the root is a point.
    interval_mm: float
    #: True when the waterline sits within one cell of the top of the body,
    #: so the part floats awash and the surface is at the noise floor.
    awash: bool
    #: The grid's cell size, mm -- the scale every figure here is uncertain by.
    cell_mm: float

    #: The sampling grid this answer came from: cell centres, the 3D enclosed
    #: mask, and the bounds, carried so a downstream integrator does not
    #: re-derive them.
    #:
    #: CARRIED RATHER THAN REBUILT BECAUSE OF #255, which was filed against a
    #: test in this module's own suite for re-deriving the grid and then
    #: asserting a property of its own copy. A waterplane measured on a
    #: different sampling box from the one the waterline was solved on is a
    #: property of two bodies, not one -- the same mistake one level up.
    #:
    #: `None` on the sinking path, where there is no waterline to cut at.
    grid: Optional["CoarseGrid"] = None

    @property
    def submerged_fraction(self) -> float:
        """Displacement at the waterline over the whole body's."""
        return self.submerged_mm3 / self.displacing_mm3


def waterline(
    field: Field,
    resolution: int = 64,
    bounds: Optional[Tuple] = None,
    max_growths: int = MAX_GROWTHS,
    up: Sequence[float] = (0.0, 0.0, 1.0),
    water_density_kg_m3: float = FRESH_WATER_KG_M3,
    cavities_flooded: bool = False,
    ballast: Optional[PointBallast] = None,
) -> Waterline:
    """Solve `rho_water * V_submerged(z) = M` for the height `z`.

    ONE SAMPLING PASS, like `displaced_volume` and for the same reason: the
    centre of buoyancy and the centre of mass have to be points on one grid or
    their separation means nothing.

    THE BISECTION IS SOUND BECAUSE OF THE FORM `V(z)` TAKES HERE. Each cell
    contributes `(its solid fraction) x clip(0.5 + (z - z_centre)/cell, 0, 1) x
    cell^3` -- the part of that cell below the surface -- which is continuous
    and piecewise-linear in `z`, so the sum is too, and every term is
    non-decreasing. Measured on `closing_gripper`'s real resolution-64 grid:
    minimum forward difference exactly 0.0 at 2000, 8000 and 32000 samples, and
    max jump per dz constant at 2031.4438 mm^2 across that 16x refinement --
    constant is what distinguishes Lipschitz-continuous from a staircase, whose
    jump would stay fixed while dz shrank. (Piecewise-linearity shows up as the
    second difference vanishing, but only to a tolerance: 99.12% of 8000
    samples within 1e-12, and 33.96% exactly. Quoting a bare percentage without
    its tolerance and sample count, as an earlier draft of this docstring did,
    states nothing checkable.)

    THE OBVIOUS ALTERNATIVE IS NOT SOUND. Counting cells whose CENTRE lies
    below `z` gives a staircase: still monotone, but discontinuous, so the root
    resolves only to half a cell and a bisection on it converges to a cell
    boundary rather than to the waterline.

    `up` NEED NOT BE AXIS-ALIGNED and the client can send any direction. The
    clipped-height fraction is the exact cube fraction only when it is; on an
    oblique axis it is a linear approximation to the piecewise-cubic
    plane-cuts-cube fraction. Still continuous and monotone, so the bisection
    holds, with an O(cell) error confined to the one-cell band at the surface
    -- the same order as the sub-cell shape error below, and stated here for
    the same reason.
    """
    axis = np.asarray(up, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("`up` must be a non-zero direction")
    axis = axis / norm

    if water_density_kg_m3 <= 0.0:
        raise ValueError(
            f"water_density_kg_m3 is {water_density_kg_m3}; it must be "
            f"positive. Fresh water is {FRESH_WATER_KG_M3} and sea water "
            f"{SEA_WATER_KG_M3}.")

    material = getattr(field, "material", None)
    if material is None:
        raise ValueError(
            "this field carries no material, so it has no mass and cannot be "
            "floated. Assign one -- a waterline is a balance between weight "
            "and displacement, and half of it is missing.")

    if bounds is None:
        from .sim.tetmesh import tight_bounds

        bounds = tight_bounds(field)
    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    cell = _cell_size(lo, hi, resolution)
    margin = 2
    entry = int(np.prod(_counts(lo, hi, cell) + 2 * margin))
    if entry > MAX_CELLS:
        raise ValueError(
            f"resolution {resolution} over these bounds needs {entry:,} cells, "
            f"past the {MAX_CELLS:,} this will allocate. Lower `resolution`.")

    centres, fraction, distance, volume_per_cell, counts, _contained = (
        _grow_until_contained(field, lo, hi, cell, margin, max_growths))

    solid_weight = fraction * volume_per_cell
    if float(solid_weight.sum()) <= 0.0:
        raise ValueError(
            "no interior found in the sampled region: the part may be thinner "
            "than one cell at this resolution, or `bounds` may not contain it")

    # THE DISPLACING BODY. Sealed is the envelope -- a submerged body pushes
    # aside everything inside its outer watertight surface -- and flooded is
    # the solid. `max`, not `+`, exactly as `displaced_volume` does it: a cell
    # can be part-solid AND border an enclosed void, and adding double-counts.
    if cavities_flooded:
        displacing = solid_weight
    else:
        enclosed = _enclosed_mask(distance, counts).reshape(-1)
        displacing = np.maximum(fraction, enclosed.astype(np.float64)) * volume_per_cell
    displacing_mm3 = float(displacing.sum())

    density = np.asarray(material.density(centres), dtype=np.float64)
    # rho is kg/m^3 and cells are mm^3, so a cubic millimetre of a 1000 kg/m^3
    # material is a milligram: grams need 1e-6. Same conversion as
    # `mass_properties`, spelled out rather than imported, because getting it
    # wrong here would produce a plausible waterline.
    grams = solid_weight * density * 1e-6
    mass_g = float(grams.sum())
    com = (grams[:, None] * centres).sum(0) / mass_g

    # BALLAST IS A POINT MASS AND ENTERS IN EXACTLY THREE PLACES: the mass, the
    # centre of mass, and -- through the mass -- the required displacement. It
    # does NOT enter `displacing`, because a point pushes no water aside. That
    # asymmetry is the whole reason a ballasted part can sink: `required_mm3`
    # grows and `displacing_mm3` does not, so the refusal below is reachable by
    # adding ballast to a part that floated without it.
    #
    # `mass_g` from here down is the TOTAL being balanced. With `ballast=None`
    # the whole block below is SKIPPED -- not executed with a zero mass, which
    # is what an earlier version of this comment said -- so `mass_g` and `com`
    # reach the solve exactly as they did before this parameter existed.
    #
    # BIT-IDENTITY WAS MEASURED AGAINST THE PRE-CHANGE MODULE, at resolutions
    # 48, 64 and 96 over all ten reported figures, and it holds exactly.
    # `test_the_unballasted_path_still_gives_the_recorded_figures` pins it
    # going forward with the values from that comparison. The sibling test
    # `test_two_identical_calls_agree` pins only determinism: it compares two
    # unballasted calls to each other and would pass however this path
    # changed, which is what rule 11 caught this comment claiming otherwise.
    ballast_g = 0.0
    ballast_position = None
    if ballast is not None:
        ballast_g = float(ballast.mass_g)
        if not ballast_g > 0.0:
            raise ValueError(
                f"ballast mass must be positive; got {ballast_g}. A negative "
                "ballast is not 'remove material' -- removing material also "
                "removes its displacement, which this point-mass model does "
                "not represent.")
        ballast_position = tuple(float(v) for v in ballast.position_mm)
        total = mass_g + ballast_g
        com = (com * mass_g + np.asarray(ballast_position) * ballast_g) / total
        mass_g = float(total)
    centre_of_mass = tuple(float(v) for v in com)

    # The displacement the part needs to float, in mm^3: its mass over the
    # water's density. 1 g of fresh water is 1/0.9982 cm^3 = 1002 mm^3.
    required_mm3 = mass_g / water_density_kg_m3 * 1.0e6

    heights = centres @ axis
    occupied = distance <= 0.0
    if not occupied.any():
        occupied = fraction > 0.0
    lowest_solid = float(heights[occupied].min())
    highest_solid = float(heights[occupied].max())

    def submerged_at(z: float) -> np.ndarray:
        """Each cell's displacing volume below height `z`."""
        return displacing * np.clip(0.5 + (z - heights) / cell, 0.0, 1.0)

    if required_mm3 >= displacing_mm3:
        # No root: even fully under, the part does not displace its own weight.
        return Waterline(
            water_density_kg_m3=float(water_density_kg_m3),
            up=tuple(float(v) for v in axis), resolution=int(resolution),
            cavities_flooded=bool(cavities_flooded), floats=False,
            waterline_mm=float("nan"), draft_mm=float("nan"),
            freeboard_mm=float("nan"), submerged_mm3=displacing_mm3,
            displacing_mm3=displacing_mm3, mass_g=mass_g,
            centre_of_buoyancy_mm=tuple(
                float(v) for v in (displacing[:, None] * centres).sum(0) / displacing_mm3),
            centre_of_mass_mm=centre_of_mass,
            horizontal_offset_mm=float("nan"),
            trimming_moment_n_mm=float("nan"),
            ballast_g=ballast_g, ballast_position_mm=ballast_position,
            offset_direction=(0.0, 0.0, 0.0),
            station_limit_mm=float("nan"), station_point_mm=None,
            root_is_interval=False, band_low_mm=float("nan"),
            band_high_mm=float("nan"), interval_mm=0.0, awash=False,
            cell_mm=float(cell))

    # THE BRACKET IS THE SUPPORT OF THE INTEGRAND, NOT THE EXTENT OF THE SOLID.
    #
    # This read `lowest_solid - cell, highest_solid + cell` until #245, and
    # those come from `occupied = distance <= 0.0` -- CELL CENTRES. `displacing`
    # includes the sliver layer, cells with `fraction > 0` but `distance > 0`,
    # whose centres sit up to a full cell higher. So `V(high)` fell SHORT of
    # `displacing_mm3`, the sink test above let through a root that was not in
    # the bracket, and the 200 iterations drove `high` onto its own endpoint:
    # `z_w` shipped as the bracket's own upper end with `floats=True`, a
    # coordinate of the grid rather than of the part. Measured on box(30,30,40)
    # at rho=995, resolution 64: `z_w` 20.045877659574458 against a bracket top
    # of 20.04587765957446 -- one ulp apart, not equal -- so freeboard came
    # back at -0.6363770685579162 against a cell of 0.6363770685579195, thirty
    # ulps from minus one cell. The displacement identity was off by a relative
    # 3.21e-04 there, where every other resolution gives 0 or 2e-16.
    #
    # NEAR-EQUAL, NOT EQUAL, and the distinction is this commit's own subject:
    # the two identities below ARE bit-for-bit, and using the same word for
    # both would blur the one property that is provable into one that merely
    # measures small.
    #
    # `displacing > 0` rather than `fraction > 0` because `displacing` is what
    # `submerged_at` actually sums, so its support is what the bracket has to
    # cover BY DEFINITION -- which is what makes the two identities below
    # provable rather than empirical.
    #
    # THAT CHOICE IS NOT OBSERVABLE, AND SAYING SO IS THE HONEST VERSION.
    # A mutation to `fraction > 0` passed every test. Investigated rather than
    # patched over: `enclosed` marks cells inside an ENCLOSED void, which by
    # definition is surrounded by solid, so those cells lie strictly within the
    # solid's own height range and the two supports have identical extremes --
    # measured at 19.939815 for both on a hollow box and on a solid one. So
    # this is not an unpinned fix and not a structure that makes the failure
    # impossible; it is a third thing, two expressions that provably agree on
    # every reachable input. `displacing` is still the right one to write,
    # because the proof of the identities is about the integrand and not about
    # what a cavity happens to look like.
    #
    # THIS MAKES THE SINK TEST CORRECT BY CONSTRUCTION rather than by
    # assertion, and that is the point of the change. With this bracket
    # `submerged_at(high)` equals `displacing_mm3` EXACTLY -- bit-for-bit at
    # every resolution tried and on all three floating seeds -- and
    # `submerged_at(low)` is exactly 0.0, so `required_mm3 >= displacing_mm3`
    # is precisely the condition for no root to exist in [low, high].
    # `test_the_bracket_covers_the_whole_integrand` pins both identities; the
    # previous sentence here asserted the property instead of testing it, which
    # is the defect this comment replaces.
    support = displacing > 0.0
    low_bound = float(heights[support].min()) - cell
    high_bound = float(heights[support].max()) + cell
    low, high = low_bound, high_bound
    for _ in range(200):
        mid = 0.5 * (low + high)
        if float(submerged_at(mid).sum()) < required_mm3:
            low = mid
        else:
            high = mid
    z_w = 0.5 * (low + high)

    # IS THE ROOT A POINT? `V(z)` is flat wherever a layer is empty, and every
    # height in that range satisfies the balance equally. Walk out from the
    # root while the displacement has not moved by a meaningful amount.
    step = cell / 8.0
    tolerance = FLAT_ROOT_FRACTION * displacing_mm3
    at_root = float(submerged_at(z_w).sum())
    bracket_low, bracket_high = low_bound, high_bound
    below = z_w
    while below - step > bracket_low and abs(
            float(submerged_at(below - step).sum()) - at_root) <= tolerance:
        below -= step
    above = z_w
    while above + step < bracket_high and abs(
            float(submerged_at(above + step).sum()) - at_root) <= tolerance:
        above += step
    interval = float(above - below)
    root_is_interval = interval > step

    weights = submerged_at(z_w)
    submerged_mm3 = float(weights.sum())
    centre_of_buoyancy = tuple(
        float(v) for v in (weights[:, None] * centres).sum(0) / submerged_mm3)

    # THE HORIZONTAL OFFSET, which is the half the bisection does not solve.
    # Project both centres out of the up axis and measure what is left.
    def horizontal(point) -> np.ndarray:
        p = np.asarray(point, dtype=np.float64)
        return p - (p @ axis) * axis

    separation = horizontal(centre_of_buoyancy) - horizontal(centre_of_mass)
    offset = float(np.linalg.norm(separation))
    # W = m g, with grams -> kg and the offset already in mm.
    trimming = float(mass_g * 1.0e-3 * GRAVITY_M_S2 * offset)

    # THE DIRECTION BALLAST HAS TO GO, and it is toward B, not away from it.
    # Ballast pulls the centre of mass toward itself, and levelling means
    # moving G until it sits under B -- so the ballast goes on B's side. Adding
    # it on the far side makes the offset worse, which is why this is derived
    # here from the same vector the norm comes from rather than reconstructed
    # by a caller who has only the norm and has to guess at a sign.
    #
    # Exactly zero offset gives no direction and gets the zero vector rather
    # than a normalisation by zero. A caller must compare `offset` against its
    # own two-grid gap before using this: a direction is noise exactly when the
    # length it came from is.
    direction = (separation / offset) if offset > 0.0 else np.zeros(3)

    # HOW FAR THE SOLID REACHES THAT WAY, AND WHERE. Both, because the figure
    # alone is not a place: this returned only the scalar until #275, and the
    # caller built a position out of it as `com + limit * direction` -- a point
    # ON THE RAY through the centre of mass, which is not where the cell that
    # attained the figure is.
    #
    # THE FIGURE IS A SUPPORTING-PLANE DISTANCE, NOT A DISTANCE ALONG THE RAY.
    # `reach.max()` is the furthest any solid cell projects onto `direction`,
    # attained at whichever corner sticks out most, and that corner is off the
    # ray. So the ray runs past the solid and out the side. This comment said
    # the figure was "SHORT by up to one cell -- the conservative direction"
    # and it was wrong twice over: LONG, not short, and long without bound in
    # cells. For a box of half-extents (a, b) at angle t the projection is
    # `a cos t + b sin t` against a ray exit of `min(a/cos t, b/sin t)`; on an
    # 80x20 box at 26.57 degrees the gap is 16.2 / 17.1 / 17.5 / 17.7mm at
    # resolutions 32 / 64 / 128 / 256 -- converging in MM, so diverging in
    # CELLS, 6.5 rising to 56.6. And a long station UNDERSTATES the ballast,
    # since `m = M * offset / (station - offset)` shrinks as the station grows.
    #
    # THE CELL THAT ATTAINS IT IS THE ANSWER, because it is a solid cell and so
    # is inside the part -- which the ray's endpoint never was. The moment is
    # unchanged: the lever arm that matters is the component ALONG `direction`,
    # and that component IS the projection. What the cell adds is a TRANSVERSE
    # offset, which costs real trim -- and the caller re-solves, so that cost
    # is measured rather than assumed.
    #
    # MARCHING THE RAY WAS THE OBVIOUS FIX AND IT HAS NO ANSWER HERE. A part
    # floats in this tool BECAUSE it has a sealed cavity, so its centre of mass
    # sits in the VOID: sdf(com) is +5.99mm on the sponson fixture and +9.83mm
    # on `closing_gripper`, and on `closing_gripper` the ray never enters the
    # solid at any positive distance at all.
    #
    # THE TIE IS STRUCTURAL AND MUST BE BROKEN DELIBERATELY. `direction` is
    # horizontal by construction, so with an axis-aligned `up` its component
    # along the axis is BITWISE zero and the projection does not depend on
    # height: every solid cell in one in-plane column ties to the last bit --
    # 17 / 26 / 34 / 51 / 68 of them at resolutions 32 / 48 / 64 / 96 / 128 on
    # the sponson. `np.argmax` would resolve that by the grid's flatten order
    # and land on the BOTTOM of the column, making the reported drill height a
    # property of array layout. Breaking toward the centre of mass's own height
    # costs nothing measurable -- the residual is BIT-IDENTICAL either way,
    # because the height is projected out of the in-plane norm below -- and it
    # recovers 13.19mm of height on the sponson.
    #
    # EXACT EQUALITY RATHER THAN A TOLERANCE, and that is right in both cases:
    # with a tilted `up` the component along the axis is NOT zero, the
    # projection does depend on height, the maximum is generically unique, and
    # this degenerates to the plain argmax with no special case.
    if offset > 0.0:
        solid = np.flatnonzero(occupied)
        reach = (centres[solid] - np.asarray(centre_of_mass)) @ direction
        station_limit = float(reach.max())
        tied = solid[reach == reach.max()]
        # Nearest to the centre of mass's own height, among the tied.
        nearest = np.argmin(np.abs(centres[tied] @ axis
                                   - np.asarray(centre_of_mass) @ axis))
        station_point = tuple(float(v) for v in centres[tied[nearest]])
    else:
        station_limit = float("nan")
        station_point = None

    return Waterline(
        water_density_kg_m3=float(water_density_kg_m3),
        up=tuple(float(v) for v in axis), resolution=int(resolution),
        cavities_flooded=bool(cavities_flooded), floats=True,
        waterline_mm=float(z_w),
        draft_mm=float(z_w - lowest_solid),
        freeboard_mm=float(highest_solid - z_w),
        submerged_mm3=submerged_mm3, displacing_mm3=displacing_mm3,
        mass_g=mass_g,
        centre_of_buoyancy_mm=centre_of_buoyancy,
        centre_of_mass_mm=centre_of_mass,
        horizontal_offset_mm=offset,
        trimming_moment_n_mm=trimming,
        ballast_g=ballast_g, ballast_position_mm=ballast_position,
        offset_direction=tuple(float(v) for v in direction),
        station_limit_mm=station_limit, station_point_mm=station_point,
        root_is_interval=root_is_interval,
        band_low_mm=float(below), band_high_mm=float(above),
        interval_mm=interval,
        awash=bool(highest_solid - z_w <= cell),
        cell_mm=float(cell),
        grid=CoarseGrid(
            centres=centres,
            enclosed=(enclosed if not cavities_flooded
                      else np.zeros(len(centres), dtype=bool)),
            bounds=(tuple(float(v) for v in centres.min(axis=0)),
                    tuple(float(v) for v in centres.max(axis=0))),
            occupied=occupied))
