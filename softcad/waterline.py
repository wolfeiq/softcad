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
#: bisection still returns a number; it is the midpoint of a range, and saying
#: so is the difference between a waterline and an arbitrary point in a gap.
FLAT_ROOT_FRACTION = 1.0e-6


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

    #: True when `V(z)` is flat at the root, so the waterline is a range.
    root_is_interval: bool
    #: The width of that range, mm. Zero when the root is a point.
    interval_mm: float
    #: True when the waterline sits within one cell of the top of the body,
    #: so the part floats awash and the surface is at the noise floor.
    awash: bool
    #: The grid's cell size, mm -- the scale every figure here is uncertain by.
    cell_mm: float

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
    centre_of_mass = tuple(
        float(v) for v in (grams[:, None] * centres).sum(0) / mass_g)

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
            root_is_interval=False, interval_mm=0.0, awash=False,
            cell_mm=float(cell))

    # Bisection on a monotone, continuous function. The bracket is the whole
    # body plus a cell either side, so the root is inside it by construction.
    low, high = lowest_solid - cell, highest_solid + cell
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
    below = z_w
    while below - step > lowest_solid - cell and abs(
            float(submerged_at(below - step).sum()) - at_root) <= tolerance:
        below -= step
    above = z_w
    while above + step < highest_solid + cell and abs(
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

    offset = float(np.linalg.norm(
        horizontal(centre_of_buoyancy) - horizontal(centre_of_mass)))
    # W = m g, with grams -> kg and the offset already in mm.
    trimming = float(mass_g * 1.0e-3 * GRAVITY_M_S2 * offset)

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
        root_is_interval=root_is_interval, interval_mm=interval,
        awash=bool(highest_solid - z_w <= cell),
        cell_mm=float(cell))
