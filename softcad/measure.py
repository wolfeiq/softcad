"""Mass properties of a part, integrated over its rest field.

`PRODUCT.md:87` asks for a live mass, volume and density readout and
`PRODUCT.md:119` asks for buoyancy weighed against the centre of mass. Neither
existed: the only mass in this repo was the lumped nodal mass inside the
solvers, which is never reported, and `tier2.volume_concentration` is a mesh
statistic rather than a volume. A user could export a part for casting and had
no way to ask what it weighs.

**Cell-centred, with a partial-cell fraction, and NOT `fab.volume.sample_volume`**
— that samples the grid's *nodes*, `lo + i * extent / (counts - 1)`, so every
boundary cell is counted whole from a corner sample. Both measured here on one
fixture, a uniform 60x10x10 bar of true volume 6000 mm^3:

    resolution     node grid     cell-centred
        32          -43.998%          +0.779%
        48          -26.025%          +0.283%
        64          -17.992%          +0.439%
        96          -11.326%          +0.131%
       160           -5.482%          +0.085%
       200           -3.937%          +0.018%

The node grid converges cleanly at first order, but its coefficient is set by
the *thinnest* axis, which is the shape this tool exists for: at the resolution
the print path defaults to, a slender part comes back a fifth light.
`sample_volume` is not wrong — it answers a different question, which is which
voxels a printer should cure — it is the wrong instrument for a quantity
someone will read as a mass.

**The error does not descend a ladder.** The linear fraction is exact only
where the surface cuts a cell near its centre, so the error oscillates inside a
shrinking envelope rather than falling at every step: the table above rises
from 0.283% to 0.439% between resolutions 48 and 64. A uniform sphere is
monotone over the same range (0.105, 0.028, 0.004 at 32, 64, 160) and a
box-sphere union is not (0.223, 0.073, 0.003). Anything asserting convergence
here must assert a bound at each resolution and an improvement across a wide
gap, never step-to-step tightening.

**A feature thinner than a cell is overestimated**, because a cell whose centre
lies just outside a thin wall still reads a positive fraction. A 0.4mm fin on
that bar, integrated over bounds that contain it, comes back +4.18% at
resolution 64, +0.27% at 160 and +0.22% at 240 — the cell is 1.63mm at 64 and
still 0.65mm at 160. Resolution has to reach the feature before the number
means anything.

**Rest configuration only.** Every number here integrates the undeformed field.
Mass is invariant under deformation; the centre of mass is not, and the
deformed one is what a righting moment would need.

**No material cost**, which `PRODUCT.md:87` also asks for. There is no price
anywhere in this repo, and a number per kilogram would be invented rather than
measured. It is omitted for want of data, not forgotten.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .fields import Field

#: How many times the box may grow before the part is called unbounded. The
#: margin doubles each time, so four retries reach sixteen cells past the
#: bounds given. That is not always enough and is not meant to be: neither
#: bounds source in this repo sees a 0.4mm fin reaching 37.7mm past the solid
#: they report (`tight_bounds` gives x=32.27 and `_auto_bounds` 31.28, against
#: a true 70.0), so growing until it fits would mean growing without a bound.
#: The honest outcome there is `contained=False` and a caller who passes
#: `bounds`, not a number that looks measured.
MAX_GROWTHS = 4

#: Stop growing rather than allocate past this many cells. Reached only when
#: the box is clipped and growth is chasing it; the result then carries
#: `contained=False`, which is the same answer growth would have given.
MAX_CELLS = 40_000_000


@dataclass
class MassProperties:
    """What a part weighs and where it balances, at one sampling resolution."""

    volume_mm3: float
    centroid_mm: Tuple[float, float, float]
    resolution: int
    contained: bool
    mass_g: Optional[float] = None
    centre_of_mass_mm: Optional[Tuple[float, float, float]] = None
    mean_density_kg_m3: Optional[float] = None

    @property
    def has_material(self) -> bool:
        return self.mass_g is not None


def _cell_size(lo: np.ndarray, hi: np.ndarray, resolution: int) -> float:
    """One CUBIC cell, `resolution` of them along the longest axis.

    Cubic rather than one cell count per axis, because the partial-cell
    fraction divides a signed distance by a single cell size: with anisotropic
    cells that number is wrong by the axis ratio wherever the surface does not
    face the axis it was averaged over. Measured on a 60x10x10 bar with
    per-axis counts and a mean band, resolution 64 lands 4.90% high while 48
    and 96 land inside 0.07% — the aspect ratio happens to round badly at 64.
    Cubic cells have one size, so the fraction has nothing to be wrong about.
    """
    return float((hi - lo).max()) / float(resolution)


def _counts(lo: np.ndarray, hi: np.ndarray, cell: float) -> np.ndarray:
    return np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)


def _shell_is_empty(fraction: np.ndarray, counts: np.ndarray) -> bool:
    """Does the grid's outermost layer of cells hold no part of the solid?

    Tested on the FRACTION rather than on `sdf < 0`, and after the box has been
    padded by a whole cell. Unpadded it false-positives: `tight_bounds` pads a
    60x10x10 bar by 0.048mm while the integration cell is 1.0mm, so the
    outermost cell centre sits 0.46mm *inside* the part and reads 0.94.
    """
    block = fraction.reshape(tuple(counts))
    for axis in range(3):
        if block.shape[axis] < 2:
            continue
        first = np.take(block, 0, axis=axis)
        last = np.take(block, block.shape[axis] - 1, axis=axis)
        if first.any() or last.any():
            return False
    return True


def _integrate(field: Field, lo: np.ndarray, counts: np.ndarray, cell: float):
    axes = [lo[d] + (np.arange(counts[d]) + 0.5) * cell for d in range(3)]
    centres = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    distance = np.asarray(field(centres), dtype=np.float64)
    fraction = np.clip(0.5 - distance / cell, 0.0, 1.0)
    return centres, fraction, cell ** 3


def mass_properties(
    field: Field,
    resolution: int = 64,
    bounds: Optional[Tuple] = None,
    max_growths: int = MAX_GROWTHS,
) -> MassProperties:
    """Volume, centroid, and — where the field carries a material — mass.

    **The bounds are part of the integrator.** `tight_bounds` is not safe here
    on its own, and the way it fails is the one this function exists to
    prevent: silently low, with no error. It returns the extent of the interior
    samples of a 64-cube lattice, so a feature thinner than that lattice's
    spacing is invisible to it. Measured on a 60x10x10 bar carrying a 0.4mm fin
    out to x=70, it returns an upper x of 32.27 — cutting 37.7mm of the part
    off — and the integral then reads 6030.7mm^3 against a true 6160.0, low by
    2.1%, growing without limit as the fin lengthens. On a plain 60x0.3x40
    plate it does not even return: `_auto_bounds`' coarse pass never sees the
    plate and it raises. That ValueError is left to propagate, because a caller
    who can pass `bounds` should be told to rather than handed a number.

    So the box is padded by a whole cell on every side and then *checked*: if
    any cell in the outer shell holds part of the solid, the box clipped, and
    it grows and re-integrates. `contained` records whether that check passed
    on the box finally used. A result with `contained` false is a lower bound
    on the volume, not a measurement of it.
    """
    if bounds is None:
        from .sim.tetmesh import tight_bounds

        bounds = tight_bounds(field)

    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)

    # The cell size is fixed by the bounds we were GIVEN and never changes
    # afterwards. Growing the box adds cells; it must not resize them, or a
    # part whose bounds clipped gets measured on a coarser grid than the caller
    # asked for. Measured with a growth that scaled the box instead: the finned
    # bar came back 7.77% high at resolution 160, against 0.63% on a box that
    # contained it from the start.
    cell = _cell_size(lo, hi, resolution)
    margin = 1                      # whole cells of padding on every side
    contained = False
    for _ in range(max_growths + 1):
        counts = _counts(lo, hi, cell) + 2 * margin
        centres, fraction, volume_per_cell = _integrate(
            field, lo - margin * cell, counts, cell)
        contained = _shell_is_empty(fraction, counts)
        if contained:
            break
        if int(np.prod(_counts(lo, hi, cell) + 4 * margin)) > MAX_CELLS:
            break
        # Double the margin rather than the box: a clipped feature is usually
        # just outside, and this reaches 16 cells past the original bounds
        # before giving up.
        margin *= 2

    weight = fraction * volume_per_cell
    volume = float(weight.sum())
    if volume <= 0.0:
        raise ValueError(
            "no interior found in the sampled region: the part may be thinner "
            "than one cell at this resolution, or `bounds` may not contain it")

    centroid = tuple(float(v) for v in (weight[:, None] * centres).sum(0) / volume)

    material = getattr(field, "material", None)
    if material is None:
        # Volume alone rather than a substituted density: a default density
        # would be a number nobody chose, reported as though someone had.
        return MassProperties(volume_mm3=volume, centroid_mm=centroid,
                              resolution=resolution, contained=contained)

    density = np.asarray(material.density(centres), dtype=np.float64)
    # rho is kg/m^3 and the cells are mm^3, so a cubic millimetre of a
    # 1000 kg/m^3 material is a milligram: grams need 1e-6.
    grams = weight * density * 1e-6
    mass = float(grams.sum())
    centre = tuple(float(v) for v in (grams[:, None] * centres).sum(0) / mass)
    return MassProperties(
        volume_mm3=volume,
        centroid_mm=centroid,
        resolution=resolution,
        contained=contained,
        mass_g=mass,
        centre_of_mass_mm=centre,
        mean_density_kg_m3=float(mass * 1e-3 / (volume * 1e-9)),
    )
