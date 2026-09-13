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

**A feature thinner than a cell is not measured, and the error runs BOTH
ways.** An earlier version of this paragraph said such a feature is
overestimated, which reads as "the mass you see is an upper bound" and is true
only for a feature thin in ONE axis.

Thin in one axis it reads HIGH, because a cell whose centre lies just outside a
thin wall still returns a positive fraction: a 0.4mm fin on that bar, over
bounds `((-32,-6,-6),(70.5,6,6))`, comes back +3.04% of the part at resolution
64, +0.46% at 160 and +0.21% at 240 — which is +117%, +17.7% and +8.1% *of the
fin*. Quote such a figure with the bounds it was measured on; the same fin over
a different box gives different numbers, which is how the earlier ones came to
disagree with each other.

Thin in TWO axes it reads LOW, and can read −100% of the feature: a 0.25mm
square strut sits between cell centres and contributes nothing at all. That is
why `cell_mm` travels with the result. A feature thinner than about one cell is
not measured, and no signal inside the grid can say so — a grid carries no
evidence of something finer than its own spacing. Checking `cell_mm` against a
dimension you already know is the only test available.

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
#: margin starts at two cells and doubles each time, so four retries reach
#: thirty-two cells past the bounds given. That is not always enough and is not meant to be: neither
#: bounds source in this repo sees a 0.4mm fin reaching 37.7mm past the solid
#: they report (`tight_bounds` gives x=32.27 and `_auto_bounds` 31.28, against
#: a true 70.0), so growing until it fits would mean growing without a bound.
#: The honest outcome there is `contained=False` and a caller who passes
#: `bounds`, not a number that looks measured.
MAX_GROWTHS = 4

#: Refuse to allocate past this many cells, at entry as well as while growing.
#:
#: The growth check alone was not enough. It tested the NEXT allocation and
#: never the first, so a caller passing a large `resolution` allocated whatever
#: it asked for before any guard ran -- 226 million cells at resolution 2000 on
#: a 60mm bar, about 5.4 GB for the sample points alone. Raising the entry
#: margin to two cells grows that particular allocation by only 1.30%, because
#: two extra layers are nothing against a 2000-cell axis — but at the default
#: resolution 64 the same change costs between 10.7% and 37.2% more cells
#: depending mostly on the resolution and the part's aspect ratio, which is why
#: the unchecked first allocation was worth closing in the same commit.
#:
#: At entry it RAISES rather than clamping, because there is no volume to
#: return without allocating and clamping the resolution would contradict the
#: decision recorded below: growing the box adds cells and must never resize
#: them. `mass_properties` already raises for a part with no interior, and the
#: `mass_properties` handler already forwards a ValueError to the wire with its
#: message intact.
MAX_CELLS = 40_000_000


@dataclass
class MassProperties:
    """What a part weighs and where it balances, at one sampling resolution."""

    volume_mm3: float
    centroid_mm: Tuple[float, float, float]
    resolution: int
    contained: bool
    #: Edge of one cubic sampling cell, in mm. Reported because it IS the
    #: resolvability condition: a feature thinner than about this is not
    #: measured, and the error then runs in both directions. It is not a
    #: `Quantity` on the wire -- a grid parameter is exactly known, and a
    #: Quantity with nothing to verify would ship marked unchecked.
    cell_mm: float = 0.0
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


def _shell_is_empty(distance: np.ndarray, counts: np.ndarray, cell: float) -> bool:
    """Could any point of the grid's outermost layer of cells be solid?

    **Read off the SDF, not the partial-cell fraction, and that is the fix.**
    The fraction is `clip(0.5 - d/h, 0, 1)`, which is zero unless a cell CENTRE
    lies within half a cell of the solid — so a strut thin in TWO axes sits
    between four centres and registers nothing at all. Measured: a 0.25mm
    square strut whose tip sits 37mm past the sampled box gave a volume of
    exactly 6000.0000 on a 6000mm^3 bar, with the shell reporting empty and the
    whole readout certifying itself. A slab thin in ONE axis is caught, because
    the nearest centre plane lies within h/2 of its midplane and the fraction is
    then at least t/2h -- an argument plus spot checks at 30, 45 and 54.7
    degrees, not an exhaustive result. The hole was specific to features thin in
    TWO axes: struts, fibres and lattice infill, which is soft-robotics geometry
    rather than a corner case.

    Half a cell DIAGONAL is the conservative radius: every point of a cubic
    cell lies within `sqrt(3)/2 * h` of its centre, so a shell cell whose
    centre is further than that from the surface cannot contain solid. The
    layer becomes hole-free by construction rather than by luck.

    **The margin starts at two cells, and that is a cost fix rather than a
    correctness one** — which is the opposite of what the task prescribing this
    change claimed, and worth writing down because the claim was measured in
    the wrong place. At one cell the outermost centre sits only `h/2` outside
    the given bounds, and `tight_bounds` pads a 60x10x10 bar by 0.048mm against
    a cell of about 0.95mm, so the shell minimum lands near `0.5h`, always
    under the `0.866h` threshold. Measured on the PREDICATE ALONE that looks
    fatal: a plain box and all seven seed parts fail it — the three fingers at
    0.3526 against 0.5967, pneunet_finger 0.6353 against 0.8196, both grippers
    0.5539 against 0.8704, floppy_tentacle 0.7329 against 1.1044.

    Measured through the FUNCTION it is not fatal at all, because the growth
    loop below recovers it: every one of those parts still ends `contained=True`
    at one cell of margin, having simply paid for a second integration —
    measured, 2 passes against 1 on all seven seeds and the plain box. On
    graded_finger that is about 6.6s at one cell against 5.3s at two, in fresh
    processes with threads pinned; the 1.3s difference reproduces steadily
    while the absolute pair moves with cache warmth, so quote the delta rather
    than the ends. So starting at two buys one wasted pass
    per call on every part that was never clipped, and the extra layer costs
    10.7% to 37.2% more cells with volumes unchanged to six decimals. It is
    worth having and it is not what makes the answer right.
    """
    block = distance.reshape(tuple(counts))
    reach = float(np.sqrt(3.0) / 2.0 * cell)
    for axis in range(3):
        if block.shape[axis] < 2:
            continue
        for index in (0, block.shape[axis] - 1):
            if np.take(block, index, axis=axis).min() <= reach:
                return False
    return True


def _integrate(field: Field, lo: np.ndarray, counts: np.ndarray, cell: float):
    axes = [lo[d] + (np.arange(counts[d]) + 0.5) * cell for d in range(3)]
    centres = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    distance = np.asarray(field(centres), dtype=np.float64)
    fraction = np.clip(0.5 - distance / cell, 0.0, 1.0)
    return centres, fraction, distance, cell ** 3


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
    # TWO cells of padding, not one. The shell test asks whether any point of a
    # shell cell could be solid, and at one cell the outermost centre sits only
    # half a cell outside bounds that are already nearly tight -- so the test
    # fired on every seed part in the repo. See `_shell_is_empty`.
    margin = 2
    entry = int(np.prod(_counts(lo, hi, cell) + 2 * margin))
    if entry > MAX_CELLS:
        # Raise rather than clamp: there is no volume to return without
        # allocating, and quietly lowering the resolution would contradict the
        # rule below that the cell size never changes once chosen. The caller
        # asked for a grid this fine and is told it cannot have it.
        raise ValueError(
            f"resolution {resolution} over these bounds needs {entry:,} cells, "
            f"past the {MAX_CELLS:,} this will allocate. Lower `resolution`, or "
            f"pass tighter `bounds` if the part occupies part of the box.")

    contained = False
    for _ in range(max_growths + 1):
        counts = _counts(lo, hi, cell) + 2 * margin
        centres, fraction, distance, volume_per_cell = _integrate(
            field, lo - margin * cell, counts, cell)
        contained = _shell_is_empty(distance, counts, cell)
        if contained:
            break
        if int(np.prod(_counts(lo, hi, cell) + 4 * margin)) > MAX_CELLS:
            break
        # Double the margin rather than the box: a clipped feature is usually
        # just outside, and this reaches 32 cells past the original bounds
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
                              resolution=resolution, contained=contained,
                              cell_mm=cell)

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
        cell_mm=cell,
        mass_g=mass,
        centre_of_mass_mm=centre,
        mean_density_kg_m3=float(mass * 1e-3 / (volume * 1e-9)),
    )
