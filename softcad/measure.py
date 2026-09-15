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
from typing import List, Optional, Sequence, Tuple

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


@dataclass
class Cavity:
    """One enclosed void: a pocket of not-solid that no path reaches from outside."""

    #: The volume this cavity ADDS to the envelope: the void fraction of every
    #: cell in the component, so `envelope_mm3 - solid_mm3` equals the sum of
    #: these exactly rather than approximately. Counting whole cells instead
    #: overstates it by the wall's worth of boundary cells — measured, 10.2mm3
    #: against the 257.87mm3 the envelope actually adds, so 4.0% — and happens
    #: to land closer to the analytic answer by cancelling the bias below. That
    #: accuracy is accidental and the inconsistency is not worth it.
    #:
    #: **This figure is systematically LOW and first-order in cell size**, which
    #: the envelope it feeds is not. A cavity is found by SDF sign, so a wall
    #: cell whose centre falls inside the solid contributes nothing even when
    #: most of it is void — measured at resolution 48, 11.16mm3 of void sits in
    #: such cells against a deficit of 10.22mm3, so that is the mechanism and
    #: not merely a candidate. Against the analytic 268.08mm3: -9.72% at
    #: resolution 24, -5.08% at 32, -3.81% at 48, -3.03% at 64, -2.06% at 96.
    volume_mm3: float
    centroid_mm: Tuple[float, float, float]
    #: The axis-aligned box containing this cavity's cell centres, mm, as
    #: `((lo_x, lo_y, lo_z), (hi_x, hi_y, hi_z))`.
    #:
    #: WITHOUT THIS, TWO CAVITIES ARE INDISTINGUISHABLE ON THE SHAPE THIS
    #: PROJECT IS FOR. `volume_mm3` and `centroid_mm` are the only other
    #: handles, and a JACKET cavity wrapping an inner chamber puts both
    #: centroids at nearly the same point -- with the jacket's own centroid
    #: lying inside THE CHAMBER IT WRAPS, since a non-convex void's centre of
    #: mass need not be in that void. (Measured: the field reads +4.0mm there,
    #: so the point is in the inner cavity, not in the solid as an earlier
    #: version of this comment claimed.) `wall_unresolved`'s note names that shape exactly: "A
    #: hollow swimmer is that shape by construction." A reader given two rows
    #: and two near-identical points cannot say which row is which void.
    #:
    #: CELL CENTRES, so THE BOX IS CONTAINED BY THE CAVITY rather than
    #: containing it -- short by up to half a cell on each face, the same
    #: extent error `draft_mm` and `freeboard_mm` carry and in the same
    #: direction. Measured on a 30mm jacket void at resolution 48: 29.6976mm,
    #: 0.1512mm short a face against a half-cell of 0.4243mm.
    #:
    #: (An earlier version of this comment said the box "always CONTAINS the
    #: cavity" two lines above saying it is short on every face. Rule 11
    #: measured which way round it is.)
    #:
    #: It is a LOCATOR, not a dimension: it tells a reader which void a row is
    #: about and roughly where to look. Do not compute a wall thickness or a
    #: clearance from it.
    bounds_mm: Tuple[Tuple[float, float, float], Tuple[float, float, float]]


@dataclass
class DisplacedVolume:
    """What a fully submerged part pushes aside — under BOTH cavity readings.

    A submerged body displaces the volume inside its outer watertight surface,
    which includes any sealed gas-filled cavity. `mass_properties` measures the
    SOLID and excludes those cavities, so it is the wrong number for buoyancy
    and its centroid is the wrong centre of buoyancy — measured on
    `pneunet_finger`, solid 11659.6mm3 against an envelope of 17555.8mm3, a
    buoyant force 33% low, with the two centroids 0.08mm apart in z.

    **Whether a cavity is flooded or sealed is a design fact this tool cannot
    see.** Sealed-cavity flagging is itself an unbuilt Stage 3 item. So both
    readings are reported as the bounds they are and the caller says which they
    meant; on a part with no enclosed void they are equal and the distinction
    collapses.
    """

    #: Flooded: every cavity fills with water, so only the solid displaces.
    solid_mm3: float
    solid_centroid_mm: Tuple[float, float, float]
    #: Sealed: cavities stay gas-filled and displace with the rest.
    #:
    #: **Not one-signed, and much more accurate than the cavity figure below.**
    #: Measured on a 20mm cube with a sealed r=4 sphere, against a true
    #: envelope of 8000mm3: +0.17% at resolution 24, +0.08% at 32, -0.15% at
    #: 48, -0.07% at 64, -0.05% at 96. It is HIGH on coarse grids and low on
    #: fine ones, because it is the solid's partial-cell integral (itself
    #: +0.28% high at resolution 32) plus a cavity term that is always low.
    #: The two errors have opposite signs and neither dominates everywhere.
    #:
    #: An earlier version of this comment carried the CAVITY's error here and
    #: concluded the sealed reading "understates buoyant force, which biases a
    #: part toward sinks — safe in that direction". Both halves were wrong: the
    #: numbers belonged to a different integral, and at resolution 32 — inside
    #: the range the handler accepts, and what its own wire tests use — the
    #: bias runs the other way, toward "floats".
    envelope_mm3: float
    envelope_centroid_mm: Tuple[float, float, float]
    cavities: List[Cavity]
    resolution: int
    contained: bool
    cell_mm: float
    #: Enclosed components found by the conservative mask, which sees a wall of
    #: any positive thickness. Reported beside the sign-mask cavities above
    #: rather than replacing them: the sign classification is still the right
    #: one for every number this returns, and this pair exists only so a caller
    #: can tell "no cavity" from "a cavity whose wall was missed".
    conservative_cavity_count: int
    #: Whole-cell volume of ALL of them, resolved chambers included. Each
    #: component is individually a LOWER bound on the void it stands for --
    #: the mask treats every cell within half a cell of the surface as solid,
    #: so a component is strictly smaller than its void and approaches it from
    #: below -- but the SUM bounds nothing in particular, because it adds up
    #: voids the sign mask measured correctly alongside any it missed. On the
    #: two-chamber part this reads 1307.2mm3 while the cavity actually missed
    #: is 520.5mm3: 2.5x ABOVE it, not below. Use `unseen_cavity_mm3` for the
    #: leak. Kept because it says how much void the generous mask enclosed in
    #: total, which is what `conservative_cavity_count` counts.
    conservative_cavity_mm3: float
    #: How far the deepest solid point sits along `up`, in the same frame the
    #: centroids are reported in. Taken from the OCCUPANCY GRID -- the lowest
    #: cell with any solid in it
    #: and not from the bounding box, which is optimistic by however much empty
    #: space the box carries. It is the cell CENTRE, so it is shallow by up to
    #: half a cell rather than deep: an upright-trim target this says is
    #: reachable is reachable, and one it calls infeasible might just be
    #: resolvable at a finer grid.
    lowest_solid_mm: float
    #: The `up` the line above is measured along, carried so a caller cannot
    #: compare a depth against a separation taken on a different axis.
    up: Tuple[float, float, float]
    #: Of those components, the ones no sign-mask cavity covers -- the leak
    #: signature. This is the count the rule reads, NOT the two totals above.
    unseen_cavity_count: int
    #: Their whole-cell volume, and a genuine LOWER bound on what was missed,
    #: since every one of these components is a missed void and each is smaller
    #: than the void it stands for. Measured: 471.7mm3 against an analytic
    #: 520.5mm3 on the two-chamber part, and 3521 / 3684 / 3781 / 3874mm3 at
    #: resolutions 32 / 48 / 64 / 96 against an analytic 4064mm3 on a
    #: 0.1mm-walled sphere-in-box, always below and rising toward it. This is
    #: the number the shipped note quotes; it said "up to" until #186.
    unseen_cavity_mm3: float

    @property
    def has_enclosed_void(self) -> bool:
        return bool(self.cavities)

    @property
    def wall_unresolved(self) -> bool:
        """Did the conservative mask enclose a region the sign mask never saw?

        PER COMPONENT, not per part. Until #186 this asked "the conservative
        mask found something AND the sign mask found no cavity at all", which
        made one resolved chamber immunise every other chamber in the same
        part. Measured, box(20,20,30) minus sphere(6.0) at z=+5 minus
        sphere(4.99) at z=-10 -- one 4mm wall, one 0.01mm wall -- read sign 1,
        conservative 2, and did not fire, shipping a separation of +0.382mm
        where the sealed analytic answer is -0.064mm. The part hangs upside
        down and the old rule certified it upright. A hollow swimmer is that
        shape by construction.

        NOT A COUNT COMPARISON EITHER. `conservative_count > len(cavities)`
        fires on `pneunet_finger`, which reads 1 by sign and 5 by the
        conservative mask at resolutions 32 and 48 because the generous mask
        seals the deliberate 2.5mm supply channel joining its chambers. The
        sign mask's 1 is correct there, and refusing that part is wrong.

        WHAT IT COSTS, and it is a real cost paid deliberately. A part with a
        RESOLVED cavity plus a genuine passage narrower than about two cells is
        now refused, where before it was immune. Measured at both shipped
        grids: box(80,40,40) minus sphere(8.0) at z=+10 (sealed) minus
        sphere(3.0) at x=25,z=-8 vented by a real 1.6mm duct reads sign 1,
        conservative 2, one unseen -- every convergence test green, the sign
        mask right on both grids, and this rule refuses it. Two masks cannot
        tell a sub-two-cell seal from a sub-two-cell passage; that is the
        bracket `_conservative_enclosed` documents, and it errs in both
        directions. Separating them needs a third measurement or a modelled
        "this port is intentional", and neither exists.
        """
        return self.unseen_cavity_count > 0


def _enclosed_mask(distance: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Cells that are not solid and are not connected to the outside.

    The classification is the SDF SIGN rather than the partial-cell fraction,
    because connectivity is a binary question and `fraction` is continuous: a
    wall sampled at fraction 0.4 is neither solid nor void, and thresholding it
    would decide whether a cavity reads as sealed on a rounding.

    **A wall thinner than one cell leaks, and NOTHING HERE CATCHES IT.** The
    flood fill reaches the cavity from outside, reports no enclosed void, and
    the caller silently gets the flooded answer for a sealed part — the exact
    error this function exists to prevent, arriving by another route.

    An earlier version of this docstring said the handler's two-grid pattern
    would surface it "as a large disagreement on displaced volume between
    resolutions". That is true only in the limit, and false at the grids the
    handler actually uses. Measured, a 20mm cube around a sealed r=9.9 sphere —
    a 0.1mm wall — at the default `MASS_RESOLUTIONS` of 64 and 96, whose cells
    are 0.324mm and 0.216mm: both leak, both report zero cavities, and the gap
    between them is 3.3mm3, or 0.084%, well inside the 2% that marks a quantity
    trustworthy. The readout ships 3936.6mm3 against a true 8000mm3 — 51% low —
    flagged as converged.

    The resolvability condition is the one `cell_mm` already states: a wall
    thinner than about one cell is not seen. Compare `cell_mm` against the
    thinnest wall in the design. Two grids cannot substitute for that, because
    both can be too coarse together.
    """
    return _enclosed_from_solid((distance <= 0.0).reshape(tuple(counts)))


def _enclosed_from_solid(solid: np.ndarray) -> np.ndarray:
    """Non-solid cells that no path reaches the sampling boundary from.

    Split out of `_enclosed_mask` so the sign mask and the conservative mask
    below it run the SAME flood fill rather than two copies of one, and a
    disagreement between them is therefore a disagreement about the mask and
    nothing else.
    """
    from scipy import ndimage

    labels, count = ndimage.label(~solid)
    if count == 0:
        return np.zeros(solid.shape, dtype=bool)

    # Any component touching the sampling boundary is outside, not a cavity.
    outside = set()
    for axis in range(3):
        for index in (0, labels.shape[axis] - 1):
            outside.update(np.unique(np.take(labels, index, axis=axis)).tolist())
    outside.discard(0)

    return np.isin(labels, [i for i in range(1, count + 1) if i not in outside])


def _conservative_enclosed(distance: np.ndarray, counts: np.ndarray,
                           cell: float) -> np.ndarray:
    """The same flood fill over a strictly more generous solid.

    `_enclosed_mask` classifies by SDF sign, and its own docstring records the
    failure that cannot catch: a wall thinner than one cell claims no cell
    centre, so the fill walks straight through it and a sealed part reports no
    cavity at BOTH grids. This mask exists only to detect that, never to
    measure anything.

    A cell is treated as solid here when `distance < cell / 2`, which is
    exactly `fraction > 0` -- the partial-cell occupancy `displaced_volume`
    already computes. That catches a wall of ANY positive thickness, and the
    reason is geometric rather than empirical. `ndimage.label` floods in
    6-connectivity, so a path from a cavity to the outside takes an axis step
    of length `h` whose segment crosses the wall. If the wall has thickness
    `t > 0` along that segment then `d_A + d_B <= h - t < h`, so one of the two
    cell centres lies within `h/2` of the surface and is in this mask. No wall
    thickness and no grid alignment defeats it. Measured at the limit: a 0.01mm
    wall is caught at resolutions 32, 48 and 96.

    **It is a bracket, not a verdict, and it errs in both directions.** A
    passage roughly one to two cells wide is swallowed, so a genuinely OPEN
    part can read as enclosed here -- measured, a sphere cavity with a real
    r=0.6mm vent duct reads 0 by sign and 1 by this mask at resolution 32, and
    `pneunet_finger`'s deliberate 2.5mm supply channel does the same at 32 and
    48. That is why the caller's rule is asked PER COMPONENT: only a component
    that no sign-mask cavity covers is the leak signature. Both of those cases
    ARE covered by a cavity, so neither fires. (Until #186 the rule asked
    whether the sign mask had found nothing AT ALL, which made one resolved
    chamber immunise every other chamber in the same part.)

    And in the other direction a sealed cavity under about TWO cells across
    keeps no cell centre far enough from a surface to form a component at all,
    so this mask misses it -- the same half-cell dilation that swallows a narrow
    passage. Measured, a 16x16xT sealed slab in a 20mm cube, T against the cell:

        T/cell        0.62  0.93  1.23  1.54  1.85  2.32  3.09
        sign             0     0     1     1     1     1     1
        conservative     0     0     0     0     0     1     1

    so the first thickness this mask registers is about 2.3 cells, and at 1.23
    and below the SIGN mask has lost it too -- that column is the leak this
    function exists to catch. Between them is a band where the sign mask finds
    the cavity and this one does not, which is harmless -- not because of what
    the caller asks, but because a cavity this mask forms no component for
    produces no unseen component either, and the rule reads unseen components.

    The band that is NOT harmless is a sealed cavity under ~2 cells inside a
    part whose wall is also sub-cell: both masks then read zero and nothing
    fires. Filed as #185 rather than left here to be found.
    """
    return _enclosed_from_solid((distance < cell / 2.0).reshape(tuple(counts)))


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


def _grow_until_contained(field: Field, lo, hi, cell, margin, max_growths):
    """Sample the field, growing the box until its outer shell holds no solid.

    Extracted so `mass_properties` and `displaced_volume` cannot choose
    different boxes. They report a centre of mass and a centre of buoyancy
    whose SEPARATION is the whole answer, and a separation between two points
    measured on two different grids is not a measurement of anything.
    """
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
    return centres, fraction, distance, volume_per_cell, counts, contained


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

    centres, fraction, distance, volume_per_cell, counts, contained = _grow_until_contained(
        field, lo, hi, cell, margin, max_growths)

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


def displaced_volume(
    field: Field,
    resolution: int = 64,
    bounds: Optional[Tuple] = None,
    max_growths: int = MAX_GROWTHS,
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> DisplacedVolume:
    """What a fully submerged part displaces, under both cavity readings.

    Uses the same sampling box as `mass_properties` — see
    `_grow_until_contained` — so the centre of buoyancy this returns and the
    centre of mass that returns are points on one grid and their separation
    means something.

    The solid figures are `mass_properties`' own, recomputed here rather than
    called through so the field is sampled once rather than twice; they agree
    to the bit, which `test_buoyancy.py` pins.
    """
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
            f"past the {MAX_CELLS:,} this will allocate. Lower `resolution`, or "
            f"pass tighter `bounds` if the part occupies part of the box.")

    centres, fraction, distance, volume_per_cell, counts, contained = (
        _grow_until_contained(field, lo, hi, cell, margin, max_growths))

    solid_weight = fraction * volume_per_cell
    solid_volume = float(solid_weight.sum())
    if solid_volume <= 0.0:
        raise ValueError(
            "no interior found in the sampled region: the part may be thinner "
            "than one cell at this resolution, or `bounds` may not contain it")
    solid_centroid = tuple(
        float(v) for v in (solid_weight[:, None] * centres).sum(0) / solid_volume)

    enclosed = _enclosed_mask(distance, counts).reshape(-1)
    # `max`, not `+`: a cell can be part-solid AND border an enclosed void, and
    # adding would count that overlap twice. On a part with no enclosed void
    # this is `fraction` unchanged, so the envelope equals the solid exactly
    # rather than approximately.
    envelope_weight = np.maximum(fraction, enclosed.astype(np.float64)) * volume_per_cell
    envelope_volume = float(envelope_weight.sum())
    envelope_centroid = tuple(
        float(v) for v in (envelope_weight[:, None] * centres).sum(0) / envelope_volume)

    # The deepest solid point along `up`, for a caller asking how far down a
    # ballast could go.
    #
    # THE SIGN MASK, and that choice is the whole accuracy of this number. A
    # cell centre with `distance <= 0` IS a point of the solid, so the minimum
    # over those centres is a depth the part really reaches -- shallow by up to
    # half a cell, never deep. `fraction > 0` is the obvious alternative and is
    # wrong here: it admits cells the surface merely clips, whose centres lie
    # OUTSIDE the solid. Measured on sphere(10) at resolution 48 it reports
    # -10.1488mm against a true -10.0, i.e. 0.15mm of depth that does not
    # exist, which is the optimistic direction this figure must not err in.
    axis = np.asarray(up, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("`up` must be a non-zero direction")
    axis = axis / norm
    occupied = distance <= 0.0
    if not occupied.any():
        # Every cell centre is outside the solid, so the part is thinner than a
        # cell everywhere along some axis and no centre witnesses its depth.
        # Fall back to the clipped cells, which is optimistic, and say so
        # rather than reporting it as if it were measured.
        occupied = fraction > 0.0
        if not occupied.any():
            raise ValueError(
                "no occupied cell found when locating the deepest solid point")
    # The lowest occupied cell's CENTRE, not its floor. Solid may reach half a
    # cell deeper than this, so the figure is SHALLOW by up to `cell/2` -- and
    # that is the direction to err: it understates how deep a ballast can go,
    # so a target it calls reachable really is. Subtracting the half cell reads
    # 15.054mm on a 30mm box against a true 15.0, which is optimistic about
    # feasibility by exactly the amount nobody would notice.
    lowest_solid = float((centres[occupied] @ axis).min())

    # The leak check: which conservative components the SIGN mask never saw.
    #
    # Asking that per component rather than per part is the whole of #186. The
    # first version asked `conservative_count > 0 and no sign cavities`, so one
    # resolved chamber made a part immune -- a body with one good chamber and
    # one sub-cell-walled chamber certified a flipped stability sign.
    #
    # `bincount` rather than `ndimage.sum`/`ndimage.maximum` per label: the two
    # give bit-identical output, verified, and the ndimage spelling costs about
    # twenty times more. Absolute penalties vary by machine -- two runs here gave
    # +1.6ms and +3.0ms at r48, +13.9ms and +29.0ms at r96, against +0.07ms to
    # +0.11ms and +0.52ms to +0.90ms for bincount -- so trust the ratio, not the
    # milliseconds.
    #
    # Median of five warm runs on the two-chamber part: this whole block is
    # 1.24ms at resolution 48 and 7.53ms at 96. What #186 ADDED to it is
    # +0.07ms and +0.90ms, which is 2.45% and 3.64% of one sampling pass. The
    # block as a whole is about a third of a sampling pass, or 2.4% and 6.6% of
    # a full `displaced_volume` call. An earlier version of this comment
    # attached the delta's percentages to the block total, understating it
    # roughly tenfold.
    conservative = _conservative_enclosed(distance, counts, cell).reshape(-1)
    conservative_count = 0
    conservative_mm3 = 0.0
    unseen_count = 0
    unseen_mm3 = 0.0
    if conservative.any():
        from scipy import ndimage

        cons_labels, conservative_count = ndimage.label(
            conservative.reshape(tuple(counts)))
        cons_flat = cons_labels.reshape(-1)[conservative]
        # Whole cells, not the void share: a conservative cell has
        # `distance >= cell/2`, so `fraction` is identically 0 there. The
        # `cavities` sum below DOES carry partial boundary cells, so these two
        # volumes are not the same kind of quantity and must not be compared.
        # (An earlier comment here claimed they were.)
        per_component = np.bincount(
            cons_flat, weights=1.0 - fraction[conservative],
            minlength=conservative_count + 1) * volume_per_cell
        conservative_mm3 = float(per_component[1:].sum())

        # Seen-ness. Every conservative component is WHOLLY inside `enclosed` or
        # wholly outside it -- never partly -- because the conservative void is
        # a subset of the sign void, so a component is connected within one
        # sign-void component, and being enclosed is a property of that whole
        # component. So `> 0` and `== size` agree, and this counts either.
        seen = np.bincount(cons_flat[enclosed[conservative]],
                           minlength=conservative_count + 1)
        unseen_labels = np.flatnonzero(seen[1:] == 0) + 1
        unseen_count = int(unseen_labels.size)
        unseen_mm3 = float(per_component[unseen_labels].sum())

    cavities: List[Cavity] = []
    if enclosed.any():
        from scipy import ndimage

        labels, count = ndimage.label(enclosed.reshape(tuple(counts)))
        flat = labels.reshape(-1)
        for index in range(1, count + 1):
            picked = flat == index
            # The VOID part of each cell, not the whole cell. A cell straddling
            # the cavity wall is part solid, and counting it whole would make
            # the cavities sum to more than the envelope adds -- measured, 10.2
            # mm3 against the 257.87 mm3 the envelope adds on the test cube, so
            # 4.0%, which is the wall's worth of boundary cells. (Written up as
            # "10.2 of 7998.5mm3" at first, which is 0.13% and names the
            # whole-cell envelope total rather than what the error is an error
            # in.) This makes `envelope - solid == sum(cavities)`
            # exact rather than approximate.
            void = (1.0 - fraction[picked])
            cavity_volume = float(void.sum()) * volume_per_cell
            cavity_centroid = tuple(
                float(v) for v in
                (void[:, None] * centres[picked]).sum(0) / void.sum())
            # UNWEIGHTED, unlike the centroid above: a box is about WHERE the
            # cavity is, and weighting its corners by void fraction would pull
            # them inward by an amount that says nothing a reader can use.
            corner = centres[picked]
            cavity_bounds = (tuple(float(v) for v in corner.min(axis=0)),
                             tuple(float(v) for v in corner.max(axis=0)))
            cavities.append(Cavity(volume_mm3=cavity_volume,
                                   centroid_mm=cavity_centroid,
                                   bounds_mm=cavity_bounds))
        cavities.sort(key=lambda c: -c.volume_mm3)

    return DisplacedVolume(
        solid_mm3=solid_volume,
        solid_centroid_mm=solid_centroid,
        envelope_mm3=envelope_volume,
        envelope_centroid_mm=envelope_centroid,
        cavities=cavities,
        resolution=resolution,
        contained=contained,
        cell_mm=cell,
        conservative_cavity_count=int(conservative_count),
        conservative_cavity_mm3=conservative_mm3,
        unseen_cavity_count=int(unseen_count),
        unseen_cavity_mm3=unseen_mm3,
        lowest_solid_mm=lowest_solid,
        up=tuple(float(v) for v in axis),
    )
