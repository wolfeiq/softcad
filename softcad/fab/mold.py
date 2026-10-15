"""Two-part mold generation for silicone casting — the most
soft-robotics-specific fabrication feature, and pure SDF-space work.

A mold half is `mold_block - part - other_half`, where the split comes from a
user-authored *parting surface field* (a plane by default, but any `Field`
works). Registration pins are cylinders straddling the parting surface,
optionally blended at their roots; sprue and vent channels are subtracted fields.

Undercut detection is a warning, not an auto-fix. Whether a region is truly
unmoldable depends on the parting surface the user intends, how much the
cured silicone can flex on demolding, and whether they are willing to accept
tearing — none of which the geometry alone determines. Silently "fixing" an
undercut by altering the part would be worse than reporting it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from ..fields.core import Field
from ..fields.ops import offset, smooth_union, subtract, union
from ..fields.primitives import box, cylinder, half_space

_AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class MoldHalves:
    core: Field       # the half on the negative side of the parting field
    cavity: Field     # the half on the positive side
    part: Field       # the (shrink-compensated) part the cavity was cut from
    block: Field      # the enclosing block, for reference
    #: Declared inclusions seated in this mold, in the order they were given.
    #: Empty is "none declared", which is also what every caller that does not
    #: thread a Document gets — and is honest, because an undeclared insert is
    #: not an insert this tool knows about.
    seats: tuple = ()
    #: The shrink-compensated part BEFORE seats were cut from it.
    #:
    #: Kept because `part` above is the cast volume — part minus seats — and a
    #: point on an insert's own surface is by construction outside that. Asking
    #: "does this insert break the part's surface" against the seated solid
    #: answers yes for every insert, including a fully enclosed one. Measured:
    #: that mistake reported an interior sphere's seat as reachable.
    unseated: Optional[Field] = None


def parting_plane(axis: str = "z", value: float = 0.0) -> Field:
    """Default parting surface: an axis-aligned plane. Negative on one side,
    positive on the other, which is exactly what `two_part_mold` splits on."""
    normal = [0.0, 0.0, 0.0]
    normal[_AXES[axis]] = 1.0
    point = [0.0, 0.0, 0.0]
    point[_AXES[axis]] = value
    return half_space(point=point, normal=normal)


def registration_pins(
    positions,
    radius: float = 2.0,
    height: float = 4.0,
    axis: str = "z",
) -> Field:
    """Cylinders straddling the parting surface at `positions`. Added to one
    half and subtracted (with clearance) from the other. Placement, unique
    alignment and physical fit require separate checks. Height is the full
    centered cylinder height, not its protrusion into the other half."""
    field = None
    for position in positions:
        pin = cylinder(radius, height, center=position, axis=axis)
        field = pin if field is None else union(field, pin)
    if field is None:
        raise ValueError("registration_pins needs at least one position")
    return field


def two_part_mold(
    part: Field,
    parting: Optional[Field] = None,
    wall: float = 8.0,
    shrink: float = 0.0,
    bounds: Optional[Tuple] = None,
    pins: Optional[Field] = None,
    pin_clearance: float = 0.15,
    sprues: Optional[Field] = None,
    blend: float = 0.0,
    inclusions: Optional[Sequence] = None,
    seat_clearance: float = 0.15,
) -> MoldHalves:
    """Build both halves of a mold around `part`.

    `shrink` is a signed constant field offset of the cavity, not a calibrated
    percentage cure-shrinkage law. General implicit fields need not be metric
    distance fields. `wall` is added around the part's bounds.
    `pin_clearance` offsets the pin sockets. It is an unmeasured design input;
    neither positive nor zero clearance establishes physical assembly fit.

    `inclusions` are declared rigid inserts — `sim.inclusion.RigidInclusion`,
    as `Document.inclusions()` returns them. Their volume is **not cast**: the
    user places the insert and silicone is poured around it, so the cavity
    must leave a seat rather than a void to fill. Without this the mold is cut
    around the whole part and the insert is molded as though it were silicone.

    **Declared, never inferred.** The insert is identified because the design
    said so, not because a region is stiff — `sim/inclusion.py` records why
    that distinction is the whole point of the feature, and a mold that
    guessed from material contrast would seat whatever happened to be rigid.

    `seat_clearance` mirrors `pin_clearance` and carries the same status: it
    is the same physical fit — a printed socket receiving a rigid body — and
    the same *unmeasured* number. It is NOT derived from `fab/shrinkage.py`,
    which compensates the cast material and points the other way physically:
    silicone shrinks *onto* an insert and grips it. Inventing a fit tolerance
    from the shrinkage model would be a manufactured number wearing a measured
    one's clothes.
    """
    if parting is None:
        parting = parting_plane("z", 0.0)
    if bounds is None:
        bounds = _part_bounds(part)

    lo = np.asarray(bounds[0], dtype=np.float64) - wall
    hi = np.asarray(bounds[1], dtype=np.float64) + wall
    size = hi - lo
    center = (hi + lo) / 2.0
    block = box(tuple(size), center=tuple(center))

    cavity_solid = offset(part, shrink) if shrink else part

    # ORDER MATTERS, and the wrong order looks normal. `shrink` grows the
    # cavity so the CAST material can contract into size. A rigid insert does
    # not cure-shrink, so it is subtracted at NOMINAL size from the already
    # grown cavity. Doing it the other way — growing the difference — would
    # shrink the seat while growing the void, which is backwards on both
    # counts and produces a mold that looks fine.
    seated = list(inclusions or [])
    unseated = cavity_solid
    for inclusion in seated:
        cavity_solid = subtract(cavity_solid, offset(inclusion.field, seat_clearance))

    # split the block, then remove the part from each half
    negative = _clip(block, parting, keep_negative=True)
    positive = _clip(block, parting, keep_negative=False)

    core = subtract(negative, cavity_solid)
    cavity = subtract(positive, cavity_solid)

    if pins is not None:
        # pin stands proud of one half and is cut (with clearance) from the
        # other; blending avoids a sharp stress riser at the pin root
        core = smooth_union(core, _clip(pins, parting, keep_negative=False), blend) if blend > 0 else union(
            core, _clip(pins, parting, keep_negative=False)
        )
        cavity = subtract(cavity, offset(pins, pin_clearance))

    if sprues is not None:
        core = subtract(core, sprues)
        cavity = subtract(cavity, sprues)

    return MoldHalves(core=core, cavity=cavity, part=cavity_solid, block=block,
                      seats=tuple(seated), unseated=unseated)


def _clip(field: Field, parting: Field, keep_negative: bool) -> Field:
    """Keep the portion of `field` on one side of the parting surface.

    The region where `parting < 0` is already described by `parting` itself as
    an SDF, so intersecting with it is `max(field, parting)` — not
    `max(field, -parting)`, which selects the opposite side. Getting this
    backwards yields two halves that are each the *complement* of what they
    should be: a mold whose block is hollow and whose cavity is solid.
    """
    signed = parting if keep_negative else Field(lambda p: -parting(p))
    # Clipping can only remove points from each source sublevel set, even
    # when the user-supplied parting field has no bounded-domain contract.
    return Field(lambda p: jnp.maximum(field(p), signed(p)), material=field.material,
                 authored_domain=field.authored_domain, domain_dependencies=(field,))


def _part_bounds(part: Field, samples: int = 64, search: float = 200.0) -> Tuple:
    from ..sim.tetmesh import tight_bounds

    return tight_bounds(part, samples=samples)


@dataclass
class UndercutReport:
    """Nominal normal-direction diagnostic over selected field-band samples.

    `fraction` counts samples, not surface area. Empty sampling also returns
    zero in the existing detector; this record alone cannot establish coverage
    or physical release. `worst_depth` is a normal/grid-spacing proxy.
    """

    fraction: float
    points: np.ndarray          # field-band points flagged by the normal test
    worst_depth: float          # normal alignment times grid spacing, not extraction depth

    @property
    def is_moldable(self) -> bool:
        # Preserve the existing <1% sampled flag for callers. Despite this
        # legacy name, it is not a physical moldability or coverage verdict.
        return self.fraction < 0.01

    def summary(self) -> str:
        threshold = "below" if self.is_moldable else "at or above"
        return (
            f"Nominal undercut flags on {self.fraction * 100:.2f}% of selected field-band samples "
            f"({threshold} the legacy 1% threshold); normal/grid-spacing indicator "
            f"{self.worst_depth:.2f} mm. This is not a surface-area fraction or measured "
            "obstruction depth. Sampling may be empty or miss features; physical release "
            "and complete coverage remain unknown."
        )


def _seat_label(inclusion, index: int) -> str:
    """Name a seat by what the user placed.

    By KIND, because that is what they have to go and find on the bench.
    `RigidInclusion` carries no label field; an earlier version reached for one
    and fell through to "insert 0", which tells a reader with three inserts
    nothing about which of them floats.
    """
    kind = getattr(inclusion, "kind", None) or "insert"
    node = getattr(inclusion, "node_id", "") or ""
    return f"{kind} {node[:8]}".strip() if node else f"{kind} {index}"


@dataclass
class SeatReport:
    """Whether each declared insert's seat is reachable from outside the mold.

    An insert whose seat is fully enclosed by the cast volume leaves a void
    with no path to the block — an island in the middle of the cavity. The
    STL is valid and the mold is not wrong, but the insert cannot be
    pre-seated: it has to be dropped in during the pour.

    That is a real workflow and the normal way an embedded PCB gets into a
    cast part, which is why this reports rather than refuses. `export_mold`
    states the principle it follows: "an unmoldable geometry still produces
    perfectly valid-looking STLs, and silently handing those over is how a
    user finds out at the casting bench instead of at the screen". The answer
    to a silent failure is the report, not a locked door.
    """

    #: `(label, reachable)` per declared inclusion, in the order given.
    seats: tuple = ()

    @property
    def all_reachable(self) -> bool:
        return all(reachable for _, reachable in self.seats)

    def summary(self) -> str:
        if not self.seats:
            return "no declared inserts"
        if self.all_reachable:
            # Named even when nothing is wrong. The reader is standing at a
            # bench about to pour, and "1 declared insert(s)" does not tell
            # them there is an endcap they need to have in hand. A report that
            # only names things when they are broken is a report you cannot
            # work from.
            named = ", ".join(label for label, _ in self.seats)
            return (f"{len(self.seats)} declared insert(s) — {named} — every "
                    "seat open to the block: each can be placed before the pour")
        floating = [label for label, reachable in self.seats if not reachable]
        return (
            f"{len(floating)} of {len(self.seats)} insert seat(s) are enclosed "
            f"by the cast volume ({', '.join(floating)}). Those inserts cannot "
            "be pre-seated — pour to the seat depth, place the insert, then "
            "continue. Alternatively move the parting surface so the seat "
            "opens onto it, or accept a two-stage pour."
        )


def _reaches_the_block(inside, escapes, shape) -> bool:
    """Does any grid edge join a point inside the insert to one outside the cast?

    Orthogonal neighbours only. A diagonal step crosses a corner, where two
    surfaces can pass without meeting, so a face-adjacency test is the one that
    means "these touch".
    """
    a = inside.reshape(shape)
    b = escapes.reshape(shape)
    for axis in range(3):
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        lower, upper = tuple(lower), tuple(upper)
        if np.any(a[lower] & b[upper]) or np.any(b[lower] & a[upper]):
            return True
    return False


def seat_reachability(halves: "MoldHalves", parting: Optional[Field] = None,
                      resolution: int = 40, bounds: Optional[Tuple] = None) -> SeatReport:
    """Which declared seats have a path out of the cast volume.

    Measured on the SEAT, not on the part: a seat is reachable when the insert
    reaches the cast solid's surface, so the lump of mold material that holds
    it is continuous with the block. A fully interior insert does not, and the
    mold half then meshes as two disconnected bodies — measured on sphere(10)
    with an interior sphere(4): 2 bodies per half, both watertight, both
    exporting cleanly.

    SIGNS AND ADJACENCY, NEVER DISTANCES, and that restriction is the whole
    design. These fields are not exact SDFs: `fields/ops.py` builds unions from
    a hard `min`, and inside a union of overlapping solids a `min` field
    understates depth. So any rule that SUBTRACTS two of these fields is
    reading a number neither of them promises. What min/max does preserve
    exactly is the SIGN — `min < 0` iff inside either operand, `max < 0` iff
    inside both, `max(a, -b) < 0` iff inside `a` and outside `b` — so a rule
    written in signs alone holds on every field this repo can compile.

    The rule: mark the grid points inside the insert, mark the grid points
    outside the cast solid, and look for a grid EDGE joining one of each. An
    edge means the two surfaces meet between its endpoints, so the insert
    reaches the outside and its seat is continuous with the block.

    TWO RULES THAT LOOK RIGHT AND ARE NOT, both measured failing, both recorded
    so they are not tried a fourth time. Subtracting the fields — `insert(p) -
    cast(p) <= 0` — rests on an SDF ball argument that needs exact distances,
    and on `union(sphere(10)@z=-5, sphere(10)@z=+5)` with a `sphere(6)` insert
    buried under 2.19mm of cast everywhere it answers REACHABLE, because at the
    origin the min-field reads -5.0 against the insert's -6.0. Testing
    containment — `inside(p) and outside_cast(p)` — fails the opposite way:
    `Document.compile()` unions a declared insert INTO the body, so insert
    material is inside the part by construction and a plainly protruding insert
    answers ENCLOSED. Measured, both at resolution 48.

    PER COMPONENT WITHIN EACH HALF, and the order of those two words is the
    whole of it. The seat is a lump of mold material in each half separately,
    so an insert that reaches the surface on only one side of the parting
    surface leaves a connected seat there and an island in the other. And an
    insert is not always one lump: a two-lobe insert —
    `union(sphere(3)@z=-8, sphere(2)@z=-2)` in a sphere(10) — has one lobe
    through the surface and one buried, and asked as a whole it answers
    reachable while the buried lobe's seat floats.

    Splitting comes FIRST because the parting surface is a cut, not an exit. A
    lump joined only through the other half — a staple, whose bridge lies above
    the plane and whose two legs reach below it, one protruding and one not —
    is one component in 3D and two seats in the core. Labelled before the
    split, the protruding leg vouches for the buried one and the answer is
    reachable while the core half meshes as two bodies. Labelled within each
    half, each piece answers for itself. Measured on sphere(10): a 4x4x16 post
    through the bottom, crossing z=0, meshes to 1 body in the core and 2 in the
    cavity — and the global answer calls that reachable, telling the user to
    pre-seat an insert one half cannot hold. A half holding no part of the
    insert has no seat to lose and is not counted against it: a 4x4x6 stud
    wholly below the plane meshes to 1 body in both halves and is genuinely
    reachable.

    Against the SHRUNK cast solid, which makes `shrink` bury a seat that would
    otherwise open, and that is correct rather than pedantic: the cavity is
    grown so the cast part contracts to nominal, the insert is not, so in the
    mold the insert's face really does sit `shrink` below the cavity wall.
    Measured on a protruding insert that reads reachable at shrink=0: at
    shrink=0.5 the same seat reads enclosed. Offsetting a bound field moves its
    level set only approximately, but an understating field grows OVER-far, so
    the error buries seats rather than opening them — the safe direction.

    THE RESOLUTION LIMIT, stated because it runs the UNSAFE way. Two surfaces
    closer together than one grid step cannot be told apart from touching, so a
    cast skin thinner than the step reads as REACHABLE — it tells the user to
    pre-seat an insert that is sealed in. It is a bound rather than a sharp
    threshold, since whether a given skin is crossed also depends on how the
    grid falls against it: measured on a sphere(4) in a sphere(10), a 0.05mm
    and a 0.1mm skin read reachable at every resolution tried, a 0.2mm skin
    read reachable once the step passed it, and a 0.4mm skin read enclosed even
    at a step of 0.875. Raise `resolution` to resolve a thinner skin. The
    earlier versions of this function claimed the opposite — that a miss is
    always conservative — and that claim was false for both of them.

    Everything else about a miss is conservative: an insert the grid never
    samples inside contributes no verdict, and a seat with no verdicts reports
    ENCLOSED, which tells the user to place the insert during the pour.

    `bounds` is the sampling region, and passing it is the escape hatch when an
    insert's own bounds cannot be auto-detected — see the guard below.
    """
    if not halves.seats:
        return SeatReport()

    checked = []
    for index, inclusion in enumerate(halves.seats):
        label = _seat_label(inclusion, index)
        field = inclusion.field
        if bounds is not None:
            lo, hi = bounds
        else:
            try:
                lo, hi = _part_bounds(field)
            except ValueError:
                # `_auto_bounds` grows a cubical probe grid, and a high aspect
                # ratio slab slips between its samples: box((40, 40, 1.0))
                # raises here while box((30, 30, 0.8)) does not, so it is a
                # geometry-dependent cliff rather than a size limit — and a
                # flat plate is the embedded-PCB case this feature exists for.
                # Unguarded, the exception left `export_mold` as an unhandled
                # 500 on a document that exported fine without the insert.
                #
                # Reported ENCLOSED, the conservative answer: it tells the user
                # to place the insert during the pour, which is correct advice
                # even when an opening exists. Pass `bounds` to measure it.
                checked.append((label, False))
                continue
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        # sample a little beyond the insert, so the grid brackets its surface
        pad = 0.05 * float(np.linalg.norm(hi - lo))
        grid = [np.linspace(lo[i] - pad, hi[i] + pad, resolution) for i in range(3)]
        pts = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)

        # against the UNSEATED solid: `halves.part` already has this seat cut
        # out of it, so the skin between insert and cast would read as zero
        # everywhere and every seat as reachable. Required, not defaulted:
        # falling back to `part` fails silently and in the all-clear direction,
        # which is the exact failure `unseated` was added to prevent.
        if halves.unseated is None:
            raise ValueError(
                "these MoldHalves carry seats but no `unseated` solid, so seat "
                "reachability cannot be measured — `part` already has the "
                "seats cut out of it and would report every one of them "
                "reachable. Build the halves with `two_part_mold`.")
        shape = (resolution, resolution, resolution)
        inside = np.asarray(field(pts)) <= 0.0
        escapes = np.asarray(halves.unseated(pts)) > 0.0

        if parting is None:
            sides = [np.ones(inside.shape, dtype=bool)]
        else:
            # Strictly one side or the other, so sampled points landing exactly
            # ON the parting surface belong to neither half. They are a few
            # hundred of 40^3 and dropping them can only withhold an escape
            # route, never invent one, so it errs toward ENCLOSED.
            side = np.asarray(parting(pts))
            sides = [side < 0.0, side > 0.0]

        # LABEL INSIDE EACH HALF, not before the split, because the parting
        # surface is a CUT and not an exit. A lump joined only through the
        # other half arrives here as two or more disjoint pieces, and asking
        # `_reaches_the_block` about their union lets the piece that breaks the
        # surface vouch for the piece that is sealed in — which is the same
        # defect this per-component loop was written to fix, one level down.
        # Measured on a staple (a bridge in the upper half joining one leg that
        # protrudes and one that does not): labelled first, the answer is
        # reachable while the core half meshes as two bodies.
        #
        # Safe by construction rather than by luck: splitting first can only
        # break a lump into more pieces, and every piece must now reach the
        # block on its own, so a verdict can only move toward ENCLOSED.
        verdicts = []
        for holds in sides:
            lumps, count = ndimage.label((inside & holds).reshape(shape))
            lumps = lumps.reshape(-1)
            for component in range(1, count + 1):
                verdicts.append(_reaches_the_block(lumps == component, escapes, shape))

        # EVERY lump in every half that holds one, and `all` over an empty list
        # is True — so the emptiness is tested first, and it is the ONLY guard:
        # an insert the grid never samples inside produces no components, hence
        # no verdicts, and lands here rather than on a second early return that
        # a test could pass against without ever reaching this line. The
        # previous version started from `reachable = True` and only ever
        # cleared it, so a seat nothing had judged reported ALL-CLEAR.
        checked.append((label, bool(verdicts) and all(verdicts)))

    return SeatReport(seats=tuple(checked))


def detect_undercuts(
    part: Field,
    parting: Optional[Field] = None,
    resolution: int = 48,
    bounds: Optional[Tuple] = None,
    tolerance: float = 0.05,
) -> UndercutReport:
    """Flag surface regions a rigid mold half cannot draw away from.

    Method: sample points near the part's surface, take the surface normal as
    the normalized SDF gradient, and take the draw direction as the parting
    field's gradient (outward from the parting surface, pointing the way that
    half is pulled). A point is an undercut when its normal opposes the draw
    direction on its own side — the surface faces back toward the mold rather
    than away from it.
    """
    if parting is None:
        parting = parting_plane("z", 0.0)
    if bounds is None:
        bounds = _part_bounds(part)

    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    axes = [np.linspace(lo[d], hi[d], resolution) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    spacing = float(np.max((hi - lo) / (resolution - 1)))
    values = np.asarray(part(grid))
    near_surface = np.abs(values) < spacing
    if not near_surface.any():
        return UndercutReport(fraction=0.0, points=np.empty((0, 3)), worst_depth=0.0)

    points = grid[near_surface]
    normals = _gradient(part, points, eps=spacing * 0.25)
    draw = _gradient(parting, points, eps=spacing * 0.25)
    side = np.sign(np.asarray(parting(points)))
    side[side == 0] = 1.0

    # each half pulls along its own outward direction
    pull = draw * side[:, None]
    alignment = np.einsum("ij,ij->i", normals, pull)

    undercut = alignment < -tolerance
    fraction = float(undercut.mean())
    worst = float(-alignment[undercut].min() * spacing) if undercut.any() else 0.0
    return UndercutReport(fraction=fraction, points=points[undercut], worst_depth=worst)


def _gradient(field: Field, points: np.ndarray, eps: float) -> np.ndarray:
    grads = np.zeros_like(points)
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = eps
        plus = np.asarray(field(points + step))
        minus = np.asarray(field(points - step))
        grads[:, axis] = (plus - minus) / (2 * eps)
    norms = np.linalg.norm(grads, axis=1, keepdims=True)
    return grads / np.maximum(norms, 1e-12)


#: Percentile of the sampled draft distribution used for the pass/fail
#: decision, rather than the minimum.
#:
#: The minimum over sampled surface points is a single-sample extremum — the
#: noisiest statistic available, and this project has been caught by that
#: shape before with peak strain (session 24, where refining the mesh moved
#: the peak 6.8% and reversed it while the field barely changed).
#:
#: Here it is worse than noisy: `detect_undercuts` already records that a
#: discretely sampled surface "will always show a few grazing-angle points
#: near the parting line where the numeric normal is ambiguous", and those
#: points sit at exactly 0 degrees of draft by construction. A minimum would
#: therefore report 0 for every part ever checked, including a cone.
#:
#: The 5th percentile keeps a genuine vertical *wall* — which is a region,
#: not a sliver — while ignoring the parting-line ring.
DRAFT_PERCENTILE = 5.0


@dataclass
class DraftReport:
    """Draft angle over a part's surface, in degrees, signed.

    Positive is draft in the pulling direction; **negative is an undercut**,
    the same condition `detect_undercuts` reports as a fraction. The two
    measure the same geometry — this one keeps the magnitude where that one
    keeps the sign.
    """
    #: Signed draft angle at each sampled surface point, degrees.
    angles: np.ndarray
    #: The points themselves, so a thin region can be found.
    points: np.ndarray

    @property
    def minimum(self) -> float:
        """Worst single sample. Reported, but do not decide on it — see
        `DRAFT_PERCENTILE`."""
        return float(np.min(self.angles)) if len(self.angles) else float("nan")

    @property
    def critical(self) -> float:
        """The `DRAFT_PERCENTILE`-th percentile — the number to decide on."""
        if not len(self.angles):
            return float("nan")
        return float(np.percentile(self.angles, DRAFT_PERCENTILE))

    @property
    def median(self) -> float:
        return float(np.median(self.angles)) if len(self.angles) else float("nan")

    def fraction_below(self, required_degrees: float) -> float:
        """Share of the sampled surface with less draft than required."""
        if not len(self.angles):
            return 0.0
        return float(np.mean(self.angles < required_degrees))

    def passes(self, required_degrees: float) -> bool:
        """Whether the part draws at `required_degrees`.

        Decided on `critical`, not `minimum`, because the minimum is
        dominated by grazing-angle samples at the parting line that sit at
        zero by construction.
        """
        return bool(np.isfinite(self.critical) and self.critical >= required_degrees)

    def summary(self, required_degrees: float = 1.0) -> str:
        if not len(self.angles):
            return "no surface sampled"
        if self.passes(required_degrees):
            return (f"draws at {required_degrees:.1f} deg: "
                    f"{DRAFT_PERCENTILE:.0f}th percentile {self.critical:.2f} deg, "
                    f"median {self.median:.2f}")
        return (f"insufficient draft for {required_degrees:.1f} deg: "
                f"{DRAFT_PERCENTILE:.0f}th percentile {self.critical:.2f} deg over "
                f"{100 * self.fraction_below(required_degrees):.1f}% of the surface")


def draft_angles(
    part: Field,
    parting: Optional[Field] = None,
    resolution: int = 48,
    bounds: Optional[Tuple] = None,
) -> DraftReport:
    """Draft angle across a part's surface, against a draw direction.

    Same sampling as `detect_undercuts` — points near the zero level set,
    normals from the SDF gradient, draw direction from the parting field's
    gradient — but reporting the **angle** rather than its sign. A wall
    parallel to the draw has 0 degrees and cannot release; a face square to
    it has 90; a wall leaning back has a negative angle and is an undercut.

    `draft = arcsin(n . d)` with both unit vectors, which is exact: the
    angle between the surface and the draw direction is the complement of
    the angle between the normal and the draw direction.

    **Decide on `critical`, not `minimum`.** A discretely sampled surface
    always has grazing-angle points at the parting line whose numeric normal
    is ambiguous and whose draft is zero by construction, so the minimum is
    zero for every part including a cone.
    """
    if parting is None:
        parting = parting_plane("z", 0.0)
    if bounds is None:
        bounds = _part_bounds(part)

    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    axes = [np.linspace(lo[d], hi[d], resolution) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    spacing = float(np.max((hi - lo) / (resolution - 1)))
    values = np.asarray(part(grid))
    near_surface = np.abs(values) < spacing
    if not near_surface.any():
        return DraftReport(angles=np.empty(0), points=np.empty((0, 3)))

    points = grid[near_surface]
    normals = _gradient(part, points, eps=spacing * 0.25)
    draw = _gradient(parting, points, eps=spacing * 0.25)
    side = np.sign(np.asarray(parting(points)))
    side[side == 0] = 1.0

    # each half pulls along its own outward direction, as in detect_undercuts
    pull = draw * side[:, None]
    alignment = np.clip(np.einsum("ij,ij->i", normals, pull), -1.0, 1.0)

    return DraftReport(angles=np.degrees(np.arcsin(alignment)), points=points)


@dataclass
class DraftSamples:
    """Nominal field-band samples with explicit missing/ambiguous evidence.

    Angles/points contain only finite nonzero-normal samples away from the
    parting plane. Counts describe the full requested grid and candidate
    band; these are sample counts, never surface-area measures.
    """

    angles: np.ndarray
    points: np.ndarray
    sample_count: int
    invalid_normal_count: int
    invalid_field_count: int
    parting_line_count: int
    bounds_mm: tuple
    spacing_mm: float

    @property
    def valid_normal_count(self):
        return len(self.angles)


def _draft_unit_gradient(field, points, eps):
    """Normalize finite differences without imposing a field-magnitude floor."""
    grads = np.empty_like(points, dtype=np.float64)
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = eps
        plus = np.asarray(field(points + step), dtype=np.float64)
        minus = np.asarray(field(points - step), dtype=np.float64)
        # The common positive factor 1/(2*eps) cancels during normalization.
        # Omitting it avoids overflow for very small, valid step lengths.
        with np.errstate(invalid="ignore", over="ignore"):
            grads[:, axis] = plus - minus
    scales = np.max(np.abs(grads), axis=1)
    valid = np.isfinite(grads).all(axis=1) & np.isfinite(scales) & (scales > 0)
    unit = np.zeros_like(grads)
    scaled = grads[valid] / scales[valid, None]
    unit[valid] = scaled / np.linalg.norm(scaled, axis=1)[:, None]
    return unit, valid


def sample_draft_angles(part: Field, parting: Optional[Field] = None,
                        resolution: int = 48, bounds: Optional[Tuple] = None) -> DraftSamples:
    """Diagnostic version of the existing nominal draft-angle sampling rule.

    Uses the same Cartesian band ``abs(phi) < max(grid spacing)`` and central
    differences as ``draft_angles``. General implicit fields need not measure
    distance: neither this band nor its percentiles certify surface coverage
    or release. Positive rescaling preserves each usable normalized gradient,
    but can change which band points are selected. Points on the parting plane
    have no assigned half and are reported separately, without a guessed angle.
    Legacy ``draft_angles``/``DraftReport`` remain available unchanged.
    """
    if isinstance(resolution, (bool, np.bool_)) or not isinstance(resolution, (int, np.integer)) or resolution < 2:
        raise ValueError("draft sampling resolution must be an integer of at least 2")
    if parting is None:
        parting = parting_plane("z", 0.0)
    if bounds is None:
        bounds = _part_bounds(part)
    box = np.asarray(bounds, dtype=np.float64)
    if box.shape != (2, 3) or not np.isfinite(box).all() or not np.all(box[1] > box[0]):
        raise ValueError("draft sampling bounds must contain finite increasing lower/upper xyz coordinates")
    lo, hi = box
    spacing = float(np.max((hi - lo) / (resolution - 1)))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("draft sampling spacing must be finite and positive")
    axes = [np.linspace(lo[d], hi[d], resolution) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    values = np.asarray(part(grid), dtype=np.float64)
    finite = np.isfinite(values)
    points = grid[finite & (np.abs(values) < spacing)]
    sample_count = len(points)
    diagnostics = dict(sample_count=sample_count,
                       invalid_field_count=int(np.count_nonzero(~finite)),
                       bounds_mm=(tuple(lo), tuple(hi)), spacing_mm=spacing)
    if not sample_count:
        return DraftSamples(angles=np.empty(0), points=np.empty((0, 3)),
                            invalid_normal_count=0, parting_line_count=0, **diagnostics)
    normals, valid_normal = _draft_unit_gradient(part, points, spacing * .25)
    draw, valid_draw = _draft_unit_gradient(parting, points, spacing * .25)
    parting_values = np.asarray(parting(points), dtype=np.float64)
    finite_parting = np.isfinite(parting_values)
    on_parting = finite_parting & (parting_values == 0)
    normal_valid = valid_normal & valid_draw & finite_parting
    valid = normal_valid & ~on_parting
    pull = draw[valid] * np.sign(parting_values[valid])[:, None]
    alignment = np.clip(np.einsum("ij,ij->i", normals[valid], pull), -1., 1.)
    return DraftSamples(angles=np.degrees(np.arcsin(alignment)), points=points[valid],
                        invalid_normal_count=int(np.count_nonzero(~normal_valid)),
                        # Make counts disjoint: invalid normals take precedence.
                        parting_line_count=int(np.count_nonzero(on_parting & normal_valid)),
                        **diagnostics)
