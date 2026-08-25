"""Two-part mold generation for silicone casting — the most
soft-robotics-specific fabrication feature, and pure SDF-space work.

A mold half is `mold_block - part - other_half`, where the split comes from a
user-authored *parting surface field* (a plane by default, but any `Field`
works). Registration pins are `smooth_union`'d cylinder pairs straddling the
parting surface; sprue and vent channels are subtracted cylinders.

Undercut detection is a warning, not an auto-fix. Whether a region is truly
unmoldable depends on the parting surface the user intends, how much the
cured silicone can flex on demolding, and whether they are willing to accept
tearing — none of which the geometry alone determines. Silently "fixing" an
undercut by altering the part would be worse than reporting it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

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
    half and subtracted (with clearance) from the other, so the halves only
    close in one alignment."""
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
) -> MoldHalves:
    """Build both halves of a mold around `part`.

    `shrink` grows the cavity to compensate for cure shrinkage — silicones
    contract on curing, so a cavity cut to nominal size yields an undersized
    part. `wall` is the block thickness added around the part's bounds.
    `pin_clearance` is added to the pin sockets so the halves actually close;
    a zero-clearance socket is an interference fit that will not seat.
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

    return MoldHalves(core=core, cavity=cavity, part=cavity_solid, block=block)


def _clip(field: Field, parting: Field, keep_negative: bool) -> Field:
    """Keep the portion of `field` on one side of the parting surface.

    The region where `parting < 0` is already described by `parting` itself as
    an SDF, so intersecting with it is `max(field, parting)` — not
    `max(field, -parting)`, which selects the opposite side. Getting this
    backwards yields two halves that are each the *complement* of what they
    should be: a mold whose block is hollow and whose cavity is solid.
    """
    signed = parting if keep_negative else Field(lambda p: -parting(p))
    return Field(lambda p: jnp.maximum(field(p), signed(p)), material=field.material)


def _part_bounds(part: Field, samples: int = 64, search: float = 200.0) -> Tuple:
    from ..sim.tetmesh import tight_bounds

    return tight_bounds(part, samples=samples)


@dataclass
class UndercutReport:
    """`fraction` is the share of sampled surface area whose normal faces
    back toward the parting surface — i.e. surface that a rigid mold half
    would have to pull through itself to release."""

    fraction: float
    points: np.ndarray          # sampled surface points flagged as undercut
    worst_depth: float          # how far the worst offender sits behind its draw direction

    @property
    def is_moldable(self) -> bool:
        # A hard zero is the wrong bar: a discretely sampled surface will
        # always show a few grazing-angle points near the parting line where
        # the numeric normal is ambiguous. What matters is whether there is a
        # *region* of back-facing surface.
        return self.fraction < 0.01

    def summary(self) -> str:
        if self.is_moldable:
            return f"no significant undercuts ({self.fraction * 100:.2f}% of sampled surface)"
        return (
            f"undercuts on {self.fraction * 100:.1f}% of sampled surface; "
            f"worst sits {self.worst_depth:.2f}mm behind its draw direction. "
            "Rigid halves cannot release this without tearing — move the "
            "parting surface, split into more parts, or accept a flexible pull."
        )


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
