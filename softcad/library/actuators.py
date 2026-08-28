"""Soft-robotics feature library: the parametric templates a researcher
actually reaches for, built from the kernel's primitives and ops.

These are functions returning `Field`s rather than a new node type each,
because every one of them is a *composition* of existing ops — a bellows is a
patterned torus subtraction, a flexure is a thinned web. Keeping them as
compositions means they inherit material propagation, domain warps, meshing,
solving and mold export with no per-feature plumbing, and a user can always
drop to the underlying ops when a template does not fit.

Dimensions are in millimetres throughout, matching the rest of the authoring
layer.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from ..fields.core import Field
from ..fields.ops import (
    intersect,
    linear_pattern,
    smooth_subtract,
    smooth_union,
    subtract,
    union,
)
from ..fields.primitives import box, cylinder, half_space, sphere, torus
from ..fields.sweep import extrude, sweep_along_path
from ..fields.transform import rotate, translate
from ..sketch.profile import Sketch

_AXES = {"x": 0, "y": 1, "z": 2}


def pneumatic_channel(
    path: Sequence[Tuple[float, float, float]],
    radius: float = 2.0,
    blend: float = 0.0,
) -> Field:
    """An internal air channel to be subtracted from a body.

    Returned as a *solid* to subtract rather than as an already-hollow body,
    so the caller controls whether it is cut before or after other features —
    cutting a channel before a `shell` gives a very different part from
    cutting it after, and only the caller knows which they meant.
    """
    if len(path) < 2:
        raise ValueError("a channel needs at least two path points")
    profile = Sketch.circle(radius, segments=24)
    return sweep_along_path(profile, path, k=blend)


def pneumatic_cavity(
    length: float,
    width: float,
    height: float,
    center=(0.0, 0.0, 0.0),
    fillet: float = 1.0,
) -> Field:
    """A single inflatable chamber. Corners are rounded by `fillet` because a
    sharp internal corner in an elastomer is a tear initiation site — the
    chamber wall fails there first under repeated actuation."""
    if fillet <= 0:
        return box((length, width, height), center=center)
    # a box grown from a smaller box by `fillet` has radiused edges
    inner = box((max(length - 2 * fillet, 1e-3), max(width - 2 * fillet, 1e-3), max(height - 2 * fillet, 1e-3)),
                center=center)
    return Field(lambda p: inner(p) - fillet, material=inner.material)


def bellows(
    length: float,
    radius: float,
    count: int,
    groove_radius: float = 1.5,
    axis: str = "z",
    center=(0.0, 0.0, 0.0),
    blend: float = 0.5,
) -> Field:
    """A bellows tube: a cylinder with `count` circumferential grooves.

    The grooves locally remove hoop material, so pressure lengthens the tube
    in preference to bulging it. **Measured, and weaker than this docstring
    used to claim.** Hollowed to a 3.5mm bore in an 8mm tube, pressurised to
    20 kPa on Tier 2, axial extension over peak radial bulge:

        groove_radius   1.0    1.5    2.5    3.5    4.0
        root wall      3.5mm  3.0mm  2.0mm  1.0mm  0.5mm
        extension/bulge 0.46   0.52   0.64    --     --

    The effect is real and monotonic — thinning the groove root from 3.5mm
    to 2.0mm takes the ratio from 0.46 to 0.64 — but it never reaches parity
    in the range measured. A plain tube of the same wall measures 0.43, so at
    the shallow end a bellows is barely distinguishable from no bellows at
    all. **Both shapes bulge more than they extend**, which is the opposite
    of what "extends far more readily than it bulges" promised.

    **Measured again at a deep groove on a conforming mesh, the mechanism is
    real and large.** At `count=3` (10mm spacing, so grooves up to 4.9 stay
    legal) and 20 kPa, mean axial extension of the free end:

        part              plain tube   gr=3.0   gr=4.0
        root wall             4.5mm     1.5mm    0.5mm
        extension (mean)     0.1153    0.4495   1.5395

    **A deeply grooved bellows extends 13x more than a plain tube of the
    same wall**, and that number is mesh-convergent: solved on two different
    surfaces it reads 1.5395 and 1.5147, a **1.6%** spread.

    The *ratio* of extension to bulge is not quotable, and the earlier tables
    below should be read with that in mind. Bulge moves **67%** between those
    same two meshes while extension moves 1.6%, because bulge is local wall
    deformation at the thinnest feature and a thin feature converges slowly.
    It scales with the root: **23.2%** spread at a 1.5mm root against
    **66.6%** at 0.5mm. This is not a metric artifact — reselecting by the
    design radius instead of the realised maximum changed it by half a
    percent. See `curvature.ratio_is_trustworthy`.

    **The two dashes were two different problems, and only one was the
    mesher.** At a 1.0mm root the stair-stepped grid punches through the wall
    and the cavity vents; a *conforming* mesh of the same part seals it to
    0.99 of design volume, so that half is a Tier 1 meshing limit and is
    liftable. But those columns are also past the **groove-merge** limit
    below: at `groove_radius` 3.5 with this spacing the grooves overlap and
    the part is no longer a bellows at all, just a thinner plain tube. Its
    outer radius collapses from 7.99mm to 6.14mm. Measure a deep-groove
    bellows on a conforming mesh, and keep the grooves apart.

    Grooves are blended rather than sharp for the same tear-initiation reason
    as `pneumatic_cavity`'s fillet — which also erodes the peaks slightly
    before the hard limit bites, measured at 7.57mm when `2*groove_radius`
    exactly equals the spacing.
    """
    if count < 1:
        raise ValueError("a bellows needs at least one groove")
    spacing = length / count
    if 2.0 * groove_radius >= spacing:
        raise ValueError(
            f"groove_radius {groove_radius} spans {2.0 * groove_radius} "
            f"axially but the grooves are only {spacing} apart, so they "
            "merge into one continuous cut and the result is a plain thin "
            "tube rather than a bellows. Measured: the outer radius collapses "
            "from 7.99mm to 6.14mm as this limit is crossed. Reduce "
            "groove_radius, reduce count, or lengthen the tube."
        )
    if groove_radius >= radius:
        raise ValueError(
            f"groove_radius {groove_radius} reaches the axis of a tube of "
            f"radius {radius}: the grooves would sever it into rings rather "
            "than grooving it. The mechanism wants a deep groove and the "
            "mesher cannot resolve a thin root, so there is a real ceiling "
            "here — see this function's docstring for the measured table."
        )
    axis_idx = _AXES[axis]
    center = np.asarray(center, dtype=np.float64)

    tube = cylinder(radius, length, center=tuple(center), axis=axis)

    grooves = None
    for i in range(count):
        offset = -length / 2.0 + spacing * (i + 0.5)
        groove_center = center.copy()
        groove_center[axis_idx] += offset
        ring = torus(radius, groove_radius, center=tuple(groove_center), axis=axis)
        grooves = ring if grooves is None else union(grooves, ring)

    return smooth_subtract(tube, grooves, blend) if blend > 0 else subtract(tube, grooves)



#: Spine arc that bends most, measured, in degrees.
#:
#: Bending must return to zero at both ends — a spine wrapping the whole tube
#: grooves nothing, and no spine at all is a symmetric bellows that only
#: extends — so an interior maximum is the physical signature, and this is it.
#: Six designs at 20 kPa on conforming meshes, tip rotation from differential
#: extension:
#:
#:      spine arc   180    158    136    112     83     52
#:      bend (deg) 4.734  4.964  6.124  5.132  4.086  2.110
#:
#: 136 deg beats 158 deg and 112 deg beats 83 deg, both outside the measured
#: 17.4% discretisation spread; 136 against 112 is inside it, so the peak is
#: bracketed to roughly 112-158 deg rather than located exactly.
BEST_SPINE_ARC = 136.0

#: Root wall above which most of the available bend has been given up, in mm.
#:
#: Measured tip rotation against the wall the groove leaves, 30mm tube at
#: 20 kPa: **6.124 deg at 0.50mm, 1.674 at 1.50mm, 0.695 at 2.00mm** — an 8.8x
#: span, the widest of any axis in this actuator. 1.0mm sits just below the
#: 1.674 point, so a part warned about here has given up at least ~4x.
SHALLOW_ROOT = 1.0



def deepest_legal_groove(length: float, radius: float, count: int,
                         bore_radius: float = 3.5, margin: float = 0.1) -> float:
    """The deepest groove a given count leaves room for.

    Two independent limits bind, and which one binds depends on the count:

      * the **merge rule**, `2 * groove_radius < length / count` — grooves
        wider than their spacing run into one continuous cut, and the part is
        a plain thin tube rather than a bellows
      * the **bore**, `groove_radius < radius - bore_radius` — past that the
        groove opens into the cavity and there is nothing to pressurise

    `count` and `groove_radius` therefore trade against each other, and the
    trade is expensive because depth is the far stronger lever. Measured on a
    30mm tube at 20 kPa, tip rotation against the root wall the groove leaves:

        root wall   0.50mm   0.90mm   1.50mm   2.00mm
        bend         6.124      —      1.674    0.695

    So the counts that matter are the ones that still permit a 0.5mm root. On
    a 30mm tube of radius 8 with a 3.5mm bore that is `count <= 3`; at count 4
    the merge rule caps the groove at 3.75 and the root cannot go below
    0.75mm, and at count 5 below 1.5mm.

    `margin` keeps the result strictly inside both limits, since both guards
    reject the boundary itself.
    """
    if count < 1:
        raise ValueError("a bellows needs at least one groove")
    by_merge = length / count / 2.0
    by_bore = radius - bore_radius
    deepest = min(by_merge, by_bore) - margin
    if deepest <= 0.0:
        raise ValueError(
            f"count {count} on a tube of length {length} leaves no legal "
            f"groove: the merge rule caps groove_radius at {by_merge:.3f} and "
            f"the bore at {by_bore:.3f}, and a margin of {margin} exhausts "
            "what is left. Reduce count, lengthen the tube, or narrow the bore."
        )
    return float(deepest)

def asymmetric_bellows(
    length: float,
    radius: float,
    count: int,
    groove_radius: float = 4.0,
    bore_radius: float = 3.5,
    spine_arc: float = BEST_SPINE_ARC,
    axis: str = "z",
    center=(0.0, 0.0, 0.0),
) -> Field:
    """A bellows grooved on one side only, which bends instead of extending.

    A symmetric bellows lengthens under pressure — 13x a plain tube at a 0.5mm
    groove root. Fill the grooves over `spine_arc` degrees of the
    circumference and that side cannot lengthen, so the tube curls toward it.
    The spine is a segment of the original cylinder, so the outer profile is
    unchanged and the only difference is which side keeps its hoop material.

    Returns the solid part with the bore already subtracted; pressurise the
    cavity and read tip rotation from the *differential extension* of the two
    sides, not from lateral displacement — see `curvature.control_leak` for
    why the obvious metric fails.

    **What this actuator can do, measured, and it is less than a gripper
    needs.** At the optimum on a 30mm tube of 8mm radius, 3 grooves, 0.5mm
    root, 20 kPa: **6.124 deg**, which is **0.204 deg/mm** of curvature. A
    PneuNet gripper finger sweeps 90 deg; over 30mm that is 3.0 deg/mm, so
    this is **15x short**, and both design axes are at their limits:

      * `spine_arc` has an interior optimum at `BEST_SPINE_ARC` and falls off
        on both sides — the whole axis spans 2.9x.
      * `groove_radius` is the stronger lever, spanning 8.8x from a 2.0mm root
        to a 0.5mm one, but the root is `radius - groove_radius - bore_radius`
        and the best design already sits at 0.5mm. Deeper breaks into the bore.

    The response is also sub-linear in pressure — `0.5326 * kPa ** 0.832`,
    fitted over a decade of load to 5.4% — so raising the pressure buys less
    than proportionally. Reaching 90 deg needs a longer actuator, a different
    mechanism, or a material change; it is not reachable by tuning these.

    **Which counts have actually been solved.** `count=3` is the measured
    design throughout this project. `count=2` at the same groove depth is the
    controlled comparison the sweep needs — same depth, only the count differs
    — and it has **resisted every solver configuration tried**:

        session   minimiser      nu      outcome
        1.25      Newton-CG      0.45    stalled, 1.473 deg
        1.25      trust-ncg      0.45    stalled, 0.011 deg
        1.25      trust-krylov   0.45    stalled, 0.018 deg
        1.50      trust-krylov   0.499   no result in 47 min / 4953s CPU

    The three stalled answers span 130x and all carry `converged=False`.
    `count=4` ran past 3000s under trust-krylov and was abandoned. So the
    count axis is **unreachable with the tools here**, not merely unswept, and
    a fire that tries it again should expect to spend an hour for nothing.

    What is known about it is geometric rather than solved: `count>=4` forces
    a shallower groove through `deepest_legal_groove`, and depth is the
    strongest lever, so high counts spend it. That argument is in
    `deepest_legal_groove` with its table.

    Raises when the groove would break into the bore, and when the grooves
    would merge into one continuous cut (`bellows`'s own rule), because both
    produce a part that is no longer a bellows but still meshes and solves.
    """
    root = radius - groove_radius - bore_radius
    if root <= 0.0:
        raise ValueError(
            f"groove_radius {groove_radius} leaves a root wall of {root:.3f}mm "
            f"against a bore of {bore_radius} in a tube of radius {radius} — "
            "the groove breaks into the cavity, so there is no sealed chamber "
            "to pressurise. Root wall is radius - groove_radius - bore_radius."
        )
    if not 0.0 < spine_arc < 360.0:
        raise ValueError(
            f"spine_arc {spine_arc} must be in (0, 360) degrees; at 0 there is "
            "no spine and the part is a symmetric bellows that only extends, "
            "at 360 nothing is grooved and it does not move at all"
        )

    # Depth is the strong lever and the merge rule is what usually takes it
    # away, so say which limit is binding and what it costs. Warn rather than
    # refuse: a shallow-grooved actuator is a legitimate part, it just bends
    # far less than the caller probably expects.
    if root > SHALLOW_ROOT:
        deepest = length / count / 2.0
        binding = ("the merge rule, which caps groove_radius at "
                   f"{deepest:.2f} at count={count}"
                   if deepest < radius - bore_radius else
                   "the bore")
        warnings.warn(
            f"groove_radius {groove_radius} leaves a {root:.2f}mm root wall. "
            f"Measured tip rotation against root wall on a 30mm tube at "
            f"20 kPa: 6.124 deg at 0.50mm, 1.674 at 1.50mm, 0.695 at 2.00mm "
            f"— depth is the strongest lever in this actuator and this is "
            f"most of it. The binding limit here is {binding}; "
            f"`deepest_legal_groove` returns what this count allows, and a "
            f"lower count allows more.",
            RuntimeWarning,
            stacklevel=2,
        )

    grooved = bellows(length=length, radius=radius, count=count,
                      groove_radius=groove_radius, axis=axis, center=center)
    tube = cylinder(radius, length, center=center, axis=axis)
    # spine_arc = 2*acos(offset/radius), so the plane sits at this offset
    offset = float(radius * np.cos(np.radians(spine_arc) / 2.0))
    lateral = {"z": (1.0, 0.0, 0.0), "y": (1.0, 0.0, 0.0), "x": (0.0, 1.0, 0.0)}[axis]
    point = tuple(c + offset * n for c, n in zip(center, lateral))
    keep = intersect(tube, half_space(point=point,
                                      normal=tuple(-n for n in lateral)))
    bore = cylinder(bore_radius, length - 2.0 * (radius - bore_radius),
                    center=center, axis=axis)
    return subtract(union(grooved, keep), bore)

def compliant_hinge(
    length: float,
    width: float,
    thickness: float,
    web_thickness: float,
    center=(0.0, 0.0, 0.0),
    axis: str = "y",
) -> Field:
    """A living hinge: a block thinned to `web_thickness` across a line, so
    bending localizes there instead of distributing along the part.

    `web_thickness` is deliberately a separate parameter from a fillet radius.
    Hinge stiffness scales with thickness cubed, so this is the number a user
    tunes to hit a target bending moment, and burying it inside a blend radius
    would make that relationship unavailable.
    """
    if web_thickness >= thickness:
        raise ValueError("web_thickness must be less than the block thickness to form a hinge")
    body = box((length, width, thickness), center=center)
    # remove material from both faces along the hinge line
    notch_depth = (thickness - web_thickness) / 2.0
    notch_radius = max(notch_depth, 1e-3)
    hinge_axis = "y" if axis == "y" else "x"
    span = width * 2 if hinge_axis == "y" else length * 2

    notches = None
    for sign in (-1.0, 1.0):
        pos = list(center)
        pos[2] += sign * (thickness / 2.0 + notch_radius - notch_depth)
        notch = cylinder(notch_radius, span, center=tuple(pos), axis=hinge_axis)
        notches = notch if notches is None else union(notches, notch)
    return subtract(body, notches)


def finger_actuator(
    length: float = 60.0,
    width: float = 20.0,
    height: float = 15.0,
    wall: float = 2.5,
    chamber_count: int = 5,
    chamber_gap: float = 2.0,
    strain_limiting_layer: float = 3.0,
) -> Field:
    """A PneuNet-style bending finger: a row of chambers over a thicker
    inextensible base.

    The asymmetry is the actuator. Pressurised chambers expand, the thick
    base resists stretching, and the mismatch converts extension into
    curl — so `strain_limiting_layer` is the parameter that decides whether
    the finger bends or merely inflates. The chambers are separated rather
    than one long void because the inter-chamber walls act as ribs, which is
    what keeps the finger bending in-plane instead of ballooning.

    **That mechanism is measured and real; the curl it produces is not
    resolvable.** Conforming mesh, Tier 2, 20 kPa, tip rotation from
    differential extension:

        strain_limiting_layer   2.5 (symmetric)   3.0 (default)   6.0
        bend                          0.230 deg       0.749 deg   1.745 deg

    Doubling the layer gives 2.3x the bend, monotone — the parameter does what
    the paragraph above says. But the default's 0.749 deg does not survive its
    checks, and three independent estimates of the artifact agree:

        symmetric control, cavity 10.0mm, sr56    0.230 deg   leak 30.7%
        symmetric control, cavity matched, sr64   0.227 deg   leak 30.4%
        symmetric control, cavity matched, sr40   0.144 deg   leak 19.2%
        flip-pair common mode                     0.304 deg

    The floor is itself mesh-dependent — 0.144 to 0.304 across those four, a
    2.1x range — so it is not a constant to subtract. What survives is the
    verdict: every estimate exceeds the 12.5% bar, so the rejection does not
    rest on any one of them.

    The control leaks **30%** of the signal against a 12.5% bar
    (`curvature.control_leak`), and the flip pair — the part against its
    `fields.reflect`, +0.749 against -0.141 — puts **68%** of the answer in
    common mode against a 12.5% bar (`curvature.MAX_COMMON_MODE`). Signs do
    oppose, so a bend exists; half the difference puts it near **0.445 deg**,
    or 0.0074 deg/mm, which is **28x** below the asymmetric bellows.

    The cause is visible in the geometry before any solve: the default leaves a
    2.98mm base against a 2.49mm top wall, an asymmetry of **0.49mm**, where
    the bellows runs 4.50 against 0.48. `gripper()` quotes the bellows
    (`BEST_MEASURED_CURVATURE`) rather than this actuator for that reason.
    """
    if wall * 2 >= height:
        raise ValueError("wall is too thick for the given height — no cavity would remain")

    body = box((length, width, height))

    usable = length - 2 * wall
    pitch = usable / chamber_count
    chamber_length = pitch - chamber_gap
    if chamber_length <= 0:
        raise ValueError("chamber_gap is too large for the chamber count and length")

    cavity_height = height - wall - strain_limiting_layer
    if cavity_height <= 0:
        raise ValueError("wall plus strain_limiting_layer exceeds the finger height")
    cavity_z = (strain_limiting_layer - wall) / 2.0

    chambers = None
    for i in range(chamber_count):
        x = -length / 2.0 + wall + pitch * (i + 0.5)
        chamber = pneumatic_cavity(
            chamber_length,
            width - 2 * wall,
            cavity_height,
            center=(x, 0.0, cavity_z),
            fillet=min(1.0, cavity_height / 3.0),
        )
        chambers = chamber if chambers is None else union(chambers, chamber)

    # A supply channel linking every chamber, so one inlet pressurises all.
    #
    # It must stop short of the end walls. Cut at the body's full `length`
    # it reaches both end faces exactly flush and the "cavity" becomes a
    # through-hole — a tube, not a chamber. The part still renders as a
    # PneuNet, meshes cleanly and solves without complaint; what it does is
    # make the pressure load unbalanced, because a sealed cavity's area
    # vectors cancel and an open one's do not.
    #
    # Measured before the fix: `AppliedPressure` reported the region
    # **9.8-13% unbalanced**, and the same finger solved to a peak
    # deflection of 3.96mm at resolution 32 and **29.89mm at resolution
    # 24** — the leftover net force, not a convergence trend. Every PneuNet
    # curl number this project recorded before this was measured on the
    # tube.
    channel = cylinder(
        max(wall / 2.0, 0.8), length - 2.0 * wall,
        center=(0.0, 0.0, cavity_z), axis="x",
    )
    voids = union(chambers, channel)
    return subtract(body, voids)


#: Best tip curvature this project has actually measured, deg/mm at 20 kPa.
#:
#: From the asymmetric bellows at its optimum — 6.124 deg over a 30mm tube,
#: converged, mirror-antisymmetric to 13.6%, and clearing its symmetric
#: control by 0.6%. It is deliberately the *best* number available and not the
#: one `finger_actuator` produces: that measured 0.0875 deg/mm and was itself
#: flagged unmeasurable at S/N 3.2. Using the strong number makes any shortfall
#: it implies a floor rather than an estimate.
#:
#: Curvature is sub-linear in pressure (`0.5326 * kPa ** 0.832` over a decade,
#: 5.4% residual), so raising the load buys less than proportionally: 40 kPa
#: gives 0.386 deg/mm, not 0.408.
BEST_MEASURED_CURVATURE = 0.204

#: Tip sweep a finger needs to close on an object, degrees.
#:
#: A finger curling from straight until its tip reaches the grasp axis turns
#: through roughly a quarter turn. Real PneuNet grippers are quoted at 90 deg
#: or more, which is where this figure comes from.
CLOSING_SWEEP = 90.0


def gripper(
    finger_count: int = 3,
    palm_radius: float = 25.0,
    palm_thickness: float = 8.0,
    finger_length: float = 60.0,
    finger_width: float = 18.0,
    finger_height: float = 14.0,
    blend: float = 3.0,
    **finger_kwargs,
) -> Field:
    """A radial gripper: `finger_count` actuators around a rigid palm.

    Fingers are attached with `smooth_union` rather than a plain union so the
    joint is a fillet, not a sharp step. That is not cosmetic — a sharp
    re-entrant corner between a rigid palm and a compliant finger is exactly
    where the part tears first, and it is also where a mold would trap.

    **It does not close, and that is measured rather than suspected.** At the
    best tip curvature this project has reached — `BEST_MEASURED_CURVATURE`,
    0.204 deg/mm, from the asymmetric bellows at its optimum and not from the
    `finger_actuator` these fingers are built from — the default 60mm finger
    sweeps about 12 deg against the ~90 needed. Warns with the shortfall.

    Both design axes behind that number are spent: spine arc has an interior
    optimum and groove depth is capped by the bore. Closing needs a longer
    finger, a different mechanism or a softer material, and 441mm of this one
    at 20 kPa. The geometry is still worth building — it molds and exports —
    but it is a shape, not a working gripper.
    """
    if finger_count < 1:
        raise ValueError("a gripper needs at least one finger")

    # Phase 1 of this project existed to answer whether these fingers close.
    # They do not, by an order of magnitude, and that belongs here rather than
    # in a roadmap — the geometry builds and meshes and exports perfectly well.
    optimistic = finger_length * BEST_MEASURED_CURVATURE
    if optimistic < CLOSING_SWEEP:
        warnings.warn(
            f"a {finger_length:.0f}mm finger sweeps about {optimistic:.1f} deg "
            f"at the best tip curvature measured in this project "
            f"({BEST_MEASURED_CURVATURE} deg/mm at 20 kPa), against the "
            f"~{CLOSING_SWEEP:.0f} deg needed to close on an object — "
            f"{CLOSING_SWEEP / optimistic:.1f}x short. That bound is generous: "
            "it comes from the asymmetric bellows at its measured optimum, not "
            "from `finger_actuator`, which measured 0.0875 deg/mm. Both design "
            "axes are at their limits (spine arc has an interior optimum, "
            "groove depth is capped by the bore), and curvature is sub-linear "
            f"in pressure, so {CLOSING_SWEEP / BEST_MEASURED_CURVATURE:.0f}mm "
            "of finger would be needed at 20 kPa. The geometry is still valid "
            "to build, mold and export; it will not grip.",
            RuntimeWarning,
            stacklevel=2,
        )

    palm = cylinder(palm_radius, palm_thickness, center=(0.0, 0.0, 0.0), axis="z")

    result = palm
    for i in range(finger_count):
        angle = 360.0 * i / finger_count
        finger = finger_actuator(
            length=finger_length, width=finger_width, height=finger_height, **finger_kwargs
        )
        # stand the finger up along +z, then push it out to the palm rim
        finger = rotate(finger, "y", -90.0)
        finger = translate(finger, (palm_radius * 0.72, 0.0, finger_length / 2.0))
        finger = rotate(finger, "z", angle)
        result = smooth_union(result, finger, blend) if blend > 0 else union(result, finger)
    return result
