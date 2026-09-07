"""Lift 2D sketch profiles into 3D fields: extrude, revolve, loft,
sweep_along_path. Each takes a `Sketch`-like object exposing `.sdf(uv)`
(negative inside), so nothing here imports `softcad.sketch` — duck typing
avoids a circular import between the two subpackages.
"""

from __future__ import annotations

import math
import warnings

import jax.numpy as jnp
import numpy as np

from .core import Field
from .ops import smooth_union, union

_AXES = {"x": 0, "y": 1, "z": 2}


def plane_frame(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), reference=None):
    """An orthonormal sketch frame: `(origin, u_hat, v_hat, n_hat)`.

    A sketch plane is an origin, a normal, and an in-plane reference
    direction. The reference is what fixes *rotation within* the plane —
    without it a plane is only defined up to a spin, and a profile drawn on
    it would land at an arbitrary angle that changes whenever the normal is
    nudged.

    `reference` is projected onto the plane and normalised, so a caller may
    pass any direction not parallel to the normal and get the nearest
    in-plane one. Parallel is refused: the projection is the zero vector, and
    normalising it yields NaN, which propagates into the field and produces
    geometry that is simply absent rather than obviously wrong.
    """
    n = jnp.asarray(normal, dtype=jnp.float32)
    n_len = jnp.linalg.norm(n)
    if float(n_len) < 1e-9:
        raise ValueError("sketch plane normal is the zero vector")
    n = n / n_len

    if reference is None:
        # Pick any axis not nearly parallel to the normal. Deterministic, so
        # a plane with no stated reference still round-trips identically.
        trial = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
        if abs(float(jnp.dot(trial, n))) > 0.9:
            trial = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32)
        reference = trial

    r = jnp.asarray(reference, dtype=jnp.float32)
    u = r - jnp.dot(r, n) * n
    u_len = jnp.linalg.norm(u)
    if float(u_len) < 1e-6:
        raise ValueError(
            "sketch plane reference direction is parallel to its normal, so "
            "it fixes no rotation within the plane. The projection is the "
            "zero vector and normalising it gives NaN, which propagates into "
            "the field as absent geometry rather than as an error."
        )
    u = u / u_len
    v = jnp.cross(n, u)
    return jnp.asarray(origin, dtype=jnp.float32), u, v, n


#: `(normal, reference)` reproducing a legacy `axis=` extrusion exactly.
#:
#: **`"y"` is absent, and that is a finding rather than an omission.** The old
#: code takes the two remaining indices *in ascending order* as (u, v):
#:
#:      axis="x" -> (u, v) = (y, z),  u x v = +x   right-handed
#:      axis="z" -> (u, v) = (x, y),  u x v = +z   right-handed
#:      axis="y" -> (u, v) = (x, z),  u x v = -y   LEFT-handed
#:
#: So a profile extruded along y is a **mirror image** of the same profile
#: extruded along x or z. Measured on an asymmetric profile, with the
#: extrusion centred so the axial direction cancels and only the in-plane
#: handedness shows: `axis="y"` agrees exactly with normal `-y` (max |diff|
#: 0.000) and differs by 6.000 from `+y`. Uncentred, `-y` then extrudes the
#: wrong way and differs by 28.5.
#:
#: No right-handed plane reproduces it: the in-plane frame requires `-y` and
#: the extrusion direction requires `+y`. The legacy behaviour is left
#: untouched, because changing it would silently mirror every stored document
#: that uses `axis="y"` — a geometry change with no visible cause. Documents
#: without a `plane` key take the old path unchanged.
WORLD_PLANES = {
    "x": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "z": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
}


def plane_for_axis(axis: str) -> dict:
    """The sketch plane exactly equivalent to a legacy `axis=` extrusion.

    Refuses `"y"` rather than returning the nearest plane, because the
    nearest plane mirrors the profile and a mirrored part is a wrong answer
    that meshes, exports and solves perfectly well. See `WORLD_PLANES`.
    """
    if axis not in WORLD_PLANES:
        raise ValueError(
            f"axis {axis!r} has no exact sketch-plane equivalent. The legacy "
            "y-extrusion uses a left-handed (u, v) = (x, z) frame, so any "
            "right-handed plane mirrors the profile — measured as a 6.000 "
            "SDF difference on an asymmetric profile. Keep `axis=\"y\"`, or "
            "state the plane you actually want and accept that it is not the "
            "same geometry."
        )
    normal, reference = WORLD_PLANES[axis]
    return {"origin": (0.0, 0.0, 0.0), "normal": normal, "reference": reference}


#: `normal` reproducing a legacy `axis=` **revolve** exactly.
#:
#: **All three axes are here, including `"y"`, and that is not an
#: inconsistency with `WORLD_PLANES`.** Extrude carries the profile's (u, v)
#: into the world, so the frame's handedness is visible in the result and
#: `axis="y"` has no right-handed equivalent. A revolve takes the *radius* —
#: `norm(perpendicular component)` — which is a norm and therefore blind to
#: which way the in-plane frame turns. The mirror that ruins an extrusion
#: cannot be expressed in a solid of revolution.
#:
#: Measured on an asymmetric five-point profile over a 17^3 grid: exact
#: agreement (max |diff| **0.000**) for x, y and z, and independent of the
#: in-plane reference direction across five choices (spread **0.000**). The
#: same probe separates a wrong axis by 6.325 and a shifted origin by 2.000,
#: so the zero is agreement rather than a comparison that cannot fail.
#:
#: The **sign** of the normal still matters, because it sets which way the
#: profile's v runs: flipping z to -z on that profile differs by 7.000. A
#: revolve is indifferent to the frame's rotation, not to its direction.
REVOLVE_AXES = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
}


def revolve_axis_plane(axis: str) -> dict:
    """The sketch plane exactly equivalent to a legacy `axis=` revolve.

    Unlike `plane_for_axis`, this accepts `"y"`. See `REVOLVE_AXES` for the
    measurement behind that difference — it is a property of revolution, not
    a relaxation of the extrude guard.
    """
    if axis not in REVOLVE_AXES:
        raise ValueError(
            f"axis {axis!r} is not one of {sorted(REVOLVE_AXES)}. A revolve "
            "axis is a direction in space; to revolve about anything else, "
            "pass `plane={'origin': ..., 'normal': ...}` directly."
        )
    return {"origin": (0.0, 0.0, 0.0), "normal": REVOLVE_AXES[axis]}


def _to_local(p, origin, u, v, n):
    """World points -> the plane's own (u, v, w) coordinates."""
    d = p - origin
    return jnp.stack([jnp.dot(d, u), jnp.dot(d, v), jnp.dot(d, n)], axis=-1)


def extrude(sketch, distance: float, taper_angle: float = 0.0, axis: str = "z",
            center: bool = False, plane=None) -> Field:
    """Extrude, optionally scaling the profile down toward the extrusion
    axis as height increases (a coordinate-space taper, not a per-wall
    draft offset) — both cross-section dimensions shrink together and
    reach zero at the same height, so the tip closes to a clean point
    rather than a degenerate zero-width line for non-square profiles.
    `taper_angle` maps to the fraction of size lost by the far end via
    `sin(angle)`, bounded in [0, 1] for any angle in [0, 90] so it can
    never invert through the pinch point."""
    profile2d = sketch.sdf
    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]
    z0 = -distance / 2.0 if center else 0.0
    z1 = z0 + distance
    shrink = jnp.sin(jnp.deg2rad(taper_angle))

    # `plane` supersedes `axis`. Keeping both is what lets existing documents
    # load unchanged: every stored `axis` value has an exact plane equivalent
    # in `WORLD_PLANES`, verified by SDF agreement rather than by assumption.
    frame = None
    if plane is not None:
        frame = plane_frame(
            plane.get("origin", (0.0, 0.0, 0.0)),
            plane.get("normal", (0.0, 0.0, 1.0)),
            plane.get("reference"),
        )

    def fn(p):
        if frame is not None:
            local = _to_local(p, *frame)
            t = local[..., 2]
            in_plane = local[..., :2]
        else:
            t = p[..., axis_idx]
            in_plane = p[..., [i0, i1]]
        u = jnp.clip((t - z0) / (z1 - z0), 0.0, 1.0)
        s = jnp.maximum(1.0 - shrink * u, 1e-4)
        uv = in_plane / s[..., None]
        d2 = profile2d(uv) * s
        d_axial = jnp.maximum(z0 - t, t - z1)
        return jnp.maximum(d2, d_axial)

    return Field(fn)


def _check_profile_side(sketch) -> None:
    """Refuse a profile that revolves to nothing; warn if half of it is lost.

    Checked on the loop points rather than by sampling the SDF: the points
    are what the user drew, and a sampled test would need bounds it does not
    have. Loop-less sketches (nothing else produces one today) are left alone
    rather than guessed at.
    """
    loops = getattr(sketch, "loops", None)
    if not loops:
        return
    us = np.concatenate([np.asarray(loop, dtype=float)[:, 0] for loop in loops])
    if us.size == 0:
        return
    if float(us.max()) <= 0.0:
        raise ValueError(
            f"this profile lies entirely at u <= 0 (max u = {float(us.max()):.4g}), "
            "so revolving it produces an empty field. u is a radius and is "
            "never negative, so the profile is never evaluated — it is "
            "clipped, not mirrored. Move the profile to u >= 0. Without this "
            "the first symptom is marching_cubes reporting 'field does not "
            "cross zero within bounds', which does not mention the axis."
        )
    if float(us.min()) < 0.0:
        warnings.warn(
            f"this profile crosses the revolve axis (min u = {float(us.min()):.4g}); "
            "everything at u < 0 is discarded, not folded. The result is the "
            "same solid the profile clipped to u >= 0 would give — measured, a "
            "rectangle over u in [-2, 6] meshes to 338.878 mm^3, identical to "
            "the same rectangle over [0, 6] and to a disc of radius 6, where "
            "the annulus someone drawing -2..6 may have meant is 301.593. It "
            "meshes and solves either way.",
            RuntimeWarning,
            stacklevel=2,
        )


def revolve(sketch, axis: str = "z", plane=None) -> Field:
    """Revolve a 2D profile (u = radius, v = height along the axis) into a
    solid of revolution.

    **`u < 0` is clipped, not folded**, and the docstring said "fold" until it
    was measured. Folding would map `u = -2` onto `r = 2` and contribute
    geometry; it does not. The radius is `>= 0`, so the profile is simply
    never evaluated at negative `u`, and two things follow that a caller
    cannot see:

    * A profile drawn **entirely** at `u < 0` revolves to **nothing**. A
      3x3 rectangle at `u in [-7, -4]` produces a field that never crosses
      zero, and the first sign of it is `marching_cubes` raising "field does
      not cross zero within bounds" much later, with no mention of the axis.
      That is refused here instead.
    * A profile **straddling** the axis loses its negative half silently. A
      rectangle at `u in [-2, 6]` meshes to 338.878 mm^3 — identical to the
      same rectangle at `u in [0, 6]`, and to a solid disc of radius 6
      (339.292 closed form). Someone drawing an annulus from -2 to 6 and
      expecting the 2..6 tube (301.593) gets a full disc that meshes, solves
      and exports perfectly. That warns.

    `plane` supersedes `axis`, and takes `origin` and `normal`; the normal is
    the axis of revolution. **`reference` is accepted and ignored**, on
    purpose rather than by oversight: the radius is a norm, so no rotation of
    the in-plane frame can change the result. Measured across five reference
    directions on an asymmetric profile, the spread is 0.000. Silently
    ignoring it would be worse than refusing it — someone would set it,
    observe no change, and conclude the plane was not applied at all — so it
    is documented here and pinned by a test.

    Every legacy `axis` value has an exact plane equivalent, including `"y"`
    (see `REVOLVE_AXES`), which is the one place a revolve is *less*
    constrained than an extrude.
    """
    _check_profile_side(sketch)
    profile2d = sketch.sdf

    if plane is not None:
        origin, _u, _v, n = plane_frame(
            plane.get("origin", (0.0, 0.0, 0.0)),
            plane.get("normal", (0.0, 0.0, 1.0)),
            plane.get("reference"),
        )

        def fn(p):
            d = p - origin
            # Height along the axis, then the perpendicular remainder. Taking
            # the radius as a norm of that remainder is what makes this
            # handedness-blind, and it is also why an off-axis `origin` moves
            # the solid: the axis is a *line*, not just a direction.
            w = jnp.dot(d, n)
            r = jnp.linalg.norm(d - w[..., None] * n, axis=-1)
            return profile2d(jnp.stack([r, w], axis=-1))

        return Field(fn)

    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]

    def fn(p):
        r = jnp.linalg.norm(p[..., [i0, i1]], axis=-1)
        v = p[..., axis_idx]
        uv = jnp.stack([r, v], axis=-1)
        return profile2d(uv)

    return Field(fn)


#: How different two profiles may be before `loft` warns.
#:
#: Measured as the **area of symmetric difference between the two profiles,
#: each centred on its centroid and scaled to unit area** — so it is blind to
#: the size change a loft exists to make, and sensitive to everything else.
#:
#: The obvious cheaper metric, the gap in isoperimetric ratio `4 pi A / P^2`,
#: was tried first and rejected on measurement. It scores a square lofted to
#: the *same square turned 45 degrees* at **0.000** — while that case has the
#: largest error in the whole calibration, -19.6%. A screen that is blind to
#: rotational mismatch is blind to the worst case.
LOFT_SIMILARITY_FLOOR = 0.10

#: `(case, normalised symmetric difference, area error at mid-height)`.
#:
#: Error is against the **Minkowski combination** of the two profiles, which
#: is what a real lofting kernel builds, and areas were obtained by polar
#: integration of the blended field — bisection along 2880 rays, no grid and
#: no meshing, so these are the method's error and not a sampling artefact.
#:
#: Read two things off it. Errors stay within ~2.4% up to a gap of 0.074 and
#: reach 7.5% by 0.184, which is where the floor above comes from. And the
#: relationship is monotone but not a predictor — 0.365 scores -10.2% where
#: 0.342 scores -19.6% — so this warns, it does not correct.
LOFT_SIMILARITY_CALIBRATION = (
    ("circle -> circle", 0.000, -0.0000),
    ("square -> square", 0.000, -0.0138),
    ("hexagon -> hexagon", 0.000, -0.0055),
    ("circle -> hexagon", 0.074, -0.0237),
    ("circle -> square", 0.184, -0.0747),
    ("hexagon -> square", 0.202, -0.0886),
    ("square -> square rotated 45", 0.342, -0.1960),
    ("circle -> triangle", 0.365, -0.1016),
)

#: The error a linear SDF blend carries **between identical shapes**, which no
#: profile comparison can screen for.
#:
#: Blending distance fields is exact along edges and **cuts corners**. Verified
#: by bisection along rays on a square lofted to a smaller square: the boundary
#: sits exactly on the interpolated square at 15, 30, 60 and 75 degrees
#: (difference 0.00000) and at 4.000 instead of 4.2426 along the 45-degree
#: diagonal — the corner is chamfered by 0.243. Interior distance is measured
#: to the nearest *edge* while exterior distance near a corner is measured to
#: the *point*, and those two do not interpolate to the same shape.
#:
#: Costs 1.38% of area at mid-height for a square and 0.55% for a hexagon,
#: zero at either end where nothing is blended, and **zero for circles** — the
#: -0.018% measured there is exactly the 192-gon's own approximation of a
#: circle. More corners, less error; a smooth profile has none.
LOFT_CORNER_CHAMFER = 0.0138


def _normalised_loop(loops):
    """A sketch's first loop, centred on its centroid and scaled to unit area.

    Removes exactly the two things a loft is allowed to change — position and
    size — so what remains is shape.
    """
    pts = np.asarray(loops[0], dtype=float)
    if len(pts) < 3:
        return None
    x, y = pts[:, 0], pts[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = 0.5 * cross.sum()
    if abs(area) < 1e-12:
        return None
    cx = ((x + np.roll(x, -1)) * cross).sum() / (6.0 * area)
    cy = ((y + np.roll(y, -1)) * cross).sum() / (6.0 * area)
    return (pts - np.array([cx, cy])) / math.sqrt(abs(area))


def profile_shape_gap(sketch_a, sketch_b, samples: int = 192) -> float:
    """Normalised symmetric-difference area between two profiles.

    0.0 for the same shape at any size or position; grows with genuine shape
    difference, including a pure rotation.
    """
    la = getattr(sketch_a, "loops", None)
    lb = getattr(sketch_b, "loops", None)
    if not la or not lb:
        return 0.0
    pa, pb = _normalised_loop(la), _normalised_loop(lb)
    if pa is None or pb is None:
        return 0.0

    # Imported here rather than at module scope: `fields` deliberately does
    # not import `sketch` (see this module's header), and the duck-typed
    # sketches passed in are the only handle on the profile geometry.
    build = type(sketch_a)
    half = 2.0
    axis = np.linspace(-half, half, samples, dtype=np.float32)
    grid = jnp.asarray(np.stack(np.meshgrid(axis, axis, indexing="ij"),
                                axis=-1).reshape(-1, 2))
    inside_a = np.asarray(build([pa]).sdf(grid)) < 0
    inside_b = np.asarray(build([pb]).sdf(grid)) < 0
    cell = (2.0 * half / (samples - 1)) ** 2
    return float((inside_a ^ inside_b).sum() * cell)


def _warn_if_dissimilar(sketch_a, sketch_b) -> None:
    """Warn when the two profiles are too different for a linear SDF blend.

    `loft` interpolates *distance fields*, not boundaries. The docstring has
    said "will misbehave on dissimilar ones" since M0 with nothing measuring
    it and nothing enforcing it; `LOFT_SIMILARITY_CALIBRATION` is the
    measurement and this is the enforcement.

    It cannot catch `LOFT_CORNER_CHAMFER`, which is present between *identical*
    profiles and so has a shape gap of exactly zero. That limit is documented
    rather than screened, because there is nothing about the pair of profiles
    to screen on.
    """
    gap = profile_shape_gap(sketch_a, sketch_b)
    if gap > LOFT_SIMILARITY_FLOOR:
        warnings.warn(
            f"these profiles differ in shape by {gap:.3f} (normalised "
            f"symmetric difference), above the {LOFT_SIMILARITY_FLOOR} floor. "
            "`loft` blends distance fields rather than boundaries, so the "
            "result is not the solid a lofting kernel would build. Measured "
            "against the true (Minkowski) loft at mid-height, a gap of 0.184 "
            "costs 7.5% of area and 0.342 costs 19.6%. It meshes, solves and "
            "exports regardless. Note the error is not a function of the gap "
            "alone, so this is a warning and not a correction.",
            RuntimeWarning,
            stacklevel=3,
        )


def loft(sketch_a, sketch_b, distance: float, axis: str = "z", plane=None) -> Field:
    """Blend linearly between two end profiles over `distance`.

    This is a linear SDF interpolation, not a true geometric loft. For
    *similar* profiles that distinction does not exist — blending two squares
    or two circles gives exactly the frustum, verified against its closed
    form. For dissimilar ones it is a real approximation; see
    `LOFT_SIMILARITY_FLOOR` for the measured size of it and the warning that
    now carries it.

    `plane` supersedes `axis` and takes `origin`, `normal` and `reference`.
    **`sketch_b` sits on the parallel plane `distance` along the normal** — it
    does not get a plane of its own. That is the only reading under which
    `distance` still means anything, and a two-plane loft where the profiles
    can be skewed relative to each other is a different feature rather than a
    generalisation of this one.

    `axis="y"` has **no plane equivalent that keeps `sketch_a` first**, exactly
    as for `extrude`, and `plane_for_axis` refuses it for that reason. Measured
    on an asymmetric pair: x and z agree at 0.000, and every same-order plane
    choice for y differs by at least 2.000. There *is* an exact match — normal
    `-y` with `sketch_a` and `sketch_b` exchanged, 0.000 — but that is a
    different call, not a plane the caller can be handed.
    """
    profile_a, profile_b = sketch_a.sdf, sketch_b.sdf
    _warn_if_dissimilar(sketch_a, sketch_b)

    if plane is not None:
        origin, u_dir, v_dir, n = plane_frame(
            plane.get("origin", (0.0, 0.0, 0.0)),
            plane.get("normal", (0.0, 0.0, 1.0)),
            plane.get("reference"),
        )

        def fn(p):
            d = p - origin
            t = jnp.dot(d, n)
            uv = jnp.stack([jnp.dot(d, u_dir), jnp.dot(d, v_dir)], axis=-1)
            s = jnp.clip(t / distance, 0.0, 1.0)
            d2 = (1.0 - s) * profile_a(uv) + s * profile_b(uv)
            return jnp.maximum(d2, jnp.maximum(-t, t - distance))

        return Field(fn)

    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]

    def fn(p):
        t = p[..., axis_idx]
        u = jnp.clip(t / distance, 0.0, 1.0)
        uv = p[..., [i0, i1]]
        d2 = (1.0 - u) * profile_a(uv) + u * profile_b(uv)
        d_axial = jnp.maximum(-t, t - distance)
        return jnp.maximum(d2, d_axial)

    return Field(fn)


#: Below this, `cross(a, b)` is too short to define a rotation axis. The old
#: code fell back to a fixed 180-degree turn at this threshold, which is where
#: the pole flip described in `sweep_along_path` came from.
_POLE_TOLERANCE = 1e-8


def _skew(v):
    return jnp.array([[0.0, -v[2], v[1]],
                      [v[2], 0.0, -v[0]],
                      [-v[1], v[0], 0.0]])


def _minimal_rotation(a, b):
    """The smallest rotation taking unit vector `a` to unit vector `b`.

    Used to carry one segment's profile frame onto the next, which is what
    makes the frame a property of the *path* rather than of each direction
    considered on its own.
    """
    axis = jnp.cross(a, b)
    sin_t = float(jnp.linalg.norm(axis))
    cos_t = float(jnp.dot(a, b))
    if sin_t < _POLE_TOLERANCE:
        if cos_t > 0.0:
            return jnp.eye(3)                     # same direction, no turn
        # A hairpin: the path doubles back on itself exactly. Every rotation
        # by pi about an axis perpendicular to `a` is equally correct, so this
        # picks one deterministically rather than pretending there is a right
        # answer to be had.
        helper = (jnp.array([1.0, 0.0, 0.0]) if abs(float(a[0])) < 0.9
                  else jnp.array([0.0, 1.0, 0.0]))
        axis = jnp.cross(a, helper)
        K = _skew(axis / jnp.linalg.norm(axis))
        return jnp.eye(3) + 2.0 * (K @ K)         # Rodrigues at theta = pi
    K = _skew(axis / sin_t)
    return jnp.eye(3) + sin_t * K + (1.0 - cos_t) * (K @ K)


def _initial_frame(direction, up):
    """The first segment's rotation.

    With no `up` this is the same minimal-rotation-from-`+z` the function used
    throughout, so a path whose first segment is not near vertical produces
    exactly the geometry it always did. With an `up`, the profile's local `+x`
    is placed along `up` projected perpendicular to the path.
    """
    if up is None:
        return _rotation_aligning_z_to(direction)
    u = jnp.asarray(up, dtype=jnp.float32)
    u = u - jnp.dot(u, direction) * direction
    norm = float(jnp.linalg.norm(u))
    if norm < 1e-6:
        raise ValueError(
            "`up` is parallel to the first path segment, so it fixes no "
            "rotation about it. The projection is the zero vector and "
            "normalising it gives NaN, which propagates into the field as "
            "absent geometry rather than as an error."
        )
    u = u / norm
    return jnp.stack([u, jnp.cross(direction, u), direction], axis=-1)


#: Turn angle, in degrees, above which `sweep_along_path` warns about the
#: notch at a bend.
#:
#: 45 degrees rather than 0, though the defect exists at *every* bend: at 15
#: degrees it costs 0.7% of the swept volume, which is smaller than the
#: marching-cubes error on the same part, and a warning that fires on every
#: non-straight path is a warning nobody reads.
BEND_WARN_DEGREES = 45.0

#: `(turn degrees, channel length lost at the corner, in profile radii)`.
#:
#: **The union of two prisms leaves the outside of a bend empty.** On the
#: plane bisecting the corner, `P . (d_in + d_out) = 0` forces
#: `t_out = -t_in`, so *both* prisms fall on the same half-plane — the inner
#: side — and the outer half lies in neither. The section there is
#: `A / (2 cos(phi/2))`, exactly **half** what a mitered joint carries.
#: Measured against that closed form at 15, 30, 45, 60, 90 and 120 degrees,
#: the agreement is 0.994 to 0.997.
#:
#: Quoted as *lost length in radii* rather than as a percentage of the part,
#: because the notch is local to the corner: a percentage depends on how much
#: straight run happens to be either side of it and says more about the test
#: part than about the bend. The same defect on a radius-3 channel with 20mm
#: either side reads 3.5% at 90 degrees, and would read half that with twice
#: the run.
#:
#: **Verified scale-invariant**, which is what makes this form legitimate:
#: measured at radius 2, 3 and 5 the ratios agree to three decimals, so the
#: notch is genuinely a fixed multiple of the profile size.
BEND_LOSS_IN_RADII = (
    (30.0, 0.152),
    (60.0, 0.283),
    (90.0, 0.465),
    (120.0, 0.772),
)

#: What `k` (the smooth-union blend) does to the notch, at a 90-degree bend on
#: a radius-3 channel, as `(k / radius, lost length in mm)`.
#:
#: It is a real mitigation and it **overshoots**: the loss falls through zero
#: somewhere between `k/R = 0.67` and `k/R = 1.33`, past which the blend adds
#: more material at the corner than a mitered joint would have. So `k` trades
#: a notch for a bulge rather than fixing the joint, and there is no single
#: value that is simply correct.
BEND_BLEND_RESPONSE = (
    (0.00, 1.394),
    (0.33, 1.233),
    (0.67, 0.724),
    (1.33, -1.735),
)


#: `k / R` at or above which the blend **overfills** a corner, where `R` is
#: the profile's area-equivalent radius `sqrt(A/pi)`.
#:
#: `k` fills the notch and then keeps going. At `k/R = 1` the corner already
#: carries more material than a mitered joint would at 45 and 90 degrees, so
#: the blend has stopped repairing the joint and started bulging it.
BLEND_OVERFILL_RATIO = 1.0

#: `(k/R, lost length in radii at 45, 90 and 120 degrees)`. Negative is
#: overfill. **Verified scale-invariant**: at `k/R` of 0.5 and 1.0 the figures
#: agree to three decimals across profile radii 2, 3 and 5, which is what
#: makes `k/R` the right variable to state a limit in rather than `k`.
#:
#: The zero crossing moves with the turn — about 0.65 R at 45 degrees, 0.95 R
#: at 90 and 1.05 R at 120 — so there is no single correct blend, and this is
#: a warning rather than a clamp.
BLEND_RESPONSE = (
    (0.00, 0.226, 0.481, 0.786),
    (0.25, 0.194, 0.450, 0.748),
    (0.50, 0.095, 0.358, 0.623),
    (0.75, -0.076, 0.194, 0.392),
    (1.00, -0.327, -0.057, 0.050),
    (1.25, -0.662, -0.417, -0.395),
)


def profile_radius(sketch) -> float:
    """The profile's area-equivalent radius, `sqrt(A/pi)`.

    Area rather than bounding box: the blend response scales with how much
    material the profile has at the corner, and a thin tall rectangle and a
    square of the same diagonal behave nothing alike. Returns 0.0 when there
    is nothing to measure, which disables the ratio guard rather than
    inventing a scale for it.
    """
    loops = getattr(sketch, "loops", None)
    if not loops:
        return 0.0
    area = 0.0
    for loop in loops:
        pts = np.asarray(loop, dtype=float)
        if len(pts) < 3:
            continue
        x, y = pts[:, 0], pts[:, 1]
        area += 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area <= 0.0:
        return 0.0
    return math.sqrt(area / math.pi)


def _warn_on_overfilled_blend(sketch, k: float, directions) -> None:
    """Warn when `k` is large enough to bulge the corner instead of filling it.

    Only when the path actually bends: on a straight path `k` has no joint to
    act on and no amount of it is wrong.
    """
    if k <= 0.0 or len(directions) < 2:
        return
    if all(float(jnp.dot(a, b)) > 0.999999
           for a, b in zip(directions[:-1], directions[1:])):
        return
    radius = profile_radius(sketch)
    if radius <= 0.0:
        return
    ratio = k / radius
    if ratio < BLEND_OVERFILL_RATIO:
        return
    warnings.warn(
        f"the corner blend is {ratio:.2f} times the profile's "
        f"area-equivalent radius ({radius:.3g}), at or above the "
        f"{BLEND_OVERFILL_RATIO} where it overfills. `k` fills the notch at a "
        "bend and then keeps going: measured, a 45-degree corner already "
        "carries 0.327 radii of *excess* channel length at k/R = 1, and a "
        "90-degree one 0.057. The joint is no longer under-filled, it is "
        "bulged, and the part is larger there than the path describes. The "
        "crossing moves with the turn angle (about 0.65 R at 45 degrees, "
        "0.95 R at 90), so there is no single correct value.",
        RuntimeWarning,
        stacklevel=3,
    )


def _warn_on_sharp_bends(directions) -> None:
    """Warn about the sharpest corner in a path.

    One warning naming the worst bend, not one per corner: a path with six
    corners would otherwise produce six near-identical messages and the node
    note would become a wall.
    """
    if len(directions) < 2:
        return
    worst = 0.0
    for previous, current in zip(directions[:-1], directions[1:]):
        cos_t = float(jnp.clip(jnp.dot(previous, current), -1.0, 1.0))
        worst = max(worst, math.degrees(math.acos(cos_t)))
    if worst <= BEND_WARN_DEGREES:
        return
    warnings.warn(
        f"the sharpest bend in this path turns {worst:.1f} degrees, and a "
        "swept path is a union of straight prisms, so the outside of every "
        "corner is left empty rather than mitered. On the bisecting plane "
        "both prisms fall on the inner half, giving a section of "
        "A/(2 cos(phi/2)) — half what a mitered joint carries. Measured, and "
        "scale-invariant to three decimals: a 90-degree corner loses 0.465 "
        "profile radii of channel length, a 120-degree one 0.772. Pass "
        "`k > 0` to blend the joint — it fills the notch and overshoots past "
        "roughly k = 1 radius — or subdivide the corner into smaller turns.",
        RuntimeWarning,
        stacklevel=3,
    )


def sweep_along_path(sketch, path_points, k: float = 0.0, up=None) -> Field:
    """Sweep a profile along a polyline path by unioning (or smooth-unioning,
    with `k > 0`) per-segment straight extrusions. Simple and robust; not a
    continuous-Frenet-frame sweep, so it is not exact at sharp path bends.

    **The profile frame is carried along the path rather than recomputed per
    segment**, and that is a fix rather than a refinement. Each direction used
    to take the minimal rotation from `+z`, which is discontinuous at `-z`:
    approaching straight-down from different sides gives different rolls, and
    no choice at the pole is the limit of all of them. Measured on an
    asymmetric L-profile, a path tilted **1e-6** off vertical produced a solid
    **4.000** away in signed distance from the exactly-vertical one — and the
    gap did not shrink with the tilt, holding at 4.000 down to 1e-7 before
    snapping to 0 at 1e-8. A downward channel was silently rolled 180 degrees
    relative to any neighbouring non-vertical one. It meshed and exported
    perfectly, and a rotationally symmetric profile hides it completely.

    Segments after the first are carried by the smallest rotation from the
    previous direction, so adjacent segments of one path cannot twist relative
    to each other wherever the path points.

    **The outside of every corner is left empty**, because the result is a
    union of straight prisms rather than a mitered joint — see
    `BEND_LOSS_IN_RADII`. `k > 0` blends the joint and fills the notch, and
    at about one profile radius it overfills it (`BLEND_RESPONSE`).

    `up` fixes the roll of the **first** segment, projected perpendicular to
    it. It is the only remaining choice, and it has to be a choice: no rule
    assigns a frame continuously to every direction in space. With `up` unset
    the first segment keeps the historical convention, and this warns when
    that convention is the ill-conditioned one.
    """
    pts = [jnp.asarray(p, dtype=jnp.float32) for p in path_points]
    if len(pts) < 2:
        raise ValueError("a swept path needs at least two points")

    directions, lengths = [], []
    for start, end in zip(pts[:-1], pts[1:]):
        seg_vec = end - start
        length = float(jnp.linalg.norm(seg_vec))
        if length < 1e-9:
            raise ValueError(
                "two consecutive path points coincide, so that segment has no "
                "direction. Remove the duplicate rather than letting it "
                "contribute a zero-length prism with an undefined frame."
            )
        directions.append(seg_vec / length)
        lengths.append(length)

    _warn_on_sharp_bends(directions)
    _warn_on_overfilled_blend(sketch, k, directions)

    if up is None:
        tilt = float(jnp.linalg.norm(jnp.cross(
            jnp.array([0.0, 0.0, 1.0]), directions[0])))
        if tilt < 1e-3:
            warnings.warn(
                "the first path segment is within 0.06 degrees of the world z "
                "axis, where the default profile roll is an arbitrary "
                "convention rather than a limit — no rule assigns a frame "
                "continuously to every direction in space. The sweep is well "
                "defined and its roll about the path is not. Pass `up=` to "
                "fix it. A rotationally symmetric profile is unaffected.",
                RuntimeWarning,
                stacklevel=2,
            )

    rotation = _initial_frame(directions[0], up)
    result = None
    for i, (start, direction, length) in enumerate(zip(pts[:-1], directions, lengths)):
        if i > 0:
            rotation = _minimal_rotation(directions[i - 1], direction) @ rotation
        seg_field = _place_with_frame(_extrude_prism(sketch, length), rotation, start)
        result = seg_field if result is None else (
            smooth_union(result, seg_field, k) if k > 0 else union(result, seg_field)
        )
    return result


def _place_with_frame(field: Field, rotation, translation) -> Field:
    """Place a z-aligned prism using an explicit rotation.

    Separate from `_align_and_place`, which derives the rotation from the
    direction alone — precisely what a swept path no longer does.
    """
    translation = jnp.asarray(translation, dtype=jnp.float32)
    r_t = rotation.T

    def fn(p):
        return field((p - translation) @ r_t.T)

    return Field(fn)


def _extrude_prism(sketch, length: float) -> Field:
    profile2d = sketch.sdf

    def fn(p):
        t = p[..., 2]
        uv = p[..., :2]
        d2 = profile2d(uv)
        d_axial = jnp.maximum(-t, t - length)
        return jnp.maximum(d2, d_axial)

    return Field(fn)


def _rotation_aligning_z_to(direction: jnp.ndarray) -> jnp.ndarray:
    z = jnp.array([0.0, 0.0, 1.0])
    axis = jnp.cross(z, direction)
    sin_t = jnp.linalg.norm(axis)
    cos_t = jnp.dot(z, direction)
    if float(sin_t) < 1e-8:
        return jnp.eye(3) if float(cos_t) > 0 else jnp.diag(jnp.array([1.0, -1.0, -1.0]))
    kv = axis / sin_t
    K = jnp.array([
        [0.0, -kv[2], kv[1]],
        [kv[2], 0.0, -kv[0]],
        [-kv[1], kv[0], 0.0],
    ])
    return jnp.eye(3) + sin_t * K + (1.0 - cos_t) * (K @ K)


def _align_and_place(field: Field, direction, translation) -> Field:
    direction = jnp.asarray(direction, dtype=jnp.float32)
    direction = direction / jnp.linalg.norm(direction)
    translation = jnp.asarray(translation, dtype=jnp.float32)
    r_t = _rotation_aligning_z_to(direction).T

    def fn(p):
        local = (p - translation) @ r_t.T
        return field(local)

    return Field(fn)
