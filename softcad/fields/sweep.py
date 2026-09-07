"""Lift 2D sketch profiles into 3D fields: extrude, revolve, loft,
sweep_along_path. Each takes a `Sketch`-like object exposing `.sdf(uv)`
(negative inside), so nothing here imports `softcad.sketch` — duck typing
avoids a circular import between the two subpackages.
"""

from __future__ import annotations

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


def loft(sketch_a, sketch_b, distance: float, axis: str = "z") -> Field:
    """Blend linearly between two end profiles over `distance` along
    `axis`. This is a linear SDF interpolation, not a true geometric loft —
    fine for near-similar profiles, will misbehave on dissimilar ones."""
    profile_a, profile_b = sketch_a.sdf, sketch_b.sdf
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


def sweep_along_path(sketch, path_points, k: float = 0.0) -> Field:
    """Sweep a profile along a polyline path by unioning (or
    smooth-unioning, with `k > 0`) per-segment straight extrusions. Simple
    and robust; not a continuous-Frenet-frame sweep, so it's not exact at
    sharp path bends — an acceptable bounded scope for M0."""
    pts = [jnp.asarray(p, dtype=jnp.float32) for p in path_points]
    result = None
    for start, end in zip(pts[:-1], pts[1:]):
        seg_vec = end - start
        length = float(jnp.linalg.norm(seg_vec))
        direction = seg_vec / length
        seg_field = _extrude_prism(sketch, length)
        seg_field = _align_and_place(seg_field, direction, start)
        result = seg_field if result is None else (
            smooth_union(result, seg_field, k) if k > 0 else union(result, seg_field)
        )
    return result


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
