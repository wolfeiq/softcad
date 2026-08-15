"""Lift 2D sketch profiles into 3D fields: extrude, revolve, loft,
sweep_along_path. Each takes a `Sketch`-like object exposing `.sdf(uv)`
(negative inside), so nothing here imports `softcad.sketch` — duck typing
avoids a circular import between the two subpackages.
"""

from __future__ import annotations

import jax.numpy as jnp

from .core import Field
from .ops import smooth_union, union

_AXES = {"x": 0, "y": 1, "z": 2}


def extrude(sketch, distance: float, taper_angle: float = 0.0, axis: str = "z", center: bool = False) -> Field:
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

    def fn(p):
        t = p[..., axis_idx]
        u = jnp.clip((t - z0) / (z1 - z0), 0.0, 1.0)
        s = jnp.maximum(1.0 - shrink * u, 1e-4)
        uv = p[..., [i0, i1]] / s[..., None]
        d2 = profile2d(uv) * s
        d_axial = jnp.maximum(z0 - t, t - z1)
        return jnp.maximum(d2, d_axial)

    return Field(fn)


def revolve(sketch, axis: str = "z") -> Field:
    """Revolve a 2D profile (u = radius, v = height along `axis`) into a
    solid of revolution. `u < 0` regions of the profile fold onto `u >= 0`
    since radius is never negative — keep profiles on `u >= 0`."""
    profile2d = sketch.sdf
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
