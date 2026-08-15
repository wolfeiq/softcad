"""Rigid transforms (translate/rotate/scale) and the soft-robotics-specific
domain warps (bend/twist/taper) — coordinate-space remaps applied *before*
evaluating the child field, so they're free previews with no extra solve.
"""

from __future__ import annotations

import jax.numpy as jnp

from .core import Field

_AXES = {"x": 0, "y": 1, "z": 2}


def translate(field: Field, offset) -> Field:
    offset = jnp.asarray(offset, dtype=jnp.float32)
    return Field(lambda p: field(p - offset))


def scale(field: Field, factor) -> Field:
    """Uniform or per-axis scale. Non-uniform scale doesn't preserve exact
    distance metric — fine for meshing, not exact for downstream offset/shell
    ops applied after it."""
    factor = jnp.asarray(factor, dtype=jnp.float32)
    if factor.ndim == 0:
        return Field(lambda p: field(p / factor) * factor)
    min_factor = jnp.min(factor)
    return Field(lambda p: field(p / factor) * min_factor)


def rotate(field: Field, axis: str, angle_deg: float, center=(0.0, 0.0, 0.0)) -> Field:
    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]
    theta = jnp.deg2rad(angle_deg)
    center = jnp.asarray(center, dtype=jnp.float32)

    def fn(p):
        rel = p - center
        cos, sin = jnp.cos(-theta), jnp.sin(-theta)
        x0 = rel[..., i0] * cos - rel[..., i1] * sin
        x1 = rel[..., i0] * sin + rel[..., i1] * cos
        q = rel.at[..., i0].set(x0).at[..., i1].set(x1) + center
        return field(q)

    return Field(fn)


def twist(field: Field, rate: float, axis: str = "z") -> Field:
    """Twist about `axis` at `rate` radians per unit length along it."""
    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]

    def fn(p):
        t = p[..., axis_idx] * rate
        cos, sin = jnp.cos(-t), jnp.sin(-t)
        x0 = p[..., i0] * cos - p[..., i1] * sin
        x1 = p[..., i0] * sin + p[..., i1] * cos
        q = p.at[..., i0].set(x0).at[..., i1].set(x1)
        return field(q)

    return Field(fn)


def bend(field: Field, k: float, axis: str = "x", bend_toward: str = "y") -> Field:
    """Constant-curvature bend (Quilez `opBend`): motion along `axis` maps
    onto a circular arc curving toward `bend_toward`, curvature `k` (1/radius)."""
    axis_idx = _AXES[axis]
    bend_idx = _AXES[bend_toward]

    def fn(p):
        a = p[..., axis_idx]
        b = p[..., bend_idx]
        cos, sin = jnp.cos(k * a), jnp.sin(k * a)
        new_a = cos * a - sin * b
        new_b = sin * a + cos * b
        q = p.at[..., axis_idx].set(new_a).at[..., bend_idx].set(new_b)
        return field(q)

    return Field(fn)


def taper(field: Field, axis: str = "z", start: float = 0.0, end: float = 1.0, angle_deg: float = 0.0) -> Field:
    """Scale the field toward the `axis` line as position moves from
    `start` to `end` — the domain-warp analogue of `sweep.extrude`'s
    `taper_angle` (see its docstring for why this is scale-based rather
    than a per-wall draft offset). `angle_deg` maps to the fraction of
    size lost by `end` via `sin(angle)`, bounded in [0, 1]."""
    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]
    shrink = jnp.sin(jnp.deg2rad(angle_deg))

    def fn(p):
        t = p[..., axis_idx]
        u = jnp.clip((t - start) / (end - start), 0.0, 1.0)
        s = jnp.maximum(1.0 - shrink * u, 1e-4)
        q = p.at[..., i0].set(p[..., i0] / s).at[..., i1].set(p[..., i1] / s)
        return field(q) * s

    return Field(fn)
