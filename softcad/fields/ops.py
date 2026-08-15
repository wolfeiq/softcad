"""Field-combining and field-shaping ops: CSG (union/intersect/subtract),
smooth_union (the compliant/rounded blend rigid CAD doesn't have),
offset/shell, mirror, and domain-repetition patterns. Every op is
`Field x Field -> Field` or `Field -> Field`, closed under composition.
"""

from __future__ import annotations

import jax.numpy as jnp

from .core import Field

_AXES = {"x": 0, "y": 1, "z": 2}


def union(a: Field, b: Field) -> Field:
    return Field(lambda p: jnp.minimum(a(p), b(p)))


def intersect(a: Field, b: Field) -> Field:
    return Field(lambda p: jnp.maximum(a(p), b(p)))


def subtract(a: Field, b: Field) -> Field:
    """`a` with `b` removed."""
    return Field(lambda p: jnp.maximum(a(p), -b(p)))


def smooth_union(a: Field, b: Field, k: float) -> Field:
    """Polynomial smooth-min blend (Quilez). `k` is the blend radius —
    0 degenerates to a plain `union`."""

    def fn(p):
        da, db = a(p), b(p)
        h = jnp.clip(0.5 + 0.5 * (db - da) / k, 0.0, 1.0)
        return db * (1.0 - h) + da * h - k * h * (1.0 - h)

    return Field(fn)


def smooth_intersect(a: Field, b: Field, k: float) -> Field:
    def fn(p):
        da, db = a(p), b(p)
        h = jnp.clip(0.5 - 0.5 * (db - da) / k, 0.0, 1.0)
        return db * (1.0 - h) + da * h + k * h * (1.0 - h)

    return Field(fn)


def smooth_subtract(a: Field, b: Field, k: float) -> Field:
    return smooth_intersect(a, Field(lambda p: -b(p)), k)


def offset(field: Field, distance: float) -> Field:
    """Grow (`distance > 0`) or shrink (`< 0`) the field's boundary."""
    return Field(lambda p: field(p) - distance)


def shell(field: Field, thickness: float) -> Field:
    """Hollow out `field` into a shell of the given wall `thickness`
    (mold walls, membrane thickness)."""
    return Field(lambda p: jnp.abs(field(p)) - thickness / 2.0)


def mirror(field: Field, axis: str = "x") -> Field:
    idx = _AXES[axis]

    def fn(p):
        p2 = p.at[..., idx].set(jnp.abs(p[..., idx]))
        return field(p2)

    return Field(fn)


def linear_pattern(field: Field, direction, spacing: float, count: int) -> Field:
    """Repeat `field` `count` times along `direction`, `spacing` apart,
    starting at the original instance (domain-repetition — cheap, no
    extra field evaluations beyond the base one)."""
    direction = jnp.asarray(direction, dtype=jnp.float32)
    direction = direction / jnp.linalg.norm(direction)

    def fn(p):
        t = jnp.sum(p * direction, axis=-1)
        idx = jnp.clip(jnp.round(t / spacing), 0, count - 1)
        p_local = p - direction * (idx * spacing)[..., None]
        return field(p_local)

    return Field(fn)


def circular_pattern(field: Field, count: int, center=(0.0, 0.0, 0.0), axis="z") -> Field:
    """Repeat `field` `count` times around `axis` through `center`."""
    center = jnp.asarray(center, dtype=jnp.float32)
    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]
    cell = 2.0 * jnp.pi / count

    def fn(p):
        rel = p - center
        angle = jnp.arctan2(rel[..., i1], rel[..., i0])
        idx = jnp.round(angle / cell)
        a0 = -idx * cell
        cos, sin = jnp.cos(a0), jnp.sin(a0)
        x0 = rel[..., i0] * cos - rel[..., i1] * sin
        x1 = rel[..., i0] * sin + rel[..., i1] * cos
        p_local = p.at[..., i0].set(x0 + center[i0]).at[..., i1].set(x1 + center[i1])
        return field(p_local)

    return Field(fn)
