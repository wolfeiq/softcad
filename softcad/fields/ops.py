"""Field-combining and field-shaping ops: CSG (union/intersect/subtract),
smooth_union (the compliant/rounded blend rigid CAD doesn't have),
offset/shell, mirror, and domain-repetition patterns. Every op is
`Field x Field -> Field` or `Field -> Field`, closed under composition.

Every combining op carries a matched material-combining rule (see
`_combined_material`), so material propagates through CSG without the user
re-authoring it. `smooth_union` is the important case: its geometry blend
weight `h` is reused verbatim as the material blend weight, which is what
makes "rigid mount grading smoothly into a silicone tip" a single field
operation instead of a separate authoring step.
"""

from __future__ import annotations

from typing import Callable, Optional

import jax.numpy as jnp

from ..materials.field import MaterialField, combine, warp
from .core import Field

_AXES = {"x": 0, "y": 1, "z": 2}


def _combined_material(
    a: Field, b: Field, blend_fn: Callable[[jnp.ndarray], jnp.ndarray]
) -> Optional[MaterialField]:
    """Merge two operands' materials using the geometry op's own blend
    weight. If only one side has a material, it applies throughout — the
    alternative (refusing to combine) would make material authoring
    order-dependent for no benefit."""
    if a.material is None and b.material is None:
        return None
    if a.material is None:
        return b.material
    if b.material is None:
        return a.material
    return combine(a.material, b.material, blend_fn)


def union(a: Field, b: Field) -> Field:
    # hard min: material comes from whichever operand is closer
    blend = lambda p: (b(p) < a(p)).astype(jnp.float32)
    return Field(lambda p: jnp.minimum(a(p), b(p)), material=_combined_material(a, b, blend))


def intersect(a: Field, b: Field) -> Field:
    blend = lambda p: (b(p) > a(p)).astype(jnp.float32)
    return Field(lambda p: jnp.maximum(a(p), b(p)), material=_combined_material(a, b, blend))


def subtract(a: Field, b: Field) -> Field:
    """`a` with `b` removed. `b` contributes no material — it only carves."""
    return Field(lambda p: jnp.maximum(a(p), -b(p)), material=a.material)


def _smooth_union_weight(a: Field, b: Field, k: float) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """`h` is the weight on `a`; material blending wants the weight on `b`."""
    return lambda p: 1.0 - jnp.clip(0.5 + 0.5 * (b(p) - a(p)) / k, 0.0, 1.0)


def smooth_union(a: Field, b: Field, k: float) -> Field:
    """Polynomial smooth-min blend (Quilez). `k` is the blend radius —
    0 degenerates to a plain `union`."""
    if k <= 0:
        return union(a, b)

    def fn(p):
        da, db = a(p), b(p)
        h = jnp.clip(0.5 + 0.5 * (db - da) / k, 0.0, 1.0)
        return db * (1.0 - h) + da * h - k * h * (1.0 - h)

    return Field(fn, material=_combined_material(a, b, _smooth_union_weight(a, b, k)))


def smooth_intersect(a: Field, b: Field, k: float) -> Field:
    if k <= 0:
        return intersect(a, b)

    def fn(p):
        da, db = a(p), b(p)
        h = jnp.clip(0.5 - 0.5 * (db - da) / k, 0.0, 1.0)
        return db * (1.0 - h) + da * h + k * h * (1.0 - h)

    blend = lambda p: 1.0 - jnp.clip(0.5 - 0.5 * (b(p) - a(p)) / k, 0.0, 1.0)
    return Field(fn, material=_combined_material(a, b, blend))


def smooth_subtract(a: Field, b: Field, k: float) -> Field:
    result = smooth_intersect(a, Field(lambda p: -b(p)), k)
    return result.with_material(a.material) if a.material is not None else result


def offset(field: Field, distance: float) -> Field:
    """Grow (`distance > 0`) or shrink (`< 0`) the field's boundary."""
    return Field(lambda p: field(p) - distance, material=field.material)


def shell(field: Field, thickness: float) -> Field:
    """Hollow out `field` into a shell of the given wall `thickness`
    (mold walls, membrane thickness)."""
    return Field(lambda p: jnp.abs(field(p)) - thickness / 2.0, material=field.material)


def _warped(field: Field, remap: Callable[[jnp.ndarray], jnp.ndarray]) -> Field:
    """Build a field whose domain is remapped, carrying material through
    the same remap so material stays locked to the geometry it describes."""
    material = warp(field.material, remap) if field.material is not None else None
    return Field(lambda p: field(remap(p)), material=material)


def mirror(field: Field, axis: str = "x") -> Field:
    idx = _AXES[axis]
    return _warped(field, lambda p: p.at[..., idx].set(jnp.abs(p[..., idx])))


def linear_pattern(field: Field, direction, spacing: float, count: int) -> Field:
    """Repeat `field` `count` times along `direction`, `spacing` apart,
    starting at the original instance (domain-repetition — cheap, no
    extra field evaluations beyond the base one)."""
    direction = jnp.asarray(direction, dtype=jnp.float32)
    direction = direction / jnp.linalg.norm(direction)

    def remap(p):
        t = jnp.sum(p * direction, axis=-1)
        idx = jnp.clip(jnp.round(t / spacing), 0, count - 1)
        return p - direction * (idx * spacing)[..., None]

    return _warped(field, remap)


def circular_pattern(field: Field, count: int, center=(0.0, 0.0, 0.0), axis="z") -> Field:
    """Repeat `field` `count` times around `axis` through `center`."""
    center = jnp.asarray(center, dtype=jnp.float32)
    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]
    cell = 2.0 * jnp.pi / count

    def remap(p):
        rel = p - center
        angle = jnp.arctan2(rel[..., i1], rel[..., i0])
        idx = jnp.round(angle / cell)
        a0 = -idx * cell
        cos, sin = jnp.cos(a0), jnp.sin(a0)
        x0 = rel[..., i0] * cos - rel[..., i1] * sin
        x1 = rel[..., i0] * sin + rel[..., i1] * cos
        return p.at[..., i0].set(x0 + center[i0]).at[..., i1].set(x1 + center[i1])

    return _warped(field, remap)
