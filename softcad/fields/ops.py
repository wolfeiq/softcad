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
    """Hard min. Material goes to the operand the point is IN, and where it is
    in both, to the one whose surface is nearer.

    The second clause is the whole of this function's history. The rule was
    `b(p) < a(p)` — the smaller signed distance wins, i.e. whichever operand
    the point is deepest inside — described in a comment as "whichever operand
    is closer", which is not the same thing and is what hid the defect. For an
    insert fully contained in a body, containment gives `phi_insert >=
    phi_body` at EVERY interior point, so the insert's material never won
    anywhere inside it. An 8mm PLA cube in an Ecoflex beam compiled to
    68.9 kPa where 3.5 GPa was authored: 50000x under, at any depth, flush or
    buried, and silently.

    **Why not the one-line `b(p) < 0`**, which is also correct in all four
    regions and shorter: it makes the material order-dependent while the
    geometry stays commutative, so reordering a Boolean node's two inputs
    would change a modulus by 50000x with the shape unchanged. Here the
    overlap is settled by geometry, so `union(a, b)` and `union(b, a)` agree.
    Asserted by `test_the_material_of_an_overlap_does_not_depend_on_operand_
    order` — and it has to be asserted on an OVERLAPPING pair, because every
    candidate rule is commutative on shapes that merely abut.

    **Why not `b(p) > a(p)`**, the tempting single-comparison flip: measured,
    it hands a point that is inside `a` ALONE the material of `b` — blend is 1
    wherever b is farther, including where b is nowhere near — which inverts
    both sides of two abutting shapes. It fixes one region by breaking two,
    and the entire suite passes either way, which is why
    `test_abutting_shapes_each_keep_their_own_material` below exists.

    Known and not fixed here: a surface-FLUSH insert stays ~18% soft by
    volume, because coincident faces make `a(p)` and `b(p)` equal to within
    float32 SDF noise and the sign of that noise picks the winner. Not a
    regression — flush is 100% soft today — and the declared
    `RigidInclusion` path resolves it by containment against the insert's own
    geometry rather than by comparing two distances.
    """
    def blend(p):
        pa, pb = a(p), b(p)
        inside_b = pb < 0.0
        outside_a = pa >= 0.0
        return (inside_b & (outside_a | (pb > pa))).astype(jnp.float32)

    return Field(lambda p: jnp.minimum(a(p), b(p)), material=_combined_material(a, b, blend))


def intersect(a: Field, b: Field) -> Field:
    # Unchanged, and correct for the same reason `union`'s second clause is:
    # every point of an intersection is inside BOTH operands by construction,
    # so "the nearer surface wins" is the only case there is and needs no
    # containment guard.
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
    # Coerce here rather than in each remap. Several remaps index with
    # `p.at[...]`, which is JAX-only, and callers legitimately pass numpy —
    # `conforming_tetmesh` samples on a numpy grid where `tetrahedralize` does
    # not. `mirror` and `bend` crashed there while `rotate` and `scale`
    # survived, purely because those two happen to compute `p - center`
    # against a `jnp` constant first and so are handed a JAX array by
    # accident. Fixing the choke point removes the whole class.
    return Field(lambda p: field(remap(jnp.asarray(p))), material=material)


def mirror(field: Field, axis: str = "x") -> Field:
    """**Symmetrise** about the axis plane: keep the positive half and copy it
    to the negative one.

    This is not a reflection, despite the name, and the difference is not
    cosmetic. A box occupying `z in [2, 8]` comes back occupying `[-8, 8]` —
    both halves — where a reflection would give `[-8, -2]`. Use `reflect` for
    that.

    The distinction matters most to `curvature.flip_pair_curl`, which requires
    "the solve of the **exact reflection**" of its base part. Building that
    with `mirror` produces a *symmetric* part instead, which meshes, solves and
    returns a perfectly plausible curl of near zero — the flip pair silently
    becomes a part compared against a different part, not against its mirror.
    """
    idx = _AXES[axis]
    return _warped(field, lambda p: p.at[..., idx].set(jnp.abs(p[..., idx])))


def reflect(field: Field, axis: str = "x") -> Field:
    """True reflection through the axis plane — the flip `mirror` is not.

    A box occupying `z in [2, 8]` comes back occupying `[-8, -2]`. Reflecting
    twice is the identity, which `mirror` cannot satisfy because it discards
    one half.

    This is what `curvature.flip_pair_curl` means by a mirrored part.
    """
    idx = _AXES[axis]
    return _warped(field, lambda p: p.at[..., idx].set(-p[..., idx]))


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
