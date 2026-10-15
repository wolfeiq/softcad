"""Field-combining and field-shaping ops: CSG (union/intersect/subtract),
smooth_union (the compliant/rounded blend rigid CAD doesn't have),
offset/shell, mirror, and finite patterns. Every op is
`Field x Field -> Field` or `Field -> Field`, closed under composition.

Every combining op carries a matched material-combining rule (see
`_combined_material`), so material propagates through CSG without the user
re-authoring it. `smooth_union` is the important case: its geometry blend
weight `h` is reused verbatim as the material blend weight, which is what
makes "rigid mount grading smoothly into a silicone tip" a single field
operation instead of a separate authoring step.
"""

from __future__ import annotations

import operator
from typing import Callable, Optional

import jax.numpy as jnp
import numpy as np

from ..materials.field import MaterialField, combine, warp
from ..hydrostatics import intersect_models
from .core import Field
from .domain import (union_domains, intersection_domains, shifted_level,
                     affine_domain, symmetric_domain, translated_copies, rotated_copies)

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
    """Hard min. Material goes to whichever operand has the smaller `phi`.

    **One comparison, `pb < pa`, which reads differently in each region — and
    that is why it is right, not a coincidence.** Signed distance is negative
    inside and positive outside, so the same test means three things:

    - outside both, smaller `phi` is the NEARER surface;
    - inside both, smaller `phi` is the DEEPER operand;
    - inside exactly one, that operand's `phi` is negative and the other's is
      positive, so it wins by containment.

    Worked, on the repo's own configurations: a contained 4mm PLA box in a
    20mm Ecoflex box, probed at (0,0,3), gives `pa = -7` and `pb = +1` — PLA's
    surface is 7x nearer and the point correctly reads Ecoflex, because it is
    outside PLA. `graded_finger` at z=3.5 gives `pa = -0.50, pb = -3.50`, and
    the soft tip wins. A buried 8mm PLA insert at the centre of a 14x10x60
    Ecoflex beam gives `pa = -5, pb = -4`, and the BODY wins.

    **This is the rule this file started with, and four commits went into
    finding that out.** #78 replaced the inside-both case with nearest-surface
    so a contained insert would keep its material; a052b58 then broke the
    exterior; 987af3f fixed the exterior but left nearest-surface inside, which
    made `graded_finger` read PLA/Ecoflex/PLA down its own axis because inside
    an overlap the nearest surfaces are faces the `min()` deleted. #84 reverted
    the last of it. The net change to behaviour across all four is nothing. The
    net change to what is KNOWN is the paragraph below and a test set that
    pins every one of those wrong rules.

    **A fully contained operand's material is not recoverable here, by any
    rule.** At the buried insert's centre `pa = -5, pb = -4`, so the insert
    wins only under `pb > pa`; on `graded_finger` at z=3.5 `pa = -0.50,
    pb = -3.50`, so the tip wins only under `pb < pa`. Both points are inside
    both operands, so no function of `(pa, pb)` serves both. A contained insert
    therefore compiles to the OUTER material — 68.9 kPa where 3.5 GPa was
    written — and the answer is not a cleverer comparison. It is
    `RigidInclusion`, which declares the insert instead of inferring it and
    resolves containment against the insert's own geometry. #85 tracks warning
    the user who does not read this.

    An earlier version of this docstring wrote the rule as a three-branch
    `jnp.where` over `inside_a ^ inside_b`. Measured over 400k random `(pa,
    pb)` pairs plus the zero and tie cases, that expression and `pb < pa`
    disagree nowhere: the branches were unreachable, and no test could tell
    them apart. Written as the one comparison it actually is.
    """
    blend = lambda p: (b(p) < a(p)).astype(jnp.float32)
    return Field(lambda p: jnp.minimum(a(p), b(p)), material=_combined_material(a, b, blend),
                 authored_domain=union_domains((a.authored_domain, b.authored_domain)),
                 domain_dependencies=(a, b))


def intersect(a: Field, b: Field) -> Field:
    # Unchanged, and NOT for the reason an earlier comment here gave. That
    # comment said every point of an intersection is inside both operands by
    # construction, so nearest-surface is the only case — which is the exact
    # error this file just spent two commits removing: true of the region,
    # false of the points the material is evaluated at. A tet mesh of an
    # intersection has vertices outside both operands, and there `(b > a)`
    # hands the point the FARTHER surface's material.
    #
    # Left alone deliberately, as a latent defect with its own queue entry
    # rather than a change smuggled into a docstring fix: interior points are
    # unaffected, and altering it moves `interface_strain` on intersections
    # (measured 12180 elements to 19488), which wants its own regression
    # tests and its own commit.
    blend = lambda p: (b(p) > a(p)).astype(jnp.float32)
    return Field(lambda p: jnp.maximum(a(p), b(p)), material=_combined_material(a, b, blend),
                 hydrostatic_model=intersect_models(a.hydrostatic_model, b.hydrostatic_model),
                 hydrostatic_dependencies=(a, b),
                 authored_domain=intersection_domains((a.authored_domain, b.authored_domain)),
                 domain_dependencies=tuple(field for field in (a, b) if field.authored_domain is not None))


def subtract(a: Field, b: Field) -> Field:
    """`a` with `b` removed. `b` contributes no material — it only carves."""
    return Field(lambda p: jnp.maximum(a(p), -b(p)), material=a.material,
                 authored_domain=a.authored_domain, domain_dependencies=(a,))


def _smooth_union_weight(a: Field, b: Field, k: float) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """`h` is the weight on `a`; material blending wants the weight on `b`."""
    return lambda p: 1.0 - jnp.clip(0.5 + 0.5 * (b(p) - a(p)) / k, 0.0, 1.0)


def smooth_union(a: Field, b: Field, k: float) -> Field:
    """Polynomial smooth-min blend (Quilez). `k` is the blend radius —
    0 degenerates to a plain `union`."""
    if k <= 0:
        return union(a, b)
    k = jnp.array(k, copy=True)

    def fn(p):
        da, db = a(p), b(p)
        h = jnp.clip(0.5 + 0.5 * (db - da) / k, 0.0, 1.0)
        return db * (1.0 - h) + da * h - k * h * (1.0 - h)

    # smooth-min >= min(a,b)-k/4, so phi<=t lies in the operands' t+k/4 sublevels.
    return Field(fn, material=_combined_material(a, b, _smooth_union_weight(a, b, k)),
                 authored_domain=union_domains((a.authored_domain, b.authored_domain), k / 4.0),
                 domain_dependencies=(a, b))


def smooth_intersect(a: Field, b: Field, k: float) -> Field:
    if k <= 0:
        return intersect(a, b)
    k = jnp.array(k, copy=True)

    def fn(p):
        da, db = a(p), b(p)
        h = jnp.clip(0.5 - 0.5 * (db - da) / k, 0.0, 1.0)
        return db * (1.0 - h) + da * h + k * h * (1.0 - h)

    blend = lambda p: 1.0 - jnp.clip(0.5 - 0.5 * (b(p) - a(p)) / k, 0.0, 1.0)
    # Smooth max is >= each operand, retaining the intersection enclosure.
    return Field(fn, material=_combined_material(a, b, blend),
                 authored_domain=intersection_domains((a.authored_domain, b.authored_domain)),
                 domain_dependencies=tuple(field for field in (a, b) if field.authored_domain is not None))


def smooth_subtract(a: Field, b: Field, k: float) -> Field:
    result = smooth_intersect(a, Field(lambda p: -b(p)), k)
    return result.with_material(a.material) if a.material is not None else result


def offset(field: Field, distance: float) -> Field:
    """Grow (`distance > 0`) or shrink (`< 0`) the field's boundary."""
    distance = jnp.array(distance, copy=True)
    return Field(lambda p: field(p) - distance, material=field.material,
                 authored_domain=shifted_level(field.authored_domain, distance), domain_dependencies=(field,))


def shell(field: Field, thickness: float) -> Field:
    """Create the centered band ``abs(field(p)) - thickness / 2``.

    For a true signed-distance field, the two level surfaces are offset by
    half the nominal thickness on either side of the source surface, where
    those offsets exist. General implicit fields need not measure distance,
    so this operation cannot promise a metric wall thickness. Large values
    can erase an interior cavity entirely. Material stays in source world
    coordinates; convex-solid hydrostatic metadata is deliberately dropped.

    The kernel keeps thickness traceable for differentiable Python use.
    Shell feature nodes separately validate their concrete authored values.
    """
    thickness = jnp.array(thickness, copy=True)
    # |phi|<=t+thickness/2 is a subset of phi<=t+thickness/2.
    return Field(lambda p: jnp.abs(field(p)) - thickness / 2.0, material=field.material,
                 authored_domain=shifted_level(field.authored_domain, thickness / 2.0), domain_dependencies=(field,))


def _warped(field: Field, remap: Callable[[jnp.ndarray], jnp.ndarray], authored_domain=None) -> Field:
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
    return Field(lambda p: field(remap(jnp.asarray(p))), material=material,
                 authored_domain=authored_domain, domain_dependencies=(field,))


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
    return _warped(field, lambda p: p.at[..., idx].set(jnp.abs(p[..., idx])),
                   symmetric_domain(field.authored_domain, idx))


def reflect(field: Field, axis: str = "x") -> Field:
    """True reflection through the axis plane — the flip `mirror` is not.

    A box occupying `z in [2, 8]` comes back occupying `[-8, -2]`. Reflecting
    twice is the identity, which `mirror` cannot satisfy because it discards
    one half.

    This is what `curvature.flip_pair_curl` means by a mirrored part.
    """
    idx = _AXES[axis]
    matrix = np.eye(3)
    matrix[idx, idx] = -1.0
    return _warped(field, lambda p: p.at[..., idx].set(-p[..., idx]),
                   affine_domain(field.authored_domain, matrix))


def _pattern_count(count: int) -> int:
    try:
        value = operator.index(count)
    except TypeError:
        raise ValueError("pattern count must be a positive integer") from None
    if isinstance(count, (bool, np.bool_)) or value < 1:
        raise ValueError("pattern count must be a positive integer")
    return value


def _pattern(field: Field, instance_points: Callable, authored_domain=None) -> Field:
    """Union all instances; sample material in the winning source frame.

    A coordinate fold only works for a source confined to an assumed cell.
    Arbitrary positioned or overlapping features require every copy to be
    considered. Keeping the source palette avoids growing it with count.
    """
    def material_points(p):
        points = instance_points(p)
        winner = jnp.argmin(field(points), axis=-1)
        return jnp.take_along_axis(
            points, winner[..., None, None], axis=-2
        )[..., 0, :]

    material = (warp(field.material, material_points)
                if field.material is not None else None)
    return Field(lambda p: jnp.min(field(instance_points(p)), axis=-1),
                 material=material, authored_domain=authored_domain, domain_dependencies=(field,))


def _linear_pattern_points(direction, spacing: float, count: int) -> Callable:
    """Source coordinates for every copy, shared by geometry and picking."""
    count = _pattern_count(count)
    direction = np.asarray(direction, dtype=float)
    if (direction.shape != (3,) or not np.isfinite(direction).all()
            or np.linalg.norm(direction) == 0):
        raise ValueError("pattern direction must be a finite nonzero 3-vector")
    if not np.isfinite(spacing):
        raise ValueError("pattern spacing must be finite")
    offsets = (jnp.arange(count)[:, None] * spacing
               * jnp.asarray(direction / np.linalg.norm(direction)))
    def remap(p):
        return jnp.asarray(p)[..., None, :] - offsets
    remap.domain_offsets = offsets
    return remap


def _circular_pattern_points(count: int, center=(0.0, 0.0, 0.0), axis="z") -> Callable:
    """Source coordinates with the kernel's existing axis/angle convention."""
    count = _pattern_count(count)
    if axis not in _AXES:
        raise ValueError("pattern axis must be x, y or z")
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("pattern center must be a finite 3-vector")
    center = jnp.array(center, dtype=jnp.float32, copy=True)
    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]
    angles = -jnp.arange(count) * (2.0 * jnp.pi / count)
    cos, sin = jnp.cos(angles), jnp.sin(angles)

    def instance_points(p):
        p = jnp.asarray(p)
        rel = jnp.broadcast_to(p[..., None, :] - center,
                               p.shape[:-1] + (count, 3))
        x0 = rel[..., i0] * cos - rel[..., i1] * sin
        x1 = rel[..., i0] * sin + rel[..., i1] * cos
        return rel.at[..., i0].set(x0).at[..., i1].set(x1) + center

    instance_points.domain_rotation = (cos, sin, center, axis_idx)
    return instance_points


def linear_pattern(field: Field, direction, spacing: float, count: int) -> Field:
    """Union `count` copies, translated by `i * spacing` along `direction`.

    The first copy retains the source's position. Zero spacing repeats the
    same instance; negative spacing reverses the direction.
    """
    remap = _linear_pattern_points(direction, spacing, count)
    return _pattern(field, remap, translated_copies(field.authored_domain, remap.domain_offsets))


def circular_pattern(field: Field, count: int, center=(0.0, 0.0, 0.0), axis="z") -> Field:
    """Union `count` equally rotated copies around `axis` through `center`.

    Includes the source's original orientation, even when it crosses a
    sector boundary or lies away from the zero-angle sector.
    """
    remap = _circular_pattern_points(count, center, axis)
    return _pattern(field, remap, rotated_copies(field.authored_domain, *remap.domain_rotation))
