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
    """Hard min. Three regions, three answers, and they are genuinely
    different — an earlier version of this docstring claimed nearest-surface
    "in every region", which is false twice over:

    - inside exactly one operand, that operand's material wins. Containment,
      not proximity: at (0,0,3) with a 20mm Ecoflex box and a contained 4mm
      PLA box, `pa = -7` and `pb = +1`, so PLA's surface is 7x nearer and the
      point correctly reads Ecoflex, because it is outside the PLA box.
    - outside both, the nearer surface wins. This is where surface vertices
      land and it is not a don't-care; see below.
    - inside both, the DEEPEST operand wins — not the nearest, because the
      nearest surfaces there are faces the `min()` deleted.

    **A fully contained operand's material is not recoverable here, by any
    rule.** At a contained insert's centre `pa = -20, pb = -4`, so the insert
    wins only under `pb > pa`; on `graded_finger` at z=3.5 `pa = -0.50,
    pb = -3.50`, so the tip wins only under `pb < pa`. Both points are inside
    both operands, so no function of `(pa, pb)` serves both, and three commits
    were spent discovering it. A contained insert therefore compiles to the
    OUTER material — 68.9 kPa where 3.5 GPa was written — and the fix is not a
    cleverer comparison. It is `RigidInclusion`, which declares the insert
    instead of inferring it and resolves containment against the insert's own
    geometry. `#85` tracks warning the user who does not read this paragraph.

    The second clause is the whole of this function's history. The rule was
    `b(p) < a(p)` — the smaller signed distance wins, i.e. whichever operand
    the point is deepest inside — described in a comment as "whichever operand
    is closer", which is not the same thing and is what hid the defect. For an
    insert fully contained in a body, containment gives `phi_insert >=
    phi_body` at EVERY interior point, so the insert's material never won
    anywhere inside it. An 8mm PLA cube in an Ecoflex beam compiled to
    68.9 kPa where 3.5 GPa was authored: 50000x under, at any depth, flush or
    buried, and silently.

    **The exterior is not a don't-care.** The first version of this fix
    returned `a` for every point outside both operands, on the reasoning that
    material is sampled at tet centroids, which are interior. That is true of
    the centroids and false of the VERTICES: `sim/interface.py` samples per
    vertex deliberately, and so do `_stiffness_per_vertex` and the exporter.

    **And the mechanism is the strict inequality, not a numerical excursion.**
    A surface vertex does not land *near* zero, it lands *at* zero: measured
    on the abutting pair at resolution 64, of 9860 marching-cubes vertices in
    the stiff half, none has `phi > 0` and 97.69% have `phi == 0.0` exactly.
    `inside_b = pb < 0.0` excludes them, so every one fell to the exterior
    branch and took operand `a`'s material — and `interface_strain` flagged
    4164 elements as spanning a stiffness change where it should flag 864.
    An earlier draft of this paragraph said vertices land "numerically just
    outside", which would send a maintainer looking for an epsilon to widen.
    There is no epsilon here; there is a sign convention, and the exterior
    branch has to be right because that is where a surface point goes.
    Fixing a 50000x error in the interior by introducing one on the boundary
    is not a fix.

    **Why not the one-line `b(p) < 0`**, which is correct in every interior
    region and shorter: it makes the material order-dependent while the
    geometry stays commutative, so reordering a Boolean node's two inputs
    would change a modulus by 50000x with the shape unchanged. Asserted by
    `test_the_material_of_an_overlap_does_not_depend_on_operand_order`, which
    has to use an OVERLAPPING pair — every candidate rule is commutative on
    shapes that merely abut, because each point is inside exactly one of them.

    **Commutative except on coincident surfaces, which is not float32 noise.**
    Where `pa == pb` exactly, the comparisons above fall through to `a`, so
    the first operand wins and swapping the inputs swings the modulus. That is
    a real tie, not a rounding artefact: for an insert sharing a face with the
    body, the two SDFs are mathematically equal over a pyramid under that face
    — one sixth of the insert's volume, measured at 16.60% against an analytic
    16.67%. An earlier version of this docstring blamed noise, which sent the
    reader looking for a tolerance to widen; there is nothing to widen.
    `RigidInclusion` resolves the flush case properly, by testing containment
    against the insert's own geometry rather than comparing two distances.

    **Why not `b(p) > a(p)`**, the tempting single-comparison flip: measured,
    it hands a point that is inside `a` ALONE the material of `b` — blend is 1
    wherever b is farther, including where b is nowhere near — which inverts
    both sides of two abutting shapes. It fixes one region by breaking two,
    and the entire suite passes either way, which is why
    `test_abutting_shapes_each_keep_their_own_material` below exists.

    """
    def blend(p):
        pa, pb = a(p), b(p)
        inside_a = pa < 0.0
        inside_b = pb < 0.0
        # Outside both, the nearer surface wins. INSIDE both it does not, and
        # that asymmetry is the whole lesson of this function's history: a
        # point inside both operands is nearest to two faces the `min()` has
        # DELETED. On `graded_finger` the base's top face at z=4 and the tip's
        # bottom face at z=0 are interior to the union and do not exist on the
        # part, so ranking them produced PLA/Ecoflex/PLA along the finger's own
        # axis — a 50000x sandwich, one slider drag from the seed the README
        # calls verified in-browser. Deepest-inside is what the overlap wants.
        nearer_b = pb < pa
        take_b = jnp.where(inside_a ^ inside_b, inside_b, nearer_b)
        return take_b.astype(jnp.float32)

    return Field(lambda p: jnp.minimum(a(p), b(p)), material=_combined_material(a, b, blend))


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
