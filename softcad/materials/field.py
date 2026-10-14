"""`MaterialField`: the second field, evaluated at the same point as the
geometry SDF rather than bolted on as a mesh attribute.

Representation: a palette of discrete `Material`s plus a JAX-traceable
function returning per-point blend *weights* over that palette (summing to
1). Weights, rather than raw (E, nu, rho) triples, because they keep both
halves of a material recoverable — continuous scalars come from a weighted
sum, while the discrete constitutive law (Yeoh vs. linear, which cannot be
interpolated) comes from the dominant weight. A raw-scalar representation
would silently lose the law.

This is also what makes material-aware `smooth_union` a one-liner: the
geometry blend weight `t` at a point is exactly the weight to lerp the two
operands' material weights by, so a rigid mount grading into a silicone tip
is one continuous field operation (`ops.smooth_union` with materials).
"""

from __future__ import annotations

import warnings
from typing import Callable, List, Sequence

import jax.numpy as jnp
import numpy as np

from .model import DEFAULT_MATERIAL, Material


#: How a blended region's stiffness is derived from its constituents'
#: volume fractions. These are the classical bounds on a two-phase
#: composite, and the choice matters enormously here: mixing a 3.5 GPa
#: plastic with a 69 kPa elastomer 50/50 gives 1.75 GPa under `voigt` but
#: ~138 kPa under `reuss` — four orders of magnitude apart. Real graded
#: prints fall between the two, closer to `voigt` when the stiff phase is
#: continuous along the load path and closer to `reuss` when the compliant
#: phase interrupts it.
MIXING_LAWS = ("voigt", "reuss")


class MaterialField:
    def __init__(
        self,
        palette: Sequence[Material],
        weights_fn: Callable[[jnp.ndarray], jnp.ndarray],
        mixing: str = "voigt",
        *,
        _constant_density=None,
        _density_dependencies=(),
    ):
        if mixing not in MIXING_LAWS:
            raise ValueError(f"unknown mixing law {mixing!r}; choices: {MIXING_LAWS}")
        self.palette: List[Material] = list(palette)
        self.weights_fn = weights_fn
        self.mixing = mixing
        self._constant_density = _constant_density
        self._density_weights_fn = weights_fn
        self._density_palette = tuple(self.palette)
        self._density_dependencies = tuple(_density_dependencies)

    @property
    def constant_density_kg_m3(self):
        """Authored constant-density provenance, never inferred from samples.

        A one-entry palette is insufficient: an arbitrary weights function can
        still vary its magnitude. Mutating a palette or weights function (also
        on a source of a warped material) invalidates the optional evidence.
        """
        if (self._constant_density is None or self.weights_fn is not self._density_weights_fn or
                len(self.palette) != len(self._density_palette) or
                any(current is not original for current, original in
                    zip(self.palette, self._density_palette))):
            return None
        if any(source.constant_density_kg_m3 != self._constant_density
               for source in self._density_dependencies):
            return None
        return self._constant_density

    def weights(self, points) -> jnp.ndarray:
        """`(..., 3)` points -> `(..., len(palette))` weights summing to 1.
        These are volume fractions of each palette entry."""
        return self.weights_fn(jnp.asarray(points, dtype=jnp.float32))

    def dominant_at(self, point, threshold: float = None):
        """The single material at `point`, or `None` where it is a blend.

        Returns `(material, weight)`. `material` is `None` when no palette
        entry holds at least `threshold` of the volume fraction — which is
        the honest answer in a graded region rather than a nearest-neighbour
        guess.

        This matters for any *non-interpolable* property. Modulus and density
        blend continuously and `youngs_modulus` mixes them; elongation at
        break does not. A 50/50 blend of a silicone that breaks at 900% and a
        plastic that breaks at 6% does not break at 453%, and quoting that
        would be a fabricated number wearing a computed one's clothes.
        """
        if threshold is None:
            threshold = DOMINANT_MATERIAL_WEIGHT
        weights = np.asarray(self.weights(np.asarray([point], dtype=float))[0])
        index = int(np.argmax(weights))
        weight = float(weights[index])
        return (self.palette[index] if weight >= threshold else None), weight

    def _weighted(self, points, attr: str) -> jnp.ndarray:
        values = jnp.asarray([getattr(m, attr) for m in self.palette], dtype=jnp.float32)
        return jnp.sum(self.weights(points) * values, axis=-1)

    def youngs_modulus(self, points) -> jnp.ndarray:
        if self.mixing == "reuss":
            # harmonic mean: compliances add, so the softest phase dominates
            values = jnp.asarray([m.E for m in self.palette], dtype=jnp.float32)
            return 1.0 / jnp.sum(self.weights(points) / values, axis=-1)
        return self._weighted(points, "E")

    def poisson_ratio(self, points) -> jnp.ndarray:
        return self._weighted(points, "nu")

    def density(self, points) -> jnp.ndarray:
        return self._weighted(points, "rho")

    def dominant_index(self, points) -> jnp.ndarray:
        return jnp.argmax(self.weights(points), axis=-1)

    def dominant(self, points) -> List[Material]:
        """The palette entry with the highest weight at each point — the
        source of the constitutive law for a Tier-2 solve."""
        idx = np.asarray(self.dominant_index(points)).reshape(-1)
        return [self.palette[i] for i in idx]


#: Volume fraction one palette entry must hold for the point to count as
#: "made of" that material.
#:
#: Below it the point is a blend, and properties that do not interpolate —
#: elongation at break, the constitutive law itself — have no defined value
#: there. 0.9 rather than something nearer 1.0 because a graded field never
#: reaches exactly 1 at a sampled centroid, and the question being asked is
#: "is this essentially one material", not "is it purely one".
DOMINANT_MATERIAL_WEIGHT = 0.9


def uniform(material: Material = DEFAULT_MATERIAL) -> MaterialField:
    """One material everywhere — what `MaterialAssign` produces."""

    def weights_fn(p):
        return jnp.ones(p.shape[:-1] + (1,), dtype=jnp.float32)

    try:
        density = float(material.rho)
    except (TypeError, ValueError):
        # Traced density remains an ordinary differentiable material field.
        density = None
    return MaterialField([material], weights_fn, _constant_density=density)


def gradient(
    material_a: Material,
    material_b: Material,
    start: float,
    end: float,
    axis: str = "z",
    mixing: str = "voigt",
) -> MaterialField:
    """Grade `material_a` -> `material_b` linearly along `axis` between
    `start` and `end`, clamped outside — what `MaterialGradient` produces.
    The *volume fraction* is what grades linearly; how that becomes a
    stiffness is `mixing`'s job (see `MIXING_LAWS`)."""
    axis_idx = {"x": 0, "y": 1, "z": 2}[axis]

    def weights_fn(p):
        t = jnp.clip((p[..., axis_idx] - start) / (end - start), 0.0, 1.0)
        return jnp.stack([1.0 - t, t], axis=-1)

    return MaterialField([material_a, material_b], weights_fn, mixing=mixing)


def _remap(field: MaterialField, palette: List[Material], offset: int) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Widen a field's weights to a combined palette, placing its own
    entries at `offset`."""
    n = len(palette)
    size = len(field.palette)

    def weights_fn(p):
        w = field.weights(p)
        pad_before = jnp.zeros(w.shape[:-1] + (offset,), dtype=jnp.float32)
        pad_after = jnp.zeros(w.shape[:-1] + (n - offset - size,), dtype=jnp.float32)
        return jnp.concatenate([pad_before, w, pad_after], axis=-1)

    return weights_fn


def warp(field: MaterialField, remap: Callable[[jnp.ndarray], jnp.ndarray]) -> MaterialField:
    """Apply a coordinate-space remap to a material field, so material
    follows its geometry through transforms, patterns, and domain warps
    (a twisted part's material twists with it)."""
    return MaterialField(field.palette, lambda p: field.weights(remap(p)), mixing=field.mixing,
                         _constant_density=field.constant_density_kg_m3,
                         _density_dependencies=(field,))


def combine(a: MaterialField, b: MaterialField, blend_fn: Callable[[jnp.ndarray], jnp.ndarray]) -> MaterialField:
    """Merge two material fields, taking `b`'s material where `blend_fn`
    returns 1 and `a`'s where it returns 0. `blend_fn` is supplied by the
    geometry op — for `smooth_union` it is exactly that op's own blend
    weight, which is what couples material blending to geometry blending.
    """
    palette = a.palette + b.palette
    a_weights = _remap(a, palette, 0)
    b_weights = _remap(b, palette, len(a.palette))

    def weights_fn(p):
        t = blend_fn(p)[..., None]
        return a_weights(p) * (1.0 - t) + b_weights(p) * t

    # A combined field needs one mixing law; `a`'s wins, since it's the
    # operand the result is conceptually "built on". Warn rather than pick
    # silently when the operands disagree, because the two laws differ by
    # orders of magnitude and a silent choice would be misleading.
    if a.mixing != b.mixing:
        warnings.warn(
            f"combining material fields with different mixing laws "
            f"({a.mixing!r} and {b.mixing!r}); using {a.mixing!r}",
            stacklevel=2,
        )
    return MaterialField(palette, weights_fn, mixing=a.mixing)
