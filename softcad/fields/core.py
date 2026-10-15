"""The `Field` type: a JAX-traceable signed-distance + material function
wrapper. This is the compiled layer's atomic unit — every primitive, op,
transform, and sweep in this package takes and returns a `Field`.
Operator/method overloads exist purely for ergonomics; they delegate to the
free functions in `ops.py`/`transform.py` (imported lazily inside the
methods to avoid a circular import at module load time).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

import jax.numpy as jnp

if TYPE_CHECKING:
    from ..materials.field import MaterialField


class Field:
    """Wraps a pure function `(..., 3) points -> (...) signed distance`.

    `provenance` names the FeatureNode (see `softcad.tree`) that produced
    this field, if any — set by the tree layer via `with_provenance`, and
    left `None` for fields built directly through this module's functional
    API (as in the M0 demo, which doesn't go through a `Document`).

    `material` is the co-located second field evaluated at the same points
    (see `softcad.materials.field`). `None` means "no material authored
    yet" — geometry-only work (M0/M1) never has to care, and ops propagate
    whatever material their operands carry.
    """

    def __init__(
        self,
        fn: Callable[[jnp.ndarray], jnp.ndarray],
        provenance: Optional[str] = None,
        material: Optional["MaterialField"] = None,
        *,
        hydrostatic_model=None,
        hydrostatic_dependencies=(),
        authored_domain=None,
        domain_dependencies=(),
    ):
        self.fn = fn
        self.provenance = provenance
        self.material = material
        self._hydrostatic_model = hydrostatic_model
        self._hydrostatic_fn = fn
        self._hydrostatic_dependencies = tuple(
            (field, field.hydrostatic_model) for field in hydrostatic_dependencies)
        self._authored_domain = authored_domain
        self._domain_fn = fn
        self._domain_dependencies = tuple(
            (field, field.authored_domain) for field in domain_dependencies)

    @property
    def authored_domain(self):
        """Optional sublevel-set envelope; independent of physical qualification."""
        if self.fn is not self._domain_fn:
            return None
        if any(expected is None or field.authored_domain is not expected
               for field, expected in self._domain_dependencies):
            return None
        return self._authored_domain

    def sublevel_bounds(self, level=0.0):
        """An authored envelope of phi<=level, or None for unknown geometry."""
        domain = self.authored_domain
        return None if domain is None else domain.bounds(level)

    @property
    def hydrostatic_model(self):
        """Optional authored geometry, invalidated by changed callable ancestry.

        Sampling a general Field cannot establish this contract. Operations
        attach it only when they preserve an explicitly represented solid.
        """
        if self.fn is not self._hydrostatic_fn:
            return None
        if any(expected is None or field.hydrostatic_model is not expected
               for field, expected in self._hydrostatic_dependencies):
            return None
        return self._hydrostatic_model

    def __call__(self, points) -> jnp.ndarray:
        return self.fn(jnp.asarray(points, dtype=jnp.float32))

    def with_provenance(self, node_id: str) -> "Field":
        return Field(self.fn, provenance=node_id, material=self.material,
                     hydrostatic_model=self.hydrostatic_model,
                     hydrostatic_dependencies=[field for field, _ in self._hydrostatic_dependencies],
                     authored_domain=self.authored_domain,
                     domain_dependencies=[field for field, _ in self._domain_dependencies])

    def with_material(self, material: "MaterialField") -> "Field":
        return Field(self.fn, provenance=self.provenance, material=material,
                     hydrostatic_model=self.hydrostatic_model,
                     hydrostatic_dependencies=[field for field, _ in self._hydrostatic_dependencies],
                     authored_domain=self.authored_domain,
                     domain_dependencies=[field for field, _ in self._domain_dependencies])

    # --- CSG operators -----------------------------------------------
    def __or__(self, other: "Field") -> "Field":
        from .ops import union
        return union(self, other)

    def __and__(self, other: "Field") -> "Field":
        from .ops import intersect
        return intersect(self, other)

    def __sub__(self, other: "Field") -> "Field":
        from .ops import subtract
        return subtract(self, other)

    # --- convenience methods -------------------------------------------
    def smooth_union(self, other: "Field", k: float) -> "Field":
        from .ops import smooth_union
        return smooth_union(self, other, k)

    def offset(self, distance: float) -> "Field":
        from .ops import offset
        return offset(self, distance)

    def shell(self, thickness: float) -> "Field":
        from .ops import shell
        return shell(self, thickness)

    def mirror(self, axis: str = "x") -> "Field":
        from .ops import mirror
        return mirror(self, axis)

    def translate(self, offset) -> "Field":
        from .transform import translate
        return translate(self, offset)

    def rotate(self, axis, angle_deg: float, center=(0.0, 0.0, 0.0)) -> "Field":
        from .transform import rotate
        return rotate(self, axis, angle_deg, center=center)

    def scale(self, factor) -> "Field":
        from .transform import scale
        return scale(self, factor)

    def bend(self, k: float, axis: str = "x", bend_toward: str = "y") -> "Field":
        from .transform import bend
        return bend(self, k, axis=axis, bend_toward=bend_toward)

    def twist(self, rate: float, axis: str = "z") -> "Field":
        from .transform import twist
        return twist(self, rate, axis=axis)

    def taper(self, angle_deg: float, axis: str = "z", start: float = 0.0, end: float = 1.0) -> "Field":
        from .transform import taper
        return taper(self, axis=axis, start=start, end=end, angle_deg=angle_deg)
