"""The `Field` type: a JAX-traceable signed-distance (+ future material)
function wrapper. This is the compiled layer's atomic unit — every
primitive, op, transform, and sweep in this package takes and returns a
`Field`. Operator/method overloads exist purely for ergonomics; they
delegate to the free functions in `ops.py`/`transform.py` (imported lazily
inside the methods to avoid a circular import at module load time).
"""

from __future__ import annotations

from typing import Callable, Optional

import jax.numpy as jnp


class Field:
    """Wraps a pure function `(..., 3) points -> (...) signed distance`.

    `provenance` names the FeatureNode (see `softcad.tree`) that produced
    this field, if any — set by the tree layer via `with_provenance`, and
    left `None` for fields built directly through this module's functional
    API (as in the M0 demo, which doesn't go through a `Document`).
    """

    def __init__(self, fn: Callable[[jnp.ndarray], jnp.ndarray], provenance: Optional[str] = None):
        self.fn = fn
        self.provenance = provenance

    def __call__(self, points) -> jnp.ndarray:
        return self.fn(jnp.asarray(points, dtype=jnp.float32))

    def with_provenance(self, node_id: str) -> "Field":
        return Field(self.fn, provenance=node_id)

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
