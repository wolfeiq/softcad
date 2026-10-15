"""Rigid transforms (translate/rotate/scale) and the soft-robotics-specific
domain warps (bend/twist/taper) — coordinate-space remaps applied *before*
evaluating the child field, so they're free previews with no extra solve.

Each is a domain remap plus (for the non-isometric ones) a distance rescale.
Material follows the same remap, so a twisted or tapered part's material
grading twists and tapers with the geometry rather than staying stuck to
world axes.
"""

from __future__ import annotations

from typing import Callable, Optional

import jax.numpy as jnp
import numpy as np

from ..hydrostatics import transform_model
from ..materials.field import warp
from .core import Field
from .domain import concrete, affine_domain, inverse_remap_domain

_AXES = {"x": 0, "y": 1, "z": 2}


def _remapped(
    field: Field,
    remap: Callable[[jnp.ndarray], jnp.ndarray],
    distance_scale: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None,
    *,
    hydrostatic_model=None,
    authored_domain=None,
) -> Field:
    material = warp(field.material, remap) if field.material is not None else None
    # See `ops._warped`: remaps index with `p.at[...]`, which is JAX-only, and
    # `conforming_tetmesh` samples on a numpy grid. Coerce once here.
    if distance_scale is None:
        return Field(lambda p: field(remap(jnp.asarray(p))), material=material,
                     hydrostatic_model=hydrostatic_model, hydrostatic_dependencies=(field,),
                     authored_domain=authored_domain, domain_dependencies=(field,))
    return Field(lambda p: field(remap(jnp.asarray(p))) * distance_scale(jnp.asarray(p)),
                 material=material, hydrostatic_model=hydrostatic_model,
                 hydrostatic_dependencies=(field,), authored_domain=authored_domain,
                 domain_dependencies=(field,))


def translate(field: Field, offset) -> Field:
    offset = jnp.array(offset, dtype=jnp.float32, copy=True)
    model = transform_model(field.hydrostatic_model, np.eye(3), -offset)
    return _remapped(field, lambda p: p - offset, hydrostatic_model=model,
                     authored_domain=affine_domain(field.authored_domain, np.eye(3), offset))


def scale(field: Field, factor) -> Field:
    """Uniform or per-axis scale. Non-uniform scale doesn't preserve exact
    distance metric — fine for meshing, not exact for downstream offset/shell
    ops applied after it."""
    factor = jnp.array(factor, dtype=jnp.float32, copy=True)
    conservative = factor if factor.ndim == 0 else jnp.min(factor)
    model = None
    if field.hydrostatic_model is not None:
        try:
            values = np.broadcast_to(np.asarray(factor, dtype=np.float64), (3,))
            # The existing negative-factor field flips its inside sign through
            # conservative; it is not a reflected solid. Do not bless it here.
            if np.isfinite(values).all() and np.all(values > 0):
                model = transform_model(field.hydrostatic_model, np.diag(1 / values), np.zeros(3))
        except (TypeError, ValueError):
            pass
    values = concrete(factor, (3,))
    domain = (affine_domain(field.authored_domain, np.diag(values), value_scale=np.min(values))
              if values is not None and np.all(values > 0) else None)
    return _remapped(field, lambda p: p / factor, lambda p: conservative,
                     hydrostatic_model=model, authored_domain=domain)


def rotate(field: Field, axis: str, angle_deg: float, center=(0.0, 0.0, 0.0)) -> Field:
    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]
    theta = jnp.deg2rad(angle_deg)
    center = jnp.array(center, dtype=jnp.float32, copy=True)
    cos, sin = jnp.cos(-theta), jnp.sin(-theta)

    def remap(p):
        rel = p - center
        x0 = rel[..., i0] * cos - rel[..., i1] * sin
        x1 = rel[..., i0] * sin + rel[..., i1] * cos
        return rel.at[..., i0].set(x0).at[..., i1].set(x1) + center

    model, domain = None, None
    constants = concrete((cos, sin))
    location = concrete(center, (3,))
    if constants is not None and location is not None:
        matrix = np.eye(3)
        matrix[i0, i0] = matrix[i1, i1] = constants[0]
        matrix[i0, i1], matrix[i1, i0] = -constants[1], constants[1]
        domain = inverse_remap_domain(field.authored_domain, matrix, location)
        if field.hydrostatic_model is not None:
            model = transform_model(field.hydrostatic_model, matrix, location - matrix @ location)
    return _remapped(field, remap, hydrostatic_model=model, authored_domain=domain)


def twist(field: Field, rate: float, axis: str = "z") -> Field:
    """Twist about `axis` at `rate` radians per unit length along it."""
    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]

    def remap(p):
        t = p[..., axis_idx] * rate
        cos, sin = jnp.cos(-t), jnp.sin(-t)
        x0 = p[..., i0] * cos - p[..., i1] * sin
        x1 = p[..., i0] * sin + p[..., i1] * cos
        return p.at[..., i0].set(x0).at[..., i1].set(x1)

    return _remapped(field, remap)


def bend(field: Field, k: float, axis: str = "x", bend_toward: str = "y") -> Field:
    """Constant-curvature bend (Quilez `opBend`): motion along `axis` maps
    onto a circular arc curving toward `bend_toward`, curvature `k` (1/radius)."""
    axis_idx = _AXES[axis]
    bend_idx = _AXES[bend_toward]

    def remap(p):
        a = p[..., axis_idx]
        b = p[..., bend_idx]
        cos, sin = jnp.cos(k * a), jnp.sin(k * a)
        new_a = cos * a - sin * b
        new_b = sin * a + cos * b
        return p.at[..., axis_idx].set(new_a).at[..., bend_idx].set(new_b)

    return _remapped(field, remap)


def taper(field: Field, axis: str = "z", start: float = 0.0, end: float = 1.0, angle_deg: float = 0.0) -> Field:
    """Scale the field toward the `axis` line as position moves from
    `start` to `end` — the domain-warp analogue of `sweep.extrude`'s
    `taper_angle` (see its docstring for why this is scale-based rather
    than a per-wall draft offset). `angle_deg` maps to the fraction of
    size lost by `end` via `sin(angle)`, bounded in [0, 1]."""
    axis_idx = _AXES[axis]
    i0, i1 = [i for i in range(3) if i != axis_idx]
    shrink = jnp.sin(jnp.deg2rad(angle_deg))

    def _scale_at(p):
        u = jnp.clip((p[..., axis_idx] - start) / (end - start), 0.0, 1.0)
        return jnp.maximum(1.0 - shrink * u, 1e-4)

    def remap(p):
        s = _scale_at(p)
        return p.at[..., i0].set(p[..., i0] / s).at[..., i1].set(p[..., i1] / s)

    return _remapped(field, remap, _scale_at)
