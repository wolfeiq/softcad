"""Primitive signed-distance fields: box, sphere, cylinder, cone, torus,
half_space. `sketch_profile` (lifting a 2D `Sketch` into 3D) lives on
`Sketch` itself in `sketch/profile.py` plus `sweep.extrude`/`sweep.revolve`,
since it needs a 2D profile as input rather than being a bare primitive.

All fields follow the standard SDF sign convention: negative inside,
positive outside, zero on the boundary.
"""

from __future__ import annotations

import jax.numpy as jnp

from ..hydrostatics import box_model, halfspace_model
from .core import Field
from .domain import radial_box

_AXES = {"x": 0, "y": 1, "z": 2}


def box(size, center=(0.0, 0.0, 0.0)) -> Field:
    size = jnp.array(size, dtype=jnp.float32, copy=True)
    center = jnp.array(center, dtype=jnp.float32, copy=True)
    half = size / 2.0

    def fn(p):
        q = jnp.abs(p - center) - half
        outside = jnp.linalg.norm(jnp.maximum(q, 0.0), axis=-1)
        inside = jnp.minimum(jnp.max(q, axis=-1), 0.0)
        return outside + inside

    return Field(fn, hydrostatic_model=box_model(size, center), authored_domain=radial_box(center, half))


def sphere(radius, center=(0.0, 0.0, 0.0)) -> Field:
    # Copy concrete coefficients so mutable NumPy inputs cannot change the
    # evaluator after its domain was recorded. JAX tracers remain traceable.
    radius = jnp.array(radius, copy=True)
    center = jnp.array(center, dtype=jnp.float32, copy=True)

    def fn(p):
        return jnp.linalg.norm(p - center, axis=-1) - radius

    return Field(fn, authored_domain=radial_box(center, radius))


def cylinder(radius, height, center=(0.0, 0.0, 0.0), axis="z") -> Field:
    radius, height = jnp.array(radius, copy=True), jnp.array(height, copy=True)
    center = jnp.array(center, dtype=jnp.float32, copy=True)
    axis_idx = _AXES[axis]
    other_idx = [i for i in range(3) if i != axis_idx]

    def fn(p):
        rel = p - center
        radial = jnp.linalg.norm(rel[..., other_idx], axis=-1)
        d_radial = radial - radius
        d_axial = jnp.abs(rel[..., axis_idx]) - height / 2.0
        outside = jnp.sqrt(jnp.maximum(d_radial, 0.0) ** 2 + jnp.maximum(d_axial, 0.0) ** 2)
        inside = jnp.minimum(jnp.maximum(d_radial, d_axial), 0.0)
        return outside + inside

    extents = [radius, radius, radius]
    extents[axis_idx] = height / 2.0
    return Field(fn, authored_domain=radial_box(center, extents))


def cone(radius, height, center=(0.0, 0.0, 0.0), axis="z") -> Field:
    """Cone with its base (given `radius`) at `-height/2` along `axis`,
    tapering to a point at `+height/2`. Not an exact SDF off-axis (radial
    excess is measured at-height, not perpendicular to the slanted wall) —
    the zero level set is still correct, which is all marching cubes needs.
    """
    radius, height = jnp.array(radius, copy=True), jnp.array(height, copy=True)
    center = jnp.array(center, dtype=jnp.float32, copy=True)
    axis_idx = _AXES[axis]
    other_idx = [i for i in range(3) if i != axis_idx]
    half_h = height / 2.0

    def fn(p):
        rel = p - center
        h = rel[..., axis_idx]
        r = jnp.linalg.norm(rel[..., other_idx], axis=-1)
        u = jnp.clip((h + half_h) / height, 0.0, 1.0)
        r_at_h = radius * (1.0 - u)
        d_radial = r - r_at_h
        d_axial = jnp.abs(h) - half_h
        outside = jnp.sqrt(jnp.maximum(d_radial, 0.0) ** 2 + jnp.maximum(d_axial, 0.0) ** 2)
        inside = jnp.minimum(jnp.maximum(d_radial, d_axial), 0.0)
        return outside + inside

    # Although this cone is not a metric SDF, phi<=t implies both
    # radial<=radius+t and |height-coordinate|<=half_h+t.
    extents = [radius, radius, radius]
    extents[axis_idx] = half_h
    return Field(fn, authored_domain=radial_box(center, extents))


def torus(major_radius, minor_radius, center=(0.0, 0.0, 0.0), axis="z") -> Field:
    major_radius, minor_radius = jnp.array(major_radius, copy=True), jnp.array(minor_radius, copy=True)
    center = jnp.array(center, dtype=jnp.float32, copy=True)
    axis_idx = _AXES[axis]
    other_idx = [i for i in range(3) if i != axis_idx]

    def fn(p):
        rel = p - center
        r_planar = jnp.linalg.norm(rel[..., other_idx], axis=-1)
        q = jnp.stack([r_planar - major_radius, rel[..., axis_idx]], axis=-1)
        return jnp.linalg.norm(q, axis=-1) - minor_radius

    extents = [major_radius + minor_radius] * 3
    extents[axis_idx] = minor_radius
    return Field(fn, authored_domain=radial_box(center, extents))


def half_space(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0)) -> Field:
    """Everything on the `-normal` side of the plane through `point` is
    inside (negative); a `box`-free way to clip/cap other fields."""
    point = jnp.asarray(point, dtype=jnp.float32)
    normal = jnp.asarray(normal, dtype=jnp.float32)
    normal = normal / jnp.linalg.norm(normal)

    def fn(p):
        return jnp.sum((p - point) * normal, axis=-1)

    return Field(fn, hydrostatic_model=halfspace_model(point, normal))
