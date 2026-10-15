"""M0 meshing: evaluate a `Field` on a regular grid, extract a surface with
`skimage.measure.marching_cubes`. Dual contouring (sharp-feature-preserving,
libfive's approach) replaces this for interactive preview once perf
matters — see `dual_contour.py` (lands M1)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import trimesh
from skimage import measure

from ..fields.domain import outward_bounds


def marching_cubes(field, bounds=None, resolution=(64, 64, 64), padding=2.0):
    """Mesh `field`'s zero level set. `bounds` is
    `((xmin, ymin, zmin), (xmax, ymax, zmax))`; if omitted, it's
    obtained from a supported authored geometry domain plus padding.
    Generic fields fall back to a coarse sampled estimate, which can miss
    disconnected or thin features; pass explicit bounds when known."""
    if bounds is None:
        bounds = _auto_bounds(field, padding=padding)
    (xmin, ymin, zmin), (xmax, ymax, zmax) = bounds
    nx, ny, nz = resolution

    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    zs = np.linspace(zmin, zmax, nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = jnp.stack([jnp.asarray(X), jnp.asarray(Y), jnp.asarray(Z)], axis=-1)

    values = np.array(jax.jit(field.__call__)(pts))  # copy: skimage needs a writable buffer
    if values.min() > 0 or values.max() < 0:
        raise ValueError("field does not cross zero within `bounds` — nothing to mesh")

    spacing = (
        (xmax - xmin) / (nx - 1),
        (ymax - ymin) / (ny - 1),
        (zmax - zmin) / (nz - 1),
    )
    verts, faces, normals, _ = measure.marching_cubes(values, level=0.0, spacing=spacing)
    verts += np.array([xmin, ymin, zmin])
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals, process=False)


def _auto_bounds(field, coarse_res: int = 48, padding: float = 2.0, initial_radius: float = 4.0, max_radius: float = 1e5):
    """Use the supported authored domain, otherwise a sampled search heuristic.

    A domain encloses every authored component before any grid is sampled.
    It does not guarantee that the requested grid resolves those components.
    For unknown fields, an observed island clear of the search shell cannot
    prove that distant or sub-grid features are absent. The legacy fallback
    therefore remains an estimate, not a global geometry enclosure.
    """
    domain = field.sublevel_bounds() if hasattr(field, "sublevel_bounds") else None
    if domain is not None:
        bounds = outward_bounds(domain, padding=padding)
        if bounds is None:
            raise ValueError("authored bounds cannot form a finite float32 sampling grid; rescale the design or pass explicit bounds")
        return bounds
    radius = initial_radius
    while radius <= max_radius:
        xs = np.linspace(-radius, radius, coarse_res)
        X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
        pts = jnp.stack([jnp.asarray(X), jnp.asarray(Y), jnp.asarray(Z)], axis=-1)
        values = np.array(field(pts))
        inside = values < 0
        if inside.any():
            idx = np.argwhere(inside)
            lo, hi = idx.min(axis=0), idx.max(axis=0)
            touches_boundary = (lo <= 1).any() or (hi >= coarse_res - 2).any()
            if not touches_boundary:
                spacing = xs[1] - xs[0]
                margin = max(padding, spacing)  # cover this pass's own quantization error
                coords = np.stack([X, Y, Z], axis=-1)
                lo_pt = coords[tuple(lo)] - margin
                hi_pt = coords[tuple(hi)] + margin
                return tuple(lo_pt), tuple(hi_pt)
        radius *= 2.0
    raise ValueError(
        "could not auto-detect bounds: field never settles inside a bounded region "
        f"up to radius {max_radius}; pass `bounds` explicitly"
    )
