"""Hydrostatics of an explicitly authored, convex polyhedral solid.

This optional path integrates the declared polyhedron, rather than inferring
geometry or accuracy from field samples. Polygon clipping and tetrahedral
moments have no spatial quadrature error for that representation; evaluation
still uses floating-point arithmetic. Numerical qualification is conditional
on this geometric model, uniform authored density, and rigid-body hydrostatics.
It is not an error bound for a manufactured body or a capsize prediction.

Only constructors and operations with a known geometric meaning carry this
metadata. General fields, curved surfaces, cavities and unions retain the
sampled path. A convex hull of their samples is never substituted for them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np

Point = Tuple[float, float, float]
Face = Tuple[Point, ...]


@dataclass(frozen=True)
class ConvexPolyhedron:
    """Outward-oriented polygon faces, in authored millimetre coordinates."""

    faces: Tuple[Face, ...]


@dataclass(frozen=True)
class Halfspace:
    """The unbounded region normal . point <= offset_mm; normal is unit."""

    normal: Point
    offset_mm: float


HydrostaticModel = Union[ConvexPolyhedron, Halfspace]


@dataclass(frozen=True)
class PolyhedralHydrostatics:
    floats: bool
    numerically_qualified: bool
    reason: str
    volume_mm3: float
    mass_g: float
    centre_of_mass_mm: Point
    waterline_mm: Optional[float]
    submerged_mm3: Optional[float]
    centre_of_buoyancy_mm: Optional[Point]
    waterplane_area_mm2: Optional[float]
    i_min_mm4: Optional[float]
    i_max_mm4: Optional[float]
    weak_axis: Optional[Point]
    gm_mm: Optional[float]
    horizontal_offset_mm: Optional[float]
    root_bracket_mm: Optional[Tuple[float, float]]
    root_residual_mm3: Optional[float]
    up: Point
    model_kind: str = "convex_polyhedron"
    assumptions: Tuple[str, ...] = (
        "The declared convex polyhedron is the complete solid; no hidden cavities or disconnected geometry.",
        "Density is spatially uniform and comes from authored material provenance.",
        "Float64 clipping and polynomial moments describe the authored geometry, not manufacturing error.",
        "Rigid-body, still-water, small-angle hydrostatics at the drawn attitude; GM alone does not establish equilibrium or capsize resistance.",
    )


def _point(value) -> Point:
    return tuple(float(x) for x in value)


def _freeze(faces) -> ConvexPolyhedron:
    return ConvexPolyhedron(tuple(tuple(_point(p) for p in face) for face in faces))


def box_model(size, center) -> Optional[ConvexPolyhedron]:
    """Metadata for the exact box parameters used by the field constructor.

    Traced parameters cannot supply static geometry; failing to attach optional
    metadata must not change the existing differentiable field computation.
    """
    try:
        size = np.asarray(size, dtype=np.float64)
        center = np.asarray(center, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if (size.shape != (3,) or center.shape != (3,) or
            not np.isfinite(size).all() or not np.isfinite(center).all() or
            np.any(size <= 0)):
        return None
    lo, hi = center - size / 2, center + size / 2
    x, y, z = lo
    X, Y, Z = hi
    return _freeze([
        [(x, y, z), (x, y, Z), (x, Y, Z), (x, Y, z)],
        [(X, y, z), (X, Y, z), (X, Y, Z), (X, y, Z)],
        [(x, y, z), (X, y, z), (X, y, Z), (x, y, Z)],
        [(x, Y, z), (x, Y, Z), (X, Y, Z), (X, Y, z)],
        [(x, y, z), (x, Y, z), (X, Y, z), (X, y, z)],
        [(x, y, Z), (X, y, Z), (X, Y, Z), (x, Y, Z)],
    ])


def halfspace_model(point, normal) -> Optional[Halfspace]:
    try:
        point = np.asarray(point, dtype=np.float64)
        normal = np.asarray(normal, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if (point.shape != (3,) or normal.shape != (3,) or
            not np.isfinite(point).all() or not np.isfinite(normal).all()):
        return None
    norm = float(np.linalg.norm(normal))
    if norm == 0 or not np.isfinite(norm):
        return None
    normal = normal / norm
    return Halfspace(_point(normal), float(normal @ point))


def transform_model(model, inverse_matrix, inverse_offset):
    """Carry geometry through the SAME affine inverse map as the field.

    In particular, rotation's existing axis convention and float32 transform
    coefficients are retained; a separately reconstructed textbook rotation
    would describe a different field for the y axis.
    """
    if model is None:
        return None
    try:
        matrix = np.asarray(inverse_matrix, dtype=np.float64)
        offset = np.asarray(inverse_offset, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if (matrix.shape != (3, 3) or offset.shape != (3,) or
            not np.isfinite(matrix).all() or not np.isfinite(offset).all()):
        return None
    try:
        forward = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(forward).all():
        return None
    if isinstance(model, Halfspace):
        normal = matrix.T @ np.asarray(model.normal)
        norm = float(np.linalg.norm(normal))
        if norm == 0 or not np.isfinite(norm):
            return None
        return Halfspace(_point(normal / norm),
                         float((model.offset_mm - np.asarray(model.normal) @ offset) / norm))
    if not isinstance(model, ConvexPolyhedron):
        return None
    faces = [(np.asarray(face) - offset) @ forward.T for face in model.faces]
    if np.linalg.det(forward) < 0:
        faces = [face[::-1] for face in faces]
    return _freeze(faces)


def _basis(normal):
    seed = np.eye(3)[int(np.argmin(np.abs(normal)))]
    u = seed - (seed @ normal) * normal
    u /= np.linalg.norm(u)
    return u, np.cross(normal, u)


def _length_tolerance(points):
    # A roundoff-scale geometric consistency check, not a physical resolution
    # or a user-facing error bound. Translation is removed by callers first.
    scale = float(np.max(np.ptp(points, axis=0)))
    return 128 * np.finfo(float).eps * scale


def _unique(points, tolerance):
    unique = []
    for point in points:
        if not any(np.linalg.norm(point - other) <= tolerance for other in unique):
            unique.append(point)
    return unique


def _clean(face, tolerance):
    result = []
    for point in face:
        if not result or np.linalg.norm(point - result[-1]) > tolerance:
            result.append(point)
    if len(result) > 1 and np.linalg.norm(result[0] - result[-1]) <= tolerance:
        result.pop()
    return np.asarray(result) if len(result) >= 3 else None


def _clip(faces, normal, height, tolerance):
    """Clip an oriented convex boundary and return it plus its cap polygon."""
    vertices = np.concatenate(faces)
    signed = vertices @ normal - height
    if np.all(signed <= 0):
        return faces, None
    if np.all(signed >= 0):
        return [], None
    clipped, cuts = [], []
    for face in faces:
        output = []
        previous = face[-1]
        s_previous = float(previous @ normal - height)
        for current in face:
            s_current = float(current @ normal - height)
            if (s_current <= 0) != (s_previous <= 0):
                crossing = previous + (s_previous / (s_previous - s_current)) * (current - previous)
                crossing = crossing - (crossing @ normal - height) * normal
                output.append(crossing)
                cuts.append(crossing)
            if s_current <= 0:
                output.append(current)
                if s_current == 0:
                    cuts.append(current)
            previous, s_previous = current, s_current
        polygon = _clean(output, tolerance)
        if polygon is not None:
            clipped.append(polygon)
    cap_points = _unique(cuts, tolerance)
    if len(cap_points) < 3:
        return [], None
    cap = np.asarray(cap_points)
    centre = cap.mean(axis=0)
    u, v = _basis(normal)
    relative = cap - centre
    order = np.argsort(np.arctan2(relative @ v, relative @ u))
    cap = cap[order]
    clipped.append(cap)
    return clipped, cap


def _face_normal(face):
    # Relative coordinates avoid cancellation when a small face is far from
    # the chosen local origin.
    relative = face - face[0]
    return np.cross(relative, np.roll(relative, -1, axis=0)).sum(axis=0)


def intersect_models(a, b):
    """Only explicit convex intersection is closed under this model contract."""
    if isinstance(a, Halfspace) and isinstance(b, ConvexPolyhedron):
        a, b = b, a
    if not isinstance(a, ConvexPolyhedron) or not isinstance(b, (Halfspace, ConvexPolyhedron)):
        return None
    faces = [np.asarray(face, dtype=np.float64) for face in a.faces]
    origin = np.concatenate(faces).mean(axis=0)
    faces = [face - origin for face in faces]
    tolerance = _length_tolerance(np.concatenate(faces))
    if isinstance(b, Halfspace):
        planes = [(np.asarray(b.normal), b.offset_mm - np.asarray(b.normal) @ origin)]
    else:
        planes = []
        for face in b.faces:
            local = np.asarray(face) - origin
            normal = _face_normal(local)
            norm = float(np.linalg.norm(normal))
            if norm == 0 or not np.isfinite(norm):
                return None
            normal /= norm
            planes.append((normal, float(normal @ local[0])))
    for normal, height in planes:
        faces, _ = _clip(faces, normal, height, tolerance)
        if not faces:
            return None
    return _freeze([face + origin for face in faces])


def _validated_local_faces(model):
    """Check finite, closed, outward, planar, convex full-dimensional data."""
    if not isinstance(model, ConvexPolyhedron) or len(model.faces) < 4:
        return None
    faces = [np.asarray(face, dtype=np.float64) for face in model.faces]
    if any(face.ndim != 2 or face.shape[1] != 3 or len(face) < 3 or
           not np.isfinite(face).all() for face in faces):
        return None
    vertices = np.concatenate(faces)
    origin = vertices.mean(axis=0)
    faces = [face - origin for face in faces]
    vertices = np.concatenate(faces)
    tolerance = _length_tolerance(vertices)
    if tolerance <= 0 or not np.isfinite(tolerance):
        return None
    unique = _unique(vertices, tolerance)
    edges = {}
    for face in faces:
        normal = _face_normal(face)
        norm = float(np.linalg.norm(normal))
        if norm == 0 or not np.isfinite(norm):
            return None
        normal /= norm
        height = float(normal @ face[0])
        if (np.max(np.abs(face @ normal - height)) > tolerance or
                np.max(vertices @ normal - height) > tolerance):
            return None
        indices = [next(i for i, point in enumerate(unique)
                        if np.linalg.norm(vertex - point) <= tolerance) for vertex in face]
        for first, second in zip(indices, indices[1:] + indices[:1]):
            if first == second:
                return None
            edges[(first, second)] = edges.get((first, second), 0) + 1
    if any(count != 1 or edges.get((second, first)) != 1
           for (first, second), count in edges.items()):
        return None
    return faces, origin, tolerance


def _volume_centroid(faces):
    if not faces:
        return 0.0, None
    reference = np.concatenate(faces).mean(axis=0)
    volumes, moments = [], []
    for face in faces:
        first = face[0] - reference
        for i in range(1, len(face) - 1):
            second, third = face[i] - reference, face[i + 1] - reference
            volume = float(first @ np.cross(second, third)) / 6.0
            volumes.append(volume)
            moments.append(volume * (first + second + third) / 4.0)
    volume = float(np.sum(volumes))
    if volume <= 0 or not np.isfinite(volume):
        return volume, None
    centroid = reference + np.sum(moments, axis=0) / volume
    return volume, centroid


def _section_moments(polygon, axis):
    if polygon is None or len(polygon) < 3:
        return None
    reference = polygon.mean(axis=0)
    u, v = _basis(axis)
    xy = np.column_stack(((polygon - reference) @ u, (polygon - reference) @ v))
    following = np.roll(xy, -1, axis=0)
    x, y = xy.T
    X, Y = following.T
    cross = x * Y - X * y
    area = float(cross.sum() / 2)
    if area <= 0 or not np.isfinite(area):
        return None
    cx = float(((x + X) * cross).sum() / (6 * area))
    cy = float(((y + Y) * cross).sum() / (6 * area))
    xx = float(((y * y + y * Y + Y * Y) * cross).sum() / 12 - area * cy * cy)
    yy = float(((x * x + x * X + X * X) * cross).sum() / 12 - area * cx * cx)
    xy_moment = float(((2 * x * y + x * Y + X * y + 2 * X * Y) * cross).sum() / 24
                      - area * cx * cy)
    tensor = np.array([[xx, -xy_moment], [-xy_moment, yy]])
    if not np.isfinite(tensor).all():
        return None
    values, vectors = np.linalg.eigh(tensor)
    if values[0] <= 0:
        return None
    weak = vectors[:, 0]
    return area, float(values[0]), float(values[1]), weak[0] * u + weak[1] * v


def evaluate_polyhedral_hydrostatics(
    field, water_density_kg_m3: float, up=(0.0, 0.0, 1.0), bounds=None,
) -> Optional[PolyhedralHydrostatics]:
    """Integrate the supported authored solid; return None for unsupported data.

    Missing provenance, a changed function/material, invalid model geometry,
    unresolved floating-point geometry, or clipping bounds that exclude part of
    the known solid cannot earn numerical qualification. Invalid request
    arguments raise ValueError. Both cavity settings are equivalent for this
    supported cavity-free solid; shells deliberately have no such provenance.
    """
    density = float(water_density_kg_m3)
    axis = np.asarray(up, dtype=np.float64)
    if not np.isfinite(density) or density <= 0:
        raise ValueError("water density must be finite and positive")
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.max(np.abs(axis)) == 0:
        raise ValueError("up must be a finite nonzero 3-vector")
    axis = axis / np.max(np.abs(axis))
    axis /= np.linalg.norm(axis)
    checked_bounds = None
    if bounds is not None:
        checked_bounds = np.asarray(bounds, dtype=np.float64)
        if (checked_bounds.shape != (2, 3) or not np.isfinite(checked_bounds).all() or
                np.any(checked_bounds[1] <= checked_bounds[0])):
            raise ValueError("bounds must be two finite ordered 3-vectors")
    model = getattr(field, "hydrostatic_model", None)
    material = getattr(field, "material", None)
    rho = getattr(material, "constant_density_kg_m3", None)
    if rho is None or not np.isfinite(rho) or rho <= 0:
        return None
    local = _validated_local_faces(model)
    if local is None:
        return None
    faces, origin, tolerance = local
    vertices = np.concatenate(faces)
    if checked_bounds is not None:
        authored = vertices + origin
        if (np.any(authored < checked_bounds[0] - tolerance) or
                np.any(authored > checked_bounds[1] + tolerance)):
            return None
    volume, com = _volume_centroid(faces)
    if volume <= 0 or com is None or not np.isfinite(com).all():
        return None
    mass = float(rho * volume * 1e-6)
    common = dict(volume_mm3=volume, mass_g=mass,
                  centre_of_mass_mm=_point(com + origin), up=_point(axis))
    if not np.isfinite(mass) or mass <= 0:
        return None
    required = float((rho / density) * volume)
    if required >= volume:
        return PolyhedralHydrostatics(
            floats=False, numerically_qualified=False,
            reason="The authored solid has no partially submerged equilibrium at these densities.",
            waterline_mm=None, submerged_mm3=None, centre_of_buoyancy_mm=None,
            waterplane_area_mm2=None, i_min_mm4=None, i_max_mm4=None, weak_axis=None,
            gm_mm=None, horizontal_offset_mm=None, root_bracket_mm=None,
            root_residual_mm3=None, **common)
    heights = vertices @ axis
    low, high = float(heights.min()), float(heights.max())
    if high - low <= tolerance or required <= 0:
        return None
    low_volume, high_volume = 0.0, volume
    for _ in range(96):
        middle = low + (high - low) / 2
        if middle == low or middle == high or high - low <= tolerance:
            break
        clipped, _ = _clip(faces, axis, middle, tolerance)
        submerged, _ = _volume_centroid(clipped)
        if not np.isfinite(submerged) or not low_volume <= submerged <= high_volume:
            return None
        if submerged < required:
            low, low_volume = middle, submerged
        else:
            high, high_volume = middle, submerged
    if high - low > tolerance or not low_volume <= required <= high_volume:
        return None
    root = low + (high - low) / 2
    clipped, polygon = _clip(faces, axis, root, tolerance)
    submerged, cob = _volume_centroid(clipped)
    section = _section_moments(polygon, axis)
    if submerged <= 0 or cob is None or section is None:
        return None
    area, i_min, i_max, weak_axis = section
    offset = cob - com
    horizontal = offset - (offset @ axis) * axis
    gm = float(offset @ axis + i_min / submerged)
    if not np.isfinite([submerged, *cob, area, i_min, i_max, gm]).all():
        return None
    origin_height = float(origin @ axis)
    return PolyhedralHydrostatics(
        floats=True, numerically_qualified=True,
        reason="Analytic polygon/tetrahedron moments on the supported authored convex solid; float64 root bracket and residual are reported. Physical accuracy and stability sign near zero are not guaranteed.",
        waterline_mm=root + origin_height, submerged_mm3=submerged,
        centre_of_buoyancy_mm=_point(cob + origin), waterplane_area_mm2=area,
        i_min_mm4=i_min, i_max_mm4=i_max, weak_axis=_point(weak_axis), gm_mm=gm,
        horizontal_offset_mm=float(np.linalg.norm(horizontal)),
        root_bracket_mm=(low + origin_height, high + origin_height),
        root_residual_mm3=float(submerged - required), **common)
