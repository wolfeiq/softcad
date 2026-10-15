"""Conservative domains of supported authored sublevel sets.

These envelopes describe the authored formulas, not an SDF metric, mesh
resolution, hydrostatic accuracy or a bound on accumulated evaluator roundoff.
Unknown callable geometry has no such contract. Negative requested levels may
use the level-zero enclosure, which is conservative rather than tight.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def concrete(value, shape=None):
    """Copy finite concrete parameters; traced values leave the contract unset."""
    try:
        array = np.array(value, dtype=np.float64, copy=True)
        if shape is not None:
            array = np.broadcast_to(array, shape).copy()
        if not np.isfinite(array).all():
            return None
        array.setflags(write=False)
        return array
    except (TypeError, ValueError, OverflowError):
        return None


@dataclass(frozen=True)
class GeometryDomain:
    _enclose: Callable

    def bounds(self, level=0.0):
        level = concrete(level)
        if level is None or level.shape != ():
            return None
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                result = concrete(self._enclose(max(float(level), 0.0)), (2, 3))
            if result is None or np.any(result[0] > result[1]):
                return None
            return tuple(tuple(float(component) for component in row) for row in result)
        except (TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
            return None


def radial_box(center, half_extents):
    """Each coordinate of phi<=t is within center +/- (half_extents+t)."""
    center, half = concrete(center, (3,)), concrete(half_extents, (3,))
    if center is None or half is None or np.any(half <= 0):
        return None
    return GeometryDomain(lambda level: (center - half - level, center + half + level))


def union_domains(domains, enlargement=0.0):
    domains = tuple(domains)
    amount = concrete(enlargement)
    if not domains or any(domain is None for domain in domains) or amount is None or amount.shape != ():
        return None
    amount = max(float(amount), 0.0)
    def enclose(level):
        bounds = [domain.bounds(level + amount) for domain in domains]
        if any(bound is None for bound in bounds):
            return None
        array = np.asarray(bounds)
        return array[:, 0].min(axis=0), array[:, 1].max(axis=0)
    return GeometryDomain(enclose)


def intersection_domains(domains):
    """Any bounded operand bounds an intersection, even with unknown peers."""
    domains = tuple(domain for domain in domains if domain is not None)
    if not domains:
        return None
    def enclose(level):
        bounds = [domain.bounds(level) for domain in domains]
        if any(bound is None for bound in bounds):
            return None
        array = np.asarray(bounds)
        lo, hi = array[:, 0].max(axis=0), array[:, 1].min(axis=0)
        # Empty intersections still have a finite enclosure. Keeping one
        # operand avoids inventing a degenerate meshing grid for no surface.
        return bounds[0] if np.any(lo > hi) else (lo, hi)
    return GeometryDomain(enclose)


def shifted_level(domain, shift):
    amount = concrete(shift)
    if domain is None or amount is None or amount.shape != ():
        return None
    return GeometryDomain(lambda level: domain.bounds(level + float(amount)))


def affine_domain(domain, matrix, translation=(0, 0, 0), value_scale=1.0):
    """Push child coordinates through matrix*x+translation; phi scales positively."""
    matrix, translation = concrete(matrix, (3, 3)), concrete(translation, (3,))
    factor = concrete(value_scale)
    if (domain is None or matrix is None or translation is None or factor is None
            or factor.shape != () or float(factor) <= 0):
        return None
    def enclose(level):
        bounds = domain.bounds(level / float(factor))
        if bounds is None:
            return None
        lo, hi = np.asarray(bounds)
        positive, negative = np.maximum(matrix, 0), np.minimum(matrix, 0)
        return (positive @ lo + negative @ hi + translation,
                positive @ hi + negative @ lo + translation)
    return GeometryDomain(enclose)


def inverse_remap_domain(domain, matrix, center=(0, 0, 0)):
    """Invert the actual stored coordinate-remap matrix (not an ideal angle)."""
    matrix, center = concrete(matrix, (3, 3)), concrete(center, (3,))
    if domain is None or matrix is None or center is None:
        return None
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None
    return affine_domain(domain, inverse, center - inverse @ center)


def translated_copies(domain, offsets):
    offsets = concrete(offsets)
    if domain is None or offsets is None or offsets.ndim != 2 or offsets.shape[1] != 3 or not len(offsets):
        return None
    low, high = offsets.min(axis=0), offsets.max(axis=0)
    def enclose(level):
        bounds = domain.bounds(level)
        return None if bounds is None else (np.asarray(bounds[0]) + low, np.asarray(bounds[1]) + high)
    return GeometryDomain(enclose)


def rotated_copies(domain, cosines, sines, center, axis):
    cosines, sines, center = concrete(cosines), concrete(sines), concrete(center, (3,))
    if (domain is None or cosines is None or sines is None or center is None
            or cosines.ndim != 1 or cosines.shape != sines.shape or not len(cosines)):
        return None
    i0, i1 = [index for index in range(3) if index != axis]
    matrices = np.broadcast_to(np.eye(3), (len(cosines), 3, 3)).copy()
    matrices[:, i0, i0] = matrices[:, i1, i1] = cosines
    matrices[:, i0, i1], matrices[:, i1, i0] = -sines, sines
    try:
        inverse = np.linalg.inv(matrices)
    except np.linalg.LinAlgError:
        return None
    shift = center - np.einsum("nij,j->ni", inverse, center)
    def enclose(level):
        bounds = domain.bounds(level)
        if bounds is None:
            return None
        lo, hi = np.asarray(bounds)
        positive, negative = np.maximum(inverse, 0), np.minimum(inverse, 0)
        lows = np.einsum("nij,j->ni", positive, lo) + np.einsum("nij,j->ni", negative, hi) + shift
        highs = np.einsum("nij,j->ni", positive, hi) + np.einsum("nij,j->ni", negative, lo) + shift
        return lows.min(axis=0), highs.max(axis=0)
    return GeometryDomain(enclose)


def symmetric_domain(domain, axis):
    if domain is None:
        return None
    def enclose(level):
        bounds = domain.bounds(level)
        if bounds is None:
            return None
        lo, hi = np.array(bounds)
        extent = max(abs(lo[axis]), abs(hi[axis]))
        lo[axis], hi[axis] = -extent, extent
        return lo, hi
    return GeometryDomain(enclose)


def outward_bounds(bounds, padding=0.0):
    """Round endpoints outward to float32 and take one further outward step.

    This numerical meshing margin is not a total evaluator error bound.
    Padding is a geometric sampling margin, independent of the domain proof.
    """
    value, padding = concrete(bounds, (2, 3)), concrete(padding)
    if value is None or padding is None or padding.shape != () or float(padding) < 0:
        return None
    value = value + np.array([-1., 1.])[:, None] * float(padding)
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = value.astype(np.float32)
        lower = np.where(rounded[0].astype(float) > value[0],
                         np.nextafter(rounded[0], np.float32(-np.inf)), rounded[0])
        upper = np.where(rounded[1].astype(float) < value[1],
                         np.nextafter(rounded[1], np.float32(np.inf)), rounded[1])
        lower = np.nextafter(lower, np.float32(-np.inf))
        upper = np.nextafter(upper, np.float32(np.inf))
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(upper <= lower):
        return None
    return tuple(float(x) for x in lower), tuple(float(x) for x in upper)
