"""Saved inputs for nominal fabrication checks, not a manufacturing recipe."""

from __future__ import annotations

import math

import numpy as np


SCHEMA_VERSION = 1
DRAFT_RESOLUTION_MIN = 8
DRAFT_RESOLUTION_MAX = 64


def default_fabrication_settings() -> dict:
    """Suggested inputs only; a legacy document does not acquire them silently."""
    return {"schema_version": SCHEMA_VERSION, "draft": {
        "axis": "z", "position_mm": 0.0, "required_degrees": 1.0,
        "resolution": 32, "bounds_mm": None,
    }}


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{label} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _coordinate(value, label):
    result = _number(value, label)
    limits = np.finfo(np.float32)
    if result and not float(limits.tiny) <= abs(result) <= float(limits.max):
        raise ValueError(f"{label} must be zero or within the normal float32 coordinate range in mm")
    return result


def validate_fabrication_settings(value) -> dict:
    """Strict, detached saved configuration; never discard unknown settings."""
    if not isinstance(value, dict) or set(value) != {"schema_version", "draft"}:
        raise ValueError("fabrication settings require schema_version and draft")
    if type(value["schema_version"]) is not int or value["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported fabrication settings schema; this version supports 1")
    draft = value["draft"]
    if not isinstance(draft, dict) or set(draft) != {
            "axis", "position_mm", "required_degrees", "resolution", "bounds_mm"}:
        raise ValueError("draft settings require axis, position_mm, required_degrees, resolution and bounds_mm")
    if draft["axis"] not in ("x", "y", "z"):
        raise ValueError("draft parting axis must be x, y or z")
    position = _coordinate(draft["position_mm"], "parting position")
    degrees = _number(draft["required_degrees"], "requested draft angle")
    if not 0 <= degrees <= 90:
        raise ValueError("requested draft angle must be between 0 and 90 degrees")
    resolution = draft["resolution"]
    if type(resolution) is not int or not DRAFT_RESOLUTION_MIN <= resolution <= DRAFT_RESOLUTION_MAX:
        raise ValueError(f"draft sampling resolution must be an integer from {DRAFT_RESOLUTION_MIN} "
                         f"to {DRAFT_RESOLUTION_MAX}; this is an interactive work limit")
    bounds = draft["bounds_mm"]
    if bounds is not None:
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or any(not isinstance(row, (list, tuple)) or len(row) != 3 for row in bounds)):
            raise ValueError("draft bounds_mm must be null for automatic bounds or [lower_xyz, upper_xyz] in mm")
        bounds = [[_coordinate(component, "draft bound") for component in row] for row in bounds]
        lo, hi = np.asarray(bounds, dtype=np.float32)
        if not np.all(hi > lo):
            raise ValueError("draft bounds must have a strictly increasing, float32-resolvable range on every axis")
    return {"schema_version": SCHEMA_VERSION, "draft": {
        "axis": draft["axis"], "position_mm": position, "required_degrees": degrees,
        "resolution": resolution, "bounds_mm": bounds,
    }}
