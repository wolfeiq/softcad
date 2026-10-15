"""Saved nominal fabrication inputs; no physical fit or release qualification."""

from __future__ import annotations

import math

import numpy as np


SCHEMA_VERSION = 2
DRAFT_RESOLUTION_MIN = 8
DRAFT_RESOLUTION_MAX = 64
MOLD_RESOLUTION_MIN = 8
MOLD_RESOLUTION_MAX = 96
MOLD_MAX_PINS = 32


def default_fabrication_settings() -> dict:
    """Suggested inputs only; a legacy document does not acquire them silently."""
    return {"schema_version": 1, "draft": {
        "axis": "z", "position_mm": 0.0, "required_degrees": 1.0,
        "resolution": 32, "bounds_mm": None,
    }}


def default_mold_recipe() -> dict:
    """Editable suggestions, without silently adding pins or measured tolerances."""
    return {"axis": "z", "position_mm": 0.0, "wall_mm": 8.0,
            "cavity_offset_mm": 0.2, "resolution": 72, "seat_clearance_mm": 0.15,
            "pins": {"centres_uv_mm": [], "radius_mm": 2.0,
                     "height_mm": 8.0, "clearance_mm": 0.15}}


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


def validate_draft_settings(draft) -> dict:
    """The original draft-check subsection, independent of envelope version."""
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
    return {
        "axis": draft["axis"], "position_mm": position, "required_degrees": degrees,
        "resolution": resolution, "bounds_mm": bounds,
    }


def mold_pin_positions(recipe) -> list:
    """Map saved plane coordinates to XYZ; the normal coordinate is the plane."""
    axis = ("x", "y", "z").index(recipe["axis"])
    plane_axes = [index for index in range(3) if index != axis]
    positions = []
    for uv in recipe["pins"]["centres_uv_mm"]:
        xyz = [0.0, 0.0, 0.0]
        xyz[axis] = recipe["position_mm"]
        xyz[plane_axes[0]], xyz[plane_axes[1]] = uv
        positions.append(xyz)
    return positions


def validate_mold_recipe(value) -> dict:
    """Strict saved inputs and an explicit interactive work budget.

    Representable pin extents prevent immediate overflow/collapse in field
    coordinates. They do not establish adequate sampling, placement or fit.
    """
    if not isinstance(value, dict) or set(value) != {
            "axis", "position_mm", "wall_mm", "cavity_offset_mm", "resolution",
            "seat_clearance_mm", "pins"}:
        raise ValueError("mold recipe requires axis, position_mm, wall_mm, cavity_offset_mm, "
                         "resolution, seat_clearance_mm and pins")
    if value["axis"] not in ("x", "y", "z"):
        raise ValueError("mold parting axis must be x, y or z")
    recipe = {key: _coordinate(value[key], key) for key in
              ("position_mm", "wall_mm", "cavity_offset_mm", "seat_clearance_mm")}
    if recipe["wall_mm"] <= 0:
        raise ValueError("mold wall_mm must be positive")
    if recipe["seat_clearance_mm"] < 0:
        raise ValueError("mold seat_clearance_mm must be nonnegative")
    resolution = value["resolution"]
    if type(resolution) is not int or not MOLD_RESOLUTION_MIN <= resolution <= MOLD_RESOLUTION_MAX:
        raise ValueError(f"mold resolution must be an integer from {MOLD_RESOLUTION_MIN} "
                         f"to {MOLD_RESOLUTION_MAX}; this is an interactive work limit")
    pins = value["pins"]
    if not isinstance(pins, dict) or set(pins) != {
            "centres_uv_mm", "radius_mm", "height_mm", "clearance_mm"}:
        raise ValueError("mold pins require centres_uv_mm, radius_mm, height_mm and clearance_mm")
    centres = pins["centres_uv_mm"]
    if (not isinstance(centres, (list, tuple)) or len(centres) > MOLD_MAX_PINS
            or any(not isinstance(uv, (list, tuple)) or len(uv) != 2 for uv in centres)):
        raise ValueError(f"mold pin centres_uv_mm must contain at most {MOLD_MAX_PINS} "
                         "two-coordinate positions; this is an interactive work limit")
    pin_values = {key: _coordinate(pins[key], f"pin {key}") for key in
                  ("radius_mm", "height_mm", "clearance_mm")}
    if pin_values["radius_mm"] <= 0 or pin_values["height_mm"] <= 0:
        raise ValueError("mold pin radius_mm and height_mm must be positive")
    if pin_values["clearance_mm"] < 0:
        raise ValueError("mold pin clearance_mm must be nonnegative")
    pin_values["centres_uv_mm"] = [[_coordinate(v, "pin plane coordinate") for v in uv]
                                    for uv in centres]
    recipe.update(axis=value["axis"], resolution=resolution, pins=pin_values)
    half_height = _coordinate(pin_values["height_mm"] / 2, "pin half-height")
    socket_radius = _coordinate(pin_values["radius_mm"] + pin_values["clearance_mm"], "pin socket radius")
    socket_half_height = _coordinate(half_height + pin_values["clearance_mm"], "pin socket half-height")
    normal = ("x", "y", "z").index(recipe["axis"])
    for xyz in mold_pin_positions(recipe):
        for radius, half in ((pin_values["radius_mm"], half_height),
                             (socket_radius, socket_half_height)):
            for dimension, centre in enumerate(xyz):
                extent = half if dimension == normal else radius
                lower = _coordinate(centre - extent, "derived pin lower extent")
                upper = _coordinate(centre + extent, "derived pin upper extent")
                if not np.float32(lower) < np.float32(centre) < np.float32(upper):
                    raise ValueError("pin extents collapse at float32 coordinates; reduce the coordinate "
                                     "magnitudes or increase the pin dimensions")
    return recipe


def validate_fabrication_settings(value) -> dict:
    """Preserve v1 exactly; accept explicit v2 siblings without inferred defaults."""
    if not isinstance(value, dict) or "schema_version" not in value:
        raise ValueError("fabrication settings require schema_version")
    version = value["schema_version"]
    if type(version) is not int or version not in (1, SCHEMA_VERSION):
        raise ValueError("unsupported fabrication settings schema; this version supports 1 and 2")
    if version == 1:
        if set(value) != {"schema_version", "draft"}:
            raise ValueError("version 1 fabrication settings require only schema_version and draft")
    elif not set(value) <= {"schema_version", "draft", "mold"} or not ({"draft", "mold"} & set(value)):
        raise ValueError("version 2 fabrication settings require at least one of draft or mold, without unknown keys")
    result = {"schema_version": version}
    if "draft" in value:
        result["draft"] = validate_draft_settings(value["draft"])
    if "mold" in value:
        result["mold"] = validate_mold_recipe(value["mold"])
    return result
