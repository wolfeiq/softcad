"""Versioned, editable design intent. Requirements are not achieved results.

Unspecified legacy inputs stay unknown. Values use the explicit units below;
the brief does not imply that a solver models the chosen environment.
"""

from __future__ import annotations

import math

SCHEMA_VERSION = 1


def empty_brief() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "morphology": None, "environment": None, "fabrication": None,
        "targets": {}, "tether": None, "tether_length_m": None,
        "water": None, "depth_m": None, "current_m_s": None,
        "mission_duration_s": None, "notes": "",
    }


def check_schema(value, label: str) -> None:
    if type(value) is not int or value != SCHEMA_VERSION:
        raise ValueError(f"unsupported {label} schema version {value!r}; this version of softcad supports 1")


def _number(value, label, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    if nonnegative and number < 0:
        raise ValueError(f"{label} must be nonnegative")
    return number


def validate_brief(value) -> dict:
    """Return a detached canonical brief, refusing unknown fields or units."""
    # Lazy import avoids a Document -> describe -> library import cycle.
    from .describe import ENVIRONMENTS, FABRICATION, MORPHOLOGIES, TARGET_UNITS

    if not isinstance(value, dict):
        raise ValueError("design brief must be an object")
    result = empty_brief()
    unknown = set(value) - set(result)
    if unknown:
        raise ValueError(f"unknown design brief fields: {sorted(unknown)}")
    check_schema(value.get("schema_version", SCHEMA_VERSION), "design brief")
    for key, choices in (("morphology", MORPHOLOGIES), ("environment", ENVIRONMENTS),
                         ("fabrication", FABRICATION), ("water", ("fresh", "sea"))):
        selected = value.get(key)
        if selected is not None and (not isinstance(selected, str) or selected not in choices):
            raise ValueError(f"unknown {key} {selected!r}; choose from {sorted(choices)} or null")
        result[key] = selected
    targets = value.get("targets", {})
    if not isinstance(targets, dict):
        raise ValueError("targets must be an object")
    for key, target in targets.items():
        if key not in TARGET_UNITS:
            raise ValueError(f"unknown target {key!r}; choose from {sorted(TARGET_UNITS)}")
        if not isinstance(target, dict) or set(target) != {"value", "unit"}:
            raise ValueError(f"target {key!r} needs value and unit")
        if target["unit"] != TARGET_UNITS[key]:
            raise ValueError(f"target {key!r} must use {TARGET_UNITS[key]!r}")
        result["targets"][key] = {"value": _number(target["value"], key), "unit": target["unit"]}
    tether = value.get("tether")
    if tether is not None and type(tether) is not bool:
        raise ValueError("tether must be true, false or null")
    result["tether"] = tether
    for key in ("tether_length_m", "depth_m", "mission_duration_s"):
        supplied = value.get(key)
        result[key] = None if supplied is None else _number(supplied, key, nonnegative=True)
    current = value.get("current_m_s")
    if current is not None:
        if not isinstance(current, (list, tuple)) or len(current) != 3:
            raise ValueError("current_m_s must be a three-component vector in m/s")
        result["current_m_s"] = [_number(component, "current_m_s") for component in current]
    notes = value.get("notes", "")
    if not isinstance(notes, str):
        raise ValueError("notes must be text")
    result["notes"] = notes
    return result
