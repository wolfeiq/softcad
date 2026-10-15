"""Explicit user-supplied DLP calibration records; no physical certification."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import unicodedata


DLP_MAX_CSV_BYTES = 64 * 1024
DLP_MAX_VOXELS = 1_000_000
DLP_MAX_SLICES = 2048
_UNITS = {"Pa": 1.0, "kPa": 1000.0, "MPa": 1_000_000.0}
_FIELDS = {"printer", "resin", "process", "source", "modulus_unit", "csv",
           "provenance", "spacing_mm"}


def _parse_csv(raw, unit):
    if not isinstance(raw, str):
        raise ValueError("calibration csv must be UTF-8 text")
    try:
        encoded = raw.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("calibration csv must be valid UTF-8 text") from None
    if len(encoded) > DLP_MAX_CSV_BYTES:
        raise ValueError("calibration csv must be at most 64 KiB of UTF-8 text")
    try:
        rows = [row for row in csv.reader(io.StringIO(raw.removeprefix("\ufeff")), strict=True)
                if row and any(cell.strip() for cell in row)]
    except csv.Error as exc:
        raise ValueError(f"invalid calibration CSV: {exc}") from None
    if not rows or [cell.strip() for cell in rows[0]] != ["modulus", "level"]:
        raise ValueError("calibration CSV header must be modulus,level")
    if not 2 <= len(rows) - 1 <= 256:
        raise ValueError("calibration CSV requires 2 to 256 measured rows")
    moduli, levels = [], []
    for line, row in enumerate(rows[1:], 2):
        if len(row) != 2:
            raise ValueError(f"calibration row {line} requires exactly modulus and level")
        try:
            modulus, level = float(row[0]), float(row[1])
        except (ValueError, OverflowError):
            raise ValueError(f"calibration row {line} must contain numeric modulus and level") from None
        modulus *= _UNITS[unit]
        if not math.isfinite(modulus) or modulus <= 0:
            raise ValueError(f"calibration row {line} modulus must be positive and finite in Pa")
        if not math.isfinite(level) or not level.is_integer() or not 0 <= level <= 255:
            raise ValueError(f"calibration row {line} level must be an integer from 0 to 255")
        moduli.append(modulus)
        levels.append(int(level))
    if len(set(moduli)) != len(moduli):
        raise ValueError("calibration moduli must be unique after conversion to Pa")
    from .fab.volume import DoseCalibration
    DoseCalibration(moduli, levels)  # Includes resolvable log10 interpolation knots.
    return moduli, levels


def validate_dlp_recipe(value) -> dict:
    """Keep source bytes and row order; normalize metadata and explicit pitch."""
    if not isinstance(value, dict) or set(value) != _FIELDS:
        raise ValueError("DLP recipe requires printer, resin, process, source, modulus_unit, csv, "
                         "provenance and spacing_mm without unknown fields")
    result = {}
    for key in ("printer", "resin", "process", "source"):
        text = value[key]
        if (not isinstance(text, str) or not text.strip() or len(text) > 240
                or any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in text)):
            raise ValueError(f"DLP {key} must be 1 to 240 characters without control characters")
        result[key] = text.strip()
    if not isinstance(value["modulus_unit"], str) or value["modulus_unit"] not in _UNITS:
        raise ValueError("DLP modulus_unit must be Pa, kPa or MPa")
    if value["provenance"] != "measured_user_declared":
        raise ValueError("DLP provenance must be measured_user_declared; physical validation remains unknown")
    spacing = value["spacing_mm"]
    if isinstance(spacing, bool) or not isinstance(spacing, (int, float)):
        raise ValueError("DLP spacing_mm must be an explicit positive finite number")
    try:
        spacing = float(spacing)
    except OverflowError:
        raise ValueError("DLP spacing_mm must be an explicit positive finite number") from None
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("DLP spacing_mm must be an explicit positive finite number")
    _parse_csv(value["csv"], value["modulus_unit"])
    result.update(modulus_unit=value["modulus_unit"], csv=value["csv"],
                  provenance=value["provenance"], spacing_mm=spacing)
    return result


def calibration_details(recipe) -> dict:
    recipe = validate_dlp_recipe(recipe)
    moduli, levels = _parse_csv(recipe["csv"], recipe["modulus_unit"])
    canonical = json.dumps(recipe, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode("utf-8")
    return {"moduli_pa": moduli, "levels": levels, "range_pa": [min(moduli), max(moduli)],
            "source_sha256": hashlib.sha256(recipe["csv"].encode("utf-8")).hexdigest(),
            "calibration_sha256": hashlib.sha256(canonical).hexdigest(),
            "hash_basis": {"source_sha256": "Exact UTF-8 CSV bytes, including BOM and newlines",
                           "calibration_sha256": "Validated recipe as UTF-8 JSON; sorted keys; compact separators; ensure_ascii=False; allow_nan=False"},
            "physical_validation": "unknown"}
