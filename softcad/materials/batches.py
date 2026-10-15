"""Bounded, immutable material datasets and fit evidence (never physical certification)."""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import re
import uuid
from datetime import datetime, timezone

MAX_CSV_BYTES = 262144
MAX_ROWS = 2048
MAX_RECORDS = 128
MAX_CATALOG_BYTES = 8 * 1024 * 1024
MODES = ("uniaxial", "equibiaxial", "planar")
UNITS = {"Pa": 1.0, "kPa": 1000.0, "MPa": 1000000.0}
PROVENANCE = ("measured", "synthetic", "literature", "unknown")
METADATA = {"specimen_geometry", "equipment", "calibration", "temperature_c", "cure",
            "uncertainty", "notes", "source_reference"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def identity(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise ValueError("material identity must be 32 lowercase hexadecimal characters")
    return value


def text(value, label, maximum=4000, *, empty=False):
    if (not isinstance(value, str) or len(value) > maximum or
            any(ord(c) < 32 and c not in "\n\r\t" for c in value) or
            (not empty and not value.strip())):
        raise ValueError(f"{label} must be {'nonempty ' if not empty else ''}text of at most {maximum} characters")
    return value


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{label} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def keys(value, allowed, required=()):
    if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
        raise ValueError(f"expected object with fields {sorted(allowed)}; required {sorted(required)}")


def timestamp(value):
    if not isinstance(value, str) or not value.endswith("+00:00"):
        raise ValueError("created_at must be an ISO UTC timestamp")
    datetime.fromisoformat(value)


def now():
    return datetime.now(timezone.utc).isoformat()


def empty_catalog():
    return {"schema_version": 1, "revision_id": uuid.uuid4().hex,
            "batches": [], "fits": [], "reviewed_fit_ids": []}


def source_config(payload):
    keys(payload, {"name", "csv", "stress_unit", "stretch_unit", "provenance", "metadata",
                   "parent_revision_id"}, {"name", "csv", "stress_unit", "stretch_unit", "provenance"})
    text(payload["name"], "batch name", 120)
    raw = payload["csv"]
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > MAX_CSV_BYTES:
        raise ValueError(f"CSV must be UTF-8 text of at most {MAX_CSV_BYTES} bytes")
    if not isinstance(payload["stress_unit"], str) or payload["stress_unit"] not in UNITS or payload["stretch_unit"] != "ratio":
        raise ValueError("use stretch_unit='ratio' and engineering stress_unit Pa, kPa or MPa")
    if payload["provenance"] not in PROVENANCE:
        raise ValueError(f"provenance must be one of {PROVENANCE}")
    metadata = payload.get("metadata", {})
    keys(metadata, METADATA)
    for key, value in metadata.items():
        if value is not None:
            number(value, key) if key == "temperature_c" else text(value, key, empty=True)
    if payload.get("parent_revision_id") is not None:
        identity(payload["parent_revision_id"])
    return {key: copy.deepcopy(payload[key]) for key in ("csv", "stress_unit", "stretch_unit", "provenance")} | {"metadata": copy.deepcopy(metadata)}


def preview(payload):
    source = source_config(payload)
    errors, rows = [], []
    reader = csv.DictReader(io.StringIO(source["csv"], newline=""), strict=True)
    required = {"stretch", "stress", "mode", "specimen_id"}
    try:
        headers = reader.fieldnames or []
        if (len(set(headers)) != len(headers) or not required.issubset(headers)
                or set(headers) - required - {"included", "exclusion_reason"}):
            errors.append("CSV needs unique stretch, stress, mode, specimen_id columns; only included and exclusion_reason are optional")
        else:
            for index, original in enumerate(reader, start=2):
                if len(rows) >= MAX_ROWS:
                    errors.append(f"CSV exceeds the {MAX_ROWS}-row interactive limit")
                    break
                row_errors = []
                if None in original or any(value is None for value in original.values()):
                    errors.append(f"row {index}: column count does not match header")
                    continue
                included_text = original.get("included", "true").strip()
                included = included_text == "true"
                if included_text not in ("true", "false"):
                    row_errors.append("included must be true or false")
                reason = original.get("exclusion_reason", "").strip()
                if not included and not reason:
                    row_errors.append("an excluded sample needs an exclusion_reason")
                mode, specimen = original["mode"].strip(), original["specimen_id"].strip()
                if mode not in MODES:
                    row_errors.append(f"mode must be one of {MODES}")
                if not specimen or len(specimen) > 120:
                    row_errors.append("specimen_id must contain 1 to 120 characters")
                values = {}
                for column, target in (("stretch", "stretch"), ("stress", "stress_pa")):
                    try:
                        value = float(original[column])
                        value *= UNITS[source["stress_unit"]] if column == "stress" else 1.0
                        if not math.isfinite(value) or (column == "stretch" and value <= 0):
                            raise ValueError
                        values[target] = value
                    except (ValueError, OverflowError):
                        values[target] = None
                        if included:
                            row_errors.append(f"{column} must be finite" + (" and positive" if column == "stretch" else ""))
                rows.append({"row_number": index, "original": original, **values, "mode": mode,
                             "specimen_id": specimen, "included": included,
                             "exclusion_reason": reason, "errors": row_errors})
                errors.extend(f"row {index}: {error}" for error in row_errors)
    except csv.Error as exc:
        errors.append(f"invalid CSV: {exc}")
    included_count = sum(row["included"] for row in rows)
    if not included_count:
        errors.append("at least one included sample is required")
    return {"valid": not errors, "errors": errors,
            "source_hash": hashlib.sha256(source["csv"].encode("utf-8")).hexdigest(),
            "rows": rows, "included_count": included_count, "excluded_count": len(rows) - included_count}


def seal(record):
    record = copy.deepcopy(record)
    record["content_hash"] = digest({key: value for key, value in record.items() if key != "content_hash"})
    return record


def find(catalog, collection, item_id):
    identity(item_id)
    for item in catalog[collection]:
        if item["id"] == item_id:
            return item
    raise KeyError(f"material {collection[:-1]} not found")


def make_batch(catalog, payload):
    source = source_config(payload)
    parsed = preview(payload)
    if not parsed["valid"]:
        raise ValueError("; ".join(parsed["errors"][:12]))
    parent_id = payload.get("parent_revision_id")
    parent = find(catalog, "batches", parent_id) if parent_id is not None else None
    name = payload["name"].strip()
    if parent is not None and parent["name"] != name:
        raise ValueError("a batch revision must retain its parent's name")
    if parent is None and any(item["name"] == name for item in catalog["batches"]):
        raise ValueError("batch name already exists; select parent_revision_id to create an explicit revision")
    return seal({"schema_version": 1, "id": uuid.uuid4().hex,
                 "batch_id": parent["batch_id"] if parent else uuid.uuid4().hex,
                 "name": name, "parent_revision_id": parent_id, "created_at": now(),
                 "source": source, **{key: parsed[key] for key in
                    ("source_hash", "rows", "included_count", "excluded_count")}})


def fit_options(value):
    fields = {"model", "ogden_terms", "starts", "seed", "nu", "rho_kg_m3"}
    keys(value, fields, fields)
    if not isinstance(value["model"], str) or value["model"] not in ("neo_hookean", "yeoh", "ogden"):
        raise ValueError("model must be neo_hookean, yeoh or ogden")
    for key, low, high in (("ogden_terms", 1, 3), ("starts", 1, 24), ("seed", 0, 2147483647)):
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(f"{key} must be an integer from {low} to {high}")
    if value["nu"] is not None and not -1 < number(value["nu"], "nu") < 0.5:
        raise ValueError("nu must be between -1 and 0.5, or unknown/null")
    if value["rho_kg_m3"] is not None and number(value["rho_kg_m3"], "rho_kg_m3") <= 0:
        raise ValueError("rho_kg_m3 must be positive, or unknown/null")
    return copy.deepcopy(value)


def compute_fit(batch, name, options):
    """Worker-only computation; this function never writes the live catalog."""
    import numpy as np
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path
    from .fit import fit_modes, stress
    options = fit_options(options)
    text(name, "fit name", 120)
    data = {}
    selected = [row for row in batch["rows"] if row["included"]]
    for mode in MODES:
        rows = [row for row in selected if row["mode"] == mode]
        if rows:
            data[mode] = ([row["stretch"] for row in rows], [row["stress_pa"] for row in rows])
    # Bound powers and finite differences before exposing numerical linear algebra.
    # These are a supported interactive fitting range, not a material validity claim.
    if any(not 0.05 <= row["stretch"] <= 20 or abs(row["stress_pa"]) > 1e12 for row in selected):
        raise ValueError("interactive fitting supports stretch 0.05..20 and |stress| <= 1e12 Pa; raw samples remain retained")
    fit = fit_modes(data, options["model"], name, options["ogden_terms"], options["starts"], options["seed"])
    def finite(value):
        result = float(value)
        return result if math.isfinite(result) else None
    coefficients = {key: finite(value) for key, value in fit.coeffs.items()}
    if any(value is None for value in coefficients.values()) or finite(fit.youngs_modulus) is None:
        raise ValueError("fit produced nonfinite coefficients; change the model or data")
    predictions = []
    for row in selected:
        predicted = finite(np.asarray(stress(fit.model, fit.coeffs, [row["stretch"]], row["mode"])).reshape(-1)[0])
        if predicted is None:
            raise ValueError("fit produced a nonfinite prediction")
        predictions.append({"row_number": row["row_number"], "mode": row["mode"],
                            "specimen_id": row["specimen_id"], "stretch": row["stretch"],
                            "measured_pa": row["stress_pa"], "predicted_pa": predicted,
                            "residual_pa": predicted - row["stress_pa"]})
    try:
        software_version = version("softcad")
    except PackageNotFoundError:
        software_version = "0.1.0 (source checkout)"
    software_version += "; fit.py sha256=" + hashlib.sha256(Path(__file__).with_name("fit.py").read_bytes()).hexdigest()
    ranges = {mode: [min(values[0]), max(values[0])] for mode, values in data.items()}
    diagnostics = {"residual_pa": finite(fit.residual), "relative_residual": finite(fit.relative_residual),
                   "uncertainty": {key: finite(value) for key, value in (fit.uncertainty or {}).items()},
                   "well_determined": fit.well_determined, "start_agreement": fit.start_agreement,
                   "degenerate_terms": bool(fit.degenerate_terms), "at_bounds": bool(fit.at_bounds),
                   "redundant_terms": bool(fit.redundant_terms), "failure_reason": fit.failure_reason,
                   "numerical_checks_passed": bool(fit.is_trustworthy)}
    if diagnostics["residual_pa"] is None or diagnostics["relative_residual"] is None:
        raise ValueError("fit residual is nonfinite")
    return seal({"schema_version": 1, "id": uuid.uuid4().hex, "name": name.strip(), "created_at": now(),
                 "batch_revision_id": batch["id"], "dataset_hash": batch["content_hash"],
                 "options": options, "software_version": software_version, "origin": "local",
                 "imported_from_hash": None, "coefficients": coefficients,
                 "youngs_modulus_pa": float(fit.youngs_modulus), "modes": list(data),
                 "stretch_ranges": ranges, "diagnostics": diagnostics, "predictions": predictions,
                 "physical_validation": "unknown", "held_out_validation": "not_performed",
                 "notes": ["Residuals describe the included training samples, not held-out experiments.",
                           "Coefficient covariance is conditional on the model and equal independent normalized residual noise; it is not supplied measurement uncertainty.",
                           "Use outside the fitted modes or stretch ranges is extrapolation.",
                           "Review is acknowledgement, not physical validation. Density and Poisson ratio are user inputs, not inferred from these curves."]})


def _hash(record):
    if record.get("content_hash") != digest({key: value for key, value in record.items() if key != "content_hash"}):
        raise ValueError("material record content hash does not match")


def validate_batch(value):
    fields = {"schema_version", "id", "batch_id", "name", "parent_revision_id", "created_at", "source",
              "source_hash", "rows", "included_count", "excluded_count", "content_hash"}
    keys(value, fields, fields)
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("unsupported material batch schema")
    identity(value["id"]); identity(value["batch_id"]); timestamp(value["created_at"])
    if value["parent_revision_id"] is not None:
        identity(value["parent_revision_id"])
    source = value["source"]
    keys(source, {"csv", "stress_unit", "stretch_unit", "provenance", "metadata"}, {"csv", "stress_unit", "stretch_unit", "provenance", "metadata"})
    parsed = preview({"name": value["name"], **source})
    if not parsed["valid"] or any(canonical(value[key]) != canonical(parsed[key]) for key in
                                  ("source_hash", "rows", "included_count", "excluded_count")):
        raise ValueError("saved batch rows do not match its original CSV and conversion")
    _hash(value)


def validate_fit(value, batch):
    fields = {"schema_version", "id", "name", "created_at", "batch_revision_id", "dataset_hash", "options",
              "software_version", "origin", "imported_from_hash", "coefficients", "youngs_modulus_pa", "modes",
              "stretch_ranges", "diagnostics", "predictions", "physical_validation", "held_out_validation", "notes", "content_hash"}
    keys(value, fields, fields)
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("unsupported fit schema")
    identity(value["id"]); text(value["name"], "fit name", 120); timestamp(value["created_at"])
    options = fit_options(value["options"])
    if value["batch_revision_id"] != batch["id"] or value["dataset_hash"] != batch["content_hash"]:
        raise ValueError("fit dataset identity/hash does not match its batch")
    if value["origin"] not in ("local", "imported") or value["physical_validation"] != "unknown" or value["held_out_validation"] != "not_performed":
        raise ValueError("unsupported fit qualification; physical and held-out validation are unavailable")
    expected = {"C10"} if options["model"] == "neo_hookean" else ({"C10", "C20", "C30"} if options["model"] == "yeoh" else
                {f"{prefix}{index}" for index in range(1, options["ogden_terms"] + 1) for prefix in ("mu", "alpha")})
    keys(value["coefficients"], expected, expected)
    for coefficient in value["coefficients"].values():
        number(coefficient, "coefficient")
    modulus = number(value["youngs_modulus_pa"], "modulus")
    coefficients = value["coefficients"]
    expected_modulus = (1.5 * sum(coefficients[f"mu{i}"] * coefficients[f"alpha{i}"]
                                for i in range(1, options["ogden_terms"] + 1))
                        if options["model"] == "ogden" else 6 * coefficients["C10"])
    if not math.isfinite(expected_modulus) or not math.isclose(modulus, expected_modulus, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("fit modulus disagrees with its coefficients")
    modes = [mode for mode in MODES if any(row["included"] and row["mode"] == mode for row in batch["rows"])]
    if value["modes"] != modes:
        raise ValueError("fit modes disagree with included data")
    ranges = {mode: [min(row["stretch"] for row in batch["rows"] if row["included"] and row["mode"] == mode),
                     max(row["stretch"] for row in batch["rows"] if row["included"] and row["mode"] == mode)] for mode in modes}
    if canonical(value["stretch_ranges"]) != canonical(ranges):
        raise ValueError("fit ranges disagree with included data")
    diagnostics = value["diagnostics"]
    diagnostic_fields = {"residual_pa", "relative_residual", "uncertainty", "well_determined", "start_agreement",
                         "degenerate_terms", "at_bounds", "redundant_terms", "failure_reason", "numerical_checks_passed"}
    keys(diagnostics, diagnostic_fields, diagnostic_fields)
    for key in ("residual_pa", "relative_residual"):
        if number(diagnostics[key], key) < 0:
            raise ValueError("fit residual cannot be negative")
    for key in ("degenerate_terms", "at_bounds", "redundant_terms", "numerical_checks_passed"):
        if type(diagnostics[key]) is not bool:
            raise ValueError("fit check flags must be booleans")
    keys(diagnostics["uncertainty"], expected)
    keys(diagnostics["well_determined"], expected, expected)
    for item in diagnostics["uncertainty"].values():
        if item is not None and number(item, "coefficient uncertainty") < 0:
            raise ValueError("uncertainty cannot be negative")
    if any(type(item) is not bool for item in diagnostics["well_determined"].values()):
        raise ValueError("well_determined must contain booleans")
    if diagnostics["start_agreement"] is not None and not 0 <= number(diagnostics["start_agreement"], "start agreement") <= 1:
        raise ValueError("start agreement must be in [0,1]")
    if diagnostics["failure_reason"] is not None:
        text(diagnostics["failure_reason"], "failure reason")
    if value["origin"] == "imported" and diagnostics["numerical_checks_passed"]:
        raise ValueError("imported fits cannot claim local numerical qualification")
    selected = [row for row in batch["rows"] if row["included"]]
    if not isinstance(value["predictions"], list) or len(value["predictions"]) != len(selected):
        raise ValueError("fit predictions must retain every included row in original order")
    for prediction, row in zip(value["predictions"], selected):
        keys(prediction, {"row_number", "mode", "specimen_id", "stretch", "measured_pa", "predicted_pa", "residual_pa"},
             {"row_number", "mode", "specimen_id", "stretch", "measured_pa", "predicted_pa", "residual_pa"})
        if any(canonical(prediction[key]) != canonical(row[key]) for key in ("row_number", "mode", "specimen_id", "stretch")) or canonical(prediction["measured_pa"]) != canonical(row["stress_pa"]):
            raise ValueError("fit predictions do not match dataset rows")
        predicted = number(prediction["predicted_pa"], "prediction")
        residual = number(prediction["residual_pa"], "residual")
        if not math.isclose(residual, predicted - row["stress_pa"], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("fit residual disagrees with prediction")
    # A hash can be recomputed by a bundle author. Check internal numerical
    # coherence too, without claiming the supplied law is physically valid.
    import numpy as np
    from .fit import stress
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for mode in modes:
            predictions = [row for row in value["predictions"] if row["mode"] == mode]
            expected_predictions = stress(options["model"], coefficients, [row["stretch"] for row in predictions], mode)
            if (not np.isfinite(expected_predictions).all() or not np.allclose(expected_predictions,
                    [row["predicted_pa"] for row in predictions], rtol=1e-9, atol=1e-9)):
                raise ValueError("fit predictions disagree with its coefficients")
        def rms(field):
            samples = np.asarray([row[field] for row in value["predictions"]], dtype=np.float64)
            maximum = float(np.max(np.abs(samples)))
            return maximum * float(np.sqrt(np.mean((samples / maximum) ** 2))) if maximum else 0.0
        residual, scale = rms("residual_pa"), rms("measured_pa")
    if not math.isfinite(residual) or not math.isclose(diagnostics["residual_pa"], residual, rel_tol=1e-8, abs_tol=1e-9):
        raise ValueError("fit aggregate residual disagrees with its row residuals")
    if not math.isclose(diagnostics["relative_residual"], residual / max(scale, 1e-30), rel_tol=1e-8, abs_tol=1e-9):
        raise ValueError("fit relative residual disagrees with its row residuals")
    text(value["software_version"], "software version", 240)
    if not isinstance(value["notes"], list) or len(value["notes"]) > 32:
        raise ValueError("fit notes must be a bounded list")
    for note in value["notes"]:
        text(note, "fit note")
    if value["imported_from_hash"] is not None and (not isinstance(value["imported_from_hash"], str) or re.fullmatch(r"[0-9a-f]{64}", value["imported_from_hash"]) is None):
        raise ValueError("invalid source fit hash")
    _hash(value)


def validate_catalog(value):
    if (not isinstance(value, dict) or type(value.get("schema_version")) is not int or
            value["schema_version"] not in (1, 2)):
        raise ValueError("unsupported material catalog schema")
    fields = {"schema_version", "revision_id", "batches", "fits", "reviewed_fit_ids"}
    if value["schema_version"] == 2:
        fields.add("evaluations")
    keys(value, fields, fields)
    identity(value["revision_id"])
    if len(canonical(value).encode("utf-8")) > MAX_CATALOG_BYTES:
        raise ValueError("material catalog exceeds the 8 MiB interactive storage limit")
    for key in ("batches", "fits", "reviewed_fit_ids", *(["evaluations"] if value["schema_version"] == 2 else [])):
        if not isinstance(value[key], list) or len(value[key]) > MAX_RECORDS:
            raise ValueError(f"{key} exceeds the {MAX_RECORDS}-record interactive limit")
    batches, names, batch_names, ids = {}, {}, {}, set()
    for batch in value["batches"]:
        validate_batch(batch)
        if batch["id"] in ids:
            raise ValueError("duplicate material record identity")
        ids.add(batch["id"])
        parent = batch["parent_revision_id"]
        if parent is not None and (parent not in batches or batches[parent]["batch_id"] != batch["batch_id"] or batches[parent]["name"] != batch["name"]):
            raise ValueError("batch parent lineage is missing or inconsistent")
        if parent is None and batch["name"] in names:
            raise ValueError("duplicate batch name without explicit lineage")
        if batch["batch_id"] in batch_names and (parent is None or batch_names[batch["batch_id"]] != batch["name"]):
            raise ValueError("batch identity must have one root and one name")
        if batch["name"] in names and names[batch["name"]] != batch["batch_id"]:
            raise ValueError("batch name belongs to another batch")
        names[batch["name"]] = batch["batch_id"]
        batch_names[batch["batch_id"]] = batch["name"]
        batches[batch["id"]] = batch
    fit_ids, fit_names = set(), set()
    for fit in value["fits"]:
        if not isinstance(fit, dict) or not isinstance(fit.get("batch_revision_id"), str) or fit.get("batch_revision_id") not in batches:
            raise ValueError("fit batch is missing")
        validate_fit(fit, batches[fit["batch_revision_id"]])
        if fit["id"] in ids or fit["name"] in fit_names:
            raise ValueError("duplicate fit name or identity")
        ids.add(fit["id"]); fit_ids.add(fit["id"]); fit_names.add(fit["name"])
    reviews = value["reviewed_fit_ids"]
    if len(set(reviews)) != len(reviews) or any(item not in fit_ids for item in reviews):
        raise ValueError("reviewed fit identity is missing or duplicated")
    if value["schema_version"] == 2:
        from .evaluation import validate_evaluation
        fits = {fit["id"]: fit for fit in value["fits"]}
        names = set()
        for evaluation in value["evaluations"]:
            if (not isinstance(evaluation, dict) or not isinstance(evaluation.get("fit_id"), str) or
                    evaluation["fit_id"] not in fits or
                    not isinstance(evaluation.get("evaluation_batch_revision_id"), str) or
                    evaluation["evaluation_batch_revision_id"] not in batches):
                raise ValueError("evaluation fit or dataset is missing")
            fit = fits[evaluation["fit_id"]]
            validate_evaluation(evaluation, fit, batches[fit["batch_revision_id"]],
                                batches[evaluation["evaluation_batch_revision_id"]])
            if evaluation["id"] in ids or evaluation["name"] in names:
                raise ValueError("duplicate evaluation name or identity")
            ids.add(evaluation["id"]); names.add(evaluation["name"])
    return copy.deepcopy(value)


def summary(catalog):
    return {"catalog_revision_id": catalog["revision_id"],
            "batches": [{key: copy.deepcopy(value) for key, value in item.items() if key not in ("source", "rows")} |
                        {"provenance": item["source"]["provenance"]} for item in reversed(catalog["batches"])],
            "fits": [{key: copy.deepcopy(value) for key, value in item.items() if key not in ("predictions", "notes")} |
                     {"comparison_key": "fit:" + item["id"],
                      "comparison_available": item["origin"] == "local" and item["id"] in catalog["reviewed_fit_ids"] and
                        item["options"]["nu"] is not None and item["options"]["rho_kg_m3"] is not None and item["youngs_modulus_pa"] > 0}
                     for item in reversed(catalog["fits"])],
            "reviewed_fit_ids": list(catalog["reviewed_fit_ids"]),
            "evaluations": [{key: copy.deepcopy(value) for key, value in item.items() if key != "rows"}
                            for item in reversed(catalog.get("evaluations", []))]}


def bundle(catalog):
    result = {"schema_version": catalog["schema_version"], "kind": "softcad-material-bundle",
              "batches": copy.deepcopy(catalog["batches"]), "fits": copy.deepcopy(catalog["fits"])}
    if catalog["schema_version"] == 2:
        result["evaluations"] = copy.deepcopy(catalog["evaluations"])
    return result


def import_bundle(catalog, value):
    if (not isinstance(value, dict) or type(value.get("schema_version")) is not int or
            value["schema_version"] not in (1, 2) or value.get("kind") != "softcad-material-bundle"):
        raise ValueError("unsupported material bundle")
    fields = {"schema_version", "kind", "batches", "fits"}
    if value["schema_version"] == 2:
        fields.add("evaluations")
    keys(value, fields, fields)
    incoming = empty_catalog() | {"schema_version": value["schema_version"],
                                   "batches": value["batches"], "fits": value["fits"]}
    if value["schema_version"] == 2:
        incoming["evaluations"] = value["evaluations"]
    # Validate supplied relationships and cheap prediction consistency before
    # changing trust metadata; a resealed fabricated score is still refused.
    validate_catalog(incoming)
    result = copy.deepcopy(catalog)
    result["batches"].extend(copy.deepcopy(value["batches"]))
    imported_fits = {}
    for record in value["fits"]:
        imported = copy.deepcopy(record)
        imported["origin"] = "imported"
        imported["imported_from_hash"] = record["content_hash"]
        imported["diagnostics"]["numerical_checks_passed"] = False
        imported["notes"].append("Externally supplied fit: hashes check data integrity, not numerical or physical validity; refit locally for local diagnostics.")
        imported = seal(imported)
        result["fits"].append(imported)
        imported_fits[imported["id"]] = imported
    if value["schema_version"] == 2:
        result["schema_version"] = 2
        result.setdefault("evaluations", [])
        for record in value["evaluations"]:
            imported = copy.deepcopy(record)
            imported["origin"] = "imported"
            imported["imported_from_hash"] = record["content_hash"]
            # The fit's import trust downgrade changes its content hash but
            # not its law/data. Rebind explicitly; preserve the original
            # evaluated fit hash separately through subsequent imports.
            imported["fit_content_hash"] = imported_fits[record["fit_id"]]["content_hash"]
            note = "Externally supplied evaluation: prediction consistency is checked, not experimental independence or physical validity. The fit binding was updated only for imported provenance."
            if note not in imported["notes"]:
                imported["notes"].append(note)
            result["evaluations"].append(seal(imported))
    return validate_catalog(result)
