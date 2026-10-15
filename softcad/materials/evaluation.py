"""Frozen-law curve evaluations, separate from fitting and physical validation.

Rows remain in source order, including exclusions and failed predictions. A
small error on a supplied dataset cannot establish experimental independence.
"""
from __future__ import annotations

import copy
import hashlib
import math
import re
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np


def _statistics(rows):
    usable = [row for row in rows if row["prediction_status"] == "computed"]
    result = {"count": len(usable), **{key: None for key in (
        "rmse_pa", "mae_pa", "bias_pa", "max_abs_error_pa", "measured_rms_pa", "relative_rmse")},
        "relative_rmse_reason": "no computed samples"}
    if not usable:
        return result
    residuals = np.asarray([row["residual_pa"] for row in usable], dtype=np.float64)
    measured = np.asarray([row["measured_pa"] for row in usable], dtype=np.float64)

    def rms(values):
        scale = float(np.max(np.abs(values)))
        return scale * float(np.sqrt(np.mean((values / scale) ** 2))) if scale else 0.0

    scale = float(np.max(np.abs(residuals)))
    rmse, denominator = rms(residuals), rms(measured)
    result.update(rmse_pa=rmse, measured_rms_pa=denominator,
                  max_abs_error_pa=scale,
                  mae_pa=scale * float(np.mean(np.abs(residuals / scale))) if scale else 0.0,
                  bias_pa=scale * float(np.mean(residuals / scale)) if scale else 0.0)
    if denominator == 0:
        result["relative_rmse_reason"] = "measured RMS is zero"
    else:
        relative = rmse / denominator
        result["relative_rmse"] = relative if math.isfinite(relative) else None
        result["relative_rmse_reason"] = None if math.isfinite(relative) else "relative RMSE is not representable"
    return result


def _evidence(fit, training, evaluation):
    """Deterministic bounded evidence used both for computation and validation."""
    from .batches import MODES
    from .fit import stress

    rows = []
    for sample in evaluation["rows"]:
        row = {key: copy.deepcopy(sample[key]) for key in (
            "row_number", "mode", "specimen_id", "included", "exclusion_reason", "stretch")}
        row.update(measured_pa=sample["stress_pa"], predicted_pa=None, residual_pa=None,
                   prediction_status="excluded", failure_reason=None, training_coverage="excluded")
        if sample["included"]:
            bounds = fit["stretch_ranges"].get(sample["mode"])
            row["training_coverage"] = ("unseen_mode" if bounds is None else
                "in_range" if bounds[0] <= sample["stretch"] <= bounds[1] else "outside_range")
            if not 0.05 <= sample["stretch"] <= 20 or abs(sample["stress_pa"]) > 1e12:
                row.update(prediction_status="out_of_operational_range",
                           failure_reason="interactive evaluation supports stretch 0.05..20 and |stress| <= 1e12 Pa; this row was retained but not evaluated")
            else:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                    predicted = float(np.asarray(stress(fit["options"]["model"], fit["coefficients"],
                        [sample["stretch"]], sample["mode"])).reshape(-1)[0])
                    residual = predicted - sample["stress_pa"]
                if math.isfinite(predicted) and math.isfinite(residual):
                    row.update(prediction_status="computed", predicted_pa=predicted, residual_pa=residual)
                else:
                    row.update(prediction_status="nonfinite",
                               failure_reason="model prediction or signed residual is not finite; this row was retained but excluded from statistics")
        rows.append(row)
    included = [row for row in rows if row["included"]]
    training_rows = [row for row in training["rows"] if row["included"]]
    training_values = {(row["mode"], row["stretch"], row["stress_pa"]) for row in training_rows}
    evidence = {
        "rows": rows,
        "counts": {"total": len(rows), "included": len(included), "excluded": len(rows) - len(included),
                   "predicted": sum(row["prediction_status"] == "computed" for row in rows),
                   "failed": sum(row["included"] and row["prediction_status"] != "computed" for row in rows),
                   "outside_training_range": sum(row["training_coverage"] == "outside_range" for row in rows),
                   "unseen_mode": sum(row["training_coverage"] == "unseen_mode" for row in rows)},
        "statistics": _statistics(rows),
        "per_mode": {mode: _statistics([row for row in rows if row["mode"] == mode]) for mode in MODES},
        "overlap": {
            "same_batch_revision": training["id"] == evaluation["id"],
            "same_source_hash": training["source_hash"] == evaluation["source_hash"],
            "shared_specimen_ids": sorted({row["specimen_id"] for row in training_rows} &
                                          {row["specimen_id"] for row in included}),
            "matching_included_rows": sum((row["mode"], row["stretch"], row["measured_pa"]) in training_values
                                          for row in included),
        },
    }
    return evidence


def compute_evaluation(fit, training_batch, evaluation_batch, name):
    """Evaluate a complete immutable fit record; no optimizer or persistence."""
    from . import batches as data

    data.validate_batch(training_batch)
    data.validate_batch(evaluation_batch)
    data.validate_fit(fit, training_batch)
    data.text(name, "evaluation name", 120)
    try:
        software = version("softcad")
    except PackageNotFoundError:
        software = "0.1.0 (source checkout)"
    software += "; fit.py sha256=" + hashlib.sha256(Path(__file__).with_name("fit.py").read_bytes()).hexdigest()
    software += "; evaluation.py sha256=" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return data.seal({
        "schema_version": 1, "id": uuid.uuid4().hex, "name": name.strip(), "created_at": data.now(),
        "software_version": software, "origin": "local", "imported_from_hash": None,
        "fit_id": fit["id"], "fit_content_hash": fit["content_hash"],
        "source_fit_content_hash": fit["content_hash"],
        "training_batch_revision_id": training_batch["id"], "training_dataset_hash": training_batch["content_hash"],
        "evaluation_batch_revision_id": evaluation_batch["id"], "evaluation_dataset_hash": evaluation_batch["content_hash"],
        "model": fit["options"]["model"], "coefficients": copy.deepcopy(fit["coefficients"]),
        "training_provenance": training_batch["source"]["provenance"],
        "evaluation_provenance": evaluation_batch["source"]["provenance"],
        **_evidence(fit, training_batch, evaluation_batch),
        "physical_validation": "unknown", "experimental_independence": "unknown",
        "notes": [
            "Coefficients are frozen; no fitting or mechanical solve was performed. Residual is predicted minus measured engineering stress in Pa.",
            "Statistics cover computed rows only. Exclusions and failed predictions remain in source order; null metrics do not mean zero error.",
            "Matching normalized rows, source hashes and shared specimen identifiers are overlap evidence, not proof of physical sample identity. Distinct identifiers do not prove independence.",
            "Ranges refer to included training samples, not a validated material domain. New modes and stretches outside those ranges are extrapolation.",
            "Evaluation leaves fit qualification, review acknowledgement and comparison eligibility unchanged. Imported fits remain externally supplied; synthetic data is not physical evidence.",
        ],
    })


def _same_evidence(actual, expected):
    """Allow numeric roundoff; reject missing evidence and nonnumeric substitutions."""
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and set(actual) == set(expected) and
                all(_same_evidence(actual[key], value) for key, value in expected.items()))
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            _same_evidence(a, b) for a, b in zip(actual, expected))
    if type(expected) is float:
        if type(actual) not in (int, float):
            return False
        try:
            return math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9)
        except OverflowError:
            return False
    return type(actual) is type(expected) and actual == expected


def validate_evaluation(value, fit, training_batch, evaluation_batch):
    """Check identity and recompute consistency, not measurement authenticity."""
    from . import batches as data

    fields = {"schema_version", "id", "name", "created_at", "software_version", "origin", "imported_from_hash",
              "fit_id", "fit_content_hash", "source_fit_content_hash", "training_batch_revision_id", "training_dataset_hash",
              "evaluation_batch_revision_id", "evaluation_dataset_hash", "model", "coefficients", "training_provenance",
              "evaluation_provenance", "rows", "counts", "statistics", "per_mode", "overlap", "physical_validation",
              "experimental_independence", "notes", "content_hash"}
    data.keys(value, fields, fields)
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("unsupported material evaluation schema")
    data.identity(value["id"]); data.text(value["name"], "evaluation name", 120); data.timestamp(value["created_at"])
    data.text(value["software_version"], "evaluation software version", 400)
    if value["origin"] not in ("local", "imported"):
        raise ValueError("evaluation origin must be local or imported")
    for key in ("fit_content_hash", "source_fit_content_hash", "training_dataset_hash", "evaluation_dataset_hash"):
        if not isinstance(value[key], str) or re.fullmatch(r"[0-9a-f]{64}", value[key]) is None:
            raise ValueError("invalid evaluation input hash")
    if value["origin"] == "local":
        if value["imported_from_hash"] is not None or value["source_fit_content_hash"] != value["fit_content_hash"]:
            raise ValueError("local evaluation must identify the exact fit it evaluated")
    elif (not isinstance(value["imported_from_hash"], str) or
          re.fullmatch(r"[0-9a-f]{64}", value["imported_from_hash"]) is None):
        raise ValueError("imported evaluation must retain its supplied record hash")
    if (value["fit_id"] != fit["id"] or value["fit_content_hash"] != fit["content_hash"] or
            value["training_batch_revision_id"] != fit["batch_revision_id"] or
            value["training_batch_revision_id"] != training_batch["id"] or
            value["training_dataset_hash"] != training_batch["content_hash"] or
            value["evaluation_batch_revision_id"] != evaluation_batch["id"] or
            value["evaluation_dataset_hash"] != evaluation_batch["content_hash"]):
        raise ValueError("evaluation input identity or hash does not match its frozen records")
    if (value["model"] != fit["options"]["model"] or
            data.canonical(value["coefficients"]) != data.canonical(fit["coefficients"]) or
            value["training_provenance"] != training_batch["source"]["provenance"] or
            value["evaluation_provenance"] != evaluation_batch["source"]["provenance"]):
        raise ValueError("evaluation law or declared provenance differs from its inputs")
    if value["physical_validation"] != "unknown" or value["experimental_independence"] != "unknown":
        raise ValueError("evaluation cannot assert physical validation or experimental independence")
    expected = _evidence(fit, training_batch, evaluation_batch)
    # Preserved measurement inputs are exact data, not rounded computation.
    # A tolerance here could accept a resealed record with changed stress or
    # stretch while it still points to the original immutable dataset hash.
    source_keys = ("row_number", "mode", "specimen_id", "included", "exclusion_reason", "stretch", "measured_pa")
    if not isinstance(value["rows"], list) or len(value["rows"]) != len(expected["rows"]):
        raise ValueError("evaluation must retain every source row in order")
    for actual, original in zip(value["rows"], expected["rows"]):
        if (not isinstance(actual, dict) or not set(source_keys) <= set(actual) or
                data.canonical({key: actual[key] for key in source_keys}) !=
                data.canonical({key: original[key] for key in source_keys})):
            raise ValueError("evaluation row inputs differ from the exact saved dataset")
    if not _same_evidence({key: value[key] for key in expected}, expected):
        raise ValueError("evaluation rows, predictions, statistics or overlap evidence disagree with its inputs")
    if not isinstance(value["notes"], list) or len(value["notes"]) > 32:
        raise ValueError("evaluation notes must be a bounded list")
    for note in value["notes"]:
        data.text(note, "evaluation note")
    data._hash(value)
