"""Frozen-fit evaluation oracles use analytical stresses, never an optimizer.

Synthetic fixtures carry unknown physical validation and no numerical-fit
qualification. Formula checks are distinct from material validity evidence.
"""

import copy
import math

import pytest

from softcad.materials import batches


def analytical_stress(model, coefficients, stretch, mode):
    """Independent incompressible engineering-stress expressions."""
    l = stretch
    if mode == "uniaxial":
        invariant = l * l + 2 / l
        factor = 2 * (l - l ** -2)
        ogden_exponent = lambda alpha: -alpha / 2 - 1
    elif mode == "equibiaxial":
        invariant = 2 * l * l + l ** -4
        factor = 2 * (l - l ** -5)
        ogden_exponent = lambda alpha: -2 * alpha - 1
    elif mode == "planar":
        invariant = l * l + 1 + l ** -2
        factor = 2 * (l - l ** -3)
        ogden_exponent = lambda alpha: -alpha - 1
    else:
        raise AssertionError(mode)
    if model == "ogden":
        return sum(coefficients[f"mu{i}"] * (l ** (coefficients[f"alpha{i}"] - 1)
                   - l ** ogden_exponent(coefficients[f"alpha{i}"]))
                   for i in range(1, 1 + sum(key.startswith("mu") for key in coefficients)))
    if model == "neo_hookean":
        return factor * coefficients["C10"]
    d = invariant - 3
    return factor * (coefficients["C10"] + coefficients["C20"] * (2 * d)
                     + coefficients["C30"] * (3 * d * d))


def make_dataset(rows, name="Evaluation", unit="Pa", provenance="synthetic"):
    """Rows are CSV tuples; optional fields preserve invalid excluded text."""
    csv = "stretch,stress,mode,specimen_id,included,exclusion_reason\n"
    for row in rows:
        values = list(row)
        if len(values) == 4:
            values += ["true", ""]
        csv += ",".join(str(value) for value in values) + "\n"
    return batches.make_batch(batches.empty_catalog(), {
        "name": name, "csv": csv, "stress_unit": unit, "stretch_unit": "ratio",
        "provenance": provenance, "metadata": {"notes": "Synthetic analytical fixture"},
    })


def frozen_fit(model="neo_hookean", coefficients=None, modes=("uniaxial",), stretches=(1., 2.)):
    if coefficients is None:
        coefficients = {"C10": 100.}
    rows = [(l, analytical_stress(model, coefficients, l, mode), mode, "training-" + mode)
            for mode in modes for l in stretches]
    training = make_dataset(rows, name="Training")
    ordered_modes = [mode for mode in batches.MODES if mode in modes]
    predictions = [{"row_number": row["row_number"], "mode": row["mode"],
                    "specimen_id": row["specimen_id"], "stretch": row["stretch"],
                    "measured_pa": row["stress_pa"], "predicted_pa": row["stress_pa"],
                    "residual_pa": 0.} for row in training["rows"]]
    terms = sum(key.startswith("mu") for key in coefficients) if model == "ogden" else 1
    modulus = (1.5 * sum(coefficients[f"mu{i}"] * coefficients[f"alpha{i}"] for i in range(1, terms + 1))
               if model == "ogden" else 6 * coefficients["C10"])
    fitted = batches.seal({
        "schema_version": 1, "id": "0123456789abcdef0123456789abcdef", "name": "Frozen synthetic law",
        "created_at": "2026-10-15T00:00:00+00:00", "batch_revision_id": training["id"],
        "dataset_hash": training["content_hash"],
        "options": {"model": model, "ogden_terms": terms, "starts": 1, "seed": 1,
                    "nu": None, "rho_kg_m3": None},
        "software_version": "analytical test fixture; no fitting performed", "origin": "local",
        "imported_from_hash": None, "coefficients": copy.deepcopy(coefficients),
        "youngs_modulus_pa": modulus, "modes": ordered_modes,
        "stretch_ranges": {mode: [min(stretches), max(stretches)] for mode in ordered_modes},
        "diagnostics": {"residual_pa": 0., "relative_residual": 0., "uncertainty": {},
                        "well_determined": {key: False for key in coefficients}, "start_agreement": None,
                        "degenerate_terms": False, "at_bounds": False, "redundant_terms": False,
                        "failure_reason": "Synthetic fixture was not fitted", "numerical_checks_passed": False},
        "predictions": predictions, "physical_validation": "unknown", "held_out_validation": "not_performed",
        "notes": ["Synthetic oracle only; this fixture is not material validation."],
    })
    batches.validate_fit(fitted, training)
    return fitted, training


def evaluate(fitted, training, target):
    from softcad.materials.evaluation import compute_evaluation
    before = copy.deepcopy((fitted, training, target))
    result = compute_evaluation(fitted, training, target, "Independent curve check")
    assert (fitted, training, target) == before
    return result


@pytest.mark.parametrize("mode", batches.MODES)
@pytest.mark.parametrize("model,coefficients", [
    ("neo_hookean", {"C10": 100.}),
    ("yeoh", {"C10": 100., "C20": 10., "C30": 2.}),
    ("ogden", {"mu1": 200., "alpha1": 2.}),
])
def test_frozen_models_match_independent_engineering_stress(model, coefficients, mode):
    fitted, training = frozen_fit(model, coefficients, modes=(mode,))
    expected = analytical_stress(model, coefficients, 2., mode)
    target = make_dataset([(2., expected + 3., mode, "second-specimen")])
    result = evaluate(fitted, training, target)
    row = result["rows"][0]
    assert row["predicted_pa"] == pytest.approx(expected)
    assert row["residual_pa"] == pytest.approx(-3.)
    assert result["statistics"]["bias_pa"] == pytest.approx(-3.)
    assert result["fit_content_hash"] == fitted["content_hash"]
    assert result["physical_validation"] == result["experimental_independence"] == "unknown"


def test_metrics_separate_modes_and_have_signed_bias():
    fitted, training = frozen_fit(modes=tuple(batches.MODES))
    target = make_dataset([
        (1., 3., "uniaxial", "u1"), (2., 346., "uniaxial", "u2"),
        (2., 385., "planar", "p"), (2., 373.75, "equibiaxial", "b"),
    ])
    result = evaluate(fitted, training, target)
    u = result["per_mode"]["uniaxial"]
    assert u["count"] == 2
    assert u["rmse_pa"] == pytest.approx(math.sqrt(12.5))
    assert u["mae_pa"] == pytest.approx(3.5)
    assert u["bias_pa"] == pytest.approx(.5)
    assert u["max_abs_error_pa"] == 4.
    assert u["measured_rms_pa"] == pytest.approx(math.sqrt((9 + 346 ** 2) / 2))
    assert u["relative_rmse"] == pytest.approx(math.sqrt(25 / (9 + 346 ** 2)))
    assert result["per_mode"]["planar"]["bias_pa"] == -10.
    assert result["per_mode"]["equibiaxial"]["bias_pa"] == 20.
    assert result["statistics"]["count"] == 4
    assert result["statistics"]["rmse_pa"] == pytest.approx(math.sqrt(525 / 4))


def test_exclusions_preserve_source_order_and_do_not_become_zero_predictions():
    fitted, training = frozen_fit()
    target = make_dataset([
        (2., 350., "uniaxial", "valid"),
        ("bad", "", "uniaxial", "damaged", "false", "sensor broke"),
        (1.5, 100., "uniaxial", "later"),
    ])
    result = evaluate(fitted, training, target)
    assert [row["row_number"] for row in result["rows"]] == [2, 3, 4]
    assert [row["specimen_id"] for row in result["rows"]] == ["valid", "damaged", "later"]
    excluded = result["rows"][1]
    assert excluded["prediction_status"] == excluded["training_coverage"] == "excluded"
    assert excluded["exclusion_reason"] == "sensor broke"
    assert excluded["stretch"] is excluded["measured_pa"] is None
    assert excluded["predicted_pa"] is excluded["residual_pa"] is None
    assert result["statistics"]["count"] == 2
    assert result["counts"]["excluded"] == 1


def test_training_range_is_inclusive_and_new_modes_are_distinct():
    fitted, training = frozen_fit()
    target = make_dataset([
        (.5, 0., "uniaxial", "below"), (1., 0., "uniaxial", "lower"),
        (2., 0., "uniaxial", "upper"), (3., 0., "uniaxial", "above"),
        (1.5, 0., "planar", "new-mode"),
        (100., 0., "planar", "excluded-mode", "false", "bad sample"),
    ])
    result = evaluate(fitted, training, target)
    assert [row["training_coverage"] for row in result["rows"]] == [
        "outside_range", "in_range", "in_range", "outside_range", "unseen_mode", "excluded"]
    assert result["counts"] == dict(total=6, included=5, excluded=1, predicted=5,
                                     failed=0, outside_training_range=2, unseen_mode=1)


def test_overlap_uses_normalized_values_but_does_not_claim_independence():
    fitted, training = frozen_fit()
    target = make_dataset([(2., .350, "uniaxial", "new-identifier"),
                           (1.5, .100, "uniaxial", "training-uniaxial")], unit="kPa")
    result = evaluate(fitted, training, target)
    assert result["overlap"] == dict(same_batch_revision=False, same_source_hash=False,
                                     shared_specimen_ids=["training-uniaxial"], matching_included_rows=1)
    replay = evaluate(fitted, training, training)
    assert replay["overlap"] == dict(same_batch_revision=True, same_source_hash=True,
                                     shared_specimen_ids=["training-uniaxial"], matching_included_rows=2)
    assert replay["statistics"]["rmse_pa"] == 0
    assert replay["physical_validation"] == replay["experimental_independence"] == "unknown"
    assert fitted["held_out_validation"] == "not_performed"


def test_zero_measured_rms_is_not_zero_relative_error():
    fitted, training = frozen_fit()
    result = evaluate(fitted, training, make_dataset([(2., 0., "uniaxial", "zero")]))
    assert result["statistics"]["rmse_pa"] == 350.
    assert result["statistics"]["relative_rmse"] is None
    assert result["statistics"]["relative_rmse_reason"] == "measured RMS is zero"
    assert result["per_mode"]["planar"]["rmse_pa"] is None
    assert result["per_mode"]["planar"]["relative_rmse_reason"] == "no computed samples"


def test_failed_rows_are_retained_and_no_computed_samples_has_null_metrics():
    fitted, training = frozen_fit()
    target = make_dataset([(.01, 1., "uniaxial", "too-small"),
                           (21., 1., "uniaxial", "too-large"),
                           (2., 1e13, "uniaxial", "too-much-stress")])
    result = evaluate(fitted, training, target)
    assert result["counts"]["failed"] == 3
    assert result["counts"]["predicted"] == 0
    assert len(result["rows"]) == 3
    for row in result["rows"]:
        assert row["prediction_status"] == "out_of_operational_range"
        assert row["failure_reason"]
        assert row["predicted_pa"] is row["residual_pa"] is None
    assert result["statistics"]["count"] == 0
    assert result["statistics"]["rmse_pa"] is result["statistics"]["bias_pa"] is None


def test_large_finite_predictions_use_scaled_statistics():
    fitted, training = frozen_fit("yeoh", {"C10": 100., "C20": 0., "C30": 1e298}, stretches=(1.,))
    target = make_dataset([(2., 1., "uniaxial", "huge-finite")])
    result = evaluate(fitted, training, target)
    assert result["rows"][0]["predicted_pa"] == pytest.approx(4.2e299)
    for key in ("rmse_pa", "mae_pa", "bias_pa", "max_abs_error_pa", "relative_rmse"):
        assert result["statistics"][key] == pytest.approx(4.2e299)


def test_nonfinite_prediction_and_relative_overflow_are_explicit():
    fitted, training = frozen_fit("yeoh", {"C10": 100., "C20": 0., "C30": 3e307}, stretches=(1.,))
    result = evaluate(fitted, training, make_dataset([(2., 1., "uniaxial", "overflow")]))
    assert result["rows"][0]["prediction_status"] == "nonfinite"
    assert result["rows"][0]["predicted_pa"] is result["rows"][0]["residual_pa"] is None
    assert result["counts"]["failed"] == 1
    assert result["statistics"]["rmse_pa"] is None
    fitted, training = frozen_fit("yeoh", {"C10": 100., "C20": 0., "C30": 1e298}, stretches=(1.,))
    result = evaluate(fitted, training, make_dataset([(2., 1e-200, "uniaxial", "ratio-overflow")]))
    assert math.isfinite(result["statistics"]["rmse_pa"])
    assert result["statistics"]["relative_rmse"] is None
    assert result["statistics"]["relative_rmse_reason"] == "relative RMSE is not representable"


@pytest.mark.parametrize("path,replacement", [
    (("rows", 0, "predicted_pa"), 0.),
    (("rows", 0, "residual_pa"), 0.),
    (("statistics", "rmse_pa"), 0.),
    (("per_mode", "uniaxial", "count"), 0),
    (("counts", "predicted"), 0),
    (("overlap", "same_source_hash"), True),
    (("physical_validation",), "validated"),
    (("experimental_independence",), "independent"),
    (("evaluation_dataset_hash",), "0" * 64),
    (("fit_content_hash",), "0" * 64),
])
def test_resealing_forged_evidence_does_not_make_it_valid(path, replacement):
    from softcad.materials.evaluation import validate_evaluation
    fitted, training = frozen_fit()
    target = make_dataset([(2., 300., "uniaxial", "second")])
    result = evaluate(fitted, training, target)
    validate_evaluation(result, fitted, training, target)
    cursor = result
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = replacement
    forged = batches.seal(result)
    with pytest.raises(ValueError):
        validate_evaluation(forged, fitted, training, target)


@pytest.mark.parametrize("key,replacement", [("stretch", 2. + 1e-11), ("measured_pa", 0.)])
def test_preserved_source_values_require_exact_identity_even_below_numeric_tolerance(key, replacement):
    from softcad.materials.evaluation import validate_evaluation
    fitted, training = frozen_fit()
    target = make_dataset([(2., 1e-10, "uniaxial", "tiny-value")])
    result = evaluate(fitted, training, target)
    result["rows"][0][key] = replacement
    with pytest.raises(ValueError):
        validate_evaluation(batches.seal(result), fitted, training, target)
