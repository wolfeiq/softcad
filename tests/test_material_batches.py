"""Small material-data fixtures exercise units, immutable evidence and import trust."""

import copy
import hashlib

import pytest

from softcad.materials import batches


def source(**changes):
    return {"name": "Silicone test batch", "csv":
            "stretch,stress,mode,specimen_id,included,exclusion_reason\n"
            "1,0,uniaxial,A,true,\n1.5,42.22222222222222,uniaxial,A,true,\n"
            "2,70,uniaxial,B,true,\nmissing,bad,uniaxial,B,false,load cell disconnected\n",
            "stress_unit": "kPa", "stretch_unit": "ratio", "provenance": "synthetic",
            "metadata": {"temperature_c": None, "calibration": None, "notes": "test fixture"}, **changes}


def options(**changes):
    return {"model": "neo_hookean", "ogden_terms": 1, "starts": 1, "seed": 12,
            "nu": None, "rho_kg_m3": None, **changes}


def catalog_with_batch(**changes):
    catalog = batches.empty_catalog()
    batch = batches.make_batch(catalog, source(**changes))
    catalog["batches"].append(batch)
    return catalog, batch


def test_preview_retains_original_values_exclusions_and_exact_unit_conversion():
    payload = source()
    result = batches.preview(payload)
    assert result["valid"], result["errors"]
    assert result["source_hash"] == hashlib.sha256(payload["csv"].encode()).hexdigest()
    assert result["included_count"] == 3 and result["excluded_count"] == 1
    assert result["rows"][2]["original"]["stress"] == "70"
    assert result["rows"][2]["stress_pa"] == 70000
    assert result["rows"][3]["stretch"] is None
    assert result["rows"][3]["stress_pa"] is None
    assert result["rows"][3]["exclusion_reason"] == "load cell disconnected"
    assert result["rows"][3]["original"]["stress"] == "bad"
    assert result["rows"][1]["specimen_id"] == "A"
    assert result["rows"][2]["specimen_id"] == "B"


@pytest.mark.parametrize("csv", [
    "stretch,stress,mode,specimen_id\n0,1,uniaxial,A",
    "stretch,stress,mode,specimen_id\nnan,1,uniaxial,A",
    "stretch,stress,mode,specimen_id\n1,inf,uniaxial,A",
    "stretch,stress,mode,specimen_id\n1,1,shear,A",
    "stretch,stress,mode,specimen_id\n1,1,uniaxial,",
    "stretch,stress,mode,specimen_id\n1,1,uniaxial,A,extra",
    "stretch,stress,mode,specimen_id\n1,1,uniaxial",
    "stretch,stress,mode,specimen_id,included\n1,1,uniaxial,A,false",
    "stretch,stress,mode,specimen_id,included\n1,1,uniaxial,A,yes",
    "stretch,stress,stress,mode,specimen_id\n1,1,1,uniaxial,A",
    "stretch,stress,mode,specimen_id\n",
])
def test_invalid_csv_reports_errors_without_mutating_input(csv):
    payload = source(csv=csv)
    before = copy.deepcopy(payload)
    result = batches.preview(payload)
    assert result["valid"] is False and result["errors"]
    assert payload == before
    with pytest.raises(ValueError):
        batches.make_batch(batches.empty_catalog(), payload)


@pytest.mark.parametrize("key,value", [("stress_unit", "psi"), ("stretch_unit", "percent"),
    ("provenance", "validated"), ("metadata", {"temperature_c": True}),
    ("metadata", {"calibration": 12}), ("metadata", {"unexpected": "value"}),
    ("stress_unit", []), ("provenance", {}), ("name", " ")])
def test_malformed_source_is_refused_as_validation_error(key, value):
    with pytest.raises(ValueError):
        batches.preview(source(**{key: value}))


def test_immutable_revision_retains_parent_and_new_source_hash():
    catalog, first = catalog_with_batch()
    before = copy.deepcopy(first)
    second = batches.make_batch(catalog, source(parent_revision_id=first["id"],
        csv=source()["csv"].replace("2,70,", "2,71,")))
    assert first == before
    assert second["batch_id"] == first["batch_id"]
    assert second["parent_revision_id"] == first["id"]
    assert second["id"] != first["id"]
    assert second["source_hash"] != first["source_hash"]
    assert second["content_hash"] != first["content_hash"]
    catalog["batches"].append(second)
    assert batches.validate_catalog(catalog) == catalog
    with pytest.raises(ValueError, match="already exists"):
        batches.make_batch(catalog, source())
    with pytest.raises(ValueError, match="parent"):
        batches.make_batch(catalog, source(name="Other", parent_revision_id=first["id"]))


def test_curve_fit_preserves_samples_ranges_options_and_unknown_evidence():
    catalog, batch = catalog_with_batch()
    fit = batches.compute_fit(batch, "NH fit", options(nu=.49, rho_kg_m3=1100))
    batches.validate_fit(fit, batch)
    assert fit["coefficients"]["C10"] == pytest.approx(20000)
    assert fit["youngs_modulus_pa"] == pytest.approx(120000)
    assert fit["batch_revision_id"] == batch["id"]
    assert fit["dataset_hash"] == batch["content_hash"]
    assert fit["options"] == options(nu=.49, rho_kg_m3=1100)
    assert fit["modes"] == ["uniaxial"]
    assert fit["stretch_ranges"] == {"uniaxial": [1, 2]}
    assert [p["row_number"] for p in fit["predictions"]] == [2, 3, 4]
    assert fit["predictions"][2]["predicted_pa"] == pytest.approx(70000)
    assert fit["physical_validation"] == "unknown"
    assert fit["held_out_validation"] == "not_performed"
    catalog["fits"].append(fit)
    assert batches.summary(catalog)["fits"][0]["comparison_available"] is False
    catalog["reviewed_fit_ids"].append(fit["id"])
    assert batches.summary(catalog)["fits"][0]["comparison_available"] is True


def test_mixed_modes_use_their_own_ranges_and_independent_neo_hookean_curves():
    lines = ["stretch,stress,mode,specimen_id"]
    for mode, stretches in (("uniaxial", [1.1, 1.4, 2]),
                            ("equibiaxial", [1.05, 1.2, 1.5]),
                            ("planar", [1.2, 1.6, 2.2])):
        for stretch in stretches:
            power = {"uniaxial": -2, "equibiaxial": -5, "planar": -3}[mode]
            stress = 40000 * (stretch - stretch ** power)
            lines.append(f"{stretch},{stress},{mode},{mode}-sample")
    _, batch = catalog_with_batch(csv="\n".join(lines), stress_unit="Pa")
    fit = batches.compute_fit(batch, "Three modes", options())
    assert fit["coefficients"]["C10"] == pytest.approx(20000)
    assert fit["stretch_ranges"] == {"uniaxial": [1.1, 2], "equibiaxial": [1.05, 1.5], "planar": [1.2, 2.2]}
    assert max(abs(p["residual_pa"]) for p in fit["predictions"]) < 1e-7


def test_imported_fit_is_retained_but_review_cannot_enable_comparison():
    original, batch = catalog_with_batch()
    fit = batches.compute_fit(batch, "NH fit", options(nu=.49, rho_kg_m3=1100))
    original["fits"].append(fit)
    original["reviewed_fit_ids"].append(fit["id"])
    exported = batches.bundle(original)
    imported = batches.import_bundle(batches.empty_catalog(), exported)
    assert imported["batches"] == original["batches"]
    assert imported["reviewed_fit_ids"] == []
    saved = imported["fits"][0]
    assert saved["origin"] == "imported"
    assert saved["imported_from_hash"] == fit["content_hash"]
    assert saved["diagnostics"]["numerical_checks_passed"] is False
    assert saved["predictions"] == fit["predictions"]
    imported["reviewed_fit_ids"].append(saved["id"])
    assert batches.summary(imported)["fits"][0]["comparison_available"] is False
    assert exported["fits"][0] == fit


def test_rehashing_tampered_converted_rows_does_not_bypass_original_csv_check():
    catalog, batch = catalog_with_batch()
    batch["rows"][2]["stress_pa"] = 42
    catalog["batches"][0] = batches.seal(batch)
    with pytest.raises(ValueError, match="original CSV"):
        batches.import_bundle(batches.empty_catalog(), batches.bundle(catalog))


def test_fit_cannot_change_dataset_or_claim_physical_validation_even_with_new_hash():
    catalog, batch = catalog_with_batch()
    fit = batches.compute_fit(batch, "NH fit", options())
    for key, value in (("dataset_hash", "f" * 64), ("physical_validation", "passed"),
                       ("held_out_validation", "passed")):
        forged = batches.seal({**fit, key: value})
        with pytest.raises(ValueError):
            batches.validate_fit(forged, batch)


def test_unknown_density_and_poisson_ratio_remain_unknown_and_not_usable():
    catalog, batch = catalog_with_batch()
    fit = batches.compute_fit(batch, "Properties unknown", options())
    catalog["fits"].append(fit)
    catalog["reviewed_fit_ids"].append(fit["id"])
    assert batches.summary(catalog)["fits"][0]["comparison_available"] is False
    assert fit["options"]["nu"] is None and fit["options"]["rho_kg_m3"] is None


@pytest.mark.parametrize("key,value", [("nu", True), ("nu", .5), ("rho_kg_m3", 0),
    ("starts", 25), ("seed", -1), ("ogden_terms", True), ("model", {})])
def test_invalid_fit_options_are_validation_errors(key, value):
    with pytest.raises(ValueError):
        batches.fit_options(options(**{key: value}))


def test_distinct_named_roots_cannot_share_one_batch_identity():
    catalog, first = catalog_with_batch()
    second = batches.make_batch(catalog, source(name="Second batch"))
    second["batch_id"] = first["batch_id"]
    catalog["batches"].append(batches.seal(second))
    with pytest.raises(ValueError):
        batches.validate_catalog(catalog)


@pytest.mark.parametrize("field", ["predictions", "modulus", "residual"])
def test_resealed_fit_cannot_disagree_with_its_law_or_training_residual(field):
    _, batch = catalog_with_batch()
    fit = batches.compute_fit(batch, "NH fit", options())
    if field == "predictions":
        fit["predictions"][1]["predicted_pa"] += 1000
        fit["predictions"][1]["residual_pa"] += 1000
    elif field == "modulus":
        fit["youngs_modulus_pa"] *= 2
    else:
        fit["diagnostics"]["residual_pa"] = 1000
    with pytest.raises(ValueError):
        batches.validate_fit(batches.seal(fit), batch)
