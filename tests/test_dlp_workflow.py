"""Saved DLP inputs and real HTTP/WS with a controlled four-voxel volume.

No geometry grids, meshing, solver, printer or physical measurements run here.
PNG serialization, interpolation, persistence and coordination are real.
"""

import hashlib
import io
import json
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import imageio.v3 as iio
import numpy as np
import pytest

from softcad.api import export, store as storage
from softcad.dlp_calibration import calibration_details, validate_dlp_recipe
from softcad.fab.volume import DoseCalibration, VoxelGrid, sample_volume
from softcad.fabrication_settings import validate_fabrication_settings
from softcad.tree import Document

from test_mold_recipe_workflow import project as base_project, command, receive, reply
from test_mold_compensation_workflow import settings as compensated_settings


def recipe(**updates):
    value = {"printer": "Synthetic protocol fixture", "resin": "Not a measured resin",
             "process": "Synthetic values for software tests only", "source": "test_dlp_workflow.py",
             "modulus_unit": "kPa", "csv": "modulus,level\n1000,200\n10,20\n",
             "provenance": "measured_user_declared", "spacing_mm": .25}
    value.update(updates)
    return value


def settings(**updates):
    result = compensated_settings()
    result["schema_version"] = 5
    result["dlp"] = recipe(**updates)
    return result


def headers(record):
    return {"X-Design-Revision": record.revision_id, "X-Project-Revision": str(record.revision),
            "X-Request-ID": "dlp-test"}


def post(client, record, route="volume-recipe", body=None, **kwargs):
    return client.post(f"/export/{record.id}/{route}", json={} if body is None else body,
                       headers=kwargs.pop("headers", headers(record)), **kwargs)


@pytest.fixture
def project(base_project, monkeypatch):
    client, record, fresh, calls = base_project
    inside = np.array([[[True], [True]], [[True], [False]]])
    grid = VoxelGrid(inside, np.array([2., 3., 4.]), np.array([.25, .25, .25]))
    material = SimpleNamespace(youngs_modulus=lambda points: np.array([1e4, 1e5, 1e6]),
                               palette=[SimpleNamespace(name="test")])
    field = SimpleNamespace(material=material)
    monkeypatch.setattr(export, "_compile", lambda pid: field)
    monkeypatch.setattr(export, "_compile_with_document", lambda pid: (field, export._record(pid).document))

    def sampled(*args, **kwargs):
        calls.append(("sample", kwargs))
        return grid

    monkeypatch.setattr(export, "sample_volume", sampled)
    yield client, record, fresh, calls, material


def test_declared_units_raw_row_order_and_exact_source_identity():
    raw = '\ufeffmodulus,level\r\n"1",200\r\n\r\n"0.01",20\r\n'
    checked = validate_dlp_recipe(recipe(csv=raw, modulus_unit="MPa"))
    details = calibration_details(checked)
    assert checked["csv"] == raw
    assert details["moduli_pa"] == [1e6, 1e4]
    assert details["levels"] == [200, 20]
    assert details["range_pa"] == [1e4, 1e6]
    assert details["source_sha256"] == hashlib.sha256(raw.encode("utf-8")).hexdigest()
    assert details["physical_validation"] == "unknown"
    changed = calibration_details(validate_dlp_recipe(recipe(csv=raw, modulus_unit="kPa")))
    assert changed["moduli_pa"] == [1e3, 10]
    assert changed["source_sha256"] == details["source_sha256"]
    assert changed["calibration_sha256"] != details["calibration_sha256"]
    another_process = calibration_details(validate_dlp_recipe({**checked, "process": "Other exposure process"}))
    assert another_process["calibration_sha256"] != details["calibration_sha256"]


@pytest.mark.parametrize("key,value", [
    ("printer", ""), ("resin", "  "), ("process", None), ("source", 3),
    ("modulus_unit", "GPa"), ("modulus_unit", []), ("modulus_unit", {}),
    ("provenance", "verified"), ("provenance", True),
    ("spacing_mm", 0), ("spacing_mm", -1), ("spacing_mm", True),
    ("spacing_mm", float("nan")), ("spacing_mm", float("inf")),
    ("csv", "modulus,level\n10,1\n"), ("csv", "modulus,level\n10,1\n10,2\n"),
    ("csv", "modulus,level\n0,1\n10,2\n"), ("csv", "modulus,level\nNaN,1\n10,2\n"),
    ("csv", "modulus,level\n1,1\ninf,2\n"), ("csv", "modulus,level\n1,1.5\n10,2\n"),
    ("csv", "modulus,level\n1,-1\n10,2\n"), ("csv", "modulus,level\n1,256\n10,2\n"),
    ("csv", "E,level\n1,1\n10,2\n"), ("csv", "modulus,level\n1,1,3\n10,2\n"),
    ("csv", "modulus,level\n1e308,1\n1,2\n"),
    ("csv", "modulus,level\n" + "\n" * 65536),
    ("csv", "modulus,level\n" + "\n".join(f"{i+1},1" for i in range(257))),
], ids=lambda value: repr(value)[:60])
def test_invalid_saved_inputs_are_rejected_without_changing_document(key, value):
    document = Document()
    document.set_fabrication_settings(settings())
    before = document.to_json()
    bad = settings(**{key: value})
    with pytest.raises(ValueError):
        document.set_fabrication_settings(bad)
    assert document.to_json() == before


def test_schema5_preserves_siblings_and_historical_versions():
    both = settings()
    assert validate_fabrication_settings(both) == both
    only = {"schema_version": 5, "dlp": recipe()}
    assert validate_fabrication_settings(only) == only
    old = compensated_settings()
    assert validate_fabrication_settings(old) == old
    assert "dlp" not in old
    with pytest.raises(ValueError):
        validate_fabrication_settings({**old, "dlp": recipe()})
    with pytest.raises(ValueError):
        validate_fabrication_settings({**only, "unknown": 1})


@pytest.mark.parametrize("moduli,levels", [([1, 1], [0, 255]), ([0, 1], [0, 255]),
    ([1, float("nan")], [0, 255]), ([1, 2], [0, 256]), ([1, 2], [0, 1.5]),
    ([True, 2], [0, 255]), ([1, 2], [False, 255])])
def test_core_rejects_invalid_calibration_pairs(moduli, levels):
    with pytest.raises(ValueError):
        DoseCalibration(moduli, levels)


def test_log_interpolation_and_legacy_clipping_with_strict_saved_range():
    calibration = DoseCalibration([1e6, 1e4], [200, 20])
    assert calibration.to_grayscale(np.array([1e4, 1e5, 1e6])).tolist() == [20, 110, 200]
    assert calibration.to_grayscale(np.array([1e3, 1e7])).tolist() == [20, 200]
    for value in (1e3, 1e7, float("nan"), float("inf"), 0):
        with pytest.raises(ValueError):
            calibration.to_grayscale(np.array([value]), strict=True)


def test_indistinguishable_log_knots_are_refused_before_review_or_interpolation():
    a, b = 1e6, np.nextafter(1e6, np.inf)
    assert a != b and np.log10(a) == np.log10(b)
    with pytest.raises(ValueError, match="separation"):
        DoseCalibration([a, b], [0, 255])
    with pytest.raises(ValueError, match="separation"):
        validate_dlp_recipe(recipe(modulus_unit="Pa", csv=f"modulus,level\n{a!r},0\n{float(b)!r},255\n"))


def test_voxel_budget_refuses_before_allocating_or_evaluating_field():
    def field(points):
        raise AssertionError("the refused grid must not reach field evaluation")
    for pitch in (1e-12, 1e-300):
        with pytest.raises(ValueError, match="(?i)(voxel|budget|limit)"):
            sample_volume(field, bounds=([0, 0, 0], [1, 1, 1]), spacing_mm=pitch, max_voxels=1_000_000)
    # A thin shape fits the voxel budget but would create too many ZIP members.
    with pytest.raises(ValueError, match="2048 slices"):
        sample_volume(field, bounds=([0, 0, 0], [.1, .1, 3000]), spacing_mm=1,
                      max_voxels=1_000_000, max_slices=2048)


def test_preview_is_revision_bound_and_does_not_sample_or_save(project):
    client, record, fresh, calls, _ = project
    before = record.document.to_json(), record.revision_id
    result = post(client, record, "dlp-preview", recipe()).json()
    assert result["kind"] == "dlp_calibration_preview"
    assert result["revision_id"] == record.revision_id
    assert result["recipe"] == recipe()
    assert result["calibration"]["moduli_pa"] == [1e6, 1e4]
    assert result["calibration"]["physical_validation"] == "unknown"
    assert (record.document.to_json(), record.revision_id) == before
    assert not calls and record.active_job is None
    stale_headers = headers(record)
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    assert post(client, record, "dlp-preview", recipe(), headers=stale_headers).status_code == 409


def test_wire_settings_history_variants_checkpoint_and_restart(project):
    client, record, fresh, _, _ = project
    main = record.active_variant_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        saved = command(socket, record, "set_fabrication_settings", settings=settings())
        assert saved["fabrication_settings"] == settings()
        checkpoint = fresh.save_revision(record.id, "DLP inputs", record.revision_id)
        checkpoint_bytes = fresh.revision_source(record.id, checkpoint["id"])
        changed = settings(process="Alternative synthetic process")
        command(socket, record, "set_fabrication_settings", settings=changed)
        assert command(socket, record, "undo")["fabrication_settings"] == settings()
        assert command(socket, record, "redo")["fabrication_settings"] == changed
        command(socket, record, "create_variant", name="Other printer", source="current")
        command(socket, record, "set_fabrication_settings", settings=settings(printer="Other test printer"))
        target = next(v for v in fresh.list_variants(record.id)["variants"] if v["id"] == main)
        assert command(socket, record, "switch_variant", variant_id=main,
                       expected_target_revision_id=target["head_revision_id"])["fabrication_settings"] == changed
        assert command(socket, record, "restore_revision", revision_id=checkpoint["id"])["fabrication_settings"] == settings()
    restarted = storage.ProjectStore(fresh.directory).get(record.id)
    assert restarted.document.fabrication_settings == settings()
    assert fresh.revision_source(record.id, checkpoint["id"]) == checkpoint_bytes


def test_export_uses_saved_recipe_and_real_png_pixels(project):
    client, record, fresh, calls, _ = project
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    response = post(client, record)
    assert response.status_code == 200, response.text
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    pixels = iio.imread(archive.read("slice_0000.png"), extension=".png")
    assert pixels.tolist() == [[20, 200], [110, 0]]  # image rows=y, columns=x
    manifest = json.loads(archive.read("manifest.json"))
    assert manifest["revision_id"] == record.revision_id
    assert manifest["recipe"] == recipe()
    assert manifest["calibration"]["physical_validation"] == "unknown"
    assert manifest["calibration"]["source_sha256"] == hashlib.sha256(recipe()["csv"].encode()).hexdigest()
    for item in manifest["members"]:
        assert hashlib.sha256(archive.read(item["name"])).hexdigest() == item["sha256"]
    assert ("sample", {"spacing_mm": .25, "max_voxels": 1_000_000, "max_slices": 2048}) in calls
    assert response.headers["X-Design-Revision"] == record.revision_id
    assert record.active_job is None


def test_bad_saved_export_inputs_and_declared_inserts_do_not_sample(project, monkeypatch):
    client, record, fresh, calls, _ = project
    assert post(client, record).status_code == 409
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    assert post(client, record, body={"spacing_mm": 2}).status_code == 422
    monkeypatch.setattr(Document, "inclusions", lambda document: [object()])
    response = post(client, record)
    assert response.status_code == 400 and "insert" in response.json()["detail"].lower()
    assert not calls


def test_saved_empty_grid_refuses_a_successful_blank_print(project, monkeypatch):
    client, record, fresh, _, _ = project
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    empty = VoxelGrid(np.zeros((1, 1, 1), dtype=bool), np.zeros(3), np.full(3, 100.))
    monkeypatch.setattr(export, "sample_volume", lambda *args, **kwargs: empty)
    response = post(client, record)
    assert response.status_code == 400 and "no inside samples" in response.json()["detail"]
    assert record.active_job is None


def test_saved_range_refusal_is_actionable_and_legacy_invalid_curve_precedes_sampling(project):
    client, record, fresh, calls, material = project
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    material.youngs_modulus = lambda points: np.array([1e3, 1e5, 1e6])
    response = post(client, record)
    assert response.status_code == 400 and "range" in response.json()["detail"].lower()
    assert record.active_job is None
    calls.clear()
    response = post(client, record, "volume", {"mode": "grayscale", "calibration_moduli": [0, 1], "calibration_levels": [0, 255]})
    assert response.status_code == 400
    assert not calls and record.active_job is None


@pytest.mark.parametrize("action", ["cancel", "edit", "switch"])
def test_admitted_calibration_snapshot_refuses_stale_or_cancelled_output(project, monkeypatch, action):
    client, record, fresh, _, _ = project
    main = record.active_variant_id
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    fresh.create_variant(record.id, "DLP alternative", "current", record.revision_id)
    admitted = record.revision_id
    entered, release = threading.Event(), threading.Event()
    original = export._build_saved_volume
    observed = []

    def blocked(pid):
        entered.set()
        assert release.wait(8)
        observed.append(export._record(pid).document.fabrication_settings["dlp"])
        return original(pid)

    monkeypatch.setattr(export, "_build_saved_volume", blocked)
    with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
        reply(socket)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(post, client, record)
            try:
                assert entered.wait(5)
                job = receive(socket, "job_state", lambda m: m["job"] is not None)["job"]
                if action == "cancel":
                    socket.send_json({"type": "cancel", "job_id": job["id"]})
                    receive(socket, "job_state", lambda m: m["job"] and m["job"]["state"] == "cancelling")
                elif action == "edit":
                    command(socket, record, "set_fabrication_settings", settings=settings(process="Changed process"))
                else:
                    target = next(v for v in fresh.list_variants(record.id)["variants"] if v["id"] == main)
                    command(socket, record, "switch_variant", variant_id=main,
                            expected_target_revision_id=target["head_revision_id"])
                assert post(client, record).status_code == 409
            finally:
                release.set()
            response = future.result(timeout=5)
            assert response.status_code == 409
            assert response.headers["X-Design-Revision"] == admitted
    assert observed == [recipe()] and record.active_job is None
