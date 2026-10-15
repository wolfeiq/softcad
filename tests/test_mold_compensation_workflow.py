"""Schema-4 persistence and HTTP export contracts without numerical builders.

The compensation arithmetic is real; field transforms, diagnostics and meshing
are controlled here. Geometry acceptance is separate and does not prove cure fit.
"""

import copy
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from softcad.api import export, store as storage
from softcad.fabrication_settings import validate_fabrication_settings, validate_mold_compensation
from softcad.tree import Document

from test_mold_recipe_workflow import (
    project as recipe_project, command, download, manifest, receive, reply,
    settings as old_settings,
)
from test_mold_channels_workflow import project as channel_project, settings as channel_settings


def compensation(**updates):
    return {"kind": "linear", "shrinkage": .03, "about_xyz_mm": [12, -7, 5]} | updates


def settings(value="default"):
    result = channel_settings()
    result["schema_version"] = 4
    result["mold"]["compensation"] = compensation() if value == "default" else value
    result["mold"]["pins"]["centres_uv_mm"] = [[17, -8]]
    result["mold"]["position_mm"] = 2
    result["mold"]["cavity_offset_mm"] = .4
    return result


@pytest.fixture
def project(channel_project, monkeypatch):
    client, record, fresh, calls = channel_project
    nominal, enlarged = object(), object()
    monkeypatch.setattr(export, "_compile_with_document",
                        lambda pid: (nominal, export._record(pid).document))

    def transform(field, fraction, kind, *, about):
        assert field is nominal
        calls.append(("compensate", fraction, kind, list(about)))
        return enlarged

    mold = export.two_part_mold
    diagnostic = export.detect_undercuts

    def build(field, *args, **kwargs):
        calls.append(("field", "enlarged" if field is enlarged else "nominal"))
        return mold(field, *args, **kwargs)

    def inspect(field, *args, **kwargs):
        calls.append(("diagnostic", "enlarged" if field is enlarged else "nominal"))
        return diagnostic(field, *args, **kwargs)

    monkeypatch.setattr(export, "compensate", transform)
    monkeypatch.setattr(export, "two_part_mold", build)
    monkeypatch.setattr(export, "detect_undercuts", inspect)
    return client, record, fresh, calls


@pytest.mark.parametrize("value", [None, compensation(), compensation(kind="volumetric", shrinkage=.2),
                                    compensation(shrinkage=0), compensation(shrinkage=.05)])
def test_explicit_convention_fraction_and_center_are_detached(value):
    original = copy.deepcopy(value)
    checked = validate_mold_compensation(value)
    assert checked == original
    if value is not None:
        value["about_xyz_mm"][0] = 999
        assert checked == original


@pytest.mark.parametrize("key,value", [
    ("kind", "auto"), ("kind", []), ("shrinkage", True), ("shrinkage", "0.01"),
    ("shrinkage", -.01), ("shrinkage", 1), ("shrinkage", .051),
    ("shrinkage", float("nan")), ("shrinkage", float("inf")),
    ("about_xyz_mm", None), ("about_xyz_mm", [1, 2]), ("about_xyz_mm", [0, 0, 0, 0]),
    ("about_xyz_mm", [True, 0, 0]), ("about_xyz_mm", [1e300, 0, 0]),
    ("about_xyz_mm", [float("nan"), 0, 0]), ("extra", 1),
])
def test_invalid_compensation_refuses_without_document_changes(key, value):
    doc = Document()
    doc.set_fabrication_settings(settings())
    before = doc.to_json()
    bad = settings()
    bad["mold"]["compensation"][key] = value
    with pytest.raises(ValueError):
        doc.set_fabrication_settings(bad)
    assert doc.to_json() == before


@pytest.mark.parametrize("value", [{}, [], True, {"kind": "linear", "shrinkage": .01},
                                    compensation(kind="volumetric", shrinkage=1)])
def test_incomplete_compensation_does_not_infer_missing_inputs(value):
    with pytest.raises(ValueError):
        validate_mold_compensation(value)


def test_schema_versions_are_not_silently_promoted_or_downgraded():
    for legacy in (old_settings(), channel_settings()):
        assert validate_fabrication_settings(legacy) == legacy
        assert "compensation" not in legacy["mold"]
        legacy["schema_version"] = 4
        with pytest.raises(ValueError):
            validate_fabrication_settings(legacy)
    for version in (2, 3):
        bad = settings()
        bad["schema_version"] = version
        with pytest.raises(ValueError):
            validate_fabrication_settings(bad)
    draft_only = {"schema_version": 4, "draft": channel_settings()["draft"]}
    assert validate_fabrication_settings(draft_only) == draft_only


def test_compensation_survives_sibling_save_undo_checkpoints_variants_and_restart(project):
    client, record, fresh, _ = project
    main = record.active_variant_id
    legacy = channel_settings()
    fresh.set_fabrication_settings(record.id, legacy, record.revision_id)
    old = fresh.save_revision(record.id, "Before compensation", record.revision_id)
    old_bytes = fresh.revision_source(record.id, old["id"])
    configured = settings()
    changed = copy.deepcopy(configured)
    changed["draft"]["required_degrees"] = 4
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        assert command(socket, record, "set_fabrication_settings", settings=configured)["fabrication_settings"] == configured
        command(socket, record, "set_fabrication_settings", settings=changed)
        assert record.document.fabrication_settings["mold"] == configured["mold"]
        command(socket, record, "undo")
        assert record.document.fabrication_settings == configured
        command(socket, record, "redo")
        command(socket, record, "create_variant", name="No compensation", source="current")
        other = record.active_variant_id
        command(socket, record, "set_fabrication_settings", settings=settings(None))
        target = next(v for v in fresh.list_variants(record.id)["variants"] if v["id"] == main)
        command(socket, record, "switch_variant", variant_id=main,
                expected_target_revision_id=target["head_revision_id"])
        assert record.document.fabrication_settings == changed
        command(socket, record, "restore_revision", revision_id=old["id"])
        assert record.document.fabrication_settings == legacy
        command(socket, record, "undo")
        assert record.document.fabrication_settings == changed
    restored = storage.ProjectStore(fresh.directory).get(record.id)
    assert restored.document.fabrication_settings == changed
    other_head = next(v for v in restored.variants if v.id == other)
    assert Document.from_json(other_head.document_json).fabrication_settings == settings(None)
    assert fresh.revision_source(record.id, old["id"]) == old_bytes


@pytest.mark.parametrize("kind,fraction,factor", [("linear", .03, 1/.97),
                                                ("volumetric", .12, .88 ** (-1/3))])
def test_export_compensates_part_before_offset_and_keeps_world_inputs_and_identity(project, kind, fraction, factor):
    client, record, fresh, calls = project
    inputs = compensation(kind=kind, shrinkage=fraction)
    saved = settings(inputs)
    fresh.set_fabrication_settings(record.id, saved, record.revision_id)
    before = record.document.to_json(), record.revision_id, record.active_variant_id
    response = download(client, record)
    result, archive = manifest(response)
    assert ("compensate", fraction, kind, [12, -7, 5]) in calls
    assert ("field", "enlarged") in calls and ("diagnostic", "enlarged") in calls
    mold = next(c for c in calls if c[0] == "mold")
    assert mold[1] == ("z", 2)
    assert mold[2]["shrink"] == .4 and mold[2]["wall"] == saved["mold"]["wall_mm"]
    assert mold[2]["pin_clearance"] == saved["mold"]["pins"]["clearance_mm"]
    assert mold[2]["seat_clearance"] == saved["mold"]["seat_clearance_mm"]
    assert mold[2]["sprues"][1] == saved["mold"]["channels"]
    assert next(c for c in calls if c[0] == "pins")[1] == [(17., -8., 2.)]
    evidence = result["compensation"]
    assert evidence["factor"] == pytest.approx(factor, rel=1e-14)
    assert evidence["equivalent_linear_fraction"] == pytest.approx(1-1/factor)
    assert evidence["equivalent_volumetric_fraction"] == pytest.approx(1-1/factor**3)
    for key, value in inputs.items():
        assert evidence[key] == value
    assert result["schema_version"] == 3 and result["kind"] == "cure_compensated_two_part_mold"
    assert result["saved_recipe"] == saved["mold"]
    assert result["revision_id"] == response.headers["X-Design-Revision"] == before[1]
    assert result["active_variant_id"] == before[2]
    canonical = json.dumps(json.loads(before[0]), sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode()
    assert result["source_document"]["sha256"] == hashlib.sha256(canonical).hexdigest()
    assert result["qualification"]["physical_shrinkage"] == "unknown"
    assert result["qualification"]["certifiable"] is False
    assert "compensated-part" in result["diagnostics"]["undercuts"]["basis"]
    assert "nominal part preview" in archive.read("undercut_report.txt").decode()
    for item in result["members"]:
        assert hashlib.sha256(archive.read(item["name"])).hexdigest() == item["sha256"]
    assert record.document.to_json() == before[0] and record.active_job is None


@pytest.mark.parametrize("value", [None, compensation(shrinkage=0)])
def test_off_or_zero_retains_nominal_geometry_and_insert_seats(project, monkeypatch, value):
    client, record, fresh, calls = project
    sentinel = object()
    monkeypatch.setattr(Document, "inclusions", lambda self: [sentinel])
    fresh.set_fabrication_settings(record.id, settings(value), record.revision_id)
    result, _ = manifest(download(client, record))
    assert not any(c[0] == "compensate" for c in calls)
    assert ("field", "nominal") in calls
    assert next(c for c in calls if c[0] == "mold")[2]["inclusions"] == [sentinel]
    assert result["kind"] == "nominal_two_part_mold"
    if value is None:
        assert result["compensation"] is None
    else:
        assert result["compensation"]["factor"] == 1


def test_positive_compensation_refuses_rigid_inserts_before_molding_and_clears_job(project, monkeypatch):
    client, record, fresh, calls = project
    monkeypatch.setattr(Document, "inclusions", lambda self: [object()])
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    response = download(client, record)
    assert response.status_code == 400 and "constrained" in response.json()["detail"]
    assert not any(c[0] in ("compensate", "mold") for c in calls)
    assert record.active_job is None


@pytest.mark.parametrize("action", ["cancel", "edit", "switch"])
def test_admitted_compensation_is_immutable_and_changed_or_cancelled_zip_refuses(project, monkeypatch, action):
    client, record, fresh, calls = project
    main = record.active_variant_id
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    fresh.create_variant(record.id, "Compensated variant", "current", record.revision_id)
    admitted = record.revision_id
    entered, release = threading.Event(), threading.Event()
    original = export._build_saved_mold

    def blocked(pid):
        entered.set()
        assert release.wait(8)
        return original(pid)

    monkeypatch.setattr(export, "_build_saved_mold", blocked)
    with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
        reply(socket)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(download, client, record)
            try:
                assert entered.wait(5)
                job = receive(socket, "job_state", lambda m: m["job"] is not None)["job"]
                if action == "cancel":
                    socket.send_json({"type": "cancel", "job_id": job["id"]})
                    receive(socket, "job_state", lambda m: m["job"] and m["job"]["state"] == "cancelling")
                elif action == "edit":
                    command(socket, record, "set_fabrication_settings", settings=settings(None))
                else:
                    target = next(v for v in fresh.list_variants(record.id)["variants"] if v["id"] == main)
                    command(socket, record, "switch_variant", variant_id=main,
                            expected_target_revision_id=target["head_revision_id"])
                assert download(client, record).status_code == 409
            finally:
                release.set()
            response = future.result(timeout=5)
            assert response.status_code == 409
            assert response.headers["X-Design-Revision"] == admitted
        assert ("compensate", .03, "linear", [12, -7, 5]) in calls
        assert record.active_job is None
