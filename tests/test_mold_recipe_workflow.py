"""Saved recipe persistence and real HTTP/WS with controlled, non-numerical builders.

No field sampling, meshing or solver runs here. Real geometry acceptance lives
separately in test_mold_recipe_geometry.py.
"""

import copy
import hashlib
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import export, routes, store as storage, ws
from softcad.api.app import app
from softcad.fabrication_settings import (
    default_fabrication_settings, default_mold_recipe, mold_pin_positions,
    validate_fabrication_settings, validate_mold_recipe,
)
from softcad.fab.mold import SeatReport, UndercutReport
from softcad.revisions import compare_documents, document_data
from softcad.tree import Document
from softcad.tree.nodes import BoxNode


def recipe(**updates):
    value = default_mold_recipe()
    value.update(updates)
    return value


def settings(*, draft=False, mold=True, **updates):
    result = {"schema_version": 2}
    if draft:
        result["draft"] = default_fabrication_settings()["draft"]
    if mold:
        result["mold"] = recipe(**updates)
    return result


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    document.add(BoxNode(id="box", params={"size": [10, 10, 10]}))
    record = fresh.create("Saved mold recipe", document)

    async def mesh(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})

    monkeypatch.setattr(ws, "_send_mesh", mesh)
    monkeypatch.setattr(ws, "_node_notes", lambda record: {})
    # Use the actual package builder and admission/response path, but no field
    # evaluation, mold construction, diagnostic sampler or STL extraction.
    calls = []
    monkeypatch.setattr(export, "_compile_with_document",
                        lambda pid: (object(), export._record(pid).document))
    monkeypatch.setattr(export, "parting_plane", lambda axis, value: (axis, value))

    def pins(positions, **kwargs):
        calls.append(("pins", positions, kwargs))
        return "controlled pins"

    def mold(field, parting, **kwargs):
        calls.append(("mold", parting, kwargs))
        return SimpleNamespace(core="core", cavity="cavity", seats=())

    monkeypatch.setattr(export, "registration_pins", pins)
    monkeypatch.setattr(export, "two_part_mold", mold)
    monkeypatch.setattr(export, "detect_undercuts",
                        lambda *args, **kwargs: UndercutReport(.125, np.zeros((2, 3)), .75))
    monkeypatch.setattr(export, "seat_reachability", lambda *args, **kwargs: SeatReport())
    monkeypatch.setattr(export, "_stl_bytes",
                        lambda half, resolution: f"controlled {half} at {resolution}".encode())
    with TestClient(app) as client:
        yield client, record, fresh, calls


def receive(socket, kind, predicate=lambda message: True):
    for _ in range(40):
        message = socket.receive_json()
        if message["type"] == kind and predicate(message):
            return message
        if kind == "error":
            assert message["type"] not in {"document", "mesh"}, message
        assert message["type"] != "error", message
    raise AssertionError(f"no {kind} reply")


def reply(socket):
    document, mesh = receive(socket, "document"), receive(socket, "mesh")
    assert document["revision_id"] == mesh["revision_id"]
    return document


def command(socket, record, kind, **values):
    socket.send_json({"type": kind, "request_id": kind,
                      "expected_revision_id": record.revision_id,
                      "expected_variant_activation_id": record.variant_activation_id, **values})
    return reply(socket)


def download(client, record, body=None, headers=None):
    return client.post(f"/export/{record.id}/mold-recipe", json={} if body is None else body,
                       headers=headers if headers is not None else {
                           "X-Design-Revision": record.revision_id,
                           "X-Project-Revision": str(record.revision), "X-Request-ID": "recipe-download"})


def manifest(response):
    assert response.status_code == 200, response.text
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    return json.loads(archive.read("manifest.json")), archive


@pytest.mark.parametrize("saved", [None, default_fabrication_settings(),
                                   settings(draft=True, mold=False), settings(), settings(draft=True)])
def test_schema_roundtrip_preserves_absent_v1_and_v2_without_default_siblings(project, saved):
    _, record, fresh, _ = project
    if saved is not None:
        fresh.set_fabrication_settings(record.id, saved, record.revision_id)
    original = record.document.to_json()
    checkpoint = fresh.save_revision(record.id, "Historical configuration", record.revision_id)
    original_source = fresh.revision_source(record.id, checkpoint["id"])
    restarted = storage.ProjectStore(fresh.directory).get(record.id)
    assert restarted.document.to_json() == original
    assert restarted.document.fabrication_settings == saved
    assert document_data(original) == json.loads(original)
    if saved is None:
        assert "fabrication_settings" not in json.loads(original)
    else:
        assert json.loads(original)["fabrication_settings"] == saved
    assert fresh.revision_source(record.id, checkpoint["id"]) == original_source


def test_recipe_validation_is_detached_maps_each_plane_and_preserves_signed_offset():
    for axis, expected in (("x", [[3., 4., -5.]]), ("y", [[4., 3., -5.]]), ("z", [[4., -5., 3.]])):
        value = recipe(axis=axis, position_mm=3., cavity_offset_mm=-.2)
        value["pins"]["centres_uv_mm"] = [[4., -5.]]
        checked = validate_mold_recipe(value)
        assert mold_pin_positions(checked) == expected
        assert checked["cavity_offset_mm"] == -.2
        value["pins"]["centres_uv_mm"][0][0] = 99.
        assert mold_pin_positions(checked) == expected
    assert default_fabrication_settings()["schema_version"] == 1


@pytest.mark.parametrize("path,value", [
    (("axis",), []), (("axis",), "q"), (("position_mm",), True), (("position_mm",), 1e300),
    (("wall_mm",), 0), (("wall_mm",), -1), (("wall_mm",), float("inf")),
    (("cavity_offset_mm",), float("nan")), (("cavity_offset_mm",), "0"),
    (("seat_clearance_mm",), -.1), (("seat_clearance_mm",), False),
    (("resolution",), 7), (("resolution",), 97), (("resolution",), 32.5), (("resolution",), True),
    (("pins",), None), (("pins", "radius_mm"), 0), (("pins", "height_mm"), -1),
    (("pins", "height_mm"), 1.2e-38), (("pins", "clearance_mm"), -.01),
    (("pins", "clearance_mm"), 1e300), (("pins", "centres_uv_mm"), [[0, 0, 0]]),
    (("pins", "centres_uv_mm"), [[0, 0]] * 33),
    (("pins", "centres_uv_mm"), [[1e30, 0]]), (("pins", "centres_uv_mm"), [[True, 0]]),
    (("pins", "centres_uv_mm"), [[1e-300, 0]]), (("unknown",), 1),
])
def test_invalid_recipe_is_rejected_before_document_mutation(path, value):
    document = Document()
    document.set_fabrication_settings(settings(draft=True))
    before = document.to_json()
    bad = settings(draft=True)
    target = bad["mold"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        document.set_fabrication_settings(bad)
    assert document.to_json() == before


@pytest.mark.parametrize("value", [None, {}, {"schema_version": 2},
    {"schema_version": 2, "mold": None}, {"schema_version": 2, "draft": None},
    {"schema_version": 3, "mold": recipe()}, {"schema_version": True, "mold": recipe()},
    {"schema_version": 1, "mold": recipe()}, {"schema_version": 2, "mold": recipe(), "extra": 1}])
def test_unknown_or_incomplete_configuration_is_not_silently_dropped(value):
    with pytest.raises(ValueError):
        validate_fabrication_settings(value)


def test_sibling_saves_history_checkpoint_restore_variants_and_restart(project):
    client, record, fresh, _ = project
    main = record.active_variant_id
    absent = fresh.save_revision(record.id, "No settings", record.revision_id)
    fresh.set_fabrication_settings(record.id, default_fabrication_settings(), record.revision_id)
    legacy = fresh.save_revision(record.id, "Draft v1", record.revision_id)
    legacy_bytes = fresh.revision_source(record.id, legacy["id"])
    both = settings(draft=True)
    changed = copy.deepcopy(both)
    changed["draft"]["axis"] = "x"
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        retained = object()
        record.last_solve = record.last_report = retained
        before = record.revision_id
        ack = command(socket, record, "set_fabrication_settings", settings=both)
        assert ack["fabrication_settings"] == both
        assert record.revision_id != before and record.last_solve is None and record.last_report is None
        command(socket, record, "set_fabrication_settings", settings=changed)
        assert record.document.fabrication_settings["mold"] == both["mold"]
        command(socket, record, "undo")
        assert record.document.fabrication_settings == both
        command(socket, record, "redo")
        assert record.document.fabrication_settings == changed
        command(socket, record, "create_variant", name="Alternative mold", source="current")
        alternative = record.active_variant_id
        command(socket, record, "set_fabrication_settings", settings=settings(axis="y"))
        target = next(v for v in fresh.list_variants(record.id)["variants"] if v["id"] == main)
        command(socket, record, "switch_variant", variant_id=main,
                expected_target_revision_id=target["head_revision_id"])
        assert record.document.fabrication_settings == changed
        command(socket, record, "restore_revision", revision_id=legacy["id"])
        assert record.document.fabrication_settings == default_fabrication_settings()
        command(socket, record, "undo")
        assert record.document.fabrication_settings == changed
        command(socket, record, "restore_revision", revision_id=absent["id"])
        assert record.document.fabrication_settings is None
        command(socket, record, "undo")
        assert record.document.fabrication_settings == changed
    restored = storage.ProjectStore(fresh.directory).get(record.id)
    assert restored.document.fabrication_settings == changed
    sibling = next(v for v in restored.variants if v.id == alternative)
    assert Document.from_json(sibling.document_json).fabrication_settings == settings(axis="y")
    assert fresh.revision_source(record.id, legacy["id"]) == legacy_bytes
    changes = compare_documents(json.dumps(json.loads(legacy_bytes)["document"]), record.document.to_json())
    assert any(change["path"].startswith("/fabrication_settings/mold") for change in changes)


def test_stale_sibling_save_cannot_erase_new_settings_in_other_viewer(project):
    client, record, _, _ = project
    with client.websocket_connect(f"/ws/{record.id}") as first, client.websocket_connect(f"/ws/{record.id}") as second:
        reply(first)
        reply(second)
        stale = record.revision_id
        command(first, record, "set_fabrication_settings", settings=settings(draft=True))
        second_document = reply(second)
        assert second_document["fabrication_settings"] == settings(draft=True)
        before = record.document.to_json(), record.revision_id
        second.send_json({"type": "set_fabrication_settings", "request_id": "stale-sibling",
                          "expected_revision_id": stale,
                          "expected_variant_activation_id": record.variant_activation_id,
                          "settings": default_fabrication_settings()})
        assert receive(second, "error")["message"]
        assert (record.document.to_json(), record.revision_id) == before


def test_failed_save_keeps_live_inputs_heads_identity_history_results_and_disk(project, monkeypatch):
    _, record, fresh, _ = project
    fresh.set_fabrication_settings(record.id, settings(draft=True), record.revision_id)
    retained = object()
    record.last_solve = record.last_report = retained
    record.fabrication_reports["draft"] = {"revision_id": record.revision_id}
    before = (record.document.to_json(), record.revision_id, record.variants,
              list(record._history), record._index, fresh.source(record.id))

    def fail(*args, **kwargs):
        raise OSError("controlled write failure")

    monkeypatch.setattr(fresh, "_write", fail)
    with pytest.raises(OSError, match="controlled write failure"):
        fresh.set_fabrication_settings(record.id, settings(axis="x"), record.revision_id)
    assert (record.document.to_json(), record.revision_id, record.variants,
            list(record._history), record._index, fresh.source(record.id)) == before
    assert record.last_solve is record.last_report is retained
    assert record.fabrication_reports["draft"]["revision_id"] == record.revision_id


def test_invalid_wire_recipe_preserves_current_siblings_results_and_identity(project):
    client, record, fresh, _ = project
    fresh.set_fabrication_settings(record.id, settings(draft=True), record.revision_id)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        retained = object()
        record.last_solve = record.last_report = retained
        before = (record.document.to_json(), record.revision_id, record.variants,
                  list(record._history), record._index, fresh.source(record.id))
        socket.send_json({"type": "set_fabrication_settings", "request_id": "invalid-mold",
                          "expected_revision_id": record.revision_id,
                          "expected_variant_activation_id": record.variant_activation_id,
                          "settings": settings(draft=True, resolution=1000000000)})
        assert "interactive work limit" in receive(socket, "error")["message"]
        assert (record.document.to_json(), record.revision_id, record.variants,
                list(record._history), record._index, fresh.source(record.id)) == before
        assert record.last_solve is record.last_report is retained


@pytest.mark.parametrize("bad", [{"schema_version": 99, "mold": recipe()},
                                 settings(resolution=1000000000),
                                 {"schema_version": 2, "mold": None}])
def test_invalid_saved_recipe_is_recoverable_without_rewriting_source(project, bad):
    client, record, fresh, _ = project
    raw = json.loads(fresh.source(record.id))
    raw["document"]["fabrication_settings"] = bad
    encoded = json.dumps(raw).encode()
    fresh._path(record.id).write_bytes(encoded)
    fresh._records.pop(record.id)
    response = client.get(f"/projects/{record.id}")
    assert response.status_code == 409
    assert record.id not in fresh._records
    assert client.get(response.json()["recovery_url"]).content == encoded


def test_missing_subsections_and_request_overrides_refuse_actionably(project):
    client, record, fresh, _ = project
    assert download(client, record).status_code == 409
    fresh.set_fabrication_settings(record.id, default_fabrication_settings(), record.revision_id)
    assert download(client, record).status_code == 409
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    missing_draft = client.post(f"/export/{record.id}/draft", json={},
                               headers={"X-Design-Revision": record.revision_id})
    assert missing_draft.status_code == 409 and "save" in missing_draft.json()["detail"]
    assert download(client, record, body={"wall_mm": 1}).status_code == 422
    assert download(client, record, headers={"X-Design-Revision": "f" * 32}).status_code == 409
    assert download(client, record, headers={"X-Design-Revision": "bad"}).status_code == 400


@pytest.mark.parametrize("axis,expected", [("x", [[3., 4., 5.]]), ("y", [[4., 3., 5.]]), ("z", [[4., 5., 3.]])])
def test_protocol_saved_zip_pins_exact_variant_recipe_source_and_member_hashes(project, axis, expected):
    client, record, fresh, calls = project
    configured = settings(draft=True, axis=axis, position_mm=3, cavity_offset_mm=0)
    configured["mold"]["pins"]["centres_uv_mm"] = [[4, 5]]
    configured["mold"]["pins"]["clearance_mm"] = .25
    fresh.set_fabrication_settings(record.id, configured, record.revision_id)
    main = record.active_variant_id
    fresh.create_variant(record.id, "Saved mold variant", "current", record.revision_id)
    assert record.active_variant_id != main
    before = (record.revision_id, record.revision, record.active_variant_id, record.document.to_json())
    response = download(client, record)
    result, archive = manifest(response)
    assert result["revision_id"] == response.headers["X-Design-Revision"] == before[0]
    assert result["project_revision"] == int(response.headers["X-Project-Revision"]) == before[1]
    assert result["active_variant_id"] == before[2]
    assert response.headers["X-Job-ID"]
    assert result["recipe_source"] == "saved" and result["saved_recipe"] == configured["mold"]
    assert result["effective_recipe"]["pins"]["centres_xyz_mm"] == expected
    assert result["effective_recipe"]["cavity_offset_mm"] == 0
    assert result["effective_recipe"]["pins"]["clearance_mm"] == .25
    canonical = json.dumps(json.loads(before[3]), sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode("utf-8")
    assert result["source_document"]["sha256"] == hashlib.sha256(canonical).hexdigest()
    assert result["schema_version"] == 1 and result["kind"] == "nominal_two_part_mold"
    assert result["project_id"] == record.id and result["units"] == "mm"
    assert result["software"]["name"] == "softcad" and result["software"]["version"]
    names = {f"{record.id}_core.stl", f"{record.id}_cavity.stl", "undercut_report.txt"}
    assert set(archive.namelist()) == names | {"manifest.json"}
    assert {member["name"] for member in result["members"]} == names
    for member in result["members"]:
        actual = archive.read(member["name"])
        assert member["sha256"] == hashlib.sha256(actual).hexdigest()
        assert member["size_bytes"] == len(actual)
    assert result["qualification"] == {"certifiable": False, "physical_fit": "unknown", "physical_release": "unknown"}
    assert result["diagnostics"]["undercuts"]["fraction"] == .125
    assert result["diagnostics"]["undercuts"]["flagged_sample_count"] == 2
    assert response.headers["X-Undercut-Fraction"] == "0.1250"
    assert response.headers["X-Moldable"] == "false"
    assert response.headers["X-Inserts-Seated"] == "0"
    assert response.headers["X-Seats-Reachable"] == "true"
    assert response.headers["Content-Disposition"] == f'attachment; filename="{record.id}_mold.zip"'
    assert "physical release and fit have not been validated" in archive.read("undercut_report.txt").decode()
    pin_call = next(call for call in calls if call[0] == "pins")
    assert pin_call[1] == [tuple(expected[0])] and pin_call[2]["axis"] == axis
    mold_call = next(call for call in calls if call[0] == "mold")
    assert mold_call[2]["pin_clearance"] == .25
    assert mold_call[2]["seat_clearance"] == configured["mold"]["seat_clearance_mm"]
    assert record.active_job is None


def test_protocol_legacy_request_defaults_and_xyz_pins_ignore_saved_recipe(project):
    client, record, fresh, calls = project
    fresh.set_fabrication_settings(record.id, settings(axis="x", wall_mm=20), record.revision_id)
    response = client.post(f"/export/{record.id}/mold", json={})
    result, _ = manifest(response)
    assert result["recipe_source"] == "request" and result["saved_recipe"] is None
    effective = result["effective_recipe"]
    assert effective["axis"] == "z" and effective["wall_mm"] == 8
    assert effective["cavity_offset_mm"] == 0 and effective["resolution"] == 80
    assert effective["pins"]["centres_xyz_mm"] == []
    assert effective["pins"]["clearance_mm"] == .15
    calls.clear()
    response = client.post(f"/export/{record.id}/mold", json={
        "axis": "y", "value": 7, "pin_positions": [[1, 2, 3]], "pin_clearance": .4})
    result, _ = manifest(response)
    assert result["effective_recipe"]["pins"]["centres_xyz_mm"] == [[1, 2, 3]]
    assert result["effective_recipe"]["position_mm"] == 7
    pin_call = next(call for call in calls if call[0] == "pins")
    assert pin_call[1] == [(1, 2, 3)] and pin_call[2]["axis"] == "y"


@pytest.mark.parametrize("action", ["cancel", "edit", "switch"])
def test_protocol_admitted_recipe_snapshot_and_variant_survive_live_changes_but_zip_is_refused(project, monkeypatch, action):
    client, record, fresh, _ = project
    main = record.active_variant_id
    fresh.set_fabrication_settings(record.id, settings(draft=True), record.revision_id)
    fresh.create_variant(record.id, "Export this variant", "current", record.revision_id)
    admitted = (record.revision_id, record.active_variant_id, record.document.to_json())
    entered, release = threading.Event(), threading.Event()
    observed = []
    original = export._build_saved_mold

    def blocked(pid):
        snapshot = export._record(pid)
        observed.append((snapshot.revision_id, snapshot.active_variant_id, snapshot.document.to_json()))
        entered.set()
        assert release.wait(8), "controlled worker was not released"
        observed.append((snapshot.revision_id, snapshot.active_variant_id, snapshot.document.to_json()))
        return original(pid)

    monkeypatch.setattr(export, "_build_saved_mold", blocked)
    try:
        with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
            reply(socket)
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(download, client, record)
                try:
                    assert entered.wait(5)
                    job = receive(socket, "job_state", lambda m: m["job"] is not None)["job"]
                    assert job["kind"] == "export_mold"
                    assert download(client, record).status_code == 409
                    assert client.get(f"/export/{record.id}/stl",
                                      headers={"X-Design-Revision": record.revision_id}).status_code == 409
                    if action == "cancel":
                        socket.send_json({"type": "cancel", "job_id": job["id"]})
                        receive(socket, "job_state", lambda m: m["job"] and m["job"]["state"] == "cancelling")
                    elif action == "edit":
                        command(socket, record, "set_fabrication_settings", settings=settings(axis="x"))
                    else:
                        target = next(v for v in fresh.list_variants(record.id)["variants"] if v["id"] == main)
                        command(socket, record, "switch_variant", variant_id=main,
                                expected_target_revision_id=target["head_revision_id"])
                    assert download(client, record).status_code == 409
                finally:
                    release.set()
                response = future.result(timeout=5)
                assert response.status_code == 409
                assert response.headers["X-Design-Revision"] == admitted[0]
            assert observed == [admitted, admitted]
            assert record.active_job is None
    finally:
        release.set()
