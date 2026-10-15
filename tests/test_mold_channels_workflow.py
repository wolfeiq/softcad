"""Saved channel inputs and HTTP/WS protocols with all geometry work mocked.

Independent point/mesh acceptance is in test_mold_channels_geometry.py. This
module exercises real persistence, history, admission and ZIP bytes, without
field evaluation, diagnostic sampling, STL extraction or a solver.
"""

import copy
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from softcad.api import export, store as storage
from softcad.fabrication_settings import (
    default_fabrication_settings, validate_fabrication_settings,
    validate_mold_channels,
)
from softcad.revisions import compare_documents, document_data
from softcad.tree import Document

from test_mold_recipe_workflow import (
    project as recipe_project, command, download, manifest, receive, reply,
    settings as legacy_settings,
)


def channel(index=1, **updates):
    result = {"id": f"{index:032x}", "label": "Manually placed bore", "role": "sprue",
              "axis": "z", "center_xyz_mm": [11, 0, 0], "radius_mm": 1.5,
              "total_length_mm": 40}
    result.update(updates)
    return result


def settings(channels=None, *, draft=True, mold=True):
    result = legacy_settings(draft=draft, mold=mold)
    result["schema_version"] = 3
    if mold:
        result["mold"]["channels"] = [channel()] if channels is None else channels
    return result


@pytest.fixture
def project(recipe_project, monkeypatch):
    client, record, fresh, calls = recipe_project

    def bores(items):
        captured = copy.deepcopy(items)
        calls.append(("channels", captured, None))
        return ("controlled bores", captured) if captured else None

    monkeypatch.setattr(export, "_mold_channel_field", bores)
    return client, record, fresh, calls


@pytest.mark.parametrize("saved", [None, default_fabrication_settings(),
    legacy_settings(draft=True), settings([], draft=False), settings(mold=False)])
def test_versions_roundtrip_without_implicit_channels_mold_or_promotion(project, saved):
    _, record, fresh, _ = project
    if saved is not None:
        fresh.set_fabrication_settings(record.id, saved, record.revision_id)
    original = record.document.to_json()
    checkpoint = fresh.save_revision(record.id, "Before channels", record.revision_id)
    source = fresh.revision_source(record.id, checkpoint["id"])
    reloaded = storage.ProjectStore(fresh.directory).get(record.id)
    assert reloaded.document.to_json() == original
    assert reloaded.document.fabrication_settings == saved
    assert document_data(original) == json.loads(original)
    assert fresh.revision_source(record.id, checkpoint["id"]) == source
    if saved is None:
        assert "fabrication_settings" not in json.loads(original)
    elif "mold" not in saved:
        assert "mold" not in reloaded.document.fabrication_settings
    elif saved["schema_version"] == 2:
        assert "channels" not in reloaded.document.fabrication_settings["mold"]
    else:
        assert reloaded.document.fabrication_settings["mold"]["channels"] == []


@pytest.mark.parametrize("make_bad", [
    lambda: {"schema_version": 1, "draft": default_fabrication_settings()["draft"],
             "mold": legacy_settings()["mold"]},
    lambda: {**settings(), "schema_version": 2},
    lambda: {**legacy_settings(draft=True), "schema_version": 3},
    lambda: {"schema_version": 3},
])
def test_schema_dispatch_refuses_incompatible_shape_instead_of_promoting(make_bad):
    with pytest.raises(ValueError):
        validate_fabrication_settings(make_bad())


def test_channel_validation_detaches_and_preserves_ids_order_labels_and_intent():
    source = [channel(7, role="vent", axis="x", label=""),
              channel(3, role="sprue", axis="y", label="")]
    checked = validate_mold_channels(source)
    assert checked == source
    assert [entry["id"] for entry in checked] == [f"{7:032x}", f"{3:032x}"]
    source[0]["center_xyz_mm"][0] = 22
    source.reverse()
    assert checked[0]["center_xyz_mm"] == [11, 0, 0]
    assert checked[0]["role"] == "vent" and checked[1]["role"] == "sprue"


@pytest.mark.parametrize("label", ["", "x" * 80, "\U0001f680" * 80, "\ue000", "\u0378"])
def test_labels_use_unicode_codepoints_and_allow_noncontrol_private_or_unassigned_chars(label):
    assert validate_mold_channels([channel(label=label)])[0]["label"] == label


@pytest.mark.parametrize("key,value", [
    ("id", "bad"), ("id", "A" * 32), ("id", []),
    ("label", "x" * 81), ("label", "\U0001f680" * 81), ("label", 5),
    ("label", "line\nbreak"), ("label", "a\u200db"), ("label", "\ud800"),
    ("role", "inlet"), ("role", []), ("role", {}),
    ("axis", "q"), ("axis", []),
    ("center_xyz_mm", [1, 2]), ("center_xyz_mm", [0, 0, 0, 0]),
    ("center_xyz_mm", [True, 0, 0]), ("center_xyz_mm", [float("nan"), 0, 0]),
    ("center_xyz_mm", [1e300, 0, 0]), ("center_xyz_mm", [1e30, 0, 0]),
    ("radius_mm", True), ("radius_mm", 0), ("radius_mm", -1),
    ("radius_mm", float("inf")), ("radius_mm", 1e-300),
    ("total_length_mm", 0), ("total_length_mm", 1.2e-38),
    ("total_length_mm", 1e300), ("total_length_mm", "10"),
    ("extra", 1),
])
def test_invalid_channels_refuse_before_changing_existing_document(key, value):
    document = Document()
    document.set_fabrication_settings(settings())
    before = document.to_json()
    bad = settings()
    bad["mold"]["channels"][0][key] = value
    with pytest.raises(ValueError):
        document.set_fabrication_settings(bad)
    assert document.to_json() == before


@pytest.mark.parametrize("channels", [None, {}, [None], [channel(), channel()],
                                      [channel(index) for index in range(33)]])
def test_invalid_channel_collection_rejects_duplicates_and_unbounded_work(channels):
    with pytest.raises(ValueError):
        validate_mold_channels(channels)


def test_explicit_channel_work_limit_accepts_all_32_without_truncation():
    channels = [channel(index) for index in range(32)]
    assert validate_mold_channels(channels) == channels


def test_channel_save_draft_sibling_undo_checkpoints_variants_and_restart(project):
    client, record, fresh, _ = project
    main = record.active_variant_id
    old = legacy_settings(draft=True)
    fresh.set_fabrication_settings(record.id, old, record.revision_id)
    checkpoint = fresh.save_revision(record.id, "Recipe without channels", record.revision_id)
    original_source = fresh.revision_source(record.id, checkpoint["id"])
    configured = settings([channel(1), channel(2, role="vent", axis="x")])
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        previous = record.revision_id
        acknowledged = command(socket, record, "set_fabrication_settings", settings=configured)
        assert acknowledged["fabrication_settings"] == configured
        assert record.revision_id != previous
        draft_edit = copy.deepcopy(configured)
        draft_edit["draft"]["required_degrees"] = 4
        command(socket, record, "set_fabrication_settings", settings=draft_edit)
        assert record.document.fabrication_settings["mold"] == configured["mold"]
        command(socket, record, "undo")
        assert record.document.fabrication_settings == configured
        command(socket, record, "redo")
        assert record.document.fabrication_settings == draft_edit
        command(socket, record, "create_variant", name="No channels", source="current")
        other = record.active_variant_id
        command(socket, record, "set_fabrication_settings", settings=settings([]))
        target = next(v for v in fresh.list_variants(record.id)["variants"] if v["id"] == main)
        command(socket, record, "switch_variant", variant_id=main,
                expected_target_revision_id=target["head_revision_id"])
        assert record.document.fabrication_settings == draft_edit
        command(socket, record, "restore_revision", revision_id=checkpoint["id"])
        assert record.document.fabrication_settings == old
        command(socket, record, "undo")
        assert record.document.fabrication_settings == draft_edit
    restarted = storage.ProjectStore(fresh.directory).get(record.id)
    assert restarted.document.fabrication_settings == draft_edit
    other_head = next(v for v in restarted.variants if v.id == other)
    assert Document.from_json(other_head.document_json).fabrication_settings == settings([])
    assert fresh.revision_source(record.id, checkpoint["id"]) == original_source
    changes = compare_documents(json.dumps(json.loads(original_source)["document"]),
                                record.document.to_json())
    assert any(change["path"].startswith("/fabrication_settings/mold/channels") for change in changes)


def test_stale_other_viewer_cannot_erase_channels_with_old_draft_save(project):
    client, record, fresh, _ = project
    old = legacy_settings(draft=True)
    fresh.set_fabrication_settings(record.id, old, record.revision_id)
    with client.websocket_connect(f"/ws/{record.id}") as first, client.websocket_connect(f"/ws/{record.id}") as second:
        reply(first)
        reply(second)
        stale = record.revision_id
        configured = settings()
        command(first, record, "set_fabrication_settings", settings=configured)
        assert reply(second)["fabrication_settings"] == configured
        before = record.document.to_json(), record.revision_id
        second.send_json({"type": "set_fabrication_settings", "request_id": "old-draft",
                          "expected_revision_id": stale,
                          "expected_variant_activation_id": record.variant_activation_id,
                          "settings": old})
        assert receive(second, "error")["message"]
        assert (record.document.to_json(), record.revision_id) == before


def test_failed_channel_save_retains_live_inputs_identity_history_heads_results_and_disk(project, monkeypatch):
    _, record, fresh, _ = project
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    retained = object()
    record.last_solve = record.last_report = retained
    record.fabrication_reports["draft"] = {"revision_id": record.revision_id}
    before = (record.document.to_json(), record.revision_id, record.variants,
              list(record._history), record._index, fresh.source(record.id))

    def fail(*args, **kwargs):
        raise OSError("controlled channel write failure")

    monkeypatch.setattr(fresh, "_write", fail)
    with pytest.raises(OSError, match="controlled channel write failure"):
        fresh.set_fabrication_settings(record.id, settings([]), record.revision_id)
    assert (record.document.to_json(), record.revision_id, record.variants,
            list(record._history), record._index, fresh.source(record.id)) == before
    assert record.last_solve is record.last_report is retained
    assert record.fabrication_reports["draft"]["revision_id"] == record.revision_id


def test_invalid_wire_channel_preserves_saved_siblings_identity_and_results(project):
    client, record, fresh, _ = project
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        retained = object()
        record.last_solve = record.last_report = retained
        before = record.document.to_json(), record.revision_id, fresh.source(record.id)
        socket.send_json({"type": "set_fabrication_settings", "request_id": "bad-channel",
                          "expected_revision_id": record.revision_id,
                          "expected_variant_activation_id": record.variant_activation_id,
                          "settings": settings([channel(radius_mm=0)])})
        assert "positive" in receive(socket, "error")["message"]
        assert (record.document.to_json(), record.revision_id, fresh.source(record.id)) == before
        assert record.last_solve is record.last_report is retained


@pytest.mark.parametrize("bad", [settings([channel(), channel()]),
                                 {**legacy_settings(), "schema_version": 3},
                                 {**settings(), "schema_version": 2}])
def test_invalid_persisted_channels_have_recovery_bytes_without_cache_or_rewrite(project, bad):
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


@pytest.mark.parametrize("channels", [[], [channel(1, role="vent", axis="x"), channel(2)]])
def test_protocol_v3_saved_zip_pins_channels_source_identity_members_and_unknown_scope(project, channels):
    client, record, fresh, calls = project
    configured = settings(channels)
    fresh.set_fabrication_settings(record.id, configured, record.revision_id)
    before = record.revision_id, record.active_variant_id, record.document.to_json()
    response = download(client, record)
    result, archive = manifest(response)
    assert result["schema_version"] == 2
    assert result["recipe_source"] == "saved"
    assert result["saved_recipe"] == configured["mold"]
    assert result["effective_recipe"]["channels"] == channels
    assert result["channel_operation"] == "subtract_union_from_both_halves_after_pins"
    assert result["revision_id"] == response.headers["X-Design-Revision"] == before[0]
    assert result["active_variant_id"] == before[1]
    canonical = json.dumps(json.loads(before[2]), sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode()
    assert result["source_document"]["sha256"] == hashlib.sha256(canonical).hexdigest()
    assert result["qualification"] == {
        "certifiable": False, "physical_fit": "unknown", "physical_release": "unknown",
        "channel_connectivity": "unknown", "channel_flow": "unknown", "channel_sizing": "unknown"}
    names = {f"{record.id}_core.stl", f"{record.id}_cavity.stl", "undercut_report.txt"}
    assert set(archive.namelist()) == names | {"manifest.json"}
    assert {member["name"] for member in result["members"]} == names
    for member in result["members"]:
        actual = archive.read(member["name"])
        assert member["sha256"] == hashlib.sha256(actual).hexdigest()
        assert member["size_bytes"] == len(actual)
    bore_call = next(call for call in calls if call[0] == "channels")
    mold_call = next(call for call in calls if call[0] == "mold")
    assert bore_call[1] == channels
    assert mold_call[2]["sprues"] == (("controlled bores", channels) if channels else None)
    assert "roles record intent only" in " ".join(result["limitations"])
    assert "channel connectivity" in archive.read("undercut_report.txt").decode()
    assert record.active_job is None


def test_protocol_old_saved_and_request_export_keep_manifest1_without_channel_inputs(project):
    client, record, fresh, calls = project
    fresh.set_fabrication_settings(record.id, legacy_settings(), record.revision_id)
    old, _ = manifest(download(client, record))
    assert old["schema_version"] == 1 and "channels" not in old["effective_recipe"]
    assert "channel_operation" not in old
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    calls.clear()
    response = client.post(f"/export/{record.id}/mold", json={})
    request, _ = manifest(response)
    assert request["schema_version"] == 1 and request["recipe_source"] == "request"
    assert request["saved_recipe"] is None and "channels" not in request["effective_recipe"]
    assert "channel_operation" not in request
    assert request["qualification"] == old["qualification"]
    assert next(call for call in calls if call[0] == "mold")[2]["sprues"] is None


def test_protocol_v3_draft_only_missing_recipe_and_unsaved_channel_overrides_refuse(project):
    client, record, fresh, _ = project
    fresh.set_fabrication_settings(record.id, settings(mold=False), record.revision_id)
    response = download(client, record)
    assert response.status_code == 409 and "save a mold recipe" in response.json()["detail"]
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    assert download(client, record, body={"channels": []}).status_code == 422


@pytest.mark.parametrize("action", ["cancel", "edit", "switch"])
def test_protocol_admitted_channels_do_not_change_and_stale_or_cancelled_zip_is_refused(project, monkeypatch, action):
    client, record, fresh, calls = project
    main = record.active_variant_id
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    fresh.create_variant(record.id, "Channel alternative", "current", record.revision_id)
    configured = settings([channel(2, role="vent", axis="x")])
    fresh.set_fabrication_settings(record.id, configured, record.revision_id)
    admitted = record.revision_id, record.active_variant_id, record.document.to_json()
    entered, release = threading.Event(), threading.Event()
    observed = []
    original = export._build_saved_mold

    def blocked(pid):
        snapshot = export._record(pid)
        observed.append((snapshot.revision_id, snapshot.active_variant_id, snapshot.document.to_json()))
        entered.set()
        assert release.wait(8), "controlled channel worker was not released"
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
                    if action == "cancel":
                        socket.send_json({"type": "cancel", "job_id": job["id"]})
                        receive(socket, "job_state", lambda m: m["job"] and m["job"]["state"] == "cancelling")
                    elif action == "edit":
                        command(socket, record, "set_fabrication_settings", settings=settings([]))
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
            assert next(call for call in calls if call[0] == "channels")[1] == configured["mold"]["channels"]
            assert record.active_job is None
    finally:
        release.set()
