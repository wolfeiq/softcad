"""Saved nominal draft checks over real storage and HTTP/WS, with bounded workers."""

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api import export, routes, store as storage, ws
from softcad.api.app import app
from softcad.revisions import NamedRevision, compare_documents, document_data
from softcad.tree import Document
from softcad.tree.nodes import BoxNode


def settings(**overrides):
    return {"schema_version": 1, "draft": {"axis": "z", "position_mm": 0,
            "required_degrees": 1, "resolution": 8,
            "bounds_mm": [[-6, -6, -6], [6, 6, 6]], **overrides}}


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    document.add(BoxNode(id="box", params={"size": [10, 10, 10]}))
    record = fresh.create("Draft settings fixture", document)

    async def mesh(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})

    monkeypatch.setattr(ws, "_send_mesh", mesh)
    monkeypatch.setattr(ws, "_node_notes", lambda record: {})
    with TestClient(app) as client:
        yield client, record, fresh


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


def check(client, record):
    return client.post(f"/export/{record.id}/draft", json={},
                       headers={"X-Design-Revision": record.revision_id})


def test_absent_settings_preserve_legacy_checkpoint_and_variant_inputs_exactly(project):
    client, record, fresh = project
    original = record.document.to_json()
    assert record.document.fabrication_settings is None
    assert "fabrication_settings" not in json.loads(original)
    assert document_data(original) == json.loads(original)
    checkpoint = NamedRevision.capture(record.document, record.revision_id, "Before draft settings")
    assert document_data(NamedRevision.from_dict(checkpoint.to_dict()).document_json) == document_data(checkpoint.document_json)
    saved = fresh.save_revision(record.id, "Legacy inputs", record.revision_id)
    restarted = storage.ProjectStore(fresh.directory).get(record.id)
    assert restarted.document.to_json() == original
    assert restarted.named_revisions[0].id == saved["id"]
    assert "fabrication_settings" not in client.get(f"/projects/{record.id}").json()


def test_saved_settings_are_detached_and_appear_in_revision_differences():
    document = Document()
    before = document.to_json()
    authored = settings()
    document.set_fabrication_settings(authored)
    authored["draft"]["resolution"] = 64
    document.fabrication_settings["draft"]["axis"] = "x"
    assert document.fabrication_settings == settings()
    assert Document.from_json(document.to_json()).fabrication_settings == settings()
    changes = compare_documents(before, document.to_json())
    assert changes == [{"path": "/fabrication_settings", "before_present": False,
                        "after_present": True, "before": None, "after": settings()}]


def test_failed_disk_write_keeps_live_settings_revision_variants_history_and_results(project, monkeypatch):
    _, record, fresh = project
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    retained = object()
    record.last_solve = record.last_report = retained
    record.fabrication_reports["draft"] = {"revision_id": record.revision_id}
    before = (record.document.to_json(), record.revision_id, record.variants,
              list(record._history), record._index, fresh.source(record.id))

    def fail(*args, **kwargs):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(fresh, "_write", fail)
    with pytest.raises(OSError, match="simulated disk failure"):
        fresh.set_fabrication_settings(record.id, settings(axis="x"), record.revision_id)
    assert (record.document.to_json(), record.revision_id, record.variants,
            list(record._history), record._index, fresh.source(record.id)) == before
    assert record.last_solve is record.last_report is retained
    assert record.fabrication_reports["draft"]["revision_id"] == record.revision_id


def test_settings_wire_ack_undo_variants_checkpoints_and_restart(project):
    client, record, fresh = project
    main = record.active_variant_id
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        before = record.revision_id
        ack = command(socket, record, "set_fabrication_settings", settings=settings())
        assert ack["fabrication_settings"] == settings()
        assert record.revision_id != before
        saved = fresh.save_revision(record.id, "Draft settings", record.revision_id)
        command(socket, record, "set_fabrication_settings", settings=settings(axis="x", position_mm=2))
        command(socket, record, "undo")
        assert record.document.fabrication_settings == settings()
        command(socket, record, "redo")
        assert record.document.fabrication_settings == settings(axis="x", position_mm=2)
        command(socket, record, "create_variant", name="Other pull direction", source="current")
        alternative = record.active_variant_id
        command(socket, record, "set_fabrication_settings", settings=settings(axis="y", required_degrees=5))
        target = next(item for item in fresh.list_variants(record.id)["variants"] if item["id"] == main)
        command(socket, record, "switch_variant", variant_id=main,
                expected_target_revision_id=target["head_revision_id"])
        assert record.document.fabrication_settings == settings(axis="x", position_mm=2)
        command(socket, record, "restore_revision", revision_id=saved["id"])
        assert record.document.fabrication_settings == settings()
    restored = storage.ProjectStore(fresh.directory).get(record.id)
    assert restored.document.to_json() == record.document.to_json()
    assert restored.revision_id == record.revision_id
    other = next(item for item in restored.variants if item.id == alternative)
    assert Document.from_json(other.document_json).fabrication_settings == settings(axis="y", required_degrees=5)


@pytest.mark.parametrize("key,value", [
    ("axis", "w"), ("axis", 1), ("position_mm", True), ("position_mm", 1e300),
    ("required_degrees", -1), ("required_degrees", 90.1), ("required_degrees", True),
    ("required_degrees", "1"), ("resolution", 7), ("resolution", 65),
    ("resolution", 8.5), ("resolution", True), ("resolution", "8"),
    ("bounds_mm", [[0, 0, 0], [0, 1, 1]]), ("bounds_mm", [[0, 0], [1, 1]]),
    ("bounds_mm", [[0, 0, 0], [1e300, 1, 1]]), ("unknown", 1),
])
def test_invalid_wire_settings_preserve_input_identity_results_history_and_disk(project, key, value):
    client, record, fresh = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        command(socket, record, "set_fabrication_settings", settings=settings())
        retained = object()
        record.last_solve = record.last_report = retained
        before = record.document.to_json(), record.revision_id, list(record._history), record._index, fresh.source(record.id)
        socket.send_json({"type": "set_fabrication_settings", "request_id": "invalid-settings",
                          "expected_revision_id": record.revision_id,
                          "expected_variant_activation_id": record.variant_activation_id,
                          "settings": settings(**{key: value})})
        assert receive(socket, "error")["message"]
        assert (record.document.to_json(), record.revision_id, list(record._history), record._index, fresh.source(record.id)) == before
        assert record.last_solve is record.last_report is retained


@pytest.mark.parametrize("payload", [None, {}, {"schema_version": True, "draft": {}},
    {"schema_version": 2, "draft": {}}, {"schema_version": 1, "draft": {}, "unknown": 1}])
def test_invalid_configuration_shape_is_atomic(payload):
    document = Document()
    document.set_fabrication_settings(settings())
    before = document.to_json()
    with pytest.raises(ValueError):
        document.set_fabrication_settings(payload)
    assert document.to_json() == before


def test_stale_and_missing_identity_cannot_save_draft_settings(project):
    client, record, fresh = project
    before = record.document.to_json(), fresh.source(record.id)
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        for guard in ({}, {"expected_revision_id": "f" * 32}):
            socket.send_json({"type": "set_fabrication_settings", "settings": settings(),
                              "request_id": "stale", **guard})
            assert receive(socket, "error")["message"]
    assert (record.document.to_json(), fresh.source(record.id)) == before


def test_live_sampled_report_and_download_identify_exact_saved_inputs(project):
    client, record, fresh = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        command(socket, record, "set_fabrication_settings", settings=settings())
    response = check(client, record)
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["settings"] == settings()
    assert report["revision_id"] == record.revision_id == response.headers["X-Design-Revision"]
    assert report["kind"] == "mold_draft"
    assert report["qualification"] == {"certifiable": False, "physical_release": "unknown"}
    assert report["sample_count"] > 0
    assert report["valid_normal_count"] > 0
    assert report["statistics"]["median_degrees"] == pytest.approx(0, abs=1e-4)
    assert report["statistics"]["fraction_below_required"] > .4
    assert report["sampled_threshold_met"] is False
    assert report["sampling"]["bounds_mm"] == settings()["draft"]["bounds_mm"]
    assert report["sampling"]["resolution"] == 8
    download = client.get(f"/export/{record.id}/draft.json", headers={"X-Design-Revision": record.revision_id})
    assert download.status_code == 200
    assert download.json() == report
    assert download.headers["X-Design-Revision"] == record.revision_id
    assert "attachment" in download.headers["content-disposition"]
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        command(socket, record, "set_fabrication_settings", settings=settings(required_degrees=5))
    assert client.get(f"/export/{record.id}/draft.json", headers={"X-Design-Revision": record.revision_id}).status_code in {404, 409}
    assert client.get(f"/export/{record.id}/draft.json", headers={"X-Design-Revision": report["revision_id"]}).status_code == 409


def test_check_requires_saved_settings_and_refuses_request_overrides(project):
    client, record, _ = project
    assert check(client, record).status_code in {400, 409, 422}
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        command(socket, record, "set_fabrication_settings", settings=settings())
    assert client.post(f"/export/{record.id}/draft", json={"resolution": 64}).status_code == 422


def test_unknown_empty_sampling_retains_null_statistics_over_json(project):
    client, record, _ = project
    with client.websocket_connect(f"/ws/{record.id}") as socket:
        reply(socket)
        command(socket, record, "set_fabrication_settings", settings=settings(bounds_mm=[[100,100,100],[110,110,110]]))
    response = check(client, record)
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "unknown"
    assert result["sample_count"] == result["valid_normal_count"] == 0
    assert result["sampled_threshold_met"] is None
    assert result["statistics"]["fraction_below_required"] is None
    assert result["statistics"]["minimum_degrees"] is None


@pytest.mark.parametrize("missing", [None, "invalid_normal_count", "invalid_field_count", "parting_line_count"])
def test_report_preserves_adverse_minimum_and_unknown_diagnostics(project, monkeypatch, missing):
    """A passing percentile must not hide an adverse point or missing evidence."""
    from softcad.fab import mold
    client, record, fresh = project
    fresh.set_fabrication_settings(record.id, settings(), record.revision_id)
    counts = {"invalid_normal_count": 0, "invalid_field_count": 0, "parting_line_count": 0}
    if missing:
        counts[missing] = 1
    angles = np.array([-10.] + [20.] * 99)
    samples = mold.DraftSamples(angles=angles, points=np.zeros((100, 3)),
        sample_count=100 + counts["invalid_normal_count"] + counts["parting_line_count"],
        bounds_mm=((-6, -6, -6), (6, 6, 6)), spacing_mm=1, **counts)
    monkeypatch.setattr(mold, "sample_draft_angles", lambda *args, **kwargs: samples)
    response = check(client, record)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["statistics"]["minimum_degrees"] == -10
    assert result["statistics"]["percentile_degrees"] == 20
    assert result["statistics"]["fraction_below_required"] == .01
    assert result["sampled_threshold_met"] is (True if missing is None else None)
    assert result["status"] == ("sampled" if missing is None else "unknown")
    assert result["qualification"]["certifiable"] is False
    assert result["qualification"]["physical_release"] == "unknown"
    for name, count in counts.items():
        assert result[name] == count


@pytest.mark.parametrize("action", ["cancel", "edit"])
def test_draft_job_snapshot_blocks_competitors_and_never_publishes_cancelled_or_stale_result(project, monkeypatch, action):
    client, record, _ = project
    original = export._build_draft
    entered, release = threading.Event(), threading.Event()
    seen = []

    def blocked(project_id):
        snapshot = export._record(project_id)
        seen.append((snapshot.revision_id, copy.deepcopy(snapshot.document.fabrication_settings)))
        entered.set()
        assert release.wait(8), "test worker not released"
        return original(project_id)

    monkeypatch.setattr(export, "_build_draft", blocked)
    try:
        with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
            reply(socket)
            command(socket, record, "set_fabrication_settings", settings=settings())
            before = record.revision_id
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(check, client, record)
                try:
                    assert entered.wait(5)
                    job = receive(socket, "job_state", lambda m: m["job"] is not None)["job"]
                    assert check(client, record).status_code == 409
                    assert client.get(f"/export/{record.id}/stl").status_code == 409
                    if action == "cancel":
                        socket.send_json({"type": "cancel", "job_id": job["id"]})
                        receive(socket, "job_state", lambda m: m["job"] and m["job"]["state"] == "cancelling")
                    else:
                        command(socket, record, "set_fabrication_settings", settings=settings(axis="x"))
                    assert check(client, record).status_code == 409
                finally:
                    release.set()
                assert future.result(timeout=5).status_code == 409
            assert seen == [(before, settings())]
            assert client.get(f"/export/{record.id}/draft.json", headers={"X-Design-Revision": record.revision_id}).status_code in {404, 409}
    finally:
        release.set()


def test_corrupt_saved_settings_keep_original_bytes_recoverable(project):
    client, record, fresh = project
    raw = json.loads(fresh.source(record.id))
    raw["document"]["fabrication_settings"] = settings(resolution=1000000000)
    encoded = json.dumps(raw).encode()
    fresh._path(record.id).write_bytes(encoded)
    fresh._records.pop(record.id)
    response = client.get(f"/projects/{record.id}")
    assert response.status_code == 409
    assert record.id not in fresh._records
    assert client.get(response.json()["recovery_url"]).content == encoded
