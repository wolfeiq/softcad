"""Real HTTP/storage journeys; no geometry solves and only tiny scalar fits."""

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from softcad.api import batches as api, export, jobs, routes, store as storage, ws
from softcad.api.app import app
from softcad.materials import batches
from softcad.tree import Document
from softcad.tree.nodes import BoxNode
from test_material_batches import source, options


@pytest.fixture
def project(tmp_path, monkeypatch):
    fresh = storage.ProjectStore(tmp_path / "projects")
    for module in (storage, routes, export, ws, api):
        monkeypatch.setattr(module, "store", fresh)
    document = Document()
    document.add(BoxNode(id="box", params={"size": [10, 10, 10]}))
    record = fresh.create("Batch workflow fixture", document)

    async def mesh(socket, record):
        await socket.send_json({"type": "mesh", "vertices": [], "faces": [], "stiffness": []})

    monkeypatch.setattr(ws, "_send_mesh", mesh)
    monkeypatch.setattr(ws, "_node_notes", lambda record: {})
    with TestClient(app) as client:
        yield client, record, fresh


def base(record):
    return f"/projects/{record.id}/materials"


def save(client, record, **changes):
    return client.post(base(record) + "/batches", json={**source(),
        "expected_catalog_revision_id": record.material_catalog["revision_id"], **changes})


def fit(client, record, batch_id, **changes):
    return client.post(base(record) + "/fits", json={"batch_revision_id": batch_id,
        "name": "NH fit", "options": options(nu=.49, rho_kg_m3=1100),
        "expected_catalog_revision_id": record.material_catalog["revision_id"], **changes},
        headers={"X-Design-Revision": record.revision_id, "X-Request-ID": "batch-fit-test"})


def receive(socket, kind, predicate=lambda message: True):
    for _ in range(50):
        message = socket.receive_json()
        if message["type"] == kind and predicate(message):
            return message
        assert message["type"] != "error", message
    raise AssertionError(f"no {kind} reply")


def test_saved_batch_fit_review_restart_and_export_keep_evidence_and_geometry(project):
    client, record, fresh = project
    geometry = (record.document.to_json(), record.revision_id, record.variants, list(record._history))
    initial = client.get(base(record)).json()
    preview = client.post(base(record) + "/preview", json=source())
    assert preview.status_code == 200 and preview.json()["valid"]
    assert client.get(base(record)).json() == initial
    response = save(client, record)
    assert response.status_code == 200, response.text
    batch = response.json()["batch"]
    assert client.get(base(record) + "/batches/" + batch["id"]).json() == batch
    response = fit(client, record, batch["id"])
    assert response.status_code == 200, response.text
    fitted = response.json()["fit"]
    assert response.headers["X-Design-Revision"] == record.revision_id
    assert response.headers["X-Job-ID"]
    before_review = copy.deepcopy(fitted)
    review = client.post(base(record) + f"/fits/{fitted['id']}/review", json={
        "expected_catalog_revision_id": record.material_catalog["revision_id"]})
    assert review.status_code == 200, review.text
    assert review.json()["fits"][0]["comparison_available"] is True
    assert client.get(base(record) + f"/fits/{fitted['id']}").json() == before_review
    assert (record.document.to_json(), record.revision_id, record.variants, list(record._history)) == geometry
    restarted = storage.ProjectStore(fresh.directory).get(record.id)
    assert restarted.material_catalog == record.material_catalog
    assert restarted.document.to_json() == geometry[0]
    bundle = client.get(base(record) + "/bundle", params={
        "expected_catalog_revision_id": record.material_catalog["revision_id"]})
    assert bundle.status_code == 200 and "attachment" in bundle.headers["content-disposition"]
    assert bundle.json()["batches"] == [batch]
    assert bundle.json()["fits"] == [before_review]
    assert client.get(base(record) + "/bundle", params={
        "expected_catalog_revision_id": initial["catalog_revision_id"]}).status_code == 409


@pytest.mark.parametrize("operation", ["save", "fit", "review", "import"])
def test_failed_disk_write_preserves_catalog_bytes_live_geometry_and_results(project, monkeypatch, operation):
    client, record, fresh = project
    batch = save(client, record).json()["batch"]
    fitted = fit(client, record, batch["id"]).json()["fit"]
    incoming = batches.empty_catalog()
    incoming["batches"].append(batches.make_batch(incoming, source(name="Incoming")))
    sentinel = object()
    record.last_solve = record.last_report = sentinel
    before = (fresh.source(record.id), copy.deepcopy(record.material_catalog),
              record.document.to_json(), record.revision_id, list(record._history))

    def fail(*args, **kwargs):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(fresh, "_write", fail)
    guard = {"expected_catalog_revision_id": record.material_catalog["revision_id"]}
    if operation == "save":
        response = save(client, record, name="Other batch")
    elif operation == "fit":
        response = fit(client, record, batch["id"], name="Other fit")
    elif operation == "review":
        response = client.post(base(record) + f"/fits/{fitted['id']}/review", json=guard)
    else:
        response = client.post(base(record) + "/bundle/import", json={**guard, "bundle": batches.bundle(incoming)})
    assert response.status_code == 503, response.text
    assert (fresh.source(record.id), record.material_catalog, record.document.to_json(),
            record.revision_id, list(record._history)) == before
    assert record.last_solve is record.last_report is sentinel


def test_stale_catalog_names_and_missing_design_guard_cannot_publish(project):
    client, record, fresh = project
    old = record.material_catalog["revision_id"]
    batch = save(client, record).json()["batch"]
    before = fresh.source(record.id)
    assert save(client, record, name="Other", expected_catalog_revision_id=old).status_code == 409
    assert save(client, record).status_code == 400
    request = {"batch_revision_id": batch["id"], "name": "No guard", "options": options(),
               "expected_catalog_revision_id": record.material_catalog["revision_id"]}
    assert client.post(base(record) + "/fits", json=request).status_code in (400, 409, 422)
    assert fresh.source(record.id) == before


@pytest.mark.parametrize("version", [1, 2, 3])
def test_schema_migration_preserves_document_checkpoints_variants_and_stable_catalog(project, version):
    _, record, fresh = project
    fresh.save_revision(record.id, "Checkpoint", record.revision_id)
    fresh.create_variant(record.id, "Alternative", "current", record.revision_id)
    payload = json.loads(fresh.source(record.id))
    payload.pop("material_catalog")
    payload["schema_version"] = version
    if version < 3:
        payload.pop("variants")
        payload.pop("active_variant_id")
    if version < 2:
        payload.pop("revisions")
    fresh._path(record.id).write_text(json.dumps(payload), encoding="utf-8")
    loaded = storage.ProjectStore(fresh.directory).get(record.id)
    again = storage.ProjectStore(fresh.directory).get(record.id)
    assert json.loads(loaded.document.to_json()) == payload["document"]
    assert loaded.revision_id == payload["revision_id"]
    assert loaded.material_catalog == again.material_catalog
    assert loaded.material_catalog["batches"] == []
    assert loaded.active_variant_id == again.active_variant_id
    if version >= 2:
        assert [item.to_dict() for item in loaded.named_revisions] == payload["revisions"]
    if version == 3:
        assert [item.to_dict() for item in loaded.variants] == payload["variants"]
        assert loaded.active_variant_id == payload["active_variant_id"]
    assert "fabrication_settings" not in json.loads(loaded.document.to_json())


def test_migration_failure_keeps_legacy_source_and_no_cache_admission(project, monkeypatch):
    _, record, fresh = project
    payload = json.loads(fresh.source(record.id))
    payload.pop("material_catalog")
    payload["schema_version"] = 3
    original = json.dumps(payload).encode()
    fresh._path(record.id).write_bytes(original)
    restarted = storage.ProjectStore(fresh.directory)

    def fail(*args, **kwargs):
        raise OSError("cannot persist migration")

    monkeypatch.setattr(restarted, "_write", fail)
    with pytest.raises(storage.ProjectLoadError):
        restarted.get(record.id)
    assert restarted.source(record.id) == original
    assert record.id not in restarted._records


def test_import_preview_restart_and_refit_keep_external_records_unverified(project):
    client, record, fresh = project
    incoming = batches.empty_catalog()
    batch = batches.make_batch(incoming, source())
    incoming["batches"].append(batch)
    external_fit = batches.compute_fit(batch, "External fit", options(nu=.49, rho_kg_m3=1100))
    incoming["fits"].append(external_fit)
    bundle = batches.bundle(incoming)
    before = fresh.source(record.id)
    preview = client.post(base(record) + "/bundle/preview", json={"bundle": bundle})
    assert preview.json()["valid"] and preview.json()["warnings"]
    assert fresh.source(record.id) == before
    imported = client.post(base(record) + "/bundle/import", json={"bundle": bundle,
        "expected_catalog_revision_id": record.material_catalog["revision_id"]})
    assert imported.status_code == 200, imported.text
    assert imported.json()["reviewed_fit_ids"] == []
    assert imported.json()["fits"][0]["origin"] == "imported"
    review = client.post(base(record) + f"/fits/{external_fit['id']}/review", json={
        "expected_catalog_revision_id": record.material_catalog["revision_id"]})
    assert review.status_code == 200
    assert review.json()["fits"][0]["comparison_available"] is False
    restored = storage.ProjectStore(fresh.directory).get(record.id)
    assert restored.material_catalog["fits"][0]["diagnostics"]["numerical_checks_passed"] is False
    refitted = fit(client, record, batch["id"], name="Local refit")
    assert refitted.status_code == 200, refitted.text
    assert refitted.json()["fit"]["id"] != external_fit["id"]
    assert refitted.json()["fit"]["origin"] == "local"


@pytest.mark.parametrize("action", ["cancel", "edit", "catalog"])
def test_running_fit_cannot_publish_after_cancel_design_edit_or_catalog_change(project, monkeypatch, action):
    client, record, fresh = project
    batch = save(client, record).json()["batch"]
    result = batches.compute_fit(batch, "NH fit", options(nu=.49, rho_kg_m3=1100))
    entered, release = threading.Event(), threading.Event()

    def blocked(*args):
        entered.set()
        assert release.wait(8), "worker not released"
        return result

    monkeypatch.setattr(api, "compute_fit", blocked)
    try:
        with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
            receive(socket, "document")
            receive(socket, "mesh")
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(fit, client, record, batch["id"])
                try:
                    assert entered.wait(5)
                    job = receive(socket, "job_state", lambda m: m["job"] is not None)["job"]
                    assert fit(client, record, batch["id"]).status_code == 409
                    assert client.get(f"/export/{record.id}/stl").status_code == 409
                    if action == "cancel":
                        socket.send_json({"type": "cancel", "job_id": job["id"]})
                        receive(socket, "job_state", lambda m: m["job"] and m["job"]["state"] == "cancelling")
                        assert record.active_job is not None
                    elif action == "edit":
                        socket.send_json({"type": "set_param", "request_id": "edit-during-fit", "node_id": "box", "key": "size", "value": [11, 10, 10],
                            "expected_revision_id": record.revision_id,
                            "expected_variant_activation_id": record.variant_activation_id})
                        receive(socket, "document")
                        receive(socket, "mesh")
                    else:
                        assert save(client, record, name="Another batch").status_code == 200
                    before = fresh.source(record.id)
                finally:
                    release.set()
                response = future.result(timeout=5)
                assert response.status_code == 409, response.text
                assert record.material_catalog["fits"] == []
                assert fresh.source(record.id) == before
    finally:
        release.set()


def test_restore_and_variant_switch_preserve_project_material_catalog(project):
    client, record, fresh = project
    checkpoint = fresh.save_revision(record.id, "Before materials", record.revision_id)
    main = record.active_variant_id
    save(client, record)
    expected = copy.deepcopy(record.material_catalog)
    fresh.create_variant(record.id, "Other geometry", "current", record.revision_id)
    head = next(v for v in record.variants if v.id == main)
    fresh.switch_variant(record.id, main, record.revision_id, head.head_revision_id)
    fresh.restore_revision(record.id, checkpoint["id"], record.revision_id)
    assert record.material_catalog == expected
    assert storage.ProjectStore(fresh.directory).get(record.id).material_catalog == expected


def test_comparison_uses_stable_reviewed_identity_and_never_promotes_physical_trust(project):
    client, record, fresh = project
    batch = save(client, record).json()["batch"]
    fitted = fit(client, record, batch["id"]).json()["fit"]
    key = "fit:" + fitted["id"]
    with pytest.raises(ValueError, match="acknowledge"):
        ws._resolve_materials(record, [key])
    client.post(base(record) + f"/fits/{fitted['id']}/review", json={
        "expected_catalog_revision_id": record.material_catalog["revision_id"]})
    restarted = storage.ProjectStore(fresh.directory).get(record.id)
    resolved, notes, untrusted = ws._resolve_materials(restarted, [key])
    assert resolved[0].name == key
    assert resolved[0].E == pytest.approx(120000)
    assert resolved[0].rho == 1100
    assert key in untrusted
    assert any(batch["id"] in note and fitted["dataset_hash"] in note for note in notes)
    assert any("ranges" in note for note in notes)


def test_disconnect_during_final_idle_broadcast_cannot_persist_fit(project, monkeypatch):
    client, record, fresh = project
    batch = save(client, record).json()["batch"]
    before = fresh.source(record.id)
    disconnected = False
    original_finish = jobs.finish

    async def finish(record, execution):
        nonlocal disconnected
        await original_finish(record, execution)
        disconnected = True

    async def is_disconnected(request):
        return disconnected

    monkeypatch.setattr(jobs, "finish", finish)
    monkeypatch.setattr(Request, "is_disconnected", is_disconnected)
    response = fit(client, record, batch["id"])
    assert response.status_code == 409, response.text
    assert record.material_catalog["fits"] == []
    assert fresh.source(record.id) == before


def test_overflowing_forged_fit_is_recoverable_without_changing_saved_bytes(project):
    client, record, fresh = project
    batch = save(client, record).json()["batch"]
    fit(client, record, batch["id"])
    envelope = json.loads(fresh.source(record.id))
    forged = envelope["material_catalog"]["fits"][0]
    forged["coefficients"]["C10"] = 1e200
    forged["youngs_modulus_pa"] = 6e200
    for prediction in forged["predictions"]:
        stretch = prediction["stretch"]
        prediction["predicted_pa"] = 2e200 * (stretch - stretch ** -2)
        prediction["residual_pa"] = prediction["predicted_pa"] - prediction["measured_pa"]
    envelope["material_catalog"]["fits"][0] = batches.seal(forged)
    original = json.dumps(envelope, allow_nan=False).encode()
    fresh._path(record.id).write_bytes(original)
    fresh._records.pop(record.id)
    response = client.get(base(record))
    assert response.status_code == 409, response.text
    assert response.json()["recovery_url"] == f"/projects/{record.id}/source"
    assert fresh.source(record.id) == original
    assert record.id not in fresh._records


def test_legacy_fit_without_explicit_qualification_fails_closed(project):
    _, record, _ = project
    from softcad.materials.model import preset
    record.fitted_materials["legacy"] = storage.FittedMaterial(material=preset("ecoflex_00_30"))
    assert record.fitted_materials["legacy"].trustworthy is False
    assert record.fitted_materials["legacy"].relative_residual is None
    _, notes, untrusted = ws._resolve_materials(record, ["legacy"])
    assert "legacy" in untrusted
    assert any("no fit qualification" in note for note in notes)


def test_raw_array_fit_report_survives_geometry_edit_but_geometry_reports_do_not(project):
    client, record, _ = project
    with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
        receive(socket, "document")
        receive(socket, "mesh")
        socket.send_json({"type": "run_analysis", "kind": "material_fit", "request_id": "raw-fit",
            "params": {"stretch": [1, 1.5, 2], "stress": [0, 42222.22222222222, 70000],
                       "model": "neo_hookean"}, "expected_revision_id": record.revision_id})
        receive(socket, "analysis")
        report = record.reports["material_fit"]
        record.reports["geometry_dummy"] = object()
        record.invalidate_solve()
        assert record.reports == {"material_fit": report}
        assert record.last_report is report
        assert report.provenance["scope"] == "material_data"
        download = client.get(f"/export/{record.id}/report.md?kind=material_fit",
                             headers={"X-Design-Revision": record.revision_id})
        assert download.status_code == 200, download.text
        assert report.title in download.text
