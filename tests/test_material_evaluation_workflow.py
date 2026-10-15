"""Real catalog/HTTP/job journeys; manual laws and bounded scalar predictions.

No optimizer, field sampling, mesh, or structural solve runs in this module.
"""

import copy
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from starlette.requests import Request

from softcad.api import batches as api, jobs, store as storage, ws
from softcad.materials import batches
from softcad.tree import Document

from test_material_batch_workflow import project as material_project, base, receive, save
from test_material_evaluation import frozen_fit, make_dataset


@pytest.fixture
def project(material_project):
    client, record, fresh = material_project
    fitted, training = frozen_fit()
    fitted["options"].update(nu=.49, rho_kg_m3=1100)
    fitted = batches.seal(fitted)
    target = make_dataset([(1.5, 230, "uniaxial", "new-specimen"),
                           (2., 350, "uniaxial", "new-specimen"),
                           ("bad", "bad", "uniaxial", "excluded-specimen", "false", "equipment error")])
    catalog = copy.deepcopy(record.material_catalog)
    catalog["batches"] = [training, target]
    catalog["fits"] = [fitted]
    fresh.publish_material_catalog(record.id, catalog, catalog["revision_id"])
    return client, record, fresh, fitted, training, target


def evaluate(client, record, selected_fit_id, selected_target_id, *, headers=None, **changes):
    return client.post(base(record) + "/evaluations", json={
        "name": "Frozen curve evaluation", "fit_id": selected_fit_id, "evaluation_batch_revision_id": selected_target_id,
        "expected_catalog_revision_id": record.material_catalog["revision_id"], **changes},
        headers=headers if headers is not None else {
            "X-Design-Revision": record.revision_id,
            "X-Project-Revision": str(record.revision), "X-Request-ID": uuid.uuid4().hex})


def get_bundle(client, record):
    response = client.get(base(record) + "/bundle", params={
        "expected_catalog_revision_id": record.material_catalog["revision_id"]})
    assert response.status_code == 200, response.text
    return response.json()


def import_bundle(client, record, bundle):
    return client.post(base(record) + "/bundle/import", json={"bundle": bundle,
        "expected_catalog_revision_id": record.material_catalog["revision_id"]})


def test_legacy_catalog_and_bundle_remain_exact_without_evaluation_or_read_migration(project):
    client, record, fresh, fitted, _, _ = project
    original = fresh.source(record.id)
    catalog = copy.deepcopy(record.material_catalog)
    assert catalog["schema_version"] == 1 and "evaluations" not in catalog
    assert client.get(base(record)).json()["evaluations"] == []
    assert client.get(base(record) + "/evaluations/" + "a" * 32).status_code == 404
    old_bundle = get_bundle(client, record)
    assert old_bundle["schema_version"] == 1 and "evaluations" not in old_bundle
    restarted = storage.ProjectStore(fresh.directory).get(record.id)
    assert restarted.material_catalog == catalog
    assert fresh.source(record.id) == original
    assert restarted.material_catalog["fits"] == [fitted]


def test_save_evaluation_retains_fit_rows_geometry_history_results_and_exact_download(project):
    client, record, fresh, fitted, training, target = project
    sentinel = object()
    record.last_solve = record.last_report = sentinel
    before = (record.document.to_json(), record.revision_id, record.variants, list(record._history))
    original_fit = copy.deepcopy(fitted)
    old_catalog = record.material_catalog["revision_id"]
    with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
        receive(socket, "document")
        receive(socket, "mesh")
        response = evaluate(client, record, fitted["id"], target["id"])
        assert response.status_code == 200, response.text
        result = response.json()["evaluation"]
        notice = receive(socket, "material_catalog")
        assert notice["catalog_revision_id"] == response.json()["catalog_revision_id"]
    assert response.headers["X-Design-Revision"] == before[1]
    assert response.headers["X-Job-ID"]
    assert response.json()["catalog_revision_id"] != old_catalog
    assert record.material_catalog["schema_version"] == 2
    assert result["fit_content_hash"] == result["source_fit_content_hash"] == fitted["content_hash"]
    assert result["training_dataset_hash"] == training["content_hash"]
    assert result["evaluation_dataset_hash"] == target["content_hash"]
    assert [row["row_number"] for row in result["rows"]] == [2, 3, 4]
    assert result["rows"][2]["prediction_status"] == "excluded"
    assert result["rows"][2]["predicted_pa"] is None
    assert result["physical_validation"] == result["experimental_independence"] == "unknown"
    summary = client.get(base(record)).json()
    assert summary["evaluations"] == [{key: value for key, value in result.items() if key != "rows"}]
    download = client.get(base(record) + "/evaluations/" + result["id"])
    assert download.status_code == 200 and download.json() == result
    assert "attachment" in download.headers["content-disposition"]
    assert client.get(base(record) + "/fits/" + fitted["id"]).json() == original_fit
    assert record.material_catalog["fits"] == [original_fit]
    assert record.material_catalog["batches"] == [training, target]
    assert (record.document.to_json(), record.revision_id, record.variants, list(record._history)) == before
    assert record.last_solve is record.last_report is sentinel
    assert record.active_job is None
    restarted = storage.ProjectStore(fresh.directory).get(record.id)
    assert restarted.material_catalog == record.material_catalog
    bundle = get_bundle(client, record)
    assert bundle["schema_version"] == 2 and bundle["evaluations"] == [result]


def test_evaluation_preserves_existing_review_and_does_not_promote_fit_or_comparison(project):
    client, record, _, fitted, training, _ = project
    before = copy.deepcopy(client.get(base(record)).json()["fits"])
    assert before[0]["comparison_available"] is False
    assert evaluate(client, record, fitted["id"], training["id"]).status_code == 200
    assert client.get(base(record)).json()["fits"] == before
    assert record.material_catalog["reviewed_fit_ids"] == []
    review = client.post(base(record) + f"/fits/{fitted['id']}/review", json={
        "expected_catalog_revision_id": record.material_catalog["revision_id"]})
    assert review.status_code == 200
    qualified_before = copy.deepcopy(client.get(base(record)).json()["fits"])
    assert evaluate(client, record, fitted["id"], training["id"], name="Replay after review").status_code == 200
    assert client.get(base(record)).json()["fits"] == qualified_before
    _, notes, untrusted = ws._resolve_materials(record, ["fit:" + fitted["id"]])
    assert "fit:" + fitted["id"] in untrusted
    assert notes and record.material_catalog["fits"][0]["held_out_validation"] == "not_performed"


@pytest.mark.parametrize("changes,status", [
    ({"name": " "}, 400), ({"name": "x" * 121}, 400),
    ({"fit_id": "bad"}, 400), ({"fit_id": "f" * 32}, 404),
    ({"evaluation_batch_revision_id": []}, 400),
    ({"evaluation_batch_revision_id": "f" * 32}, 404),
    ({"expected_catalog_revision_id": "a" * 32}, 409),
    ({"extra": 1}, 400),
])
def test_invalid_or_stale_evaluation_admission_preserves_catalog(project, changes, status):
    client, record, fresh, fitted, _, target = project
    before = fresh.source(record.id)
    response = evaluate(client, record, fitted["id"], target["id"], **changes)
    assert response.status_code == status, response.text
    assert fresh.source(record.id) == before
    assert record.active_job is None


@pytest.mark.parametrize("headers,status", [({}, 400), ({"X-Design-Revision": "bad"}, 400),
                                           ({"X-Design-Revision": "a" * 32}, 409)])
def test_design_identity_guard_is_required_even_though_geometry_is_not_evaluated(project, headers, status):
    client, record, fresh, fitted, _, target = project
    before = fresh.source(record.id)
    response = evaluate(client, record, fitted["id"], target["id"], headers=headers)
    assert response.status_code == status, response.text
    assert fresh.source(record.id) == before


def test_duplicate_evaluation_name_cannot_overwrite_immutable_record(project):
    client, record, fresh, fitted, _, target = project
    first = evaluate(client, record, fitted["id"], target["id"])
    assert first.status_code == 200
    before = fresh.source(record.id)
    second = evaluate(client, record, fitted["id"], target["id"])
    assert second.status_code == 400 and "already exists" in second.json()["detail"]
    assert fresh.source(record.id) == before


def test_failed_evaluation_write_does_not_promote_catalog_or_mutate_live_evidence(project, monkeypatch):
    client, record, fresh, fitted, _, target = project
    sentinel = object()
    record.last_solve = record.last_report = sentinel
    before = (fresh.source(record.id), copy.deepcopy(record.material_catalog),
              record.document.to_json(), record.revision_id, list(record._history))

    def fail(*args, **kwargs):
        raise OSError("controlled evaluation write failure")

    monkeypatch.setattr(fresh, "_write", fail)
    response = evaluate(client, record, fitted["id"], target["id"])
    assert response.status_code == 503, response.text
    assert (fresh.source(record.id), record.material_catalog, record.document.to_json(),
            record.revision_id, list(record._history)) == before
    assert record.last_solve is record.last_report is sentinel
    assert record.material_catalog["schema_version"] == 1 and record.active_job is None


def test_catalog_evaluation_survives_checkpoint_restore_variant_switch_and_restart(project):
    client, record, fresh, fitted, _, target = project
    checkpoint = fresh.save_revision(record.id, "Before evaluation", record.revision_id)
    main = record.active_variant_id
    assert evaluate(client, record, fitted["id"], target["id"]).status_code == 200
    catalog = copy.deepcopy(record.material_catalog)
    fresh.create_variant(record.id, "Other design", "current", record.revision_id)
    head = next(v for v in record.variants if v.id == main)
    fresh.switch_variant(record.id, main, record.revision_id, head.head_revision_id)
    fresh.restore_revision(record.id, checkpoint["id"], record.revision_id)
    assert record.material_catalog == catalog
    assert storage.ProjectStore(fresh.directory).get(record.id).material_catalog == catalog


def test_repeated_bundle_import_rebinds_hashes_preserves_original_provenance_and_refuses_promotion(project):
    client, record, fresh, fitted, _, target = project
    response = evaluate(client, record, fitted["id"], target["id"])
    assert response.status_code == 200
    original = response.json()["evaluation"]
    bundle = get_bundle(client, record)
    other = fresh.create("Imported evaluation", Document.from_json(record.document.to_json()))
    before = fresh.source(other.id)
    preview = client.post(base(other) + "/bundle/preview", json={"bundle": bundle})
    assert preview.json()["valid"] and preview.json()["evaluation_count"] == 1
    assert fresh.source(other.id) == before
    result = import_bundle(client, other, bundle)
    assert result.status_code == 200, result.text
    imported = other.material_catalog["evaluations"][0]
    imported_fit = other.material_catalog["fits"][0]
    assert imported["origin"] == imported_fit["origin"] == "imported"
    assert imported["imported_from_hash"] == original["content_hash"]
    assert imported["fit_content_hash"] == imported_fit["content_hash"] != fitted["content_hash"]
    assert imported["source_fit_content_hash"] == original["source_fit_content_hash"] == fitted["content_hash"]
    assert imported["rows"] == original["rows"] and imported["statistics"] == original["statistics"]
    assert result.json()["fits"][0]["comparison_available"] is False
    assert imported_fit["diagnostics"]["numerical_checks_passed"] is False
    recomputed = evaluate(client, other, imported_fit["id"], target["id"], name="Locally recomputed external law")
    assert recomputed.status_code == 200, recomputed.text
    assert recomputed.json()["evaluation"]["origin"] == "local"
    assert other.material_catalog["fits"][0] == imported_fit
    assert client.get(base(other)).json()["fits"][0]["comparison_available"] is False
    again = fresh.create("Imported twice", Document.from_json(record.document.to_json()))
    second_bundle = get_bundle(client, other)
    response = import_bundle(client, again, second_bundle)
    assert response.status_code == 200, response.text
    rebound = again.material_catalog["fits"][0]
    assert len(again.material_catalog["evaluations"]) == 2
    for item, source in zip(again.material_catalog["evaluations"], second_bundle["evaluations"]):
        assert item["origin"] == "imported" and item["fit_content_hash"] == rebound["content_hash"]
        assert item["source_fit_content_hash"] == source["source_fit_content_hash"]
        assert item["imported_from_hash"] == source["content_hash"]
        assert item["physical_validation"] == item["experimental_independence"] == "unknown"
    assert record.material_catalog["fits"] == [fitted]
    assert record.material_catalog["evaluations"] == [original]
    assert storage.ProjectStore(fresh.directory).get(again.id).material_catalog == again.material_catalog


@pytest.mark.parametrize("path,new", [
    (("rows", 0, "predicted_pa"), 999.), (("statistics", "rmse_pa"), 0.),
    (("overlap", "matching_included_rows"), 500), (("counts", "failed"), 5),
    (("physical_validation",), "verified"), (("experimental_independence",), "verified"),
])
def test_rehashed_fabricated_evaluation_is_refused_by_preview_import_and_recovery(project, path, new):
    client, record, fresh, fitted, _, target = project
    assert evaluate(client, record, fitted["id"], target["id"]).status_code == 200
    bundle = get_bundle(client, record)
    forged = bundle["evaluations"][0]
    parent = forged
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = new
    bundle["evaluations"][0] = batches.seal(forged)
    other = fresh.create("Do not import forged evidence", Document.from_json(record.document.to_json()))
    before = fresh.source(other.id)
    preview = client.post(base(other) + "/bundle/preview", json={"bundle": bundle})
    assert preview.status_code == 200 and preview.json()["valid"] is False
    assert preview.json()["errors"]
    assert import_bundle(client, other, bundle).status_code == 400
    assert fresh.source(other.id) == before
    payload = json.loads(fresh.source(record.id))
    payload["material_catalog"]["evaluations"][0] = bundle["evaluations"][0]
    corrupt = json.dumps(payload).encode()
    fresh._path(record.id).write_bytes(corrupt)
    fresh._records.pop(record.id)
    response = client.get(base(record))
    assert response.status_code == 409, response.text
    assert fresh.source(record.id) == corrupt and record.id not in fresh._records
    assert client.get(response.json()["recovery_url"]).content == corrupt


def test_evaluation_bundle_failed_write_and_collision_leave_catalog_unchanged(project, monkeypatch):
    client, record, fresh, fitted, _, target = project
    assert evaluate(client, record, fitted["id"], target["id"]).status_code == 200
    bundle = get_bundle(client, record)
    before = fresh.source(record.id)
    assert import_bundle(client, record, bundle).status_code == 400
    assert fresh.source(record.id) == before
    other = fresh.create("Failed import", Document.from_json(record.document.to_json()))
    before = fresh.source(other.id), copy.deepcopy(other.material_catalog)

    def fail(*args, **kwargs):
        raise OSError("controlled import write failure")

    monkeypatch.setattr(fresh, "_write", fail)
    assert import_bundle(client, other, bundle).status_code == 503
    assert (fresh.source(other.id), other.material_catalog) == before


@pytest.mark.parametrize("action", ["cancel", "edit", "catalog", "switch"])
def test_admitted_evaluation_inputs_remain_frozen_and_cancelled_or_stale_work_never_publishes(project, monkeypatch, action):
    client, record, fresh, fitted, training, target = project
    main = record.active_variant_id
    fresh.create_variant(record.id, "Other design", "current", record.revision_id)
    admitted = copy.deepcopy((fitted, training, target))
    entered, release = threading.Event(), threading.Event()
    observed = []
    original = api.compute_evaluation

    def blocked(fit, source, evaluation, name):
        observed.append(copy.deepcopy((fit, source, evaluation)))
        entered.set()
        assert release.wait(8), "controlled evaluation worker was not released"
        observed.append(copy.deepcopy((fit, source, evaluation)))
        return original(fit, source, evaluation, name)

    monkeypatch.setattr(api, "compute_evaluation", blocked)
    try:
        with client.websocket_connect(f"/ws/{record.id}?jobs=1") as socket:
            receive(socket, "document")
            receive(socket, "mesh")
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(evaluate, client, record, fitted["id"], target["id"])
                try:
                    assert entered.wait(5)
                    job = receive(socket, "job_state", lambda m: m["job"] is not None)["job"]
                    assert job["kind"] == "material_evaluation"
                    assert evaluate(client, record, fitted["id"], target["id"]).status_code == 409
                    if action == "cancel":
                        socket.send_json({"type": "cancel", "job_id": job["id"]})
                        receive(socket, "job_state", lambda m: m["job"] and m["job"]["state"] == "cancelling")
                    elif action == "catalog":
                        assert save(client, record, name="Additional dataset").status_code == 200
                    else:
                        message = {"request_id": "change-during-evaluation",
                            "expected_revision_id": record.revision_id,
                            "expected_variant_activation_id": record.variant_activation_id}
                        if action == "edit":
                            message.update(type="set_param", node_id="box", key="size", value=[12, 10, 10])
                        else:
                            head = next(v for v in record.variants if v.id == main)
                            message.update(type="switch_variant", variant_id=main,
                                           expected_target_revision_id=head.head_revision_id)
                        socket.send_json(message)
                        receive(socket, "document")
                        receive(socket, "mesh")
                    before = fresh.source(record.id)
                    assert record.active_job is not None
                finally:
                    release.set()
                response = future.result(timeout=5)
                assert response.status_code == 409, response.text
            assert observed == [admitted, admitted]
            assert record.material_catalog.get("evaluations", []) == []
            assert fresh.source(record.id) == before
            assert record.active_job is None
    finally:
        release.set()


def test_disconnect_at_final_publication_boundary_does_not_persist_evaluation(project, monkeypatch):
    client, record, fresh, fitted, _, target = project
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
    response = evaluate(client, record, fitted["id"], target["id"])
    assert response.status_code == 409, response.text
    assert fresh.source(record.id) == before
    assert record.material_catalog.get("evaluations", []) == []
