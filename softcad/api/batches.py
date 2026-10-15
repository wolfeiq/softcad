"""Independent material catalog: immutable intake, fitting, review and bundles."""
from __future__ import annotations

import copy
import json

from fastapi import APIRouter, HTTPException, Request, WebSocketDisconnect
from fastapi.responses import JSONResponse

from ..materials import batches as data
from ..materials.batches import compute_fit
from ..materials.evaluation import compute_evaluation
from ..revisions import RevisionConflict
from .store import ProjectLoadError, store
from .export import _coordinated

router = APIRouter(prefix="/projects/{project_id}/materials", tags=["material batches"])


def _call(fn, *args):
    try:
        return fn(*args)
    except ProjectLoadError:
        # Preserve the app's recovery response and original-source URL.
        raise
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(503, "material catalog could not be saved; current data was preserved") from exc


async def _body(request):
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > data.MAX_CATALOG_BYTES:
            raise HTTPException(413, "material request exceeds the 8 MiB limit")
        chunks.append(chunk)
    def reject(value):
        raise ValueError("nonfinite JSON values are not accepted")
    try:
        value = json.loads(b"".join(chunks), parse_constant=reject)
        data.canonical(value)  # also rejects a literal such as 1e400
        if not isinstance(value, dict):
            raise ValueError("request must be an object")
        return value
    except (ValueError, TypeError, UnicodeDecodeError, RecursionError) as exc:
        raise HTTPException(400, f"invalid material request: {exc}") from exc


def _catalog(project_id, expected=None):
    record = store.get(project_id)
    if expected is not None:
        data.identity(expected)
        if expected != record.material_catalog["revision_id"]:
            raise RevisionConflict("material catalog changed; refresh before continuing")
    return record.material_catalog


async def _notify(project_id):
    record = store.get(project_id)
    payload = {"type": "material_catalog", "catalog_revision_id": record.material_catalog["revision_id"]}
    for socket in list(record.connections):
        try:
            await socket.send_json(payload)
        except (WebSocketDisconnect, RuntimeError, OSError):
            record.connections.discard(socket)


@router.get("")
async def catalog(project_id: str):
    return _call(lambda: data.summary(_catalog(project_id)))


@router.post("/preview")
async def preview(project_id: str, request: Request):
    body = await _body(request)
    _call(_catalog, project_id)
    return _call(data.preview, body)


@router.post("/batches")
async def save_batch(project_id: str, request: Request):
    body = await _body(request)
    expected = body.pop("expected_catalog_revision_id", None)
    def save():
        data.identity(expected)
        catalog = copy.deepcopy(_catalog(project_id, expected))
        batch = data.make_batch(catalog, body)
        catalog["batches"].append(batch)
        updated = store.publish_material_catalog(project_id, catalog, expected)
        return {"catalog_revision_id": updated["revision_id"], "batch": batch}
    result = _call(save)
    await _notify(project_id)
    return result


@router.get("/batches/{batch_id}")
async def batch_detail(project_id: str, batch_id: str):
    return _call(lambda: copy.deepcopy(data.find(_catalog(project_id), "batches", batch_id)))


@router.get("/fits/{fit_id}")
async def fit_detail(project_id: str, fit_id: str):
    return _call(lambda: copy.deepcopy(data.find(_catalog(project_id), "fits", fit_id)))


@router.get("/evaluations/{evaluation_id}")
async def evaluation_detail(project_id: str, evaluation_id: str):
    def retrieve():
        catalog = _catalog(project_id)
        # Preserve version-1 catalogs until an explicit evaluation/import;
        # an unavailable record is a 404, not an implicit migration.
        return copy.deepcopy(data.find({"evaluations": catalog.get("evaluations", [])},
                                       "evaluations", evaluation_id))
    return JSONResponse(_call(retrieve), headers={
        "Content-Disposition": f'attachment; filename="material-evaluation-{evaluation_id}.json"'})


def _build_fit(project_id, batch, name, options):
    try:
        return compute_fit(batch, name, options)
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/fits")
async def fit_batch(project_id: str, request: Request):
    body = await _body(request)
    if request.headers.get("X-Design-Revision") is None:
        raise HTTPException(400, "fitting requires X-Design-Revision to bind the job to the current project inputs")
    def prepare():
        data.keys(body, {"batch_revision_id", "name", "options", "expected_catalog_revision_id"},
                  {"batch_revision_id", "name", "options", "expected_catalog_revision_id"})
        data.identity(body["expected_catalog_revision_id"])
        catalog = _catalog(project_id, body["expected_catalog_revision_id"])
        data.text(body["name"], "fit name", 120)
        if any(item["name"] == body["name"].strip() for item in catalog["fits"]):
            raise ValueError("fit name already exists; choose a new name for this immutable fit")
        if len(catalog["fits"]) >= data.MAX_RECORDS:
            raise ValueError("material catalog has reached its 128-fit interactive limit")
        return copy.deepcopy(data.find(catalog, "batches", body["batch_revision_id"])), data.fit_options(body["options"])
    batch, options = _call(prepare)
    expected = body["expected_catalog_revision_id"]
    def publish(record, response):
        def save():
            catalog = copy.deepcopy(_catalog(project_id, expected))
            fit = json.loads(response.body)
            catalog["fits"].append(fit)
            updated = store.publish_material_catalog(project_id, catalog, expected)
            return JSONResponse({"catalog_revision_id": updated["revision_id"], "fit": fit})
        return _call(save)
    result = await _coordinated(request, project_id, "material_fit", _build_fit,
                                batch, body["name"], options, publish=publish)
    await _notify(project_id)
    return result


def _build_evaluation(project_id, fit, training, evaluation, name):
    try:
        return compute_evaluation(fit, training, evaluation, name)
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/evaluations")
async def evaluate_batch(project_id: str, request: Request):
    body = await _body(request)
    if request.headers.get("X-Design-Revision") is None:
        raise HTTPException(400, "evaluation requires X-Design-Revision to bind the job to the current project inputs")

    def prepare():
        fields = {"fit_id", "evaluation_batch_revision_id", "name", "expected_catalog_revision_id"}
        data.keys(body, fields, fields)
        expected = data.identity(body["expected_catalog_revision_id"])
        catalog = _catalog(project_id, expected)
        data.text(body["name"], "evaluation name", 120)
        if any(item["name"] == body["name"].strip() for item in catalog.get("evaluations", [])):
            raise ValueError("evaluation name already exists; choose a new name for this immutable record")
        if len(catalog.get("evaluations", [])) >= data.MAX_RECORDS:
            raise ValueError("material catalog has reached its 128-evaluation interactive limit")
        fit = data.find(catalog, "fits", body["fit_id"])
        training = data.find(catalog, "batches", fit["batch_revision_id"])
        evaluation = data.find(catalog, "batches", body["evaluation_batch_revision_id"])
        return copy.deepcopy(fit), copy.deepcopy(training), copy.deepcopy(evaluation)

    fit, training, evaluation = _call(prepare)
    expected = body["expected_catalog_revision_id"]

    def publish(record, response):
        def save():
            catalog = copy.deepcopy(_catalog(project_id, expected))
            artifact = json.loads(response.body)
            catalog["schema_version"] = 2
            catalog.setdefault("evaluations", []).append(artifact)
            updated = store.publish_material_catalog(project_id, catalog, expected)
            return JSONResponse({"catalog_revision_id": updated["revision_id"], "evaluation": artifact})
        return _call(save)

    result = await _coordinated(request, project_id, "material_evaluation", _build_evaluation,
                                fit, training, evaluation, body["name"], publish=publish)
    await _notify(project_id)
    return result


@router.post("/fits/{fit_id}/review")
async def review_fit(project_id: str, fit_id: str, request: Request):
    body = await _body(request)
    def save():
        data.keys(body, {"expected_catalog_revision_id"}, {"expected_catalog_revision_id"})
        expected = data.identity(body["expected_catalog_revision_id"])
        catalog = copy.deepcopy(_catalog(project_id, expected))
        data.find(catalog, "fits", fit_id)
        if fit_id in catalog["reviewed_fit_ids"]:
            raise ValueError("this fit has already been acknowledged")
        catalog["reviewed_fit_ids"].append(fit_id)
        return data.summary(store.publish_material_catalog(project_id, catalog, expected))
    result = _call(save)
    await _notify(project_id)
    return result


@router.get("/bundle")
async def export_bundle(project_id: str, expected_catalog_revision_id: str):
    result = _call(lambda: data.bundle(_catalog(project_id, expected_catalog_revision_id)))
    return JSONResponse(result, headers={"Content-Disposition": f'attachment; filename="{project_id}-materials.json"',
                                         "X-Material-Catalog-Revision": expected_catalog_revision_id})


@router.post("/bundle/preview")
async def preview_bundle(project_id: str, request: Request):
    body = await _body(request)
    _call(data.keys, body, {"bundle"}, {"bundle"})
    catalog = _call(_catalog, project_id)
    try:
        data.import_bundle(catalog, body["bundle"])
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        return {"valid": False, "errors": [str(exc)], "batch_count": 0, "fit_count": 0, "evaluation_count": 0, "warnings": []}
    return {"valid": True, "errors": [], "batch_count": len(body["bundle"]["batches"]),
            "fit_count": len(body["bundle"]["fits"]), "evaluation_count": len(body["bundle"].get("evaluations", [])),
            "warnings": ["Imported fits are externally supplied and cannot be used in comparisons until refitted locally. Review acknowledges data; it does not validate it.",
                         "Imported evaluations retain external provenance; recomputed consistency does not establish independent experiments or physical validity."]}


@router.post("/bundle/import")
async def save_bundle(project_id: str, request: Request):
    body = await _body(request)
    def save():
        data.keys(body, {"bundle", "expected_catalog_revision_id"}, {"bundle", "expected_catalog_revision_id"})
        expected = data.identity(body["expected_catalog_revision_id"])
        catalog = data.import_bundle(_catalog(project_id, expected), body["bundle"])
        return data.summary(store.publish_material_catalog(project_id, catalog, expected))
    result = _call(save)
    await _notify(project_id)
    return result
