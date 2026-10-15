"""REST: project CRUD (feature-tree JSON save/load). The live edit loop
(parameter drag -> recompile -> mesh) is a WebSocket concern — see `ws.py`."""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, StrictStr

from ..describe import (ENVIRONMENTS, FABRICATION, MORPHOLOGIES, TARGET_UNITS,
                        Intent, starting_point, summary)
from ..materials.model import PRESETS
from .schemas import ProjectCreate, ProjectSummary
from .store import ProjectLoadError, store
from .seeds import SEEDS
from ..design_brief import validate_brief
from ..tree.document import Document
from ..revisions import RevisionConflict

router = APIRouter(prefix="/projects", tags=["projects"])
materials_router = APIRouter(prefix="/materials", tags=["materials"])


@materials_router.get("")
def list_materials():
    """The preset library, for material-picker dropdowns in the UI."""
    return [
        {"key": key, "name": m.name, "E": m.E, "nu": m.nu, "rho": m.rho,
         "model": m.model,
         # None for most presets, and the UI must show that as "unknown"
         # rather than substituting anything: a margin against a guessed
         # break strain is confident, plausible and made up.
         "elongation_at_break": m.elongation_at_break}
        for key, m in sorted(PRESETS.items(), key=lambda kv: kv[1].E)
    ]


envelopes_router = APIRouter(prefix="/envelopes", tags=["envelopes"])
describe_router = APIRouter(prefix="/describe", tags=["describe"])


@envelopes_router.get("")
def list_envelopes():
    """This project's measured accuracy envelope, per solve tier.

    Surfaced so the UI can state it beside the solve controls rather than
    leaving it in the README. The numbers are already measured and
    `TierEnvelope.summary()` already formats them — the only thing missing
    was a way for the browser to ask.
    """
    from ..report import TIER_ENVELOPES

    return [
        {"key": key, "name": env.name, "summary": env.summary(),
         "low": env.fraction_of_closed_form[0], "high": env.fraction_of_closed_form[1],
         "basis": env.basis, "caveats": list(getattr(env, "caveats", []) or [])}
        for key, env in TIER_ENVELOPES.items()
    ]


@router.get("", response_model=list[ProjectSummary], response_model_exclude_none=True)
def list_projects():
    return store.list()


class PickRequest(BaseModel):
    """A point in the part, from a viewport click."""

    point: List[float]
    expected_revision_id: StrictStr | None = None


@router.post("/{project_id}/pick")
async def pick_feature(project_id: str, body: PickRequest):
    """Which feature-tree node a picked point belongs to.

    The resolution is kernel-side — it compares the leaf geometry fields —
    so the viewport cannot do it locally without shipping the whole feature
    tree's SDFs to the browser. One point in, one node id out.

    Returns `inside` as well, because a raycast that misses the part still
    produces a point and the nearest-surface fallback would answer confidently
    about it. The caller is expected to ignore a pick that is not on the part
    rather than have this invent a refusal for a legitimate query.
    """
    from ..tree.provenance import geometry_nodes, nearest_occurrence
    from ..revisions import revision_id

    try:
        record = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    # A tiny read-only query: capture root, occurrence and identity on the
    # WS event loop without awaits. Legacy readers may omit the guard.
    if body.expected_revision_id is not None:
        try:
            revision_id(body.expected_revision_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        if body.expected_revision_id != record.revision_id:
            raise HTTPException(409, "the design revision changed; pick on the current design")
    if record.document.is_empty:
        raise HTTPException(409, "nothing to pick: the document has no features")
    if len(body.point) != 3:
        raise HTTPException(400, f"a pick needs an (x, y, z) point, got {body.point!r}")
    if not np.isfinite(body.point).all():
        raise HTTPException(400, "a pick needs finite coordinates")

    known = geometry_nodes(record.document)
    if not known:
        raise HTTPException(
            409,
            "no leaf feature to pick. Only nodes that contribute geometry "
            "qualify — a boolean or blend restates the whole shape, so "
            "selecting it would select everything.",
        )

    point = np.asarray([body.point], dtype=float)
    ids, paths = nearest_occurrence(record.document, point)
    node_id = str(ids[0])
    node = record.document.get_node(node_id)
    inside = bool(np.asarray(record.document.compile()(point))[0] <= 0.0)
    return {"node_id": node_id, "name": node.name or node.node_type, "inside": inside,
            "occurrence_path": paths[0], "revision_id": record.revision_id}


@router.post("", response_model=ProjectSummary, response_model_exclude_none=True)
def create_project(body: ProjectCreate):
    if body.seed and body.seed not in SEEDS:
        raise HTTPException(400, f"unknown seed {body.seed!r}; choices: {list(SEEDS)}")
    document = SEEDS[body.seed]() if body.seed else None
    record = store.create(body.name, document)
    return {"id": record.id, "name": record.name}


@router.get("/{project_id}")
async def get_project(project_id: str):
    # No await between reading the identity and serializing the document:
    # WebSocket mutations run on this same event loop. A sync route would
    # run in a worker and could combine an old identity with new inputs.
    try:
        record = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    return {"id": record.id, "name": record.name, "revision_id": record.revision_id,
            "active_variant_id": record.active_variant_id,
            "variant_activation_id": record.variant_activation_id,
            **json.loads(record.document.to_json())}


@router.get("/{project_id}/source")
def project_source(project_id: str):
    """Download the stored source without interpreting or overwriting it."""
    try:
        source = store.source(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    return Response(source, media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{project_id}-source.json"'})


@router.delete("/{project_id}")
def delete_project(project_id: str):
    try:
        store.delete(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    return {"ok": True}


class RevisionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: StrictStr
    expected_revision_id: StrictStr


def _revision_call(operation, *args):
    try:
        return operation(*args)
    except ProjectLoadError:
        raise  # The app's recovery handler retains the source-download URL.
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    except KeyError:
        raise HTTPException(404, "saved design not found")
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except OSError as exc:
        raise HTTPException(503, f"Could not save revisions; the open project was not changed: {exc}")


@router.get("/{project_id}/revisions")
async def list_revisions(project_id: str):
    # Selection and identity capture share the WS event loop, without awaits.
    return _revision_call(store.revisions, project_id)


@router.post("/{project_id}/revisions")
async def save_revision(project_id: str, body: RevisionCreate):
    return _revision_call(store.save_revision, project_id, body.name, body.expected_revision_id)


@router.get("/{project_id}/revisions/compare")
async def compare_revisions(project_id: str, base: str, target: str = "current"):
    return _revision_call(store.compare_revisions, project_id, base, target)


@router.get("/{project_id}/revisions/{saved_id}/source")
async def revision_source(project_id: str, saved_id: str):
    source = _revision_call(store.revision_source, project_id, saved_id)
    return Response(source, media_type="application/json",
                    headers={"Content-Disposition":
                             f'attachment; filename="{project_id}-revision-{saved_id}.json"'})


@router.get("/{project_id}/variants")
async def list_variants(project_id: str):
    return _revision_call(store.list_variants, project_id)


@router.get("/{project_id}/variants/compare")
async def compare_variants(project_id: str, base: str, target: str = "current"):
    return _revision_call(store.compare_variants, project_id, base, target)


@router.get("/{project_id}/variants/{variant_id}/source")
async def variant_source(project_id: str, variant_id: str, expected_target_revision_id: str):
    source = _revision_call(store.variant_source, project_id, variant_id, expected_target_revision_id)
    return Response(source, media_type="application/json",
                    headers={"Content-Disposition":
                             f'attachment; filename="{project_id}-variant-{variant_id}.json"'})


class IntentBody(BaseModel):
    """Stage 1 intent. Every field is checked against a registry rather than
    stored as free text -- a target this tool has never heard of would be
    collected, displayed beside the ones that ARE checked, and never checked."""
    morphology: str
    environment: str = "air"
    fabrication: str = "undecided"
    targets: Dict[str, float] = {}
    tether: bool = True
    tether_length_m: float | None = None
    water: str | None = None
    depth_m: float | None = None
    current_m_s: list[float] | None = None
    mission_duration_s: float | None = None
    notes: str = ""
    name: str = "new design"


def _intent_brief(body: IntentBody) -> dict:
    return validate_brief({
        "schema_version": 1, "morphology": body.morphology,
        "environment": body.environment, "fabrication": body.fabrication,
        "targets": {key: {"value": value, "unit": TARGET_UNITS.get(key)}
                    for key, value in body.targets.items()},
        "tether": body.tether, "tether_length_m": body.tether_length_m,
        "water": body.water, "depth_m": body.depth_m, "current_m_s": body.current_m_s,
        "mission_duration_s": body.mission_duration_s, "notes": body.notes,
    })


@describe_router.get("/options")
def describe_options():
    """What Stage 1 accepts, with what the tool models about each.

    Served rather than hard-coded in the client for the reason the analysis
    kinds already are: two lists that must agree, in two languages, with
    nothing but a test between them. Here the client can simply ask.
    """
    return {
        "morphologies": [
            {"key": k, "summary": v["summary"],
             "library": v.get("library"), "seed": v.get("seed")}
            for k, v in MORPHOLOGIES.items()
        ],
        "environments": [
            {"key": k, "modelled": bool(v["modelled"]), "note": v["note"]}
            for k, v in ENVIRONMENTS.items()
        ],
        "fabrication": [
            {"key": k, "supported": bool(v["supported"]), "note": v["note"]}
            for k, v in FABRICATION.items()
        ],
        "targets": [{"key": k, "unit": u} for k, u in TARGET_UNITS.items()],
    }


@describe_router.post("")
def describe(body: IntentBody):
    """Judge an intent without building anything.

    Deliberately side-effect free. The question this answers -- "can this tool
    tell me what I need to know" -- is worth asking before committing to a
    design, and making it create a project would mean the honest answer "most
    of what you want is unmodelled here" still left a project behind.
    """
    try:
        _intent_brief(body)
        intent = Intent(morphology=body.morphology, environment=body.environment,
                        fabrication=body.fabrication, targets=dict(body.targets),
                        tether=body.tether)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return summary(intent)


@describe_router.post("/project", response_model=ProjectSummary, response_model_exclude_none=True)
def create_from_intent(body: IntentBody):
    """Create a project from an intent, seeded where a seed fits.

    A morphology with no seed gets an empty document rather than the nearest
    one. Handing a swimmer a gripper would be edited into shape by someone who
    assumed the tool had understood them, and the geometry would carry a
    provenance that never matched the intent.
    """
    try:
        brief = _intent_brief(body)
        intent = Intent(morphology=body.morphology, environment=body.environment,
                        fabrication=body.fabrication, targets=dict(body.targets),
                        tether=body.tether)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    seed, _ = starting_point(intent)
    document = SEEDS[seed]() if seed else Document()
    document.set_brief(brief)
    record = store.create(body.name, document)
    return {"id": record.id, "name": record.name}
