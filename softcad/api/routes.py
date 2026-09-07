"""REST: project CRUD (feature-tree JSON save/load). The live edit loop
(parameter drag -> recompile -> mesh) is a WebSocket concern — see `ws.py`."""

from __future__ import annotations

import json
from typing import List

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..materials.model import PRESETS
from .schemas import ProjectCreate, ProjectSummary
from .store import store
from .seeds import SEEDS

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


@router.get("", response_model=list[ProjectSummary])
def list_projects():
    return store.list()


class PickRequest(BaseModel):
    """A point in the part, from a viewport click."""

    point: List[float]


@router.post("/{project_id}/pick")
def pick_feature(project_id: str, body: PickRequest):
    """Which feature-tree node a picked point belongs to.

    The resolution is kernel-side — it compares the leaf geometry fields —
    so the viewport cannot do it locally without shipping the whole feature
    tree's SDFs to the browser. One point in, one node id out.

    Returns `inside` as well, because a raycast that misses the part still
    produces a point and the nearest-surface fallback would answer confidently
    about it. The caller is expected to ignore a pick that is not on the part
    rather than have this invent a refusal for a legitimate query.
    """
    from ..tree.provenance import geometry_nodes, nearest_source

    record = store.get(project_id)
    if record.document.is_empty:
        raise HTTPException(409, "nothing to pick: the document has no features")
    if len(body.point) != 3:
        raise HTTPException(400, f"a pick needs an (x, y, z) point, got {body.point!r}")

    known = geometry_nodes(record.document)
    if not known:
        raise HTTPException(
            409,
            "no leaf feature to pick. Only nodes that contribute geometry "
            "qualify — a boolean or blend restates the whole shape, so "
            "selecting it would select everything.",
        )

    point = np.asarray([body.point], dtype=float)
    node_id = str(nearest_source(record.document, point)[0])
    node = record.document.get_node(node_id)
    inside = bool(np.asarray(record.document.compile()(point))[0] <= 0.0)
    return {"node_id": node_id, "name": node.name or node.node_type, "inside": inside}


@router.post("", response_model=ProjectSummary)
def create_project(body: ProjectCreate):
    if body.seed and body.seed not in SEEDS:
        raise HTTPException(400, f"unknown seed {body.seed!r}; choices: {list(SEEDS)}")
    document = SEEDS[body.seed]() if body.seed else None
    record = store.create(body.name, document)
    return {"id": record.id, "name": record.name}


@router.get("/{project_id}")
def get_project(project_id: str):
    try:
        record = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    return {"id": record.id, "name": record.name, **json.loads(record.document.to_json())}


@router.delete("/{project_id}")
def delete_project(project_id: str):
    store.delete(project_id)
    return {"ok": True}
