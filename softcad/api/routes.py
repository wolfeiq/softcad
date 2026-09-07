"""REST: project CRUD (feature-tree JSON save/load). The live edit loop
(parameter drag -> recompile -> mesh) is a WebSocket concern — see `ws.py`."""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException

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
