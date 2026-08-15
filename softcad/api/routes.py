"""REST: project CRUD (feature-tree JSON save/load). The live edit loop
(parameter drag -> recompile -> mesh) is a WebSocket concern — see `ws.py`."""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException

from .schemas import ProjectCreate, ProjectSummary
from .seeds import SEEDS
from .store import store

router = APIRouter(prefix="/projects", tags=["projects"])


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
