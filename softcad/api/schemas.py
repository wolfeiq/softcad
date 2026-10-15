"""Pydantic models for the REST/WebSocket wire format."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ProjectSummary(BaseModel):
    id: str
    name: str
    load_error: Optional[str] = None
    recovery_url: Optional[str] = None


class ProjectCreate(BaseModel):
    name: str = "untitled"
    seed: Optional[str] = None  # e.g. "gripper_finger" to start from a demo document


class NodeCreate(BaseModel):
    node_type: str
    name: Optional[str] = None
    params: Dict[str, Any] = {}
    input_ids: List[str] = []
    set_root: bool = True
