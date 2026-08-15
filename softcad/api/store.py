"""File-backed project storage. Each project is a `Document` persisted as
JSON under `PROJECTS_DIR/<id>.json`, plus an in-memory undo/redo stack of
JSON snapshots — a `Document` is just data, so snapshotting `to_json()`
around each committed mutation gives undo/redo for free, no separate undo
log format needed."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from ..tree.document import Document

PROJECTS_DIR = Path(__file__).resolve().parents[2] / "projects"
_MAX_HISTORY = 100


class ProjectRecord:
    def __init__(self, id: str, name: str, document: Document):
        self.id = id
        self.name = name
        self.document = document
        self._history: List[str] = [document.to_json()]
        self._index = 0

    def snapshot(self) -> None:
        self._history = self._history[: self._index + 1]
        self._history.append(self.document.to_json())
        self._index += 1
        if len(self._history) > _MAX_HISTORY:
            overflow = len(self._history) - _MAX_HISTORY
            self._history = self._history[overflow:]
            self._index -= overflow

    def undo(self) -> bool:
        if self._index == 0:
            return False
        self._index -= 1
        self.document = Document.from_json(self._history[self._index])
        return True

    def redo(self) -> bool:
        if self._index >= len(self._history) - 1:
            return False
        self._index += 1
        self.document = Document.from_json(self._history[self._index])
        return True


class ProjectStore:
    def __init__(self, directory: Path = PROJECTS_DIR):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self._records: Dict[str, ProjectRecord] = {}

    def create(self, name: str, document: Optional[Document] = None) -> ProjectRecord:
        pid = uuid.uuid4().hex[:12]
        record = ProjectRecord(pid, name, document or Document())
        self._records[pid] = record
        self.save(pid)
        return record

    def get(self, project_id: str) -> ProjectRecord:
        if project_id not in self._records:
            self._load(project_id)
        return self._records[project_id]

    def list(self) -> List[Dict[str, str]]:
        ids = set(self._records.keys())
        for path in self.directory.glob("*.json"):
            ids.add(path.stem)
        out = []
        for pid in sorted(ids):
            try:
                record = self.get(pid)
            except FileNotFoundError:
                continue
            out.append({"id": pid, "name": record.name})
        return out

    def save(self, project_id: str) -> None:
        record = self._records[project_id]
        path = self.directory / f"{project_id}.json"
        payload = {"name": record.name, "document": json.loads(record.document.to_json())}
        path.write_text(json.dumps(payload, indent=2))

    def delete(self, project_id: str) -> None:
        self._records.pop(project_id, None)
        path = self.directory / f"{project_id}.json"
        if path.exists():
            path.unlink()

    def _load(self, project_id: str) -> None:
        path = self.directory / f"{project_id}.json"
        if not path.exists():
            raise FileNotFoundError(project_id)
        data = json.loads(path.read_text())
        document = Document.from_json(json.dumps(data["document"]))
        self._records[project_id] = ProjectRecord(project_id, data["name"], document)


store = ProjectStore()
