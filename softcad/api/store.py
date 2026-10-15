"""File-backed project storage. Each project is a `Document` persisted as
JSON under `PROJECTS_DIR/<id>.json`, plus an in-memory undo/redo stack of
JSON snapshots — a `Document` is just data, so snapshotting `to_json()`
around each committed mutation gives undo/redo for free, no separate undo
log format needed."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from threading import RLock
from typing import Any, Dict, List, Optional

from ..tree.document import Document
from ..design_brief import SCHEMA_VERSION, check_schema

PROJECTS_DIR = Path(__file__).resolve().parents[2] / "projects"
_MAX_HISTORY = 100


class ProjectLoadError(ValueError):
    """A saved project cannot be safely interpreted; leave its bytes intact."""

    def __init__(self, project_id, cause):
        self.project_id = project_id
        self.recovery_url = f"/projects/{project_id}/source"
        super().__init__(f"Cannot open this project: {cause}. The saved file was not changed. "
                         "Download its original source for recovery; use a compatible softcad version "
                         "for a newer schema, or repair a copy of an invalid file.")


def _locked(method):
    """Serialize cache admission and file replacement within one store."""
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


@dataclass(frozen=True)
class FittedMaterial:
    """A `Material` fitted to measured data, plus what the fit could not see.

    The pair exists because `modes` has to survive persistence and `Material`
    has nowhere to put it. A law reproduces the deformation modes it was fitted
    to far better than the ones it was not — uniaxial-only Yeoh reproduces
    uniaxial to 1.7% and equibiaxial to 16.2% — and a pressurised chamber wall
    is equibiaxial. Dropping that at the moment the numbers become usable is
    exactly backwards.

    Not added as a field on `Material` itself: it is a frozen dataclass
    constructed in `materials/model.py`, in every preset, and by `blend`, and
    a mode tuple means nothing for a datasheet preset that was never fitted to
    anything.
    """

    material: object
    #: Deformation modes the fit actually saw, from `MaterialFit.modes`.
    modes: tuple = ("uniaxial",)
    #: `MaterialFit.is_trustworthy` at the moment it was persisted.
    #:
    #: **A `Material` cannot carry this and that is the whole problem.**
    #: `material_from_fit` refuses to build one from an untrustworthy fit
    #: precisely because "the resulting Material would be indistinguishable
    #: from a good one downstream" -- and it offers `strict=False` to override,
    #: which is reachable from the wire. Overridden, the Material really is
    #: indistinguishable: it goes into a comparison, the comparison marks its
    #: ratio trustworthy, and the analysis reports itself certifiable, for a law
    #: that failed the checks meant to stop exactly that.
    #:
    #: So the mark rides alongside instead. Anything that substitutes this
    #: material has to look at it.
    trustworthy: bool = True
    #: `MaterialFit.relative_residual`, so a caller can say how badly.
    relative_residual: float = 0.0
    #: `MaterialFit.failure_reason` -- WHICH check failed, in a sentence.
    #:
    #: Without it a consumer can only assume, and the assumption it reached for
    #: was the residual: a law that failed on stretch range or restart consensus
    #: was told its residual was too high, quoting a number plainly inside the
    #: limit it was said to exceed. The six failures have different fixes -- pull
    #: the sample further, change the model, raise `starts`, fit fewer terms --
    #: so naming the wrong one sends the caller to change the wrong thing.
    failure_reason: str = ""

    @property
    def uncovered(self) -> tuple:
        from ..materials.fit import DEFORMATION_MODES

        return tuple(m for m in DEFORMATION_MODES if m not in self.modes)


@dataclass(frozen=True)
class SolveSnapshot:
    """What a solve leaves behind for the analyses that follow it.

    Deliberately the mesh and the result rather than the serialised payload:
    `strain_report` wants `mesh.tets`, which never goes on the wire, and
    reconstructing tets from the surface faces the client received is not
    possible.

    One per project, not a history. A solve is tens of thousands of floats
    and the only consumer is "the analysis I am running now"; keeping every
    solve would grow without bound for a benefit nobody asked for.
    """

    mesh: Any            # TetMesh
    result: Any          # SolveResult
    quality: str
    #: The document that produced it, so a consumer can assert freshness
    #: rather than trusting that invalidation fired.
    document_json: str
    revision_id: Optional[str] = None


class ProjectRecord:
    def __init__(self, id: str, name: str, document: Document):
        self.id = id
        self.name = name
        self.document = document
        # Monotonic even across undo/redo: returning to the same geometry
        # must not revive a computation started before an intervening edit.
        self.revision = 0
        # A durable identity for these authored inputs, independent of the
        # session counter. Undo creates a new identity rather than reviving work.
        self.revision_id = uuid.uuid4().hex
        self.connections: set = set()
        self.job_connections: set = set()
        self.active_job: Optional[dict] = None
        self.job_generation = 0
        # Request IDs are unique within this in-memory project session. A
        # cancellation that precedes HTTP admission must survive until that
        # request arrives. Neither this set nor jobs persist across restart.
        self.cancelled_requests: set[str] = set()
        self._history: List[str] = [document.to_json()]
        self._index = 0
        #: The most recent solve, or None. `_send_solve` used to compute the
        #: mesh and result, serialise them and drop both — while
        #: `strain_report` needs exactly `mesh.vertices`, `mesh.tets` and
        #: `result.positions`, so every downstream analysis had to re-solve.
        self.last_solve: Optional["SolveSnapshot"] = None
        #: The most recent analysis, as a built `report.Report` rather than
        #: the JSON that was sent. Rebuilding `Quantity` objects from a wire
        #: payload would skip `__post_init__`, which is the thing that
        #: enforces "no number without a basis" — so the export would be the
        #: one path in the system where that guarantee did not hold.
        self.last_report: Optional[object] = None
        #: Every retained analysis, keyed by `ws.ANALYSIS_KINDS`. One slot per
        #: kind rather than one slot total: a user who ran a sweep and then a
        #: strain margin could previously export only the second, because the
        #: strain report overwrote the sweep's. The two answer different
        #: questions and neither replaces the other.
        #:
        #: Insertion order is recency — a re-run of the same kind is removed
        #: and re-added — so `last_report` is the final value and the export
        #: route can default to it without keeping a separate counter.
        self.reports: Dict[str, object] = {}
        #: Materials fitted to measured test data on this project, by name.
        #:
        #: In memory only, and deliberately not in `document.to_json()`. A
        #: fitted `Material` is a claim about a physical batch of silicone
        #: somebody pulled, and the moment it is serialised into a project file
        #: it can be copied into another project describing a different batch —
        #: which is precisely the confusion `materials/fit.py` exists to end.
        #: Persisting them properly means the measurement-ingest loop
        #: (PROBLEMS.md D3), which does not exist yet.
        #:
        #: Not cleared by `invalidate_solve`: a fit describes a material, and
        #: editing the geometry does not change what the silicone did on the
        #: test machine.
        self.fitted_materials: Dict[str, "FittedMaterial"] = {}

    def invalidate_solve(self) -> None:
        """Drop the retained solve because the document no longer matches it.

        This is the whole risk in keeping one. A solve held past an edit is a
        deformation of a shape that no longer exists, and every consumer of it
        — a strain report, a margin, an exported figure — would be computed
        against the new geometry and the old displacements. It would not
        crash: it would produce a plausible field on the wrong part, which is
        this project's signature failure.

        Called from every mutation rather than compared by hash, because a
        cheap unconditional drop cannot be got wrong and a stale-detection
        scheme can.
        """
        self.revision += 1
        self.revision_id = uuid.uuid4().hex
        self.last_solve = None
        self.last_report = None
        # Every kind, not just the most recent one. A per-kind store makes it
        # possible to drop one and keep another, which would be exactly the
        # stale-report bug this method exists to prevent.
        self.reports.clear()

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
        self._lock = RLock()
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self._records: Dict[str, ProjectRecord] = {}

    def _path(self, project_id: str) -> Path:
        """Accept only our generated IDs and keep every file inside the store."""
        if not isinstance(project_id, str) or re.fullmatch(r"[0-9a-f]{12}", project_id) is None:
            raise FileNotFoundError(project_id)
        root = self.directory.resolve()
        path = root / f"{project_id}.json"
        # Also reject an existing symlink that points outside the project store.
        if path.resolve().parent != root:
            raise FileNotFoundError(project_id)
        return path

    @_locked
    def create(self, name: str, document: Optional[Document] = None) -> ProjectRecord:
        pid = uuid.uuid4().hex[:12]
        record = ProjectRecord(pid, name, document or Document())
        self._records[pid] = record
        self.save(pid)
        return record

    @_locked
    def get(self, project_id: str) -> ProjectRecord:
        self._path(project_id)
        if project_id not in self._records:
            self._load(project_id)
        return self._records[project_id]

    @_locked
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
            except ProjectLoadError as exc:
                out.append({"id": pid, "name": f"Unavailable project {pid}",
                            "load_error": str(exc), "recovery_url": exc.recovery_url})
                continue
            out.append({"id": pid, "name": record.name})
        return out

    @_locked
    def save(self, project_id: str) -> None:
        path = self._path(project_id)
        record = self._records[project_id]
        payload = {"schema_version": SCHEMA_VERSION, "name": record.name,
                   "revision_id": record.revision_id,
                   "document": json.loads(record.document.to_json())}
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @_locked
    def delete(self, project_id: str) -> None:
        path = self._path(project_id)
        self._records.pop(project_id, None)
        if path.exists():
            path.unlink()

    @_locked
    def _load(self, project_id: str) -> None:
        path = self._path(project_id)
        if not path.exists():
            raise FileNotFoundError(project_id)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("project must be an object")
            check_schema(data.get("schema_version", SCHEMA_VERSION), "project")
            if set(data) - {"schema_version", "name", "document", "revision_id"}:
                raise ValueError("project contains unsupported fields")
            if not isinstance(data.get("name"), str):
                raise ValueError("project name must be text")
            document = Document.from_json(json.dumps(data["document"]))
            record = ProjectRecord(project_id, data["name"], document)
            revision_id = data.get("revision_id")
            if "revision_id" in data:
                if not isinstance(revision_id, str) or re.fullmatch(r"[0-9a-f]{32}", revision_id) is None:
                    raise ValueError("invalid design revision identity")
                record.revision_id = revision_id
        except (ValueError, KeyError, TypeError, RecursionError, OSError) as exc:
            raise ProjectLoadError(project_id, exc) from exc
        self._records[project_id] = record
        if revision_id is None:
            # Legacy files have no identity. Persist it on first successful
            # load so reading the same project after restart cannot mint another.
            try:
                self.save(project_id)
            except OSError as exc:
                self._records.pop(project_id, None)
                raise ProjectLoadError(project_id, exc) from exc

    @_locked
    def source(self, project_id: str) -> bytes:
        """Original persisted bytes, including files that cannot be loaded."""
        return self._path(project_id).read_bytes()


store = ProjectStore()
