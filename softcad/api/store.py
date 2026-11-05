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
from ..revisions import NamedRevision, RevisionConflict, compare_documents, revision_id
from ..variants import DesignVariant

PROJECTS_DIR = Path(__file__).resolve().parents[2] / "projects"
_MAX_HISTORY = 100
PROJECT_SCHEMA_VERSION = 4


def _reject_nonfinite_json(value):
    raise ValueError(f"non-finite JSON number {value!r} is not a saved input")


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
    trustworthy: bool = False
    #: `MaterialFit.relative_residual`, so a caller can say how badly.
    relative_residual: Optional[float] = None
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
    arm_prediction: Optional[dict] = None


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
        self.named_revisions: tuple[NamedRevision, ...] = ()
        main = DesignVariant.create(document, "Main", self.revision_id)
        self.variants: tuple[DesignVariant, ...] = (main,)
        self.active_variant_id = main.id
        # Session identity prevents a delayed edit from a previous activation,
        # including A -> B -> A. Ordinary edits keep this token stable so
        # ordered slider updates need not wait for each document reply.
        self.variant_activation_id = uuid.uuid4().hex
        self.requires_variant_activation = False
        self._variant_histories: dict[str, tuple[list[str], int]] = {}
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
        # Current-session sampled fabrication evidence; cleared on any input
        # change. Saved settings persist, computed check results do not.
        self.fabrication_reports: Dict[str, dict] = {}
        #: Materials fitted to measured test data on this project, by name.
        #:
        #: The legacy raw-array path remains session-only. The separate
        #: material_catalog below persists immutable source data and fit
        #: evidence with explicit batch identity and declared provenance.
        #:
        #: Not cleared by `invalidate_solve`: a fit describes a material, and
        #: editing the geometry does not change what the silicone did on the
        #: test machine.
        self.fitted_materials: Dict[str, "FittedMaterial"] = {}
        from ..materials.batches import empty_catalog
        self.material_catalog = empty_catalog()
        self.arm_studies = {}

    def invalidate_solve(self, *, restored_revision_id: Optional[str] = None) -> None:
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
        self.revision_id = restored_revision_id or uuid.uuid4().hex
        self.last_solve = None
        self.last_report = self.reports.get("material_fit")
        # Material fits concern their dataset; geometry-dependent analyses
        # must be discarded even when the document returns through Undo.
        self.reports = {kind: report for kind, report in self.reports.items() if kind == "material_fit"}
        self.fabrication_reports.clear()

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
        self._path(project_id)
        record = self._records[project_id]
        heads = self._variant_heads(record)
        self._write(project_id, self._payload(record, variants=heads))
        record.variants = heads

    @_locked
    def set_fabrication_settings(self, project_id, settings, expected):
        """Persist a complete check configuration before publishing its identity."""
        record = self.get(project_id)
        self._expected(record, expected)
        updated = Document.from_json(record.document.to_json())
        updated.set_fabrication_settings(settings)
        fresh_identity = uuid.uuid4().hex
        history = record._history[:record._index + 1]
        before = record.document.to_json()
        if history[-1] != before:
            history.append(before)  # preserve actual uncommitted slider inputs
        history.append(updated.to_json())
        history = history[-_MAX_HISTORY:]
        heads = self._variant_heads(record, document=updated, identity=fresh_identity)
        self._write(project_id, self._payload(record, document=updated,
                                              identity=fresh_identity, variants=heads))
        record.document = updated
        record.variants = heads
        record._history, record._index = history, len(history) - 1
        record.invalidate_solve(restored_revision_id=fresh_identity)

    @staticmethod
    def _variant_heads(record, *, document=None, identity=None, variants=None, active_id=None):
        active = active_id if active_id is not None else record.active_variant_id
        heads = variants if variants is not None else record.variants
        if not any(item.id == active for item in heads):
            raise ValueError("active variant does not exist")
        return tuple(item.with_head(document if document is not None else record.document,
                                    identity if identity is not None else record.revision_id)
                     if item.id == active else item for item in heads)

    @classmethod
    def _payload(cls, record, *, document=None, identity=None, revisions=None,
                 variants=None, active_id=None, material_catalog=None, arm_studies=None):
        heads = cls._variant_heads(record, document=document, identity=identity,
                                   variants=variants, active_id=active_id)
        return {"schema_version": PROJECT_SCHEMA_VERSION, "name": record.name,
                   "revision_id": identity if identity is not None else record.revision_id,
                   "document": json.loads((document if document is not None else record.document).to_json()),
                   "revisions": [item.to_dict() for item in
                                 (revisions if revisions is not None else record.named_revisions)],
                   "active_variant_id": active_id if active_id is not None else record.active_variant_id,
                   "variants": [item.to_dict() for item in heads],
                   **({"arm_studies": arm_studies if arm_studies is not None else record.arm_studies}
                      if arm_studies or record.arm_studies else {}),
                   "material_catalog": material_catalog if material_catalog is not None else record.material_catalog}

    @_locked
    def publish_arm_study(self, project_id, entry):
        from ..arm_trials import digest
        record = self.get(project_id)
        key = digest(entry)
        if key not in record.arm_studies:
            studies = {**record.arm_studies, key:entry}
            if len(studies) > 200 or len(json.dumps(studies)) > 20_000_000:
                raise ValueError("Arm experiment archive limit reached. Export this archive and start a separate experiment project.")
            self._write(project_id, self._payload(record, arm_studies=studies))
            record.arm_studies = studies
        return key

    @_locked
    def publish_material_catalog(self, project_id, catalog, expected):
        """Atomically publish independent material evidence without changing design inputs."""
        from ..materials.batches import identity, validate_catalog
        record = self.get(project_id)
        identity(expected)
        if expected != record.material_catalog["revision_id"]:
            raise RevisionConflict("material catalog changed; refresh before saving")
        updated = validate_catalog(catalog)
        updated["revision_id"] = uuid.uuid4().hex
        self._write(project_id, self._payload(record, material_catalog=updated))
        record.material_catalog = updated
        return updated

    def _write(self, project_id, payload):
        """Replace the envelope before publishing any staged in-memory changes."""
        path = self._path(project_id)
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _expected(record, expected):
        revision_id(expected)
        if expected != record.revision_id:
            raise RevisionConflict("the design revision changed; refresh before saving or restoring a revision")

    @staticmethod
    def _saved(record, identity):
        revision_id(identity)
        for saved in record.named_revisions:
            if saved.id == identity:
                return saved
        raise KeyError("saved revision not found")

    @_locked
    def revisions(self, project_id):
        record = self.get(project_id)
        return {"revision_id": record.revision_id,
                "revisions": [item.metadata() for item in reversed(record.named_revisions)]}

    @_locked
    def save_revision(self, project_id, name, expected):
        record = self.get(project_id)
        self._expected(record, expected)
        saved = NamedRevision.capture(record.document, record.revision_id, name)
        revisions = (*record.named_revisions, saved)
        self._write(project_id, self._payload(record, revisions=revisions))
        record.named_revisions = revisions
        return saved.metadata()

    @_locked
    def compare_revisions(self, project_id, base, target="current"):
        record = self.get(project_id)
        before = self._saved(record, base)
        if target == "current":
            target_metadata = {"id": "current", "name": "Current design", "source_revision_id": record.revision_id}
            after = record.document.to_json()
        else:
            saved = self._saved(record, target)
            target_metadata, after = saved.metadata(), saved.document_json
        return {"revision_id": record.revision_id, "base": before.metadata(), "target": target_metadata,
                "changes": compare_documents(before.document_json, after)}

    @_locked
    def revision_source(self, project_id, identity):
        return json.dumps(self._saved(self.get(project_id), identity).to_dict(), indent=2, allow_nan=False)

    @_locked
    def restore_revision(self, project_id, identity, expected):
        record = self.get(project_id)
        self._expected(record, expected)
        saved = self._saved(record, identity)
        restored = Document.from_json(saved.document_json)
        backup = NamedRevision.capture(record.document, record.revision_id,
                                       f"Before restoring {saved.name}", automatic=True)
        revisions = (*record.named_revisions, backup)
        fresh_identity = uuid.uuid4().hex
        # Include uncommitted slider previews, which may not be in the undo
        # stack. Immediate undo must return the exact document being replaced.
        history = record._history[:record._index + 1]
        before = record.document.to_json()
        if history[-1] != before:
            history.append(before)
        history.append(restored.to_json())
        history = history[-_MAX_HISTORY:]
        self._write(project_id, self._payload(record, document=restored,
                                              identity=fresh_identity, revisions=revisions))
        record.document = restored
        record.named_revisions = revisions
        record._history, record._index = history, len(history) - 1
        record.invalidate_solve(restored_revision_id=fresh_identity)
        record.variants = self._variant_heads(record)
        return backup.metadata()

    @staticmethod
    def _variant(record, identity, heads=None):
        revision_id(identity)
        for item in heads if heads is not None else record.variants:
            if item.id == identity:
                return item
        raise KeyError("design variant not found")

    @staticmethod
    def _current_history(record):
        history, index = list(record._history), record._index
        current = record.document.to_json()
        if history[index] != current:
            history = history[:index + 1] + [current]
            history = history[-_MAX_HISTORY:]
            index = len(history) - 1
        return history, index

    @_locked
    def list_variants(self, project_id):
        record = self.get(project_id)
        return {"revision_id": record.revision_id, "active_variant_id": record.active_variant_id,
                "variants": [item.metadata() for item in self._variant_heads(record)]}

    @_locked
    def compare_variants(self, project_id, base, target="current"):
        record = self.get(project_id)
        heads = self._variant_heads(record)
        before = self._variant(record, base, heads)
        after = self._variant(record, record.active_variant_id if target == "current" else target, heads)
        return {"revision_id": record.revision_id, "active_variant_id": record.active_variant_id,
                "base": before.metadata(), "target": after.metadata(),
                "changes": compare_documents(before.document_json, after.document_json)}

    @_locked
    def variant_source(self, project_id, identity, expected_target):
        record = self.get(project_id)
        variant = self._variant(record, identity, self._variant_heads(record))
        self._expected_head(variant, expected_target)
        return json.dumps(variant.to_dict(), indent=2, allow_nan=False)

    @staticmethod
    def _expected_head(variant, expected):
        revision_id(expected)
        if variant.head_revision_id != expected:
            raise RevisionConflict("the target variant changed; refresh and compare it again")

    def _activate_variant(self, record, target, heads):
        """Stage both heads and session histories; switching is not an undo step."""
        restored = Document.from_json(target.document_json)
        fresh_identity = uuid.uuid4().hex
        updated = self._variant_heads(record, document=restored, identity=fresh_identity,
                                      variants=heads, active_id=target.id)
        histories = dict(record._variant_histories)
        histories[record.active_variant_id] = self._current_history(record)
        history, index = histories.get(target.id, ([restored.to_json()], 0))
        # Session history is optional, but must describe the selected head.
        if json.loads(history[index]) != json.loads(restored.to_json()):
            raise ValueError("variant undo history does not match its saved head")
        self._write(record.id, self._payload(record, document=restored, identity=fresh_identity,
                                             variants=updated, active_id=target.id))
        record.document = restored
        record.variants = updated
        record.active_variant_id = target.id
        record._variant_histories = histories
        record._history, record._index = list(history), index
        record.variant_activation_id = uuid.uuid4().hex
        record.requires_variant_activation = True
        record.invalidate_solve(restored_revision_id=fresh_identity)
        return self._variant(record, target.id).metadata()

    @_locked
    def create_variant(self, project_id, name, source, expected):
        record = self.get(project_id)
        self._expected(record, expected)
        heads = self._variant_heads(record)  # actual outgoing preview, not undo history
        if source == "current":
            document, source_identity = record.document, record.revision_id
            parent_id, checkpoint_id = record.active_variant_id, None
        else:
            checkpoint = self._saved(record, source)
            document = Document.from_json(checkpoint.document_json)
            source_identity = checkpoint.source_revision_id
            parent_id, checkpoint_id = None, checkpoint.id
        variant = DesignVariant.create(document, name, source_identity,
                                       source_revision_id=source_identity,
                                       source_variant_id=parent_id, source_checkpoint_id=checkpoint_id)
        return self._activate_variant(record, variant, (*heads, variant))

    @_locked
    def switch_variant(self, project_id, identity, expected, expected_target):
        record = self.get(project_id)
        self._expected(record, expected)
        heads = self._variant_heads(record)
        target = self._variant(record, identity, heads)
        self._expected_head(target, expected_target)
        if target.id == record.active_variant_id:
            raise ValueError("this variant is already active")
        return self._activate_variant(record, target, heads)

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
            data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json)
            # JSON's finite-looking exponent 1e400 also becomes infinity;
            # parse_constant alone only rejects NaN/Infinity spellings.
            json.dumps(data, allow_nan=False)
            if not isinstance(data, dict):
                raise ValueError("project must be an object")
            version = data.get("schema_version", 1)
            if type(version) is not int or version not in (1, 2, 3, PROJECT_SCHEMA_VERSION):
                raise ValueError(f"unsupported project schema version {version!r}; supported versions are 1, 2, 3 and 4")
            allowed = {"schema_version", "name", "document", "revision_id"}
            if version >= 2:
                allowed.add("revisions")
                if "revision_id" not in data or "revisions" not in data:
                    raise ValueError("project needs revision identity and saved revisions")
            if version >= 3:
                allowed.update({"variants", "active_variant_id"})
                if "variants" not in data or "active_variant_id" not in data:
                    raise ValueError("version 3 project needs variants and active variant identity")
            if version >= 4:
                allowed.add("material_catalog")
                allowed.add("arm_studies")
                if "material_catalog" not in data:
                    raise ValueError("version 4 project needs a material catalog")
            if set(data) - allowed:
                raise ValueError("project contains unsupported fields")
            if not isinstance(data.get("name"), str):
                raise ValueError("project name must be text")
            document = Document.from_json(json.dumps(data["document"]))
            record = ProjectRecord(project_id, data["name"], document)
            loaded_identity = data.get("revision_id")
            if "revision_id" in data:
                if not isinstance(loaded_identity, str) or re.fullmatch(r"[0-9a-f]{32}", loaded_identity) is None:
                    raise ValueError("invalid design revision identity")
                record.revision_id = loaded_identity
            snapshots = data.get("revisions", [])
            if not isinstance(snapshots, list):
                raise ValueError("saved revisions must be a list")
            record.named_revisions = tuple(NamedRevision.from_dict(item) for item in snapshots)
            identities = [item.id for item in record.named_revisions]
            if len(set(identities)) != len(identities):
                raise ValueError("duplicate saved revision identity")
            if version >= 3:
                if not isinstance(data["variants"], list) or not data["variants"]:
                    raise ValueError("variants must be a nonempty list")
                record.variants = tuple(DesignVariant.from_dict(item) for item in data["variants"])
                by_id = {item.id: item for item in record.variants}
                if len(by_id) != len(record.variants):
                    raise ValueError("duplicate variant identity")
                record.active_variant_id = revision_id(data["active_variant_id"])
                if record.active_variant_id not in by_id:
                    raise ValueError("active variant does not exist")
                active = by_id[record.active_variant_id]
                if (active.head_revision_id != record.revision_id
                        or json.dumps(json.loads(active.document_json), sort_keys=True) !=
                        json.dumps(json.loads(document.to_json()), sort_keys=True)):
                    raise ValueError("active variant head and current document identity disagree")
                checkpoints = {item.id: item for item in record.named_revisions}
                for item in record.variants:
                    if item.source_checkpoint_id is not None:
                        checkpoint = checkpoints.get(item.source_checkpoint_id)
                        if checkpoint is None or checkpoint.source_revision_id != item.source_revision_id:
                            raise ValueError("variant checkpoint lineage is missing or inconsistent")
                    seen, cursor = {item.id}, item.source_variant_id
                    while cursor is not None:
                        if cursor not in by_id or cursor in seen:
                            raise ValueError("variant lineage is missing or cyclic")
                        seen.add(cursor)
                        cursor = by_id[cursor].source_variant_id
            else:
                main = DesignVariant.create(document, "Main", record.revision_id)
                record.variants, record.active_variant_id = (main,), main.id
                # Legacy current inputs and immutable checkpoints survive.
                # Persist the new Main ID before cache admission so a second
                # restart cannot invent a different supposedly durable variant.
            if version >= 4:
                from ..materials.batches import validate_catalog
                record.material_catalog = validate_catalog(data["material_catalog"])
            if "arm_studies" in data:
                from ..arm_trials import digest
                studies = data["arm_studies"]
                if (not isinstance(studies, dict) or len(studies)>200 or
                        any(not isinstance(v,dict) or digest(v)!=k for k,v in studies.items())):
                    raise ValueError("Invalid arm experiment archive or content hash")
                record.arm_studies = studies
            if version < PROJECT_SCHEMA_VERSION:
                self._write(project_id, self._payload(record))
        except (ValueError, KeyError, TypeError, RecursionError, OverflowError, OSError) as exc:
            raise ProjectLoadError(project_id, exc) from exc
        self._records[project_id] = record

    @_locked
    def source(self, project_id: str) -> bytes:
        """Original persisted bytes, including files that cannot be loaded."""
        return self._path(project_id).read_bytes()


store = ProjectStore()
