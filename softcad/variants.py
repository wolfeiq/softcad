"""Editable document heads with immutable creation lineage; no results or merges."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import uuid

from .revisions import document_data, revision_id, revision_name


@dataclass(frozen=True)
class DesignVariant:
    id: str
    name: str
    created_at: str
    source_revision_id: str
    source_variant_id: str | None
    source_checkpoint_id: str | None
    head_revision_id: str
    document_json: str

    @classmethod
    def create(cls, document, name, head_revision_id, *, source_revision_id=None,
               source_variant_id=None, source_checkpoint_id=None):
        source = document.to_json()
        document_data(source)
        json.dumps(json.loads(source), allow_nan=False)
        return cls(uuid.uuid4().hex, revision_name(name),
                   datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                   revision_id(source_revision_id or head_revision_id),
                   revision_id(source_variant_id) if source_variant_id is not None else None,
                   revision_id(source_checkpoint_id) if source_checkpoint_id is not None else None,
                   revision_id(head_revision_id), source)

    def with_head(self, document, identity):
        source = document.to_json()
        document_data(source)
        json.dumps(json.loads(source), allow_nan=False)
        return replace(self, head_revision_id=revision_id(identity), document_json=source)

    def metadata(self):
        return {"id": self.id, "name": self.name, "created_at": self.created_at,
                "source_revision_id": self.source_revision_id,
                "source_variant_id": self.source_variant_id,
                "source_checkpoint_id": self.source_checkpoint_id,
                "head_revision_id": self.head_revision_id}

    def to_dict(self):
        return {**self.metadata(), "document": json.loads(self.document_json)}

    @classmethod
    def from_dict(cls, value):
        keys = {"id", "name", "created_at", "source_revision_id", "source_variant_id",
                "source_checkpoint_id", "head_revision_id", "document"}
        if not isinstance(value, dict) or set(value) != keys:
            raise ValueError("variant has missing or unsupported fields")
        name = revision_name(value["name"])
        if name != value["name"]:
            raise ValueError("variant name has surrounding whitespace")
        created_at = value["created_at"]
        if not isinstance(created_at, str) or "T" not in created_at:
            raise ValueError("variant timestamp must be ISO UTC text")
        timestamp = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if timestamp.tzinfo is None or timestamp.utcoffset().total_seconds() != 0:
            raise ValueError("variant timestamp must be in UTC")
        parent, checkpoint = value["source_variant_id"], value["source_checkpoint_id"]
        if parent is not None:
            revision_id(parent)
        if checkpoint is not None:
            revision_id(checkpoint)
        if parent is not None and checkpoint is not None:
            raise ValueError("variant creation must name one source, not both")
        source = json.dumps(value["document"], allow_nan=False)
        document_data(source)
        return cls(revision_id(value["id"]), name, created_at,
                   revision_id(value["source_revision_id"]), parent, checkpoint,
                   revision_id(value["head_revision_id"]), source)
