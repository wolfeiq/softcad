"""Immutable named document snapshots and complete authored-input differences.

Snapshots contain features and the design brief, not fitted batches or results.
They do not form branches and a comparison is not a simulation comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import re
import uuid

from .tree.document import Document


class RevisionConflict(ValueError):
    """The caller is editing a different current input revision."""


def revision_id(value) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise ValueError("revision identity must be 32 lowercase hexadecimal characters")
    return value


def revision_name(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("revision name must be nonblank text")
    if any(ord(character) < 32 or 127 <= ord(character) <= 159 for character in value):
        raise ValueError("revision name cannot contain control characters")
    return value.strip()


def _reject_constant(value):
    raise ValueError(f"non-finite JSON number {value!r} is not a saved input")


def document_data(text: str) -> dict:
    """Validate without compiling geometry or silently dropping authored data."""
    data = json.loads(text, parse_constant=_reject_constant)
    restored = json.loads(Document.from_json(text).to_json(), parse_constant=_reject_constant)
    if data != restored:
        raise ValueError("snapshot document cannot round-trip without changing authored inputs")
    return data


@dataclass(frozen=True)
class NamedRevision:
    id: str
    name: str
    created_at: str
    source_revision_id: str
    automatic: bool
    document_json: str

    @classmethod
    def capture(cls, document, source_revision_id, name, *, automatic=False):
        if type(automatic) is not bool:
            raise ValueError("saved revision automatic flag must be boolean")
        source = document.to_json()
        document_data(source)
        return cls(uuid.uuid4().hex, revision_name(name),
                   datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                   revision_id(source_revision_id), automatic, source)

    def metadata(self):
        return {"id": self.id, "name": self.name, "created_at": self.created_at,
                "source_revision_id": self.source_revision_id, "automatic": self.automatic}

    def to_dict(self):
        return {**self.metadata(), "document": json.loads(self.document_json)}

    @classmethod
    def from_dict(cls, value):
        keys = {"id", "name", "created_at", "source_revision_id", "automatic", "document"}
        if not isinstance(value, dict) or set(value) != keys:
            raise ValueError("saved revision has missing or unsupported fields")
        identity = revision_id(value["id"])
        source_identity = revision_id(value["source_revision_id"])
        name = revision_name(value["name"])
        if name != value["name"]:
            raise ValueError("saved revision name has surrounding whitespace")
        created_at = value["created_at"]
        if not isinstance(created_at, str) or "T" not in created_at:
            raise ValueError("saved revision timestamp must be ISO UTC text")
        timestamp = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if timestamp.tzinfo is None or timestamp.utcoffset().total_seconds() != 0:
            raise ValueError("saved revision timestamp must be in UTC")
        if type(value["automatic"]) is not bool:
            raise ValueError("saved revision automatic flag must be boolean")
        source = json.dumps(value["document"], allow_nan=False)
        document_data(source)
        return cls(identity, name, created_at, source_identity, value["automatic"], source)


def compare_documents(before: str, after: str) -> list[dict]:
    """JSON-pointer differences, matching nodes by identity rather than position.

    Lists (including feature order, inputs and vectors) remain complete values.
    Presence flags distinguish an omitted parameter from an explicit null.
    """
    left, right = document_data(before), document_data(after)
    left["nodes"] = {node["id"]: node for node in left["nodes"]}
    right["nodes"] = {node["id"]: node for node in right["nodes"]}
    changes = []

    def walk(a, b, path, a_present=True, b_present=True):
        if a_present and b_present and isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                escaped = key.replace("~", "~0").replace("/", "~1")
                walk(a.get(key), b.get(key), path + "/" + escaped, key in a, key in b)
        elif (a_present != b_present
              or json.dumps(a, sort_keys=True, allow_nan=False) != json.dumps(b, sort_keys=True, allow_nan=False)):
            changes.append({"path": path, "before_present": a_present, "after_present": b_present,
                            "before": a if a_present else None, "after": b if b_present else None})

    walk(left, right, "")
    return changes
