"""`FeatureNode`: base class for one node in the authoring-layer DAG.
Subclasses implement `compile()`, lowering the node's params + upstream
inputs into a `Field` (see `nodes.py`)."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from ..fields.core import Field


class FeatureNode:
    node_type: str = "FeatureNode"

    def __init__(
        self,
        name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        inputs: Optional[List["FeatureNode"]] = None,
        id: Optional[str] = None,
    ):
        self.id = id or uuid.uuid4().hex[:12]
        self.name = name or self.node_type
        self.params: Dict[str, Any] = dict(params or {})
        self.inputs: List["FeatureNode"] = list(inputs or [])

    def compile(self, input_fields: List[Field]) -> Field:
        raise NotImplementedError

    def validate(self, params: Optional[Dict[str, Any]] = None) -> None:
        """Validate authored data without compiling geometry, when a node needs it.

        `params` is a proposed replacement during an edit. Existing node types
        keep their established validation; new types may reject invalid edits
        before the document, undo history or persisted inputs are changed.
        """

    def validate_dependency_edit(self, node_id: str, params: Dict[str, Any]) -> None:
        """Check a proposed upstream edit without publishing temporary params."""
        from .nodes import validate_pattern_graph
        validate_pattern_graph(self, {node_id: params}, edited_id=node_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.node_type,
            "name": self.name,
            "params": self.params,
            "inputs": [n.id for n in self.inputs],
        }
