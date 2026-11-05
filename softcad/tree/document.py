"""`Document`: the feature-tree source of truth — an ordered DAG of
`FeatureNode`s, serialized to/from JSON, supporting dirty-propagation
recompile (edit a node's params, only that node and everything downstream
of it recompiles) and undo/redo (a `Document` is just data, so snapshot
`to_json()` around any mutation to get undo for free).
"""

from __future__ import annotations

import json
import warnings
import copy

from .. import warncapture
from ..design_brief import SCHEMA_VERSION, check_schema, empty_brief, validate_brief
from ..fabrication_settings import validate_fabrication_settings
from typing import Dict, List, Optional, Set

from ..fields.core import Field
from .node import FeatureNode
from .nodes import NODE_TYPES, validate_pattern_graph


class Document:
    def __init__(self):
        self._nodes: Dict[str, FeatureNode] = {}
        self._order: List[str] = []
        self._cache: Dict[str, Field] = {}
        self._dirty: Set[str] = set()
        #: node id -> warnings that node raised while compiling. Populated
        #: by `_compile`, cleared per node when it recompiles cleanly.
        self._notes: Dict[str, List[str]] = {}
        self._root_id: Optional[str] = None
        self._brief = empty_brief()
        # Omit absent optional settings when serializing legacy documents:
        # immutable checkpoints must not change merely because they are read.
        self._fabrication_settings = None

    @property
    def brief(self) -> dict:
        return copy.deepcopy(self._brief)

    def set_brief(self, brief: dict) -> None:
        self._brief = validate_brief(brief)

    @property
    def fabrication_settings(self):
        return copy.deepcopy(self._fabrication_settings)

    def set_fabrication_settings(self, settings: dict) -> None:
        self._fabrication_settings = validate_fabrication_settings(settings)

    @property
    def root_id(self) -> Optional[str]:
        return self._root_id

    @property
    def is_empty(self) -> bool:
        return not self._order

    @property
    def node_ids(self) -> List[str]:
        return list(self._order)

    def get_node(self, node_id: str) -> FeatureNode:
        return self._nodes[node_id]

    def add(self, node: FeatureNode, set_root: bool = True) -> str:
        node.validate()
        validate_pattern_graph(node)
        self._nodes[node.id] = node
        self._order.append(node.id)
        self._dirty.add(node.id)
        if set_root:
            self._root_id = node.id
        return node.id

    def set_root(self, node_id: str) -> None:
        if node_id not in self._nodes:
            raise KeyError(node_id)
        self._root_id = node_id

    def set_param(self, node_id: str, key: str, value) -> None:
        node = self._nodes[node_id]
        proposed = {**node.params, key: value}
        node.validate(proposed)
        for dependent in self._nodes.values():
            dependent.validate_dependency_edit(node_id, proposed)
        node.params[key] = value
        self._mark_dirty(node_id)

    def _mark_dirty(self, node_id: str) -> None:
        stack = [node_id]
        while stack:
            nid = stack.pop()
            if nid in self._dirty:
                continue
            self._dirty.add(nid)
            for other in self._nodes.values():
                if any(inp.id == nid for inp in other.inputs):
                    stack.append(other.id)

    def compile(self, node_id: Optional[str] = None) -> Field:
        node_id = node_id or self._root_id
        if node_id is None:
            raise ValueError("document has no nodes")
        return self._compile(node_id)

    def _compile(self, node_id: str) -> Field:
        node = self._nodes[node_id]
        validate_pattern_graph(node)
        if node_id not in self._dirty and node_id in self._cache:
            return self._cache[node_id]
        input_fields = [self._compile(inp.id) for inp in node.inputs]
        # Library nodes warn about their own design limits while compiling —
        # `actuators.gripper()` says outright that its fingers will not close,
        # by a factor of 7.4. Uncaptured, that goes to the server log and the
        # user who placed the node never sees it. Capturing it here, at the
        # only place a node's own compile runs, attaches it to the node id so
        # the UI can put it where the user is looking.
        # PER-THREAD, NOT PER-WINDOW (#62). This used
        # `catch_warnings(record=True)`, which swaps `showwarning` for the
        # whole process: while a solve ran in a worker thread, this window --
        # opened on the event loop for a `set_param` -- collected THAT SOLVE'S
        # mesh warnings and attached them to this node, or left the solve with
        # none. Measured, one person editing a parameter during their own
        # comparison was enough. A sweep makes it worse: `sim/harness.py` calls
        # `doc.compile()` from INSIDE the worker, so this capture nests within
        # a solve capture on the same thread. The registry holds a STACK per
        # thread and EVERY collector on it receives the warning -- this one and
        # the enclosing solve's. That matters most on the sweep path, where
        # `harness` clones the document per sample: the clone's notes are
        # discarded, so the solve's notes are the only place the warning can
        # land. Routing to the innermost only is what #303 was filed for.
        with warncapture.capturing() as caught:
            field = node.compile(input_fields)
        notes = [str(w.message) for w in caught]
        if notes:
            self._notes[node_id] = notes
        else:
            self._notes.pop(node_id, None)
        # NO RE-EMIT HERE ANY MORE: the dispatcher forwards every warning it
        # routes to the handler that was installed before it, so the server log
        # already has these. Replaying them would double each one. The rule
        # this file wrote down is unchanged and is now enforced one level down
        # -- capturing must not be the same as swallowing.
        self._cache[node_id] = field
        self._dirty.discard(node_id)
        return field

    def node_notes(self, node_id: Optional[str] = None) -> Dict[str, List[str]]:
        """Warnings each node raised while compiling, keyed by node id.

        Compiles first, because a note only exists once its node has run. The
        result is cached alongside the field and invalidated with it, so a
        parameter edit that fixes a design refreshes its note.

        Attribution is by the THREAD that raised the warning, so a compile
        running concurrently with another in a different thread keeps its own
        notes. That was not true when this docstring was written: the capture
        was a process-global `catch_warnings` window and concurrent compiles
        could take each other's warnings, which is what `softcad/warncapture.py`
        replaced. A parallel sweep is a supported case now rather than the one
        this caveat warned against.
        """
        self.compile(node_id)
        return {nid: list(msgs) for nid, msgs in self._notes.items()}

    def boundary_conditions(self, node_id: Optional[str] = None) -> List:
        """Every boundary-condition node upstream of `node_id` (the root by
        default). Scoped to the active branch so rolling the tree back to an
        earlier feature also rolls back the loads applied after it, rather
        than solving the old shape under the new loads."""
        from .nodes import _BoundaryConditionNode, ArmSetupNode

        node_id = node_id or self._root_id
        if node_id is None:
            return []

        # Bound arm loads only support the authored, untransformed geometry.
        # Refuse modified/repeated copies instead of loading their old coordinates.
        collected, seen, checked_paths, stack = [], set(), set(), [(node_id, False)]
        while stack:
            nid, changed = stack.pop()
            if (nid, changed) in checked_paths:
                continue
            checked_paths.add((nid, changed))
            node = self._nodes[nid]
            if isinstance(node, ArmSetupNode) and changed:
                raise ValueError("ArmSetup loads require unchanged arm geometry; remove downstream geometry operations before simulation")
            if isinstance(node, _BoundaryConditionNode) and nid not in seen:
                # `self` so a provenance selector can resolve the feature it
                # names; every other selector kind ignores it.
                for condition in node.boundary_conditions(self):
                    selector = getattr(condition, "selector", None)
                    if selector is not None:
                        selector.context_root_id = node_id
                    collected.append(condition)
            seen.add(nid)
            changed = changed or not (isinstance(node, _BoundaryConditionNode)
                                      or node.node_type in ("MaterialAssign", "MaterialGradient"))
            stack.extend((inp.id, changed) for inp in node.inputs)
        return collected

    def inclusions(self, node_id: Optional[str] = None) -> List:
        """Every declared rigid inclusion upstream of `node_id`.

        Same shape and same reason as `boundary_conditions` above: design
        intent that the compiled `Field` cannot carry. A union erases which
        operand a point came from — `Field.provenance` is one node id and
        `fields/ops.py` drops it — so the only place that still knows an
        insert was declared is the tree, and this walks it.

        Scoped to the active branch for the same reason too: rolling the tree
        back to a feature placed before an insert should solve the shape that
        existed then, without an inclusion that had not been added yet.
        """
        from .nodes import RigidInclusionNode

        node_id = node_id or self._root_id
        if node_id is None:
            return []

        collected, seen, stack = [], set(), [node_id]
        while stack:
            nid = stack.pop()
            if nid in seen:
                continue
            seen.add(nid)
            node = self._nodes[nid]
            if isinstance(node, RigidInclusionNode):
                collected.append(node.inclusion(self))
            stack.extend(inp.id for inp in node.inputs)
        return collected

    def to_json(self) -> str:
        return json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "brief": self.brief,
                "root": self._root_id,
                "order": self._order,
                "nodes": [self._nodes[nid].to_dict() for nid in self._order],
                **({"fabrication_settings": self.fabrication_settings}
                   if self._fabrication_settings is not None else {}),
            },
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> "Document":
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("document must be an object")
        check_schema(data.get("schema_version", SCHEMA_VERSION), "document")
        unknown = set(data) - {"schema_version", "brief", "root", "order", "nodes", "fabrication_settings"}
        if unknown:
            raise ValueError(f"unknown document fields: {sorted(unknown)}")
        if not isinstance(data.get("nodes"), list) or not isinstance(data.get("order"), list):
            raise ValueError("document needs nodes and order lists")
        doc = cls()
        doc.set_brief(data.get("brief", empty_brief()))
        if "fabrication_settings" in data:
            doc.set_fabrication_settings(data["fabrication_settings"])
        by_id: Dict[str, FeatureNode] = {}
        for raw in data["nodes"]:
            if (not isinstance(raw, dict) or set(raw) != {"id", "type", "name", "params", "inputs"}
                    or not isinstance(raw["id"], str) or not raw["id"]
                    or raw["id"] in by_id or not isinstance(raw["name"], str)
                    or not isinstance(raw["type"], str) or raw["type"] not in NODE_TYPES
                    or not isinstance(raw["params"], dict) or not isinstance(raw["inputs"], list)):
                raise ValueError("invalid or unsupported feature node; source file was not changed")
            node_cls = NODE_TYPES[raw["type"]]
            by_id[raw["id"]] = node_cls(name=raw["name"], params=raw["params"], id=raw["id"])
        order = data["order"]
        if (any(not isinstance(nid, str) for nid in order) or len(set(order)) != len(order)
                or set(order) != set(by_id) or data.get("root") not in {None, *by_id}):
            raise ValueError("document order/root does not match its features")
        visited = set()
        for raw in data["nodes"]:
            if any(not isinstance(iid, str) or iid not in by_id for iid in raw["inputs"]):
                raise ValueError("feature input refers to a missing node")
            by_id[raw["id"]].inputs = [by_id[iid] for iid in raw["inputs"]]
        def visit(nid, active):
            if nid in active:
                raise ValueError("feature inputs contain a cycle")
            if nid in visited:
                return
            for node in by_id[nid].inputs:
                visit(node.id, active | {nid})
            visited.add(nid)
        for nid in order:
            visit(nid, set())
        for nid in data["order"]:
            doc.add(by_id[nid], set_root=False)
        doc._root_id = data["root"]
        return doc
