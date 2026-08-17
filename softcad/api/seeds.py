"""Demo documents a new project can start from — lets the M1 UI demo
("build the same finger interactively") open a working feature tree
immediately instead of requiring a full node-authoring UI on day one."""

from __future__ import annotations

from ..tree.document import Document
from ..tree.nodes import (
    AppliedLoadNode,
    BoxNode,
    FixedSupportNode,
    MaterialAssignNode,
    SketchExtrudeNode,
    SmoothUnionNode,
)


def gripper_finger() -> Document:
    doc = Document()
    base = doc.add(BoxNode(name="Base", params={"size": [20, 10, 8]}), set_root=False)
    tip = doc.add(
        SketchExtrudeNode(
            name="Tapered Tip",
            params={
                "sketch": {"kind": "rectangle", "width": 20, "height": 10},
                "distance": 40,
                "taper_angle": 15,
            },
        ),
        set_root=False,
    )
    doc.add(
        SmoothUnionNode(
            name="Finger",
            params={"k": 3.0},
            inputs=[doc.get_node(base), doc.get_node(tip)],
        )
    )
    return doc


def graded_finger() -> Document:
    """The M2 demo: a rigid PLA base grading smoothly into an Ecoflex-00-30
    tip through a single `smooth_union` — geometry blend and material blend
    are the same operation."""
    doc = Document()
    base = doc.add(BoxNode(name="Base", params={"size": [20, 10, 8]}), set_root=False)
    rigid_base = doc.add(
        MaterialAssignNode(name="Rigid Base", params={"preset": "pla"}, inputs=[doc.get_node(base)]),
        set_root=False,
    )
    tip = doc.add(
        SketchExtrudeNode(
            name="Tapered Tip",
            params={
                "sketch": {"kind": "rectangle", "width": 20, "height": 10},
                "distance": 40,
                "taper_angle": 15,
            },
        ),
        set_root=False,
    )
    soft_tip = doc.add(
        MaterialAssignNode(
            name="Soft Tip", params={"preset": "ecoflex_00_30"}, inputs=[doc.get_node(tip)]
        ),
        set_root=False,
    )
    doc.add(
        SmoothUnionNode(
            name="Finger",
            params={"k": 3.0},
            inputs=[doc.get_node(rigid_base), doc.get_node(soft_tip)],
        )
    )
    return doc


def loaded_finger() -> Document:
    """The M3 demo: the soft finger anchored at its base with a sideways tip
    load, ready to solve."""
    doc = graded_finger()
    root = doc.get_node(doc.root_id)
    anchored = doc.add(
        FixedSupportNode(
            name="Fixed Base",
            params={
                "selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 2.0, "side": "below"},
            },
            inputs=[root],
        ),
        set_root=False,
    )
    doc.add(
        AppliedLoadNode(
            name="Tip Load",
            params={
                "selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 32.0, "side": "above"},
                "force": [0.05, 0.0, 0.0],
            },
            inputs=[doc.get_node(anchored)],
        )
    )
    return doc


SEEDS = {
    "gripper_finger": gripper_finger,
    "graded_finger": graded_finger,
    "loaded_finger": loaded_finger,
}
