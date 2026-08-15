"""Demo documents a new project can start from — lets the M1 UI demo
("build the same finger interactively") open a working feature tree
immediately instead of requiring a full node-authoring UI on day one."""

from __future__ import annotations

from ..tree.document import Document
from ..tree.nodes import BoxNode, SketchExtrudeNode, SmoothUnionNode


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


SEEDS = {
    "gripper_finger": gripper_finger,
}
