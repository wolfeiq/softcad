"""Demo documents a new project can start from — lets the M1 UI demo
("build the same finger interactively") open a working feature tree
immediately instead of requiring a full node-authoring UI on day one."""

from __future__ import annotations

import math

from ..tree.document import Document
from ..tree.nodes import (
    AppliedLoadNode,
    BooleanNode,
    BoxNode,
    FingerActuatorNode,
    FixedSupportNode,
    GripperNode,
    MaterialAssignNode,
    MaterialGradientNode,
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


def pneumatic_gripper() -> Document:
    """The M5 demo: a 3-finger pneumatic gripper built entirely from the
    feature library, graded from a rigid palm into soft fingers."""
    doc = Document()
    hand = doc.add(
        GripperNode(
            name="Gripper",
            params={
                "finger_count": 3,
                "palm_radius": 25.0,
                "palm_thickness": 8.0,
                "finger_length": 60.0,
                "finger_width": 18.0,
                "finger_height": 14.0,
                "blend": 3.0,
            },
        ),
        set_root=False,
    )
    doc.add(
        MaterialGradientNode(
            name="Rigid Palm to Soft Fingers",
            params={
                "from_preset": "pla",
                "to_preset": "ecoflex_00_50",
                "start": 6.0,
                "end": 30.0,
                "axis": "z",
            },
            inputs=[doc.get_node(hand)],
        )
    )
    return doc


def pneunet_finger() -> Document:
    """A single PneuNet bending finger from the library."""
    doc = Document()
    finger = doc.add(
        FingerActuatorNode(
            name="PneuNet Finger",
            params={
                "length": 60.0,
                "width": 20.0,
                "height": 15.0,
                "wall": 2.5,
                "chamber_count": 5,
                "chamber_gap": 2.0,
                "strain_limiting_layer": 3.0,
            },
        ),
        set_root=False,
    )
    doc.add(
        MaterialAssignNode(
            name="Ecoflex 00-50", params={"preset": "ecoflex_00_50"}, inputs=[doc.get_node(finger)]
        )
    )
    return doc


def floppy_tentacle() -> Document:
    """A slender Ecoflex tentacle under a load big enough to actually move it.

    The other seeds are sized for *validation* — small deflections, where
    linear beam theory applies and the solver can be checked against a
    closed-form answer. That makes them stiff and undramatic, which is the
    opposite of what a soft-robotics tool should show. This one is the
    counterpart: slender (80mm long, 12mm thick) and loaded hard enough to
    bend right over, which is the regime these parts actually work in.
    """
    doc = Document()
    body = doc.add(
        BoxNode(name="Tentacle", params={"size": [12, 20, 80], "center": [0, 0, 40]}),
        set_root=False,
    )
    soft = doc.add(
        MaterialAssignNode(
            name="Ecoflex 00-30", params={"preset": "ecoflex_00_30"}, inputs=[doc.get_node(body)]
        ),
        set_root=False,
    )
    anchored = doc.add(
        FixedSupportNode(
            name="Fixed Base",
            params={
                "selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 6.0, "side": "below"},
            },
            inputs=[doc.get_node(soft)],
        ),
        set_root=False,
    )
    doc.add(
        AppliedLoadNode(
            name="Tip Push",
            params={
                "selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 72.0, "side": "above"},
                "force": [1.0, 0.0, 0.0],
            },
            inputs=[doc.get_node(anchored)],
        )
    )
    return doc


def closing_gripper(force_per_finger: float = 0.08) -> Document:
    """A 3-finger gripper closing under inward fingertip loads.

    Load-driven rather than pressure-driven, deliberately. These fingers are
    chambered PneuNets, and Tier 1's grid cannot resolve a 2mm chamber wall,
    so the pressure that would really actuate them produces elongation with no
    curl (see the pneumatics note in README.md). Pushing the fingertips is the
    regime Tier 1 *is* validated for, so this shows a real deformation rather
    than a convincing one.
    """
    doc = Document()
    hand = doc.add(
        GripperNode(
            name="Gripper",
            params={
                "finger_count": 3,
                "palm_radius": 25.0,
                "palm_thickness": 8.0,
                "finger_length": 60.0,
                "finger_width": 18.0,
                "finger_height": 14.0,
                "blend": 3.0,
            },
        ),
        set_root=False,
    )
    soft = doc.add(
        MaterialAssignNode(
            name="Ecoflex 00-30", params={"preset": "ecoflex_00_30"}, inputs=[doc.get_node(hand)]
        ),
        set_root=False,
    )
    previous = doc.add(
        FixedSupportNode(
            name="Held Palm",
            params={
                "selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 4.0, "side": "below"},
            },
            inputs=[doc.get_node(soft)],
        ),
        set_root=False,
    )

    # one inward load per finger; the fingers sit at 0/120/240 degrees on a
    # circle of roughly 0.72 * palm_radius
    radius = 25.0 * 0.72
    for index in range(3):
        angle = math.radians(120 * index)
        centre = [radius * math.cos(angle), radius * math.sin(angle), 56.0]
        node = AppliedLoadNode(
            name=f"Fingertip {index + 1}",
            params={
                "selector_kind": "sphere",
                "selector_params": {"center": centre, "radius": 12.0},
                "force": [
                    -force_per_finger * math.cos(angle),
                    -force_per_finger * math.sin(angle),
                    0.0,
                ],
            },
            inputs=[doc.get_node(previous)],
        )
        previous = doc.add(node, set_root=(index == 2))
    return doc


def swimmer() -> Document:
    """Editable sealed hull with a tail for static flotation studies.

    The cavity is sealed in the geometry; flooded analyses are an explicit
    alternative assumption. No gait, thrust, or measured silicone batch is
    implied by this starter shape.
    """
    doc = Document()
    outer = doc.add(BoxNode(name="Hull exterior (mm)",
                           params={"size": [80.0, 44.0, 32.0], "center": [0.0, 0.0, 0.0]}),
                    set_root=False)
    cavity = doc.add(BoxNode(name="Sealed air cavity (mm)",
                            params={"size": [68.0, 32.0, 20.0], "center": [0.0, 0.0, 0.0]}),
                     set_root=False)
    hull = doc.add(BooleanNode(name="Hollow hull", params={"op": "subtract"},
                               inputs=[doc.get_node(outer), doc.get_node(cavity)]),
                   set_root=False)
    tail = doc.add(BoxNode(name="Tail fin (mm)",
                          params={"size": [26.0, 32.0, 8.0], "center": [-49.0, 0.0, -8.0]}),
                   set_root=False)
    body = doc.add(BooleanNode(name="Hull and tail", params={"op": "union"},
                              inputs=[doc.get_node(hull), doc.get_node(tail)]),
                   set_root=False)
    doc.add(MaterialAssignNode(name="Ecoflex 00-30 (datasheet)",
                               params={"preset": "ecoflex_00_30"}, inputs=[doc.get_node(body)]))
    return doc


def pneumatic_arm() -> Document:
    """Editable, uncalibrated three-chamber arm with zero initial pressure."""
    from ..tree.nodes import PneumaticArmNode, ArmSetupNode
    doc = Document()
    arm = PneumaticArmNode(name="Arm geometry — three closed chambers",
                           params=dict(PneumaticArmNode.defaults))
    doc.add(arm, set_root=False)
    material = MaterialAssignNode(name="Arm silicone — datasheet, not calibrated",
                                  params={"preset": "ecoflex_00_30"}, inputs=[arm])
    doc.add(material, set_root=False)
    doc.add(ArmSetupNode(name="Arm pressures, clamp and payload",
                        params=dict(ArmSetupNode.defaults), inputs=[material]))
    return doc


SEEDS = {
    "pneumatic_arm": pneumatic_arm,
    "swimmer": swimmer,
    "closing_gripper": closing_gripper,
    "floppy_tentacle": floppy_tentacle,
    "gripper_finger": gripper_finger,
    "graded_finger": graded_finger,
    "loaded_finger": loaded_finger,
    "pneunet_finger": pneunet_finger,
    "pneumatic_gripper": pneumatic_gripper,
}
