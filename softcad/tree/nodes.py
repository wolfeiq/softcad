"""Concrete feature-tree nodes: geometry (box, sphere, sketch+extrude,
boolean/smooth-union) and material (`MaterialAssign`, `MaterialGradient`).
More nodes (`Revolve`, `Loft`, `Pattern`, `Fillet/Blend`, `Shell`,
boundary-condition nodes) land as the ops/sim layers they wrap are built
out in M3+.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .. import library
from ..fields import primitives, ops
from ..fields.core import Field
from ..materials import field as material_field
from ..materials.model import preset
from ..sim.boundary import (
    AppliedLoad,
    AppliedPressure,
    FixedSupport,
    Gravity,
    Selector,
)
from ..sketch.profile import Sketch
from .node import FeatureNode
from .provenance import tag


def _sketch_from_params(params: Dict[str, Any]) -> Sketch:
    kind = params["kind"]
    if kind == "rectangle":
        return Sketch.rectangle(params["width"], params["height"], tuple(params.get("center", (0.0, 0.0))))
    if kind == "circle":
        return Sketch.circle(params["radius"], tuple(params.get("center", (0.0, 0.0))), params.get("segments", 64))
    if kind == "polygon":
        return Sketch.polygon(params["points"])
    raise ValueError(f"unknown sketch kind: {kind!r}")


class BoxNode(FeatureNode):
    node_type = "Box"

    def compile(self, input_fields: List[Field]) -> Field:
        size = self.params["size"]
        center = self.params.get("center", (0.0, 0.0, 0.0))
        return tag(primitives.box(size, center), self.id)


class SphereNode(FeatureNode):
    node_type = "Sphere"

    def compile(self, input_fields: List[Field]) -> Field:
        radius = self.params["radius"]
        center = self.params.get("center", (0.0, 0.0, 0.0))
        return tag(primitives.sphere(radius, center), self.id)


class SketchExtrudeNode(FeatureNode):
    node_type = "SketchExtrude"

    def compile(self, input_fields: List[Field]) -> Field:
        sketch = _sketch_from_params(self.params["sketch"])
        distance = self.params["distance"]
        taper_angle = self.params.get("taper_angle", 0.0)
        axis = self.params.get("axis", "z")
        center = self.params.get("center", False)
        return tag(sketch.extrude(distance, taper_angle=taper_angle, axis=axis, center=center), self.id)


class BooleanNode(FeatureNode):
    node_type = "Boolean"
    _OPS = {"union": ops.union, "intersect": ops.intersect, "subtract": ops.subtract}

    def compile(self, input_fields: List[Field]) -> Field:
        a, b = input_fields
        op = self.params.get("op", "union")
        return tag(self._OPS[op](a, b), self.id)


class SmoothUnionNode(FeatureNode):
    node_type = "SmoothUnion"

    def compile(self, input_fields: List[Field]) -> Field:
        a, b = input_fields
        return tag(ops.smooth_union(a, b, self.params["k"]), self.id)


class MaterialAssignNode(FeatureNode):
    """Attach one material to everything its input describes."""

    node_type = "MaterialAssign"

    def compile(self, input_fields: List[Field]) -> Field:
        (geometry,) = input_fields
        material = material_field.uniform(preset(self.params["preset"]))
        return tag(geometry.with_material(material), self.id)


class _LibraryNode(FeatureNode):
    """Base for the soft-robotics templates in `softcad.library`.

    Each wraps a library function whose parameters are the node's params, so
    the feature tree exposes the same knobs the Python API does and a template
    stays editable after it is placed rather than being frozen into geometry.
    """

    builder = None
    defaults: Dict[str, Any] = {}

    def compile(self, input_fields: List[Field]) -> Field:
        kwargs = {**self.defaults, **self.params}
        field = type(self).builder(**kwargs)
        if input_fields:
            # a library feature placed on an input combines with it, so a
            # template can be added to an existing body rather than replacing it
            field = ops.union(input_fields[0], field)
        return tag(field, self.id)


class FingerActuatorNode(_LibraryNode):
    node_type = "FingerActuator"
    builder = staticmethod(library.finger_actuator)
    defaults = {
        "length": 60.0,
        "width": 20.0,
        "height": 15.0,
        "wall": 2.5,
        "chamber_count": 5,
        "chamber_gap": 2.0,
        "strain_limiting_layer": 3.0,
    }


class BellowsNode(_LibraryNode):
    node_type = "Bellows"
    builder = staticmethod(library.bellows)
    defaults = {"length": 40.0, "radius": 8.0, "count": 4, "groove_radius": 1.5, "blend": 0.5}


class CompliantHingeNode(_LibraryNode):
    node_type = "CompliantHinge"
    builder = staticmethod(library.compliant_hinge)
    defaults = {"length": 40.0, "width": 20.0, "thickness": 8.0, "web_thickness": 1.5}


class GripperNode(_LibraryNode):
    node_type = "Gripper"
    builder = staticmethod(library.gripper)
    defaults = {
        "finger_count": 3,
        "palm_radius": 25.0,
        "palm_thickness": 8.0,
        "finger_length": 60.0,
        "finger_width": 18.0,
        "finger_height": 14.0,
        "blend": 3.0,
    }


class PneumaticCavityNode(_LibraryNode):
    node_type = "PneumaticCavity"
    builder = staticmethod(library.pneumatic_cavity)
    defaults = {"length": 20.0, "width": 10.0, "height": 10.0, "fillet": 1.0}


class _BoundaryConditionNode(FeatureNode):
    """Boundary conditions pass geometry through untouched — they attach a
    simulation input to the model, not a shape change. Keeping them in the
    same tree (rather than in a side channel) is what lets a selector be
    re-evaluated after any upstream parameter edit, and what lets both
    solver tiers read the same list."""

    def compile(self, input_fields: List[Field]) -> Field:
        (geometry,) = input_fields
        return tag(geometry, self.id)

    def selector(self) -> Selector:
        return Selector(
            kind=self.params.get("selector_kind", "half_space"),
            params=self.params.get("selector_params", {}),
        )

    def boundary_condition(self):
        raise NotImplementedError


class FixedSupportNode(_BoundaryConditionNode):
    node_type = "FixedSupport"

    def boundary_condition(self):
        return FixedSupport(self.selector(), name=self.name)


class AppliedLoadNode(_BoundaryConditionNode):
    node_type = "AppliedLoad"

    def boundary_condition(self):
        return AppliedLoad(self.selector(), force=tuple(self.params.get("force", (0.0, 0.0, -1.0))), name=self.name)


class AppliedPressureNode(_BoundaryConditionNode):
    node_type = "AppliedPressure"

    def boundary_condition(self):
        return AppliedPressure(self.selector(), kilopascals=self.params.get("kilopascals", 10.0), name=self.name)


class GravityNode(_BoundaryConditionNode):
    node_type = "Gravity"

    def boundary_condition(self):
        return Gravity(
            magnitude=self.params.get("magnitude", 9.81),
            direction=tuple(self.params.get("direction", (0.0, 0.0, -1.0))),
            name=self.name,
        )


class MaterialGradientNode(FeatureNode):
    """Grade one material into another along an axis — the rigid-base-into-
    silicone-tip case that motivates material-as-a-field."""

    node_type = "MaterialGradient"

    def compile(self, input_fields: List[Field]) -> Field:
        (geometry,) = input_fields
        material = material_field.gradient(
            preset(self.params["from_preset"]),
            preset(self.params["to_preset"]),
            start=self.params["start"],
            end=self.params["end"],
            axis=self.params.get("axis", "z"),
            mixing=self.params.get("mixing", "voigt"),
        )
        return tag(geometry.with_material(material), self.id)


NODE_TYPES = {
    "Box": BoxNode,
    "Sphere": SphereNode,
    "SketchExtrude": SketchExtrudeNode,
    "Boolean": BooleanNode,
    "SmoothUnion": SmoothUnionNode,
    "MaterialAssign": MaterialAssignNode,
    "MaterialGradient": MaterialGradientNode,
    "FixedSupport": FixedSupportNode,
    "AppliedLoad": AppliedLoadNode,
    "AppliedPressure": AppliedPressureNode,
    "Gravity": GravityNode,
    "FingerActuator": FingerActuatorNode,
    "Bellows": BellowsNode,
    "CompliantHinge": CompliantHingeNode,
    "Gripper": GripperNode,
    "PneumaticCavity": PneumaticCavityNode,
}

LIBRARY_TYPES = ("FingerActuator", "Bellows", "CompliantHinge", "Gripper", "PneumaticCavity")

BOUNDARY_CONDITION_TYPES = ("FixedSupport", "AppliedLoad", "AppliedPressure", "Gravity")
