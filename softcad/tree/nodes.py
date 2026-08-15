"""Concrete feature-tree nodes: geometry (box, sphere, sketch+extrude,
boolean/smooth-union) and material (`MaterialAssign`, `MaterialGradient`).
More nodes (`Revolve`, `Loft`, `Pattern`, `Fillet/Blend`, `Shell`,
boundary-condition nodes) land as the ops/sim layers they wrap are built
out in M3+.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..fields import primitives, ops
from ..fields.core import Field
from ..materials import field as material_field
from ..materials.model import preset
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
}
