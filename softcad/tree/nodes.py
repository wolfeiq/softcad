"""Concrete feature-tree nodes.

Geometry comes in two kinds, and a CAD tool needs both. **Primitives**
(box, sphere, cylinder, cone, torus) are the quick blocks you rough a part
out of. **Profile operations** (extrude, revolve, loft, sweep) take a 2D
sketch into 3D, and they are how an actual part gets drawn: almost every
pneumatic soft robot is a profile revolved, lofted or swept, because
bladders, bellows, diaphragms and channels are all surfaces of revolution
or constant-section runs.

Both compile to the same `Field`, so a part can mix them freely and the
solver never learns which is which.

Shell adds a centered band around an input field's surface. Linear and
circular patterns repeat geometry and its material coordinates. General
edge-fillet tree nodes are not implemented here.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Dict, List

import numpy as np

from .. import library
from ..fields import ops, primitives, sweep
from ..fields.core import Field
from ..materials import field as material_field
from ..materials.model import preset
from ..sim.boundary import (
    AppliedLoad,
    AppliedPressure,
    Contact,
    FixedSupport,
    Gravity,
    SelfContact,
    Selector,
)
from ..sim.inclusion import INCLUSION_KINDS, RigidInclusion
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
        # `fillet` travels as a parameter and only its tessellation reaches
        # the kernel, so the radius stays editable after the profile is drawn.
        return Sketch.polygon(
            params["points"],
            fillet=params.get("fillet", 0.0),
            fillet_segments=params.get("fillet_segments", 8),
        )
    raise ValueError(f"unknown sketch kind: {kind!r}")


#: Obstacle shapes an `ObstacleContact` node can describe.
#:
#: The single source of truth for the set, because it has to agree across a
#: language boundary: the kernel decodes these, `ParamPanel` offers them, and
#: `Viewport` draws them. A kind added here and not drawn there is an
#: invisible obstacle, and a part sinking into one reads as a broken solve
#: rather than as a missing renderer. `tests/test_tree.py` checks the
#: frontend covers every entry.
OBSTACLE_KINDS = ("plane", "sphere", "box")


def _obstacle_from_params(params: Dict[str, Any]) -> Field:
    """The obstacle an ObstacleContact node holds back.

    Described by parameters rather than taken as a second tree input, so it
    round-trips through project JSON with no new serialization rules. Fields
    are negative inside, which is the sign convention `Contact` expects.
    """
    kind = params["kind"]
    if kind == "plane":
        # half_space is negative on the -normal side, so point=(0,0,0) with
        # normal=(0,0,1) is a floor: everything below z=0 is solid.
        return primitives.half_space(
            tuple(params.get("point", (0.0, 0.0, 0.0))),
            tuple(params.get("normal", (0.0, 0.0, 1.0))),
        )
    if kind == "sphere":
        return primitives.sphere(params["radius"], tuple(params.get("center", (0.0, 0.0, 0.0))))
    if kind == "box":
        return primitives.box(tuple(params["size"]), tuple(params.get("center", (0.0, 0.0, 0.0))))
    raise ValueError(f"unknown obstacle kind: {kind!r} (expected one of {OBSTACLE_KINDS})")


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
        # `plane` supersedes `axis` when present. Absent — which every stored
        # document is — the old path runs untouched, so nothing that exists
        # today changes shape. See `sweep.WORLD_PLANES` for why `axis="y"`
        # has no exact plane equivalent and is not silently converted.
        # `or None` so an empty dict clears it: the UI needs a way to return a
        # node to the legacy axis path, and `axis="y"` is only reachable that
        # way — its frame is left-handed, so no plane reproduces it.
        plane = self.params.get("plane") or None
        return tag(
            sketch.extrude(distance, taper_angle=taper_angle, axis=axis,
                           center=center, plane=plane),
            self.id,
        )


class CylinderNode(FeatureNode):
    node_type = "Cylinder"

    def compile(self, input_fields: List[Field]) -> Field:
        return tag(
            primitives.cylinder(
                self.params["radius"],
                self.params["height"],
                tuple(self.params.get("center", (0.0, 0.0, 0.0))),
                self.params.get("axis", "z"),
            ),
            self.id,
        )


class ConeNode(FeatureNode):
    node_type = "Cone"

    def compile(self, input_fields: List[Field]) -> Field:
        return tag(
            primitives.cone(
                self.params["radius"],
                self.params["height"],
                tuple(self.params.get("center", (0.0, 0.0, 0.0))),
                self.params.get("axis", "z"),
            ),
            self.id,
        )


class TorusNode(FeatureNode):
    node_type = "Torus"

    def compile(self, input_fields: List[Field]) -> Field:
        return tag(
            primitives.torus(
                self.params["major_radius"],
                self.params["minor_radius"],
                tuple(self.params.get("center", (0.0, 0.0, 0.0))),
                self.params.get("axis", "z"),
            ),
            self.id,
        )


class RevolveNode(FeatureNode):
    """A profile spun about an axis — the other half of the sketch workflow.

    Extrude gives prismatic parts; revolve gives every bellows, diaphragm,
    bladder and tube, which is most of what a pneumatic soft robot is made
    of. The sketch's first coordinate is radius, so the profile must not
    cross the axis.
    """

    node_type = "Revolve"

    def compile(self, input_fields: List[Field]) -> Field:
        sketch = _sketch_from_params(self.params["sketch"])
        # `plane` supersedes `axis`, exactly as on `SketchExtrude`. The one
        # difference is that a revolve has an exact plane equivalent for all
        # three legacy axes including "y" — the radius is a norm, so the
        # left-handed (x, z) frame that has no right-handed equivalent for an
        # extrusion cannot be observed in a solid of revolution. See
        # `sweep.REVOLVE_AXES` for the measurement.
        plane = self.params.get("plane") or None
        return tag(sweep.revolve(sketch, axis=self.params.get("axis", "z"),
                                 plane=plane), self.id)


class LoftNode(FeatureNode):
    """A blend between two profiles a distance apart — tapered fingers,
    transitions from a round port to a rectangular chamber.

    That second example is the case this node is *worst* at, which is worth
    saying where it is advertised. A round-to-rectangular transition has a
    normalised shape gap of 0.184 and comes out 7.5% under the solid a real
    lofting kernel would build (`sweep.LOFT_SIMILARITY_CALIBRATION`). It now
    warns, and the warning reaches the node in the UI.
    """

    node_type = "Loft"

    def compile(self, input_fields: List[Field]) -> Field:
        a = _sketch_from_params(self.params["sketch_a"])
        b = _sketch_from_params(self.params["sketch_b"])
        # `plane` supersedes `axis`, as on SketchExtrude and Revolve. Loft
        # shares the *extrude* constraint rather than the revolve one: its
        # (u, v) come straight from two world axes in ascending order, so
        # `axis="y"` is left-handed and `plane_for_axis` refuses it.
        plane = self.params.get("plane") or None
        return tag(
            sweep.loft(a, b, self.params["distance"],
                       axis=self.params.get("axis", "z"), plane=plane),
            self.id,
        )


class SweepNode(FeatureNode):
    """A profile carried along a path — supply channels and curved limbs.

    `blend` rounds the joints between path segments; at 0 the sweep is a
    chain of prisms with hard corners, which is a stress concentration in a
    cast part and usually not what was meant.
    """

    node_type = "Sweep"

    def compile(self, input_fields: List[Field]) -> Field:
        sketch = _sketch_from_params(self.params["sketch"])
        # `up` fixes the profile's roll about the first segment. Absent —
        # which every stored document is — the historical convention applies
        # and `sweep_along_path` warns when that convention is the
        # ill-conditioned one, near vertical. This is the A3 analogue for a
        # swept path: a path already carries its own directions, so what a
        # caller can still choose is the roll, not the plane.
        return tag(
            sweep.sweep_along_path(sketch, self.params["path"],
                                   k=self.params.get("blend", 0.0),
                                   up=self.params.get("up") or None),
            self.id,
        )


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


class ShellNode(FeatureNode):
    """Centered field band, with nominal thickness in the model's length units.

    This preserves the source material field. It does not certify metric wall
    thickness for a general implicit field, or preserve convex-solid
    hydrostatic qualification after introducing a cavity.
    """

    node_type = "Shell"

    def validate(self, params=None) -> None:
        if len(self.inputs) != 1:
            raise ValueError("Shell requires exactly one geometry input; select the source feature")
        params = self.params if params is None else params
        thickness = params.get("thickness")
        if isinstance(thickness, bool) or not isinstance(thickness, Real):
            raise ValueError("Shell thickness must be a finite positive number in mm")
        try:
            valid = math.isfinite(float(thickness)) and thickness > 0
        except (OverflowError, ValueError, TypeError):
            valid = False
        if not valid:
            raise ValueError("Shell thickness must be a finite positive number in mm")
        # The Field evaluates in float32. Require a normal half-thickness:
        # overflow produces an unbounded negative field; subnormal constants
        # may flush to zero on JAX backends and erase the authored band.
        half = float(thickness) / 2.0
        limits = np.finfo(np.float32)
        if not float(limits.tiny) <= half <= float(limits.max):
            raise ValueError("Shell half-thickness is outside the normal float32 range; "
                             "use representable model dimensions in mm")

    def compile(self, input_fields: List[Field]) -> Field:
        self.validate()
        if len(input_fields) != 1:
            raise ValueError("Shell requires exactly one compiled geometry input")
        return tag(ops.shell(input_fields[0], self.params["thickness"]), self.id)


def _pattern_number(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    try:
        value = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f"{label} must be a finite number") from None
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return value


def _pattern_float32(value, label):
    value = _pattern_number(value, label)
    limits = np.finfo(np.float32)
    if value and not float(limits.tiny) <= abs(value) <= float(limits.max):
        raise ValueError(f"{label} must be zero or within the normal float32 range")
    return value


def _pattern_vector(value, label):
    if (not isinstance(value, (list, tuple, np.ndarray))
            or np.ndim(value) != 1 or len(value) != 3):
        raise ValueError(f"{label} must be a finite 3-vector")
    return [_pattern_float32(component, label) for component in value]


# Conservative interactive work budget, not a measured RAM or geometry limit.
# Standalone ops kernels remain uncapped. Shared edges count every evaluation.
PATTERN_WORK_LIMIT = 64


def _pattern_work(node, overrides=None):
    params = (overrides or {}).get(node.id, node.params)
    count = (ops._pattern_count(params.get("count"))
             if node.node_type in ("LinearPattern", "CircularPattern") else 1)
    if count > PATTERN_WORK_LIMIT:
        raise ValueError(f"Pattern exceeds the interactive budget of {PATTERN_WORK_LIMIT} "
                         "expanded leaf-work units; reduce counts or source complexity")
    work = 0 if node.inputs else 1
    for child in node.inputs:
        work += _pattern_work(child, overrides)
        if work * count > PATTERN_WORK_LIMIT:
            raise ValueError(f"Pattern exceeds the interactive budget of {PATTERN_WORK_LIMIT} "
                             "expanded leaf-work units; reduce counts or source complexity")
    return work * count


def validate_pattern_graph(node, overrides=None, edited_id=None):
    """Bound every authored graph containing a pattern, including a union root.

    Unused branches are separate graphs. An unrelated large non-pattern
    branch does not become restricted merely because the document has a
    pattern elsewhere. No geometry is evaluated by this check.
    """
    has_pattern, affected = False, edited_id is None
    seen, stack = set(), [node]
    while stack:
        current = stack.pop()
        if current.id in seen:
            continue
        seen.add(current.id)
        has_pattern |= current.node_type in ("LinearPattern", "CircularPattern")
        affected |= current.id == edited_id
        stack.extend(current.inputs)
    if has_pattern and affected:
        _pattern_work(node, overrides)


class _PatternNode(FeatureNode):
    """Geometry-only repetition; typed conditions/insert metadata cannot move yet."""

    def validate(self, params=None) -> None:
        if len(self.inputs) != 1:
            raise ValueError(f"{self.node_type} requires exactly one geometry input")
        params = self.params if params is None else params
        ops._pattern_count(params.get("count"))
        _pattern_work(self, {self.id: params})
        seen, stack = set(), list(self.inputs)
        while stack:
            node = stack.pop()
            if node.id in seen:
                continue
            seen.add(node.id)
            if hasattr(node, "boundary_condition") or hasattr(node, "inclusion"):
                raise ValueError(
                    f"{self.node_type} cannot repeat {node.node_type} metadata. "
                    "Pattern the geometry first, then apply supports/loads; "
                    "repeated rigid inclusions need per-instance metadata support."
                )
            stack.extend(node.inputs)

    def instance_points(self, points):
        """The same source coordinate map used by the compiled Field."""
        raise NotImplementedError


class LinearPatternNode(_PatternNode):
    node_type = "LinearPattern"

    def validate(self, params=None) -> None:
        super().validate(params)
        params = self.params if params is None else params
        direction = _pattern_vector(params.get("direction"), "Pattern direction")
        if not math.hypot(*direction):
            raise ValueError("Pattern direction must be nonzero")
        spacing = _pattern_float32(params.get("spacing"), "Pattern spacing")
        # Check the furthest authored offset before JAX builds its array.
        try:
            extent = spacing * (params["count"] - 1)
        except OverflowError:
            raise ValueError("Pattern offset exceeds the float32 coordinate range") from None
        _pattern_float32(extent, "Pattern offset")

    def instance_points(self, points):
        self.validate()
        return ops._linear_pattern_points(
            self.params["direction"], self.params["spacing"], self.params["count"])(points)

    def compile(self, input_fields: List[Field]) -> Field:
        self.validate()
        if len(input_fields) != 1:
            raise ValueError("LinearPattern requires exactly one compiled geometry input")
        return tag(ops.linear_pattern(input_fields[0], self.params["direction"],
                                     self.params["spacing"], self.params["count"]), self.id)


class CircularPatternNode(_PatternNode):
    node_type = "CircularPattern"

    def validate(self, params=None) -> None:
        super().validate(params)
        params = self.params if params is None else params
        _pattern_vector(params.get("center"), "Pattern center")
        if params.get("axis") not in ("x", "y", "z"):
            raise ValueError("Pattern axis must be x, y or z")

    def instance_points(self, points):
        self.validate()
        return ops._circular_pattern_points(
            self.params["count"], self.params["center"], self.params["axis"])(points)

    def compile(self, input_fields: List[Field]) -> Field:
        self.validate()
        if len(input_fields) != 1:
            raise ValueError("CircularPattern requires exactly one compiled geometry input")
        return tag(ops.circular_pattern(input_fields[0], self.params["count"],
                                       self.params["center"], self.params["axis"]), self.id)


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

    def validate(self, params=None) -> None:
        params = self.params if params is None else params
        selector = params.get("selector_params", {})
        if params.get("selector_kind") == "provenance" and "occurrence_path" in selector:
            from .provenance import validate_occurrence_path
            validate_occurrence_path(selector["occurrence_path"])

    def compile(self, input_fields: List[Field]) -> Field:
        (geometry,) = input_fields
        return tag(geometry, self.id)

    def selector(self, document=None) -> Selector:
        """The region this condition applies to.

        `document` is only needed by a `provenance` selector, which names a
        feature rather than a region and so must be re-evaluated against the
        tree. It is optional so every other kind keeps working from points
        alone, and `Selector.mask` raises rather than selecting nothing when
        a provenance selector is used without it.
        """
        return Selector(
            kind=self.params.get("selector_kind", "half_space"),
            params=self.params.get("selector_params", {}),
            context=document,
        )

    def boundary_condition(self, document=None):
        raise NotImplementedError

    def boundary_conditions(self, document=None):
        return [self.boundary_condition(document)]


class FixedSupportNode(_BoundaryConditionNode):
    node_type = "FixedSupport"

    def boundary_condition(self, document=None):
        return FixedSupport(self.selector(document), name=self.name)


class AppliedLoadNode(_BoundaryConditionNode):
    node_type = "AppliedLoad"

    def boundary_condition(self, document=None):
        return AppliedLoad(self.selector(document), force=tuple(self.params.get("force", (0.0, 0.0, -1.0))), name=self.name)


class AppliedPressureNode(_BoundaryConditionNode):
    node_type = "AppliedPressure"

    def boundary_condition(self, document=None):
        return AppliedPressure(self.selector(document), kilopascals=self.params.get("kilopascals", 10.0), name=self.name)


class PneumaticArmNode(FeatureNode):
    """Three closed cylindrical chambers; ports and reinforcement are not implied."""

    node_type = "PneumaticArm"
    defaults = {"length": 90.0, "radius": 15.0, "chamber_radius": 3.5,
                "chamber_offset": 8.0, "end_cap": 5.0}

    def dimensions(self):
        return {**self.defaults, **self.params}

    def validate(self, params=None):
        p = {**self.defaults, **(self.params if params is None else params)}
        for key in self.defaults:
            value = p[key]
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or not 0.1 <= value <= 1000):
                raise ValueError(f"arm {key} must be finite and between 0.1 and 1000 mm")
        if p["length"] <= 2 * p["end_cap"]:
            raise ValueError("arm length must exceed both end caps combined")
        if p["radius"] <= p["chamber_offset"] + p["chamber_radius"]:
            raise ValueError("arm chambers must stay inside the outer wall")
        if math.sqrt(3) * p["chamber_offset"] <= 2 * p["chamber_radius"]:
            raise ValueError("arm chambers must not touch or overlap")
        if self.inputs:
            raise ValueError("PneumaticArm creates geometry and takes no inputs")

    def chamber_centers(self):
        p = self.dimensions()
        return [(p["chamber_offset"] * math.cos(i * 2 * math.pi / 3),
                 p["chamber_offset"] * math.sin(i * 2 * math.pi / 3), p["length"] / 2)
                for i in range(3)]

    def compile(self, input_fields):
        self.validate()
        p = self.dimensions()
        body = primitives.cylinder(p["radius"], p["length"], center=(0, 0, p["length"] / 2))
        for center in self.chamber_centers():
            body = ops.subtract(body, primitives.cylinder(p["chamber_radius"],
                                p["length"] - 2 * p["end_cap"], center=center))
        return tag(body, self.id)


class ArmSetupNode(_BoundaryConditionNode):
    """Geometry-bound chamber pressures, base clamp, payload and gravity.

    Chamber identity is (arm feature id, index), never a mesh vertex index.
    Only geometry-preserving wrappers are accepted between the arm and setup.
    """

    node_type = "ArmSetup"
    defaults = {"pressure_1": 0.0, "pressure_2": 0.0, "pressure_3": 0.0,
                "payload_g": 0.0, "gravity": 9.81}

    def arm(self):
        node = self
        seen = set()
        while len(node.inputs) == 1 and node.id not in seen:
            seen.add(node.id)
            node = node.inputs[0]
            if isinstance(node, PneumaticArmNode):
                return node
            if node.node_type not in ("MaterialAssign", "MaterialGradient"):
                break
        raise ValueError("ArmSetup must follow one PneumaticArm, optionally through material features")

    def validate(self, params=None):
        p = {**self.defaults, **(self.params if params is None else params)}
        for key in self.defaults:
            value = p[key]
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"arm {key} must be finite and nonnegative")
        self.arm().validate()
        self.tooling_settings(p)

    def tooling_settings(self, params=None):
        settings = (self.params if params is None else params).get('tooling', {})
        if not isinstance(settings, dict) or set(settings)-{'port_radius_mm','radial_clearance_mm'}:
            raise ValueError('Invalid arm tooling settings.')
        port = settings.get('port_radius_mm', 1.)
        fit = settings.get('radial_clearance_mm', .2)
        if any(isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) for v in (port,fit)):
            raise ValueError('Tooling dimensions must be finite numbers.')
        if not .25 <= port or not .05 <= fit <= 1:
            raise ValueError('Use an inlet radius of at least 0.25 mm and key clearance of 0.05–1 mm.')
        return {'port_radius_mm':port, 'radial_clearance_mm':fit}

    def boundary_conditions(self, document=None):
        self.validate()
        arm = self.arm()
        p = arm.dimensions()
        loads = {**self.defaults, **self.params}
        # The selector extends into solid material, by less than any wall gap.
        # Solvers apply pressure only through boundary area vectors. Thus a
        # resolved cavity wall is included while exterior/other cavities are not.
        clearance = min(p["radius"] - p["chamber_offset"] - p["chamber_radius"],
                        math.sqrt(3) * p["chamber_offset"] - 2 * p["chamber_radius"],
                        p["end_cap"]) / 4
        result = [FixedSupport(Selector("half_space", {"axis": "z", "side": "below",
                  "value": p["end_cap"] / 2}), name="Arm base clamp")]
        centers = arm.chamber_centers()
        for i, center in enumerate(centers):
            result.append(AppliedPressure(Selector("cylinder", {
                "center": list(center), "radius": p["chamber_radius"] + clearance,
                "height": p["length"] - 2 * p["end_cap"] + 2 * clearance, "axis": "z"}),
                kilopascals=loads[f"pressure_{i + 1}"], name=f"{arm.id}:chamber_{i + 1}", sealed_chamber=True,
                other_chamber_centers=tuple(c for j, c in enumerate(centers) if j != i)))
        result.extend([
            AppliedLoad(Selector("half_space", {"axis": "z", "side": "above",
                "value": p["length"] - p["end_cap"] / 2}),
                force=(0, 0, -loads["payload_g"] / 1000 * loads["gravity"]), name="Arm tip payload"),
            Gravity(magnitude=loads["gravity"], direction=(0, 0, -1), name="Arm gravity"),
        ])
        return result


class GravityNode(_BoundaryConditionNode):
    node_type = "Gravity"

    def boundary_condition(self, document=None):
        return Gravity(
            magnitude=self.params.get("magnitude", 9.81),
            direction=tuple(self.params.get("direction", (0.0, 0.0, -1.0))),
            name=self.name,
        )


class ObstacleContactNode(_BoundaryConditionNode):
    """A rigid thing in the world that the part cannot pass through.

    Named ObstacleContact rather than Contact because the UI needs to say
    which of the two contact kinds this is, and "Contact" next to
    "SelfContact" in a toolbar reads as the same feature twice.

    `_BoundaryConditionNode.selector()` is unused here — contact is not a
    region predicate — but it is left inherited rather than overridden to
    raise, since it costs nothing and the base class is shared.

    Note that adding one of these drops the solve off the fast path:
    `XPBDSolver` forces the numpy backend whenever a contact term is
    present, because the XLA kernel has none. That is a real slowdown with
    no visible cause, so any UI exposing this node has to say so.
    """

    node_type = "ObstacleContact"

    def boundary_condition(self, document=None):
        return Contact(
            obstacle=_obstacle_from_params(self.params["obstacle"]),
            friction=self.params.get("friction", 0.5),
            stiffness_scale=self.params.get("stiffness_scale", 1.0),
            name=self.name,
        )


class SelfContactNode(_BoundaryConditionNode):
    """Stop the part passing through itself — a closing gripper needs it.

    Both of this node's parameters fail silently when set too low, which is
    why `SelfContact`'s own docstring spells out the floors: a `thickness`
    below the mesh node spacing lets surfaces pass between samples, and
    `exclude_rings` below 2 makes the part inflate rather than resist. The
    defaults here are the safe ones; an editor that exposes them has to
    carry the warnings too, because neither failure looks like a failure.
    """

    node_type = "SelfContact"

    def boundary_condition(self, document=None):
        return SelfContact(
            thickness=self.params.get("thickness", 1.0),
            exclude_rings=self.params.get("exclude_rings", 2),
            stiffness_scale=self.params.get("stiffness_scale", 1.0),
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


class RigidInclusionNode(FeatureNode):
    """A rigid insert placed inside the soft body, declared as one.

    Two inputs, in order: the body, then the insert's geometry. The result is
    their union, carrying a material field that is the insert's preset inside
    the insert and the body's own material everywhere else.

    **Why the material is combined explicitly rather than left to `union`.**
    Because `union` cannot do it, for any contained insert, by any pointwise
    rule — which four commits established the hard way.

    `ops.union` gives a point the material of whichever operand has the
    smaller `phi`. Inside an insert buried in a body that is the BODY: at the
    centre of an 8mm cube in a 14x10x60 beam, `pa = -5` against `pb = -4`. So
    a `MaterialAssign`-authored insert reads 68.9 kPa where 3.5 GPa was
    written, at every interior point, flush or buried. #78 tried the opposite
    comparison to fix exactly this, and it broke the overlap case that ships:
    `graded_finger` read PLA/Ecoflex/PLA down its own axis, because inside an
    overlap the nearest surfaces are faces the `min()` deleted. No pointwise
    function of two distances serves both cases.

    `combine` with a containment step is not a better comparison — it is a
    different kind of fact. It asks whether the point is inside the insert's
    own geometry, which has an answer where ranking two distances does not.
    That is the whole content of "typed": the insert is DECLARED, so nothing
    has to infer it.
    """

    node_type = "RigidInclusion"

    def compile(self, input_fields: List[Field]) -> Field:
        body, insert = input_fields
        kind = self.params.get("kind", "stiffener")
        if kind not in INCLUSION_KINDS:
            raise ValueError(
                f"unknown inclusion kind {kind!r}; choices: {list(INCLUSION_KINDS)}")
        rigid = material_field.uniform(preset(self.params["preset"]))
        base = body.material if body.material is not None else material_field.uniform()
        # a hard step, not a blend: an insert has a manufactured boundary, and
        # smoothing it would re-introduce the graded band whose width
        # `interface.py` records as "one this project chose, not one the
        # design has"
        inside = lambda p: (insert(p) < 0.0).astype("float32")
        material = material_field.combine(base, rigid, inside)
        return tag(ops.union(body, insert).with_material(material), self.id)

    def inclusion(self, document) -> RigidInclusion:
        """The declared insert, for anything that needs to ask "is this point
        inside a deliberate rigid region?".

        Compiles the insert input on its own rather than reading it off the
        combined field, because the combined field cannot answer this:
        `Field.provenance` is a single node id and every op in `fields/ops.py`
        drops it, so the union that makes the part erases which half came from
        where. Recompiling the sub-tree is how `boundary_conditions` already
        resolves a selector against the document, and it costs one SDF.
        """
        insert_node = self.inputs[1]
        return RigidInclusion(
            field=document.compile(insert_node.id),
            preset=self.params["preset"],
            kind=self.params.get("kind", "stiffener"),
            node_id=self.id,
        )


NODE_TYPES = {
    "PneumaticArm": PneumaticArmNode,
    "ArmSetup": ArmSetupNode,
    "Box": BoxNode,
    "Sphere": SphereNode,
    "Cylinder": CylinderNode,
    "Cone": ConeNode,
    "Torus": TorusNode,
    "SketchExtrude": SketchExtrudeNode,
    "Revolve": RevolveNode,
    "Loft": LoftNode,
    "Sweep": SweepNode,
    "Boolean": BooleanNode,
    "SmoothUnion": SmoothUnionNode,
    "Shell": ShellNode,
    "LinearPattern": LinearPatternNode,
    "CircularPattern": CircularPatternNode,
    "MaterialAssign": MaterialAssignNode,
    "MaterialGradient": MaterialGradientNode,
    "RigidInclusion": RigidInclusionNode,
    "FixedSupport": FixedSupportNode,
    "AppliedLoad": AppliedLoadNode,
    "AppliedPressure": AppliedPressureNode,
    "Gravity": GravityNode,
    "ObstacleContact": ObstacleContactNode,
    "SelfContact": SelfContactNode,
    "FingerActuator": FingerActuatorNode,
    "Bellows": BellowsNode,
    "CompliantHinge": CompliantHingeNode,
    "Gripper": GripperNode,
    "PneumaticCavity": PneumaticCavityNode,
}

LIBRARY_TYPES = ("FingerActuator", "Bellows", "CompliantHinge", "Gripper", "PneumaticCavity")

BOUNDARY_CONDITION_TYPES = ("FixedSupport", "AppliedLoad", "AppliedPressure", "Gravity",
                            "ObstacleContact", "SelfContact", "ArmSetup")
