"""Boundary conditions as first-class, re-evaluatable region predicates.

A selector is a *predicate over space*, not a list of vertex or face
indices. That's the whole point: the tet mesh is rebuilt from scratch on
every parameter edit, so index-based selections would dangle the moment a
slider moves. A predicate re-evaluates against whatever mesh currently
exists, so "the fixed face is the base of the finger" stays true across
remeshing and parameter changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from typing import Any, Dict, List, Optional

import numpy as np

_AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class Selector:
    """Region predicate. `kind` picks the rule; the rest are its params.

    - `half_space`: everything on one side of an axis-aligned plane —
      `axis`, `value`, `side` ("below"/"above"). The workhorse for "fix the
      base" and "load the tip".
    - `box`: inside an axis-aligned box — `lo`, `hi`.
    - `sphere`: within `radius` of `center`.
    - `all`: everything (uniform body loads like gravity).
    """

    kind: str
    params: Dict[str, Any] = dataclass_field(default_factory=dict)

    def mask(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if self.kind == "all":
            return np.ones(len(points), dtype=bool)
        if self.kind == "half_space":
            axis = _AXES[self.params.get("axis", "z")]
            value = float(self.params["value"])
            coord = points[:, axis]
            return coord <= value if self.params.get("side", "below") == "below" else coord >= value
        if self.kind == "box":
            lo = np.asarray(self.params["lo"], dtype=np.float64)
            hi = np.asarray(self.params["hi"], dtype=np.float64)
            return np.all((points >= lo) & (points <= hi), axis=1)
        if self.kind == "sphere":
            center = np.asarray(self.params["center"], dtype=np.float64)
            radius = float(self.params["radius"])
            return np.linalg.norm(points - center, axis=1) <= radius
        raise ValueError(f"unknown selector kind {self.kind!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "params": self.params}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Selector":
        return cls(kind=data["kind"], params=data.get("params", {}))


@dataclass
class FixedSupport:
    """Pin every vertex in the region — a clamped/anchored face."""

    selector: Selector
    name: str = "FixedSupport"


@dataclass
class AppliedLoad:
    """Force in newtons, distributed evenly over the selected vertices."""

    selector: Selector
    force: tuple
    name: str = "AppliedLoad"


@dataclass
class AppliedPressure:
    """Pressure in kPa on a cavity wall — the primary actuation input for
    pneumatic soft robots. Tier 1 approximates the cavity wall's outward
    normal with the geometry field's gradient at each selected vertex,
    which is exact for a well-formed SDF and adequate for a preview."""

    selector: Selector
    kilopascals: float
    name: str = "AppliedPressure"


@dataclass
class Gravity:
    magnitude: float = 9.81
    direction: tuple = (0.0, 0.0, -1.0)
    name: str = "Gravity"


@dataclass
class Contact:
    """A rigid obstacle the part cannot pass through.

    The obstacle is a `Field` — an SDF — and that is what makes this cheap
    here where it is expensive elsewhere. A mesh-based contact solver has to
    find which triangle a node is nearest to; against an implicit surface,
    penetration depth is `phi(x)` and the contact normal is `grad phi(x)`,
    both of which the geometry kernel already evaluates and differentiates.
    No broad phase, no closest-feature search, no mesh at all.

    `friction` is a Coulomb coefficient applied to the tangential motion of
    nodes in contact. Zero is frictionless, which for a gripper is not a
    conservative simplification but a useless one: a frictionless gripper
    cannot hold anything, so the payload it computes would be zero
    regardless of how well the fingers wrap.

    `stiffness_scale` multiplies the correction applied per iteration. It
    exists because non-penetration is enforced by projection, and projecting
    the full depth in one step on a soft mesh can throw nodes past their
    neighbours; below 1.0 the constraint is approached over several
    iterations instead.
    """

    obstacle: Any                      # softcad.fields.Field, negative inside
    friction: float = 0.5
    stiffness_scale: float = 1.0
    name: str = "Contact"


BoundaryCondition = Any  # one of the dataclasses above


def fixed_vertices(bcs: List[BoundaryCondition], vertices: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(vertices), dtype=bool)
    for bc in bcs:
        if isinstance(bc, FixedSupport):
            mask |= bc.selector.mask(vertices)
    return mask
