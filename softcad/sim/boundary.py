"""Boundary conditions as first-class, re-evaluatable region predicates.

A selector is a *predicate over space*, not a list of vertex or face
indices. That's the whole point: the tet mesh is rebuilt from scratch on
every parameter edit, so index-based selections would dangle the moment a
slider moves. A predicate re-evaluates against whatever mesh currently
exists, so "the fixed face is the base of the finger" stays true across
remeshing and parameter changes.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field as dataclass_field
from typing import Any, Dict, List, Optional

import numpy as np

_AXES = {"x": 0, "y": 1, "z": 2}

#: Every region rule `Selector.mask` implements.
#:
#: A single source of truth, because the set has to agree across a language
#: boundary: the kernel evaluates these and `ParamPanel` has to offer an
#: editor for each. A kind the kernel accepts and the UI cannot edit is
#: reachable only from Python — which is how `provenance` sat unused from M0,
#: and how the panel came to print "edit via the API" as an admission that it
#: had no editor. `tests/test_selector_editors.py` keeps the two in step.
#:
#: **`indices` is the one kind the UI can display and must not create.** It
#: is an escape hatch for a selection geometry cannot express, and it is only
#: meaningful against the mesh it was built from — so authoring one needs a
#: mesh in hand, which a parameter panel does not have. Nothing in `softcad`
#: constructs one; the two call sites are both tests. Offering it in the kind
#: list seeded `{"indices": []}` with no `n_nodes`, and the solve then died on
#: a `KeyError` rather than on the check written to catch exactly this.
INDICES_IS_NOT_UI_AUTHORABLE = True
SELECTOR_KINDS = ("all", "half_space", "box", "sphere", "cylinder", "provenance", "indices")


@dataclass
class Selector:
    """Region predicate. `kind` picks the rule; the rest are its params.

    - `half_space`: everything on one side of an axis-aligned plane —
      `axis`, `value`, `side` ("below"/"above"). The workhorse for "fix the
      base" and "load the tip".
    - `box`: inside an axis-aligned box — `lo`, `hi`.
    - `sphere`: within `radius` of `center`.
    - `all`: everything (uniform body loads like gravity).
    - `provenance`: every point belonging to a given feature-tree node —
      `node_id`. Needs `context` (the `Document`) to resolve against, which
      the boundary-condition node attaches when it builds the condition.
    """

    kind: str
    params: Dict[str, Any] = dataclass_field(default_factory=dict)
    #: Runtime-only resolution context, never serialised.
    #:
    #: A `provenance` selection names a *feature*, so it has to be
    #: re-evaluated against the document rather than frozen into coordinates
    #: or indices — that is the whole reason to prefer it. The node params
    #: still round-trip as `selector_kind`/`selector_params`; this is
    #: attached afterwards, at the moment the boundary condition is built,
    #: and is deliberately not part of the serialised form.
    context: Any = None
    #: Runtime-only branch requested by Document.boundary_conditions. Pinning
    #: it preserves explicit-branch evaluation even if the visible root changes.
    context_root_id: Optional[str] = None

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
        if self.kind == "cylinder":
            center = np.asarray(self.params.get("center", (0, 0, 0)), dtype=float)
            radius = float(self.params.get("radius", 10))
            height = float(self.params.get("height", 20))
            axis_name = self.params.get("axis", "z")
            if (center.shape != (3,) or not np.isfinite(center).all()
                    or not np.isfinite([radius, height]).all()
                    or radius <= 0 or height <= 0 or axis_name not in _AXES):
                raise ValueError("cylinder selector requires finite center, positive radius/height and x/y/z axis")
            axis = _AXES[axis_name]
            relative = points - center
            radial = np.delete(relative, axis, axis=1)
            return ((np.linalg.norm(radial, axis=1) <= radius)
                    & (np.abs(relative[:, axis]) <= height / 2))
        if self.kind == "provenance":
            # Refuses rather than returning an all-False mask. A boundary
            # condition that selects nothing does not fail — it leaves the
            # body unconstrained, and the solve then reports rigid-body drift
            # as deflection. An unresolvable selector must be loud.
            if self.context is None:
                raise ValueError(
                    "a provenance selector needs the document to resolve "
                    "against, and none was attached. It names a feature "
                    "rather than a region, so it cannot be evaluated from "
                    "points alone; build it through "
                    "`Document.boundary_conditions()`, which attaches the "
                    "context."
                )
            from ..tree.provenance import provenance_mask

            return provenance_mask(self.context, self.params["node_id"], points,
                                   root_id=self.context_root_id,
                                   **({"occurrence_path": self.params["occurrence_path"]}
                                      if "occurrence_path" in self.params else {}))
        if self.kind == "sphere":
            center = np.asarray(self.params["center"], dtype=np.float64)
            radius = float(self.params["radius"])
            inside = np.linalg.norm(points - center, axis=1) <= radius
            # `outside` selects the complement, which is what anchoring an
            # outer surface needs. Without it a hollow sphere cannot be held
            # anywhere, and a static solve of one has no equilibrium at all
            # -- `tier2.solve_static` refuses an unanchored body, correctly,
            # so the only closed-form pressure case the tool could run was
            # the free shell on the dynamic tier.
            return ~inside if self.params.get("outside", False) else inside
        if self.kind == "indices":
            # An explicit node set, for a selection that geometry cannot
            # express — a cavity wall found topologically, say. The node
            # count is stored and checked, because indices are only
            # meaningful against the mesh they came from and silently
            # selecting the wrong nodes is exactly the failure this project
            # keeps finding.
            if "n_nodes" not in self.params:
                # A KeyError here is the wrong failure. An index selection is
                # only meaningful against the mesh it was built from, so
                # `n_nodes` is what makes it checkable at all — a selector
                # without it cannot be validated against anything and must not
                # be treated as merely incomplete. The UI used to seed exactly
                # this when a user chose "explicit node indices" from the
                # kind list, and the solve died on `KeyError: 'n_nodes'`.
                raise ValueError(
                    "an `indices` selector must carry `n_nodes`, the size of "
                    "the mesh its indices refer to. Without it there is "
                    "nothing to check them against, and index selections do "
                    "not transfer between meshes. Build one from a mesh in "
                    "hand, or use a predicate kind — `half_space`, `box`, "
                    "`sphere` or `provenance` — which re-evaluates against "
                    "whatever mesh currently exists."
                )
            expected = int(self.params["n_nodes"])
            if len(points) != expected:
                raise ValueError(
                    f"this selector holds node indices for a mesh of "
                    f"{expected} nodes but was asked about {len(points)}. "
                    "Index selections do not transfer between meshes; build "
                    "a new one from the mesh in hand."
                )
            mask = np.zeros(len(points), dtype=bool)
            mask[np.asarray(self.params["indices"], dtype=np.int64)] = True
            return mask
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
    sealed_chamber: bool = False
    other_chamber_centers: tuple = ()

    def mesh_mask(self, vertices, tets, *, nodes=None, edges=None):
        """Resolve a declared arm chamber on this particular structural mesh.

        A geometric predicate alone can hit interior vertices on a solid mesh
        with no cavity at all. Require one whole closed *inner* boundary and
        load its actual surface nodes, including P2 edge nodes when requested.
        """
        if not self.sealed_chamber:
            return self.selector.mask(vertices if nodes is None else nodes)
        from .tetmesh import _surface_components, enclosed_volume

        faces, components, outer = _surface_components(vertices, tets)
        error = (f"{self.name}: mesh does not resolve one complete closed chamber wall. "
                 "Try a different structural mesh resolution or increase wall/chamber dimensions; finer grids do not always recover a closed wall.")
        # The winding number is one in a closed shell and zero outside. A
        # chamber leaking into another cannot match both chamber identities.
        def contains(group, point):
            a, b, c = (np.asarray(vertices)[group] - point).transpose(1, 0, 2)
            la, lb, lc = [np.linalg.norm(v, axis=1) for v in (a, b, c)]
            dot = lambda u, v: np.einsum('ij,ij->i', u, v)
            angle = 2 * np.arctan2(dot(a, np.cross(b, c)),
                la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb)
            return abs(angle.sum()) > 2 * np.pi

        matches = []
        for label in np.unique(components):
            if label == outer:
                continue
            group = faces[components == label]
            if contains(group, self.selector.params['center']):
                if any(contains(group, p) for p in self.other_chamber_centers):
                    raise ValueError(error)
                matches.append((label, group))
        if len(matches) != 1:
            raise ValueError(error)
        label, selected = matches[0]
        pairs = np.sort(selected[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        pairs, counts = np.unique(pairs, axis=0, return_counts=True)
        ids = np.unique(pairs)
        if (not np.all(counts == 2) or not enclosed_volume(vertices, selected) < 0
                or np.isin(faces[components != label], ids).any()):
            raise ValueError(error)
        mask = np.zeros(len(vertices if nodes is None else nodes), dtype=bool)
        mask[ids] = True
        if edges is not None:
            surface_edges = set(map(tuple, pairs))
            mask[len(vertices):] = [tuple(edge) in surface_edges for edge in edges]
        return mask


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


@dataclass
class SelfContact:
    """Stop the part passing through itself.

    Rigid-obstacle `Contact` is cheap here because the obstacle is a field
    that can be evaluated anywhere. A part cannot do that to itself: its own
    surface moves with the solve, so there is no fixed SDF to query and the
    question becomes "which of my own surface nodes have come too close to
    each other", which needs a proximity search each step.

    This is what a gripper is made of. A finger curling far enough to touch
    its own base, and two fingers closing on an object until they meet, are
    both self-contact — and without it they interpenetrate silently while
    still reporting a converged solve and a plausible grip force.

    `thickness` is the separation held between surface nodes, in mm. It
    should be at least the mesh's node spacing: a node-based check can only
    see contact at node resolution, so a thickness below that lets surfaces
    pass between each other's samples.

    `exclude_rings` drops pairs that are topological neighbours. Without it
    a surface pushes against itself everywhere at once — every node has
    neighbours nearer than any plausible thickness — and the part inflates
    rather than resisting contact. Two rings of adjacency is the smallest
    that reliably clears a node's own patch.
    """

    thickness: float = 1.0
    exclude_rings: int = 2
    stiffness_scale: float = 1.0
    name: str = "SelfContact"


BoundaryCondition = Any  # one of the dataclasses above


def fixed_vertices(bcs: List[BoundaryCondition], vertices: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(vertices), dtype=bool)
    for bc in bcs:
        if isinstance(bc, FixedSupport):
            mask |= bc.selector.mask(vertices)
    return mask


#: A pressure selection this far out of balance is probably not enclosing a
#: sealed cavity. Below the low end is rounding; above the high end is a
#: legitimately open face, which is a normal thing to pressurise. Only the
#: middle has no innocent reading.
CLIPPED_CAVITY_BAND = (0.01, 0.5)


def warn_if_cavity_is_unbalanced(bc, area_vectors: np.ndarray, source: str = "selector") -> float:
    """Flag a pressure load whose area vectors do not cancel. Returns the
    imbalance so a caller can act on it too.

    The area vectors over a *closed* surface sum to zero, so a sealed chamber
    feels no net force — it inflates through differential stiffness, not by
    being shoved bodily in one direction. Anything that breaks the closure
    leaves a residual that applies a large net force the real part would
    never feel.

    Two different faults produce it, which is why `source` is a parameter:

    * **the selector** misses part of the cavity wall. On a PneuNet finger a
      box 1mm short of the chamber floor measured 8.8% unbalanced and gave a
      confident **+45.9mm** curl against **−0.5mm** properly enclosed — a
      hundredfold error from a millimetre.
    * **the mesh** perforates the wall. A stair-stepped grid with fewer than
      about two cells through the thinnest wall punches through it, and the
      chamber vents to the outside. Measured on a 2.5mm wall: 1.3 cells gave
      17.6% imbalance and a 10N net shove, 2.0 cells sealed it to 5e-21.

    Both are silent, both converge, and both produce smooth plausible motion.
    """
    total = float(np.linalg.norm(area_vectors, axis=1).sum())
    if total <= 0:
        return 0.0
    imbalance = float(np.linalg.norm(area_vectors.sum(axis=0))) / total
    low, high = CLIPPED_CAVITY_BAND
    if low < imbalance < high:
        warnings.warn(
            f"pressure region {getattr(bc, 'name', 'AppliedPressure')!r} is "
            f"{imbalance * 100:.1f}% unbalanced: it does not enclose a sealed cavity. "
            "A closed chamber's surface area vectors cancel to zero, so the leftover "
            "applies a large net force the real part would never feel. Either the "
            f"{source} misses part of the cavity wall, or the mesh is too coarse to "
            "keep the wall intact — a grid needs roughly two cells through the "
            "thinnest wall or it perforates it.",
            RuntimeWarning,
            stacklevel=3,
        )
    return imbalance
