"""Tags a compiled `Field` with the id of the `FeatureNode` that produced
it. Kept separate from `Field` itself so the tagging policy (currently: the
leaf field returned by a node's `compile()`) can change without touching
every op in `fields/`. Needed later for face-picking and boundary-condition
region selection — built in from M0 because retrofitting it later is much
harder than building it in from the start."""

from typing import Dict

import numpy as np

from ..fields.core import Field


def tag(field: Field, node_id: str) -> Field:
    return field.with_provenance(node_id)


def geometry_nodes(document, *, root_id=None) -> Dict[str, "Field"]:
    """Requested-root **leaf** geometry nodes, defaulting to the active shape.

    Only nodes with no geometry inputs qualify, and that restriction is the
    whole correctness of `nearest_source`. A composite such as `SmoothUnion`
    compiles to the combined shape, so its surface *is* the final surface and
    it sits at distance ~0 everywhere on it; included as a candidate it
    competes with its own operands and the winner is decided by tie-breaking
    rather than by geometry. Measured before the restriction: a two-box union
    assigned all 216 mesh vertices to one operand and none to the other.

    The same argument excludes pass-through nodes — a `MaterialAssign`
    forwards its input's geometry untouched, so it restates a shape rather
    than contributing one — and boundary conditions, which do the same.

    Leaves outside the active root's ancestry do not contribute to the
    displayed shape. Including one can steal a pick merely because its
    unused field overlaps the active shape. Original document order is kept
    among the reachable leaves, preserving the existing tie policy.
    """
    root = document.root_id if root_id is None else root_id
    reachable, stack = set(), [root] if root is not None else []
    while stack:
        node_id = stack.pop()
        if node_id in reachable:
            continue
        reachable.add(node_id)
        stack.extend(inp.id for inp in document.get_node(node_id).inputs)
    out: Dict[str, Field] = {}
    for node_id in document.node_ids:
        if node_id not in reachable:
            continue
        node = document.get_node(node_id)
        if any(inp.id in document.node_ids for inp in node.inputs):
            continue
        out[node_id] = document.compile(node_id)
    return out


def nearest_source(document, points, *, root_id=None) -> np.ndarray:
    """For each point, the id of the leaf feature node it belongs to.

    **Containment first, nearest surface only as a fallback.** The obvious
    rule — smallest `|phi_i|`, "whose surface is nearest" — is right on a
    surface and wrong in a volume, which is how it was nearly shipped. At the
    centre of a 20mm box A overlapping a box B, `|phi_A|` is 10 (its own
    surface is far away) while `|phi_B|` is 6, so the deepest, most
    unambiguously-A point in the part gets labelled B. So:

    1. inside exactly one leaf -> that leaf;
    2. inside several -> the one it is deepest inside, since an overlap
       region genuinely belongs to both and depth is the only ordering that
       does not depend on evaluation order;
    3. inside none -> the nearest surface, which is the only thing left to
       say about a point outside the part.

    This is what makes a provenance selection survive remeshing where an
    `indices` selection cannot. An index names a vertex in one particular
    tetrahedralisation; edit any parameter and the mesh is rebuilt with
    different vertices in different places, so the same indices now name a
    different part of the part. A provenance selection names a *feature* and
    is re-evaluated against whatever mesh exists — which is the entire reason
    the tags were built in at M0.

    Note what rule 2 does at a blend: `smooth_union` pulls material into the
    join, and a point there is inside both operands, so the boundary between
    the two labels sits where the depths cross and moves as the blend radius
    changes. That is a property of the question — "which feature is this
    point part of" has no crisp answer inside a smooth join — rather than a
    defect here.
    """
    return nearest_occurrence(document, points, root_id=root_id)[0]


_PATTERN_TYPES = ("LinearPattern", "CircularPattern")
_ALL_OCCURRENCES = object()


def _frontier(document, root_id):
    """Flatten ordinary ancestors, stopping at each pattern coordinate frame."""
    found, seen, stack = set(), set(), [root_id] if root_id is not None else []
    while stack:
        node_id = stack.pop()
        if node_id in seen:
            continue
        seen.add(node_id)
        node = document.get_node(node_id)
        if node.node_type in _PATTERN_TYPES or not node.inputs:
            found.add(node_id)
        else:
            stack.extend(child.id for child in node.inputs)
    return [node_id for node_id in document.node_ids if node_id in found]


def _leaf_policy(phi):
    """Existing containment/depth/nearest attribution within one source frame."""
    inside_any = (phi < 0).any(axis=-1)
    return np.where(inside_any, np.argmin(phi, axis=-1),
                    np.argmin(np.abs(phi), axis=-1))


def nearest_occurrence(document, points, *, root_id=None):
    """Return leaf IDs and ordered outermost-to-innermost occurrence paths.

    A pattern first chooses the winning *whole source* instance with the
    kernel's argmin/first-index tie policy. Only then is the leaf resolved
    in that instance's source frame. Flattening every copied leaf globally
    would pick voids removed by subtraction and disagree with material.
    Ordinary scopes keep the previous leaf attribution policy.
    """
    root = document.root_id if root_id is None else root_id
    # Field.__call__ and MaterialField.weights round each incoming frame to
    # float32 before remapping. Match that order even when a solver has
    # enabled JAX x64 process-wide; a later cast can change an overlap tie.
    points = np.asarray(points, dtype=np.float32)
    ids = _frontier(document, root)
    result = np.full(len(points), None, dtype=object)
    paths = [[] for _ in points]
    if not ids or not len(points):
        return result, paths
    phi = np.stack([np.asarray(document.compile(node_id)(points), dtype=np.float64)
                    for node_id in ids], axis=-1)
    winners = _leaf_policy(phi)
    for index, node_id in enumerate(ids):
        rows = np.flatnonzero(winners == index)
        if not len(rows):
            continue
        node = document.get_node(node_id)
        if node.node_type not in _PATTERN_TYPES:
            result[rows] = node_id
            continue
        instance_points = node.instance_points(points[rows])
        source = document.compile(node.inputs[0].id)
        # Use precisely the same coordinate operations and signed source
        # comparison as fields.ops._pattern, including first-index ties.
        instances = np.argmin(np.asarray(source(instance_points)), axis=-1)
        selected = np.asarray(instance_points)[np.arange(len(rows)), instances]
        child_ids, child_paths = nearest_occurrence(
            document, selected, root_id=node.inputs[0].id)
        result[rows] = child_ids
        for local, row in enumerate(rows):
            paths[row] = [{"pattern_id": node_id, "index": int(instances[local])},
                          *child_paths[local]]
    return result, paths


def validate_occurrence_path(path):
    """Validate an explicit path; absence is handled separately by callers."""
    if not isinstance(path, list):
        raise ValueError("occurrence_path must be an ordered list; omit it to select all copies")
    for entry in path:
        if (not isinstance(entry, dict) or set(entry) != {"pattern_id", "index"}
                or not isinstance(entry["pattern_id"], str) or not entry["pattern_id"]
                or isinstance(entry["index"], (bool, np.bool_))
                or not isinstance(entry["index"], (int, np.integer))
                or entry["index"] < 0):
            raise ValueError("each occurrence_path entry needs pattern_id and a nonnegative integer index")


def _check_occurrence(document, node_id, path, root_id):
    validate_occurrence_path(path)
    root = document.root_id if root_id is None else root_id
    seen = set()

    def reaches(current_id, depth):
        if (current_id, depth) in seen:
            return False
        seen.add((current_id, depth))
        node = document.get_node(current_id)
        if node.node_type in _PATTERN_TYPES:
            if depth == len(path) or path[depth]["pattern_id"] != current_id:
                return False
            node.validate()
            if path[depth]["index"] >= node.params["count"]:
                raise ValueError(f"Occurrence {path[depth]['index']} no longer exists in "
                                 f"{node.name} (count {node.params['count']}); pick a current "
                                 "occurrence or select all copies")
            return reaches(node.inputs[0].id, depth + 1)
        if not node.inputs:
            return node.id == node_id and depth == len(path)
        return any(reaches(child.id, depth) for child in node.inputs)

    if root is None or not reaches(root, 0):
        raise ValueError("occurrence_path does not reach this source in the requested shape; "
                         "pick a current occurrence or omit the path for all copies")


def provenance_mask(document, node_id: str, points, *, root_id=None,
                    occurrence_path=_ALL_OCCURRENCES) -> np.ndarray:
    """Boolean mask of the points whose nearest surface is `node_id`'s.

    Raises for an unknown id rather than returning an all-False mask: an
    empty selection and a mistyped node id look identical downstream, and a
    boundary condition that silently selects nothing produces an
    unconstrained solve rather than an error.
    """
    known = geometry_nodes(document, root_id=root_id)
    if node_id not in known:
        raise ValueError(
            f"no geometry node {node_id!r} in the active shape or requested branch; known ids are "
            f"{sorted(known)}. An unknown id would select nothing, and a "
            "boundary condition that selects nothing leaves the body "
            "unconstrained rather than failing."
        )
    if occurrence_path is not _ALL_OCCURRENCES:
        _check_occurrence(document, node_id, occurrence_path, root_id)
    ids, paths = nearest_occurrence(document, points, root_id=root_id)
    mask = ids == node_id
    if occurrence_path is not _ALL_OCCURRENCES:
        mask &= np.asarray([path == occurrence_path for path in paths], dtype=bool)
    return mask
