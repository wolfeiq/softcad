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
    fields = geometry_nodes(document, root_id=root_id)
    points = np.asarray(points, dtype=np.float64)
    if not fields:
        return np.empty(len(points), dtype=object)

    ids = list(fields)
    phi = np.stack(
        [np.asarray(fields[node_id](points), dtype=np.float64) for node_id in ids],
        axis=-1,
    )
    inside_any = (phi < 0).any(axis=-1)
    # deepest inside where the point is inside something, nearest surface
    # otherwise; `phi` is already signed, so argmin gives the former directly
    winners = np.where(inside_any, np.argmin(phi, axis=-1),
                       np.argmin(np.abs(phi), axis=-1))
    return np.asarray([ids[i] for i in winners], dtype=object)


def provenance_mask(document, node_id: str, points, *, root_id=None) -> np.ndarray:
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
    return nearest_source(document, points, root_id=root_id) == node_id
