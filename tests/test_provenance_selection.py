"""Selecting a region by the feature that produced it, not by vertex index.

The README says provenance was built in at M0 "for face-picking and
boundary-condition region selection", and it has never been used for either.
This is the mechanism: for each point, which feature node's surface is
nearest.

The property that makes it worth having is that it survives remeshing. An
`indices` selection names vertices in one particular tetrahedralisation; edit
any parameter and the mesh is rebuilt with different vertices in different
places, so the same indices name a different part of the part — or nothing at
all. `boundary.py` already warns about that; this is the alternative it warns
you to want.
"""

import numpy as np
import pytest

from softcad.sim.tetmesh import tetrahedralize
from softcad.tree import Document
from softcad.tree.nodes import BoxNode, SmoothUnionNode
from softcad.tree.provenance import geometry_nodes, nearest_source, provenance_mask


def _two_box_document(b_width=20.0):
    """Two overlapping boxes joined by a blend — one connected body.

    Overlapping on purpose: disjoint boxes are two bodies and
    `tetrahedralize`'s debris removal keeps only the larger, so half the
    part would silently not be meshed and every selection below would be
    measuring one box.
    """
    doc = Document()
    a = doc.add(BoxNode(params={"size": [20, 20, 20], "center": [-8, 0, 0]}), set_root=False)
    b = doc.add(BoxNode(params={"size": [b_width, 20, 20], "center": [8, 0, 0]}), set_root=False)
    doc.add(SmoothUnionNode(params={"k": 2.0},
                            inputs=[doc.get_node(a), doc.get_node(b)]))
    return doc, a, b


def test_only_leaf_geometry_nodes_are_candidates():
    """A composite restates the whole shape and would win everywhere.

    `SmoothUnion` compiles to the combined surface, so its distance is ~0 at
    every point on it. Included as a candidate it competes with its own
    operands and the winner falls out of tie-breaking rather than geometry —
    measured before the restriction as all 216 vertices going to one operand
    and none to the other.
    """
    doc, a, b = _two_box_document()
    candidates = geometry_nodes(doc)
    assert set(candidates) == {a, b}, "the composite is still a candidate"
    assert len(doc.node_ids) == 3


def test_each_point_resolves_to_the_box_it_is_actually_in():
    doc, a, b = _two_box_document()
    vertices = tetrahedralize(doc.compile(), resolution=14).vertices

    in_a = provenance_mask(doc, a, vertices)
    in_b = provenance_mask(doc, b, vertices)

    # every point belongs to exactly one feature
    assert (in_a ^ in_b).all()
    assert in_a.sum() > 0 and in_b.sum() > 0

    # and to the right one: box A is centred at -8, box B at +8
    assert vertices[in_a][:, 0].mean() < -5
    assert vertices[in_b][:, 0].mean() > +5


def test_a_provenance_selection_survives_a_parameter_change_and_remesh():
    """The whole reason to prefer this over `indices`.

    Widening one box changes the mesh — a different vertex count in different
    places. The provenance selection is re-evaluated against whatever mesh
    exists and still lands on the same feature; the index selection from the
    old mesh no longer refers to anything meaningful.
    """
    doc, a, _ = _two_box_document()
    before = tetrahedralize(doc.compile(), resolution=14).vertices
    old_indices = np.flatnonzero(provenance_mask(doc, a, before))

    wider, wider_a, _ = _two_box_document(b_width=34.0)
    after = tetrahedralize(wider.compile(), resolution=14).vertices
    assert len(after) != len(before), "the mesh did not change, so nothing is tested"

    still_a = provenance_mask(wider, wider_a, after)
    assert still_a.sum() > 0
    assert after[still_a][:, 0].mean() < -5, "the selection drifted off its feature"

    # the index-based alternative is now meaningless. Reusing the old indices
    # on the new mesh — the ones still in range — no longer picks out box A:
    # they name whatever vertex happens to sit at that position now.
    reusable = old_indices[old_indices < len(after)]
    assert len(reusable) > 0, "nothing to compare, so the contrast is untested"
    stale = np.zeros(len(after), dtype=bool)
    stale[reusable] = True
    # the provenance selection and the stale index selection disagree, and
    # the stale one has drifted off the feature it was taken from
    assert not np.array_equal(stale, still_a)
    assert after[stale][:, 0].mean() > after[still_a][:, 0].mean() + 1.0


def test_an_unknown_node_id_raises_rather_than_selecting_nothing():
    """An empty selection and a mistyped id look identical downstream.

    A boundary condition that selects nothing does not fail — it leaves the
    body unconstrained, and the solve then reports a rigid-body drift as
    deflection.
    """
    doc, a, _ = _two_box_document()
    points = np.zeros((4, 3))
    with pytest.raises(ValueError, match="no geometry node"):
        provenance_mask(doc, "not-a-node", points)


def test_nearest_source_labels_every_point():
    doc, a, b = _two_box_document()
    points = np.array([[-8.0, 0, 0], [8.0, 0, 0], [-17.0, 0, 0], [17.0, 0, 0]])
    labels = nearest_source(doc, points)
    assert list(labels) == [a, b, a, b]


# --- the selector kind, reached through a boundary condition ---

def _anchored_by_provenance(b_width=20.0):
    from softcad.tree.nodes import FixedSupportNode

    doc, a, b = _two_box_document(b_width)
    fix = FixedSupportNode(params={"selector_kind": "provenance",
                                   "selector_params": {"node_id": a}})
    fix.inputs = [doc.get_node(doc.root_id)]
    doc.add(fix)
    return doc, a


def test_a_provenance_support_anchors_the_feature_it_names():
    from softcad.sim.boundary import fixed_vertices

    doc, a = _anchored_by_provenance()
    mesh = tetrahedralize(doc.compile(), resolution=14)
    fixed = fixed_vertices(doc.boundary_conditions(), mesh.vertices)

    assert 0 < fixed.sum() < len(mesh.vertices), "all or nothing is not a region"
    assert mesh.vertices[fixed][:, 0].mean() < -5, "the support is not on box A"


def test_the_anchor_follows_the_feature_across_a_remesh():
    """The point of the kind, through the whole boundary-condition path.

    An `indices` support would name vertices of the old mesh; this one names
    a feature and is re-resolved, so it still holds the same box after the
    part is edited and rebuilt.
    """
    from softcad.sim.boundary import fixed_vertices

    doc, _ = _anchored_by_provenance()
    before = tetrahedralize(doc.compile(), resolution=14).vertices
    held_before = fixed_vertices(doc.boundary_conditions(), before)

    wider, _ = _anchored_by_provenance(b_width=34.0)
    after = tetrahedralize(wider.compile(), resolution=14).vertices
    assert len(after) != len(before)

    held_after = fixed_vertices(wider.boundary_conditions(), after)
    assert held_after.sum() > 0
    assert after[held_after][:, 0].mean() < -5
    # both anchor the same feature even though neither the vertex count nor
    # the selected count matches
    assert held_before.sum() != held_after.sum()


def test_an_unresolved_provenance_selector_raises_rather_than_selecting_nothing():
    """The failure it prevents is silent.

    A boundary condition that selects nothing does not error — the body is
    simply unconstrained, and the solve then reports rigid-body drift as
    deflection. So a selector that cannot be resolved has to say so.
    """
    from softcad.sim.boundary import Selector

    bare = Selector("provenance", {"node_id": "whatever"})
    with pytest.raises(ValueError, match="needs the document"):
        bare.mask(np.zeros((3, 3)))


def test_the_selector_round_trips_without_its_context():
    """`context` is runtime-only and must not reach the saved document.

    The node params are what persist; the document reference is re-attached
    when the boundary condition is rebuilt, which is what lets a saved
    project resolve against whatever the tree looks like on reload.
    """
    doc, a = _anchored_by_provenance()
    text = doc.to_json()
    assert "context" not in text

    reloaded = Document.from_json(text)
    condition = reloaded.boundary_conditions()[0]
    assert condition.selector.kind == "provenance"
    assert condition.selector.params["node_id"] == a
    assert condition.selector.context is reloaded, "the context was not re-attached"


def test_other_selector_kinds_still_work_without_a_document():
    """Only provenance needs the context; everything else is points-only."""
    from softcad.sim.boundary import Selector

    points = np.array([[0.0, 0, 0], [0.0, 0, 10.0]])
    assert Selector("all").mask(points).all()
    assert list(Selector("half_space", {"axis": "z", "value": 5.0,
                                        "side": "below"}).mask(points)) == [True, False]
