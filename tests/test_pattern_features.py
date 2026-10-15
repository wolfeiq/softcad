"""Small independent pattern/occurrence oracles; no meshing or solves."""

import json

import jax
import numpy as np
import pytest

from softcad.tree import Document
from softcad.tree.nodes import (
    BooleanNode, BoxNode, CircularPatternNode, FixedSupportNode, LinearPatternNode,
    MaterialAssignNode, MaterialGradientNode, PATTERN_WORK_LIMIT, RigidInclusionNode,
    ShellNode, SphereNode,
)
from softcad.tree.provenance import nearest_occurrence, nearest_source, provenance_mask


def sphere(document, **params):
    node = SphereNode(params={"radius": 1, "center": [10, 0, 0], **params})
    document.add(node)
    return node


def linear(document, source, **params):
    node = LinearPatternNode(inputs=[source], params={
        "count": 2, "direction": [1, 0, 0], "spacing": 10, **params})
    document.add(node)
    return node


def circular(document, source, **params):
    node = CircularPatternNode(inputs=[source], params={
        "count": 4, "center": [0, 0, 0], "axis": "z", **params})
    document.add(node)
    return node


def entry(node, index):
    return {"pattern_id": node.id, "index": index}


@pytest.mark.parametrize("spacing", [-5, 0, 5])
def test_linear_positions_normalize_direction_and_keep_signed_or_zero_spacing(spacing):
    doc = Document()
    source = sphere(doc, center=[10, 2, 0])
    pattern = linear(doc, source, direction=[3, 0, 0], spacing=spacing, count=3)
    centers = np.array([[10 + i * spacing, 2, 0] for i in range(3)])
    np.testing.assert_allclose(doc.compile()(centers), -1, atol=1e-6)
    ids, paths = nearest_occurrence(doc, centers)
    assert ids.tolist() == [source.id] * 3
    assert paths == [[entry(pattern, i if spacing else 0)] for i in range(3)]
    assert float(doc.compile()([10 + 3 * abs(spacing) + 2, 2, 0])) > 0


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_circular_positions_about_nonzero_center_use_existing_axis_convention(axis):
    doc = Document()
    center = np.array([2., 3., 4.])
    i0, i1 = [i for i in range(3) if i != "xyz".index(axis)]
    source_center = center.copy()
    source_center[i0] += 10
    source = sphere(doc, center=source_center.tolist())
    pattern = circular(doc, source, center=center.tolist(), axis=axis)
    points = np.tile(center, (4, 1))
    points[:, i0] += [10, 0, -10, 0]
    points[:, i1] += [0, 10, 0, -10]
    np.testing.assert_allclose(doc.compile()(points), -1, atol=3e-6)
    ids, paths = nearest_occurrence(doc, points)
    assert ids.tolist() == [source.id] * 4
    assert paths == [[entry(pattern, i)] for i in range(4)]


def test_subtractive_whole_source_selects_real_copy_before_any_leaf_or_material():
    doc = Document()
    outer = sphere(doc, radius=5, center=[0, 0, 0])
    cavity = sphere(doc, radius=2, center=[0, 0, 0])
    difference = BooleanNode(params={"op": "subtract"}, inputs=[outer, cavity])
    doc.add(difference)
    graded = MaterialGradientNode(inputs=[difference], params={
        "from_preset": "ecoflex_00_30", "to_preset": "dragon_skin_10",
        "axis": "x", "start": -5, "end": 5, "mixing": "reuss"})
    doc.add(graded)
    pattern = linear(doc, graded, spacing=4)
    # Copy0 has phi +2 in its void; copy1 at local x=-4 has phi -1.
    # Globally choosing the deepest copied leaf would wrongly pick copy0.
    point = [[0, 0, 0]]
    assert float(doc.compile()(point)[0]) == pytest.approx(-1)
    ids, paths = nearest_occurrence(doc, point)
    assert ids.tolist() == [outer.id]
    assert paths == [[entry(pattern, 1)]]
    np.testing.assert_allclose(doc.compile().material.weights(point),
                               doc.compile(graded.id).material.weights([[-4, 0, 0]]))


def test_overlapping_copies_use_first_index_ties_for_both_pick_and_material():
    doc = Document()
    source = sphere(doc, radius=5, center=[0, 0, 0])
    graded = MaterialGradientNode(inputs=[source], params={
        "from_preset": "ecoflex_00_30", "to_preset": "dragon_skin_10",
        "axis": "x", "start": -5, "end": 5, "mixing": "reuss"})
    doc.add(graded)
    pattern = linear(doc, graded, spacing=4)
    point = [[2, 0, 0]]
    assert nearest_occurrence(doc, point)[1] == [[entry(pattern, 0)]]
    np.testing.assert_allclose(doc.compile().material.weights(point),
                               doc.compile(graded.id).material.weights(point))
    assert not np.allclose(doc.compile().material.weights(point),
                           doc.compile(graded.id).material.weights([[-2, 0, 0]]))


def test_occurrence_rounds_each_input_frame_like_geometry_even_when_jax_x64_is_enabled():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        doc = Document()
        source = sphere(doc, radius=.6, center=[0, 0, 0])
        graded = MaterialGradientNode(inputs=[source], params={
            "from_preset": "ecoflex_00_30", "to_preset": "dragon_skin_10",
            "axis": "x", "start": -1, "end": 1, "mixing": "reuss"})
        doc.add(graded)
        pattern = linear(doc, graded, spacing=1)
        # The Field rounds x to0.5 before subtraction, making an exact tie.
        point = np.array([[.50000002, 0, 0]], dtype=np.float64)
        assert nearest_occurrence(doc, point)[1] == [[entry(pattern, 0)]]
        np.testing.assert_allclose(doc.compile().material.weights(point),
                                   doc.compile(graded.id).material.weights([[.5, 0, 0]]))
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_nested_paths_are_outer_first_and_omission_differs_from_empty_path():
    doc = Document()
    source = sphere(doc)
    inner = linear(doc, source)
    outer = circular(doc, inner)
    points = [[10, 0, 0], [20, 0, 0], [0, 10, 0], [0, 20, 0]]
    expected = [[entry(outer, o), entry(inner, i)] for o in (0, 1) for i in (0, 1)]
    ids, paths = nearest_occurrence(doc, points)
    assert ids.tolist() == [source.id] * 4
    assert paths == expected
    assert provenance_mask(doc, source.id, points).tolist() == [True] * 4
    assert provenance_mask(doc, source.id, points, occurrence_path=expected[3]).tolist() == [False, False, False, True]
    for path in ([], expected[3][::-1], expected[3][:-1]):
        with pytest.raises(ValueError, match="does not reach"):
            provenance_mask(doc, source.id, points, occurrence_path=path)
    doc.set_param(inner.id, "count", 1)
    with pytest.raises(ValueError, match="no longer exists"):
        provenance_mask(doc, source.id, points, occurrence_path=expected[3])


def test_shared_source_can_have_two_paths_and_an_unpatterned_occurrence():
    doc = Document()
    source = sphere(doc)
    translated = linear(doc, source)
    rotated = circular(doc, source)
    both = BooleanNode(params={"op": "union"}, inputs=[translated, rotated])
    doc.add(both)
    points = [[20, 0, 0], [0, 10, 0]]
    ids, paths = nearest_occurrence(doc, points)
    assert ids.tolist() == [source.id] * 2
    assert paths == [[entry(translated, 1)], [entry(rotated, 1)]]
    union = BooleanNode(params={"op": "union"}, inputs=[both, source])
    doc.add(union)
    ids, paths = nearest_occurrence(doc, [[10, 0, 0]])
    assert ids.tolist() == [source.id] and paths == [[]]
    assert provenance_mask(doc, source.id, [[10, 0, 0]], occurrence_path=[]).tolist() == [True]


def test_pattern_frontier_can_share_a_shape_with_ordinary_and_inactive_leaves():
    doc = Document()
    source = sphere(doc)
    pattern = linear(doc, source)
    other = sphere(doc, radius=2, center=[0, 5, 0])
    union = BooleanNode(params={"op": "union"}, inputs=[pattern, other])
    doc.add(union)
    inactive = SphereNode(params={"radius": 100})
    doc.add(inactive, set_root=False)
    ids, paths = nearest_occurrence(doc, [[20, 0, 0], [0, 5, 0]])
    assert ids.tolist() == [source.id, other.id]
    assert paths == [[entry(pattern, 1)], []]
    with pytest.raises(ValueError, match="no geometry node"):
        provenance_mask(doc, inactive.id, [[20, 0, 0]])


def test_nonpattern_policy_still_uses_global_leaves_containment_then_nearest():
    doc = Document()
    a = BoxNode(params={"size": [20, 20, 20]})
    b = BoxNode(params={"size": [20, 20, 20], "center": [4, 0, 0]})
    for node in (a, b):
        doc.add(node)
    doc.add(BooleanNode(params={"op": "union"}, inputs=[a, b]))
    points = [[0, 0, 0], [4, 0, 0], [2, 0, 0], [16, 0, 0]]
    assert nearest_source(doc, points).tolist() == [a.id, b.id, a.id, b.id]
    assert nearest_occurrence(doc, points)[1] == [[], [], [], []]


@pytest.mark.parametrize("path", [None, {}, "all", [{"index": 0}],
    [{"pattern_id": "p"}], [{"pattern_id": "p", "index": True}],
    [{"pattern_id": "p", "index": 1.5}], [{"pattern_id": "p", "index": -1}],
    [{"pattern_id": "p", "index": 0, "extra": 1}]])
def test_malformed_occurrence_paths_refuse_before_a_silent_empty_mask(path):
    doc = Document()
    source = sphere(doc)
    linear(doc, source)
    with pytest.raises(ValueError, match="occurrence_path"):
        provenance_mask(doc, source.id, [[10, 0, 0]], occurrence_path=path)
    before = doc.to_json()
    with pytest.raises(ValueError, match="occurrence_path"):
        doc.add(FixedSupportNode(inputs=[doc.get_node(doc.root_id)], params={
            "selector_kind": "provenance", "selector_params": {
                "node_id": source.id, "occurrence_path": path}}))
    assert doc.to_json() == before


@pytest.mark.parametrize("node_type", [LinearPatternNode, CircularPatternNode])
@pytest.mark.parametrize("typed", ["support", "inclusion"])
def test_patterns_refuse_typed_metadata_even_behind_passthrough_nodes(node_type, typed):
    doc = Document()
    source = sphere(doc)
    if typed == "support":
        attached = FixedSupportNode(inputs=[source])
    else:
        insert = sphere(doc, radius=.2)
        attached = RigidInclusionNode(inputs=[source, insert], params={"preset": "pla"})
    doc.add(attached)
    wrapper = MaterialAssignNode(inputs=[attached], params={"preset": "ecoflex_00_30"})
    doc.add(wrapper)
    params = ({"count": 2, "direction": [1, 0, 0], "spacing": 10}
              if node_type is LinearPatternNode else {"count": 4, "center": [0, 0, 0], "axis": "z"})
    pattern = node_type(inputs=[wrapper], params=params)
    before = doc.to_json()
    with pytest.raises(ValueError, match="metadata"):
        doc.add(pattern)
    assert doc.to_json() == before
    with pytest.raises(ValueError, match="metadata"):
        pattern.compile([])


def test_support_after_pattern_resolves_its_branch_and_roundtrips_exact_path():
    doc = Document()
    source = sphere(doc)
    pattern = linear(doc, source)
    support = FixedSupportNode(inputs=[pattern], params={"selector_kind": "provenance",
        "selector_params": {"node_id": source.id, "occurrence_path": [entry(pattern, 1)]}})
    doc.add(support)
    selector = doc.boundary_conditions()[0].selector
    assert selector.mask([[10, 0, 0], [20, 0, 0]]).tolist() == [False, True]
    restored = Document.from_json(doc.to_json())
    assert restored.to_json() == doc.to_json()
    sphere(doc, radius=100)
    assert selector.mask([[10, 0, 0], [20, 0, 0]]).tolist() == [False, True]
    assert doc.boundary_conditions(support.id)[0].selector.mask([[20, 0, 0]]).tolist() == [True]


def test_pattern_budget_is_checked_before_inner_edit_or_reload_and_counts_shared_edges():
    doc = Document()
    source = sphere(doc)
    inner = linear(doc, source, count=8)
    outer = circular(doc, inner, count=8)
    before = doc.to_json()
    with pytest.raises(ValueError, match="interactive budget"):
        doc.set_param(inner.id, "count", 9)
    assert doc.to_json() == before
    raw = json.loads(before)
    next(node for node in raw["nodes"] if node["id"] == inner.id)["params"]["count"] = 9
    with pytest.raises(ValueError, match="interactive budget"):
        Document.from_json(json.dumps(raw))
    # Same source reached twice costs twice; it is evaluated on both edges.
    doubled = BooleanNode(inputs=[source, source], params={"op": "union"})
    doc.add(doubled)
    linear(doc, doubled, count=PATTERN_WORK_LIMIT // 2)
    with pytest.raises(ValueError, match="interactive budget"):
        linear(doc, doubled, count=PATTERN_WORK_LIMIT // 2 + 1)
    # Direct mutation also fails before a count-dependent JAX allocation.
    inner.params["count"] = 10 ** 9
    with pytest.raises(ValueError, match="interactive budget"):
        outer.compile([])


def test_plain_composite_cannot_bypass_pattern_budget_but_unused_nonpattern_graph_stays_available():
    doc = Document()
    source = sphere(doc)
    first = linear(doc, source, count=32)
    second = circular(doc, source, count=32)
    combined = BooleanNode(inputs=[first, second], params={"op": "union"})
    doc.add(combined)
    before = doc.to_json()
    with pytest.raises(ValueError, match="interactive budget"):
        doc.set_param(first.id, "count", 33)
    assert doc.to_json() == before
    with pytest.raises(ValueError, match="interactive budget"):
        doc.add(BooleanNode(inputs=[combined, source], params={"op": "union"}))
    assert doc.to_json() == before
    # A repeated DAG edge represents repeated kernel evaluation, even without
    # unique new leaves. Pure non-pattern authoring retains its prior policy.
    large = source
    for _ in range(7):
        large = BooleanNode(inputs=[large, large], params={"op": "union"})
        doc.add(large)
    assert doc.root_id == large.id
    doc.set_param(source.id, "radius", 2)
    assert source.params["radius"] == 2


@pytest.mark.parametrize("node_type", [LinearPatternNode, CircularPatternNode])
@pytest.mark.parametrize("arity", [0, 2])
def test_pattern_arity_rejected_before_mutation(node_type, arity):
    doc = Document()
    source = sphere(doc)
    params = ({"count": 2, "direction": [1, 0, 0], "spacing": 10}
              if node_type is LinearPatternNode else {"count": 4, "center": [0, 0, 0], "axis": "z"})
    before = doc.to_json()
    with pytest.raises(ValueError, match="exactly one"):
        doc.add(node_type(inputs=[source] * arity, params=params))
    assert doc.to_json() == before


@pytest.mark.parametrize("key,value", [("direction", [1e300, 0, 0]),
    ("direction", [1e-300, 0, 0]), ("direction", [False, 1, 0]),
    ("spacing", 1e300), ("spacing", 1e-300), ("spacing", True),
    ("spacing", 2e38), ("count", 1e9), ("count", False)])
def test_authored_linear_numeric_refusals_are_prepublication(key, value):
    doc = Document()
    source = sphere(doc)
    pattern = linear(doc, source, count=3)
    before = doc.to_json()
    with pytest.raises(ValueError):
        doc.set_param(pattern.id, key, value)
    assert doc.to_json() == before


def test_authoring_accepts_numeric_and_budget_boundaries_without_allocating_preview():
    source = SphereNode(params={"radius": 1})
    limits = np.finfo(np.float32)
    tiny, maximum = float(limits.tiny), float(limits.max)
    for spacing in (0., tiny, -tiny, maximum, -maximum):
        LinearPatternNode(inputs=[source], params={
            "direction": [maximum, tiny, 0], "spacing": spacing, "count": 2}).validate()
    LinearPatternNode(inputs=[source], params={
        "direction": [tiny, 0, 0], "spacing": 0, "count": PATTERN_WORK_LIMIT}).validate()
    CircularPatternNode(inputs=[source], params={
        "center": [maximum, -maximum, tiny], "axis": "y", "count": PATTERN_WORK_LIMIT}).validate()
    for value in (np.nextafter(tiny, 0), np.nextafter(maximum, np.inf)):
        with pytest.raises(ValueError, match="float32"):
            CircularPatternNode(inputs=[source], params={
                "center": [value, 0, 0], "axis": "z", "count": 2}).validate()


def test_pattern_drops_hydrostatic_model_and_recompiles_downstream_without_touching_unrelated_cache():
    doc = Document()
    source = BoxNode(params={"size": [2, 2, 2], "center": [10, 0, 0]})
    doc.add(source)
    pattern = linear(doc, source)
    wall = ShellNode(inputs=[pattern], params={"thickness": .2})
    doc.add(wall)
    unrelated = BoxNode(params={"size": [1, 1, 1]})
    doc.add(unrelated, set_root=False)
    cached = doc.compile(unrelated.id)
    previous = doc.compile()
    assert doc.compile(source.id).hydrostatic_model is not None
    assert doc.compile(pattern.id).hydrostatic_model is None
    doc.set_param(pattern.id, "spacing", 20)
    assert doc.compile() is not previous
    assert float(doc.compile()([31.1, 0, 0])) == pytest.approx(0, abs=2e-6)
    assert doc.compile(unrelated.id) is cached
