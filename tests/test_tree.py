import jax.numpy as jnp

from softcad.tree import Document
from softcad.tree.nodes import BoxNode, SketchExtrudeNode, SmoothUnionNode


def _build_finger_document():
    doc = Document()
    base = doc.add(BoxNode(params={"size": (20, 10, 8)}), set_root=False)
    tip = doc.add(
        SketchExtrudeNode(
            params={
                "sketch": {"kind": "rectangle", "width": 20, "height": 10},
                "distance": 40,
                "taper_angle": 15,
            }
        ),
        set_root=False,
    )
    doc.add(SmoothUnionNode(params={"k": 3.0}, inputs=[doc._nodes[base], doc._nodes[tip]]))
    return doc


def test_document_compiles_to_a_field_matching_the_functional_api():
    import softcad as sc

    doc = _build_finger_document()
    field = doc.compile()

    ref = sc.smooth_union(
        sc.box((20, 10, 8)),
        sc.Sketch.rectangle(20, 10).extrude(distance=40, taper_angle=15),
        k=3.0,
    )
    p = jnp.array([0.0, 0.0, 1.0])
    assert abs(float(field(p)) - float(ref(p))) < 1e-4
    assert field.provenance is not None


def test_document_round_trips_through_json():
    doc = _build_finger_document()
    reloaded = Document.from_json(doc.to_json())
    p = jnp.array([0.0, 0.0, 1.0])
    assert abs(float(doc.compile()(p)) - float(reloaded.compile()(p))) < 1e-4


def test_set_param_marks_downstream_dirty_and_changes_result():
    doc = _build_finger_document()
    p = jnp.array([0.0, 0.0, 1.0])
    before = float(doc.compile()(p))

    root_id = doc._root_id
    doc.set_param(root_id, "k", 0.1)
    after = float(doc.compile()(p))
    assert before != after
