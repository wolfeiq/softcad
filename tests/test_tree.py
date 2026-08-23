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


# --- geometry nodes that make "draw a part from scratch" possible ---------
#
# The kernel could always extrude, revolve, loft and sweep. The feature tree
# exposed only SketchExtrude, so none of it was reachable from a document or
# from the UI, and a part had to be assembled from boxes and spheres or
# picked off the template shelf. These pin the nodes that close that gap.
#
# Volume against the closed form is the check, because it catches the errors
# a "does it produce a mesh" test does not: an axis mix-up, a radius used as
# a diameter, a profile revolved through the wrong angle. Euler number is the
# sharper half — it distinguishes a ring from a disc, which volume alone
# cannot.

import math

import pytest

from softcad.mesh.marching_cubes import marching_cubes
from softcad.tree.document import Document
from softcad.tree.nodes import NODE_TYPES


def _meshed(node_type, params, resolution=48):
    doc = Document()
    doc.add(NODE_TYPES[node_type](name=node_type.lower(), params=params))
    return marching_cubes(doc.compile(), resolution=(resolution,) * 3)


@pytest.mark.parametrize(
    "node_type,params,volume,euler",
    [
        ("Cylinder", {"radius": 10.0, "height": 30.0}, math.pi * 100 * 30, 2),
        ("Cone", {"radius": 10.0, "height": 25.0}, math.pi * 100 * 25 / 3, 2),
        # genus 1: the hole is the whole point, and a solid blob of the same
        # volume would pass a volume-only check
        ("Torus", {"major_radius": 15.0, "minor_radius": 5.0},
         2 * math.pi ** 2 * 15 * 25, 0),
    ],
)
def test_primitive_nodes_match_closed_form_volume(node_type, params, volume, euler):
    mesh = _meshed(node_type, params)
    assert mesh.is_watertight
    assert mesh.euler_number == euler
    assert mesh.volume == pytest.approx(volume, rel=0.01)


def test_revolve_node_makes_a_ring_not_a_disc():
    """A rectangle 8 wide centred at radius 12, spun about z: an annulus from
    r=8 to r=16, 30 tall. If the profile's first coordinate were treated as
    an offset rather than a radius the result would be a solid cylinder of
    similar volume — hence the genus check."""
    mesh = _meshed("Revolve", {
        "sketch": {"kind": "rectangle", "width": 8.0, "height": 30.0, "center": [12.0, 0.0]}
    })
    assert mesh.is_watertight
    assert mesh.euler_number == 0                      # it has a hole through it
    expected = math.pi * (16.0 ** 2 - 8.0 ** 2) * 30.0
    assert mesh.volume == pytest.approx(expected, rel=0.01)


def test_loft_node_blends_between_two_profiles():
    """Circle at one end, square at the other. The volume must land between
    the two prisms it interpolates — a loft that silently used one profile
    for both ends would still be watertight and still look plausible."""
    r, side, distance = 12.0, 10.0, 30.0
    mesh = _meshed("Loft", {
        "sketch_a": {"kind": "circle", "radius": r},
        "sketch_b": {"kind": "rectangle", "width": side, "height": side},
        "distance": distance,
    })
    assert mesh.is_watertight
    circle_prism = math.pi * r ** 2 * distance
    square_prism = side ** 2 * distance
    assert min(circle_prism, square_prism) < mesh.volume < max(circle_prism, square_prism)


def test_sweep_node_follows_its_path():
    """A 4mm-radius profile round an L-shaped path, from (-20,0,0) to
    (0,20,0) via the origin.

    The sweep is *capped* at the path endpoints rather than extended by the
    profile radius: the cross-section extends perpendicular to the path, so
    the solid starts flat at x=-20 and ends flat at y=+20, reaching only
    +-4mm sideways. Worth pinning, because "does it reach past the end"
    is exactly the ambiguity that makes a supply channel either break
    through a wall or stop short of one.
    """
    mesh = _meshed("Sweep", {
        "sketch": {"kind": "circle", "radius": 4.0},
        "path": [[-20, 0, 0], [0, 0, 0], [0, 20, 0]],
        "blend": 2.0,
    })
    assert mesh.is_watertight
    lo, hi = mesh.bounds
    assert lo[0] == pytest.approx(-20.0, abs=0.5)      # flat cap at the start
    assert hi[1] == pytest.approx(+20.0, abs=0.5)      # flat cap at the end
    assert hi[0] == pytest.approx(+4.0, abs=0.6)       # profile radius, sideways
    assert lo[1] == pytest.approx(-4.0, abs=0.6)
