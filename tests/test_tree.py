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


# --- Contact and SelfContact as feature-tree nodes (instructions_mary.md P0) ---

FLOOR_Z = -6.0


def _chain(doc, node):
    """Boundary-condition nodes take the previous node as input; that is how
    `Document.boundary_conditions()` finds them, walking upstream from root."""
    node.inputs = [doc.get_node(doc.root_id)]
    doc.add(node)
    return doc


def _floor_document(with_obstacle: bool, with_self_contact: bool = False):
    from softcad.tree.nodes import (BoxNode, FixedSupportNode, GravityNode,
                                    ObstacleContactNode, SelfContactNode)

    doc = Document()
    doc.add(BoxNode(params={"size": (40, 10, 6), "center": (0, 0, 0)}))
    _chain(doc, FixedSupportNode(params={
        "selector_kind": "box",
        "selector_params": {"lo": [-21, -6, -4], "hi": [-14, 6, 4]}}))
    _chain(doc, GravityNode(params={"magnitude": 9.81}))
    if with_obstacle:
        _chain(doc, ObstacleContactNode(params={
            "obstacle": {"kind": "plane", "point": [0, 0, FLOOR_Z],
                         "normal": [0, 0, 1]},
            "friction": 0.5}))
    if with_self_contact:
        _chain(doc, SelfContactNode(params={"thickness": 1.5,
                                            "exclude_rings": 3}))
    return doc


def test_contact_nodes_round_trip_through_project_json():
    """Both contact kinds survive save/reload as the right dataclasses.

    The obstacle is described by parameters rather than held as a second tree
    input, so it needs no new serialization rules — but that only works if the
    field is genuinely rebuilt on load, which the sign check confirms.
    """
    import numpy as np

    from softcad.sim.boundary import Contact, SelfContact

    doc = _floor_document(with_obstacle=True, with_self_contact=True)
    back = Document.from_json(doc.to_json())
    bcs = back.boundary_conditions()

    contacts = [b for b in bcs if isinstance(b, Contact)]
    selfs = [b for b in bcs if isinstance(b, SelfContact)]
    assert len(contacts) == 1 and len(selfs) == 1
    assert contacts[0].friction == 0.5
    assert selfs[0].thickness == 1.5 and selfs[0].exclude_rings == 3

    # the obstacle field is reconstructed, not merely stored: negative inside
    phi = np.asarray(contacts[0].obstacle(
        np.array([[0.0, 0.0, FLOOR_Z - 5.0], [0.0, 0.0, FLOOR_Z + 5.0]])))
    assert phi[0] < 0 < phi[1]


def test_obstacle_kinds_all_decode_with_the_right_sign():
    import numpy as np

    from softcad.tree.nodes import _obstacle_from_params

    inside_outside = {
        ("plane",): ({"kind": "plane", "point": [0, 0, 0], "normal": [0, 0, 1]},
                     [0, 0, -3.0], [0, 0, 3.0]),
        ("sphere",): ({"kind": "sphere", "radius": 5.0}, [0, 0, 0], [0, 0, 9.0]),
        ("box",): ({"kind": "box", "size": [10, 10, 10]}, [0, 0, 0], [0, 0, 9.0]),
    }
    for key, (params, inside, outside) in inside_outside.items():
        field = _obstacle_from_params(params)
        phi = np.asarray(field(np.array([inside, outside], dtype=float)))
        assert phi[0] < 0, key       # negative inside, as Contact expects
        assert phi[1] > 0, key

    with pytest.raises(ValueError, match="unknown obstacle kind"):
        _obstacle_from_params({"kind": "teapot"})


@pytest.mark.solve
def test_an_obstacle_node_actually_holds_the_part_up():
    """The invariance, with the control that makes it mean something.

    Serialization can pass while the feature does nothing, so this solves the
    same document twice — once with the floor, once without. Without it the
    part must fall through, or the test would be passing because nothing
    moved rather than because contact worked.
    """
    import warnings

    from softcad.sim import solve as solve_field

    lowest = {}
    for with_obstacle in (True, False):
        doc = _floor_document(with_obstacle)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, result = solve_field(doc.compile(), doc.boundary_conditions(),
                                    resolution=14, quality="preview")
        z = result.positions[:, 2]
        lowest[with_obstacle] = z.min()
        below = int((z < FLOOR_Z - 0.5).sum())
        if with_obstacle:
            assert below == 0, f"{below} nodes passed through the floor"
        else:
            assert below > 0, "control failed: the part never reached the floor"

    # the floor is doing the work, not gravity being too weak to matter
    assert lowest[True] > lowest[False] + 2.0
    assert lowest[True] == pytest.approx(FLOOR_Z, abs=0.5)


def test_contact_forces_the_reference_backend():
    """Adding contact silently drops the solve off the fast path.

    The XLA kernel has no contact term, so the solver switches to numpy
    rather than returning a smooth solve of the part passing through the
    obstacle. Pinned here because any UI exposing these nodes has to report
    it — an unexplained slowdown reads as the tool getting worse.
    """
    from softcad.sim.boundary import Contact
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver
    from softcad.fields import primitives

    doc = _floor_document(with_obstacle=True)
    mesh = tetrahedralize(doc.compile(), resolution=10)
    bcs = doc.boundary_conditions()
    assert any(isinstance(b, Contact) for b in bcs)

    with_contact = XPBDSolver(mesh, bcs, backend="jax")
    assert with_contact.backend == "numpy"

    without = XPBDSolver(mesh, [b for b in bcs if not isinstance(b, Contact)],
                         backend="jax")
    assert without.backend == "jax"


def test_every_node_type_the_frontend_adds_exists_in_the_kernel():
    """The UI names node types as strings; the kernel resolves them in a dict.

    Nothing checks that those agree. A typo builds cleanly, ships, and fails
    only when a user clicks the button — which is this project's whole failure
    mode: it renders beautifully and means nothing. This is the cheapest
    place to catch it, and it covers every node type rather than the two that
    prompted it.
    """
    import re
    from pathlib import Path

    from softcad.tree.nodes import NODE_TYPES

    toolbar = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "Toolbar.tsx"
    if not toolbar.exists():                       # kernel-only checkouts
        pytest.skip("frontend not present")

    referenced = set(re.findall(r"addNode\(\s*'([A-Za-z]+)'", toolbar.read_text(encoding="utf-8")))
    assert referenced, "no addNode calls found — the parse is wrong, not the code"
    assert "ObstacleContact" in referenced and "SelfContact" in referenced
    unknown = sorted(referenced - set(NODE_TYPES))
    assert not unknown, f"Toolbar adds node types the kernel does not define: {unknown}"


def test_every_boundary_condition_type_has_a_param_editor():
    """A node you can add but cannot edit is only half-plumbed.

    `ParamPanel` dispatches on node type through a `FORMS` record; a boundary
    condition missing from it renders with no editor at all, which is how
    `polygon` ended up unreachable from the UI while the kernel accepted it.
    """
    import re
    from pathlib import Path

    from softcad.tree.nodes import BOUNDARY_CONDITION_TYPES

    panel = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "ParamPanel.tsx"
    if not panel.exists():
        pytest.skip("frontend not present")

    text = panel.read_text(encoding="utf-8")
    forms = text.split("const FORMS")[-1]
    editable = set(re.findall(r"^\s*([A-Za-z]+):\s*[A-Za-z]+Params,", forms, re.M))
    missing = [t for t in BOUNDARY_CONDITION_TYPES if t not in editable]
    assert not missing, f"boundary conditions with no ParamPanel editor: {missing}"


def test_the_viewport_draws_every_obstacle_kind_the_kernel_decodes():
    """A kind the kernel accepts and the viewport ignores is an invisible wall.

    That is the worst of the three failure shapes here: the part stops against
    something the user cannot see, which reads as a broken solve rather than
    as a missing renderer — and the solve is in fact correct.
    """
    import re
    from pathlib import Path

    from softcad.tree.nodes import OBSTACLE_KINDS

    viewport = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "Viewport.tsx"
    if not viewport.exists():
        pytest.skip("frontend not present")

    text = viewport.read_text(encoding="utf-8")
    match = re.search(r"OBSTACLE_KINDS_DRAWN = \[(.*?)\]", text, re.S)
    assert match, "Viewport no longer declares which obstacle kinds it draws"
    drawn = set(re.findall(r"'([a-z]+)'", match.group(1)))
    assert drawn, "the parse found no kinds — the test is broken, not the code"

    missing = sorted(set(OBSTACLE_KINDS) - drawn)
    assert not missing, f"kernel decodes obstacle kinds the viewport cannot draw: {missing}"
    extra = sorted(drawn - set(OBSTACLE_KINDS))
    assert not extra, f"viewport draws obstacle kinds the kernel rejects: {extra}"

    # the declared list has to match the dispatch, or it documents a lie
    body = text.split("function ObstacleView")[1].split("function Scene")[0]
    for kind in OBSTACLE_KINDS:
        assert f"'{kind}'" in body, f"{kind} declared drawn but absent from the dispatch"


def test_the_param_panel_offers_every_obstacle_kind_the_kernel_decodes():
    """A kind the kernel supports and the editor hides is unreachable —
    exactly how `polygon` ended up unusable from the UI (M-P2)."""
    import re
    from pathlib import Path

    from softcad.tree.nodes import OBSTACLE_KINDS

    panel = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "ParamPanel.tsx"
    if not panel.exists():
        pytest.skip("frontend not present")

    body = panel.read_text(encoding="utf-8").split("function ObstacleContactParams")[1]
    body = body.split("function SelfContactParams")[0]
    offered = set(re.findall(r'<option value="([a-z]+)"', body))
    missing = sorted(set(OBSTACLE_KINDS) - offered)
    assert not missing, f"obstacle kinds with no editor option: {missing}"


# --- polygon sketching (instructions_mary.md Part 7, A1) ---

SQUARE_10 = [[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]]


def _extruded_volume(field, lo, hi, n=64):
    """Occupancy volume on a regular grid — coarse, but closed-form comparable."""
    import numpy as np

    axes = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    cell = float(np.prod([(hi[i] - lo[i]) / (n - 1) for i in range(3)]))
    return float((np.asarray(field(pts)) < 0).sum() * cell)


@pytest.mark.solve
def test_a_drawn_square_extrudes_to_its_closed_form_volume():
    """The path the polygon editor drives, checked against L^2 * d.

    The editor's whole output is `{kind: 'polygon', points: [...]}`, so this
    is the kernel side of what a user draws. Winding is included because a
    click-editor produces either direction freely and the even-odd rule makes
    it irrelevant — measured identical, not assumed.
    """
    from softcad.sketch.profile import Sketch

    expected = 10.0 * 10.0 * 8.0
    for label, pts in (("ccw", SQUARE_10), ("cw", SQUARE_10[::-1])):
        field = Sketch.polygon(pts).extrude(distance=8.0)
        vol = _extruded_volume(field, (-12, -12, -2), (12, 12, 10))
        assert vol == pytest.approx(expected, rel=0.05), f"{label}: {vol}"


def test_degenerate_polygons_are_refused_rather_than_silently_empty():
    """Fewer than 3 points, collinear, or coincident: all empty solids before.

    Measured without the guard, extruding 8mm against a 10x10 square's 800
    mm^3: two points gave 2.3, one point 0.0, collinear 0.0, coincident 0.0 —
    and nothing raised. An empty solid meshes to nothing and solves to a
    confident zero, which is indistinguishable from a very stiff part.
    """
    from softcad.sketch.profile import MIN_SKETCH_AREA, Sketch

    assert MIN_SKETCH_AREA > 0
    for pts in ([], [[0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]]):
        with pytest.raises(ValueError, match="at least 3 points"):
            Sketch.polygon(pts)
    for pts in ([[-5.0, 0.0], [0.0, 0.0], [5.0, 0.0]],          # collinear
                [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]):          # coincident
        with pytest.raises(ValueError, match="MIN_SKETCH_AREA"):
            Sketch.polygon(pts)

    # the shapes the kernel builds itself must be unaffected
    assert Sketch.rectangle(10, 10).loops[0].shape == (4, 2)
    assert Sketch.circle(5).loops[0].shape == (64, 2)
    assert Sketch.polygon(SQUARE_10).loops[0].shape == (4, 2)


def test_a_self_intersecting_polygon_warns_and_is_not_mistaken_for_degenerate():
    """A bowtie's signed shoelace area is exactly zero, and it is not empty.

    Its lobes cancel, so an area-first guard would reject it as degenerate and
    never reach the warning that describes it. Measured, it extrudes to 0.46x
    a square's volume — a plausible solid of the wrong size, which is the
    failure worth warning about.
    """
    import warnings

    import numpy as np

    from softcad.sketch.profile import Sketch, _polygon_area

    bowtie = [[-5.0, -5.0], [5.0, 5.0], [5.0, -5.0], [-5.0, 5.0]]
    assert _polygon_area(np.array(bowtie)) == pytest.approx(0.0, abs=1e-9)

    with pytest.warns(RuntimeWarning, match="self-intersecting"):
        sketch = Sketch.polygon(bowtie)
    assert sketch.loops[0].shape == (4, 2)      # accepted, not refused

    # and a simple loop must not trip it
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Sketch.polygon(SQUARE_10)


def test_the_polygon_editor_is_reachable_from_the_param_panel():
    """`polygon` was the one sketch kind the kernel accepted and the UI hid.

    M-P2 named it: "polygon has no editor at all, so the one kind that could
    hold a drawn profile is unreachable from the UI".
    """
    import re
    from pathlib import Path

    panel = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "ParamPanel.tsx"
    canvas = panel.parent / "SketchCanvas.tsx"
    if not panel.exists():
        pytest.skip("frontend not present")

    assert canvas.exists(), "SketchCanvas.tsx is missing"
    source = panel.read_text(encoding="utf-8")

    # The kind selector and the canvas moved out of `SketchExtrudeParams` into
    # a shared `SketchEditor` in 2.58, so the loft could have two of them. The
    # claim this test makes is unchanged — polygon is reachable from the panel
    # — so it follows the component rather than the file layout.
    body = source.split("function SketchEditor")[1]
    nxt = re.search(r"^(?:function|const|class)\s", body, re.M)
    assert nxt, "no declaration follows SketchEditor"
    body = body[:nxt.start()]

    offered = set(re.findall(r'<option value="([a-z]+)"', body))
    assert {"rectangle", "circle", "polygon"} <= offered, f"sketch kinds offered: {offered}"
    assert "SketchCanvas" in body, "the polygon branch does not mount the canvas"

    # And the editor is actually mounted where a sketch is authored.
    for component in ("SketchExtrudeParams", "LoftParams"):
        start = source.index(f"function {component}")
        following = re.search(r"^(?:function|const|class)\s", source[start + 1:], re.M)
        block = source[start:start + 1 + following.start()]
        assert "<SketchEditor" in block, f"{component} does not mount the editor"


# --- Phase B: library warnings must reach the user, not the server log ---

def test_a_library_nodes_own_warning_is_attached_to_that_node():
    """`gripper()` states its fingers will not close, 7.4x short.

    That warning went to the server log, where the person who placed the node
    never saw it. A warning that reaches no user is not a warning. It is now
    captured per node id at the one place a node's own compile runs.
    """
    from softcad.tree.nodes import BoxNode, GripperNode

    doc = Document()
    gid = doc.add(GripperNode(params={"finger_count": 3, "finger_length": 30.0}))
    notes = doc.node_notes()

    assert gid in notes and len(notes[gid]) == 1
    assert "will not grip" in notes[gid][0]
    assert "short" in notes[gid][0]

    # the control: a node with nothing to say must produce no note, or the
    # panel fills with noise and the real one stops being read
    plain = Document()
    plain.add(BoxNode(params={"size": (10, 10, 10)}))
    assert plain.node_notes() == {}


def test_capturing_a_note_does_not_swallow_the_warning():
    """Capturing must not be the same as suppressing.

    The server log and any caller filtering on these warnings behaved a
    certain way before; attaching the note re-emits so that is unchanged.
    """
    import warnings

    from softcad.tree.nodes import GripperNode

    doc = Document()
    doc.add(GripperNode(params={"finger_count": 3, "finger_length": 30.0}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        doc.node_notes()
    assert any(issubclass(w.category, RuntimeWarning) and "will not grip" in str(w.message)
               for w in caught)


def test_notes_survive_the_compile_cache():
    """A note lives as long as the field it describes.

    `_compile` returns early from cache on the second call, so a note stored
    only during a fresh compile would vanish on the next document message —
    which is every parameter edit.
    """
    from softcad.tree.nodes import GripperNode

    doc = Document()
    gid = doc.add(GripperNode(params={"finger_count": 3, "finger_length": 30.0}))
    first = doc.node_notes()
    second = doc.node_notes()
    assert first[gid] == second[gid]

    # and a parameter edit that removes the cause clears it: a 500mm finger
    # sweeps past the closing threshold, so the warning must not persist
    doc.set_param(gid, "finger_length", 500.0)
    assert gid not in doc.node_notes()


def test_the_solve_defaults_are_the_trustworthy_ones():
    """`preview` cannot rank materials and `dynamic` frames are not equilibria.

    Both were the default. `compare_materials` already refuses `preview` with
    more than one material, so the UI defaulted to a setting the library
    itself rejects for comparison.
    """
    import re
    from pathlib import Path

    toolbar = Path(__file__).resolve().parents[1] / "frontend" / "src" / "components" / "Toolbar.tsx"
    if not toolbar.exists():
        pytest.skip("frontend not present")
    text = toolbar.read_text(encoding="utf-8")

    quality = re.search(r"useState<Quality>\('([a-z0-9_]+)'\)", text)
    mode = re.search(r"useState<AnimateMode>\('([a-z]+)'\)", text)
    assert quality and mode, "could not read the defaults — the parse is wrong"
    assert quality.group(1) != "preview", "quality still defaults to preview"
    assert mode.group(1) == "ramp", f"animate mode defaults to {mode.group(1)}"

    # tier2_p2 must not read as simply 'the most accurate option'
    p2 = re.search(r'<option value="tier2_p2">([^<]*)</option>', text)
    assert p2, "tier2_p2 option not found"
    assert "slow" in p2.group(1).lower(), f"tier2_p2 label does not state its cost: {p2.group(1)!r}"


# --- A2: fillets on a drawn profile ---

def test_a_filleted_square_matches_its_closed_form_area():
    """A square of side L with corner radius r encloses L^2 - (4-pi)r^2.

    Each corner loses a square of side r and gains back a quarter disc, so
    the deficit is exactly (4 - pi)r^2 over the four corners. Exact, which
    makes this a real check rather than a plausibility one.
    """
    import math

    import numpy as np

    from softcad.sketch.profile import Sketch, _polygon_area

    L = 20.0
    square = [[-L / 2, -L / 2], [L / 2, -L / 2], [L / 2, L / 2], [-L / 2, L / 2]]
    for r in (1.0, 2.5, 5.0):
        loop = Sketch.polygon(square, fillet=r, fillet_segments=64).loops[0]
        exact = L * L - (4 - math.pi) * r * r
        assert _polygon_area(loop) == pytest.approx(exact, rel=1e-4), r

    # fillet=0 must be the untouched profile, not a re-tessellation of it
    assert np.allclose(Sketch.polygon(square, fillet=0.0).loops[0],
                       Sketch.polygon(square).loops[0])


def test_the_fillet_tessellation_converges_second_order_from_below():
    """Error falls 4x per doubling, and never overshoots.

    An inscribed polygon under-measures an arc, so a fillet area *above* the
    closed form would mean the arc is being placed outside the corner — a
    plausible-looking profile of the wrong size. The convergence rate is what
    distinguishes a correct construction from one tuned to match at a single
    segment count.
    """
    import math

    from softcad.sketch.profile import Sketch, _polygon_area

    L, r = 20.0, 5.0
    square = [[-L / 2, -L / 2], [L / 2, -L / 2], [L / 2, L / 2], [-L / 2, L / 2]]
    exact = L * L - (4 - math.pi) * r * r

    errors = []
    for segments in (4, 8, 16, 32):
        area = _polygon_area(Sketch.polygon(square, fillet=r, fillet_segments=segments).loops[0])
        assert area < exact, f"{segments} segments overshot the closed form"
        errors.append(exact - area)

    for a, b in zip(errors, errors[1:]):
        assert 3.5 < a / b < 4.5, f"convergence rate {a / b:.2f}, expected ~4"


def test_a_fillet_too_large_for_its_edge_is_refused():
    """Two corners sharing a short edge would each consume more than exists.

    The loop folds through itself, which still meshes and still looks like a
    part — it just encloses the wrong area. Refused rather than clamped,
    because a silently reduced radius is a geometry change the user never
    asked for and cannot see.
    """
    from softcad.sketch.profile import MAX_FILLET_OVERLAP, Sketch

    assert 0 < MAX_FILLET_OVERLAP <= 0.5
    square = [[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]]

    Sketch.polygon(square, fillet=9.9)                      # just fits
    with pytest.raises(ValueError, match="setback"):
        Sketch.polygon(square, fillet=11.0)


def test_the_fillet_parameter_survives_a_document_round_trip():
    """The radius stays a parameter; only its tessellation reaches the kernel.

    That is what keeps a drawn profile editable — storing the rounded points
    alone would bake the radius in and there would be no way back.
    """
    from softcad.tree.nodes import SketchExtrudeNode

    doc = Document()
    nid = doc.add(SketchExtrudeNode(params={
        "sketch": {"kind": "polygon",
                   "points": [[-10, -5], [10, -5], [10, 5], [-10, 5]],
                   "fillet": 2.0},
        "distance": 10.0}))
    back = Document.from_json(doc.to_json())
    assert back.get_node(nid).params["sketch"]["fillet"] == 2.0

    # and it actually reaches the geometry: a filleted profile is smaller
    import numpy as np

    from softcad.sketch.profile import Sketch, _polygon_area
    pts = [[-10, -5], [10, -5], [10, 5], [-10, 5]]
    sharp = _polygon_area(np.asarray(Sketch.polygon(pts).loops[0], dtype=float))
    round_ = _polygon_area(np.asarray(Sketch.polygon(pts, fillet=2.0).loops[0], dtype=float))
    assert round_ < sharp
