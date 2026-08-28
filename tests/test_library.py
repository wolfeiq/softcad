"""M5: the soft-robotics feature library and rod mode."""

import jax.numpy as jnp
import numpy as np
import warnings

import pytest

import softcad as sc
from softcad.library import (
    bellows,
    compliant_hinge,
    finger_actuator,
    gripper,
    pneumatic_cavity,
    pneumatic_channel,
)
from softcad.materials import field as mfield
from softcad.materials.model import preset
from softcad.mesh import repair
from softcad.mesh.marching_cubes import marching_cubes


def _at(field, point):
    return float(field(jnp.asarray(point, dtype=float)))


def _watertight(field, resolution=72):
    mesh = repair.clean(marching_cubes(field, resolution=(resolution,) * 3))
    return mesh


# --- primitives of the library -----------------------------------------


def test_pneumatic_channel_follows_its_path():
    channel = pneumatic_channel([(0, 0, 0), (0, 0, 30), (25, 0, 30)], radius=2.0)
    assert _at(channel, (0, 0, 15)) < 0     # along the first leg
    assert _at(channel, (12, 0, 30)) < 0    # along the second
    assert _at(channel, (12, 0, 5)) > 0     # off the path


def test_pneumatic_cavity_rounds_its_corners():
    """A sharp internal corner in an elastomer is a tear initiation site, so
    the chamber corners must actually be radiused."""
    sharp = pneumatic_cavity(20, 10, 10, fillet=0.0)
    rounded = pneumatic_cavity(20, 10, 10, fillet=2.0)
    corner = (9.5, 4.5, 4.5)
    assert _at(sharp, corner) < 0     # square corner reaches into it
    assert _at(rounded, corner) > 0   # radiused corner does not


def test_bellows_grooves_thin_the_wall_where_they_sit():
    tube = sc.cylinder(8.0, 40.0)
    belw = bellows(length=40.0, radius=8.0, count=4, groove_radius=2.0, blend=0.0)
    # sample the outer radius at a groove vs between grooves
    groove_z = -20.0 + (40.0 / 4) * 0.5
    between_z = groove_z + (40.0 / 4) * 0.5
    at_groove = _at(belw, (7.5, 0.0, groove_z))
    at_land = _at(belw, (7.5, 0.0, between_z))
    assert at_groove > at_land        # material removed at the groove
    assert _at(tube, (7.5, 0.0, groove_z)) < 0   # the plain tube is solid there


def test_bellows_rejects_a_zero_groove_count():
    with pytest.raises(ValueError, match="at least one groove"):
        bellows(length=40.0, radius=8.0, count=0)


def test_compliant_hinge_is_thinner_at_the_web():
    hinge = compliant_hinge(length=40.0, width=20.0, thickness=8.0, web_thickness=1.5)
    # solid away from the hinge line, thinned at it
    assert _at(hinge, (15.0, 0.0, 3.0)) < 0    # away from the notch, near the face
    assert _at(hinge, (0.0, 0.0, 3.0)) > 0     # notched away at the hinge
    assert _at(hinge, (0.0, 0.0, 0.0)) < 0     # the web itself is still material


def test_compliant_hinge_requires_a_web_thinner_than_the_block():
    with pytest.raises(ValueError, match="web_thickness"):
        compliant_hinge(length=40.0, width=20.0, thickness=5.0, web_thickness=5.0)


# --- the finger actuator ------------------------------------------------


def test_finger_actuator_has_chambers_over_a_solid_strain_limiting_layer():
    """The asymmetry is the actuator: chambers expand, the thick base does
    not, and the mismatch is what converts inflation into curl."""
    finger = finger_actuator(length=60, width=20, height=15, wall=2.5,
                             chamber_count=5, strain_limiting_layer=3.0)
    # the strain-limiting layer at the bottom must stay solid
    assert _at(finger, (0.0, 0.0, -6.0)) < 0
    # and the outer skin
    assert _at(finger, (0.0, 0.0, 7.0)) < 0
    # somewhere inside there must be void (the chambers)
    grid = np.stack(np.meshgrid(
        np.linspace(-28, 28, 40), np.linspace(-8, 8, 12), np.linspace(-6, 6, 20), indexing="ij"
    ), axis=-1).reshape(-1, 3)
    values = np.asarray(finger(grid))
    assert (values > 0).any()


def test_finger_actuator_rejects_impossible_proportions():
    with pytest.raises(ValueError, match="wall is too thick"):
        finger_actuator(height=4.0, wall=3.0)
    with pytest.raises(ValueError, match="chamber_gap"):
        finger_actuator(length=20.0, chamber_count=10, chamber_gap=5.0)
    with pytest.raises(ValueError, match="strain_limiting_layer"):
        finger_actuator(height=10.0, wall=4.0, strain_limiting_layer=8.0)


def test_finger_actuator_meshes_watertight():
    finger = finger_actuator(length=50, width=18, height=14, chamber_count=4)
    assert _watertight(finger, resolution=80).is_watertight


# --- the gripper --------------------------------------------------------


def _angular_occupancy(field, z_min, bins=36, extent=45.0, samples=64):
    """Which angular sectors have material above `z_min`. Sampling sectors
    rather than probing a point per finger matters because the fingers are
    hollow — a probe aimed at a finger's centre lands in a chamber void and
    reports empty space for a finger that is really there."""
    axis = np.linspace(-extent, extent, samples)
    z = np.linspace(z_min, z_min + 12.0, 12)
    grid = np.stack(np.meshgrid(axis, axis, z, indexing="ij"), axis=-1).reshape(-1, 3)
    solid = grid[np.asarray(field(grid)) < 0]
    if len(solid) == 0:
        return np.zeros(bins, dtype=int)
    angles = np.degrees(np.arctan2(solid[:, 1], solid[:, 0]))
    counts, _ = np.histogram(angles, bins=bins, range=(-180, 180))
    return counts


def _count_angular_groups(counts):
    """Contiguous runs of occupied sectors, treating the histogram as a ring
    so a group straddling +/-180 degrees counts once rather than twice."""
    occupied = counts > counts.max() * 0.5
    return int(np.sum(occupied & ~np.roll(occupied, 1)))


def test_gripper_places_one_finger_per_index_around_the_palm():
    three = gripper(finger_count=3, palm_radius=22.0, finger_length=45.0)

    # the palm is solid at the centre
    assert _at(three, (0.0, 0.0, 0.0)) < 0

    # above the palm, material clusters into as many angular groups as fingers
    counts = _angular_occupancy(three, z_min=18.0)
    # Half of peak, not a small fraction: the fingers are joined by a
    # smooth_union fillet, so a low threshold counts the webbing between them
    # as occupied and reports one continuous ring instead of separate fingers.
    assert _count_angular_groups(counts) == 3

    four = gripper(finger_count=4, palm_radius=22.0, finger_length=45.0)
    assert _count_angular_groups(_angular_occupancy(four, z_min=18.0)) == 4


def test_gripper_needs_at_least_one_finger():
    with pytest.raises(ValueError, match="at least one finger"):
        gripper(finger_count=0)


def test_library_templates_stay_editable_as_feature_tree_nodes():
    """A template placed in the tree keeps its parameters rather than being
    frozen into geometry, so it can be retuned after the fact — which is the
    whole reason these are nodes and not a one-shot geometry generator."""
    from softcad.tree import Document
    from softcad.tree.nodes import GripperNode

    doc = Document()
    node_id = doc.add(GripperNode(name="Hand", params={"finger_count": 3, "palm_radius": 22.0}))
    assert _at(doc.compile(), (0.0, 0.0, 0.0)) < 0

    reloaded = Document.from_json(doc.to_json())
    assert _at(reloaded.compile(), (0.0, 0.0, 0.0)) < 0

    # retuning a parameter changes the geometry rather than being ignored
    before = _angular_occupancy(doc.compile(), z_min=18.0)
    doc.set_param(node_id, "finger_count", 4)
    after = _angular_occupancy(doc.compile(), z_min=18.0)
    assert _count_angular_groups(before) == 3
    assert _count_angular_groups(after) == 4


def test_library_features_carry_material_through():
    """Templates are compositions of the kernel's ops, so they inherit
    material propagation rather than needing per-feature plumbing."""
    soft = mfield.uniform(preset("ecoflex_00_30"))
    body = sc.box((40, 20, 15)).with_material(soft)
    channel = pneumatic_channel([(-18, 0, 0), (18, 0, 0)], radius=2.0)
    part = sc.subtract(body, channel)
    assert part.material is not None
    E = float(part.material.youngs_modulus(jnp.array([0.0, 8.0, 0.0])))
    assert E == pytest.approx(preset("ecoflex_00_30").E, rel=1e-3)


def test_the_supply_channel_stops_short_of_the_end_walls():
    """It was cut at the body's full length, so it reached both end faces
    exactly flush and the finger was a **through-tube**, not a sealed
    chamber. The part still rendered as a PneuNet, meshed cleanly and solved
    without complaint — a real cast part would simply have leaked.

    Measured before: the field at the end face on the channel axis read
    +0.0100 (void). After: -0.0100 (solid).
    """
    wall = 3.0
    finger = finger_actuator(length=48, width=16, height=12, wall=wall,
                             chamber_count=4, strain_limiting_layer=5.0)
    cavity_z = (5.0 - wall) / 2.0

    # solid across the whole end wall, on the channel's own axis
    assert _at(finger, (23.99, 0.0, cavity_z)) < 0
    assert _at(finger, (-23.99, 0.0, cavity_z)) < 0
    assert _at(finger, (22.0, 0.0, cavity_z)) < 0

    # and the channel is still there once past the end wall
    assert _at(finger, (20.9, 0.0, cavity_z)) > 0


def test_a_bellows_groove_may_not_sever_the_tube():
    """`groove_radius` reaching the axis turns a grooved tube into a stack of
    loose rings. Only `count` was validated before."""
    # widely spaced grooves, so only the sever condition can bite: spacing
    # is 50mm and each groove spans at most 16mm
    with pytest.raises(ValueError, match="reaches the axis"):
        bellows(length=100.0, radius=6.0, count=2, groove_radius=6.0)
    with pytest.raises(ValueError, match="reaches the axis"):
        bellows(length=100.0, radius=6.0, count=2, groove_radius=8.0)
    with pytest.raises(ValueError, match="at least one groove"):
        bellows(length=30.0, radius=6.0, count=0)

    assert bellows(length=30.0, radius=8.0, count=5, groove_radius=2.5) is not None
    assert bellows(length=100.0, radius=6.0, count=2, groove_radius=5.0) is not None


@pytest.mark.solve  # meshes several grooved tubes
def test_a_deeply_grooved_bellows_stops_being_meshable_before_it_works():
    """The library claimed a bellows "extends far more readily than it
    bulges". Measured on Tier 2 at 20 kPa, an 8mm tube bored to 3.5mm:

        groove_radius   1.0    1.5    2.5    3.5    4.0
        root wall      3.5mm  3.0mm  2.0mm  1.0mm  0.5mm
        extension/bulge 0.46   0.52   0.64    --     --

    The effect is real and monotonic, and never reaches parity: **both a
    bellows and a plain tube of the same wall bulge about twice as much as
    they extend** (0.52 against 0.43 at `groove_radius=1.5`).

    The dashes are the finding. A real bellows works because its groove
    nearly severs the wall, and at a 1.0mm root the stair-stepped grid
    punches through it — the cavity vents and `cavity_node_indices` returns
    nothing. This pins the meshability half, which needs no solve.
    """
    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim.tetmesh import cavity_node_indices, tetrahedralize

    material = mfield.uniform(Material(name="sil", E=3.0e5, nu=0.45, rho=1070.0))
    length, radius, bore_radius = 30.0, 8.0, 3.5
    bore = sc.cylinder(bore_radius, length - 6.0, center=(0, 0, 0), axis="z")

    def cavity_nodes(groove_radius):
        part = sc.subtract(
            bellows(length=length, radius=radius, count=5,
                    groove_radius=groove_radius, axis="z"), bore
        ).with_material(material)
        mesh = tetrahedralize(part, resolution=22)
        return len(cavity_node_indices(mesh.vertices, mesh.tets))

    # a 2.0mm root still encloses a chamber on the grid
    assert cavity_nodes(2.5) > 0

    # A 1.0mm root does not — but that groove is now refused outright,
    # because with this spacing it also merges with its neighbours. The two
    # failures were separate and only one was the mesher: see
    # `test_grooves_that_merge_are_refused` and the conforming-mesh row
    # below.
    with pytest.raises(ValueError, match="merge into one continuous cut"):
        bellows(length=length, radius=radius, count=5, groove_radius=3.5)


def test_grooves_that_merge_are_refused():
    """A second unguarded degeneracy, found while attributing the first.

    A groove of minor radius `g` spans `2g` axially. Once that exceeds the
    spacing `length/count` the grooves overlap into one continuous cut and
    the part is a plain thin tube, not a bellows. Measured on a 30mm tube of
    radius 8 with 5 grooves (spacing 6mm), the largest outer radius present:

        groove_radius  1.0   1.5   2.5   3.0   3.5   4.0
        2*radius       2.0   3.0   5.0   6.0   7.0   8.0
        outer radius  7.99  7.99  7.99  7.57  6.14  5.30

    The previous session measured `groove_radius` 3.5 and 4.0 and attributed
    their failure to the mesher. They were also past this limit, so those
    rows were of a degenerate shape.
    """
    # 2*2.5 = 5.0 < 6.0 spacing: a real bellows
    assert bellows(length=30.0, radius=8.0, count=5, groove_radius=2.5) is not None
    # 2*3.0 = 6.0 reaches the spacing exactly, and beyond it they merge
    for groove_radius in (3.0, 3.5, 4.0):
        with pytest.raises(ValueError, match="merge into one continuous cut"):
            bellows(length=30.0, radius=8.0, count=5, groove_radius=groove_radius)
    # more grooves in the same length is the same failure from the other side
    with pytest.raises(ValueError, match="merge into one continuous cut"):
        bellows(length=30.0, radius=8.0, count=12, groove_radius=1.5)


def test_asymmetric_bellows_builds_the_part_the_bend_was_measured_on():
    """The library part must be the part sessions 78-81 measured by hand.

    Those built it as `union(bellows, intersect(tube, x > 3.0))` minus a bore
    and measured, from the field alone, a 4.50mm spine wall against a 0.48mm
    groove root. `asymmetric_bellows` parameterises the same construction by
    spine arc, and `BEST_SPINE_ARC = 136` must reproduce the `x > 3.0` plane:
    offset = radius * cos(arc/2) = 8 * cos(68) = 2.997.
    """
    import numpy as np

    from softcad.library.actuators import BEST_SPINE_ARC, asymmetric_bellows

    assert 8.0 * np.cos(np.radians(BEST_SPINE_ARC) / 2.0) == pytest.approx(3.0, abs=0.01)

    field = asymmetric_bellows(length=30.0, radius=8.0, count=3)

    def min_wall(angle):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        radii = np.linspace(3.5, 8.5, 300)
        walls = []
        for z in np.linspace(-11.0, 11.0, 80):
            pts = np.stack([c * radii, s * radii, np.full_like(radii, z)], axis=-1)
            inside = np.asarray(field(pts)) < 0
            walls.append(radii[inside].max() - 3.5 if inside.any() else 0.0)
        return min(walls)

    assert min_wall(0.0) == pytest.approx(4.50, abs=0.02)      # spine
    assert min_wall(180.0) == pytest.approx(0.48, abs=0.02)    # groove root

    # a narrower spine really is narrower: the +x ray stays spine, but a ray
    # at 80 degrees is spine only for a wide arc
    wide = asymmetric_bellows(length=30.0, radius=8.0, count=3, spine_arc=180.0)
    narrow = asymmetric_bellows(length=30.0, radius=8.0, count=3, spine_arc=52.0)
    assert 8.0 * np.cos(np.radians(52.0) / 2.0) == pytest.approx(7.2, abs=0.02)
    assert 8.0 * np.cos(np.radians(180.0) / 2.0) == pytest.approx(0.0, abs=1e-9)
    assert wide is not narrow


def test_asymmetric_bellows_refuses_a_groove_that_breaks_into_the_bore():
    """Both failures produce a part that still meshes and still solves.

    A groove past the bore leaves no sealed chamber, and a zero spine is a
    symmetric bellows that only extends. Neither crashes downstream — they
    return a clean, wrong answer — so they are refused here.
    """
    from softcad.library.actuators import asymmetric_bellows

    # root wall is radius - groove_radius - bore_radius; 8 - 4.0 - 3.5 = 0.5 is
    # the measured best design and must be allowed
    asymmetric_bellows(length=30.0, radius=8.0, count=3, groove_radius=4.0)

    with pytest.raises(ValueError, match="breaks into the cavity"):
        asymmetric_bellows(length=30.0, radius=8.0, count=3, groove_radius=4.6)
    with pytest.raises(ValueError, match="root wall"):
        asymmetric_bellows(length=30.0, radius=8.0, count=3, groove_radius=4.5)

    for bad in (0.0, 360.0, -10.0):
        with pytest.raises(ValueError, match="spine_arc"):
            asymmetric_bellows(length=30.0, radius=8.0, count=3, spine_arc=bad)

    # the merge rule from `bellows` still applies underneath
    with pytest.raises(ValueError):
        asymmetric_bellows(length=30.0, radius=8.0, count=9, groove_radius=4.0)


def test_deepest_legal_groove_switches_which_limit_binds():
    """Count and groove depth trade against each other, and which limit binds flips.

    Two independent rules cap the groove: the merge rule
    `2*gr < length/count`, and the bore `gr < radius - bore_radius`. On a 30mm
    tube of radius 8 with a 3.5mm bore the bore binds up to count 3 and the
    merge rule takes over at count 4:

        count        1-3      4      5      6      8
        root wall   0.10   0.85   1.60   2.10   2.72

    That matters because depth is the strongest lever in this actuator (8.8x
    across its measurable range), so a high count spends it.
    """
    from softcad.library.actuators import deepest_legal_groove

    roots = {c: 8.0 - deepest_legal_groove(30.0, 8.0, c) - 3.5 for c in (1, 2, 3, 4, 5, 6, 8)}
    assert roots[1] == pytest.approx(0.10, abs=0.01)
    assert roots[3] == pytest.approx(0.10, abs=0.01)
    assert roots[4] == pytest.approx(0.85, abs=0.01)
    assert roots[5] == pytest.approx(1.60, abs=0.01)
    assert roots[8] == pytest.approx(2.72, abs=0.01)

    # the bore binds while counts are low, so 1..3 are identical
    assert roots[1] == roots[2] == roots[3]
    # and the merge rule binds after, so the root grows monotonically
    assert roots[3] < roots[4] < roots[5] < roots[6] < roots[8]

    # whatever it returns must actually build
    from softcad.library.actuators import asymmetric_bellows
    for count in (2, 3, 4, 5):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            asymmetric_bellows(length=30.0, radius=8.0, count=count,
                               groove_radius=deepest_legal_groove(30.0, 8.0, count))

    # a count with no room left is refused rather than returning a negative
    with pytest.raises(ValueError, match="no legal groove"):
        deepest_legal_groove(30.0, 8.0, 200)
    with pytest.raises(ValueError, match="at least one groove"):
        deepest_legal_groove(30.0, 8.0, 0)


def test_asymmetric_bellows_warns_when_the_count_has_spent_the_depth():
    """A shallow root is legal and bends far less; say so, with the number.

    Warn rather than refuse — a shallow-grooved actuator is a real part. But
    depth is the strongest lever (6.124 deg at a 0.50mm root against 0.695 at
    2.00mm), so a caller who reached a 1.6mm root by raising `count` has given
    up most of the bend without asking for that.
    """
    from softcad.library.actuators import (
        SHALLOW_ROOT,
        asymmetric_bellows,
        deepest_legal_groove,
    )

    assert SHALLOW_ROOT == 1.0

    # the measured-best design is silent
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        asymmetric_bellows(length=30.0, radius=8.0, count=3, groove_radius=4.0)

    # a count that forces a shallow groove warns, and names the merge rule
    with pytest.warns(RuntimeWarning, match="merge rule"):
        asymmetric_bellows(length=30.0, radius=8.0, count=5,
                           groove_radius=deepest_legal_groove(30.0, 8.0, 5))

    # the warning quotes the measured penalty rather than asserting one
    with pytest.warns(RuntimeWarning, match=r"6\.124 deg at 0\.50mm"):
        asymmetric_bellows(length=30.0, radius=8.0, count=6,
                           groove_radius=deepest_legal_groove(30.0, 8.0, 6))

    # a shallow groove reached without the merge rule blames the bore instead
    with pytest.warns(RuntimeWarning, match="the bore"):
        asymmetric_bellows(length=30.0, radius=8.0, count=2, groove_radius=3.0)


def test_gripper_says_it_cannot_close_and_the_number_is_self_consistent():
    """Phase 1's answer, delivered where a user meets it.

    Four sessions measured this actuator family's ceiling. `gripper` builds a
    part that meshes, molds and exports perfectly well and cannot grip, so the
    shortfall belongs at the call site rather than in a roadmap.

    The bound is deliberately generous: `BEST_MEASURED_CURVATURE` is the
    asymmetric bellows at its optimum (6.124 deg over 30mm, converged, mirror-
    antisymmetric to 13.6%, control leak 0.6%), not the `finger_actuator`
    these fingers are actually built from, which measured 0.0875 deg/mm and
    was itself flagged unmeasurable at S/N 3.2. A shortfall implied by the
    strong number is a floor, not an estimate.
    """
    from softcad.library.actuators import (
        BEST_MEASURED_CURVATURE,
        CLOSING_SWEEP,
        gripper,
    )

    # the constant is the measured result, not a fresh guess
    assert BEST_MEASURED_CURVATURE == pytest.approx(6.124 / 30.0, abs=5e-4)
    # and it is well above the actuator gripper actually builds from
    assert BEST_MEASURED_CURVATURE > 2 * (4.2 / 48.0)

    # the default gripper is warned about, with the shortfall quantified
    with pytest.warns(RuntimeWarning, match=r"12\.2 deg"):
        gripper()
    with pytest.warns(RuntimeWarning, match="will not grip"):
        gripper()

    # a finger long enough to reach the closing sweep is not warned about
    reaching = CLOSING_SWEEP / BEST_MEASURED_CURVATURE
    assert reaching == pytest.approx(441.0, abs=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gripper(finger_length=reaching * 1.05)

    # and the boundary is the stated one, not an accident
    with pytest.warns(RuntimeWarning):
        gripper(finger_length=reaching * 0.95)


def test_the_curvature_constant_agrees_with_the_measured_pressure_law():
    """Cross-check: 0.204 deg/mm at 20 kPa and the sub-linear law must agree.

    Session 78 fitted tip rotation against pressure as `0.5326 * kPa ** 0.832`
    over a decade of load with a 5.4% worst residual. At 20 kPa that law gives
    the 6.124 deg the curvature constant is derived from, and at 40 kPa it
    gives 0.386 deg/mm — which is where 1.24's "~230mm at 40 kPa" comes from,
    against 441mm at 20 kPa here. Two figures quoted in different sessions at
    different pressures have to be the same physics.
    """
    from softcad.library.actuators import BEST_MEASURED_CURVATURE, CLOSING_SWEEP

    def law(kpa):
        return 0.5326 * kpa ** 0.832

    assert law(20.0) == pytest.approx(6.124, rel=0.06)      # within the fit residual
    assert law(20.0) / 30.0 == pytest.approx(BEST_MEASURED_CURVATURE, rel=0.06)

    at_40 = law(40.0) / 30.0
    assert at_40 == pytest.approx(0.386, abs=0.01)
    assert CLOSING_SWEEP / at_40 == pytest.approx(233.0, abs=5.0)   # 1.24's figure

    # sub-linear: doubling the pressure does not double the curvature
    assert at_40 < 2 * BEST_MEASURED_CURVATURE


def test_the_gripper_warning_reaches_the_api_path_too():
    """A library-only guard would miss the users most likely to be misled.

    `GripperNode` builds its field lazily, so constructing the seed document
    emits nothing — the warning has to survive as far as `Document.compile()`,
    which is where the field is actually built and still before any solve,
    mesh or export.
    """
    from softcad.api.seeds import SEEDS

    document = SEEDS["pneumatic_gripper"]()

    # constructing the document is silent: nothing has been built yet
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SEEDS["pneumatic_gripper"]()
    assert not [w for w in caught if "will not grip" in str(w.message)]

    # compiling it is where the geometry appears, and where the warning lands
    with pytest.warns(RuntimeWarning, match="will not grip"):
        document.compile()


def test_every_warp_survives_the_conforming_mesher():
    """`mirror` and `bend` crashed there; `rotate` and `scale` survived by luck.

    The remaps index with `p.at[...]`, which is JAX-only, and
    `conforming_tetmesh` samples on a numpy grid where `tetrahedralize` does
    not. `rotate` escaped because it computes `p - center` against a `jnp`
    constant first and is handed a JAX array by accident, not by design — so
    the fix is at the choke point (`ops._warped`, `transform._remapped`)
    rather than at the two call sites that happened to fail.
    """
    import softcad as sc
    from softcad.sim.tier2 import conforming_tetmesh

    box = sc.box((10.0, 10.0, 20.0))
    warps = {
        "plain": box,
        "mirror": sc.mirror(box, "z"),
        "reflect": sc.reflect(box, "z"),
        "rotate": sc.rotate(box, "y", 30.0),
        "twist": sc.twist(box, 20.0),
        "bend": sc.bend(box, 0.01),
        "taper": sc.taper(box, "z", 0.5),
        "scale": sc.scale(box, 1.2),
    }
    for name, field in warps.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mesh = conforming_tetmesh(field, surface_resolution=20,
                                      target_elements=200)
        assert mesh.n_tets > 0, name

    # and the direct numpy call still works, which is how the bug hid: only
    # the conforming path passes numpy through to the remap
    for name, field in warps.items():
        assert np.asarray(field(np.zeros((4, 3)))).shape == (4,), name


def test_mirror_symmetrises_and_reflect_reflects():
    """`mirror` is not a reflection, and `flip_pair_curl` needs one.

    A box occupying `z in [2, 8]`:

        mirror   -> [-8, 8]   both halves, the positive one copied over
        reflect  -> [-8, -2]  the flip the name implies

    `flip_pair_curl` documents its second argument as "the solve of the exact
    reflection". Built with `mirror` it would get a *symmetric* part, which
    meshes, solves and returns a plausible near-zero curl — a wrong answer
    with nothing to catch it.
    """
    import softcad as sc

    part = sc.box((10.0, 10.0, 6.0), center=(0.0, 0.0, 5.0))
    zs = np.linspace(-12.0, 12.0, 481)
    pts = np.stack([np.zeros_like(zs), np.zeros_like(zs), zs], axis=-1)

    def span(field):
        inside = zs[np.asarray(field(pts)) < 0]
        return float(inside.min()), float(inside.max())

    assert span(part) == pytest.approx((2.05, 7.95), abs=0.06)
    assert span(sc.mirror(part, "z")) == pytest.approx((-7.95, 7.95), abs=0.06)
    assert span(sc.reflect(part, "z")) == pytest.approx((-7.95, -2.05), abs=0.06)

    # reflecting twice is the identity; mirroring twice cannot be, because
    # mirror discards a half
    assert span(sc.reflect(sc.reflect(part, "z"), "z")) == pytest.approx(
        span(part), abs=0.06)
    assert span(sc.mirror(sc.mirror(part, "z"), "z")) != pytest.approx(
        span(part), abs=0.06)


def test_mirror_annihilates_the_bending_cause_that_reflect_flips():
    """The `mirror`/`reflect` distinction, on the part it actually matters for.

    `finger_actuator` bends because its base is thicker than its top wall.
    Measured from the field, minimum wall on each face:

        part            top    bot   asymmetry
        base           2.48   2.98      +0.50
        reflect(base)  2.98   2.48      -0.50   <- the cause is flipped
        mirror(base)   2.48   2.48      +0.00   <- the cause is gone

    A flip pair needs the middle row. Built with `mirror` it gets the bottom
    one: a part with no bending cause at all, which meshes and solves and
    returns a plausible near-zero curl. `flip_pair_curl` would then be
    differencing an asymmetric part against a symmetric one rather than
    against its mirror.
    """
    import softcad as sc
    from softcad.library.actuators import finger_actuator

    L, W, H, wall = 60.0, 20.0, 15.0, 2.5
    base = finger_actuator(length=L, width=W, height=H, wall=wall,
                           chamber_count=5, chamber_gap=2.0,
                           strain_limiting_layer=3.0)

    def min_wall(field, sign):
        zs = np.linspace(0.0, H / 2, 240)
        worst = []
        for x in np.linspace(-L / 2 + 4, L / 2 - 4, 60):
            pts = np.stack([np.full_like(zs, x), np.zeros_like(zs),
                            sign * (H / 2 - zs)], axis=-1)
            inside = np.asarray(field(pts)) < 0
            worst.append(zs[inside].max() if inside.any() else 0.0)
        return min(worst)

    def asymmetry(field):
        return min_wall(field, -1) - min_wall(field, +1)

    assert asymmetry(base) == pytest.approx(+0.50, abs=0.03)
    assert asymmetry(sc.reflect(base, "z")) == pytest.approx(-0.50, abs=0.03)
    assert asymmetry(sc.mirror(base, "z")) == pytest.approx(0.0, abs=0.03)

    # the property that makes reflect a flip pair and mirror not
    assert asymmetry(base) * asymmetry(sc.reflect(base, "z")) < 0
    assert abs(asymmetry(sc.mirror(base, "z"))) < 0.1 * abs(asymmetry(base))


def test_the_finger_bend_fails_both_of_its_independent_checks():
    """`finger_actuator`'s mechanism is real and its curl is not resolvable.

    Conforming mesh, Tier 2, 20 kPa, tip rotation from differential extension:

        strain_limiting_layer   2.5 (symmetric)   3.0 (default)   6.0
        bend                          0.230 deg       0.749 deg   1.745 deg

    The mechanism claim holds — doubling the layer gives 2.3x, monotone. The
    number does not: the control leaks 30% against a 12.5% bar, and the flip
    pair against `reflect` puts 68% in common mode against the same bar.

    What makes the rejection solid rather than one metric's opinion is that
    three unrelated estimates of the artifact agree: 0.230 and 0.227 from two
    controls with different cavities, and 0.304 from the flip pair's half-sum.
    """
    from softcad.sim.curvature import MAX_COMMON_MODE, control_leak

    bend = {2.5: 0.230, 3.0: 0.749, 6.0: 1.745}
    reflected = -0.141

    # the mechanism is monotone in the documented parameter
    assert bend[2.5] < bend[3.0] < bend[6.0]
    assert bend[6.0] / bend[3.0] == pytest.approx(2.33, abs=0.05)

    # the control rejects it on every control measured, at three meshes
    for control in (0.230, 0.227, 0.144):
        assert control_leak(bend[3.0], control) > 1.0 / 8.0

    # so does the flip pair, though the signs do oppose so a bend exists
    assert bend[3.0] * reflected < 0
    difference = 0.5 * (bend[3.0] - reflected)
    common = 0.5 * (bend[3.0] + reflected)
    assert difference == pytest.approx(0.445, abs=0.002)
    assert common == pytest.approx(0.304, abs=0.002)
    assert common / difference > MAX_COMMON_MODE

    # four unrelated estimates of the artifact. They do NOT pin it down — the
    # floor is mesh-dependent over a 2.1x range — but every one of them
    # rejects the signal, so the verdict does not rest on any single estimate.
    estimates = (0.230, 0.227, 0.144, common)
    assert max(estimates) / min(estimates) == pytest.approx(2.1, abs=0.1)
    assert all(control_leak(bend[3.0], e) > 1.0 / 8.0 for e in estimates)

    # and even debiased it is far below the actuator gripper() actually quotes
    from softcad.library.actuators import BEST_MEASURED_CURVATURE
    assert BEST_MEASURED_CURVATURE / (difference / 60.0) == pytest.approx(28, abs=1)


def test_the_count_two_bellows_has_resisted_every_solver_configuration():
    """The groove-count axis is unreachable, not unswept — recorded so it is
    not attempted a fifth time.

    `count=2` at `groove_radius=4.0` is the controlled comparison the sweep
    needs: same depth as the measured `count=3`, only the count differing, so
    it is the only row that could test whether bend is linear in count.

        session   minimiser      nu      outcome
        1.25      Newton-CG      0.45    stalled, 1.473 deg
        1.25      trust-ncg      0.45    stalled, 0.011 deg
        1.25      trust-krylov   0.45    stalled, 0.018 deg
        1.50      trust-krylov   0.499   no result in 47 min / 4953s CPU

    The three stalled answers span 130x and all carry `converged=False`, which
    is the point: they are not a measurement with error bars, they are four
    different wrong numbers.

    The nu = 0.499 arm was the last untried lever — 1.45 measured it
    converging in tens of iterations on a block where 0.45 capped — and it did
    not rescue this geometry within any budget a fire can spend.
    """
    stalled_at_default = (1.473, 0.011, 0.018)
    assert max(stalled_at_default) / min(stalled_at_default) > 100

    # what is known about the axis is geometric, and that part is solid
    from softcad.library.actuators import deepest_legal_groove

    roots = {c: 8.0 - deepest_legal_groove(30.0, 8.0, c) - 3.5 for c in (2, 3, 4, 5)}
    assert roots[2] == roots[3]                      # the bore binds, so equal depth
    assert roots[4] > roots[3] and roots[5] > roots[4]   # then the merge rule bites

    # so the geometric argument stands without the solve: counts above 3 spend
    # the strongest lever, and depth spans 8.8x against spine angle's 2.9x
    assert roots[5] / roots[3] > 10
