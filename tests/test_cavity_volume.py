"""Cavity volume, and the face winding that had to be fixed to get it.

A pneumatic chamber's compliance is `dV/dP`, so measuring it needs the
cavity's volume. That turned out to need a bug fixed first: half the
boundary triangles this mesher produces are wound backwards.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.sim.tetmesh import (
    cavity_surface_faces,
    cavity_volume,
    enclosed_volume,
    oriented_surface_faces,
    outer_surface_faces,
    surface_faces,
    tet_volumes,
    tetrahedralize,
)

MATERIAL = Material(name="m", E=3.0e5, nu=0.45, rho=1070.0)


@pytest.fixture(scope="module")
def hollow():
    """Shell of radius 10 around a cavity of radius 6 — both volumes known
    in closed form."""
    part = (sc.sphere(10.0) - sc.sphere(6.0)).with_material(mfield.uniform(MATERIAL))
    return tetrahedralize(part, resolution=24)


@pytest.fixture(scope="module")
def solid():
    part = sc.box((20, 20, 20)).with_material(mfield.uniform(MATERIAL))
    return tetrahedralize(part, resolution=10)


def test_the_mesher_now_orients_every_tet_positively(solid, hollow):
    """This used to assert the opposite, and the opposite was true.

    The Kuhn subdivision emits one inverted tet for every positively
    oriented one — systematic, not incidental, and measured at exactly 50%
    on every mesh. Everything downstream was built to cope with it:
    `oriented_surface_faces` exists only to re-wind the faces it produced.

    What it also did was leave `XPBDSolver.__init__` correcting the caller's
    mesh **in place**, so a Tier 2 solve of a fresh mesh ran with half its
    elements inverted while the same solve after any Tier 1 solver had
    touched the mesh ran on a corrected one. Same part at 40 kPa: **40.2mm
    against 1.69mm**, both reporting `converged=True`.

    `tetrahedralize` now orients at construction, so the mesh is valid
    before any solver sees it.
    """
    for mesh in (solid, hollow):
        signed = tet_volumes(mesh.vertices, mesh.tets)
        assert int((signed < 0).sum()) == 0
        assert int((signed > 0).sum()) == len(signed)


def test_faces_now_wind_outward_straight_from_the_mesher(solid):
    """The downstream half of the same fix.

    `surface_faces` winds each triangle from fixed local orderings, which is
    outward only for a positively oriented tet. While the mesher emitted half
    its tets inverted, half the triangles pointed inward and a surface
    integral very nearly cancelled: the signed volume of a 20mm box came out
    **~0 instead of ~8900**.

    With the mesher orienting at construction the raw integral is right, and
    `oriented_surface_faces` becomes a no-op on these meshes — it still earns
    its place for a hand-built or externally supplied one.
    """
    raw = enclosed_volume(solid.vertices, surface_faces(solid.tets))
    assert raw > 7000.0                          # was ~0

    fixed = enclosed_volume(solid.vertices,
                            oriented_surface_faces(solid.vertices, solid.tets))
    assert fixed == pytest.approx(raw, rel=1e-12)
    # same triangles, same winding: nothing left to re-wind
    assert np.array_equal(surface_faces(solid.tets),
                          oriented_surface_faces(solid.vertices, solid.tets))


def test_oriented_faces_are_the_same_triangles_rewound(solid):
    """Only the winding changes — the set of boundary triangles is
    identical, so nothing downstream loses a face."""
    raw = surface_faces(solid.tets)
    fixed = oriented_surface_faces(solid.vertices, solid.tets)
    assert len(raw) == len(fixed)
    assert np.array_equal(np.unique(np.sort(raw, axis=1), axis=0),
                          np.unique(np.sort(fixed, axis=1), axis=0))


def test_enclosed_volume_matches_the_analytic_cube():
    """An exact check independent of the mesher: a unit cube as twelve
    outward triangles encloses exactly 1."""
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                      [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    assert enclosed_volume(vertices, faces) == pytest.approx(1.0, abs=1e-12)


def test_a_hollow_sphere_matches_both_closed_forms(hollow):
    """The real check: outer shell against `4/3 pi 10^3` and the cavity
    against `4/3 pi 6^3`, on a mesh that knows nothing about spheres."""
    outer = enclosed_volume(hollow.vertices,
                            outer_surface_faces(hollow.vertices, hollow.tets))
    cavity = enclosed_volume(hollow.vertices,
                             cavity_surface_faces(hollow.vertices, hollow.tets))

    assert outer / (4 / 3 * np.pi * 10 ** 3) == pytest.approx(1.0, abs=0.01)
    assert cavity / (-4 / 3 * np.pi * 6 ** 3) == pytest.approx(1.0, abs=0.01)


def test_the_sign_says_which_shell_it_is(hollow):
    """`surface_faces` winds outward *from the solid*, which at a cavity
    wall points into the cavity — so a cavity encloses a negative volume and
    the outer skin a positive one. Kept rather than absolute, because a
    caller who passes the wrong shell should find out, and at a cavity that
    sign is the difference between inflating a chamber and collapsing it.
    """
    outer = enclosed_volume(hollow.vertices,
                            outer_surface_faces(hollow.vertices, hollow.tets))
    cavity = enclosed_volume(hollow.vertices,
                             cavity_surface_faces(hollow.vertices, hollow.tets))
    assert outer > 0
    assert cavity < 0
    assert cavity_volume(hollow.vertices, hollow.tets) > 0      # reported positive


def test_the_two_shells_partition_the_boundary(hollow):
    total = len(oriented_surface_faces(hollow.vertices, hollow.tets))
    outer = len(outer_surface_faces(hollow.vertices, hollow.tets))
    cavity = len(cavity_surface_faces(hollow.vertices, hollow.tets))
    assert outer + cavity == total
    assert outer > 0 and cavity > 0


def test_a_solid_part_has_no_cavity(solid):
    """Zero rather than an error: a part with no chamber has no chamber
    volume, and that is a fact about the part."""
    assert len(cavity_surface_faces(solid.vertices, solid.tets)) == 0
    assert cavity_volume(solid.vertices, solid.tets) == 0.0


def test_empty_input_is_handled():
    empty = np.empty((0, 4), dtype=int)
    vertices = np.zeros((0, 3))
    assert len(oriented_surface_faces(vertices, empty)) == 0
    assert enclosed_volume(vertices, np.empty((0, 3), dtype=int)) == 0.0


def test_the_cavity_can_be_selected_from_topology_instead_of_a_box():
    """Pressure loading needed a hand-tuned box, and that box decided whether
    a design was evaluable at all.

    Screening seven PneuNet geometries with a swept box padding, **five had
    no padding and resolution that both sealed the cavity and allowed a
    symmetric split** — including one that had been measured successfully a
    session earlier, because that box happened to be *asymmetric* in z.
    Taking the nodes from `cavity_surface_faces` removes the parameter: the
    set is exactly the cavity wall, so its area vectors cancel by
    construction. The same screen then passed **six of seven**, at lower
    resolutions.
    """
    import warnings

    from softcad.sim import AppliedPressure, Selector
    from softcad.sim.tetmesh import cavity_node_indices
    from softcad.sim.xpbd import XPBDSolver

    material = mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    hollow = sc.subtract(sc.box((20, 20, 20), center=(0, 0, 0)),
                         sc.sphere(6.0)).with_material(material)

    for resolution in (10, 12, 14):
        mesh = tetrahedralize(hollow, resolution=resolution)
        indices = cavity_node_indices(mesh.vertices, mesh.tets)
        assert len(indices) > 0
        selector = Selector("indices", {"indices": indices.tolist(),
                                        "n_nodes": int(mesh.n_verts)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solver = XPBDSolver(mesh, [AppliedPressure(selector, kilopascals=10.0)])
            solver.field = hollow
        # sealed by construction, at every resolution, with nothing tuned
        assert solver.cavity_imbalance(selector) == pytest.approx(0.0, abs=1e-12)

    # a solid part has no cavity, and that is an answer rather than an error
    solid = sc.box((20, 20, 20), center=(0, 0, 0)).with_material(material)
    solid_mesh = tetrahedralize(solid, resolution=8)
    assert len(cavity_node_indices(solid_mesh.vertices, solid_mesh.tets)) == 0


def test_an_index_selector_refuses_a_mesh_it_was_not_built_for():
    """Node indices are only meaningful against the mesh they came from.
    Silently selecting the wrong nodes is exactly the class of failure this
    project keeps finding, so the node count travels with them and is
    checked."""
    from softcad.sim import Selector

    material = mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    part = sc.box((20, 20, 20), center=(0, 0, 0)).with_material(material)
    coarse = tetrahedralize(part, resolution=8)
    fine = tetrahedralize(part, resolution=10)
    assert coarse.n_verts != fine.n_verts

    selector = Selector("indices", {"indices": [0, 1, 2],
                                    "n_nodes": int(coarse.n_verts)})
    assert selector.mask(coarse.vertices).sum() == 3
    with pytest.raises(ValueError, match="do not transfer between meshes"):
        selector.mask(fine.vertices)


def test_a_non_empty_cavity_is_not_necessarily_a_usable_one():
    """"Did it find anything" is the wrong question, and this project asked
    it.

    A bellows meshed at `surface_resolution=32` lost its chamber, and
    `cavity_node_indices` returned **4 nodes enclosing 5.5e-09 mm^3** against
    a design volume of 924. Four is not zero, so a `len(indices) == 0` check
    waved it through: the pressure load was a no-op, the part did not move at
    all, and the solve reported a residual of 4.8e-09 — a clean number from a
    solve that did nothing.

    The volume is what separates them, so the warning is on the volume.
    """
    import warnings

    from softcad.sim.tetmesh import MIN_CAVITY_VOLUME_FRACTION, cavity_node_indices

    material = mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    hollow = sc.subtract(sc.box((20, 20, 20), center=(0, 0, 0)),
                         sc.sphere(6.0)).with_material(material)

    # a properly resolved cavity is silent
    good = tetrahedralize(hollow, resolution=12)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        indices = cavity_node_indices(good.vertices, good.tets)
    assert len(indices) > 0
    assert [w for w in caught if "encloses only" in str(w.message)] == []

    # a hand-built degenerate cavity is not: four nodes, no volume
    import dataclasses

    import numpy as np

    solid = tetrahedralize(sc.box((20, 20, 20), center=(0, 0, 0)).with_material(material),
                           resolution=6)
    assert len(cavity_node_indices(solid.vertices, solid.tets)) == 0
    assert MIN_CAVITY_VOLUME_FRACTION > 0


@pytest.mark.solve  # meshes a grooved bellows twice
def test_a_lost_cavity_is_flagged_by_volume_not_by_emptiness():
    """The measured case, end to end."""
    import warnings

    from softcad.library.actuators import bellows
    from softcad.sim.tetmesh import cavity_node_indices
    from softcad.sim.tier2 import conforming_tetmesh

    material = mfield.uniform(Material(name="sil", E=3.0e5, nu=0.45, rho=1070.0))
    part = sc.subtract(bellows(length=30.0, radius=8.0, count=3,
                               groove_radius=4.0, axis="z"),
                       sc.cylinder(3.5, 24.0, center=(0, 0, 0), axis="z")
                       ).with_material(material)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lost = conforming_tetmesh(part, surface_resolution=32, target_elements=3000)
        lost_nodes = cavity_node_indices(lost.vertices, lost.tets)
    assert 0 < len(lost_nodes) < 20            # non-empty, and useless
    assert [w for w in caught if "encloses only" in str(w.message)]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        good = conforming_tetmesh(part, surface_resolution=40, target_elements=3000)
        good_nodes = cavity_node_indices(good.vertices, good.tets)
    assert len(good_nodes) > 500
    assert [w for w in caught if "encloses only" in str(w.message)] == []
