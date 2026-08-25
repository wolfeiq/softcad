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


def test_the_mesher_produces_exactly_half_its_tets_inverted(solid, hollow):
    """The root cause, and it is systematic rather than incidental: the Kuhn
    subdivision emits one inverted tet for every positively oriented one."""
    for mesh in (solid, hollow):
        signed = tet_volumes(mesh.vertices, mesh.tets)
        assert int((signed < 0).sum()) == int((signed > 0).sum())
        assert int((signed < 0).sum()) == len(signed) // 2


def test_unoriented_faces_cancel_instead_of_summing(solid):
    """The bug this exposed. `surface_faces` winds each triangle from fixed
    local orderings, which is outward only for a positively oriented tet —
    so half of them point inward and a surface integral very nearly
    cancels. The signed volume of a 20mm box comes out ~0 instead of 8000.
    """
    raw = enclosed_volume(solid.vertices, surface_faces(solid.tets))
    assert abs(raw) < 1.0                       # ~0, not ~8000

    fixed = enclosed_volume(solid.vertices,
                            oriented_surface_faces(solid.vertices, solid.tets))
    assert fixed > 7000.0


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
