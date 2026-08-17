"""M3 Tier-1 solve: tetrahedralization, boundary conditions, and the XPBD
constitutive behaviour.

The load cases here have closed-form answers, which is the point: a soft-body
solver will happily produce smooth, plausible-looking motion while being
wrong by an order of magnitude, so "it looked like it bent" is not a test.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material, preset
from softcad.sim import (
    AppliedPressure,
    AppliedLoad,
    FixedSupport,
    Gravity,
    Selector,
    tetrahedralize,
)
from softcad.sim.tetmesh import (
    largest_face_connected_component,
    surface_faces,
    tet_volumes,
    tight_bounds,
)
from softcad.sim.xpbd import XPBDSolver


def _sample(E=593000.0, nu=0.45):
    return Material(name="test", E=E, nu=nu, rho=1080.0)


def _cube(size=20.0, material=None):
    return sc.box((size, size, size)).with_material(mfield.uniform(material or _sample()))


def _finger():
    """The gripper finger from the demos, in uniform Ecoflex."""
    soft = mfield.uniform(preset("ecoflex_00_30"))
    base = sc.box((20, 10, 8)).with_material(soft)
    tip = sc.Sketch.rectangle(20, 10).extrude(distance=40, taper_angle=15).with_material(soft)
    return sc.smooth_union(base, tip, k=3.0)


# --- tetrahedralization -------------------------------------------------


def test_tetmesh_captures_volume_and_stays_inside():
    part = _cube(20.0)
    mesh = tetrahedralize(part, resolution=8)
    volume = np.abs(tet_volumes(mesh.vertices, mesh.tets)).sum()
    # A cell is kept whole whenever its centroid is inside, so a stair-stepped
    # mesh slightly overshoots the true volume rather than matching it. What
    # matters is that it stays close: a coarse mesh off by a fifth would badly
    # misstate the part's stiffness.
    assert volume == pytest.approx(8000.0, rel=0.15)
    assert mesh.n_tets > 0
    assert mesh.tets.max() < mesh.n_verts


def test_slender_parts_keep_elements_through_the_thin_direction():
    """A single element through the thickness cannot represent a bending
    strain gradient, which made a beam read ~30x too compliant."""
    beam = sc.box((100, 10, 10), center=(50, 0, 0)).with_material(mfield.uniform(_sample()))
    mesh = tetrahedralize(beam, resolution=16)
    for axis in (1, 2):
        distinct = np.unique(np.round(mesh.vertices[:, axis], 6))
        assert len(distinct) >= 5  # >= 4 cells across


def test_tetmesh_has_no_debris_attached_only_by_a_vertex_or_edge():
    """Cells kept by a centroid test leave tets joined to the body by a
    single vertex or edge. Those hinge freely, so a load flings them off and
    — since callers read a max over vertices — they dominate the reported
    deflection. On this finger they reported 12mm while the structure bent
    1.7mm."""
    finger = _finger()
    mesh = tetrahedralize(finger, resolution=8)
    assert len(largest_face_connected_component(mesh.tets)) == mesh.n_tets


def test_finger_bending_is_near_analytic_beam_theory():
    """The M3 claim worth defending: the solved deflection is the structure's,
    not an artifact. A uniform-section Euler-Bernoulli estimate for this
    finger is ~1.0mm and ~1.4mm once shear is included; the real part tapers,
    which is more compliant still, so the truth sits a little above that."""
    finger = _finger()
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 2.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 32.0, "side": "above"}), force=(0.05, 0, 0)),
    ]
    mesh = tetrahedralize(finger, resolution=8)
    solver = XPBDSolver(mesh, bcs)
    solver.field = finger
    result = solver.solve_to_rest(max_steps=60)

    assert result.converged
    assert 0.8 < result.max_displacement < 4.0
    # and it must be a smooth cantilever arc, not a few flung vertices:
    # displacement should grow monotonically with height
    z = mesh.vertices[:, 2]
    bands = [result.displacement[(z > lo) & (z <= lo + 8), 0].mean() for lo in (2, 10, 18, 26)]
    assert bands == sorted(bands)


def test_tight_bounds_exclude_the_padding_meshing_needs():
    part = _cube(20.0)
    lo, hi = tight_bounds(part)
    assert np.all(np.asarray(lo) > -13.0)
    assert np.all(np.asarray(hi) < 13.0)


def test_material_is_sampled_per_tet_from_the_field():
    graded = sc.box((20, 10, 40), center=(0, 0, 20)).with_material(
        mfield.gradient(preset("pla"), preset("ecoflex_00_30"), start=0.0, end=40.0)
    )
    mesh = tetrahedralize(graded, resolution=10)
    centroid_z = mesh.vertices[mesh.tets].mean(axis=1)[:, 2]
    low = mesh.youngs_modulus[centroid_z < 10]
    high = mesh.youngs_modulus[centroid_z > 30]
    # Only several-fold, not the ~50000x ratio of the endpoint materials:
    # under Voigt mixing even a mostly-elastomer blend is dominated by its
    # stiff phase, so the graded end is still hundreds of MPa.
    assert low.mean() > high.mean() * 5


# --- selectors ----------------------------------------------------------


def test_selectors_are_predicates_that_survive_remeshing():
    """Selectors must re-evaluate against whatever mesh exists, since the
    tet mesh is rebuilt on every parameter edit and vertex indices from a
    previous build are meaningless."""
    part = _cube(20.0)
    sel = Selector("half_space", {"axis": "z", "value": -5.0, "side": "below"})

    coarse = tetrahedralize(part, resolution=6)
    fine = tetrahedralize(part, resolution=12)

    for mesh in (coarse, fine):
        mask = sel.mask(mesh.vertices)
        assert mask.any() and not mask.all()
        assert mesh.vertices[mask][:, 2].max() <= -5.0 + 1e-9


def test_box_and_sphere_selectors():
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 30.0]])
    assert Selector("box", {"lo": [-1, -1, -1], "hi": [1, 1, 1]}).mask(pts).tolist() == [True, False, False]
    assert Selector("sphere", {"center": [0, 0, 0], "radius": 11.0}).mask(pts).tolist() == [True, True, False]
    assert Selector("all", {}).mask(pts).all()


# --- constitutive behaviour --------------------------------------------


def _uniaxial_strain(E, force, nu=0.45, quality="accurate"):
    """Pull a cube along z and measure the interior axial strain, away from
    the clamped and loaded slabs."""
    size = 20.0
    part = _cube(size, _sample(E=E, nu=nu))
    mesh = tetrahedralize(part, resolution=5)
    width = mesh.vertices[:, 0].max() - mesh.vertices[:, 0].min()
    area = (width * 1e-3) ** 2

    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": -8.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 8.0, "side": "above"}), force=(0, 0, force)),
    ]
    solver = XPBDSolver(mesh, bcs, quality=quality)
    result = solver.solve_to_rest(max_steps=60)

    z = mesh.vertices[:, 2]
    interior = (z > -6) & (z < 6)
    measured = np.polyfit(z[interior], result.displacement[interior, 2], 1)[0]
    expected = (force / area) / E
    return measured, expected, result


def test_uniaxial_tension_matches_analytic_stiffness():
    measured, expected, _ = _uniaxial_strain(E=593000.0, force=2.0)
    assert measured / expected == pytest.approx(1.0, abs=0.15)


def test_stiffness_tracks_youngs_modulus():
    """The property the whole tool depends on: a stiffer material must
    actually deform proportionally less, or materials cannot be compared."""
    soft, soft_exp, _ = _uniaxial_strain(E=300000.0, force=2.0)
    stiff, stiff_exp, _ = _uniaxial_strain(E=1200000.0, force=2.0)
    assert soft > stiff
    assert (soft / stiff) == pytest.approx(4.0, rel=0.35)
    for measured, expected in ((soft, soft_exp), (stiff, stiff_exp)):
        assert measured / expected == pytest.approx(1.0, abs=0.2)


def test_deformation_is_proportional_to_load():
    small, _, _ = _uniaxial_strain(E=593000.0, force=1.0)
    large, _, _ = _uniaxial_strain(E=593000.0, force=2.0)
    assert (large / small) == pytest.approx(2.0, rel=0.2)


def test_elements_never_invert():
    """Inversion is unrecoverable, so it must not happen even under a load
    heavy enough to be well outside the small-strain regime."""
    part = _cube(20.0)
    mesh = tetrahedralize(part, resolution=5)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": -8.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 8.0, "side": "above"}), force=(6.0, 0, 20.0)),
    ]
    solver = XPBDSolver(mesh, bcs)
    solver.solve_to_rest(max_steps=60)
    F = solver._deformation_gradient(solver.positions, np.arange(mesh.n_tets))
    assert np.isfinite(F).all()
    assert np.linalg.det(F).min() > 0.0


def test_unloaded_body_stays_at_rest():
    part = _cube(20.0)
    mesh = tetrahedralize(part, resolution=5)
    solver = XPBDSolver(mesh, [FixedSupport(Selector("half_space", {"axis": "z", "value": -8.0, "side": "below"}))])
    result = solver.solve_to_rest(max_steps=30)
    assert result.max_displacement < 0.05


def test_fixed_vertices_do_not_move():
    part = _cube(20.0)
    mesh = tetrahedralize(part, resolution=5)
    support = FixedSupport(Selector("half_space", {"axis": "z", "value": -8.0, "side": "below"}))
    bcs = [
        support,
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 8.0, "side": "above"}), force=(2.0, 0, 4.0)),
    ]
    solver = XPBDSolver(mesh, bcs)
    result = solver.solve_to_rest(max_steps=40)
    pinned = support.selector.mask(mesh.vertices)
    # 1e-4 mm, not 0: the default backend solves in float32, so a pinned
    # vertex round-trips to within ~1e-7 mm of its rest position. That is
    # precision noise, not motion — a support that had actually failed would
    # move by a visible fraction of the part, orders of magnitude above this.
    assert np.abs(result.displacement[pinned]).max() < 1e-4


def test_internal_pressure_pushes_a_cavity_wall_outward():
    """The sign that decides whether a pneumatic actuator inflates or
    implodes. The field's gradient points out of the solid and therefore
    *into* a cavity, so pressure — which pushes the solid away from the fluid
    — must act along the negative gradient. Using the gradient directly
    collapsed every chamber, which is backwards for the entire class of
    device this tool exists to design.
    """
    inner_radius, outer_radius = 14.0, 20.0
    shell = sc.subtract(sc.sphere(outer_radius), sc.sphere(inner_radius)).with_material(
        mfield.uniform(_sample(E=2.0e5))
    )
    mesh = tetrahedralize(shell, resolution=16)
    cavity = Selector("sphere", {"center": [0, 0, 0], "radius": inner_radius + 1.2})

    solver = XPBDSolver(mesh, [FixedSupport(Selector("box", {"lo": [-30, -30, -30], "hi": [30, 30, -18]})),
                               AppliedPressure(cavity, kilopascals=20.0)])
    solver.field = shell
    forces = solver._external_forces()

    selected = cavity.mask(mesh.vertices)
    assert selected.any()
    points = mesh.vertices[selected]
    outward = points / np.maximum(np.linalg.norm(points, axis=1, keepdims=True), 1e-9)
    radial = np.einsum("ij,ij->i", forces[selected], outward)
    assert radial.mean() > 0


def test_pressure_area_vectors_come_from_the_mesh_itself():
    """Nodal pressure force is `P * A * n`, and both factors have to come from
    the *same* surface. Taking area from the stair-stepped mesh while taking
    direction from the exact SDF gradient over-counts — a staircase around a
    sphere has 1.5x its area — and measured 2.18x the closed-form answer.
    Using each facet's own area-weighted normal makes the faceting cancel:
    `sum(A_i n_i)` over a closed surface depends only on the enclosed volume.
    """
    part = _cube(20.0)
    mesh = tetrahedralize(part, resolution=8)
    solver = XPBDSolver(mesh, [])
    vectors = solver._node_area_vectors()

    boundary = np.unique(surface_faces(mesh.tets))
    interior = np.setdiff1d(np.arange(mesh.n_verts), boundary)

    assert np.linalg.norm(vectors[boundary], axis=1).min() > 0
    if len(interior):
        assert np.allclose(vectors[interior], 0.0)

    # magnitudes sum to the cube's real surface area, in m^2
    assert np.linalg.norm(vectors, axis=1).sum() == pytest.approx(6 * (20e-3) ** 2, rel=0.25)
    # and over a closed surface the vectors cancel, which is exactly the
    # property that makes a faceted mesh carry the right total pressure load
    assert np.linalg.norm(vectors.sum(axis=0)) < 1e-9


def test_a_clipped_cavity_selection_is_flagged():
    """The most expensive mistake pressure makes, and the quietest.

    A sealed chamber's surface cancels to zero, so it feels no *net* force —
    it inflates through differential stiffness. A selector that misses part of
    the cavity wall leaves the rest uncancelled, and the model gets a large
    net shove instead. On this finger a box 1mm short of the chamber floor
    measured 8.8% unbalanced and produced a confident +45.9mm curl against
    -0.5mm properly enclosed: a hundredfold error from a millimetre, with
    nothing in the output looking wrong.

    The band matters as much as the check. A fully open face is a legitimate
    thing to pressurize and is ~100% unbalanced, so warning on *any* imbalance
    would be noise; only the nearly-but-not-quite-closed middle is suspect.
    """
    import warnings as _warnings

    from softcad.library import finger_actuator

    finger = finger_actuator(
        length=60, width=20, height=15, wall=2.0, chamber_count=5,
        chamber_gap=2.0, strain_limiting_layer=4.0,
    ).with_material(mfield.uniform(preset("ecoflex_00_30")))
    # Resolution matters here: the grid decides where the chamber walls land,
    # so a box that encloses the cavity at one resolution can clip it at
    # another. That is the point of the check rather than a flaw in it.
    mesh = tetrahedralize(finger, resolution=24)

    def warned(box):
        solver = XPBDSolver(mesh, [AppliedPressure(Selector("box", box), kilopascals=25.0)])
        solver.field = finger
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            solver._external_forces()
        return any("unbalanced" in str(w.message) for w in caught)

    # chambers span z about [-3.5, 5.5]; this box stops short of the floor
    assert warned({"lo": [-28, -8.5, -3.0], "hi": [28, 8.5, 6.0]})
    # enclosing the whole cavity cancels exactly
    assert not warned({"lo": [-28, -9.0, -6.0], "hi": [28, 9.0, 6.5]})
    # and a deliberately open outer face is not second-guessed
    assert not warned({"lo": [-40, -40, 7.0], "hi": [40, 40, 9.0]})


@pytest.mark.slow
def test_pressurized_shell_matches_lame_thick_wall_theory():
    """The quantitative pressure check, against an exact elasticity solution.

    A thick-walled sphere is used rather than a thin one on purpose: the first
    attempt at this test used a 2mm wall on a grid whose cells were 2.75mm, so
    there was *less than one element through the wall* and the geometry was
    not represented at all. The test passed anyway, for the wrong reason.
    """
    inner, outer = 14.0, 20.0
    E, nu, pressure_pa = 2.0e5, 0.45, 20.0e3

    shell = sc.subtract(sc.sphere(outer), sc.sphere(inner)).with_material(
        mfield.uniform(Material(name="shell", E=E, nu=nu, rho=1080.0))
    )
    mesh = tetrahedralize(shell, resolution=16)
    radius = np.linalg.norm(mesh.vertices, axis=1)

    a, b = inner * 1e-3, outer * 1e-3
    expected_mm = (pressure_pa / E) * (a ** 3 * b / (b ** 3 - a ** 3)) * ((1 - 2 * nu) + (1 + nu) / 2) * 1000

    bcs = [
        FixedSupport(Selector("box", {"lo": [-30, -30, -30], "hi": [30, 30, -outer + 2.0]})),
        AppliedPressure(Selector("sphere", {"center": [0, 0, 0], "radius": inner + 1.2}),
                        kilopascals=pressure_pa / 1000),
    ]
    solver = XPBDSolver(mesh, bcs, quality="accurate")
    solver.field = shell
    result = solver.solve_to_rest(max_steps=120)

    at_outer = radius > outer - 1.0
    grew_by = float((np.linalg.norm(result.positions, axis=1)[at_outer] - radius[at_outer]).mean())

    assert result.converged
    assert grew_by > 0                                  # inflates, not collapses
    assert grew_by / expected_mm == pytest.approx(1.0, abs=0.3)


def test_gravity_pulls_along_its_direction():
    part = _cube(20.0, _sample(E=80000.0))
    mesh = tetrahedralize(part, resolution=5)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 8.0, "side": "above"})),
        Gravity(magnitude=9.81, direction=(0.0, 0.0, -1.0)),
    ]
    solver = XPBDSolver(mesh, bcs)
    result = solver.solve_to_rest(max_steps=40)
    free = mesh.vertices[:, 2] < -8.0
    assert result.displacement[free, 2].mean() < 0


def test_jax_and_numpy_backends_agree():
    """The JAX kernel is an execution-speed change only, so it has to produce
    the numpy reference's answer — otherwise the fast path everyone actually
    runs would be unvalidated."""
    part = _cube(20.0)
    mesh = tetrahedralize(part, resolution=5)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": -8.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 8.0, "side": "above"}), force=(0.5, 0, 2.0)),
    ]
    results = {}
    for backend in ("numpy", "jax"):
        solver = XPBDSolver(mesh, bcs, substeps=8, iterations=6, backend=backend)
        results[backend] = solver.solve_to_rest(max_steps=10)

    # ~1e-4 relative, which is float32 agreement: the JAX path runs in
    # single precision by choice (see its module docstring). Tighter than
    # this would only be testing the float width; looser would let a real
    # divergence in the physics slip through.
    assert results["jax"].max_displacement == pytest.approx(results["numpy"].max_displacement, rel=1e-3)
    np.testing.assert_allclose(results["jax"].positions, results["numpy"].positions, rtol=1e-3, atol=1e-5)


def test_graph_coloring_never_puts_two_neighbours_in_one_color():
    """Colored Gauss-Seidel is only equivalent to the sequential solve if no
    color contains tets sharing a vertex. If it did, those corrections would
    overshoot and the material's stiffness would track mesh valence, not E."""
    mesh = tetrahedralize(_finger(), resolution=6)
    solver = XPBDSolver(mesh, [])
    seen = 0
    for group in solver.color_groups:
        verts = mesh.tets[group].reshape(-1)
        assert len(np.unique(verts)) == len(verts)
        seen += len(group)
    assert seen == mesh.n_tets  # every tet is colored exactly once


def test_unknown_quality_is_rejected():
    mesh = tetrahedralize(_cube(20.0), resolution=5)
    with pytest.raises(ValueError, match="quality"):
        XPBDSolver(mesh, [], quality="instant")
