"""M3 Tier-1 solve: tetrahedralization, boundary conditions, and the XPBD
constitutive behaviour.

The load cases here have closed-form answers, which is the point: a soft-body
solver will happily produce smooth, plausible-looking motion while being
wrong by an order of magnitude, so "it looked like it bent" is not a test.
"""

import warnings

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


@pytest.mark.solve  # measured 84s
def test_uniaxial_tension_matches_analytic_stiffness():
    measured, expected, _ = _uniaxial_strain(E=593000.0, force=2.0)
    assert measured / expected == pytest.approx(1.0, abs=0.15)


@pytest.mark.solve  # measured 167s
def test_stiffness_tracks_youngs_modulus():
    """The property the whole tool depends on: a stiffer material must
    actually deform proportionally less, or materials cannot be compared."""
    soft, soft_exp, _ = _uniaxial_strain(E=300000.0, force=2.0)
    stiff, stiff_exp, _ = _uniaxial_strain(E=1200000.0, force=2.0)
    assert soft > stiff
    assert (soft / stiff) == pytest.approx(4.0, rel=0.35)
    for measured, expected in ((soft, soft_exp), (stiff, stiff_exp)):
        assert measured / expected == pytest.approx(1.0, abs=0.2)


@pytest.mark.solve  # measured 167s
def test_deformation_is_proportional_to_load():
    small, _, _ = _uniaxial_strain(E=593000.0, force=1.0)
    large, _, _ = _uniaxial_strain(E=593000.0, force=2.0)
    assert (large / small) == pytest.approx(2.0, rel=0.2)


@pytest.mark.solve  # measured 20s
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


@pytest.mark.solve  # measured 21s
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


def _cantilever_deflection(E, nu, force=0.02, poisson_override="default"):
    """80mm cantilever, 12x20mm section, tip load in +x. Returns (solved, analytic)."""
    beam = sc.box((12, 20, 80), center=(0, 0, 40)).with_material(
        mfield.uniform(Material(name="beam", E=E, nu=nu, rho=1070.0))
    )
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 72.0, "side": "above"}),
                    force=(force, 0, 0)),
    ]
    mesh = tetrahedralize(beam, resolution=8)
    kwargs = {} if poisson_override == "default" else {"poisson_override": poisson_override}
    solver = XPBDSolver(mesh, bcs, quality="accurate", **kwargs)
    solver.field = beam

    L = 74.0                                   # free length, mm
    E_mpa = E * 1e-6                           # Pa -> N/mm^2
    I = 20.0 * 12.0 ** 3 / 12.0                # mm^4, bending about the 12mm depth
    G = E_mpa / (2.0 * (1.0 + nu))
    analytic = force * L ** 3 / (3.0 * E_mpa * I) + force * L / ((5.0 / 6.0) * G * 240.0)
    return float(solver.solve_to_rest(max_steps=150).max_displacement), analytic


@pytest.mark.solve  # measured 116s
def test_silicone_poisson_ratio_does_not_wreck_the_solve():
    """Regression: every other closed-form check in this file runs at nu=0.45,
    but every *material preset* ships the physical nu~0.499 of a real
    silicone. Solving there directly gave 0.19x the analytic deflection --
    far outside the documented 0.36-0.56x band -- because lambda/mu runs to
    ~500 and the volume term will not converge on a real-time budget.

    The tier was validated only in the regime where it works, so nothing
    failed. `DEFAULT_POISSON` caps the value; this pins that it is applied.
    """
    solved, analytic = _cantilever_deflection(E=6.89e4, nu=0.499)
    assert 0.36 <= solved / analytic <= 0.60, f"{solved:.3f}mm vs {analytic:.3f}mm analytic"


@pytest.mark.solve  # measured 216s
def test_ranking_two_silicones_survives_their_true_poisson_ratio():
    """The property the whole material comparison rests on. Solved at the raw
    nu=0.499 these presets carry, an 8.6x modulus gap read as 4.0x -- a
    ranking wrong by more than half, and wrong in a direction that makes
    stiff materials look closer to soft ones than they are."""
    soft, soft_exact = _cantilever_deflection(E=6.89e4, nu=0.499)
    stiff, stiff_exact = _cantilever_deflection(E=5.93e5, nu=0.499)

    assert soft_exact / stiff_exact == pytest.approx(8.61, rel=0.01)   # 1/E, exactly
    assert soft / stiff == pytest.approx(8.61, rel=0.20)


def test_poisson_override_is_a_cap_not_a_replacement():
    """A genuinely compressible material must keep its own value rather than
    being pushed *up* to the cap."""
    foam = tetrahedralize(_cube(20.0, _sample(E=1.0e5, nu=0.2)), resolution=5)
    solver = XPBDSolver(foam, [])
    assert float(np.max(solver.mesh.poisson_ratio)) == pytest.approx(0.2)
    lam_expected = 1.0e5 * 0.2 / ((1.2) * (1.0 - 0.4))
    assert float(np.max(solver.lam)) == pytest.approx(lam_expected, rel=1e-6)


@pytest.mark.solve  # measured 231s
def test_poisson_override_can_be_disabled():
    """Opting out is allowed and documented; it simply costs accuracy."""
    raw, _ = _cantilever_deflection(E=6.89e4, nu=0.499, poisson_override=None)
    capped, _ = _cantilever_deflection(E=6.89e4, nu=0.499)
    assert raw < capped   # uncapped locks up and under-deflects


def test_warns_when_material_is_stiffer_than_tier1_can_resolve():
    """The error here is in the dangerous direction: above the ceiling the
    constraint approaches a rigid one that a finite iteration budget cannot
    enforce, so the material stops getting stiffer and a rigid part comes out
    *too soft*. Measured 5x too much deflection at 26 MPa."""
    from softcad.sim.xpbd import TIER1_STIFFNESS_CEILING

    stiff = tetrahedralize(_cube(20.0, _sample(E=26.0e6, nu=0.45)), resolution=5)
    with pytest.warns(RuntimeWarning, match="ceiling"):
        XPBDSolver(stiff, [])

    soft = tetrahedralize(_cube(20.0, _sample(E=TIER1_STIFFNESS_CEILING / 10, nu=0.45)), resolution=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        XPBDSolver(soft, [])       # a silicone must not trip it


# --- contact -------------------------------------------------------------


def _floor_at(z0):
    """Everything below z0 is solid, as an SDF: negative inside."""
    from softcad.fields.core import Field

    return Field(lambda p: p[..., 2] - z0)


@pytest.mark.solve  # measured 50s
def test_resting_block_pushes_back_with_its_own_weight():
    """Newton's third law, which is exact and needs no elasticity solution.

    This is the check that makes `contact_force()` trustworthy enough to
    report as grip force. It fails loudly if the projection is scaled
    wrongly, applied to the wrong nodes, or accumulated across substeps —
    that last one would make the reported force scale with the quality
    setting, and a force that changes when you refine the solve is not a
    force.
    """
    from softcad.sim.boundary import Contact
    from softcad.sim.tetmesh import tet_volumes
    from softcad.sim.xpbd import MM_TO_M

    rho, size, floor_z = 1070.0, 20.0, 8.0
    block = sc.box((size, size, size), center=(0, 0, size)).with_material(
        mfield.uniform(Material(name="soft", E=3.0e5, nu=0.45, rho=rho))
    )
    mesh = tetrahedralize(block, resolution=6)
    solver = XPBDSolver(
        mesh,
        [Gravity(magnitude=9.81, direction=(0, 0, -1)),
         Contact(obstacle=_floor_at(floor_z), friction=0.5)],
        quality="preview",
    )
    solver.field = block
    settled = solver.solve_to_rest(max_steps=120)

    # Newton's third law holds *at rest*. A block still settling carries a net
    # force, so the identity below is not one and the test would be measuring a
    # transient. It reaches rest at 24 of 120 steps today, so this guard costs
    # nothing — but the result was previously discarded, and a stiffer
    # material, a finer mesh or a different quality setting could stop it
    # converging while the 8% tolerance still passed.
    assert settled.converged, (
        f"the block never came to rest ({settled.iterations} of 120 steps), so "
        "contact force is a transient and cannot equal the weight"
    )

    volume_m3 = float(np.abs(tet_volumes(mesh.vertices * MM_TO_M, mesh.tets)).sum())
    weight = rho * volume_m3 * 9.81
    force = solver.contact_force()

    assert force[2] == pytest.approx(weight, rel=0.08)
    # a level floor under a symmetric block cannot push it sideways
    assert abs(force[0]) < 0.02 * weight
    assert abs(force[1]) < 0.02 * weight


@pytest.mark.solve  # measured 50s
def test_contact_keeps_the_part_out_of_the_obstacle():
    """The claim the constraint actually makes. A solver that reported a
    plausible reaction force while letting nodes sit inside the floor would
    pass the force check above and still be useless."""
    from softcad.sim.boundary import Contact
    from softcad.sim.xpbd import MM_TO_M

    floor_z = 8.0
    block = sc.box((20.0, 20.0, 20.0), center=(0, 0, 20.0)).with_material(
        mfield.uniform(Material(name="soft", E=3.0e5, nu=0.45, rho=1070.0))
    )
    mesh = tetrahedralize(block, resolution=6)
    solver = XPBDSolver(
        mesh,
        [Gravity(magnitude=9.81, direction=(0, 0, -1)),
         Contact(obstacle=_floor_at(floor_z), friction=0.5)],
        quality="preview",
    )
    solver.field = block
    solver.solve_to_rest(max_steps=120)

    below = (solver.positions / MM_TO_M)[:, 2].min() - floor_z
    assert below > -0.05, f"deepest node {below:.4f}mm below the floor"
    assert solver.contact_nodes().any()


@pytest.mark.solve  # measured 64s
def test_without_an_obstacle_the_same_block_falls_through():
    """The invariance that shows the floor is doing the work, rather than
    the block happening to stop where it started."""
    from softcad.sim.xpbd import MM_TO_M

    block = sc.box((20.0, 20.0, 20.0), center=(0, 0, 20.0)).with_material(
        mfield.uniform(Material(name="soft", E=3.0e5, nu=0.45, rho=1070.0))
    )
    mesh = tetrahedralize(block, resolution=6)
    solver = XPBDSolver(mesh, [Gravity(magnitude=9.81, direction=(0, 0, -1))], quality="preview")
    solver.field = block
    solver.solve_to_rest(max_steps=60)

    assert (solver.positions / MM_TO_M)[:, 2].min() < 8.0


def test_contact_forces_the_backend_that_implements_it():
    """The XLA kernel has no contact term, so leaving it selected would
    return a smooth, converged solve of the part passing straight through the
    obstacle — a silently ignored boundary condition."""
    from softcad.sim.boundary import Contact

    mesh = tetrahedralize(_cube(20.0), resolution=5)
    assert XPBDSolver(mesh, [], backend="jax").backend == "jax"
    assert XPBDSolver(mesh, [Contact(obstacle=_floor_at(0.0))], backend="jax").backend == "numpy"


def test_mirror_symmetry_error_reports_the_noise_floor():
    """A symmetric part must deform symmetrically, so any asymmetric part of
    the answer is error — which makes a symmetric control the cheapest noise
    floor available. This reports how much of that floor the mesh is
    responsible for.

    Measured on a mirror-symmetric PneuNet body: 95.3% of nodes had no mirror
    partner within 0.01mm and mean offset was 0.411mm, while the volume
    either side of the plane matched to 0.2%. Geometry faithful,
    discretisation not — and that put a floor under a curl measurement that
    no element order could lift.
    """
    from softcad.sim.tetmesh import mirror_symmetry_error

    # The background grid is axis-aligned and built symmetrically about the
    # origin, so a centred box should mirror almost exactly. This pins the
    # diagnostic against a case where the answer is known.
    part = _cube(20.0)
    grid = tetrahedralize(part, resolution=8)
    clean = mirror_symmetry_error(grid, axis="z")
    assert clean["mean"] < 0.05
    assert clean["count_imbalance"] < 0.02

    # Shifting the part off the mirror plane must break it, or the metric is
    # measuring nothing.
    offset = sc.box((20, 20, 20), center=(0, 0, 6.0)).with_material(
        mfield.uniform(_sample())
    )
    shifted = mirror_symmetry_error(tetrahedralize(offset, resolution=8), axis="z")
    assert shifted["mean"] > clean["mean"] * 5


def test_unbalanced_cavity_is_flagged_whatever_broke_it():
    """A pressure load whose area vectors do not cancel is not a sealed
    cavity, and the answer that follows is smooth, converged and wrong.

    Two different faults produce it and the guard has to catch both. A
    *selector* missing part of the wall gave +45.9mm of curl against −0.5mm
    properly enclosed — a hundredfold error from a millimetre. A *mesh* too
    coarse to keep the wall intact does the same thing: on a 2.5mm wall, 1.3
    grid cells through it measured 17.6% unbalanced with a 10N net shove,
    where 2.0 cells sealed it to 5e-21.

    Tier 1 had this check; Tier 2 and the P2 solver did not, which is how a
    perforated chamber got treated as an inflating one.
    """
    import numpy as np

    from softcad.sim.boundary import (
        AppliedPressure,
        CLIPPED_CAVITY_BAND,
        warn_if_cavity_is_unbalanced,
    )

    bc = AppliedPressure(Selector("all", {}), kilopascals=10.0)
    low, high = CLIPPED_CAVITY_BAND

    # sealed: opposing faces cancel exactly
    sealed = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert warn_if_cavity_is_unbalanced(bc, sealed) == pytest.approx(0.0, abs=1e-12)

    # partly open: inside the band, must warn
    clipped = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [-0.7, 0.0, 0.0]])
    with pytest.warns(RuntimeWarning, match="unbalanced"):
        imbalance = warn_if_cavity_is_unbalanced(bc, clipped)
    assert low < imbalance < high

    # a fully open face is a legitimate thing to pressurise and reads ~100%
    # unbalanced; warning on it would be noise, so the band has an upper end
    open_face = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert warn_if_cavity_is_unbalanced(bc, open_face) == pytest.approx(1.0)


def _sliding_block(lateral_force, mu=0.5, size=20.0, rho=1070.0, floor_z=8.0):
    """A block on a floor with a sideways pull. Returns (solver, weight)."""
    from softcad.sim.boundary import Contact
    from softcad.sim.tetmesh import tet_volumes
    from softcad.sim.xpbd import MM_TO_M

    block = sc.box((size, size, size), center=(0, 0, size)).with_material(
        mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=rho))
    )
    mesh = tetrahedralize(block, resolution=6)
    weight = rho * float(np.abs(tet_volumes(mesh.vertices * MM_TO_M, mesh.tets)).sum()) * 9.81
    bcs = [
        Gravity(magnitude=9.81, direction=(0, 0, -1)),
        Contact(obstacle=_floor_at(floor_z), friction=mu),
        AppliedLoad(
            Selector("half_space", {"axis": "z", "value": size + size / 2 - 2.0, "side": "above"}),
            force=(lateral_force, 0, 0),
        ),
    ]
    solver = XPBDSolver(mesh, bcs, quality="preview")
    solver.field = block
    solver.solve_to_rest(max_steps=150)
    return solver, weight, mesh


@pytest.mark.solve  # measured 458s
def test_friction_saturates_at_the_coulomb_cone():
    """Coulomb's law, which is exact: the surface supplies at most `mu * N`
    of tangential force, so a grip holds below that and slides above it.

    This is what makes `payload_capacity` a number rather than an estimate.
    Measured across the threshold at mu=0.5: lateral drift went 0.47mm at
    0.8x the slip load to 146mm at 1.2x — a 300x jump — while the tangential
    reaction stopped tracking the applied load and pinned at exactly `mu*N`.

    Sweeping the load matters here rather than testing one point: a solver
    whose friction never let go would pass any single sub-threshold case.
    """
    from softcad.sim.xpbd import MM_TO_M

    mu = 0.5
    _, weight, _ = _sliding_block(0.0, mu=mu)
    threshold = mu * weight

    below, _, mesh_b = _sliding_block(0.8 * threshold, mu=mu)
    above, _, mesh_a = _sliding_block(1.2 * threshold, mu=mu)

    drift_below = abs(float((below.positions / MM_TO_M - mesh_b.vertices)[:, 0].mean()))
    drift_above = abs(float((above.positions / MM_TO_M - mesh_a.vertices)[:, 0].mean()))
    assert drift_below < 2.0                       # elastic shear, not sliding
    assert drift_above > 20.0                      # gone
    assert drift_above > 20 * drift_below

    # and the reaction must saturate at the cone rather than keep climbing
    split = above.contact_force_split()
    normal = float(np.linalg.norm(split["normal"]))
    tangential = float(np.linalg.norm(split["tangential"]))
    assert tangential == pytest.approx(mu * normal, rel=0.05)


@pytest.mark.solve  # measured 100s
def test_normal_force_does_not_contaminate_with_lateral_load():
    """The split has to be a real decomposition. If lateral load leaked into
    the normal component, payload capacity would rise the harder you pulled
    sideways — which reads exactly backwards."""
    quiet, _, _ = _sliding_block(0.0)
    pulled, _, _ = _sliding_block(0.02)

    n_quiet = float(np.linalg.norm(quiet.contact_force_split()["normal"]))
    n_pulled = float(np.linalg.norm(pulled.contact_force_split()["normal"]))
    assert n_pulled == pytest.approx(n_quiet, rel=0.02)


@pytest.mark.solve  # measured 49s
def test_payload_capacity_reports_mu_times_normal_over_g():
    """Capacity is the holdable weight over g. On a block resting under its
    own weight that is simply `mu * m`."""
    mu = 0.5
    solver, weight, _ = _sliding_block(0.0, mu=mu)
    payload = solver.payload_capacity()

    assert payload["normal_force"] == pytest.approx(weight, rel=0.05)
    assert payload["capacity_kg"] == pytest.approx(mu * weight / 9.81, rel=0.05)
    assert payload["holding"] is True
    assert payload["margin"] > 0


@pytest.mark.solve  # measured 361s
def test_payload_reports_not_holding_once_the_cone_is_reached():
    """`friction_demand` saturates at `mu`, and that is why `holding` keeps a
    margin rather than testing `demand < mu` strictly.

    Measured: demand read 0.500 at both 1.2x and 2.0x the slip load while the
    block drifted 146mm and 626mm. Once the surface is fully mobilised the
    number stops rising, so it cannot distinguish "exactly at the limit" from
    "sliding freely" — and the saturated value lands a hair under `mu` in
    floating point, which made a strict comparison report a sliding block as
    holding. For a payload figure the only safe error is toward "it will drop
    this".
    """
    mu = 0.5
    _, weight, _ = _sliding_block(0.0, mu=mu)
    slipping, _, _ = _sliding_block(1.5 * mu * weight, mu=mu)
    payload = slipping.payload_capacity()

    assert payload["friction_demand"] >= mu * 0.95
    assert payload["holding"] is False
    assert payload["margin"] <= 0.05


def _squeezed_u(bcs_extra=(), resolution=14):
    """Two arms rising from a base, pushed together hard enough to meet."""
    gap, arm_w, arm_h, base_h = 6.0, 5.0, 34.0, 6.0
    left = sc.box((arm_w, 14, arm_h), center=(-(gap / 2 + arm_w / 2), 0, base_h + arm_h / 2))
    right = sc.box((arm_w, 14, arm_h), center=(+(gap / 2 + arm_w / 2), 0, base_h + arm_h / 2))
    base = sc.box((2 * arm_w + gap, 14, base_h), center=(0, 0, base_h / 2))
    part = sc.union(sc.union(left, right), base).with_material(
        mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    )
    mesh = tetrahedralize(part, resolution=resolution)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": base_h * 0.6, "side": "below"})),
        AppliedLoad(
            Selector("half_space", {"axis": "z", "value": base_h + arm_h * 0.75, "side": "above"}),
            force=(0.9, 0, 0),
        ),
        *bcs_extra,
    ]
    solver = XPBDSolver(mesh, bcs, quality="preview")
    solver.field = part
    result = solver.solve_to_rest(max_steps=140)
    return solver, mesh, result, (gap, base_h, arm_h)


def _closest_approach_between_arms(mesh, positions_mm, gap, base_h, arm_h):
    from scipy.spatial import cKDTree

    from softcad.sim.tetmesh import surface_faces

    surface = np.unique(surface_faces(mesh.tets))
    high = mesh.vertices[:, 2] > base_h + arm_h * 0.4
    left = np.array([n for n in surface if mesh.vertices[n, 0] < -gap / 2 and high[n]])
    right = np.array([n for n in surface if mesh.vertices[n, 0] > gap / 2 and high[n]])
    distances, _ = cKDTree(positions_mm[right]).query(positions_mm[left], k=1)
    return float(distances.min())


@pytest.mark.solve  # measured 133s
def test_self_contact_keeps_the_part_out_of_itself():
    """A gripper is mostly self-contact: a finger curling onto its own base,
    two fingers meeting on an object. Without it they interpenetrate silently
    while still reporting a converged solve and a plausible grip force.

    Paired against the same part with the constraint removed, because either
    half alone proves nothing — a gap that stays open might only mean the
    load was too weak to close the arms.
    """
    from softcad.sim.boundary import SelfContact
    from softcad.sim.xpbd import MM_TO_M

    thickness = 1.5
    free, mesh_f, res_f, (gap, base_h, arm_h) = _squeezed_u()
    held, mesh_h, res_h, _ = _squeezed_u((SelfContact(thickness=thickness),))

    without = _closest_approach_between_arms(mesh_f, free.positions / MM_TO_M, gap, base_h, arm_h)
    with_it = _closest_approach_between_arms(mesh_h, held.positions / MM_TO_M, gap, base_h, arm_h)

    # the load really does close the arms past the thickness
    assert without < thickness
    # and the constraint holds them apart at roughly it
    assert with_it >= thickness * 0.9
    assert with_it > without


@pytest.mark.solve  # measured 133s
def test_self_contact_does_not_inflate_the_part():
    """The failure this constraint invites. Every surface node has
    neighbours nearer than any plausible thickness, so without dropping them
    topologically the surface pushes against itself everywhere at once and
    the part swells — which reads as a material property rather than a bug,
    and comes with a perfectly healthy-looking contact gap.
    """
    from softcad.sim.boundary import SelfContact

    free, _, res_free, _ = _squeezed_u()
    held, _, res_held, _ = _squeezed_u((SelfContact(thickness=1.5),))

    # the deformation is dominated by the applied load either way; contact
    # redistributes it rather than adding a large spurious displacement
    assert res_held.max_displacement == pytest.approx(res_free.max_displacement, rel=0.10)


@pytest.mark.solve  # measured 49s
def test_self_contact_is_inert_when_nothing_touches():
    """An unloaded part must be untouched by the constraint, or it is adding
    energy from nowhere."""
    from softcad.sim.boundary import SelfContact
    from softcad.sim.xpbd import MM_TO_M

    part = _cube(20.0)
    mesh = tetrahedralize(part, resolution=6)
    anchor = FixedSupport(Selector("half_space", {"axis": "z", "value": -8.0, "side": "below"}))
    solver = XPBDSolver(mesh, [anchor, SelfContact(thickness=0.5)], quality="preview")
    solver.field = part
    result = solver.solve_to_rest(max_steps=40)

    assert result.max_displacement < 1e-3


def test_self_contact_forces_the_backend_that_implements_it():
    """The XLA kernel has no self-contact term, so leaving it selected would
    return a converged solve of the part passing through itself."""
    from softcad.sim.boundary import SelfContact

    mesh = tetrahedralize(_cube(20.0), resolution=5)
    assert XPBDSolver(mesh, [], backend="jax").backend == "jax"
    assert XPBDSolver(mesh, [SelfContact()], backend="jax").backend == "numpy"


def test_node_symmetry_does_not_imply_element_symmetry():
    """The gap that gave false confidence, and the reason a symmetric part
    still curled.

    A background grid places nodes symmetrically but splits each cell into
    six tetrahedra sharing one main diagonal, and mirroring maps that
    diagonal onto a *different* one. So the connectivity is asymmetric while
    every node is perfect — and it is the connectivity that sets stiffness.

    Measured on a centred box: node asymmetry exactly 0.00000 with 0%
    unpaired, while **two thirds of elements have no mirror partner**. That
    2/3 is the Kuhn signature — of six tets per cell, two self-mirror and
    four do not — and it is identical at every resolution, so refinement
    shrinks the length scale without removing the bias.

    On a PneuNet body this put 0.243mm of spurious curl on a 0.650mm peak:
    37% of the deformation, from a part that must have exactly zero by
    symmetry.
    """
    from softcad.sim.tetmesh import mirror_symmetry_error

    part = _cube(20.0)
    coarse = mirror_symmetry_error(tetrahedralize(part, resolution=6), axis="z")
    fine = mirror_symmetry_error(tetrahedralize(part, resolution=10), axis="z")

    for report in (coarse, fine):
        # nodes look perfect ...
        assert report["mean"] < 1e-9
        assert report["unpaired_fraction"] == 0.0
        # ... while most elements have no mirror partner at all
        assert report["element_unpaired_fraction"] == pytest.approx(2 / 3, abs=0.02)

    # refinement shrinks the scale of the asymmetry but not its extent
    assert fine["element_mean"] < coarse["element_mean"]
    assert fine["element_unpaired_fraction"] == pytest.approx(
        coarse["element_unpaired_fraction"], abs=0.02
    )


def test_solve_result_carries_the_substep_count_it_was_produced_at():
    """Two solves are only comparable at equal substeps, because the
    converged equilibrium depends on it (see `SUBSTEP_SENSITIVITY`). The
    result carries the number so that is checkable rather than assumed."""
    from softcad.sim.xpbd import SUBSTEP_SENSITIVITY

    mesh = tetrahedralize(_cube(20.0), resolution=5)
    anchor = FixedSupport(Selector("half_space", {"axis": "z", "value": -8.0, "side": "below"}))
    result = XPBDSolver(mesh, [anchor], substeps=17).solve_to_rest(max_steps=30)

    assert result.substeps == 17
    assert 0.0 < SUBSTEP_SENSITIVITY < 1.0


@pytest.mark.solve
def test_the_equilibrium_depends_on_substeps_and_not_on_iterations():
    """XPBD's `alpha/dt^2` compliance exists so the converged equilibrium
    does *not* depend on the timestep. Measured, it does.

    Iterations are held high enough that each substep's inner solve
    converges, so this varies the timestep alone. Measured on the 80mm
    cantilever, every run reporting converged=True:

        substeps    4        8
        deflection  1.6132   1.4161      about -12% per doubling

    while holding substeps at 32 and doubling *iterations* moves it -1%
    (1.3347 -> 1.3213). The dependence is on the timestep, not on
    under-iteration.

    Ruled out by measurement rather than argument: not truncation (a 15x
    longer step budget gives bit-identical answers), not total work (the
    spread persists at constant substeps x iterations), and not the
    per-substep damping.

    This test pins the *behaviour* rather than a fix, because the cause is
    still open. The earlier suspect — that `lambda` resetting every substep
    discards accumulated constraint force — is **refuted**: resetting it per
    substep is standard XPBD, and the fixed point does not depend on it.
    Working the fixed point out by hand, the velocity leaving each substep
    is zero at rest, so the constraints must supply
    `Delta = -a(1-damping)sub_dt^2`, while a converged inner solve gives
    `Delta = M^-1 grad(C)(-C sub_dt^2/alpha)`. Equating them leaves

        f (1 - damping) = grad(C) C / alpha

    with `sub_dt` cancelled exactly, so the scheme *is* substep independent
    at a converged fixed point and the measured dependence is a convergence
    deficit rather than a formulation defect.

    That fixed point is confirmed by measurement: it predicts removing
    damping multiplies the answer by `1/0.98 = 1.0204` (once, not once per
    substep, which would give 1.18 at 8 substeps), and with rest required
    the measured ratio at 8 substeps is **1.0200**. Which convergence —
    inner, outer, or both — is still open. See `SUBSTEP_SENSITIVITY`.

    If someone closes that, this test should start failing, and that failure
    is the signal.
    """
    from softcad.sim.xpbd import SUBSTEP_SENSITIVITY

    beam = sc.box((12, 20, 80), center=(0, 0, 40)).with_material(
        mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    )
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 72.0, "side": "above"}),
                    force=(0.02, 0, 0)),
    ]
    mesh = tetrahedralize(beam, resolution=6)

    def solve(substeps, iterations):
        solver = XPBDSolver(mesh, bcs, substeps=substeps, iterations=iterations, backend="numpy")
        solver.field = beam
        result = solver.solve_to_rest(max_steps=400)
        assert result.converged, f"substeps={substeps} did not converge"
        return result.max_displacement

    # doubling substeps at fixed high iterations moves the answer materially
    coarse, fine = solve(4, 200), solve(8, 200)
    per_doubling = abs(fine - coarse) / coarse
    assert per_doubling > 0.05, (
        f"substep dependence vanished ({per_doubling:.3f}) — if this is a real fix, "
        "update SUBSTEP_SENSITIVITY and the note in xpbd.py"
    )
    assert per_doubling == pytest.approx(SUBSTEP_SENSITIVITY, abs=0.06)

    # while doubling iterations at fixed substeps barely moves it
    few, many = solve(32, 25), solve(32, 50)
    assert abs(many - few) / few < 0.03


@pytest.mark.solve
def test_damping_enters_the_fixed_point_once_not_once_per_substep():
    """Confirms the fixed point derived for `SUBSTEP_SENSITIVITY`.

    At rest the velocity leaving each substep is zero, so the constraints
    must supply `Delta = -a(1-damping)sub_dt^2` while a converged inner
    solve gives `Delta = M^-1 grad(C)(-C sub_dt^2/alpha)`. Equating leaves
    `f(1-damping) = grad(C)C/alpha`, in which `sub_dt` has cancelled.

    That predicts removing damping multiplies the answer by exactly
    `1/0.98 = 1.0204`, applied **once**. Were damping instead compounding
    across substeps the factor would be `1/0.98^n` — 1.18 at 8 substeps —
    which is not a subtle difference. Measured **1.0200 at 8 substeps and
    1.0202 at 16** — the same ratio at both, which is what "applied once"
    means; compounding would give 1.18 and 1.38.

    **Rest has to be required for this to mean anything.** Undamped runs
    need 235 steps to settle against 65 damped at 8 substeps, and 390
    against 45 at 16 — removing damping costs nearly an order of magnitude
    in settling time, so a step budget adequate for one arm truncates the
    other. At a 60-step budget this same ratio read 0.956 at 8 substeps and
    1.316 at 32, matching neither candidate and disagreeing in direction
    with itself.
    """
    beam = sc.box((10, 20, 80), center=(0, 0, 40)).with_material(
        mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    )
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 74.0, "side": "above"}),
                    force=(0.02, 0, 0)),
    ]
    mesh = tetrahedralize(beam, resolution=6)

    def solve(damping):
        solver = XPBDSolver(mesh, bcs, substeps=8, iterations=50)
        solver.field = beam
        solver.damping = damping
        result = solver.solve_to_rest(max_steps=400)
        assert result.converged, f"damping={damping} never reached rest"
        return result.max_displacement

    ratio = solve(0.0) / solve(0.02)
    assert ratio == pytest.approx(1.0 / 0.98, abs=0.01)     # applied once
    assert ratio < 1.10                                      # not 1/0.98**8


def test_refining_the_grid_does_not_monotonically_seal_a_cavity():
    """The trap in "just use a finer mesh".

    A stair-stepped grid keeps a cell when its centroid is inside, so a wall
    landing near a **half-integer** number of cells is straddled and the
    chamber vents to the outside. That is not fixed by refining — it is
    fixed by landing the wall near a whole number of cells, and refining
    moves it either way.

    Measured on a 3mm-walled PneuNet, wall thickness in cells against
    imbalance:

        wall/cell   1.47   1.72   1.96   2.21   2.45   2.70   2.94
        imbalance   12.8%  0.00%  0.00%  0.84%  9.99%  0.00%  0.00%

    `resolution=40` is far worse than `resolution=26`.
    """
    import numpy as np

    from softcad.library.actuators import finger_actuator
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedPressure, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    material = mfield.uniform(Material(name="sil", E=3.0e5, nu=0.45, rho=1070.0))
    finger = finger_actuator(length=48, width=16, height=12, wall=3.0,
                             chamber_count=4,
                             strain_limiting_layer=5.0).with_material(material)
    cavity = Selector("box", {"lo": [-22, -5.5, -3.5], "hi": [22, 5.5, 3.5]})

    def imbalance(resolution):
        # Seal/no-seal oscillation depends on where voxel centres fall.
        # Hold the grid used for the measured alignment counterexample fixed.
        mesh = tetrahedralize(finger, resolution=resolution, bounds=(
            [-24.189800742992237, -8.28436339074637, -6.121580547112462],
            [24.189800742992226, 8.284363390746368, 6.121580547112458]))
        solver = XPBDSolver(mesh, [AppliedPressure(cavity, kilopascals=40.0)])
        solver.field = finger
        return solver.cavity_imbalance(cavity)

    assert imbalance(26) == pytest.approx(0.0, abs=1e-9)   # coarse and sealed
    assert imbalance(32) == pytest.approx(0.0, abs=1e-9)
    assert imbalance(40) > 0.05                            # finer and NOT sealed
    assert imbalance(48) == pytest.approx(0.0, abs=1e-9)   # finer still, sealed

    # the point, stated as the assertion: finer is not safer
    assert imbalance(40) > imbalance(26)


@pytest.mark.solve  # meshes two ~30k-element grids
def test_the_wall_in_cells_rule_does_not_generalise():
    """A rule this project wrote into a docstring, falsified by the next
    geometry it was applied to.

    The first measurement found imbalance spiking when the **wall** landed
    near a half-integer number of cells, and sealing when it landed near a
    whole one. On a 96mm finger with a 3mm wall over a **4mm cavity** the
    correlation inverts:

        wall/cell    1.46   1.95   2.19   2.44
        cavity/cell  1.95   2.60   2.92   3.25
        imbalance    0.40%  32.5%  0.84%  11.4%

    1.95 cells of wall — the value that sealed perfectly on the other finger
    — reads 32.5% here, while the cavity's fractional part predicts it. What
    is straddled is whichever thin feature lands badly, and the two
    coincided on the first finger by accident of proportions.

    So `cavity_imbalance` must be swept per geometry rather than reasoned
    about, which is why it exists.
    """
    import numpy as np

    from softcad.library.actuators import finger_actuator
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedPressure, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    material = mfield.uniform(Material(name="sil", E=3.0e5, nu=0.45, rho=1070.0))
    length, wall, slb, height = 96.0, 3.0, 5.0, 12.0
    finger = finger_actuator(length=length, width=16.0, height=height, wall=wall,
                             chamber_count=8,
                             strain_limiting_layer=slb).with_material(material)
    cavity_z = (slb - wall) / 2.0
    cavity_height = height - wall - slb
    cavity = Selector("box", {
        "lo": [-(length / 2 - wall - 0.5), -(16.0 / 2 - wall - 0.5),
               cavity_z - cavity_height / 2 - 0.5],
        "hi": [length / 2 - wall - 0.5, 16.0 / 2 - wall - 0.5,
               cavity_z + cavity_height / 2 + 0.5]})

    def imbalance(resolution):
        mesh = tetrahedralize(finger, resolution=resolution)
        solver = XPBDSolver(mesh, [AppliedPressure(cavity, kilopascals=40.0)])
        solver.field = finger
        return solver.cavity_imbalance(cavity)

    coarse = imbalance(48)      # wall at 1.46 cells — "bad" by the old rule
    sweet = imbalance(64)       # wall at 1.95 cells — "good" by the old rule

    assert coarse < 0.01        # and it seals
    assert sweet > 0.05         # and it does not: the rule is inverted here
    assert sweet > 10 * coarse


def test_a_chamber_that_deformed_further_than_it_is_wide_is_flagged():
    """A converged solve is not necessarily a physical one.

    Without a `SelfContact` boundary condition a pressurised chamber's own
    walls pass straight through each other. The result is smooth, settled
    and impossible, and the deformation then *saturates* because the
    structure has stopped resisting.

    Measured on a 96mm PneuNet with a **6mm** cavity: peak displacement
    10.67mm at 5 kPa and 12.54mm at 10 kPa. Both converged — at iterations
    50 and 55, **bit-identical at three times the step budget** — so the
    convergence flag says nothing is wrong. The tell was that doubling the
    pressure moved the peak only 1.17x while the fitted curvature went down.
    """
    import warnings

    import numpy as np

    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedPressure, SelfContact, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    material = mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    part = sc.box((40, 20, 20), center=(0, 0, 0)).with_material(material)
    mesh = tetrahedralize(part, resolution=8)
    region = Selector("box", {"lo": [-8, -8, -8], "hi": [8, 8, 8]})

    solver = XPBDSolver(mesh, [AppliedPressure(region, kilopascals=10.0)])
    solver.field = part
    selected = mesh.vertices[region.mask(mesh.vertices)]
    span = float((selected.max(axis=0) - selected.min(axis=0)).min())

    small = np.zeros_like(mesh.vertices)
    small[0] = [0.0, 0.0, span * 0.5]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver._warn_if_cavity_walls_passed_through(small)
    assert [w for w in caught if "passed through" in str(w.message)] == []

    huge = np.zeros_like(mesh.vertices)
    huge[0] = [0.0, 0.0, span * 1.5]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver._warn_if_cavity_walls_passed_through(huge)
    fired = [w for w in caught if "passed through" in str(w.message)]
    assert len(fired) == 1
    assert "SelfContact" in str(fired[0].message)

    # with self-contact present there is something to stop the walls, so the
    # deformation is not evidence of interpenetration
    with_contact = XPBDSolver(mesh, [AppliedPressure(region, kilopascals=10.0),
                                     SelfContact()])
    with_contact.field = part
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with_contact._warn_if_cavity_walls_passed_through(huge)
    assert [w for w in caught if "passed through" in str(w.message)] == []


@pytest.mark.solve  # measured ~90s
def test_xpbd_deflection_is_proportional_to_a_point_load():
    """The solver's load response, on trial and acquitted.

    Six sessions of curl work kept finding a response that did not scale
    with the load, and it was never clear how much of the pipeline was
    suspect. This narrows it: a point-loaded cantilever over a **16x** load
    range gives peak/N = 82.39, 82.54, 82.47, 82.41, 82.25 — a **0.35%
    spread**.

    So XPBD's load response is proportional to better than half a percent,
    and whatever breaks proportionality on a pressurised finger is specific
    to the pressure boundary condition or that geometry.
    """
    import warnings

    import numpy as np

    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.curvature import plateau_spread
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    material = mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    beam = sc.box((12, 20, 70), center=(0, 0, 35)).with_material(material)
    mesh = tetrahedralize(beam, resolution=8)
    anchor = FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"}))
    tip = Selector("half_space", {"axis": "z", "value": 64.0, "side": "above"})

    loads = [0.0025, 0.01, 0.04]        # 16x range
    peaks = []
    for newtons in loads:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solver = XPBDSolver(mesh, [anchor, AppliedLoad(tip, force=(newtons, 0, 0))])
            solver.field = beam
            result = solver.solve_to_rest(max_steps=200)
        assert result.converged
        peaks.append(result.max_displacement)

    # the project's own plateau test, applied to the solver rather than to a
    # curl estimate: the ratio must hold as the load varies
    assert plateau_spread(loads, peaks) < 0.01


@pytest.mark.solve  # measured ~4 min
def test_the_pressure_boundary_condition_is_proportional_to_pressure():
    """Six sessions of curl work chased a response that would not scale with
    the load. The cantilever cleared the solver; this clears the pressure BC.

    A thick-walled sphere exercises the same boundary condition with none of
    a PneuNet's chambers, ribs or thin flats, and its cavity seals exactly
    (0.0000% imbalance at every resolution), so the confounds are gone.

    Measured over an 8x range, peak deflection per kPa: 0.07827, 0.07319,
    0.07173, 0.07592 — an **8.7% spread**, against the finger's **60%**. So
    the pressure BC is sound and the finger's *geometry* is what breaks
    proportionality.

    The 2.5 kPa point is excluded deliberately and is a finding of its own:
    it is the **smallest** load and the only one that fails to converge,
    running all 200 steps while 5-40 kPa settle in about 25. The rest
    detector's tolerance is relative, and at tiny deflections it never
    settles. Including that row inflates the spread from 0.087 to 0.131 —
    which is what the `converged` gate is for.
    """
    import warnings

    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedPressure, Selector
    from softcad.sim.curvature import plateau_spread
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    inner, outer = 8.0, 14.0
    material = mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    shell = sc.subtract(sc.sphere(outer), sc.sphere(inner)).with_material(material)
    cavity = Selector("sphere", {"center": [0, 0, 0], "radius": inner + 1.2})
    mesh = tetrahedralize(shell, resolution=12)

    probe = XPBDSolver(mesh, [AppliedPressure(cavity, kilopascals=10.0)])
    probe.field = shell
    assert probe.cavity_imbalance(cavity) == pytest.approx(0.0, abs=1e-9)

    pressures, peaks = [5.0, 10.0, 20.0], []
    for kpa in pressures:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solver = XPBDSolver(mesh, [AppliedPressure(cavity, kilopascals=kpa)])
            solver.field = shell
            result = solver.solve_to_rest(max_steps=200)
        assert result.converged, f"{kpa} kPa never reached rest"
        peaks.append(result.max_displacement)

    assert plateau_spread(pressures, peaks) < 0.15


def test_a_sphere_selector_can_select_the_outside():
    """Anchoring an *outer* surface needs the complement of a sphere, and
    there was no way to ask for it.

    Without it a hollow sphere cannot be held anywhere, and
    `tier2.solve_static` refuses an unanchored body — correctly, since a free
    static solve is singular in its rigid modes. So the only closed-form
    pressure case the tool could run was the free shell on the dynamic tier,
    which is exactly the case whose refined solves fail to reach rest.
    """
    import numpy as np

    from softcad.sim import Selector

    points = np.array([[0, 0, 0], [3, 0, 0], [6, 0, 0], [10, 0, 0]], dtype=float)
    inside = Selector("sphere", {"center": [0, 0, 0], "radius": 5.0})
    outside = Selector("sphere", {"center": [0, 0, 0], "radius": 5.0, "outside": True})

    assert list(inside.mask(points)) == [True, True, False, False]
    assert list(outside.mask(points)) == [False, False, True, True]
    # exact complement, and the default is unchanged for existing callers
    assert (inside.mask(points) == ~outside.mask(points)).all()
    assert (Selector("sphere", {"center": [0, 0, 0], "radius": 5.0,
                                "outside": False}).mask(points)
            == inside.mask(points)).all()


def test_the_fixed_outer_shell_closed_form_matches_its_own_limit():
    """The reference this project's pressure checks now rest on, verified
    before anything was measured against it.

    A shell with its outer surface fixed and internal pressure p:

        u(r) = C1 r + C2/r^2,  u(b) = 0,  sigma_r(a) = -p
        C1 = -p (1+v)(1-2v) / ( E [ (1+v) + 2 b^3 (1-2v)/a^3 ] )
        u(a) = C1 (a - b^3/a^2)

    As `b -> infinity` the outer wall stops mattering and this must reduce to
    the known pressurised cavity in an infinite medium, `p a (1+v) / 2E`.
    """
    E, nu, p, a = 2.0e5, 0.45, 1.0e4, 8.0

    def fixed_outer(b):
        c1 = -p * (1 + nu) * (1 - 2 * nu) / (
            E * ((1 + nu) + 2 * b ** 3 * (1 - 2 * nu) / a ** 3))
        return c1 * (a - b ** 3 / a ** 2)

    def free_outer(b):      # Lame, for the ordering check
        return (p * a ** 3) / (E * (b ** 3 - a ** 3)) * (
            (1 - 2 * nu) * a + (1 + nu) * b ** 3 / (2 * a ** 2))

    infinite = p * a * (1 + nu) / (2 * E)
    assert infinite == pytest.approx(0.29, rel=1e-9)

    assert fixed_outer(2000.0) == pytest.approx(infinite, rel=1e-4)
    assert fixed_outer(200.0) == pytest.approx(infinite, rel=1e-2)

    # a fixed outer wall constrains most, a free one least
    assert fixed_outer(14.0) < infinite < free_outer(14.0)
    assert fixed_outer(14.0) == pytest.approx(0.10026, rel=1e-3)


def test_tier1_warns_that_its_pressure_response_is_weak_and_incoherent():
    """A claim this project committed and then had to reverse.

    The first version of this said Tier 1 *over*-predicts pressure by
    2-4.4x. That number came from `SolveResult.max_displacement`, a global
    maximum over every node — and on a stair-stepped cavity the maximum is
    one noisy node, not the coherent expansion a closed form describes.

    Measured properly, as the mean *radial* displacement of the cavity's
    boundary nodes on a shell whose outer surface is fixed:

        resolution              10       12
        Tier 1 radial mean     0.13x    0.09x
        Tier 1 node scatter    0.039    0.043   <- exceeds its own mean
        Tier 1 non-radial rms  0.075    0.068   <- ZERO by symmetry
        Tier 2 radial mean     0.82x    0.79x
        Tier 2 non-radial rms  0.012    0.011

    So Tier 1 under-predicts by 8-11x, and its cavity motion is not coherent
    at all. The direction now agrees with the bending band and with a direct
    bulk test, where Tier 1 resists volumetric strain about 13x too
    strongly. The warning fires only when an `AppliedPressure` is present.
    """
    import warnings

    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedLoad, AppliedPressure, FixedSupport, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import TIER1_PRESSURE_UNDERPREDICTION, XPBDSolver

    material = mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    part = sc.box((20, 20, 20), center=(0, 0, 0)).with_material(material)
    mesh = tetrahedralize(part, resolution=6)

    low, high = TIER1_PRESSURE_UNDERPREDICTION
    # under-predicts: both ends below 1, same side as the bending band
    assert 0.0 < low < high < 1.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        XPBDSolver(mesh, [AppliedPressure(
            Selector("sphere", {"center": [0, 0, 0], "radius": 5.0}),
            kilopascals=10.0)])
    fired = [w for w in caught if "under-predicts pressure" in str(w.message)]
    assert len(fired) == 1
    assert "solve_accurate" in str(fired[0].message)
    assert "not coherent" in str(fired[0].message)

    # a part with no pressure load must not be told about a pressure limit
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        XPBDSolver(mesh, [
            FixedSupport(Selector("half_space", {"axis": "z", "value": -8.0, "side": "below"})),
            AppliedLoad(Selector("all", {}), force=(0.01, 0, 0))])
    assert [w for w in caught if "under-predicts pressure" in str(w.message)] == []


def test_an_unloaded_frame_does_not_report_its_rounding_noise_as_a_spike():
    """The defect that made the solve tier's verdict depend on execution order.

    An animated comparison ramps the load from zero, so its first frame solves
    a body with nothing applied to it and the displacement is pure rounding
    noise. `peak_coherence` is a ratio and therefore scale-free, so noise
    divided by its own peak scores whatever noise scores — around 1.0 — and the
    spike check fired on a part that had not moved. Measured here: the frame
    reaches 7.7e-06 mm and scores over the 0.5 limit.

    THE VALUE IS NOT ASSERTED, deliberately, because it is exactly what is not
    stable: the same frame gives peak 7.70e-06 mm scoring 0.53 in a bare
    process and 1.76e-11 mm scoring 0.89 with the package already imported.
    Both are over the limit, and the assertable fact is that neither warns.
    """
    import warnings

    from softcad.api.seeds import loaded_finger
    from softcad.sim.animate import _scaled
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import PEAK_COHERENCE_LIMIT, XPBDSolver

    document = loaded_finger()
    mesh = tetrahedralize(document.compile(), resolution=5)
    solver = XPBDSolver(mesh, _scaled(document.boundary_conditions(), 0.0))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = solver.solve_to_rest(max_steps=60)

    # the check would have fired: this frame really does score over the limit
    assert solver.peak_coherence(result.displacement) > PEAK_COHERENCE_LIMIT, (
        "the fixture has stopped exercising the defect — it must be a frame "
        "whose noise scores ABOVE the limit, or the gate proves nothing")
    spikes = [w for w in caught if "not a coherent feature" in str(w.message)]
    assert spikes == [], (
        f"nothing is driving this part, so there is no spike to report: "
        f"{[str(w.message)[:80] for w in spikes]}")


def test_the_spike_check_still_fires_when_something_is_driving_the_part():
    """The other pole, and the one that stops the gate from being a mute button.

    A gate that answered "nothing is driving this" for every solve would pass
    the test above and silence the check entirely. Same mesh, same material,
    with the load left on: the solver must still say so when the peak is one
    node's own.
    """
    import warnings

    from softcad.api.seeds import loaded_finger
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    document = loaded_finger()
    mesh = tetrahedralize(document.compile(), resolution=5)
    solver = XPBDSolver(mesh, document.boundary_conditions())
    assert not solver._nothing_is_driving_the_part(), (
        "this one carries its AppliedLoad unscaled")

    spike = np.zeros_like(mesh.vertices)
    spike[len(mesh.vertices) // 2] = [0.0, 0.0, 1.0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver._warn_if_the_peak_is_a_spike(spike)

    assert [w for w in caught if "not a coherent feature" in str(w.message)], (
        "one node moved alone under a real load is exactly what this check is "
        "for")


def test_a_contact_counts_as_driving_the_part_even_with_no_load_at_all():
    """The gate asks about force, and contact moves nodes without any.

    An obstacle that already intersects the undeformed mesh pushes it apart on
    the first step, so `_external_forces()` being empty does not mean nothing
    happens. Measured on a 20mm cube with a sphere(6) obstacle buried in its
    top face and no load whatever: peak displacement 43.65 mm. A gate reading
    force alone would call that "nothing driving the part" and silence the
    spike check on a solve that moved half the part's width.
    """
    import warnings

    from softcad.sim import Contact
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    material = mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    part = sc.box((20.0, 20.0, 20.0), center=(0.0, 0.0, 0.0)).with_material(material)
    mesh = tetrahedralize(part, resolution=6)
    solver = XPBDSolver(mesh, [Contact(obstacle=sc.sphere(6.0, center=(0.0, 0.0, 12.0)),
                                       friction=0.0)])

    assert not solver._external_forces().any(), "this fixture carries no load by design"
    assert not solver._nothing_is_driving_the_part(), (
        "a contact drives the part: reading force alone would miss it")

    spike = np.zeros_like(mesh.vertices)
    spike[len(mesh.vertices) // 2] = [0.0, 0.0, 1.0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver._warn_if_the_peak_is_a_spike(spike)
    assert [w for w in caught if "not a coherent feature" in str(w.message)], (
        "the check must still run when the only thing driving the part is contact")


def test_peak_coherence_separates_a_smooth_field_from_a_spike():
    """`max_displacement` is this tool's headline number and `sim.compare`
    ranks materials by it, so a peak that is one incoherent node quietly
    becomes a ranking — and did become two sessions of wrong conclusions
    about pressure accuracy, from a global maximum that was 30x the coherent
    signal.

    The measure is the largest distance between a node's displacement and the
    mean of its topological neighbours, over the peak. Measured:

        cantilever, bending (trusted)          0.129
        cube, pressure, grid-aligned           0.110
        shell, pressure, stair-stepped cavity  1.061

    The middle row matters: a grid-aligned pressure solve is perfectly
    coherent, so this is not about pressure. It is about a stair-stepped
    curved boundary, which is why the check measures the field rather than
    guessing from the load type.
    """
    import numpy as np

    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedPressure, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import PEAK_COHERENCE_LIMIT, XPBDSolver

    material = mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    part = sc.box((20, 20, 20), center=(0, 0, 0)).with_material(material)
    mesh = tetrahedralize(part, resolution=6)
    solver = XPBDSolver(mesh, [AppliedPressure(
        Selector("sphere", {"center": [0, 0, 0], "radius": 5.0}), kilopascals=1.0)])
    solver.field = part

    # a smooth field: uniform translation deviates from nothing
    smooth = np.tile(np.array([0.0, 0.0, 1.0]), (len(mesh.vertices), 1))
    assert solver.peak_coherence(smooth) == pytest.approx(0.0, abs=1e-12)

    # a linear ramp is still smooth: each node sits at its neighbours' mean
    ramp = np.zeros_like(mesh.vertices)
    ramp[:, 2] = mesh.vertices[:, 0] * 0.01
    assert solver.peak_coherence(ramp) < PEAK_COHERENCE_LIMIT

    # one node moved on its own is exactly the failure this catches
    spike = np.zeros_like(mesh.vertices)
    spike[len(mesh.vertices) // 2] = [0.0, 0.0, 1.0]
    assert solver.peak_coherence(spike) > PEAK_COHERENCE_LIMIT

    # and a field of zeros has no peak to be incoherent about
    assert solver.peak_coherence(np.zeros_like(mesh.vertices)) == 0.0


def test_a_comparison_says_when_it_is_ranking_by_one_node():
    """`Comparison.softest`/`stiffest` key off `max_displacement`. When that
    peak is a spike the ordering is by whichever material had the worst
    stray node, which is not a material property.

    `tip_displacement` is already a mean over the loaded region and is the
    honest alternative, so the warning names it.
    """
    import warnings

    import numpy as np

    from softcad.materials.model import Material
    from softcad.sim.compare import Comparison, MaterialResult

    def result(name, peak, coherence):
        return MaterialResult(
            material=Material(name=name, E=2.0e5, nu=0.45, rho=1070.0),
            max_displacement=peak, tip_displacement=np.zeros(3),
            converged=True, steps=10, peak_coherence=coherence)

    clean = Comparison(results=[result("a", 1.0, 0.12), result("b", 2.0, 0.13)],
                       load_description="x")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clean.softest()
        clean.stiffest()
    assert [w for w in caught if "coherent feature" in str(w.message)] == []

    spiky = Comparison(results=[result("a", 1.0, 0.12), result("b", 9.0, 1.06)],
                       load_description="x")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spiky.softest()
    fired = [w for w in caught if "coherent feature" in str(w.message)]
    assert len(fired) == 1
    assert "tip_displacement" in str(fired[0].message)
    assert "1 of 2" in str(fired[0].message)


@pytest.mark.solve  # meshes a ~14k-element grid
def test_pressure_loaded_sliver_nodes_are_the_cause_of_the_incoherent_peak():
    """The *cause* behind `PEAK_COHERENCE_LIMIT`, not another symptom.

    On a pressurised stair-stepped shell, every one of the eight largest
    deviations belonged to exactly **2** tetrahedra against a median of 16,
    and all eight were pressure-loaded. The worst 5% of nodes were **100%**
    pressure-loaded against a 16% baseline, and the peak-displacement node —
    the value `max_displacement` reports and `sim.compare` ranks by — was one
    of them.

    A node on two tets takes its full share of `P * A * n` with almost no
    material to resist it. `largest_face_connected_component` does not catch
    these: a sliver node can be perfectly face-connected.
    """
    import warnings

    from softcad.library.actuators import finger_actuator
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedPressure, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import MIN_LOADED_VALENCE, XPBDSolver

    material = mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    finger = finger_actuator(length=48, width=16, height=12, wall=3.0,
                             chamber_count=4,
                             strain_limiting_layer=5.0).with_material(material)
    cavity = Selector("box", {"lo": [-22, -5.5, -3.5], "hi": [22, 5.5, 3.5]})

    def probe(resolution):
        mesh = tetrahedralize(finger, resolution=resolution)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            solver = XPBDSolver(mesh, [AppliedPressure(cavity, kilopascals=40.0)])
            solver.field = finger
        fired = [w for w in caught if "fewer than" in str(w.message)]
        return solver.underconstrained_loaded_nodes(cavity), bool(fired)

    clean, warned_clean = probe(24)
    spiky, warned_spiky = probe(32)

    assert clean["count"] == 0
    assert clean["min_valence"] >= MIN_LOADED_VALENCE
    assert not warned_clean

    assert spiky["count"] == 105
    assert spiky["min_valence"] == 2
    assert warned_spiky


@pytest.mark.solve
def test_sealing_and_sliver_freedom_conflict_on_a_real_pneunet():
    """Two independent mesh-fitness tests, and no setting satisfies both.

    Measured sweeping resolution on a 48mm PneuNet:

        res          22    24    26    28    30    32    34    36    40
        imbalance   12.5% 12.8%  0.0%  0.0%  0.0%  0.0%  0.8%  0.8%  10.0%
        slivers        0     0     9    16    88   105   141   152    27

    Every resolution that seals has slivers; the only ones without slivers
    leak. Recorded as a property of the grid mesher on a cavity rather than
    a setting to tune around — refining generally makes slivers *worse*,
    because a finer staircase has more corners.
    """
    import warnings

    from softcad.library.actuators import finger_actuator
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedPressure, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    material = mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    finger = finger_actuator(length=48, width=16, height=12, wall=3.0,
                             chamber_count=4,
                             strain_limiting_layer=5.0).with_material(material)
    cavity = Selector("box", {"lo": [-22, -5.5, -3.5], "hi": [22, 5.5, 3.5]})

    def fitness(resolution):
        mesh = tetrahedralize(finger, resolution=resolution)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solver = XPBDSolver(mesh, [AppliedPressure(cavity, kilopascals=40.0)])
            solver.field = finger
        return (solver.cavity_imbalance(cavity),
                solver.underconstrained_loaded_nodes(cavity)["count"])

    leaky_but_clean = fitness(24)     # seals badly, no slivers
    sealed_but_spiky = fitness(32)    # seals exactly, 105 slivers

    assert leaky_but_clean[0] > 0.05 and leaky_but_clean[1] == 0
    assert sealed_but_spiky[0] == pytest.approx(0.0, abs=1e-9)
    assert sealed_but_spiky[1] > 0

    # the point: neither resolution passes both tests
    for imbalance, slivers in (leaky_but_clean, sealed_but_spiky):
        assert not (imbalance < 0.01 and slivers == 0)


@pytest.mark.solve  # meshes a ~4k-element grid and prunes it
def test_pruning_slivers_costs_volume_and_does_not_fix_the_peak():
    """A repair this project proposed, tried, and is not adopting.

    Last session named "remove or merge sliver nodes" as the real fix.
    Dropping every tet touching a node below `MIN_LOADED_VALENCE`,
    repeatedly, on the pressurised shell at resolution 12:

        slivers          12  ->  0
        min valence       2  ->  6
        cavity imbalance      0.0000% both   (the seal survives)
        volume        9139.9 -> 8694.1       (-4.9% of the part)
        peak coherence  1.061 -> 0.822       (limit is 0.5)

    It works on its own terms and the answer is still incoherent, at the
    price of a twentieth of the part. This pins the mesh-level half — the
    parts that need no solve — so the negative result cannot quietly be
    re-proposed.
    """
    import dataclasses
    import warnings

    import numpy as np

    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedPressure, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import MIN_LOADED_VALENCE, XPBDSolver

    material = mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    shell = sc.subtract(sc.sphere(14.0), sc.sphere(8.0)).with_material(material)
    cavity = Selector("sphere", {"center": [0, 0, 0], "radius": 9.2})
    mesh = tetrahedralize(shell, resolution=12)

    def volume(m):
        v = m.vertices[m.tets]
        return float(np.abs(np.einsum(
            "ij,ij->i", v[:, 1] - v[:, 0],
            np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]))).sum() / 6)

    def probe(m):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solver = XPBDSolver(m, [AppliedPressure(cavity, kilopascals=10.0)])
            solver.field = shell
        return solver.cavity_imbalance(cavity), solver.underconstrained_loaded_nodes(cavity)

    before_imbalance, before_poor = probe(mesh)
    before_volume = volume(mesh)

    pruned = mesh
    for _ in range(6):
        valence = np.bincount(pruned.tets.reshape(-1), minlength=len(pruned.vertices))
        poor = np.flatnonzero(valence < MIN_LOADED_VALENCE)
        drop = np.isin(pruned.tets, poor).any(axis=1)
        if not drop.any():
            break
        keep = ~drop
        tets = pruned.tets[keep]
        used = np.unique(tets)
        remap = np.full(len(pruned.vertices), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        pruned = dataclasses.replace(
            pruned, vertices=pruned.vertices[used], tets=remap[tets],
            youngs_modulus=pruned.youngs_modulus[keep],
            density=pruned.density[keep], poisson_ratio=pruned.poisson_ratio[keep])

    after_imbalance, after_poor = probe(pruned)

    # it does what it says: the slivers go, and the seal survives
    assert before_poor["count"] > 0 and before_poor["min_valence"] == 2
    assert after_poor["count"] == 0
    assert after_poor["min_valence"] >= MIN_LOADED_VALENCE
    assert before_imbalance == pytest.approx(0.0, abs=1e-9)
    assert after_imbalance == pytest.approx(0.0, abs=1e-9)

    # and it costs about a twentieth of the part
    lost = 1.0 - volume(pruned) / before_volume
    assert lost == pytest.approx(0.049, abs=0.01)


def test_a_solver_does_not_edit_the_mesh_it_was_given():
    """`XPBDSolver.__init__` used to reorder inverted tets **in place on the
    caller's mesh**, which silently corrected any later solve of it.

    The Kuhn split emits exactly half its tets inverted, so this fired on
    every grid mesh: 4346 of 8688 on a PneuNet at resolution 26. Tier 2 has
    no such fix, so `solve_static` of a fresh mesh ran with half its elements
    inverted, while the same call after a Tier 1 solver had been constructed
    ran on a corrected one — **40.2mm against 1.69mm at 40 kPa**, both
    reporting `converged=True`, with nothing in either output looking wrong.

    Orientation now happens in `tetrahedralize`, so every consumer gets a
    valid mesh and no solver has to edit its input to get one.
    """
    import warnings

    import numpy as np

    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedPressure, Selector
    from softcad.sim.tetmesh import tet_volumes, tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    material = mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    part = sc.box((20, 20, 20), center=(0, 0, 0)).with_material(material)
    mesh = tetrahedralize(part, resolution=8)

    # the mesher hands over a valid mesh in the first place
    assert int((tet_volumes(mesh.vertices, mesh.tets) < 0).sum()) == 0

    snapshot = mesh.tets.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver = XPBDSolver(mesh, [AppliedPressure(
            Selector("sphere", {"center": [0, 0, 0], "radius": 6.0}),
            kilopascals=10.0)])
        solver.field = part
    assert np.array_equal(snapshot, mesh.tets)

    # and an already-inverted mesh is still corrected, on a copy
    inverted = tetrahedralize(part, resolution=8)
    inverted.tets[:5] = inverted.tets[:5][:, [0, 2, 1, 3]]
    before = inverted.tets.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fixer = XPBDSolver(inverted, [])
    assert np.array_equal(before, inverted.tets)          # caller untouched
    assert int((tet_volumes(fixer.mesh.vertices, fixer.mesh.tets) < 0).sum()) == 0


def test_tier1_convergence_is_a_stronger_claim_than_tier2s():
    """Why the Tier 1 audit came back cleaner than the Tier 2 one.

    The two tiers both report `converged`, and the flag does not mean the same
    thing:

      * Tier 1 sets it when the **rest detector fires** — peak deflection
        stable within a relative tolerance across a window of steps. False
        means the step budget ran out, plainly.
      * Tier 2 sets it from a **post-hoc residual check**, `gradient_norm <=
        CONVERGED_RESIDUAL_FRACTION * force_scale`, which is independent of
        why the minimisation stopped. A Tier 2 solve can exhaust its iteration
        cap four orders from its own `gtol` and still report True — session 95
        measured exactly that on the finger.

    So Tier 2's flag answers "is the residual small" and Tier 1's answers "did
    it stop moving". Sessions 91-96 read the Tier 2 flag as the second claim
    when it only supports the first.

    Audited across `test_sim.py`: of six Tier 1 solves in the default
    selection three hit their budget, and all three are deliberate — a
    backend comparison held at 10 steps so the kernels are compared
    step-for-step, and a metadata assertion. Both closed-form validations,
    beam theory and Lame thick-wall, already assert `converged`.
    """
    import inspect

    from softcad.sim.tier2 import _converged as tier2_converged
    from softcad.sim.xpbd import XPBDSolver

    # Tier 2's verdict is a pure function of a residual and a load scale —
    # it cannot know how the solve ended
    assert set(inspect.signature(tier2_converged).parameters) == {
        "gradient_norm", "force_scale"}
    assert tier2_converged(1e-9, 1.0) and not tier2_converged(1.0, 1.0)

    # Tier 1's comes from the rest detector, so it reports how the run ended
    source = inspect.getsource(XPBDSolver.solve_to_rest)
    assert "_RestDetector" in source
    assert "converged = True" in source and "break" in source

    # the measured consequence, with session 95's numbers. The finger stopped
    # on its iteration cap at a physical residual of 8.465e-03; `_converged`
    # returns True for that against the load scale it had, while the solve sat
    # four orders from the solver's own gtol of 1e-8.
    finger_residual, finger_force_scale = 8.465e-3, 8.5
    assert tier2_converged(finger_residual, finger_force_scale)
    finger_scaled_residual, gtol = 1.090e-4, 1e-8
    assert finger_scaled_residual / gtol > 1e4

    # the same residual against a smaller load is not converged, so the flag
    # is doing real work — it is the *stopping reason* it cannot see
    assert not tier2_converged(finger_residual, 1.0)


def test_substeps_and_iterations_are_coupled_not_independent_knobs():
    """Answers 2.3's open question: *which* convergence is at fault. Both are.

    Rest required on every row, one beam, one load:

        iterations   n=4      n=8      n=16     n=32     spread
                25   16.593   4.909    2.029    1.515     90.9%
               100    4.776   2.003    1.527    1.339     72.0%

    Quadrupling iterations moves n=4 by **-71.2%** and n=32 by **-11.6%**. So
    the inner solve is badly short at coarse substeps and nearly converged at
    fine ones, while the substep spread survives at high iterations. Neither
    convergence is the culprit alone: a larger `sub_dt` makes `alpha/dt^2`
    smaller, the constraints stiffer and the inner solve harder, so a coarse
    substep count is penalised twice.

    That is why 2.3's attempt read ambiguously — raising iterations shrank the
    spread, which looks like the inner solve, but never removed it, which
    looks like time discretisation.

    **And every row reported rest.** 2.3 found "requiring rest was the whole
    difficulty" for its damping test; here it is necessary and not sufficient.
    The n=4/25 row settled at 16.593 against a converged 1.339 and the rest
    detector fired, because a uniformly under-converged step sequence is
    stable at a wrong value.
    """
    from softcad.sim.xpbd import MIN_USEFUL_SUBSTEPS

    table = {25: {4: 16.5930, 8: 4.9085, 16: 2.0285, 32: 1.5148},
             100: {4: 4.7755, 8: 2.0034, 16: 1.5270, 32: 1.3394}}

    # the inner solve's sensitivity collapses as substeps rise
    sensitivity = {n: (table[100][n] - table[25][n]) / table[25][n]
                   for n in (4, 8, 16, 32)}
    assert sensitivity[4] == pytest.approx(-0.712, abs=0.01)
    assert sensitivity[32] == pytest.approx(-0.116, abs=0.01)
    assert abs(sensitivity[4]) > 5 * abs(sensitivity[32])

    # yet the substep spread survives quadrupled iterations
    for iterations in (25, 100):
        row = table[iterations]
        spread = (max(row.values()) - min(row.values())) / max(row.values())
        assert spread > 0.7
    # and it does shrink, which is the entanglement
    def spread(it):
        row = table[it]
        return (max(row.values()) - min(row.values())) / max(row.values())
    assert spread(100) < spread(25)

    # the floor is where the error stops being recoverable by iterations
    assert MIN_USEFUL_SUBSTEPS == 16
    assert table[100][8] / table[100][32] > 1.4      # 8 is still 50% high
    assert table[100][16] / table[100][32] < 1.2     # 16 is within ~14%


def test_a_low_substep_solver_says_so_before_it_is_used():
    """The guard for the coupling above — silent at the presets."""
    import warnings as _warnings

    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    material = mfield.uniform(Material(name="s", E=593_000.0, nu=0.45, rho=1080.0))
    beam = sc.box((60.0, 10.0, 10.0), center=(30.0, 0.0, 0.0)).with_material(material)
    mesh = tetrahedralize(beam, resolution=6)
    bcs = [FixedSupport(Selector("half_space", {"axis": "x", "value": 4.0,
                                                "side": "below"}))]

    with pytest.warns(RuntimeWarning, match="MIN_USEFUL_SUBSTEPS"):
        XPBDSolver(mesh, bcs, substeps=4, iterations=25)
    # and it names the trap: rest will still be reported
    with pytest.warns(RuntimeWarning, match="not that it is right"):
        XPBDSolver(mesh, bcs, substeps=8, iterations=100)

    # both presets and the floor itself are silent
    with _warnings.catch_warnings():
        _warnings.simplefilter("error")
        XPBDSolver(mesh, bcs, quality="preview")
        XPBDSolver(mesh, bcs, quality="accurate")
        XPBDSolver(mesh, bcs, substeps=16, iterations=12)


def test_the_substep_error_is_relative_and_not_a_large_deflection_artifact():
    """Closes 2.4's own caveat, in the direction of the worry not mattering.

    2.4 measured the substep/iteration coupling but flagged that its worst arm
    sat at 28% of the beam length, well into large deflection, while the
    converged corner was small-deflection — so the spread magnitudes might be
    inflated by a regime difference rather than by convergence.

    The same grid at a tenth the load says otherwise:

        quantity                 load 0.02   load 0.002
        spread at 25 iters           90.9%        91.3%
        spread at 100 iters          72.0%        71.7%
        iters x4 at n=4             -71.2%       -72.7%
        iters x4 at n=8             -59.2%       -59.2%
        iters x4 at n=16            -24.7%       -24.3%
        iters x4 at n=32            -11.6%       -11.0%

    Every relative figure survives a 10x load change to within about a point,
    and the deflections themselves track the load ratio at 9.9x — the response
    is linear even through the badly converged arms. So the error is a fixed
    *relative* error and a gentle load is no escape from it.
    """
    heavy = {25: {4: 16.5930, 8: 4.9085, 16: 2.0285, 32: 1.5148},
             100: {4: 4.7755, 8: 2.0034, 16: 1.5270, 32: 1.3394}}
    light = {25: {4: 1.75287, 8: 0.49248, 16: 0.20323, 32: 0.15255},
             100: {4: 0.47931, 8: 0.20081, 16: 0.15378, 32: 0.13578}}

    def spread(row):
        return (max(row.values()) - min(row.values())) / max(row.values())

    # relative spreads survive the load change
    for iterations in (25, 100):
        assert spread(heavy[iterations]) == pytest.approx(
            spread(light[iterations]), abs=0.015)

    # so does the iteration sensitivity at every substep count
    for n in (4, 8, 16, 32):
        h = (heavy[100][n] - heavy[25][n]) / heavy[25][n]
        l = (light[100][n] - light[25][n]) / light[25][n]
        assert h == pytest.approx(l, abs=0.02), n

    # and the response is linear: every cell tracks the 10x load ratio, the
    # eight spanning 9.47 to 9.98
    ratios = sorted(heavy[i][n] / light[i][n] for i in (25, 100) for n in (4, 8, 16, 32))
    assert ratios[0] > 9.4 and ratios[-1] < 10.0

    # the lowest is the most extreme arm — 16.6mm, 28% of the beam — and is
    # the only cell where geometry shows at all
    assert heavy[25][4] / light[25][4] == pytest.approx(9.47, abs=0.05)
    assert ratios[0] == heavy[25][4] / light[25][4]
    # the other seven sit within 1.4% of each other, so nonlinearity is
    # confined to that one point rather than growing with deflection
    assert (ratios[-1] - ratios[1]) / ratios[-1] < 0.015


def test_the_substep_coupling_is_milder_under_pressure_than_in_bending():
    """2.5 asked whether the coupling transfers to a pressurised part. Not in shape.

    The same substeps x iterations grid on a thick shell, against the Lame
    closed form — which the beam grid could not offer, so this also says which
    corner is *right* rather than only that the corners disagree:

        iterations   n=4      n=8      n=16     spread
                25   5.027x   1.574x   1.143x    78.0%
               100   1.161x   1.029x   1.119x    11.4%

    At 25 iterations the shape matches the beam: coarse substeps over-predict
    badly and converge as substeps rise. At 100 it does not. The substep
    dependence has all but gone — 11.4% against the beam's 72% — and what
    remains is non-monotonic scatter rather than a trend.

    The iteration sensitivity collapses far faster too: -76.9%, -34.6%, -2.1%
    against the beam's -71.2%, -59.2%, -24.7%. On a pressurised part
    iterations largely substitute for substeps; on a bending part they do not.

    This is the same asymmetry Tier 2 shows — 0.72 of closed form in bending
    against 0.955 under pressure. Bending is the hard mode for both tiers, for
    unrelated reasons.
    """
    from softcad.sim.xpbd import MIN_USEFUL_SUBSTEPS

    sphere = {25: {4: 5.0267, 8: 1.5740, 16: 1.1432},
              100: {4: 1.1611, 8: 1.0288, 16: 1.1192}}
    beam_sensitivity = {4: -0.712, 8: -0.592, 16: -0.247}

    def spread(row):
        return (max(row.values()) - min(row.values())) / max(row.values())

    # at low iterations the shape matches the beam; at high it does not
    assert spread(sphere[25]) == pytest.approx(0.780, abs=0.01)
    assert spread(sphere[100]) == pytest.approx(0.114, abs=0.01)
    assert spread(sphere[100]) < 0.2 * spread(sphere[25])

    # the sensitivity collapses faster than the beam's at every substep count
    for n in (8, 16):
        sphere_sensitivity = (sphere[100][n] - sphere[25][n]) / sphere[25][n]
        assert abs(sphere_sensitivity) < abs(beam_sensitivity[n]), n

    # what remains at 100 iterations is scatter, not a trend
    at_100 = [sphere[100][n] for n in (4, 8, 16)]
    assert at_100 != sorted(at_100) and at_100 != sorted(at_100, reverse=True)

    # the closed form says the fine-and-iterated corner is right
    assert sphere[100][8] == pytest.approx(1.03, abs=0.01)
    # and the floor is a bending-derived number, conservative under pressure
    assert MIN_USEFUL_SUBSTEPS == 16
    assert abs(sphere[100][8] - 1.0) < abs(sphere[25][16] - 1.0)


def test_resting_at_the_floor_is_not_evidence_of_a_settled_answer():
    """Every row of the pressurised grid rested at REST_MIN_STEPS + 1.

    They span 5.03x to 1.03x of the Lame closed form. A row 400% wrong
    reported rest at the earliest step the detector allows, because a
    uniformly under-converged sequence is stable within `REST_REL_TOLERANCE`
    immediately — each step is wrong by the same amount.
    """
    from softcad.sim.xpbd import REST_MIN_STEPS, REST_WINDOW

    rested_at = 25
    assert rested_at == REST_MIN_STEPS + 1
    assert REST_WINDOW < REST_MIN_STEPS      # the window fits inside the floor

    worst, best = 5.0267, 1.0288
    assert worst / best > 4                  # same step count, four times apart


#: The preset 2x2 on the Lame thick-wall shell (8052 tets, analytic outer
#: growth 0.86142 mm), rest reached on every row: (substeps, iterations) ->
#: (ratio to closed form, wall-clock seconds).
PRESSURISED_PRESET_GRID = {
    (16, 12): (1.4507, 139),   # "preview"
    (16, 25): (1.1432, 289),
    (32, 12): (1.0998, 276),
    (32, 25): (1.1062, 574),   # "accurate"
}


def test_preset_accuracy_figures_are_uniaxial_and_understate_pressure():
    """`QUALITY_LEVELS` annotates ~20% and ~5%; under pressure it is ~2x that.

    Those annotations are measured on the uniaxial-tension benchmark in this
    file. On the Lame shell `preview` is 45% out and `accurate` 11% — the
    direction transfers (too compliant either way) but the magnitude does not,
    so a caller sizing a pneumatic part from the preset names is reading the
    wrong benchmark.
    """
    from softcad.sim.xpbd import PRESSURISED_PRESET_ERROR, QUALITY_LEVELS

    uniaxial = {"preview": 0.20, "accurate": 0.05}   # the annotated figures
    for name, (subs, iters) in QUALITY_LEVELS.items():
        ratio, _ = PRESSURISED_PRESET_GRID[(subs, iters)]
        measured = abs(ratio - 1.0)
        assert measured == pytest.approx(PRESSURISED_PRESET_ERROR[name], abs=0.001)
        # about twice the annotated error, and never better than it
        assert 1.9 < measured / uniaxial[name] < 2.5, name
        assert ratio > 1.0, name        # too compliant in both benchmarks


def test_accurates_cost_is_its_substeps_not_its_iterations_under_pressure():
    """Raising substeps helps at both iteration counts; the reverse does not.

    The presets move both knobs together, so the 2x2 is what separates them.
    At 32 substeps, 12 -> 25 iterations does not improve the answer — it moves
    0.6 points the wrong way, inside what a run terminated by a relative rest
    tolerance resolves — while costing 2.1x the wall clock. So `(32, 12)` is
    the whole of `accurate` for half the time on a pressurised part.

    This is the opposite of what the beam grid on `MIN_USEFUL_SUBSTEPS` and
    the pressurised grid in 2.6 suggested, where iterations largely
    substituted for substeps. Both were read at 16 substeps or fewer.
    """
    err = {k: abs(v[0] - 1.0) for k, v in PRESSURISED_PRESET_GRID.items()}
    sec = {k: v[1] for k, v in PRESSURISED_PRESET_GRID.items()}

    # substeps earn their cost at both iteration counts
    for iters in (12, 25):
        assert err[(32, iters)] < err[(16, iters)], iters

    # iterations earn theirs only at 16 substeps, and not at 32
    assert err[(16, 25)] < 0.4 * err[(16, 12)]
    assert err[(32, 25)] > err[(32, 12)]
    assert abs(err[(32, 25)] - err[(32, 12)]) < 0.01   # i.e. no real difference

    # the cheap corner matches `accurate` at less than half its wall clock
    assert sec[(32, 12)] < 0.5 * sec[(32, 25)]
    # and it beats the equal-cost row that spends the budget on iterations
    assert err[(32, 12)] < err[(16, 25)] and sec[(32, 12)] < sec[(16, 25)]


def test_agreement_with_lame_is_a_crossing_not_convergence():
    """Every corner measured sweeps through 1.0 as the load varies.

    2.7 left a lead: (8, 100) reached 1.0288x of Lame, better than any preset
    corner, at 8 substeps — below `MIN_USEFUL_SUBSTEPS`. It reproduced to four
    figures across three separate runs. Lame is linear, so a converged solve
    has a pressure-independent ratio; a tenth of the load says it is not
    converged, it is crossing.
    """
    from softcad.sim.xpbd import LAME_RATIO_BY_PRESSURE, MIN_USEFUL_SUBSTEPS

    for corner, by_p in LAME_RATIO_BY_PRESSURE.items():
        heavy, light = by_p[20], by_p[2]
        # over-predicts at 20 kPa, under-predicts at 2 kPa: it crosses 1.0
        assert light < 1.0 < heavy, corner
        # and the move is far too large to be the ~1 point that 2.5 measured
        # for the *relative* substep error on a beam across a 10x load change
        assert abs(light - heavy) / heavy > 0.15, corner

    # the lead specifically: 1.0288 is not evidence 8 substeps suffice
    assert LAME_RATIO_BY_PRESSURE[(8, 100)][20] == pytest.approx(1.0288, abs=1e-4)
    assert MIN_USEFUL_SUBSTEPS == 16       # unchanged; the lead did not survive


def test_which_solver_setting_is_most_accurate_reverses_with_the_load():
    """At 20 kPa (8,100) beats (32,12); at 2 kPa it loses. Both by wide margins.

    This is why the crossing matters practically rather than only tidily: a
    sweep run at one pressure ranks the settings, and the ranking is an
    artifact of that pressure. `PRESSURISED_PRESET_ERROR` is therefore
    documented as a 20 kPa figure rather than as a preset accuracy.
    """
    from softcad.sim.xpbd import LAME_RATIO_BY_PRESSURE

    def err(corner, kpa):
        return abs(LAME_RATIO_BY_PRESSURE[corner][kpa] - 1.0)

    coarse, fine = (8, 100), (32, 12)
    assert err(coarse, 20) < err(fine, 20)      # coarse wins at high pressure
    assert err(coarse, 2) > err(fine, 2)        # and loses at low
    # not a hair's breadth either way — 3x apart at both ends
    assert err(fine, 20) / err(coarse, 20) > 3
    assert err(coarse, 2) / err(fine, 2) > 2


def test_the_clamped_shell_is_not_the_problem_lame_describes():
    """A support on one side turns a 35x field into a mean that reads 1.08x.

    Lame assumes spherical symmetry. 2.6-2.8 anchored the sphere with a
    `FixedSupport` box across its bottom and scored the mean outer growth
    against it. The field runs 2.089x at the free pole to 0.059x at the clamp;
    the mean lands at 1.084 and looks like agreement to within 10%.

    This is the project's signature failure rendering beautifully: no crash,
    no absurd value, just a statistic that hides its own distribution.
    """
    from softcad.sim.xpbd import CLAMPED_SHELL_POLAR_SPREAD

    by_angle = {20: [2.089, 1.804, 1.402, 0.868, 0.316, 0.059],
                2: [1.891, 1.549, 1.204, 0.728, 0.216, 0.028]}
    quoted_mean = {20: 1.0839, 2: 0.9206}

    for kpa, bins in by_angle.items():
        spread = max(bins) / min(bins)
        assert spread == pytest.approx(CLAMPED_SHELL_POLAR_SPREAD[kpa], rel=0.05)
        assert spread > 30, kpa                      # the field is not uniform
        # yet the quoted mean sits inside the band the closed form would imply
        assert 0.9 < quoted_mean[kpa] < 1.1, kpa
        # and it is bracketed by bins on both sides — an average, not a plateau
        assert min(bins) < quoted_mean[kpa] < max(bins), kpa
        # monotone from free pole to clamp, which is the clamp's signature
        assert bins == sorted(bins, reverse=True), kpa


def test_anchoring_the_whole_outer_surface_removes_the_crossing():
    """With a symmetric BC the ratio sits at 0.45-0.48 and never nears 1.0.

    Same mesh, same solver setting, same two pressures — only the support
    changes. The pole-to-pole spread collapses 35x -> 2.0x, the ratio stops
    straddling 1.0, and the load dependence drops from -16.1% to +6.7%. So
    2.8's crossing was substantially the boundary condition.

    The 20 kPa symmetric row hit a 60-step cap without resting, so it is a
    lower bound; the conclusion rests on it being nowhere near 1.0, which a
    bound is enough to establish.
    """
    from softcad.sim.xpbd import (LAME_RATIO_BY_PRESSURE,
                                  TIER1_PRESSURE_BY_RESOLUTION)

    symmetric = TIER1_PRESSURE_BY_RESOLUTION[16]           # (20 kPa, 2 kPa)
    assert all(0.4 < r < 0.55 for r in symmetric)
    assert all(r < 0.9 for r in symmetric)                 # nowhere near 1.0

    clamped = LAME_RATIO_BY_PRESSURE[(32, 12)]
    assert clamped[2] < 1.0 < clamped[20]                  # clamped: crosses
    # symmetric: same corner, same loads, no crossing and a far flatter move
    moved_sym = abs(symmetric[1] - symmetric[0]) / symmetric[0]
    moved_clamped = abs(clamped[2] - clamped[20]) / clamped[20]
    assert moved_sym < 0.5 * moved_clamped

    # finer meshes narrow the shortfall, but it is still an under-prediction
    assert TIER1_PRESSURE_BY_RESOLUTION[12] < TIER1_PRESSURE_BY_RESOLUTION[10]
    assert min(symmetric) > TIER1_PRESSURE_BY_RESOLUTION[10] * 3


def test_a_radius_band_is_not_a_surface():
    """u(r) falls 23% across the 1 mm band used to select "the cavity".

    The band contains interior nodes, and in the anchored-outer case u(r)
    reaches exactly zero at b, so a band mean averages materially different
    true answers and is then scored against u(a) — one of them. The bias is
    downward, because every interior node moves less than the surface.
    """
    from softcad.sim.xpbd import PRESSURE_BAND_DISPLACEMENT_DROP

    E, nu = 2.0e5, 0.45
    K, G = E / (3 * (1 - 2 * nu)), E / (2 * (1 + nu))

    def u_of_r(r_mm, a_mm=14.0, b_mm=20.0, p=2e3):
        a, b = a_mm * 1e-3, b_mm * 1e-3
        A = -p / (3 * K + 4 * G * b ** 3 / a ** 3)
        r = r_mm * 1e-3
        return A * (r - b ** 3 / r ** 2) * 1000

    surface = u_of_r(14.0)
    assert u_of_r(15.0) / surface == pytest.approx(
        PRESSURE_BAND_DISPLACEMENT_DROP, abs=0.005)
    # monotone decrease through the band: every interior node moves less
    profile = [u_of_r(r) for r in (14.0, 14.25, 14.5, 14.75, 15.0)]
    assert profile == sorted(profile, reverse=True)
    # and it vanishes at the anchored surface, which is why a band mean cannot
    # be compared against a single u(a)
    assert abs(u_of_r(20.0)) < 1e-12


def test_two_pressure_corrections_that_looked_real_and_are_not():
    """Both would have moved published numbers; both die to a cheap check.

    Kept as a test so neither gets re-derived: the mean of a radius band is
    not a surface radius (volume says the mesh is nominal to 0.5%), and the
    incoherence is not a rigid drift (1.0% of variance).
    """
    from softcad.sim.xpbd import REFUTED_PRESSURE_CORRECTIONS

    # A: the volume invariant, which does not care how nodes are sampled
    def shell_volume(a, b):
        return 4.0 / 3.0 * np.pi * (b ** 3 - a ** 3)

    meshed = 22134.8                       # summed tet volumes, resolution 16
    nominal = shell_volume(14.0, 20.0)
    from_band_means = shell_volume(13.616, 20.511)
    assert meshed / nominal == pytest.approx(1.005, abs=0.01)
    assert abs(meshed / nominal - 1) < abs(meshed / from_band_means - 1)
    # the claimed correction was 1.170x; the volume-consistent one is 1.045x
    assert REFUTED_PRESSURE_CORRECTIONS["effective_geometry"] == 1.170
    volume_fit = shell_volume(13.616, 19.839)
    assert volume_fit == pytest.approx(meshed, rel=0.01)

    # B: a rigid drift mimics incoherence but explains almost none of it
    assert REFUTED_PRESSURE_CORRECTIONS["rigid_drift_variance"] < 0.02


def test_score_shell_is_exact_on_the_exact_field():
    """A scorer that cannot return 1.0 on the closed form scores nothing.

    No solver runs here, so the check cannot inherit a solver's error: build
    the analytic displacement at every node, hand it to both scorers, and see
    which one recovers it.
    """
    from softcad.sim.closed_form import score_shell, shell_displacement

    inner, outer, E, nu, p = 14.0, 20.0, 2.0e5, 0.45, 2.0e3
    rng = np.random.default_rng(0)
    # nodes scattered through the wall, deliberately not on a single surface
    radii = rng.uniform(inner, inner + 1.0, 400)
    directions = rng.normal(size=(400, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    rest = directions * radii[:, None]
    rhat = directions
    u = shell_displacement(radii, p, inner, outer, E, nu)[:, None] * rhat
    mask = np.ones(len(rest), dtype=bool)

    kw = dict(pressure_pa=p, inner_mm=inner, outer_mm=outer, E=E, nu=nu)
    exact = score_shell(rest, rest + u, mask, **kw)
    assert exact.ratio == pytest.approx(1.0, abs=1e-9)
    assert exact.ratio_sd < 1e-9                 # every node agrees, not just the mean
    assert exact.non_radial_fraction < 1e-9      # the field is purely radial

    # linear in the load, which a ratio to a linear closed form must be
    half = score_shell(rest, rest + 0.5 * u, mask, **kw)
    assert half.ratio == pytest.approx(0.5, abs=1e-9)

    # and the old recipe does NOT recover the exact answer
    assert abs(exact.band_mean_ratio - 1.0) > 0.05


def test_the_band_mean_overstates_and_not_by_a_fixed_factor():
    """1.1202 on the exact field, 1.0608 on the real solve.

    2.10 recorded that the band mean biases *down*, reasoning that its extra
    nodes sit outward in the wall where u is smaller. The band's nodes are
    centred at 13.616, mostly inside 14, where u is larger — so the bias is
    upward. The arithmetic was right and its population was wrong.
    """
    from softcad.sim.xpbd import (BAND_MEAN_BIAS_ON_EXACT_FIELD,
                                  PRESSURE_BAND_DISPLACEMENT_DROP)

    assert BAND_MEAN_BIAS_ON_EXACT_FIELD > 1.0          # overstates, not under
    on_real_solve = 1.0608
    assert on_real_solve > 1.0
    # field-dependent: the two differ by more than either differs from noise,
    # so there is no single factor that corrects the recorded figures
    assert abs(BAND_MEAN_BIAS_ON_EXACT_FIELD - on_real_solve) > 0.04

    # the 23% drop across the band is still correct arithmetic
    assert PRESSURE_BAND_DISPLACEMENT_DROP == pytest.approx(0.767, abs=0.005)

    # the corrected figure, and the scatter the band mean concealed
    band, per_node, sd = 0.4818, 0.4542, 0.5061
    assert per_node < band
    assert band / per_node == pytest.approx(on_real_solve, abs=0.002)
    assert sd > per_node        # scatter exceeds the mean: no useful centre


def test_score_shell_refuses_to_speak_for_a_region_it_cannot_resolve():
    """Near the anchored surface the closed form predicts zero, so a per-node
    ratio divides by nothing. Those nodes are dropped, and dropping most of
    them warns rather than quietly reporting on the remainder."""
    from softcad.sim.closed_form import (MIN_EXPECTED_FRACTION, score_shell,
                                         shell_displacement)

    inner, outer, E, nu, p = 14.0, 20.0, 2.0e5, 0.45, 2.0e3
    assert 0 < MIN_EXPECTED_FRACTION < 1
    # a band straddling the anchored outer surface, where u -> 0 exactly:
    # the far end is still resolvable, the near end is not
    radii = np.linspace(outer - 0.7, outer, 200)
    directions = np.tile([0.0, 0.0, 1.0], (200, 1))
    rest = directions * radii[:, None]
    u = shell_displacement(radii, p, inner, outer, E, nu)[:, None] * directions
    kw = dict(pressure_pa=p, inner_mm=inner, outer_mm=outer, E=E, nu=nu)

    with pytest.warns(RuntimeWarning, match="not well posed"):
        near = score_shell(rest, rest + u, np.ones(200, dtype=bool), **kw)
    assert near.n_dropped > near.n_scored
    # what it does score, it still scores exactly
    assert near.ratio == pytest.approx(1.0, abs=1e-9)


def test_nodes_outside_the_material_band_are_excluded_from_per_node_scoring():
    """A faceted mesh puts most "cavity" nodes where there is no material.

    73% of the 398 nodes selected as the cavity sit inside the nominal 14 mm
    radius. `u(r)` there is an extrapolation, and it fails silently — it
    returns a larger expected displacement and deflates those nodes' ratios.
    The guard must exclude them without disturbing a field that is exact.
    """
    from softcad.sim.closed_form import score_shell, shell_displacement

    inner, outer, E, nu, p = 14.0, 20.0, 2.0e5, 0.45, 2.0e3
    kw = dict(pressure_pa=p, inner_mm=inner, outer_mm=outer, E=E, nu=nu)
    # half inside the material, half inside the cavity void
    radii = np.concatenate([np.linspace(14.1, 14.9, 50),
                            np.linspace(12.0, 13.9, 50)])
    directions = np.tile([0.0, 0.0, 1.0], (100, 1))
    rest = directions * radii[:, None]
    u = shell_displacement(radii, **kw)[:, None] * directions

    with pytest.warns(RuntimeWarning, match="outside the shell's own material"):
        s = score_shell(rest, rest + u, np.ones(100, dtype=bool), **kw)
    assert s.n_scored == 50 and s.n_dropped == 50
    # exactness is preserved on the nodes it keeps — a guard that changes the
    # answer on a known-correct input is a bug, not a guard
    assert s.ratio == pytest.approx(1.0, abs=1e-9)
    assert s.ratio_sd < 1e-9


def test_restricting_to_the_material_band_is_a_selection_not_a_correction():
    """0.4542 -> 0.6080 looks like a fix and is the collinear variable again.

    Radius and tet valence correlate at +0.953 on this mesh, so "nodes in the
    material band" (n=108, mean 0.6080) and "nodes of valence 16+" (n=102,
    mean 0.6065) are the same population reached two ways. Neither rescues
    the number: sd/mean goes 1.11 -> 0.95, and `USABLE_SCATTER` is set below
    both because that difference is not one this data can support.
    """
    from softcad.sim.closed_form import USABLE_SCATTER

    all_nodes = (398, 0.4542, 0.5061)
    in_band = (108, 0.6080, 0.5750)
    top_valence = (102, 0.6065)

    # the two "corrections" land on the same answer, because they are the
    # same nodes — not because they corroborate each other
    assert in_band[1] == pytest.approx(top_valence[1], abs=0.01)
    assert abs(in_band[0] - top_valence[0]) < 10

    # and neither is usable: scatter stays about the size of the mean
    for n, mean, sd in (all_nodes, in_band):
        assert sd / mean > USABLE_SCATTER, n
    assert USABLE_SCATTER < 0.95      # the bar does not sit between the two


def test_the_second_solver_exonerates_the_mesh():
    """Same mesh, nodes, BCs, load and scoring: Tier 2 scatters 7.2x less.

    Four candidates for Tier 1's pressure scatter asked what was wrong with
    the measurement. This asks whether the faceted mesh produces it, and
    answers no — Tier 1 and Tier 2 fail differently by construction (position
    projection vs global energy minimisation), so agreement would implicate
    the mesh and disagreement localises the defect to Tier 1.
    """
    from softcad.sim.closed_form import USABLE_SCATTER
    from softcad.sim.xpbd import TIER_SCATTER_ON_ONE_MESH

    t1 = TIER_SCATTER_ON_ONE_MESH["tier1"]
    t2 = TIER_SCATTER_ON_ONE_MESH["tier2"]
    assert t1 / t2 > 5                       # not a marginal difference
    assert t2 < USABLE_SCATTER < t1          # one is quotable, the other is not
    # the mesh cannot be the cause of a scatter only one solver shows
    assert t1 > 1.0 and t2 < 0.2


def test_the_recorded_pressure_shortfall_does_not_reproduce():
    """0.09 recorded, 0.7572 rebuilt by the same method. Direction, not size.

    Rebuilt at resolution 12 exactly as `TIER1_PRESSURE_UNDERPREDICTION`'s
    docstring specifies — anchored outer surface, internal pressure, mean
    radial displacement of the cavity nodes. Both scoring methods land an
    order of magnitude away, so the description omits something that mattered
    and the pair cannot be quoted as a magnitude.
    """
    from softcad.sim.xpbd import TIER1_PRESSURE_UNDERPREDICTION

    recorded_low, recorded_high = TIER1_PRESSURE_UNDERPREDICTION
    rebuilt_band_mean, rebuilt_per_node = 0.7572, 0.5920

    # the direction survives: every method under-predicts
    for v in (recorded_low, recorded_high, rebuilt_band_mean, rebuilt_per_node):
        assert 0.0 < v < 1.0

    # the magnitude does not — 8x apart, far outside any scoring difference
    assert rebuilt_band_mean / recorded_low > 8
    # and it is not the scoring method: both rebuilt figures are far from it
    assert min(rebuilt_band_mean, rebuilt_per_node) / recorded_high > 4


def test_the_pressure_warning_no_longer_states_the_figure_as_measured():
    """A user-facing number that does not reproduce must not read as fact."""
    from softcad.sim import AppliedPressure, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    material = mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    part = sc.box((20, 20, 20), center=(0, 0, 0)).with_material(material)
    mesh = tetrahedralize(part, resolution=6)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        XPBDSolver(mesh, [AppliedPressure(
            Selector("sphere", {"center": [0, 0, 0], "radius": 5.0}),
            kilopascals=10.0)])
    text = " ".join(str(w.message) for w in caught)
    assert "does not reproduce" in text
    assert "direction rather than a magnitude" in text
    # the coherence claim is separately supported and stays stated plainly
    assert "not coherent" in text
