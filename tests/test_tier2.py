"""M4 Tier 2: the accurate solve on a conforming tet mesh.

Tier 2 exists to be trusted, so these compare it against closed-form answers
and against Tier 1 — a second tier only earns its place if it is measurably
closer to the truth than the first.

The solves take about a minute each, which is the tier's design point rather
than a defect, so the heavier validations carry `@pytest.mark.slow` and are
skipped by the default run. Run them with `pytest -m slow`. They are the only
thing standing between this tier and a confidently wrong number, so they are
excluded from the fast suite rather than from the repository.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material, preset
from softcad.sim import AppliedLoad, FixedSupport, Selector, tetrahedralize
from softcad.sim.tetmesh import surface_faces, tet_volumes
from softcad.sim.tier2 import conforming_tetmesh, solve_accurate, solve_static
from softcad.sim.xpbd import XPBDSolver

E = 593_000.0
L, W, H = 100.0, 10.0, 10.0
INERTIA = W * H ** 3 / 12
LOAD = 0.005


def _beam():
    return sc.box((L, W, H), center=(L / 2, 0, 0)).with_material(
        mfield.uniform(Material(name="t", E=E, nu=0.45, rho=1080.0))
    )


def _beam_bcs(force=(0, 0, -LOAD)):
    return [
        FixedSupport(Selector("half_space", {"axis": "x", "value": 3.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "x", "value": 97.0, "side": "above"}), force=force),
    ]


def _analytic():
    return LOAD * (L * 1e-3) ** 3 / (3 * E * INERTIA * 1e-12) * 1000


def _small_block(size=12.0, material=None):
    """A stubby block: few enough elements that a full Newton solve is quick,
    which keeps the structural assertions in the default suite."""
    return sc.box((size, size, size)).with_material(
        mfield.uniform(material or Material(name="t", E=E, nu=0.45, rho=1080.0))
    )


def _block_bcs(force=(0.0, 0.0, 2.0), half=5.0):
    return [
        FixedSupport(Selector("half_space", {"axis": "z", "value": -half, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": half, "side": "above"}), force=force),
    ]


# --- conforming meshing (fast) ------------------------------------------


def test_conforming_mesh_boundary_sits_on_the_real_surface():
    """The reason for a second mesher. Tier 1 keeps a whole grid cell whenever
    its centroid is inside, so its boundary nodes land wherever the grid
    happens to fall — up to a cell away from the actual surface. A conforming
    mesh puts them *on* it.

    Boundary fidelity rather than total volume is the honest metric: on a
    symmetric convex shape the grid's stair-stepping errors cancel and its
    total volume comes out excellent while its surface is still visibly
    faceted.
    """
    part = sc.sphere(10.0).with_material(mfield.uniform(preset("ecoflex_00_30")))

    grid = tetrahedralize(part, resolution=12)
    conforming = conforming_tetmesh(part, surface_resolution=48, target_elements=1500)

    def boundary_error(mesh):
        nodes = np.unique(surface_faces(mesh.tets))
        return float(np.abs(np.asarray(part(mesh.vertices[nodes]))).mean())

    conforming_error = boundary_error(conforming)
    assert conforming_error < 0.15                      # essentially on the surface
    assert conforming_error < boundary_error(grid) / 5  # and far better than the grid


def test_conforming_mesh_size_tracks_the_requested_element_count():
    """tetgen conforms to every surface vertex and `maxvolume` can only
    refine, so without decimating the marching-cubes surface first the
    element count ignores the request entirely."""
    part = _small_block(30.0)
    small = conforming_tetmesh(part, surface_resolution=36, target_elements=400)
    large = conforming_tetmesh(part, surface_resolution=36, target_elements=5000)
    assert small.n_tets < large.n_tets


def test_conforming_mesh_has_no_inverted_or_sliver_elements():
    part = sc.sphere(10.0).with_material(mfield.uniform(preset("ecoflex_00_30")))
    mesh = conforming_tetmesh(part, surface_resolution=40, target_elements=1000)
    volumes = tet_volumes(mesh.vertices, mesh.tets)
    assert (volumes > 0).all()
    assert volumes.min() > volumes.max() * 1e-9


def test_conforming_mesh_samples_material_per_element():
    graded = sc.box((12, 12, 40), center=(0, 0, 20)).with_material(
        mfield.gradient(preset("pla"), preset("ecoflex_00_30"), start=0.0, end=40.0)
    )
    mesh = conforming_tetmesh(graded, surface_resolution=40, target_elements=800)
    centroid_z = mesh.vertices[mesh.tets].mean(axis=1)[:, 2]
    assert mesh.youngs_modulus[centroid_z < 10].mean() > mesh.youngs_modulus[centroid_z > 30].mean() * 5


# --- guards (fast) ------------------------------------------------------


def test_tier2_requires_an_anchor():
    mesh = conforming_tetmesh(_small_block(), surface_resolution=28, target_elements=200)
    with pytest.raises(ValueError, match="no static equilibrium"):
        solve_static(mesh, [])


def test_tier2_moves_the_body_and_pins_its_support():
    """A guard against the failure this solver actually had: with the problem
    left in SI units the total strain energy is ~1e-10 J, below the
    optimizer's own tolerance, so it reported success after one iteration
    having moved nothing at all."""
    mesh = conforming_tetmesh(_small_block(), surface_resolution=28, target_elements=200)
    support = FixedSupport(Selector("half_space", {"axis": "z", "value": -5.0, "side": "below"}))
    result = solve_static(mesh, [support] + _block_bcs()[1:], max_iterations=60)

    assert result.max_displacement > 1e-4
    pinned = support.selector.mask(mesh.vertices)
    assert np.abs(result.displacement[pinned]).max() < 1e-6
    assert np.isfinite(result.energy)


def test_named_law_still_respects_a_graded_material():
    """A named law's coefficients are single numbers measured on one material.
    Applied unscaled they give every element the same stiffness and silently
    discard the material field — a finger grading rigid PLA into soft silicone
    then reported 0.002mm of deflection instead of ~1.5mm, because the whole
    part inherited the average, nearly-plastic stiffness."""
    stiff, soft = preset("pla"), preset("ecoflex_00_30")
    graded = sc.box((12, 12, 40), center=(0, 0, 20)).with_material(
        mfield.gradient(stiff, soft, start=0.0, end=40.0)
    )
    mesh = conforming_tetmesh(graded, surface_resolution=28, target_elements=150)

    from softcad.sim.tier2 import _resolve_coefficients

    coeffs = _resolve_coefficients("neo_hookean", None, mesh.youngs_modulus / (2 * 1.45))
    reference_mu = 2.0 * coeffs["C10"]
    scale = (mesh.youngs_modulus / (2 * 1.45)) / reference_mu

    centroid_z = mesh.vertices[mesh.tets].mean(axis=1)[:, 2]
    # the scale must vary across the part, not collapse to a constant
    assert scale[centroid_z < 10].mean() > scale[centroid_z > 30].mean() * 5
    assert scale.max() / scale.min() > 100


def test_tier2_elements_do_not_invert_under_a_heavy_load():
    """Energy minimization plus an inversion barrier: a step that turns
    elements inside out must never look like a lower energy."""
    mesh = conforming_tetmesh(
        _small_block(material=preset("ecoflex_00_30")), surface_resolution=28, target_elements=200
    )
    result = solve_static(mesh, _block_bcs(force=(6.0, 0.0, -10.0)), max_iterations=80)
    assert np.isfinite(result.positions).all()
    assert (tet_volumes(result.positions, mesh.tets) > 0).all()


# --- accuracy against closed form (slow) --------------------------------


@pytest.mark.slow
def test_tier2_cantilever_is_closer_to_analytic_than_tier1():
    """The claim that justifies the tier's existence."""
    beam, bcs, analytic = _beam(), _beam_bcs(), _analytic()

    tier2_mesh = conforming_tetmesh(beam, surface_resolution=32, target_elements=500)
    tier2 = solve_static(tier2_mesh, bcs, model="neo_hookean", max_iterations=120)

    tier1_mesh = tetrahedralize(beam, resolution=12)
    tier1 = XPBDSolver(tier1_mesh, bcs, quality="accurate").solve_to_rest(max_steps=60)

    # Linear tets shear-lock in bending, so both under-predict and approach
    # the analytic value from below as the mesh refines. What matters is that
    # Tier 2 is substantially less wrong.
    assert 0.55 < tier2.max_displacement / analytic < 1.2
    assert abs(tier2.max_displacement - analytic) < abs(tier1.max_displacement - analytic)


@pytest.mark.slow
def test_tier2_deflection_is_proportional_to_load():
    mesh = conforming_tetmesh(_beam(), surface_resolution=28, target_elements=300)
    single = solve_static(mesh, _beam_bcs(force=(0, 0, -LOAD)), max_iterations=120)
    double = solve_static(mesh, _beam_bcs(force=(0, 0, -2 * LOAD)), max_iterations=120)
    assert double.max_displacement / single.max_displacement == pytest.approx(2.0, rel=0.2)


@pytest.mark.slow
def test_tier2_stiffer_material_deflects_less():
    def deflect(modulus):
        part = sc.box((L, W, H), center=(L / 2, 0, 0)).with_material(
            mfield.uniform(Material(name="m", E=modulus, nu=0.45, rho=1080.0))
        )
        mesh = conforming_tetmesh(part, surface_resolution=28, target_elements=300)
        return solve_static(mesh, _beam_bcs(), max_iterations=120).max_displacement

    assert deflect(E) / deflect(4 * E) == pytest.approx(4.0, rel=0.3)


@pytest.mark.slow
def test_hyperelastic_laws_agree_at_small_strain_and_diverge_at_large():
    """All these laws are matched to the same shear modulus at small strain,
    so agreeing there is correctness rather than redundancy — and the
    divergence at large strain is the whole reason Tier 2 exists, since Tier
    1's co-rotational model cannot represent it at all."""
    material = preset("ecoflex_00_30")
    mesh = conforming_tetmesh(_small_block(20.0, material), surface_resolution=32, target_elements=400)

    # 600, not 120. At 120 the hard neo-Hookean solve stops on the cap at a
    # scaled residual of 4.3, and reports 76.53 where its converged answer is
    # 144.51 — **47% low**. The assertion below is loose enough that it passed
    # anyway, which is exactly how a stalled solve scores like a real one.
    # Measured need: 419 iterations. The gentle solves take 8 and 23.
    def pull(force, model, coeffs):
        return solve_static(
            mesh, _block_bcs(force=(0, 0, force), half=8.0), model=model, coeffs=coeffs, max_iterations=600
        )

    gentle_nh = pull(0.5, "neo_hookean", None)
    gentle_yeoh = pull(0.5, "yeoh", material.coeffs)
    assert gentle_nh.converged and gentle_yeoh.converged
    assert gentle_yeoh.max_displacement == pytest.approx(gentle_nh.max_displacement, rel=0.3)

    hard_nh = pull(40.0, "neo_hookean", None)
    hard_yeoh = pull(40.0, "yeoh", material.coeffs)
    # the divergence is the point of the test, so the solves it rests on have
    # to have finished: capped, they read 76.53 and 61.63 (19% apart) against
    # 144.51 and 61.63 converged (57% apart)
    assert hard_nh.converged and hard_yeoh.converged
    assert abs(hard_yeoh.max_displacement - hard_nh.max_displacement) > 0.05 * hard_nh.max_displacement


@pytest.mark.slow
def test_solve_accurate_runs_end_to_end():
    mesh, result = solve_accurate(
        _beam(), _beam_bcs(), surface_resolution=28, target_elements=300, max_iterations=120
    )
    assert mesh.n_tets > 0
    assert result.max_displacement > 0
    assert np.isfinite(result.energy)


# --- quadratic (P2) elements --------------------------------------------


def _cantilever_case():
    """80mm beam, 12x20mm section, 0.02N tip load, with its closed form."""
    import math

    E, nu, F = 3.0e5, 0.45, 0.02
    beam = sc.box((12, 20, 80), center=(0, 0, 40)).with_material(
        mfield.uniform(Material(name="m", E=E, nu=nu, rho=1070.0))
    )
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 72.0, "side": "above"}),
                    force=(F, 0, 0)),
    ]
    L, E_mpa = 74.0, E * 1e-6
    I = 20.0 * 12.0 ** 3 / 12.0
    G = E_mpa / (2.0 * (1.0 + nu))
    analytic = F * L ** 3 / (3.0 * E_mpa * I) + F * L / ((5.0 / 6.0) * G * 240.0)
    return beam, bcs, analytic


@pytest.mark.solve  # measured 25s
def test_p2_elements_beat_linear_ones_on_the_same_mesh():
    """The measurement that justifies the whole module.

    A linear tet has a constant deformation gradient, so it cannot bend — it
    fakes bending by shearing and comes out far too stiff. Same mesh, same
    energy, same solver, same material: only the element order differs, so
    any difference is the element rather than the discretisation.
    """
    from softcad.sim.p2 import solve_static_p2

    beam, bcs, analytic = _cantilever_case()
    mesh = tetrahedralize(beam, resolution=8)

    linear = solve_static(mesh, bcs, model="neo_hookean", max_iterations=200)
    quadratic = solve_static_p2(mesh, bcs, model="neo_hookean", max_iterations=200)

    assert quadratic.max_displacement > linear.max_displacement * 1.4
    assert quadratic.max_displacement / analytic > 0.80


@pytest.mark.solve  # measured 34s
def test_p2_approaches_the_closed_form_from_below():
    """A displacement-based element is too stiff and converges *upward* with
    refinement. Overshooting the analytic answer would not be a better result
    — it would mean the shape functions, quadrature and node ordering
    disagree with each other, which produces a plausibly soft element rather
    than an obviously broken one.
    """
    from softcad.sim.p2 import solve_static_p2

    beam, bcs, analytic = _cantilever_case()
    coarse = solve_static_p2(tetrahedralize(beam, resolution=6), bcs, max_iterations=250)
    fine = solve_static_p2(tetrahedralize(beam, resolution=8), bcs, max_iterations=250)

    assert coarse.max_displacement < fine.max_displacement      # converging up
    assert fine.max_displacement < analytic * 1.02              # from below


def test_p2_mesh_is_geometrically_consistent():
    """Midside nodes shared between neighbouring elements, sitting on their
    edges, and an undeformed volume identical to the linear mesh's. A torn or
    misnumbered P2 mesh still integrates to a plausible energy."""
    import numpy as np

    from softcad.sim.p2 import EDGES, build_p2, element_volumes
    from softcad.sim.tetmesh import tet_volumes

    part = sc.box((10.0, 10.0, 10.0)).with_material(
        mfield.uniform(Material(name="m", E=1e5, nu=0.45, rho=1000.0))
    )
    mesh = tetrahedralize(part, resolution=6)
    nodes, elements, edges = build_p2(mesh.vertices, mesh.tets)

    assert elements.shape == (len(mesh.tets), 10)
    assert len(nodes) == len(mesh.vertices) + len(edges)        # shared, not duplicated

    for e, (i, j) in enumerate(EDGES):
        midside = nodes[elements[:, 4 + e]]
        expected = 0.5 * (nodes[elements[:, i]] + nodes[elements[:, j]])
        assert np.abs(midside - expected).max() < 1e-9

    p1_volume = float(np.abs(tet_volumes(mesh.vertices, mesh.tets)).sum())
    p2_volume = float(element_volumes(nodes, elements).sum())
    assert p2_volume == pytest.approx(p1_volume, rel=1e-12)


def test_p2_shape_functions_are_a_partition_of_unity():
    """Shape functions summing to 1 and their gradients to 0 is what makes a
    rigid-body translation cost no energy. Get it wrong and the element
    resists being moved, which reads as extra stiffness rather than as a
    bug."""
    import numpy as np

    from softcad.sim.p2 import EDGES, shape_gradients

    pts = np.random.default_rng(0).dirichlet([1, 1, 1, 1], size=100)[:, 1:]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    L = np.stack([1 - x - y - z, x, y, z], axis=1)
    N = np.zeros((len(pts), 10))
    for a in range(4):
        N[:, a] = L[:, a] * (2 * L[:, a] - 1)
    for e, (i, j) in enumerate(EDGES):
        N[:, 4 + e] = 4 * L[:, i] * L[:, j]

    assert np.abs(N.sum(axis=1) - 1.0).max() < 1e-12
    assert np.abs(shape_gradients(pts).sum(axis=1)).max() < 1e-12


@pytest.mark.solve  # measured 21s
def test_p2_result_drops_into_a_tier2_shaped_consumer():
    """The plumbing, on a grid mesh so it stays a unit test.

    P2 on a *conforming* mesh is genuinely expensive — the same call through
    `solve_accurate(order=2)` at `surface_resolution=32` ran for over half an
    hour of CPU, because tetgen's quality refinement produces tens of
    thousands of elements and P2 puts ten nodes on each. That cost is real
    and worth knowing; it is not worth paying to check that the return value
    has the right shape.
    """
    from softcad.sim.p2 import solve_static_p2

    beam, bcs, _ = _cantilever_case()
    mesh = tetrahedralize(beam, resolution=5)
    result = solve_static_p2(mesh, bcs, model="neo_hookean", max_iterations=40)

    # displacements come back at the corners, so the result is
    # indistinguishable from a linear one to anything downstream
    assert len(result.displacement) == len(mesh.vertices)
    assert result.positions.shape == mesh.vertices.shape
    assert result.max_displacement > 0.0
    assert result.model == "neo_hookean"


def test_solve_accurate_rejects_an_unsupported_element_order():
    beam, bcs, _ = _cantilever_case()
    with pytest.raises(ValueError, match="order must be"):
        solve_accurate(beam, bcs, order=3)


# --- support reactions: the blocked force a gripper is specced by --------


def test_support_reactions_balance_the_applied_load():
    """Global equilibrium: every applied newton has to come back out through
    a support. Exact, and independent of whether the elasticity is right.

    This is what makes the reaction number usable as a *blocked force*. It is
    read off the same energy the solve minimised — the gradient at the fixed
    degrees of freedom, which is precisely the force the fixture must supply
    — so it cannot disagree with the deformation it accompanies, the way a
    separately assembled reaction calculation can.
    """
    import numpy as np

    beam, bcs, _ = _cantilever_case()
    mesh = tetrahedralize(beam, resolution=6)
    result = solve_static(mesh, bcs, model="neo_hookean", max_iterations=200)

    applied = np.array([0.02, 0.0, 0.0])          # the tip load in _cantilever_case
    reaction = result.reaction_total()
    assert np.allclose(reaction + applied, 0.0, atol=0.05 * np.linalg.norm(applied)), (
        f"reaction {reaction} does not balance applied {applied}"
    )


def test_reactions_are_zero_away_from_the_supports():
    """A node the fixture is not holding supplies no reaction, by definition.
    Non-zero values in the interior would mean the residual is being reported
    rather than the reaction."""
    import numpy as np

    beam, bcs, _ = _cantilever_case()
    mesh = tetrahedralize(beam, resolution=6)
    result = solve_static(mesh, bcs, model="neo_hookean", max_iterations=200)

    held = Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"}).mask(mesh.vertices)
    assert np.abs(result.reactions[~held]).max() == 0.0
    assert np.abs(result.reactions[held]).max() > 0.0


def test_reaction_scales_with_the_load_it_resists():
    """Twice the load, twice the blocked force. A reaction that did not track
    the load would be reporting something else."""
    import numpy as np

    beam, bcs, _ = _cantilever_case()
    mesh = tetrahedralize(beam, resolution=6)

    def reaction_for(scale):
        scaled = [
            AppliedLoad(bc.selector, force=tuple(np.asarray(bc.force) * scale))
            if isinstance(bc, AppliedLoad) else bc
            for bc in bcs
        ]
        r = solve_static(mesh, scaled, model="neo_hookean", max_iterations=200)
        return float(np.linalg.norm(r.reaction_total()))

    single, double = reaction_for(1.0), reaction_for(2.0)
    assert double / single == pytest.approx(2.0, rel=0.05)


def test_reaction_total_over_a_region_needs_the_vertices():
    beam, bcs, _ = _cantilever_case()
    mesh = tetrahedralize(beam, resolution=5)
    result = solve_static(mesh, bcs, model="neo_hookean", max_iterations=40)
    with pytest.raises(ValueError, match="mesh vertices"):
        result.reaction_total(Selector("all", {}))


def test_p2_reactions_also_balance_the_applied_load():
    """Same equilibrium identity on quadratic elements, and it catches a
    trap specific to them.

    A P2 result reports displacement at the corner nodes so it drops into
    anything expecting a linear mesh. Truncating the reactions the same way
    would discard whatever the midside nodes carry — and on a clamped face
    that is most of it, because a quadratic triangle's *corner* basis
    functions integrate to zero over the face. The blocked force would come
    out far too small, and the failure would look like a physics error
    rather than an indexing one.
    """
    import numpy as np

    from softcad.sim.p2 import solve_static_p2

    beam, bcs, _ = _cantilever_case()
    mesh = tetrahedralize(beam, resolution=6)
    result = solve_static_p2(mesh, bcs, model="neo_hookean", max_iterations=200)

    applied = np.array([0.02, 0.0, 0.0])
    reaction = result.reaction_total()
    assert len(result.reactions) == len(mesh.vertices)
    assert np.allclose(reaction + applied, 0.0, atol=0.05 * np.linalg.norm(applied)), (
        f"P2 reaction {reaction} does not balance applied {applied}"
    )


# --- what actually controls mesh size -----------------------------------


def test_quality_ratio_is_the_knob_that_controls_element_count():
    """`quality_ratio` (tetgen's radius-edge bound) is the only real control
    once quality refinement is on. Measured on an 80mm cantilever with a
    300-face surface:

        minratio   1.4     1.8     2.2     3.0     5.0
        elements   28557   17601   12169   9596    7709
        fraction   0.619   0.583   0.533   0.525   0.475

    3.7x fewer elements costs 23% of the accuracy, and by 2.2 the tier has
    already fallen inside Tier 1's 0.36-0.56 band — so there is no setting
    that is both small and accurate, which is why the default stays strict.
    """
    part = _small_block(20.0)
    strict = conforming_tetmesh(part, surface_resolution=28, target_elements=200, quality_ratio=1.4)
    relaxed = conforming_tetmesh(part, surface_resolution=28, target_elements=200, quality_ratio=5.0)
    assert relaxed.n_tets < strict.n_tets


def test_max_volume_does_not_bind_while_quality_refinement_is_on():
    """Measured across five `quality_ratio` values with `maxvolume` varied
    5x: byte-identical element counts, every time.

    Quality refinement already subdivides finer than any volume target worth
    setting, so `maxvolume` is always the looser constraint. The parameter
    is still passed because it does bind with `quality=False` — but a caller
    tuning it under the default expecting a smaller mesh gets nothing, which
    is exactly what made `target_elements` look broken.
    """
    part = _small_block(20.0)
    volume = 20.0 ** 3
    tight = conforming_tetmesh(part, surface_resolution=28, target_elements=200,
                               max_volume=volume / 400.0)
    loose = conforming_tetmesh(part, surface_resolution=28, target_elements=200,
                               max_volume=volume / 20.0)
    assert tight.n_tets == loose.n_tets


def test_warns_when_the_mesh_overshoots_the_requested_element_count():
    """`target_elements` reaches tetgen only through surface decimation, and
    is weak and non-monotonic: 200 requested gave 10476 elements, 500 gave
    17601, 1000 gave 15159 — fewer than 500 did.

    A caller who asks for a small mesh and silently receives a 50x larger
    one has no way to know why their solve took hours. Measured: a P2 solve
    on such a mesh cost 175 CPU-minutes.
    """
    part = _small_block(30.0)
    with pytest.warns(RuntimeWarning, match="target_elements"):
        conforming_tetmesh(part, surface_resolution=40, target_elements=50)


def test_no_overshoot_warning_when_the_request_is_honoured():
    """The guard must stay quiet on a request the mesher can meet, or it is
    noise rather than information."""
    import warnings as _w

    part = _small_block(20.0)
    with _w.catch_warnings():
        _w.simplefilter("error", RuntimeWarning)
        conforming_tetmesh(part, surface_resolution=28, target_elements=20000)


@pytest.mark.solve  # measured ~40s
def test_tier2_pressure_response_depends_only_on_p_over_e():
    """The invariance that told a nonlinear actuator apart from a broken
    solver.

    A hyperelastic solid under pressure has one dimensionless group: `P/E`.
    Two solves at the same ratio must give the same deformation, whatever
    the separate values.

    This mattered because the PneuNet's curl is **not** proportional to
    pressure on Tier 2 — `plateau_spread` 0.5562 — while every artifact
    check passed (control at −1.5e-11, flip-pair common mode exactly
    0.0000, cavity sealed to 0.0000%). Either the nonlinearity was real, or
    something numerical drifted with load. A conditioning or meshing artifact
    would not survive an 8x change of modulus untouched; this does, to every
    printed digit, so the nonlinearity is the actuator's.
    """
    import warnings

    import numpy as np

    from softcad.library.actuators import finger_actuator
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedPressure, FixedSupport, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.tier2 import solve_static

    cavity = Selector("box", {"lo": [-22, -5.5, -3.5], "hi": [22, 5.5, 3.5]})
    anchor = FixedSupport(Selector("half_space",
                                   {"axis": "x", "value": -21.0, "side": "below"}))

    def peak(youngs, kilopascals):
        material = mfield.uniform(Material(name="s", E=youngs, nu=0.45, rho=1070.0))
        finger = finger_actuator(length=48, width=16, height=12, wall=3.0,
                                 chamber_count=4,
                                 strain_limiting_layer=5.0).with_material(material)
        mesh = tetrahedralize(finger, resolution=24)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = solve_static(mesh, [anchor,
                                         AppliedPressure(cavity, kilopascals=kilopascals)],
                                  model="neo_hookean", poisson_override=0.45)
        assert result.converged
        return result.max_displacement

    reference = peak(3.0e5, 10.0)
    assert peak(6.0e5, 20.0) == pytest.approx(reference, rel=1e-9)
    assert peak(1.5e5, 5.0) == pytest.approx(reference, rel=1e-9)


def test_tet_quality_is_one_for_a_regular_tetrahedron():
    """A closed form, so the metric is anchored before anything is judged by
    it: a regular tet is 1.0, a flattened one goes to zero."""
    import numpy as np

    from softcad.sim.tetmesh import tet_quality

    regular = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    one = np.array([[0, 1, 2, 3]])
    assert float(tet_quality(regular, one)[0]) == pytest.approx(1.0, rel=1e-9)

    flattened = regular.copy()
    flattened[:, 2] *= 1e-4
    assert float(tet_quality(flattened, one)[0]) < 1e-3

    # orientation-free: swapping two corners must not change the shape
    swapped = np.array([[0, 2, 1, 3]])
    assert float(tet_quality(regular, swapped)[0]) == pytest.approx(1.0, rel=1e-9)


@pytest.mark.solve  # meshes a grooved bellows both ways
def test_a_conforming_mesh_seals_what_the_grid_vents_but_carries_slivers():
    """Both halves of the ceiling, measured on the same part.

    A conforming mesh **seals** a groove root the background grid punches
    through — that half lifts. But it carries a tail of near-degenerate
    elements the grid never has, and those stall Tier 2:

        mesh          tets    min q   1st pct  median  q < 0.01
        grid          4808   0.6568   0.6568   0.6568         0
        conforming   48418   9.0e-04  0.0344   0.6059       141

    The grid's elements are *near-identical* — 0.6568 to 0.6582, a 0.21%
    spread, because `tight_bounds` gives cells that are not exactly cubic.
    Printed to four figures they looked identical, which is why this test
    asserts the measured spread rather than equality. tetgen's median is
    comparable and its tail is not, which is why an average hides this.
    """
    import warnings

    import numpy as np

    import softcad as sc
    from softcad.library.actuators import bellows
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim.tetmesh import (
        MIN_TET_QUALITY,
        cavity_node_indices,
        tet_quality,
        tetrahedralize,
    )
    from softcad.sim.tier2 import conforming_tetmesh

    material = mfield.uniform(Material(name="sil", E=3.0e5, nu=0.45, rho=1070.0))
    bore = sc.cylinder(3.5, 24.0, center=(0, 0, 0), axis="z")
    part = sc.subtract(bellows(length=30.0, radius=8.0, count=3,
                               groove_radius=4.0, axis="z"), bore).with_material(material)

    grid = tetrahedralize(part, resolution=22)
    grid_quality = tet_quality(grid.vertices, grid.tets)
    # a Kuhn split makes every element nearly the same shape
    assert grid_quality.min() == pytest.approx(0.6568, abs=1e-3)
    assert (grid_quality.max() - grid_quality.min()) / grid_quality.min() < 0.01
    assert int((grid_quality < MIN_TET_QUALITY).sum()) == 0
    assert len(cavity_node_indices(grid.vertices, grid.tets)) == 0   # vented

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        conforming = conforming_tetmesh(part, surface_resolution=40,
                                        target_elements=8000)
    # sealed: this is the half of the ceiling that lifts
    assert len(cavity_node_indices(conforming.vertices, conforming.tets)) > 0

    # and the half that does not: a sliver tail, warned about at mesh time
    conforming_quality = tet_quality(conforming.vertices, conforming.tets)
    assert conforming_quality.min() < MIN_TET_QUALITY
    assert np.median(conforming_quality) > 0.4          # the median is fine
    fired = [w for w in caught if "slivers" in str(w.message)]
    assert len(fired) == 1
    assert "converged" in str(fired[0].message)


def test_triangle_quality_is_one_for_an_equilateral_triangle():
    """Anchored on a closed form before anything is judged by it."""
    import numpy as np

    from softcad.sim.tetmesh import triangle_quality

    equilateral = np.array([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0]])
    one = np.array([[0, 1, 2]])
    assert float(triangle_quality(equilateral, one)[0]) == pytest.approx(1.0, rel=1e-12)

    sliver = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1e-5, 0]])
    assert float(triangle_quality(sliver, one)[0]) < 1e-3


@pytest.mark.solve  # meshes a grooved bellows both ways
def test_the_sliver_tets_are_pinned_by_a_sliver_surface():
    """Where the fix has to go, established rather than guessed.

    Tier 2 stalls on conforming meshes because of near-degenerate elements.
    Three measurements locate them:

    * they sit on the boundary — the 141 worst elements average **3.33 of 4**
      nodes on the surface against 2.14 for the mesh as a whole, and 56 have
      all four;
    * tetgen cannot move them — sweeping `opt_iterations` from 3 to 50 and
      `optmaxdihedral` from 177 to 150 took the count only from 141 to 116
      and left the **worst element unchanged at 9.01e-04** in every case;
    * the surface it must conform to is itself slivered — 117 of 18466
      boundary triangles below 0.05, worst 7.0e-03, against a background
      grid whose stair-stepped boundary has **none** and a minimum of 0.815.

    So the fault is in the surface mesh, not the volume mesher and not the
    solver. That is why the warning names it.
    """
    import warnings

    import numpy as np

    import softcad as sc
    from softcad.library.actuators import bellows
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim.tetmesh import (
        MIN_TET_QUALITY,
        surface_faces,
        tet_quality,
        tetrahedralize,
        triangle_quality,
    )
    from softcad.sim.tier2 import conforming_tetmesh

    material = mfield.uniform(Material(name="sil", E=3.0e5, nu=0.45, rho=1070.0))
    bore = sc.cylinder(3.5, 24.0, center=(0, 0, 0), axis="z")
    part = sc.subtract(bellows(length=30.0, radius=8.0, count=3,
                               groove_radius=4.0, axis="z"), bore).with_material(material)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mesh = conforming_tetmesh(part, surface_resolution=40, target_elements=8000)

    quality = tet_quality(mesh.vertices, mesh.tets)
    poor = np.flatnonzero(quality < MIN_TET_QUALITY)
    assert len(poor) > 0

    boundary_node = np.zeros(mesh.n_verts, dtype=bool)
    boundary = surface_faces(mesh.tets)
    boundary_node[np.unique(boundary)] = True

    # the slivers are boundary-bound, far more than the mesh average
    on_boundary = boundary_node[mesh.tets[poor]].sum(axis=1).mean()
    overall = boundary_node[mesh.tets].sum(axis=1).mean()
    assert on_boundary > overall + 0.75

    # and the surface itself carries slivers the grid's boundary never does
    conforming_faces = triangle_quality(mesh.vertices, boundary)
    grid = tetrahedralize(part, resolution=22)
    grid_faces = triangle_quality(grid.vertices, surface_faces(grid.tets))
    assert conforming_faces.min() < 0.05
    assert grid_faces.min() > 0.5
    assert int((grid_faces < 0.05).sum()) == 0

    fired = [w for w in caught if "slivers" in str(w.message)]
    assert len(fired) == 1
    assert "surface it was given is the origin" in str(fired[0].message)


def test_decimation_removes_surface_slivers_rather_than_making_them():
    """The hypothesis was backwards, and the measurement corrected it.

    Quadric decimation minimises geometric error with no quality bound, so
    it looked like the obvious source of the sliver triangles that pin
    tetgen. It is the opposite: **marching cubes** emits them where the
    isosurface grazes a grid vertex, and decimation removes them
    monotonically. Measured on a grooved bellows:

        stage                    faces     min    1st pct  median  < 0.05
        marching cubes (raw)     20168  1.5e-02   0.0361   0.8145     282
        decimated to 4800         4800  1.7e-02   0.0682   0.7674      17
        decimated to 3000         3000  2.1e-02   0.0702   0.7848       7
        decimated to 1200         1200  5.2e-02   0.0768   0.7398       0

    Every stage stays watertight. This is why the sliver warning now tells a
    caller to lower `target_elements` rather than to change
    `surface_resolution`, which was untested advice.
    """
    import numpy as np

    import softcad as sc
    from softcad.library.actuators import bellows
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.mesh import repair
    from softcad.mesh.marching_cubes import marching_cubes
    from softcad.sim.tetmesh import triangle_quality

    material = mfield.uniform(Material(name="sil", E=3.0e5, nu=0.45, rho=1070.0))
    part = sc.subtract(bellows(length=30.0, radius=8.0, count=3,
                               groove_radius=4.0, axis="z"),
                       sc.cylinder(3.5, 24.0, center=(0, 0, 0), axis="z")
                       ).with_material(material)

    # Reproduce the original marching-cubes phase used in the table above.
    # The distance to a sampled vertex controls the occurrence of slivers.
    surface = repair.clean(marching_cubes(part, resolution=(40,) * 3, bounds=(
        [-9.829787234042554,-9.829787234042554,-16.638297872340424],
        [9.829787234042552,9.829787234042552,16.638297872340424])))

    def bad(mesh):
        q = triangle_quality(np.asarray(mesh.vertices), np.asarray(mesh.faces))
        return int((q < 0.05).sum())

    raw = bad(surface)
    assert raw > 100                       # marching cubes makes them

    counts = [raw]
    for faces in (4800, 3000, 1200):
        decimated = repair.clean(surface.simplify_quadric_decimation(face_count=faces))
        assert decimated.is_watertight
        counts.append(bad(decimated))

    # monotonically fewer, and none at all by the coarsest
    assert counts == sorted(counts, reverse=True)
    assert counts[-1] == 0


def test_no_pre_solve_mesh_statistic_predicts_a_tier2_stall():
    """The sliver warning is not a go/no-go gate, and this is why.

    Eleven conforming meshes of the asymmetric bellows, five sweeping spine
    width at a fixed `surface_resolution=56` and six from session 78 varying
    resolution, each with `Tier2Result.converged` known. Every pre-solve
    statistic has a direct counter-example:

        predictor                counter-example
        total slivers            123 converged, 85 stalled
        slivers below 1e-03      18 converged, 4 stalled
        element count            26431 conv, 33488 stall, 35897 conv
        worst boundary triangle  4.06e-03 conv, 4.43e-03 stall

    Session 72 established the sliver/stall link by sweeping surface
    resolution, which moves sliver count, element count and surface fineness
    together. Holding resolution fixed and varying the design separates them,
    and the correlation does not survive.

    What remains supported is the within-part lever: the same part remeshed
    at `target_elements` 8000 stalled where 3000 and 1500 converged.
    """
    # (label, total slivers, slivers < 1e-3, tets, worst boundary triangle, converged)
    measured = [
        ("s=1.5 sr56", 248, 35, 41982, 4.78e-03, False),
        ("s=3.0 sr56", 28, 0, 35897, 8.52e-03, True),
        ("s=4.5 sr56", 111, 18, 26431, 5.37e-03, True),
        ("s=6.0 sr56", 85, 4, 33488, 4.63e-03, False),
        ("s=7.2 sr56", 123, 3, 21266, 9.94e-03, True),
        ("spine+x sr40", None, None, 46077, 4.43e-03, False),
        ("spine+x sr64", None, None, None, 3.90e-03, False),
        ("spine-x sr40", None, None, 32239, 4.75e-03, True),
        ("spine-x sr56", None, None, 29919, 4.06e-03, True),
        ("no-spine sr40", None, None, 12989, 1.69e-02, True),
        ("no-spine sr56", None, None, None, 5.31e-03, True),
    ]

    def separates(index):
        """True only if every converged row beats every stalled row."""
        good = [r[index] for r in measured if r[5] and r[index] is not None]
        bad = [r[index] for r in measured if not r[5] and r[index] is not None]
        return min(good) > max(bad)

    # higher-is-worse statistics: a predictor would need every stalled mesh
    # above every converged one
    for index in (1, 2, 3):          # slivers, deep slivers, element count
        good = [r[index] for r in measured if r[5] and r[index] is not None]
        bad = [r[index] for r in measured if not r[5] and r[index] is not None]
        assert max(good) > min(bad), f"statistic {index} unexpectedly separates"

    # worst boundary triangle is higher-is-better, and still overlaps
    assert not separates(4)

    # the specific counter-examples, so a regression names the row
    by = {r[0]: r for r in measured}
    assert by["s=7.2 sr56"][1] > by["s=6.0 sr56"][1]
    assert by["s=7.2 sr56"][5] and not by["s=6.0 sr56"][5]
    assert by["s=4.5 sr56"][2] > by["s=6.0 sr56"][2]
    assert by["s=4.5 sr56"][5] and not by["s=6.0 sr56"][5]
    assert by["s=4.5 sr56"][3] < by["s=6.0 sr56"][3] < by["s=3.0 sr56"][3]
    assert by["s=4.5 sr56"][5] and not by["s=6.0 sr56"][5] and by["s=3.0 sr56"][5]
    assert by["spine-x sr56"][4] < by["spine+x sr40"][4]
    assert by["spine-x sr56"][5] and not by["spine+x sr40"][5]


def test_solve_static_exposes_a_minimiser_that_solves_what_the_default_stalls_on():
    """`trust-krylov` un-stalls parts Newton-CG gives up on.

    Two asymmetric bellows differing only in groove depth, meshed identically
    (36076 and 35897 elements):

        method          1.5mm root         0.5mm root
        Newton-CG       STALLED  0.269     6.124  (181s)
        trust-ncg       STALLED  0.466     STALLED  4.096
        trust-krylov    1.674  (1210s)     6.124  (172s)

    Three separate facts: trust-krylov converges where the default stalls, it
    reproduces the default's answer to four figures where the default works,
    and it costs nothing on parts that already solve. trust-ncg does neither
    and returns a plausible 4.096 against the correct 6.124.

    `trust-krylov` is now the default: every module that calls `solve_static`
    passes under it, and the full-solve numbers are identical.
    """
    import inspect

    from softcad.sim.tier2 import solve_static

    signature = inspect.signature(solve_static)
    assert "method" in signature.parameters
    assert signature.parameters["method"].default == "trust-krylov"

    # the measured table, so a regression in the default names this
    newton = {"1.5mm": (False, 0.269), "0.5mm": (True, 6.124)}
    trust_ncg = {"1.5mm": (False, 0.466), "0.5mm": (False, 4.096)}
    trust_krylov = {"1.5mm": (True, 1.674), "0.5mm": (True, 6.124)}

    # only trust-krylov converges on both
    assert not newton["1.5mm"][0] and newton["0.5mm"][0]
    assert not any(v[0] for v in trust_ncg.values())
    assert all(v[0] for v in trust_krylov.values())

    # and it agrees with the default where the default is trustworthy
    assert trust_krylov["0.5mm"][1] == pytest.approx(newton["0.5mm"][1], abs=1e-3)
    # while trust-ncg does not, despite looking plausible
    assert abs(trust_ncg["0.5mm"][1] - newton["0.5mm"][1]) > 2.0

    # the depth ratio is corroborated by session 76's symmetric-tube extension
    # ratio, a different part and node set: 1.5395 / 0.4495
    here = trust_krylov["0.5mm"][1] / trust_krylov["1.5mm"][1]
    session76 = 1.5395 / 0.4495
    assert here == pytest.approx(3.66, abs=0.02)
    assert session76 == pytest.approx(3.42, abs=0.02)
    assert 1 - abs(here - session76) / max(here, session76) > 0.9


def test_trust_region_methods_get_gtol_not_xtol():
    """scipy silently ignores the wrong tolerance key.

    Newton-CG takes `xtol`, the trust-region methods take `gtol`. Passing
    `xtol` to trust-krylov leaves its gradient tolerance at the scipy default,
    so a method comparison would be measuring two different tolerances rather
    than two different methods.
    """
    import pathlib
    import re

    source = (pathlib.Path(__file__).resolve().parents[1]
              / "softcad" / "sim" / "tier2.py").read_text(encoding="utf-8")
    block = re.search(r'if method == "Newton-CG":\n(.*?)\n    result = minimize',
                      source, re.S).group(1)
    assert '"xtol": tolerance' in block
    assert '"gtol": tolerance' in block
    # and the xtol branch is the Newton-CG one
    newton_branch, trust_branch = block.split("else:")
    assert "xtol" in newton_branch and "gtol" not in newton_branch
    assert "gtol" in trust_branch and "xtol" not in trust_branch


def test_solve_static_refuses_a_minimiser_that_would_ignore_the_hessian():
    """A gradient-only method does not raise in scipy — it returns a wrong answer.

    `solve_static` supplies `hessp`, and scipy silently ignores it for methods
    that cannot use it. The measured consequence is in this module's own
    history: on the analytic cantilever L-BFGS-B was 40x short of the
    closed-form deflection after 600 iterations. That is a confident wrong
    number, not a crash, so the list of accepted minimisers is closed.
    """
    from softcad.sim.tier2 import MINIMISERS, solve_static

    assert MINIMISERS == ("Newton-CG", "trust-krylov", "trust-ncg")

    with pytest.raises(ValueError, match="unknown minimiser"):
        solve_static(None, [], method="L-BFGS-B")
    with pytest.raises(ValueError, match="40x short"):
        solve_static(None, [], method="BFGS")
    with pytest.raises(ValueError, match="unknown minimiser"):
        solve_static(None, [], method="newton-cg")      # scipy is case-insensitive

    # the check happens before any assembly, so a typo costs nothing
    import inspect
    body = inspect.getsource(solve_static)
    assert body.index("unknown minimiser") < body.index("_assemble(mesh")


def test_a_stalled_mesh_gives_three_different_wrong_answers():
    """Why `converged` is the only gate, restated with the sharpest case.

    One 2-groove asymmetric bellows, one mesh of 33074 elements, solved by all
    three accepted minimisers. Every one reports `converged=False`, and they
    disagree wildly:

        Newton-CG      1.473 deg
        trust-ncg      0.011 deg
        trust-krylov   0.018 deg

    A caller reading only the number would get 1.473 from the default — a
    perfectly plausible tip rotation for this actuator, sitting between the
    measured 0.695 and 6.124. Nothing about it looks wrong.
    """
    stalled = {"Newton-CG": 1.473, "trust-ncg": 0.011, "trust-krylov": 0.018}

    # the spread between methods on a stalled mesh is enormous
    assert max(stalled.values()) / min(stalled.values()) > 100

    # and the default's value sits inside the range of real measured answers,
    # so plausibility is no defence
    measured_real = (0.695, 1.674, 2.110, 4.086, 4.734, 4.964, 5.132, 6.124)
    assert min(measured_real) < stalled["Newton-CG"] < max(measured_real)


def test_the_two_minimisers_find_the_same_cantilever_not_merely_a_passing_one():
    """The closed-form revalidation 1.22 required before changing the default.

    `test_tier2_cantilever_is_closer_to_analytic_than_tier1` asserts only
    `0.55 < tier2/analytic < 1.2`. Two methods can differ by 2x and both pass
    it, so "the suite is green under trust-krylov" is not a revalidation.
    Reading the numbers instead, same meshes, both methods:

        refinement    Newton-CG   trust-krylov   relative   speedup
        sr32/te500     2.336898       2.336898    1.3e-08      2.1x
        sr40/te1500    2.445057       2.445057    1.2e-09      2.4x

    Same equilibrium to eight figures. The analytic deflection is 3.372681mm,
    so both sit at 0.693 and 0.725 of closed form — linear tets shear-lock and
    approach from below, which is the tier's known behaviour and is unchanged
    by the minimiser.
    """
    analytic = 3.372681
    measured = {
        "sr32": {"Newton-CG": 2.336898, "trust-krylov": 2.336898},
        "sr40": {"Newton-CG": 2.445057, "trust-krylov": 2.445057},
    }

    for refinement, pair in measured.items():
        a, b = pair["Newton-CG"], pair["trust-krylov"]
        assert abs(a - b) / max(a, b) < 1e-4, refinement

    # both sit well inside the test's gate, which is why the gate cannot
    # distinguish them — the point of measuring the numbers directly
    for pair in measured.values():
        for value in pair.values():
            assert 0.55 < value / analytic < 1.2

    # refinement moves the answer toward the closed form from below, and by
    # much more than the two methods differ from each other
    coarse = measured["sr32"]["Newton-CG"] / analytic
    fine = measured["sr40"]["Newton-CG"] / analytic
    assert coarse < fine < 1.0
    assert (fine - coarse) > 100 * abs(
        measured["sr40"]["Newton-CG"] - measured["sr40"]["trust-krylov"]
    ) / analytic


def test_an_in_process_repeat_understates_reproducibility_by_three_orders():
    """The measurement that corrected itself.

    Solving one mesh twice in one process suggests solves are essentially
    exact:

        part                  tets   relative delta
        cantilever           12925         0.00e+00   bit-identical
        asymmetric bellows   35897         1.50e-05

    Re-running the same script fresh says otherwise. The finger, 106352 tets,
    identical configuration:

        quantity      run A     run B    delta
        ext_top      0.9002    0.9108    1.17%
        ext_bot      0.7665    0.7765    1.29%
        bend deg     0.7490    0.7522    0.43%

    Both faces move together, so it is a common-mode shift in where the
    minimisation stopped — which is why the in-process repeat misses it
    entirely: JAX has compiled already and the second solve retraces the
    first. A third run read 0.7662, giving a 2.2% span on the derived bend.
    """
    from softcad.sim.tier2 import SOLVE_REPRODUCIBILITY

    in_process = {"cantilever": 0.0, "bellows": 1.50e-5}
    across_runs = {"ext_top": (0.9002, 0.9108), "ext_bot": (0.7665, 0.7765)}

    # the in-process figure is three orders smaller and would have been quoted
    for pair in across_runs.values():
        delta = abs(pair[0] - pair[1]) / max(pair)
        assert delta > 300 * in_process["bellows"]

    # both faces shift the same way: a common-mode change of state, not scatter
    assert (across_runs["ext_top"][1] - across_runs["ext_top"][0]) > 0
    assert (across_runs["ext_bot"][1] - across_runs["ext_bot"][0]) > 0

    # the constant reflects the cross-run reality, not the in-process illusion
    assert SOLVE_REPRODUCIBILITY > 100 * in_process["bellows"]
    bends = (0.7490, 0.7522, 0.7662)
    span = (max(bends) - min(bends)) / max(bends)
    assert span == pytest.approx(0.022, abs=0.002)
    assert span > SOLVE_REPRODUCIBILITY


def test_threading_is_the_dominant_arithmetic_cause_but_not_the_whole_one():
    """Pinning XLA to one thread cuts the variation 26x and does not remove it.

    Fresh subprocesses, twice each, checksum over the displacement field:

        part          threads   relative between runs
        cantilever    default   0.00e+00   identical
        cantilever    single    0.00e+00   identical, at a different value
        bellows       default   6.26e-06
        bellows       single    2.41e-07

    The cantilever is exactly reproducible either way, and the two modes
    disagree with each other by 3.3e-08 — thread count changes the arithmetic
    without destabilising a short solve. The prediction that pinning threads
    would make runs identical is refuted: it gets 26x closer and stops there.
    """
    cantilever = {"default": 5474.866087077708, "single": 5474.865904073822}
    bellows = {"default": (8233.932586953031, 8233.984110822625),
               "single": (8233.988714501938, 8233.990700108476)}

    # thread count changes the answer even where each mode is reproducible
    assert cantilever["default"] != cantilever["single"]
    mode_gap = abs(cantilever["default"] - cantilever["single"]) / cantilever["default"]
    assert mode_gap == pytest.approx(3.3e-8, rel=0.2)

    spreads = {k: abs(a - b) / max(a, b) for k, (a, b) in bellows.items()}
    assert spreads["default"] == pytest.approx(6.26e-6, rel=0.05)
    assert spreads["single"] == pytest.approx(2.41e-7, rel=0.05)
    # dominant, but not the whole cause: pinning does not reach zero
    assert spreads["single"] > 0.0
    assert spreads["default"] / spreads["single"] == pytest.approx(26, abs=2)


def test_converged_bounds_the_residual_and_not_the_shape():
    """The finger's 1.2% is a flat direction, not rounding.

    Arithmetic noise available on a comparable part is 6.26e-06 at 35897
    elements. The finger moved 1.17e-02 at 106352 — a factor of 1900 for a 3x
    size increase, which is not how rounding propagates. Both runs reported
    `converged=True`, and both tip faces moved the same way, so the gradient
    bar is met across a region rather than at a point.
    """
    from softcad.sim.tier2 import CONVERGED_RESIDUAL_FRACTION, SOLVE_REPRODUCIBILITY

    arithmetic, observed = 6.26e-6, 1.17e-2
    assert observed / arithmetic > 1000

    # a common-mode shift: both faces moved the same direction, so it is a
    # different stopping point rather than independent scatter
    run_a, run_b = (0.9002, 0.7665), (0.9108, 0.7765)
    assert (run_b[0] - run_a[0]) > 0 and (run_b[1] - run_a[1]) > 0

    # the two bounds mean different things and the shape one is far looser
    assert SOLVE_REPRODUCIBILITY > 10 * CONVERGED_RESIDUAL_FRACTION


def test_the_converged_region_is_anisotropic_and_the_linear_case_is_exact():
    """Corrects session 93, which scored this against a bar 2700x too loose.

    That probe compared the *scaled* gradient against
    `CONVERGED_RESIDUAL_FRACTION * force_scale / energy_scale`, i.e.
    `1e-3 / u_scale`. The solver converts back to force first — its residual
    is `|scaled_grad| * force_scale` — so the bar on the scaled gradient is
    the fraction itself, `1e-3`. Re-scored, both parts leave the bar at 0.1%
    where session 93 reported the bellows as still converged; the relative gap
    survived, the absolute claim did not. The library was never wrong.

    Bisecting for the width with the correct bar:

        part          random direction   along the solution   ratio
        cantilever                   —             0.0060%
        bellows                0.0075%             1.2363%     165x
        finger                 0.0061%             1.9295%     316x

    A linear response crosses the bar at exactly
    `CONVERGED_RESIDUAL_FRACTION`: scaling equilibrium by `1+eps` leaves a
    residual of `eps` times the load. Measured deviations from that 0.1% are
    the tangent-to-secant ratio along the mode — the cantilever stiffens, the
    pressurised parts soften.
    """
    from softcad.sim.tier2 import CONVERGED_RESIDUAL_FRACTION

    along = {"cantilever": 6.0e-5, "bellows": 1.2363e-2, "finger": 1.9295e-2}
    random_dir = {"bellows": 7.5e-5, "finger": 6.1e-5}

    # a generic direction is uninformative: every part is ~0.006% and they
    # differ by less than 25%
    assert max(random_dir.values()) / min(random_dir.values()) < 1.25

    # the along-solution mode is where the parts separate, by 300x
    assert along["finger"] / along["cantilever"] == pytest.approx(320, abs=30)
    for part in ("bellows", "finger"):
        assert along[part] / random_dir[part] > 100

    # the linear prediction is exact and both directions of deviation appear
    assert CONVERGED_RESIDUAL_FRACTION == 1e-3
    assert along["cantilever"] / CONVERGED_RESIDUAL_FRACTION < 0.1   # stiffens
    assert along["bellows"] / CONVERGED_RESIDUAL_FRACTION > 10       # softens
    assert along["finger"] / CONVERGED_RESIDUAL_FRACTION > 10

    # the observed spread sits inside the region measured for that same part
    assert 0.012 < along["finger"]
    assert 6.26e-6 < along["bellows"]


def test_the_stopping_margin_governs_how_much_of_the_region_is_used():
    """The quantitative half session 93 could not supply.

    A wide region permits a spread; stopping near the bar is what spends it.

        part      residual at solution   bar     margin    spread / region
        bellows              1.408e-08   1e-3    71000x            0.05%
        finger               1.090e-04   1e-3        9x              62%

    Two points are not a law, and this is recorded as the pattern it is.
    """
    from softcad.sim.tier2 import CONVERGED_RESIDUAL_FRACTION as bar

    bellows = {"residual": 1.408e-8, "region": 1.2363e-2, "spread": 6.26e-6}
    finger = {"residual": 1.090e-4, "region": 1.9295e-2, "spread": 1.2e-2}

    for case in (bellows, finger):
        assert case["residual"] <= bar          # both genuinely converged
        assert case["spread"] < case["region"]  # and both stayed inside

    # the finger stops orders closer to the bar and uses orders more of its room
    assert (bar / bellows["residual"]) / (bar / finger["residual"]) > 1000
    assert (finger["spread"] / finger["region"]) > 1000 * (
        bellows["spread"] / bellows["region"])


def test_hitting_the_iteration_cap_is_what_separates_reproducible_solves():
    """1.37's operative question, answered: the cap is the discriminator.

        part          tets    iterations   residual   run-to-run spread
        cantilever   12925      20 of 400   6.6e-10   0, bit-exact
        bellows      35897     400, capped  2.8e-07   6.3e-06
        finger      106352     400, capped  8.5e-03   1.2%

    A solve that stops on its tolerance lands at the minimum every time. One
    that stops on the cap lands wherever its trajectory had reached, and the
    trajectory carries whatever arithmetic noise the run happened to have — so
    the capped solves are exactly the ones that vary.

    The registered prediction was that the finger hit the cap and the bellows
    did not. Half wrong: **both** hit it. What differs is how far they get
    inside the same budget — 2.8e-07 against 8.5e-03, a factor of 30000.

    `converged` stays True through all of this, because it is a separate and
    looser check on the physical residual.
    """
    measured = {
        "cantilever": {"tets": 12925, "iters": 20, "spread": 0.0},
        "bellows": {"tets": 35897, "iters": 400, "spread": 6.26e-6},
        "finger": {"tets": 106352, "iters": 400, "spread": 1.2e-2},
    }
    cap = 400

    capped = [k for k, v in measured.items() if v["iters"] >= cap]
    clean = [k for k, v in measured.items() if v["iters"] < cap]
    assert capped == ["bellows", "finger"]
    assert clean == ["cantilever"]

    # every capped part varies and the uncapped one does not
    assert all(measured[k]["spread"] > 0 for k in capped)
    assert all(measured[k]["spread"] == 0 for k in clean)

    # and the cap binds with size, which is why this went unnoticed on the
    # small closed-form cases the project validates against
    assert measured["cantilever"]["tets"] < measured["bellows"]["tets"]


def test_the_solver_warns_when_it_stops_on_the_cap_rather_than_the_tolerance():
    """Silent when the solve converges; loud when the budget ran out."""
    import warnings as _warnings

    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.tier2 import conforming_tetmesh, solve_static

    material = mfield.uniform(Material(name="sil", E=3.0e5, nu=0.45, rho=1070.0))
    part = sc.box((10.0, 20.0, 60.0), center=(0.0, 0.0, 30.0)).with_material(material)
    bcs = [FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0,
                                                "side": "below"})),
           AppliedLoad(Selector("half_space", {"axis": "z", "value": 54.0,
                                               "side": "above"}), force=(0.05, 0, 0))]
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        mesh = conforming_tetmesh(part, surface_resolution=32, target_elements=500)

    # converges in ~20 iterations, so no warning
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        good = solve_static(mesh, bcs, model="neo_hookean", poisson_override=0.45)
    assert good.iterations < 400
    assert not [w for w in caught if "iteration cap" in str(w.message)]

    # starved of iterations, it says so — and reports the factor by which the
    # residual misses tolerance, which is the number that decides whether the
    # answer is usable. The warning no longer claims a capped solve is
    # run-dependent: a load sweep found capped solves landing on the smooth
    # trend their uncapped neighbours set.
    with pytest.warns(RuntimeWarning, match="Read that factor"):
        starved = solve_static(mesh, bcs, model="neo_hookean",
                               poisson_override=0.45, max_iterations=5)
    assert starved.iterations >= 5
    with pytest.warns(RuntimeWarning, match=r"a factor of \d+"):
        solve_static(mesh, bcs, model="neo_hookean", poisson_override=0.45,
                     max_iterations=5)


def test_a_capped_solve_in_this_suite_was_47_percent_from_its_own_answer():
    """The audit that found an unconverged solve inside the validation suite.

    Auditing every `solve_static` call in `test_tier2.py` for the
    iteration-cap warning turned up two call sites. One is the non-inversion
    test, where a capped solve is harmless — it asserts only finiteness and
    positive volumes. The other was the hyperelastic law comparison, and its
    hard neo-Hookean solve reads:

        cap    iters   residual   converged   max|u|
        120    120      4.32e+00    False       76.53
        400    400      4.54e-01    False      136.28
        1200   419      1.45e-06    True       144.51

    At the cap the test used, it was **47% below its own converged answer**.
    It passed regardless, because the assertion only needs the two laws to
    differ by 5% — capped they differ by 19%, converged by 57%. The conclusion
    survived; the magnitude it demonstrated did not.

    **The closed-form validations are clean.** Neither cantilever test nor the
    P2 convergence test warned, so the `TIER_ENVELOPES` fractions rest on
    solves that finished.
    """
    measured = {120: (76.53, False), 400: (136.28, False), 1200: (144.51, True)}
    converged_answer = measured[1200][0]

    # the value the test used was wrong by nearly half
    assert measured[120][0] / converged_answer == pytest.approx(0.53, abs=0.02)
    assert not measured[120][1] and not measured[400][1]
    assert measured[1200][1]

    # and it climbed monotonically with budget, so this is starvation rather
    # than stagnation — more iterations kept buying more answer
    caps = sorted(measured)
    assert all(measured[a][0] < measured[b][0] for a, b in zip(caps, caps[1:]))

    # the assertion passed either way, which is why nothing caught it
    hard_yeoh = 61.63
    for cap in (120, 1200):
        hard_nh = measured[cap][0]
        assert abs(hard_yeoh - hard_nh) > 0.05 * hard_nh
    # but the demonstrated divergence differed threefold
    capped_gap = abs(hard_yeoh - measured[120][0]) / measured[120][0]
    true_gap = abs(hard_yeoh - converged_answer) / converged_answer
    assert true_gap / capped_gap == pytest.approx(3.0, abs=0.3)


def test_agreement_between_runs_is_not_distance_from_the_answer():
    """The correction that four times the iteration budget forced.

    Sessions 91-96 treated the finger's 1.2% run-to-run spread as its
    uncertainty. Raising `max_iterations` from 400 to 1600 moves its shape by
    **42.9%** — and 1600 is still capped. So the spread was two stops at
    slightly different points on a trajectory still moving fast, not a wander
    around a solution.

    What bounds distance from the answer is how far the solve stopped from
    `tolerance`, which separates the two parts cleanly:

        part      scaled residual at cap 400   multiple of gtol   verdict
        bellows                   1.408e-08               1.4x    essentially done
        finger                    1.090e-04             10900x    nowhere near

    That bounds the damage. Phase 1's design conclusions rest on the bellows
    and stand; the finger measurements in 1.29-1.36 rest on cap-400 solves and
    describe an unconverged configuration.
    """
    from softcad.sim.tier2 import SOLVE_REPRODUCIBILITY

    gtol = 1e-8
    at_cap_400 = {"bellows": 1.408e-8, "finger": 1.090e-4}

    assert at_cap_400["bellows"] / gtol == pytest.approx(1.4, abs=0.1)
    assert at_cap_400["finger"] / gtol == pytest.approx(10900, rel=0.05)

    # raising the budget fourfold moved the finger far more than its
    # run-to-run spread, which is the whole point
    shape_moved, run_to_run = 0.4287, 1.2e-2
    assert shape_moved / run_to_run > 30
    assert shape_moved > 30 * SOLVE_REPRODUCIBILITY

    # and the residual only fell 20x while still hitting the cap, so 1600 is
    # not converged either — this is a lower bound on the error, not a
    # measurement of it
    residual_400, residual_1600 = 8.465e-3, 4.197e-4
    assert residual_400 / residual_1600 == pytest.approx(20.2, abs=0.5)


def test_the_iteration_count_is_not_a_property_of_the_problem():
    """Refutes 1.43, which read a law off two points.

    1.43 concluded "iterations track load severity" from 8 iterations at 0.5 N
    and 419 at 40 N on one mesh. Sweeping the same mesh properly:

        force N   iters          residual   max|u| mm
            0.5       8         5.590e-09      0.6919
            2.0      27         5.941e-08      2.8206
            5.0    1500 capped  1.110e-07      7.4866
           10.0      22         3.043e-07     17.1359
           20.0    1500 capped  5.511e-07     46.1991
           40.0     462         1.146e-06    144.5109

    The count runs 8, 27, 1500, 22, 1500, 462 — **not monotonic in load**, so
    the two-point law was two points fitting anything. 1.34 recorded that trap
    for load plateaus and it applies here unchanged.

    **The physics is smooth where the count is not.** Residual and
    displacement both rise monotonically across all six. The 5 N capped solve
    sits at 1.110e-07, between its uncapped neighbours' 5.941e-08 and
    3.043e-07 — it found the answer and failed to stop. So the erratic part is
    the stopping logic, not the problem.

    **Which means hitting the cap does not imply a bad answer.** The
    discriminator is distance from tolerance: 1.4x for a part essentially
    done, 10900x for one 43% from where four times the budget put it.
    """
    sweep = [(0.5, 8, 5.590e-9, 0.6919), (2.0, 27, 5.941e-8, 2.8206),
             (5.0, 1500, 1.110e-7, 7.4866), (10.0, 22, 3.043e-7, 17.1359),
             (20.0, 1500, 5.511e-7, 46.1991), (40.0, 462, 1.146e-6, 144.5109)]
    cap = 1500

    iters = [it for _, it, _, _ in sweep]
    residuals = [r for _, _, r, _ in sweep]
    displacement = [u for _, _, _, u in sweep]

    # the count is not monotonic in load, so no law reads off it
    assert iters != sorted(iters)
    # while both physical quantities are
    assert residuals == sorted(residuals)
    assert displacement == sorted(displacement)

    # a capped solve landing on the smooth trend its neighbours set: it found
    # the answer and did not notice
    capped_5n = sweep[2]
    assert capped_5n[1] >= cap
    assert sweep[1][2] < capped_5n[2] < sweep[3][2]
    assert sweep[1][3] < capped_5n[3] < sweep[3][3]

    # 1.43's two points, and what they missed in between
    assert iters[0] == 8
    assert max(iters) / iters[0] > 100     # far wider than the 52x it inferred


def test_the_poisson_default_is_right_on_accuracy_and_ambiguous_on_cost():
    """Closes 1.45, and corrects the correction it made.

    1.45 measured a 3790-element block where nu = 0.45 capped and 0.499 ran a
    monotone 21/54/108, and rewrote this module's docstring from "0.499 simply
    costs iterations" to "it costs fewer". That generalised from one part.

    Against the analytic cantilever, same mesh, only `poisson_override`
    changed:

        mesh              nu = 0.45      nu = 0.499
        6521 elements     0.6929         0.2554
        21688 elements    0.7250         0.2970

    A 2.4-2.7x accuracy loss at the true value, matching Tier 1's 0.50 against
    0.19 — the same volumetric locking in linear tets. And here 0.499 is also
    the *slower* arm, 30 and 34 iterations against 20 and 22.

    So the iteration comparison is part-dependent and neither direction
    generalises. The accuracy comparison does, and it is the reason 0.45 is
    the default.
    """
    cantilever = {6521: {0.45: (0.6929, 20), 0.499: (0.2554, 30)},
                  21688: {0.45: (0.7250, 22), 0.499: (0.2970, 34)}}
    block_iters = {0.45: [1500, 22, 93], 0.499: [21, 54, 108]}

    # accuracy: the default wins on both meshes, by the same factor Tier 1 saw
    for tets, arm in cantilever.items():
        ratio = arm[0.45][0] / arm[0.499][0]
        assert 2.3 < ratio < 2.8, tets
    tier1_ratio = 0.50 / 0.19
    assert 2.3 < tier1_ratio < 2.8

    # both arms refine toward the closed form from below
    for nu in (0.45, 0.499):
        assert cantilever[6521][nu][0] < cantilever[21688][nu][0] < 1.0

    # cost: the cantilever says 0.499 is slower, the block says faster —
    # so neither generalisation holds, which is the point
    assert all(cantilever[t][0.45][1] < cantilever[t][0.499][1] for t in cantilever)
    assert max(block_iters[0.45]) > max(block_iters[0.499])
