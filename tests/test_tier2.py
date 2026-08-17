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

    def pull(force, model, coeffs):
        return solve_static(
            mesh, _block_bcs(force=(0, 0, force), half=8.0), model=model, coeffs=coeffs, max_iterations=120
        )

    gentle_nh = pull(0.5, "neo_hookean", None)
    gentle_yeoh = pull(0.5, "yeoh", material.coeffs)
    assert gentle_yeoh.max_displacement == pytest.approx(gentle_nh.max_displacement, rel=0.3)

    hard_nh = pull(40.0, "neo_hookean", None)
    hard_yeoh = pull(40.0, "yeoh", material.coeffs)
    assert abs(hard_yeoh.max_displacement - hard_nh.max_displacement) > 0.05 * hard_nh.max_displacement


@pytest.mark.slow
def test_solve_accurate_runs_end_to_end():
    mesh, result = solve_accurate(
        _beam(), _beam_bcs(), surface_resolution=28, target_elements=300, max_iterations=120
    )
    assert mesh.n_tets > 0
    assert result.max_displacement > 0
    assert np.isfinite(result.energy)
