"""Peak strain — and whether it belongs to the part or to the mesh.

Silicone fails at folds, not where displacement is largest, so peak strain
is the number a fatigue life is read off. These pin the two things that make
it quotable: that the measure is the same one a datasheet uses, and that a
peak resting on a handful of elements is flagged rather than quoted.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.sim.strain import (
    MAX_CONCENTRATION_RATIO,
    deformation_gradients,
    principal_stretches,
    strain_report,
)
from softcad.sim.tetmesh import tetrahedralize


@pytest.fixture(scope="module")
def block():
    material = Material(name="m", E=3.0e5, nu=0.45, rho=1070.0)
    part = sc.box((10, 10, 40), center=(0, 0, 20)).with_material(mfield.uniform(material))
    mesh = tetrahedralize(part, resolution=8)
    return mesh.vertices, mesh.tets


def _rotation(degrees, axis=2):
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return R


def test_rigid_rotation_produces_no_strain(block):
    """The invariance that decides the whole measure.

    A curling finger rotates a long way while straining a little, so any
    measure that confuses the two is useless here. Going through
    `C = F^T F` discards the rotation exactly; measured at 4e-16 for 40deg.
    """
    vertices, tets = block
    rotated = vertices @ _rotation(40.0).T
    report = strain_report(vertices, tets, rotated)
    assert abs(report.peak) < 1e-12
    assert np.abs(report.per_element).max() < 1e-12


def test_rigid_translation_produces_no_strain(block):
    vertices, tets = block
    moved = vertices + np.array([3.0, -2.0, 7.0])
    assert abs(strain_report(vertices, tets, moved).peak) < 1e-12


def test_the_small_strain_tensor_would_under_report_and_that_is_why_this_uses_C(block):
    """Documents the bug being avoided, with the number that makes it matter.

    On a *pure* rotation the small-strain tensor's error is entirely
    compressive (`cos(theta)-1`), so a tension-only peak reads a clean zero
    and the error hides. Combined with real stretch it surfaces as
    **under-reporting** — at 40deg it sees 0.229 where the truth is 0.500,
    declaring a part safe that is not.
    """
    vertices, tets = block
    stretch = np.array([1.5, 1 / np.sqrt(1.5), 1 / np.sqrt(1.5)])
    positions = (vertices * stretch) @ _rotation(40.0).T

    F = deformation_gradients(vertices, tets, positions)
    identity = np.eye(3)
    linear = 0.5 * ((F - identity) + np.transpose(F - identity, (0, 2, 1)))
    small_strain_peak = np.linalg.eigvalsh(linear)[:, -1].max()

    true_peak = strain_report(vertices, tets, positions).peak

    assert true_peak == pytest.approx(0.5, abs=1e-9)          # rotation-free
    assert small_strain_peak == pytest.approx(0.229, abs=0.01)
    assert small_strain_peak < 0.5 * true_peak * 1.05         # ~54% low


def test_uniform_stretch_is_uniform_and_engineering(block):
    """A homogeneous deformation must give every element the same strain,
    and it must be `lambda - 1` — the datasheet's measure — not the
    Green-Lagrange `(lambda^2-1)/2` that finite-strain formulations carry
    internally. At lambda=2 those read 1.0 and 1.5: a 50% overstatement
    against an elongation-at-break figure.
    """
    vertices, tets = block
    lam = 2.0
    positions = vertices * np.array([lam, 1 / np.sqrt(lam), 1 / np.sqrt(lam)])
    report = strain_report(vertices, tets, positions)

    assert report.peak == pytest.approx(lam - 1.0, abs=1e-9)
    assert report.peak != pytest.approx((lam ** 2 - 1) / 2, abs=0.01)   # not G-L
    assert np.ptp(report.per_element) < 1e-9        # genuinely uniform
    assert report.concentration_factor == pytest.approx(1.0, abs=1e-9)
    assert not report.localised


def test_compression_only_reads_negative(block):
    """Max principal, so a part squeezed on every axis reports negative —
    silicone tears in tension and that is the failure being watched for."""
    vertices, tets = block
    report = strain_report(vertices, tets, vertices * 0.9)
    assert report.peak < 0


def test_margin_uses_the_datasheet_convention(block):
    """`elongation_at_break` is a fraction: 9.0 for Ecoflex 00-30's 900%."""
    vertices, tets = block
    lam = 2.0
    positions = vertices * np.array([lam, 1 / np.sqrt(lam), 1 / np.sqrt(lam)])
    report = strain_report(vertices, tets, positions)

    assert report.margin_to(9.0) == pytest.approx(1.0 - 1.0 / 9.0)
    assert report.margin_to(0.5) < 0        # peak is past the break strain
    with pytest.raises(ValueError, match="must be positive"):
        report.margin_to(0.0)


def test_a_localised_peak_is_flagged(block):
    """The trap. A peak is a single-element extremum — the noisiest
    statistic available — so a concentration carried by a few elements is
    mesh-dependent and must not be quoted before a convergence check."""
    vertices, tets = block
    lam = 1.05
    positions = vertices * np.array([lam, 1 / np.sqrt(lam), 1 / np.sqrt(lam)])
    report = strain_report(vertices, tets, positions)
    assert not report.localised          # uniform field

    # push one element hard: move a single node a long way
    spiked = positions.copy()
    spiked[tets[0, 0]] += np.array([2.0, 0.0, 0.0])
    spiked_report = strain_report(vertices, tets, spiked)
    assert spiked_report.concentration_factor > MAX_CONCENTRATION_RATIO
    assert spiked_report.localised


def test_fraction_above_separates_one_element_from_a_design_failure(block):
    """The peak alone cannot tell a meshing artifact from a part that is
    over its limit across a real volume."""
    vertices, tets = block
    lam = 1.05
    positions = vertices * np.array([lam, 1 / np.sqrt(lam), 1 / np.sqrt(lam)])
    spiked = positions.copy()
    spiked[tets[0, 0]] += np.array([2.0, 0.0, 0.0])
    report = strain_report(vertices, tets, spiked)

    assert report.peak > 0.45                      # alarming on its own
    assert report.fraction_above(0.45) < 0.01      # but almost nothing is there
    assert report.p95 == pytest.approx(0.05, abs=0.005)   # the bulk is fine


def test_location_is_reported_in_the_rest_configuration(block):
    """Where to change the part is a question about the part as drawn, not
    as deformed."""
    vertices, tets = block
    lam = 1.2
    positions = vertices * np.array([lam, 1.0, 1.0])
    report = strain_report(vertices, tets, positions)
    expected = vertices[tets[report.peak_element]].mean(axis=0)
    assert np.allclose(report.location, expected)


def test_mismatched_positions_are_rejected(block):
    vertices, tets = block
    with pytest.raises(ValueError, match="must match"):
        strain_report(vertices, tets, vertices[:-1])


def test_without_a_second_resolution_the_magnitude_is_not_trustworthy(block):
    """Peak strain is a single-element extremum sitting wherever the
    geometry is sharpest — the statistic least entitled to be believed on
    one mesh. Same discipline as `SweepResult`: unchecked is not converged.
    """
    vertices, tets = block
    lam = 1.2
    positions = vertices * np.array([lam, 1 / np.sqrt(lam), 1 / np.sqrt(lam)])
    report = strain_report(vertices, tets, positions)

    assert not np.isfinite(report.peak_change)
    assert not report.magnitude_trustworthy
    assert report.peak == pytest.approx(lam - 1.0, abs=1e-9)   # still computed


def test_a_peak_that_moves_between_meshes_is_not_trustworthy(block):
    """Measured on a real cantilever: refining 10 -> 12 moved the peak 6.8%
    and reversed its direction, so Tier 1 fails this on a plain beam. The
    threshold is set by what a fatigue number needs, not by what the tier
    can deliver."""
    vertices, tets = block
    lam = 1.2
    positions = vertices * np.array([lam, 1 / np.sqrt(lam), 1 / np.sqrt(lam)])

    moved = strain_report(vertices, tets, positions, alternate_peak=0.2 * 1.068)
    assert moved.peak_change == pytest.approx(0.068, abs=0.002)
    assert not moved.magnitude_trustworthy

    settled = strain_report(vertices, tets, positions, alternate_peak=0.2 * 1.01)
    assert settled.magnitude_trustworthy


def test_a_localised_peak_is_untrustworthy_even_if_it_agrees_across_meshes(block):
    """Two meshes agreeing on a number carried by three elements is two
    mesh artifacts agreeing, not a converged result."""
    vertices, tets = block
    lam = 1.05
    positions = vertices * np.array([lam, 1 / np.sqrt(lam), 1 / np.sqrt(lam)])
    spiked = positions.copy()
    spiked[tets[0, 0]] += np.array([2.0, 0.0, 0.0])

    # Inject a second estimate within half a percent of this mesh's spike.
    # The question is whether agreement can override the localisation guard.
    peak = strain_report(vertices, tets, spiked).peak
    report = strain_report(vertices, tets, spiked, alternate_peak=.995 * peak)
    assert report.peak_change < 0.01        # the peaks agree closely
    assert report.localised
    assert not report.magnitude_trustworthy  # and it still does not count


def test_principal_stretches_are_ascending(block):
    vertices, tets = block
    F = deformation_gradients(vertices, tets, vertices * 1.3)
    stretches = principal_stretches(F)
    assert np.all(np.diff(stretches, axis=1) >= -1e-12)


def _cantilever(resolution, force=0.02):
    """Beam 10 thick in x, 20 wide in y, 70 long in z; clamped below z=6,
    pushed in +x above z=64."""
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.xpbd import XPBDSolver

    material = Material(name="m", E=3.0e5, nu=0.45, rho=1070.0)
    beam = sc.box((10, 20, 70), center=(0, 0, 35)).with_material(mfield.uniform(material))
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 64.0, "side": "above"}),
                    force=(force, 0, 0)),
    ]
    mesh = tetrahedralize(beam, resolution=resolution)
    solver = XPBDSolver(mesh, bcs, quality="preview")
    solver.field = beam
    return mesh, solver.solve_to_rest(max_steps=80)


@pytest.mark.solve
def test_the_peak_sits_where_bending_theory_puts_it():
    """Location is the part of this that Tier 1 gets right.

    Bending theory: moment is largest at the root, and strain grows with
    distance from the neutral axis, so the peak belongs at the clamp on the
    outer surface. Measured: z=10.4 on a beam clamped below z=6 (inside the
    first 15% of a 70mm span) and |x|=4.43 against a 5.06 surface, 88% of
    the way out.

    The root surface/neutral-axis ratio is **2.37**, not the ~12 that
    linear-in-x bending would give, and that is correct for a *principal*
    strain: bending strain vanishes on the neutral axis but shear strain is
    largest there, so max-principal does not drop to zero.
    """
    mesh, result = _cantilever(10)
    report = strain_report(mesh.vertices, mesh.tets, result.positions)

    span = mesh.vertices[:, 2].max()
    surface = np.abs(mesh.vertices[:, 0]).max()

    assert report.location[2] < 0.15 * span        # at the root, not mid-span
    assert abs(report.location[0]) > 0.8 * surface  # at the surface, not the axis

    root = report.centroids[:, 2] < 12.0
    on_axis = root & (np.abs(report.centroids[:, 0]) < 0.15 * surface)
    on_surface = root & (np.abs(report.centroids[:, 0]) > 0.85 * surface)
    assert report.per_element[on_surface].mean() > 2.0 * report.per_element[on_axis].mean()


@pytest.mark.solve
def test_peak_strain_scales_with_load():
    """The plateau check. Strain must be proportional to load while the
    response is linear, so peak/force has to be *flat* — a ratio that drifts
    through 1.0 as the load varies is two errors cancelling.

    Measured over an 8x force range: 1.000, 0.998, 0.993, 0.983. Flat to
    1.7%, drifting gently down, which is the geometric stiffening a real
    large-deformation solve should show.
    """
    ratios = []
    for force in (0.01, 0.02, 0.04, 0.08):
        mesh, result = _cantilever(8, force=force)
        peak = strain_report(mesh.vertices, mesh.tets, result.positions).peak
        ratios.append(peak / force)

    normalised = np.array(ratios) / ratios[0]
    assert np.all(normalised > 0.95) and np.all(normalised <= 1.01)
    # and it drifts down, not up: stiffening, not softening
    assert normalised[-1] < normalised[0]
