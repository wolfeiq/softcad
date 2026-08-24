"""M5 rod mode: reducing a slender part to a 1D Cosserat-style rod.

The rod tier exists to be fast, which makes it exactly the kind of feature
that can quietly return a wrong number, so these check it against the same
analytic cantilever the 3D tier is checked against.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material, preset
from softcad.sim import AppliedLoad, FixedSupport, Gravity, Selector
from softcad.sim.rod import RodProperties, reduce_to_rod, solve_as_rod, solve_rod

E = 593_000.0
LENGTH, WIDTH, HEIGHT = 100.0, 10.0, 10.0
INERTIA = WIDTH * HEIGHT ** 3 / 12
LOAD = 0.005


def _straight_rod(n=25):
    centreline = np.zeros((n, 3))
    centreline[:, 0] = np.linspace(0.0, LENGTH, n)
    return centreline


def _properties():
    return RodProperties.from_section(
        E=E, area_mm2=WIDTH * HEIGHT, inertia_mm4=INERTIA, density=1080.0
    )


def _cantilever_bcs(n):
    spacing = LENGTH / (n - 1)
    return [
        # cover two nodes: one is a pin, not a clamp
        FixedSupport(Selector("half_space", {"axis": "x", "value": spacing * 1.5, "side": "below"})),
        AppliedLoad(
            Selector("half_space", {"axis": "x", "value": LENGTH - spacing * 0.5, "side": "above"}),
            force=(0, 0, -LOAD),
        ),
    ]


def _analytic(free_length_mm):
    return LOAD * (free_length_mm * 1e-3) ** 3 / (3 * E * INERTIA * 1e-12) * 1000


@pytest.mark.solve  # measured 39s
def test_rod_matches_analytic_cantilever_deflection():
    n = 25
    result = solve_rod(_straight_rod(n), _properties(), _cantilever_bcs(n), max_steps=400)
    # the clamp covers two nodes, so the free cantilever starts at the second
    expected = _analytic(LENGTH - LENGTH / (n - 1))
    assert result.converged
    assert result.tip_displacement / expected == pytest.approx(1.0, abs=0.2)


@pytest.mark.solve  # measured 90s
def test_rod_deflection_scales_with_load_and_stiffness():
    n = 25
    base = solve_rod(_straight_rod(n), _properties(), _cantilever_bcs(n), max_steps=400)

    doubled = [
        FixedSupport(Selector("half_space", {"axis": "x", "value": LENGTH / (n - 1) * 1.5, "side": "below"})),
        AppliedLoad(
            Selector("half_space", {"axis": "x", "value": LENGTH - LENGTH / (n - 1) * 0.5, "side": "above"}),
            force=(0, 0, -2 * LOAD),
        ),
    ]
    heavier = solve_rod(_straight_rod(n), _properties(), doubled, max_steps=400)
    assert heavier.tip_displacement / base.tip_displacement == pytest.approx(2.0, rel=0.15)

    stiffer = RodProperties.from_section(
        E=4 * E, area_mm2=WIDTH * HEIGHT, inertia_mm4=INERTIA, density=1080.0
    )
    stiff = solve_rod(_straight_rod(n), stiffer, _cantilever_bcs(n), max_steps=400)
    assert base.tip_displacement / stiff.tip_displacement == pytest.approx(4.0, rel=0.25)


def test_single_node_support_is_rejected_rather_than_swinging():
    """A rod pinned at one node rotates freely about it and 'deflects' by most
    of its length — a smooth, plausible-looking result that is not a bend at
    all, so it has to be refused rather than returned."""
    n = 25
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "x", "value": 1.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "x", "value": 99.0, "side": "above"}), force=(0, 0, -LOAD)),
    ]
    with pytest.raises(ValueError, match="one rod node"):
        solve_rod(_straight_rod(n), _properties(), bcs, max_steps=10)


def test_rod_stretches_under_axial_load():
    n = 21
    spacing = LENGTH / (n - 1)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "x", "value": spacing * 1.5, "side": "below"})),
        AppliedLoad(
            Selector("half_space", {"axis": "x", "value": LENGTH - spacing * 0.5, "side": "above"}),
            force=(20.0, 0, 0),
        ),
    ]
    result = solve_rod(_straight_rod(n), _properties(), bcs, max_steps=400)
    # sigma/E * L, over the free length
    free = (LENGTH - spacing) * 1e-3
    expected_mm = (20.0 / (WIDTH * HEIGHT * 1e-6)) / E * free * 1000
    assert result.tip_displacement == pytest.approx(expected_mm, rel=0.25)


@pytest.mark.solve  # measured 29s
def test_gravity_bends_a_horizontal_rod_downward():
    n = 21
    spacing = LENGTH / (n - 1)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "x", "value": spacing * 1.5, "side": "below"})),
        Gravity(magnitude=9.81, direction=(0, 0, -1)),
    ]
    result = solve_rod(_straight_rod(n), _properties(), bcs, max_steps=400)
    assert result.displacement[-1, 2] < 0
    assert result.tip_displacement > 0


def test_reduce_to_rod_measures_a_parts_centreline_and_section():
    beam = sc.box((WIDTH, WIDTH, LENGTH), center=(0, 0, LENGTH / 2)).with_material(
        mfield.uniform(Material(name="t", E=E, nu=0.45, rho=1080.0))
    )
    centreline, properties = reduce_to_rod(beam, axis="z", segments=12)

    assert centreline.shape == (13, 3)
    # a prismatic bar's centreline is its axis
    assert np.abs(centreline[:, 0]).max() < 1.0
    assert np.abs(centreline[:, 1]).max() < 1.0
    assert centreline[:, 2].max() > LENGTH * 0.9

    # E*I within sampling error of the true value for a square section
    expected_EI = E * (WIDTH ** 4 / 12) * 1e-12
    assert properties.bending_stiffness == pytest.approx(expected_EI, rel=0.25)


def test_solve_as_rod_runs_end_to_end_on_a_real_part():
    """The advertised use: a slender part reduced and solved without the user
    building a centreline by hand."""
    beam = sc.box((12, 12, 90), center=(0, 0, 45)).with_material(
        mfield.uniform(preset("dragon_skin_30"))
    )
    segments = 16
    spacing = 90.0 / segments
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": spacing * 1.6, "side": "below"})),
        AppliedLoad(
            Selector("half_space", {"axis": "z", "value": 90.0 - spacing, "side": "above"}), force=(0.01, 0, 0)
        ),
    ]
    centreline, properties, result = solve_as_rod(beam, bcs, axis="z", segments=segments, max_steps=400)

    assert len(centreline) == segments + 1
    assert properties.bending_stiffness > 0
    assert result.tip_displacement > 0
    # bending toward the applied load, and the tip moves most
    assert result.displacement[-1, 0] > 0
    assert np.linalg.norm(result.displacement[-1]) >= np.linalg.norm(result.displacement[len(centreline) // 2])


def test_rod_needs_enough_nodes_to_bend():
    with pytest.raises(ValueError, match="at least three nodes"):
        solve_rod(np.zeros((2, 3)), _properties(), [])
