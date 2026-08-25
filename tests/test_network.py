"""Several chambers on one supply line.

A PneuNet has several chambers fed from one source, and they do not fill
independently: each one drawing flow drops the pressure at the junction the
others see. These pin the network reduction, its limits, and the fact that
on a real pump the coupling is masked by a simpler bottleneck.
"""

import numpy as np
import pytest

from softcad.sim.pneumatic import (
    MAX_PLAUSIBLE_VOLUME,
    network_fill_report,
    tube_resistance,
)

VOLUME = 12e-6
TARGET, SOURCE = 60e3, 150e3
SUPPLY = dict(supply_length=1.0, supply_diameter=3e-3)
BRANCH = dict(branch_length=0.3, branch_diameter=2e-3)


def _network(chambers, **overrides):
    kwargs = dict(chambers=chambers, volume=VOLUME,
                  target_gauge_pressure=TARGET,
                  source_gauge_pressure=SOURCE, **SUPPLY, **BRANCH)
    kwargs.update(overrides)
    return network_fill_report(**kwargs)


def _integrate(n, capacitance, supply_r, branch_r, source, target,
               steps=200_000, t_max=0.02):
    """Integrate the coupled network directly — the second method.

    Each chamber `C dP_i/dt = (P_line - P_i)/R_b`, with the junction
    pressure set by flow balance `(Ps - PL)/R_s = sum (PL - P_j)/R_b`. No
    symmetry assumed in the integration; the model's reduction does assume
    it, which is what this checks.
    """
    dt = t_max / steps
    pressures = np.zeros(n)
    for step in range(steps):
        line = ((source / supply_r + pressures.sum() / branch_r)
                / (1.0 / supply_r + n / branch_r))
        pressures += dt * ((line - pressures) / branch_r) / capacitance
        if pressures.mean() >= target:
            return (step + 1) * dt
    return float("nan")


@pytest.mark.parametrize("chambers", [1, 2, 5, 10])
def test_the_reduction_matches_direct_integration(chambers):
    """`tau = (N R_supply + R_branch) C` follows from every chamber sitting
    at the same pressure. Checked against integrating the network without
    assuming that."""
    report = _network(chambers)
    integrated = _integrate(chambers, report.capacitance,
                            report.supply_resistance, report.branch_resistance,
                            SOURCE, TARGET)
    assert report.tube_time / integrated == pytest.approx(1.0, abs=0.01)


def test_one_chamber_reduces_to_two_tubes_in_series():
    """The check that the network formula is the right generalisation."""
    report = _network(1)
    series = tube_resistance(1.0, 3e-3) + tube_resistance(0.3, 2e-3)
    assert report.tau == pytest.approx(series * report.capacitance, rel=1e-12)
    assert report.slowdown == pytest.approx(1.0)


def test_without_a_shared_run_chambers_do_not_interact():
    """The limit that says the coupling comes from the shared line and
    nothing else: with the supply resistance gone, adding chambers costs
    nothing in time."""
    for chambers in (1, 5, 20):
        report = _network(chambers, supply_length=1e-6)
        assert report.slowdown == pytest.approx(1.0, abs=1e-4)


def test_with_all_resistance_shared_the_time_scales_exactly_with_count():
    """The opposite limit, and it is exact rather than approximate: every
    chamber's flow crosses the same restriction."""
    for chambers in (1, 5, 20):
        report = _network(chambers, branch_length=1e-6)
        assert report.slowdown == pytest.approx(chambers, rel=1e-3)


def test_a_real_pneunet_sits_between_the_two_limits():
    """Five chambers on 1 m of 3 mm supply and 0.3 m of 2 mm branches fill
    **2.59x** slower than one — neither the naive 1x nor the worst-case
    5x. The branches decouple the chambers partly, and the shared run
    couples them partly."""
    report = _network(5)
    assert report.slowdown == pytest.approx(2.59, abs=0.05)
    assert 1.0 < report.slowdown < 5.0


def test_the_coupling_is_masked_by_the_pump_on_a_real_machine():
    """The practical answer, and it is the simpler one.

    The network effect is real, but on a 2 L/min pump the source binds and
    the air required scales exactly with the chamber count — so five
    chambers take exactly five times as long, and the 2.59x tube coupling
    never surfaces. Worth knowing before optimising a manifold.
    """
    one = _network(1, source_flow=2.0 / 60000)
    five = _network(5, source_flow=2.0 / 60000)

    assert one.source_time > one.tube_time          # source binds already
    assert five.source_time > five.tube_time
    assert five.source_time / one.source_time == pytest.approx(5.0, rel=1e-9)
    assert five.fill_time / one.fill_time == pytest.approx(5.0, rel=1e-3)
    # and the tube coupling is two orders of magnitude below the binding term
    assert five.tube_time < 0.01 * five.source_time


def test_air_scales_with_the_chamber_count():
    one = _network(1, source_flow=2.0 / 60000)
    five = _network(5, source_flow=2.0 / 60000)
    assert five.air_required / one.air_required == pytest.approx(5.0, rel=1e-12)


def test_reynolds_is_taken_on_the_shared_run():
    """Every chamber's flow crosses the supply, so that is where turbulence
    appears first — checking a branch would clear a line that is not."""
    narrow = _network(5, supply_diameter=1.5e-3, source_flow=2.0 / 60000)
    wide = _network(5, supply_diameter=6e-3, source_flow=2.0 / 60000)
    assert narrow.reynolds > wide.reynolds
    assert narrow.reynolds / wide.reynolds == pytest.approx(4.0, rel=1e-6)


def test_compliance_slows_the_network_too():
    rigid = _network(5)
    soft = _network(5, dV_dP=VOLUME * 0.3 / 60e3)
    assert soft.tube_time > 1.3 * rigid.tube_time


def test_rejects_malformed_input():
    with pytest.raises(ValueError, match="at least one chamber"):
        _network(0)
    with pytest.raises(ValueError, match="cannot reach"):
        _network(5, target_gauge_pressure=200e3)
    with pytest.raises(ValueError, match="ONE chamber") as excinfo:
        _network(5, volume=12000.0)
    assert "1.2e-05" in str(excinfo.value)
    assert MAX_PLAUSIBLE_VOLUME == 1.0e-3
