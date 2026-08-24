"""Fill time — and which part of the plumbing actually sets it.

The interesting result here is negative: for any tubing a person would
really use, the tube is not the bottleneck. These pin that, the guards on
the linear model's validity, and the unit trap that a mm-based project
invites in an SI module.
"""

import numpy as np
import pytest

from softcad.sim.pneumatic import (
    ATMOSPHERIC_PRESSURE,
    CRITICAL_PRESSURE_RATIO,
    LAMINAR_REYNOLDS_LIMIT,
    MAX_PLAUSIBLE_VOLUME,
    chamber_capacitance,
    fill_report,
    reynolds_number,
    tube_resistance,
)

CHAMBER = 12e-6          # 12 mL, this project's PneuNet finger


def _exact_fill_time(source_abs, target_abs, resistance, volume,
                     steps=400_000, t_max=1.0):
    """Numerically integrate the exact compressible laminar fill.

    `dP/dt = (Ps^2 - P^2)/(2 R V)`, from mass conservation with the
    compressible Poiseuille mass flow. This is the second method the linear
    RC model is checked against — they fail differently, which is the point.
    """
    dt = t_max / steps
    pressure = ATMOSPHERIC_PRESSURE
    for i in range(steps):
        pressure += dt * (source_abs ** 2 - pressure ** 2) / (2.0 * resistance * volume)
        if pressure >= target_abs:
            return (i + 1) * dt
    return float("nan")


def test_resistance_scales_with_length_and_the_fourth_power_of_bore():
    """Exact by construction, so any drift is a coding error rather than a
    modelling one. The `d^4` is the reason bore dominates every other
    plumbing choice."""
    assert tube_resistance(2.0, 2e-3) / tube_resistance(1.0, 2e-3) == pytest.approx(2.0)
    assert tube_resistance(1.0, 2e-3) / tube_resistance(1.0, 4e-3) == pytest.approx(16.0)


@pytest.mark.parametrize("source_gauge", [80e3, 150e3, 300e3])
def test_linear_model_tracks_the_exact_compressible_fill(source_gauge):
    """The second-method check, and it caught a real error.

    Using ambient as the linearisation point over-predicts fill time by
    1.57x at 80 kPa and 2.63x at 300 kPa — wrong in a way that *grows* with
    source pressure. The mean of source and target absolute pressure is the
    reference the exact ODE's `(Ps+P)/2` coefficient implies, and it holds
    flat at 0.93-0.95 across the same range.

    Flat is the claim that matters: a ratio drifting through 1.0 as the
    source varies would be two errors cancelling at one operating point.
    """
    report = fill_report(volume=CHAMBER, target_gauge_pressure=60e3,
                         tube_length=2.0, tube_diameter=2e-3,
                         source_gauge_pressure=source_gauge)
    exact = _exact_fill_time(ATMOSPHERIC_PRESSURE + source_gauge,
                             ATMOSPHERIC_PRESSURE + 60e3,
                             report.resistance, CHAMBER)
    assert report.tube_time / exact == pytest.approx(0.94, abs=0.03)


def test_the_source_not_the_tube_is_what_limits_a_real_actuator():
    """The headline, and it contradicts this item's own brief.

    The roadmap said "flow through tubing sets actuation speed far more than
    material does". On a 12 mL chamber behind 2 m of 2 mm tube and a 2 L/min
    pump the tube contributes 5.6 ms and the source 385 ms — a factor of 69.
    Sizing tubing to speed up a slow actuator is usually the wrong change.
    """
    report = fill_report(volume=CHAMBER, target_gauge_pressure=60e3,
                         tube_length=2.0, tube_diameter=2e-3,
                         source_gauge_pressure=150e3,
                         source_flow=2.0 / 60000)      # 2 L/min
    assert report.dominant == "source"
    assert report.source_time > 50 * report.tube_time


def test_fill_time_is_a_bound_not_a_number():
    """The two bottlenecks are not independent — a source at its flow limit
    is also pushing through the tube — so a single number would imply a
    composition this model does not resolve."""
    report = fill_report(volume=CHAMBER, target_gauge_pressure=60e3,
                         tube_length=2.0, tube_diameter=2e-3,
                         source_gauge_pressure=150e3, source_flow=2.0 / 60000)
    lower, upper = report.bounds
    assert lower == max(report.tube_time, report.source_time)
    assert upper == pytest.approx(report.tube_time + report.source_time)
    assert report.fill_time == lower


def test_compliance_is_not_a_small_correction():
    """A soft chamber expanding is extra capacitance, and for a chamber that
    grows 30% at 60 kPa it is comparable to the gas term. Ignoring it
    under-predicts fill time."""
    rigid = chamber_capacitance(CHAMBER, ATMOSPHERIC_PRESSURE)
    soft = chamber_capacitance(CHAMBER, ATMOSPHERIC_PRESSURE,
                               dV_dP=CHAMBER * 0.3 / 60e3)
    assert soft / rigid > 1.4

    doubling = chamber_capacitance(CHAMBER, ATMOSPHERIC_PRESSURE,
                                   dV_dP=CHAMBER * 1.0 / 60e3)
    assert doubling / rigid == pytest.approx(2.69, abs=0.05)


def test_choking_threshold_matches_theory():
    """`(2/(gamma+1))^(gamma/(gamma-1))` is 0.5283 for air, so filling from
    atmosphere chokes above about 90 kPa gauge — inside the range soft
    actuators run at, which is why this is checked rather than assumed."""
    assert CRITICAL_PRESSURE_RATIO == pytest.approx(0.5283, abs=0.0005)
    threshold = ATMOSPHERIC_PRESSURE / CRITICAL_PRESSURE_RATIO - ATMOSPHERIC_PRESSURE
    assert threshold == pytest.approx(90476, rel=0.01)

    below = fill_report(volume=CHAMBER, target_gauge_pressure=40e3, tube_length=2.0,
                        tube_diameter=2e-3, source_gauge_pressure=85e3)
    above = fill_report(volume=CHAMBER, target_gauge_pressure=40e3, tube_length=2.0,
                        tube_diameter=2e-3, source_gauge_pressure=95e3)
    assert not below.choked
    assert above.choked
    assert not above.trustworthy      # flow no longer proportional to dP


def test_without_a_source_pressure_choking_is_unchecked_not_absent():
    """`choked=False` with nothing to check against is an absence of
    evidence. Recorded here so the field is not read as a clearance."""
    report = fill_report(volume=CHAMBER, target_gauge_pressure=40e3,
                         tube_length=2.0, tube_diameter=2e-3)
    assert not report.choked
    assert report.dominant == "unknown"


def test_a_laminar_model_that_predicts_a_turbulent_fill_refutes_itself():
    """Self-consistency rather than an extra assumption.

    An unrestricted 2 mm tube on a 12 mL chamber "fills" in a few
    milliseconds, which needs a flow rate whose Reynolds number is well past
    2300 — so the Hagen-Poiseuille resistance the answer came from does not
    apply to it. Behind a real pump the same tube runs laminar.
    """
    unrestricted = fill_report(volume=CHAMBER, target_gauge_pressure=60e3,
                               tube_length=2.0, tube_diameter=2e-3,
                               source_gauge_pressure=150e3)
    assert unrestricted.reynolds > LAMINAR_REYNOLDS_LIMIT
    assert not unrestricted.laminar
    assert not unrestricted.trustworthy

    pumped = fill_report(volume=CHAMBER, target_gauge_pressure=60e3,
                         tube_length=2.0, tube_diameter=2e-3,
                         source_gauge_pressure=150e3, source_flow=2.0 / 60000)
    assert pumped.reynolds < LAMINAR_REYNOLDS_LIMIT
    assert pumped.laminar


def test_reynolds_is_mass_flow_based_so_ambient_density_is_correct():
    """`Re = rho v d/mu = mdot d/(A mu)`, so free-air flow against ambient
    density is exactly the mass flow and no pressure correction belongs
    here."""
    flow = 1e-4
    diameter = 2e-3
    area = np.pi * diameter ** 2 / 4
    expected = 1.204 * (flow / area) * diameter / 1.81e-5
    assert reynolds_number(flow, diameter) == pytest.approx(expected)


def test_a_source_below_the_target_is_refused():
    """An RC fill approaches the source asymptotically, so a target at or
    above it is never reached. Returning a large finite time would be
    fiction rather than a slow fill."""
    with pytest.raises(ValueError, match="cannot reach"):
        fill_report(volume=CHAMBER, target_gauge_pressure=60e3, tube_length=2.0,
                    tube_diameter=2e-3, source_gauge_pressure=60e3)


def test_millimetre_volumes_are_refused_with_the_conversion():
    """The trap this module is embedded in: the rest of the project works in
    mm, and 12000 mm^3 passed as m^3 is off by 10^9 while still returning a
    plausible-looking number of seconds."""
    with pytest.raises(ValueError, match="10\\^9") as excinfo:
        fill_report(volume=12000.0, target_gauge_pressure=60e3,
                    tube_length=2.0, tube_diameter=2e-3)
    assert "1.2e-05" in str(excinfo.value)      # tells you what to pass


def test_millimetre_diameters_are_refused():
    with pytest.raises(ValueError, match="expects metres"):
        tube_resistance(2.0, 2.0)               # 2 m bore, i.e. mm passed


def test_rejects_nonsense_inputs():
    with pytest.raises(ValueError, match="must be positive"):
        tube_resistance(-1.0, 2e-3)
    with pytest.raises(ValueError, match="must be positive"):
        chamber_capacitance(-1.0)
    with pytest.raises(ValueError, match="must be positive"):
        fill_report(volume=CHAMBER, target_gauge_pressure=0.0,
                    tube_length=2.0, tube_diameter=2e-3)
    assert MAX_PLAUSIBLE_VOLUME == 1.0e-3
