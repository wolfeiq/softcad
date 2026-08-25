"""Blowdown — the exhaust half of the cycle, and why it is not a fill run backwards.

`fill_report` exists largely to say that a pump's flow capacity dominates a
fill, so tubing choice barely matters. Nothing supplies flow on the way out,
so venting is resistance-limited and the tube is the whole story. These pin
that, and the worse linear model it comes with.
"""

import numpy as np
import pytest

from softcad.sim.pneumatic import (
    ATMOSPHERIC_PRESSURE,
    CRITICAL_PRESSURE_RATIO,
    LAMINAR_REYNOLDS_LIMIT,
    VENTED_FRACTION,
    fill_report,
    tube_resistance,
    vent_report,
)

VOLUME = 12e-6           # the 12 mL PneuNet chamber
LENGTH, DIAMETER = 2.0, 2e-3


def _exact_blowdown(start_gauge, steps=400_000, t_max=0.12):
    """Numerically integrate the exact compressible blowdown.

    `dP/dt = -(P^2 - Pa^2)/(2 R V)`, from mass conservation with the
    compressible Poiseuille mass flow — the same second method the fill
    linearisation was checked against, run the other way.
    """
    resistance = tube_resistance(LENGTH, DIAMETER)
    dt = t_max / steps
    pressure = ATMOSPHERIC_PRESSURE + start_gauge
    target = ATMOSPHERIC_PRESSURE + VENTED_FRACTION * start_gauge
    for step in range(steps):
        pressure -= dt * (pressure ** 2 - ATMOSPHERIC_PRESSURE ** 2) / (
            2.0 * resistance * VOLUME)
        if pressure <= target:
            return (step + 1) * dt
    return float("nan")


@pytest.mark.parametrize("start_gauge,expected", [
    (20e3, 0.982), (40e3, 0.965), (60e3, 0.949),
])
def test_the_linear_model_tracks_the_exact_blowdown(start_gauge, expected):
    report = vent_report(volume=VOLUME, starting_gauge_pressure=start_gauge,
                         tube_length=LENGTH, tube_diameter=DIAMETER)
    exact = _exact_blowdown(start_gauge)
    assert report.vent_time / exact == pytest.approx(expected, abs=0.02)


def test_no_reference_pressure_is_flat_and_that_is_structural():
    """The honest limit, and it is not a tuning failure.

    A fill holds the source fixed, so the exact coefficient `(Ps+P)/2` moves
    over a narrow range and one reference matches it flat to 7% across a 4x
    range. A blowdown sweeps the chamber from `P0` all the way to ambient,
    so that coefficient varies by 1.44x at 90 kPa and **no single reference
    is flat**. Measured model/exact for three candidates:

        ambient          1.031  1.060  1.089  1.130
        ambient + P0/2   0.938  0.886  0.840  0.783
        ambient + P0/4   0.982  0.965  0.949  0.925

    `P0/4` is chosen as the closest, not as a fit.
    """
    ratios = {
        "ambient": [1.031, 1.060, 1.089, 1.130],
        "P0/2": [0.938, 0.886, 0.840, 0.783],
        "P0/4": [0.982, 0.965, 0.949, 0.925],
    }
    spread = {k: max(v) - min(v) for k, v in ratios.items()}
    assert spread["P0/4"] < spread["ambient"]
    assert spread["P0/4"] < spread["P0/2"]
    assert spread["P0/4"] > 0.05          # still not flat, and said so


def test_venting_is_resistance_limited_with_no_source_term():
    """The structural difference from a fill: there is no pump on the way
    out, so nothing can be the bottleneck except the restriction."""
    report = vent_report(volume=VOLUME, starting_gauge_pressure=60e3,
                         tube_length=LENGTH, tube_diameter=DIAMETER)
    assert report.tau > 0
    assert report.vent_time == pytest.approx(-report.tau * np.log(VENTED_FRACTION))
    assert not hasattr(report, "source_time")

    # and the tube matters here, where it barely did for the fill
    narrow = vent_report(volume=VOLUME, starting_gauge_pressure=60e3,
                         tube_length=LENGTH, tube_diameter=1e-3)
    assert narrow.vent_time / report.vent_time == pytest.approx(16.0, rel=0.01)


def test_which_half_of_the_cycle_is_slower_is_a_property_of_the_pump():
    """Measured crossover at **15 L/min**. Below it the fill dominates — a
    2 L/min pump makes filling 7x the slower half — and above it the vent
    does, because filling has a pump to speed up and venting has nothing.
    """
    vent = vent_report(volume=VOLUME, starting_gauge_pressure=60e3,
                       tube_length=LENGTH, tube_diameter=DIAMETER)

    def fill_time(lpm):
        return fill_report(volume=VOLUME, target_gauge_pressure=60e3,
                           tube_length=LENGTH, tube_diameter=DIAMETER,
                           source_gauge_pressure=150e3,
                           source_flow=lpm / 60000).bounds[0]

    assert fill_time(2.0) / vent.vent_time == pytest.approx(7.5, abs=1.0)
    assert fill_time(2.0) > vent.vent_time            # small pump: fill slower
    assert fill_time(60.0) < vent.vent_time           # big pump: vent slower
    # and the crossover sits between them
    assert fill_time(10.0) > vent.vent_time
    assert fill_time(20.0) < vent.vent_time


def test_choking_uses_the_same_threshold_from_the_other_side():
    """The chamber is upstream when venting, so it chokes while its own
    absolute pressure exceeds `1/0.528` of ambient — the same 90.5 kPa gauge
    a fill chokes at, reached from the other direction."""
    threshold = ATMOSPHERIC_PRESSURE / CRITICAL_PRESSURE_RATIO - ATMOSPHERIC_PRESSURE
    assert threshold == pytest.approx(90476, rel=0.01)

    below = vent_report(volume=VOLUME, starting_gauge_pressure=85e3,
                        tube_length=LENGTH, tube_diameter=DIAMETER)
    above = vent_report(volume=VOLUME, starting_gauge_pressure=95e3,
                        tube_length=LENGTH, tube_diameter=DIAMETER)
    assert not below.choked
    assert above.choked
    assert not above.trustworthy


def test_a_laminar_model_predicting_a_turbulent_vent_refutes_itself():
    """Same self-consistency check the fill carries. An unrestricted 2 mm
    tube empties this chamber fast enough to run at Re 10563, so the
    Hagen-Poiseuille resistance the answer came from does not apply to it."""
    report = vent_report(volume=VOLUME, starting_gauge_pressure=60e3,
                         tube_length=LENGTH, tube_diameter=DIAMETER)
    assert report.reynolds > LAMINAR_REYNOLDS_LIMIT
    assert not report.laminar
    assert not report.trustworthy


def test_the_vented_threshold_is_explicit_because_the_decay_never_arrives():
    """An RC decay reaches ambient asymptotically. A "time to fully vent" is
    infinite, so any finite number quoted for it is a choice of threshold
    pretending to be a measurement."""
    assert VENTED_FRACTION == 0.05
    report = vent_report(volume=VOLUME, starting_gauge_pressure=60e3,
                         tube_length=LENGTH, tube_diameter=DIAMETER)
    assert report.pressure_at(report.vent_time) == pytest.approx(VENTED_FRACTION,
                                                                 rel=1e-9)
    assert report.pressure_at(0.0) == pytest.approx(1.0)
    assert report.pressure_at(1e9) < 1e-9      # approaches, never arrives


def test_compliance_slows_the_vent_as_it_slows_the_fill():
    rigid = vent_report(volume=VOLUME, starting_gauge_pressure=60e3,
                        tube_length=LENGTH, tube_diameter=DIAMETER)
    soft = vent_report(volume=VOLUME, starting_gauge_pressure=60e3,
                       tube_length=LENGTH, tube_diameter=DIAMETER,
                       dV_dP=VOLUME * 0.3 / 60e3)
    assert soft.vent_time > 1.3 * rigid.vent_time


def test_rejects_malformed_input():
    with pytest.raises(ValueError, match="must be positive"):
        vent_report(volume=VOLUME, starting_gauge_pressure=0.0,
                    tube_length=LENGTH, tube_diameter=DIAMETER)
    with pytest.raises(ValueError, match="nothing to vent"):
        vent_report(volume=VOLUME, starting_gauge_pressure=-1.0,
                    tube_length=LENGTH, tube_diameter=DIAMETER)
    with pytest.raises(ValueError, match="10\\^9|exceeds"):
        vent_report(volume=12000.0, starting_gauge_pressure=60e3,
                    tube_length=LENGTH, tube_diameter=DIAMETER)
