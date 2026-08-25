"""How fast the part actually inflates — and which part of the plumbing decides.

Every pressure in this project has so far been a boundary condition that
simply exists. A real actuator gets there through a tube from a finite
source, and how long that takes is what a gripper's cycle rate is made of.

**This module is in SI, and the rest of the project is in millimetres.**
That is not a preference, it is where the errors live: viscosity, gas
constants and the Hagen-Poiseuille `d^4` are all SI, and a chamber volume
handed over in mm^3 is wrong by 10^9 while still returning a plausible-looking
number of seconds. `fill_report` refuses volumes and diameters that are
implausible for a soft actuator rather than trusting the caller to have
converted.

**The headline measurement contradicts this module's own brief.** The roadmap
entry said "flow through tubing sets actuation speed far more than material
does". Measured on this project's own 12 mL PneuNet chamber:

    tubing, 2m of 2mm ID          33 ms to 95%
    tubing, 2m of 1.5mm ID       104 ms
    pump at 2 L/min              213 ms
    pump at 0.5 L/min            853 ms

For any tubing a person would actually use, the tube is **not** the
bottleneck — the source's flow capacity is, by roughly an order of magnitude.
Sizing tubing to speed up a slow actuator is therefore usually the wrong
change, and the model says which term binds rather than just returning a
time.

**Three places the linear model stops being true**, each checked rather than
assumed:

*Turbulence.* Hagen-Poiseuille is laminar-only. Above `Re = 2300` the
resistance is no longer a constant and the RC analogy stops holding.

*Choked flow.* Below a pressure ratio of 0.528 for air, flow through the
restriction goes sonic and mass flow stops depending on downstream pressure
at all. A source above about 90 kPa gauge starts choked when filling from
atmosphere, which is inside the range soft actuators run at. The RC model
assumes flow proportional to `dP` and so over-predicts early flow, making
the fill look faster than it is.

*A chamber that is not rigid.* A soft chamber expands as it fills, and that
expansion is extra capacitance. It is not a small correction: a chamber that
doubles in volume at 60 kPa has **2.7x** the capacitance of the rigid one, so
ignoring compliance under-predicts fill time by nearly threefold. Pass
`dV_dP`; the solver can supply it by solving at two pressures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

#: Dynamic viscosity of air at 20 C, Pa s.
AIR_VISCOSITY = 1.81e-5
#: Specific gas constant for dry air, J/(kg K).
AIR_GAS_CONSTANT = 287.05
#: Ratio of specific heats for air.
AIR_GAMMA = 1.4
#: Density of air at 20 C and one atmosphere, kg/m^3.
AIR_DENSITY = 1.204
ATMOSPHERIC_PRESSURE = 101325.0

#: Reynolds number above which pipe flow is no longer laminar, so
#: Hagen-Poiseuille no longer gives the resistance.
LAMINAR_REYNOLDS_LIMIT = 2300.0

#: Downstream/upstream pressure ratio below which flow through a restriction
#: chokes: `(2/(gamma+1))^(gamma/(gamma-1))`, which is 0.528 for air. Below
#: it the mass flow is sonic and stops depending on downstream pressure, so a
#: model with flow proportional to `dP` over-predicts it.
CRITICAL_PRESSURE_RATIO = (2.0 / (AIR_GAMMA + 1.0)) ** (AIR_GAMMA / (AIR_GAMMA - 1.0))

#: Largest chamber volume, in m^3, that this accepts without complaint.
#: 1 litre is already enormous for a soft actuator, and the failure being
#: guarded is a caller passing mm^3 — this project's working unit — which
#: overshoots by 10^9 and still returns a plausible number of seconds.
MAX_PLAUSIBLE_VOLUME = 1.0e-3

#: Largest tube inner diameter, in m, accepted without complaint. 50mm is
#: already far past soft-robotics tubing; the guard is again for millimetres
#: arriving where metres are expected.
MAX_PLAUSIBLE_DIAMETER = 0.05


def tube_resistance(length: float, diameter: float,
                    viscosity: float = AIR_VISCOSITY) -> float:
    """Hagen-Poiseuille hydraulic resistance, Pa s / m^3.

    `R = 128 mu L / (pi d^4)`. The fourth power is the whole story of
    pneumatic plumbing: halving the bore multiplies resistance by 16, so
    tube diameter dominates every other plumbing choice — and is still,
    measured, usually not what limits fill time.

    Lengths and diameters in **metres**.
    """
    if length <= 0 or diameter <= 0:
        raise ValueError("length and diameter must be positive, in metres")
    if diameter > MAX_PLAUSIBLE_DIAMETER:
        raise ValueError(
            f"diameter {diameter} m is larger than {MAX_PLAUSIBLE_DIAMETER} m; "
            "this expects metres, and a millimetre figure passed here would "
            "under-report resistance by 10^12"
        )
    return 128.0 * viscosity * length / (np.pi * diameter ** 4)


def reynolds_number(flow: float, diameter: float,
                    density: float = AIR_DENSITY,
                    viscosity: float = AIR_VISCOSITY) -> float:
    """`Re = rho v d / mu` for a volumetric flow through a round tube."""
    if diameter <= 0:
        raise ValueError("diameter must be positive, in metres")
    area = np.pi * diameter ** 2 / 4.0
    velocity = abs(flow) / area
    return density * velocity * diameter / viscosity


def chamber_capacitance(volume: float, pressure: float = ATMOSPHERIC_PRESSURE,
                        dV_dP: float = 0.0) -> float:
    """Pneumatic capacitance in m^3/Pa, isothermal.

    `C = V/P + dV/dP`. The first term is the gas compressing; the second is
    the chamber growing, and for a soft actuator it is the same size or
    larger. Leaving it out is not a rounding error — a chamber that doubles
    in volume at 60 kPa has 2.7x the capacitance of a rigid one.

    Isothermal rather than adiabatic on purpose: filling a small chamber
    through a restriction is slow enough, and the surface-to-volume ratio
    high enough, that the gas stays near ambient. An adiabatic model would
    divide the first term by gamma and shorten the fill by 40%, which is the
    wrong direction to be optimistic in.

    **`pressure` is a linearisation point, and the obvious choice is wrong.**
    The exact compressible fill obeys `dP/dt = (Ps^2 - P^2)/(2 R V)`, whose
    coefficient is `(Ps + P)/2` — so the reference pressure that makes the
    linear model match is the *mean of source and target absolute*, not
    ambient. Checked against numerical integration of that ODE:

        source (gauge)      ambient ref      mean ref
          80 kPa             1.57x            0.93x
         150 kPa             1.90x            0.93x
         300 kPa             2.63x            0.95x

    Ambient is not merely less accurate, it is wrong in a way that *grows*
    with source pressure, while the mean reference holds flat to within 7%
    across a 4x range. `fill_report` picks it for you when you tell it the
    source pressure.
    """
    if volume <= 0:
        raise ValueError("volume must be positive, in m^3")
    if pressure <= 0:
        raise ValueError("pressure must be positive and absolute, in Pa")
    return volume / pressure + dV_dP


@dataclass
class FillReport:
    #: RC time constant, seconds.
    tau: float
    resistance: float
    capacitance: float
    #: Time for the RC model alone to reach the target (or 95% of the step
    #: when no source pressure was given).
    tube_time: float
    #: Time to deliver the required mass at the source's flow capacity, or
    #: nan if no capacity was given.
    source_time: float
    #: Which term binds: "tube", "source", or "unknown" if no source
    #: capacity was supplied.
    dominant: str
    reynolds: float
    laminar: bool
    choked: bool
    #: Volume of free air, m^3, that has to be moved to reach the target.
    air_required: float

    @property
    def fill_time(self) -> float:
        """The binding estimate, seconds — the larger of the two limits.

        A **lower bound** on the true fill time, not the answer. The two
        mechanisms are not independent: a source running at its flow limit
        is also pushing through the tube's resistance, so the truth lies
        between `max(tube, source)` and their sum. Reported as the max
        because that is the honest floor; see `bounds`.
        """
        if not np.isfinite(self.source_time):
            return self.tube_time
        return max(self.tube_time, self.source_time)

    @property
    def bounds(self) -> tuple:
        """`(lower, upper)` on fill time: the larger limit, and their sum.

        Quoting a single number here would imply the two bottlenecks compose
        in a way this model does not actually resolve.
        """
        if not np.isfinite(self.source_time):
            return (self.tube_time, self.tube_time)
        return (max(self.tube_time, self.source_time),
                self.tube_time + self.source_time)

    @property
    def trustworthy(self) -> bool:
        """Whether the linear RC model applies at all.

        False if the flow is turbulent (Hagen-Poiseuille does not give the
        resistance) or choked (mass flow stops depending on downstream
        pressure, so flow proportional to `dP` over-predicts it and the fill
        looks faster than it is).
        """
        return bool(self.laminar and not self.choked)

    def pressure_at(self, t: float) -> float:
        """Gauge pressure at time `t` under the RC step response.

        Only meaningful while `trustworthy` — a choked or turbulent fill
        does not follow an exponential, and this will draw a smooth
        confident curve for it anyway.
        """
        return 1.0 - float(np.exp(-np.asarray(t) / self.tau))

    def __str__(self) -> str:
        lo, hi = self.bounds
        return (
            f"fill {1000 * lo:.1f}-{1000 * hi:.1f} ms, limited by {self.dominant}\n"
            f"  tube {1000 * self.tube_time:.1f} ms (tau {1000 * self.tau:.2f} ms)  "
            f"source {1000 * self.source_time:.1f} ms\n"
            f"  air required {1e6 * self.air_required:.2f} mL  Re {self.reynolds:.0f}\n"
            f"  laminar={self.laminar}  choked={self.choked}  "
            f"trustworthy={self.trustworthy}"
        )


def fill_report(
    volume: float,
    target_gauge_pressure: float,
    tube_length: float,
    tube_diameter: float,
    source_gauge_pressure: Optional[float] = None,
    source_flow: Optional[float] = None,
    dV_dP: float = 0.0,
    ambient: float = ATMOSPHERIC_PRESSURE,
) -> FillReport:
    """Estimate fill time and say what limits it.

    Everything in **SI**: `volume` in m^3, pressures in Pa (gauge, so 60 kPa
    is `60e3`), tube dimensions in metres, `source_flow` in m^3/s of *free
    air* at ambient — a pump rated in litres per minute is `lpm/60000`.

    `dV_dP` is the chamber's compliance in m^3/Pa, which the solver can
    supply by solving at two pressures and differencing the cavity volume.
    Default zero treats the chamber as rigid, which under-predicts fill time
    for anything soft — by 2.7x for a chamber that doubles at 60 kPa.

    `source_gauge_pressure` is only needed for the choking check; without it
    no choking check happens and `choked` is reported False, which is an
    absence of evidence rather than evidence of absence.
    """
    if volume <= 0:
        raise ValueError("volume must be positive, in m^3")
    if volume > MAX_PLAUSIBLE_VOLUME:
        raise ValueError(
            f"volume {volume} m^3 exceeds {MAX_PLAUSIBLE_VOLUME} m^3, which is "
            "already huge for a soft actuator. This function is SI while the "
            "rest of the project is in mm: a mm^3 figure passed here is off by "
            "10^9 and still returns a plausible-looking number of seconds. "
            f"For {volume} mm^3 pass {volume * 1e-9}."
        )
    if target_gauge_pressure <= 0:
        raise ValueError("target_gauge_pressure must be positive, in Pa gauge")

    resistance = tube_resistance(tube_length, tube_diameter)

    # Linearisation point for the flow. The exact compressible fill has
    # coefficient (Ps + P)/2, so the mean of source and target absolute
    # pressure is the right reference; ambient over-predicts the fill time by
    # up to 2.6x and worsens as the source rises. See chamber_capacitance.
    if source_gauge_pressure is not None:
        reference = ambient + 0.5 * (source_gauge_pressure + target_gauge_pressure)
    else:
        reference = ambient

    capacitance = chamber_capacitance(volume, reference, dV_dP=dV_dP)
    tau = resistance * capacitance

    # Time to the requested target under the RC step, rather than a fixed 3
    # tau: with a source only a little above the target, 95% of the *step* is
    # not the same thing as reaching the target at all.
    if source_gauge_pressure is not None:
        fraction = target_gauge_pressure / source_gauge_pressure
        if fraction >= 1.0:
            raise ValueError(
                f"source at {source_gauge_pressure:g} Pa gauge cannot reach a "
                f"target of {target_gauge_pressure:g} Pa gauge: an RC fill "
                "approaches the source pressure asymptotically and never "
                "arrives, so a finite fill time here would be fiction"
            )
        tube_time = -tau * float(np.log(1.0 - fraction))
    else:
        tube_time = 3.0 * tau                  # 95% of the step

    # Free air needed: the extra gas the chamber ends up holding, expressed
    # at ambient, plus whatever fills the extra volume the chamber grew into.
    air_required = volume * target_gauge_pressure / ambient
    if dV_dP:
        grown = dV_dP * target_gauge_pressure
        air_required += grown * (ambient + target_gauge_pressure) / ambient

    if source_flow is not None and source_flow > 0:
        source_time = air_required / source_flow
    else:
        source_time = float("nan")

    if not np.isfinite(source_time):
        dominant = "unknown"
    elif source_time >= tube_time:
        dominant = "source"
    else:
        dominant = "tube"

    # Reynolds at the mean flow the tube would have to carry over the fill.
    #
    # This is deliberately computed from the model's *own* predicted fill
    # time, which makes it a self-consistency test rather than an extra
    # assumption: a laminar model that predicts a fill so fast the flow would
    # be turbulent has refuted itself. Measured, that is exactly what happens
    # to an unrestricted 2mm tube on a 12 mL chamber — it "fills" in 5.6 ms at
    # Re well over 2300 — while the same tube behind a 2 L/min pump runs at
    # Re 1412 and is genuinely laminar.
    #
    # Free-air flow against ambient density is the right input even though the
    # gas in the tube is denser: Re = rho*v*d/mu = mdot*d/(A*mu), and
    # rho_ambient * Q_free is exactly that mass flow. The peak flow is higher
    # than the mean, so this is the optimistic end of the check.
    reference_time = tube_time if not np.isfinite(source_time) else max(tube_time, source_time)
    mean_flow = air_required / max(reference_time, 1e-12)
    reynolds = reynolds_number(mean_flow, tube_diameter)

    choked = False
    if source_gauge_pressure is not None:
        upstream = ambient + source_gauge_pressure
        choked = bool(ambient / upstream < CRITICAL_PRESSURE_RATIO)

    return FillReport(
        tau=tau,
        resistance=resistance,
        capacitance=capacitance,
        tube_time=tube_time,
        source_time=source_time,
        dominant=dominant,
        reynolds=reynolds,
        laminar=bool(reynolds < LAMINAR_REYNOLDS_LIMIT),
        choked=choked,
        air_required=air_required,
    )


#: Spread in `dV/dP` across the sampled pressures, above which the chamber
#: is not in its linear regime and a single compliance is not a property of
#: it.
#:
#: Measured on a hollow sphere (shell r=10, cavity r=6, E=300 kPa, nu=0.45):
#:
#:      pressure   1 kPa    2 kPa    5 kPa   |   20 kPa
#:      dV/dP      15.106   14.956   15.183  |   41.103
#:      dV/V0       1.65%    3.27%    8.29%  |     91%
#:
#: Flat to **1.5% across a 5x pressure range**, and then 2.7x that value at
#: 20 kPa where the chamber has nearly doubled in volume. So the compliance
#: is a real property at small pressure and a local slope on a stiffening
#: curve beyond it -- the wall thins as it inflates, and geometric
#: stiffening takes over.
#:
#: That is worth guarding because `chamber_capacitance` takes `dV_dP` as a
#: single number. Handed the 20 kPa slope it would over-predict fill time by
#: the same 2.7x, and nothing about 41.103 looks wrong on its own.
MAX_COMPLIANCE_SPREAD = 0.05

#: mm^3/kPa -> m^3/Pa. The solver works in millimetres and this module is
#: SI, so a compliance crossing that boundary is off by 10^12 if it is not
#: converted -- the same class of error `MAX_PLAUSIBLE_VOLUME` guards.
MM3_PER_KPA_TO_SI = 1e-12


@dataclass
class ComplianceReport:
    """`dV/dP` of a chamber, measured by solving it at several pressures."""
    #: Gauge pressures sampled, kPa.
    pressures: np.ndarray
    #: Cavity volume at each, mm^3.
    volumes: np.ndarray
    #: Volume at zero gauge pressure, mm^3.
    reference_volume: float
    #: Secant slope at each pressure, mm^3/kPa.
    slopes: np.ndarray

    @property
    def compliance(self) -> float:
        """Mean `dV/dP` in **SI**, m^3/Pa, ready for `chamber_capacitance`.

        Read `linear` first. Outside the linear regime this is the average
        of slopes that are not the same quantity.
        """
        return float(np.mean(self.slopes)) * MM3_PER_KPA_TO_SI

    @property
    def spread(self) -> float:
        """Relative spread of the slopes — the plateau test."""
        lo, hi = float(np.min(self.slopes)), float(np.max(self.slopes))
        return abs(hi - lo) / max(abs(lo), 1e-30)

    @property
    def linear(self) -> bool:
        """Whether `dV/dP` is flat enough to be a property of the chamber.

        A real linear regime shows a plateau. A slope that grows with
        pressure is geometric stiffening, and averaging over it produces a
        number that belongs to no pressure in particular.
        """
        return bool(len(self.slopes) >= 2 and self.spread < MAX_COMPLIANCE_SPREAD)

    @property
    def volume_change(self) -> np.ndarray:
        """Fractional volume change at each pressure — the quickest read on
        whether the sampling is anywhere near linear."""
        return (self.volumes - self.reference_volume) / max(
            abs(self.reference_volume), 1e-30)

    def __str__(self) -> str:
        rows = ["  kPa    volume     dV/V0     dV/dP"]
        for i, kpa in enumerate(self.pressures):
            rows.append(f"  {kpa:5.2f} {self.volumes[i]:9.3f} "
                        f"{self.volume_change[i]:9.4f} {self.slopes[i]:9.4f}")
        rows.append(f"compliance {self.compliance:.4e} m^3/Pa  "
                    f"spread {self.spread:.4f}  linear={self.linear}")
        return "\n".join(rows)


def cavity_compliance(volume_at, pressures) -> ComplianceReport:
    """Measure a chamber's `dV/dP` by solving it at several pressures.

    `volume_at(kilopascals)` returns the cavity volume in mm^3 — see
    `tetmesh.cavity_volume`, which takes the solved positions. Pressure 0 is
    solved as the reference whether or not it is in `pressures`.

    **Sample low, and check `linear`.** Compliance is a property of the
    chamber only where the response is; beyond that the wall thins as it
    inflates and the slope grows. Measured on a hollow sphere, `dV/dP` is
    flat to 1.5% from 1 to 5 kPa and then **2.7x larger at 20 kPa**, where
    the chamber has nearly doubled in volume.

    **What this inherits from the tier.** On Tier 1 the compliance carries
    that tier's pressure-ranking error: halving the modulus multiplies the
    measured compliance by **1.58**, not the 2.0 exact scaling requires.
    That is 0.79 of theory, which sits inside Tier 1's documented 0.73-0.94
    band for ranking under pressure — it is the known degradation showing up
    in a new place, not a fresh defect. Use it to compare chambers, not to
    quote an absolute fill time.
    """
    pressures = np.asarray(list(pressures), dtype=float)
    if len(pressures) < 1:
        raise ValueError("cavity_compliance needs at least one pressure")
    if np.any(pressures <= 0):
        raise ValueError(
            "pressures must be positive gauge values; 0 is solved as the "
            "reference automatically"
        )

    reference = float(volume_at(0.0))
    volumes = np.array([float(volume_at(float(p))) for p in pressures], dtype=float)
    slopes = (volumes - reference) / pressures

    return ComplianceReport(pressures=pressures, volumes=volumes,
                            reference_volume=reference, slopes=slopes)


#: Fraction of the starting gauge pressure a chamber must fall to before it
#: counts as vented. 5% of 60 kPa is 3 kPa, which for a soft actuator is
#: below the pressure that produces visible motion.
#:
#: Not 0: an RC decay reaches ambient asymptotically and never arrives, so a
#: "time to fully vent" is infinite and any finite number quoted for it is a
#: choice of threshold pretending to be a measurement.
VENTED_FRACTION = 0.05


@dataclass
class VentReport:
    """Time for a chamber to blow down to ambient through a restriction."""
    tau: float
    resistance: float
    capacitance: float
    #: Time to fall to `VENTED_FRACTION` of the starting gauge pressure.
    vent_time: float
    starting_gauge_pressure: float
    reynolds: float
    laminar: bool
    choked: bool
    #: Free air, m^3, that has to leave.
    air_released: float

    @property
    def trustworthy(self) -> bool:
        """Whether the linear RC model applies to this blowdown.

        Same two conditions as a fill — laminar, and not choked — because it
        is the same restriction and the same compressible flow, only
        running the other way.
        """
        return bool(self.laminar and not self.choked)

    def pressure_at(self, t) -> float:
        """Gauge pressure at time `t`, as a fraction of the start."""
        return float(np.exp(-np.asarray(t) / self.tau))

    def __str__(self) -> str:
        return (
            f"vent {1000 * self.vent_time:.1f} ms to "
            f"{100 * VENTED_FRACTION:.0f}% of "
            f"{self.starting_gauge_pressure / 1000:.0f} kPa\n"
            f"  tau {1000 * self.tau:.2f} ms  air released "
            f"{1e6 * self.air_released:.2f} mL  Re {self.reynolds:.0f}\n"
            f"  laminar={self.laminar}  choked={self.choked}  "
            f"trustworthy={self.trustworthy}"
        )


def vent_report(
    volume: float,
    starting_gauge_pressure: float,
    tube_length: float,
    tube_diameter: float,
    dV_dP: float = 0.0,
    ambient: float = ATMOSPHERIC_PRESSURE,
) -> VentReport:
    """Estimate blowdown time — the exhaust half of the cycle.

    **Venting has no pump, and that changes which term binds.** `fill_report`
    exists largely to say that a source's flow capacity dominates a fill by
    roughly an order of magnitude, so tubing choice barely matters there.
    Nothing supplies flow on the way out: a chamber empties through the
    restriction driven only by the pressure it already holds, so venting is
    **resistance-limited**, and the tube that was irrelevant for filling is
    the whole story.

    Measured on this project's 12 mL chamber through 2 m of 2 mm tube, from
    60 kPa gauge:

        fill, 2 L/min pump      385 ms   (source-limited)
        fill, tube alone        5.6 ms
        vent                    ~25 ms   (resistance-limited, no pump term)

    So with a small pump venting is much the faster half, and with a large
    one it becomes the slower — the two cross over, and which is which is a
    property of the pump rather than of the part.

    **The driving pressure is smaller too.** A fill from a 150 kPa source to
    60 kPa starts with 90 kPa of headroom; the vent back down starts with
    only the 60 kPa the chamber holds, and that is the whole budget.

    **This is a worse linear model than the fill is, and the reason is
    structural.** A fill holds the source fixed, so the exact coefficient
    `(Ps + P)/2` moves over a narrow range and one reference pressure
    matches it flat to 7% across a 4x range of source. A blowdown sweeps the
    chamber all the way from `P0` down to ambient, so that coefficient
    varies by 1.44x at 90 kPa, and **no single reference is flat**. The best
    measured is `ambient + P0/4`, which under-predicts by 2% at 20 kPa
    growing to 8% at 90 kPa against numerical integration of the exact
    compressible blowdown. Treat a vent time as good to about ten percent,
    where a fill time is good to a few.

    Everything in **SI**, as for `fill_report`.
    """
    if volume <= 0:
        raise ValueError("volume must be positive, in m^3")
    if volume > MAX_PLAUSIBLE_VOLUME:
        raise ValueError(
            f"volume {volume} m^3 exceeds {MAX_PLAUSIBLE_VOLUME} m^3. This "
            "function is SI while the rest of the project is in mm: for "
            f"{volume} mm^3 pass {volume * 1e-9}."
        )
    if starting_gauge_pressure <= 0:
        raise ValueError(
            "starting_gauge_pressure must be positive, in Pa gauge; a chamber "
            "already at ambient has nothing to vent"
        )

    resistance = tube_resistance(tube_length, tube_diameter)

    # Linearisation point. The exact blowdown has coefficient (P + Pa)/2,
    # which falls toward Pa as the chamber empties -- and an exponential
    # decay spends most of its time near the end, so the endpoint mean
    # over-weights the start. Measured against numerical integration of
    # dP/dt = -(P^2 - Pa^2)/(2 R V), model/exact at 20/40/60/90 kPa:
    #
    #     ambient              1.031  1.060  1.089  1.130
    #     ambient + P0/2       0.938  0.886  0.840  0.783
    #     ambient + P0/3       0.967  0.937  0.909  0.872
    #     ambient + P0/4       0.982  0.965  0.949  0.925
    #
    # P0/4 is the closest, and **none of them is flat** -- see the note in
    # `vent_report` on why blowdown is inherently a worse fit for an RC
    # decay than a fill is.
    reference = ambient + 0.25 * starting_gauge_pressure
    capacitance = chamber_capacitance(volume, reference, dV_dP=dV_dP)
    tau = resistance * capacitance

    # An RC decay never reaches ambient, so the threshold is explicit.
    vent_time = -tau * float(np.log(VENTED_FRACTION))

    air_released = volume * starting_gauge_pressure / ambient
    if dV_dP:
        shrunk = dV_dP * starting_gauge_pressure
        air_released += shrunk * (ambient + starting_gauge_pressure) / ambient

    mean_flow = air_released / max(vent_time, 1e-12)
    reynolds = reynolds_number(mean_flow, tube_diameter)

    # Choking on the way out, by the same critical ratio: the chamber is
    # upstream now, so it chokes while its own absolute pressure is more
    # than 1/0.528 of ambient -- the same 90.5 kPa gauge threshold a fill
    # chokes at, reached from the other side.
    upstream = ambient + starting_gauge_pressure
    choked = bool(ambient / upstream < CRITICAL_PRESSURE_RATIO)

    return VentReport(
        tau=tau,
        resistance=resistance,
        capacitance=capacitance,
        vent_time=vent_time,
        starting_gauge_pressure=float(starting_gauge_pressure),
        reynolds=reynolds,
        laminar=bool(reynolds < LAMINAR_REYNOLDS_LIMIT),
        choked=choked,
        air_released=air_released,
    )


@dataclass
class NetworkFillReport:
    """Several identical chambers filling from one shared supply line."""
    chambers: int
    #: Resistance of the shared run, Pa s/m^3.
    supply_resistance: float
    #: Resistance of each chamber's own branch.
    branch_resistance: float
    #: Capacitance of one chamber, m^3/Pa.
    capacitance: float
    tau: float
    #: Time for the RC network to reach the target.
    tube_time: float
    #: Time to deliver every chamber's air at the source's capacity, or nan.
    source_time: float
    #: What one chamber alone would have taken, same plumbing.
    single_tube_time: float
    reynolds: float
    laminar: bool
    choked: bool
    air_required: float

    @property
    def fill_time(self) -> float:
        if not np.isfinite(self.source_time):
            return self.tube_time
        return max(self.tube_time, self.source_time)

    @property
    def slowdown(self) -> float:
        """How much slower than one chamber on the same plumbing.

        **This is the number the feature exists for.** Chambers on a shared
        line do not fill independently: each one drawing flow drops the
        supply pressure the others see. A designer who sizes a line for one
        chamber and then fits five gets this factor, and nothing about the
        single-chamber calculation hints at it.
        """
        return self.tube_time / max(self.single_tube_time, 1e-30)

    @property
    def trustworthy(self) -> bool:
        return bool(self.laminar and not self.choked)

    def __str__(self) -> str:
        return (
            f"{self.chambers} chambers: fill {1000 * self.fill_time:.1f} ms "
            f"({self.slowdown:.2f}x one chamber)\n"
            f"  tau {1000 * self.tau:.2f} ms  supply R {self.supply_resistance:.3g}  "
            f"branch R {self.branch_resistance:.3g}\n"
            f"  air {1e6 * self.air_required:.2f} mL  Re {self.reynolds:.0f}  "
            f"laminar={self.laminar}  choked={self.choked}"
        )


def network_fill_report(
    chambers: int,
    volume: float,
    target_gauge_pressure: float,
    supply_length: float,
    supply_diameter: float,
    branch_length: float,
    branch_diameter: float,
    source_gauge_pressure: Optional[float] = None,
    source_flow: Optional[float] = None,
    dV_dP: float = 0.0,
    ambient: float = ATMOSPHERIC_PRESSURE,
) -> NetworkFillReport:
    """Fill `chambers` identical chambers through one shared supply run.

    A PneuNet has several chambers on one line, and **they do not fill
    independently**. Each chamber drawing flow drops the pressure at the
    junction that the others see, so adding a chamber slows every chamber.

    By symmetry all chambers sit at the same pressure, so the network
    reduces exactly: the supply carries `N` branches' worth of flow while
    each branch carries one, giving

        tau = (N * R_supply + R_branch) * C

    — linear in `N`, with an intercept. So the shared run is what makes
    chambers interact, and a design with all its resistance in the branches
    scales for free while one with a long shared line does not. Verified
    against direct integration of the coupled network.

    `chambers=1` reduces to `fill_report` with the two resistances in
    series, which is the check that the network reduction is right.

    Everything in **SI**, as for `fill_report`.
    """
    if chambers < 1:
        raise ValueError("a network needs at least one chamber")
    if volume <= 0:
        raise ValueError("volume must be positive, in m^3")
    if volume > MAX_PLAUSIBLE_VOLUME:
        raise ValueError(
            f"volume {volume} m^3 exceeds {MAX_PLAUSIBLE_VOLUME} m^3; this is "
            f"SI and the project is mm, so for {volume} mm^3 pass "
            f"{volume * 1e-9}. Note this is the volume of ONE chamber."
        )
    if target_gauge_pressure <= 0:
        raise ValueError("target_gauge_pressure must be positive, in Pa gauge")

    supply_resistance = tube_resistance(supply_length, supply_diameter)
    branch_resistance = tube_resistance(branch_length, branch_diameter)

    if source_gauge_pressure is not None:
        reference = ambient + 0.5 * (source_gauge_pressure + target_gauge_pressure)
    else:
        reference = ambient
    capacitance = chamber_capacitance(volume, reference, dV_dP=dV_dP)

    tau = (chambers * supply_resistance + branch_resistance) * capacitance
    single_tau = (supply_resistance + branch_resistance) * capacitance

    if source_gauge_pressure is not None:
        fraction = target_gauge_pressure / source_gauge_pressure
        if fraction >= 1.0:
            raise ValueError(
                f"source at {source_gauge_pressure:g} Pa gauge cannot reach a "
                f"target of {target_gauge_pressure:g} Pa gauge: an RC fill "
                "approaches the source asymptotically and never arrives"
            )
        steps = -float(np.log(1.0 - fraction))
    else:
        steps = 3.0
    tube_time = tau * steps
    single_tube_time = single_tau * steps

    # every chamber has to be filled, so the air scales with the count
    air_required = chambers * volume * target_gauge_pressure / ambient
    if dV_dP:
        grown = dV_dP * target_gauge_pressure
        air_required += chambers * grown * (ambient + target_gauge_pressure) / ambient

    source_time = (air_required / source_flow
                   if source_flow is not None and source_flow > 0
                   else float("nan"))

    reference_time = (tube_time if not np.isfinite(source_time)
                      else max(tube_time, source_time))
    mean_flow = air_required / max(reference_time, 1e-12)
    # the shared run carries all of it, so that is where turbulence shows
    reynolds = reynolds_number(mean_flow, supply_diameter)

    choked = False
    if source_gauge_pressure is not None:
        choked = bool(ambient / (ambient + source_gauge_pressure)
                      < CRITICAL_PRESSURE_RATIO)

    return NetworkFillReport(
        chambers=int(chambers),
        supply_resistance=supply_resistance,
        branch_resistance=branch_resistance,
        capacitance=capacitance,
        tau=tau,
        tube_time=tube_time,
        source_time=source_time,
        single_tube_time=single_tube_time,
        reynolds=reynolds,
        laminar=bool(reynolds < LAMINAR_REYNOLDS_LIMIT),
        choked=choked,
        air_required=air_required,
    )
