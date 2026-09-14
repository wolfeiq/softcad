"""Ambient pressure at depth, and what it leaves a pneumatic actuator to push with.

**Why this is a module rather than three lines at the call site.** Every
pressure in `sim/pneumatic.py` is GAUGE, referenced to atmosphere: its own
docstring says "a source above about 90 kPa gauge starts choked when filling
from atmosphere", its API takes `target_gauge_pressure` and
`source_gauge_pressure`, and nothing in it knows about depth. That is the right
convention for a module about plumbing and the wrong assumption for this
project's stated morphology. Submerged, the surroundings are at
`atmosphere + rho*g*h`, so a chamber the document specifies at 20 kPa gauge has
20 kPa against the air on a bench, 0.42 kPa of it at two metres down, and
nothing at all at 2.04 m.

Everything here is **SI**: depths in metres, pressures in Pa, densities in
kg/m^3 -- the same convention as `sim/pneumatic.py`, and the opposite of the
millimetre convention the geometry side uses. Converting is the adapter's job,
as it is for `fill_report`.

**No coefficient enters a reported number.** `rho*g*h` is exact for a
constant-density fluid, and every constant it uses is one this repo already
had: `g` and both water densities from `buoyancy.py`, atmospheric pressure from
`sim/pneumatic.py`. Two constants ARE new here -- `WATER_BULK_MODULUS_PA`, a
datasheet value, and `MAX_DENSITY_DRIFT`, a threshold chosen in this file --
but neither reaches a `Quantity`; they decide only where the formula stops
being quotable, and they are quoted in that note when it fires.

That is what separates this from the drag tier, deferred again here because a
quadratic drag law needs a `Cd` this project has no basis to choose. #195
records the prior deferral on the same grounds.

**It reports pressure, never survival.** Whether a wall crushes under external
pressure is a shell-buckling question needing a measured modulus, and this
project has none -- Mary's answer of 2026-09-13. `PRODUCT.md:120` names the
related unbuilt item ("Sealed unpressurized cavity flagging, since those
collapse at depth") and this does not build it. A negative effective gauge here
means the surroundings push harder than the chamber; it does not mean the part
fails, and nothing in this module says it does.
"""

from __future__ import annotations

from dataclasses import dataclass

from .buoyancy import FRESH_WATER_KG_M3, GRAVITY_M_S2, SEA_WATER_KG_M3
from .sim.pneumatic import ATMOSPHERIC_PRESSURE

__all__ = [
    "ATMOSPHERIC_PRESSURE",
    "FRESH_WATER_KG_M3",
    "SEA_WATER_KG_M3",
    "WATER_BULK_MODULUS_PA",
    "MAX_DENSITY_DRIFT",
    "DepthEnvelope",
    "ambient_at_depth",
    "cancellation_depth",
    "depth_envelope",
    "effective_gauge",
    "hydrostatic_pressure",
    "incompressible_depth_limit",
]

#: Isothermal bulk modulus of water near 20 C, Pa. A datasheet value like every
#: density in this project -- see `buoyancy.py` and Mary's answer of 2026-09-13,
#: NOTHING MEASURED.
#:
#: It is used only to BOUND where the constant-density assumption holds, never
#: to produce a reported number. `rho*g*h` takes rho as fixed with depth; water
#: is compressible, so the real column is slightly heavier than the formula
#: says and the formula under-predicts. `WATER_BULK_MODULUS_PA` is what turns
#: "slightly" into a depth.
WATER_BULK_MODULUS_PA = 2.2e9

#: How far the density may drift before the constant-density formula stops
#: being quotable, as a fraction. A tenth of a percent, an order of magnitude
#: inside `MASS_CONVERGED_CHANGE` (0.02), the threshold the two-grid geometric
#: readouts converge against.
MAX_DENSITY_DRIFT = 0.001


def incompressible_depth_limit(water_density_kg_m3: float = FRESH_WATER_KG_M3) -> float:
    """Depth below which `rho*g*h` stops being exact enough to quote, in metres.

    Water compresses by roughly `P/K`, so the depth at which the density has
    drifted by `MAX_DENSITY_DRIFT` is `MAX_DENSITY_DRIFT * K / (rho*g)`. That
    is about 225 m in fresh water and 219 m in sea water -- far below anything
    a soft actuator is going to see, which is the point: the assumption is
    stated and bounded rather than left implicit.
    """
    _check_density(water_density_kg_m3)
    return MAX_DENSITY_DRIFT * WATER_BULK_MODULUS_PA / (water_density_kg_m3 * GRAVITY_M_S2)


def hydrostatic_pressure(depth_m: float,
                         water_density_kg_m3: float = FRESH_WATER_KG_M3) -> float:
    """The water column's own pressure at `depth_m`, in Pa. `rho*g*h`, exact."""
    _check_depth(depth_m)
    _check_density(water_density_kg_m3)
    return water_density_kg_m3 * GRAVITY_M_S2 * depth_m


def ambient_at_depth(depth_m: float,
                     water_density_kg_m3: float = FRESH_WATER_KG_M3) -> float:
    """ABSOLUTE ambient pressure at `depth_m`, in Pa.

    Atmosphere plus the column. At the surface this is `ATMOSPHERIC_PRESSURE`
    exactly, which is what makes it the right thing to hand `fill_report`'s
    `ambient` parameter: passing this reduces to the dry-air case at zero depth
    rather than changing the answer for a part on a bench.
    """
    return ATMOSPHERIC_PRESSURE + hydrostatic_pressure(depth_m, water_density_kg_m3)


def effective_gauge(design_gauge_pa: float, depth_m: float,
                    water_density_kg_m3: float = FRESH_WATER_KG_M3) -> float:
    """What a chamber held at `design_gauge_pa` has left against its surroundings.

    The design gauge minus the column. NEGATIVE IS ALLOWED AND IS THE ANSWER:
    below the cancellation depth the surroundings squeeze harder than the
    chamber pushes, and returning a clamped zero would hide exactly the case
    this function exists to expose.

    `design_gauge_pa` must be positive for the same reason `fill_report` insists
    on it -- a chamber driven at or below atmosphere is not being filled.
    """
    _check_design(design_gauge_pa)
    return design_gauge_pa - hydrostatic_pressure(depth_m, water_density_kg_m3)


def cancellation_depth(design_gauge_pa: float,
                       water_density_kg_m3: float = FRESH_WATER_KG_M3) -> float:
    """Depth at which `design_gauge_pa` is exactly cancelled, in metres.

    `design_gauge / (rho*g)` -- the one number worth putting at the top of the
    report. A chamber specified at 20 kPa, the condition `library/actuators.py`
    quotes its headline figures at -- twelve of its lines, `BEST_MEASURED_CURVATURE`
    included -- reaches zero effective gauge at 2.04 m in fresh water and
    1.99 m in sea water: wading depth.
    """
    _check_design(design_gauge_pa)
    _check_density(water_density_kg_m3)
    return design_gauge_pa / (water_density_kg_m3 * GRAVITY_M_S2)


@dataclass(frozen=True)
class DepthEnvelope:
    """One chamber, at one depth, in one fluid.

    Every field is a closed-form function of the three inputs. There is no
    mesh here, no solve and no material, so the usual two-grid uncertainty
    that the geometric readouts carry has nothing to attach to: the arithmetic
    is exact and the uncertainty lives entirely in whether the inputs describe
    the design. `trustworthy` therefore tests the one assumption that can
    actually fail -- constant density -- and nothing else.
    """

    #: Depth below the surface, metres.
    depth_m: float
    #: The fluid, kg/m^3. A datasheet value; nothing in this project is measured.
    water_density_kg_m3: float
    #: What the document specifies this chamber is driven at, Pa GAUGE -- gauge
    #: to atmosphere, which is `sim/pneumatic.py`'s convention and the whole
    #: reason this module exists.
    design_gauge_pa: float
    #: Absolute pressure of the surroundings at `depth_m`, Pa.
    ambient_pa: float
    #: What is left to push with, Pa. Negative below `cancellation_depth_m`.
    effective_gauge_pa: float
    #: Depth at which `effective_gauge_pa` reaches zero, metres.
    cancellation_depth_m: float

    @property
    def cancelled(self) -> bool:
        """Whether the surroundings have taken the whole design pressure.

        `<= 0`, so the cancellation depth itself counts as cancelled: at
        exactly that depth the chamber and its surroundings are at the same
        pressure and there is no net push either way.
        """
        return self.effective_gauge_pa <= 0.0

    @property
    def fraction_remaining(self) -> float:
        """Effective gauge as a fraction of the design gauge.

        1.0 at the surface, 0.0 at the cancellation depth, negative below it.
        A ratio rather than a difference because it is the form a reader can
        carry between chambers at different design pressures.
        """
        return self.effective_gauge_pa / self.design_gauge_pa

    @property
    def trustworthy(self) -> bool:
        """Whether the constant-density assumption still holds at this depth.

        The ONE thing that can make these numbers wrong, and it is a property
        of the depth rather than of the part. See `incompressible_depth_limit`.
        """
        return self.depth_m <= incompressible_depth_limit(self.water_density_kg_m3)


def depth_envelope(design_gauge_pa: float, depth_m: float,
                   water_density_kg_m3: float = FRESH_WATER_KG_M3) -> DepthEnvelope:
    """The whole envelope for one chamber, in one call."""
    return DepthEnvelope(
        depth_m=float(depth_m),
        water_density_kg_m3=float(water_density_kg_m3),
        design_gauge_pa=float(design_gauge_pa),
        ambient_pa=ambient_at_depth(depth_m, water_density_kg_m3),
        effective_gauge_pa=effective_gauge(design_gauge_pa, depth_m, water_density_kg_m3),
        cancellation_depth_m=cancellation_depth(design_gauge_pa, water_density_kg_m3),
    )


def _check_depth(depth_m: float) -> None:
    if depth_m < 0.0:
        raise ValueError(
            f"depth_m is {depth_m}, and a depth above the surface is not a depth. "
            "Zero is the surface and is allowed -- it reduces every quantity here "
            "to the dry-air case. A part in air is what `sim/pneumatic.py` already "
            "reports, not something this module negates its way to."
        )


def _check_density(water_density_kg_m3: float) -> None:
    if water_density_kg_m3 <= 0.0:
        raise ValueError(
            f"water_density_kg_m3 is {water_density_kg_m3}; it must be positive. "
            f"Fresh water is {FRESH_WATER_KG_M3} and sea water {SEA_WATER_KG_M3}, "
            "and the 2.7% between them is larger than several effects this "
            "project reports, so 'water' is not a specification."
        )


def _check_design(design_gauge_pa: float) -> None:
    if design_gauge_pa <= 0.0:
        raise ValueError(
            f"design_gauge_pa is {design_gauge_pa}; it must be positive, in Pa "
            "GAUGE. A chamber at or below atmosphere is not being filled, which "
            "is the same guard `fill_report` applies to its target."
        )
