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

**Both signs, and they are different questions.** A positive design gauge is a
chamber pushed above its surroundings, and the water takes from it until
nothing is left -- that is `cancellation_depth`. A NEGATIVE one is a chamber
held below its surroundings, and the water does not take from it at all; it
pushes the same way the chamber already pulls, so the load only grows. Those
are opposite behaviours and they get separately named quantities, because the
alternative -- one field whose meaning depends on a sign the reader has to
notice -- is a near relative of the failure `buoyancy.py:461-467` records
against itself: "each time the case was identified correctly and the wrong
numbers were named for it".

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
from typing import Optional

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
    "load_doubling_depth",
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

    The design gauge minus the column, and it is correct for EITHER sign of
    `design_gauge_pa`: the wall sees `chamber_absolute - ambient`, which is
    `(atm + design) - (atm + rho*g*h)`, and the atmospheres cancel whatever
    the design gauge is doing.

    A NEGATIVE RESULT IS ALLOWED AND IS THE ANSWER. For a pressure chamber it
    means the surroundings squeeze harder than the chamber pushes, past the
    cancellation depth; for a suction chamber it is the answer at every depth,
    growing. Returning a clamped zero would hide exactly the cases this
    function exists to expose.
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

    POSITIVE DESIGN GAUGES ONLY, and the refusal is the physics rather than a
    convenience. Setting `effective_gauge(design, h) = 0` gives
    `h = design / (rho*g)`, which for a negative design gauge is a depth ABOVE
    the surface -- a place `_check_depth` refuses to call a depth at all. A
    suction chamber is never cancelled by the water at any depth; it is
    deepened. `load_doubling_depth` is the question that has an answer there.
    """
    _check_design(design_gauge_pa)
    if design_gauge_pa < 0.0:
        raise ValueError(
            f"design_gauge_pa is {design_gauge_pa}, a chamber held BELOW its "
            "surroundings, and the water never cancels such a load -- it adds "
            "to it at every depth. The root of the cancellation equation is "
            f"{design_gauge_pa / (water_density_kg_m3 * GRAVITY_M_S2):.4g} m, "
            "above the surface. Ask `load_doubling_depth` instead."
        )
    _check_density(water_density_kg_m3)
    return design_gauge_pa / (water_density_kg_m3 * GRAVITY_M_S2)


def load_doubling_depth(design_gauge_pa: float,
                        water_density_kg_m3: float = FRESH_WATER_KG_M3) -> float:
    """Depth at which a SUCTION chamber's wall load has doubled, in metres.

    `|design_gauge| / (rho*g)`, which is the same arithmetic as
    `cancellation_depth` and emphatically not the same fact -- so it has its
    own name. Where a pressure chamber loses all of its load at that depth, a
    chamber held below its surroundings has gained an equal one: the column
    alone now matches the design suction, and the wall carries twice what it
    carried on the bench.

    Measured, a chamber at -20 kPa in fresh water: at 2.0424 m the wall sees
    exactly -40.00 kPa against the -20 kPa it was drawn for. The bug this replaces
    printed the same 2.04 m as a CANCELLATION depth, which is the opposite
    reading of the same number.

    Negative design gauges only, for the mirror of the reason
    `cancellation_depth` takes positive ones.
    """
    _check_design(design_gauge_pa)
    if design_gauge_pa > 0.0:
        raise ValueError(
            f"design_gauge_pa is {design_gauge_pa}, a chamber held ABOVE its "
            "surroundings, whose load the water reduces rather than doubles. "
            "Ask `cancellation_depth` instead."
        )
    _check_density(water_density_kg_m3)
    return -design_gauge_pa / (water_density_kg_m3 * GRAVITY_M_S2)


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
    #: The load across the wall, Pa, signed. For a pressure chamber it falls
    #: with depth and goes negative past `cancellation_depth_m`; for a suction
    #: chamber it is negative everywhere and grows in magnitude.
    effective_gauge_pa: float
    #: Depth at which `effective_gauge_pa` reaches zero, metres -- or None for
    #: a suction chamber, which never reaches it. `None` rather than a number
    #: with a footnote: a reader who sees a figure here is entitled to read it
    #: as a cancellation, and the bug this field was corrected for printed
    #: exactly that for a chamber that has none.
    cancellation_depth_m: Optional[float]
    #: Depth at which a SUCTION chamber's wall load reaches twice its bench
    #: value, metres -- or None for a pressure chamber, whose load falls.
    load_doubling_depth_m: Optional[float]

    @property
    def suction(self) -> bool:
        """Whether this chamber is held BELOW its surroundings.

        The sign of the design gauge, named once so that no other property has
        to re-derive it and no renderer has to notice it.
        """
        return self.design_gauge_pa < 0.0

    @property
    def cancelled(self) -> bool:
        """Whether the surroundings have taken the whole design pressure.

        `<= 0`, so the cancellation depth itself counts as cancelled: at
        exactly that depth the chamber and its surroundings are at the same
        pressure and there is no net push either way.

        FALSE FOR A SUCTION CHAMBER AT EVERY DEPTH, including zero. The
        bare `effective_gauge_pa <= 0.0` test would read True for every
        negative design gauge everywhere, putting a chamber that was never
        being inflated under "the surroundings hold it at X, so there is
        nothing left to inflate it with" -- both wrong and the most misleading
        sentence available. It never rendered, because the module refused a
        negative design gauge before it could; admitting the sign is what makes
        this test necessary.
        """
        return not self.suction and self.effective_gauge_pa <= 0.0

    @property
    def load_factor(self) -> float:
        """Wall load as a multiple of what the chamber carries on the bench.

        `|effective| / |design|`, and it is the one ratio that means the same
        thing for both signs: 1.0 at the surface, falling to 0.0 at the
        cancellation depth for a pressure chamber, rising through 2.0 at the
        load-doubling depth for a suction one.
        """
        return abs(self.effective_gauge_pa) / abs(self.design_gauge_pa)

    @property
    def fraction_remaining(self) -> float:
        """Effective gauge as a fraction of the design gauge.

        1.0 at the surface, 0.0 at the cancellation depth, negative below it.
        A ratio rather than a difference because it is the form a reader can
        carry between chambers at different design pressures.

        A PRESSURE CHAMBER'S QUANTITY, and it raises rather than answering for
        a suction one. The arithmetic returns `1 + column/|design|` there --
        greater than one, growing with depth -- and the word "remaining" makes
        that read as a chamber gaining capability as it sinks. Use
        `load_factor`, which is the same magnitude under a name that is true.
        """
        if self.suction:
            raise ValueError(
                "fraction_remaining is meaningless for a chamber held below "
                "its surroundings: nothing is being spent, so nothing remains. "
                f"The wall load is {self.load_factor:.4g}x its bench value -- "
                "ask `load_factor`."
            )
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
    """The whole envelope for one chamber, in one call.

    Exactly one of `cancellation_depth_m` and `load_doubling_depth_m` is set,
    decided by the sign of the design gauge. Two fields rather than one
    sign-dependent field, because a single number whose MEANING flips on a
    sign is the failure this project spent three cycles on in `buoyancy.py`.
    """
    design = float(design_gauge_pa)
    suction = design < 0.0
    return DepthEnvelope(
        depth_m=float(depth_m),
        water_density_kg_m3=float(water_density_kg_m3),
        design_gauge_pa=design,
        ambient_pa=ambient_at_depth(depth_m, water_density_kg_m3),
        effective_gauge_pa=effective_gauge(design, depth_m, water_density_kg_m3),
        cancellation_depth_m=(None if suction
                              else cancellation_depth(design, water_density_kg_m3)),
        load_doubling_depth_m=(load_doubling_depth(design, water_density_kg_m3)
                               if suction else None),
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
    """Zero is refused, either sign is accepted, and full vacuum is the floor.

    NEGATIVE USED TO BE REFUSED HERE and that was the defect: `sim/xpbd.py`,
    `sim/tier2.py` and `sim/p2.py` all apply an `AppliedPressure` as
    `forces -= area * kilopascals*1e3`, linear and signed, so a chamber held
    below its surroundings is a load this project can already solve. Refusing
    it here pushed the caller into taking `abs()`, which silently reported a
    suction chamber as a pressure one.

    `fill_report` still refuses a non-positive TARGET, and that is right for
    it: a fill is a fill. This is a different question about the same number.
    """
    if design_gauge_pa == 0.0:
        raise ValueError(
            "design_gauge_pa is zero, so the chamber sits at its surroundings "
            "and there is no design pressure for the water to act on. A "
            "boundary condition at 0 kPa is not a driven chamber."
        )
    if design_gauge_pa < -ATMOSPHERIC_PRESSURE:
        raise ValueError(
            f"design_gauge_pa is {design_gauge_pa}, a suction deeper than full "
            f"vacuum: the chamber's absolute pressure would be "
            f"{ATMOSPHERIC_PRESSURE + design_gauge_pa:g} Pa, which is below "
            "zero and does not exist. A perfect vacuum is "
            f"{-ATMOSPHERIC_PRESSURE:g} Pa gauge and is the floor."
        )
