"""Stage 1 — turn intent into a parametric model, and say what is answerable.

`PRODUCT.md` opens the product with this stage and files it as "all build.
Nothing exists to wrap." That is right about the geometry. It is the second
half that matters more.

**The point of this stage is not a wizard.** A form that collects a morphology
and a few targets and emits a shape is worth very little: the feature tree can
already be built by hand, and `PRODUCT.md` is explicit that the output must be
"a parametric model, never a dead-end wizard output". What a designer cannot do
by hand is find out, *before* spending a week on a design, whether this tool can
answer the question they are about to ask of it.

So `feasibility()` checks each stated target against what this project has
actually measured, and returns one of four verdicts:

    reachable     the tool models this and the target is inside what it reaches
    out_of_reach  the tool models this and the target is measurably outside it
    unmodelled    there is no physics for this here at all
    unverified    modelled, but nothing measured bounds the answer

`unmodelled` is the one that earns the stage. Searching this codebase for drag,
added mass or a Reynolds number outside the pneumatic tube model finds nothing,
so a submerged design gets almost no environment physics — and every deflection
it reports is the part in air. Buoyancy is the one exception since #174: it is
MEASURED, by `softcad/buoyancy.py`, as a static readout of whether a part sinks
and which way up it hangs. That changes no solve, which is why the verdicts
below are unmoved: added mass is the dominant term for a soft body accelerating
in water and is still absent. Discovering that after building
a swimmer is expensive; discovering it in the first ten seconds is free.

Nothing here invents a number. Every bound is imported from the module that
measured it, so a bound cannot drift from the code that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .library.actuators import BEST_MEASURED_CURVATURE, CLOSING_SWEEP
from .sim.xpbd import TIER1_STIFFNESS_CEILING

#: What `library/` can build directly, and what has to be authored from
#: primitives. A morphology that is not in the library is not refused -- the
#: kernel builds any of these from sketch/revolve/loft -- but saying which is
#: which is the difference between "start here" and "start from scratch".
MORPHOLOGIES: Dict[str, Dict[str, object]] = {
    "arm": {
        "summary": "a three-chamber pneumatic arm with a fixed base (uncalibrated)",
        "library": "tree.PneumaticArm",
        "seed": "pneumatic_arm",
    },
    "finger": {
        "summary": "a single bending actuator",
        "library": "library.finger_actuator",
        "seed": "pneunet_finger",
    },
    "gripper": {
        "summary": "several fingers around a rigid palm",
        "library": "library.gripper",
        "seed": "pneumatic_gripper",
    },
    "hinge": {
        "summary": "a compliant joint between two rigid links",
        "library": "library.compliant_hinge",
        "seed": None,
    },
    "bellows": {
        "summary": "an axial extending or contracting actuator",
        "library": "library.bellows",
        "seed": None,
    },
    "tentacle": {
        "summary": "a slender continuum arm",
        "library": None,
        "seed": "floppy_tentacle",
    },
    "swimmer": {
        "summary": "a body propelled through fluid — a bell, a fin, a jet",
        "library": None,
        "seed": "swimmer",
    },
    "crawler": {
        "summary": "a body propelled against a surface",
        "library": None,
        "seed": None,
    },
    "wearable": {
        "summary": "a body conforming to and loading a limb",
        "library": None,
        "seed": None,
    },
}

#: Environments, and what this tool models about each.
#:
#: `air` is the only one with physics behind it. The rest are listed so that
#: choosing one produces a statement rather than a silent assumption -- a
#: submerged part solved here is a part in air, and nothing in the result says
#: so unless something says so here.
ENVIRONMENTS: Dict[str, Dict[str, object]] = {
    "air": {
        "modelled": True,
        "note": "Gravity, contact against rigid obstacles and self-contact are "
                "modelled. This is the environment the accuracy envelopes were "
                "measured in.",
    },
    "submerged": {
        "modelled": False,
        "note": "Almost no fluid physics exists in this tool. Searching for drag, "
                "added mass or a Reynolds number outside the pneumatic tube "
                "model finds nothing, so a submerged part is solved exactly as a "
                "part in air: no added mass slowing it, no drag opposing it, and "
                "no buoyancy offsetting its weight in the solve. Buoyancy IS "
                "measured, as a static readout -- run the `buoyancy` analysis "
                "for displaced volume, net weight in water and whether the part "
                "hangs upright -- but that is hydrostatics beside the solve "
                "rather than inside it. Added mass alone is the "
                "dominant term for a soft body accelerating in water, so a "
                "dynamic result here is not slow — it is unrelated.",
    },
    "granular": {
        "modelled": False,
        "note": "No granular contact. `Contact` is a rigid obstacle as an SDF, "
                "which can stand in for a wall but not for a medium that flows, "
                "packs and remembers its packing history.",
    },
    "confined": {
        "modelled": True,
        "note": "A confined gap is a rigid obstacle, which `ObstacleContact` "
                "models with Coulomb friction. Self-contact is modelled too, so "
                "a part folding onto itself is handled.",
    },
}

#: Fabrication routes, and whether the export path for one exists.
FABRICATION: Dict[str, Dict[str, object]] = {
    "cast": {
        "supported": True,
        "note": "Two-part mold export with undercut detection, registration "
                "pins, and shrinkage compensation. Compensate before molding — "
                "the mold is cut from the enlarged part, not the drawn one.",
    },
    "grayscale_dlp": {
        "supported": True,
        "note": "Voxel dose export, and it deliberately refuses to run without "
                "your printer's own measured calibration.",
    },
    "fdm": {
        "supported": True,
        "note": "STL export with manifold repair. Material presets are "
                "literature values rather than your filament.",
    },
    "undecided": {
        "supported": True,
        "note": "Fabrication constrains everything downstream — minimum wall, "
                "draft, undercuts, shrinkage — so leaving it open leaves those "
                "checks unable to say whether a design is makeable.",
    },
}

REACHABLE = "reachable"
OUT_OF_REACH = "out_of_reach"
UNMODELLED = "unmodelled"
UNVERIFIED = "unverified"


@dataclass(frozen=True)
class TargetVerdict:
    """One stated target, and whether this tool can speak to it."""

    target: str
    value: float
    unit: str
    verdict: str
    basis: str

    @property
    def answerable(self) -> bool:
        """Whether the tool can say anything quantitative about this target.

        `out_of_reach` counts as answerable -- being told a design cannot get
        there, with the measurement behind it, is an answer and usually a more
        useful one than a number. `unmodelled` and `unverified` do not.
        """
        return self.verdict in (REACHABLE, OUT_OF_REACH)


@dataclass
class Intent:
    """What is being built, and what it has to do.

    Deliberately not a document. This is the statement of intent, and
    `seed_document` turns it into an editable feature tree -- so the tree can
    then be edited without the intent silently claiming to still describe it.
    """

    morphology: str
    environment: str = "air"
    fabrication: str = "undecided"
    #: target name -> value, in the units `TARGET_UNITS` gives.
    targets: Dict[str, float] = field(default_factory=dict)
    tether: bool = True
    notes: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.morphology not in MORPHOLOGIES:
            raise ValueError(
                f"unknown morphology {self.morphology!r}; choose one of "
                f"{sorted(MORPHOLOGIES)}"
            )
        if self.environment not in ENVIRONMENTS:
            raise ValueError(
                f"unknown environment {self.environment!r}; choose one of "
                f"{sorted(ENVIRONMENTS)}"
            )
        if self.fabrication not in FABRICATION:
            raise ValueError(
                f"unknown fabrication route {self.fabrication!r}; choose one of "
                f"{sorted(FABRICATION)}"
            )
        unknown = set(self.targets) - set(TARGET_UNITS)
        if unknown:
            raise ValueError(
                f"unknown target(s) {sorted(unknown)}; choose from "
                f"{sorted(TARGET_UNITS)}. A target this tool has never heard of "
                "would be collected, displayed, and never checked against "
                "anything."
            )


#: Every target this stage accepts, and its unit. Anything outside it is
#: refused rather than stored: a target nobody checks is worse than no target,
#: because it appears on screen next to the ones that are checked.
TARGET_UNITS: Dict[str, str] = {
    "sweep_angle": "deg",
    "tip_deflection": "mm",
    "operating_pressure": "kPa",
    "reach": "mm",
    "cycle_time": "s",
    "payload": "kg",
    "thrust": "N",
    "swim_speed": "mm/s",
    "cycle_count": "cycles",
}


def _sweep_verdict(value: float, reach_mm: Optional[float]) -> TargetVerdict:
    """Whether a sweep angle is reachable, against a measured curvature.

    The bound is deliberately generous: `BEST_MEASURED_CURVATURE` comes from
    the asymmetric bellows at its measured optimum, not from `finger_actuator`,
    which measured 0.0875 deg/mm. If a target fails against the generous bound
    it fails against anything this project has built.
    """
    length = reach_mm if reach_mm and reach_mm > 0 else 60.0
    best = length * BEST_MEASURED_CURVATURE
    if value <= best:
        return TargetVerdict(
            "sweep_angle", value, "deg", REACHABLE,
            f"{length:.0f} mm at the best curvature measured here "
            f"({BEST_MEASURED_CURVATURE} deg/mm at 20 kPa) sweeps {best:.1f} deg. "
            "That bound is generous -- it is the asymmetric bellows at its "
            "optimum, not the finger actuator, which measured 0.0875 deg/mm.")
    needed = value / BEST_MEASURED_CURVATURE
    return TargetVerdict(
        "sweep_angle", value, "deg", OUT_OF_REACH,
        f"{length:.0f} mm sweeps about {best:.1f} deg at the best curvature "
        f"measured here, {value / best:.1f}x short. Reaching {value:.0f} deg this "
        f"way needs {needed:.0f} mm of actuator. Both design axes are spent: the "
        "spine arc has an interior optimum and groove depth is capped by the "
        "bore. An unknown share of the shortfall is the solver rather than the "
        "design -- linear tets cannot represent bending in a thin wall.")


def feasibility(intent: Intent) -> List[TargetVerdict]:
    """Each target in `intent`, judged against what this project has measured.

    Order follows `intent.targets` so the caller sees them as they stated them.
    """
    reach = intent.targets.get("reach")
    submerged = not ENVIRONMENTS[intent.environment]["modelled"]
    out: List[TargetVerdict] = []

    for name, value in intent.targets.items():
        unit = TARGET_UNITS[name]

        if name in ("thrust", "swim_speed"):
            out.append(TargetVerdict(
                name, value, unit, UNMODELLED,
                "No fluid DYNAMICS exists in this tool -- no drag, no added "
                "mass, no wake. Buoyancy is measured statically (see the "
                "`buoyancy` analysis) and does not help here. Thrust and swimming speed are properties "
                "of the fluid the body moves through, so there is nothing here "
                "to compute them from and no number this tool could give you "
                "would mean anything."))
            continue

        if intent.morphology == "arm":
            out.append(TargetVerdict(name, value, unit, UNVERIFIED,
                "The three-chamber arm is an editable simulation starter. Its pressure, "
                "payload, reach and motion envelope have not been calibrated on a specimen. "
                "This target is a requirement, not a tested operating point."))
            continue

        if name == "payload":
            out.append(TargetVerdict(
                name, value, unit, UNVERIFIED,
                "`grip.grip_envelope` exists but an absolute payload figure is "
                "deliberately not shipped: its own docstring records every size "
                "reporting `holding`, including a 30 mm bar in a 24 mm gap, "
                "because `payload_capacity` answers 'does this contact slip', "
                "not 'did the gripper close'. Compare two of your own designs "
                "instead."))
            continue

        if name == "sweep_angle":
            out.append(_sweep_verdict(value, reach))
            continue

        if name == "cycle_time":
            verdict = UNMODELLED if submerged else REACHABLE
            basis = (
                "Fill and vent timing is modelled -- tube resistance, the "
                "choked-flow limit, gas compressibility and the chamber's own "
                "compliance from the solved geometry. Read it to compare two "
                "chambers: the compliance underneath it comes from a tier "
                "measured at 0.09-0.13 of closed form under pressure."
            )
            if submerged:
                basis = ("Fill timing is modelled, but the part is not: a "
                         "submerged chamber pushes against water this tool does "
                         "not model, and a cycle time from it is the dry number.")
            out.append(TargetVerdict(name, value, unit, verdict, basis))
            continue

        if name == "tip_deflection":
            out.append(TargetVerdict(
                name, value, unit, UNVERIFIED if submerged else REACHABLE,
                "Deflection is the quantity this tool is built around, and the "
                "one with closed-form checks behind it. Both tiers use linear "
                "tetrahedra, which shear-lock in bending, so both approach the "
                "analytic answer from the stiff side -- read it for ranking "
                "designs rather than for certifying one."
                + ("" if not submerged else " In water it is also the dry "
                   "answer, since no fluid loading is applied.")))
            continue

        if name == "operating_pressure":
            out.append(TargetVerdict(
                name, value, unit, REACHABLE,
                "Pressure is a boundary condition and any value can be applied. "
                "What degrades with it is the answer: Tier 1's pressure response "
                "is measured at 0.09-0.13 of closed form and is incoherent node "
                "to node, so use the accurate tier for a number you intend to "
                "quote."))
            continue

        if name == "reach":
            out.append(TargetVerdict(
                name, value, unit, REACHABLE,
                "A length is a geometry parameter, so it is reachable by "
                "construction. Whether the part still works at that length is "
                "what the other targets decide."))
            continue

        # cycle_count
        out.append(TargetVerdict(
            name, value, unit, UNMODELLED,
            "Fatigue life is not modelled. There is no damage model, no Mullins "
            "effect and no cyclic softening anywhere in this tool, so cycle "
            "count is a property it cannot see. `strain_margin` bounds the "
            "single-cycle peak, which is necessary and nowhere near sufficient."))

    return out


def environment_note(intent: Intent) -> str:
    """What this tool models about the stated environment."""
    return str(ENVIRONMENTS[intent.environment]["note"])


def fabrication_note(intent: Intent) -> str:
    return str(FABRICATION[intent.fabrication]["note"])


def starting_point(intent: Intent) -> Tuple[Optional[str], str]:
    """`(seed_name, explanation)` — where to start this morphology from.

    A seed when one fits, otherwise `None` and a sentence saying what has to be
    authored. Returning `None` honestly beats returning the nearest seed: a
    swimmer handed a gripper would be edited into shape by someone who assumed
    the tool had understood them.
    """
    spec = MORPHOLOGIES[intent.morphology]
    seed = spec.get("seed")
    if seed:
        return str(seed), (
            f"Starting from the `{seed}` seed, which is {spec['summary']}. It is "
            "a normal feature tree -- every parameter is editable and nothing "
            "about it is frozen.")
    if spec.get("library"):
        return None, (
            f"No seed for this, but `{spec['library']}` builds it directly. Add "
            "it from the toolbar and edit its parameters.")
    return None, (
        f"Nothing in the library builds {intent.morphology} ({spec['summary']}), "
        "so it is authored from primitives -- sketch, revolve, loft, sweep, then "
        "boolean and blend. The kernel handles it; there is simply no shortcut.")


def summary(intent: Intent) -> Dict[str, object]:
    """Everything this stage can say about an intent, in one payload."""
    verdicts = feasibility(intent)
    seed, how = starting_point(intent)
    return {
        "morphology": intent.morphology,
        "environment": intent.environment,
        "fabrication": intent.fabrication,
        "tether": intent.tether,
        "seed": seed,
        "startingPoint": how,
        "environmentModelled": bool(ENVIRONMENTS[intent.environment]["modelled"]),
        "environmentNote": environment_note(intent),
        "fabricationNote": fabrication_note(intent),
        "targets": [
            {"target": v.target, "value": v.value, "unit": v.unit,
             "verdict": v.verdict, "basis": v.basis, "answerable": v.answerable}
            for v in verdicts
        ],
        "answerable": sum(1 for v in verdicts if v.answerable),
        "stated": len(verdicts),
        "stiffnessCeiling": float(TIER1_STIFFNESS_CEILING),
    }
