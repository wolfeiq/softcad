"""An engineering report that cannot quote a number without its envelope.

This is the feature most likely to undo the rest of the project. Every
module here has spent effort attaching limits to numbers — `trustworthy`,
`magnitude_trustworthy`, `well_determined`, `noise_limited`, `converged` —
and a report is precisely where those get stripped off. A value copied into
a clean document with a title above it and a unit beside it reads as a
result, and nothing in the document remembers that its noise floor was never
measured.

So the guards here are documentary rather than numerical, and they are the
point of the module:

* A `Quantity` **requires a `basis`** — how the number was obtained and what
  bounds it. There is no way to add a bare value.
* `trustworthy=None` means *nobody checked*, and it renders as unchecked
  rather than as fine. Unknown is not a pass.
* Every unqualified quantity is marked **on its own line**, not only in a
  footnote, because a table skimmed for numbers is read line by line.
* `certifiable` is False unless every quantity was explicitly verified.

**The accuracy envelope was prose until now.** Tier 1's 0.36-0.56 band lived
in three different docstrings and the roadmap; nothing could cite it
programmatically, which is the same failure this project keeps writing
guards against — a limit that exists only in text gets used past anyway.
`TIER_ENVELOPES` makes it data, and a report cannot be built for a tier that
has no entry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class TierEnvelope:
    """What a solver tier is known to be worth, as data rather than prose."""
    name: str
    #: Measured fraction of the closed-form answer, `(low, high)`.
    fraction_of_closed_form: Tuple[float, float]
    #: What that fraction was measured against.
    basis: str
    #: Limits that travel with any number this tier produces.
    caveats: Tuple[str, ...]

    def summary(self) -> str:
        low, high = self.fraction_of_closed_form
        band = f"{low:.3f}" if low == high else f"{low:.2f}-{high:.2f}"
        return f"{self.name}: {band} of closed form, against {self.basis}"


#: The project's measured accuracy envelope, keyed by the tier identifiers
#: the solvers already use. Sourced from the measurements in WORKLOG, not
#: from intent.
TIER_ENVELOPES: Dict[str, TierEnvelope] = {
    "tier1": TierEnvelope(
        name="Tier 1 (XPBD)",
        fraction_of_closed_form=(0.36, 0.56),
        basis="the analytic cantilever",
        caveats=(
            "Poisson ratio capped at 0.45 for conditioning; real silicone is ~0.499",
            "Young's modulus above ~1 MPa is refused (TIER1_STIFFNESS_CEILING)",
            "equilibrium depends on substep count; the 'accurate' preset sits "
            "1.1% from its own timestep-converged limit",
            "stair-stepped boundary, so it converges at first order against a "
            "geometric error refinement cannot remove",
            "peak strain magnitude does not converge (6.8% at resolution 12); "
            "peak location and load-scaling do",
        ),
    ),
    "tier2": TierEnvelope(
        name="Tier 2 (hyperelastic, linear tets)",
        fraction_of_closed_form=(0.71, 0.75),
        basis="the analytic cantilever",
        caveats=(
            "volumetric locking at nu -> 0.5; the fitted-material closed loop "
            "shuts to 18-28% here against 2.6% with quadratic elements",
            "linear tets cannot bend a thin wall: about two elements through "
            "thickness is not enough to represent bending at all",
            "conforming meshes have no mirror symmetry (95.3% of nodes unpaired), "
            "so symmetry-sensitive results carry a large floor",
        ),
    ),
    "tier2_p2": TierEnvelope(
        name="Tier 2 quadratic (P2 tets)",
        fraction_of_closed_form=(0.873, 0.873),
        basis="the analytic cantilever at 768 elements",
        caveats=(
            "approaches from below and converges upward, as a displacement "
            "element must",
            "about ten nodes per element: coarsen the mesh when raising the "
            "order rather than paying for both",
            "a seed part on a conforming mesh cost 175 CPU-minutes; treat as "
            "batch, not interactive",
        ),
    ),
}

#: Marker put beside any quantity that was not verified. Deliberately ugly
#: and deliberately inline: a reader skimming a table for numbers reads line
#: by line, and a footnote does not travel with a copied row.
UNVERIFIED_MARK = "**[UNVERIFIED]**"
UNCHECKED_MARK = "**[NOT CHECKED]**"


@dataclass
class Quantity:
    """One reported number, with the thing that makes it reportable.

    `basis` is required and must say something. It is the sentence a reader
    needs in order to know what the number is worth — "against the analytic
    cantilever", "peak of a single element, not mesh-converged", "assumes a
    rigid chamber". A number without one is not a result, it is a float.
    """
    name: str
    value: float
    unit: str
    basis: str
    #: True verified, False verified-and-failed, None nobody checked.
    #: None is *not* treated as acceptable — see `qualified`.
    trustworthy: Optional[bool] = None
    #: Absolute uncertainty in the same unit, if one was measured.
    uncertainty: Optional[float] = None

    def __post_init__(self):
        if not self.basis or not self.basis.strip():
            raise ValueError(
                f"quantity {self.name!r} has no basis. Every number in a report "
                "must carry how it was obtained and what bounds it; a bare value "
                "in a titled table reads as a result and nothing downstream "
                "remembers that it was never checked."
            )
        if not np.isfinite(self.value):
            raise ValueError(
                f"quantity {self.name!r} is {self.value}, which is not a "
                "reportable number"
            )

    @property
    def qualified(self) -> bool:
        """Whether this may be presented without a mark.

        Only an explicit True passes. `None` means nobody checked, and an
        unchecked number is not a verified one — the same reasoning that
        makes an unmeasured noise floor not a small one.
        """
        return self.trustworthy is True

    @property
    def mark(self) -> str:
        if self.trustworthy is True:
            return ""
        return UNVERIFIED_MARK if self.trustworthy is False else UNCHECKED_MARK

    def rendered_value(self) -> str:
        """Value and uncertainty, at enough precision to be read back.

        `%.6g` rather than a fixed decimal count: a fixed format prints
        0.000 for a small strain and 12000.000 for a volume, and the first
        of those silently destroys the number.
        """
        text = f"{self.value:.6g}"
        if self.uncertainty is not None and np.isfinite(self.uncertainty):
            text += f" ± {self.uncertainty:.3g}"
        return text


@dataclass
class Report:
    """Geometry, material, loads, results, and the envelope they sit in."""
    title: str
    tier: str
    quantities: List[Quantity] = field(default_factory=list)
    geometry: Dict[str, str] = field(default_factory=dict)
    material: Dict[str, str] = field(default_factory=dict)
    loads: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.tier not in TIER_ENVELOPES:
            raise ValueError(
                f"unknown tier {self.tier!r}; a report has to state the accuracy "
                f"envelope its numbers came from, and there is no measured "
                f"envelope for that one. Known: {sorted(TIER_ENVELOPES)}"
            )

    @property
    def envelope(self) -> TierEnvelope:
        return TIER_ENVELOPES[self.tier]

    @property
    def unqualified(self) -> List[Quantity]:
        return [q for q in self.quantities if not q.qualified]

    @property
    def certifiable(self) -> bool:
        """Whether every number here was explicitly verified.

        False for an empty report too: a report with nothing in it has
        verified nothing, and returning True on a vacuous `all()` would make
        the emptiest possible document the most certifiable one.
        """
        return bool(self.quantities) and not self.unqualified

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", ""]

        if not self.certifiable:
            lines += [
                "> **This report is not certifiable.**",
                ">",
                f"> {len(self.unqualified)} of {len(self.quantities)} quantities "
                "were not verified. They are marked in the results table and "
                "listed below. Do not quote them without repeating the "
                "qualification attached to each.",
                "",
            ]

        lines += [
            "## Accuracy envelope",
            "",
            f"Solved with **{self.envelope.name}**, measured at "
            f"{self.envelope.summary().split(': ', 1)[1]}.",
            "",
            "Every number below inherits these limits:",
            "",
        ]
        lines += [f"* {c}" for c in self.envelope.caveats]
        lines.append("")

        if self.geometry:
            lines += ["## Geometry", ""]
            lines += [f"* **{k}**: {v}" for k, v in self.geometry.items()]
            lines.append("")

        if self.material:
            lines += ["## Material", ""]
            lines += [f"* **{k}**: {v}" for k, v in self.material.items()]
            lines.append("")

        if self.loads:
            lines += ["## Loads", ""]
            lines += [f"* {load}" for load in self.loads]
            lines.append("")

        lines += ["## Results", "",
                  "| quantity | value | unit | basis |",
                  "|---|---|---|---|"]
        for q in self.quantities:
            mark = f" {q.mark}" if q.mark else ""
            lines.append(
                f"| {q.name} | {q.rendered_value()}{mark} | {q.unit} | {q.basis} |"
            )
        lines.append("")

        if self.unqualified:
            lines += ["## Unverified quantities", ""]
            for q in self.unqualified:
                state = ("checked and failed" if q.trustworthy is False
                         else "never checked")
                lines.append(f"* **{q.name}** — {state}. {q.basis}")
            lines.append("")

        if self.notes:
            lines += ["## Notes", ""] + [f"* {n}" for n in self.notes] + [""]

        return "\n".join(lines)


# --- adapters, so the flags the solvers already computed actually travel ---
#
# Written as functions rather than left to the caller on purpose. A caller
# building a Quantity by hand chooses `trustworthy` themselves, and the
# tempting choice is the flattering one; taking it from the source object
# means the report changes when the measurement does.

def strain_quantities(report, unit: str = "strain") -> List[Quantity]:
    """Quantities from a `sim.strain.StrainReport`.

    The peak's *magnitude* and its *location* get different flags, because
    they were measured to be worth different things: on Tier 1 the location
    is verified against bending theory and the magnitude does not converge.
    """
    x, y, z = report.location
    return [
        Quantity(
            name="peak principal strain",
            value=float(report.peak),
            unit=unit,
            basis=("largest principal engineering strain, single element; "
                   "magnitude requires a second mesh resolution to be believed"),
            trustworthy=bool(report.magnitude_trustworthy),
        ),
        Quantity(
            name="peak strain location (x, y, z)",
            value=float(np.linalg.norm(report.location)),
            unit="mm from origin",
            basis=(f"rest-configuration centroid ({x:.2f}, {y:.2f}, {z:.2f}) of "
                   "the peak element; location verified against bending theory"),
            trustworthy=True,
        ),
        Quantity(
            name="strain concentration factor",
            value=float(report.concentration_factor),
            unit="peak / p95",
            basis=("how much of the peak rests on how little of the part; "
                   "above 3 the answer is set by a handful of elements"),
            trustworthy=not bool(report.localised),
        ),
    ]


def fill_quantities(report) -> List[Quantity]:
    """Quantities from a `sim.pneumatic.FillReport`."""
    low, high = report.bounds
    return [
        Quantity(
            name="fill time (lower bound)",
            value=float(low),
            unit="s",
            basis=(f"limited by {report.dominant}; the two bottlenecks are not "
                   f"independent, so the true time is between {low:.4g} and "
                   f"{high:.4g} s"),
            trustworthy=bool(report.trustworthy),
        ),
        Quantity(
            name="air required",
            value=float(report.air_required),
            unit="m^3 free air",
            basis="isothermal ideal gas at ambient",
            trustworthy=True,
        ),
    ]


def sweep_quantities(report) -> List[Quantity]:
    """Quantities from a `sim.sweep.SweepResult`."""
    return [
        Quantity(
            name=f"{report.parameter} exponent",
            value=float(report.exponent),
            unit="log-log slope",
            basis=("power-law fit across the sweep; trustworthy only if the "
                   "trend spans 5x the discretisation noise floor"),
            trustworthy=bool(report.trustworthy),
        ),
    ]


def inverse_quantities(report) -> List[Quantity]:
    """Quantities from a `sim.inverse.InverseResult`."""
    uncertainty = report.uncertainty
    return [
        Quantity(
            name=f"{report.parameter} for target {report.target:.4g}",
            value=float(report.value),
            unit="",
            basis=(f"bisection, {report.evaluations} evaluations, achieved "
                   f"{report.achieved:.4g}; error is a discretisation bias "
                   "rather than scatter"),
            trustworthy=bool(report.trustworthy),
            uncertainty=float(uncertainty) if np.isfinite(uncertainty) else None,
        ),
    ]
