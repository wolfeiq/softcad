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

import hashlib
import html as _html
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class TierEnvelope:
    """What a solver tier is known to be worth, as data rather than prose."""
    name: str
    #: Measured fraction of the closed-form answer, `(low, high)`.
    #:
    #: This is a *deflection* fraction under **bending**, and it is
    #: mode-dependent. Tier 2's section rotation was measured against
    #: `F L^2 / 2EI` on the same cantilever and reaches 0.707 and 0.736 where
    #: the deflection reaches 0.693 and 0.725 — the same shortfall within ~1
    #: point, so a bend angle inherits this number. But against the Lame
    #: thick-wall sphere, pressurised rather than bent, the tier reaches
    #: **0.955**. Linear tets cannot bend and fake it by shearing; membrane and
    #: volumetric action gives that failure nothing to bite on.
    #:
    #: So there is no single correction factor. A part deforming by both — a
    #: pressurised bellows bending because one side extends more — sits
    #: somewhere between, and this project has not resolved where.
    # None means no established numerical accuracy band. It must not be
    # represented by 1.0, which would claim exactness in rendered reports.
    fraction_of_closed_form: Optional[Tuple[float, float]]
    #: What that fraction was measured against.
    basis: str
    #: Limits that travel with any number this tier produces.
    caveats: Tuple[str, ...]
    #: Whether a solver runs in this tier's path.
    #:
    #: `False` for the envelopes that exist so an analysis with no solve still
    #: has to name a band -- geometry read straight off the field, or a law
    #: fitted to measured data. They belong in `TIER_ENVELOPES` because
    #: `Report.__post_init__` refuses a tier that is not there, and that refusal
    #: is what stops an analysis shipping with no stated envelope at all.
    #:
    #: It is a field rather than a name check because `test_roadmap_honesty`
    #: asks which tiers ROADMAP's capability table must carry, and that table is
    #: about solver accuracy. It used to exclude `"geometry"` by name; adding
    #: `"fit"` broke it, and a hardcoded exclusion list would break again on the
    #: next one. A tier that knows what it is cannot be forgotten about.
    solver: bool = True

    def summary(self) -> str:
        if self.fraction_of_closed_form is None:
            return f"{self.name}: no established accuracy band; {self.basis}"
        low, high = self.fraction_of_closed_form
        band = f"{low:.3f}" if low == high else f"{low:.2f}-{high:.2f}"
        return f"{self.name}: {band} of closed form, against {self.basis}"

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "summary": self.summary(),
            "low": self.fraction_of_closed_form[0] if self.fraction_of_closed_form is not None else None,
            "high": self.fraction_of_closed_form[1] if self.fraction_of_closed_form is not None else None,
            "basis": self.basis,
            "caveats": list(self.caveats),
        }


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
            "characterised on near-cubic tet cells only: the same cantilever "
            "reads 0.517 at cell elongation 2.15, 0.409 at 3.34 and 0.210 at "
            "6.67, so an elongated mesh falls outside this band entirely",
        ),
    ),
    "tier2": TierEnvelope(
        name="Tier 2 (hyperelastic, linear tets)",
        # Bending only. Measured against the Lame thick-wall sphere — a
        # pressurised part, so membrane and volumetric rather than bending —
        # the same tier reaches **0.955** at 3720 elements. Linear tets cannot
        # bend and fake it by shearing; under pressure that failure has no
        # purchase. So this fraction is mode-dependent and quoting it for a
        # pressurised part understates the tier by about 30%.
        #
        # This band was 0.71-0.75 and contained none of its own measurements.
        # The two deflections behind it are 0.693 and 0.725 — the low end sat
        # *above* the lower one, and nothing measured ever reached 0.75. The
        # cited rotations, 0.707 and 0.736, do not reach 0.71 either. Widened
        # to the measured spread in `sim.tier2.PART_ACCURACY`: 0.583 on a
        # stubby 80mm beam up to 0.725 on a slender 100mm one, both at the
        # `quality_ratio` the tier cannot be run without. The application
        # solves at `TIER2_ELEMENTS = 500`, which is the coarse end.
        fraction_of_closed_form=(0.58, 0.73),
        basis=(
            "the analytic cantilever (bending), across parts: 0.583 stubby to "
            "0.725 slender; 0.955 against Lame under pressure"
        ),
        caveats=(
            "part-dependent within the band: the same solver at the same "
            "settings reads 0.693 on a slender 100mm beam and 0.621 on a "
            "stubby 80mm one, so section aspect moves the answer as much as "
            "mesh refinement does",
            "the application solves at target_elements=500, the coarse end of "
            "this band, not the refinement the band's top came from",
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
    # Not a solver tier. Added so an analysis that reports pure geometry —
    # a volume, a wall thickness, an undercut fraction — still has to name an
    # envelope, rather than `tier` becoming optional and "no report without a
    # stated envelope" quietly ceasing to hold for a whole class of results.
    "rod": TierEnvelope(
        name="Rod mode (Cosserat, 1D)",
        # `test_rod_matches_analytic_cantilever_deflection` asserts the tip
        # within 0.2 of the analytic cantilever at 25 nodes, so the band is
        # what that test permits rather than a figure anyone typed. Wider than
        # Tier 2's, and on the right side of 1.0 rather than under it: a rod
        # carries bending in a handful of elements instead of faking it by
        # shearing linear tets, so it does not share their systematic
        # under-prediction. Its error is iteration count instead, which is a
        # dial rather than a property of the discretisation.
        fraction_of_closed_form=(0.80, 1.20),
        basis="the analytic cantilever at 25 nodes, tip deflection",
        caveats=(
            "TWIST IS NOT MODELLED. Capturing it needs a per-node material "
            "frame. A part meant to twist should use a 3D tier rather than get "
            "a rod result that silently ignores its primary mode",
            "one bending direction: inertia is computed about a single axis, so "
            "a section that bends differently in two planes is not represented",
            "the cross-section is averaged along the length and assumed roughly "
            "rigid — a bellows that balloons or a chamber that bulges is exactly "
            "the behaviour this reduction discards",
            "straight, axis-aligned centrelines only; the reduction takes an "
            "explicit axis and does not find a curved one",
            "NOT the fast tier despite the premise: the reduction trades "
            "element count for iteration count, and the iterations scale with "
            "the SQUARE of the node count. Measured about 200 s for a 120 mm "
            "tentacle at 25 nodes against 50-100 ms for a Tier 1 preview",
            "accuracy tracks iteration count rather than converging to a fixed "
            "error: measured on a 41-node analytic cantilever, 80 iterations "
            "gave 1.85x the true deflection, 300 gave 1.05x and 900 gave 0.99x. "
            "An under-iterated rod reads as a softer material, not as an error",
        ),
    ),
    #: A hyperelastic law fitted to measured test data. No solver in the path
    #: and no geometry either, so neither `tier1` nor `geometry` describes it:
    #: a fit shipped under `tier1` told the reader its result was 0.36-0.56 of
    #: closed form against an analytic cantilever, with caveats about substep
    #: counts and stair-stepped boundaries, for a least-squares solve whose
    #: measured residual was 1e-16.
    #:
    #: The band is 1.0 because a fit has no fixed accuracy to quote: how well
    #: the law reproduces the data is `relative_residual`, reported per fit
    #: alongside the coefficients. What the band cannot capture — and what the
    #: caveats carry instead — is that reproducing a curve is not the same as
    #: measuring a material.
    "fit": TierEnvelope(
        name="Fitted law (no solve)",
        fraction_of_closed_form=(1.0, 1.0),
        basis="the fitted law replayed against the data it was fitted to, "
              "reported per fit as `relative residual` rather than as a band",
        caveats=(
            "a good residual says the curve is reproduced, NOT that the "
            "coefficients are determined — at 2% measurement noise a Yeoh fit "
            "reproduced its data to 3% with C20 44% wrong, because the "
            "higher-order terms are nearly collinear over a finite stretch range",
            "a law reproduces the modes it was fitted to far better than the "
            "ones it was not: uniaxial-only Yeoh reproduces uniaxial to 1.7% "
            "and equibiaxial to 16.2%, and a pressurised chamber wall is "
            "equibiaxial",
            "the Ogden search has local minima the residual does not "
            "distinguish — eleven distinct minima on clean data all sat inside "
            "the residual threshold carrying wrong coefficients",
            "fitted coefficients describe one physical batch of one material, "
            "not the material; nothing here tracks which batch",
        ),
        solver=False,
    ),
    "geometry": TierEnvelope(
        name="Geometry (no solve)",
        # Exact in the continuum; the error is discretisation, not modelling.
        fraction_of_closed_form=(1.0, 1.0),
        basis="the field evaluated directly, with no solver in the path",
        caveats=(
            "sampled on a grid, so a measured volume carries the marching-cubes "
            "error of that resolution — a filleted square matched its closed "
            "form to 1e-5 at 64 segments and 0.995 at 4",
            "the meshed body is the nominal body to 0.5% at resolution 16 and "
            "2.0% at 12, verified by summed tet volume against the analytic one",
            "says nothing about whether the part works, only about what shape "
            "it is",
        ),
        solver=False,
    ),
    "mass_sampling": TierEnvelope(
        name="Mass properties (sampled estimates)",
        fraction_of_closed_form=None,
        basis="partial-cell field integration with sampled material density; no independent integration-error bound",
        caveats=(
            "Grid-to-grid changes are observed sensitivity, not total uncertainty; agreement can miss the same feature twice.",
            "Supported authored bounds enclose the geometry domain but do not establish that its thin features are resolved.",
            "Partial-cell field values need not be metric distances; volume, mass and centre estimates can err in either direction.",
            "Physical validation and material-density uncertainty remain unknown.",
        ),
        solver=False,
    ),
    "hydrostatic": TierEnvelope(
        name="Hydrostatic (closed form)",
        # Exact, and unlike `geometry` there is not even a grid: `rho*g*h` is
        # evaluated once from three stated numbers. The error is in the inputs,
        # not in the arithmetic.
        fraction_of_closed_form=(1.0, 1.0),
        basis="rho*g*h evaluated directly, with no mesh and no solver in the path",
        caveats=(
            "takes the water's density as constant with depth, which drifts by "
            "P/K -- a tenth of a percent at about 225 m in fresh water, and "
            "reported as untrustworthy below that depth rather than quietly",
            "the densities are datasheet values, and the 2.7% between fresh "
            "and sea water is larger than several effects this project reports",
            "says what pressure the surroundings apply, never whether the part "
            "survives it: that is a shell-buckling question needing a measured "
            "modulus this project does not have",
        ),
        solver=False,
    ),
}

#: Cell elongation above which `TIER_ENVELOPES["tier1"]` stops describing the
#: solve, so a number taken from it is uncharacterised rather than bounded.
#:
#: Measured on Ecoflex cantilevers, each with a plateau verified over load and
#: a mesh verified to be the drawn part:
#:
#:      elongation 1.63 -> 0.500      elongation 6.01 -> 0.237
#:      elongation 2.15 -> 0.517      elongation 6.67 -> 0.210
#:      elongation 3.34 -> 0.409
#:
#: The band this module publishes is 0.36-0.56. It brackets the first three
#: and excludes the last two by 40%, and the mechanism is in
#: `sim.tetmesh.CELL_ELONGATION_WARN` — `min_cells` floors the thin axes,
#: which is necessary, and stretches the cells whenever the long axis is
#: coarse.
#:
#: Duplicated from `sim.tetmesh` rather than imported: this module deliberately
#: depends on nothing in `sim`, so that a report cannot be made to disagree
#: with itself by a change to the solver. A test pins the two equal.
CHARACTERISED_CELL_ELONGATION = 4.0

#: `sim.pneumatic.VENTED_FRACTION` — the fraction of starting gauge pressure a
#: chamber must fall to before it counts as vented. An RC decay reaches ambient
#: asymptotically and never arrives, so a "time to fully vent" is infinite and
#: any finite number quoted for it is a threshold pretending to be a
#: measurement. Stating which threshold is therefore part of the number.
#:
#: `sim.pneumatic.MAX_COMPLIANCE_SPREAD` — how flat the secant slopes must be
#: before `dV/dP` counts as a property of the chamber rather than an average
#: over a stiffening curve.
#:
#: Both duplicated rather than imported, for the reason above: this module
#: depends on nothing in `sim` so that a report cannot be made to disagree with
#: itself by a change to the solver. Tests pin each pair equal.
VENTED_FRACTION = 0.05
MAX_COMPLIANCE_SPREAD = 0.05


def elongation_note(elongation: float) -> Optional[str]:
    """The note a report must carry when its mesh is outside the envelope.

    `None` when the mesh is inside it, so a caller can append unconditionally
    without deciding anything. Returning a sentence rather than a bool because
    the number belongs in the document: a reader who sees "outside the
    envelope" and not "by how much, and which way" cannot act on it.
    """
    if elongation <= CHARACTERISED_CELL_ELONGATION:
        return None
    return (
        f"The solve mesh has cells {elongation:.2f}x longer than they are "
        f"thin, past the {CHARACTERISED_CELL_ELONGATION} this tier was "
        "characterised to. The accuracy band quoted above does not apply "
        "here: measured on a cantilever, the same part reads 0.409 of closed "
        "form at elongation 3.34 and 0.210 at 6.67, so a number from an "
        "elongated mesh is uncharacterised rather than merely less accurate. "
        "Raise the solve resolution until the cells are nearer cubic."
    )


def sweep_elongation_note(elongations) -> Optional[str]:
    """The note a *sweep* must carry, which is not the one a solve carries.

    A sweep reports a log-log slope, and this project's stated reason for
    trusting one is that a systematic factor cancels out of a ratio. That is
    true of a factor which is **constant across the sweep**. Cell elongation
    is not: changing the swept parameter changes the part's proportions, so
    the cells stretch differently at every sample and the error varies along
    the very axis being fitted.

    Measured on a 60 x 10 x t cantilever over t = 6, 8, 10, 12:

        resolution 12   elongation 3.35 -> 2.00   exponent **-2.629**
        resolution  5   elongation 8.03 -> 4.80   exponent **-1.941**

    A 26% shift in the reported exponent. The cancellation argument does not
    rescue a sweep whose cells are outside the characterised range, and
    saying "an exponent is robust to the tier's systematic error" without
    that qualification was wrong.

    `None` when every sample is inside the range, so a caller appends
    unconditionally.
    """
    values = [float(e) for e in elongations]
    if not values:
        return None
    worst = max(values)
    if worst <= CHARACTERISED_CELL_ELONGATION:
        return None
    return (
        f"The mesh cells reach {worst:.2f}x longer than they are thin across "
        f"this sweep (range {min(values):.2f} to {worst:.2f}), past the "
        f"{CHARACTERISED_CELL_ELONGATION} this tier was characterised to. An "
        "exponent normally survives the tier's systematic error because a "
        "constant factor cancels from a log-log slope — but elongation is not "
        "constant here, it changes with the parameter being swept, so it does "
        "not cancel. Measured on a cantilever, the same thickness sweep "
        "reports -2.629 on near-cubic cells and -1.941 on stretched ones, a "
        "26% shift. Raise the resolution until the cells are nearer cubic."
    )


#: Mirror of `sim.sweep.EXPONENT_RESOLVED_SHIFT`, so a report can state the
#: bar it applied without this module importing `sim`. A test pins them equal.
EXPONENT_RESOLVED_SHIFT = 0.10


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
    #: Where in the part this number came from, when that is knowable.
    #:
    #: Peak *location* and peak *magnitude* have very different standing in
    #: this project: the location of a strain concentration is stable across
    #: meshes while its magnitude is a single element's value and usually is
    #: not. Carrying the location as a field rather than folding it into
    #: `basis` prose lets a reader see the trustworthy half separately from
    #: the untrustworthy one.
    location: Optional[Tuple[float, float, float]] = None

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

    def to_dict(self) -> Dict[str, object]:
        """Wire form, with the validation already applied.

        Constructing a `Quantity` is what enforces "no number without a
        basis", so serialising an existing one carries that guarantee to the
        client for free. The frontend must never build one of these itself —
        the adapters below are functions precisely so a caller cannot pick
        the flattering `trustworthy` flag.
        """
        return {
            "name": self.name,
            "value": float(self.value),
            "unit": self.unit,
            "basis": self.basis,
            "trustworthy": self.trustworthy,
            "uncertainty": (float(self.uncertainty)
                            if self.uncertainty is not None else None),
            "location": list(self.location) if self.location is not None else None,
            "qualified": self.qualified,
            "mark": self.mark,
            "rendered": self.rendered_value(),
        }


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
    #: `(caption, svg)` pairs, rendered by `to_html`. SVG fragments are
    #: emitted verbatim — see `line_chart`, which is the only supported
    #: producer. Markdown output ignores them.
    figures: List[tuple] = field(default_factory=list)
    #: Authored input identity, not calibration/batch history or qualification.
    provenance: Dict[str, str] = field(default_factory=dict)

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


    def to_html(self) -> str:
        """The same report as a self-contained HTML page.

        No dependency and no external files — a browser prints it to PDF,
        which is why there is no PDF writer here.

        **Every guard `to_markdown` carries has to survive the format
        change**, and HTML adds a way to lose a quantity that markdown does
        not have: an unescaped `<` opens a tag, and a browser then swallows
        everything up to the next `>`. A quantity whose basis mentions
        "strain < 0.05" would silently disappear from the table — not
        corrupt, *absent*, which is precisely the laundering this module
        exists to prevent, arriving through the renderer instead of through
        the caller. Every field is escaped.
        """
        def esc(text) -> str:
            return _html.escape(str(text), quote=True)

        rows = [
            "<!doctype html>",
            '<html lang="en"><head><meta charset="utf-8">',
            f"<title>{esc(self.title)}</title>",
            "<style>",
            "body{font:14px/1.5 system-ui,sans-serif;max-width:52rem;",
            "margin:2rem auto;padding:0 1rem;color:#111}",
            "table{border-collapse:collapse;width:100%;margin:1rem 0}",
            "th,td{border:1px solid #ccc;padding:.4rem .6rem;text-align:left;",
            "vertical-align:top}",
            "th{background:#f4f4f4}",
            ".unverified{background:#fff4f4}",
            ".mark{color:#a00;font-weight:700;white-space:nowrap}",
            ".banner{border-left:4px solid #a00;background:#fff4f4;",
            "padding:.75rem 1rem;margin:1rem 0}",
            "figure{margin:1.5rem 0}",
            "</style></head><body>",
            f"<h1>{esc(self.title)}</h1>",
        ]

        if not self.certifiable:
            rows += [
                '<div class="banner">',
                "<strong>This report is not certifiable.</strong><br>",
                f"{len(self.unqualified)} of {len(self.quantities)} quantities "
                "were not verified. They are marked in the results table and "
                "listed below. Do not quote them without repeating the "
                "qualification attached to each.",
                "</div>",
            ]

        envelope = self.envelope
        envelope_lead = (f"Calculated with <strong>{esc(envelope.name)}</strong>: "
                         if envelope.fraction_of_closed_form is None else
                         f"Solved with <strong>{esc(envelope.name)}</strong>, measured at ")
        rows += [
            "<h2>Accuracy envelope</h2>",
            f"<p>{envelope_lead}{esc(envelope.summary().split(': ', 1)[1])}.</p>",
            "<p>Every number below inherits these limits:</p><ul>",
        ]
        rows += [f"<li>{esc(c)}</li>" for c in envelope.caveats]
        rows.append("</ul>")

        for heading, mapping in (("Input revision", self.provenance),
                                 ("Geometry", self.geometry),
                                 ("Material", self.material)):
            if mapping:
                rows.append(f"<h2>{heading}</h2><ul>")
                rows += [f"<li><strong>{esc(k)}</strong>: {esc(v)}</li>"
                         for k, v in mapping.items()]
                rows.append("</ul>")

        if self.loads:
            rows.append("<h2>Loads</h2><ul>")
            rows += [f"<li>{esc(load)}</li>" for load in self.loads]
            rows.append("</ul>")

        rows += [
            "<h2>Results</h2>",
            "<table><thead><tr><th>quantity</th><th>value</th><th>unit</th>",
            "<th>basis</th></tr></thead><tbody>",
        ]
        for q in self.quantities:
            css = "" if q.qualified else ' class="unverified"'
            mark = "" if q.qualified else f' <span class="mark">{esc(q.mark)}</span>'
            rows.append(
                f"<tr{css}><td>{esc(q.name)}</td>"
                f"<td>{esc(q.rendered_value())}{mark}</td>"
                f"<td>{esc(q.unit)}</td><td>{esc(q.basis)}</td></tr>"
            )
        rows.append("</tbody></table>")

        if self.unqualified:
            rows.append("<h2>Unverified quantities</h2><ul>")
            for q in self.unqualified:
                state = ("checked and failed" if q.trustworthy is False
                         else "never checked")
                rows.append(f"<li><strong>{esc(q.name)}</strong> — "
                            f"{esc(state)}. {esc(q.basis)}</li>")
            rows.append("</ul>")

        if self.figures:
            rows.append("<h2>Figures</h2>")
            for caption, svg in self.figures:
                rows.append(f"<figure>{svg}"
                            f"<figcaption>{esc(caption)}</figcaption></figure>")

        if self.notes:
            rows.append("<h2>Notes</h2><ul>")
            rows += [f"<li>{esc(n)}</li>" for n in self.notes]
            rows.append("</ul>")

        rows.append("</body></html>")
        return "\n".join(rows)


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

        envelope = self.envelope
        envelope_lead = (f"Calculated with **{envelope.name}**: "
                         if envelope.fraction_of_closed_form is None else
                         f"Solved with **{envelope.name}**, measured at ")
        lines += [
            "## Accuracy envelope",
            "",
            f"{envelope_lead}{envelope.summary().split(': ', 1)[1]}.",
            "",
            "Every number below inherits these limits:",
            "",
        ]
        lines += [f"* {c}" for c in self.envelope.caveats]
        lines.append("")

        if self.provenance:
            lines += ["## Input revision", ""]
            lines += [f"* **{k}**: {v}" for k, v in self.provenance.items()]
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


def line_chart(xs, ys, caption: str = "", width: int = 480, height: int = 220,
               x_label: str = "", y_label: str = "", overlay=None,
               overlay_label: str = "", log_axes: bool = False) -> str:
    """A minimal inline SVG line chart, with no plotting dependency.

    Deliberately small. A report needs to show that a sweep settled or that
    a fit follows its data; it does not need a plotting library, and adding
    one to draw four lines would be the largest dependency in the project.

    `overlay` draws a second series on the **same axes and the same scale**,
    dashed. Shared scale is the whole point and not a detail: a sweep's second
    trace is the same quantity at a different mesh resolution, and the gap
    between the two *is* its noise floor. Normalising each to its own range
    would draw two curves that agree beautifully whatever the disagreement
    was — the identical mistake `compare_animated` avoids by giving every
    material one deflection scale.

    Returns an `<svg>` fragment for `Report.figures`. Axis values are escaped
    and **the series is clipped to the plot box**, so a stray point cannot
    draw over the labels and hide them. The clip is a real `<clipPath>`: this
    docstring claimed it for eight sessions while the SVG contained no such
    element, which is the shape of failure this module was written against —
    a guard that exists in prose and not in the output.

    The clip id is derived from the data, so two charts in one exported page
    cannot collide on it. A shared id would silently apply the first chart's
    box to the second.

    `log_axes` plots log10 of both axes, with the ticks still labelled in the
    original units. Use it whenever the reported quantity is a **log-log
    slope**, which is the only thing a parameter sweep reports. On a linear
    axis a *constant relative* disagreement between the two resolutions is
    drawn proportional to the response: measured on a `x**-2.5` sweep over
    8..22, a flat 2% offset renders as a 0.30 px gap at the small end and 3.70
    px at the large one — the picture says the noise floor grows with the
    response, and it does not. Under `log_axes` the same 2% is one constant
    gap everywhere, because that is what it is, and it is the space the
    exponent was fitted in.

    Ignored, rather than raising, when any value is non-positive: a log axis
    cannot show a zero or a sign change, and refusing the chart outright would
    lose a picture that is merely imperfect.
    """
    import numpy as np

    xs = np.asarray(list(xs), dtype=float)
    ys = np.asarray(list(ys), dtype=float)
    if xs.shape != ys.shape:
        raise ValueError(f"xs and ys must match in length, got {xs.shape} and {ys.shape}")
    if len(xs) < 2:
        raise ValueError("a chart needs at least two points")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise ValueError("a chart cannot plot non-finite values")

    second = None
    if overlay is not None:
        second = np.asarray(list(overlay), dtype=float)
        if second.shape != xs.shape:
            raise ValueError(
                f"overlay must match xs in length, got {second.shape} and "
                f"{xs.shape}. A second trace sampled at different points is "
                "not the same measurement and cannot share these axes."
            )
        if not np.all(np.isfinite(second)):
            raise ValueError("a chart cannot plot non-finite values")

    # Applied after validation and before any scaling, so every range, gap
    # and clip below is computed in the space actually drawn.
    positive = bool(np.all(xs > 0) and np.all(ys > 0)
                    and (second is None or np.all(second > 0)))
    logged = bool(log_axes and positive)
    if logged:
        xs = np.log10(xs)
        ys = np.log10(ys)
        if second is not None:
            second = np.log10(second)

    pad_l, pad_b, pad_t, pad_r = 52, 34, 12, 12
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    x_lo, x_hi = float(xs.min()), float(xs.max())
    # Range over BOTH series, so the vertical distance between them is the
    # real difference rather than an artefact of two independent normalisations.
    all_y = ys if second is None else np.concatenate([ys, second])
    y_lo, y_hi = float(all_y.min()), float(all_y.max())
    # Ticks carry the original units whatever space the drawing happened in;
    # a reader should never have to exponentiate an axis label by hand.
    def axis_name(label):
        return f"{label} (log)" if (logged and label) else label

    def tick(value):
        return f"{10 ** value:.4g}" if logged else f"{value:.4g}"
    x_span = (x_hi - x_lo) or 1.0
    y_span = (y_hi - y_lo) or abs(y_hi) or 1.0

    def place(x, y):
        px = pad_l + (x - x_lo) / x_span * plot_w
        py = pad_t + plot_h - (y - y_lo) / y_span * plot_h
        return f"{px:.2f},{py:.2f}"

    points = " ".join(place(x, y) for x, y in zip(xs, ys))
    overlay_points = ("" if second is None
                      else " ".join(place(x, y) for x, y in zip(xs, second)))
    dots = "".join(
        f'<circle cx="{pad_l + (x - x_lo) / x_span * plot_w:.2f}" '
        f'cy="{pad_t + plot_h - (y - y_lo) / y_span * plot_h:.2f}" r="2.5" '
        'fill="#0b6"/>'
        for x, y in zip(xs, ys)
    )

    def esc(text):
        return _html.escape(str(text), quote=True)

    overlay_line = ("" if second is None else
                    f'<polyline points="{overlay_points}" fill="none" '
                    'stroke="#c60" stroke-width="1.5" stroke-dasharray="5 3"/>')
    legend = ""
    if second is not None and overlay_label:
        legend = (
            f'<line x1="{pad_l + 8}" y1="{pad_t + 10}" x2="{pad_l + 28}" '
            f'y2="{pad_t + 10}" stroke="#c60" stroke-width="1.5" '
            'stroke-dasharray="5 3"/>'
            f'<text x="{pad_l + 33}" y="{pad_t + 13}" font-size="10" '
            f'fill="#c60">{esc(overlay_label)}</text>'
        )

    # Keyed on the drawn geometry, which is what the clip box depends on.
    # Two charts collide here exactly when they plot to identical coordinates
    # at identical dimensions — and then their clip boxes are identical too,
    # so sharing one is correct rather than merely tolerable. Note that this
    # happens for genuinely different data: the y axis autoscales, so
    # `[1,2,3]` and `[5,6,7]` draw the same line. The axis labels are what
    # distinguish them, and those sit outside the clip.
    clip_id = "plot-" + hashlib.sha1(
        f"{width}x{height}|{points}|{overlay_points}".encode("utf-8")
    ).hexdigest()[:10]
    # Inflated by the marker radius plus the stroke, not clipped to the box
    # itself. A point at x_lo lands exactly on the left edge, so an exact clip
    # would slice every endpoint dot and the outer half of the line in half —
    # a clip added to prevent one cosmetic defect introducing another. Three
    # pixels still leaves the y-axis labels clear: they end at pad_l - 6.
    clip_pad = 3.0

    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{esc(caption)}" '
        'xmlns="http://www.w3.org/2000/svg">'
        f'<defs><clipPath id="{clip_id}">'
        f'<rect x="{pad_l - clip_pad}" y="{pad_t - clip_pad}" '
        f'width="{plot_w + 2 * clip_pad}" height="{plot_h + 2 * clip_pad}"/>'
        '</clipPath></defs>'
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
        'fill="#fff" stroke="#ccc"/>'
        f'<g clip-path="url(#{clip_id})">'
        f'<polyline points="{points}" fill="none" stroke="#0b6" '
        'stroke-width="2"/>'
        f'{overlay_line}'
        f'{dots}'
        '</g>'
        f'{legend}'
        f'<text x="{pad_l}" y="{height - 10}" font-size="11">{esc(tick(x_lo))}</text>'
        f'<text x="{pad_l + plot_w}" y="{height - 10}" font-size="11" '
        f'text-anchor="end">{esc(tick(x_hi))}</text>'
        f'<text x="{pad_l - 6}" y="{pad_t + 10}" font-size="11" '
        f'text-anchor="end">{esc(tick(y_hi))}</text>'
        f'<text x="{pad_l - 6}" y="{pad_t + plot_h}" font-size="11" '
        f'text-anchor="end">{esc(tick(y_lo))}</text>'
        f'<text x="{pad_l + plot_w / 2}" y="{height - 10}" font-size="11" '
        f'text-anchor="middle">{esc(axis_name(x_label))}</text>'
        f'<text x="14" y="{pad_t + plot_h / 2}" font-size="11" '
        f'text-anchor="middle" transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">'
        f'{esc(axis_name(y_label))}</text>'
        "</svg>"
    )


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
            name="peak strain location",
            value=float(np.linalg.norm(report.location)),
            unit="mm from origin",
            basis=("rest-configuration centroid of the peak element; the "
                   "location holds across mesh resolutions where the "
                   "magnitude does not"),
            trustworthy=True,
            # The coordinates as data rather than as prose in `basis`. That
            # is what this field was added for: a consumer that wants to draw
            # a marker in the viewport cannot parse a sentence, and the
            # scalar above is a distance from the origin, which is not a
            # position.
            location=(float(x), float(y), float(z)),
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


def vent_quantities(report) -> List[Quantity]:
    """Quantities from a `sim.pneumatic.VentReport`.

    Kept separate from `fill_quantities` because the two halves of a cycle
    are limited by different things and a reader who merges them draws the
    wrong conclusion about what to change. A fill is usually source-limited,
    so the tube barely matters; a vent has no pump at all and is
    resistance-limited, so the tube is the whole story.
    """
    return [
        Quantity(
            name="vent time",
            value=float(report.vent_time),
            unit="s",
            basis=(f"blowdown to {VENTED_FRACTION:.0%} of the starting "
                   f"{report.starting_gauge_pressure / 1000:.1f} kPa gauge; "
                   "resistance-limited, no pump term. A decay reaches ambient "
                   "asymptotically, so a threshold is a choice and this is it"),
            trustworthy=bool(report.trustworthy),
        ),
        Quantity(
            name="air released",
            value=float(report.air_released),
            unit="m^3 free air",
            basis="isothermal ideal gas at ambient",
            trustworthy=True,
        ),
    ]


def compliance_quantities(report) -> List[Quantity]:
    """Quantities from a `sim.pneumatic.ComplianceReport`.

    `dV/dP` is only a property of the chamber where the response is linear,
    so `linear` is what marks it — not whether the solves converged. A slope
    that grows with pressure is geometric stiffening, and its mean belongs to
    no pressure in particular.
    """
    sampled = ", ".join(f"{p:g}" for p in report.pressures)
    return [
        Quantity(
            name="chamber compliance dV/dP",
            value=float(report.compliance),
            unit="m^3/Pa",
            basis=(f"secant slopes at {sampled} kPa gauge, spread "
                   f"{report.spread:.1%} against a {MAX_COMPLIANCE_SPREAD:.0%} "
                   "plateau limit; a rigid chamber would be 0 and would "
                   "under-predict fill time"),
            trustworthy=bool(report.linear),
        ),
        Quantity(
            name="cavity volume at rest",
            value=float(report.reference_volume),
            unit="mm^3",
            basis="enclosed volume of the cavity shell at zero gauge pressure",
            trustworthy=True,
        ),
    ]


def _ratio_basis(failed, untrusted) -> str:
    """The ratio's basis, carrying the reason when there is one.

    `Report.to_markdown` renders an Unverified entry as name, state and
    basis — nothing else. So a row marked untrustworthy whose basis still
    argues for the mesh cancelling systematic error exports as an argument
    FOR the number, under a banner telling the reader not to quote it without
    the qualification attached. The qualification has to be in this string or
    it does not reach the page.

    This project has paid for the same mistake once already: `fit.py` and
    `_resolve_materials` both carry a `failure_reason` because a failure was
    being reported with an assumed cause — "quoting a number plainly inside
    the limit it was said to exceed".
    """
    basis = ("one shared mesh and one Poisson ratio, so the tier's systematic "
             "error is common to both solves and cancels in the ratio; "
             "anchored on the softest material")
    if not failed:
        return basis
    reasons = "; ".join(
        f"`{name}` {untrusted[name] or 'failed its own fit checks'}"
        for name in failed)
    return (basis + ". NOT a ratio to that material: " + reasons +
            ". A law that does not follow the data it was fitted to makes "
            "every ratio in the set a comparison against a curve nothing "
            "measured, including the rows for the materials that did pass")


def comparison_quantities(report, *, untrusted) -> List[Quantity]:
    """Quantities from a `sim.compare.Comparison`.

    `untrusted` maps the name of each material that failed its own fit checks
    to the reason it failed. **Required and keyword-only**, with no default,
    because a default is the mechanism by which this fact fails to arrive:
    omit it and the ratio goes back to `trustworthy=True` silently, which is
    bit-for-bit the defect this argument was added to close. This module
    states the invariant at the top — the adapters are functions "precisely so
    a caller cannot pick the flattering `trustworthy` flag" — and an optional
    argument lets a caller pick it by leaving it out. Pass `{}` to claim there
    are none; that is a claim, not an omission.

    It has to be passed in at all because of a decision `store.py` made on
    purpose: a fitted law's trust mark rides ALONGSIDE the
    `Material` rather than on it, because `Material` is a frozen dataclass
    that a preset shares, and a law which carried its own trust flag would be
    indistinguishable from a good one downstream. `Comparison` holds
    `Material` objects, so the fact cannot be recovered here — it is computed
    where the materials are resolved and must travel with them.

    `store.py` wrote down this exact failure before it happened: "it goes
    into a comparison, the comparison marks its ratio trustworthy, and the
    analysis reports itself certifiable, for a law that failed the checks
    meant to stop exactly that." Two of those three were fixed by gating the
    message-level `certifiable`. This is the third.

    The ratios are the point, and they are why this can be quantitative where
    an absolute deflection cannot. Every material solves on **one shared
    mesh** at one Poisson ratio, so the tier's systematic error — 0.36-0.56 of
    closed form for Tier 1 — is very nearly common to all of them and divides
    out of the ratio. What survives is the modulus difference, which is the
    thing being asked about.

    Absolute deflections are reported too, marked `trustworthy=False`: they
    are the same numbers the ratio is built from, and hiding them would leave
    a reader unable to see how large the deformation was. A ratio between two
    parts that both barely moved is not the same evidence as one between two
    that moved visibly.
    """
    results = list(report.results)
    if not results:
        return []
    # Which members of THIS comparison failed. The intersection does real
    # work: it is what names them in the basis below. An earlier version
    # tested membership only to derive a boolean, which was equivalent to
    # `bool(untrusted)` on every reachable input and so decided nothing.
    failed = [r.material.name for r in results if r.material.name in untrusted]
    softest = max(r.max_displacement for r in results)

    quantities: List[Quantity] = []
    for r in results:
        quantities.append(Quantity(
            name=f"{r.material.name} peak deflection",
            value=float(r.max_displacement),
            unit="mm",
            basis=("single-node peak on a shared mesh; the tier under-predicts "
                   "absolutely, so read the ratio rather than this number"),
            trustworthy=False,
        ))
    for r in results:
        if r.max_displacement <= 0:
            continue
        quantities.append(Quantity(
            name=f"{r.material.name} vs softest",
            value=float(softest / r.max_displacement),
            unit="x less deflection",
            basis=_ratio_basis(failed, untrusted),
            # Two conditions, and they fail differently. Convergence: a ratio
            # built on a run that stopped early is a ratio to an unfinished
            # number. Trust: a ratio against a law that does not follow the
            # data it was fitted to is not a ratio to that material at all,
            # and it is worse here than for the absolute deflections beside
            # it — those are already marked unverified, while the ratio is
            # the row this analysis calls "the result, not the millimetres".
            trustworthy=all(x.converged for x in results) and not failed,
        ))
    return quantities


def load_sensitivity_quantities(gradients, contributions, report, response_name: str) -> List[Quantity]:
    """Quantities from `tier2.load_gradient`.

    One per load, in the order the loads were authored. The `basis` says what
    kind of derivative it is, because that is what decides whether the number
    can be used: it is exact for the model that was solved, and the model
    treats pressure as a DEAD load. A follower pressure would add a term this
    does not have, and a reader who assumes otherwise will over-trust the
    number on a part that deforms far enough to turn its own loaded face.

    `trustworthy` keys on the adjoint's own evidence rather than on the solve
    finishing. The identity this rests on holds at equilibrium; handed a state
    that is merely the last iterate, the gradient is a confident number about
    a configuration the part is not in.
    """
    trustworthy = bool(report.trustworthy and report.at_equilibrium)
    basis = (
        f"adjoint derivative of {response_name} at the retained Tier 2 solve, "
        f"exact for the model solved (dead loads on the rest mesh, no follower "
        f"pressure term). Linear solve reached {report.linear_residual:.2g} in "
        f"{report.iterations} CG iterations. It is the derivative of THIS "
        f"mesh's answer and carries this mesh's discretisation error, which for "
        f"a derivative is larger than for the deflection itself — measured on a "
        f"12x12x40 beam across three resolutions, peak deflection moved 1.7% "
        f"between the two finest meshes while its derivative moved 4.9%. Run a "
        f"convergence study before treating the magnitude as settled"
    )
    if not report.at_equilibrium:
        basis += (f"; the state handed in is NOT at equilibrium "
                  f"(residual {report.residual_norm:.4g} against a load scale of "
                  f"{report.load_scale:.4g}), so the identity does not attach to it")

    built: List[Quantity] = []
    for value, contribution in zip(gradients, contributions):
        built.append(Quantity(
            name=f"d({response_name})/d({contribution.parameter}) — {contribution.label}",
            value=float(value),
            unit=f"mm per {contribution.unit}",
            basis=basis,
            trustworthy=trustworthy,
        ))
    return built


#: How many of the strongest elements a fraction-sensitivity report names
#: individually. The field is per-element and a part has thousands of them, so
#: the readout is a RANKING plus its concentration, not one row per element.
#: Slice 2 adds the per-element colour field this cannot show.
FRACTION_TOP_N = 5

#: The head of the ranking whose weight `concentration` measures. A tenth is a
#: round number and nothing derives it; it is reported as a ratio against what
#: a FLAT field would put in the same head, so the arbitrary choice cancels out
#: of the thing a reader actually reads and a flat field reads exactly 1.0 at
#: any element count.
FRACTION_HEAD_SHARE = 0.1


def fraction_sensitivity_quantities(gradients, centroids, report,
                                    response_name: str) -> List[Quantity]:
    """Quantities from `tier2.fraction_gradient`.

    A ranking and its concentration, NOT one row per element: the gradient is
    per-element and a real part has thousands, so a per-element readout is the
    viewport field of slice 2 rather than a quantity list.

    `concentration` is the load-bearing number. A fraction sensitivity is only
    actionable if it is concentrated — if every element matters equally there
    is no "where to put material" to answer, and a designer should be told
    that rather than handed a ranking whose top entry is barely above its
    median. It is reported against the flat-field baseline so the arbitrary
    choice of head size cancels exactly at any element count: 1.0x means "no
    answer here", and the beam in
    `tests/test_fraction_sensitivity.py` reads 3.29x -- its strongest 38 of 384
    elements carry 32.5% of the total |gradient| against the 9.9% a flat field
    would put in the same head.

    Magnitudes carry the amplification #88 measured — a Tier 2 derivative
    moved 2.9x as far as the primal between the two finest meshes #88 ran —
    so `basis` says to read the ranking rather than the numbers, and each
    named element carries its CENTROID, which is the half of the answer that
    survives a mesh change.
    """
    values = np.asarray(gradients, dtype=float)
    magnitude = np.abs(values)
    order = np.argsort(-magnitude)
    total = float(magnitude.sum())
    head = max(1, int(round(len(values) * FRACTION_HEAD_SHARE)))
    share = float(magnitude[order[:head]].sum()) / total if total > 0.0 else 0.0
    # Divide by the share the head ACTUALLY is, not by the nominal 0.1.
    # `head` is `max(1, round(0.1n))`, so the two agree only when 0.1n is a
    # whole number: dividing by the literal made a flat field read 0.9896 on
    # the 384-element reference beam and 1.43 on a 7-element one. The first
    # test written for this used n=20 -- a multiple of ten, the single case
    # where the bug is invisible.
    baseline = head / len(values)
    concentration = share / baseline if baseline > 0.0 else 0.0

    trustworthy = bool(report.trustworthy and report.at_equilibrium)
    basis = (
        f"adjoint derivative of {response_name} with respect to a per-element "
        f"material fraction, at the retained Tier 2 solve, from ONE linear "
        f"solve covering all {len(values)} elements — it reached "
        f"{report.linear_residual:.2g} in {report.iterations} CG iterations. "
        f"The fraction is a dimensionless multiplier on an element's elastic "
        f"energy, 1.0 everywhere in the solve this reads; it is not a wall "
        f"thickness and not a mass density. READ THE RANKING, NOT THE "
        f"MAGNITUDES: a derivative at this tier carries several times the "
        f"discretisation error of the deflection it differentiates — measured "
        f"on a beam, between its two finest meshes the peak deflection moved "
        f"1.7% while its derivative moved 4.9%"
    )
    if not report.at_equilibrium:
        basis += (f"; the state handed in is NOT at equilibrium (residual "
                  f"{report.residual_norm:.4g} against a load scale of "
                  f"{report.load_scale:.4g}), so the identity does not attach to it")

    built: List[Quantity] = [
        Quantity(
            name="sensitivity concentration (top "
                 f"{FRACTION_HEAD_SHARE:.0%} of elements)",
            value=float(concentration),
            unit="x a flat field",
            basis=(f"the strongest {head} of {len(values)} elements carry "
                   f"{share:.1%} of the total |gradient|, against the "
                   f"{baseline:.1%} a flat field would give. Near 1.0 "
                   f"there is no 'where to put material' to answer and the "
                   f"ranking below is noise; well above it, the ranking is the "
                   f"result. This is a property of the field, not of the solve, "
                   f"and does not depend on the adjoint being trustworthy"),
            trustworthy=trustworthy,
        ),
        Quantity(
            name=f"elements where more material reduces {response_name}",
            value=float((values < 0.0).sum()),
            unit=f"of {len(values)} elements",
            basis=("a NEGATIVE gradient means adding material there reduces the "
                   "response. This is not automatically all of them: the response "
                   "is one node's deflection rather than whole-part compliance, "
                   "and stiffening one region can push that node further — "
                   "measured on the reference beam, 383 of 384 are negative and "
                   "the one positive entry is about 5700x smaller than the strongest"),
            trustworthy=trustworthy,
        ),
    ]
    for rank, index in enumerate(order[:FRACTION_TOP_N], start=1):
        index = int(index)
        centroid = centroids[index] if centroids is not None else None
        built.append(Quantity(
            name=f"#{rank}: d({response_name})/d(fraction), element {index}",
            value=float(values[index]),
            unit="mm per unit fraction",
            basis=basis,
            trustworthy=trustworthy,
            location=(tuple(float(c) for c in centroid)
                      if centroid is not None else None),
        ))
    return built


def sweep_quantities(report) -> List[Quantity]:
    """Quantities from a `sim.sweep.SweepResult`."""
    shift = float(getattr(report, "exponent_shift", float("nan")))
    resolved = bool(getattr(report, "exponent_resolved", False))
    if np.isfinite(shift):
        detail = (f"the second mesh resolution fits "
                  f"{float(report.exponent_alternate):+.3f} against "
                  f"{float(report.exponent):+.3f}, a {shift:.1%} shift")
    else:
        detail = "no second resolution was run, so the slope's own spread is unmeasured"
    return [
        Quantity(
            name=f"{report.parameter} exponent",
            value=float(report.exponent),
            unit="log-log slope",
            # Two conditions, because they check different things: the span
            # test says the trend beats the noise in the *responses*, and the
            # shift test says the two meshes agree on the *slope*. A sweep can
            # pass the first and fail the second — measured at 8.3% on a
            # cantilever whose cells were inside the characterised range the
            # whole time.
            basis=("power-law fit across the sweep; trustworthy only if the "
                   "trend spans 5x the discretisation noise floor and the two "
                   f"mesh resolutions agree on the slope to "
                   f"{EXPONENT_RESOLVED_SHIFT:.0%} — " + detail +
                   ". That agreement is a lower bound on the error, not an "
                   "estimate of it: two coarse meshes can agree and both be "
                   "wrong. Measured on a cantilever, resolutions 8 and 10 "
                   "agreed to 7.1% while sitting 19% from the closed-form "
                   "exponent"),
            trustworthy=bool(report.trustworthy) and resolved,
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
