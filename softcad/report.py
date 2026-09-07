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
    fraction_of_closed_form: Tuple[float, float]
    #: What that fraction was measured against.
    basis: str
    #: Limits that travel with any number this tier produces.
    caveats: Tuple[str, ...]

    def summary(self) -> str:
        low, high = self.fraction_of_closed_form
        band = f"{low:.3f}" if low == high else f"{low:.2f}-{high:.2f}"
        return f"{self.name}: {band} of closed form, against {self.basis}"

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "summary": self.summary(),
            "low": self.fraction_of_closed_form[0],
            "high": self.fraction_of_closed_form[1],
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
        fraction_of_closed_form=(0.71, 0.75),
        basis="the analytic cantilever (bending; 0.955 against Lame under pressure)",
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
    # Not a solver tier. Added so an analysis that reports pure geometry —
    # a volume, a wall thickness, an undercut fraction — still has to name an
    # envelope, rather than `tier` becoming optional and "no report without a
    # stated envelope" quietly ceasing to hold for a whole class of results.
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
        rows += [
            "<h2>Accuracy envelope</h2>",
            f"<p>Solved with <strong>{esc(envelope.name)}</strong>, measured at "
            f"{esc(envelope.summary().split(': ', 1)[1])}.</p>",
            "<p>Every number below inherits these limits:</p><ul>",
        ]
        rows += [f"<li>{esc(c)}</li>" for c in envelope.caveats]
        rows.append("</ul>")

        for heading, mapping in (("Geometry", self.geometry),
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


def line_chart(xs, ys, caption: str = "", width: int = 480, height: int = 220,
               x_label: str = "", y_label: str = "") -> str:
    """A minimal inline SVG line chart, with no plotting dependency.

    Deliberately small. A report needs to show that a sweep settled or that
    a fit follows its data; it does not need a plotting library, and adding
    one to draw four lines would be the largest dependency in the project.

    Returns an `<svg>` fragment for `Report.figures`. **Axis values are
    escaped and the series is clipped to the plot box**, so a stray point
    cannot draw over the labels and hide them.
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

    pad_l, pad_b, pad_t, pad_r = 52, 34, 12, 12
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    x_lo, x_hi = float(xs.min()), float(xs.max())
    y_lo, y_hi = float(ys.min()), float(ys.max())
    x_span = (x_hi - x_lo) or 1.0
    y_span = (y_hi - y_lo) or abs(y_hi) or 1.0

    def place(x, y):
        px = pad_l + (x - x_lo) / x_span * plot_w
        py = pad_t + plot_h - (y - y_lo) / y_span * plot_h
        return f"{px:.2f},{py:.2f}"

    points = " ".join(place(x, y) for x, y in zip(xs, ys))
    dots = "".join(
        f'<circle cx="{pad_l + (x - x_lo) / x_span * plot_w:.2f}" '
        f'cy="{pad_t + plot_h - (y - y_lo) / y_span * plot_h:.2f}" r="2.5" '
        'fill="#0b6"/>'
        for x, y in zip(xs, ys)
    )

    def esc(text):
        return _html.escape(str(text), quote=True)

    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{esc(caption)}" '
        'xmlns="http://www.w3.org/2000/svg">'
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
        'fill="#fff" stroke="#ccc"/>'
        f'<polyline points="{points}" fill="none" stroke="#0b6" '
        'stroke-width="2"/>'
        f'{dots}'
        f'<text x="{pad_l}" y="{height - 10}" font-size="11">{esc(f"{x_lo:.4g}")}</text>'
        f'<text x="{pad_l + plot_w}" y="{height - 10}" font-size="11" '
        f'text-anchor="end">{esc(f"{x_hi:.4g}")}</text>'
        f'<text x="{pad_l - 6}" y="{pad_t + 10}" font-size="11" '
        f'text-anchor="end">{esc(f"{y_hi:.4g}")}</text>'
        f'<text x="{pad_l - 6}" y="{pad_t + plot_h}" font-size="11" '
        f'text-anchor="end">{esc(f"{y_lo:.4g}")}</text>'
        f'<text x="{pad_l + plot_w / 2}" y="{height - 10}" font-size="11" '
        f'text-anchor="middle">{esc(x_label)}</text>'
        f'<text x="14" y="{pad_t + plot_h / 2}" font-size="11" '
        f'text-anchor="middle" transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">'
        f'{esc(y_label)}</text>'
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


def comparison_quantities(report) -> List[Quantity]:
    """Quantities from a `sim.compare.Comparison`.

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
            basis=("one shared mesh and one Poisson ratio, so the tier's "
                   "systematic error is common to both solves and cancels in "
                   "the ratio; anchored on the softest material"),
            # Only if every solve in the comparison converged: a ratio built
            # on a run that stopped early is a ratio to an unfinished number.
            trustworthy=all(x.converged for x in results),
        ))
    return quantities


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
