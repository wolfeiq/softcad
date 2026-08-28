"""Measuring how far something bent, by fitting an arc rather than reading a tip.

Tip displacement is the obvious way to quantify curl and the worst available
one. It samples the deformation at exactly one point — the point furthest
from the support, where every upstream error has accumulated and where mesh
asymmetry is largest. Measured on this project, a PneuNet's curl signal came
out at 0.056mm against a mesh-noise floor of 0.065mm: unmeasurable, not
because the bending was absent but because the estimator threw away all but
one node of the evidence.

Fitting a circle to the whole deformed centreline uses every node instead. A
uniformly loaded beam bends into very nearly a circular arc, so the fit has a
real physical basis rather than being smoothing for its own sake, and the
residual reports honestly on how arc-like the deformation actually was.

What comes back is **curvature**, which is the quantity that matters for an
actuator anyway: a PneuNet is specced by the angle it sweeps, and angle is
curvature times length. Tip deflection conflates bending with stretching,
and a pressurised finger does both.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np


#: Bend depth over point scatter below which a fitted radius means nothing.
#: See `ArcFit.is_arc_like` for the measured table behind the value.
MIN_SIGNAL_TO_NOISE = 8.0

#: How far a curl must stand above the symmetric control's own reading.
#:
#: The control's true curvature is exactly zero, so whatever it reports is
#: bias. At 2x the control, half the answer could be artifact; at 8x, an
#: eighth — the same bound `MIN_SIGNAL_TO_NOISE` puts on centreline scatter,
#: for the same reason.
#:
#: Reachable now: a mirror-symmetric cell split solved with an
#: order-independent projection puts the control at machine zero, so the
#: ratio is unbounded rather than marginal. Before that it was 0.86 on the
#: finger this was built for — the signal was *below* its own floor.
MIN_FLOOR_RATIO = 8.0

#: Largest share of a flip-pair's answer that may be common-mode bias.
#:
#: A part and its mirror carry `+true + bias` and `-true + bias`, so half
#: their difference is the curl and half their sum is whatever bias they
#: share. If the sum is an eighth of the difference, an eighth of the answer
#: is unexplained — the same bound `MIN_FLOOR_RATIO` puts on the control and
#: `MIN_SIGNAL_TO_NOISE` on the scatter, for the same reason.
#:
#: Above 1.0 the two solves are more alike than opposite, which does not mean
#: a large bias — it means they are not a flip pair at all, and the usual
#: cause is a mirror that was never applied.
MAX_COMMON_MODE = 0.125


@dataclass
class ArcFit:
    """A circle fitted to a deformed centreline."""

    radius: float               # mm; inf for a straight line
    curvature: float            # 1/mm, signed by `normal`
    centre: np.ndarray          # (2,) in the fitting plane's coordinates
    rms_residual: float         # mm, how far the points sit off the circle
    arc_length: float           # mm along the fitted arc
    sweep_angle: float          # radians subtended, = arc_length * curvature
    n_points: int
    sagitta: float = 0.0        # mm; how far the arc departs from its chord

    @property
    def signal_to_noise(self) -> float:
        """Bend depth over point scatter — whether there is anything to fit.

        The residual of a noisy arc fit is essentially the scatter in the
        points, so this ratio says how far the shape departs from straight
        compared with how uncertain each point is. It is computable from the
        fit alone, which is the useful part: no separate noise estimate is
        needed.
        """
        if not np.isfinite(self.sagitta):
            return 0.0
        return self.sagitta / max(self.rms_residual, 1e-12)

    @property
    def is_arc_like(self) -> bool:
        """Whether the fitted radius is worth believing.

        Two ways it is not. The shape may not be a circular arc at all, in
        which case the residual is an appreciable fraction of the radius and
        the reported radius has no referent. Or the bend may be too shallow
        to see through the scatter.

        The second is the one that matters here, and it is quantified.
        Measured on a 50mm centreline with 0.065mm of scatter — the mesh
        noise floor this project actually has:

            signal/noise   0.77   2.3   7.7    23    77
            curvature err  1106%  126%  10.8%  2.3%  0.6%

        So `MIN_SIGNAL_TO_NOISE = 8` buys roughly a 10% curvature figure, and
        below about 3 the answer is meaningless rather than merely imprecise.
        A PneuNet curl of 0.056mm against that 0.065mm floor sits at 0.86:
        arc fitting averages over 15 points and still cannot manufacture
        signal from under the noise.
        """
        return (
            np.isfinite(self.radius)
            and self.rms_residual < 0.05 * self.radius
            and self.signal_to_noise >= MIN_SIGNAL_TO_NOISE
        )


def fit_arc(points: np.ndarray, plane: str = "xz") -> ArcFit:
    """Fit a circle to `points` in the named coordinate plane.

    Uses the algebraic (Kasa) fit: the circle equation is linear in
    `(D, E, F)` for `x^2 + y^2 + Dx + Ey + F = 0`, so this is one least
    squares solve with no iteration and no starting guess to get wrong. It
    biases slightly toward smaller radii on short arcs — which is the safe
    direction here, since it under-reports curl rather than inventing it.

    A straight line is not a failure: it returns infinite radius and zero
    curvature, which is the correct answer for something that did not bend.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"expected (n, 3) points, got shape {points.shape}")
    if len(points) < 3:
        raise ValueError("a circle needs at least three points")

    axes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
    if plane not in axes:
        raise ValueError(f"plane must be one of {sorted(axes)}, got {plane!r}")
    i, j = axes[plane]
    u, v = points[:, i], points[:, j]

    span = float(np.hypot(u.max() - u.min(), v.max() - v.min()))

    # Straightness first, before the circle fit ever runs.
    #
    # Collinear points make the circle system rank-deficient, and `lstsq`
    # answers with a minimum-norm solution rather than failing — a perfectly
    # straight line came back as a circle of radius 15mm. The garbage radius
    # is the dangerous part: `curvature` happened to land on zero through the
    # sign term, so the fit looked correct while `radius` was meaningless.
    #
    # Perpendicular deviation from the best-fit line is the honest test, and
    # it converts straight to a radius rather than to an error: for a shallow
    # arc the sagitta `s` relates to span by `R ~ span^2 / (8 s)`, so a
    # deviation at the floor of double precision simply means a very large R.
    centred = np.column_stack([u - u.mean(), v - v.mean()])
    if span > 0:
        # smallest singular value is the RMS spread across the line
        deviation = float(np.linalg.svd(centred, compute_uv=False)[-1] / np.sqrt(len(points)))
    else:
        deviation = 0.0
    if span <= 0 or deviation <= 1e-12 * max(span, 1.0):
        return ArcFit(np.inf, 0.0, np.array([u.mean(), v.mean()]), 0.0, span, 0.0, len(points), 0.0)

    # x^2 + y^2 + Dx + Ey + F = 0  ->  [x y 1] . [D E F] = -(x^2 + y^2)
    A = np.column_stack([u, v, np.ones_like(u)])
    b = -(u ** 2 + v ** 2)
    (D, E, F), *_ = np.linalg.lstsq(A, b, rcond=None)

    cu, cv = -D / 2.0, -E / 2.0
    squared = cu ** 2 + cv ** 2 - F

    if squared <= 0 or not np.isfinite(squared):
        return ArcFit(np.inf, 0.0, np.array([cu, cv]), 0.0, span, 0.0, len(points), 0.0)

    radius = float(np.sqrt(squared))
    distances = np.hypot(u - cu, v - cv)
    residual = float(np.sqrt(np.mean((distances - radius) ** 2)))

    # Sign the curvature by which side of the chord the arc bulges, so that
    # flipping a cause flips the reported curvature — the invariance that
    # makes this usable as a curl measurement rather than a magnitude.
    start, end = points[0], points[-1]
    chord = np.array([end[i] - start[i], end[j] - start[j]])
    to_centre = np.array([cu - start[i], cv - start[j]])
    side = float(np.sign(chord[0] * to_centre[1] - chord[1] * to_centre[0]))
    curvature = side / radius if radius > 0 else 0.0

    chord_length = float(np.hypot(chord[0], chord[1]))
    # 2*asin(c/2R), clipped because a chord marginally over 2R is rounding
    half = np.clip(chord_length / (2.0 * radius), -1.0, 1.0)
    sweep = 2.0 * float(np.arcsin(half))
    arc_length = radius * sweep

    return ArcFit(
        radius=radius,
        curvature=curvature,
        centre=np.array([cu, cv]),
        rms_residual=residual,
        arc_length=arc_length,
        sweep_angle=sweep * side,
        n_points=len(points),
        # how far the arc departs from its own chord: the actual bend depth,
        # which is what has to stand clear of the scatter
        sagitta=float(radius * (1.0 - np.cos(0.5 * sweep))),
    )


def centreline(
    vertices: np.ndarray,
    displacement: Optional[np.ndarray] = None,
    axis: str = "x",
    bins: int = 12,
) -> np.ndarray:
    """Sample a part's centreline as `bins` averaged cross-sections.

    Averaging each slice rather than picking a representative node is the
    point: a cross-section's mean is insensitive to which particular nodes
    the mesher happened to place there, so mesh asymmetry — the thing that
    swamped tip-displacement curl measurements — largely cancels within each
    bin before the fit ever sees it.

    Empty bins are dropped rather than interpolated; a gap in the sampling is
    information, and filling it would invent centreline where the part has
    none (a chamber, say).
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    deformed = vertices if displacement is None else vertices + np.asarray(displacement)
    index = {"x": 0, "y": 1, "z": 2}[axis]

    coord = vertices[:, index]
    edges = np.linspace(coord.min(), coord.max(), bins + 1)
    out = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        # half-open except at the top, or the node sitting exactly at the
        # maximum falls out of every bin and the last cross-section is
        # silently dropped -- which on a cantilever is the tip, the one
        # slice a curl measurement can least afford to lose
        last = k == bins - 1
        in_bin = (coord >= lo) & (coord <= hi if last else coord < hi)
        if in_bin.any():
            out.append(deformed[in_bin].mean(axis=0))
    if len(out) < 3:
        raise ValueError(
            f"only {len(out)} non-empty bins along {axis}: too few to fit an arc. "
            "Reduce `bins` or check the part actually extends along this axis."
        )
    return np.array(out)


@dataclass
class CurlReport:
    """What a bending actuator is specced by."""

    sweep_degrees: float        # total angle the finger sweeps, signed
    curvature: float            # 1/mm, signed
    radius: float               # mm
    tip_deflection: float       # mm, perpendicular to the axis
    bias_ratio: float           # how much of the raw answer was discretisation
    trustworthy: bool           # arc fit clear of the scatter, and bias removed
    fit: "ArcFit" = None
    #: Curvature the symmetric control produced, whose true value is zero.
    #: `None` when no control was run — which is the case this project spent
    #: five sessions failing to notice.
    noise_floor: float = None
    #: Whether the solve behind this report reached rest. `None` when the
    #: caller did not pass it on — which is easy, because `solve_to_rest`
    #: returns it in a `SolveResult` a caller can simply not look at. Done
    #: exactly that in this project's own long-finger rig, and the tell was
    #: a peak deflection that grew 1.17x for a doubling of pressure.
    converged: bool = None
    #: `plateau_spread` measured over a load sweep. `None` for a single-load
    #: report, which cannot check the one property that separates a curl
    #: from an artifact: that it scales with the load. Three distinct
    #: estimator failures in this project passed every single-load check and
    #: were caught here, the last of them with S/N 34 and every other gate
    #: green — so a single load is never enough, and `__str__` says so
    #: rather than implying a sweep was run.
    plateau: float = None

    @property
    def measurable_at_this_load(self) -> bool:
        """Whether the curl is real *at the load it was solved at*, even if
        it does not scale.

        `trustworthy` requires the plateau, and the plateau requires the
        response to be proportional. A genuinely nonlinear actuator never
        is — and refusing it as "NOT MEASURABLE" confuses an artifact with
        physics.

        The distinction is evidential. An artifact shows up in the control
        (whose true curl is exactly zero) or in a flip pair's common mode
        (which the geometry cannot flip). Measured on a PneuNet on Tier 2:
        control **−1.5e-11**, common mode **exactly 0.0000** at every
        pressure, cavity sealed to 0.0000%, converged, S/N above 8 up to
        20 kPa — and `plateau_spread` 0.5562 all the same.

        That non-proportionality was then shown to be real rather than
        numerical: the solve obeys the **P/E scaling** a hyperelastic solid
        must, giving identical curvature to every digit for (10 kPa, 300 kPa
        modulus), (20, 600) and (5, 150). A conditioning or meshing artifact
        would not survive an 8x change of modulus untouched.

        So the honest report is that this finger's curl is measurable and
        **not proportional** — quote it at a stated pressure, never as a
        coefficient.
        The claim rests on artifact *evidence*, so a control that was never
        run cannot support it: `noise_floor` must be present and clean, not
        merely absent. Saying "the nonlinearity is the actuator's" with no
        control run would be exactly the overclaim this whole apparatus
        exists to prevent.
        """
        if self.converged is False:
            return False
        if not (self.fit is not None and self.fit.is_arc_like):
            return False
        if self.noise_floor is None:
            return False
        return self.floor_ratio >= MIN_FLOOR_RATIO

    @property
    def floor_ratio(self) -> float:
        """How far the measured curl stands above the control's own reading.

        `inf` when the control read exactly zero, which a mirror-symmetric
        mesh solved with an order-independent projection does reach.
        """
        if self.noise_floor is None:
            return float("nan")
        return abs(self.curvature) / abs(self.noise_floor) if self.noise_floor else float("inf")

    def __str__(self) -> str:
        if not self.trustworthy:
            if self.converged is False:
                return (
                    f"curl NOT MEASURABLE (sweep would read "
                    f"{self.sweep_degrees:+.2f}deg, but the solve never "
                    f"reached rest — the shape is still moving, so its "
                    f"curvature is a snapshot of a transient)"
                )
            if self.plateau is not None and self.plateau > MAX_PLATEAU_SPREAD:
                if self.measurable_at_this_load:
                    return (
                        f"{self.sweep_degrees:+.2f}deg sweep AT THIS LOAD "
                        f"(R={self.radius:.1f}mm) — real but NOT "
                        f"proportional: curvature spreads {self.plateau:.0%} "
                        f"across the load sweep, so quote it at a stated "
                        f"pressure and never as a coefficient. Every artifact "
                        f"check passed, so the nonlinearity is the actuator's, "
                        f"not the solver's."
                    )
                return (
                    f"curl NOT MEASURABLE (sweep would read "
                    f"{self.sweep_degrees:+.2f}deg with a clean fit, but the "
                    f"curvature spreads {self.plateau:.0%} across the load "
                    f"sweep — a curl that does not scale with the load is "
                    f"not a response to it)"
                )
            if (self.noise_floor is not None
                    and self.floor_ratio < MIN_FLOOR_RATIO):
                return (
                    f"curl NOT MEASURABLE (sweep would read "
                    f"{self.sweep_degrees:+.2f}deg, but the symmetric control "
                    f"reads {self.noise_floor:.2e} 1/mm and this is only "
                    f"{self.floor_ratio:.1f}x it)"
                )
            return (
                f"curl NOT MEASURABLE (sweep would read {self.sweep_degrees:+.2f}deg, "
                f"S/N {self.fit.signal_to_noise:.1f} < {MIN_SIGNAL_TO_NOISE})"
            )
        if self.noise_floor is None:
            floor = "control not run"
        elif self.floor_ratio > 1e4:
            # a control at machine zero gives a ratio with no useful digits;
            # printing eleven of them reads as garbage rather than as success
            floor = "control at zero"
        else:
            floor = f"{self.floor_ratio:.0f}x the control"
        sweep_note = ("plateau not checked" if self.plateau is None
                      else f"plateau {self.plateau:.0%}")
        rest_note = ("convergence not reported" if self.converged is None
                     else "at rest")
        return (
            f"{self.sweep_degrees:+.2f}deg sweep  (R={self.radius:.1f}mm, "
            f"tip {self.tip_deflection:+.3f}mm, bias was {self.bias_ratio:.1f}x, "
            f"{floor}, {sweep_note}, {rest_note})"
        )


def _plane_axes(axis: str, plane: str) -> tuple:
    """`(axial_index, transverse_index)` for a part running along `axis`
    measured in `plane`.

    Which of a plane's two coordinates is the length and which is the
    deflection depends on `axis`, not on the order of the letters in the
    plane's name. Assuming the first letter is the length is right for the
    common `axis="x", plane="xz"` and wrong for `axis="z", plane="xz"`, and
    the failure is silent: fitting the length against the deflection on a
    slender part is a nearly rank-deficient least squares that returns a
    confident, meaningless line.
    """
    axes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
    if plane not in axes:
        raise ValueError(f"plane must be one of {sorted(axes)}, got {plane!r}")
    index = {"x": 0, "y": 1, "z": 2}[axis]
    pair = axes[plane]
    if index not in pair:
        raise ValueError(
            f"axis {axis!r} does not lie in plane {plane!r}: a part's length "
            f"must be one of the plane's two coordinates, or there is no "
            f"deflection to measure"
        )
    return index, pair[0] if pair[1] == index else pair[1]


def _straightened(line: np.ndarray, axis: str, plane: str) -> np.ndarray:
    """`line` with its own departure from straight removed.

    The rest centreline of a part that is straight by construction is not
    straight once it is meshed: a stair-stepped grid puts a different set of
    nodes in each bin, so each cross-section's mean sits a little off. That
    wiggle is a property of the mesh, present at zero load, and it lands in
    the arc fit as curl.

    Measured on the PneuNet: the rest centreline alone, with **no solve at
    all**, fits an arc of curvature **9.3364e-04 1/mm** — against a total
    reading of 1.642e-03. Worse, it is *antisymmetric*: mirroring the part
    mirrors the mesh, so the wiggle flips sign exactly like real curl does
    and survives a flip-pair differential untouched. It was 58% of that
    differential, and it is why the load sweep found the answer barely
    changing when the pressure halved.

    A part whose rest centreline really is straight loses nothing here: the
    symmetric control's rest curvature is **exactly 0.0**, so the correction
    subtracts exactly zero.
    """
    i, j = _plane_axes(axis, plane)
    axial, transverse = line[:, i], line[:, j]
    slope, intercept = np.polyfit(axial, transverse, 1)
    residual = transverse - (slope * axial + intercept)
    out = line.copy()
    out[:, j] -= residual
    return out


def curl_report(vertices, displacement, bias=None, axis="x", plane="xz", bins=12,
                noise_floor=None, rest_corrected=True,
                plateau=None, converged=None) -> CurlReport:
    """Measure how far a bending actuator swept, from a solved displacement.

    Sweep angle rather than tip deflection, because that is the actuator's
    specification and the honest quantity: angle is curvature times length,
    while tip deflection conflates bending with stretching and a pressurised
    finger does both.

    `bias`, if given, is the discretisation artifact removed by
    `mirror.solve_mirror_averaged` — passed here only so the report can say
    how much of the raw answer it was. On the finger this was built for that
    ratio was **10.5**, meaning the number a caller would otherwise have
    trusted was 91% mesh chirality.

    `trustworthy` is false when the bend is too shallow to see through the
    scatter in the sampled centreline. A circle fit does not fail on a
    too-shallow arc — it returns a confident wrong radius, measured at 24x
    the true sagitta — so refusing is the only safe answer.

    `noise_floor` is the curvature a **symmetric control** produced — the
    same part, mesh and load with the asymmetry removed, whose true answer
    is exactly zero. Pass it. The standing practice this project arrived at
    the expensive way is to run the control *first*, because it does not
    merely pass or fail: it measures the floor, and no asymmetric result
    below that floor means anything.

    Two curl investigations ran to completion before anyone had that number.
    The control was reading **0.2431mm of tip deflection on a part that must
    have exactly zero by symmetry**, 37% of the peak deformation and larger
    than the curl being chased — so the answer was never in reach, and four
    attempts at thicker asymmetry, higher pressure, quadratic elements and a
    better estimator were all aimed at the wrong term.

    `MIN_FLOOR_RATIO` then refuses a curl that does not stand clear of it.
    Left `None` the check cannot run, and `__str__` says "control not run"
    rather than quietly implying one was.

    `rest_corrected` removes the meshed rest centreline's own departure from
    straight before fitting — see `_straightened`. It is on by default
    because leaving it off reports a curl the part has at **zero load**:
    measured at 9.3364e-04 1/mm on a PneuNet whose total reading was
    1.642e-03. Numbers recorded in this project before it existed include
    that artifact.
    """
    line = centreline(vertices, displacement, axis=axis, bins=bins)
    if rest_corrected:
        # Subtract the mesh's own rest wiggle, which is there at zero load
        # and flips sign with the part just as real curl does. See
        # `_straightened`. Pass `rest_corrected=False` only to reproduce a
        # measurement made before this existed.
        rest = centreline(vertices, None, axis=axis, bins=bins)
        line = line - (rest - _straightened(rest, axis, plane))
    fit = fit_arc(line, plane=plane)

    # Sweep from curvature times the part's FULL length, not from the fitted
    # chord.
    #
    # `centreline` averages each bin, so its first and last samples sit half
    # a bin inside the ends and the fitted chord spans only (bins-1)/bins of
    # the part. Reading the sweep off that chord under-reports it by about
    # 1/bins — measured at 26.35deg against a true 28.648deg with 12 bins,
    # an 8% shortfall that looks like a modelling result rather than a
    # sampling artifact.
    #
    # curvature * length is also the actuator's own specification, and it is
    # exact for a circular arc. It assumes the neutral axis does not stretch
    # much; a pressurised finger does extend, so read the sweep as the
    # bending part and `tip_deflection` alongside it.
    axis_index, perpendicular = _plane_axes(axis, plane)
    rest_length = float(vertices[:, axis_index].max() - vertices[:, axis_index].min())
    sweep = np.degrees(fit.curvature * rest_length)
    # `perpendicular` was hard-coded per plane, which reads the *axial*
    # displacement as the tip deflection whenever the part runs along the
    # plane's second coordinate — `axis="z", plane="xz"`, for one.
    tip = float(displacement[np.argmax(vertices[:, axis_index]), perpendicular])

    ratio = 0.0
    if bias is not None:
        signal = float(np.abs(displacement).max())
        ratio = float(np.abs(bias).max()) / max(signal, 1e-15)

    report = CurlReport(
        sweep_degrees=float(sweep),
        curvature=fit.curvature,
        radius=fit.radius,
        tip_deflection=tip,
        bias_ratio=ratio,
        trustworthy=bool(fit.is_arc_like),
        fit=fit,
        noise_floor=None if noise_floor is None else float(noise_floor),
        plateau=None if plateau is None else float(plateau),
        converged=None if converged is None else bool(converged),
    )
    # A bias, not noise: if the curl is only twice the control's reading,
    # up to half of it is artifact. Requiring MIN_FLOOR_RATIO bounds the
    # artifact's share the same way MIN_SIGNAL_TO_NOISE bounds the scatter's.
    if report.noise_floor is not None and report.floor_ratio < MIN_FLOOR_RATIO:
        report.trustworthy = False
    # A curl that does not scale with the load is not a curl. This cannot be
    # checked from one solve, so it is only enforced when a sweep was run --
    # and `__str__` names the omission when it was not.
    if report.plateau is not None and report.plateau > MAX_PLATEAU_SPREAD:
        report.trustworthy = False
    # A shape still in motion has a curvature, and it is the curvature of a
    # transient. `solve_to_rest` already knows; it just has to be passed on.
    if report.converged is False:
        report.trustworthy = False
    return report


@dataclass
class ActuatorCurve:
    """How a bending actuator responds across its pressure range."""

    pressures: np.ndarray            # kPa
    reports: list                    # CurlReport per pressure
    #: curvature per kPa at each pressure. Constant while the response is
    #: linear; falling means the actuator is stiffening geometrically.
    response: np.ndarray

    @property
    def sweeps(self) -> np.ndarray:
        return np.array([r.sweep_degrees for r in self.reports])

    @property
    def linear_fraction(self) -> float:
        """Widest span of the sweep over which `response` holds within 10%.

        This is the plateau test, and it is the check that matters. A real
        linear regime shows a **flat** curvature-per-kPa; a response that
        drifts steadily is either genuine geometric stiffening or a solver
        losing accuracy with load, and the two are indistinguishable from a
        single pressure. Measuring the ratio across the sweep is the only
        way to tell a physical curve from an accumulating error.
        """
        usable = self.response[np.isfinite(self.response) & (self.response > 0)]
        if len(usable) < 2:
            return 0.0
        return float(usable.min() / usable.max())

    def __str__(self) -> str:
        rows = ["  kPa   sweep(deg)   kappa/kPa   trustworthy"]
        for p, r, k in zip(self.pressures, self.reports, self.response):
            rows.append(f"{p:6.1f} {r.sweep_degrees:11.3f} {k:12.6f}   {r.trustworthy}")
        rows.append(f"linear plateau: {self.linear_fraction:.3f} (1.0 = perfectly linear)")
        return "\n".join(rows)


def actuator_curve(solve_at, pressures, axis="x", plane="xz", bins=12) -> ActuatorCurve:
    """Sweep pressure and report the actuator's characteristic curve.

    `solve_at(kilopascals)` returns `(vertices, displacement, bias)` — the
    last may be `None`. Use `mirror.solve_debiased` to produce it, because
    curl is signed and small: on the finger this was built for the raw answer
    was 10.5x discretisation artifact.

    The point of a sweep rather than a single pressure is `linear_fraction`.
    Curvature is proportional to pressure while the response is linear, so
    curvature-per-kPa must be **flat**. A drifting ratio means either real
    geometric stiffening or a solver degrading with load — and from one
    pressure those look identical. This project has already been caught once
    by a ratio that swept through the right answer while two errors
    cancelled.
    """
    pressures = np.asarray(pressures, dtype=np.float64)
    if np.any(pressures <= 0):
        raise ValueError("pressures must be positive; a zero-pressure curl is zero by definition")

    reports, response = [], []
    for kpa in pressures:
        vertices, displacement, bias = solve_at(float(kpa))
        report = curl_report(vertices, displacement, bias=bias, axis=axis, plane=plane, bins=bins)
        reports.append(report)
        response.append(abs(report.curvature) / kpa if np.isfinite(report.curvature) else np.nan)

    return ActuatorCurve(
        pressures=pressures,
        reports=reports,
        response=np.asarray(response, dtype=np.float64),
    )


@dataclass
class FlipPairCurl:
    """A curl with the discretisation's directional bias differenced out.

    A part and its exact mirror are solved separately. The physics flips
    sign with the geometry; the mesh's bias does not, because it is a
    property of the discretisation rather than the part. So half the
    difference is the curl and half the sum is the bias — and unlike the
    symmetric control, this works on an *asymmetric* part, where there is no
    symmetry plane to fold along.
    """

    curvature: float            # 1/mm, the differential — the actual curl
    common_mode: float          # 1/mm, the bias both solves shared
    trustworthy: bool
    base: "CurlReport" = None
    mirrored: "CurlReport" = None

    @property
    def inputs_arc_like(self) -> bool:
        """Whether both centreline fits were worth believing to begin with.

        Differencing cancels the bias the two solves *share*; it does nothing
        about the scatter each one has. A pair of shallow fits stays a pair of
        shallow fits, so this must gate the result — otherwise the
        differential launders two numbers the estimator already refused into
        one it accepts.
        """
        for report in (self.base, self.mirrored):
            if report is not None and report.fit is not None:
                if not report.fit.is_arc_like:
                    return False
        return True

    @property
    def common_mode_ratio(self) -> float:
        """What share of the answer was bias rather than physics."""
        if not self.curvature:
            return float("inf")
        return abs(self.common_mode) / abs(self.curvature)

    def __str__(self) -> str:
        if self.common_mode_ratio > 1.0:
            return (
                f"NOT A FLIP PAIR: the two solves are more alike than "
                f"opposite (common mode {self.common_mode:.3e} exceeds the "
                f"difference {self.curvature:.3e}) — was the mirror applied?"
            )
        if not self.inputs_arc_like:
            worst = min(r.fit.signal_to_noise for r in (self.base, self.mirrored)
                        if r is not None and r.fit is not None)
            return (
                f"curl NOT MEASURABLE ({self.curvature:+.3e} 1/mm; the bias "
                f"differenced out, but the centreline fits did not clear the "
                f"scatter — S/N {worst:.1f} < {MIN_SIGNAL_TO_NOISE})"
            )
        if not self.trustworthy:
            return (
                f"curl NOT MEASURABLE ({self.curvature:+.3e} 1/mm, but "
                f"{self.common_mode_ratio:.0%} of it is unexplained common "
                f"mode, over the {MAX_COMMON_MODE:.0%} bound)"
            )
        return (f"{self.curvature:+.3e} 1/mm  (common mode "
                f"{self.common_mode_ratio:.1%}, differenced out)")


def flip_pair_curl(base: "CurlReport", mirrored: "CurlReport") -> FlipPairCurl:
    """Difference a part against its mirror to cancel the shared bias.

    `mirrored` must be the solve of the **exact z-reflection** of `base`'s
    part — same mesh resolution, same load, same everything but handedness.
    Rotating 180 degrees about the long axis is one way to build it, and is
    an exact reflection only if the part is symmetric about the other axis;
    check that rather than assuming it.

    **Build it with `fields.reflect`, not `fields.mirror`.** Despite the name,
    `mirror` symmetrises — it keeps the positive half and copies it over, so a
    part spanning `z in [2, 8]` comes back spanning `[-8, 8]` rather than
    `[-8, -2]`. Handed to this function that is not a flip pair at all but a
    *symmetric* part compared against an asymmetric one, and it meshes, solves
    and returns a plausible near-zero curl. `reflect` is the true flip and
    exists for this.

    Why this exists at all: the exactly-unbiased route is an
    order-independent projection, and on a PneuNet-sized mesh that costs
    **~3.5 hours a variant** because Jacobi under-relaxes by `1/max_valence`.
    This costs two ordinary solves.

    What it assumes, and what to check: that the bias is *common* to a part
    and its mirror. That is not automatic — the roadmap carried it as an
    unverified assumption for several sessions, because the common mode did
    not match what the symmetric control was reading. The test that settles
    it is that the differential must be **independent of the bias**: run it
    on two meshes whose biases differ by orders of magnitude and the answer
    must not move.

    `MAX_COMMON_MODE` refuses a result whose unexplained share is too large,
    and a ratio above 1.0 is reported as "not a flip pair" rather than as a
    large bias, because the usual cause is a mirror that was never applied.

    It also refuses when either input fit was not arc-like. Differencing
    cancels the bias the solves share and does nothing about each one's
    scatter, so two shallow fits must not become one trustworthy answer.
    On the measured PneuNet pair this is the binding constraint: the bias
    differences out to a 6% common mode, and the fits still sit at **S/N 3.2
    and 4.4** against a threshold of 8, which the project's own table puts at
    better than 100% curvature error.

    **Passing every check here is still not enough — sweep the load.** This
    function sees one load, so it cannot test the one property that makes a
    number curl rather than an artifact: curvature is proportional to
    pressure at small deflection. Measured on the finger, halving 40 kPa to
    20 kPa dropped the differential only 21% instead of 50%, which puts a
    **load-independent term at 58% of the answer**. It survived the flip
    because it does not flip with the geometry either — the differential
    removes bias that is common to a part and its mirror, and this was.

    Use `actuator_curve` and read its `linear_fraction` before quoting any
    curl. A differential that does not scale with the load is not a curl
    measurement no matter how clean its common mode looks.
    """
    difference = 0.5 * (base.curvature - mirrored.curvature)
    common = 0.5 * (base.curvature + mirrored.curvature)
    report = FlipPairCurl(
        curvature=float(difference),
        common_mode=float(common),
        trustworthy=False,
        base=base,
        mirrored=mirrored,
    )
    report.trustworthy = bool(
        difference != 0.0
        and report.common_mode_ratio <= MAX_COMMON_MODE
        and report.inputs_arc_like
    )
    return report


#: Largest share of a response that may fail to scale with the load.
#:
#: Curvature is proportional to pressure at small deflection, so a
#: well-behaved actuator extrapolates to zero curl at zero load. Whatever
#: does not scale is an artifact — it cannot be the actuation, because the
#: actuation is what the load supplies.
#:
#: Measured on the PneuNet flip-pair differential: **0.58**, against 40 kPa
#: and 20 kPa. More than half the "curl" was still there in the limit of no
#: pressure.
MAX_LOAD_INDEPENDENT = 0.15


def load_independent_fraction(loads, curvatures) -> float:
    """What share of a response does not scale with the load.

    Fits `curvature = a * load + b` and returns `|b|` over the response at
    the largest load. Zero for a purely proportional response, one for a
    constant that ignores the load entirely.

    This is the check that caught the PneuNet differential after it had
    passed every single-load test available. The bias had genuinely
    differenced out — common mode 6% — and the answer was still 58%
    something that was there at zero pressure. A quantity that survives the
    load going away is not a response to the load.

    Two points give an exact fit with no residual, so this cannot tell an
    affine response from a curved one; it only measures the intercept. Use
    three or more loads and `actuator_curve`'s `linear_fraction` when the
    distinction matters.
    """
    loads = np.asarray(loads, dtype=np.float64)
    curvatures = np.asarray(curvatures, dtype=np.float64)
    if loads.shape != curvatures.shape or loads.ndim != 1:
        raise ValueError(
            f"loads and curvatures must be matching 1-D arrays, got "
            f"{loads.shape} and {curvatures.shape}"
        )
    if len(loads) < 2:
        raise ValueError("a load sweep needs at least two loads")
    if len(np.unique(loads)) < 2:
        raise ValueError("the loads are all the same — nothing was swept")

    slope, intercept = np.polyfit(loads, curvatures, 1)
    at_peak = slope * loads.max() + intercept
    if at_peak == 0:
        return float("inf")
    return float(abs(intercept) / abs(at_peak))


#: Largest spread in curvature-per-unit-load across a sweep.
#:
#: The project's rule is that a real linear regime shows a **plateau**: the
#: ratio holds as the load varies. This measures the plateau directly, and it
#: exists because `load_independent_fraction` alone was fooled.
#:
#: Measured on the PneuNet flip-pair across 20/40/60 kPa, the intercept test
#: returned **0.0035** — an apparently perfect proportional response — while
#: the ratio itself ran 6.13e-05, 3.87e-05, 5.40e-05 per kPa, a **43.9%
#: spread** that is not monotonic. A least-squares line through scattered
#: points can pass near the origin by luck; that says nothing about whether
#: the ratio held.
MAX_PLATEAU_SPREAD = 0.15


def plateau_spread(loads, responses) -> float:
    """How far the response-per-unit-load wanders across a sweep.

    Returns `(max - min) / mean` of `response / load`. Zero for an exactly
    proportional response. This is the project's stated check — vary the
    load and confirm the ratio holds — as a number.

    Use it *with* `load_independent_fraction`, not instead of it: they catch
    different failures. An offset response (curl plus a constant artifact)
    has a clean plateau only if the artifact is zero, and shows up in the
    intercept; scattered noise has no reliable intercept and shows up here.
    On the measured PneuNet the intercept test passed at 0.0035 and this one
    reported 0.439, and this one was right — the fits behind it sat at S/N
    3, where a circle fit returns a confident wrong radius.

    Sign changes make the mean ratio meaningless, so a series whose ratios
    are not all the same sign returns `inf` rather than a small number that
    would read as a plateau.
    """
    loads = np.asarray(loads, dtype=np.float64)
    responses = np.asarray(responses, dtype=np.float64)
    if loads.shape != responses.shape or loads.ndim != 1:
        raise ValueError(
            f"loads and responses must be matching 1-D arrays, got "
            f"{loads.shape} and {responses.shape}"
        )
    if len(loads) < 2:
        raise ValueError("a plateau needs at least two loads")
    if np.any(loads == 0):
        raise ValueError("a zero load has no response-per-unit-load")

    ratios = responses / loads
    if not (np.all(ratios > 0) or np.all(ratios < 0)):
        # a response that changes sign across the sweep is not a plateau at
        # any tolerance, and averaging through the crossing hides it
        return float("inf")
    return float((ratios.max() - ratios.min()) / abs(ratios.mean()))





#: Largest fit residual that still counts as a power law.
#:
#: `load_exponent` is only meaningful if the response actually follows one.
#: Measured on the asymmetric bellows across 2-20 kPa, a decade of load, the
#: worst residual is **3.4%**; anything much above that is a curve the
#: exponent does not describe, and the exponent must not be quoted for it.
MAX_POWER_LAW_RESIDUAL = 0.10


@dataclass
class PowerLaw:
    """`response = coefficient * load ** exponent`, and whether it holds."""

    exponent: float
    coefficient: float
    worst_residual: float

    @property
    def fits(self) -> bool:
        return self.worst_residual <= MAX_POWER_LAW_RESIDUAL

    @property
    def is_proportional(self) -> bool:
        """Exponent 1 within the fit's own residual — a genuine linear regime."""
        return self.fits and abs(self.exponent - 1.0) <= self.worst_residual


def load_exponent(loads, responses) -> PowerLaw:
    """Fit `response ~ load ** n`, to tell nonlinearity from artifact.

    A failed plateau means the response is not proportional. It does **not**
    mean the response is untrustworthy, and this project has been reading it
    that way. There are two quite different reasons a plateau fails:

      * an **artifact** — a load-independent term, which survives to zero
        load. `load_independent_fraction` is the test, and the PneuNet's
        rest-shape wiggle is the measured example.
      * genuine **nonlinearity** — a response that passes through the origin
        but is not a straight line. Nothing is wrong with it; the actuator
        simply stiffens or softens as it deforms.

    A line fitted to the second gives a positive intercept that looks exactly
    like the first. Measured on the asymmetric bellows, differential tip
    extension against pressure, one mesh reused at every load:

        kPa         1       2       5      10      20
        deg     0.508   0.969   2.150   3.700   6.124
        deg/kPa 0.508   0.485   0.430   0.370   0.306

        plateau_spread             48.1%   fails its 15% bound
        load_independent_fraction  0.075   passes its 0.15 bound
        power law            0.5326 * p ** 0.832, worst residual 5.4%

    The two existing tests disagree, and both are right: the response really
    is not proportional, and it really has no load-independent term.

    What settles it is the low-pressure end, which is the only place the two
    explanations differ. The line fit is `0.2921 * p + 0.4704`, so an offset
    model predicts **0.763 deg** at 1 kPa; the measured value is **0.508**.
    Equivalently, halving the load from 2 kPa to 1 kPa dropped the response
    by a factor of **1.91**, where a power law predicts 1.78 and a 0.47 deg
    offset could not have produced more than 1.38. The offset is not there,
    and a power law fits the whole 20x range to 5.4%.

    So the actuator is sub-linear, and that is a fact about the actuator
    rather than a defect in the measurement. Quote the exponent with the
    magnitude, because a sub-linear response is *more* sensitive at low load,
    not less: scaling the 20 kPa reading down proportionally predicts 0.306
    deg at 1 kPa against 0.508 measured, understating it by **40%**.

    Requires strictly positive loads and responses, since the fit is a
    straight line in log-log; a response that changes sign is not a power law
    at any exponent.
    """
    loads = np.asarray(loads, dtype=np.float64)
    responses = np.asarray(responses, dtype=np.float64)
    if loads.shape != responses.shape or loads.ndim != 1:
        raise ValueError(
            f"loads and responses must be matching 1-D arrays, got "
            f"{loads.shape} and {responses.shape}"
        )
    if len(loads) < 3:
        raise ValueError(
            "a power law needs at least three loads — two points fit any "
            "exponent exactly and report a residual of zero"
        )
    if np.any(loads <= 0) or np.any(responses <= 0):
        raise ValueError(
            "load_exponent needs strictly positive loads and responses; a "
            "response that reaches or crosses zero is not a power law"
        )
    exponent, log_coefficient = np.polyfit(np.log(loads), np.log(responses), 1)
    coefficient = float(np.exp(log_coefficient))
    predicted = coefficient * loads ** exponent
    worst = float(np.max(np.abs(predicted / responses - 1.0)))
    return PowerLaw(float(exponent), coefficient, worst)

def converged_only(loads, responses, converged):
    """Drop the solves that never converged, before any load-based test.

    Every load check in this module — `plateau_spread`,
    `load_independent_fraction`, `actuator_curve.linear_fraction` — takes
    bare numbers. None of them can see that a number came from a
    minimisation that gave up, and the consequence is not hypothetical.

    Measured on the asymmetric bellows, the same part and the same two
    pressures, once on a mesh whose solve stalled and once on a mesh whose
    solve converged:

        solves            20 kPa   10 kPa   plateau_spread   load_independent
        stalled            3.081    1.540           0.032%             +0.000
        converged          6.124    3.700          18.870%             +0.208

    The stalled pair scores **better than perfect on both tests at once** —
    a 0.03% plateau against a 15% bound, and an intercept indistinguishable
    from zero — and every digit of it is worthless. The converged pair is
    the truth and fails.

    The reason is that proportionality is a property of how the load enters
    the equations, not of whether they were solved. A stalled minimisation
    stops in the same place at both loads, and whatever residue it stopped
    on scales with the load exactly like a real response would. So the two
    load tests cannot be the outer gate; convergence has to be checked
    first, and this checks it loudly rather than leaving it to a caller who
    has already printed the flag into a table and then not read it.

    Returns the filtered `(loads, responses)`. Warns naming the dropped
    loads, and raises if nothing survives, because an empty sweep silently
    reaching a downstream `raise` reads as a bug in the sweep rather than as
    a solver that never converged.
    """
    loads = np.asarray(loads, dtype=np.float64)
    responses = np.asarray(responses, dtype=np.float64)
    converged = np.asarray(converged, dtype=bool)
    if not (loads.shape == responses.shape == converged.shape) or loads.ndim != 1:
        raise ValueError(
            f"loads, responses and converged must be matching 1-D arrays, got "
            f"{loads.shape}, {responses.shape} and {converged.shape}"
        )
    if not converged.any():
        raise ValueError(
            f"no solve in this sweep converged, so there is no load response to "
            f"test — loads {list(loads)}. A stalled sweep can still look "
            f"perfectly proportional; see converged_only.__doc__."
        )
    if not converged.all():
        dropped = [float(x) for x in loads[~converged]]
        warnings.warn(
            f"dropping {len(dropped)} unconverged solve(s) at {dropped} kPa "
            f"before the load test; a stalled solve scales with the load like "
            f"a real one and passes a plateau check that it should fail",
            RuntimeWarning,
            stacklevel=2,
        )
    return loads[converged], responses[converged]



#: Largest count imbalance between two node sets a differential metric may use.
#:
#: A differential metric subtracts a mean over one node set from a mean over
#: another. If the two sets are not matched, they sample different parts of a
#: deforming body and differ even when the physics does not — which is where
#: the control floor comes from, and it can be seen before spending a solve.
#:
#: Measured on a *symmetric* finger, so no bending cause exists: the two tip
#: faces carry **699 and 1124** nodes, a 37.8% imbalance, with mean heights of
#: 5.715 and 4.991mm. That mesh's floor is 14% of the tip extension.
MAX_NODE_SET_IMBALANCE = 0.15


@dataclass
class NodeSetAsymmetry:
    """How badly matched the two halves of a differential metric are."""

    count_a: int
    count_b: int
    centre_a: float
    centre_b: float

    @property
    def imbalance(self) -> float:
        """`|na - nb| / max(na, nb)` — 0 when the sets are the same size."""
        largest = max(self.count_a, self.count_b)
        return abs(self.count_a - self.count_b) / largest if largest else 0.0

    @property
    def centre_offset(self) -> float:
        """How far the sets' centres differ, relative to their mean distance."""
        scale = 0.5 * (abs(self.centre_a) + abs(self.centre_b))
        if scale == 0.0:
            return 0.0
        return abs(abs(self.centre_a) - abs(self.centre_b)) / scale

    @property
    def balanced(self) -> bool:
        return (self.imbalance <= MAX_NODE_SET_IMBALANCE
                and self.centre_offset <= MAX_NODE_SET_IMBALANCE)


def node_set_asymmetry(coords_a, coords_b) -> NodeSetAsymmetry:
    """Look at a differential metric's two node sets before paying for a solve.

    Pass each set's coordinate along the axis the metric measures across. A
    conforming mesh has no symmetry, so the two sets differ in size and in
    where they sit, and both differences survive into the answer.

    Measured on the symmetric finger — a part with no bending cause at all, so
    everything it reads is artifact:

        tip faces      699 nodes at |z| 5.715   against 1124 at 4.991
        imbalance      37.8%
        floor          14% of the mean tip extension

    **The floor scales with the deformation, so quote it as a fraction.** One
    mesh, three loads:

        kPa            5        10        20
        floor      0.0521    0.1070    0.2274      spread 136%
        floor/ext  0.1391    0.1420    0.1488      spread 6.7%

    The sign is the same at every load, so this is a systematic bias and not
    scatter. Extension here is linear in load to 1.5%, so "scales with the
    deformation" and "scales with the load" are **not separated** by that
    table; they coincide at this strain. The mechanism argues for deformation
    and the node counts above are consistent with it, but it is not shown.

    What it does establish: a control measured at one load bounds the floor at
    another, as a *fraction* of extension. A control measured on one mesh does
    not bound another — across three meshes the fraction itself ran 0.10 to
    0.15.
    """
    coords_a = np.asarray(coords_a, dtype=np.float64).ravel()
    coords_b = np.asarray(coords_b, dtype=np.float64).ravel()
    if coords_a.size == 0 or coords_b.size == 0:
        raise ValueError(
            "a differential metric needs nodes on both sides; one set is empty, "
            "which usually means the selection thresholds do not match the part"
        )
    report = NodeSetAsymmetry(
        count_a=int(coords_a.size),
        count_b=int(coords_b.size),
        centre_a=float(coords_a.mean()),
        centre_b=float(coords_b.mean()),
    )
    if not report.balanced:
        warnings.warn(
            f"differential node sets are poorly matched: {report.count_a} vs "
            f"{report.count_b} nodes ({report.imbalance:.1%} imbalance) centred "
            f"at {report.centre_a:.3f} and {report.centre_b:.3f} "
            f"({report.centre_offset:.1%} offset). They sample different parts "
            "of a deforming body, so the metric reads a difference where the "
            "physics has none. Measured on a symmetric finger with a 37.8% "
            "imbalance: a floor of 14% of the tip extension. Run a symmetric "
            "control and read `control_leak` before quoting anything.",
            RuntimeWarning,
            stacklevel=2,
        )
    return report


def rotation_from_gradient(coords, displacement) -> float:
    """Tip rotation as `d(displacement)/d(coord)`, in degrees, over every node.

    A rotation is a gradient, so fit it as one. `coords` are the node positions
    across the bending axis and `displacement` their motion along it; the
    slope of a straight line through them is the rotation, using each node at
    its true position with no sets, no binning and no balance to get wrong.

    The alternative — mean over one face minus mean over the other, divided by
    their separation — is exact only when the two sets are matched, and on a
    conforming mesh they are not. Verified in closed form on synthetic fields
    with a deliberately imbalanced 699/1124 split, against a known rotation of
    1.14592 deg:

        field                        two-set   matched   gradient
        pure rotation b*z            1.14592   1.14592   1.14592
        + uniform stretch            1.14592   1.14592   1.14592
        + symmetric bulge c*z^2      1.16003   0.95170   1.10076

    All three are exact on a pure rotation *and* under a uniform stretch — a
    constant cancels however lopsided the sets are. What does not cancel is an
    **even** term, and a pressurised symmetric part is mostly an even term.
    That is where the control floor comes from.

    Note the synthetic identifies the mechanism and does **not** rank the
    metrics: on that distribution the gradient is the worse of the two (3.9%
    against 1.2%), because how an even term perturbs each depends on where the
    nodes actually sit. Only a real mesh settles which is better, and it does
    so below.

    **Measured on the finger, one solve read three ways** (so the comparison
    is immune to any solve-to-solve variation):

        metric        floor    signal    control_leak
        two-set     -0.2274    0.7662           29.7%
        matched      0.1229    0.9579           12.8%
        gradient    -0.0433    0.8125            5.3%

    The floor falls 5.3x while the signal moves 6% — the failure mode to watch
    for is a "repair" that shrinks both and buys nothing, and this is not one.

    **Anchored against a closed form, which no bend metric here had been.**
    A tip-loaded cantilever rotates its end section by `theta = F L^2 / 2EI`,
    and that is exactly what this measures. Same beam as the deflection check,
    the two consistent by `theta/delta = 3/(2L)`:

        mesh            deflection/closed-form   rotation/closed-form
        6521 elements                   0.6929                 0.7070
        21688 elements                  0.7250                 0.7356

    The rotation falls short by the *same* factor the deflection does — within
    1.4 and 1.1 percentage points — and both refine toward the closed form
    together. So the shortfall is the tier's shear locking in linear tets, not
    a defect in the metric: it reads the section rotation faithfully and
    inherits the tier's accuracy rather than adding to its error.

    That is what makes a bend number quotable at all. Before this the metric
    had been checked against a symmetric control and against another metric,
    which established agreement rather than correctness.

    **The second mesh pair says the advantage does not generalise.** That
    table is the finger, and its solves stop 10900x from tolerance — 43% from
    where four times the budget puts them. Repeated on the asymmetric bellows
    against its symmetric control, both converged in tens of iterations:

        metric        floor    signal    control_leak
        two-set      0.2607   -6.1243           4.3%
        gradient     0.2473   -5.9527           4.2%

    Floor x0.95, signal x0.97, leak 4.3% against 4.2%. Nothing to choose
    between them — and the two-set metric already clears its control here, so
    there was nothing to repair. The 5.3x floor reduction was a property of an
    unconverged configuration, not of the metric.

    So this stays available and does not displace anything. It is the more
    principled construction — a rotation is a gradient, and this uses every
    node at its true position rather than differencing two means whose sets a
    conforming mesh does not match — but "more principled" is not a measured
    advantage, and on the one part whose solves finish there is none.
    """
    coords = np.asarray(coords, dtype=np.float64).ravel()
    displacement = np.asarray(displacement, dtype=np.float64).ravel()
    if coords.shape != displacement.shape:
        raise ValueError(
            f"coords and displacement must match, got {coords.shape} and "
            f"{displacement.shape}"
        )
    if coords.size < 2:
        raise ValueError("a gradient needs at least two nodes")
    if np.ptp(coords) == 0.0:
        raise ValueError(
            "every node is at the same coordinate, so there is no gradient to "
            "fit — check that the selection spans the bending axis"
        )
    slope = float(np.polyfit(coords, displacement, 1)[0])
    return float(np.degrees(slope))

def control_leak(signal: float, control: float) -> float:
    """`|control| / |signal|` for a control whose true answer is zero.

    The control is the same part with the *cause* removed — a symmetric
    version of an asymmetric actuator — so whatever it reports is the floor
    the metric sits on. `MIN_FLOOR_RATIO` is the bound; this is its
    reciprocal, so `control_leak <= 1 / MIN_FLOOR_RATIO` is the test, which
    `clears_control` applies.

    Run it on **every mesh**, not one. That is the whole lesson, and it cost
    a session to learn. Two ways of reading bending off the same converged
    solves of the same asymmetric bellows, each control paired with a signal
    from its own mesh:

        metric        mesh spread   mirror   control sr40   control sr56
        tip lateral          1.9%     6.6%          30.0%           2.0%
        differential         6.0%    13.6%          0.64%          4.26%

    The lateral metric is the *better* of the two on mesh convergence and on
    the mirror, and at sr56 its control leaks only 2.0%. Judged on any single
    mesh it passes. It is nonetheless the wrong metric: its control leak
    swings by a factor of fifteen between two valid resolutions, because a
    conforming mesh is not mirror-symmetric and the whole tip drifts sideways
    by a mesh-dependent amount which the control measures and the signal
    cannot separate from bending. The differential metric is built out of
    extension, which converges, and its leak stays inside a factor of seven.

    So a single control run is not the test — an unstable floor is the tell,
    and seeing it needs the control at every resolution the signal is quoted
    at.

    **What the floor is, measured.** It is a systematic mesh bias, not
    scatter: the sign holds across loads, and its size tracks the deformation.
    One mesh of a symmetric finger at three loads gives an absolute floor
    spanning 136% and a floor-over-extension spanning **6.7%**, so a control
    belongs in the record as a *fraction* of the extension it accompanied. The
    fraction is mesh-specific, though — 0.10 to 0.15 across three meshes — so
    it bounds its own mesh and no other. `node_set_asymmetry` shows where it
    comes from before a solve is spent. The mirror test ranks the two backwards outright, and of the load
    tests only `load_independent_fraction` separates them: 0.340 for the
    lateral metric against 0.152 for the differential one, same sweep.

    Antisymmetry is not evidence of physics, for the same reason
    `_straightened` exists — a mesh-driven drift reverses when the part does,
    exactly as a real response would.
    """
    signal = abs(float(signal))
    if signal == 0.0:
        return float("inf")
    return abs(float(control)) / signal


def clears_control(signal: float, control: float,
                   bound: float = 1.0 / MIN_FLOOR_RATIO) -> bool:
    """Whether a directional response stands far enough above its control.

    See `control_leak`. Measured: differential tip extension leaks 0.6% and
    passes; tip mean lateral displacement leaks 27.5% and does not.
    """
    return control_leak(signal, control) <= float(bound)

#: Largest share of a design's answer that may be discretisation.
#:
#: Solving the same geometry at two valid resolutions does not give the same
#: sweep, and the difference bounds what a *comparison* between designs can
#: resolve. Measured on four PneuNets at 20 kPa, each at two resolutions:
#:
#:      thin wall       -1.40, -1.47     5%
#:      many chambers   -1.23, -1.12     9%
#:      deep base       -1.90, -1.53    21%
#:
#: The candidate that looked best was the least stable. At the coarse
#: resolution deep base led thin wall by 36%; at the fine one the gap was
#: **4%** -- inside the noise of either. Ranking them is not supportable.
#:
#: What survived was the gap to the baseline (-0.46 deg), which every
#: improved design beat by 140-300%: far outside any spread measured.
#:
#: **This 15% was calibrated across mesh *resolutions* only, and resolution is
#: not the only discretisation choice.** Measured afterwards on the asymmetric
#: bellows, holding resolution fixed and moving `target_elements` alone:
#:
#:      design        te=3000   te=1500   spread
#:      136 deg arc     6.124     5.142    17.4%
#:      112 deg arc     5.132     5.438     5.8%
#:
#: One design moves 17.4% on that lever by itself — more than this whole
#: bound. The consequence is not hypothetical: at te=3000 the 136 deg design
#: led the 112 deg one by 16.2% and `designs_are_distinguishable` said yes;
#: at te=1500 the order **reverses** and the gap is 5.4%. A spread passed to
#: that function has to bound every discretisation choice the comparison
#: spans, not just the one that was swept.
MAX_DESIGN_SPREAD = 0.15


def discretisation_spread(values) -> float:
    """How much a design's answer moves between valid discretisations.

    `(max - min) / |mean|` over the same geometry solved at two or more
    resolutions. This is the floor on what a comparison between designs can
    resolve — the analogue of `plateau_spread` for meshes rather than loads.

    Sign changes make the mean meaningless, so a series that is not all one
    sign returns `inf` rather than a small number that would read as stable.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("a discretisation spread needs at least two solves")
    if not (np.all(values > 0) or np.all(values < 0)):
        return float("inf")
    return float((values.max() - values.min()) / abs(values.mean()))


def designs_are_distinguishable(a, b, spread) -> bool:
    """Whether two designs can be ordered, given what discretisation costs.

    Two sweeps differing by less than the discretisation spread are the same
    number as far as this tool can tell, and reporting an order between them
    invents information. Measured: deep base and thin wall differ by 4% at
    the finer resolution against a 21% spread — not distinguishable, despite
    looking 36% apart at the coarser one.

    **`spread` must bound every discretisation choice the comparison spans.**
    Passing `MAX_DESIGN_SPREAD` is only correct if resolution is the only one
    that varies, because that is all it was calibrated on. A worked failure,
    on two spine widths of the asymmetric bellows:

        target_elements   136 deg   112 deg   gap    this function
        3000                6.124     5.132   16.2%  distinguishable
        1500                5.142     5.438    5.4%  not distinguishable

    The order reverses. The first row was reported as a real design ranking
    and it was an artifact of a mesh setting that had not been swept — the
    same 16% gap that looked significant is what `target_elements` alone does
    to a single design.
    """
    scale = max(abs(float(a)), abs(float(b)))
    if scale == 0.0:
        return False
    return abs(float(a) - float(b)) > float(spread) * scale


def ratio_is_trustworthy(numerators, denominators,
                         bound: float = MAX_DESIGN_SPREAD) -> bool:
    """Whether a ratio of two measured quantities is worth quoting.

    A ratio is no better than its worst component, and checking only the
    ratio hides which half is bad. Both are checked against
    `discretisation_spread`.

    Measured on a bellows solved at two surface resolutions:

        quantity            sr 40    sr 56    spread
        extension (mean)   1.5395   1.5147      1.6%
        bulge (mean)       0.2696   0.1341     67.1%
        ratio                5.71    11.29     65.6%

    (spreads by `discretisation_spread`, i.e. `(max-min)/|mean|`)

    The ratio tracks the bad half almost exactly.

    **The cause is not the node selection**, which was the first guess and
    was wrong. Reselecting the denominator's nodes by the *design* radius
    rather than the realised maximum changed the spread from 67.1% to
    **66.6%** — nothing. The two meshes' realised maxima were 8.0570 and
    8.0616, so the shell had barely moved.

    The cause is that the numerator and denominator are **different kinds of
    quantity**. Extension is integrated along the whole tube; bulge is local
    wall deformation at the thinnest feature, and a thin feature converges
    far more slowly. Measured against groove-root thickness:

        root wall          1.5mm    0.5mm
        extension spread    4.3%     1.6%
        bulge spread       23.2%    66.6%

    So there is no metric fix. An integrated quantity can be converged on a
    mesh where a local one at a 0.5mm feature is still moving by two thirds,
    and only measuring each separately shows it — which is what this
    function is for.
    """
    return (discretisation_spread(numerators) <= bound
            and discretisation_spread(denominators) <= bound)
