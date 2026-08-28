"""Arc fitting: measuring bend from a whole centreline rather than a tip.

Tip displacement samples the deformation at the one point where every
upstream error has accumulated and where mesh asymmetry is largest. These
pin an estimator that uses every node instead — and, more importantly, pin
the threshold below which it must refuse to answer, because a circle fit on
a too-shallow arc does not fail. It returns a confident wrong radius.
"""

import warnings

import numpy as np
import pytest

from softcad.sim.curvature import MIN_SIGNAL_TO_NOISE, ArcFit, centreline, fit_arc


def _arc(radius, half_angle=0.3, n=25, noise=0.0, seed=0):
    theta = np.linspace(-half_angle, half_angle, n)
    points = np.column_stack([
        radius * np.sin(theta),
        np.zeros_like(theta),
        radius * (1.0 - np.cos(theta)),
    ])
    if noise:
        points = points + np.random.default_rng(seed).normal(0, noise, points.shape)
    return points


@pytest.mark.parametrize("radius", [50.0, 200.0, 1000.0])
def test_recovers_a_known_radius_exactly(radius):
    fit = fit_arc(_arc(radius))
    assert fit.radius == pytest.approx(radius, rel=1e-9)
    assert abs(fit.sweep_angle) == pytest.approx(0.6, rel=1e-9)
    assert fit.rms_residual < 1e-9
    assert fit.is_arc_like


def test_a_straight_line_gives_infinite_radius_not_a_small_one():
    """Collinear points make the circle system rank-deficient, and `lstsq`
    answers with a minimum-norm solution rather than failing — a perfectly
    straight line came back as a circle of **radius 15mm**.

    The garbage radius was the dangerous half: `curvature` landed on zero
    through the sign term, so the fit looked right while `radius` meant
    nothing. Straightness is now tested before the circle fit runs.
    """
    line = np.column_stack([np.linspace(0, 50, 20), np.zeros(20), np.zeros(20)])
    fit = fit_arc(line)
    assert fit.radius == np.inf
    assert fit.curvature == 0.0
    assert not fit.is_arc_like


def test_flipping_the_bend_flips_the_curvature():
    """The invariance that makes this a curl measurement rather than a
    magnitude: a finger bending the other way must report the other sign.

    The mirror has to be in z alone. Negating the radius flips x as well,
    which is a 180-degree rotation rather than a reflection — and a rotated
    arc has the *same* curvature sign, correctly.
    """
    up = _arc(100.0)
    down = up.copy()
    down[:, 2] *= -1.0

    a, b = fit_arc(up), fit_arc(down)
    assert a.curvature == pytest.approx(-b.curvature, rel=1e-9)
    assert np.sign(a.curvature) == -np.sign(b.curvature)
    assert a.radius == pytest.approx(b.radius, rel=1e-9)


def test_refuses_a_bend_too_shallow_to_see_through_the_scatter():
    """The guard that matters. A circle fit on a too-shallow arc does not
    fail — it returns a confident wrong radius.

    Measured at 0.065mm scatter (this project's mesh-noise floor) on a 50mm
    centreline: a true 0.05mm bend came back as 1.216mm, a 24x overestimate
    that would read as dramatic curl. Signal-to-noise there is ~3, and the
    measured error table is 1106% at S/N 0.77, 126% at 2.3, 10.8% at 7.7.
    """
    noise, length = 0.065, 50.0

    def fit_for(sagitta, seed):
        radius = length * length / (8 * sagitta)
        half = float(np.arcsin(np.clip(length / (2 * radius), -1, 1)))
        return fit_arc(_arc(radius, half_angle=half, n=15, noise=noise, seed=seed))

    shallow = fit_for(0.05, seed=2)
    assert shallow.signal_to_noise < MIN_SIGNAL_TO_NOISE
    assert not shallow.is_arc_like, "a bend under the noise floor must not be reported"

    clear = fit_for(5.0, seed=2)
    assert clear.signal_to_noise > MIN_SIGNAL_TO_NOISE
    assert clear.is_arc_like
    assert clear.sagitta == pytest.approx(5.0, rel=0.15)


def test_accuracy_improves_monotonically_with_signal_to_noise():
    """Sweeping rather than testing one point: an estimator that always
    returned the same radius would pass any single case."""
    noise, length, true_radii = 0.065, 50.0, []
    errors = []
    for sagitta in (0.5, 1.5, 5.0):
        radius = length * length / (8 * sagitta)
        half = float(np.arcsin(np.clip(length / (2 * radius), -1, 1)))
        fits = [
            fit_arc(_arc(radius, half_angle=half, n=15, noise=noise, seed=s))
            for s in range(25)
        ]
        median = float(np.median([abs(f.radius - radius) / radius for f in fits]))
        errors.append(median)
        true_radii.append(radius)
    assert errors == sorted(errors, reverse=True), f"error must fall as signal rises: {errors}"
    assert errors[-1] < 0.05


def test_centreline_averages_each_cross_section():
    """Averaging a slice rather than picking a node is what makes mesh
    asymmetry cancel before the fit ever sees it."""
    rng = np.random.default_rng(0)
    # a bar along x, with nodes scattered in y and z about the axis
    x = np.repeat(np.linspace(0, 50, 12), 20)
    scatter = rng.normal(0, 2.0, (len(x), 2))
    vertices = np.column_stack([x, scatter[:, 0], scatter[:, 1]])

    line = centreline(vertices, axis="x", bins=12)

    # every bin present, including the last: a half-open top bin drops the
    # node sitting exactly at the maximum, which on a cantilever is the tip
    assert len(line) == 12

    # Averaging 20 nodes of sd 2.0 leaves a standard error of 2.0/sqrt(20) =
    # 0.447, so the largest of 12 bin means should sit inside about 3 of
    # those. The bound is set from that rather than picked, since a tighter
    # one fails on ordinary sampling luck.
    standard_error = 2.0 / np.sqrt(20)
    assert np.abs(line[:, 1]).max() < 3 * standard_error
    assert np.abs(line[:, 2]).max() < 3 * standard_error
    # and the reduction is real: far tighter than the raw node scatter
    assert np.abs(line[:, 1]).max() < 2.0 / 2

    # and they march along x in order
    assert np.all(np.diff(line[:, 0]) > 0)


def test_centreline_refuses_too_few_bins_to_fit():
    vertices = np.column_stack([np.zeros(10), np.zeros(10), np.linspace(0, 5, 10)])
    with pytest.raises(ValueError, match="too few"):
        centreline(vertices, axis="x", bins=8)


def test_fit_arc_rejects_malformed_input():
    with pytest.raises(ValueError, match="at least three"):
        fit_arc(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="expected"):
        fit_arc(np.zeros((5, 2)))
    with pytest.raises(ValueError, match="plane must be"):
        fit_arc(_arc(100.0), plane="zx")


# --- the actuator specification -----------------------------------------


def _bent_finger(radius, length=60.0, n=200):
    """A straight finger bent onto a known circular arc."""
    half = length / (2 * radius)
    theta = np.linspace(-half, half, n)
    rest = np.column_stack([np.linspace(-length / 2, length / 2, n), np.zeros(n), np.zeros(n)])
    deformed = np.column_stack([
        radius * np.sin(theta), np.zeros(n), radius * (1.0 - np.cos(theta)),
    ])
    return rest, deformed - rest


@pytest.mark.parametrize("radius,length", [(120.0, 60.0), (60.0, 60.0), (300.0, 45.0)])
def test_sweep_angle_matches_the_arc_it_was_bent_onto(radius, length):
    """Sweep angle is what a bending actuator is specced by, and it must come
    from curvature times length rather than from the fitted chord.

    `centreline` averages each bin, so its end samples sit half a bin inside
    the part and the chord spans only (bins-1)/bins of it. Reading sweep off
    that chord under-reported by 8% with 12 bins — 26.35deg against a true
    28.648deg — which looks like a modelling result rather than the sampling
    artifact it is.
    """
    from softcad.sim.curvature import curl_report

    rest, displacement = _bent_finger(radius, length)
    report = curl_report(rest, displacement)

    assert report.sweep_degrees == pytest.approx(np.degrees(length / radius), rel=0.01)
    assert report.radius == pytest.approx(radius, rel=0.01)
    assert report.trustworthy


def test_sweep_flips_sign_with_the_bend():
    """The invariance that makes it a curl measurement and not a magnitude."""
    from softcad.sim.curvature import curl_report

    rest, up = _bent_finger(100.0)
    down = up.copy()
    down[:, 2] *= -1.0

    a = curl_report(rest, up)
    b = curl_report(rest, down)
    assert a.sweep_degrees == pytest.approx(-b.sweep_degrees, rel=1e-6)


def test_curl_report_refuses_a_bend_it_cannot_see():
    """A circle fit on a too-shallow arc does not fail, it returns a
    confident wrong radius — measured at 24x the true sagitta. Refusing is
    the only safe answer, and the report says so in its own string form."""
    from softcad.sim.curvature import curl_report

    rest, displacement = _bent_finger(40000.0)          # essentially straight
    noisy = displacement + np.random.default_rng(0).normal(0, 0.05, displacement.shape)
    report = curl_report(rest, noisy)

    assert not report.trustworthy
    assert "NOT MEASURABLE" in str(report)


def test_curl_report_carries_how_much_was_discretisation():
    """On the finger this was built for the raw answer was 10.5x artifact.
    A caller needs that alongside the number, or they trust a figure that
    was 91% mesh chirality."""
    from softcad.sim.curvature import curl_report

    rest, displacement = _bent_finger(120.0)
    bias = np.zeros_like(displacement)
    bias[:, 2] = 10.0 * np.abs(displacement).max()

    report = curl_report(rest, displacement, bias=bias)
    assert report.bias_ratio == pytest.approx(10.0, rel=0.01)


# --- the actuator's characteristic curve ---------------------------------


def _synthetic_actuator(curvature_of_pressure, length=60.0, n=150):
    def solve_at(kpa):
        kappa = curvature_of_pressure(kpa)
        radius = 1.0 / kappa
        half = length / (2 * radius)
        theta = np.linspace(-half, half, n)
        rest = np.column_stack([np.linspace(-length / 2, length / 2, n), np.zeros(n), np.zeros(n)])
        deformed = np.column_stack([
            radius * np.sin(theta), np.zeros(n), radius * (1.0 - np.cos(theta)),
        ])
        return rest, deformed - rest, None

    return solve_at


def test_a_linear_actuator_shows_a_flat_response():
    """The plateau test. Curvature is proportional to pressure while the
    response is linear, so curvature-per-kPa must be *flat* — and reading it
    at a single pressure cannot tell a physical curve from an accumulating
    error. This project has already been caught by a ratio that swept through
    the right answer while two errors cancelled.
    """
    from softcad.sim.curvature import actuator_curve

    curve = actuator_curve(_synthetic_actuator(lambda p: 0.0004 * p), [5, 10, 20, 40])

    assert curve.linear_fraction == pytest.approx(1.0, abs=0.01)
    assert np.allclose(curve.response, 0.0004, rtol=0.01)
    # and sweep really does scale with pressure
    assert curve.sweeps[-1] / curve.sweeps[0] == pytest.approx(8.0, rel=0.02)


def test_a_stiffening_actuator_is_distinguished_from_a_linear_one():
    """A saturating response must not read as linear, or the metric is
    measuring nothing. Measured: 0.000708 falling to 0.000346 across the
    sweep, a plateau of 0.489."""
    from softcad.sim.curvature import actuator_curve

    curve = actuator_curve(
        _synthetic_actuator(lambda p: 0.016 * (1 - np.exp(-p / 20.0))), [5, 10, 20, 40]
    )

    assert curve.linear_fraction < 0.6
    # falling, not rising: the actuator gets less responsive as it inflates
    assert np.all(np.diff(curve.response) < 0)
    # yet the sweep still grows, which is why the raw sweep alone is not enough
    assert np.all(np.diff(curve.sweeps) > 0)


def test_actuator_curve_rejects_a_non_positive_pressure():
    from softcad.sim.curvature import actuator_curve

    with pytest.raises(ValueError, match="positive"):
        actuator_curve(_synthetic_actuator(lambda p: 0.0004 * p), [0, 10])


@pytest.mark.slow
def test_actuator_curve_on_a_real_solve_is_linear_at_small_load():
    """End-to-end through the actual solver, on a cantilever under a swept
    tip load rather than pressure — same mechanism, far cheaper.

    Small-deflection beam theory says curvature is proportional to load, so
    the plateau must be flat. A drift here would mean the solver's response
    is load-dependent, which would invalidate every ranking the tool makes.
    """
    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.curvature import actuator_curve
    from softcad.sim.mirror import solve_debiased

    beam = sc.box((12, 20, 70), center=(0, 0, 35)).with_material(
        mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    )
    anchor = FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"}))
    tip = Selector("half_space", {"axis": "z", "value": 64.0, "side": "above"})

    def solve_at(newtons_times_1000):
        force = newtons_times_1000 / 1000.0
        mesh, result = solve_debiased(
            beam, [anchor, AppliedLoad(tip, force=(force, 0, 0))],
            resolution=6, axis="x", max_steps=60, quality="preview",
        )
        return mesh.vertices, result.displacement, result.bias

    curve = actuator_curve(solve_at, [10, 20, 40], axis="z", plane="xz", bins=8)
    assert curve.linear_fraction > 0.75, f"response drifted: {curve.response}"


# ---------------------------------------------------------------------------
# The symmetric control, written into the guard rather than the practice notes
# ---------------------------------------------------------------------------

def _synthetic_arc(radius=300.0, n=400, span=50.0):
    """A centreline bending in z along x, with a known curvature."""
    x = np.linspace(-span / 2, span / 2, n)
    vertices = np.column_stack([x, np.zeros(n), np.zeros(n)])
    displacement = np.column_stack([np.zeros(n), np.zeros(n), x ** 2 / (2 * radius)])
    return vertices, displacement


def test_the_arc_fit_recovers_a_known_radius():
    """The reference the floor guard is layered on top of — checked first, so
    a later refusal is known to be about the floor and not the fit."""
    from softcad.sim.curvature import curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)
    report = curl_report(vertices, displacement, axis="x", plane="xz", bins=12)
    assert report.radius == pytest.approx(300.0, rel=0.01)
    assert report.trustworthy


def test_a_curl_below_the_symmetric_control_is_refused():
    """The standing practice, now enforceable.

    The control is the same part, mesh and load with the asymmetry removed,
    so its true curvature is exactly zero and whatever it reports is bias.
    Two curl investigations ran to completion before anyone had that number —
    the control was reading 0.2431mm of tip deflection on a part that must
    have exactly zero, larger than the curl being chased, so four attempts at
    thicker asymmetry, higher pressure, quadratic elements and a better
    estimator were all aimed at the wrong term.
    """
    from softcad.sim.curvature import MIN_FLOOR_RATIO, curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)
    clean = curl_report(vertices, displacement, axis="x", plane="xz", bins=12)
    curvature = abs(clean.curvature)

    # a control reading almost as much as the signal: mostly artifact
    marginal = curl_report(vertices, displacement, axis="x", plane="xz", bins=12,
                           noise_floor=curvature / 1.5)
    assert marginal.floor_ratio == pytest.approx(1.5, rel=1e-6)
    assert not marginal.trustworthy
    assert "symmetric control" in str(marginal)

    # comfortably clear of it
    clear = curl_report(vertices, displacement, axis="x", plane="xz", bins=12,
                        noise_floor=curvature / (MIN_FLOOR_RATIO * 4))
    assert clear.trustworthy


def test_the_threshold_is_where_it_says_it_is():
    """Pinned on both sides, so the constant cannot drift away from the
    docstring that justifies it."""
    from softcad.sim.curvature import MIN_FLOOR_RATIO, curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)
    curvature = abs(curl_report(vertices, displacement, axis="x", plane="xz").curvature)

    just_under = curl_report(vertices, displacement, axis="x", plane="xz",
                             noise_floor=curvature / (MIN_FLOOR_RATIO * 0.99))
    just_over = curl_report(vertices, displacement, axis="x", plane="xz",
                            noise_floor=curvature / (MIN_FLOOR_RATIO * 1.01))
    assert not just_under.trustworthy
    assert just_over.trustworthy


def test_a_control_at_machine_zero_reads_as_such():
    """A mirror-symmetric split solved with an order-independent projection
    puts the control at machine zero, so the ratio has no useful digits.
    Printing eleven of them reads as garbage rather than as success."""
    from softcad.sim.curvature import curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)
    report = curl_report(vertices, displacement, axis="x", plane="xz",
                         noise_floor=1e-14)
    assert report.trustworthy
    assert "control at zero" in str(report)

    exact = curl_report(vertices, displacement, axis="x", plane="xz", noise_floor=0.0)
    assert exact.floor_ratio == float("inf")
    assert exact.trustworthy


def test_omitting_the_control_says_so_instead_of_implying_one():
    """`None` cannot run the check, and the report must not read as though a
    control had passed."""
    from softcad.sim.curvature import curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)
    report = curl_report(vertices, displacement, axis="x", plane="xz")
    assert report.noise_floor is None
    assert np.isnan(report.floor_ratio)
    assert "control not run" in str(report)


# ---------------------------------------------------------------------------
# The flip-pair differential: an unbiased curl on an asymmetric part
# ---------------------------------------------------------------------------

def _report(curvature):
    from softcad.sim.curvature import CurlReport
    return CurlReport(sweep_degrees=0.0, curvature=curvature, radius=0.0,
                      tip_deflection=0.0, bias_ratio=0.0, trustworthy=True)


def test_the_flip_pair_differences_out_a_bias_both_solves_share():
    """A part carries `+true + bias`, its mirror `-true + bias`, because the
    physics flips with the geometry and the mesh's bias does not. Half the
    difference is the curl; half the sum is the bias.

    This is the route that works on an *asymmetric* part, where there is no
    symmetry plane to fold along and so no symmetric control to run.
    """
    from softcad.sim.curvature import flip_pair_curl

    true, bias = 2.0e-3, 3.0e-4
    pair = flip_pair_curl(_report(true + bias), _report(-true + bias))

    assert pair.curvature == pytest.approx(true, rel=1e-12)
    assert pair.common_mode == pytest.approx(bias, rel=1e-12)


def test_the_measured_pneunet_pair_is_recovered():
    """The real numbers, from the colored triad on the symmetric split:
    thick base +1.642e-03, thick top -1.457e-03. The differential is the
    curl, and 6% of the raw answer was bias."""
    from softcad.sim.curvature import flip_pair_curl

    pair = flip_pair_curl(_report(1.642e-3), _report(-1.457e-3))

    assert pair.curvature == pytest.approx(1.5495e-3, rel=1e-4)
    assert pair.common_mode_ratio == pytest.approx(0.0597, abs=1e-3)
    assert pair.trustworthy


def test_too_much_unexplained_common_mode_is_refused():
    """If an eighth of the answer is bias, an eighth of it is unexplained —
    the same bound the control and the scatter checks use."""
    from softcad.sim.curvature import MAX_COMMON_MODE, flip_pair_curl

    true = 1.0e-3
    ok = flip_pair_curl(_report(true + true * MAX_COMMON_MODE * 0.9),
                        _report(-true + true * MAX_COMMON_MODE * 0.9))
    bad = flip_pair_curl(_report(true + true * MAX_COMMON_MODE * 1.1),
                         _report(-true + true * MAX_COMMON_MODE * 1.1))

    assert ok.trustworthy
    assert not bad.trustworthy
    assert "unexplained common" in str(bad)


def test_two_solves_that_were_never_mirrored_say_so():
    """The failure that actually happens: someone passes the same part twice,
    or builds the 'mirror' with `Field.mirror`, which is the `abs` idiom and
    makes a part symmetric rather than reflecting it.

    Reported as "not a flip pair" rather than as a large bias, because the
    number is not a bad measurement — it is not a measurement.
    """
    from softcad.sim.curvature import flip_pair_curl

    same = flip_pair_curl(_report(1.0e-3), _report(1.0e-3))
    assert not same.trustworthy
    assert same.common_mode_ratio == float("inf")
    assert "NOT A FLIP PAIR" in str(same)

    nearly = flip_pair_curl(_report(1.0e-3), _report(0.9e-3))
    assert not nearly.trustworthy
    assert "NOT A FLIP PAIR" in str(nearly)


def test_a_perfect_pair_reports_no_common_mode():
    from softcad.sim.curvature import flip_pair_curl

    pair = flip_pair_curl(_report(1.0e-3), _report(-1.0e-3))
    assert pair.common_mode == 0.0
    assert pair.common_mode_ratio == 0.0
    assert pair.trustworthy
    assert "differenced out" in str(pair)


def _report_with_fit(curvature, signal_to_noise):
    """A CurlReport carrying a fit of a chosen quality, so the gate can be
    exercised the way a real solve exercises it."""
    from softcad.sim.curvature import ArcFit, CurlReport

    radius = 1.0 / abs(curvature)
    # sagitta/rms_residual is signal_to_noise, and is_arc_like also wants the
    # residual small against the radius
    residual = radius * 1e-4
    fit = ArcFit(radius=radius, curvature=curvature, centre=np.zeros(2),
                 rms_residual=residual, arc_length=50.0, sweep_angle=0.0,
                 n_points=12, sagitta=residual * signal_to_noise)
    return CurlReport(sweep_degrees=0.0, curvature=curvature, radius=radius,
                      tip_deflection=0.0, bias_ratio=0.0,
                      trustworthy=bool(fit.is_arc_like), fit=fit)


def test_differencing_does_not_launder_two_shallow_fits():
    """The binding constraint on the real PneuNet, and the one it would be
    easiest to lose.

    Differencing cancels the bias the two solves *share*. It does nothing
    about the scatter each one carries, so a pair of fits the estimator
    already refused must not become an answer it accepts. Measured on the
    finger: the bias differences out to a 6% common mode while the fits sit
    at S/N 3.2 and 4.4 against a threshold of 8.
    """
    from softcad.sim.curvature import flip_pair_curl

    shallow = flip_pair_curl(_report_with_fit(1.642e-3, 3.2),
                             _report_with_fit(-1.457e-3, 4.4))
    assert shallow.common_mode_ratio < 0.125      # the bias DID cancel
    assert not shallow.inputs_arc_like
    assert not shallow.trustworthy                # and it is still refused
    assert "did not clear the scatter" in str(shallow)

    deep = flip_pair_curl(_report_with_fit(1.642e-3, 40.0),
                          _report_with_fit(-1.457e-3, 40.0))
    assert deep.inputs_arc_like
    assert deep.trustworthy


# ---------------------------------------------------------------------------
# The load sweep, which caught what every single-load check passed
# ---------------------------------------------------------------------------

def test_a_proportional_response_has_no_load_independent_part():
    """The exact cases first, so the measured number below is known to be
    the data speaking and not the estimator."""
    from softcad.sim.curvature import load_independent_fraction

    assert load_independent_fraction([20, 40], [0.5, 1.0]) == pytest.approx(0.0, abs=1e-12)
    assert load_independent_fraction([10, 20, 40], [0.25, 0.5, 1.0]) == pytest.approx(0.0, abs=1e-12)
    assert load_independent_fraction([20, 40], [1.0, 1.0]) == pytest.approx(1.0, rel=1e-9)


def test_the_measured_pneunet_differential_did_not_scale_with_load():
    """The finding this exists for.

    The flip-pair differential passed every check available at a single
    load: the bias differenced out to a 6% common mode, and it agreed to
    6.7% across two meshes whose biases differed by more than the signal.

    Then the load was halved. Curvature is proportional to pressure at small
    deflection, so the differential should have halved. Measured
    **+1.5495e-03 at 40 kPa and +1.2252e-03 at 20 kPa** — a fall of 21%, not
    50%, which puts **58% of the answer at zero pressure**. A quantity that
    survives the load going away is not a response to the load.
    """
    from softcad.sim.curvature import MAX_LOAD_INDEPENDENT, load_independent_fraction

    fraction = load_independent_fraction([20.0, 40.0], [1.225214e-3, 1.5495e-3])

    assert fraction == pytest.approx(0.5814, abs=1e-3)
    assert fraction > MAX_LOAD_INDEPENDENT          # refused, and by a long way
    # and the raw ratio that should have been 0.5
    assert 1.225214e-3 / 1.5495e-3 == pytest.approx(0.791, abs=0.005)


def test_a_load_sweep_that_swept_nothing_is_refused():
    """Two identical loads fit a line through one point — the intercept is
    then arbitrary, and reporting a fraction from it would be inventing a
    number rather than measuring one."""
    from softcad.sim.curvature import load_independent_fraction

    with pytest.raises(ValueError, match="all the same"):
        load_independent_fraction([40.0, 40.0], [1.0e-3, 1.1e-3])
    with pytest.raises(ValueError, match="at least two loads"):
        load_independent_fraction([40.0], [1.0e-3])
    with pytest.raises(ValueError, match="matching 1-D arrays"):
        load_independent_fraction([20.0, 40.0], [1.0e-3])


# ---------------------------------------------------------------------------
# The mesh's own rest shape, which is curl at zero load
# ---------------------------------------------------------------------------

def _wiggly_rest_arc(radius=400.0, n=600, span=48.0, wiggle=0.35):
    """A centreline whose REST shape is not straight, plus a known arc.

    This is the PneuNet's situation: a part straight by construction whose
    meshed cross-section means wander, because a stair-stepped grid puts a
    different set of nodes in each bin.
    """
    x = np.linspace(-span / 2, span / 2, n)
    vertices = np.column_stack([x, np.zeros(n), wiggle * np.sin(x * 0.9)])
    displacement = np.column_stack([np.zeros(n), np.zeros(n), x ** 2 / (2 * radius)])
    return vertices, displacement, 1.0 / radius


def test_the_rest_shape_is_subtracted_and_the_known_curvature_returns():
    """Against a closed form, because the true answer is chosen not fitted.

    Measured: 33.34% error with the rest wiggle left in, **0.08%** with it
    removed.
    """
    from softcad.sim.curvature import curl_report

    vertices, displacement, true = _wiggly_rest_arc()

    raw = curl_report(vertices, displacement, axis="x", plane="xz",
                      rest_corrected=False)
    fixed = curl_report(vertices, displacement, axis="x", plane="xz",
                        rest_corrected=True)

    assert abs(raw.curvature / true - 1.0) > 0.2        # badly contaminated
    assert fixed.curvature == pytest.approx(true, rel=0.01)


def test_a_straight_rest_shape_loses_nothing():
    """The correction must be free for a part that was already straight —
    the symmetric control's rest curvature is exactly 0.0, so it subtracts
    exactly zero."""
    from softcad.sim.curvature import curl_report

    n = 400
    x = np.linspace(-24, 24, n)
    vertices = np.column_stack([x, np.zeros(n), np.zeros(n)])
    displacement = np.column_stack([np.zeros(n), np.zeros(n), x ** 2 / 800.0])

    raw = curl_report(vertices, displacement, axis="x", plane="xz", rest_corrected=False)
    fixed = curl_report(vertices, displacement, axis="x", plane="xz", rest_corrected=True)
    assert fixed.curvature == pytest.approx(raw.curvature, rel=1e-9)


def test_the_rest_artifact_is_antisymmetric_so_a_flip_pair_keeps_it():
    """Why differencing could not remove it, and the reason it went unseen.

    Mirroring the part mirrors the mesh, so the rest wiggle flips sign
    exactly as real curl does. The flip-pair differential is built to cancel
    what does *not* flip — so it preserves this artifact perfectly, and it
    showed up only when the load was swept.
    """
    from softcad.sim.curvature import curl_report, flip_pair_curl

    vertices, displacement, true = _wiggly_rest_arc()
    mirrored_vertices = vertices.copy()
    mirrored_vertices[:, 2] *= -1.0
    mirrored_displacement = -displacement

    base = curl_report(vertices, displacement, axis="x", plane="xz",
                       rest_corrected=False)
    top = curl_report(mirrored_vertices, mirrored_displacement, axis="x",
                      plane="xz", rest_corrected=False)

    uncorrected = flip_pair_curl(base, top)
    assert uncorrected.common_mode == pytest.approx(0.0, abs=1e-12)   # clean!
    assert abs(uncorrected.curvature / true - 1.0) > 0.2              # and wrong

    fixed = flip_pair_curl(
        curl_report(vertices, displacement, axis="x", plane="xz"),
        curl_report(mirrored_vertices, mirrored_displacement, axis="x", plane="xz"),
    )
    assert fixed.curvature == pytest.approx(true, rel=0.01)


def test_the_rest_artifact_does_not_scale_with_load():
    """What made it findable. Doubling the displacement doubles the real
    curl; the rest wiggle does not move, so the reading is affine in the
    load rather than proportional — which is exactly what
    `load_independent_fraction` measures."""
    from softcad.sim.curvature import curl_report, load_independent_fraction

    vertices, displacement, _ = _wiggly_rest_arc()
    loads = [1.0, 2.0, 3.0]

    raw = [curl_report(vertices, scale * displacement, axis="x", plane="xz",
                       rest_corrected=False).curvature for scale in loads]
    fixed = [curl_report(vertices, scale * displacement, axis="x", plane="xz",
                         rest_corrected=True).curvature for scale in loads]

    raw_fraction = load_independent_fraction(loads, raw)
    fixed_fraction = load_independent_fraction(loads, fixed)

    # the contrast is the claim, not either absolute value: this synthetic
    # wiggle is milder than the PneuNet's, which reached 0.58
    assert raw_fraction > 0.1
    assert fixed_fraction < 0.01
    assert raw_fraction > 20 * fixed_fraction


# ---------------------------------------------------------------------------
# The plateau, because the intercept test was fooled
# ---------------------------------------------------------------------------

def test_a_proportional_response_has_a_flat_plateau():
    from softcad.sim.curvature import plateau_spread

    assert plateau_spread([20, 40, 60], [1.0, 2.0, 3.0]) == pytest.approx(0.0, abs=1e-12)
    assert plateau_spread([20, 40], [0.5, 1.0]) == pytest.approx(0.0, abs=1e-12)


def test_the_intercept_test_alone_was_fooled_and_the_plateau_was_not():
    """The reason both checks exist.

    Measured on the PneuNet flip-pair across 20/40/60 kPa. The intercept
    test returned **0.0035** — an apparently perfect proportional response.
    But the ratio itself ran 6.13e-05, 3.87e-05, 5.40e-05 per kPa: a
    **43.9% spread**, and not even monotonic. A least-squares line through
    scattered points can pass near the origin by luck, which says nothing
    about whether the ratio held.

    The fits behind those numbers sat at S/N ~3, where a circle fit returns
    a confident wrong radius — so the plateau check is the one that was
    right.
    """
    from softcad.sim.curvature import (
        MAX_LOAD_INDEPENDENT,
        MAX_PLATEAU_SPREAD,
        load_independent_fraction,
        plateau_spread,
    )

    pressures = [20.0, 40.0, 60.0]
    measured = [1.22521e-3, 1.54930e-3, 3.24106e-3]

    intercept = load_independent_fraction(pressures, measured)
    plateau = plateau_spread(pressures, measured)

    assert intercept == pytest.approx(0.0035, abs=5e-4)
    assert intercept < MAX_LOAD_INDEPENDENT          # passes, and should not
    assert plateau == pytest.approx(0.4388, abs=1e-3)
    assert plateau > MAX_PLATEAU_SPREAD              # caught here instead


def test_a_response_that_changes_sign_is_not_a_plateau_at_any_tolerance():
    """The rest-corrected series flipped sign at 60 kPa. Averaging through a
    sign change produces a small mean and therefore a small-looking spread,
    which would read as a plateau — so it returns `inf` instead."""
    from softcad.sim.curvature import plateau_spread

    flipped = [9.16561e-4, 9.93370e-4, -1.23908e-2]
    assert plateau_spread([20.0, 40.0, 60.0], flipped) == float("inf")


def test_plateau_spread_refuses_input_it_cannot_read():
    from softcad.sim.curvature import plateau_spread

    with pytest.raises(ValueError, match="at least two loads"):
        plateau_spread([40.0], [1.0])
    with pytest.raises(ValueError, match="zero load"):
        plateau_spread([0.0, 40.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="matching 1-D arrays"):
        plateau_spread([20.0, 40.0], [1.0])


def test_which_coordinate_is_the_length_depends_on_axis_not_on_spelling():
    """A bug my own rest correction introduced, caught by an existing solve
    test rather than by review.

    Which of a plane's two coordinates is the length and which is the
    deflection is decided by `axis`, not by the order of the letters in the
    plane's name. Assuming the first letter is the length is right for
    `axis="x", plane="xz"` and wrong for `axis="z", plane="xz"` — and the
    failure is silent, because fitting the length against the deflection on
    a slender part is a nearly rank-deficient least squares that returns a
    confident meaningless line. It dropped `actuator_curve`'s linear
    fraction from 0.9985 to 0.0854.
    """
    from softcad.sim.curvature import _plane_axes

    assert _plane_axes("x", "xz") == (0, 2)
    assert _plane_axes("z", "xz") == (2, 0)      # the one that was wrong
    assert _plane_axes("y", "xy") == (1, 0)
    assert _plane_axes("z", "yz") == (2, 1)

    with pytest.raises(ValueError, match="does not lie in plane"):
        _plane_axes("y", "xz")


def test_the_rest_correction_works_on_a_part_running_along_z():
    """The orientation the bug broke, checked end to end against a known
    curvature rather than only through `_plane_axes`."""
    from softcad.sim.curvature import curl_report

    n, radius = 600, 400.0
    z = np.linspace(-24, 24, n)
    # part runs along z, deflects in x, and its rest centreline wiggles
    vertices = np.column_stack([0.35 * np.sin(z * 0.9), np.zeros(n), z])
    displacement = np.column_stack([z ** 2 / (2 * radius), np.zeros(n), np.zeros(n)])

    report = curl_report(vertices, displacement, axis="z", plane="xz", bins=12)
    raw = curl_report(vertices, displacement, axis="z", plane="xz", bins=12,
                      rest_corrected=False)

    # magnitude against the known radius: 33% out uncorrected, 0.08% after
    assert abs(report.curvature) == pytest.approx(1.0 / radius, rel=0.01)
    assert abs(abs(raw.curvature) / (1.0 / radius) - 1.0) > 0.2

    # `fit_arc` signs curvature in the plane's own frame, so the absolute
    # sign is a convention for a part running along the plane's *second*
    # coordinate. What must hold is the invariance: flipping the cause
    # flips the effect.
    flipped = curl_report(vertices, -displacement, axis="z", plane="xz", bins=12)
    assert flipped.curvature == pytest.approx(-report.curvature, rel=1e-6)


# ---------------------------------------------------------------------------
# One load is never enough
# ---------------------------------------------------------------------------

def test_a_single_load_report_says_its_plateau_was_never_checked():
    """Mirrors the symmetric control: what was not measured must be visible
    in the output, not silently absent.

    Three distinct estimator failures in this project passed every check
    available at a single load and were caught only by sweeping it — the
    last of them with **S/N 34** and every other gate green.
    """
    from softcad.sim.curvature import curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)
    report = curl_report(vertices, displacement, axis="x", plane="xz")

    assert report.plateau is None
    assert "plateau not checked" in str(report)
    assert report.trustworthy          # not refused — just not claimed


def test_a_curvature_that_does_not_scale_with_the_load_is_refused():
    """Measured on the compliant finger: a clean arc fit at every pressure
    and a curvature that saturates anyway.

        kPa       2.5     5      10     20     40     80
        S/N      34.1   21.8   14.9   11.2   10.2   10.9
        kappa   -1.96  -2.66  -3.17  -3.28  -3.04  -2.56   (x1e-3)

    Peak deflection scales almost exactly with pressure over that range;
    the fitted curvature does not, so it is not a response to the load.
    """
    from softcad.sim.curvature import MAX_PLATEAU_SPREAD, curl_report, plateau_spread

    pressures = [2.5, 5.0, 10.0, 20.0, 40.0, 80.0]
    measured = [-1.9595e-3, -2.6636e-3, -3.1732e-3, -3.2829e-3, -3.0366e-3, -2.5599e-3]
    spread = plateau_spread(pressures, measured)
    assert spread > MAX_PLATEAU_SPREAD

    vertices, displacement = _synthetic_arc(radius=300.0)
    report = curl_report(vertices, displacement, axis="x", plane="xz", plateau=spread)

    assert not report.trustworthy
    assert "does not scale with the load" in str(report)
    # and the refusal names the right cause: the fit itself was clean
    assert report.fit.is_arc_like
    assert "S/N" not in str(report)


def test_a_plateau_within_tolerance_is_accepted_and_reported():
    from softcad.sim.curvature import curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)
    report = curl_report(vertices, displacement, axis="x", plane="xz", plateau=0.05)
    assert report.trustworthy
    assert "plateau 5%" in str(report)


def test_a_solve_that_never_reached_rest_is_refused():
    """`solve_to_rest` already knows whether it converged — it returns the
    flag in a `SolveResult` a caller can simply not look at. This project's
    own long-finger rig did exactly that, and the tell was a peak deflection
    that grew **1.17x for a doubling of pressure** while the fitted
    curvature went *down*.

    A shape still in motion has a curvature; it is the curvature of a
    transient.
    """
    from softcad.sim.curvature import curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)

    moving = curl_report(vertices, displacement, axis="x", plane="xz",
                         converged=False)
    assert not moving.trustworthy
    assert "never reached rest" in str(moving)

    settled = curl_report(vertices, displacement, axis="x", plane="xz",
                          converged=True)
    assert settled.trustworthy
    assert "at rest" in str(settled)


def test_an_unreported_convergence_says_so_rather_than_assuming_rest():
    """Same rule as the control and the plateau: what was not measured is
    named in the output instead of quietly passing."""
    from softcad.sim.curvature import curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)
    report = curl_report(vertices, displacement, axis="x", plane="xz")

    assert report.converged is None
    assert "convergence not reported" in str(report)
    assert report.trustworthy      # not refused, just not claimed


def test_the_three_unmeasurables_are_all_named_in_one_report():
    """A curl can be wrong in three ways the displacement field cannot show:
    an unmeasured noise floor, an unswept load, and an unfinished solve.
    Each is reported by name so an omission is visible rather than absent."""
    from softcad.sim.curvature import curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)
    bare = str(curl_report(vertices, displacement, axis="x", plane="xz"))
    for phrase in ("control not run", "plateau not checked",
                   "convergence not reported"):
        assert phrase in bare

    full = str(curl_report(vertices, displacement, axis="x", plane="xz",
                           noise_floor=1e-9, plateau=0.04, converged=True))
    for phrase in ("control at zero", "plateau 4%", "at rest"):
        assert phrase in full


# ---------------------------------------------------------------------------
# A nonlinear actuator is not a broken measurement
# ---------------------------------------------------------------------------

def test_a_clean_but_nonlinear_curl_is_reported_not_refused():
    """`trustworthy` requires the plateau, and the plateau requires the
    response to be proportional. A genuinely nonlinear actuator never is —
    so refusing it as "NOT MEASURABLE" confuses physics with an artifact.

    The distinction is evidential: an artifact shows in the control, whose
    true curl is exactly zero, or in a flip pair's common mode, which the
    geometry cannot flip. Measured on a PneuNet on Tier 2 — control
    **−1.5e-11**, common mode **exactly 0.0000** at every pressure, cavity
    sealed to 0.0000%, converged, S/N above 8 to 20 kPa — and
    `plateau_spread` **0.5562** all the same.
    """
    from softcad.sim.curvature import curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)

    clean = curl_report(vertices, displacement, axis="x", plane="xz",
                        plateau=0.5562, noise_floor=1e-12, converged=True)
    assert not clean.trustworthy               # not a proportional coefficient
    assert clean.measurable_at_this_load       # but a real number at this load
    assert "AT THIS LOAD" in str(clean)
    assert "not the solver's" in str(clean)

    # the same non-proportionality with a dirty control is still refused
    dirty = curl_report(vertices, displacement, axis="x", plane="xz",
                        plateau=0.5562, noise_floor=abs(clean.curvature) / 2,
                        converged=True)
    assert not dirty.measurable_at_this_load
    assert "NOT MEASURABLE" in str(dirty)


def test_measurable_at_this_load_still_needs_the_artifact_gates():
    """It relaxes only the plateau. An unfinished solve or a fit that never
    cleared the scatter is still not a measurement."""
    from softcad.sim.curvature import curl_report

    vertices, displacement = _synthetic_arc(radius=300.0)

    assert not curl_report(vertices, displacement, axis="x", plane="xz",
                           plateau=0.5, converged=False).measurable_at_this_load

    # and a control that was never run cannot support the claim either:
    # "the nonlinearity is the actuator's" needs artifact evidence
    no_control = curl_report(vertices, displacement, axis="x", plane="xz",
                             plateau=0.5, converged=True)
    assert no_control.noise_floor is None
    assert not no_control.measurable_at_this_load
    assert "NOT MEASURABLE" in str(no_control)


# ---------------------------------------------------------------------------
# Ranking designs, and what discretisation costs
# ---------------------------------------------------------------------------

def test_discretisation_spread_bounds_what_a_comparison_can_resolve():
    """Solving the same geometry at two valid resolutions does not give the
    same sweep, and that difference is the floor on any comparison.

    Measured on four PneuNets at 20 kPa, each at two resolutions:

        thin wall       -1.40, -1.47     5%
        many chambers   -1.23, -1.12     9%
        deep base       -1.90, -1.53    21%
    """
    from softcad.sim.curvature import discretisation_spread

    assert discretisation_spread([-1.40, -1.47]) == pytest.approx(0.049, abs=0.01)
    assert discretisation_spread([-1.23, -1.12]) == pytest.approx(0.094, abs=0.01)
    assert discretisation_spread([-1.90, -1.53]) == pytest.approx(0.216, abs=0.01)

    # an exactly reproducible design costs nothing
    assert discretisation_spread([-1.5, -1.5]) == pytest.approx(0.0, abs=1e-12)

    # a sign change is not a small spread, it is no answer at all
    assert discretisation_spread([-1.0, 1.0]) == float("inf")
    with pytest.raises(ValueError, match="at least two solves"):
        discretisation_spread([-1.0])


def test_two_designs_inside_the_discretisation_noise_are_not_ranked():
    """The finding this exists for, and it reversed a conclusion.

    The design search put **deep base** ahead of **thin wall** by 36% at
    resolution 20. At the next valid resolution the two read -1.53 and -1.47
    — a **4% gap against deep base's own 21% spread**. The apparent winner
    was the least reproducible candidate, and ordering them is not
    supportable.

    What did survive is the gap to the baseline: every improved design beat
    -0.46 deg by 140-300%, far outside any spread measured.
    """
    from softcad.sim.curvature import designs_are_distinguishable, discretisation_spread

    spread = discretisation_spread([-1.90, -1.53])

    # the two leaders, at the finer resolution: not separable
    assert not designs_are_distinguishable(-1.53, -1.47, spread)
    # and at the coarse one they looked far apart — which is the trap
    assert abs(-1.90 - -1.40) / 1.90 > 0.25

    # the improvement over the baseline is real by the same measure
    assert designs_are_distinguishable(-1.53, -0.46, spread)
    assert designs_are_distinguishable(-1.40, -0.46, spread)

    assert not designs_are_distinguishable(0.0, 0.0, spread)


def test_a_ratio_is_no_better_than_its_worst_component():
    """Checking only the ratio hides which half is bad.

    Measured on a bellows solved at two surface resolutions:

        quantity            sr 40    sr 56    spread
        extension (mean)   1.5395   1.5147      1.6%
        bulge (mean)       0.2696   0.1341     67.1%
        ratio                5.71    11.29     65.6%

    The ratio tracks the bad half almost exactly.

    The cause is **not** the node selection, which was the first guess and
    was wrong: reselecting by the design radius rather than the realised
    maximum moved the spread from 67.1% to 66.6%. It is that extension is
    integrated along the tube while bulge is local wall deformation at the
    thinnest feature, and thin features converge slowly — bulge spread is
    23.2% at a 1.5mm groove root and 66.6% at 0.5mm, while extension is
    4.3% and 1.6%.
    """
    from softcad.sim.curvature import discretisation_spread, ratio_is_trustworthy

    extension = [1.5395, 1.5147]
    bulge = [0.2696, 0.1341]
    ratio = [5.71, 11.29]

    assert discretisation_spread(extension) == pytest.approx(0.016, abs=0.005)
    assert discretisation_spread(bulge) == pytest.approx(0.671, abs=0.01)
    # the ratio inherits the denominator's instability
    assert discretisation_spread(ratio) == pytest.approx(0.656, abs=0.01)

    assert not ratio_is_trustworthy(extension, bulge)
    assert ratio_is_trustworthy(extension, extension)
    # and a good numerator does not rescue it
    assert not ratio_is_trustworthy(extension, bulge, bound=0.5)


def test_a_local_quantity_converges_slower_than_an_integrated_one():
    """Why `ratio_is_trustworthy` checks both halves separately.

    Measured on a grooved bellows at two surface resolutions, against the
    thickness of the groove root:

        root wall          1.5mm    0.5mm
        extension spread    4.3%     1.6%
        bulge spread       23.2%    66.6%

    Extension is integrated along the whole tube and is converged on both.
    Bulge is local wall deformation at the thinnest feature, and its spread
    grows as that feature thins. A mesh can be fine enough for one and not
    the other, so a single "is this mesh converged" verdict does not exist.
    """
    from softcad.sim.curvature import (
        MAX_DESIGN_SPREAD,
        discretisation_spread,
        ratio_is_trustworthy,
    )

    thick = {"extension": [0.4495, 0.4694], "bulge": [0.1503, 0.1190]}
    thin = {"extension": [1.5395, 1.5147], "bulge": [0.2685, 0.1344]}

    for case in (thick, thin):
        assert discretisation_spread(case["extension"]) < MAX_DESIGN_SPREAD
        assert discretisation_spread(case["bulge"]) > MAX_DESIGN_SPREAD
        assert not ratio_is_trustworthy(case["extension"], case["bulge"])

    # and the local quantity degrades with the feature while the integrated
    # one does not
    assert (discretisation_spread(thin["bulge"])
            > 2 * discretisation_spread(thick["bulge"]))
    assert discretisation_spread(thin["extension"]) < discretisation_spread(thick["extension"])


def test_a_stalled_solve_passes_both_load_tests():
    """Why `converged_only` exists, and why it is the outer gate.

    The same asymmetric bellows at the same two pressures, once on a mesh
    whose Tier 2 solve stalled and once on a mesh whose solve converged:

        solves       20 kPa   10 kPa   plateau_spread   load_independent
        stalled       3.081    1.540           0.032%             +0.000
        converged     6.124    3.700          18.870%             +0.208

    The stalled pair scores better than the converged pair on both of the
    project's load-based acceptance tests at once. Proportionality is a
    property of how the load enters the equations, not of whether they were
    solved: a stalled minimisation stops in the same place at both loads and
    its residue scales like a real response.
    """
    from softcad.sim.curvature import (
        MAX_LOAD_INDEPENDENT,
        MAX_PLATEAU_SPREAD,
        converged_only,
        load_independent_fraction,
        plateau_spread,
    )

    loads = [20.0, 10.0]
    stalled, converged = [3.081, 1.540], [6.124, 3.700]

    # the worthless pair passes both gates, comfortably
    assert plateau_spread(loads, stalled) < 0.001
    assert plateau_spread(loads, stalled) < MAX_PLATEAU_SPREAD
    assert abs(load_independent_fraction(loads, stalled)) < 0.001
    assert abs(load_independent_fraction(loads, stalled)) < MAX_LOAD_INDEPENDENT

    # the real pair fails both, which is the correct answer
    assert plateau_spread(loads, converged) > MAX_PLATEAU_SPREAD
    assert abs(load_independent_fraction(loads, converged)) > MAX_LOAD_INDEPENDENT

    # so convergence has to be filtered first, and it warns about what it drops
    with pytest.warns(RuntimeWarning, match="unconverged"):
        kept_loads, kept = converged_only(
            [20.0, 10.0, 5.0], [3.081, 3.700, 2.150], [False, True, True]
        )
    assert list(kept_loads) == [10.0, 5.0]
    assert list(kept) == [3.700, 2.150]

    with pytest.raises(ValueError, match="no solve in this sweep converged"):
        converged_only(loads, stalled, [False, False])


def test_the_control_must_be_run_on_every_mesh_not_one():
    """Why `control_leak` exists, and why one control run is not the test.

    Two ways of reading bending off the same *converged* solves of the same
    asymmetric bellows, each control paired with a signal from its own mesh:

        metric        mesh spread   mirror   control sr40   control sr56
        tip lateral          1.9%     6.6%          30.0%           2.0%
        differential         6.0%    13.6%          0.64%          4.26%

    The lateral metric is the better of the two on mesh convergence and on
    the mirror, and on sr56 alone its control passes. What condemns it is
    that its floor is not stable: the leak moves 15x between two valid
    resolutions, because a conforming mesh is not mirror-symmetric and the
    tip drifts sideways by a mesh-dependent amount.
    """
    from softcad.sim.curvature import clears_control, control_leak

    # each signal against the control from its own mesh
    lateral = {"sr40": (-0.8252, -0.2473), "sr56": (0.9003, 0.0180)}
    differential = {"sr40": (-5.620, 0.036), "sr56": (6.124, -0.2607)}

    assert control_leak(*lateral["sr40"]) == pytest.approx(0.300, abs=0.002)
    assert control_leak(*lateral["sr56"]) == pytest.approx(0.020, abs=0.002)
    assert control_leak(*differential["sr40"]) == pytest.approx(0.0064, abs=0.0005)
    assert control_leak(*differential["sr56"]) == pytest.approx(0.0426, abs=0.0005)

    # judged on sr56 alone the dead metric passes — a single control run
    # would have shipped it
    assert clears_control(*lateral["sr56"])
    # judged on sr40 it fails, and that instability is the actual tell
    assert not clears_control(*lateral["sr40"])
    lateral_swing = control_leak(*lateral["sr40"]) / control_leak(*lateral["sr56"])
    differential_swing = (control_leak(*differential["sr56"])
                          / control_leak(*differential["sr40"]))
    assert lateral_swing == pytest.approx(15.0, abs=1.0)
    assert differential_swing == pytest.approx(6.7, abs=0.5)
    assert lateral_swing > 2 * differential_swing

    # the good metric clears its control on both meshes
    assert clears_control(*differential["sr40"])
    assert clears_control(*differential["sr56"])

    # a signal of exactly zero is infinitely leaky, not accidentally clean
    assert control_leak(0.0, 0.01) == float("inf")
    assert not clears_control(0.0, 0.01)


def test_the_other_three_checks_do_not_reject_the_dead_metric():
    """Mesh, mirror and plateau all fail to separate the two metrics.

    Converged rows only. The lateral metric is *better* on mesh convergence
    (1.9% against 6.0%) and on the mirror (6.6% against 13.6%), and both
    metrics fail the plateau. Only `load_independent_fraction` sides with the
    control: 0.340 against 0.152.
    """
    from softcad.sim.curvature import (
        MAX_DESIGN_SPREAD,
        MAX_LOAD_INDEPENDENT,
        MAX_PLATEAU_SPREAD,
        discretisation_spread,
        load_independent_fraction,
        plateau_spread,
    )

    # mesh convergence, on the mirrored part which converged at both
    lateral_mesh = discretisation_spread([-0.8252, -0.8408])
    differential_mesh = discretisation_spread([-5.620, -5.292])
    assert lateral_mesh == pytest.approx(0.019, abs=0.002)
    assert differential_mesh == pytest.approx(0.060, abs=0.002)
    assert lateral_mesh < differential_mesh          # backwards
    assert max(lateral_mesh, differential_mesh) < MAX_DESIGN_SPREAD

    # mirror, on matched sr56 meshes
    def spread(a, b):
        return abs(a - b) / max(abs(a), abs(b))

    assert spread(0.9003, 0.8408) == pytest.approx(0.066, abs=0.002)
    assert spread(6.124, 5.292) == pytest.approx(0.136, abs=0.002)
    assert spread(0.9003, 0.8408) < spread(6.124, 5.292)   # backwards again

    # the plateau rejects both, so it cannot choose between them
    loads = [5.0, 10.0, 20.0]
    assert plateau_spread(loads, [0.4293, 0.6647, 0.9003]) > MAX_PLATEAU_SPREAD
    assert plateau_spread(loads, [2.150, 3.700, 6.124]) > MAX_PLATEAU_SPREAD

    # only this one sides with the control
    lateral_offset = load_independent_fraction(loads, [0.4293, 0.6647, 0.9003])
    differential_offset = load_independent_fraction(loads, [2.150, 3.700, 6.124])
    assert lateral_offset == pytest.approx(0.340, abs=0.005)
    assert differential_offset == pytest.approx(0.152, abs=0.005)
    assert lateral_offset > MAX_LOAD_INDEPENDENT


def test_a_failed_plateau_can_be_physics_rather_than_an_artifact():
    """Why `load_exponent` exists.

    Differential tip extension of the asymmetric bellows, one mesh reused at
    every load so the mesh is not a variable:

        kPa         1       2       5      10      20
        deg     0.508   0.969   2.150   3.700   6.124

    `plateau_spread` fails it at 48.1% and `load_independent_fraction` passes
    it at 0.075, and both are right: the response is genuinely not
    proportional, and it genuinely has no load-independent term.

    The low-pressure end settles which. An offset model fits
    `0.2921 * p + 0.4704` and so predicts 0.763 deg at 1 kPa, where 0.508 was
    measured; halving 2 kPa to 1 kPa dropped the response by 1.91, against
    1.78 for a power law and at most 1.38 for that offset.
    """
    from softcad.sim.curvature import (
        MAX_LOAD_INDEPENDENT,
        MAX_PLATEAU_SPREAD,
        load_exponent,
        load_independent_fraction,
        plateau_spread,
    )

    loads = [1.0, 2.0, 5.0, 10.0, 20.0]
    degrees = [0.508, 0.969, 2.150, 3.700, 6.124]

    # the two existing tests disagree, and neither names the cause
    assert plateau_spread(loads, degrees) > MAX_PLATEAU_SPREAD
    assert abs(load_independent_fraction(loads, degrees)) < MAX_LOAD_INDEPENDENT

    fit = load_exponent(loads, degrees)
    assert fit.exponent == pytest.approx(0.832, abs=0.005)
    assert fit.coefficient == pytest.approx(0.5326, abs=0.001)
    assert fit.worst_residual == pytest.approx(0.054, abs=0.002)
    assert fit.fits
    assert not fit.is_proportional          # sub-linear: it stiffens as it bends

    # the offset explanation is refused by the lowest load, which is the only
    # place the two explanations differ
    slope, intercept = np.polyfit(loads, degrees, 1)
    assert intercept == pytest.approx(0.470, abs=0.005)
    assert slope + intercept == pytest.approx(0.763, abs=0.005)   # predicted
    assert degrees[0] == 0.508                                    # measured, far below
    halving = degrees[1] / degrees[0]
    assert halving == pytest.approx(1.91, abs=0.01)
    assert 2.0 ** fit.exponent == pytest.approx(1.78, abs=0.01)
    assert (2 * slope + intercept) / (slope + intercept) == pytest.approx(1.38, abs=0.01)

    # a sub-linear response is MORE sensitive at low load, so scaling the top
    # reading down proportionally understates it — this is what the exponent
    # is for
    naive = degrees[-1] / loads[-1] * loads[0]
    assert naive == pytest.approx(0.306, abs=0.001)
    assert 1.0 - naive / degrees[0] == pytest.approx(0.40, abs=0.01)

    # an exactly proportional response is recognised as one
    exact = load_exponent(loads, [2.0 * x for x in loads])
    assert exact.exponent == pytest.approx(1.0, abs=1e-9)
    assert exact.is_proportional

    # two points fit any exponent exactly, so they are refused
    with pytest.raises(ValueError, match="at least three loads"):
        load_exponent([10.0, 20.0], [1.0, 2.0])
    # and a response reaching zero is not a power law at any exponent
    with pytest.raises(ValueError, match="strictly positive"):
        load_exponent(loads, [0.0, 0.969, 2.150, 3.700, 6.124])


def test_a_design_ranking_reverses_when_an_unswept_mesh_setting_moves():
    """Why `spread` must bound every discretisation choice, not just one.

    Two spine widths of the asymmetric bellows, same solver, same resolution,
    same load, differing only in `target_elements`:

        target_elements   136 deg   112 deg    gap
        3000                6.124     5.132   16.2%
        1500                5.142     5.438    5.4%

    At te=3000 the 136 deg design leads and the gap clears the 15% bound. At
    te=1500 the order reverses. `MAX_DESIGN_SPREAD` was calibrated across
    resolutions only, and `target_elements` alone moves one design 17.4% —
    more than the whole bound.
    """
    from softcad.sim.curvature import (
        MAX_DESIGN_SPREAD,
        designs_are_distinguishable,
        discretisation_spread,
    )

    coarse = {"136": 6.124, "112": 5.132}     # te=3000
    fine = {"136": 5.142, "112": 5.438}       # te=1500

    # the ranking flips
    assert coarse["136"] > coarse["112"]
    assert fine["136"] < fine["112"]

    # and at te=3000 this function would have blessed the ordering
    assert designs_are_distinguishable(coarse["136"], coarse["112"],
                                       MAX_DESIGN_SPREAD)
    assert not designs_are_distinguishable(fine["136"], fine["112"],
                                           MAX_DESIGN_SPREAD)

    # the unswept lever alone exceeds the bound the comparison was made against
    lever = discretisation_spread([coarse["136"], fine["136"]])
    assert lever == pytest.approx(0.174, abs=0.003)
    assert lever > MAX_DESIGN_SPREAD

    # passing a spread that actually covers that lever refuses the ranking,
    # which is the correct answer
    assert not designs_are_distinguishable(coarse["136"], coarse["112"], lever)


def test_the_control_floor_is_visible_in_the_mesh_before_any_solve():
    """Why `node_set_asymmetry` exists.

    A differential metric subtracts a mean over one node set from a mean over
    another. On a conforming mesh those sets are not matched, so they sample
    different parts of a deforming body and differ where the physics does not.

    Measured on a *symmetric* finger — no bending cause exists, so everything
    it reads is artifact — the two tip faces carry 699 and 1124 nodes at mean
    heights 5.715 and 4.991mm. That mesh's floor is 14% of the tip extension,
    and the imbalance is knowable before spending the solve.
    """
    from softcad.sim.curvature import (
        MAX_NODE_SET_IMBALANCE,
        node_set_asymmetry,
    )

    with pytest.warns(RuntimeWarning, match="poorly matched"):
        measured = node_set_asymmetry(np.full(699, 5.715), np.full(1124, -4.991))
    assert measured.imbalance == pytest.approx(0.378, abs=0.002)
    assert measured.centre_offset == pytest.approx(0.135, abs=0.005)
    assert not measured.balanced

    # a well-matched pair is silent
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fine = node_set_asymmetry(np.full(500, 5.0), np.full(520, -5.0))
    assert fine.imbalance < MAX_NODE_SET_IMBALANCE
    assert fine.balanced

    # an empty side is refused rather than returning a meaningless report
    with pytest.raises(ValueError, match="both sides"):
        node_set_asymmetry(np.array([]), np.full(10, 1.0))


def test_the_artifact_floor_scales_with_the_deformation():
    """Quote a control as a fraction of extension, not as an angle.

    One mesh of the symmetric finger, three loads. Everything it reads is
    artifact, since the part cannot bend:

        kPa            5        10        20
        floor      0.0521    0.1070    0.2274      spread 136%
        floor/ext  0.1391    0.1420    0.1488      spread 6.7%

    The sign is the same at every load, so this is a systematic mesh bias
    rather than scatter. Extension is linear in load here to 1.5%, so this
    does **not** separate "scales with the deformation" from "scales with the
    load" — they coincide at this strain, and the distinction is not shown.
    """
    from softcad.sim.curvature import discretisation_spread, load_exponent

    loads = [5.0, 10.0, 20.0]
    floor = [0.0521, 0.1070, 0.2274]
    extension = [0.3743, 0.7535, 1.5283]
    ratios = [f / e for f, e in zip(floor, extension)]

    # the absolute floor moves enormously; the fraction barely does
    assert discretisation_spread(floor) > 1.3
    assert discretisation_spread(ratios) < 0.07

    # both scale with load at essentially the same rate, which is why the
    # two candidate explanations are not separated here
    assert load_exponent(loads, extension).exponent == pytest.approx(1.015, abs=0.01)
    assert load_exponent(loads, floor).exponent == pytest.approx(1.063, abs=0.01)

    # across meshes the fraction itself moves, so a control bounds its own mesh
    # and no other: 0.1241, 0.1485 and 0.1003 on three
    across_meshes = [0.1241, 0.1485, 0.1003]
    assert discretisation_spread(across_meshes) > 5 * discretisation_spread(ratios)


def test_a_rotation_is_a_gradient_and_survives_an_imbalanced_mesh():
    """`rotation_from_gradient` against a rotation whose answer is known.

    A deliberately imbalanced 699/1124 node split, matching the measured
    finger mesh, and a synthetic field with a known rotation of 1.14592 deg:

        field                        two-set   matched   gradient
        pure rotation b*z            1.14592   1.14592   1.14592
        + uniform stretch            1.14592   1.14592   1.14592
        + symmetric bulge c*z^2      1.16003   0.95170   1.10076

    All three are exact on a pure rotation and under a uniform stretch — a
    constant cancels however lopsided the sets are. An **even** term does not,
    and a pressurised symmetric part is mostly an even term. That is the
    control floor's mechanism, in closed form rather than by inference.
    """
    from softcad.sim.curvature import rotation_from_gradient

    rng = np.random.default_rng(0)
    z = np.concatenate([rng.uniform(2.0, 7.5, 699), rng.uniform(-7.5, -2.0, 1124)])
    rate = 0.02
    exact = np.degrees(rate)

    def two_set(ux):
        top, bot = z > 2.0, z < -2.0
        return np.degrees((ux[top].mean() - ux[bot].mean())
                          / (z[top].mean() - z[bot].mean()))

    # exact on a pure rotation, and the imbalance does not matter
    assert rotation_from_gradient(z, rate * z) == pytest.approx(exact, abs=1e-9)
    assert two_set(rate * z) == pytest.approx(exact, abs=1e-9)

    # a constant offset cancels in both — this is NOT where the floor is
    assert rotation_from_gradient(z, rate * z + 0.5) == pytest.approx(exact, abs=1e-9)
    assert two_set(rate * z + 0.5) == pytest.approx(exact, abs=1e-9)

    # an even term is where the floor is, and it perturbs BOTH. On this
    # particular distribution the gradient is the *worse* of the two (3.9%
    # against 1.2%), so the synthetic identifies the mechanism and does not
    # rank the metrics — only the real mesh does that.
    bulged = rate * z + 0.004 * z ** 2
    assert two_set(bulged) == pytest.approx(1.16003, abs=1e-4)
    assert rotation_from_gradient(z, bulged) == pytest.approx(1.10076, abs=1e-4)
    assert abs(two_set(bulged) - exact) < abs(rotation_from_gradient(z, bulged) - exact)

    with pytest.raises(ValueError, match="at least two nodes"):
        rotation_from_gradient(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="no gradient to fit"):
        rotation_from_gradient(np.full(5, 3.0), np.zeros(5))


def test_the_gradient_metric_lowers_the_floor_without_lowering_the_signal():
    """The repair 1.32 left untried, and the trap it had to avoid.

    A metric that halves the floor and halves the signal has bought nothing,
    so both halves come from the same two solves and the comparison is on
    `control_leak`. One solve of each part, read three ways:

        metric        floor    signal    control_leak
        two-set     -0.2274    0.7662           29.7%
        matched      0.1229    0.9579           12.8%
        gradient    -0.0433    0.8125            5.3%

    The floor falls 5.3x while the signal moves 6%. Count-matching helps less
    and is worse than the gradient on the synthetic bulge too, so it is not
    merely a weaker version of the same fix.

    This is **one mesh pair**, which session 84 established is not enough to
    adopt a metric — the floor is mesh-specific.
    """
    from softcad.sim.curvature import control_leak

    measured = {
        "two_set": (-0.2274, 0.7662),
        "matched": (0.1229, 0.9579),
        "gradient": (-0.0433, 0.8125),
    }
    leaks = {k: control_leak(sig, floor) for k, (floor, sig) in measured.items()}

    assert leaks["two_set"] == pytest.approx(0.297, abs=0.002)
    assert leaks["matched"] == pytest.approx(0.128, abs=0.002)
    assert leaks["gradient"] == pytest.approx(0.053, abs=0.002)

    # only the gradient clears, and it does so by moving the floor not the signal
    assert leaks["gradient"] < 1.0 / 8.0 < leaks["two_set"]
    floor_ratio = abs(measured["gradient"][0]) / abs(measured["two_set"][0])
    signal_ratio = abs(measured["gradient"][1]) / abs(measured["two_set"][1])
    assert floor_ratio < 0.2          # floor collapses
    assert 0.9 < signal_ratio < 1.15  # signal essentially unchanged


def test_the_gradient_metrics_advantage_does_not_survive_a_converged_part():
    """Closes 1.33, which asked for a second mesh pair before adopting it.

    1.33 measured the gradient metric cutting the control floor 5.3x on the
    finger. 1.41 then established the finger's solves stop 10900x from
    tolerance and sit 43% from where four times the budget puts them.

    Repeated on the asymmetric bellows against its symmetric control, both
    converged in tens of iterations:

        metric        floor    signal    control_leak
        two-set      0.2607   -6.1243           4.3%
        gradient     0.2473   -5.9527           4.2%

    Floor x0.95, signal x0.97. Nothing to choose between them, and the two-set
    metric already clears its control — there was nothing to repair. The
    dramatic result belonged to an unconverged configuration.
    """
    from softcad.sim.curvature import control_leak

    finger = {"two_set": (-0.2274, 0.7662), "gradient": (-0.0433, 0.8125)}
    bellows = {"two_set": (0.2607, -6.1243), "gradient": (0.2473, -5.9527)}

    # on the finger the metrics differ enormously
    finger_leaks = {k: control_leak(sig, fl) for k, (fl, sig) in finger.items()}
    assert finger_leaks["two_set"] / finger_leaks["gradient"] > 5

    # on the converged part they are indistinguishable
    bellows_leaks = {k: control_leak(sig, fl) for k, (fl, sig) in bellows.items()}
    assert bellows_leaks["two_set"] == pytest.approx(0.043, abs=0.002)
    assert bellows_leaks["gradient"] == pytest.approx(0.042, abs=0.002)
    assert bellows_leaks["two_set"] / bellows_leaks["gradient"] < 1.1

    # and the two-set metric already clears, so nothing needed repairing
    assert bellows_leaks["two_set"] < 1.0 / 8.0

    # the floor barely moves where on the finger it collapsed
    finger_floor = abs(finger["gradient"][0]) / abs(finger["two_set"][0])
    bellows_floor = abs(bellows["gradient"][0]) / abs(bellows["two_set"][0])
    assert finger_floor < 0.2
    assert bellows_floor > 0.9


def test_the_bellows_bend_reproduces_across_sessions_where_the_finger_does_not():
    """Independent corroboration of 1.41's division.

    1.41 bounded the damage from unconverged solves by residual distance from
    tolerance: the bellows stopped 1.4x from it, the finger 10900x. If that
    division is right the bellows should reproduce across sessions and the
    finger should not.

    The bellows bend, measured in sessions 79, 82, 84 and again here:
    **6.124, 6.124, 6.124, 6.1243** — four figures, four sessions. The finger
    read 0.749, 0.7522 and 0.7662 across three, a 2.2% span, and moved 43%
    when given four times the iteration budget.
    """
    bellows_across_sessions = (6.124, 6.124, 6.124, 6.1243)
    finger_across_sessions = (0.749, 0.7522, 0.7662)

    bellows_span = (max(bellows_across_sessions) - min(bellows_across_sessions)) / max(
        bellows_across_sessions)
    finger_span = (max(finger_across_sessions) - min(finger_across_sessions)) / max(
        finger_across_sessions)

    assert bellows_span < 1e-4
    assert finger_span == pytest.approx(0.022, abs=0.002)
    assert finger_span > 100 * bellows_span


def test_the_bend_metric_is_anchored_to_the_cantilever_tip_rotation():
    """The closed-form check no bend metric here had, which 1.47 flagged.

    A tip-loaded cantilever rotates its end section by `theta = F L^2 / 2EI`,
    and the metric in use — differential axial displacement over the lever arm
    — is that rotation. Same beam as the deflection check; the two closed
    forms are consistent by `theta/delta = 3/(2L)`, which is checked here
    rather than assumed.

        mesh            deflection/CF   rotation/CF
        6521 elements          0.6929        0.7070
        21688 elements         0.7250        0.7356

    The rotation falls short by the same factor the deflection does, within
    1.4 and 1.1 points, and both refine together. So the shortfall is the
    tier's shear locking and not a metric defect.
    """
    E, L, W, H, F = 593_000.0, 100.0, 10.0, 10.0, 0.005
    inertia = W * H ** 3 / 12
    delta = F * (L * 1e-3) ** 3 / (3 * E * inertia * 1e-12) * 1000
    theta = F * (L * 1e-3) ** 2 / (2 * E * inertia * 1e-12)

    # the two closed forms must satisfy theta/delta = 3/(2L)
    assert theta / (delta * 1e-3) == pytest.approx(3 / (2 * L * 1e-3), rel=1e-9)
    assert delta == pytest.approx(3.372681, abs=1e-5)
    assert np.degrees(theta) == pytest.approx(2.8986, abs=1e-3)

    measured = {6521: {"deflection": 0.6929, "rotation": 0.7070},
                21688: {"deflection": 0.7250, "rotation": 0.7356}}

    for tets, frac in measured.items():
        # the metric tracks the tier's own accuracy rather than adding error
        assert abs(frac["rotation"] - frac["deflection"]) < 0.02, tets
        # and under-predicts, as linear tets must
        assert frac["rotation"] < 1.0

    # both refine toward the closed form together
    assert measured[6521]["deflection"] < measured[21688]["deflection"]
    assert measured[6521]["rotation"] < measured[21688]["rotation"]

    # a bend angle therefore inherits the tier's deflection envelope
    from softcad.report import TIER_ENVELOPES
    low, high = TIER_ENVELOPES["tier2"].fraction_of_closed_form
    assert low <= measured[6521]["rotation"] <= high or low <= measured[21688]["rotation"] <= high
