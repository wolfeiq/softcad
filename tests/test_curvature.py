"""Arc fitting: measuring bend from a whole centreline rather than a tip.

Tip displacement samples the deformation at the one point where every
upstream error has accumulated and where mesh asymmetry is largest. These
pin an estimator that uses every node instead — and, more importantly, pin
the threshold below which it must refuse to answer, because a circle fit on
a too-shallow arc does not fail. It returns a confident wrong radius.
"""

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
