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
