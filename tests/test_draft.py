"""Draft angle — the magnitude where `detect_undercuts` keeps only the sign.

A wall parallel to the draw direction cannot release however cleanly it
passes an undercut check, so a mold needs the angle. These pin it against
exact geometry, and against the one statistic that must not be used to
decide on it.
"""

import numpy as np
import pytest

import softcad as sc
import softcad.fields.transform as T
from softcad.fab.mold import (
    DRAFT_PERCENTILE,
    detect_undercuts,
    draft_angles,
)


def test_a_sphere_matches_the_analytic_draft_everywhere():
    """For a sphere drawn along z, the surface normal is radial, so the
    draft at any point is exactly `90 - polar angle`. That is a closed form
    holding over the whole surface rather than at a few faces."""
    report = draft_angles(sc.sphere(10.0), resolution=56)

    radius = np.linalg.norm(report.points, axis=1)
    polar = np.degrees(np.arccos(
        np.clip(np.abs(report.points[:, 2]) / np.maximum(radius, 1e-9), -1, 1)))
    predicted = 90.0 - polar

    error = np.abs(report.angles - predicted)
    assert error.max() < 0.01
    assert error.mean() < 0.001


@pytest.mark.parametrize("phi", [5.0, 15.0, 30.0])
def test_a_rotated_cube_puts_its_faces_where_the_geometry_says(phi):
    """A cube rotated `phi` about y and drawn along z has faces at 0,
    `+/-phi` and `90-phi` degrees of draft — the side walls gaining draft on
    one side and becoming undercuts on the other. Exact, and it tests the
    sign as well as the magnitude."""
    report = draft_angles(T.rotate(sc.box((20, 20, 20)), "y", phi), resolution=56)
    angles = report.angles

    for expected in (0.0, phi, -phi, 90.0 - phi):
        cluster = angles[np.abs(angles - expected) < 2.0]
        assert len(cluster) > 100, f"no face found near {expected}"
        assert float(np.median(cluster)) == pytest.approx(expected, abs=0.01)

    # and nearly every sample belongs to one of those faces
    covered = sum(int(np.sum(np.abs(angles - e) < 2.0))
                  for e in (0.0, phi, -phi, 90.0 - phi))
    assert covered / len(angles) > 0.95


def test_the_minimum_overshoots_where_the_percentile_is_exact():
    """Why `passes` decides on `critical`.

    A cube rotated 30 degrees has a worst true draft of exactly -30. The
    On this frozen historical domain the 5th percentile reports -30.000,
    while the minimum is about -34.24. The overshoot depends on lattice phase:
    authored automatic bounds give a different minimum for the same part.
    `detect_undercuts` already documents that those points always exist on a
    discretely sampled surface.
    """
    bounds = ((-13.821681864235055, -10.364741641337385, -13.821681864235055),
              (13.821681864235055, 10.364741641337384, 13.821681864235055))
    report = draft_angles(T.rotate(sc.box((20, 20, 20)), "y", 30.0),
                          resolution=48, bounds=bounds)

    assert report.critical == pytest.approx(-30.0, abs=0.05)
    assert report.minimum < -33.0
    assert report.minimum < report.critical - 3.0


def test_vertical_walls_have_no_draft_and_are_reported_so():
    """The case the check exists for: a plain box draws at nothing, and no
    percentile choice rescues it because the walls really are vertical."""
    report = draft_angles(sc.box((20, 20, 20)), resolution=48)

    assert report.critical == pytest.approx(0.0, abs=0.01)
    assert report.median == pytest.approx(0.0, abs=0.01)
    assert not report.passes(1.0)
    assert report.fraction_below(1.0) > 0.4
    assert "insufficient draft" in report.summary(1.0)


def test_a_sphere_draws_where_a_box_does_not():
    """A sanity contrast at the same requirement — a curved part has draft
    almost everywhere and a prismatic one has none."""
    sphere = draft_angles(sc.sphere(10.0), resolution=48)
    box = draft_angles(sc.box((20, 20, 20)), resolution=48)

    assert sphere.median > 25.0
    assert box.median == pytest.approx(0.0, abs=0.01)
    assert sphere.fraction_below(1.0) < box.fraction_below(1.0)


def test_negative_draft_agrees_with_the_undercut_detector():
    """Second method: `detect_undercuts` measures the same geometry keeping
    only the sign, so the share of surface it flags must track the share
    with negative draft. Two functions, one fact."""
    part = T.rotate(sc.box((20, 20, 20)), "y", 30.0)

    draft = draft_angles(part, resolution=48)
    undercut = detect_undercuts(part, resolution=48)

    negative = float(np.mean(draft.angles < -1.0))
    assert undercut.fraction == pytest.approx(negative, abs=0.05)
    assert not undercut.is_moldable            # both agree it will not draw


def test_passes_uses_the_percentile_not_the_minimum():
    """Pinned directly, because the distinction is the whole point: a part
    whose minimum fails and whose percentile clears must pass."""
    report = draft_angles(sc.sphere(10.0), resolution=48)
    assert report.minimum < 2.0                # a few grazing samples
    assert report.critical > 3.0
    assert report.passes(3.0)
    assert not report.passes(report.critical + 1.0)


def test_an_empty_surface_is_handled():
    """A field with nothing near the sampled box returns no samples rather
    than raising, and reports nan instead of a confident zero."""
    far = sc.sphere(1.0)
    report = draft_angles(far, bounds=((100.0, 100.0, 100.0), (110.0, 110.0, 110.0)),
                          resolution=8)
    assert len(report.angles) == 0
    assert not np.isfinite(report.critical)
    assert report.summary() == "no surface sampled"


def test_the_percentile_is_where_it_is_documented():
    assert DRAFT_PERCENTILE == 5.0
