"""Cure shrinkage compensation.

The arithmetic is easy; the datasheet is not. Shrinkage is quoted both
linearly and volumetrically, the two differ by about three, and picking
wrong scales the mold by that factor while producing a perfectly ordinary
looking mold. These pin that guard, the compensation form, and the round
trip that proves the compensation actually closes.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.fab.shrinkage import (
    MAX_PLAUSIBLE_LINEAR_SHRINKAGE,
    compensate,
    compensation,
    cure,
    linear_from_volumetric,
    part_centre,
    volumetric_from_linear,
)
from softcad.fields.transform import scale as raw_scale


@pytest.fixture(scope="module")
def part():
    """Deliberately off-centre: a part drawn at the origin would hide the
    difference between scaling about the origin and about the part."""
    return sc.box((20, 30, 40), center=(5, -3, 35))


def _face_x(field, y, z, lo=1.0, hi=60.0, iterations=200):
    """Locate the +x surface by bisecting the zero level set.

    **Bounds sampling is not good enough to check this**, which was measured
    rather than assumed: a `tight_bounds` comparison of the compensate/cure
    round trip reported exactly 0.000e+00 while the level set was actually
    2.6e-3 mm out. The quantisation that hid the error was present in both
    sides of the comparison and cancelled.
    """
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if float(field(np.array([[mid, y, z]]))[0]) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_volumetric_is_about_three_times_linear():
    """The whole reason `kind` is required."""
    for linear in (0.001, 0.005, 0.01, 0.02):
        volumetric = volumetric_from_linear(linear)
        assert 2.9 < volumetric / linear < 3.0


def test_the_two_conventions_round_trip_exactly():
    for linear in (0.0001, 0.001, 0.01, 0.03):
        assert linear_from_volumetric(volumetric_from_linear(linear)) == pytest.approx(
            linear, rel=1e-12
        )


def test_kind_is_required_and_has_no_default():
    """There is no safe guess between two conventions that differ by three,
    so the caller has to name one and therefore has to read the datasheet."""
    with pytest.raises(TypeError):
        compensation(0.01)                      # no default
    with pytest.raises(ValueError, match="3x|no default"):
        compensation(0.01, "percent")


def test_a_volumetric_figure_passed_as_linear_is_refused():
    """5% linear is 14% by volume, which no castable elastomer does. Refused
    rather than warned: the failure is a mold cut about three times too
    large, and it looks entirely normal."""
    with pytest.raises(ValueError) as excinfo:
        compensation(0.09, "linear")
    message = str(excinfo.value)
    assert "volumetric" in message
    assert "kind='volumetric'" in message               # tells you the fix
    assert "three times" in message                     # and why it matters


def test_percentages_are_refused_as_fractions():
    """3% is 0.03. A bare 3 would be a 300% shrinkage."""
    with pytest.raises(ValueError, match="fraction"):
        compensation(3.0, "volumetric")
    with pytest.raises(ValueError, match="fraction"):
        compensation(-0.01, "linear")


def test_the_factor_is_the_reciprocal_not_one_plus_s():
    """`1/(1-s)` undoes a shrinkage of `s`; `1+s` only does so to first
    order, leaving `s^2` — 0.09 mm on a 100 mm part at 3%, which is inside a
    mold register's fit tolerance."""
    for s in (0.005, 0.01, 0.03):
        result = compensation(s, "linear")
        assert result.factor == pytest.approx(1.0 / (1.0 - s), rel=1e-12)
        assert result.round_trip_error < 1e-15

        naive_residual = abs((1.0 + s) * (1.0 - s) - 1.0)
        assert naive_residual == pytest.approx(s ** 2, rel=1e-9)
        assert naive_residual > 1e-5            # far above the exact form's


def test_compensation_reports_the_other_convention():
    result = compensation(0.03, "volumetric")
    # 3% by volume is 1.010% linear -- the factor of ~3 that makes the
    # convention worth being strict about
    assert result.linear == pytest.approx(0.0101017, abs=1e-6)
    assert result.volumetric == pytest.approx(0.03, rel=1e-9)
    assert result.factor == pytest.approx(1.010205, abs=1e-5)
    assert result.mold_dimension(100.0) == pytest.approx(101.0205, abs=1e-3)


@pytest.mark.parametrize("shrinkage,kind", [
    (0.001, "linear"), (0.01, "linear"), (0.045, "linear"), (0.03, "volumetric"),
])
def test_curing_a_compensated_part_returns_the_nominal_geometry(part, shrinkage, kind):
    """The invariance that makes the compensation believable, checked on the
    level set rather than on sampled bounds."""
    nominal = _face_x(part, -3.0, 35.0)
    restored = _face_x(cure(compensate(part, shrinkage, kind), shrinkage, kind),
                       -3.0, 35.0)
    assert restored == pytest.approx(nominal, abs=1e-9)


def test_the_compensated_face_sits_where_the_factor_says(part):
    """Against the closed form, not just against itself: an inverse pair can
    both be wrong and still round-trip."""
    for shrinkage, kind in ((0.001, "linear"), (0.01, "linear"), (0.03, "volumetric")):
        factor = compensation(shrinkage, kind).factor
        face = _face_x(compensate(part, shrinkage, kind), -3.0, 35.0)
        assert face == pytest.approx(5.0 + 10.0 * factor, abs=1e-5)


def test_the_part_grows_in_place_rather_than_moving(part):
    """Scaling a field about the origin translates anything not drawn there.
    A chamber at z=35 scaled 1.01 about the origin lands at 35.35 — grown
    *and* moved relative to the parting plane and registration pins."""
    before = part_centre(part)
    after = part_centre(compensate(part, 0.01, "linear"))
    assert np.abs(after - before).max() < 1e-6

    about_origin = part_centre(raw_scale(part, compensation(0.01, "linear").factor))
    assert np.abs(about_origin - before).max() > 0.3        # the bug avoided


def test_part_centre_is_refined_past_the_sampling_grid(part):
    """The grid estimate carries about a cell of quantisation, and the
    compensate/cure pair estimates the centre from different geometry — two
    estimates disagreeing by `e` scale about different points and leave
    `(k-1)*e` in the round trip."""
    centre = part_centre(part)
    assert centre == pytest.approx([5.0, -3.0, 35.0], abs=1e-5)


def test_compensating_by_zero_is_the_identity(part):
    nominal = _face_x(part, -3.0, 35.0)
    assert compensation(0.0, "linear").factor == 1.0
    assert _face_x(compensate(part, 0.0, "linear"), -3.0, 35.0) == pytest.approx(
        nominal, abs=1e-9
    )


def test_the_threshold_is_where_it_is_documented():
    assert MAX_PLAUSIBLE_LINEAR_SHRINKAGE == 0.05
    compensation(0.05, "linear")                # at the limit, allowed
    with pytest.raises(ValueError):
        compensation(0.0501, "linear")
