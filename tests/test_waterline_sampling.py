"""Signed sampled extents, with independent geometry rather than error bounds.

The reported ranges cover the recorded numerical root readings. They do not
claim to enclose a physical surface or its waterline; the missed-fin case below
deliberately demonstrates the distinction.
"""

from dataclasses import replace

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.waterline import FRESH_WATER_KG_M3, waterline


def _uniform(shape, rho=500.0):
    return shape.with_material(mfield.uniform(Material(name="reference", E=2e5, nu=0.45, rho=rho)))


def _check_error_decomposition(result, bottom, top, exact_root):
    """The CAD oracle supplies its own extrema and root, never sampled ones."""
    assert result.floats
    root_error = result.waterline_mm - exact_root
    bottom_error = result.sampled_bottom_mm - bottom
    top_error = result.sampled_top_mm - top
    assert result.draft_mm - (exact_root - bottom) == pytest.approx(root_error - bottom_error, abs=1e-10)
    assert result.freeboard_mm - (top - exact_root) == pytest.approx(top_error - root_error, abs=1e-10)
    assert result.grid is not None
    heights = result.grid.centres[result.grid.occupied] @ np.asarray(result.up)
    assert result.sampled_bottom_mm == pytest.approx(heights.min(), abs=1e-10)
    assert result.sampled_top_mm == pytest.approx(heights.max(), abs=1e-10)


def test_near_neutral_box_draft_error_changes_sign_and_clearance_stays_signed(near_neutral_sampling_bounds):
    rho = 995.0
    exact_draft = 40.0 * rho / FRESH_WATER_KG_M3
    exact_root = exact_draft - 20.0
    part = _uniform(sc.box((30.0, 30.0, 40.0)), rho)
    errors = []
    for resolution in (32, 48, 64):
        result = waterline(part, resolution=resolution, bounds=near_neutral_sampling_bounds)
        _check_error_decomposition(result, -20.0, 20.0, exact_root)
        errors.append(result.draft_mm - exact_draft)
        assert result.freeboard_mm < 0.0, "preserve the signed sampled result instead of clamping it"
        assert result.extent_source == "interior_centres"
        assert result.sampled_freeboard_range_mm[0] <= result.freeboard_mm <= result.sampled_freeboard_range_mm[1]
    assert min(errors) < 0.0 < max(errors), "a one-sided draft-error claim fails on this actual family"
    assert 20.0 - exact_root > 0.0, "negative sampled freeboard is not proof the true body is submerged"


@pytest.mark.parametrize("apex_down", [False, True])
def test_cone_uses_an_independent_volume_oracle_and_exposes_tip_sampling(apex_down):
    height, rho = 40.0, 800.0
    part = sc.cone(10.0, height)
    if apex_down:
        part = sc.rotate(part, "x", 180.0)
    ratio = rho / FRESH_WATER_KG_M3
    # Similar cones: V(d)/Vtotal=(d/H)^3 from the apex; the complement
    # supplies the upright cone, whose base is at -H/2.
    draft = height * (ratio ** (1 / 3) if apex_down else 1 - (1 - ratio) ** (1 / 3))
    result = waterline(_uniform(part, rho), resolution=48)
    _check_error_decomposition(result, -height / 2, height / 2, draft - height / 2)
    assert abs(result.waterline_mm - (draft - height / 2)) < height / 10, "coarse cone reference sanity check, not a universal error bound"
    assert result.extent_source == "interior_centres"
    assert result.sampled_top_mm <= height / 2 + 1e-6
    assert result.sampled_bottom_mm >= -height / 2 - 1e-6


def test_oblique_cube_root_uses_the_corner_tetrahedron_volume():
    side, rho = 20.0, 995.0
    up = np.ones(3) / np.sqrt(3)
    # At this density the above-water part is a corner tetrahedron. With
    # projected edge w=L/sqrt(3), its fraction is f^3/(6*w^3).
    fraction = rho / FRESH_WATER_KG_M3
    assert fraction > 5 / 6
    width = side / np.sqrt(3)
    freeboard = width * (6 * (1 - fraction)) ** (1 / 3)
    top = 3 * width / 2
    exact_root = top - freeboard
    result = waterline(_uniform(sc.box((side,) * 3), rho), resolution=32, up=up)
    _check_error_decomposition(result, -top, top, exact_root)
    assert abs(result.waterline_mm - exact_root) < side / 10, "reference-specific oblique-root sanity check"
    assert result.sampled_draft_range_mm[0] <= result.draft_mm <= result.sampled_draft_range_mm[1]


def test_unresolved_fin_can_lie_far_beyond_the_sampled_range_with_clear_shell():
    body = sc.box((10.0, 10.0, 10.0))
    fin = sc.box((0.2, 0.2, 20.0), center=(0.0, 0.0, 15.0))
    part = _uniform(body | fin)
    result = waterline(part, resolution=20, bounds=((-10., -10., -10.), (10., 10., 30.)))
    # The components only meet at z=5; their volumes add without overlap.
    required = (1000.0 + 0.2 * 0.2 * 20.0) * 500.0 / FRESH_WATER_KG_M3
    exact_root = -5.0 + required / 100.0
    assert -5.0 < exact_root < 5.0
    _check_error_decomposition(result, -5.0, 25.0, exact_root)
    assert result.sampling_shell_clear is True
    assert result.extent_source == "interior_centres"
    assert result.sampled_top_mm < 25.0 - 5 * result.cell_mm
    assert result.sampled_freeboard_range_mm[1] < 25.0 - exact_root


def test_partial_cell_fallback_is_named_even_when_no_selected_centre_is_inside():
    part = _uniform(sc.box((20.0, 20.0, 0.2)))
    result = waterline(part, resolution=10, bounds=((-10., -10., -10.), (10., 10., 10.)))
    assert result.floats
    assert result.extent_source == "partial_cells"
    selected = result.grid.centres[result.grid.occupied]
    assert np.all(np.asarray(part(selected)) > 0), "fallback centres need not lie in the CAD body"
    _check_error_decomposition(result, -0.1, 0.1, -0.1 + 0.2 * 500.0 / FRESH_WATER_KG_M3)
    assert result.sampled_top_mm > 0.1
    assert result.sampled_bottom_mm < -0.1


def test_exhausted_grid_growth_preserves_a_failed_shell_check():
    result = waterline(_uniform(sc.box((100.0,) * 3)), resolution=4,
                       bounds=((-1.,) * 3, (1.,) * 3), max_growths=0)
    assert result.floats
    assert result.sampling_shell_clear is False
    assert result.sampled_top_mm < 50.0
    assert result.sampled_freeboard_range_mm is not None, "a sampled range can exist without physical containment"


@pytest.fixture(scope="module")
def recorded_box():
    return waterline(_uniform(sc.box((10.0, 10.0, 20.0))), resolution=16)


def test_recorded_root_cannot_be_omitted_by_inconsistent_band_endpoints(recorded_box):
    result = replace(recorded_box, sampled_bottom_mm=-10.0, sampled_top_mm=10.0,
                     waterline_mm=4.0, band_low_mm=1.0, band_high_mm=2.0)
    assert result.sampled_freeboard_range_mm == (6.0, 9.0)
    assert result.sampled_draft_range_mm == (11.0, 14.0)


@pytest.mark.parametrize("changes", [{"floats": False}, {"waterline_mm": float("nan")},
                                     {"band_low_mm": float("nan")}, {"band_high_mm": float("inf")},
                                     {"sampled_bottom_mm": float("nan"), "sampled_top_mm": float("nan")}])
def test_unavailable_sampling_evidence_has_no_numeric_range(recorded_box, changes):
    result = replace(recorded_box, **changes)
    assert result.sampled_freeboard_range_mm is None
    assert result.sampled_draft_range_mm is None


def test_sampled_ranges_and_grid_gaps_do_not_change_with_vertical_origin(recorded_box):
    coarse = replace(recorded_box, waterline_mm=1.0, band_low_mm=1.0, band_high_mm=1.0,
                     sampled_bottom_mm=-10.0, sampled_top_mm=10.0)
    fine = replace(coarse, waterline_mm=2.0, band_low_mm=1.5, band_high_mm=2.5,
                   sampled_bottom_mm=-10.5, sampled_top_mm=10.5)
    def translated(result):
        return replace(result, waterline_mm=result.waterline_mm + 123.0,
                       band_low_mm=result.band_low_mm + 123.0, band_high_mm=result.band_high_mm + 123.0,
                       sampled_bottom_mm=result.sampled_bottom_mm + 123.0, sampled_top_mm=result.sampled_top_mm + 123.0)
    for result in (coarse, fine):
        moved = translated(result)
        assert moved.sampled_freeboard_range_mm == result.sampled_freeboard_range_mm
        assert moved.sampled_draft_range_mm == result.sampled_draft_range_mm
    for name in ("waterline_mm", "sampled_bottom_mm", "sampled_top_mm"):
        assert getattr(fine, name) - getattr(coarse, name) == getattr(translated(fine), name) - getattr(translated(coarse), name)


def test_flat_root_keeps_the_entire_recorded_reading_range():
    lower = sc.box((30.0, 30.0, 10.0), center=(0., 0., -20.))
    upper = sc.box((30.0, 30.0, 10.0), center=(0., 0., 20.))
    result = waterline(_uniform(lower | upper, FRESH_WATER_KG_M3 / 2), resolution=24)
    assert result.root_is_interval
    assert result.interval_mm > 10.0
    freeboard = result.sampled_freeboard_range_mm
    draft = result.sampled_draft_range_mm
    assert freeboard[1] - freeboard[0] == pytest.approx(result.interval_mm)
    assert draft[1] - draft[0] == pytest.approx(result.interval_mm)
    assert freeboard[0] <= result.freeboard_mm <= freeboard[1]
    assert draft[0] <= result.draft_mm <= draft[1]
