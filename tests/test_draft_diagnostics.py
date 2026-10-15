"""Independent tiny analytic oracles for nominal draft-angle sampling."""

import jax.numpy as jnp
import numpy as np
import pytest

import softcad as sc
from softcad.fab.mold import parting_plane, sample_draft_angles
from softcad.fields.core import Field


def angle_at(report, point):
    rows = np.all(np.isclose(report.points, point, atol=1e-8), axis=1)
    assert rows.sum() == 1, point
    return report.angles[rows][0]


def test_box_face_interiors_have_independent_parallel_and_perpendicular_angles():
    sampled = sample_draft_angles(sc.box((2, 2, 2)), resolution=9,
                                 bounds=((-2, -2, -2), (2, 2, 2)))
    for sign in [-1, 1]:
        assert angle_at(sampled, [0, 0, sign]) == pytest.approx(90, abs=1e-4)
        assert angle_at(sampled, [sign, 0, .5]) == pytest.approx(0, abs=1e-4)
        assert angle_at(sampled, [sign, 0, -.5]) == pytest.approx(0, abs=1e-4)


@pytest.mark.parametrize("scale", [1, 1e-14])
def test_scaled_linear_plane_has_same_signed_30_degree_normal_angles(scale):
    plane = Field(lambda p: scale * (np.sqrt(3) / 2 * p[..., 0] + .5 * p[..., 2]))
    sampled = sample_draft_angles(plane, resolution=8, bounds=((-1, -1, -1), (1, 1, 1)))
    expected = np.sign(sampled.points[:, 2]) * 30
    assert len(expected) > 0
    np.testing.assert_allclose(sampled.angles, expected, atol=.001)
    assert sampled.invalid_normal_count == sampled.invalid_field_count == 0


def test_sphere_poles_diagonals_and_offset_parting_have_known_signs():
    bounds = ((-1.5, -1.5, -1.5), (1.5, 1.5, 1.5))
    sampled = sample_draft_angles(sc.sphere(1), resolution=7, bounds=bounds)
    for sign in [-1, 1]:
        assert angle_at(sampled, [0, 0, sign]) == pytest.approx(90, abs=1e-4)
        assert angle_at(sampled, [.5, 0, .5 * sign]) == pytest.approx(45, abs=1e-4)
    shifted = sample_draft_angles(sc.sphere(1), parting_plane("z", 2), resolution=7, bounds=bounds)
    assert angle_at(shifted, [0, 0, 1]) == pytest.approx(-90, abs=1e-4)
    assert angle_at(shifted, [0, 0, -1]) == pytest.approx(90, abs=1e-4)


def test_zero_gradient_is_invalid_rather_than_valid_zero_draft():
    flat = Field(lambda p: jnp.zeros(p.shape[:-1]))
    sampled = sample_draft_angles(flat, resolution=8, bounds=((-1,-1,-1),(1,1,1)))
    assert sampled.sample_count == sampled.invalid_normal_count == 8 ** 3
    assert sampled.valid_normal_count == len(sampled.angles) == 0


def test_nonfinite_field_coverage_is_visible_instead_of_silent_empty_sampling():
    invalid = Field(lambda p: jnp.full(p.shape[:-1], jnp.nan))
    sampled = sample_draft_angles(invalid, resolution=8, bounds=((-1,-1,-1),(1,1,1)))
    assert sampled.invalid_field_count == 8 ** 3
    assert sampled.valid_normal_count == 0


def test_empty_band_and_degenerate_pull_remain_distinguishable():
    bounds = ((-1,-1,-1),(1,1,1))
    empty = sample_draft_angles(Field(lambda p: jnp.full(p.shape[:-1], 100)), resolution=8, bounds=bounds)
    assert empty.sample_count == empty.valid_normal_count == empty.invalid_normal_count == empty.invalid_field_count == 0
    flat_pull = Field(lambda p: jnp.ones(p.shape[:-1]))
    invalid_pull = sample_draft_angles(sc.sphere(1), flat_pull, resolution=8, bounds=bounds)
    assert invalid_pull.sample_count > 0
    assert invalid_pull.sample_count == invalid_pull.invalid_normal_count
    assert invalid_pull.valid_normal_count == 0


def test_parting_plane_samples_are_counted_and_documented():
    report = sample_draft_angles(sc.box((2,2,2)), resolution=9, bounds=((-2,-2,-2),(2,2,2)))
    assert report.parting_line_count > 0
    assert report.sample_count == (report.valid_normal_count + report.invalid_normal_count
                                   + report.parting_line_count)


@pytest.mark.parametrize("resolution", [1, True, 8.5])
def test_invalid_sampling_resolution_is_rejected_before_grid_allocation(resolution):
    with pytest.raises(ValueError):
        sample_draft_angles(sc.sphere(1), resolution=resolution, bounds=((-2,-2,-2),(2,2,2)))


@pytest.mark.parametrize("bounds", [((0,0,0),(0,1,1)), ((0,0),(1,1)),
                                    ((0,0,0),(float('inf'),1,1))])
def test_invalid_bounds_do_not_generate_misleading_samples(bounds):
    with pytest.raises(ValueError):
        sample_draft_angles(sc.sphere(1), resolution=8, bounds=bounds)
