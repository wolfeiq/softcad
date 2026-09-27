"""Finite patterns must preserve the entire positioned source and its material."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material


def test_linear_pattern_keeps_positioned_instances_and_finite_extent():
    source = sc.box((2, 2, 2), center=(20, 3, 4))
    pattern = sc.linear_pattern(source, (1, 0, 0), spacing=10, count=3)
    centers = np.array([[20, 3, 4], [30, 3, 4], [40, 3, 4]])
    np.testing.assert_allclose(pattern(centers), -1)
    # There is no implicit copy before or after the authored finite sequence.
    np.testing.assert_allclose(pattern([[10, 3, 4], [50, 3, 4]]), 9)
    np.testing.assert_allclose(pattern([[19, 3, 4], [41, 3, 4]]), 0)


@pytest.mark.parametrize("spacing", [-4.0, 0.0, 4.0])
def test_linear_pattern_spanning_cells_matches_explicit_translations(spacing):
    source = sc.box((15, 8, 3), center=(-11, 7, 2)).rotate("z", 27)
    direction = np.array([1.0, 2.0, -2.0]) / 3
    pattern = sc.linear_pattern(source, direction * 7, spacing, 4)
    points = np.random.default_rng(10).uniform(-30, 30, size=(5, 7, 3))
    expected = np.minimum.reduce([
        np.asarray(source(points - i * spacing * direction)) for i in range(4)
    ])
    np.testing.assert_allclose(pattern(points), expected, atol=1e-5)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_circular_pattern_keeps_source_outside_zero_sector_about_any_axis(axis):
    center = np.array([7.0, -4.0, 2.0])
    i0, i1 = [i for i in range(3) if i != "xyz".index(axis)]
    source_center = center.copy()
    source_center[i1] += 10
    source = sc.sphere(1, center=source_center)
    pattern = sc.circular_pattern(source, 4, center=center, axis=axis)
    centers = np.tile(center, (4, 1))
    centers[:, i0] += [0, -10, 0, 10]
    centers[:, i1] += [10, 0, -10, 0]
    np.testing.assert_allclose(pattern(centers), -1, atol=1e-5)
    assert float(pattern(center)) == pytest.approx(9)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_circular_pattern_spanning_sectors_matches_explicit_rotations(axis):
    source = sc.box((15, 21, 8), center=(-11, 7, 2)).rotate("z", 27)
    center = (2, -3, 6)
    pattern = sc.circular_pattern(source, 5, center=center, axis=axis)
    points = np.random.default_rng(11).uniform(-30, 30, size=(5, 7, 3))
    expected = np.minimum.reduce([
        np.asarray(source.rotate(axis, 72 * i, center=center)(points))
        for i in range(5)
    ])
    np.testing.assert_allclose(pattern(points), expected, atol=2e-5)


def _graded_source():
    material = mfield.gradient(
        Material(name="soft", E=100, nu=0.2, rho=1000),
        Material(name="stiff", E=1000, nu=0.3, rho=1200),
        start=19, end=21, axis="x", mixing="reuss",
    )
    return sc.box((2, 2, 2), center=(20, 0, 0)).with_material(material)


def test_linear_pattern_material_follows_each_instance_and_keeps_mixing_law():
    source = _graded_source()
    pattern = sc.linear_pattern(source, (1, 0, 0), spacing=10, count=3)
    points = np.array([[19.5, 0, 0], [20.5, 0, 0]])
    for i in range(3):
        np.testing.assert_allclose(
            pattern.material.weights(points + [10 * i, 0, 0]),
            source.material.weights(points), atol=1e-6,
        )
    assert pattern.material.mixing == "reuss"
    assert pattern.material.palette == source.material.palette


def test_circular_pattern_material_follows_the_rotated_source_frame():
    source = _graded_source().rotate("z", 90)
    pattern = sc.circular_pattern(source, count=4)
    points = np.array([[0, 19.5, 0], [0, 20.5, 0]])
    for i in range(4):
        angle = i * np.pi / 2
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        np.testing.assert_allclose(
            pattern.material.weights(points @ rotation.T),
            source.material.weights(points), atol=1e-5,
        )


def test_overlapping_pattern_material_uses_the_same_instance_as_geometry():
    source = sc.box((12, 4, 4), center=(20, 0, 0)).with_material(
        _graded_source().material
    )
    pattern = sc.linear_pattern(source, (1, 0, 0), spacing=4, count=3)
    points = np.array([[15, 0, 0], [23, 0, 0], [31, 0, 0]])
    local = points[:, None, :] - np.array([[0, 0, 0], [4, 0, 0], [8, 0, 0]])
    winner = np.argmin(np.asarray(source(local)), axis=1)
    expected = source.material.weights(local[np.arange(len(points)), winner])
    np.testing.assert_allclose(pattern.material.weights(points), expected)


def test_patterns_remain_jittable_and_differentiable_for_single_points():
    source = _graded_source()
    for pattern in (sc.linear_pattern(source, (1, 0, 0), 10, 3),
                    sc.circular_pattern(source, 4)):
        point = jnp.array([21.5, 0.0, 0.0])
        assert float(jax.jit(pattern)(point)) == pytest.approx(0.5)
        np.testing.assert_allclose(jax.grad(pattern)(point), [1, 0, 0], atol=1e-6)
        np.testing.assert_allclose(jax.jit(pattern.material.weights)(point), [0, 1])


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_patterns_refuse_invalid_counts(count):
    with pytest.raises(ValueError, match="positive integer"):
        sc.linear_pattern(sc.sphere(1), (1, 0, 0), 3, count)
    with pytest.raises(ValueError, match="positive integer"):
        sc.circular_pattern(sc.sphere(1), count)


@pytest.mark.parametrize("direction", [(0, 0, 0), (1, 2), (np.nan, 1, 0)])
def test_linear_pattern_refuses_undefined_direction(direction):
    with pytest.raises(ValueError, match="finite nonzero 3-vector"):
        sc.linear_pattern(sc.sphere(1), direction, 3, 2)
