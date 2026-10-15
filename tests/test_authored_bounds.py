"""Authored envelopes preserve disconnected geometry without claiming accuracy."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from softcad.fields.core import Field
from softcad.fields import primitives as p
from softcad.fields import ops
from softcad.mesh.marching_cubes import _auto_bounds, marching_cubes
from softcad.sim.tetmesh import tight_bounds


def encloses(bounds, points):
    assert bounds is not None
    lo, hi = np.asarray(bounds)
    points = np.asarray(points)
    assert np.all(points >= lo - 1e-5), (bounds, points)
    assert np.all(points <= hi + 1e-5), (bounds, points)


@pytest.mark.parametrize("field,extents", [
    (p.box((6, 8, 10)), (3, 4, 5)),
    (p.sphere(3), (3, 3, 3)),
    (p.cylinder(3, 10), (3, 3, 5)),
    (p.cone(3, 10), (3, 3, 5)),
    (p.torus(8, 2), (10, 10, 2)),
])
def test_primitive_outer_envelopes(field, extents):
    bounds = field.sublevel_bounds()
    encloses(bounds, [-np.array(extents), extents])
    np.testing.assert_allclose(bounds, [-np.array(extents), extents], atol=1e-5)
    assert isinstance(bounds, tuple) and isinstance(bounds[0], tuple)


def test_automatic_bounds_include_distant_unequal_solids():
    # The previous expanding sampler stopped around the origin sphere.
    field = p.sphere(2) | p.box((6, 8, 10), center=(1000, -200, 50))
    for bounds in (_auto_bounds(field), tight_bounds(field)):
        encloses(bounds, [(-2, -2, -2), (1003, -196, 55), (997, -204, 45)])


def test_linear_pattern_mesh_retains_all_three_authored_copies():
    field = ops.linear_pattern(p.box((6, 8, 10)), (1, 0, 0), 14, 3)
    mesh = marching_cubes(field, resolution=(56, 32, 32))
    components = sorted(mesh.split(only_watertight=False), key=lambda m: m.centroid[0])
    assert len(components) == 3
    assert all(m.is_watertight for m in components)
    np.testing.assert_allclose([m.centroid for m in components],
                               [[0, 0, 0], [14, 0, 0], [28, 0, 0]], atol=0.1)


def test_nested_pattern_negative_spacing_and_translation():
    field = ops.linear_pattern(p.sphere(1), (1, 0, 0), -100, 3)
    field = ops.linear_pattern(field, (0, 1, 0), 30, 2).translate((40, 50, 60))
    encloses(field.sublevel_bounds(), [(-161, 49, 59), (41, 81, 61)])
    np.testing.assert_allclose(field.sublevel_bounds(),
                               [[-161, 49, 59], [41, 81, 61]], atol=1e-5)


@pytest.mark.parametrize("axis,centers", [
    ("z", [[10, 0, 0], [0, 10, 0], [-10, 0, 0], [0, -10, 0]]),
    ("y", [[10, 0, 0], [0, 0, 10], [-10, 0, 0], [0, 0, -10]]),
    ("x", [[0, 10, 0], [0, 0, 10], [0, -10, 0], [0, 0, -10]]),
])
def test_circular_pattern_all_axes(axis, centers):
    field = ops.circular_pattern(p.sphere(1, center=centers[0]), 4, axis=axis)
    assert np.all(np.asarray(field(centers)) < 0)
    points = np.concatenate([np.asarray(centers) - 1, np.asarray(centers) + 1])
    encloses(field.sublevel_bounds(), points)


def test_rotation_about_nonzero_center_carries_far_copy():
    field = ops.linear_pattern(p.box((2, 4, 6), center=(11, 20, 30)),
                               (1, 0, 0), 100, 2)
    rotated = field.rotate("z", 90, center=(10, 20, 30))
    encloses(rotated.sublevel_bounds(), [(8, 20, 27), (12, 122, 33)])
    assert float(rotated([10, 121, 30])) < 0


def test_nonuniform_scale_shell_uses_field_levels_not_metric_padding():
    field = p.sphere(2).scale((10, 1, 1)).shell(2)
    # Scaled field has phi=1 at x=30, so centered thickness2 reaches x=30,
    # not x=21 (zero envelope plus a naive 1mm padding).
    assert abs(float(field([30, 0, 0]))) < 1e-5
    encloses(field.sublevel_bounds(), [[-30, -3, -3], [30, 3, 3]])


def test_repeated_shell_and_offset_reach_outer_level():
    field = ops.linear_pattern(p.box((6, 8, 10)), (1, 0, 0), 100, 2)
    field = field.shell(4).offset(3)
    assert abs(float(field([108, 0, 0]))) < 1e-5
    encloses(field.sublevel_bounds(), [[-8, -9, -10], [108, 9, 10]])


def test_smooth_union_covers_blend_growth():
    sphere = p.sphere(2)
    field = ops.smooth_union(sphere, sphere, 8)
    assert abs(float(field([4, 0, 0]))) < 1e-5
    encloses(field.sublevel_bounds(), [[-4, -4, -4], [4, 4, 4]])


def test_bounded_intersection_and_subtraction_with_unbounded_operand():
    body = p.box((4, 6, 8), center=(100, 0, 0))
    plane = p.half_space(normal=(0, 0, 1))
    for field in (body & plane, plane & body, body - plane):
        assert field.sublevel_bounds() is not None
        encloses(field.sublevel_bounds(), [[98, -3, -4], [102, 3, 0]])
    assert (body | plane).sublevel_bounds() is None
    assert (plane - body).sublevel_bounds() is None


def test_mirror_and_reflection_preserve_remote_geometry():
    field = p.box((2, 4, 6), center=(100, 20, 30))
    encloses(ops.reflect(field, "x").sublevel_bounds(), [[-101, 18, 27], [-99, 22, 33]])
    encloses(field.mirror("x").sublevel_bounds(), [[-101, 18, 27], [101, 22, 33]])


def test_unknown_fields_do_not_gain_an_authored_envelope():
    unknown = Field(lambda x: jnp.linalg.norm(x, axis=-1) - 1)
    assert unknown.authored_domain is None
    assert unknown.sublevel_bounds() is None
    assert unknown.translate((100, 0, 0)).sublevel_bounds() is None
    assert ops.linear_pattern(unknown, (1, 0, 0), 10, 3).sublevel_bounds() is None
    # Preserve the explicitly heuristic legacy behavior for ordinary callables.
    mesh = marching_cubes(unknown, resolution=(24, 24, 24))
    assert mesh.is_watertight


def test_changed_callable_invalidates_composed_and_tagged_envelopes():
    source = p.sphere(2)
    pattern = ops.linear_pattern(source, (1, 0, 0), 100, 2)
    tagged = pattern.with_provenance("pattern-node").with_material(None)
    assert tagged.sublevel_bounds() is not None
    source.fn = lambda x: jnp.linalg.norm(x - jnp.array([500, 0, 0]), axis=-1) - 2
    assert source.sublevel_bounds() is None
    assert pattern.sublevel_bounds() is None
    assert tagged.sublevel_bounds() is None


def test_unknown_warps_and_sign_reversing_scale_stay_unknown():
    assert p.sphere(2).bend(0.1).sublevel_bounds() is None
    assert p.sphere(2).twist(0.1).sublevel_bounds() is None
    assert p.sphere(2).scale(-1).sublevel_bounds() is None


def test_bounds_metadata_does_not_break_traced_primitive_or_transform():
    grad = jax.grad(lambda radius: p.sphere(radius)(jnp.array([5., 0., 0.])))
    assert float(grad(2.)) == pytest.approx(-1)
    scaled = jax.grad(lambda scale: p.sphere(2).scale(scale)(jnp.array([5., 0., 0.])))
    assert float(scaled(2.)) == pytest.approx(-2)


def test_authored_envelope_is_not_hydrostatic_qualification():
    field = ops.linear_pattern(p.box((6, 8, 10)), (1, 0, 0), 14, 3)
    assert field.sublevel_bounds() is not None
    assert field.hydrostatic_model is None


def test_invalid_requested_levels_and_unbounded_fields_have_no_bounds():
    field = p.sphere(2)
    for level in (np.nan, np.inf, [1, 2]):
        assert field.sublevel_bounds(level) is None
    assert p.half_space().sublevel_bounds() is None


def test_mutable_input_cannot_leave_a_stale_authored_envelope():
    radius = np.array(2.)
    distance = np.array(1.)
    field = p.sphere(radius).offset(distance)
    radius[...] = 200
    distance[...] = 100
    # Either a snapshot or invalidation is safe. A finite stale envelope is not.
    bounds = field.sublevel_bounds()
    if bounds is not None:
        probe = np.asarray([[150., 0, 0], [250., 0, 0]])
        occupied = probe[np.asarray(field(probe)) <= 0]
        encloses(bounds, occupied)


def test_tight_bounds_does_not_resample_away_a_thin_remote_component():
    field = p.box((6, 8, 10)) | p.box((0.01, 0.02, 0.03), center=(1000, 50, 20))
    # This checks domain coverage only: a finite mesh can still miss the sliver.
    encloses(tight_bounds(field), [[1000.005, 50.01, 20.015], [-3, -4, -5]])


def test_mold_halves_retain_the_full_pattern_domain():
    from softcad.fab.mold import two_part_mold

    part = ops.linear_pattern(p.box((6, 8, 10)), (1, 0, 0), 100, 2)
    mold = two_part_mold(part, wall=4)
    for half, wall in ((mold.core, [106, 0, -7]), (mold.cavity, [106, 0, 7])):
        assert float(half(wall)) < 0
        encloses(half.sublevel_bounds(), [wall])
        encloses(_auto_bounds(half), [wall])
