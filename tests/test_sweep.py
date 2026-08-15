import jax.numpy as jnp

import softcad as sc


def test_extrude_basic_bounds():
    prof = sc.Sketch.rectangle(2.0, 2.0)
    solid = prof.extrude(distance=10.0)
    assert float(solid(jnp.array([0.0, 0.0, 5.0]))) < 0
    assert float(solid(jnp.array([0.0, 0.0, -1.0]))) > 0
    assert float(solid(jnp.array([0.0, 0.0, 11.0]))) > 0


def test_extrude_taper_shrinks_cross_section_toward_end():
    prof = sc.Sketch.rectangle(20.0, 10.0)
    solid = prof.extrude(distance=40.0, taper_angle=15.0)
    # a point near the untapered edge stays inside early on, but falls
    # outside once the cross-section has shrunk enough near the far end
    assert float(solid(jnp.array([9.0, 0.0, 1.0]))) < 0
    assert float(solid(jnp.array([9.0, 0.0, 39.0]))) > 0
    # the centerline is unaffected by tapering at any height
    assert float(solid(jnp.array([0.0, 0.0, 39.0]))) < 0


def test_revolve_produces_solid_of_revolution():
    prof = sc.Sketch.rectangle(2.0, 10.0, center=(5.0, 0.0))
    solid = prof.revolve()
    assert float(solid(jnp.array([5.0, 0.0, 0.0]))) < 0
    assert float(solid(jnp.array([0.0, 0.0, 0.0]))) > 0


def test_sweep_along_path_covers_each_segment():
    prof = sc.Sketch.circle(1.0)
    path = [(0.0, 0.0, 0.0), (0.0, 0.0, 5.0), (5.0, 0.0, 5.0)]
    swept = sc.sweep_along_path(prof, path)
    assert float(swept(jnp.array([0.0, 0.0, 2.5]))) < 0
    assert float(swept(jnp.array([2.5, 0.0, 5.0]))) < 0
    assert float(swept(jnp.array([20.0, 20.0, 20.0]))) > 0
