import jax
import jax.numpy as jnp

import softcad as sc


def test_sphere_sdf_sign():
    f = sc.sphere(1.0)
    assert float(f(jnp.array([0.0, 0.0, 0.0]))) < 0
    assert float(f(jnp.array([2.0, 0.0, 0.0]))) > 0
    assert abs(float(f(jnp.array([1.0, 0.0, 0.0])))) < 1e-5


def test_box_sdf_matches_half_extent():
    f = sc.box((2.0, 2.0, 2.0))
    assert abs(float(f(jnp.array([1.0, 0.0, 0.0])))) < 1e-5
    assert float(f(jnp.array([0.0, 0.0, 0.0]))) < 0


def test_union_takes_min():
    a = sc.sphere(1.0, center=(-2, 0, 0))
    b = sc.sphere(1.0, center=(2, 0, 0))
    u = sc.union(a, b)
    p = jnp.array([-2.0, 0.0, 0.0])
    assert float(u(p)) == float(a(p))


def test_smooth_union_is_negative_between_spheres():
    a = sc.sphere(1.5, center=(-1.5, 0, 0))
    b = sc.sphere(1.5, center=(1.5, 0, 0))
    su = sc.smooth_union(a, b, k=1.0)
    assert float(su(jnp.array([0.0, 0.0, 0.0]))) < 0


def test_subtract_removes_overlap():
    a = sc.sphere(2.0)
    b = sc.sphere(1.0)
    sub = sc.subtract(a, b)
    assert float(sub(jnp.array([0.0, 0.0, 0.0]))) > 0
    assert float(sub(jnp.array([1.5, 0.0, 0.0]))) < 0


def test_field_is_jax_traceable():
    f = sc.sphere(1.0)
    grad = jax.grad(lambda p: f(p))
    g = grad(jnp.array([2.0, 0.0, 0.0]))
    assert g.shape == (3,)


def test_provenance_round_trips():
    f = sc.sphere(1.0)
    assert f.provenance is None
    tagged = f.with_provenance("node-123")
    assert tagged.provenance == "node-123"
    assert float(tagged(jnp.array([0.0, 0.0, 0.0]))) == float(f(jnp.array([0.0, 0.0, 0.0])))
