"""M2: material as a co-located second field, and the material-combining
rules matched to each geometry op."""

import jax.numpy as jnp
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import blend, preset


def test_uniform_material_is_constant_everywhere():
    m = mfield.uniform(preset("ecoflex_00_30"))
    pts = jnp.array([[0.0, 0.0, 0.0], [10.0, -5.0, 3.0]])
    E = m.youngs_modulus(pts)
    assert float(E[0]) == pytest.approx(float(E[1]))
    assert float(E[0]) == pytest.approx(preset("ecoflex_00_30").E, rel=1e-4)


def test_gradient_grades_between_two_materials_and_clamps_outside():
    soft, rigid = preset("ecoflex_00_30"), preset("pla")
    m = mfield.gradient(rigid, soft, start=0.0, end=10.0, axis="z")

    below = float(m.youngs_modulus(jnp.array([0.0, 0.0, -5.0])))
    at_start = float(m.youngs_modulus(jnp.array([0.0, 0.0, 0.0])))
    middle = float(m.youngs_modulus(jnp.array([0.0, 0.0, 5.0])))
    at_end = float(m.youngs_modulus(jnp.array([0.0, 0.0, 10.0])))
    above = float(m.youngs_modulus(jnp.array([0.0, 0.0, 50.0])))

    assert below == pytest.approx(at_start, rel=1e-5)   # clamped
    assert above == pytest.approx(at_end, rel=1e-5)     # clamped
    assert at_start == pytest.approx(rigid.E, rel=1e-4)
    assert at_end == pytest.approx(soft.E, rel=1e-3)
    assert soft.E < middle < rigid.E                    # monotone grading


def test_weights_always_sum_to_one():
    m = mfield.gradient(preset("pla"), preset("ecoflex_00_30"), start=0.0, end=10.0)
    pts = jnp.array([[0.0, 0.0, z] for z in (-3.0, 0.0, 2.5, 7.0, 12.0)])
    sums = jnp.sum(m.weights(pts), axis=-1)
    assert jnp.allclose(sums, 1.0, atol=1e-5)


def test_smooth_union_reuses_geometry_blend_weight_for_material():
    """The M2 headline: one field operation produces a continuous stiffness
    grade across a smooth geometric blend."""
    base = sc.box((20, 10, 8)).with_material(mfield.uniform(preset("pla")))
    tip = (
        sc.Sketch.rectangle(20, 10)
        .extrude(distance=40, taper_angle=15)
        .with_material(mfield.uniform(preset("ecoflex_00_30")))
    )
    finger = sc.smooth_union(base, tip, k=3.0)

    assert finger.material is not None
    deep_in_base = float(finger.material.youngs_modulus(jnp.array([0.0, 0.0, -3.5])))
    in_tip = float(finger.material.youngs_modulus(jnp.array([0.0, 0.0, 30.0])))

    assert deep_in_base == pytest.approx(preset("pla").E, rel=1e-3)
    assert in_tip == pytest.approx(preset("ecoflex_00_30").E, rel=1e-3)

    # Across the geometric blend band the stiffness grades continuously and
    # monotonically rather than snapping between the two materials. The band
    # is where the two SDFs are within k of each other, here z ~ 1..3.5 —
    # narrow, because it tracks the geometry blend exactly as intended.
    band = [float(finger.material.youngs_modulus(jnp.array([0.0, 0.0, z]))) for z in (1.0, 1.5, 2.0, 2.5, 3.0)]
    assert all(in_tip < E < deep_in_base for E in band)
    assert band == sorted(band, reverse=True)


def test_material_survives_csg_and_transforms():
    part = sc.sphere(5.0).with_material(mfield.uniform(preset("dragon_skin_10")))
    moved = sc.translate(part, (10.0, 0.0, 0.0))
    assert moved.material is not None
    # material follows the geometry rather than staying at the old location
    E = float(moved.material.youngs_modulus(jnp.array([10.0, 0.0, 0.0])))
    assert E == pytest.approx(preset("dragon_skin_10").E, rel=1e-4)

    carved = sc.subtract(moved, sc.sphere(2.0, center=(10, 0, 0)))
    assert carved.material is not None  # the cutting tool contributes none


def test_geometry_only_fields_have_no_material():
    assert sc.box((1, 1, 1)).material is None
    assert sc.smooth_union(sc.box((1, 1, 1)), sc.sphere(1.0), k=0.5).material is None


def test_blend_keeps_dominant_constitutive_law():
    yeoh, linear = preset("ecoflex_00_30"), preset("pla")
    mostly_soft = blend(yeoh, linear, 0.2)
    mostly_rigid = blend(yeoh, linear, 0.8)
    assert mostly_soft.model == "yeoh"
    assert mostly_rigid.model == "linear"
    # scalars still grade continuously across the discrete law switch
    assert yeoh.E < mostly_soft.E < mostly_rigid.E < linear.E


def test_mixing_law_bounds_bracket_the_blend():
    """Voigt and Reuss are the upper/lower bounds on a two-phase composite's
    stiffness, and they differ by orders of magnitude for the rigid/soft
    pairs this tool is built around — so the choice has to be explicit."""
    rigid, soft = preset("pla"), preset("ecoflex_00_30")
    midpoint = jnp.array([0.0, 0.0, 5.0])

    voigt = mfield.gradient(rigid, soft, start=0.0, end=10.0, mixing="voigt")
    reuss = mfield.gradient(rigid, soft, start=0.0, end=10.0, mixing="reuss")

    E_voigt = float(voigt.youngs_modulus(midpoint))
    E_reuss = float(reuss.youngs_modulus(midpoint))

    assert soft.E < E_reuss < E_voigt < rigid.E
    assert E_voigt / E_reuss > 100  # the bounds are far apart, not cosmetic

    # both laws still agree at the pure endpoints
    for m in (voigt, reuss):
        assert float(m.youngs_modulus(jnp.array([0.0, 0.0, 0.0]))) == pytest.approx(rigid.E, rel=1e-3)
        assert float(m.youngs_modulus(jnp.array([0.0, 0.0, 10.0]))) == pytest.approx(soft.E, rel=1e-3)


def test_mixing_law_survives_transforms():
    m = mfield.gradient(preset("pla"), preset("ecoflex_00_30"), start=0.0, end=10.0, mixing="reuss")
    part = sc.sphere(5.0).with_material(m)
    moved = sc.translate(part, (3.0, 0.0, 0.0))
    assert moved.material.mixing == "reuss"


def test_unknown_mixing_law_is_rejected():
    with pytest.raises(ValueError, match="mixing law"):
        mfield.gradient(preset("pla"), preset("ecoflex_00_30"), start=0, end=10, mixing="bogus")


def test_dominant_material_recovers_palette_entry():
    m = mfield.gradient(preset("pla"), preset("ecoflex_00_30"), start=0.0, end=10.0)
    near_start, near_end = m.dominant(jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 9.0]]))
    assert near_start.name == preset("pla").name
    assert near_end.name == preset("ecoflex_00_30").name
