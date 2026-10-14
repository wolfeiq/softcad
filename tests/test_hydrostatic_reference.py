"""Independent hydrostatic references for the declared convex-polyhedron model.

The oracles integrate boxes, triangular/trapezoidal sections and a corner
tetrahedron analytically. They do not call the production clipping/integration
helpers or infer accuracy from agreement between sampled grids. Tolerances here
belong to these fixtures; they are not general physical error bounds.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

import softcad as sc
from softcad.hydrostatics import evaluate_polyhedral_hydrostatics
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.waterline import FRESH_WATER_KG_M3, SEA_WATER_KG_M3, waterline
from softcad.waterplane import metacentric_height, waterplane_at


WATERS = (FRESH_WATER_KG_M3, SEA_WATER_KG_M3)


def _material(rho):
    return Material(name="hydrostatic reference", E=2e5, nu=0.45, rho=rho)


def _uniform(shape, rho):
    return shape.with_material(mfield.uniform(_material(rho)))


def _reference(volume, submerged, waterline_height, kb, kg, area, i_min, i_max):
    return dict(volume=volume, submerged=submerged, waterline=waterline_height,
                kb=kb, kg=kg, area=area, i_min=i_min, i_max=i_max,
                gm=kb + i_min / submerged - kg)


def _box_reference(size, rho, water):
    x, y, height = size
    draft = height * rho / water
    length, beam = max(x, y), min(x, y)
    return _reference(x * y * height, x * y * draft,
                      -height / 2 + draft, -height / 2 + draft / 2, 0.,
                      x * y, length * beam**3 / 12, beam * length**3 / 12)


def _assert_reference(result, expected, rho):
    assert result is not None
    assert result.model_kind == "convex_polyhedron"
    assert result.floats
    assert result.numerically_qualified, result.reason
    assert result.volume_mm3 == pytest.approx(expected["volume"], rel=2e-6)
    assert result.mass_g == pytest.approx(expected["volume"] * rho * 1e-6, rel=2e-6)
    assert result.submerged_mm3 == pytest.approx(expected["submerged"], rel=2e-6)
    assert result.waterline_mm == pytest.approx(expected["waterline"], abs=2e-5)
    up = np.asarray(result.up)
    assert np.linalg.norm(up) == pytest.approx(1., abs=1e-12)
    assert np.asarray(result.centre_of_buoyancy_mm) @ up == pytest.approx(expected["kb"], abs=2e-5)
    assert np.asarray(result.centre_of_mass_mm) @ up == pytest.approx(expected["kg"], abs=2e-5)
    assert result.waterplane_area_mm2 == pytest.approx(expected["area"], rel=2e-6)
    assert result.i_min_mm4 == pytest.approx(expected["i_min"], rel=2e-6)
    assert result.i_max_mm4 == pytest.approx(expected["i_max"], rel=2e-6)
    assert result.gm_mm == pytest.approx(expected["gm"], abs=3e-5)
    assert result.root_bracket_mm[0] <= result.waterline_mm <= result.root_bracket_mm[1]
    assert result.root_bracket_mm[1] - result.root_bracket_mm[0] < 2e-5
    assert abs(result.root_residual_mm3) <= 1e-8 * expected["submerged"]


@pytest.mark.parametrize("water", WATERS)
@pytest.mark.parametrize("size,sign", [((30., 30., 40.), -1), ((60., 60., 12.), 1)])
def test_stable_and_unstable_boxes_have_independent_magnitudes(size, sign, water):
    rho = 500.
    result = evaluate_polyhedral_hydrostatics(_uniform(sc.box(size), rho), water)
    _assert_reference(result, _box_reference(size, rho, water), rho)
    assert sign * result.gm_mm > 0


def _diamond_reference(rho, water):
    length, half_height = 100., 40. / math.sqrt(2)
    fraction = rho / water
    volume = length * 2 * half_height**2
    submerged = fraction * volume
    if fraction <= 0.5:
        draft = half_height * math.sqrt(2 * fraction)
        root = -half_height + draft
        kb = -half_height + 2 * draft / 3
        beam = 2 * draft
    else:
        dry_depth = half_height * math.sqrt(2 * (1 - fraction))
        root = half_height - dry_depth
        dry_volume = length * dry_depth**2
        kb = -dry_volume * (half_height - 2 * dry_depth / 3) / submerged
        beam = 2 * dry_depth
    return _reference(volume, submerged, root, kb, 0., length * beam,
                      length * beam**3 / 12, beam * length**3 / 12)


@pytest.mark.parametrize("water", WATERS)
@pytest.mark.parametrize("rho", [250., 350., 450., 800.])
def test_v_hull_keeps_correct_signed_gm_on_both_sides_of_maximum_beam(rho, water):
    part = _uniform(sc.rotate(sc.box((100., 40., 40.)), "x", 45.), rho)
    result = evaluate_polyhedral_hydrostatics(part, water)
    _assert_reference(result, _diamond_reference(rho, water), rho)


def _hard_chine():
    # A pentagonal convex prism: beam grows linearly to 20 at z=10,
    # then remains 20 up to z=30. The x length is 100.
    body = sc.box((100., 20., 30.), center=(0., 0., 15.))
    return (body & sc.half_space(normal=(0., 1., -1.))
            & sc.half_space(normal=(0., -1., -1.)))


def _hard_chine_reference(fraction):
    length, beam, chine, height = 100., 20., 10., 30.
    full_area = beam * (height - chine / 2)
    submerged_area = fraction * full_area
    if submerged_area <= beam * chine / 2:
        draft = math.sqrt(2 * chine * submerged_area / beam)
        moment = beam * draft**3 / (3 * chine)
        surface_beam = beam * draft / chine
    else:
        draft = submerged_area / beam + chine / 2
        moment = beam * (draft**2 / 2 - chine**2 / 6)
        surface_beam = beam
    kg = beam * (height**2 / 2 - chine**2 / 6) / full_area
    return _reference(length * full_area, length * submerged_area,
                      draft, moment / submerged_area, kg, length * surface_beam,
                      length * surface_beam**3 / 12, surface_beam * length**3 / 12)


@pytest.mark.parametrize("water", WATERS)
@pytest.mark.parametrize("fraction", [0.2 - 1e-6, 0.2, 0.2 + 1e-6, 0.7])
def test_hard_chine_is_not_rejected_for_its_change_in_section_slope(fraction, water):
    rho = fraction * water
    result = evaluate_polyhedral_hydrostatics(_uniform(_hard_chine(), rho), water)
    _assert_reference(result, _hard_chine_reference(fraction), rho)


@pytest.mark.parametrize("water", WATERS)
def test_nearly_neutral_buoyancy_keeps_small_positive_box_clearance(water):
    rho, size = 0.999 * water, (30., 30., 40.)
    result = evaluate_polyhedral_hydrostatics(_uniform(sc.box(size), rho), water)
    _assert_reference(result, _box_reference(size, rho, water), rho)
    assert 20. - result.waterline_mm == pytest.approx(0.04, abs=2e-5)


def test_neutral_gm_is_not_confused_with_a_failed_magnitude_computation():
    # GM = H*(alpha-1)/2 + b^2/(12*H*alpha). Its upper zero is
    # alpha=(1+sqrt(1-(2/3)*(b/H)^2))/2; no production solver supplies it.
    size = (30., 30., 40.)
    fraction = (1 + math.sqrt(1 - (2 / 3) * (30 / 40)**2)) / 2
    rho = FRESH_WATER_KG_M3 * fraction
    result = evaluate_polyhedral_hydrostatics(_uniform(sc.box(size), rho), FRESH_WATER_KG_M3)
    _assert_reference(result, _box_reference(size, rho, FRESH_WATER_KG_M3), rho)
    assert abs(result.gm_mm) < 3e-5


@pytest.mark.parametrize("water", WATERS)
@pytest.mark.parametrize("fraction", [0.01, 0.995])
def test_oblique_cube_matches_corner_tetrahedron_volume_and_inertia(fraction, water):
    side = 20.
    top = math.sqrt(3) * side / 2
    volume = side**3
    submerged = fraction * volume
    small_fraction = min(fraction, 1 - fraction)
    depth = (2 * small_fraction * volume / math.sqrt(3))**(1 / 3)
    assert depth < side / math.sqrt(3), "the cut must remain inside the corner tetrahedron"
    if fraction < 0.5:
        root = -top + depth
        kb = -top + 3 * depth / 4
    else:
        root = top - depth
        kb = -(1 - fraction) * volume * (top - 3 * depth / 4) / submerged
    area = 3 * math.sqrt(3) * depth**2 / 2
    inertia = 3 * math.sqrt(3) * depth**4 / 8
    expected = _reference(volume, submerged, root, kb, 0., area, inertia, inertia)
    result = evaluate_polyhedral_hydrostatics(
        _uniform(sc.box((side,) * 3), fraction * water), water, up=(1., 1., 1.))
    _assert_reference(result, expected, fraction * water)
    assert result.horizontal_offset_mm == pytest.approx(0., abs=2e-5)


def test_rigid_frame_change_and_uniform_scale_preserve_the_reference_physics():
    size, rho, factor = (60., 20., 12.), 500., 1.75
    angle = math.radians(35.)
    up = np.array((0., -math.sin(angle), math.cos(angle)))
    shift = np.array((31., -12., 70.))
    base = _box_reference(size, rho, FRESH_WATER_KG_M3)
    expected = _reference(base["volume"] * factor**3, base["submerged"] * factor**3,
                          base["waterline"] * factor + shift @ up,
                          base["kb"] * factor + shift @ up, shift @ up,
                          base["area"] * factor**2, base["i_min"] * factor**4,
                          base["i_max"] * factor**4)
    # Author material before transforms, so the test covers density provenance
    # carried through the same transform chain as the geometry.
    part = sc.translate(sc.rotate(sc.scale(_uniform(sc.box(size), rho), factor),
                                  "x", 35.), shift)
    result = evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3, up=up)
    _assert_reference(result, expected, rho)
    assert result.centre_of_mass_mm == pytest.approx(shift, abs=2e-5)
    assert result.gm_mm == pytest.approx(factor * base["gm"], abs=3e-5)


def test_principal_moment_survives_in_plane_rotation_and_nonuniform_scaling():
    rho = 500.
    part = sc.rotate(sc.scale(_uniform(sc.box((30., 20., 12.)), rho),
                             (2., 0.5, 1.25)), "z", 30.)
    result = evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3)
    _assert_reference(result, _box_reference((60., 10., 15.), rho, FRESH_WATER_KG_M3), rho)
    weak = np.asarray(result.weak_axis)
    expected_long_axis = np.array((math.cos(math.pi / 6), math.sin(math.pi / 6), 0.))
    assert abs(weak @ expected_long_axis) == pytest.approx(1., abs=2e-6)


@pytest.mark.parametrize("fraction", [1., 1.1])
def test_no_partially_submerged_root_does_not_acquire_gm(fraction):
    result = evaluate_polyhedral_hydrostatics(
        _uniform(sc.box((20., 20., 20.)), fraction * FRESH_WATER_KG_M3), FRESH_WATER_KG_M3)
    assert result is not None
    assert not result.floats
    assert not result.numerically_qualified
    assert result.waterline_mm is None
    assert result.gm_mm is None


def test_empty_waterplane_between_disconnected_bodies_stays_unsupported():
    lower = sc.box((30., 30., 10.), center=(0., 0., -20.))
    upper = sc.box((30., 30., 10.), center=(0., 0., 20.))
    part = _uniform(lower | upper, FRESH_WATER_KG_M3 / 2)
    # Analytically Vrequired=9000 throughout the empty layer -15<z<15.
    # It has no waterplane moment and cannot produce a single-section GM.
    assert evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3) is None
    sampled = waterline(part, resolution=24)
    assert sampled.floats and sampled.root_is_interval
    assert sampled.interval_mm > 10.
    section = waterplane_at(part, 0., sampled.up, sampled.grid.centres,
                            sampled.grid.enclosed, sampled.cell_mm, sampled.grid.bounds, samples=128)
    assert section.area_mm2 == 0.
    assert metacentric_height(section, sampled) is None


@pytest.mark.parametrize("flooded", [False, True])
def test_sealed_and_flooded_shells_keep_the_sampled_path_without_convex_qualification(flooded):
    # The outer cube has V=64000; solid walls have V=37000. At rho=1400
    # the required displacement lies between them, independently deciding
    # which reading has a floating root.
    part = _uniform(sc.box((40.,) * 3) - sc.box((30.,) * 3), 1400.)
    required = (40.**3 - 30.**3) * 1400. / FRESH_WATER_KG_M3
    assert 37000. < required < 64000.
    assert evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3) is None
    sampled = waterline(part, resolution=32, cavities_flooded=flooded)
    assert sampled.floats is (not flooded)
    if not flooded:
        exact_root = -20. + required / 1600.
        assert sampled.waterline_mm == pytest.approx(exact_root, abs=0.8)


def _stalk(rho):
    lower = sc.box((30., 30., 10.), center=(0., 0., -20.))
    upper = sc.box((30., 30., 10.), center=(0., 0., 20.))
    return _uniform(lower | upper | sc.cylinder(1.5, 30.), rho)


def _stalk_reference(rho, water):
    area, stalk_area = 900., math.pi * 1.5**2
    volume = 18000. + 30 * stalk_area
    submerged = volume * rho / water
    if submerged <= 9000.:
        root = -25. + submerged / area
        first_moment = area * (root**2 - 25.**2) / 2
        inertia = 30.**4 / 12
        surface_area = area
    elif submerged <= 9000. + 30 * stalk_area:
        root = -15. + (submerged - 9000.) / stalk_area
        first_moment = -180000. + stalk_area * (root**2 - 15.**2) / 2
        inertia = math.pi * 1.5**4 / 4
        surface_area = stalk_area
    else:
        root = 15. + (submerged - 9000. - 30 * stalk_area) / area
        first_moment = -180000. + area * (root**2 - 15.**2) / 2
        inertia = 30.**4 / 12
        surface_area = area
    return _reference(volume, submerged, root, first_moment / submerged,
                      0., surface_area, inertia, inertia)


@pytest.mark.parametrize("rho", [505., 506.])
@pytest.mark.parametrize("water", WATERS)
def test_stalk_reference_uses_requested_fluid_density_and_refuses_convex_model(rho, water):
    expected = _stalk_reference(rho, water)
    # Fresh-water and seawater cases lie in DIFFERENT boxes. Hardcoding
    # rho_water=1000 also puts the rho=505 case in the stalk instead.
    if water == FRESH_WATER_KG_M3:
        assert 15. < expected["waterline"] < 15.1
    else:
        assert -15.1 < expected["waterline"] < -15.
    assert expected["area"] == 900.
    assert -13. < expected["gm"] < -12.
    assert evaluate_polyhedral_hydrostatics(_stalk(rho), water) is None


@pytest.mark.parametrize("rho", [505., 506.])
def test_legacy_stalk_magnitude_error_is_visible_against_independent_geometry(rho):
    part = _stalk(rho)
    expected = _stalk_reference(rho, FRESH_WATER_KG_M3)
    sampled = waterline(part, resolution=64, water_density_kg_m3=FRESH_WATER_KG_M3)
    section = waterplane_at(part, sampled.waterline_mm, sampled.up,
                            sampled.grid.centres, sampled.grid.enclosed,
                            sampled.cell_mm, sampled.grid.bounds, samples=256)
    gm = metacentric_height(section, sampled)
    assert sampled.waterline_mm < 15. < expected["waterline"]
    assert gm is not None and abs(gm - expected["gm"]) > 5.
    assert section.area_mm2 == pytest.approx(math.pi * 1.5**2, rel=0.03)
    assert evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3) is None


@pytest.mark.parametrize("operation", [
    lambda shape: shape | sc.box((4.,) * 3, center=(15., 0., 0.)),
    lambda shape: shape - sc.box((4.,) * 3),
    lambda shape: sc.shell(shape, 1.),
    lambda shape: sc.offset(shape, 1.),
    lambda shape: sc.smooth_union(shape, sc.box((4.,) * 3), 1.),
    lambda shape: sc.bend(shape, 0.01),
    lambda shape: sc.twist(shape, 0.01),
])
def test_unmodeled_geometry_operations_drop_the_supported_contract(operation):
    part = _uniform(operation(sc.box((20.,) * 3)), 500.)
    assert evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3) is None


def test_arbitrary_field_and_unbounded_half_space_cannot_be_inferred_from_samples():
    box = sc.box((20.,) * 3)
    wrapped = _uniform(sc.Field(lambda p: box(p)), 500.)
    assert evaluate_polyhedral_hydrostatics(wrapped, FRESH_WATER_KG_M3) is None
    assert evaluate_polyhedral_hydrostatics(_uniform(sc.half_space(), 500.), FRESH_WATER_KG_M3) is None


def test_declared_nonuniform_density_prevents_uniform_mass_assumptions():
    graded = sc.box((20.,) * 3).with_material(mfield.gradient(
        _material(300.), _material(700.), start=-10., end=10.))
    assert evaluate_polyhedral_hydrostatics(graded, FRESH_WATER_KG_M3) is None


@pytest.mark.parametrize("mutation", ["geometry", "weights", "palette"])
def test_mutation_invalidates_previously_supported_provenance(mutation):
    part = _uniform(sc.box((20.,) * 3), 500.)
    assert evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3) is not None
    if mutation == "geometry":
        original = part.fn
        part.fn = lambda p: original(p) - 3.
    elif mutation == "weights":
        part.material.weights_fn = lambda p: jnp.ones(p.shape[:-1] + (1,))
    else:
        part.material.palette[0] = _material(700.)
    assert evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3) is None


@pytest.mark.parametrize("mutation", ["geometry", "weights"])
def test_transformed_descendant_does_not_keep_a_stale_source_contract(mutation):
    source = _uniform(sc.box((20.,) * 3), 500.)
    derived = sc.translate(source, (2., 3., 4.))
    assert evaluate_polyhedral_hydrostatics(derived, FRESH_WATER_KG_M3) is not None
    if mutation == "geometry":
        original = source.fn
        source.fn = lambda p: original(p) - 3.
    else:
        source.material.weights_fn = lambda p: jnp.ones(p.shape[:-1] + (1,))
    # Both remapped callables retain a reference to their source. Metadata
    # copied before that source changed cannot establish current applicability.
    assert evaluate_polyhedral_hydrostatics(derived, FRESH_WATER_KG_M3) is None


def test_feature_node_provenance_does_not_discard_the_geometry_contract():
    part = _uniform(sc.box((20.,) * 3).with_provenance("body-node"), 500.)
    result = evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3)
    _assert_reference(result, _box_reference((20.,) * 3, 500., FRESH_WATER_KG_M3), 500.)


def test_clipping_bounds_cannot_silently_truncate_a_supported_body():
    part = _uniform(sc.box((20.,) * 3), 500.)
    assert evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3,
                                           bounds=((-9.,) * 3, (9.,) * 3)) is None
    result = evaluate_polyhedral_hydrostatics(part, FRESH_WATER_KG_M3,
                                             bounds=((-11.,) * 3, (11.,) * 3))
    _assert_reference(result, _box_reference((20.,) * 3, 500., FRESH_WATER_KG_M3), 500.)
