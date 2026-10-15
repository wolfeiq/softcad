"""Component-filter evidence and display scope, without changing its policy.

Array tests do not run meshing or solvers. ``real_small`` cases separately
exercise bounded background grids; neither group establishes physical accuracy.
"""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from softcad.sim import diagnostics
from softcad.sim.tetmesh import (
    ComponentSelection, TetMesh, largest_face_connected_component,
    select_largest_face_connected_component, tet_volumes, tetrahedralize,
)


def _two_groups(scale=1.0):
    first = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                      [0., 0., 1.], [0., 0., -1.]])
    second = first * scale + [10., 0., 0.]
    return np.concatenate((first, second))


def _mesh(selection=None):
    vertices = _two_groups()[:4]
    return TetMesh(vertices, np.array([[0, 1, 2, 3]]), np.array([69000.]),
                   np.array([1000.]), np.array([0.45]), component_selection=selection)


def _selection(removed=True):
    return ComponentSelection(
        component_count=2 if removed else 1,
        candidate_tet_count=2 if removed else 1, retained_tet_count=1,
        discarded_tet_count=1 if removed else 0,
        candidate_volume_mm3=1 / 3 if removed else 1 / 6,
        retained_volume_mm3=1 / 6, discarded_volume_mm3=1 / 6 if removed else 0.,
    )


def test_array_selection_keeps_legacy_root_label_tie_not_first_input_component():
    vertices = _two_groups()
    # Union order gives component A root 3 and component B root 2. Equal counts
    # therefore retain B although A's first tet comes first in the input.
    tets = np.array([[0, 1, 2, 3], [5, 6, 7, 8], [5, 6, 7, 9], [0, 1, 2, 4]])
    keep, evidence = select_largest_face_connected_component(vertices, tets)
    np.testing.assert_array_equal(keep, [1, 2])
    np.testing.assert_array_equal(largest_face_connected_component(tets), keep)
    assert evidence.component_count == 2
    assert evidence.candidate_tet_count == 4
    assert evidence.retained_tet_count == evidence.discarded_tet_count == 2
    assert evidence.candidate_volume_mm3 == pytest.approx(2 / 3)
    assert evidence.retained_volume_mm3 == evidence.discarded_volume_mm3 == pytest.approx(1 / 3)


def test_array_selection_ranks_by_tet_count_even_when_discarded_volume_is_larger():
    vertices = _two_groups(scale=10.)
    tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [5, 6, 7, 8]])
    keep, evidence = select_largest_face_connected_component(vertices, tets)
    np.testing.assert_array_equal(keep, [0, 1])
    assert evidence.retained_volume_mm3 == pytest.approx(1 / 3)
    assert evidence.discarded_volume_mm3 == pytest.approx(1000 / 6)
    assert evidence.candidate_volume_mm3 == pytest.approx(
        evidence.retained_volume_mm3 + evidence.discarded_volume_mm3)
    assert evidence.policy == "largest_face_connected_by_tet_count"


@pytest.mark.parametrize("second", [[0, 4, 5, 6], [0, 1, 4, 5]])
def test_array_vertex_or_edge_contact_does_not_count_as_a_shared_face(second):
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                         [0., -1., 0.], [0., 0., -1.], [-1., 0., 0.]])
    tets = np.array([[0, 1, 2, 3], second])
    keep, evidence = select_largest_face_connected_component(vertices, tets)
    np.testing.assert_array_equal(keep, [0])
    assert evidence.component_count == 2
    assert evidence.discarded_tet_count == 1


def test_array_volume_is_orientation_independent_and_does_not_mutate_candidates():
    vertices = _two_groups()
    tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    before = tets.copy()
    assert np.prod(tet_volumes(vertices, tets)) < 0
    keep, evidence = select_largest_face_connected_component(vertices, tets)
    np.testing.assert_array_equal(keep, [0, 1])
    np.testing.assert_array_equal(tets, before)
    assert evidence.retained_volume_mm3 == pytest.approx(1 / 3)
    assert evidence.discarded_volume_mm3 == 0
    assert evidence.scope == "all_observed_tetrahedra"


def test_array_component_record_is_frozen_detached_and_explicitly_not_authored_coverage():
    evidence = _selection()
    with pytest.raises(FrozenInstanceError):
        evidence.discarded_tet_count = 0
    payload = evidence.to_dict()
    assert payload == {
        "schema_version": 1, "policy": "largest_face_connected_by_tet_count",
        "component_count": 2, "candidate_tet_count": 2,
        "retained_tet_count": 1, "discarded_tet_count": 1,
        "candidate_volume_mm3": 1 / 3, "retained_volume_mm3": 1 / 6,
        "discarded_volume_mm3": 1 / 6, "scope": "retained_component",
        "basis": "centroid-selected background tetrahedra before component filtering",
    }
    payload["discarded_tet_count"] = 0
    assert evidence.discarded_tet_count == 1
    assert _mesh().component_selection is None


def test_array_material_remapping_preserves_selection_object_and_changes_material():
    from softcad.sim.compare import _remeshed_material

    mesh = _mesh(_selection())
    field = SimpleNamespace(material=SimpleNamespace(
        youngs_modulus=lambda points: np.full(len(points), 12345.),
        density=lambda points: np.full(len(points), 987.),
        poisson_ratio=lambda points: np.full(len(points), 0.37),
    ))
    remapped = _remeshed_material(mesh, field)
    assert remapped.component_selection is mesh.component_selection
    np.testing.assert_array_equal(remapped.tets, mesh.tets)
    np.testing.assert_array_equal(remapped.youngs_modulus, [12345.])
    np.testing.assert_array_equal(remapped.density, [987.])
    np.testing.assert_array_equal(remapped.poisson_ratio, [0.37])
    assert mesh.youngs_modulus[0] == 69000.


def test_array_known_removal_refuses_whole_field_display_before_meshing(monkeypatch):
    from importlib import import_module
    from softcad.sim.animate import _display_surface

    marching = import_module("softcad.mesh.marching_cubes")
    calls = []
    monkeypatch.setattr(marching, "marching_cubes", lambda *a, **kw: calls.append(True))
    assert _display_surface(object(), _mesh(_selection())) is None
    assert calls == []


@pytest.mark.parametrize("supplied", [False, True])
def test_array_animation_only_moves_retained_shell_even_with_supplied_display(monkeypatch, supplied):
    from softcad.sim import animate

    mesh = _mesh(_selection())
    far_vertices = mesh.vertices + [100., 0., 0.]
    display = (SimpleNamespace(vertices=far_vertices, faces=np.array([[0, 1, 2]])),
               np.arange(4)[:, None], np.ones((4, 1)))
    calls = []
    monkeypatch.setattr(animate, "_display_surface", lambda *a, **kw: calls.append(True) or display)
    frames = [mesh.vertices.copy(), mesh.vertices + [0., 0.2, 0.]]
    result = animate._finalize(object(), mesh, frames, "ramp", ["0", "1"],
                               display=display if supplied else None)
    assert calls == []
    np.testing.assert_array_equal(result.display_vertices, mesh.vertices)
    np.testing.assert_array_equal(result.frames[-1], frames[-1])
    assert len(result.faces) == 4
    assert result.peak_displacement == pytest.approx(0.2)
    assert result.mesh.component_selection is mesh.component_selection


@pytest.mark.parametrize("selection", [None, _selection(False)])
def test_array_unrecorded_or_no_removal_preserves_existing_display_path(selection):
    from softcad.sim.animate import _finalize

    mesh = _mesh(selection)
    display_vertices = mesh.vertices + [0.01, 0., 0.]
    display = (SimpleNamespace(vertices=display_vertices, faces=np.array([[0, 1, 2]])),
               np.arange(4)[:, None], np.ones((4, 1)))
    frames = [mesh.vertices.copy(), mesh.vertices + [0., 0.2, 0.]]
    result = _finalize(object(), mesh, frames, "ramp", ["0", "1"], display=display)
    np.testing.assert_array_equal(result.display_vertices, display_vertices)
    np.testing.assert_allclose(result.frames[-1], display_vertices + [0., 0.2, 0.])
    assert len(result.faces) == 1
    assert result.mesh.component_selection is selection


def test_real_small_connected_box_records_all_observed_tets_and_observes_once(monkeypatch):
    import softcad as sc
    from softcad.sim import mesh_scope

    observed = []
    monkeypatch.setattr(mesh_scope, "observe_mesh", observed.append)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mesh = tetrahedralize(sc.box((2, 2, 2)), resolution=2, min_cells=1,
                             bounds=((-1, -1, -1), (1, 1, 1)))
    evidence = mesh.component_selection
    assert evidence.component_count == 1
    assert evidence.candidate_tet_count == evidence.retained_tet_count == mesh.n_tets == 48
    assert evidence.discarded_tet_count == 0
    assert evidence.candidate_volume_mm3 == pytest.approx(8.)
    assert evidence.retained_volume_mm3 == pytest.approx(8.)
    assert evidence.scope == "all_observed_tetrahedra"
    assert len(observed) == 1 and observed[0] is mesh
    assert not any(getattr(w.message, "kind", None) == diagnostics.COMPONENT_REMOVAL for w in caught)


@pytest.mark.parametrize("unequal", [False, True])
def test_real_small_separated_bodies_disclose_exact_observed_counts_and_volumes(unequal):
    import softcad as sc

    if unequal:
        field = sc.union(sc.box((4, 2, 2), center=(1, 0, 0)),
                         sc.box((2, 2, 2), center=(6, 0, 0)))
        bounds, resolution, candidate, retained = ((-1, -1, -1), (7, 1, 1)), 8, 144, 96
    else:
        field = sc.linear_pattern(sc.box((2, 2, 2)), direction=(1, 0, 0), spacing=4, count=2)
        bounds, resolution, candidate, retained = ((-1, -1, -1), (5, 1, 1)), 6, 96, 48
    with pytest.warns(diagnostics.MeshQualityWarning) as caught:
        mesh = tetrahedralize(field, resolution=resolution, min_cells=1, bounds=bounds)
    evidence = mesh.component_selection
    assert evidence.component_count == 2
    assert evidence.candidate_tet_count == candidate
    assert evidence.retained_tet_count == mesh.n_tets == retained
    assert evidence.discarded_tet_count == candidate - retained == 48
    assert evidence.candidate_volume_mm3 == pytest.approx(candidate / 6)
    assert evidence.retained_volume_mm3 == pytest.approx(retained / 6)
    assert evidence.discarded_volume_mm3 == pytest.approx(8.)
    assert evidence.retained_volume_mm3 == pytest.approx(np.abs(tet_volumes(mesh.vertices, mesh.tets)).sum())
    assert evidence.scope == "retained_component"
    assert len(largest_face_connected_component(mesh.tets)) == mesh.n_tets
    removal = [w.message for w in caught if w.message.kind == diagnostics.COMPONENT_REMOVAL]
    assert len(removal) == 1
    assert removal[0].value == pytest.approx(48 / candidate)
    assert "not the whole authored design" in str(removal[0])


def test_real_small_boundary_debris_fixture_keeps_filter_and_discloses_removed_tets():
    import softcad as sc

    field = sc.smooth_union(sc.box((20, 10, 8)),
                            sc.Sketch.rectangle(20, 10).extrude(distance=40, taper_angle=15), k=3.)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        mesh = tetrahedralize(field, resolution=8)
    evidence = mesh.component_selection
    assert len(largest_face_connected_component(mesh.tets)) == mesh.n_tets
    assert evidence.component_count > 1
    assert evidence.discarded_tet_count > 0
    assert evidence.candidate_tet_count == evidence.retained_tet_count + evidence.discarded_tet_count
    assert evidence.candidate_volume_mm3 == pytest.approx(
        evidence.retained_volume_mm3 + evidence.discarded_volume_mm3)
