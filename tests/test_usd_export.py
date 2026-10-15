"""P5: USD export, and the two ways a correct-looking stage is wrong.

Mary's split is author here, hand off to Isaac Sim for manipulation. A
hand-off format has a particular hazard: the consumer is a different program,
so nothing this project runs will ever notice a mistake in it. Both hazards
below produce a file that loads, renders and simulates perfectly.

* **Units.** USD defaults `metersPerUnit` to 1.0 and this kernel works in
  millimetres. Unset, a 30 mm finger arrives as a 30 m one, and PhysX will
  settle a building-sized piece of silicone without complaint.
* **Configuration.** A solved mesh used as a simulation's reference shape
  starts pre-stressed and settles somewhere else again. Nominal and solved
  stages are indistinguishable by inspection, so the stage has to say.

The rest is round-trip: read back what was written and check it is the same
geometry, because "a file appeared" is not evidence that it carries anything.
"""

import math
import warnings

import numpy as np
import pytest

pytest.importorskip("pxr", reason="USD export needs the optional `usd-core` extra")

from softcad.fab.usd import (  # noqa: E402
    CONFIGURATIONS,
    LINEAR_REGIME_DEFLECTION,
    MILLIMETRE,
    SIM_MESH_VOLUME_TOLERANCE,
    STIFFNESS_RATIO_WARN,
    read_stage_text,
    usd_stage_text,
)


def _tetrahedron():
    """Four points, four faces — small enough to check by eye."""
    vertices = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0],
                         [0.0, 8.0, 0.0], [0.0, 0.0, 6.0]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return vertices, faces


def _volume(vertices, faces):
    t = np.asarray(vertices)[np.asarray(faces)]
    return float(np.einsum("ij,ij->i", t[:, 0],
                           np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def _quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return usd_stage_text(*args, **kwargs)


class TestUnits:
    """The failure that renders beautifully at a thousand times the size."""

    def test_the_stage_is_in_millimetres(self):
        vertices, faces = _tetrahedron()
        _, _, _, metadata = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        assert metadata["metersPerUnit"] == MILLIMETRE
        assert MILLIMETRE == 0.001

    def test_it_is_not_left_at_the_usd_default(self):
        """Stated separately from the value, because the way this goes wrong
        is omission rather than a wrong number."""
        vertices, faces = _tetrahedron()
        _, _, _, metadata = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        assert metadata["metersPerUnit"] != 1.0, (
            "the stage is in metres, so every exported part is 1000x too large")

    def test_the_human_readable_metadata_agrees_with_the_stage(self):
        """Two places record the unit — for the importer and for a person
        reading the file. They disagreeing is worse than either being absent.
        """
        vertices, faces = _tetrahedron()
        _, _, _, metadata = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        assert metadata["softcad:metersPerUnit"] == metadata["metersPerUnit"]
        assert metadata["softcad:lengthUnit"] == "millimetre"

    def test_the_up_axis_is_z(self):
        """The kernel is Z-up; USD's default is Y-up, which would lay every
        exported part on its side."""
        vertices, faces = _tetrahedron()
        _, _, _, metadata = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        assert metadata["upAxis"] == "Z"


class TestTheRoundTrip:
    def test_geometry_survives(self):
        vertices, faces = _tetrahedron()
        points, read_faces, _, _ = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        assert np.array_equal(read_faces, faces)
        assert points.shape == vertices.shape
        assert np.abs(points - vertices).max() < 1e-5

    def test_the_volume_survives_to_float32(self):
        """Points are stored as float32, so this is not bit-exact and the
        tolerance says which imprecision is expected. A larger discrepancy
        would mean geometry was lost, not rounded.
        """
        vertices, faces = _tetrahedron()
        points, read_faces, _, _ = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        exact = 10.0 * 8.0 * 6.0 / 6.0            # a corner tetrahedron
        assert _volume(vertices, faces) == pytest.approx(exact, rel=1e-12)
        assert _volume(points, read_faces) == pytest.approx(exact, rel=1e-6)

    @pytest.mark.slow
    def test_a_meshed_part_keeps_its_closed_form_volume(self):
        """End to end on real geometry: a 10 x 6 rectangle extruded 8mm is
        480 mm^3, and the stage must still carry that after a round trip.
        """
        from softcad.fields.sweep import extrude
        from softcad.mesh.marching_cubes import marching_cubes
        from softcad.sketch.profile import Sketch

        field = extrude(Sketch.rectangle(10.0, 6.0), 8.0)
        mesh = marching_cubes(field, bounds=((-8, -6, -2), (8, 6, 10)),
                              resolution=(64, 64, 64))
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)

        points, read_faces, _, _ = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        exported = _volume(points, read_faces)

        assert exported / _volume(vertices, faces) == pytest.approx(1.0, abs=1e-6)
        assert exported / 480.0 == pytest.approx(1.0, abs=0.005), (
            "the stage no longer carries the analytic prism volume")

    def test_the_material_field_survives_exactly(self):
        vertices, faces = _tetrahedron()
        modulus = np.array([6.89e4, 1.2e5, 3.0e5, 9.9e5], dtype=np.float32)
        _, _, primvars, _ = read_stage_text(
            _quiet(vertices, faces, configuration="nominal",
                   youngs_modulus=modulus))
        assert "youngsModulus" in primvars
        assert np.array_equal(primvars["youngsModulus"], modulus)

    def test_a_stage_without_material_carries_none(self):
        vertices, faces = _tetrahedron()
        _, _, primvars, metadata = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        assert "youngsModulus" not in primvars
        assert "softcad:youngsModulusRange" not in metadata


class TestConfigurationIsRequired:
    @pytest.mark.parametrize("configuration", CONFIGURATIONS)
    def test_both_configurations_round_trip(self, configuration):
        vertices, faces = _tetrahedron()
        _, _, _, metadata = read_stage_text(
            _quiet(vertices, faces, configuration=configuration))
        assert metadata["softcad:configuration"] == configuration

    def test_an_unknown_configuration_is_refused(self):
        vertices, faces = _tetrahedron()
        with pytest.raises(ValueError, match="configuration must be one of"):
            usd_stage_text(vertices, faces, configuration="rest")

    def test_it_cannot_be_omitted(self):
        vertices, faces = _tetrahedron()
        with pytest.raises(TypeError):
            usd_stage_text(vertices, faces)


class TestTheStageSaysWhatItDoesNotCarry:
    def test_it_names_its_own_limits(self):
        vertices, faces = _tetrahedron()
        _, _, _, metadata = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        carries = metadata["softcad:carries"]
        for absent in ("feature tree", "boundary conditions", "accuracy envelope"):
            assert absent in carries


class TestStiffnessRange:
    def test_a_wide_range_warns_and_is_recorded(self):
        vertices, faces = _tetrahedron()
        modulus = np.array([6.89e4, 6.89e4, 3.5e9, 3.5e9], dtype=np.float32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            text = usd_stage_text(vertices, faces, configuration="nominal",
                                  youngs_modulus=modulus)
        assert any("Young's modulus" in str(w.message) for w in caught)

        _, _, _, metadata = read_stage_text(text)
        low, high = metadata["softcad:youngsModulusRange"]
        assert low == pytest.approx(6.89e4, rel=1e-5)
        assert high == pytest.approx(3.5e9, rel=1e-5)
        assert metadata["softcad:youngsModulusUnit"] == "pascal"

    def test_a_narrow_range_is_silent(self):
        vertices, faces = _tetrahedron()
        modulus = np.full(4, 6.89e4, dtype=np.float32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            usd_stage_text(vertices, faces, configuration="nominal",
                           youngs_modulus=modulus)
        assert not caught

    def test_the_threshold_is_below_the_seed_part(self):
        """`loaded_finger` is a PLA spine in Ecoflex and spans 5.1e4, so the
        floor has to sit below that or the warning never fires on the one
        two-material part this project ships."""
        assert STIFFNESS_RATIO_WARN < 3.5e9 / 6.89e4


class TestMalformedInputIsRefused:
    def test_a_non_finite_modulus(self):
        vertices, faces = _tetrahedron()
        modulus = np.array([1e5, np.nan, 1e5, 1e5], dtype=np.float32)
        with pytest.raises(ValueError, match="non-finite"):
            usd_stage_text(vertices, faces, configuration="nominal",
                           youngs_modulus=modulus)

    def test_a_non_positive_modulus(self):
        vertices, faces = _tetrahedron()
        modulus = np.array([1e5, 0.0, 1e5, 1e5], dtype=np.float32)
        with pytest.raises(ValueError, match="not a material"):
            usd_stage_text(vertices, faces, configuration="nominal",
                           youngs_modulus=modulus)

    def test_a_modulus_of_the_wrong_length(self):
        vertices, faces = _tetrahedron()
        with pytest.raises(ValueError, match="one value per vertex"):
            usd_stage_text(vertices, faces, configuration="nominal",
                           youngs_modulus=np.ones(3, dtype=np.float32))

    def test_face_indices_outside_the_vertex_array(self):
        vertices, _ = _tetrahedron()
        with pytest.raises(ValueError, match="outside the vertex array"):
            usd_stage_text(vertices, np.array([[0, 1, 99]]),
                           configuration="nominal")

    def test_an_empty_mesh(self):
        with pytest.raises(ValueError, match="nothing to export"):
            usd_stage_text(np.zeros((0, 3)), np.zeros((0, 3), dtype=int),
                           configuration="nominal")

    def test_quads_are_refused_as_input_shape(self):
        vertices, _ = _tetrahedron()
        with pytest.raises(ValueError, match=r"faces must be \(M, 3\)"):
            usd_stage_text(vertices, np.array([[0, 1, 2, 3]]),
                           configuration="nominal")

    def test_metadata_cannot_overwrite_the_stage_critical_keys(self):
        """Otherwise a caller could relabel the units or the configuration,
        which are the two things the file exists to be trusted about."""
        vertices, faces = _tetrahedron()
        with pytest.raises(ValueError, match="stage-critical"):
            usd_stage_text(vertices, faces, configuration="nominal",
                           extra_metadata={"softcad:lengthUnit": "metre"})

    def test_reading_something_that_is_not_a_stage(self):
        with pytest.raises(ValueError, match="not a readable USD stage"):
            read_stage_text("this is not USD")


class TestTheRoute:
    @pytest.fixture()
    def project(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        from softcad.api import export as export_module
        from softcad.api import routes as routes_module
        from softcad.api import store as store_module
        from softcad.api import ws as ws_module
        from softcad.api.app import app

        fresh = store_module.ProjectStore(tmp_path)
        for module in (store_module, ws_module, routes_module, export_module):
            monkeypatch.setattr(module, "store", fresh)
        client = TestClient(app)
        made = client.post("/projects", json={"name": "usd", "seed": "loaded_finger"})
        return client, made.json()["id"], fresh

    def test_it_is_registered_where_the_other_exports_are(self):
        from softcad.api.app import app

        assert "/export/{project_id}/usd" in set(app.openapi()["paths"])

    @pytest.mark.slow
    def test_a_seed_project_exports_a_readable_stage(self, project):
        client, project_id, _ = project
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            response = client.get(f"/export/{project_id}/usd")
        assert response.status_code == 200

        points, faces, primvars, metadata = read_stage_text(response.text)
        assert len(points) > 100 and len(faces) > 100
        assert metadata["metersPerUnit"] == MILLIMETRE
        assert metadata["softcad:configuration"] == "nominal"
        assert metadata["softcad:project"] == project_id
        assert "youngsModulus" in primvars

    @pytest.mark.slow
    def test_the_exported_modulus_is_the_one_the_solver_would_sample(self, project):
        """Cross-checked against `field.material`, the same handle `ws.py`
        samples for the strain margin. A second reading of the palette could
        agree on the range and disagree per vertex.
        """
        client, project_id, fresh = project
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            response = client.get(f"/export/{project_id}/usd")
        points, _, primvars, _ = read_stage_text(response.text)

        field = fresh.get(project_id).document.compile()
        expected = np.asarray(
            field.material.youngs_modulus(points.astype(np.float32)))
        exported = primvars["youngsModulus"]
        # Points came back as float32, so resampling at them is not bitwise
        # identical to sampling at the originals; the check is that the field
        # agrees, not that the floats do.
        assert np.allclose(exported, expected, rtol=1e-3)

    @pytest.mark.slow
    def test_it_records_how_much_material_this_project_cannot_solve(self, project):
        """The sharpest fact about the hand-off: `loaded_finger` is a PLA
        spine at 3500x the Tier 1 ceiling, so a solved configuration in the
        stage came from a solver that cannot represent every phase of it.
        """
        from softcad.sim.xpbd import TIER1_STIFFNESS_CEILING

        client, project_id, _ = project
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            response = client.get(f"/export/{project_id}/usd")
        _, _, _, metadata = read_stage_text(response.text)

        assert metadata["softcad:tier1StiffnessCeiling"] == TIER1_STIFFNESS_CEILING
        beyond = metadata["softcad:beyondTier1Ceiling"]
        assert 0.0 < beyond < 1.0, (
            f"{beyond:.3f} of vertices past the ceiling — a mixed part should "
            "be neither all nor none")

    def test_an_unknown_project_is_404(self, project):
        client, _, _ = project
        assert client.get("/export/no-such-project/usd").status_code == 404

    def test_an_empty_project_is_400(self, project):
        client, _, _ = project
        made = client.post("/projects", json={"name": "empty"})
        empty = made.json()["id"]
        assert client.get(f"/export/{empty}/usd").status_code == 400


class TestTheOptionalDependencyIsDeclared:
    """CI installs with `uv sync --all-extras`, so an undeclared extra means
    the round-trip tests silently skip there rather than run."""

    def _pyproject(self):
        import tomllib
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        with open(root / "pyproject.toml", "rb") as handle:
            return tomllib.load(handle)

    def test_usd_core_is_an_extra(self):
        extras = self._pyproject()["project"]["optional-dependencies"]
        assert "usd" in extras
        assert any("usd-core" in entry for entry in extras["usd"])

    def test_ci_installs_every_extra(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        workflow = (root / ".github" / "workflows"
                    / "tests.yml").read_text(encoding="utf-8")
        assert "--all-extras" in workflow, (
            "CI no longer installs extras, so these tests would skip there "
            "while appearing to pass")


class TestTheSimulationMesh:
    """A volume deformable needs a `UsdGeom.TetMesh`, not a triangle mesh.

    Checked against Omni Physics 107.3's deformables documentation, which
    Mary's P5 asks for before committing to the split. Without the tet prim a
    consumer tetrahedralises the surface itself and simulates a discretisation
    this project never validated — a stage that imports and renders correctly
    while being the wrong mesh.
    """

    def _cube_tets(self):
        """A unit cube as five tetrahedra, all positively oriented."""
        points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                           [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])
        tets = np.array([[0, 1, 3, 4], [1, 2, 3, 6], [1, 3, 4, 6],
                         [1, 4, 5, 6], [3, 4, 6, 7]])
        return points, tets

    def _oriented(self, points, tets):
        corner = np.asarray(points)[np.asarray(tets)]
        return np.einsum("ij,ij->i", corner[:, 1] - corner[:, 0],
                         np.cross(corner[:, 2] - corner[:, 0],
                                  corner[:, 3] - corner[:, 0])) / 6.0

    def test_the_test_geometry_is_actually_a_cube(self):
        """Five tets of total volume 1. If this is wrong, every assertion
        below measures the fixture rather than the exporter."""
        points, tets = self._cube_tets()
        signed = self._oriented(points, tets)
        assert (signed > 0).all()
        assert signed.sum() == pytest.approx(1.0, abs=1e-12)

    def test_it_round_trips_exactly(self):
        vertices, faces = _tetrahedron()
        points, tets = self._cube_tets()
        _, _, _, metadata = read_stage_text(
            _quiet(vertices, faces, configuration="nominal",
                   sim_points=points, sim_tets=tets))
        assert np.array_equal(metadata["simulationTets"], tets)
        assert np.abs(metadata["simulationPoints"] - points).max() < 1e-6
        assert metadata["softcad:simulationTetCount"] == len(tets)

    def test_both_volumes_are_recorded(self):
        vertices, faces = _tetrahedron()
        points, tets = self._cube_tets()
        _, _, _, metadata = read_stage_text(
            _quiet(vertices, faces, configuration="nominal",
                   sim_points=points, sim_tets=tets))
        assert metadata["softcad:simulationMeshVolume"] == pytest.approx(1.0, abs=1e-9)
        assert metadata["softcad:surfaceMeshVolume"] == pytest.approx(
            _volume(vertices, faces), rel=1e-9)

    def test_an_inverted_tetrahedron_is_refused(self):
        """Refused, not warned about. A negative Jacobian is not rejected by a
        solver — it is driven further inside out from the first step, so there
        is no reading of the stage under which it is what the author meant."""
        vertices, faces = _tetrahedron()
        points, tets = self._cube_tets()
        broken = tets.copy()
        broken[0] = broken[0][[1, 0, 2, 3]]
        assert (self._oriented(points, broken) <= 0).any(), "fixture not inverted"
        with pytest.raises(ValueError, match="non-positive"):
            usd_stage_text(vertices, faces, configuration="nominal",
                           sim_points=points, sim_tets=broken)

    def test_a_degenerate_tetrahedron_is_refused(self):
        vertices, faces = _tetrahedron()
        points, _ = self._cube_tets()
        flat = np.vstack([points, [[0.5, 0.5, 0.0]]])
        with pytest.raises(ValueError, match="non-positive"):
            usd_stage_text(vertices, faces, configuration="nominal",
                           sim_points=flat, sim_tets=np.array([[0, 1, 2, 8]]))

    def test_half_a_simulation_mesh_is_refused(self):
        vertices, faces = _tetrahedron()
        points, tets = self._cube_tets()
        for kwargs in ({"sim_points": points}, {"sim_tets": tets}):
            with pytest.raises(ValueError, match="needs both"):
                usd_stage_text(vertices, faces, configuration="nominal", **kwargs)

    def test_tet_indices_outside_the_vertex_array(self):
        vertices, faces = _tetrahedron()
        points, _ = self._cube_tets()
        with pytest.raises(ValueError, match="outside the simulation vertex"):
            usd_stage_text(vertices, faces, configuration="nominal",
                           sim_points=points, sim_tets=np.array([[0, 1, 2, 99]]))

    def test_a_disagreeing_simulation_volume_warns(self):
        """The two meshes are one solid at two discretisations. A gap means
        the consumer simulates a part that is not the one shown."""
        vertices, faces = _tetrahedron()
        points, tets = self._cube_tets()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            usd_stage_text(vertices, faces, configuration="nominal",
                           sim_points=points, sim_tets=tets)
        assert any("encloses" in str(w.message) for w in caught), (
            "a unit cube against an 80 mm^3 tetrahedron should not agree")

    def test_a_stage_without_a_simulation_mesh_records_none(self):
        vertices, faces = _tetrahedron()
        _, _, _, metadata = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        assert "simulationTets" not in metadata
        assert "softcad:simulationMeshVolume" not in metadata


@pytest.mark.slow
class TestTheSimulationMeshVolumeFidelity:
    """What the tet mesh's own volume is worth, against closed forms.

    The measurement behind `SIM_MESH_VOLUME_TOLERANCE`. A first attempt used a
    10 x 6 x 8 box on a unit grid and read *exactly* 480.0000 — which was the
    grid aligning with the part, not accuracy. Shapes that cannot align tell a
    different story.
    """

    def _tet_volume(self, field, resolution, bounds):
        from softcad.sim.tetmesh import tetrahedralize

        mesh = tetrahedralize(field, resolution=resolution, bounds=bounds)
        points = np.asarray(mesh.vertices, dtype=float)
        tets = np.asarray(mesh.tets)
        corner = points[tets]
        signed = np.einsum("ij,ij->i", corner[:, 1] - corner[:, 0],
                           np.cross(corner[:, 2] - corner[:, 0],
                                    corner[:, 3] - corner[:, 0])) / 6.0
        return float(signed.sum()), int((signed <= 0).sum())

    def test_no_element_is_ever_inverted(self):
        """The property that matters for stability, and the one the exporter
        refuses on. Checked across shapes and resolutions."""
        from softcad.fields import primitives as prim

        cases = [(prim.sphere(7.3), ((-9.0,) * 3, (9.0,) * 3)),
                 (prim.box((7.3, 4.1, 5.7)), ((-6.0,) * 3, (6.0,) * 3))]
        for field, bounds in cases:
            for resolution in (12, 16, 24):
                _, inverted = self._tet_volume(field, resolution, bounds)
                assert inverted == 0

    def test_a_sphere_lands_within_a_couple_of_percent(self):
        from softcad.fields import primitives as prim

        exact = 4.0 / 3.0 * math.pi * 7.3 ** 3
        ratios = [self._tet_volume(prim.sphere(7.3), r,
                                   ((-9.0,) * 3, (9.0,) * 3))[0] / exact
                  for r in (12, 16, 24)]
        assert all(0.98 < r < 1.02 for r in ratios), ratios

    def test_an_off_grid_box_is_worse_and_does_not_settle(self):
        """Why the tolerance is 8% and not 1%: this is a flat-faced solid,
        where a grid mesher might be expected to do best, and it is the worst
        case measured — because the faces fall between grid planes.
        """
        from softcad.fields import primitives as prim

        exact = 7.3 * 4.1 * 5.7
        ratios = [self._tet_volume(prim.box((7.3, 4.1, 5.7)), r,
                                   ((-6.0,) * 3, (6.0,) * 3))[0] / exact
                  for r in (16, 24, 32)]
        assert max(abs(r - 1.0) for r in ratios) > 0.02, (
            f"the off-grid box now tracks its closed form closely ({ratios}); "
            "SIM_MESH_VOLUME_TOLERANCE was set for a coarser mesher and "
            "should be re-derived")
        assert all(abs(r - 1.0) < SIM_MESH_VOLUME_TOLERANCE for r in ratios), (
            f"beyond the tolerance the exporter allows: {ratios}")


class TestTheRouteCarriesTheSimulationMesh:
    def test_the_export_resolution_matches_the_solver(self):
        """Drifting apart would mean handing off a mesh nothing here solved."""
        from softcad.api.export import SOLVE_TET_RESOLUTION
        from softcad.api.ws import SOLVE_RESOLUTION

        assert SOLVE_TET_RESOLUTION == SOLVE_RESOLUTION

    @pytest.mark.slow
    def test_a_seed_project_exports_tets_beside_its_surface(self, tmp_path,
                                                            monkeypatch):
        from fastapi.testclient import TestClient

        from softcad.api import export as export_module
        from softcad.api import routes as routes_module
        from softcad.api import store as store_module
        from softcad.api import ws as ws_module
        from softcad.api.app import app

        fresh = store_module.ProjectStore(tmp_path)
        for module in (store_module, ws_module, routes_module, export_module):
            monkeypatch.setattr(module, "store", fresh)
        client = TestClient(app)
        project_id = client.post(
            "/projects", json={"name": "usd", "seed": "loaded_finger"}
        ).json()["id"]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            response = client.get(f"/export/{project_id}/usd")
        assert response.status_code == 200
        _, _, _, metadata = read_stage_text(response.text)

        tets = metadata["simulationTets"]
        assert tets.ndim == 2 and tets.shape[1] == 4 and len(tets) > 10
        assert metadata["softcad:simulationResolution"] == 8
        ratio = metadata["softcad:simulationVolumeRatio"]
        assert abs(ratio - 1.0) < SIM_MESH_VOLUME_TOLERANCE, (
            f"the seed part's two meshes disagree by {abs(ratio - 1) * 100:.1f}%")


@pytest.mark.slow
class TestTheSolvedConfiguration:
    """The branch that had never been run.

    `usd_stage_text` was parametrised over both configurations from the
    start, so the *function* was covered — but nothing populated
    `record.last_solve` and exported through the route. That branch had two
    defects, and neither is the kind a type checker finds:

    * `SolveSnapshot.mesh` is the **tet** mesh, retained because
      `strain_report` needs `mesh.tets`. It has no `.faces`, so the export
      raised `AttributeError` and returned 500.
    * `mesh.vertices` are the **rest** positions. The deformed ones are
      `result.positions`. Exporting the former labelled `solved` is precisely
      the pre-stressed-reference hazard `fab.usd`'s docstring warns about, and
      it is invisible in the resulting file.

    A test over `CONFIGURATIONS` gave the appearance of covering this.
    """

    def _solved_project(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        from softcad.api import export as export_module
        from softcad.api import routes as routes_module
        from softcad.api import store as store_module
        from softcad.api import ws as ws_module
        from softcad.api.app import app

        fresh = store_module.ProjectStore(tmp_path)
        for module in (store_module, ws_module, routes_module, export_module):
            monkeypatch.setattr(module, "store", fresh)
        client = TestClient(app)
        project_id = client.post(
            "/projects", json={"name": "solved", "seed": "loaded_finger"}
        ).json()["id"]

        # `loaded_finger` rather than a simpler seed because it is the only
        # one carrying boundary conditions; without a load the solver refuses
        # and there is no solved state to export. Coarse and short on purpose:
        # this test is about the export path, not about the deflection.
        with client.websocket_connect(f"/ws/{project_id}") as sock:
            sock.receive_json()
            sock.receive_json()
            sock.send_json({"type": "solve", "quality": "preview",
                            "max_steps": 8, "resolution": 6})
            for _ in range(120):
                message = sock.receive_json()
                if message.get("type") in ("solve", "error"):
                    break
        assert message.get("type") == "solve", message.get("message")
        snapshot = fresh.get(project_id).last_solve
        assert snapshot is not None, "the solve was not retained"
        return client, project_id, fresh, snapshot

    def test_it_exports_the_deformed_points_not_the_rest_ones(self, tmp_path,
                                                              monkeypatch):
        client, project_id, _, snapshot = self._solved_project(tmp_path, monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            response = client.get(f"/export/{project_id}/usd")
        assert response.status_code == 200, response.text[:300]

        points, _, _, metadata = read_stage_text(response.text)
        rest = np.asarray(snapshot.mesh.vertices)
        deformed = np.asarray(snapshot.result.positions)

        assert metadata["softcad:configuration"] == "solved"
        assert np.abs(points - deformed).max() < 1e-4, (
            "the stage does not carry the solved positions")

        moved = float(np.linalg.norm(deformed - rest, axis=1).max())
        assert moved > 0.1, f"the part barely deformed ({moved:.4f} mm); this "\
                            "test cannot tell rest from solved"
        assert np.abs(points - rest).max() > 0.1, (
            "the stage carries the rest shape under a `solved` label")

    def test_the_recorded_displacement_is_the_measured_one(self, tmp_path,
                                                           monkeypatch):
        client, project_id, _, snapshot = self._solved_project(tmp_path, monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            response = client.get(f"/export/{project_id}/usd")
        _, _, _, metadata = read_stage_text(response.text)

        expected = float(np.linalg.norm(
            np.asarray(snapshot.result.positions)
            - np.asarray(snapshot.mesh.vertices), axis=1).max())
        assert metadata["softcad:peakDisplacement"] == pytest.approx(expected,
                                                                    rel=1e-6)
        assert metadata["softcad:solveQuality"] == snapshot.quality

    def test_it_hands_off_the_solve_own_tet_mesh(self, tmp_path, monkeypatch):
        """Not a fresh tetrahedralisation. Re-meshing here would export a
        discretisation different from the one that produced the shape, which
        is the whole failure the tet export exists to prevent."""
        client, project_id, _, snapshot = self._solved_project(tmp_path, monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            response = client.get(f"/export/{project_id}/usd")
        _, _, _, metadata = read_stage_text(response.text)

        assert np.array_equal(metadata["simulationTets"],
                              np.asarray(snapshot.mesh.tets))
        assert np.abs(metadata["simulationPoints"]
                      - np.asarray(snapshot.result.positions)).max() < 1e-4
        assert "softcad:simulationResolution" not in metadata, (
            "a solved stage carries the solve's mesh, so a nominal "
            "resolution would describe a mesh that is not in the file")

    def test_no_element_inverts_at_this_deformation(self, tmp_path, monkeypatch):
        """The exporter refuses inverted tets, so a solved export succeeding
        is itself the check — this states what it measured rather than
        leaving it implicit in a 200."""
        client, project_id, _, snapshot = self._solved_project(tmp_path, monkeypatch)
        points = np.asarray(snapshot.result.positions)
        tets = np.asarray(snapshot.mesh.tets)
        corner = points[tets]
        signed = np.einsum("ij,ij->i", corner[:, 1] - corner[:, 0],
                           np.cross(corner[:, 2] - corner[:, 0],
                                    corner[:, 3] - corner[:, 0])) / 6.0
        assert (signed > 0).all(), (
            f"{int((signed <= 0).sum())} tets inverted under a peak "
            "displacement the solver accepted")

    def test_editing_the_document_reverts_the_export_to_nominal(self, tmp_path,
                                                                monkeypatch):
        """The invariance that matters most here.

        A retained solve held past an edit is a deformation of a shape that no
        longer exists. `invalidate_solve` drops it, and the export must follow
        — otherwise the stage carries old displacements on new geometry, which
        would not crash and would look entirely reasonable.
        """
        client, project_id, fresh, _ = self._solved_project(tmp_path, monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            before = read_stage_text(
                client.get(f"/export/{project_id}/usd").text)[3]
        assert before["softcad:configuration"] == "solved"

        fresh.get(project_id).invalidate_solve()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            after = read_stage_text(
                client.get(f"/export/{project_id}/usd").text)[3]
        assert after["softcad:configuration"] == "nominal"
        assert "softcad:peakDisplacement" not in after


class TestItIsReachableByHand:
    """Recorded as unreachable in 2.47 and again in 2.48.

    The route existed with nothing pointing at it, which for anyone who does
    not read the server is the same as it not existing — the identical gap
    session 135 found for the report export. Checked against the registered
    OpenAPI path rather than a literal typed twice, because that is the
    mistake session 135 actually made in its own tests.
    """

    def _panel(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        return (root / "frontend" / "src" / "components"
                / "ExportPanel.tsx").read_text(encoding="utf-8")

    def test_the_panel_links_to_the_registered_route(self):
        from pathlib import Path
        from softcad.api.app import app

        assert "/export/{project_id}/usd" in set(app.openapi()["paths"])
        root = Path(__file__).resolve().parents[1]
        requests = (root / "frontend" / "src" / "projectRequests.ts").read_text(encoding="utf-8")
        assert "/export/${encodeURIComponent(job.projectId)}/${operation}" in requests
        assert "projectResponse(job, 'usd')" in self._panel()

    def test_the_button_sits_with_the_other_exports(self):
        panel = self._panel()
        assert panel.index("projectResponse(job, 'stl')") < panel.index(
            "projectResponse(job, 'usd')"), "the USD button is outside the export panel"

    def test_the_panel_states_the_two_silent_failure_modes(self):
        """Units and configuration are the two things a consumer cannot see
        from the file, and the person clicking is the only one who knows
        which they wanted."""
        panel = self._panel()
        assert "millimetres" in panel
        assert "solved" in panel and "nominal" in panel


class TestTheLinearRegimeLimit:
    """Where a solved stage stops carrying a validated accuracy claim."""

    def _pair(self, shift):
        vertices, faces = _tetrahedron()
        moved = vertices.copy()
        moved[3, 2] += shift
        return moved, faces, vertices

    def test_a_small_deflection_is_recorded_and_silent(self):
        moved, faces, rest = self._pair(0.2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            text = usd_stage_text(moved, faces, configuration="solved",
                                  rest_points=rest)
        assert not [w for w in caught if "validated" in str(w.message)]
        _, _, _, metadata = read_stage_text(text)
        assert metadata["softcad:peakDeflectionFraction"] == pytest.approx(0.02,
                                                                          abs=1e-6)
        assert metadata["softcad:linearRegimeLimit"] == LINEAR_REGIME_DEFLECTION

    def test_a_large_deflection_warns(self):
        moved, faces, rest = self._pair(5.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            usd_stage_text(moved, faces, configuration="solved", rest_points=rest)
        assert any("validated" in str(w.message) for w in caught)

    def test_the_fraction_is_relative_to_the_part_not_absolute(self):
        """5 mm is nothing on a metre-long part and everything on a 10 mm one.
        A limit in millimetres would be wrong for every part but one."""
        vertices, faces = _tetrahedron()
        big = vertices * 100.0
        moved = big.copy()
        moved[3, 2] += 5.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            text = usd_stage_text(moved, faces, configuration="solved",
                                  rest_points=big)
        assert not [w for w in caught if "validated" in str(w.message)]
        _, _, _, metadata = read_stage_text(text)
        assert metadata["softcad:peakDeflectionFraction"] < 0.01

    def test_a_nominal_stage_carries_no_deflection(self):
        """A part that has not moved would otherwise record a decorative zero
        and imply a solve happened."""
        vertices, faces = _tetrahedron()
        _, _, _, metadata = read_stage_text(
            _quiet(vertices, faces, configuration="nominal"))
        assert "softcad:peakDeflectionFraction" not in metadata

    def test_mismatched_rest_points_are_refused(self):
        vertices, faces = _tetrahedron()
        with pytest.raises(ValueError, match="must match the exported points"):
            usd_stage_text(vertices, faces, configuration="solved",
                           rest_points=vertices[:3])


@pytest.mark.slow
class TestWhereTierOneLeavesItsPlateau:
    """The measurement behind `LINEAR_REGIME_DEFLECTION`.

    Run as a load sweep because that is the only way to tell a validated
    ratio from two errors cancelling: a real linear regime shows a **plateau**,
    and a ratio that merely passes through a plausible value as the load
    varies is telling you nothing.

    It also answers a question left open in 2.49 — at what deformation do
    elements invert? Across a 400x load range taking the tip from 2.8% to
    121% of the beam's length: **they do not**. The exporter's inversion guard
    will not fire on a Tier 1 solve, and the real hazard is the opposite, a
    saturated shape exported as a settled one.
    """

    #: Cached across the three tests below. The correctly-meshed beam is 1344
    #: tets against the starved mesh's 288, so re-running the sweep per test
    #: made this class alone longer than the rest of the solve tier put
    #: together. One sweep, three questions asked of it.
    _cache = {}

    def _sweep(self):
        if "rows" in self._cache:
            return self._cache["rows"], self._cache["rest"]
        rows, rest = self._sweep_uncached()
        self._cache["rows"], self._cache["rest"] = rows, rest
        return rows, rest

    def _sweep_uncached(self):
        from softcad.fields import primitives as prim
        from softcad.materials import field as material_field
        from softcad.materials.model import preset
        from softcad.sim.boundary import AppliedLoad, FixedSupport, Selector
        from softcad.sim.tetmesh import tetrahedralize
        from softcad.sim.xpbd import XPBDSolver

        length, width, height = 60.0, 10.0, 8.0
        material = preset("ecoflex_00_30")
        field = prim.box((length, width, height)).with_material(
            material_field.uniform(material))
        # Default bounds. Passing explicit ones starved this mesh to
        # 58.3 x 8.0 x 8.0 for a part drawn 60 x 10 x 8 and moved the measured
        # ratio from 0.517 to 0.332 — see `sim.tetmesh.MIN_PART_CELLS`.
        mesh = tetrahedralize(field, resolution=14)
        tets = np.asarray(mesh.tets)
        fixed = FixedSupport(Selector("half_space",
                                      {"axis": "x", "value": -length / 2 + 3,
                                       "side": "below"}))

        # E is stored in pascals and every length here is millimetres, so it
        # has to be N/mm^2. The first run of this measurement did not convert
        # and made the beam 1e6 times too stiff — every ratio came out in the
        # tens of thousands, which is the only reason it was obvious.
        modulus = material.E / 1.0e6
        second_moment = width * height ** 3 / 12.0
        shear = modulus / (2.0 * (1.0 + 0.45))

        def closed_form(force):
            return (force * length ** 3 / (3.0 * modulus * second_moment)
                    + force * length / ((5.0 / 6.0) * shear * width * height))

        def signed(points):
            corner = np.asarray(points)[tets]
            return np.einsum("ij,ij->i", corner[:, 1] - corner[:, 0],
                             np.cross(corner[:, 2] - corner[:, 0],
                                      corner[:, 3] - corner[:, 0])) / 6.0

        rows = []
        # Chosen so at least three loads land inside the linear regime on
        # the *correctly meshed* beam. The default-bounds mesh deflects about
        # three times as far per unit load as the starved one this sweep first
        # used, so the old list put only two points inside it.
        for force in (0.001, 0.002, 0.003, 0.005, 0.020, 0.050):
            load = AppliedLoad(
                Selector("half_space", {"axis": "x", "value": length / 2 - 3,
                                        "side": "above"}), (0.0, 0.0, -force))
            solver = XPBDSolver(mesh, [fixed, load], quality="accurate")
            solver.field = field
            result = solver.solve_to_rest(120)
            peak = float(np.abs(result.displacement[:, 2]).max())
            rows.append({
                "force": force,
                "fraction": peak / length,
                "ratio": peak / closed_form(force),
                "inverted": int((signed(result.positions) <= 0).sum()),
                "volume": float(signed(result.positions).sum()),
            })
        return rows, float(signed(mesh.vertices).sum())

    def test_there_is_a_plateau_and_the_limit_sits_at_its_edge(self):
        rows, _ = self._sweep()
        plateau = [r for r in rows if r["fraction"] <= LINEAR_REGIME_DEFLECTION]
        assert len(plateau) >= 3, (
            f"only {len(plateau)} loads inside the limit; the sweep cannot "
            "show a plateau")
        ratios = [r["ratio"] for r in plateau]
        assert max(ratios) - min(ratios) < 0.01, (
            f"no plateau inside the stated linear regime: {ratios}")

        beyond = [r["ratio"] for r in rows
                  if r["fraction"] > LINEAR_REGIME_DEFLECTION]
        assert beyond and min(beyond) < min(ratios) - 0.02, (
            "the ratio does not fall away past the limit, so the limit is "
            f"not where the regime ends: {rows}")

    def test_nothing_inverts_at_any_load(self):
        """The answer to 2.49's open question, and the reason the export's
        inversion guard is a backstop rather than an active limit."""
        rows, _ = self._sweep()
        assert all(r["inverted"] == 0 for r in rows), rows
        assert max(r["fraction"] for r in rows) > 0.5, (
            "the sweep never deformed the part far enough for the claim to "
            "mean anything")

    def test_volume_is_conserved_through_the_sweep(self):
        """An invariance the solver must hold whatever regime it is in, and
        the evidence that the large-deflection results are a modelling limit
        rather than the solve falling apart."""
        rows, rest_volume = self._sweep()
        for row in rows:
            assert row["volume"] / rest_volume == pytest.approx(1.0, abs=0.01), row
