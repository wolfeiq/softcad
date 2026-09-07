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
    MILLIMETRE,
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
