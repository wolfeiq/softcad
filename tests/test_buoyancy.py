"""Hydrostatics for a fully submerged part, checked against closed form.

#174. The target morphology is a swimmer (Mary, 2026-09-13), which is what moved
buoyancy from a Stage 3 nice-to-have to near-term.

THE DEFECT THESE TESTS EXIST FOR. The obvious implementation takes the centre of
buoyancy to be `MassProperties.centroid_mm`. That is the centroid of the SOLID,
and a submerged body displaces everything inside its outer watertight surface,
including sealed gas-filled cavities. Worse, centroid and centre of mass are the
same integral differing only by the density weight, so on any uniform-material
part they are identical and the CB-CM separation comes out as exactly zero —
"neutrally stable, zero righting moment" for every single-material part in the
repo. Measured here: a 20mm cube with a sealed r=4 cavity at +3z reports
separation +0.1006mm (stable) from the envelope and -0.0000mm from the solid.

The sign is the thing most likely to ship backwards, so it is tested in both
directions on the same part: cavity high is stable, cavity low is unstable, and
the two separations must be equal and opposite.
"""

from __future__ import annotations

import numpy as np
import pytest

import softcad as sc
from softcad.buoyancy import (FRESH_WATER_KG_M3, GRAVITY_M_S2, SEA_WATER_KG_M3,
                              trim,
                              buoyancy)
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.measure import displaced_volume, mass_properties

RESOLUTION = 48

#: Denser than water, so it sinks. A datasheet-style number chosen for the test,
#: not a measured material — this project has none (Mary, 2026-09-13).
DENSE = Material(name="dense", E=2.0e5, nu=0.45, rho=2000.0)
LIGHT = Material(name="light", E=2.0e5, nu=0.45, rho=500.0)


def _cube(material=DENSE):
    return sc.box((20.0, 20.0, 20.0)).with_material(mfield.uniform(material))


def _hollow_cube(cavity_z: float, material=DENSE):
    """A 20mm cube with a sealed r=4 cavity offset along z.

    r=4 at |z|=3 leaves a 3mm wall, which matters: a cavity tangent to the face
    is not enclosed at all, and an earlier version of this fixture used r=5 at
    z=5 in the same cube, which is tangent. The flood fill correctly reported no
    cavity and the envelope equalled the solid, so the fixture silently tested
    nothing.
    """
    solid = sc.box((20.0, 20.0, 20.0))
    return (solid - sc.sphere(4.0, center=(0.0, 0.0, cavity_z))).with_material(
        mfield.uniform(material))


# Frozen sampling domains for historical lattice-phase regressions. These are
# explicit analysis inputs, not automatic-bound estimates or accuracy claims.
# Authored bounds intentionally changed the default lattice in #321.
ARM_REGRESSION_BOUNDS = ((-10.16210739614995, -10.16210739614995, -20.36406619385343),
                         (10.16210739614995, 10.16210739614995, 20.36406619385342))
CUBE_REGRESSION_BOUNDS = ((-10.364741641337385,) * 3,
                          (10.364741641337384,) * 3)


class TestAgainstClosedForm:

    def test_a_uniform_sphere_has_its_centre_of_buoyancy_at_its_centre_of_mass(self):
        """The case with an analytic answer: a uniform sphere is neutrally
        oriented, and any separation it reports is integration error."""
        part = sc.sphere(10.0).with_material(mfield.uniform(DENSE))
        result = buoyancy(part, resolution=RESOLUTION)

        analytic = 4.0 / 3.0 * np.pi * 10.0 ** 3
        assert result.displaced_mm3 == pytest.approx(analytic, rel=0.002)
        assert result.separation_mm == pytest.approx(0.0, abs=1e-9)
        assert result.righting_moment_n_mm_per_rad == pytest.approx(0.0, abs=1e-12)
        assert result.cavity_count == 0

    def test_the_forces_are_rho_g_v_and_m_g(self):
        """Both sides of the net force, against arithmetic done here."""
        part = sc.sphere(10.0).with_material(mfield.uniform(DENSE))
        result = buoyancy(part, resolution=RESOLUTION)

        expected_buoyancy = FRESH_WATER_KG_M3 * GRAVITY_M_S2 * result.displaced_mm3 / 1.0e9
        assert result.buoyant_force_n == pytest.approx(expected_buoyancy, rel=1e-12)

        mass = mass_properties(part, resolution=RESOLUTION)
        assert result.weight_n == pytest.approx(
            mass.mass_g / 1000.0 * GRAVITY_M_S2, rel=1e-12)
        assert result.net_downward_force_n == pytest.approx(
            result.weight_n - result.buoyant_force_n, rel=1e-12)

    def test_density_decides_whether_it_sinks(self):
        heavy = buoyancy(sc.sphere(10.0).with_material(mfield.uniform(DENSE)),
                         resolution=RESOLUTION)
        light = buoyancy(sc.sphere(10.0).with_material(mfield.uniform(LIGHT)),
                         resolution=RESOLUTION)

        assert heavy.sinks is True and heavy.net_downward_force_n > 0.0
        assert light.sinks is False and light.net_downward_force_n < 0.0
        # same geometry, so the buoyant force is the same and only weight moved
        assert heavy.buoyant_force_n == pytest.approx(light.buoyant_force_n, rel=1e-12)


class TestTheStabilitySign:
    """The half most likely to ship backwards.

    A submerged body is stable when the centre of buoyancy is ABOVE the centre
    of mass — the opposite of the floating-hull rule, where a metacentre above
    the centre of mass can make a boat stable with its centre of buoyancy below.
    There is no waterplane here, so `BM = I/V = 0` and the metacentre sits at B.
    """

    def test_a_gas_pocket_high_is_stable_and_a_gas_pocket_low_is_not(self):
        high = buoyancy(_hollow_cube(+3.0), resolution=RESOLUTION)
        low = buoyancy(_hollow_cube(-3.0), resolution=RESOLUTION)

        assert high.stable is True, "air above ballast must right itself"
        assert low.stable is False, "air below ballast must flip"
        assert high.separation_mm > 0.0 and low.separation_mm < 0.0

        # the same part mirrored, so the magnitudes must match
        assert high.separation_mm == pytest.approx(-low.separation_mm, rel=1e-9)
        assert high.righting_moment_n_mm_per_rad == pytest.approx(
            -low.righting_moment_n_mm_per_rad, rel=1e-9)

    def test_the_separation_is_measured_along_up(self):
        """`up` is a direction, not a convention buried in the axis order."""
        part = _hollow_cube(+3.0)
        default = buoyancy(part, resolution=RESOLUTION)
        inverted = buoyancy(part, resolution=RESOLUTION, up=(0.0, 0.0, -1.0))
        sideways = buoyancy(part, resolution=RESOLUTION, up=(1.0, 0.0, 0.0))

        assert inverted.separation_mm == pytest.approx(-default.separation_mm, rel=1e-12)
        # the cavity is offset along z only, so nothing separates along x
        assert sideways.separation_mm == pytest.approx(0.0, abs=1e-9)

    def test_a_zero_up_direction_is_refused(self):
        with pytest.raises(ValueError, match="non-zero"):
            buoyancy(_cube(), resolution=RESOLUTION, up=(0.0, 0.0, 0.0))


class TestTheSolidIsNotTheDisplacedVolume:
    """The defect this feature was rewritten for, pinned in both directions."""

    def test_the_solid_centroid_reports_a_stable_part_as_neutral(self):
        """Why the envelope is computed at all.

        The flooded reading takes displaced volume as the solid, which for a
        uniform-material part puts the centre of buoyancy exactly on the centre
        of mass. That is the answer the first version of this feature would have
        given for every single-material part in the repo.
        """
        part = _hollow_cube(+3.0)
        sealed = buoyancy(part, resolution=RESOLUTION, cavities_flooded=False)
        flooded = buoyancy(part, resolution=RESOLUTION, cavities_flooded=True)

        assert sealed.stable is True
        assert sealed.separation_mm > 0.05
        assert flooded.separation_mm == pytest.approx(0.0, abs=1e-9), (
            "a uniform part's solid centroid IS its centre of mass, so the "
            "flooded reading cannot see orientation at all")
        assert flooded.displaced_mm3 < sealed.displaced_mm3

    def test_the_cavity_volume_is_low_by_a_margin_that_shrinks_with_the_cell(self):
        """The cavity is found by SDF sign, so a wall cell whose centre is
        inside the solid contributes nothing even when most of it is void. The
        result is systematically LOW and first-order in cell size, which is
        asserted as convergence rather than as a fixed tolerance — a tolerance
        would pass equally against a number that never improves."""
        analytic = 4.0 / 3.0 * np.pi * 4.0 ** 3
        coarse = displaced_volume(_hollow_cube(+3.0), resolution=32)
        fine = displaced_volume(_hollow_cube(+3.0), resolution=RESOLUTION)

        assert len(fine.cavities) == 1
        for found in (coarse, fine):
            assert found.cavities[0].volume_mm3 < analytic, "the bias is low"
        assert fine.cavities[0].volume_mm3 > coarse.cavities[0].volume_mm3, (
            "refining must close the gap, or this is an error rather than a "
            "discretisation")
        assert fine.cavities[0].volume_mm3 == pytest.approx(analytic, rel=0.06)

    def test_the_cavities_sum_to_exactly_what_the_envelope_adds(self):
        """Exact, not approximate: both are the same void-fraction sum.

        An earlier version counted whole cells for the cavity and this invariant
        failed by 10.2mm3 against the 257.87mm3 the envelope adds — 4.0%. It was
        first written up as "10.2 of 7998.5mm3", which is 0.13% and names the
        whole-cell envelope total rather than the quantity the error is an error
        in. Both denominators reproduce, which is why the wrong one is easy to
        miss.
        """
        found = displaced_volume(_hollow_cube(+3.0), resolution=RESOLUTION)

        assert found.envelope_mm3 - found.solid_mm3 == pytest.approx(
            sum(c.volume_mm3 for c in found.cavities), rel=1e-12)

    def test_a_part_with_no_void_collapses_to_one_number(self):
        """The common case: the two bounds must be EQUAL, not merely close, so
        the readout reads as one number rather than a suspicious near-miss."""
        found = displaced_volume(_cube(), resolution=RESOLUTION)

        assert found.cavities == []
        assert found.has_enclosed_void is False
        assert found.envelope_mm3 == found.solid_mm3
        assert found.envelope_centroid_mm == found.solid_centroid_mm

    def test_displaced_volume_and_mass_properties_share_a_grid(self):
        """They are sampled by the same helper, so the solid figures must agree
        to the bit. A centre of buoyancy and a centre of mass measured on two
        different grids have a separation that measures the grids."""
        part = _hollow_cube(+3.0)
        found = displaced_volume(part, resolution=RESOLUTION)
        mass = mass_properties(part, resolution=RESOLUTION)

        assert found.solid_mm3 == mass.volume_mm3
        assert found.solid_centroid_mm == mass.centroid_mm
        assert found.cell_mm == mass.cell_mm
        assert found.contained == mass.contained


class TestWhatItRefuses:

    def test_a_part_with_no_material_is_refused_by_name(self):
        """`mass_properties` returns volume alone rather than substituting a
        density; buoyancy cannot do the same, because weight is half the answer."""
        with pytest.raises(ValueError, match="no material"):
            buoyancy(sc.sphere(10.0), resolution=RESOLUTION)

    def test_sea_water_and_fresh_water_are_not_the_same_answer(self):
        """2.7% apart, which is larger than several effects this project
        reports — so `water` is not a specification."""
        part = sc.sphere(10.0).with_material(mfield.uniform(DENSE))
        fresh = buoyancy(part, resolution=RESOLUTION,
                         water_density_kg_m3=FRESH_WATER_KG_M3)
        sea = buoyancy(part, resolution=RESOLUTION,
                       water_density_kg_m3=SEA_WATER_KG_M3)

        assert sea.buoyant_force_n > fresh.buoyant_force_n
        assert sea.buoyant_force_n / fresh.buoyant_force_n == pytest.approx(
            SEA_WATER_KG_M3 / FRESH_WATER_KG_M3, rel=1e-12)
        assert sea.water_density_kg_m3 == SEA_WATER_KG_M3


class TestItReachesTheApp:
    """Rule 9: a capability that stops at the API boundary is the bug."""

    @staticmethod
    def _fresh_store(tmp_path, monkeypatch):
        from softcad.api import store as store_module

        fresh = store_module.ProjectStore(tmp_path)
        monkeypatch.setattr(store_module, "store", fresh)
        monkeypatch.setattr("softcad.api.routes.store", fresh)
        monkeypatch.setattr("softcad.api.ws.store", fresh)
        return fresh

    @staticmethod
    def _await_type(ws, *wanted):
        seen = []
        for _ in range(64):
            message = ws.receive_json()
            seen.append(message.get("type"))
            if message.get("type") in wanted:
                return message
        raise AssertionError(f"never saw any of {wanted}; saw {seen}")

    def _run(self, tmp_path, monkeypatch, name, params=None):
        from fastapi.testclient import TestClient

        from softcad.api.app import app

        self._fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects",
                              json={"name": name, "seed": "loaded_finger"}).json()

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "run_analysis", "kind": "buoyancy",
                          "request_id": "buoyancy", "params": params or {}})
            return self._await_type(ws, "analysis", "error")

    def test_the_readout_reaches_the_browser_with_a_basis(self, tmp_path, monkeypatch):
        msg = self._run(tmp_path, monkeypatch, "buoy",
                        {"resolutions": [24, 32]})

        assert msg["type"] == "analysis", msg
        assert msg["kind"] == "buoyancy"
        assert msg["quantities"], "no readout reached the browser"

        names = [q["name"] for q in msg["quantities"]]
        assert any("displaced volume" in n for n in names), names
        assert any("above centre of mass" in n for n in names), (
            "the stability number must name its own direction in the label, "
            "because a bare 'separation' hides which way the part hangs")

        for quantity in msg["quantities"]:
            assert quantity["basis"].strip(), "a number without a basis is a float"

        separation = [q for q in msg["quantities"] if "above centre of mass" in q["name"]][0]
        assert "POSITIVE IS STABLE" in separation["basis"]
        assert "opposite of the floating-hull rule" in separation["basis"], (
            "the basis must say the submerged rule differs from the boat rule, "
            "or a reader applies the one they already know")

        joined = " ".join(msg["notes"])
        assert "Fully submerged" in joined
        assert "changes no solve" in joined, (
            "a buoyancy readout must not read as 'the tool now does submerged "
            "parts' — added mass is still the dominant term and still absent")
        assert "Rest configuration" in joined

    def test_both_cavity_readings_are_reachable(self, tmp_path, monkeypatch):
        """The tool cannot tell a flooded chamber from a sealed one, so the
        caller has to be able to ask for either."""
        sealed = self._run(tmp_path, monkeypatch, "sealed",
                           {"resolutions": [24, 32], "cavities_flooded": False})
        flooded = self._run(tmp_path, monkeypatch, "flooded",
                            {"resolutions": [24, 32], "cavities_flooded": True})

        assert sealed["type"] == "analysis" and flooded["type"] == "analysis"
        sealed_names = " ".join(q["name"] for q in sealed["quantities"])
        flooded_names = " ".join(q["name"] for q in flooded["quantities"])
        assert "(sealed)" in sealed_names and "(flooded)" in flooded_names, (
            "the reading must be in the quantity NAME; two runs of the same "
            "analysis that differ only in a note are indistinguishable in a "
            "retained report")

    def test_a_part_with_no_material_is_refused_with_its_own_message(
            self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        from softcad.api.app import app

        from softcad.tree.document import Document
        from softcad.tree.nodes import BoxNode

        fresh = self._fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": "bare"}).json()
        # Geometry but NO material: an empty document fails earlier, on "document
        # has no nodes", and would never reach the check this test is about.
        record = fresh.get(project["id"])
        doc = Document()
        doc.add(BoxNode(name="Bare", params={"size": [20.0, 20.0, 20.0]}))
        record.document = doc

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "run_analysis", "kind": "buoyancy",
                          "request_id": "buoyancy",
                          "params": {"resolutions": [16, 24]}})
            msg = self._await_type(ws, "analysis", "error")

        assert msg["type"] == "error", msg
        assert "no material" in msg["message"], (
            "the ValueError from `buoyancy` says what to do and is forwarded "
            "rather than turned into a number")

    def test_bad_resolutions_are_refused(self, tmp_path, monkeypatch):
        msg = self._run(tmp_path, monkeypatch, "res", {"resolutions": [64, 32]})

        assert msg["type"] == "error", msg
        assert "must rise" in msg["message"]

    def test_the_app_can_launch_it(self):
        """Check the panel wiring; frontend/store.check.mjs executes the action.

        An allowlisted kind without a launcher is not reachable from the app.
        """
        from pathlib import Path

        frontend = Path(__file__).resolve().parents[1] / "frontend" / "src"
        store = (frontend / "store.ts").read_text(encoding="utf-8")
        panel = (frontend / "components" / "SweepPanel.tsx").read_text(encoding="utf-8")

        assert "runAnalysis('buoyancy'," in store, "nothing in the app sends the request"
        assert "runBuoyancy" in panel, "the panel has no launcher"
        assert "buoyancy: 'Buoyancy'" in panel, (
            "the retained-report list would show the raw kind name")
        assert panel.count("runBuoyancy(") >= 2, (
            "both cavity readings need a control, or the flooded bound is "
            "reachable only by hand-editing a websocket message")

    def test_the_route_is_registered_and_dispatched(self):
        from softcad.api import ws

        assert "buoyancy" in ws.ANALYSIS_KINDS
        source = open(ws.__file__, encoding="utf-8").read()
        assert 'if kind == "buoyancy":' in source
        assert "_run_buoyancy(websocket, record, params, request_id)" in source


class TestTheDeepestSolidPoint:
    """`ballast_depth_limit_mm` caps how far a ballast can move the centre of mass."""

    def test_it_is_shallow_rather_than_deep(self):
        """The direction matters more than the magnitude.

        This number decides whether an upright-trim target is reachable. Read
        too deep and the tool promises a placement the part cannot hold; read
        too shallow and it calls something infeasible that a finer grid would
        resolve. Only the second is safe, so the measurement uses the SIGN mask:
        a cell centre with `distance <= 0` is a point of the solid, so the
        minimum over those centres is a depth the part really reaches.

        `fraction > 0` is the obvious alternative and errs the wrong way -- it
        admits cells the surface merely clips, whose centres are outside the
        solid. Measured on sphere(10) at resolution 48 it gives -10.1488mm
        against a true -10.0.
        """
        cases = [
            (sc.box((20.0, 20.0, 30.0)), -15.0),
            (sc.sphere(10.0), -10.0),
            (sc.cylinder(8.0, 24.0), -12.0),
        ]
        for field, floor in cases:
            for resolution in (48, 96):
                measured = displaced_volume(field, resolution=resolution)
                assert measured.lowest_solid_mm >= floor - 1e-9, (
                    f"{field} at {resolution} reports {measured.lowest_solid_mm} "
                    f"below a true floor of {floor}: that is depth the part "
                    "does not have, and it is the direction that promises a "
                    "ballast placement the part cannot hold")
                assert measured.lowest_solid_mm < floor + 1.0, (
                    "shallow is safe but this is useless")

    def test_the_limit_is_measured_from_the_centre_of_mass(self):
        """It is a depth below the CM, not a coordinate, because that is what
        the ballast lever arm is measured against."""
        part = sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))
        result = buoyancy(part, resolution=64)
        measured = displaced_volume(part, resolution=64)
        expected = result.centre_of_mass_mm[2] - measured.lowest_solid_mm
        assert abs(result.ballast_depth_limit_mm - expected) < 1e-9
        assert result.ballast_depth_limit_mm > 0.0


class TestTheDepthLimitIsOnTheAskedAxis:
    """#196: it was measured along +Z and used against any `up`."""

    def test_it_is_conservative_on_every_axis_not_just_z(self):
        """`buoyancy()` did not pass `up` to `displaced_volume`, so the depth
        was always a +Z projection while the subtraction used the caller's
        axis. Measured before the fix: box(10,20,60) with up=+X reported a
        29.653mm limit against a true 5.0mm -- six times too DEEP, which is the
        direction that promises a ballast placement the part cannot hold.
        """
        cases = [
            (sc.box((10.0, 20.0, 60.0)), (1.0, 0.0, 0.0), 5.0),
            (sc.box((60.0, 20.0, 10.0)), (1.0, 0.0, 0.0), 30.0),
            (sc.box((60.0, 20.0, 10.0)), (0.0, 1.0, 0.0), 10.0),
            (sc.box((20.0, 20.0, 30.0)), (0.0, 0.0, 1.0), 15.0),
        ]
        for shape, up, true_limit in cases:
            result = buoyancy(shape.with_material(mfield.uniform(DENSE)),
                              resolution=48, up=up)
            assert result.ballast_depth_limit_mm <= true_limit + 1e-9, (
                f"up={up} reports {result.ballast_depth_limit_mm} against a true "
                f"{true_limit}: depth the part does not have")
            assert result.ballast_depth_limit_mm > 0.5 * true_limit

    def test_it_does_not_move_when_the_part_does(self):
        """A depth below the centre of mass is translation-invariant.

        This is the assertion that makes the defect obvious rather than merely
        wrong-looking: before the fix, moving the part 100mm along the up axis
        moved its "depth below the centre of mass" by 99.315mm. Only the
        lattice phase may shift it, which is a fraction of a cell.
        """
        material = mfield.uniform(DENSE)
        here = buoyancy(sc.box((10.0, 20.0, 60.0)).with_material(material),
                        resolution=48, up=(1.0, 0.0, 0.0))
        moved = buoyancy(
            sc.box((10.0, 20.0, 60.0), center=(100.0, 0.0, 0.0)).with_material(material),
            resolution=48, up=(1.0, 0.0, 0.0))
        drift = abs(moved.ballast_depth_limit_mm - here.ballast_depth_limit_mm)
        assert drift <= here.cell_mm, (
            f"the limit moved {drift}mm under a rigid translation, more than "
            f"the {here.cell_mm}mm cell: the depth and the separation are being "
            "projected on different axes")

    def test_a_displaced_volume_from_another_axis_is_refused(self):
        """The `up` field exists to make this checkable, so it is checked.

        A caller passing `displaced=` to reuse a measurement can hand over one
        taken on a different axis. Silently subtracting it gives a number that
        is not a depth, which is exactly how #196 shipped.
        """
        part = sc.box((10.0, 20.0, 60.0)).with_material(mfield.uniform(DENSE))
        elsewhere = displaced_volume(part, resolution=48, up=(0.0, 0.0, 1.0))
        with pytest.raises(ValueError, match="measured along"):
            buoyancy(part, resolution=48, up=(1.0, 0.0, 0.0), displaced=elsewhere)


class TestTheTrimAlgebra:
    """Closed form over an already-measured `Buoyancy`. No solver, no sampling."""

    def _cube(self):
        return sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))

    def test_the_zero_volume_mass_zeroes_the_net_force(self):
        """Removing `net/g` of weightless-volume mass leaves it neutral."""
        result = buoyancy(self._cube(), resolution=64)
        report = trim(result)
        removed_kg = -report.neutral_mass_g_sealed / 1000.0
        assert removed_kg > 0.0, "a part that sinks needs mass OUT"
        assert abs(result.net_downward_force_n - removed_kg * GRAVITY_M_S2) < 1e-12

    def test_a_flooded_removal_needs_far_more_and_the_factor_is_exact(self):
        """The displacement leaves with the material, so the naive figure is low.

        This is the error the first version of this feature would have shipped:
        `net/g` is the SEALED answer. For a 2000 kg/m3 solid in 998.2 kg/m3
        water the flooded figure is 1.9964x larger, and for a silicone at 1100
        it is about 11x. A user sizing ballast off the naive number removes a
        fraction of what they need.
        """
        result = buoyancy(self._cube(), resolution=64)
        report = trim(result, solid_density_kg_m3=2000.0)
        ratio = report.neutral_mass_g_flooded / report.neutral_mass_g_sealed
        assert abs(ratio - 1.0 / (1.0 - result.water_density_kg_m3 / 2000.0)) < 1e-9

        # And it really does zero the net: removing that mass takes its volume's
        # displacement with it, so the net moves by V*g*(rho_s - rho_w).
        removed_kg = -report.neutral_mass_g_flooded / 1000.0
        volume_m3 = removed_kg / 2000.0
        change = volume_m3 * GRAVITY_M_S2 * (2000.0 - result.water_density_kg_m3)
        assert abs(result.net_downward_force_n - change) < 1e-12

    def test_the_upright_ballast_moves_the_centre_of_mass_exactly_to_target(self):
        """`m*h/(M+m)` at the deepest point, solved for m rather than h."""
        result = buoyancy(self._cube(), resolution=64)
        report = trim(result, target_separation_mm=1.0)
        assert report.upright_feasible, report
        part_kg = result.weight_n / GRAVITY_M_S2
        ballast_kg = report.upright_mass_g / 1000.0
        shift = ballast_kg * report.upright_depth_mm / (part_kg + ballast_kg)
        assert abs(shift - (1.0 - result.separation_mm)) < 1e-9

    def test_an_unreachable_target_is_refused_rather_than_returned_negative(self):
        """Both degenerate branches fall out of the same expression as a
        negative mass, so the signs are tested before the divide.

        A target past `separation + depth_limit` cannot be reached by any mass:
        the centre of mass cannot go below the deepest solid point. Measured, the
        expression returns -176g there, which is not a ballast.
        """
        result = buoyancy(self._cube(), resolution=64)
        beyond = result.separation_mm + result.ballast_depth_limit_mm + 1.0
        report = trim(result, target_separation_mm=beyond)
        assert report.upright_feasible is False
        assert report.upright_mass_g is None
        assert report.already_upright is False
        assert abs(report.reachable_separation_mm
                   - (result.separation_mm + result.ballast_depth_limit_mm)) < 1e-9

    def test_a_part_already_at_the_margin_is_not_given_ballast(self):
        result = buoyancy(self._cube(), resolution=64)
        report = trim(result, target_separation_mm=result.separation_mm - 1.0)
        assert report.already_upright is True
        assert report.upright_mass_g is None

    def test_ballast_no_denser_than_the_water_is_refused_with_its_reason(self):
        """It would float, so it cannot be placed to make the part sink."""
        result = buoyancy(self._cube(), resolution=64)
        with pytest.raises(ValueError, match="not denser than"):
            trim(result, density_kg_m3=result.water_density_kg_m3 * 0.5)


class TestBallastTrimReachesTheBrowser:
    """#195's capability, driven over the real websocket.

    The plan requires a wire-level test for every new analysis kind, because a
    capability that stops at the Python layer is the defect the whole phase
    exists to fix. `trim()` was correct and unreachable for two cycles.

    STANDALONE ON PURPOSE, not inheriting the class whose `_inject` this
    borrows. #177 is open against exactly that: subclassing a test class
    re-collects every one of its test methods, so the six websocket tests on
    `TestItReachesTheApp` already run twice and are counted twice in the README.
    Two small helpers are duplicated here rather than making that three times.
    """

    _fresh_store = staticmethod(TestItReachesTheApp._fresh_store)
    _await_type = staticmethod(TestItReachesTheApp._await_type)

    def _quantity(self, msg, fragment):
        found = [q for q in msg["quantities"] if fragment in q["name"]]
        assert len(found) == 1, [q["name"] for q in msg["quantities"]]
        return found[0]

    def _inject(self, tmp_path, monkeypatch, name, part, params):
        """Run the shipped handler against a part this test builds."""
        from fastapi.testclient import TestClient

        from softcad.api.app import app
        from softcad.tree.document import Document

        fresh = self._fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": name}).json()
        record = fresh.get(project["id"])
        record.document = Document()
        # Jobs compile an immutable document clone. Patch the class for this
        # request so both copies see the fixture, then restore real compiles.
        with monkeypatch.context() as compiled:
            compiled.setattr(Document, "compile", lambda self: part)
            with client.websocket_connect(f"/ws/{project['id']}") as ws:
                ws.receive_json()
                ws.receive_json()
                ws.send_json({"type": "run_analysis", "kind": "ballast_trim",
                              "request_id": "trim", "params": params})
                return self._await_type(ws, "analysis", "error")

    def test_the_two_figures_and_their_coupling_reach_the_browser(
            self, tmp_path, monkeypatch):
        """A dense part that sinks: remove mass, and it needs attitude ballast."""
        part = sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "trim", part,
                           {"resolutions": [32, 48], "solid_density_kg_m3": 2000.0})

        assert msg["type"] == "analysis", msg
        assert msg["kind"] == "ballast_trim"
        names = [q["name"] for q in msg["quantities"]]
        assert "ballast for neutral buoyancy" in names, names
        assert "ballast to hang upright" in names, names

        neutral = self._quantity(msg, "neutral buoyancy")
        assert neutral["value"] < 0.0, (
            "this part sinks, so mass has to come OUT and the sign says so")
        assert neutral["unit"] == "g"

        joined = " ".join(msg["notes"]).lower()
        # The FIGURE, not the word. The note shown when `solid_density_kg_m3`
        # is absent also says "flooded" -- it invites the caller to pass one --
        # so asserting the word alone passes whether or not the second reading
        # was computed. At rho=2000 in 998.2 water the factor is 1.9964, so the
        # flooded figure is about twice the -12.03g zero-volume one.
        assert "-24.0" in " ".join(msg["notes"]), (
            "the flooded-removal figure is the one that bites -- about 2x here "
            "and 11x for a silicone -- and it must reach the user as a number, "
            "not as an invitation to ask for it")
        assert "flooded" in joined
        assert "lower bound" in joined, (
            "a point mass understates what a real insert needs")
        assert "rigidinclusion" in joined.replace("`", ""), (
            "the readout must say what checks it: place the ballast and "
            "re-run buoyancy")

    def test_a_requested_zero_water_density_is_refused_as_buoyancy_refuses_it(
            self, tmp_path, monkeypatch):
        """The two kinds must not disagree about the same part and params.

        Parsing with `or` instead of `is None` swallows a falsy 0.0 and
        silently substitutes fresh water, past the guard on the next line --
        which is then unreachable for the one value it exists to catch.
        `_run_buoyancy` carries a comment about making exactly this mistake;
        this handler copied the surrounding shape and reproduced it four lines
        away. Measured before the fix: `buoyancy` errored and `ballast_trim`
        returned an analysis quoting water at 998.2 kg/m^3.
        """
        part = sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "zerodensity", part,
                           {"resolutions": [32, 48], "water_density_kg_m3": 0.0})
        assert msg["type"] == "error", msg
        assert "positive" in msg["message"]

    def test_the_upright_mass_carries_its_own_band_and_is_refused_when_it_moves(
            self, tmp_path, monkeypatch):
        """#205: it was gated on the separation, which is noise on these parts.

        The value is `M * shortfall / (limit - shortfall)`, so as the target
        approaches the depth limit a 1% disagreement about the limit becomes an
        unbounded one about the mass. Measured on this part at [32,48]: 1.7% at
        a 5mm target, 3.4% at 10mm, 21.3% at 14mm. All three shipped
        trustworthy with no uncertainty, because `separation_converged` is True
        from its 1e-9 floor whenever the separation is a structural zero --
        which it is for every uniform part.
        """
        part = sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "band", part,
                           {"resolutions": [32, 48], "target_separation_mm": 14.0})

        assert msg["type"] == "analysis", msg
        upright = self._quantity(msg, "hang upright")
        assert upright["uncertainty"] is not None, (
            "a figure that moves 21% between the grids already run must ship "
            "the band it moved by")
        assert upright["uncertainty"] > 1.0, upright
        assert upright["trustworthy"] is False, (
            "21% is ten times MASS_CONVERGED_CHANGE; nothing about this has "
            "settled")

    def test_a_part_needing_no_ballast_is_not_refused_by_the_relative_gate(
            self, tmp_path, monkeypatch):
        """The absolute floor, and it is not decoration.

        A target of 0.0 on a uniform part is FEASIBLE -- the separation is a
        structural zero, so the shortfall is a float residue and the ballast
        that closes it is one too. Both grids return one: measured 8.78e-16 g
        against 9.54e-18 g, a 98.9% RELATIVE gap between two numbers that are
        both zero. A bare relative gate would stamp untrustworthy on a part
        that needs no ballast, which is a worse regression than the defect the
        gate was added for.

        The target matters: -5.0 would take the already-upright branch and
        never reach the floor at all, which is how an earlier version of this
        test passed with the floor removed.
        """
        part = sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "floor", part,
                           {"resolutions": [32, 48], "target_separation_mm": 0.0})

        assert msg["type"] == "analysis", msg
        upright = self._quantity(msg, "hang upright")
        assert abs(upright["value"]) < 1e-6, upright
        assert upright["trustworthy"] is True, (
            "a structural-zero ballast is a real answer, and the relative gap "
            "between two float residues must not unseat it")

        # #210: ASSERT THE BRANCH, not just the outcome. Both assertions above
        # also hold on the ALREADY branch, where the floor is never consulted
        # -- so if the two structural-zero residues came out positive instead
        # of negative this test would pass with the floor deleted, which is
        # the defect it was written for one branch over. Only the FEASIBLE
        # branch sets a band, so the band's presence is the branch.
        assert upright["uncertainty"] is not None, (
            "this must land on the FEASIBLE branch for the 1e-9 g floor to be "
            "exercised at all; a band is what distinguishes it from ALREADY, "
            "where the floor is never reached")
        attitude = [n for n in msg["notes"] if n.startswith("Attitude:")][0]
        assert "already at or past" not in attitude, (
            "the ALREADY branch would satisfy both assertions above while "
            "testing nothing about the floor")

    def test_a_target_between_the_two_grids_limits_is_not_given_a_band(
            self, tmp_path, monkeypatch):
        """Feasibility itself can be a meshing artefact.

        The depth limit is 14.5833mm at resolution 32 and 14.7401mm at 48, so a
        target of 14.70mm is infeasible on one grid and feasible on the other.
        There is no finite uncertainty for that disagreement, so none is
        invented -- the mark goes False and the band stays None.
        """
        part = sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "between", part,
                           {"resolutions": [32, 48], "target_separation_mm": 14.70})

        assert msg["type"] == "analysis", msg
        upright = self._quantity(msg, "hang upright")
        assert upright["trustworthy"] is False, upright
        assert upright["uncertainty"] is None, (
            "the two grids disagree about whether ANY mass works; a number "
            "would be inventing a band across that")

    def test_the_payload_lists_the_other_retained_reports(
            self, tmp_path, monkeypatch):
        """#206: this was the one kind of fifteen that omitted `retained`.

        The panel does `(analysis?.retained ?? []).filter((k) => k !== kind)`,
        so a ballast result on screen emptied the "also still exportable" list
        and every OTHER report the server still held became unreachable from
        the UI -- the regression the panel's own comment says the field exists
        to prevent.

        Two analyses on one socket, because that is the only way to exercise
        the word "other". A single-kind session leaves `retained` holding just
        this kind, and an assertion that this kind is in it passes against a
        hardcoded list -- which is what the first version of this test did.
        """
        from fastapi.testclient import TestClient

        from softcad.api.app import app
        from softcad.tree.document import Document

        part = sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))
        fresh = self._fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": "retained"}).json()
        record = fresh.get(project["id"])
        record.document = Document()

        with monkeypatch.context() as compiled:
            compiled.setattr(Document, "compile", lambda self: part)
            with client.websocket_connect(f"/ws/{project['id']}") as ws:
                ws.receive_json()
                ws.receive_json()
                for kind in ("buoyancy", "ballast_trim"):
                    ws.send_json({"type": "run_analysis", "kind": kind,
                                  "request_id": kind,
                                  "params": {"resolutions": [32, 48]}})
                    msg = self._await_type(ws, "analysis", "error")
                    assert msg["type"] == "analysis", msg

        assert "retained" in msg, sorted(msg)
        assert "buoyancy" in msg["retained"], (
            "the earlier report must still be listed, or the panel filters an "
            "empty list and its export links vanish")
        assert "ballast_trim" in msg["retained"], msg["retained"]

    @pytest.mark.parametrize("bounds", [None, ARM_REGRESSION_BOUNDS],
                             ids=["authored-domain", "historical-lattice"])
    def test_every_attitude_branch_renders_its_own_state(
            self, tmp_path, monkeypatch, bounds):
        """Real-grid branch coverage, independent of automatic lattice phase.

        Readings are measured before exercising the wire handler. Targets are
        chosen inside their distinct brackets; reported numbers must identify
        the correct measured quantity, not the depth in a separation sentence.
        """
        part = (sc.box((20.0, 20.0, 40.0))
                - sc.sphere(8.0, center=(0.0, 0.0, 10.0))).with_material(
            mfield.uniform(DENSE))

        measured = [buoyancy(part, resolution=r, bounds=bounds) for r in (32, 48)]
        separations = [v.separation_mm for v in measured]
        reachable = [v.separation_mm + v.ballast_depth_limit_mm for v in measured]
        limits = [v.ballast_depth_limit_mm for v in measured]
        assert abs(separations[1] - separations[0]) > 1e-3
        assert abs(reachable[1] - reachable[0]) > .1
        assert min(separations) > 1.0

        def run(target):
            msg = self._inject(tmp_path, monkeypatch, f"b{target}", part,
                               {"resolutions": [32, 48],
                                "target_separation_mm": target, "bounds": bounds})
            assert msg["type"] == "analysis", msg
            note = [n for n in msg["notes"] if n.startswith("Attitude:")]
            assert len(note) == 1, msg["notes"]
            return msg, self._quantity(msg, "hang upright"), note[0]

        # ALREADY on both: 0.0 is a real answer and keeps its mark.
        msg, q, note = run(-5.0)
        assert "already at or past" in note
        assert q["value"] == 0.0 and q["trustworthy"] is True

        # FEASIBLE on both: a mass and an observed two-grid band. This
        # fixture's mass varies by more than the existing numerical threshold.
        msg, q, note = run(10.0)
        assert "placed" in note and "below the centre of mass" in note
        assert q["value"] > 0.0
        assert q["uncertainty"] is not None, (
            "the band is what makes the refusal legible -- without it the "
            "user sees only a bare untrustworthy mark")
        assert q["trustworthy"] is False, (
            "the measured ballast gap exceeds the 2% threshold; either the "
            "threshold moved or the depth limit started converging")

        # INFEASIBLE on both: 0.0 is the ABSENCE of an answer.
        msg, q, note = run(500.0)
        assert "INFEASIBLE" in note
        assert q["value"] == 0.0 and q["trustworthy"] is False

        # Straddling the SEPARATION: the note names the separations, and the
        # target really does lie between them.
        msg, q, note = run(sum(separations) / 2)
        assert "about the TARGET" in note, note
        assert all(f"{value:+.4g}mm" in note for value in separations), note
        assert all(f"{value:+.4g}mm" not in note for value in limits + reachable), note
        assert q["trustworthy"] is False and q["uncertainty"] is not None

        # Straddling the reachable separation, not the ballast depth alone.
        msg, q, note = run(sum(reachable) / 2)
        assert all(f"{value:+.4g}mm" in note for value in reachable), note
        # The PHYSICS, not just the numbers. A point ballast has no volume and
        # cannot move the centre of buoyancy; it lowers the centre of mass, and
        # this figure is the separation that results. The note said "lift the
        # centre of buoyancy to at most +19.65mm", which on this part scans as
        # a position just under the lid -- CB sits near 0 and the box top is
        # +20. Both sibling arms already said "above the centre of mass" and
        # "caps the separation"; this one had drifted.
        assert "raise the SEPARATION" in note, note
        assert "centre of buoyancy to at most" not in note, (
            "a ballast cannot move the centre of buoyancy at all -- this "
            "number is a separation, and naming it a position invites the "
            "reader to place something at that height")

        assert all(f"{value:+.4g}mm" not in note for value in limits), note
        assert q["trustworthy"] is False and q["uncertainty"] is None

    def test_the_advice_in_the_reachable_straddle_note_is_actually_reachable(
            self, tmp_path, monkeypatch):
        """Take the number the note prints. No adjustment. Check both promises.

        #219: the note used to offer "a margin under X, which both grids agree
        is reachable", with X printed `:+.4g` -- which rounds to NEAREST, so the
        printed bound sat ABOVE the real one. On this fixture the true bound was
        19.645052 and the print was +19.65, so a target of 19.6499 was legal
        under the advice, INFEASIBLE on the coarse grid, and regenerated the
        identical note. And the bound was the POLE of
        `M*shortfall/(limit-shortfall)`, so a target just inside it wanted
        99,919 g on a part weighing 27.79 g.

        The old version of this test hid both: it subtracted a hard-coded 0.01
        that appears nowhere in the note, then asserted only that two words were
        absent. This one parses the printed number and takes it as given, which
        is what a user does.
        """
        part = (sc.box((20.0, 20.0, 40.0))
                - sc.sphere(8.0, center=(0.0, 0.0, 10.0))).with_material(
            mfield.uniform(DENSE))
        readings = [buoyancy(part, resolution=r, bounds=ARM_REGRESSION_BOUNDS)
                    for r in (32, 48)]
        reach = [v.separation_mm + v.ballast_depth_limit_mm for v in readings]
        assert min(reach) < 19.7647 < max(reach), "premise: grids straddle reach"
        msg = self._inject(tmp_path, monkeypatch, "advice", part,
                           {"resolutions": [32, 48],
                            "target_separation_mm": 19.7647,
                            "bounds": ARM_REGRESSION_BOUNDS})
        import re

        note = [n for n in msg["notes"] if n.startswith("Attitude:")][0]
        assert "ballast no heavier than the part itself" in note, note

        quoted = re.search(r"ask for \+?(-?[\d.]+)mm or less", note)
        assert quoted, note
        suggested = float(quoted.group(1))

        follow = self._inject(tmp_path, monkeypatch, "advice2", part,
                              {"resolutions": [32, 48],
                               "target_separation_mm": suggested,
                               "bounds": ARM_REGRESSION_BOUNDS})
        followed = [n for n in follow["notes"] if n.startswith("Attitude:")][0]
        assert "UNDETERMINED" not in followed, (
            f"the note offered {suggested}mm as reachable by both grids; "
            f"taking it verbatim gave: {followed[:200]}")
        assert "INFEASIBLE" not in followed, followed

        # And the second half of the promise: a ballast no heavier than the
        # part. The pole version satisfied "feasible" while asking for 3600x
        # the part's mass, which is not an answer a user can act on.
        mass = self._quantity(follow, "hang upright")["value"]
        assert mass > 0.0, follow["quantities"]
        for reading in readings:
            prediction = trim(reading, target_separation_mm=suggested)
            assert prediction.upright_feasible
            assert 0 < prediction.upright_mass_g <= reading.weight_n / GRAVITY_M_S2 * 1000
        part_mass = readings[1].weight_n / GRAVITY_M_S2 * 1000
        assert mass <= part_mass, (
            f"the suggestion promised ballast no heavier than the {part_mass:g} g "
            f"part; this asks for {mass:g} g")

    def test_the_attitude_state_is_exclusive_by_construction(self):
        """`already` and `feasible` cannot both hold, and it is asserted.

        `trim` computes `feasible = (not already) and shortfall < limit`, so a
        fourth combination means that branch logic changed -- and a silent
        fall-through would render as whichever arm the reader wrote first,
        which is how ALREADY and INFEASIBLE came to print the same word.
        """
        import dataclasses

        from softcad.buoyancy import AttitudeState, attitude_state

        part = sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))
        result = buoyancy(part, resolution=32)
        seen = set()
        for target in (-5.0, 1.0, 500.0):
            seen.add(attitude_state(trim(result, target_separation_mm=target)))
        assert seen == set(AttitudeState), seen

        impossible = dataclasses.replace(
            trim(result, target_separation_mm=1.0),
            already_upright=True, upright_feasible=True)
        with pytest.raises(AssertionError, match="exclusive by construction"):
            attitude_state(impossible)

    def test_the_coarse_trim_call_lives_in_the_ballast_handler(self):
        """The mistake this guards was silent and cost seventeen tests.

        `convergence = _buoyancy_convergence(coarse, fine)` appears in BOTH
        handlers, so a one-shot replace put the new `trim(coarse, ...)` call
        into `_run_buoyancy`, which does not import `trim`. The suite caught it
        as `name 'trim' is not defined`, but only indirectly -- nothing said
        where the call belonged.
        """
        import inspect

        from softcad.api import ws

        assert "trim(coarse" in inspect.getsource(ws._run_ballast_trim), (
            "the coarse-grid trim call is what gives the upright mass its "
            "two-grid band; without it the quantity has no uncertainty")
        assert "trim(coarse" not in inspect.getsource(ws._run_buoyancy), (
            "`_run_buoyancy` does not import `trim`, so a call there is a "
            "NameError on every buoyancy request")

    def test_an_infeasible_target_says_so_rather_than_returning_a_number(
            self, tmp_path, monkeypatch):
        """Past `separation + depth limit` no ballast of any mass can work."""
        part = sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "infeasible", part,
                           {"resolutions": [32, 48],
                            "target_separation_mm": 500.0})

        assert msg["type"] == "analysis", msg
        assert self._quantity(msg, "hang upright")["value"] == 0.0
        joined = " ".join(msg["notes"]).lower()
        assert "infeasible" in joined, msg["notes"]
        assert "caps the separation" in joined

    def test_it_inherits_the_leak_refusal_rather_than_certifying_past_it(
            self, tmp_path, monkeypatch):
        """Every ballast figure is a difference of two forces a leak corrupts.

        The 0.1mm-walled part is the one #175 and #186 were filed about. If the
        buoyancy readout cannot certify it, neither can anything derived from
        it -- and the note has to say why rather than leaving a bare False.
        """
        part = (sc.box((20.0, 20.0, 30.0))
                - sc.sphere(9.9, center=(0.0, 0.0, 5.0))).with_material(
            mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "leaktrim", part,
                           {"resolutions": [32, 48]})

        assert msg["type"] == "analysis", msg
        assert msg["certifiable"] is False
        assert "not certifiable" in " ".join(msg["notes"]).lower(), msg["notes"]


class TestWhatItCannotSee:
    """Limitations pinned as tests, so they cannot be re-asserted away.

    Both of these were claimed the other way in the first version of this
    feature, and a claim-check measured them.
    """

    def test_a_wall_thinner_than_a_cell_leaks_and_nothing_catches_it(self):
        """The dangerous case, and the two-grid gap does NOT surface it.

        The first version of this feature told the user, in a note on the
        readout, that the gap between resolutions was what would show a leaking
        wall. At the default grids it does not: both are too coarse together,
        both report zero cavities, and the readout ships about 51% low flagged
        as converged. The only real guard is `cell_mm` against the thinnest
        wall in the design, which is why the note now reports it.
        """
        # a 0.1mm wall: r=9.9 inside a 20mm cube
        thin = (sc.box((20.0, 20.0, 20.0)) - sc.sphere(9.9, center=(0.0, 0.0, 0.0)))
        coarse = displaced_volume(thin, resolution=64)
        fine = displaced_volume(thin, resolution=96)

        assert coarse.cell_mm > 0.1 and fine.cell_mm > 0.1, (
            "premise: both default grids have cells coarser than the wall")
        assert coarse.cavities == [] and fine.cavities == [], (
            "the wall leaks at both grids, so no cavity is found")
        assert coarse.envelope_mm3 == coarse.solid_mm3

        # and the two-grid gap is small, so it reads as converged
        gap = abs(fine.envelope_mm3 - coarse.envelope_mm3)
        assert gap / fine.envelope_mm3 < 0.02, (
            "if this ever exceeds the trustworthy threshold the limitation has "
            "changed and the notes that describe it must change with it")
        # the true sealed envelope is the whole cube
        assert fine.envelope_mm3 < 0.6 * 8000.0, (
            "and the answer it ships is about half the truth")

    def test_the_sealed_volume_error_is_not_one_signed(self):
        """An explicit lattice makes the envelope run high, then low.

        The first version of this feature carried the cavity's error on the
        envelope and concluded the sealed reading always understates buoyancy,
        "safe in that direction". On this frozen domain resolution 32 runs the other way. The
        current authored default domain is a different lattice; neither choice
        establishes a one-sided error bound.
        """
        part = _hollow_cube(+3.0)
        truth = 8000.0

        coarse = displaced_volume(part, resolution=32, bounds=CUBE_REGRESSION_BOUNDS).envelope_mm3
        fine = displaced_volume(part, resolution=64, bounds=CUBE_REGRESSION_BOUNDS).envelope_mm3

        assert coarse > truth, "coarse grids overstate the displaced volume"
        assert fine < truth, "fine grids understate it"
        assert abs(fine - truth) < abs(coarse - truth), "refining still helps"

class TestTheTrustMarksMeanSomething(TestItReachesTheApp):
    """The gating has shipped wrong THREE times, because nothing tested it.

    v1 took trust from `contained` alone and ignored every gap it computed.
    v2 gated the net force against the WEIGHT, so a near-neutral part passed
    with an allowance nineteen times its own gap. v3 gated both on "the band
    does not span zero", which is right for the net force and wrong for the
    separation twice over -- it called a structural zero unconverged on a
    rounding residue, and it PASSED a 14-order disagreement about stability
    that the gate before it had caught.

    The first attempt at these tests re-implemented the criterion locally and
    asserted it against itself, so all three stayed green against every wrong
    version. That is the same defect this project filed as #163 for
    `fraction_sensitivity` -- a test exercising a transcription rather than the
    shipped path -- repeated here. These drive the real handler over the wire
    and read the `certifiable` and `trustworthy` the browser would get.
    """

    def _quantity(self, msg, fragment):
        found = [q for q in msg["quantities"] if fragment in q["name"]]
        assert len(found) == 1, [q["name"] for q in msg["quantities"]]
        return found[0]

    def _inject(self, tmp_path, monkeypatch, name, part, params):
        """Run the shipped handler against a part this test builds."""
        from fastapi.testclient import TestClient

        from softcad.api.app import app
        from softcad.tree.document import Document

        fresh = self._fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": name}).json()
        record = fresh.get(project["id"])
        record.document = Document()
        # The handler compiles an immutable clone of this document. The class
        # patch reaches that clone too, but must end before a caller compiles
        # a real seed later in the same test.
        with monkeypatch.context() as compiled:
            compiled.setattr(Document, "compile", lambda self: part)
            with client.websocket_connect(f"/ws/{project['id']}") as ws:
                ws.receive_json()
                ws.receive_json()
                ws.send_json({"type": "run_analysis", "kind": "buoyancy",
                              "request_id": "buoyancy", "params": params})
                return self._await_type(ws, "analysis", "error")

    def test_a_uniform_part_is_certifiable_and_says_it_is_neutrally_oriented(
            self, tmp_path, monkeypatch):
        """A structural zero is an ANSWER, not a failure to measure.

        A uniform part with no enclosed cavity has its centre of buoyancy
        exactly on its centre of mass, because they are the same integral. v3
        compared the two grids' float residues and called a sphere unconverged
        while calling a box converged, 1e-17 apart, and emitted a note telling
        the user to raise the resolutions.
        """
        part = sc.sphere(10.0).with_material(mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "uniform", part,
                           {"resolutions": [32, 48]})

        assert msg["type"] == "analysis", msg
        separation = self._quantity(msg, "above centre of mass")
        assert separation["trustworthy"] is True, (
            "a structural zero is measured, not unmeasured")
        assert msg["certifiable"] is True
        joined = " ".join(msg["notes"])
        assert "separation" not in joined.lower() or "disagree" not in joined.lower()

    def test_a_leaking_cavity_that_flips_the_stability_answer_is_not_certifiable(
            self, tmp_path, monkeypatch):
        """The case v3 passed and the gate before it caught.

        The coarse grid leaks the cavity and reports no separation; the fine one
        finds it and reports +0.31mm. The two grids disagree about whether the
        part hangs upright, and the band misses zero only by float noise.
        """
        part = (sc.box((20.0, 20.0, 20.0))
                - sc.sphere(9.0, center=(0.0, 0.0, 0.5))).with_material(
            mfield.uniform(DENSE))
        readings = [buoyancy(part, resolution=r, bounds=CUBE_REGRESSION_BOUNDS)
                    for r in (32, 48)]
        assert [v.cavity_count for v in readings] == [0, 1]
        assert [v.wall_unresolved for v in readings] == [True, False]
        assert abs(readings[0].separation_mm) < 1e-9
        assert readings[1].separation_mm > .3
        msg = self._inject(tmp_path, monkeypatch, "leak", part,
                           {"resolutions": [32, 48], "bounds": CUBE_REGRESSION_BOUNDS})

        assert msg["type"] == "analysis", msg
        separation = self._quantity(msg, "above centre of mass")
        assert separation["trustworthy"] is False, (
            "one grid says neutrally oriented and the other says stable; that "
            "is the whole meaning of the quantity and it has not settled")
        assert msg["certifiable"] is False

        # And it must NOT be refused as a sub-cell wall. This part leaks at the
        # coarse grid and resolves at the fine one, so the leak bracket is True
        # for coarse and False for fine. Gating that pair with `or` rather than
        # `and` emitted a note saying the 0.432mm fine cells "found no enclosed
        # void" -- which is the coarse grid's result, while the fine grid had
        # found the cavity and reported 3001mm3 of it five notes earlier, and
        # while telling the user to raise a resolution already finer than the
        # wall. Two grids that DISAGREE are what the convergence checks are for;
        # the leak bracket is for the wall both grids miss together.
        assert "cavity may have been missed" not in " ".join(msg["notes"]).lower(), (
            "the fine grid resolved this cavity, so the sub-cell-wall note "
            "describes neither grid and contradicts the cavity note above it")

    def test_a_wall_thinner_than_a_cell_refuses_while_a_solid_part_still_passes(
            self, tmp_path, monkeypatch):
        """The case every previous version of this gate shipped as certifiable.

        A 0.1mm wall is thinner than any cell the handler samples at, so BOTH
        grids walk straight through it, both report no cavity, and the envelope
        equals the solid. The separation is then a structural zero -- and the
        gate is right to treat a structural zero as an answer, because for a
        genuinely uniform solid part it is one. The two cases are indis-
        tinguishable to every field the two grids produce: cavity count,
        envelope minus solid, the volume's own convergence, and both grids'
        separations all read identically.

        So this is NOT gated on another threshold. `signed_converged` is
        untouched. What separates them is an independent measurement -- the
        same flood fill run over a mask that treats any cell within half a cell
        of the surface as solid, which catches a wall of any positive thickness.

        BOTH CASES ARE IN ONE TEST ON PURPOSE. A gate that refuses the leaking
        part is worthless if it also refuses the solid one, and refusing
        everything is the easiest way to pass a one-sided version of this.

        Measured on the leaking part: certifiable True before this gate at
        both grid pairs tried, with a separation of 4.4e-14mm at [32,48] and
        -3.2e-13mm at the shipped [64,96], against an analytic +2.5608mm --
        wrong by 100% of the value, either sign, and marked trustworthy. The
        conservative mask finds one enclosed component the sign mask does not,
        at resolutions 32, 48, 64 and 96 alike, bounding it at 3521, 3684, 3781
        and 3874mm3 against an analytic cavity of 4064mm3.
        """
        leaking = (sc.box((20.0, 20.0, 30.0))
                   - sc.sphere(9.9, center=(0.0, 0.0, 5.0))).with_material(
            mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "thinwall", leaking,
                           {"resolutions": [32, 48]})
        assert msg["type"] == "analysis", msg
        assert msg["certifiable"] is False, (
            "a 0.1mm wall leaks at both grids, so the separation is a zero "
            "that means 'not measured' rather than 'neutrally oriented'")
        joined = " ".join(msg["notes"]).lower()
        assert "cavity may have been missed" in joined, msg["notes"]
        assert "narrower than about two cells" in joined, (
            "the note must state the disagreement as the bracket it is -- a "
            "thin wall OR a narrow real passage -- not as a verdict that a "
            "cavity exists")

        solid = sc.box((20.0, 20.0, 30.0)).with_material(mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "reallysolid", solid,
                           {"resolutions": [32, 48]})
        assert msg["type"] == "analysis", msg
        assert msg["certifiable"] is True, (
            "the same gate must still pass a part that genuinely has no "
            "cavity, or it is refusing everything rather than discriminating")
        assert "cavity may have been missed" not in " ".join(msg["notes"]).lower()

    def test_a_leaking_chamber_beside_a_resolved_one_is_not_hidden_by_it(
            self, tmp_path, monkeypatch):
        """The #186 defect: one good chamber used to immunise every other one.

        `wall_unresolved` asked "the generous mask found something AND the sign
        mask found no cavity at all". The second clause made the gate
        unreachable for any part with one detected cavity, however many more
        the generous mask found. A hollow body is that shape by construction,
        which is the morphology this project is for.

        This part has a 4mm wall around one chamber -- resolved at both grids --
        and a 0.01mm wall around another, which leaks at both. Measured before
        the fix, at the SHIPPED resolutions: sign 1, conservative 2, gate
        silent, separation +0.38227mm shipped certifiable. Sealed, the analytic
        separation is -0.06437mm: the part hangs UPSIDE DOWN and the old rule
        certified it upright, sign flipped and every mark green.

        The information was present and discarded -- conservative 2 against
        sign 1, at both grids.
        """
        part = (sc.box((20.0, 20.0, 30.0))
                - sc.sphere(6.0, center=(0.0, 0.0, 5.0))
                - sc.sphere(4.99, center=(0.0, 0.0, -10.0))).with_material(
            mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "twochamber", part, {})

        assert msg["type"] == "analysis", msg
        assert msg["certifiable"] is False, (
            "one resolved chamber must not certify a part whose other chamber "
            "leaked; the reported separation has the wrong sign")
        joined = " ".join(msg["notes"]).lower()
        assert "cavity may have been missed" in joined, msg["notes"]
        assert "at least" in joined, (
            "the generous mask shrinks what it encloses, so its volume is a "
            "lower bound on the missed cavity and the note must say so")

    def test_the_unseen_volume_counts_only_the_components_no_cavity_covers(self):
        """Reporting the whole generous mask would name the resolved chamber.

        On the two-chamber part the generous mask encloses both chambers. Only
        one of them went missing. Summing the whole mask would tell the user
        1307mm3 was unaccounted for when the real figure is 472mm3, naming a
        chamber the sign mask measured correctly as part of what it missed.
        """
        part = (sc.box((20.0, 20.0, 30.0))
                - sc.sphere(6.0, center=(0.0, 0.0, 5.0))
                - sc.sphere(4.99, center=(0.0, 0.0, -10.0)))
        d = displaced_volume(part, resolution=96)

        assert len(d.cavities) == 1 and d.conservative_cavity_count == 2, d
        assert d.unseen_cavity_count == 1, d.unseen_cavity_count
        assert d.unseen_cavity_mm3 < d.conservative_cavity_mm3, (
            "the unseen sum must exclude the resolved chamber")
        # Analytic V_B = 4/3*pi*4.99^3 = 520.5mm3. A LOWER bound, so under it.
        assert 400.0 < d.unseen_cavity_mm3 < 520.5, d.unseen_cavity_mm3

    def test_a_generous_component_is_wholly_seen_or_wholly_unseen(self):
        """The invariant the containment rule rests on, asserted not assumed.

        The conservative void (`distance >= cell/2`) is a SUBSET of the sign
        void (`distance > 0`), so a conservative component is connected within
        one sign-void component; and being enclosed is a property of a whole
        component, not of a cell. A conservative component therefore cannot
        straddle the boundary -- it is entirely inside the sign-enclosed set or
        entirely outside it.

        That is what makes `no cell of this component is sign-enclosed` an
        EXACT test rather than a threshold, and it is what rules out the
        obvious false negative: a generous component cannot span a leaking
        cavity and a sealed one at once.
        """
        import numpy as np
        from scipy import ndimage

        from softcad.measure import (_cell_size, _conservative_enclosed,
                                     _enclosed_mask, _grow_until_contained)
        from softcad.sim.tetmesh import tight_bounds

        parts = [
            sc.box((20.0, 20.0, 30.0)) - sc.sphere(6.0, center=(0.0, 0.0, 5.0))
            - sc.sphere(4.99, center=(0.0, 0.0, -10.0)),
            sc.box((20.0, 20.0, 30.0)) - sc.sphere(9.9, center=(0.0, 0.0, 5.0)),
            sc.box((20.0, 20.0, 20.0)) - sc.sphere(4.0, center=(0.0, 0.0, 3.0)),
        ]
        checked = 0
        for field in parts:
            for resolution in (32, 64):
                lo, hi = (np.asarray(b, dtype=float) for b in tight_bounds(field))
                cell = _cell_size(lo, hi, resolution)
                _, fraction, distance, _, counts, _ = _grow_until_contained(
                    field, lo, hi, cell, 2, 6)
                enclosed = _enclosed_mask(distance, counts)
                conservative = _conservative_enclosed(distance, counts, cell)
                labels, count = ndimage.label(conservative)
                for index in range(1, count + 1):
                    picked = labels == index
                    seen = int(enclosed[picked].sum())
                    assert seen in (0, int(picked.sum())), (
                        f"component {index} of {count} straddles the boundary: "
                        f"{seen} of {int(picked.sum())} cells sign-enclosed. "
                        "The subset argument is wrong and the containment test "
                        "is not exact.")
                    checked += 1
        assert checked > 0, "the invariant was never exercised"

    def test_a_real_narrow_passage_beside_a_resolved_cavity_is_refused(
            self, tmp_path, monkeypatch):
        """What #186's rule COSTS, pinned so it is a decision and not a surprise.

        The generous mask seals a passage narrower than about two cells. So a
        part with one resolved cavity and one genuinely vented chamber reads as
        two generous components, one of them covered by no cavity -- and is
        refused, though the sign mask is right about it at both grids and every
        convergence test is green.

        Before #186 this part certified, because any resolved cavity made the
        gate unreachable. That immunity is exactly what let a leaking chamber
        hide behind a good one, so this refusal is the price of catching that.
        Two masks cannot tell a sub-two-cell seal from a sub-two-cell passage;
        separating them needs a third measurement, or a way to say in the model
        that a port is intentional, and neither exists.
        """
        part = (sc.box((80.0, 40.0, 40.0))
                - sc.sphere(8.0, center=(0.0, 0.0, 10.0))
                - sc.sphere(3.0, center=(25.0, 0.0, -8.0))
                - sc.cylinder(0.8, 20.0, center=(25.0, 0.0, -16.0),
                              axis="z")).with_material(mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "ventedbeside", part, {})

        assert msg["type"] == "analysis", msg
        assert msg["certifiable"] is False, (
            "documented cost of #186: a real narrow vent beside a resolved "
            "cavity is refused. If this ever passes, the containment rule has "
            "been weakened and the two-chamber leak should be re-checked")
        assert "cavity may have been missed" in " ".join(msg["notes"]).lower()

    def test_a_coarse_grid_too_blind_to_bracket_does_not_suppress_the_fine_one(
            self, tmp_path, monkeypatch):
        """The case a `coarse AND fine` gate let through, at the SHIPPED defaults.

        The conservative mask dilates the solid by half a cell, so a cavity
        smaller than about two cells is swallowed and forms no component at
        all. On a long part the cell is large -- resolution divides the LONGEST
        axis -- so the coarse grid can be too blind to bracket a cavity that
        the fine grid brackets easily, while BOTH sign masks leak it.

        Requiring both grids to agree therefore suppressed the warning on
        exactly the parts the warning is for. Measured before the fix: this
        part reported a separation of 7.2e-16mm, trustworthy and certifiable,
        with no note naming it -- only the unconditional cell-size warning --
        against an analytic +0.054mm -- which is inside the 0.003 to
        0.45mm range this module's own comment calls real.

        The gate reads `fine` alone because every quantity the handler sends is
        `fine.*`, so "was a cavity missed in the numbers being reported" is a
        question about one grid.
        """
        part = (sc.box((800.0, 26.0, 40.0))
                - sc.sphere(11.0, center=(0.0, 0.0, 8.0))).with_material(
            mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "blindcoarse", part, {})

        assert msg["type"] == "analysis", msg
        assert msg["certifiable"] is False, (
            "both grids walk through a 1.0mm wall at these cell sizes; the "
            "coarse grid being too blind to say so is not a reason to certify")
        assert "cavity may have been missed" in " ".join(msg["notes"]).lower(), (
            "the fine grid bracketed a cavity the sign mask did not find, and "
            "that is the whole signal")

    def test_the_leak_gate_does_not_fire_on_a_real_passage_the_sign_mask_found(
            self, tmp_path, monkeypatch):
        """Asymmetric, because count equality fires where nothing is wrong.

        The conservative mask swallows narrow openings: `pneunet_finger` reads
        one cavity by sign and five by the conservative mask at resolution 32,
        because its deliberate 2.5mm supply channel joins the chambers and the
        generous mask seals it. The sign mask's answer is the correct one --
        rebuild the same finger without that channel and the sign mask reports
        five at both grids.

        So the rule is not "the two masks agree". It is "some generous
        component is covered by no cavity at all", which is the leak signature
        and nothing else. How many components the generous mask splits a
        resolved cavity into does not matter.

        Note what this does NOT promise. Until #186 a part with any resolved
        cavity was immune to the gate outright, and that was the defect: one
        good chamber hid a leaking one. A part with a resolved cavity AND a
        genuine sub-two-cell passage is now refused -- see
        `test_a_real_narrow_passage_beside_a_resolved_cavity_is_refused`.
        """
        sealed = (sc.box((20.0, 20.0, 20.0))
                  - sc.sphere(4.0, center=(0.0, 0.0, 3.0))).with_material(
            mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "resolved", sealed,
                           {"resolutions": [32, 48]})
        assert msg["type"] == "analysis", msg
        assert "cavity may have been missed" not in " ".join(msg["notes"]).lower(), (
            "the sign mask found this cavity, so there is no leak to report")

        # The divergent case, which the fixture above does NOT exercise -- it
        # reads 1 v 1 at both grids, so it would pass a rule that merely
        # compared the counts. `pneunet_finger` is the part that diverges.
        from softcad.api.seeds import SEEDS
        from softcad.measure import displaced_volume

        finger = displaced_volume(SEEDS["pneunet_finger"]().compile(), resolution=32)
        assert len(finger.cavities) == 1, len(finger.cavities)
        assert finger.conservative_cavity_count == 5, finger.conservative_cavity_count
        assert finger.wall_unresolved is False, (
            "five against one, and NOT a leak: the generous mask sealed the "
            "2.5mm supply channel that joins the chambers, so the sign mask's "
            "single cavity is the correct answer. A rule comparing the counts "
            "would refuse this part")

    def test_a_near_neutral_part_is_not_certifiable(self, tmp_path, monkeypatch):
        """The case v2 passed. 0.05% off neutral, and the two grids report net
        forces whose band spans zero, so "does it sink" has no answer."""
        near = Material(name="near", E=2.0e5, nu=0.45, rho=1066.54)
        part = (sc.box((20.0, 20.0, 20.0))
                - sc.sphere(5.0, center=(0.0, 0.0, 3.0))).with_material(
            mfield.uniform(near))
        msg = self._inject(tmp_path, monkeypatch, "neutral", part,
                           {"resolutions": [32, 48]})

        assert msg["type"] == "analysis", msg
        net = self._quantity(msg, "net downward force")
        assert net["trustworthy"] is False
        assert net["uncertainty"] >= abs(net["value"]), (
            "premise: the band must span zero for this to test anything")
        assert msg["certifiable"] is False

    def test_a_clearly_sinking_part_is_certifiable_in_every_field(
            self, tmp_path, monkeypatch):
        """The gate must not simply refuse everything. An earlier version of
        this test asserted only the net force and passed on a part whose
        SEPARATION the gate was refusing — so the one guard against
        over-refusal was blind to the half that over-refused."""
        part = sc.sphere(10.0).with_material(mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "sinker", part,
                           {"resolutions": [32, 48]})

        assert msg["type"] == "analysis", msg
        for quantity in msg["quantities"]:
            assert quantity["trustworthy"] is True, quantity["name"]
        assert msg["certifiable"] is True

    def test_a_small_stability_disagreement_is_caught_too(self, tmp_path, monkeypatch):
        """The case that distinguishes the rule from the absolute gate it replaced.

        The previous test's grids disagree by 0.31mm, which an absolute 0.05mm
        threshold also catches. This part's disagree by 0.031mm — one grid
        reporting neutrally oriented and the other stable — which slips under
        0.05mm and passed. A relative rule catches it because the gap is the
        whole of the value, not because the value is large.

        Without this case a mutation back to `separation_gap <= 0.05` survives
        the entire class, which is how it was found.
        """
        part = (sc.box((20.0, 20.0, 20.0))
                - sc.sphere(9.0, center=(0.6, 0.0, 0.05))).with_material(
            mfield.uniform(DENSE))
        msg = self._inject(tmp_path, monkeypatch, "smallleak", part,
                           {"resolutions": [32, 48]})

        assert msg["type"] == "analysis", msg
        separation = self._quantity(msg, "above centre of mass")
        assert abs(separation["value"]) < 0.05, (
            "premise: the disagreement must be smaller than the absolute gate "
            "this replaced, or the test does not distinguish them")
        assert separation["trustworthy"] is False
        assert msg["certifiable"] is False
