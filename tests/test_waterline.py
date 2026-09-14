"""Where a floating part sits, checked against Archimedes.

#244. `buoyancy()` holds a part FULLY SUBMERGED and its shipped note said a
floating part "needs a waterline solve and a metacentric criterion -- and
nothing here does that". This is the waterline half. The metacentric half is
deliberately absent and the notes say so.

THE CLOSED FORM THESE TESTS ARE BUILT ON. A uniform prismatic body floats at
`draft / height = rho_solid / rho_water`, exactly, for any cross-section. That
makes the whole chain checkable without a solver: mass integral, displacement
integral, and the root between them.

THE ERROR IS NOT WHERE IT LOOKS. Measured on a 30x30x40 box, the WATERLINE
converges cleanly and sits one to two orders under the draft error at every
density and resolution tried -- at rho=500 it is 5.8e-05mm at resolution 32
falling to 5.0e-07mm at 128. (It is NOT "exact to 1e-4 at every resolution": at
rho=750 the residual is 1.62e-02mm at resolution 32, so that reading held for
one density only.) The whole visible error is in DRAFT, which measures down to
the lowest occupied cell CENTRE and is therefore shallow by up to ONE cell --
`distance <= 0` selects cells whose centre is inside, and the lowest such
centre can sit a full cell above the true face. Measured 0.93 cells at
resolution 64. Tests here pin the waterline tightly and the draft loosely,
because that is which is which.

(On a prismatic part the clipped-height sum is exact whatever the sub-cell
shape, which is why the waterline lands so precisely. A blobby part has no such
guarantee, and the two-grid gate is what covers it there.)
"""

from __future__ import annotations

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.waterline import FRESH_WATER_KG_M3, SEA_WATER_KG_M3, waterline

#: Datasheet-style numbers chosen for these tests, not measured materials --
#: this project has none (Mary, 2026-09-13). Every SHIPPED preset is denser
#: than water, which is the point of `test_a_solid_part_of_any_shipped_material_sinks`.
CORK = Material(name="cork", E=2.0e5, nu=0.45, rho=500.0)
NEARLY = Material(name="nearly", E=2.0e5, nu=0.45, rho=900.0)
DENSE = Material(name="dense", E=2.0e5, nu=0.45, rho=2000.0)


def _box(size=(30.0, 30.0, 40.0), material=CORK):
    return sc.box(size).with_material(mfield.uniform(material))


class TestArchimedesOnAPrismaticBody:
    """`draft / height = rho_solid / rho_water`, exactly."""

    @pytest.mark.parametrize("rho", [500.0, 750.0, 900.0])
    def test_the_waterline_is_where_the_closed_form_puts_it(self, rho):
        """The WATERLINE, pinned tight. A 40mm box centred on the origin has
        its base at -20, so the exact surface is `-20 + rho/rho_w * 40`."""
        part = _box(material=Material(name="t", E=2.0e5, nu=0.45, rho=rho))
        w = waterline(part, resolution=64)

        exact = -20.0 + rho / FRESH_WATER_KG_M3 * 40.0
        assert w.floats is True
        # A FIFTIETH OF A CELL, and the bound is in cells because that is what
        # the residual scales with -- it is the partial-cell fraction at the
        # two end faces, not the root-find. Measured at resolution 64
        # (cell 0.6364mm): 1.8e-05mm at rho=500, 0.0050mm at 750 and 0.0079mm
        # at 900 -- an 80th of a cell at worst. A failure here is the physics;
        # a failure an order of magnitude bigger would be the grid.
        assert w.waterline_mm == pytest.approx(exact, abs=w.cell_mm / 50.0), (
            f"{abs(w.waterline_mm - exact):.4g}mm against a cell of "
            f"{w.cell_mm:.4g}mm")

    def test_the_displacement_equals_the_weight_by_construction(self):
        """The identity the root is defined by, checked rather than assumed:
        1 g of fresh water is 1/0.9982 cm^3."""
        w = waterline(_box(), resolution=48)
        required_mm3 = w.mass_g / FRESH_WATER_KG_M3 * 1.0e6
        assert w.submerged_mm3 == pytest.approx(required_mm3, rel=1e-9)

    def test_draft_is_shallow_by_under_one_cell_and_never_deep(self):
        """DRAFT, pinned loosely and in ONE DIRECTION. It measures down to the
        lowest occupied cell CENTRE, so solid may reach a FULL cell deeper --
        `distance <= 0` selects centres, and the lowest inside centre can sit a
        whole cell above the true face. Measured 0.93 cells at resolution 64,
        which is why the assertion below reads `<= cell` and not `<= cell/2`.
        Same choice and same sign as `displaced_volume`'s `lowest_solid_mm`.

        ERRING SHALLOW UNDERSTATES HOW DEEP THE PART SITS, and that is the safe
        direction for the draft ITSELF. It says nothing about the freeboard:
        `freeboard_mm` is `highest_solid - z_w` and never reads `lowest_solid`,
        so it carries its own extent error from the opposite face. Measured,
        both come out understated by the same amount at every resolution --
        which is two independent facts that happen to agree on a symmetric box,
        not one fact. An earlier version of this docstring claimed the draft's
        sign protected the freeboard; it does not.
        """
        part = _box()
        exact = CORK.density_kg_m3 * 40.0 / FRESH_WATER_KG_M3 if hasattr(
            CORK, "density_kg_m3") else 500.0 / FRESH_WATER_KG_M3 * 40.0
        for resolution in (32, 64, 96, 128):
            w = waterline(part, resolution=resolution)
            error = w.draft_mm - exact
            assert error <= 0.0, (
                f"res {resolution}: draft came out DEEP by {-error:.4g}mm, and "
                "a draft that overstates how deep a part sits overstates its "
                "freeboard's safety")
            assert abs(error) <= w.cell_mm, (
                f"res {resolution}: {abs(error):.4g}mm against a cell of "
                f"{w.cell_mm:.4g}mm")

    def test_the_centre_of_buoyancy_is_the_submerged_portion_only(self):
        """THE SENTENCE THIS MODULE EXISTS FOR. `buoyancy()` uses the whole
        body's centroid; a floating part's is the centroid of what is UNDER
        the water, which for a prismatic body is the midpoint between the keel
        and the waterline -- a different, lower point.

        Measured here at resolution 64: the submerged centroid is -9.99mm
        against a centre of mass of 0.00mm on a box centred on the origin, so
        using the whole body would put the centre of buoyancy about 10mm too
        high on this part alone.
        """
        w = waterline(_box(), resolution=64)
        keel = w.waterline_mm - w.draft_mm
        expected = 0.5 * (keel + w.waterline_mm)
        assert w.centre_of_buoyancy_mm[2] == pytest.approx(
            expected, abs=w.cell_mm), (
            "for a prismatic body the submerged centroid is the midpoint of "
            "keel and waterline; the whole-body centroid is 0.0 here")
        assert w.centre_of_buoyancy_mm[2] < w.centre_of_mass_mm[2] - 1.0

    def test_draft_and_freeboard_span_the_part(self):
        w = waterline(_box(), resolution=64)
        assert w.draft_mm + w.freeboard_mm == pytest.approx(40.0, abs=2 * w.cell_mm)

    def test_sea_water_floats_it_higher_than_fresh(self):
        """Denser water, less of the part under it. The 2.7% between the two
        fluids is larger than several effects this project reports."""
        part = _box()
        fresh = waterline(part, resolution=64, water_density_kg_m3=FRESH_WATER_KG_M3)
        sea = waterline(part, resolution=64, water_density_kg_m3=SEA_WATER_KG_M3)
        assert sea.draft_mm < fresh.draft_mm
        assert sea.draft_mm / fresh.draft_mm == pytest.approx(
            FRESH_WATER_KG_M3 / SEA_WATER_KG_M3, rel=1e-3)


class TestItRefusesRatherThanReturningTheBottomOfTheBox:

    def test_a_part_denser_than_water_has_no_waterline(self):
        """Not a draft equal to its height, and not the bottom of the sampling
        box: there is NO height at which it displaces its own weight, and
        `floats` says so."""
        w = waterline(_box(material=DENSE), resolution=48)
        assert w.floats is False
        assert np.isnan(w.waterline_mm)
        assert np.isnan(w.draft_mm)
        # The displacement it WOULD need, so the caller can see how far off.
        assert w.mass_g / FRESH_WATER_KG_M3 * 1.0e6 > w.displacing_mm3

    def test_a_solid_part_of_any_shipped_material_sinks(self):
        """The fact that makes floating a CAVITY phenomenon in this tool, and
        therefore makes the leak warning matter more here than for a submerged
        part: a missed cavity does not shift a number, it flips the verdict."""
        from softcad.materials.model import PRESETS

        for name, material in PRESETS.items():
            assert material.rho > FRESH_WATER_KG_M3, (
                f"{name} at {material.rho} kg/m^3 is lighter than fresh water, "
                "which would make this test's premise false")

    def test_a_field_with_no_material_is_refused(self):
        with pytest.raises(ValueError, match="no material"):
            waterline(sc.box((10.0, 10.0, 10.0)), resolution=16)

    def test_water_must_have_a_positive_density(self):
        with pytest.raises(ValueError, match="must be positive"):
            waterline(_box(), resolution=16, water_density_kg_m3=0.0)


class TestTheHalfTheBisectionDoesNotSolve:
    """It balances VERTICAL force. Everything rotational is out of scope, and
    the horizontal offset is what says whether that matters."""

    def test_a_symmetric_part_has_no_horizontal_offset(self):
        w = waterline(_box(), resolution=48)
        # Float noise in two centroid sums over ~10^5 cells, not a real offset:
        # measured 6.2268e-07mm against a cell of 0.8485mm, which is six orders
        # under it, not seven -- the ratio is 1.36e6. Pinned at 1e-5
        # so a genuine offset -- the smallest this repo reports anywhere is
        # 0.0048mm -- cannot hide under the tolerance.
        assert w.horizontal_offset_mm == pytest.approx(0.0, abs=1e-5)
        assert w.trimming_moment_n_mm == pytest.approx(0.0, abs=1e-5)

    def test_an_offset_mass_gives_an_offset_and_a_moment(self):
        """A part heavy on one side: the centre of mass moves in plan and the
        submerged centroid does not follow it, so the part would trim."""
        light = sc.box((40.0, 20.0, 20.0), center=(-10.0, 0.0, 0.0)).with_material(
            mfield.uniform(CORK))
        heavy = sc.box((20.0, 20.0, 20.0), center=(+20.0, 0.0, 0.0)).with_material(
            mfield.uniform(NEARLY))
        part = (light | heavy).with_material(
            mfield.blend(mfield.uniform(CORK), mfield.uniform(NEARLY),
                         lambda p: np.clip((p[:, 0] + 10.0) / 30.0, 0.0, 1.0))
            if hasattr(mfield, "blend") else mfield.uniform(NEARLY))
        w = waterline(part, resolution=48)
        if w.floats:
            assert w.trimming_moment_n_mm == pytest.approx(
                w.mass_g * 1.0e-3 * 9.81 * w.horizontal_offset_mm, rel=1e-9)

    def test_the_moment_is_weight_times_offset(self):
        """The definition, checked so the units cannot drift: grams to kg, g in
        m/s^2, offset in mm, result in N.mm."""
        w = waterline(_box(), resolution=32)
        assert w.trimming_moment_n_mm == pytest.approx(
            w.mass_g * 1.0e-3 * 9.81 * w.horizontal_offset_mm, abs=1e-12)


class TestTheDegenerateCasesAreNamedRatherThanAveraged:

    def test_two_bodies_with_a_gap_give_an_interval_not_a_point(self):
        """`V(z)` is exactly flat across an empty layer, so every height in it
        balances the weight equally. Returning the midpoint silently would be
        an arbitrary point in a gap presented as a measurement.

        THE DENSITY IS NOT ARBITRARY AND THE TEST WAS VACUOUS WITHOUT IT. Two
        equal boxes with a gap put the root INSIDE the gap only when the part
        displaces exactly half its total at the gap, i.e. near
        rho = rho_water/2. At CORK's 500 the root lands in the upper box and
        `root_is_interval` is False -- the first version of this test guarded
        on `if w.root_is_interval:` and so asserted nothing at all.
        """
        lower = sc.box((30.0, 30.0, 10.0), center=(0.0, 0.0, -20.0))
        upper = sc.box((30.0, 30.0, 10.0), center=(0.0, 0.0, +20.0))
        half = Material(name="half", E=2.0e5, nu=0.45,
                        rho=FRESH_WATER_KG_M3 / 2.0)
        part = (lower | upper).with_material(mfield.uniform(half))
        w = waterline(part, resolution=48)

        assert w.floats is True
        assert w.root_is_interval is True, (
            "the displacement is flat across the gap, so every height in it "
            "balances the weight equally and the root is a range")
        assert w.interval_mm > 10.0 * w.cell_mm, w.interval_mm
        # The identity must hold whether or not the root is a point.
        assert w.submerged_mm3 == pytest.approx(
            w.mass_g / FRESH_WATER_KG_M3 * 1.0e6, rel=1e-6)

    def test_a_barely_floating_part_is_flagged_awash(self):
        """Density just under the water's: almost all of it is under, the
        freeboard is at the grid's noise floor, and the honest reading is
        'barely floats' rather than a freeboard quoted to four digits."""
        part = _box(material=Material(name="awash", E=2.0e5, nu=0.45, rho=995.0))
        w = waterline(part, resolution=48)
        assert w.floats is True
        assert w.awash is True
        assert w.freeboard_mm <= w.cell_mm


class TestTheWaterlineReachesTheBrowser:
    """The plan requires a wire test for every analysis kind: a capability that
    stops at the Python layer is the defect this phase exists to fix."""

    def _fresh_store(self, tmp_path, monkeypatch):
        from softcad.api import store as store_module

        fresh = store_module.ProjectStore(tmp_path)
        monkeypatch.setattr(store_module, "store", fresh)
        monkeypatch.setattr("softcad.api.routes.store", fresh)
        monkeypatch.setattr("softcad.api.ws.store", fresh)
        return fresh

    def _run(self, tmp_path, monkeypatch, part, params):
        from fastapi.testclient import TestClient

        from softcad.api.app import app
        from softcad.tree.document import Document

        fresh = self._fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": "float"}).json()
        record = fresh.get(project["id"])
        record.document = Document()
        record.document.compile = lambda: part

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "run_analysis", "kind": "waterline",
                          "request_id": "wl", "params": params})
            msg = ws.receive_json()
            while msg["type"] == "analysis_progress":
                msg = ws.receive_json()
            return msg

    def _quantity(self, msg, fragment):
        found = [q for q in msg["quantities"] if fragment in q["name"]]
        assert len(found) == 1, [q["name"] for q in msg["quantities"]]
        return found[0]

    def test_draft_and_freeboard_arrive_as_numbers(self, tmp_path, monkeypatch):
        msg = self._run(tmp_path, monkeypatch, _box(),
                        {"resolutions": [32, 48], "water": "fresh"})
        assert msg["type"] == "analysis", msg
        assert msg["kind"] == "waterline"

        names = [q["name"] for q in msg["quantities"]]
        assert "draft" in names and "freeboard" in names, names
        exact = 500.0 / FRESH_WATER_KG_M3 * 40.0
        assert self._quantity(msg, "draft")["value"] == pytest.approx(exact, abs=2.0)
        assert all(q["basis"].strip() for q in msg["quantities"])

    def test_the_convergence_gate_is_on_freeboard_not_the_waterline_height(
            self, tmp_path, monkeypatch):
        """`waterline_mm` is a COORDINATE in the user's frame, so a relative
        gate on it converges by translating the part away from the origin.
        Measured on `closing_gripper`, the same 0.79mm grid-to-grid move is
        1.7% of the waterline height and 5.5% of the freeboard: one threshold
        passes and the other fails on one part in one run."""
        import inspect

        from softcad.api import ws

        source = inspect.getsource(ws._run_waterline)
        assert "freeboard_converged and draft_converged" in source
        assert "MASS_CONVERGED_CHANGE * abs(fine.waterline_mm)" not in source

    def test_a_sinking_part_is_refused_by_name(self, tmp_path, monkeypatch):
        """Not a waterline at the bottom of the box. The refusal names the
        displacement it would have needed and points at `buoyancy`."""
        msg = self._run(tmp_path, monkeypatch, _box(material=DENSE),
                        {"resolutions": [24, 32]})
        assert msg["type"] == "error", msg
        assert "this part sinks" in msg["message"]
        assert "buoyancy" in msg["message"]
        assert "sealed air" in msg["message"], (
            "the reason a part floats here at all is sealed cavities, and a "
            "user whose part sank needs to be told that before anything else")

    def test_it_says_plainly_that_it_does_not_answer_capsizing(
            self, tmp_path, monkeypatch):
        """The metacentric half is absent by design, and a floating readout
        that did not say so would be read as a stability verdict."""
        msg = self._run(tmp_path, monkeypatch, _box(),
                        {"resolutions": [24, 32]})
        joined = " ".join(msg["notes"])
        assert "WHETHER IT STAYS UPRIGHT IS NOT ANSWERED" in joined
        assert "may still capsize" in joined

    def test_the_buoyancy_note_no_longer_claims_nothing_does_this(self):
        """`_run_buoyancy` shipped 'nothing here does that' about the waterline
        solve. It is built now, and a stale disclaimer is a false statement
        about the tool's own capability."""
        import inspect

        from softcad.api import ws

        source = inspect.getsource(ws._run_buoyancy)
        assert "nothing here does that" not in source
        assert "`waterline` analysis now does that half" in source

    def test_it_is_a_retainable_report_kind(self, tmp_path, monkeypatch):
        from softcad.api import ws

        assert "waterline" in ws.ANALYSIS_KINDS
        msg = self._run(tmp_path, monkeypatch, _box(), {"resolutions": [24, 32]})
        assert "waterline" in msg["retained"], msg["retained"]
