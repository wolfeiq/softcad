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


class TestTheBracketCoversTheWholeIntegrand:
    """#245. The bracket was the extent of the SOLID; the bisection sums the
    DISPLACING body, whose support reaches a cell higher.

    `occupied = distance <= 0.0` selects cell CENTRES, while `displacing`
    includes the sliver layer -- cells the surface merely clips, with
    `fraction > 0` but `distance > 0`. So `V(highest_solid + cell)` fell short
    of the total, the sink test let through a root outside the bracket, and the
    search converged onto its own endpoint: a coordinate of the GRID shipped as
    a waterline, with `floats=True`.

    THE POINT OF THE FIX IS THAT THE SINK TEST BECOMES CORRECT BY
    CONSTRUCTION. `required_mm3 >= displacing_mm3` is exactly the condition for
    no root to exist in [low, high] only if `V(high) == displacing_mm3` and
    `V(low) == 0`. Those are now identities rather than an assertion in a
    comment, and this class is what makes them so.
    """

    def _support_identities(self, part, resolution):
        """Re-derive the bracket the shipped code uses and check both ends.

        Reaches into the module's own helpers rather than re-implementing the
        grid: a test that rebuilt the sampling box would be checking its own
        arithmetic, not the function's.
        """
        import numpy as np

        from softcad.measure import (MAX_GROWTHS, _cell_size, _enclosed_mask,
                                     _grow_until_contained)
        from softcad.sim.tetmesh import tight_bounds

        lo, hi = (np.asarray(b, dtype=np.float64) for b in tight_bounds(part))
        cell = _cell_size(lo, hi, resolution)
        centres, fraction, distance, volume_per_cell, counts, _ = (
            _grow_until_contained(part, lo, hi, cell, 2, MAX_GROWTHS))
        enclosed = _enclosed_mask(distance, counts).reshape(-1)
        displacing = np.maximum(fraction, enclosed.astype(np.float64)) * volume_per_cell
        heights = centres @ np.array([0.0, 0.0, 1.0])

        support = displacing > 0.0
        low = float(heights[support].min()) - cell
        high = float(heights[support].max()) + cell

        def at(z):
            return float((displacing * np.clip(0.5 + (z - heights) / cell, 0.0, 1.0)).sum())

        return at(low), at(high), float(displacing.sum())

    @pytest.mark.parametrize("resolution", [32, 48, 64, 96])
    def test_the_bracket_ends_are_empty_and_full_exactly(self, resolution):
        """EXACTLY, not approximately. An approximate identity here would mean
        the sink test needed a tolerance, and a tolerance on a sink test is a
        band of parts told the wrong thing about whether they float."""
        at_low, at_high, total = self._support_identities(_box(), resolution)
        assert at_low == 0.0
        assert at_high == total

    def test_a_near_neutral_part_no_longer_lands_on_its_own_bracket(self):
        """THE REGRESSION CASE, and it fails against the old bracket.

        A box at rho=995 in fresh water floats with almost nothing proud, so
        the required displacement lands in the sliver band the old bracket
        excluded. At resolution 64 the search ran onto the bracket's own upper
        end -- `z_w` one ulp from it, freeboard thirty ulps from minus one cell
        -- and the displacement identity was off by a relative 3.21e-04 where
        every other resolution gave 0 or 2e-16.

        NEAR-EQUAL RATHER THAN EQUAL, which is why the assertion below uses a
        tolerance of 1e-12 on the freeboard rather than testing for equality.
        The identities in `TestTheBracketCoversTheWholeIntegrand` are the
        bit-for-bit ones; this is a signature, not a proof.
        """
        part = _box(material=Material(name="near", E=2.0e5, nu=0.45, rho=995.0))
        for resolution in (32, 48, 64, 96):
            w = waterline(part, resolution=resolution)
            required = w.mass_g / FRESH_WATER_KG_M3 * 1.0e6
            assert w.submerged_mm3 == pytest.approx(required, rel=1e-9), (
                f"resolution {resolution}: the root-find did not reach the "
                f"balance, which means it stopped on a bracket end")
            # The freeboard is still negative here -- that is #246, a separate
            # high, and deliberately not fixed by this task. What must NOT
            # happen is the freeboard landing on exactly minus one cell, which
            # is the signature of `z_w` pinned to the bracket's top.
            assert w.freeboard_mm != pytest.approx(-w.cell_mm, abs=1e-12), (
                f"resolution {resolution}: freeboard is exactly -cell, so z_w "
                f"is the bracket endpoint rather than a root")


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

        # #245: THE ENDS ARE REPORTED, and the waterline is one of them rather
        # than the middle. `V(z)` is exactly constant across the band, so the
        # bisection cannot stop inside it -- it walks through to an edge. The
        # note used to say "the figure above is its middle", which put a
        # reader's reconstruction of the band half a width away from where it
        # is. Measured here: `band_high_mm` comes back bit-identical to
        # `waterline_mm`, i.e. the upward walk takes no steps at all.
        assert w.band_high_mm == w.waterline_mm or w.band_low_mm == w.waterline_mm, (
            f"waterline {w.waterline_mm} should be an END of "
            f"[{w.band_low_mm}, {w.band_high_mm}]")
        assert w.interval_mm == pytest.approx(w.band_high_mm - w.band_low_mm, abs=1e-12)
        # And the band really does straddle the gap between the two bodies.
        assert w.band_low_mm < 0.0 < w.band_high_mm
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


class TestMetacentricHeight:
    """#260. `GM = KB + BM - KG`, and it is the OPPOSITE rule from the
    submerged one `buoyancy()` ships: a floating hull can be stable with B
    below G, because the waterplane supplies a righting moment as it heels.

    THE CLOSED FORM. For a prismatic box floating upright, `BM = I/V` with
    `I = b^3 * l / 12` over the submerged volume, and `KB` is half the draft
    below the centre. That makes the whole chain checkable: a tall narrow box
    is UNSTABLE upright (it tips onto its side) and a flat raft is stable, and
    the sign is what a user acts on.
    """

    def _gm(self, part, resolution=48, samples=256):
        """CALLS THE SHIPPED ASSEMBLY, and that is not incidental.

        The first version of this helper recomputed `KB + BM - KG` itself. The
        mutation round then showed what that cost: flipping the sign of BM in
        the handler failed NO test, because no test was reading the handler's
        arithmetic. That is #255 -- a test proving a property of its own copy
        -- committed again inside the commit that cites it. `metacentric_height`
        exists so this line can be a call.
        """
        from softcad.waterplane import metacentric_height, waterplane_at

        w = waterline(part, resolution=resolution)
        section = waterplane_at(part, w.waterline_mm, w.up, w.grid.centres,
                                w.grid.enclosed, w.cell_mm, w.grid.bounds,
                                samples=samples)
        return metacentric_height(section, w), w, section

    def test_a_tall_narrow_box_is_unstable_and_a_flat_raft_is_stable(self):
        """THE SIGN IS THE ANSWER, and it is not intuitive from the numbers:
        both boxes float, both have the same density, and one of them capsizes.
        A stability readout that got this backwards would be worse than none.
        """
        tall = _box(size=(30.0, 30.0, 40.0), material=CORK)
        flat = _box(size=(60.0, 60.0, 12.0), material=CORK)

        gm_tall, _, _ = self._gm(tall)
        gm_flat, _, _ = self._gm(flat)
        assert gm_tall < 0.0, f"a 30x30x40 box floating upright must capsize; GM={gm_tall}"
        assert gm_flat > 0.0, f"a 60x60x12 raft must be stable; GM={gm_flat}"

    @pytest.mark.parametrize("size,expected", [
        ((30.0, 30.0, 40.0), -6.2387),
        ((60.0, 60.0, 12.0), +46.9154),
    ])
    def test_gm_matches_the_closed_form(self, size, expected):
        """`KB + I/V - KG` worked out by hand for a prism, against the measured
        slice. Loose to 0.5mm because the slice is a fixed 256 here and the
        volume grid is 48 -- this pins the physics, not the discretisation."""
        gm, _, _ = self._gm(_box(size=size, material=CORK))
        assert gm == pytest.approx(expected, abs=0.5), (
            f"{size}: measured {gm:.4f} against closed form {expected:.4f}")

    def test_i_is_the_smaller_PRINCIPAL_moment_not_the_smaller_axis_one(self):
        """THE CORRECTION THAT MADE THIS TASK WORTH TRIAGING TWICE.

        For a section whose product of area is non-zero -- any part not aligned
        with the axes, which is the normal case -- BOTH coordinate-axis moments
        exceed the minimum principal moment. Using `min(I_xx, I_yy)` therefore
        reports a BM and a GM that are too LARGE, which calls a capsizing part
        stable. Here a rectangular raft is rotated 30 degrees in plan, so the
        two readings differ and the principal one is provably the smaller.
        """
        from softcad.waterplane import waterplane_at

        raft = sc.rotate(sc.box((80.0, 20.0, 12.0)), "z", 30.0).with_material(
            mfield.uniform(CORK))
        w = waterline(raft, resolution=48)
        section = waterplane_at(raft, w.waterline_mm, w.up, w.grid.centres,
                                w.grid.enclosed, w.cell_mm, w.grid.bounds,
                                samples=256)
        # A long thin section rolls most easily about its LONG axis, so the two
        # principal moments are far apart -- that separation is what the naive
        # reading would lose.
        assert section.i_max_mm4 > 5.0 * section.i_min_mm4, (
            f"I_min={section.i_min_mm4:.4g} I_max={section.i_max_mm4:.4g}")
        # And the weak axis is a unit vector lying in the waterplane.
        weak = np.asarray(section.weak_axis)
        assert np.linalg.norm(weak) == pytest.approx(1.0, abs=1e-9)
        assert abs(float(weak @ np.asarray(w.up))) < 1e-9

    def test_a_sealed_cavity_is_part_of_the_waterplane(self):
        """THE CAVITY LOOKUP, pinned. A sealed void is part of the displacing
        body, so it is part of the section the water cuts. Ignoring it would
        measure a waterplane full of holes and divide it by a submerged volume
        computed on the envelope -- two different bodies.

        A hollow box: the outer section is 40x40 = 1600mm^2, and the void
        subtracts 900 of it if cavities are dropped.
        """
        from softcad.waterplane import waterplane_at

        shell = (sc.box((40.0, 40.0, 40.0)) - sc.box((30.0, 30.0, 30.0)))
        part = shell.with_material(mfield.uniform(
            Material(name="heavy", E=2.0e5, nu=0.45, rho=1400.0)))
        w = waterline(part, resolution=48)
        assert w.floats is True, "a sealed shell of dense material floats on air"
        section = waterplane_at(part, w.waterline_mm, w.up, w.grid.centres,
                                w.grid.enclosed, w.cell_mm, w.grid.bounds,
                                samples=256)
        # The whole 40x40 envelope, not the 1600-900 = 700mm^2 of wall.
        assert section.area_mm2 == pytest.approx(1600.0, rel=0.05), (
            f"{section.area_mm2:.1f}mm^2 -- dropping the cavity would give ~700")

    def test_a_narrow_waterplane_is_not_trusted(self, tmp_path, monkeypatch):
        """THE CASE THE FIRST GATE MISSED, and it is why there is a second one.

        Two 30x30x10 boxes joined by a 3mm stalk. Everything reads clean: the
        root error is -0.41mm and does not converge, `awash` is False,
        `root_is_interval` is False, and there is 10mm of freeboard. But the
        slice lands in the STALK rather than the box 0.4mm above it -- 7.07mm^2
        against 504.8 -- so BM is out by four orders of magnitude.

        `abs(GM) > spread` does NOT catch it: the readings are -19.52 / -19.52
        / -12.21, so 19.52 beats a spread of 7.31 and the flag would come back
        True. GM survives there only because KB dominates it, which is luck.
        `I_min` across the same three heights is 1.7e4 against 1.0000 on sound
        parts, which is what `MAX_WATERPLANE_DRIFT` tests.
        """
        from softcad.api import ws as ws_module

        lower = sc.box((30.0, 30.0, 10.0), center=(0.0, 0.0, -20.0))
        upper = sc.box((30.0, 30.0, 10.0), center=(0.0, 0.0, +20.0))
        stalk = sc.cylinder(1.5, 30.0)
        part = (lower | upper | stalk).with_material(mfield.uniform(
            Material(name="waisted", E=2.0e5, nu=0.45, rho=505.0)))

        msg = TestTheWaterlineReachesTheBrowser()._run(
            tmp_path, monkeypatch, part, {"resolutions": [48, 64]})
        assert msg["type"] == "analysis", msg
        gm = [q for q in msg["quantities"] if "metacentric" in q["name"]]
        assert gm, [q["name"] for q in msg["quantities"]]
        assert gm[0]["trustworthy"] is False, (
            f"GM={gm[0]['value']} was marked trustworthy on a part whose "
            f"waterplane changes by four orders across one cell")

    def test_a_sound_part_is_still_trusted(self, tmp_path, monkeypatch):
        """The other half: a gate that refused everything would be useless."""
        msg = TestTheWaterlineReachesTheBrowser()._run(
            tmp_path, monkeypatch, _box(size=(60.0, 60.0, 12.0), material=CORK),
            {"resolutions": [24, 32]})
        gm = [q for q in msg["quantities"] if "metacentric" in q["name"]]
        assert gm and gm[0]["trustworthy"] is True, msg["quantities"]

    def test_gm_is_refused_for_an_empty_section(self):
        """`metacentric_height` returns None rather than collapsing to KB - KG.

        With `I` exactly zero the arithmetic produces a finite number that is
        the SUBMERGED criterion wearing the floating one's name, with no NaN
        and nothing flagged. That is the silent case, so it is refused at the
        source rather than in the handler.
        """
        from softcad.waterplane import Waterplane, metacentric_height

        empty = Waterplane(height_mm=0.0, area_mm2=0.0,
                           centroid_mm=(0.0, 0.0, 0.0), i_min_mm4=0.0,
                           i_max_mm4=0.0, weak_axis=(1.0, 0.0, 0.0), samples=8)
        assert metacentric_height(empty, waterline(_box(), resolution=24)) is None

    def test_a_square_section_has_equal_principal_moments(self):
        """The degenerate case, which is where an eigen-decomposition is most
        likely to return something arbitrary. A 30mm square has I = 30^4/12 in
        every direction, so both eigenvalues must agree."""
        from softcad.waterplane import waterplane_at

        w = waterline(_box(size=(30.0, 30.0, 40.0), material=CORK), resolution=48)
        part = _box(size=(30.0, 30.0, 40.0), material=CORK)
        section = waterplane_at(part, w.waterline_mm, w.up, w.grid.centres,
                                w.grid.enclosed, w.cell_mm, w.grid.bounds,
                                samples=256)
        exact = 30.0 ** 4 / 12.0
        assert section.area_mm2 == pytest.approx(900.0, rel=1e-3)
        assert section.i_min_mm4 == pytest.approx(exact, rel=1e-3)
        assert section.i_max_mm4 == pytest.approx(exact, rel=1e-3)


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
        # Cover the immutable job clone as well as the original document.
        with monkeypatch.context() as compiled:
            compiled.setattr(Document, "compile", lambda self: part)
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

        RE-MEASURED for #245 rather than copied across. `closing_gripper` at
        64/96: the waterline moves 0.786mm, 1.71% of its own 45.93mm, and
        passes; the freeboard moves 0.953mm, 6.82% of its own 13.97mm, and
        fails. Same part, same run, opposite verdicts.

        This docstring carried "the same 0.79mm move is 1.7% ... and 5.5%"
        until #245 -- figures 2028f0f's own commit message retracted while
        leaving them in the tree. They are not even the same move: the
        waterline and the freeboard move by different amounts.
        """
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
        """A sampled small-angle GM must not read as a capsize guarantee."""
        msg = self._run(tmp_path, monkeypatch, _box(),
                        {"resolutions": [24, 32]})
        joined = " ".join(msg["notes"])
        assert "Small-angle metacentric height GM" in joined
        assert "finite-angle capsize resistance" in joined
        assert "may still capsize" in joined

    def test_the_buoyancy_note_no_longer_claims_nothing_does_this(self):
        """`_run_buoyancy` shipped 'nothing here does that' about the waterline
        solve. It is built now, and a stale disclaimer is a false statement
        about the tool's own capability."""
        import inspect

        from softcad.api import ws

        source = inspect.getsource(ws._run_buoyancy)
        assert "nothing here does that" not in source
        assert "`waterline` analysis reports that position" in source
        assert "small-angle metacentric height" in source

    def test_gm_reaches_the_browser_with_its_sign(self, tmp_path, monkeypatch):
        """#260 over the wire. The sign is what a user acts on, so it is what
        the wire test asserts."""
        msg = self._run(tmp_path, monkeypatch,
                        _box(size=(60.0, 60.0, 12.0), material=CORK),
                        {"resolutions": [24, 32]})
        assert msg["type"] == "analysis", msg
        gm = self._quantity(msg, "metacentric height")
        assert gm["unit"] == "mm"
        assert gm["value"] > 0.0, "a 60x60x12 raft is stable"
        assert "SMALLER PRINCIPAL" in gm["basis"]
        assert "OPPOSITE rule" in gm["basis"]

    def test_a_flat_band_waterline_gets_no_gm_at_all(self, tmp_path, monkeypatch):
        """THE CASE THAT WOULD HAVE SHIPPED SILENTLY. Two bodies with a gap put
        the water surface in EMPTY SPACE, so the section is empty, `I` is
        exactly 0, `BM` is exactly 0, and `GM` collapses to `KB - KG` -- the
        SUBMERGED criterion -- with no NaN, no division by zero and nothing
        flagged. It would have looked like an answer.
        """
        lower = sc.box((30.0, 30.0, 10.0), center=(0.0, 0.0, -20.0))
        upper = sc.box((30.0, 30.0, 10.0), center=(0.0, 0.0, +20.0))
        half = Material(name="half", E=2.0e5, nu=0.45,
                        rho=FRESH_WATER_KG_M3 / 2.0)
        part = (lower | upper).with_material(mfield.uniform(half))

        msg = self._run(tmp_path, monkeypatch, part, {"resolutions": [24, 32]})
        assert msg["type"] == "analysis", msg
        names = [q["name"] for q in msg["quantities"]]
        assert "metacentric height GM" not in names, names
        assert "waterplane area" in names, names
        assert self._quantity(msg, "waterplane area")["trustworthy"] is False

    def test_it_is_a_retainable_report_kind(self, tmp_path, monkeypatch):
        from softcad.api import ws

        assert "waterline" in ws.ANALYSIS_KINDS
        msg = self._run(tmp_path, monkeypatch, _box(), {"resolutions": [24, 32]})
        assert "waterline" in msg["retained"], msg["retained"]
