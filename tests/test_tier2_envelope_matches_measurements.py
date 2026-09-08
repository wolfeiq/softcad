"""The published Tier 2 band must contain the measurements it was drawn from.

It did not. `report.TIER_ENVELOPES["tier2"]` published `(0.71, 0.75)` as the
tier's fraction of closed form, and the two deflections behind it are **0.693**
and **0.725**:

  * the low end, 0.71, sat *above* the lower measurement;
  * nothing measured ever reached the high end, 0.75;
  * the rotations the entry also cites, 0.707 and 0.736, do not reach 0.71
    either.

So the band contained none of its own low measurements and overstated the tier
at both ends. Underneath that was a second confusion: `tier2.py`'s quality
table reads 0.583 at the default ratio, and that number was being compared
against 0.725 as though the two were the same quantity. They are not — 0.583
is the **80mm** beam against a bending+shear closed form of 3.198 mm, and
0.725 is the **100mm** beam against a bending-only one of 3.373 mm.

The 0.6929 point was reproduced to seven figures (2.336898 mm at sr32/te500)
before the band was touched, so the correction rests on a re-measurement
rather than on re-reading the old note.

These tests keep the published band and the recorded measurements from
drifting apart again in either direction.
"""

import pytest

from softcad.report import TIER_ENVELOPES
from softcad.sim.tier2 import (
    DEFAULT_QUALITY_RATIO,
    ENVELOPE_QUALITY_RATIO_LIMIT,
    PART_ACCURACY,
    QUALITY_RATIO_ACCURACY,
    SURFACE_REFINEMENT_PAIR,
)

BAND = TIER_ENVELOPES["tier2"].fraction_of_closed_form


class TestTheBandContainsWhatWasMeasured:
    @pytest.mark.parametrize("label,elements,fraction", PART_ACCURACY)
    def test_every_part_measurement_is_inside_it(self, label, elements, fraction):
        """The defect, stated as a rule: a published band that excludes its own
        evidence is worse than no band, because a report quotes it."""
        low, high = BAND
        assert low <= fraction <= high, f"{label}: {fraction} outside {BAND}"

    def test_the_default_quality_ratio_row_is_inside_it(self):
        """0.583 — the number that started this, and the one the application's
        own settings sit closest to."""
        _, _, fraction = QUALITY_RATIO_ACCURACY[DEFAULT_QUALITY_RATIO]
        assert BAND[0] <= fraction <= BAND[1]

    def test_the_band_is_no_wider_than_the_evidence(self):
        """The other failure direction. A band widened until it cannot be
        wrong stops saying anything — the high end must be a number something
        actually reached."""
        fractions = [f for _, _, f in PART_ACCURACY]
        assert BAND[0] == pytest.approx(min(fractions), abs=0.01)
        assert BAND[1] == pytest.approx(max(fractions), abs=0.01)

    def test_the_old_band_would_now_fail(self):
        """Guards the guard: if this rule could not reject (0.71, 0.75) it
        would not have caught the thing it was written for."""
        fractions = [f for _, _, f in PART_ACCURACY]
        assert not all(0.71 <= f <= 0.75 for f in fractions)


class TestThePartDependenceIsRecorded:
    def test_two_parts_at_the_same_settings_differ_by_more_than_rounding(self):
        """0.6929 slender against 0.6213 stubby, both sr32/te500. Section
        aspect moves the answer as much as refinement does, which is why one
        number cannot describe the tier."""
        same = {label: f for label, _, f in PART_ACCURACY if "sr32/te500" in label}
        assert len(same) == 2, "the comparison is only fair at identical settings"
        spread = max(same.values()) - min(same.values())
        assert spread > 0.05

    def test_the_envelope_says_so_in_its_caveats(self):
        caveats = " ".join(TIER_ENVELOPES["tier2"].caveats)
        assert "part-dependent" in caveats

    def test_the_envelope_names_the_settings_the_application_uses(self):
        """`api/ws.py` runs TIER2_ELEMENTS = 500 — the coarse end of the band,
        not the refinement its top came from."""
        caveats = " ".join(TIER_ENVELOPES["tier2"].caveats)
        assert "target_elements=500" in caveats

    def test_the_application_really_does_run_at_that_budget(self):
        """Cross-boundary: if the API's budget changes, the caveat is stale."""
        from softcad.api.ws import TIER2_ELEMENTS

        assert TIER2_ELEMENTS == 500


class TestConvergenceHoldsOnlyAtFixedGeometry:
    """The module said the tier approaches the closed form "as the mesh
    refines". Tightening `quality_ratio` does. Raising `surface_resolution`
    did not, and the docstring now says which is which."""

    def test_tightening_the_quality_ratio_is_monotone(self):
        by_ratio = sorted(QUALITY_RATIO_ACCURACY.items())
        fractions = [f for _, (_, _, f) in by_ratio]
        assert fractions == sorted(fractions, reverse=True), fractions

    def test_raising_the_surface_resolution_was_not(self):
        """The measurement that refutes the claim as it was stated."""
        (_, coarse_n, coarse_f), (_, fine_n, fine_f) = SURFACE_REFINEMENT_PAIR
        assert fine_n > coarse_n
        assert fine_f < coarse_f, "the finer mesh read further from closed form"

    def test_both_ends_of_that_pair_are_still_inside_the_band(self):
        """It is a convergence anomaly, not an accuracy one — the band still
        has to cover it."""
        for _, _, fraction in SURFACE_REFINEMENT_PAIR:
            assert BAND[0] <= fraction <= BAND[1]

    def test_the_module_no_longer_claims_unqualified_convergence(self):
        """The phrasing changed when the *reason* was measured: 2.65 refuted
        the "different solids" explanation this once cited and replaced it
        with mesh grading. What must survive is the direction, not the wording
        of the cause."""
        import softcad.sim.tier2 as tier2

        assert "Refine the interior, not the surface" in tier2.__doc__
        assert "away* from the closed form" in tier2.__doc__


class TestRelaxingTheRatioLeavesTheBand:
    def test_the_limit_is_the_loosest_ratio_still_inside(self):
        inside = [r for r, (_, _, f) in QUALITY_RATIO_ACCURACY.items()
                  if BAND[0] <= f <= BAND[1]]
        assert max(inside) == ENVELOPE_QUALITY_RATIO_LIMIT

    def test_the_next_ratio_up_is_outside(self):
        """2.2 reads 0.533. Without this the limit could be set anywhere."""
        looser = [r for r in QUALITY_RATIO_ACCURACY if r > ENVELOPE_QUALITY_RATIO_LIMIT]
        for ratio in looser:
            _, _, fraction = QUALITY_RATIO_ACCURACY[ratio]
            assert fraction < BAND[0], ratio

    def test_the_default_is_not_looser_than_the_limit(self):
        assert DEFAULT_QUALITY_RATIO <= ENVELOPE_QUALITY_RATIO_LIMIT
