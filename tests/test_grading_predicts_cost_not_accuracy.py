"""`volume_concentration` is a cost model, not an accuracy model.

2.66 built the metric on one beam. 2.67 shipped a warning on the strength of
it and noted, carefully, that it had "ordered all three correctly before any
of them was solved — on three points that is consistent, not established".

A second part settles it, and the caution was warranted. On the slender 100mm
10x10 cantilever, against its bending-only closed form of 3.373mm:

    surface_resolution   elements   concentration   fraction   seconds
    32                       6521          0.1158     0.6929        31
    48                      13320          0.0669     0.7199        73
    64                      20342          0.0285     0.5940       541

Concentration falls monotonically and accuracy **rises then falls**. The
sr32-to-sr48 step is ordinary convergence toward the closed form from below —
the direction a displacement-based element must move — and the metric
predicted the opposite. So the ordering was a coincidence of the stubby beam
and is retracted here.

**What both parts agree on is cost.** All six measured points obey it: as
concentration falls, solve time rises, and steeply — 1.5x the elements for
7.4x the time on the slender beam. That is the claim `MESH_GRADING_WARN` now
rests on, and it is the one that survived a second part.

These tests pin the refutation as hard as the surviving claim, so nobody
re-asserts the ordering later from the stubby beam alone.
"""

import pytest

from softcad.report import TIER_ENVELOPES
from softcad.sim.tier2 import (
    APP_CONFIGURATION_COST,
    MEASURED_PARTS,
    MESH_GRADING_WARN,
    SECOND_PART_COST,
)


def _by_resolution(table):
    return [table[sr] for sr in sorted(table)]


class TestConcentrationDoesNotOrderAccuracy:
    """The refutation. Pinned so it cannot be quietly re-claimed."""

    def test_the_second_part_is_not_monotone_in_accuracy(self):
        fractions = [f for _, _, f, _ in _by_resolution(SECOND_PART_COST)]
        assert fractions != sorted(fractions, reverse=True), fractions
        assert fractions[1] > fractions[0], "sr48 reads better than sr32"
        assert fractions[2] < fractions[1], "sr64 reads worse than sr48"

    def test_its_concentration_is_monotone_even_so(self):
        """The input moves one way throughout while the output turns around,
        which is what makes this a refutation rather than noise."""
        concentrations = [c for _, c, _, _ in _by_resolution(SECOND_PART_COST)]
        assert concentrations == sorted(concentrations, reverse=True), concentrations

    def test_the_first_part_alone_would_have_looked_convincing(self):
        """Why one part was not enough: on the stubby beam the ordering is
        perfect, which is exactly how a coincidence presents."""
        fractions = [f for _, _, f, _ in _by_resolution(APP_CONFIGURATION_COST)]
        assert fractions == sorted(fractions, reverse=True), fractions

    def test_the_rise_is_convergence_and_not_an_outlier(self):
        """0.6929 to 0.7199 approaches the closed form from below, which is
        the only direction a displacement element may converge from. A metric
        that calls that a degradation is measuring the wrong thing."""
        _, _, coarse, _ = SECOND_PART_COST[32]
        _, _, finer, _ = SECOND_PART_COST[48]
        assert coarse < finer < 1.0


class TestConcentrationDoesPredictCost:
    """The claim that survived, on six points across two parts."""

    @pytest.mark.parametrize("name,table", MEASURED_PARTS)
    def test_falling_concentration_means_rising_time(self, name, table):
        rows = _by_resolution(table)
        concentrations = [c for _, c, _, _ in rows]
        seconds = [s for _, _, _, s in rows]
        assert concentrations == sorted(concentrations, reverse=True), name
        assert seconds == sorted(seconds), name

    @pytest.mark.parametrize("name,table", MEASURED_PARTS)
    def test_time_grows_far_faster_than_element_count(self, name, table):
        """The reason a count threshold cannot do this job."""
        rows = _by_resolution(table)
        (mid_n, _, _, mid_s), (big_n, _, _, big_s) = rows[1], rows[2]
        assert big_s / mid_s > 4.0 * (big_n / mid_n), name

    def test_the_worst_step_is_the_slender_beams(self):
        """1.5x the elements for 7.4x the time."""
        mid_n, _, _, mid_s = SECOND_PART_COST[48]
        big_n, _, _, big_s = SECOND_PART_COST[64]
        assert big_n / mid_n == pytest.approx(1.53, abs=0.05)
        assert big_s / mid_s == pytest.approx(7.4, abs=0.5)


class TestTheThresholdStillSeparatesTheWorstCase:
    """Weaker than the ordering claim, and stated as such: on each part, the
    configuration below the threshold is that part's least accurate."""

    @pytest.mark.parametrize("name,table", MEASURED_PARTS)
    def test_each_parts_worst_configuration_is_flagged(self, name, table):
        """The claim, at its actual strength: the least accurate mesh for a
        part is always below the threshold. Not that only it is."""
        rows = _by_resolution(table)
        worst = min(rows, key=lambda row: row[2])
        assert worst[1] < MESH_GRADING_WARN, name

    def test_the_threshold_is_conservative_and_over_flags(self):
        """It is not a clean separator. The stubby beam's sr48 is flagged at
        0.025 and reads 0.5828, which is inside the published band — so a
        flagged mesh is a reason to look, not a verdict. Stated here rather
        than left for someone to discover as a false alarm."""
        flagged = [(c, f) for _, c, f, _ in _by_resolution(APP_CONFIGURATION_COST)
                   if c < MESH_GRADING_WARN]
        assert len(flagged) == 2
        low = TIER_ENVELOPES["tier2"].fraction_of_closed_form[0]
        assert any(f >= low for _, f in flagged), (
            "at least one flagged mesh is inside the band"
        )

    def test_the_threshold_does_not_transfer_as_an_absolute_scale(self):
        """Concentration is part-dependent: the stubby beam's *best* mesh
        (0.048) is worse-graded than the slender beam's *worst* (0.0285 is
        below it, but its middle 0.0669 is above the stubby's best). So the
        number cannot be compared across parts, only within one."""
        stubby_best = max(c for _, c, _, _ in _by_resolution(APP_CONFIGURATION_COST))
        slender_mid = SECOND_PART_COST[48][1]
        assert slender_mid > stubby_best

    def test_a_flagged_mesh_is_not_necessarily_outside_the_band(self):
        """The over-claim being corrected. The slender beam's flagged mesh
        reads 0.5940, which is inside the published band — so the warning may
        say "least accurate measured", not "outside the envelope"."""
        low = TIER_ENVELOPES["tier2"].fraction_of_closed_form[0]
        _, _, flagged, _ = SECOND_PART_COST[64]
        assert flagged > low


class TestTheWarningSaysOnlyWhatSurvived:
    """Asserted against the message actually emitted, not the source. The text
    is assembled from several string literals, so a source search can pass or
    fail on where the line breaks fall rather than on what the user reads."""

    def _warning_source(self) -> str:
        import warnings

        import softcad as sc
        from softcad.materials import Material
        from softcad.materials import field as mfield
        from softcad.sim.tier2 import conforming_tetmesh

        beam = sc.box((12, 20, 80), center=(0, 0, 40)).with_material(
            mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            conforming_tetmesh(beam, surface_resolution=64,
                               target_elements=500, quality=True)
        return next(str(w.message) for w in caught if "largest" in str(w.message))

    def test_it_leads_with_the_cost_claim(self):
        assert "measured cost of that is time" in self._warning_source()

    def test_it_does_not_claim_accuracy_is_ordered(self):
        message = self._warning_source()
        assert "does not rank two meshes against each other" in message
        assert "a reason to look, not a verdict" in message

    def test_it_no_longer_claims_the_band_is_left(self):
        """It used to say the mesh sits outside the published accuracy band.
        On the second part's flagged mesh that is false."""
        source = self._warning_source()
        assert "0.583 of closed form against" not in source

    def test_it_records_that_two_parts_back_it(self):
        assert "two parts" in self._warning_source()
