"""ROADMAP.md's capability table makes checkable claims. Check them.

`README.md` has had `test_readme_honesty.py` since 2.17. ROADMAP.md never got
the equivalent, and its **"Capability envelope today"** table is the one place
in this repo whose entire job is to state precisely what the tool can do — the
table's own preamble says being precise about it "matters more than the feature
list, because the failure mode of a soft-body solver is a smooth, plausible,
confidently wrong number".

It drifted anyway. Session 2.62 re-measured Tier 2 and corrected its band from
0.71-0.75 to 0.58-0.73 in `report.TIER_ENVELOPES`, in the README and in the
module docstring — and left the capability table still reading 0.71-0.75. The
document that exists to be precise about capability carried a superseded
accuracy claim, which is exactly the shape of error it warns about. The file
already contains a parenthetical apologising for a *previous* stale claim in
the same table, so this is the second occurrence, not the first.

These bind the table to the constants rather than to numbers someone typed.
Session records under `### 2.x` headings are deliberately **not** checked: they
record what was believed and measured at the time, and rewriting them would
destroy the log's value as history. Only the live table is a current claim.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from softcad.report import TIER_ENVELOPES
from softcad.sim.xpbd import DEFAULT_POISSON, TIER1_STIFFNESS_CEILING

ROOT = Path(__file__).resolve().parents[1]
ROADMAP = ROOT / "ROADMAP.md"

#: Table row label -> `TIER_ENVELOPES` key. The row's own text is the claim.
ROWS = {
    "Tier 1 (XPBD)": "tier1",
    "Tier 2 (hyperelastic)": "tier2",
    "Tier 2 with `order=2`": "tier2_p2",
}

#: `0.58-0.73x closed form`, or a single `0.873x closed form`. Emphasis is
#: stripped before matching so `**0.873x**` reads the same as `0.873x`.
BAND = re.compile(
    r"(\d\.\d+)\s*(?:[–—-]\s*(\d\.\d+))?\s*[x×]\s*closed form"
)


def _capability_table() -> str:
    """Just the live table — not the session log underneath it."""
    text = ROADMAP.read_text(encoding="utf-8")
    start = text.index("## Capability envelope today")
    end = text.index("\n## ", start + 1)
    return text[start:end]


def _rows() -> dict:
    return {
        line.split("|")[1].strip(): line.replace("*", "")
        for line in _capability_table().splitlines()
        if line.startswith("|") and line.count("|") >= 3
    }


class TestTheTierBandsMatchTheMeasurements:
    @pytest.mark.parametrize("label,key", ROWS.items())
    def test_each_tier_row_states_its_envelope(self, label: str, key: str):
        """The drift 2.62 left behind: the table said 0.71-0.75 after the
        envelope had been corrected to 0.58-0.73."""
        rows = _rows()
        assert label in rows, f"the capability table no longer has a {label!r} row"
        found = BAND.search(rows[label])
        assert found, f"{label} row states no `... x closed form` band"

        low = float(found.group(1))
        high = float(found.group(2)) if found.group(2) else low
        assert (low, high) == pytest.approx(
            TIER_ENVELOPES[key].fraction_of_closed_form, abs=0.005
        ), f"{label}: table says {(low, high)}, code says {TIER_ENVELOPES[key].fraction_of_closed_form}"

    def test_every_band_in_the_table_is_a_real_envelope(self):
        """Catches a stale number in a row this test does not map by name —
        the table states Tier 1's band twice, in two different rows."""
        known = {e.fraction_of_closed_form for e in TIER_ENVELOPES.values()}
        for found in BAND.finditer(_capability_table().replace("*", "")):
            low = float(found.group(1))
            high = float(found.group(2)) if found.group(2) else low
            assert any(
                abs(low - a) < 0.005 and abs(high - b) < 0.005 for a, b in known
            ), f"{(low, high)} of closed form matches no envelope in TIER_ENVELOPES"

    def test_the_superseded_band_is_gone_from_the_live_table(self):
        """Guards the guard: if 0.71-0.75 could still sit in the table without
        failing anything, none of the above is doing its job."""
        assert "0.71" not in _capability_table()


class TestTheTierOneLimitsMatchTheirConstants:
    def test_the_stiffness_ceiling_is_the_one_the_solver_refuses_at(self):
        """`E <~ 1 MPa` in the table against TIER1_STIFFNESS_CEILING."""
        row = _rows()["Tier 1 (XPBD)"]
        assert "1 MPa" in row
        assert TIER1_STIFFNESS_CEILING == 1.0e6

    def test_the_poisson_cap_is_the_shared_default(self):
        row = _rows()["Tier 1 (XPBD)"]
        found = re.search(r"capped (\d\.\d+)", row)
        assert found, "the Tier 1 row no longer states its Poisson cap"
        assert float(found.group(1)) == DEFAULT_POISSON


class TestTheTableIsScopedToLiveClaims:
    def test_the_session_log_is_not_part_of_it(self):
        """2.62's own entry quotes the superseded 0.71-0.75 while explaining
        why it was wrong. That is history and must stay readable."""
        table = _capability_table()
        assert "### 2." not in table
        assert "0.71" in ROADMAP.read_text(encoding="utf-8"), (
            "the historical record of the corrected band was deleted, not kept"
        )

    def test_the_table_still_covers_every_tier_the_report_can_build(self):
        """A tier added to TIER_ENVELOPES with no row here would ship with no
        stated envelope in the document that promises one."""
        solver_tiers = {k for k in TIER_ENVELOPES if k != "geometry"}
        assert set(ROWS.values()) == solver_tiers
