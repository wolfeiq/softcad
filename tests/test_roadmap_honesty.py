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
    # The row predates the envelope: it read "Cosserat, matches analytic
    # cantilever | 1-D only" and stated no band, so nothing bound it to
    # anything. Adding `rod` to TIER_ENVELOPES with solver=True is what forced
    # it here -- which is the binding working in the direction it was built for.
    "Rods": "rod",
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
        known = {e.fraction_of_closed_form for e in TIER_ENVELOPES.values()
                 if e.fraction_of_closed_form is not None}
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
        # Asked of the envelopes rather than by name. This excluded
        # `"geometry"` by name until a second non-solver tier (`"fit"`, for a
        # law fitted to measured data) was added and broke it -- a hardcoded
        # exclusion list breaks again on the next one, and the table is about
        # SOLVER accuracy, so the question is a property of the tier.
        solver_tiers = {k for k, e in TIER_ENVELOPES.items() if e.solver}
        assert set(ROWS.values()) == solver_tiers

    def test_the_non_solver_tiers_say_so(self):
        """`solver=False` is what keeps them out of the capability table. A
        non-solver tier that forgot to say so would demand a row stating its
        accuracy against a closed form it has no solver to be measured against."""
        for key in ("geometry", "fit", "hydrostatic"):
            assert TIER_ENVELOPES[key].solver is False
        assert TIER_ENVELOPES["tier1"].solver is True


# --- the build rubric itself -------------------------------------------------
#
# P6 asked for four rules to be added to "How this gets built" and for the
# assume-and-proceed line above the four open questions to go. It was the only
# item in that instruction set the build loop never applied: PROBLEMS.md A6
# records the loop implementing "every code item it was given -- P0, P3, P4, P5
# and all of Phases A-D -- and skipping the only item that would change how it
# decides what to do next."
#
# Which is the argument for binding it here. Rule 5 of the rubric it belongs to
# says a limit that exists only in a document "gets used past anyway"; a rule
# about how work is chosen is exactly that kind of limit, and it has already
# been dropped once by a process that reported itself green throughout.


def _rubric() -> str:
    text = ROADMAP.read_text(encoding="utf-8")
    marker = "## How this gets built"
    assert marker in text, "ROADMAP.md no longer has a build rubric"
    return text[text.index(marker) :]


@pytest.mark.parametrize(
    "number,phrase",
    [
        (1, "Closed form where one exists"),
        (2, "Invariance where none does"),
        (3, "A second solver"),
        (4, "Change the load and see if the ratio holds"),
        (5, "Write the envelope into the code"),
        (6, "A finding closes when it is written into the code"),
        (7, "Every session leaves one thing a user can do"),
        (8, "When an assumption would reorder the roadmap, stop and ask"),
        (9, "every command in the README must have been run"),
    ],
)
def test_the_build_rubric_carries_all_nine_rules(number: int, phrase: str):
    """Rules 1-5 are checked alongside 6-9 deliberately.

    P6's wording is "keep all five rules, add four". A regression that dropped
    an original rule while keeping the additions would satisfy a test that only
    looked for the new ones, and would be the more damaging direction: 1-5 are
    the rules that caught every real bug in the project.
    """
    rubric = _rubric()
    assert phrase in rubric, f"rule {number} is missing from the build rubric"
    assert f"{number}. **" in rubric, f"rule {number} is not numbered in the rubric"


def test_the_open_questions_are_not_answered_by_assumption():
    """Rule 8 is a deletion as much as an addition.

    The line said "I am proceeding on the stated assumption for each rather
    than blocking", and it is why four questions that reorder the entire
    roadmap went 110 sessions without being asked. Re-adding rule 8 while
    leaving that line in place would put a contradiction in one document and
    leave the loop free to follow whichever half kept it moving.
    """
    text = ROADMAP.read_text(encoding="utf-8")
    heading = "## Product decisions and remaining questions"
    assert heading in text
    section = text[text.index(heading) :][:1200]
    assert "proceeding on the stated assumption" not in section, (
        "the assume-and-proceed line is back; rule 8 says to stop and ask"
    )
    assert "Ask when such a choice" in section, (
        "unresolved choices must still be asked when they affect the work"
    )
    assert "**Target: locomotion or swimmer.**" in section
    assert "**Material data: nothing measured.**" in section
    assert "Assuming: a pneumatic gripper" not in section
