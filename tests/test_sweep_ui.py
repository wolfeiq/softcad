"""The sweep panel's vocabulary must match the server's registries.

The UI names analysis kinds and response scalars as string literals; the
server resolves them through dicts and refuses anything it does not know.
Nothing checks the two agree, so a rename ships cleanly and fails when a user
presses the button — this project's failure mode moved across a language
boundary, which `test_tree.py` already guards for node types.
"""

import re
from pathlib import Path

import pytest

from softcad.api.ws import ANALYSIS_KINDS
from softcad.sim.harness import RESPONSES

FRONTEND = Path(__file__).resolve().parents[1] / "frontend" / "src"
PANEL = FRONTEND / "components" / "SweepPanel.tsx"
STORE = FRONTEND / "store.ts"


def _requires_frontend():
    if not PANEL.exists():
        pytest.skip("frontend not present")


def test_every_response_the_panel_offers_exists_in_the_registry():
    """A response name not in `RESPONSES` is refused server-side."""
    _requires_frontend()
    text = PANEL.read_text(encoding="utf-8")
    block = text.split("const RESPONSES = [")[1].split("]")[0]
    offered = set(re.findall(r"key: '([a-z_]+)'", block))

    assert offered, "the parse found no responses — the test is broken, not the code"
    unknown = sorted(offered - set(RESPONSES))
    assert not unknown, f"panel offers responses the harness does not define: {unknown}"


def test_the_analysis_kind_the_store_requests_is_one_the_server_knows():
    _requires_frontend()
    kinds = set(re.findall(r"kind: '([a-z_]+)'", STORE.read_text(encoding="utf-8")))
    assert kinds, "no analysis kind found in the store"
    unknown = sorted(kinds - set(ANALYSIS_KINDS))
    assert not unknown, f"store requests unknown analysis kinds: {unknown}"


def test_the_panel_refuses_to_present_an_uncertifiable_sweep_as_an_answer():
    """The one behaviour this panel exists to get right.

    `certifiable` is false when the trend does not clear the sweep's own
    discretisation noise. Rendering that as an exponent with a caveat beside
    it is precisely the presentation `report.py` was built to prevent — the
    caveat is read once and the number is what gets screenshotted.
    """
    _requires_frontend()
    text = PANEL.read_text(encoding="utf-8")

    assert "analysis.certifiable" in text, "the panel does not branch on certifiable"
    # both arms must exist: a result path and a rejection path
    assert "not a result" in text, "no rejection path for an uncertifiable sweep"
    # the headline element must be inside the certifiable arm only
    certifiable_arm = text.split("analysis.certifiable ? (")[1].split(") : (")[0]
    rejected_arm = text.split(") : (")[1].split("</>")[0]
    assert "sweep-exponent" in certifiable_arm
    assert "sweep-exponent" not in rejected_arm, (
        "the uncertifiable arm renders the exponent as a headline"
    )


def test_the_panel_never_constructs_a_quantity_itself():
    """Every number shown comes from a server-built `Quantity`.

    Constructing one is what enforces "no number without a basis"; a client
    that assembled its own could choose the flattering `trustworthy` flag.
    So the panel may read `rendered`, `mark` and `basis` — and must not
    compute a displayed value from `value` itself.
    """
    _requires_frontend()
    text = PANEL.read_text(encoding="utf-8")
    assert "exponent?.rendered" in text, "the panel should render the server's string"
    assert "trustworthy:" not in text, "the panel appears to build a quantity"
    # no arithmetic on the reported value — formatting it locally would drop
    # the uncertainty the server already attached
    assert not re.search(r"exponent\?\.value\s*[.*+/-]", text)


def test_both_resolution_traces_are_drawn():
    """The gap between them is the noise floor, so it has to be visible.

    Collapsing it into the `certifiable` boolean would hide *why* a sweep was
    rejected, which is the part a user can act on — widen the range, or
    refine the mesh.
    """
    _requires_frontend()
    text = PANEL.read_text(encoding="utf-8")
    assert "analysis.series" in text
    assert "strokeDasharray" in text, "the two traces are not visually distinguished"


def test_the_panel_reports_real_per_solve_progress():
    """`parameter_sweep` now takes a callback, so the bar advances.

    It previously sat at 0 until the sweep finished, and the panel said so —
    honest, but a bar frozen for minutes is indistinguishable from a hang. The
    admission is gone because the limitation is.
    """
    _requires_frontend()
    text = PANEL.read_text(encoding="utf-8")
    assert "no per-solve progress" not in text, (
        "the panel still admits a limitation that has been fixed"
    )
    assert "progress.done" in text and "progress.total" in text


class TestScreenAndReportDrawTheSameThing:
    """The panel's on-screen trace and the exported figure show one
    measurement. If they disagree about how to draw it, one of them is lying
    to whoever read the other — and the caption under the on-screen trace
    makes the same claim the report's figure does.
    """

    def _panel(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        return (root / "frontend" / "src" / "components"
                / "SweepPanel.tsx").read_text(encoding="utf-8")

    def test_the_on_screen_trace_shares_one_scale_across_both_series(self):
        """Per-series normalisation draws the noise floor as zero."""
        source = self._panel()
        assert "series.flatMap((s) => s.ys)" in source, (
            "the trace no longer takes its range from both series; each would "
            "be scaled to its own and the two would coincide whatever their "
            "disagreement"
        )

    def test_the_on_screen_trace_is_log_log(self):
        source = self._panel()
        assert "Math.log10" in source, (
            "the on-screen trace is linear while the exported figure is "
            "log-log; the same 2% disagreement would be drawn two different "
            "shapes in the two places"
        )
        assert "logged" in source and "v > 0" in source, (
            "a log axis needs a non-positive fallback"
        )

    def test_the_caption_says_which_space_it_is_drawn_in(self):
        assert "log-log" in self._panel()
