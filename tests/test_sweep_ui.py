"""The sweep panel's vocabulary must match the server's registries.

The UI names analysis kinds and response scalars as string literals; the
server resolves them through dicts and refuses anything it does not know.
Nothing checks the two agree, so a rename ships cleanly and fails when a user
presses the button — this project's failure mode moved across a language
boundary, which `test_tree.py` already guards for node types.
"""

import re
import subprocess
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
    kinds = set(re.findall(r"runAnalysis\('([a-z_]+)'", STORE.read_text(encoding="utf-8")))
    assert kinds, "no analysis kind found in the store adapters"
    # The swimmer panel calls the same generic action using its declared
    # options rather than a dedicated adapter method for each kind.
    swimmer = (FRONTEND / "swimmerAnalysis.ts").read_text(encoding="utf-8")
    swimmer_kinds = set(re.findall(r"kind: '([a-z_]+)'", swimmer))
    assert swimmer_kinds, "no analysis kind found in the swimmer controls"
    kinds |= swimmer_kinds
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
    assert "unqualified estimate" in text, "no rejection path for an uncertifiable sweep"
    # the headline element must be inside the certifiable arm only
    certifiable_arm, rejected = text.split("analysis.certifiable ? (")[1].split(") : (", 1)
    rejected_arm = rejected.split("</>")[0]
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


class TestTheTierDiffViewIsBoundToTheStore:
    """A5's second half. The rendering cannot be checked -- no browser driver,
    no frontend test runner -- so what is bound here is everything the drawing
    depends on: that the viewport reads the retained pair, that it routes to the
    side-by-side, and that the decisions live where `npm run check` executes
    them.

    This is not end-to-end coverage of the feature and does not pretend to be.
    """

    def _viewport(self) -> str:
        return (FRONTEND / "components" / "Viewport.tsx").read_text(encoding="utf-8")

    def test_the_viewport_reads_the_retained_baseline(self):
        """`baselineSolve` is the store slot A5's first half added. If the
        viewport never reads it, the second half is not wired to the first."""
        source = self._viewport()
        assert "s.baselineSolve" in source
        assert "TierDiffView" in source

    def test_the_diff_is_gated_on_shouldDrawDiff(self):
        """Not on `baselineSolve` being truthy. A repeated QUALITY is the same
        answer twice, and drawing it side by side invites the reader to find a
        difference that is not there.

        QUALITY RATHER THAN TIER, which this docstring said until #57 while the
        code said quality. `preview` and `accurate` are both Tier 1 and differ
        by (16 substeps, 12 iterations) against (32, 25) — comparing them is the
        case A5 exists
        for, and refusing it would blank a view that draws correctly."""
        source = self._viewport()
        assert "shouldDrawDiff(baselineSolve, solve)" in source
        assert source.index("shouldDrawDiff(baselineSolve") < source.index("<SolvedView />")

    def test_the_legend_names_the_scale_the_viewport_draws_against(self):
        """The #54 defect lived at this call site, not inside `tierDiff.ts`.

        `legendScale` is checkable from `npm run check` and was checked there,
        but the bug was never in a function -- it was that the component asked
        the wrong question. Reverting this one expression to
        `solve.maxDisplacement` leaves all 26 frontend checks green and `tsc`
        clean, because nothing in the check tier constructs the component. So
        the assertion that the fix is wired has to be made against the source,
        the way `test_the_diff_is_gated_on_shouldDrawDiff` already does for the
        viewport one file over.

        Reading `solve.maxDisplacement` for the ramp endpoint is the bug: the
        viewport colours against `max(baseline, current)` whenever a retained
        tier is beside the current one, so that expression labelled the top of
        the ramp 4.82 mm above a colour meaning 11.40.
        """
        source = (FRONTEND / "components" / "StiffnessLegend.tsx").read_text(encoding="utf-8")
        assert "legendScale(baselineSolve, solve)" in source, (
            "the legend must ask for the shared scale, not re-derive one")
        # The rendered expression, not any mention of it: the comment above that
        # line explains the defect and names `solve.maxDisplacement` doing so.
        assert "{solve.maxDisplacement.toFixed(2)}" not in source, (
            "the ramp endpoint is back to the current solve's own peak")
        # and it must gate on the same predicate the viewport switches on, so a
        # correction to that predicate reaches both -- #57 is open against it
        module = (FRONTEND / "tierDiff.ts").read_text(encoding="utf-8")
        legend = module[module.index("export function legendScale"):]
        assert "shouldDrawDiff(" in legend, (
            "legendScale must gate on shouldDrawDiff, not re-derive the condition")

    def test_the_layout_logic_is_not_inside_the_component(self):
        """The frontend has no test runner, so logic left inside a component
        is reachable only by `tsc`, while `npm run check` can execute a module
        node can load. `tierDiff.ts`'s own header states exactly what that
        requires and what it does not; this docstring does not restate it,
        because paraphrasing that rule here is how a disproved version of it
        survived four corrections.

        The no-imports assertion below is STRICTER than runnability needs. It is
        kept for its own reason: the layout logic stays pure arithmetic with no
        renderer and no store, so a check can call it without standing anything
        up. Breaking it does not necessarily break `npm run check`; it does move
        the logic back out of reach of a cheap test.
        """
        module = (FRONTEND / "tierDiff.ts").read_text(encoding="utf-8")
        statements = re.findall(r"^\s*import\s", module, re.M)
        assert not statements, (
            f"tierDiff.ts has {len(statements)} import statement(s). Whether "
            "node can still run it depends on what was imported; tierDiff.ts's "
            "own header states the rule and this message does not restate it, "
            "because a restatement here was wrong about type-only imports for "
            "four rounds. Either way the layout logic is meant to stay pure "
            "arithmetic a check can call without standing anything up. Move "
            "whatever needs the import.")
        for symbol in ("diffLayout", "shouldDrawDiff", "rescaleToSharedPeak"):
            assert f"export function {symbol}" in module

    def test_only_this_header_states_the_node_error_codes(self):
        """The rule about what `npm run check` can load is stated in one place.

        Held, not asserted. Every previous attempt to keep one canonical copy
        was a SENTENCE claiming the other sites deferred, and each went stale
        the next time someone wrote a helpful paraphrase -- eight copies, four
        rounds of correction, and two of those rounds each missed a copy.

        One round tried to pin it with a `git grep -l 'tierDiff.ts'` count.
        That cannot work: the sentence quoting the command is itself a match,
        so the number is falsified by being written down. It was also the wrong
        property. Files may NAME the header freely -- that is the pointing this
        rule wants. What must not spread is the MECHANISM, because a second
        statement of it is what drifts from the first.

        So this checks for the node error codes. They are the mechanism's
        fingerprint: a file that names one is explaining the rule rather than
        pointing at it. The codes are assembled from halves here so that this
        test is not itself the copy it forbids.

        It walks every `git ls-files` entry it can decode as UTF-8, not only
        source and documentation, and it guards exactly the codes listed below
        -- a mechanism explained through some other error text would pass.
        """
        codes = ["ERR_" + tail for tail in (
            "UNKNOWN_FILE_EXTENSION",
            "UNSUPPORTED_TYPESCRIPT_SYNTAX",
            "MODULE_NOT_FOUND",
            # Measured for `.json` entries. Added because the guard named three
            # codes while the project had four in play, so a second file could
            # have explained the mechanism through this one and passed.
            "IMPORT_ATTRIBUTE_MISSING",
        )]
        root = Path(__file__).resolve().parents[1]
        listing = subprocess.run(
            ["git", "ls-files"], cwd=root,
            capture_output=True, text=True, check=True)
        assert listing.stdout.strip(), (
            "`git ls-files` succeeded and listed nothing, so this test would "
            "pass without reading a single file. Refusing to report a green "
            "that scanned nothing.")
        # The queue is the loop's record of findings, and a finding about this
        # rule quotes the node error it measured -- as #179 does. That
        # is evidence, not a second explanation for anyone to follow, so it is
        # exempt. Found by this test failing on the very commit that added it.
        exempt = {"frontend/src/tierDiff.ts", ".claude/queue.json"}
        canonical = "frontend/src/tierDiff.ts"
        offenders = {}
        for relative in listing.stdout.split("\n"):
            relative = relative.strip()
            if not relative or relative in exempt:
                continue
            try:
                text = (root / relative).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            found = [code for code in codes if code in text]
            if found:
                offenders[relative] = found
        assert not offenders, (
            f"{len(offenders)} tracked file(s) outside {sorted(exempt)} name a "
            f"node error code: {offenders}. {canonical} is the one place the "
            "strip-types rule is stated. Point at it by name instead of "
            "explaining the mechanism again -- restating it is how a disproved "
            "version of this rule survived four corrections.")

    def test_the_checks_run_in_npm_check(self):
        package = (FRONTEND.parent / "package.json").read_text(encoding="utf-8")
        assert "tierDiff.check.ts" in package, (
            "the checks exist but nothing runs them")

    def test_the_shared_scale_is_used_not_the_stored_normalisation(self):
        """`displacementNormalized` is each surface's OWN peak. Drawing both
        straight from it paints the under-predicting tier exactly like the
        stiffer one and hides the gap the toolbar readout quantifies."""
        source = self._viewport()
        assert "rescaleToSharedPeak" in source
        assert "sharedPeak" in source
