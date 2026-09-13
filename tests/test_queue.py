"""The autonomous loop's work queue.

Tested because it is the loop's only memory. An agent that loses its queue
mid-week does not stop — it starts again from the plan, redoes work already
pushed, and looks from the outside exactly like an agent making progress.

The queue is a script rather than a JSON file the agent edits by hand for the
same reason: hand-edited JSON eventually becomes corrupt JSON, and corrupt state
in an unattended loop is silent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "workqueue.py"


@pytest.fixture()
def queue(tmp_path, monkeypatch):
    """A queue rooted in a temp dir, so tests never touch the real one."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import workqueue as queue_module

    monkeypatch.setattr(queue_module, "QUEUE", tmp_path / "queue.json")
    yield queue_module
    sys.path.remove(str(ROOT / "scripts"))


def _run(queue_module, *argv) -> int:
    return queue_module.main(list(argv))


class TestAuditFindingsOutrankFeatures:
    """The whole point of the auditor loop.

    A defect found in code already pushed is worth more than the next feature,
    and letting features stack on top of an unfixed bug is how a week-long loop
    produces a week of work built on it.
    """

    def test_a_finding_sorts_ahead_of_queued_features(self, queue):
        _run(queue, "add", "feature one", "--why", "planned")
        _run(queue, "add", "feature two", "--why", "planned")
        _run(queue, "audit-finding", "unit error in fill", "--why", "10^9 off",
             "--severity", "high")

        data = queue.load()
        order = queue._sorted_todo(data["tasks"])
        assert order[0]["title"] == "unit error in fill"
        assert order[0]["kind"] == "fix"

    def test_findings_keep_their_own_order(self, queue):
        """Two findings from one audit must not reverse: the auditor reports
        worst-first, and reversing them puts the low-severity one first."""
        _run(queue, "audit-finding", "first", "--why", "a")
        _run(queue, "audit-finding", "second", "--why", "b")
        order = queue._sorted_todo(queue.load()["tasks"])
        assert [t["title"] for t in order] == ["first", "second"]


class TestTheInvariantThatMattersMost:
    def test_two_tasks_cannot_be_in_progress(self, queue):
        """The failure this exists for: the loop resumes one, finishes it, and
        leaves the other appearing active forever — so every later firing
        resumes a task nobody is doing and never touches the queue again."""
        _run(queue, "add", "one", "--why", "x")
        _run(queue, "add", "two", "--why", "y")
        _run(queue, "start", "1")
        with pytest.raises(SystemExit, match="already in progress"):
            _run(queue, "start", "2")

    def test_validate_catches_a_hand_edited_double_active(self, queue):
        """`start` refuses it, but the file is committed and could be edited or
        merged into that state. `validate` runs before the loop acts."""
        _run(queue, "add", "one", "--why", "x")
        _run(queue, "add", "two", "--why", "y")
        data = queue.load()
        for t in data["tasks"]:
            t["status"] = "in_progress"
        queue.save(data)

        problems = queue.validate(queue.load())
        assert any("in_progress" in p for p in problems)

    def test_show_exits_non_zero_on_an_unsound_queue(self, queue, capsys):
        """The loop checks the exit code. A queue that reports problems on
        stdout and exits 0 would be read past."""
        _run(queue, "add", "one", "--why", "x")
        data = queue.load()
        data["tasks"][0]["status"] = "nonsense"
        queue.save(data)
        assert _run(queue, "show") == 1


class TestEveryTaskCarriesItsReason:
    def test_a_task_with_no_why_is_invalid(self, queue):
        """An hour later a different context reads this queue with no memory of
        why anything is on it. A title alone cannot be judged against the plan,
        so `why` is required rather than encouraged."""
        _run(queue, "add", "do the thing", "--why", "because")
        data = queue.load()
        data["tasks"][0]["why"] = "   "
        queue.save(data)
        assert any("`why`" in p for p in queue.validate(queue.load()))

    def test_why_is_required_at_the_command_line(self, queue):
        with pytest.raises(SystemExit):
            _run(queue, "add", "no reason given")


class TestBlockedWorkStaysVisible:
    def test_blocking_records_the_question(self, queue):
        """Rule 8 says park rather than guess when Mary is away. A parked task
        that vanished would be indistinguishable from one that was done."""
        _run(queue, "add", "swap TetGen for fTetWild", "--why", "licence")
        _run(queue, "block", "1", "--why", "needs Mary: buy the WIAS licence "
             "or re-measure every Tier 2 envelope")
        task = queue.load()["tasks"][0]
        assert task["status"] == "blocked"
        assert "WIAS" in task["blocked_why"]

    def test_a_blocked_task_is_not_offered_as_next(self, queue):
        _run(queue, "add", "blocked one", "--why", "x")
        _run(queue, "add", "doable one", "--why", "y")
        _run(queue, "block", "1", "--why", "needs a human")
        order = queue._sorted_todo(queue.load()["tasks"])
        assert [t["title"] for t in order] == ["doable one"]


class TestTheWriteIsAtomic:
    def test_a_corrupt_queue_fails_loudly_rather_than_silently(self, queue):
        """A half-written queue is worse than a stale one: the loop reads this
        at the top of every hour and would act on the fragment."""
        queue.QUEUE.parent.mkdir(parents=True, exist_ok=True)
        queue.QUEUE.write_text('{"version": 1, "tasks": [', encoding="utf-8")
        with pytest.raises(SystemExit, match="not valid JSON"):
            queue.load()

    def test_a_crash_mid_save_leaves_the_previous_file_intact(self, queue, monkeypatch):
        """The property this class is named for, actually exercised.

        The first version of this test added two tasks and asserted both files
        parsed -- which a naive `QUEUE.write_text(json.dumps(data))` passes
        byte for byte, since it is the *interrupted* case that separates
        truncate-in-place from write-then-replace. So the one property being
        claimed was the one property untested, and a refactor away from
        `os.replace` would have landed green.

        Here the write is interrupted for real. Under truncate-in-place the
        queue is now empty or half-written and the loop's only memory is gone;
        under write-then-replace the previous file was never opened.
        """
        _run(queue, "add", "one", "--why", "x")
        original = queue.QUEUE.read_text(encoding="utf-8")

        data = queue.load()
        data["tasks"].append({"id": 2, "seq": 2, "kind": "fix", "title": "two",
                              "why": "y", "status": "todo", "source": "test"})

        def die(*args, **kwargs):
            raise RuntimeError("disk full")

        monkeypatch.setattr(queue.json, "dump", die)
        with pytest.raises(RuntimeError):
            queue.save(data)

        assert queue.QUEUE.read_text(encoding="utf-8") == original, (
            "the previous queue was damaged by a failed write")
        assert json.loads(queue.QUEUE.read_text(encoding="utf-8"))["tasks"]

    def test_a_failed_save_leaves_no_temp_debris(self, queue, monkeypatch):
        """The `except BaseException` cleanup in `save`. Without it every
        failed write leaves a `.tmp` beside the queue, and a week of hourly
        firings turns that into a directory nobody prunes."""
        _run(queue, "add", "one", "--why", "x")

        def die(*args, **kwargs):
            raise RuntimeError("disk full")

        monkeypatch.setattr(queue.json, "dump", die)
        with pytest.raises(RuntimeError):
            queue.save(queue.load())

        assert list(queue.QUEUE.parent.glob("*.tmp")) == []

    def test_the_temp_file_is_written_beside_the_queue(self, queue, monkeypatch):
        """`os.replace` is only atomic within one filesystem, and on Windows it
        raises outright across volumes. Writing the temp file to the system temp
        dir would therefore work on a dev box whose repo happens to sit on C:
        and fail on one where it does not."""
        seen = {}
        real = queue.tempfile.mkstemp

        def spy(*args, **kwargs):
            seen["dir"] = kwargs.get("dir")
            return real(*args, **kwargs)

        monkeypatch.setattr(queue.tempfile, "mkstemp", spy)
        _run(queue, "add", "one", "--why", "x")

        assert seen["dir"] is not None, "mkstemp was called without a dir"
        assert Path(seen["dir"]) == queue.QUEUE.parent

    def test_a_successful_save_is_still_readable(self, queue):
        """The ordinary path, kept so the atomicity work cannot break it."""
        _run(queue, "add", "one", "--why", "x")
        _run(queue, "add", "two", "--why", "y")
        assert len(json.loads(queue.QUEUE.read_text(encoding="utf-8"))["tasks"]) == 2


class TestTheLoopProtocolIsCommitted:
    """`LOOP.md` is what the hourly nudge executes. If the nudge carried the
    protocol in its own prompt it could drift silently between firings; this
    keeps it reviewable and identical every time."""

    def test_the_protocol_exists_and_names_its_gates(self):
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        # NOT "git push": Mary's standing instruction of 2026-09-12 is that the
        # loop commits and never pushes. The protocol has to say so, because an
        # instruction that lives only in a chat message drifts out of the file
        # the nudge actually executes — which is this class's whole premise.
        assert "Never push" in text
        assert "git commit" in text
        assert "over the wire" in text
        assert "confirmed to fail without its fix" in text

    def test_the_protocol_carries_rule_10_and_the_stable_id(self):
        """Both halves of a repair the loop made to its own process.

        A rule that lives only in a tool is a rule the loop never reads: it
        executes LOOP.md, and `churn` is a command nobody runs unless the
        protocol says to. And the id stability is the sort of guarantee that
        gets quietly undone by someone restoring the "cleaner" supersede
        chain, so the reason is pinned here with it.
        """
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        assert "workqueue.py churn" in text, (
            "rule 10 has to name the command, or the step is advice")
        # Rule 11 has to sit BEFORE step 5, or it is the auditor again: a false
        # sentence caught after the commit is already in the log, already in a
        # docstring the next reader trusts, and already the input to the next
        # cycle's reasoning.
        assert "claim-check" in text, "rule 11 has to name the agent"
        assert text.index("claim-check") < text.index(
            "### 5. Commit"), "the claim check must run before the commit"
        assert "keeps the task's id" in text
        assert "triage it again" in text, (
            "the verdict table still tells the loop to triage a NEW task, which "
            "a rewrite no longer creates")

    def test_the_protocol_forbids_the_things_that_broke_this_machine(self):
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        assert "OMP_NUM_THREADS=1" in text
        assert "slow`/`solve` tier" in text or "slow/solve" in text
        assert "force" in text

    def test_the_auditor_is_defined_and_told_not_to_pad(self):
        text = (ROOT / ".claude" / "agents" / "auditor.md").read_text(encoding="utf-8")
        assert "Units" in text
        # an auditor that invents findings costs a cycle per false positive
        assert "[]" in text and "padded" in text

    def test_the_auditor_does_not_run_the_suite(self):
        """Nine minutes per audit, on a machine that must not run two heavy
        Python processes at once. The main loop already gates on it."""
        text = (ROOT / ".claude" / "agents" / "auditor.md").read_text(encoding="utf-8")
        assert "Do not run `pytest`" in text


class TestTheValidatorSurvivesWhatItReports:
    """Every test here comes from an audit of this file's own first version.

    The pattern the auditor found twice: a check that raises a *different*
    error while reporting one, so the fault it exists to surface arrives as a
    traceback instead of a sentence. `load()` had it via `relative_to`; these
    two had it via a dict lookup and a `max` over `None`.
    """

    def test_show_survives_an_unknown_kind(self, queue):
        """The original regression test corrupted `status`, not `kind` -- and
        `_sorted_todo` filters on `status` first, so the corrupt task was
        dropped before the lookup that would have crashed. It passed on the one
        path where it could not fail, which is the exact failure mode the
        auditor is briefed to hunt."""
        _run(queue, "add", "one", "--why", "x")
        data = queue.load()
        data["tasks"][0]["kind"] = "nonsense"
        queue.save(data)

        assert any("unknown kind" in p for p in queue.validate(queue.load()))
        # and `show` must report that rather than dying on it
        assert _run(queue, "show") == 1

    def test_an_unknown_kind_sorts_last_rather_than_crashing(self, queue):
        _run(queue, "add", "known", "--why", "x")
        _run(queue, "add", "broken", "--why", "y")
        data = queue.load()
        data["tasks"][1]["kind"] = "nonsense"
        queue.save(data)
        order = queue._sorted_todo(queue.load()["tasks"])
        assert [t["title"] for t in order] == ["known", "broken"]

    def test_validate_reports_a_missing_id_instead_of_raising(self, queue):
        """`ids` is built with `.get`, so a missing id becomes None and the
        `next_id` comparison compares int to None."""
        _run(queue, "add", "one", "--why", "x")
        data = queue.load()
        del data["tasks"][0]["id"]
        queue.save(data)

        problems = queue.validate(queue.load())
        assert any("integer `id`" in p for p in problems)

    def test_show_survives_a_task_with_no_status(self, queue):
        _run(queue, "add", "one", "--why", "x")
        data = queue.load()
        del data["tasks"][0]["status"]
        queue.save(data)
        assert _run(queue, "show") == 1


class TestTheProtocolClaimsTheTask:
    """The auditor's highest-severity finding: `start` was the only code path
    setting `in_progress`, and the protocol never called it.

    Three mechanisms depend on that status and all three were dead: resume,
    the double-active guard, and the crash marker. A firing killed between
    `git push` and `done` left the task `todo` with its work already pushed, so
    the next firing took the same item and redid it -- verbatim the failure the
    queue exists to prevent.
    """

    def test_the_protocol_starts_a_task_before_working_on_it(self):
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        assert "workqueue.py start" in text
        # and it must come before the gate, not after
        assert text.index("workqueue.py start") < text.index("workqueue.py done")

    def test_the_gate_carries_the_thread_variables(self):
        """The standing constraint says single-threaded always, because this
        laptop has crashed under parallel numeric work. Nothing in the repo
        sets these, so a gate block that omits them runs the nine-minute suite
        multi-threaded before every commit."""
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        gate = text[text.index("### 4. Do the work"):text.index("### 5.")]
        for var in ("OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
                    "MKL_NUM_THREADS=1", "SOLVE_FAILURE_LOG"):
            assert var in gate, f"the pre-commit gate does not set {var}"


class TestTriageCanRetireAStaleTask:
    """A task queued on Monday can stop being right by Thursday.

    Recorded rather than deleted: "we decided not to" and "it never got done"
    are different facts, and only one of them needs revisiting. A silently
    dropped task gets re-added from the plan on the next empty queue and done
    anyway, which defeats the gate entirely.
    """

    def test_a_skipped_task_leaves_the_queue_with_its_reason(self, queue):
        _run(queue, "add", "expose module X", "--why", "Python-only")
        _run(queue, "skip", "1", "--why", "commit abc123 already exposed it",
             "--superseded-by", "abc123")

        task = queue.load()["tasks"][0]
        assert task["status"] == "obsolete"
        assert "abc123" in task["obsolete_why"]
        assert task["superseded_by"] == "abc123"

    def test_a_skipped_task_is_not_offered_as_next(self, queue):
        _run(queue, "add", "stale", "--why", "x")
        _run(queue, "add", "live", "--why", "y")
        _run(queue, "skip", "1", "--why", "already done")
        assert [t["title"] for t in queue._sorted_todo(queue.load()["tasks"])] == ["live"]

    def test_skipping_requires_a_reason(self, queue):
        """Same purpose as `why` on `add`: a week later, a skipped task with no
        explanation is indistinguishable from one dropped by accident."""
        _run(queue, "add", "one", "--why", "x")
        with pytest.raises(SystemExit):
            _run(queue, "skip", "1")

    def test_obsolete_is_a_valid_status(self, queue):
        _run(queue, "add", "one", "--why", "x")
        _run(queue, "skip", "1", "--why", "superseded")
        assert queue.validate(queue.load()) == []

    def test_show_surfaces_skipped_work_rather_than_hiding_it(self, queue, capsys):
        """A queue that quietly drops tasks looks identical to one that
        finished them. Mary needs to see what the loop decided not to do."""
        _run(queue, "add", "one", "--why", "x")
        _run(queue, "skip", "1", "--why", "premise closed by PROBLEMS.md update")
        _run(queue, "show")
        out = capsys.readouterr().out
        assert "SKIPPED BY TRIAGE" in out
        assert "premise closed" in out


class TestTheProtocolGatesOnTriage:
    def test_triage_runs_before_the_task_is_claimed(self):
        """Triage after `start` would leave a claimed, half-owned task if the
        verdict were `skip` — and `start` is what the crash marker keys on."""
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        assert "3a. Ask triage" in text
        assert text.index("3a. Ask triage") < text.index("workqueue.py start")

    def test_every_triage_verdict_has_an_action(self):
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        for verdict in ("proceed", "skip", "rewrite", "block"):
            assert f"`{verdict}`" in text, f"the protocol never says what to do on {verdict}"

    def test_triage_is_defined_and_calibrated_to_proceed(self):
        """A gate that second-guesses every task never builds anything, and
        that failure looks like diligence from outside."""
        text = (ROOT / ".claude" / "agents" / "triage.md").read_text(encoding="utf-8")
        assert "proceed" in text and "default" in text
        assert "not a second planner" in text

    def test_the_protocol_says_a_firing_never_interrupts_work(self):
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        assert "never interrupts work in flight" in text
        assert "do not re-run triage on it" in text


class TestSeverityOrdersFindingsAgainstEachOther:
    """Auditor finding #13, found by the auditor auditing the commit that
    created it.

    `--severity` was a constrained choice, written onto the task, printed back,
    and read by nothing. So a `low` finding filed on Monday sorted ahead of a
    `high` one filed on Tuesday and stayed ahead all week -- the loop would work
    through cosmetic findings while a wrong number waited behind them.
    """

    def test_a_later_high_finding_outranks_an_earlier_low_one(self, queue):
        _run(queue, "audit-finding", "cosmetic", "--why", "a", "--severity", "low")
        _run(queue, "audit-finding", "wrong number", "--why", "b", "--severity", "high")
        order = queue._sorted_todo(queue.load()["tasks"])
        assert [t["title"] for t in order] == ["wrong number", "cosmetic"]

    def test_findings_of_equal_severity_keep_the_auditors_order(self, queue):
        """The property the previous fix established, which must survive this
        one: within a severity the auditor reports worst-first, and insertion
        order is what preserves that."""
        _run(queue, "audit-finding", "first", "--why", "a", "--severity", "high")
        _run(queue, "audit-finding", "second", "--why", "b", "--severity", "high")
        order = queue._sorted_todo(queue.load()["tasks"])
        assert [t["title"] for t in order] == ["first", "second"]

    def test_every_finding_still_outranks_every_feature(self, queue):
        """Severity sorts *within* the fix band, never across it. A `low`
        finding is still a defect in code already pushed, and a feature built
        on top of it is a feature built on a bug."""
        _run(queue, "add", "planned feature", "--why", "from the plan")
        _run(queue, "audit-finding", "cosmetic", "--why", "a", "--severity", "low")
        order = queue._sorted_todo(queue.load()["tasks"])
        assert [t["title"] for t in order] == ["cosmetic", "planned feature"]

    def test_features_keep_their_plan_order_among_themselves(self, queue):
        """Non-findings carry no severity and share the default rank, so `seq`
        decides. Ranking them first would let any feature jump every medium
        finding; ranking them last would bury the plan behind one cosmetic note."""
        for title in ("one", "two", "three"):
            _run(queue, "add", title, "--why", "from the plan")
        order = queue._sorted_todo(queue.load()["tasks"])
        assert [t["title"] for t in order] == ["one", "two", "three"]

    def test_the_default_rank_sits_between_high_and_low(self, queue):
        assert queue.SEVERITY["high"] < queue.DEFAULT_SEVERITY_RANK < queue.SEVERITY["low"]

    def test_an_unknown_severity_does_not_crash_the_sort(self, queue):
        """Same class of bug as the unknown `kind` the last audit found: the
        sort runs before `show` prints what `validate` reported."""
        _run(queue, "audit-finding", "one", "--why", "a")
        data = queue.load()
        data["tasks"][0]["severity"] = "catastrophic"
        queue.save(data)
        assert _run(queue, "show") == 0        # not a validated field, so sound
        assert len(queue._sorted_todo(queue.load()["tasks"])) == 1

    def test_a_finding_records_front_explicitly(self, queue):
        """A task dict whose keys depend on which command created it is the
        kind of difference that later gets relied on by accident."""
        _run(queue, "audit-finding", "one", "--why", "a")
        _run(queue, "add", "two", "--why", "b")
        for task in queue.load()["tasks"]:
            assert "front" in task


class TestBlockedPrintsLast:
    """Auditor finding #14 — and the second time this has been broken.

    A terminal shows the end of its output, so the last block is the one a
    returning human actually reads, and the parked decisions are the only
    output of an unattended week that needs one. LOOP.md tells Mary to read
    that block first.

    Finding #12 fixed the pointer. The very next commit added the obsolete
    section *after* blocked and silently reverted it -- prose in the source
    saying "blocked prints last" is not a guard, so these are.
    """

    def _sections(self, queue, capsys) -> list:
        _run(queue, "show")
        out = capsys.readouterr().out
        order = []
        for line in out.splitlines():
            if line.startswith("NEXT UP"):
                order.append("todo")
            elif line.startswith("SKIPPED BY TRIAGE"):
                order.append("obsolete")
            elif line.startswith("BLOCKED"):
                order.append("blocked")
        return order

    def test_blocked_comes_after_skipped(self, queue, capsys):
        _run(queue, "add", "parked", "--why", "x")
        _run(queue, "add", "stale", "--why", "y")
        _run(queue, "block", "1", "--why", "needs Mary: buy the licence or migrate")
        _run(queue, "skip", "2", "--why", "already done by abc123")

        order = self._sections(queue, capsys)
        assert "blocked" in order and "obsolete" in order
        assert order.index("blocked") > order.index("obsolete")

    def test_blocked_is_the_final_section(self, queue, capsys):
        """Not merely after `obsolete` -- last outright. A third section added
        later would otherwise slide underneath it exactly as this one did."""
        _run(queue, "add", "parked", "--why", "x")
        _run(queue, "add", "stale", "--why", "y")
        _run(queue, "add", "live", "--why", "z")
        _run(queue, "block", "1", "--why", "needs Mary")
        _run(queue, "skip", "2", "--why", "superseded")

        assert self._sections(queue, capsys)[-1] == "blocked"

    def test_the_protocol_still_points_at_the_bottom(self):
        """The pointer and the ordering are two halves of one claim. Fixing
        either alone leaves them disagreeing, which is how this broke."""
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        assert "read the BLOCKED block at the bottom first" in text


class TestRewriteIsLossless:
    """Auditor findings #15 and #16, merged on triage's verdict — one defect at
    one seam, the triage verdict handoff.

    The protocol used to spell `rewrite` as `skip` then `add`. Two writes, and
    `add` carries none of what a finding is made of.
    """

    def _finding(self, queue, title="wrong number", severity="high"):
        _run(queue, "audit-finding", title, "--why", "a unit is off by 10^9",
             "--severity", severity, "--evidence", "fill_report volume in mm^3")
        return queue.load()["tasks"][-1]["id"]

    def test_a_rewrite_carries_severity_evidence_and_source(self, queue):
        """`add` writes none of these: no such flags, and `source` defaults to
        "plan". Since `fix` sorts first, the task triage looks at is usually an
        auditor finding — so the common rewrite destroyed the severity the sort
        depends on and the evidence that justified the finding."""
        old_id = self._finding(queue)
        _run(queue, "rewrite", str(old_id), "corrected title")

        tasks = queue.load()["tasks"]
        assert len(tasks) == 1, "a rewrite revises in place; it adds no task"
        revised = tasks[0]
        assert revised["id"] == old_id, "the id must not move"
        assert revised["title"] == "corrected title"
        assert revised["severity"] == "high"
        assert revised["evidence"] == "fill_report volume in mm^3"
        assert revised["source"] == "auditor"
        assert revised["kind"] == "fix"

    def test_a_rewrite_keeps_its_place_rather_than_jumping_the_queue(self, queue):
        """The old row passed `--front`, which sits ahead of severity in the
        sort key — so a rewritten `low` finding permanently outranked every
        queued `high` one. A rewrite corrects wording, not priority.

        **All three findings share a severity, deliberately.** The first
        version used a `high` and a `low`, so severity at sort-key position 3
        decided the order before `seq` at position 4 was ever consulted —
        replacing the `seq` inheritance with a fresh id left it green, proved
        by mutation. `seq` is the half `cmd_rewrite`'s docstring singles out and
        the half that matters: same-severity findings from one audit keep the
        auditor's worst-first order by `seq` alone.

        The old `assert high` is gone with it. It asserted that a task id was
        truthy — ids start at 1, so it could never fail — while its comment
        claimed it checked the high finding was not displaced.
        """
        self._finding(queue, "first", "high")
        second = self._finding(queue, "second", "high")
        self._finding(queue, "third", "high")

        _run(queue, "rewrite", str(second), "second, reworded")

        order = [t["title"] for t in queue._sorted_todo(queue.load()["tasks"])]
        assert order == ["first", "second, reworded", "third"], (
            f"the rewritten finding did not keep its place: {order}")
        assert queue.load()["tasks"][-1]["front"] is False

    def test_a_rewrite_keeps_the_id_so_references_to_it_do_not_rot(self, queue):
        """The id is the whole point, and it used to move.

        A rewrite retired the task and issued a new id, so every reference to
        it from anywhere else in the queue pointed at an obsolete row — and the
        only way to correct a pointer was another rewrite, which moved the
        pointed-at id again. Measured on the real queue before this changed:
        one chain ran #109 -> #112 -> #116 -> #123 — three rewrites producing
        four ids — and the task filed to fix the rot cited four dead ids
        itself, three of them knowingly.

        Asserted through a SECOND task that points at the first, because that
        is the thing that broke. Checking only that the id is unchanged would
        pass against an implementation that renumbered and then repointed by
        rewriting everyone's prose, which is a different and worse fix.
        """
        target = self._finding(queue, "the thing referred to")
        _run(queue, "add", f"depends on #{target}", "--why", f"blocked behind #{target}")

        _run(queue, "rewrite", str(target), "corrected", "--reason", "named a renamed file")

        tasks = queue.load()["tasks"]
        revised = next(t for t in tasks if t["id"] == target)
        assert revised["status"] == "todo", "a revision is not a retirement"
        assert "superseded_by" not in revised
        assert queue.load()["next_id"] == max(t["id"] for t in tasks) + 1

        pointer = next(t for t in tasks if t["id"] != target)
        cited = int(pointer["title"].split("#")[1])
        assert cited == revised["id"], (
            "the reference from the other task no longer resolves to it")

    def test_a_rewrite_archives_what_the_task_used_to_say(self, queue):
        """Keeping the id must not cost the audit trail the renumbering gave.

        The prior wording and the reason go to `revisions`, in the task itself,
        which is where a reader is already looking — rather than in a retired
        row they have to know to go and find.
        """
        old_id = self._finding(queue)
        _run(queue, "rewrite", str(old_id), "corrected", "--reason", "named a renamed file")
        _run(queue, "rewrite", str(old_id), "corrected twice", "--reason", "and again")

        revisions = queue.load()["tasks"][0]["revisions"]
        assert len(revisions) == 2, "each revision is recorded, not just the last"
        assert revisions[0]["title"] == "wrong number"
        assert "named a renamed file" in revisions[0]["reason"]
        assert revisions[1]["title"] == "corrected"
        assert "and again" in revisions[1]["reason"]

    def test_the_corrected_why_replaces_the_old_one_only_when_given(self, queue):
        old_id = self._finding(queue)
        _run(queue, "rewrite", str(old_id), "t1", "--why", "the real reason")
        assert queue.load()["tasks"][-1]["why"] == "the real reason"

        second = self._finding(queue, "another")
        _run(queue, "rewrite", str(second), "t2")
        assert queue.load()["tasks"][-1]["why"] == "a unit is off by 10^9"

    def test_a_rewrite_is_one_atomic_write(self, queue, monkeypatch):
        """The reason this is a subcommand rather than two.

        **The failure needs the SECOND write to die after the first landed.**
        The first version patched `json.dump` to raise unconditionally, so
        under a two-save `skip`-then-`add` the FIRST write died, nothing was
        written, and both assertions held — it passed against the exact
        implementation it exists to forbid, and merely duplicated
        `test_a_crash_mid_save_leaves_the_previous_file_intact`. Proved by
        mutation: splitting `cmd_rewrite` into two saves left it green.

        So the patch counts instead. A one-write implementation never reaches
        the second call and completes normally; a two-write one retires the
        task and then fails to replace it, leaving it gone from an unattended
        queue with nothing to notice.
        """
        old_id = self._finding(queue)
        real_dump = queue.json.dump
        calls = {"n": 0}

        def die_on_second(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise RuntimeError("disk full")
            return real_dump(*args, **kwargs)

        monkeypatch.setattr(queue.json, "dump", die_on_second)
        _run(queue, "rewrite", str(old_id), "corrected")

        assert calls["n"] == 1, (
            f"rewrite made {calls['n']} writes; it must make exactly one, or a "
            "failure between them retires a task with no replacement")

        tasks = queue.load()["tasks"]
        assert len(tasks) == 1, "a revision adds no row"
        assert tasks[0]["title"] == "corrected"
        assert tasks[0]["status"] == "todo"



class _Args:
    """argparse's Namespace, minus argparse."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Git:
    """Answer the two git calls `churn` makes, differently.

    `git log --since=...` says which commits are inside the window; `git show
    --name-only` says what one touched. A single canned reply for both made the
    window lookup hand back a file path, so every commit fell outside the
    window and the count was always zero. The limit assertion caught that at
    once. What caught nothing was the sibling test below, whose assertion
    indexed `cmd[3]` — `--format=` — rather than the sha, and so would have
    passed whatever `churn` counted.
    """

    def __init__(self, cmd):
        if "log" in cmd:
            # every sha the tests use, so the window never excludes them
            self.stdout = "aaaaaaa bbbbbbb ccccccc feedfeed"
        else:
            self.stdout = "softcad/measure.py"


class TestRule10CountsRepairsNotCommits:
    """`churn` exists so the loop notices that a SITE keeps coming back.

    Rule 7 bounds consecutive fix cycles; nothing bounded consecutive fixes to
    the same file. `fab/mold.py`'s `seat_reachability` was built once and
    repaired three times in under five hours, every repair correct and gated
    and mutation-proved, every one audited into the next defect — while the task
    asking whether the method was wrong sat unclaimed, because a design
    question carries no severity.
    """

    def _done_fix(self, queue, title, commit):
        _run(queue, "audit-finding", title, "--why", "names measure.py",
             "--severity", "medium")
        tid = queue.load()["tasks"][-1]["id"]
        _run(queue, "start", str(tid))
        _run(queue, "done", str(tid), "--commit", commit)
        return tid

    def test_a_feature_touching_a_file_is_not_a_repair_of_it(self, queue, monkeypatch):
        """The unit is repairs, and that is the difference between a signal and
        a false alarm.

        Counting every commit made the first real run demand a design review
        of `softcad/api/ws.py` — 3147 lines, touched by five of the seven
        features that have shipped — and of `tests/test_api.py`, which took
        twenty commits in a week. Neither is a site being fought. A repair is a
        commit that closed at least one `fix` task, which the queue already
        knows because `done --commit` writes the sha; grouped by commit, since
        0f20d1d closed four findings at once.
        """
        seen = []
        monkeypatch.setattr(queue, "_named_paths", lambda text: ["softcad/measure.py"])

        # Two different git calls now: `log --since` answers which commits are
        # recent, `show --name-only` answers what each touched. One fake for
        # both made the window lookup return a path, so nothing counted.
        def fake_run(cmd, **kwargs):
            seen.append(cmd)
            return _Git(cmd)

        import subprocess
        monkeypatch.setattr(subprocess, "run", fake_run)

        _run(queue, "add", "a feature", "--why", "ships something", "--kind", "feature")
        feature = queue.load()["tasks"][-1]["id"]
        _run(queue, "start", str(feature))
        _run(queue, "done", str(feature), "--commit", "feedfeed")

        self._done_fix(queue, "one", "aaaaaaa")
        _run(queue, "add", "next", "--why", "about measure.py")
        target = queue.load()["tasks"][-1]["id"]

        queue.cmd_churn(_Args(id=target))
        # the sha is the LAST argument of `git show --name-only --format= <sha>`;
        # the first version of this assertion indexed position 3, which is
        # `--format=`, so it passed whatever churn counted
        asked = [cmd[-1] for cmd in seen if "show" in cmd]
        assert "aaaaaaa" in asked, "the repair's commit was never examined"
        assert "feedfeed" not in asked, (
            "the feature's commit was counted as a repair")

    def test_the_limit_is_reached_only_on_the_third_repair(self, queue, monkeypatch, capsys):
        monkeypatch.setattr(queue, "_named_paths", lambda text: ["softcad/measure.py"])

        import subprocess
        monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: _Git(cmd))

        _run(queue, "add", "next", "--why", "about measure.py")
        target = queue.load()["tasks"][-1]["id"]

        for n, sha in enumerate(("aaaaaaa", "bbbbbbb"), start=1):
            self._done_fix(queue, f"repair {n}", sha)
            queue.cmd_churn(_Args(id=target))
            assert "REPAIR LIMIT REACHED" not in capsys.readouterr().out, (
                f"the limit fired at {n} repairs; it is {queue.REPAIR_LIMIT}")

        self._done_fix(queue, "repair 3", "ccccccc")
        queue.cmd_churn(_Args(id=target))
        out = capsys.readouterr().out
        assert "REPAIR LIMIT REACHED" in out
        assert "repair 1" in out and "repair 3" in out, (
            "the titles must print: three repairs to one function is a design "
            "smell and three unrelated repairs to a hub file is a Tuesday, and "
            "only a reader can tell those apart")


class TestAParkedQuestionCanBeAnswered:
    """`block` had no inverse, so an answered question had nowhere to go.

    The loop must not guess when an assumption would reorder the roadmap, and
    `block` enforced that — two questions sat parked for days rather than being
    answered by a machine that could not answer them. But nothing recorded the
    reply: `skip` says the work stopped being right when it did not, and
    `rewrite` refuses a blocked task by design, so a parked question could not
    be quietly reworded into an instruction. The answer would have lived in a
    chat message the next session never reads.
    """

    def _parked(self, queue):
        _run(queue, "add", "needs a decision", "--why", "the work")
        tid = queue.load()["tasks"][-1]["id"]
        _run(queue, "block", str(tid), "--why", "buy it or build it?")
        return tid

    def test_the_decision_returns_the_task_to_the_queue(self, queue):
        tid = self._parked(queue)
        _run(queue, "unblock", str(tid), "--decision", "build it", "--on", "2026-09-13")

        task = queue.load()["tasks"][0]
        assert task["status"] == "todo"
        assert task["decision"] == "build it"
        assert task["decided_on"] == "2026-09-13"
        assert "blocked_why" not in task

    def test_the_question_survives_the_answer(self, queue):
        """What was asked is as much of the record as what was decided. A
        builder three cycles later needs the question to understand why the
        task is shaped the way it is."""
        tid = self._parked(queue)
        _run(queue, "unblock", str(tid), "--decision", "build it")

        why = queue.load()["tasks"][0]["why"]
        assert "buy it or build it?" in why, "the question was thrown away"
        assert "build it" in why
        assert "the work" in why, "the original reason was thrown away"

    def test_only_a_parked_question_can_be_answered(self, queue):
        _run(queue, "add", "not parked", "--why", "the work")
        tid = queue.load()["tasks"][-1]["id"]
        with pytest.raises(SystemExit) as exc:
            _run(queue, "unblock", str(tid), "--decision", "whatever")
        assert "not blocked" in str(exc.value)


class TestValidateCatchesAReferenceToNothing:
    def test_a_task_citing_an_id_that_never_existed_is_reported(self, queue):
        """The only reference error a validator can call without reading prose.

        References to OBSOLETE tasks are deliberately NOT flagged: most are
        history rather than pointers — "#101/#102/#103 used this ground truth",
        "#109 is obsolete (-> #112)" — and a check that reported those would
        fire on every run, which is how a check gets switched off.
        """
        _run(queue, "add", "cites nothing", "--why", "blocked behind #4242")
        problems = queue.validate(queue.load())
        assert any("4242" in p for p in problems), problems

    def test_a_reference_to_a_retired_task_is_not_reported(self, queue):
        _run(queue, "add", "first", "--why", "real")
        first = queue.load()["tasks"][-1]["id"]
        _run(queue, "skip", str(first), "--why", "superseded")
        _run(queue, "add", "history", "--why", f"#{first} was retired, and that is the point")
        assert queue.validate(queue.load()) == []


class TestTheHandoffContractIsComplete:
    def test_every_verdict_maps_to_one_command(self):
        """Triage's four verdicts map onto four subcommands, one atomic write
        each, so a verdict cannot half-apply."""
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        table = text[text.index("| verdict | do this |"):text.index("Each verdict is")]
        for verdict, command in (("skip", "workqueue.py skip"),
                                 ("rewrite", "workqueue.py rewrite"),
                                 ("block", "workqueue.py block")):
            assert f"`{verdict}`" in table, f"{verdict} has no row"
            assert command in table, f"{verdict} does not call {command}"

    def test_the_table_pins_all_four_verdicts_not_just_the_prose(self):
        """Auditor finding #17: the previous test asserted only that each
        verdict word appeared *somewhere* in LOOP.md — and `proceed` also
        appears in the calibration paragraph, `skip` in step 2. Deleting the two
        rows that decide whether work happens at all left it green."""
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        table = text[text.index("| verdict | do this |"):text.index("Each verdict is")]
        for verdict in ("proceed", "skip", "rewrite", "block"):
            assert f"| `{verdict}` |" in table, f"{verdict} is not a row in the table"

    def test_the_contract_carries_what_the_rows_consume(self):
        """The other end of the same seam. LOOP.md's rows read
        `blocked_question` and `corrected_why`; if the brief never asks triage
        to produce them, the rows interpolate nothing."""
        brief = (ROOT / ".claude" / "agents" / "triage.md").read_text(encoding="utf-8")
        loop = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        for key in ("blocked_question", "corrected_why", "rewrite_to", "superseded_by"):
            assert key in brief, f"triage.md never defines {key}"
            assert key in loop, f"LOOP.md never consumes {key}"

    def test_the_blocked_question_must_be_answerable(self):
        """`blocked_why` is what Mary reads first on her return. A question she
        cannot answer without reading the code is not a question."""
        # Whitespace-collapsed: these files are hard-wrapped at 80 columns, so
        # asserting on a raw substring pins the line breaks rather than the
        # prose, and any reflow breaks the test for no reason.
        brief = " ".join(
            (ROOT / ".claude" / "agents" / "triage.md")
            .read_text(encoding="utf-8").split())
        assert "state the decision, then each option and what it costs" in brief
        assert '"Needs a human" is not an answer' in brief


class TestTheUsageBlockIsTheHelpText:
    def _usage(self) -> str:
        source = SCRIPT.read_text(encoding="utf-8")
        return source[source.index("Usage:"):source.index(chr(34) * 3,
                                                          source.index("Usage:"))]

    def _registered(self) -> set:
        """Every subcommand `main` actually registers, read from the source.

        Walked rather than listed. The first version iterated a literal
        nine-name tuple, so registering a tenth subcommand and forgetting the
        docstring left it green — finding #18 reappearing under the very test
        written to prevent it. `cadence` was already missing from that tuple
        when this was rewritten.
        """
        import re

        return set(re.findall(r'add_parser\("([\w-]+)"',
                              SCRIPT.read_text(encoding="utf-8")))

    def test_every_registered_subcommand_is_documented(self):
        """The module docstring is `ArgumentParser(description=__doc__)`, so a
        subcommand missing from it does not exist as far as `--help` is
        concerned — and consulting the script is the whole point, since nothing
        is meant to hand-edit the JSON."""
        usage = self._usage()
        registered = self._registered()
        assert len(registered) >= 9, f"the subparser walk found only {registered}"
        for command in sorted(registered):
            assert f"workqueue.py {command}" in usage, (
                f"`{command}` is registered and undocumented")

    def test_the_usage_block_documents_nothing_that_does_not_exist(self):
        """The other direction, which was never checked. A documented command
        that no longer exists sends the loop to run something that errors."""
        import re

        registered = self._registered()
        documented = set(re.findall(r"workqueue\.py ([\w-]+)", self._usage()))
        assert documented <= registered, (
            f"documented but not registered: {sorted(documented - registered)}")


class TestOnlyATodoTaskCanBeRewritten:
    """Auditor finding #21. The first guard covered `done` alone, and each of
    the other three statuses lost something different and silently.

    Not merged with #33 ("no way to release a task claimed by mistake") on
    triage's reasoning: this is a missing precondition on an existing command,
    that is a missing command, and a general legal-transitions table is more
    infrastructure than either earns.
    """

    def test_rewriting_a_blocked_task_would_hide_the_question(self, queue, capsys):
        """The one that matters most. A blocked task is the only output of an
        unattended week that needs a human, and LOOP.md tells Mary it stays
        visible in `show`. Rewriting set the copy to `todo` and dropped
        `blocked_why`, so the question vanished entirely — the obsolete section
        prints `obsolete_why`, not the `blocked_why` left on the old record —
        and the loop would then execute work it had explicitly refused."""
        _run(queue, "add", "swap TetGen for fTetWild", "--why", "licence")
        _run(queue, "block", "1", "--why",
             "TetGen is AGPL. Park it, buy the WIAS licence, or migrate.")

        with pytest.raises(SystemExit, match="is blocked"):
            _run(queue, "rewrite", "1", "reworded")

        # the question is still there afterwards
        _run(queue, "show")
        assert "buy the WIAS licence" in capsys.readouterr().out

    def test_the_blocked_message_names_a_way_to_reword_it(self, queue):
        """"No" is not an instruction at 3am. `block` overwrites `blocked_why`
        on an already-blocked task, so rewording in place is a real option and
        the message says so."""
        _run(queue, "add", "one", "--why", "x")
        _run(queue, "block", "1", "--why", "first phrasing")
        with pytest.raises(SystemExit, match="block 1 --why"):
            _run(queue, "rewrite", "1", "reworded")

        # and that route works
        _run(queue, "block", "1", "--why", "clearer phrasing, with the options")
        task = queue.load()["tasks"][0]
        assert task["status"] == "blocked"
        assert task["blocked_why"] == "clearer phrasing, with the options"

    def test_rewriting_an_obsolete_task_would_destroy_its_skip_reason(self, queue):
        """`obsolete_why` and `superseded_by` are what make a retired task
        distinguishable from one dropped by accident — the reason `cmd_skip`
        requires a reason at all."""
        _run(queue, "add", "one", "--why", "x")
        _run(queue, "skip", "1", "--why", "already done", "--superseded-by", "abc1234")

        with pytest.raises(SystemExit, match="is obsolete"):
            _run(queue, "rewrite", "1", "reworded")

        task = queue.load()["tasks"][0]
        assert task["obsolete_why"] == "already done"
        assert task["superseded_by"] == "abc1234"

    def test_rewriting_the_active_task_would_clear_in_progress(self, queue):
        """`in_progress` is what step 2 resumes and what the crash marker keys
        on. A rewrite left nothing in progress, so a half-finished task became
        invisible as one."""
        _run(queue, "add", "one", "--why", "x")
        _run(queue, "start", "1")

        with pytest.raises(SystemExit, match="is in_progress"):
            _run(queue, "rewrite", "1", "reworded")

        assert queue.load()["tasks"][0]["status"] == "in_progress"

    def test_a_done_task_still_cannot_be_rewritten(self, queue):
        _run(queue, "add", "one", "--why", "x")
        _run(queue, "done", "1")
        with pytest.raises(SystemExit, match="is done"):
            _run(queue, "rewrite", "1", "reworded")

    def test_a_todo_task_still_can_be(self, queue):
        """The guard must not have closed the door it exists to keep open —
        rewriting a queued task on a triage verdict is the whole point."""
        _run(queue, "audit-finding", "wrong number", "--why", "a",
             "--severity", "high", "--evidence", "E")
        _run(queue, "rewrite", "1", "corrected title")
        new = queue.load()["tasks"][-1]
        assert new["title"] == "corrected title"
        assert new["severity"] == "high" and new["evidence"] == "E"


class TestRuleSevenIsEnforced:
    """Rule 7 of the build rubric: "no more than two validation sessions in a
    row". A `fix` is a validation session in everything but name — it ships no
    capability a user did not have before.

    The measurement that forced this: after fourteen cycles, 13 of 14 completed
    tasks were fixes, 16 of 20 queued were auditor findings, none were high
    severity, and all four plan features were untouched. The auditor audits
    every commit including commits that fix its own findings, so without a
    bound the plan starves behind an unbounded stream of medium and low
    findings — the same shape as sessions 88-110, which is the history rule 7
    was written against.
    """

    def _queue_task(self, queue, kind, title) -> int:
        """Add a task and return its id, without completing it.

        Split from `_done` for #91. Adding and completing in one call makes
        completion order identical to insertion order, so no test could express
        the case where they differ — which is exactly the case `cadence` was
        getting wrong, and the reason nothing caught it.
        """
        _run(queue, "add" if kind != "fix" else "audit-finding", title,
             "--why", "x", *(["--kind", kind] if kind != "fix" else []))
        return queue.load()["tasks"][-1]["id"]

    def _complete(self, queue, task_id: int) -> None:
        _run(queue, "start", str(task_id))
        _run(queue, "done", str(task_id))

    def _done(self, queue, kind, title):
        """Add and complete one cycle of `kind`, in that order.

        It built only `fix` and `feature` until #46, which is precisely why the
        chore hole shipped: the predicate tested `kind == "fix"` and no test
        could reach any other non-feature kind to disagree with it.
        """
        self._complete(queue, self._queue_task(queue, kind, title))

    def test_two_fixes_in_a_row_make_a_feature_due(self, queue, capsys):
        _run(queue, "add", "a planned feature", "--why", "from the plan")
        self._done(queue, "fix", "first fix")
        self._done(queue, "fix", "second fix")

        _run(queue, "cadence")
        out = capsys.readouterr().out
        assert "FEATURE DUE" in out
        assert "a planned feature" in out

    def test_a_feature_in_the_last_two_resets_the_streak(self, queue, capsys):
        _run(queue, "add", "a planned feature", "--why", "from the plan")
        self._done(queue, "fix", "a fix")
        self._done(queue, "feature", "something shipped")

        _run(queue, "cadence")
        assert "FEATURE DUE" not in capsys.readouterr().out

    def test_a_chore_counts_toward_the_streak(self, queue, capsys):
        """Auditor finding #46, and the hole this class's own helper hid.

        `_done` above only ever built `fix` and `feature`, so no test could
        reach the `chore` path and the predicate's `kind == "fix"` looked
        right. Rule 7 is about validation sessions — cycles that ship no
        capability a user did not have before — and a chore is one. Alternating
        fix/chore/fix/chore shipped nothing and never triggered.

        Not hypothetical when this was written: the only non-fix in the queue
        was one chore, and this task was a fix, so executing them in either
        order manufactured exactly this pair.

        Asserted on the printed verdict rather than on the `streak` boolean or
        on `recent`, because that string is what LOOP.md step 3 reads to choose
        the next task. It is the decision, not the payload.
        """
        _run(queue, "add", "a planned feature", "--why", "from the plan")
        self._done(queue, "fix", "a fix")
        self._done(queue, "chore", "tidying that ships nothing")

        _run(queue, "cadence")
        out = capsys.readouterr().out
        assert "FEATURE DUE" in out, (
            "a fix and a chore ship no new capability between them, which is "
            "the whole of what rule 7 bounds")
        assert "a planned feature" in out

    def test_a_question_counts_toward_the_streak(self, queue, capsys):
        """The other non-feature kind. Parking a decision is not shipping
        one."""
        _run(queue, "add", "a planned feature", "--why", "from the plan")
        self._done(queue, "chore", "tidying")
        self._done(queue, "question", "something parked")

        _run(queue, "cadence")
        assert "FEATURE DUE" in capsys.readouterr().out

    def test_the_streak_message_names_what_the_cycles_actually_were(self, queue, capsys):
        """The message said "the last 2 cycles were both fixes" regardless of
        what they were, which is how a chore-shaped streak read as a fix-shaped
        one to anybody reading the output."""
        _run(queue, "add", "a planned feature", "--why", "from the plan")
        self._done(queue, "fix", "a fix")
        self._done(queue, "chore", "a chore")

        _run(queue, "cadence")
        out = capsys.readouterr().out
        assert "shipped no new capability" in out
        assert "fix and chore" in out, (
            f"the verdict must name the kinds it counted, got: {out!r}")

    def test_the_streak_reads_completion_order_not_id_order(self, queue, capsys):
        """#91, and it mirrors the live failure exactly.

        `cadence` sliced `done[-2:]` out of the task list, which is INSERTION
        order. A feature holding a higher id than two fixes but completed
        BEFORE them sorted last and made the streak look broken, so the tool
        reported "Cadence is fine" while the two most recent cycles had shipped
        nothing. Measured on the real queue before the fix: it named #84 and
        #86 as the last two while #39 and #46 had both been completed after
        them.

        Rule 7 failing in this direction is the expensive one — the streak
        silently never fires and the plan starves behind findings, which is the
        history rule 7 was written against.
        """
        _run(queue, "add", "a planned feature", "--why", "from the plan")
        first = self._queue_task(queue, "fix", "first fix")
        second = self._queue_task(queue, "fix", "second fix")
        later_feature = self._queue_task(queue, "feature", "shipped earlier")

        # completed out of id order: the feature first, the two fixes after
        self._complete(queue, later_feature)
        self._complete(queue, first)
        self._complete(queue, second)

        _run(queue, "cadence")
        out = capsys.readouterr().out
        assert "FEATURE DUE" in out, (
            "the two most recent cycles are both fixes; the feature was "
            f"completed before them and only holds a higher id. Got: {out!r}")

    def test_a_feature_completed_last_resets_the_streak_whatever_its_id(
            self, queue, capsys):
        """The mirror: a feature completed last must reset the streak whatever
        its id.

        The first version of this docstring claimed it existed because
        reversing the comparator would otherwise satisfy the test above. That
        is false and was never checked — the test above completes a feature
        FIRST, so its two oldest completions are a feature and a fix, and a
        reversed sort fails it on its own. Measured across four comparators:
        reversed, by-id and no-sort each fail the test above.

        What this actually pins is the other direction of the same rule, from
        an independent fixture: the id ordering here is the reverse of the one
        above, so a fix that happened to work only for ids ascending with
        completion cannot satisfy both.
        """
        _run(queue, "add", "another planned feature", "--why", "from the plan")
        early_feature = self._queue_task(queue, "feature", "lowest id")
        first = self._queue_task(queue, "fix", "a fix")
        second = self._queue_task(queue, "fix", "another fix")

        # the feature holds the LOWEST id and is completed LAST
        self._complete(queue, first)
        self._complete(queue, second)
        self._complete(queue, early_feature)

        _run(queue, "cadence")
        out = capsys.readouterr().out
        assert "FEATURE DUE" not in out, (
            f"a feature was the most recent cycle, so nothing is due: {out!r}")

    def test_completing_a_done_task_again_is_refused(self, queue, capsys):
        """Before `done_seq`, repeating `done` was inert. After it, it would
        re-stamp the counter and move an old completion to the head of the
        record — #91's defect from one repeated command.

        Measured before the guard: completing a feature, then two fixes, then
        re-running `done` on the feature made cadence report it as the most
        recent cycle and print "Cadence is fine" where FEATURE DUE was due.
        """
        _run(queue, "add", "a planned feature", "--why", "from the plan")
        feature = self._queue_task(queue, "feature", "shipped first")
        first = self._queue_task(queue, "fix", "a fix")
        second = self._queue_task(queue, "fix", "another fix")
        for task_id in (feature, first, second):
            self._complete(queue, task_id)

        _run(queue, "cadence")
        assert "FEATURE DUE" in capsys.readouterr().out

        rc = _run(queue, "done", str(feature))
        assert rc == 1
        assert "already done" in capsys.readouterr().out

        _run(queue, "cadence")
        assert "FEATURE DUE" in capsys.readouterr().out, (
            "re-running `done` moved an old completion to the head and "
            "suppressed the streak")

    def test_a_done_task_without_a_completion_order_is_unsound(self, queue):
        """`cadence` sorts by `done_seq` and a missing one reads as the OLDEST
        completion, so the most recent cycle drops out of the window — #91's
        suppression arriving by a different route. It is a queue problem, not a
        cosmetic gap."""
        import workqueue

        self._done(queue, "fix", "a fix")
        data = queue.load()
        done = next(t for t in data["tasks"] if t.get("status") == "done")
        del done["done_seq"]
        assert workqueue.validate(data), (
            "a completion with no order must be reported by validate")
        assert any("completion order" in p for p in workqueue.validate(data))

    def test_a_high_finding_outranks_the_cadence_rule(self, queue, capsys):
        """A wrong number a user would act on is worth more than shipping on
        schedule. The bound exists to stop LOW and MEDIUM findings starving the
        plan, not to let a real defect wait."""
        _run(queue, "add", "a planned feature", "--why", "from the plan")
        self._done(queue, "fix", "first fix")
        self._done(queue, "fix", "second fix")
        _run(queue, "audit-finding", "a wrong number", "--why", "y",
             "--severity", "high")

        _run(queue, "cadence")
        out = capsys.readouterr().out
        assert "HIGH finding is open" in out
        assert "FEATURE DUE" not in out

    def test_cadence_says_so_when_no_feature_is_queued(self, queue, capsys):
        self._done(queue, "fix", "first fix")
        self._done(queue, "fix", "second fix")
        _run(queue, "cadence")
        out = capsys.readouterr().out
        assert "FEATURE DUE" in out
        assert "no feature queued" in out

    def test_the_protocol_tells_the_loop_to_check_cadence(self):
        """The tool is useless if the protocol never runs it, and the loop
        cannot see its own history without being told to look."""
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        assert "workqueue.py cadence" in text
        # and it must be checked BEFORE picking up a fix, not after
        assert text.index("workqueue.py cadence") < text.index("### 3b.")

    def test_the_bound_is_stated_where_it_is_enforced(self):
        """Named for what it counts, not for one of the kinds it counts.

        `MAX_CONSECUTIVE_FIXES` was part of the bug's wording: the name said
        fixes, the predicate tested fixes, and a chore slipped through both.
        A constant that names the wrong set is a comment that lies in the one
        place a reader cannot skip.
        """
        from softcad import report  # noqa: F401  (import sanity, not the point)
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import workqueue
        assert workqueue.MAX_CONSECUTIVE_NON_FEATURES == 2
        assert not hasattr(workqueue, "MAX_CONSECUTIVE_FIXES"), (
            "the old name counted one kind and the predicate now counts all "
            "non-features; leaving it is a second source of truth")
        sys.path.remove(str(ROOT / "scripts"))
