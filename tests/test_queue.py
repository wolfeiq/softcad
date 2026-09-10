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
import subprocess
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

    def test_save_replaces_rather_than_truncates(self, queue):
        """`os.replace` is atomic on Windows and POSIX alike, so a crash
        mid-save leaves the previous file intact rather than an empty one."""
        _run(queue, "add", "one", "--why", "x")
        before = queue.QUEUE.read_text(encoding="utf-8")
        _run(queue, "add", "two", "--why", "y")
        after = queue.QUEUE.read_text(encoding="utf-8")
        assert json.loads(before)["tasks"]
        assert len(json.loads(after)["tasks"]) == 2


class TestTheLoopProtocolIsCommitted:
    """`LOOP.md` is what the hourly nudge executes. If the nudge carried the
    protocol in its own prompt it could drift silently between firings; this
    keeps it reviewable and identical every time."""

    def test_the_protocol_exists_and_names_its_gates(self):
        text = (ROOT / ".claude" / "LOOP.md").read_text(encoding="utf-8")
        assert "git push origin main" in text
        assert "over the wire" in text
        assert "confirmed to fail without its fix" in text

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
