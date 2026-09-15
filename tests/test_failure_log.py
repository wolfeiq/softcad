"""The failure log's lines have to say which run wrote them.

WHY THIS FILE EXISTS. `SOLVE_FAILURE_LOG` is the one mechanism that survives a
killed gate: `conftest.py` appends a failing test's id the instant it fails,
because pytest writes its own summary only at session end. The file is opened
append-only and nothing truncates it, so before #59 every line looked alike and
a reader after a kill could not tell this run's failures from last week's.

That was not a worry. The log held two lines from the previous evening naming
tests that passed the next morning, and the next killed gate would have
presented them as fresh regressions in green tests.

THE OBVIOUS FIX IS THE WRONG ONE, and one of the tests below exists to pin why.
Truncating at session start would fire ONCE PER CHUNK -- the gate runs the suite
in N separate pytest invocations sharing one log -- and leave only the last
chunk's failures, destroying evidence that today is merely ambiguous.
"""

import datetime
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import FAILURE_LOG_VAR, pytest_runtest_logreport

#: THE REAL HOOK, IMPORTED, NOT A COPY. `pytester` would have been the obvious
#: way to drive this, and it is the wrong one: it builds its own rootdir, so a
#: `makeconftest` version would prove a property of a COPY of the hook while
#: the shipped one went untested. That is the defect #255 was filed for, one
#: level down. `tests/test_ci_workflow.py` imports `shard_index` the same way.
REAL_HOOK = pytest_runtest_logreport


def _failure(nodeid="tests/test_thing.py::test_it", when="call"):
    """The minimum a `TestReport` needs to be for this hook."""
    return SimpleNamespace(failed=True, when=when, nodeid=nodeid)


class TestTheLineIdentifiesItsRun:

    def test_a_failure_line_carries_a_timestamp_and_a_pid(
            self, tmp_path, monkeypatch):
        log = tmp_path / "failures.tsv"
        monkeypatch.setenv(FAILURE_LOG_VAR, str(log))
        REAL_HOOK(_failure())

        line = log.read_text(encoding="utf-8").strip()
        fields = line.split("\t")
        assert len(fields) == 4, f"expected iso/pid/when/nodeid, got {fields}"
        stamp, pid, when, nodeid = fields
        # Parses as a real timestamp rather than merely being non-empty.
        datetime.datetime.fromisoformat(stamp)
        assert int(pid) == os.getpid()
        assert when == "call"
        assert nodeid == "tests/test_thing.py::test_it"

    def test_the_nodeid_stays_last_so_solve_tier_still_reads_it(
            self, tmp_path, monkeypatch):
        """`scripts/solve_tier.py` takes `line.split("\\t")[-1]`.

        Any new field has to go at the FRONT or that reader silently starts
        returning a timestamp where a test id belongs. Pinned here rather than
        left to a comment, because the two files are edited years apart.
        """
        log = tmp_path / "failures.tsv"
        monkeypatch.setenv(FAILURE_LOG_VAR, str(log))
        REAL_HOOK(_failure(nodeid="tests/test_x.py::test_y"))

        line = log.read_text(encoding="utf-8").strip()
        assert line.split("\t")[-1].strip() == "tests/test_x.py::test_y"

    def test_two_runs_are_distinguishable_in_one_file(
            self, tmp_path, monkeypatch):
        """THE WHOLE POINT, and the thing that was false before #59.

        Two appends to one log, as a killed gate and the run before it would
        leave. A reader has to be able to separate them.
        """
        log = tmp_path / "failures.tsv"
        monkeypatch.setenv(FAILURE_LOG_VAR, str(log))
        REAL_HOOK(_failure(nodeid="tests/test_old.py::test_stale"))
        REAL_HOOK(_failure(nodeid="tests/test_new.py::test_fresh"))

        lines = log.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        # Same process here, so the pid matches -- what matters is that the
        # identifying prefix EXISTS on every line rather than on the first.
        for line in lines:
            stamp, pid, _when, _nodeid = line.split("\t")
            datetime.datetime.fromisoformat(stamp)
            assert int(pid) == os.getpid()

    def test_a_passing_report_writes_nothing(self, tmp_path, monkeypatch):
        log = tmp_path / "failures.tsv"
        monkeypatch.setenv(FAILURE_LOG_VAR, str(log))
        REAL_HOOK(SimpleNamespace(failed=False, when="call", nodeid="x::y"))
        assert not log.exists()

    def test_no_env_var_is_not_an_error(self, tmp_path, monkeypatch):
        """The normal case: nobody set it, and the hook stays out of the way."""
        monkeypatch.delenv(FAILURE_LOG_VAR, raising=False)
        REAL_HOOK(_failure())  # must not raise

    def test_the_hook_itself_does_not_truncate(self, tmp_path, monkeypatch):
        """Opening in append mode rather than write mode, pinned.

        NARROWER THAN IT FIRST READ. An earlier version of this docstring
        claimed it also covered "a session-start hook beside it". It does not
        and cannot: this calls the hook directly inside the already-started
        parent session, so a `pytest_sessionstart` truncate never runs at all.
        Rule 11 measured that -- adding a real session-start truncate to
        `conftest.py` left all seven tests in this file green. The test that
        covers it is `test_a_session_start_truncate_would_be_caught` below, and
        it has to be a subprocess for the same reason.
        """
        log = tmp_path / "failures.tsv"
        log.write_text("2026-01-01T00:00:00\t999\tcall\ttests/test_a.py::test_a\n",
                       encoding="utf-8")
        monkeypatch.setenv(FAILURE_LOG_VAR, str(log))
        REAL_HOOK(_failure(nodeid="tests/test_b.py::test_b"))

        lines = log.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2, "the earlier run's line was destroyed"
        assert lines[0].endswith("tests/test_a.py::test_a")


class TestTruncationIsNotTheFix:
    """The decision this change exists to defend, tested where it can be.

    The gate runs the suite as N separate pytest processes SHARING one log
    file. A truncate at session start therefore fires once per chunk, and chunk
    N erases chunks 1..N-1 -- so a killed gate would report only its last
    slice, which is strictly worse than the ambiguity this commit fixes.

    THIS MUST BE A SUBPROCESS TEST. Rule 11 caught the earlier attempt: an
    in-process test that calls the hook directly cannot see a
    `pytest_sessionstart` hook, because the session is already started. A real
    truncate added to `conftest.py` passed every in-process test in this file.
    The only way to test a session-start behaviour is to start a session.

    AND THE LOG MUST ALREADY HAVE CONTENT, which is the other half of what the
    earlier attempt missed: the wiring test below starts from a log that does
    not exist, so truncating it at session start is a no-op there. A chunk of a
    real gate starts with the PREVIOUS chunks' lines already in the file, and
    that is the state this recreates.
    """

    def test_a_session_start_truncate_would_be_caught(self, tmp_path):
        """An earlier chunk's line must survive a later chunk's session."""
        target = Path(__file__).parent / "_truncate_probe.py"
        log = tmp_path / "shared.tsv"
        earlier = "2026-01-01T00:00:00\t111\tcall\ttests/test_chunk1.py::test_a\n"
        log.write_text(earlier, encoding="utf-8")
        target.write_text(
            "def test_deliberate_failure():\n"
            "    assert False, 'this failure is the fixture'\n",
            encoding="utf-8")
        env = dict(os.environ)
        env[FAILURE_LOG_VAR] = str(log)
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        try:
            subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(target),
                 "-p", "no:cacheprovider"],
                cwd=str(Path(__file__).parent.parent), env=env,
                capture_output=True, text=True, timeout=300)
        finally:
            target.unlink(missing_ok=True)

        lines = log.read_text(encoding="utf-8").strip().splitlines()
        assert lines, "the log was emptied -- something truncated it"
        assert lines[0].endswith("tests/test_chunk1.py::test_a"), (
            "an earlier chunk's line did not survive a later chunk's session: "
            "a gate killed mid-run would report only its last slice")
        assert len(lines) == 2, f"expected the old line and one new one: {lines}"


class TestTheHookIsActuallyWired:
    """Driving the function proves the function. This proves the WIRING.

    A test that imports the hook and calls it would keep passing if the hook
    were renamed, moved out of `conftest.py`, or shadowed -- pytest would stop
    calling it and nothing here would notice. So one test runs a real pytest
    process against a real failing test file and reads the log it leaves.

    The file has to live under `tests/` so that `tests/conftest.py` is the
    conftest pytest loads: a temp file in `tmp_path` gets a different rootdir
    and the hook never registers at all.
    """

    def test_a_real_pytest_run_writes_a_stamped_line(self, tmp_path):
        target = Path(__file__).parent / "_failure_log_probe.py"
        log = tmp_path / "wired.tsv"
        target.write_text(
            "def test_deliberate_failure():\n"
            "    assert False, 'this failure is the fixture'\n",
            encoding="utf-8")
        env = dict(os.environ)
        env[FAILURE_LOG_VAR] = str(log)
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        try:
            subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(target),
                 "-p", "no:cacheprovider"],
                cwd=str(Path(__file__).parent.parent), env=env,
                capture_output=True, text=True, timeout=300)
        finally:
            target.unlink(missing_ok=True)

        assert log.exists(), "the hook did not run in a real pytest session"
        line = log.read_text(encoding="utf-8").strip().splitlines()[0]
        stamp, pid, when, nodeid = line.split("\t")
        datetime.datetime.fromisoformat(stamp)
        # A DIFFERENT process from this one, which is the property that makes
        # the pid useful for separating a gate's chunks.
        assert int(pid) != os.getpid()
        assert when == "call"
        assert nodeid.endswith("::test_deliberate_failure")
