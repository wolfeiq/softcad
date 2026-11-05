"""Shared pytest configuration.

Two things, both for the solve tier in CI: splitting it across parallel
runners, and recording each failure the moment it happens.

**Why this is an environment variable and not a command-line flag.** The solve
job's pytest invocation is itself under test — `test_ci_workflow.py` extracts
the command from the workflow YAML and re-runs its collection, asserting that
the fast and solve tiers partition the suite exactly. That check is the only
thing standing between a marker typo and a tier that silently collects
nothing while CI reports green. Sharding through a flag would change the
command that test reads; sharding through the environment leaves it
byte-identical, so the partition invariant keeps being checked against the
command CI actually runs.
"""

from __future__ import annotations

import datetime
import os

import pytest


@pytest.fixture
def near_neutral_sampling_bounds():
    """Grid origin and span from the historical deep/shallow box counterexample."""
    return ([-15.263086795001689,-15.263086795001689,-20.36406619385343],
            [15.263086795001684,15.263086795001684,20.36406619385342])

#: Set both to split collection across runners. Unset (the normal case) and
#: nothing here does anything at all.
SHARD_ID_VAR = "SOLVE_SHARD_ID"
SHARD_COUNT_VAR = "SOLVE_SHARD_COUNT"

#: Set to a path to append each failure to as it happens.
#:
#: pytest writes its summary — and its `--junitxml` — only at the end of the
#: session, so a run killed by a job timeout leaves no record of what had
#: already failed. That is not hypothetical here: the nightly of 2026-09-09
#: was killed at 48%, having shown four `F` marks in its progress dots, and
#: the names behind those four marks were never recoverable from anywhere.
#: An immediate flushed append survives the kill.
FAILURE_LOG_VAR = "SOLVE_FAILURE_LOG"


def _shard() -> tuple[int, int] | None:
    """`(id, count)` if both are set and sane, else None.

    Deliberately raises on a malformed pair rather than falling back to
    running everything. A typo'd shard id that quietly ran the whole tier on
    every runner would take four times as long and still report green, and a
    typo'd count that quietly ran nothing would report green having tested
    nothing — which is the failure this whole file exists to prevent.
    """
    raw_id, raw_count = os.environ.get(SHARD_ID_VAR), os.environ.get(SHARD_COUNT_VAR)
    if raw_id is None and raw_count is None:
        return None
    if raw_id is None or raw_count is None:
        raise RuntimeError(
            f"{SHARD_ID_VAR} and {SHARD_COUNT_VAR} must be set together; "
            f"got {raw_id!r} and {raw_count!r}. One without the other would "
            "silently run the whole tier or none of it."
        )
    shard_id, count = int(raw_id), int(raw_count)
    if count < 1:
        raise RuntimeError(f"{SHARD_COUNT_VAR} must be at least 1, got {count}")
    if not 0 <= shard_id < count:
        raise RuntimeError(
            f"{SHARD_ID_VAR}={shard_id} is outside [0, {count}); that shard "
            "would collect nothing and pass."
        )
    return shard_id, count


def shard_index(node_ids: list[str], count: int) -> dict[str, int]:
    """Which shard each node id belongs to.

    Round-robin over the *sorted* ids rather than over collection order, so
    the split is a property of the suite and not of the order pytest happened
    to walk it in. Two runners disagreeing about which tests are theirs is
    the one way this can drop a test, and sorting removes it.

    Round-robin rather than contiguous blocks because the solve tier's costs
    are wildly uneven — `test_sim.py` alone carries 27 of the 148 marked
    tests — and contiguous blocks would put most of one file on one runner.
    Interleaving spreads a heavy file across all of them.
    """
    return {nid: i % count for i, nid in enumerate(sorted(node_ids))}


def pytest_collection_modifyitems(config, items):
    shard = _shard()
    if shard is None:
        return
    shard_id, count = shard

    assignment = shard_index([item.nodeid for item in items], count)
    selected, deselected = [], []
    for item in items:
        (selected if assignment[item.nodeid] == shard_id else deselected).append(item)

    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = selected


def pytest_runtest_logreport(report):
    """Append a failing test's id to `SOLVE_FAILURE_LOG` immediately.

    Opened, written and closed per failure rather than held open, so the
    record is on disk before the next test starts. Failures are rare and
    solves are minutes long, so the cost of reopening is irrelevant next to
    the guarantee.

    `report.when` is included because a fixture that fails during setup and a
    test that fails during the run are different problems, and the summary
    that would normally distinguish them is exactly what a killed run loses.

    EVERY LINE CARRIES A TIMESTAMP AND A PID, and that is the whole of #59.
    The file is opened append-only and NOTHING TRUNCATES IT, so without a
    stamp a reader cannot tell which run a line came from -- and the case
    where nobody can remember is precisely the unattended kill this mechanism
    exists for. It was not hypothetical: the log held two lines from a run the
    previous evening naming tests that passed the next day, and the next
    killed gate would have presented them as its own regressions.

    TRUNCATING AT SESSION START WOULD BE WORSE, WHICH IS WHY IT IS NOT DONE.
    The suite no longer runs as one pytest session; the gate runs it in N
    separate invocations that SHARE one log file. A session-start truncate
    fires once per chunk and leaves only the last chunk's failures, silently
    destroying the evidence from every chunk before it. `scripts/solve_tier.py`
    takes the other road -- a file per chunk, unlinked first -- and that is
    fine because it OWNS both ends; this hook does not know who called it.

    THE STAMP IS CALLER-INDEPENDENT ON PURPOSE. A run id passed in through an
    environment variable works only when the caller remembers to set it, and a
    caller that forgets is exactly the case this has to survive. Truncating
    before a run is still a reasonable thing for a caller to do; it just
    cannot be the thing correctness rests on.

    THE NODEID STAYS LAST. `scripts/solve_tier.py` reads these lines as
    `line.split("\t")[-1]`, so new fields go at the FRONT and that reader is
    unaffected. Ordering the line `iso pid when nodeid` rather than appending
    is not a style choice.

    `os.getpid()` DISTINGUISHES CHUNKS because each is a separate process; it
    does not distinguish two gates started in the same second, which the
    timestamp does.
    """
    if not report.failed:
        return
    path = os.environ.get(FAILURE_LOG_VAR)
    if not path:
        return
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{stamp}\t{os.getpid()}\t{report.when}\t{report.nodeid}\n")
        fh.flush()
