"""The CI workflow, checked against the suite it claims to run.

A YAML file that looks right is exactly the plausible-wrong-thing this
project keeps finding. The risk here is specific: if the two tiers do not
partition the suite, tests fall between them and every run reports green
while the solve-based validations — the only thing standing between this
project and a confidently wrong number — never execute.

So these tests extract the pytest invocations from the workflow and run them,
rather than reading the file and agreeing with it.
"""

import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"


def _workflow() -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _pytest_args(job: dict) -> list[str]:
    """The pytest arguments this job actually runs.

    `shlex.split`, not `str.split`: the solve tier passes
    `-m "slow or solve"`, and splitting on whitespace turns that into four
    tokens — which collects nothing and looks like an empty tier rather than
    a mangled command.
    """
    for step in job["steps"]:
        run = step.get("run", "")
        if "pytest" in run:
            return shlex.split(run.split("pytest", 1)[1])
    raise AssertionError("job runs no pytest")


def _collected(args: list[str]) -> set[str]:
    """Node ids collected by exactly these arguments.

    Note the absence of an added `-q`: the workflow's own command already
    carries one, and a second collapses pytest's output to per-file counts
    with no node ids at all — which reads as "collected nothing" rather than
    as a formatting change.
    """
    out = subprocess.run(
        [sys.executable, "-m", "pytest", *args, "--collect-only"],
        cwd=ROOT, capture_output=True, text=True, timeout=900,
    ).stdout
    return {line.strip() for line in out.splitlines()
            if "::" in line and not line.startswith(" ")}


def test_the_two_tiers_partition_the_suite_exactly():
    """Nothing falls between them, and nothing is run twice.

    This is the whole reason to test a YAML file. A marker expression that
    misses a test leaves it permanently unrun while CI stays green — and the
    tests it would miss are the slow ones, which are the ones that check the
    physics.
    """
    jobs = _workflow()["jobs"]
    fast = _collected(_pytest_args(jobs["fast"]))
    slow = _collected(_pytest_args(jobs["solve"]))
    everything = _collected(["tests/", "-q", "--override-ini", "addopts="])

    assert fast and slow, "a tier collected nothing"
    assert not (fast & slow), f"{len(fast & slow)} tests run in both tiers"
    missed = everything - (fast | slow)
    assert not missed, f"{len(missed)} tests are in neither tier: {sorted(missed)[:5]}"
    assert fast | slow == everything


def test_the_slow_tier_is_not_run_on_every_push():
    """It is ~100 minutes. On every push it would be ignored within a week,
    which is the same as not having it."""
    solve = _workflow()["jobs"]["solve"]
    condition = solve.get("if", "")
    assert "schedule" in condition
    assert "push" not in condition


def test_the_fast_tier_runs_on_push():
    triggers = _workflow()
    triggers = triggers[True] if True in triggers else triggers["on"]
    assert "push" in triggers


def test_the_solve_tier_has_no_automatic_trigger():
    """Mary asked for zero GitHub spend on 2026-09-12, and a `schedule:` is the
    one trigger that fires without anybody doing anything — GitHub runs it
    against `main` on its own clock whether or not a commit landed. Four shards
    capped at 180 minutes each, billed per shard, is up to twelve hours a
    firing.

    The tier itself is not deleted, and `workflow_dispatch` is why: it is the
    only thing in this project that checks a physics number against a closed
    form. It runs when somebody asks, not on a clock.

    Asserted rather than left to a comment because a cron is one line and
    re-adding it would be invisible in a diff full of YAML."""
    triggers = _workflow()
    triggers = triggers[True] if True in triggers else triggers["on"]
    assert "schedule" not in triggers, (
        "a scheduled run bills whether or not anyone wanted it; the solve tier "
        "is on-demand via workflow_dispatch and locally via the loop's gate")
    assert "workflow_dispatch" in triggers, (
        "removing the cron without leaving an on-demand trigger would strip the "
        "validation tier rather than deferring it")


def test_the_frontend_typecheck_is_forced():
    """`tsc -b` is incremental and reports success from cache.

    Session 117 saw it pass in 406ms against a 6.13s baseline without
    checking the code that had just been written. In CI a fresh checkout has
    no cache, so this is belt-and-braces — but the flag is free and the
    failure it prevents is a green tick over an unchecked build.
    """
    frontend = _workflow()["jobs"]["frontend"]
    runs = " ".join(step.get("run", "") for step in frontend["steps"])
    assert "tsc -b --force" in runs
    assert "vite build" in runs and "oxlint" in runs


def test_the_workflow_installs_from_the_lock_and_the_readme_says_so():
    """CI that installs differently from the documented path tests a
    configuration nobody uses.

    `--frozen` is the load-bearing flag: without it `uv sync` re-resolves and
    a dependency release upstream changes what CI tests with no commit here,
    so a green run would describe an environment nobody measured.
    """
    runs = " ".join(step.get("run", "")
                    for job in _workflow()["jobs"].values()
                    for step in job["steps"])
    assert "uv sync" in runs
    assert "--frozen" in runs, "CI may re-resolve, so the lock guarantees nothing"

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "uv sync" in readme


def test_the_lockfile_exists_and_covers_every_declared_dependency():
    """A lock missing a direct dependency pins nothing about it."""
    import re
    import tomllib

    lock = ROOT / "uv.lock"
    assert lock.exists(), "no lockfile, so `--frozen` has nothing to freeze"

    locked = set(re.findall(r'name = "([^"]+)"', lock.read_text(encoding="utf-8")))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = project["dependencies"] + project["optional-dependencies"]["dev"]
    names = {re.split(r"[<>=\[]", d)[0].strip().lower() for d in declared}

    missing = sorted(names - {n.lower() for n in locked})
    assert not missing, f"declared but not locked: {missing}"


def test_the_lock_is_in_sync_with_pyproject():
    """`--frozen` fails if the lock does not match the declared dependencies.

    That failure would surface in CI, minutes after a push, for a reason that
    is visible locally in two seconds — someone adds a dependency to
    `pyproject.toml` and does not re-run `uv lock`. Catching it here turns a
    red CI run into a failed test next to the change that caused it.
    """
    import shutil

    if shutil.which("uv") is None:
        pytest.skip("uv not on PATH")

    result = subprocess.run(["uv", "lock", "--check"], cwd=ROOT,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, (
        "uv.lock is out of date with pyproject.toml, so CI's `--frozen` "
        f"install will fail:\n{result.stderr[-500:]}"
    )


def test_the_workflow_commands_have_been_run_on_this_machine():
    """M-P6 rule 9, applied to the runner rather than the README.

    Recorded rather than executed here: the full path — `uv sync --all-extras
    --frozen` then `uv run pytest tests/ -q` — was run in a fresh clone in
    session 142 and gave 674 passed, exit 0. Re-running it inside the suite
    would mean the suite installing a second copy of itself.

    What this asserts is that the commands the workflow contains are still the
    ones that were verified, so a later edit to the workflow cannot quietly
    diverge from what was actually tried.
    """
    jobs = _workflow()["jobs"]
    fast_runs = " ".join(step.get("run", "") for step in jobs["fast"]["steps"])
    assert "uv sync --all-extras --frozen" in fast_runs
    assert "uv run pytest tests/ -q" in fast_runs

    frontend_runs = " ".join(step.get("run", "") for step in jobs["frontend"]["steps"])
    assert "npm ci" in frontend_runs


def test_the_shards_partition_the_solve_tier_exactly():
    """The tier-level invariant, one level down.

    `test_the_two_tiers_partition_the_suite_exactly` stops a marker typo from
    leaving tests permanently unrun. Splitting the solve tier across runners
    reintroduces exactly that risk inside it: a shard function that skips an
    index, or that assigns from collection order rather than a stable one,
    drops tests while all four runners report green.

    Checked against the function CI actually uses rather than against a
    reimplementation of it.
    """
    from conftest import shard_index

    solve = _collected(_pytest_args(_workflow()["jobs"]["solve"]))
    assert solve, "the solve tier collected nothing"

    count = _shard_count()
    assignment = shard_index(sorted(solve), count)

    shards = [{nid for nid, s in assignment.items() if s == i} for i in range(count)]
    assert set().union(*shards) == solve, "a shard split drops tests"
    for i, a in enumerate(shards):
        assert a, f"shard {i} is empty, so it would pass having run nothing"
        for j, b in enumerate(shards[i + 1:], start=i + 1):
            assert not (a & b), f"shards {i} and {j} both run {len(a & b)} tests"


def test_the_shard_count_in_the_workflow_matches_the_matrix():
    """Two places state how many shards there are — the matrix that creates
    the runners and the env var each one reads. If they disagree, the extra
    runners collect nothing and pass, or some tests are assigned to a shard
    that was never created and never run at all."""
    solve = _workflow()["jobs"]["solve"]
    matrix = solve["strategy"]["matrix"]["shard"]
    declared = int(solve["env"]["SOLVE_SHARD_COUNT"])

    assert declared == len(matrix), (
        f"SOLVE_SHARD_COUNT is {declared} but the matrix creates "
        f"{len(matrix)} runners"
    )
    assert sorted(matrix) == list(range(declared)), (
        f"shard ids must be 0..{declared - 1}, got {sorted(matrix)}"
    )


def _shard_count() -> int:
    return int(_workflow()["jobs"]["solve"]["env"]["SOLVE_SHARD_COUNT"])
