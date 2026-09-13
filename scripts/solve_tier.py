"""Run the solve tier locally, in chunks, resumably.

This is what replaced GitHub's nightly. The tier is the only thing in this
project that checks a physics number against a closed form, and it was living
on a runner because it needs a machine to itself — **3h51m measured** on this
laptop, single-threaded, which `LOOP.md` forbids inside a cycle. (This said
"roughly six hours" until 2026-09-13; that figure was an extrapolation from a
GitHub runner that died at 48%, and this script is what measured the real one.) That was a scheduling
problem on one laptop, not a reason to rent another.

**Why chunked.** The full tier in one pytest process has been killed by the OS
for memory five times on this machine; the fast tier had the same problem and
four interleaved processes fixed it. Each chunk starts from a clean heap, so the
peak is a quarter of what it was, and a kill costs one chunk instead of the run.

**Why resumable.** Nearly four hours is long enough that something will interrupt it —
a reboot, a closed lid, Mary needing the machine. Each chunk writes its result
to `.solve-tier/` as it finishes, so a re-run skips what already passed and
picks up where it stopped. Delete that directory to force a full run.

**What it does NOT do.** It does not run inside a loop cycle and nothing here
schedules it. `LOOP.md`'s standing constraint is that two heavy numeric
processes must not run at once, and the loop's own gate is a heavy numeric
process. Run this when the loop is idle or paused.

**ASCII only in anything this file PRINTS.** The Windows console it runs on is
cp1252, and one arrow in a `print` raised `UnicodeEncodeError` and killed the
runner after chunk 0 had already spent two hours. The chunk's verdict survived
because it is written the moment it lands -- which is the argument for the state
file -- but the crash still cost the rest of the run. Docstrings and comments
are safe; they are never encoded to the console.

Usage:

    python scripts/solve_tier.py            # run, skipping chunks already green
    python scripts/solve_tier.py --fresh    # forget previous results and run all
    python scripts/solve_tier.py --status   # what passed, what failed, what is left
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE = ROOT / ".solve-tier"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
CHUNKS = 4

#: Single-threaded, always. This laptop has crashed under parallel numeric work
#: and `LOOP.md` lists these three as a standing constraint rather than advice.
ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def _python() -> str:
    return str(PYTHON) if PYTHON.exists() else sys.executable


def chunks() -> list:
    """Test files split round-robin across `CHUNKS`.

    Interleaved rather than contiguous: the heavy modules cluster together
    alphabetically, and a contiguous split puts them all in one process, which
    is what got killed.
    """
    files = sorted(str(p.relative_to(ROOT)).replace("\\", "/")
                   for p in (ROOT / "tests").glob("test_*.py"))
    return [files[i::CHUNKS] for i in range(CHUNKS)]


def load_state() -> dict:
    path = STATE / "results.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(state: dict) -> None:
    STATE.mkdir(exist_ok=True)
    (STATE / "results.json").write_text(json.dumps(state, indent=2) + "\n",
                                        encoding="utf-8")


def run_chunk(index: int, files: list) -> dict:
    log = STATE / f"chunk-{index}.log"
    failures = STATE / f"failures-{index}.tsv"
    failures.unlink(missing_ok=True)

    env = {**os.environ, **ENV, "SOLVE_FAILURE_LOG": str(failures)}
    started = time.time()
    with log.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(
            [_python(), "-u", "-m", "pytest", *files, "-m", "solve",
             "-q", "-rf", "-p", "no:cacheprovider"],
            cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)

    named = []
    if failures.exists():
        named = [line.split("\t")[-1].strip()
                 for line in failures.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    return {
        "returncode": proc.returncode,
        "passed": proc.returncode == 0,
        "seconds": round(time.time() - started, 1),
        "failures": named,
        "log": str(log.relative_to(ROOT)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true",
                        help="forget previous results and run every chunk")
    parser.add_argument("--status", action="store_true",
                        help="report what passed, failed or is outstanding")
    args = parser.parse_args()

    state = {} if args.fresh else load_state()
    split = chunks()

    if args.status:
        for index in range(CHUNKS):
            result = state.get(str(index))
            if result is None:
                print(f"  chunk {index}: not run")
            elif result["passed"]:
                print(f"  chunk {index}: passed in {result['seconds']}s")
            else:
                print(f"  chunk {index}: FAILED -- {len(result['failures'])} test(s)")
                for name in result["failures"]:
                    print(f"      {name}")
        return 0

    STATE.mkdir(exist_ok=True)
    for index, files in enumerate(split):
        previous = state.get(str(index))
        if previous and previous["passed"]:
            print(f"chunk {index}: already green, skipping "
                  f"({previous['seconds']}s) -- --fresh to redo", flush=True)
            continue
        print(f"chunk {index}: {len(files)} files, running...", flush=True)
        result = run_chunk(index, files)
        state[str(index)] = result
        save_state(state)
        mark = "passed" if result["passed"] else f"FAILED ({len(result['failures'])})"
        print(f"chunk {index}: {mark} in {result['seconds']}s -> {result['log']}",
              flush=True)
        for name in result["failures"]:
            print(f"    {name}", flush=True)

    failed = [i for i in range(CHUNKS)
              if not state.get(str(i), {}).get("passed", False)]
    if failed:
        print(f"\nsolve tier RED: chunks {failed} - see .solve-tier/chunk-N.log")
        return 1
    print("\nsolve tier green: every chunk passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
