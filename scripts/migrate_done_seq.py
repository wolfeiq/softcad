"""Backfill `done_seq` onto tasks completed before the marker existed.

**Derived, not baked.** The first version of this script carried a hand-written
table of four ids taken from `git log` at authoring time, and assigned the
other 25 by id with a docstring calling them "a convention that happens to be
mostly true". Two things were wrong with that. The convention was wrong for
more records than it admitted — five inverted pairs across #10 and #21, not
the single one it named — and the archaeology it called too expensive to do
properly is the twenty lines below. A permanent integer in the queue that
nobody can re-derive is worse than one that costs a second to recompute.

This reads the queue's own history: every commit that touched `queue.json`, in
order, recording each id the first time it appears as `done`. That is the
completion order by construction, because the loop commits the queue every
time it closes a task. Re-running is safe and must produce the same numbers —
which is the point, since it means the values in the queue are checkable
rather than asserted.

Ties cannot arise: one commit may close several tasks (#58 and #60 share
55ad89c), and those are ordered within the commit by their position in the
file, which is the order `cmd_done` wrote them.

Tasks completed AFTER the marker existed already carry a `done_seq` from
`cmd_done` and keep their relative position at the end.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
QUEUE = ROOT / ".claude" / "queue.json"
REL = ".claude/queue.json"


def completion_order() -> list:
    """Ids in the order they first appear as `done` in the queue's history."""
    revs = subprocess.run(
        ["git", "log", "--reverse", "--format=%H", "--", REL],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()

    seen, order = set(), []
    for rev in revs:
        blob = subprocess.run(["git", "show", f"{rev}:{REL}"],
                              cwd=ROOT, capture_output=True, text=True).stdout
        if not blob.strip():
            continue
        try:
            data = json.loads(blob)
        except json.JSONDecodeError:
            continue
        for task in data.get("tasks", []):
            if task.get("status") == "done" and task["id"] not in seen:
                seen.add(task["id"])
                order.append(task["id"])
    return order


def main() -> int:
    data = json.loads(QUEUE.read_text(encoding="utf-8"))
    done = {t["id"]: t for t in data["tasks"] if t.get("status") == "done"}

    order = completion_order()
    missing = set(done) - set(order)
    if missing:
        # A task done in the working tree but not yet committed. Its position
        # is genuinely unknown to git, so refuse rather than guess.
        print(f"not in committed history, commit the queue first: {sorted(missing)}")
        return 1

    ordered = [i for i in order if i in done]
    for seq, task_id in enumerate(ordered, start=1):
        done[task_id]["done_seq"] = seq

    QUEUE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"assigned done_seq 1..{len(ordered)}, all derived from git history")
    print(f"  order: {ordered}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
