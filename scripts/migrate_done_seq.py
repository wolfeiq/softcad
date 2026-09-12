"""One-time backfill of `done_seq` onto tasks completed before it existed.

Run once, committed with its result, and kept so the numbers in the queue can
be traced to how they were derived rather than appearing as bare integers
nobody can check.

**What is measured and what is not.** `cadence` reads `done[-2:]`, so only the
tail of the completion order is ever consulted. The last four completions are
derived from git — each carries the `commit` that closed it, and
`git log --reverse` on main gives their true order. Everything before them is
assigned in ID ORDER, which is an assumption and not a measurement: it is
right wherever the loop worked front to back and wrong wherever a rewritten
task was finished late. One such inversion is known — #21 completed after #34
— and it is left wrong deliberately, because it sits in the middle of the
record where nothing reads it, and git archaeology over 25 records to fix
history no consumer looks at would be cost without a reader.

So: the last four entries are history. The rest are an ordering convention
that happens to be mostly true. Anyone extending this should not treat the
early numbers as evidence of anything.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
QUEUE = ROOT / ".claude" / "queue.json"

#: The tail, in the order `git log --reverse main` closes them.
#:
#:   5ecc7ac  index 274  queue: #84 done
#:   75e51fa  index 278  queue: #86 done
#:   ec14c54  index 281  queue: #39 done
#:   a9f71d1  index 284  queue: #46 done
#:
#: This is the sequence `cadence` was getting wrong: it read #84 and #86 as the
#: most recent two and printed "Cadence is fine", where the truth is #39 and
#: #46, both fixes, which is FEATURE DUE.
MEASURED_TAIL = [84, 86, 39, 46]


def main() -> int:
    data = json.loads(QUEUE.read_text(encoding="utf-8"))
    done = [t for t in data["tasks"] if t.get("status") == "done"]
    if any(t.get("done_seq") for t in done):
        print("done_seq already present; refusing to renumber")
        return 1

    tail_ids = set(MEASURED_TAIL)
    missing = tail_ids - {t["id"] for t in done}
    if missing:
        print(f"tail ids not found among done tasks: {sorted(missing)}")
        return 1

    earlier = sorted((t for t in done if t["id"] not in tail_ids),
                     key=lambda t: t["id"])

    seq = 0
    for task in earlier:
        seq += 1
        task["done_seq"] = seq
    for task_id in MEASURED_TAIL:
        seq += 1
        next(t for t in done if t["id"] == task_id)["done_seq"] = seq

    QUEUE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"assigned done_seq 1..{seq}: {len(earlier)} by id, "
          f"{len(MEASURED_TAIL)} from git ({MEASURED_TAIL})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
