"""The autonomous loop's work queue.

Named `workqueue` and not `queue`: `scripts/` goes on `sys.path` when this is
imported, and a module called `queue` there shadows the standard library's for
everything downstream. Caught by its own tests before it shipped into a loop
that would have run for a week.

A script rather than a JSON file the agent edits by hand, for one reason: an
agent hand-editing JSON produces a corrupt queue eventually, and a corrupt queue
in an unattended week-long loop is silent. Every mutation goes through here,
every write is atomic, and `validate` is run before the loop trusts what it
read.

The queue lives in the repo and is committed, so it survives a session ending,
a laptop restart, or a crash mid-task. That matters more than it sounds:
`CronCreate` jobs are session-only, so the *nudge* is fragile even though the
*state* is not. Losing the session costs one command to restart; it costs no
work.

This docstring is the `--help` text, so a subcommand missing from it does not
exist as far as an agent consulting the script is concerned -- and consulting
the script is the whole point, since nothing is meant to hand-edit the JSON.

Usage:
    python scripts/workqueue.py show
    python scripts/workqueue.py add "title" --why "..." --kind feature [--front]
    python scripts/workqueue.py start <id>
    python scripts/workqueue.py done <id> [--commit <sha>]
    python scripts/workqueue.py block <id> --why "<the question, and the options>"
    python scripts/workqueue.py unblock <id> --decision "<what was decided>"
    python scripts/workqueue.py skip <id> --why "..." [--superseded-by <sha|#id>]
    python scripts/workqueue.py rewrite <id> "corrected title" [--why "..."]
    python scripts/workqueue.py audit-finding "title" --why "..." --severity high
                                              [--evidence "..."]
    python scripts/workqueue.py cadence
    python scripts/workqueue.py churn <id>
    python scripts/workqueue.py validate

`cadence` answers "is a feature due?" -- rule 7 of the build rubric, which the
loop cannot apply without being told to look at its own history. `churn`
answers "has this been repaired before?" -- rule 10, which it cannot apply
without being told to look at the history of the FILE rather than the task.

Triage's four verdicts map onto exactly four of those: `proceed` -> `start`,
`skip` -> `skip`, `rewrite` -> `rewrite`, `block` -> `block`. Each is one
command and one atomic write, so a verdict cannot half-apply.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import date as _date
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / ".claude" / "queue.json"

#: Statuses a task can hold.
#:
#: `blocked` exists so the loop can put something down without deleting it -- an
#: unattended loop that silently drops work it could not do looks identical to
#: one that finished.
#:
#: `obsolete` is the triage verdict. A task queued on Monday can stop being the
#: right thing to do by Thursday: a later commit already did it, an auditor
#: finding invalidated the approach, or the PROBLEMS.md entry it came from was
#: closed by something else. Executing it anyway wastes a cycle at best and
#: undoes work at worst. Recorded rather than deleted, because "we decided not
#: to" and "it never got done" are different facts and only one needs revisiting.
STATUSES = ("todo", "in_progress", "blocked", "done", "obsolete")

#: Kinds, in the order the loop should prefer them.
#:
#: `fix` outranks everything because it comes from the auditor: a defect found
#: in code already pushed is worth more than the next feature, and letting
#: features stack on top of an unfixed bug is how a week-long loop produces a
#: week of work built on it.
KINDS = ("fix", "feature", "chore", "question")

PRIORITY = {kind: i for i, kind in enumerate(KINDS)}

#: How an auditor finding's severity orders it against other findings.
#:
#: `--severity` was a constrained choice, written onto the task, printed back,
#: and read by nothing: the sort key was (kind, front, seq) only. So a `low`
#: finding filed on Monday sorted ahead of a `high` one filed on Tuesday, and
#: stayed ahead for the rest of the week -- the loop would work through cosmetic
#: findings while a wrong number sat behind them. Found by the auditor auditing
#: the commit that created it.
SEVERITY = {"high": 0, "medium": 1, "low": 2}

#: Where a task with no severity sorts. The middle rank, not the best or the
#: worst: every non-finding shares it, so their relative order stays whatever
#: `seq` says, and a `high` finding still outranks them while a `low` one does
#: not. Ranking them first would let any feature jump every medium finding;
#: ranking them last would bury the whole plan behind one cosmetic note.
DEFAULT_SEVERITY_RANK = SEVERITY["medium"]


def _empty() -> Dict[str, Any]:
    return {"version": 1, "next_id": 1, "tasks": []}


def load() -> Dict[str, Any]:
    if not QUEUE.exists():
        return _empty()
    try:
        data = json.loads(QUEUE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        # `relative_to` raises when QUEUE sits outside the repo, which is the
        # case under test. An error path that raises a DIFFERENT error hides
        # the one it was reporting -- exactly the failure this message exists
        # to make legible.
        try:
            where = QUEUE.relative_to(ROOT)
        except ValueError:
            where = QUEUE
        raise SystemExit(
            f"queue.json is not valid JSON ({exc}). It is committed, so "
            f"`git checkout {where}` restores the last good state. Do not "
            "hand-edit it."
        )
    return data


def save(data: Dict[str, Any]) -> None:
    """Atomic write. A half-written queue is worse than a stale one: the loop
    reads this at the top of every hour and would act on the fragment."""
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(QUEUE.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, QUEUE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def validate(data: Dict[str, Any]) -> List[str]:
    """Problems with the queue, as sentences. Empty means it is sound.

    Run before the loop acts on what it read. The failure this exists for is
    two tasks marked `in_progress`: the loop would resume one, finish it, and
    leave the other appearing active forever.
    """
    problems: List[str] = []
    tasks = data.get("tasks", [])
    ids = [t.get("id") for t in tasks]
    if len(ids) != len(set(ids)):
        problems.append("duplicate task ids")
    # A completion with no order is not a cosmetic gap: `cadence` sorts by
    # `done_seq` and a missing one reads as the OLDEST completion, so the most
    # recent cycle drops out of the window and rule 7 stops firing — which is
    # the defect #91 was filed for, arriving by a different route.
    unordered = sorted(t["id"] for t in tasks
                       if t.get("status") == "done" and not t.get("done_seq"))
    if unordered:
        problems.append(
            f"done tasks with no completion order: {unordered} — cadence would "
            "read them as the oldest cycles. Run scripts/migrate_done_seq.py")
    seqs = [t["done_seq"] for t in tasks if t.get("done_seq")]
    if len(seqs) != len(set(seqs)):
        problems.append("duplicate done_seq: two tasks claim the same cycle")
    for t in tasks:
        if t.get("status") not in STATUSES:
            problems.append(f"task {t.get('id')} has unknown status {t.get('status')!r}")
        if t.get("kind") not in KINDS:
            problems.append(f"task {t.get('id')} has unknown kind {t.get('kind')!r}")
        if not str(t.get("title", "")).strip():
            problems.append(f"task {t.get('id')} has no title")
        if not str(t.get("why", "")).strip():
            problems.append(
                f"task {t.get('id')} has no `why`. A task with no reason cannot "
                "be judged against the plan an hour later by an agent that has "
                "forgotten why it was added.")
    active = [t for t in tasks if t.get("status") == "in_progress"]
    if len(active) > 1:
        problems.append(
            f"{len(active)} tasks are in_progress ({[t['id'] for t in active]}); "
            "exactly one may be")
    # Only ids that are actually integers. `.get` above tolerates a missing
    # one, and `max` then compares int to None and raises -- a validator that
    # raises on the corruption class it exists to report defeats itself, which
    # is the same shape as the `relative_to` bug already fixed in `load`.
    numeric = [i for i in ids if isinstance(i, int)]
    if len(numeric) != len(ids):
        problems.append(
            "a task has no integer `id`, so it cannot be started, finished or "
            "blocked by number")
    if data.get("next_id", 0) <= max(numeric or [0]):
        problems.append("next_id is not above every existing id")

    # A `#N` naming no task at all is a typo, and the only reference error a
    # validator can call without reading prose. References to OBSOLETE tasks
    # are deliberately not flagged: most are history rather than pointers --
    # "#101/#102/#103 used this ground truth", "#109 is obsolete (-> #112)" --
    # and a check that reported those would be noise on every run, which is how
    # a check gets switched off. Live pointers cannot rot any more, because
    # `rewrite` no longer moves an id.
    known = set(numeric)
    for t in tasks:
        if t.get("status") not in ("todo", "in_progress", "blocked"):
            continue
        text = " ".join(str(t.get(k, "")) for k in ("title", "why", "evidence"))
        unknown = sorted({int(m) for m in re.findall(r"#(\d+)", text)} - known)
        if unknown:
            problems.append(
                f"task {t.get('id')} cites task ids that do not exist: "
                f"{unknown}")
    return problems


def _sorted_todo(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """`todo` tasks in the order they should be taken.

    Kind first, then explicit front-of-queue, then insertion order -- so an
    auditor finding jumps ahead of queued features without the queue being
    reordered, which is what "put it at the front" means in practice.

    **`seq` stays positive and increasing.** The first version made a
    front-of-queue item negative, which sorts correctly against features and
    backwards against its own siblings: two findings from one audit came out
    reversed, so the auditor's worst-first ordering arrived best-first. Caught
    by `test_findings_keep_their_own_order` before this ran for a week.
    """
    todo = [t for t in tasks if t.get("status") == "todo"]
    # `.get` with a fallback throughout, because this runs BEFORE `show` prints
    # what `validate` found. An unguarded `PRIORITY[t["kind"]]` turned a queue
    # whose only fault was a bad `kind` into a KeyError traceback instead of the
    # sentence naming the fault -- so the one command the loop is told to run
    # first died on the problem it was run to surface. An unknown kind sorts
    # last rather than crashing; `validate` still reports it.
    return sorted(todo, key=lambda t: (PRIORITY.get(t.get("kind"), len(KINDS)),
                                       0 if t.get("front") else 1,
                                       SEVERITY.get(t.get("severity"),
                                                    DEFAULT_SEVERITY_RANK),
                                       t.get("seq", t.get("id", 0))))


def cmd_show(args) -> int:
    data = load()
    problems = validate(data)
    tasks = data["tasks"]
    active = [t for t in tasks if t.get("status") == "in_progress"]
    todo = _sorted_todo(tasks)
    blocked = [t for t in tasks if t.get("status") == "blocked"]
    done = [t for t in tasks if t.get("status") == "done"]
    obsolete = [t for t in tasks if t.get("status") == "obsolete"]

    if problems:
        print("QUEUE PROBLEMS:")
        for p in problems:
            print(f"  ! {p}")
        print()

    print(f"in progress: {len(active)}   todo: {len(todo)}   "
          f"blocked: {len(blocked)}   done: {len(done)}   "
          f"obsolete: {len(obsolete)}")
    if active:
        t = active[0]
        print(f"\nACTIVE  #{t['id']} [{t['kind']}] {t['title']}")
        print(f"        why: {t['why']}")
    if todo:
        print("\nNEXT UP")
        for t in todo[: args.limit]:
            print(f"  #{t['id']} [{t['kind']}] {t['title']}")
    # Skipped work first, then blocked. **BLOCKED PRINTS LAST ON PURPOSE.**
    #
    # A terminal shows the end of the output, so the last block is the one a
    # returning human actually reads, and the parked decisions are the only
    # output of an unattended week that needs one. The obsolete list is
    # informational -- work the loop decided against, already reasoned about.
    #
    # This ordering has been broken once already: the section below was
    # appended after `blocked` when it was added, which silently reverted the
    # fix for finding #12 from the immediately preceding commit and pointed
    # LOOP.md's "read the BLOCKED block at the bottom first" at the wrong list.
    # A test now pins it, because the prose above did not.
    if obsolete:
        print("\nSKIPPED BY TRIAGE — these stopped being the right thing to do")
        for t in obsolete:
            sup = t.get("superseded_by")
            print(f"  #{t['id']} {t['title']}"
                  + (f"  (superseded by {sup})" if sup else ""))
            print(f"      {t.get('obsolete_why', '')}")
    if blocked:
        print("\nBLOCKED — these need a human")
        for t in blocked:
            print(f"  #{t['id']} {t['title']}")
            print(f"      {t.get('blocked_why', t['why'])}")
    if not active and not todo:
        print("\nQUEUE EMPTY — pick the next item from the plan and add it.")
    return 1 if problems else 0


def cmd_add(args) -> int:
    data = load()
    task = {
        "id": data["next_id"],
        "seq": data["next_id"],
        "front": bool(args.front),
        "kind": args.kind,
        "title": args.title,
        "why": args.why,
        "status": "todo",
        "source": args.source,
    }
    data["next_id"] += 1
    data["tasks"].append(task)
    save(data)
    print(f"added #{task['id']} [{task['kind']}] {task['title']}")
    return 0


def cmd_audit_finding(args) -> int:
    """An auditor finding, which is a `fix` and therefore outranks features."""
    data = load()
    task = {
        "id": data["next_id"],
        # `kind: fix` is what puts this ahead of every feature; `severity` then
        # orders findings against each other; `seq` stays ascending so several
        # findings of the SAME severity keep the auditor's own worst-first order
        # rather than reversing.
        "seq": data["next_id"],
        # Written explicitly rather than left absent. `_sorted_todo` reads it
        # with `.get`, so absence works -- but a task dict whose keys depend on
        # which command created it is the kind of difference that later gets
        # relied on by accident. Severity is the promotion mechanism inside the
        # `fix` band; `front` is for a human overriding the plan.
        "front": False,
        "kind": "fix",
        "title": args.title,
        "why": args.why,
        "status": "todo",
        "source": "auditor",
        "severity": args.severity,
        "evidence": args.evidence or "",
    }
    data["next_id"] += 1
    data["tasks"].append(task)
    save(data)
    print(f"added FIX #{task['id']} ({args.severity}) {task['title']}")
    return 0


def _find(data, task_id: int) -> Dict[str, Any]:
    for t in data["tasks"]:
        if t["id"] == task_id:
            return t
    raise SystemExit(f"no task #{task_id}")


def cmd_start(args) -> int:
    data = load()
    already = [t for t in data["tasks"] if t["status"] == "in_progress"]
    if already and already[0]["id"] != args.id:
        raise SystemExit(
            f"#{already[0]['id']} is already in progress. Finish or block it "
            "first -- two active tasks means the loop resumes one and leaves "
            "the other looking active forever.")
    task = _find(data, args.id)
    task["status"] = "in_progress"
    save(data)
    print(f"started #{task['id']} {task['title']}")
    return 0


def cmd_done(args) -> int:
    data = load()
    task = _find(data, args.id)
    if task.get("status") == "done":
        # Before `done_seq`, repeating this command was inert. Now it would
        # re-stamp the counter and teleport an old completion to the head of
        # the record — reproducing the exact defect #91 fixed, from one
        # mistyped or repeated command, with no error and no trace. Measured:
        # re-running `done` on a feature closed two cycles earlier made
        # cadence read it as the most recent cycle and suppress FEATURE DUE.
        print(f"#{task['id']} is already done (cycle {task.get('done_seq', '?')}); "
              "refusing to re-stamp its completion order")
        return 1
    task["status"] = "done"
    if args.commit:
        task["commit"] = args.commit
    # WHEN it was completed, which the record could not otherwise say. `id` is
    # assignment order and `commit` is not orderable without shelling out to
    # git, so `cadence` sliced `done[-2:]` in INSERTION order and read whichever
    # two tasks happened to have the highest ids. Measured before this existed:
    # it reported #84 and #86 as the last two cycles while #39 and #46 had been
    # completed after both, which suppressed a true FEATURE DUE — rule 7 failing
    # in the direction that costs.
    #
    # A counter rather than a timestamp: it is the smaller thing to reason
    # about, and nothing here needs wall-clock, only order.
    task["done_seq"] = 1 + max(
        (t.get("done_seq", 0) for t in data["tasks"]), default=0)
    save(data)
    print(f"done #{task['id']} {task['title']}")
    return 0


def cmd_block(args) -> int:
    data = load()
    task = _find(data, args.id)
    task["status"] = "blocked"
    task["blocked_why"] = args.why
    save(data)
    print(f"blocked #{task['id']}: {args.why}")
    return 0


def cmd_skip(args) -> int:
    """Retire a task triage judged no longer appropriate.

    Requires a reason for the same purpose `why` is required on `add`: a week
    later a skipped task with no explanation is indistinguishable from one
    dropped by accident, and the loop would re-add it from the plan and do it.
    """
    data = load()
    task = _find(data, args.id)
    task["status"] = "obsolete"
    task["obsolete_why"] = args.why
    if args.superseded_by:
        task["superseded_by"] = args.superseded_by
    save(data)
    print(f"skipped #{task['id']}: {args.why}")
    return 0


def cmd_rewrite(args) -> int:
    """Replace a task with a corrected version, carrying everything across.

    **One command, one `save`, because the alternative loses tasks.** The
    protocol used to spell this as `skip` followed by `add`: two writes, and if
    the second failed the task was retired with no replacement -- gone from the
    queue entirely, in an unattended loop, with nothing to notice it.

    **It carries `severity`, `evidence`, `source` and `kind`.** `add` writes
    none of the first three: it has no such flags and defaults `source` to
    "plan". Since `fix` sorts first, the task triage looks at is usually an
    auditor finding, so the common rewrite destroyed the severity the sort
    depends on, the evidence the auditor gathered, and the provenance that made
    it recognisable as a finding at all.

    **And it keeps the task's place rather than jumping the queue.** The old
    row passed `--front`, which sits ahead of severity in the sort key -- so a
    rewritten `low` finding permanently outranked every queued `high` one. A
    rewrite corrects a task's wording, not its priority; `seq` is inherited so
    it sorts exactly where the original did.

    **THE ID DOES NOT CHANGE, and that is what stops cross-references
    rotting.** This used to retire the old task and issue a new id. Every
    reference to that task from anywhere else in the queue then pointed at an
    obsolete row, and the only way to correct a pointer was another rewrite,
    which moved the pointed-at id again. Measured on a real queue: one chain ran
    #109 -> #112 -> #116 -> #123, three rewrites producing four ids. And the
    task filed to fix that rot cited four dead ids itself -- three of them
    knowingly, since reporting them was its whole purpose, and a fourth that
    was renumbered under it while it waited to be taken.

    Revising in place removes the cycle rather than managing it. The prior
    wording is not lost -- it is appended to `revisions`, with the reason -- so
    the audit trail the renumbering existed to provide is kept in the one place
    a reader is already looking.

    **What this does NOT fix, deliberately:** references that are history
    rather than pointers. A task saying "#101/#102/#103 used this ground truth"
    or "#109 is obsolete (-> #112)" is correct as written, and a tool that
    rewrote those would corrupt the record it was meant to repair. Only new
    rot is prevented; the existing rows stay as they are.
    """
    data = load()
    old = _find(data, args.id)
    # `todo` only. The first version guarded `done` alone, and each of the
    # other three statuses loses something different and silently:
    #
    #   blocked      the copy is `todo` and `blocked_why` is dropped, so the
    #                parked question vanishes from `show` -- the obsolete
    #                section prints `obsolete_why`, not the `blocked_why` left
    #                on the old record -- and the loop then executes work it
    #                had explicitly refused to decide
    #   obsolete     `obsolete_why` and `superseded_by` are overwritten,
    #                destroying the skip reason `cmd_skip` requires
    #   in_progress  nothing is left `in_progress`, so step 2 stops resuming it
    #                and the crash marker is gone
    #
    # Each exit names what to do instead rather than only refusing, because the
    # loop reads this message at 3am and "no" is not an instruction.
    instead = {
        "done": "it has shipped; file a new task instead",
        "obsolete": "it was already retired; file a new task instead",
        "in_progress": f"finish it (`done {args.id}`) or park it "
                       f"(`block {args.id} --why ...`) first",
        "blocked": f"it is parked on a question for Mary -- reword the question "
                   f"in place with `block {args.id} --why \"...\"`, which "
                   "overwrites it and keeps the task visible",
    }
    if old["status"] != "todo":
        raise SystemExit(
            f"#{old['id']} is {old['status']}, and only a `todo` task can be "
            f"rewritten: {instead[old['status']]}.")

    # Everything the old code copied across -- severity, evidence, source,
    # kind, seq, front -- is kept by not moving the task at all. The one thing
    # that needs saying explicitly is what it used to say, so the correction
    # can be read against what it corrected.
    old.setdefault("revisions", []).append({
        "title": old["title"],
        "why": old.get("why", ""),
        "reason": args.reason or "triage judged the wording stale",
    })
    old["title"] = args.title
    if args.why:
        old["why"] = args.why
    # A revision is not a retirement: the task stays `todo` and keeps its id,
    # so `start`, `done` and every reference to it from another task still
    # resolve.
    for stale in ("obsolete_why", "superseded_by"):
        old.pop(stale, None)

    save(data)
    print(f"revised #{old['id']} [{old['kind']}"
          + (f"/{old['severity']}" if old.get("severity") else "")
          + f"] {old['title']}  (revision {len(old['revisions'])})")
    return 0


#: Consecutive `fix` cycles after which the loop must take a feature.
#:
#: Rule 7 of the build rubric: "no more than two validation sessions in a row".
#: A fix is a validation session in everything but name -- it ships no
#: capability a user did not have before -- and the auditor audits every commit,
#: including commits that fix its own findings, so without this the plan starves
#: behind an unbounded stream of medium and low findings. Measured after
#: fourteen cycles: 13 of 14 completed tasks were fixes.
#: How many consecutive non-feature cycles rule 7 allows before a feature is due.
#:
#: **Any non-feature counts, not just `fix`.** The predicate tested
#: `kind == "fix"`, so a `chore` reset the streak and fix/chore/fix/chore never
#: triggered while shipping nothing a user did not have before — and rule 7 is
#: about exactly that: a validation session is one that ships no new
#: capability, whatever the task was labelled. Caught on this tool's first real
#: use, where the last two cycles were a fix and the chore that added the tool,
#: and it reported "cadence is fine" with four features untouched.
#:
#: Severity deliberately does not enter. A high-severity fix ships a
#: user-visible correction and is a fair argument for resetting the streak, but
#: that case is already handled one branch earlier — an open high finding
#: outranks the cadence rule outright. Letting high fixes reset it as well
#: would double-count the same exception and reopen the path this bounds,
#: since the auditor generates high findings faster than features get built.
MAX_CONSECUTIVE_NON_FEATURES = 2


def cmd_cadence(args) -> int:
    """What the last few cycles shipped, and whether a feature is now due.

    Exists because "prefer a defect over a feature" is a good rule that starves
    the plan when applied without a bound, and the loop cannot see its own
    history without being told to look.
    """
    data = load()
    done = [t for t in data["tasks"] if t.get("status") == "done"]
    # By COMPLETION, not by id. A task rewritten by triage gets a new id at the
    # end of the record while the work it describes may be finished at any
    # time, so insertion order and completion order diverge as soon as the loop
    # does anything but work strictly front to back. A done task with NO `done_seq`
    # cannot arise from this script any more — the migration covers every
    # historical record and `cmd_done` writes one — so it would mean a stale
    # checkout or a hand-edited queue. The 0 fallback sorts the NEWEST
    # completion as the oldest, dropping it out of the window and reporting two
    # older cycles as the last two: #91's suppression, silently, again.
    # `validate` refuses that state, so this fallback exists only to keep the
    # sort total rather than to be relied on.
    done.sort(key=lambda t: (t.get("done_seq", 0), t["id"]))
    recent = done[-MAX_CONSECUTIVE_NON_FEATURES:]

    print(f"last {len(recent)} completed:")
    for t in recent:
        print(f"  #{t['id']} [{t['kind']}] {t['title'][:64]}")

    high = [t for t in data["tasks"]
            if t.get("status") == "todo" and t.get("kind") == "fix"
            and t.get("severity") == "high"]
    streak = (len(recent) >= MAX_CONSECUTIVE_NON_FEATURES
              and all(t.get("kind") != "feature" for t in recent))

    if high:
        print(f"\nA HIGH finding is open (#{high[0]['id']}). It outranks the "
              "cadence rule — take it.")
        return 0
    if streak:
        features = [t for t in _sorted_todo(data["tasks"])
                    if t.get("kind") == "feature"]
        kinds = " and ".join(dict.fromkeys(t.get("kind", "?") for t in recent))
        print(f"\nFEATURE DUE: the last {MAX_CONSECUTIVE_NON_FEATURES} cycles "
              f"shipped no new capability ({kinds}), and no high finding is open.")
        if features:
            print(f"  take #{features[0]['id']}: {features[0]['title'][:70]}")
        else:
            print("  no feature queued — add one from the plan.")
        return 0
    print("\nCadence is fine; take the top of the queue.")
    return 0


#: Repair COMMITS to one file after which the next task there must question the
#: design rather than patch it again.
#:
#: Three, because that is where the evidence sits rather than where a round
#: number does. `softcad/fab/mold.py`'s `seat_reachability` was built once
#: (2a5c581) and repaired three times (0f20d1d, 855671d, 6441edd) in under five
#: hours. Every repair passed its gate, shipped with a mutation proof, and was
#: audited into the next defect -- a proportional band, then a distance rule
#: unsound on min/max fields, then components labelled on the wrong side of a
#: parting surface. Each was a real fix. The fourth finding arrived anyway, and
#: the task asking whether the METHOD is wrong (mesh the halves and count
#: bodies, which is what every one of those audits used as its ground truth)
#: was not filed until nine seconds after the third repair landed, and has sat
#: unclaimed since -- a design question carries no severity, and the cadence
#: rule hands the loop the highest-severity finding. Three repairs happened
#: before anyone wrote the question down.
#:
#: COMMITS AND NOT TASKS, and the first version got this wrong in a way that
#: made the constant meaningless. One commit can close several findings --
#: 0f20d1d closed #95, #96, #97 and #98 together -- so counting tasks read that
#: same history as SIX repairs and would have tripped the limit after the first
#: repair commit rather than the third. The narrative the three is calibrated
#: from is in commits, so the count has to be too.
#:
#: This does not stop the work. It makes the fourth visit say so out loud.
REPAIR_LIMIT = 3

#: How far back `churn` looks. A week covers this loop's recent history without
#: counting a repair from a month ago against a file being reworked today.
#:
#: The first version defined this and never read it, so the docstring described
#: a window that did not exist and every repair ever recorded counted forever.
CHURN_WINDOW_DAYS = 7

#: Filenames a task's prose might name.
#:
#: BARE BASENAMES, because that is what findings contain. The first version
#: matched `softcad/fab/mold.py` and optionally `fab/mold.py`, and reported
#: "names no source file" for every task tried -- the queue writes
#: `measure.py:138`, `ws.py:2989`, `mold.py:374-384`. A tool that reads the
#: prose people write beats one that reads the prose they should have written.
#:
#: PRODUCT CODE ONLY, and that exclusion is the difference between a signal and
#: a false alarm. An earlier version counted `tests/` and reported
#: `tests/test_api.py` at twenty commits in a week, demanding a design review
#: -- but a test file gains a function every time anything ships, which is the
#: system working rather than a site being repaired.
_FILENAME = re.compile(r"\b([A-Za-z_][\w-]*\.(?:py|tsx|ts))\b")


def _named_paths(text: str):
    """Repo-relative product files named in a task's prose.

    A basename is resolved against the tree, and an ambiguous one is dropped
    rather than guessed: two files sharing a name would make the count mean
    whichever the glob happened to return first.
    """
    roots = [ROOT / "softcad", ROOT / "frontend" / "src"]
    found = set()
    for name in set(_FILENAME.findall(text)):
        if name.startswith("test_"):
            continue
        matches = [q for root in roots if root.exists()
                   for q in root.rglob(name) if "__pycache__" not in q.parts]
        if len(matches) == 1:
            found.add(matches[0].relative_to(ROOT).as_posix())
    return sorted(found)


def cmd_churn(args) -> int:
    """How often the code this task names has already been REPAIRED.

    Run before claiming a `fix`. The loop's failure mode is not that it patches
    a defect badly -- in the case this was written for, every repair was
    correct, gated and mutation-proved -- it is that it will patch the same
    eleven lines indefinitely, because each repair is audited and each audit
    finds the next thing. Nothing in the protocol notices that the SITE, rather
    than the task, is what keeps coming back.

    **Repair commits, not every commit, and the difference is the whole tool.**
    Counting every commit made the first run demand a design review of
    `softcad/api/ws.py` -- 3147 lines, touched by five of the seven features
    that have shipped -- and of `tests/test_api.py`, which had twenty commits in
    a week. A repair is a commit that closed at least one `fix` task, which the
    queue already knows because `done --commit` writes the sha. Features and
    chores do not count, so a file growing is not mistaken for a file being
    fought.

    Grouped BY COMMIT rather than by task, because one commit can close several
    findings: 0f20d1d closed four at once, and counting tasks read the history
    the limit is calibrated from as six repairs instead of three.

    It prints the repairs with their titles rather than only a number, because
    three repairs to one function is a design smell and three unrelated repairs
    to a hub file is a Tuesday, and only a reader can tell those apart. It does
    not refuse: whether a design is wrong is a judgement, and this exists to
    make sure the judgement is asked for.
    """
    import subprocess

    data = load()
    task = _find(data, args.id)
    text = " ".join(str(task.get(k, "")) for k in ("title", "why", "evidence"))
    paths = _named_paths(text)
    if not paths:
        print(f"#{task['id']} names no product file, so there is nothing to count.")
        return 0

    repairs = [t for t in data.get("tasks", [])
               if t.get("status") == "done" and t.get("kind") == "fix"
               and t.get("commit")]

    # One commit can close several findings, so the tasks are grouped by the
    # commit that closed them: the unit is the repair, not the paperwork.
    by_commit = {}
    for t in sorted(repairs, key=lambda x: x.get("done_seq") or 0):
        by_commit.setdefault(t["commit"], []).append(t)

    recent = subprocess.run(
        ["git", "log", f"--since={CHURN_WINDOW_DAYS}.days.ago", "--format=%H %h"],
        cwd=ROOT, capture_output=True, text=True).stdout.split()

    hot = []
    for path in paths:
        if not (ROOT / path).exists():
            continue
        touched = {}
        for sha, tasks in by_commit.items():
            if sha not in recent:
                continue
            changed = subprocess.run(
                ["git", "show", "--name-only", "--format=", sha],
                cwd=ROOT, capture_output=True, text=True).stdout.split()
            if path in changed:
                touched[sha] = tasks
        mark = "   <-- at the repair limit" if len(touched) >= REPAIR_LIMIT else ""
        print(f"  {path}: {len(touched)} repair commits in "
              f"{CHURN_WINDOW_DAYS} days{mark}")
        for sha, tasks in touched.items():
            ids = ", ".join(f"#{t['id']}" for t in tasks)
            print(f"      {sha} {ids} {tasks[0]['title'][:70]}")
        if len(touched) >= REPAIR_LIMIT:
            hot.append(path)

    if hot:
        print(f"\nREPAIR LIMIT REACHED: {', '.join(hot)}")
        print("Read the titles above. If they are the same site being fought, "
              "say why the DESIGN is right before patching it again, or file "
              "the design question and take that instead -- see rule 10 in "
              ".claude/LOOP.md. If they are unrelated repairs to a shared "
              "module, say so and proceed.")
    else:
        print("\nBelow the repair limit; proceed.")
    return 0


def cmd_unblock(args) -> int:
    """Record the answer to a parked question and return the task to the queue.

    **The gap this fills.** `block` exists because the loop must not guess when
    an assumption would reorder the roadmap, and it worked: two questions sat
    parked for days rather than being answered by a machine that could not
    answer them. But nothing could record the reply. The only routes back were
    `skip`, which says the work stopped being right when it did not, and
    `rewrite`, which refuses a blocked task by design so a parked question
    cannot be silently reworded into an instruction.

    So an answered question had nowhere to go, and the answer would have lived
    in a chat message that the next session never reads. The decision is
    prepended to the `why` rather than replacing it: what was asked is as much
    of the record as what was decided, and a builder three cycles from now needs
    the question to understand why the task is shaped the way it is.
    """
    data = load()
    task = _find(data, args.id)
    if task["status"] != "blocked":
        raise SystemExit(
            f"#{task['id']} is {task['status']}, not blocked: only a parked "
            "question has an answer to record.")

    question = task.pop("blocked_why", "")
    task["decision"] = args.decision
    task["decided_on"] = args.on or _date.today().isoformat()
    task["why"] = (f"DECIDED {task['decided_on']}: {args.decision}\n\n"
                   f"THE QUESTION AS PARKED, kept because it is half the "
                   f"record: {question}\n\n{task.get('why', '')}")
    task["status"] = "todo"
    save(data)
    print(f"unblocked #{task['id']}: {args.decision[:120]}")
    return 0


def cmd_validate(args) -> int:
    problems = validate(load())
    for p in problems:
        print(f"! {p}")
    print("queue is sound" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("show"); p.add_argument("--limit", type=int, default=8)
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("add")
    p.add_argument("title")
    p.add_argument("--why", required=True)
    p.add_argument("--kind", choices=KINDS, default="feature")
    p.add_argument("--source", default="plan")
    p.add_argument("--front", action="store_true")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("audit-finding")
    p.add_argument("title")
    p.add_argument("--why", required=True)
    p.add_argument("--severity", choices=("high", "medium", "low"), default="medium")
    p.add_argument("--evidence", default="")
    p.set_defaults(func=cmd_audit_finding)

    p = sub.add_parser("start"); p.add_argument("id", type=int)
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("done")
    p.add_argument("id", type=int); p.add_argument("--commit", default="")
    p.set_defaults(func=cmd_done)

    p = sub.add_parser("block")
    p.add_argument("id", type=int); p.add_argument("--why", required=True)
    p.set_defaults(func=cmd_block)

    p = sub.add_parser("skip")
    p.add_argument("id", type=int)
    p.add_argument("--why", required=True)
    p.add_argument("--superseded-by", default="",
                   help="commit sha or task id that already did this")
    p.set_defaults(func=cmd_skip)

    p = sub.add_parser("rewrite")
    p.add_argument("id", type=int)
    p.add_argument("title", help="the corrected title")
    p.add_argument("--why", default="", help="corrected reason; the old one is kept if omitted")
    p.add_argument("--reason", default="", help="why the old wording was stale")
    p.set_defaults(func=cmd_rewrite)

    p = sub.add_parser("cadence"); p.set_defaults(func=cmd_cadence)

    p = sub.add_parser("churn"); p.add_argument("id", type=int)
    p.set_defaults(func=cmd_churn)

    p = sub.add_parser("unblock")
    p.add_argument("id", type=int)
    p.add_argument("--decision", required=True)
    p.add_argument("--on", default=None, help="ISO date, defaults to today")
    p.set_defaults(func=cmd_unblock)

    p = sub.add_parser("validate"); p.set_defaults(func=cmd_validate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
