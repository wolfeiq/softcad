# The autonomous build loop

An hourly nudge drives this. Each firing runs the protocol below, top to bottom.
It is written down here rather than living in the cron prompt so that it is
version-controlled, reviewable by Mary, and identical on every firing — a
protocol that drifts because it lives in a prompt someone retyped is how a
week-long loop ends up doing something nobody chose.

**Mary is away for a week and is not answering questions.** That does not make
guessing safe. See *When to stop* below.

---

## Every firing

### 1. Orient before acting

```bash
cd /c/Users/mothe/Documents/softcad
python scripts/workqueue.py show          # exits non-zero if the queue is unsound
git status --short                    # a dirty tree means the last run was cut off
git log --oneline -3
git status -sb | head -1              # ahead of origin is EXPECTED, see below
```

If `workqueue.py show` reports problems, fix the queue first. It is committed, so
`git checkout .claude/queue.json` restores the last good state.

If the working tree is dirty, the previous firing was interrupted mid-task.
Decide from the diff whether to finish it or `git checkout` it. Do not start
something new on top of a half-finished change.

**Being ahead of origin is the normal state and is not a problem to fix.** The
loop commits and never pushes (step 5), so the gap grows by design, one or two
commits per cycle. Do not push to close it. The only thing worth noticing here
is the opposite: a tree that is NOT ahead after a cycle that committed would
mean the commit did not happen.

This paragraph used to say a gap meant a failed push and to push before doing
anything else. That instruction is withdrawn; it would have overridden step 5's
standing rule on the next firing after it was written.

### 2. Is a task in progress?

Resume it. Do not pick up anything new, and do not re-run triage on it — it was
triaged when it was claimed, and re-triaging half-finished work invites a `skip`
verdict on something already half-built.

Exactly one task may be `in_progress`, and `workqueue.py` enforces that.

**A firing never interrupts work in flight.** Cron jobs fire only while the
session is idle, never mid-query, so a firing that comes due during a task waits
until that task's turn ends. This step is what handles the other half: work that
spans more than one turn is picked up and continued rather than restarted. The
two together are why a task is claimed with `start` before the first edit — see
3b.

### 3. Is the queue empty?

Choose the next task from the plan and add it. The plan, in priority order:

1. **`PROBLEMS.md`** — anything in section A that is still open.
2. **`~/.claude/plans/ok-yes-gp-step-gentle-panda.md`** — the phased plan Mary
   approved. Phase 1 is done. Phase 2 is Stage 1 (done) and Stage 3 (begun).
   Phase 3 is the measurement loop. Phase 4 is the tier extensions.
3. **`PRODUCT.md`** — the nine stages, for anything the above does not cover.

Prefer, in this order: a defect over a feature; wiring existing tested physics
to the app over writing new physics; a user-facing capability over
infrastructure. That last one is rule 7 of the build rubric and it exists
because sessions 88–110 of this project added no user-facing capability at all.

### 3a·i. Rule 7: a feature every third cycle, at minimum

**"A defect over a feature" is not unconditional, and taken as such it starves
the plan.** The auditor audits every commit, including commits that fix its own
findings, so infrastructure work regenerates faster than it closes. Measured
after fourteen cycles: 13 of 14 completed tasks were fixes, 16 of 20 queued
were auditor findings, none were high severity, and all four plan features were
untouched. That is the same shape as sessions 88–110 — a fifth of the project
spent on measurement apparatus, no user-facing capability — which is the
history rule 7 was written against.

So, before picking up a `fix`:

```bash
python scripts/workqueue.py cadence
```

It reports the last few completed tasks. If the **two most recent are both
fixes**, take the highest-priority `feature` instead — unless a `high`-severity
finding is open, which still outranks everything. Low and medium findings wait;
they are real and they are not urgent, and a week of them with nothing shipped
is a worse outcome than a known cosmetic defect.

Rule 7's other half applies too: a cycle that ships no user-facing capability
should say so in its first line, rather than reading like progress.

### 3a. Ask triage whether it is still the right task

Before claiming anything, hand the top task to the triage agent:

> Use the Agent tool with `subagent_type: "triage"`. Give it the task's id,
> title and `why` verbatim. If that returns "Agent type 'triage' not found",
> fall back to `general-purpose` opening with *"Read `.claude/agents/triage.md`
> and follow it exactly as your brief."*

Act on its verdict:

| verdict | do this |
|---|---|
| `proceed` | continue to 3b |
| `skip` | `workqueue.py skip <id> --why "<reason>" --superseded-by "<superseded_by>"`, then take the next task and triage that one |
| `rewrite` | `workqueue.py rewrite <id> "<rewrite_to>" --why "<corrected_why>" --reason "<reason>"`, then triage it again |
| `block` | `workqueue.py block <id> --why "<blocked_question>"`, then take the next task |

Each verdict is **one command and one atomic write**, so a verdict cannot
half-apply. That is why `rewrite` is its own subcommand rather than a `skip`
followed by an `add`: two writes, and if the second failed the task was retired
with no replacement — gone from the queue entirely, in an unattended loop, with
nothing to notice.

**A rewrite keeps the task's id.** It revises in place and appends what the
task used to say to `revisions`, so `#94` stays `#94` however many times triage
corrects it. It used to retire the old row and issue a new id, and that quietly
rotted the queue: every reference to a task from anywhere else pointed at an
obsolete row, and correcting a pointer meant another rewrite, which moved the
pointed-at id again. One chain ran `#109 -> #112 -> #116 -> #123`: three
rewrites producing four ids, two of them wording corrections and one — the
step to #123 — a real change of the fix the task prescribed. The task filed to
fix the rot cited four dead ids itself: three knowingly, as the rot it was
reporting, and a fourth that died under it while it waited.

`rewrite` carries `kind`, `severity`, `evidence`, `source` and the task's place
in the queue across by itself. Do not re-file a rewritten task through `add`:
`add` has no `--severity` and no `--evidence` and defaults `--source` to `plan`,
so the common case — rewriting an auditor finding, since `fix` sorts first —
destroyed the severity the sort depends on and the evidence that justified it.
And passing `--front` outranks severity in the sort key, which let a rewritten
`low` finding jump every queued `high` one.

**Why this is worth a subagent every cycle.** The queue is written days before
it is executed. A task can stop being right without anyone recording it: a later
commit did it under another name, the `PROBLEMS.md` entry it cites was closed, a
file it names was renamed, or an auditor `fix` ahead of it invalidates the
approach. Executing a stale task wastes a cycle at best; at worst it reverts
working code, because the task describes a world that no longer exists.

Triage is calibrated to answer `proceed` and does not redesign the work — a gate
that second-guesses every task never builds anything, and that failure looks
like diligence from outside.

### 3a·ii. Rule 10: a site repaired three times gets its design questioned

Before claiming a `fix`:

```bash
python scripts/workqueue.py churn <id>
```

It counts REPAIR COMMITS to the files the task names — commits that closed at
least one `fix` task, within `CHURN_WINDOW_DAYS` — and prints their titles and
the findings each closed.

The unit is the commit and not the task, because one commit can close several
findings: `0f20d1d` closed four at once, so counting tasks reads `fab/mold.py`
as six repairs where the history is three.

**Three repairs to one file is not a rule against fixing it.** It is a rule
against fixing it *without saying why the design is right*. The case this was
written for: `fab/mold.py`'s `seat_reachability` was built once and repaired
three times in under five hours. Every repair was correct, gated and mutation-proved,
and every one was audited into the next defect — a proportional band, then a
distance rule unsound on min/max fields, then components labelled on the wrong
side of the parting surface. The task asking whether the *method* was wrong —
mesh the halves and count bodies, which is what every one of those audits used
as its own ground truth — was not filed until nine seconds after the third
repair landed, and has sat unclaimed since, because a design question carries
no severity and 3a·i hands the loop the highest-severity finding instead. Three
repairs happened before anyone wrote the question down, which is the part this
rule is meant to change.

So when `churn` says the limit is reached, read the titles it prints and do one
of two things:

- they are the same site being fought → **file the design question and take
  that instead**, or state in the commit why the design is right and patch on
- they are unrelated repairs to a shared module — `api/ws.py` and
  `components/Viewport.tsx` collect these by being hubs — → say so in one line
  and proceed

Either way it is written down. The failure this closes is not a bad repair; it
is thirty cycles of good repairs to something that needed rethinking.

### 3b. Claim the task before touching anything

```bash
python scripts/workqueue.py start <id>
```

**Do this before the first edit, not after.** `start` is the only thing that
sets `in_progress`, and `in_progress` is what makes three separate mechanisms
work: step 2 resumes instead of restarting; the double-active guard refuses a
second concurrent firing; and a run killed between the commit and
`workqueue.py done` is recognisable afterwards rather than looking like an
untouched `todo` whose work is already committed. Skip it and the next firing takes
the same task and does it again — which is the exact failure the queue exists to
prevent.

### 4. Do the work

Follow the build rubric in `ROADMAP.md` ("How this gets built"), all nine rules.
Rule 9 is the gate before every commit:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SOLVE_FAILURE_LOG=/tmp/failures.tsv

python scripts/default_gate.py --plan  # collection only; frozen manifest
python scripts/default_gate.py --run   # serial bounded groups; matching-input resume
python examples/gripper_finger.py
cd frontend && npm run build && npm run lint && npm run check
```

**The three thread variables are part of the gate, not advice.** The default
runner sets them for its children; retain them for separate examples and
slow/solve checks. Keep the numerical machine exclusive: the runner refuses
other Python processes but cannot prevent a worker starting after its snapshot.
Its probe writes each test phase; the runner writes atomic group checkpoints
under `.solve-tier`.
The runner removes inherited `SOLVE_*` settings to prevent accidental sharding;
`SOLVE_FAILURE_LOG` remains useful for separate direct pytest runs. See
`docs/DEFAULT_GATE.md` for identity checks, skipped outcomes and recovery.

Every new capability needs a test that drives it **over the wire** — a
WebSocket message or an HTTP route — not at the Python layer. A capability that
stops at the API boundary is the bug most of this project's recent work has been
about.

Every regression test must be confirmed to fail without its fix. Break the fix,
watch the test fail, restore it. A regression test that passes against the bug
it describes is worse than none.

### 4b. Rule 11: check the claims before they become history

**After the gate is green and before `git commit`**, hand the diff and the
commit message you are about to use to the claim checker:

> Use the Agent tool with `subagent_type: "claim-check"`. Give it the output of
> `git diff` (staged and unstaged), and the full text of the commit message.
> Tell it which commands you already ran, so it does not repeat them.
>
> **If that returns "Agent type 'claim-check' not found"**, the session started
> before `.claude/agents/claim-check.md` existed — agent definitions are read
> at session start, so a file added mid-session is not registered until a
> restart. Fall back to `subagent_type: "general-purpose"` and open with:
> *"Read `.claude/agents/claim-check.md` and follow it exactly as your brief."*
> Same check, one extra hop. This happened on its first run.

Fix anything it returns, then commit. If it reports `CLEAR`, commit.

**Why this is a separate step from the auditor, which already exists.** The
auditor runs *after* the commit and is the right shape for defects in code:
those stay fixed once found. It is the wrong shape for defects in PROSE.
A false sentence caught three cycles later is already in the log, already in a
docstring the next reader trusts, and already the input to the reasoning that
produced the next two commits — and correcting it costs a second commit that
also has to be audited, which is how one wrong number becomes three cycles of
work.

**The evidence this is a real class and not a worry.** One session shipped six:
a duration stated as `3h17m` whose four component numbers were in the same
sentence and sum to 3h50m26s; "the RNG hash is identical in both runs" written
with the two differing hashes two lines below it; a grep quoted over
`softcad/geom`, which does not exist; 43.65 mm described as an obstacle pushing
a mesh apart when the fixture had no support and it was a free body being
launched, the real deformation being 1.18 mm; "a feature thinner than a cell is
OVERESTIMATED" when a strut thin in two axes reads −100%; and `retained: True`
described as taking down a panel that cannot receive the message at all. Every
one had its contradiction on screen at the moment of writing. Not one needed
cleverness to catch — each needed one command, and the command was not run
because the sentence felt true.

Claims are cheap to write and expensive to unwrite. This step is the only one
in the protocol that runs on what the commit SAYS rather than what it does.

### 5. Commit. Every feature. No exceptions. **Never push.**

```bash
git add -A
git commit -F <message file>
```

Then mark it done and record the commit:

```bash
python scripts/workqueue.py done <id> --commit $(git rev-parse --short HEAD)
git add .claude/queue.json && git commit -m "queue: #<id> done"
```

**Commit** after every feature. **Never push — Mary pushes, or asks for a push.**

This is a standing instruction from her, dated 2026-09-12, and it overrides the
rule that used to live here. `git push` is not part of any cycle. Not at the
end of a task, not at the end of a day, not when something feels important
enough. If a cycle produces something she should see, say so in the report and
leave it committed; she will ask.

**Committing is unchanged and still mandatory.** Every property the loop depends
on is a property of the COMMIT: a killed cycle is recognisable because the work
is committed, `workqueue.py done --commit <sha>` records which commit closed a
task, and `git status --short` being clean at step 1 is what says the previous
firing finished. None of that involves a remote.

The rule this replaces said to push after every feature because a loop that
batches its pushes "loses everything since the last one when the session dies".
That was false and it cost real money. Git is distributed — a local commit is
durable the moment it is written. Session death, a killed terminal and an
unannounced Windows Update reboot all happened in this project's first two days
and destroyed none of it; the 2026-09-11 reboot lost nothing because the work
was committed, and that it had also been pushed was incidental. What pushing
protects against is losing the disk, and that is Mary's call to make, not the
loop's.

What it cost: `on: push` triggers CI, and the loop commits twice per cycle — the
work, then the queue — so it fired a full CI run roughly every twenty minutes,
about half of them for `queue.json` edits no test reads.

### 6. Hand the diff to the auditor

Immediately after committing, spawn the auditor and **do not wait for it**:

> Use the Agent tool with `subagent_type: "auditor"` and a prompt naming the
> commit just made.
>
> **If that returns "Agent type 'auditor' not found"**, the session started
> before `.claude/agents/auditor.md` existed — agent definitions are read at
> session start, so a file added mid-session is not registered until a restart.
> Fall back to `subagent_type: "general-purpose"` and open the prompt with:
> *"Read `.claude/agents/auditor.md` and follow it exactly as your brief."*
> Same audit, one extra hop. Do not skip the audit over this.

When it returns, add each finding to the queue:

```bash
python scripts/workqueue.py audit-finding "<title>" --why "<why>" \
    --severity high --evidence "<evidence>"
```

Findings are `kind: fix`, which sorts ahead of every queued feature
automatically. That is what "put it at the front" means here — no reordering.

Then commit the queue. (Not push — see step 5.)

### 7. Report, briefly

One short paragraph: what was done, what the auditor said, what is next. Then
stop. The next firing picks it up.

---

## When to stop and leave a question

Rule 8 of the rubric says to stop and ask when an assumption would reorder the
roadmap. Mary being away does not repeal that — it means **park it**, not guess
it:

```bash
python scripts/workqueue.py block <id> --why "<the question, and both options>"
```

A blocked task stays visible in `workqueue.py show` and is the first thing Mary sees
on her return. Guessing instead would produce a week of work built on a choice
she never made.

Park rather than guess when:

- The work would **delete or replace a working, validated subsystem** — Tier 2,
  the JAX kernels, TetGen. `PRODUCT.md` says explicitly not to do that on the
  strength of that document alone.
- It needs a **paid licence, a new heavy dependency, or a cloud service**.
- It needs **measured material data**, which this project does not have.
- Two readings of the plan give materially different work.
- The same task has failed **twice**. Do not attempt it a third time; block it
  with what happened both times.

## Standing constraints

- **Single-threaded, always.** `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  MKL_NUM_THREADS=1`. This laptop has crashed under parallel numeric work.
- **Never run the `slow`/`solve` tier in the loop.** Measured at **3h51m** on this
  laptop via `scripts/solve_tier.py`, which runs it in four resumable chunks. It has
  completed exactly once, on 2026-09-12, and that run found a real defect. It still needs a
  machine to itself and still must not run inside a cycle. (This read "roughly six hours and
  has never completed" until 2026-09-13; both halves were false by then — the six hours was
  an extrapolation from a GitHub runner that died at 48%.)
- **Do not run two heavy Python processes at once.**
- **Never edit a file while a suite is running against it.** The result then
  describes a tree that no longer exists. Stop the run instead.
- **Do not `git push --force`, rebase pushed history, or touch `main` on the
  remote except by fast-forward.**
- Keep `README.md`'s test counts current; `test_readme_honesty.py` enforces it
  and will fail the gate otherwise.

---

## If the loop stops

It will, and the design assumes it. `CronCreate` jobs live in the Claude
session's memory: they die when the session ends, when the terminal closes, and
when the laptop sleeps long enough to drop it. They also auto-expire after seven
days by design.

**Nothing is lost when that happens.** The queue is committed, so the state at
the last firing is on disk in `.git` — which survives the session, the terminal
and a reboot. It is not on GitHub unless Mary has asked for a push. Restarting costs one message:

> Read `.claude/LOOP.md` and restart the hourly build loop.

Whoever picks it up should re-create the cron job — hourly, on an off-minute —
with a prompt that points at this file rather than restating it.

**How to tell it stopped rather than finished:** `git log --oneline -5` on
`main`. A loop that is running commits something most hours. A loop that
stopped leaves its last commit and a queue with a task still `in_progress`.
That stale `in_progress` is the marker, and step 2 of this protocol picks it up
and resumes rather than starting fresh.

**What Mary sees on her return**, in the order worth reading:

```bash
python scripts/workqueue.py show     # read the BLOCKED block at the bottom first
git log --oneline origin/main        # what actually landed
```

Anything `blocked` is a decision the loop refused to make on her behalf.
