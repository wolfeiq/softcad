# Default test gate

Use the repository virtual environment. On Windows:

```powershell
.venv\Scripts\python.exe scripts/default_gate.py --plan
.venv\Scripts\python.exe scripts/default_gate.py --run
.venv\Scripts\python.exe scripts/default_gate.py --status
```

`--plan` collects `tests` with `not slow and not solve`; it executes no test
bodies. `--run` creates a plan if needed, then executes one pytest child at a
time, at most eight test files per group by default. `--max-files` controls a
new plan's bound. A large individual test file remains a single group; this is
not a memory or duration guarantee. Exact ordered node IDs and group files are
stored in `.solve-tier/default-gate/plan.json`.

Each resume checks source, interpreter, installed distribution versions,
selected runtime environment and fresh collection against the frozen plan.
Git-tracked and untracked nonignored files are hashed; WORKLOG.md and
.claude/queue.json are excluded for bookkeeping. Git-ignored files are outside
this identity contract. Source symlinks are refused. The fingerprint records
dependency versions, not a cryptographic inventory of installed package bytes.
Do not change ignored inputs or installed packages in place during a run.

Child environment removes inherited `PYTEST_*`, `SOLVE_*` and
`SOFTCAD_GATE_*` settings, disables external plugin autoload, overrides pytest
addopts and forces OMP/OpenBLAS/MKL threads to one. Repository conftest hooks
still run. Collection and execution use the same explicit marker selection.

Before each numerical child, process inspection must succeed and find no other
Python/PyPy process except the runner and its ancestors. Stop the local backend
and unrelated workers yourself after their work is safely finished. The runner
never kills them. Keep the machine exclusive throughout: a process snapshot
cannot prevent an unrelated worker starting later. Collection-only planning is
available while another worker is running.

Each child has separate output and JSON phase evidence. A successful exit alone
does not earn credit: exact collection and complete setup/call/teardown reports
are required. Skips, xfails and non-strict xpasses are counted separately from
passes; collection-level skips retain their reasons. Review these outcomes
before declaring release acceptance. `complete` means every selected group has
accounted successful child evidence, not that every test passed without skips.

After interruption, repeat `--run`; verified completed groups are retained and
unfinished groups run again. Changed source or selection refuses resume. Use
`--fresh --plan` to archive the old evidence directory and start a new manifest.
An existing `.solve-tier/default-gate.lock` refuses overlapping runners. A crash
can leave it behind; inspect its recorded PID and confirm the owner and children
have stopped before manually removing that lock. Never clear an active lock.

`--status` validates saved reports and source identity without executing tests.
Read its JSON status: incomplete evidence is not a passing gate. This runner
does not replace frontend check/build/lint, the gripper example, explicit
slow/solve validation, real geometry/export acceptance or physical evidence.
