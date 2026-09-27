# Repository audit — 2026-09-27

The repository has substantial CAD and simulation functionality, but it does not yet meet the approved swimmer goal. This audit found eleven reproducible correctness defects, including cases where results are displayed for the wrong design or an accurate solve silently omits contact. Passing the existing checks does not cover these failures.

Scope: working tree initially at `556c15d`, including all pending changes. The reviewed pending work was committed as `af2be32`. The findings below record the audited state; implementation progress is noted separately below.

## Implementation update — swimmer usability pass

All eleven findings now have implementation changes and regression coverage: project path containment; explicit accurate-solver contact refusal; immutable/revision-checked jobs; frontend project/result isolation; warning-capture lifetime handling; development API routing; error cleanup; durable undo/redo; P2 material Poisson ratios; and positioned pattern instances. Warning lifecycle isolation covers the application’s own capture windows; arbitrary foreign global warning contexts with crossing lifetimes remain outside that contract.

The app also has an editable swimmer starter and all six static flotation controls. Browser verification covered every analysis, salinity controls, sealed/flooded cavities, cancellation, project switching and edit/undo. The displayed HTML report link was fetched and its contents checked over HTTP; all six immediate HTML exports also have wire-level regression coverage. Existing qualification design questions #61, #246 and #262 remain open; this pass does not claim swimming propulsion, collapse resistance, or measured-material validation. The historical reproductions below describe the pre-fix behavior.

Implementation validation: **1,710 default tests passed, one Windows symlink test skipped**, reconciled across serial batches and targeted reruns after fixture/source-check updates. The focused core run passed 40 tests, including two marked P2 tests; frontend build, lint and checks passed, including 18 executable store/route checks. The documented STL example remains watertight. The full `slow`/`solve` tier was not run, so these results do not satisfy the mesher migration's full physics-validation prerequisite. Independent code review returned no new findings.

## Pending changes assessed and committed

- `softcad/warncapture.py`: the change to deliver each warning to every enclosing collector is correct for nested compiles. Each collector receives one entry; forwarding still happens once.
- `softcad/tree/document.py`: associated comments now describe propagation rather than containment.
- `tests/test_warncapture.py`: retained the nesting and forwarding checks. Strengthened the new integration test, which originally created an empty clone and emitted a warning manually: it now compiles a real seeded Gripper clone on a worker and checks both the node notes and the solve notes. Restoring the old dispatcher in memory makes this test fail for the intended reason.
- `README.md`: corrected the pending test-count edit against actual collection: **1,838 total; 1,645 default; 193 marked solve/slow**.
- `.claude/queue.json`: preserved the expanded reasoning, completed #303, and folded #304/#305 into it. Queue validation passes.
- `rows.pkl`: preserved and committed as requested. Opcode inspection found only primitive numeric/container data, with no executable pickle reconstruction opcodes; its physical meaning/provenance was not independently established.

There is a separate, preexisting concurrency defect in warning capture, documented as finding 6. It is present both before and after the committed propagation fix.

## Historical confirmed defects

P1 means high priority because it can corrupt files or silently misrepresent a simulation/design. P2 means an important functional or correctness defect. These are audit priorities, not claims that every path is deployed publicly.

### 1. P1 — Project IDs can escape the storage directory

Location: [store.py:221](C:/Users/mothe/Documents/softcad/softcad/api/store.py:221), project deletion and loading.

The store builds paths from an unchecked project ID. On Windows, a request to `DELETE /projects/..%5coutside` returned HTTP 200 and deleted a disposable `outside.json` one directory above the configured project directory. The reproduction used only audit-created fixtures. Exposure is limited by server filesystem permissions and API accessibility, but this is a real directory traversal, not a theoretical path concern.

Required change: validate IDs against the generated ID format and enforce resolved-path containment for every load/save/delete operation.

### 2. P1 — Accurate solvers silently ignore contact

Location: [tier2.py:1119](C:/Users/mothe/Documents/softcad/softcad/sim/tier2.py:1119), [p2.py:313](C:/Users/mothe/Documents/softcad/softcad/sim/p2.py:313), [ws.py:550](C:/Users/mothe/Documents/softcad/softcad/api/ws.py:550).

The accurate path receives Contact/SelfContact boundary conditions but implements neither their effect nor a refusal. A numerical tetrahedron reproduction produced identical positions with and without an obstacle, reported convergence, and penetrated the obstacle by **0.114410 mm** after starting outside it.

Required change: reject unsupported boundary conditions explicitly until contact is implemented and validated in the accurate tiers. Switching fidelity must not silently remove the environment.

### 3. P1 — A solve completed after an edit is falsely marked current

Location: [ws.py:816](C:/Users/mothe/Documents/softcad/softcad/api/ws.py:816).

The geometry/loads are captured before the worker runs, but `SolveSnapshot.document_json` is read after it finishes. Edits remain enabled during solving. A controlled delayed-worker reproduction edited the document while the solve was pending: the returned old result was stamped with the new document JSON, so the freshness check would accept it. Mutation invalidation is undone when the worker returns.

Required change: capture a document revision and immutable inputs before starting, then discard results if that revision changed. Apply the same lifecycle rule to analyses and multiple connections.

### 4. P1 — Switching projects retains the previous project's results

Location: [store.ts:205](C:/Users/mothe/Documents/softcad/frontend/src/store.ts:205), [Viewport.tsx:727](C:/Users/mothe/Documents/softcad/frontend/src/components/Viewport.tsx:727).

`connect()` clears mesh and solve state but retains animation, material comparison, analysis, and playback state. The viewport prioritizes the retained animation/comparison over a newly received mesh. Executing the real store with a mocked WebSocket reproduced project A's animation and analysis still present after project B's document and mesh arrived.

Required change: reset all project-owned state and ignore events from obsolete sockets.

### 5. P1 — Geometry edits leave obsolete analyses visible

Location: [store.ts:487](C:/Users/mothe/Documents/softcad/frontend/src/store.ts:487), [store.py:153](C:/Users/mothe/Documents/softcad/softcad/api/store.py:153).

Edits, additions, root changes, undo, and redo clear deformation state but retain `analysis`. The server clears retained reports, while the UI continues displaying their old numbers and export links. Real-store reproduction retained the analysis and buoyancy export link after a size edit.

Required change: invalidate analysis state with every document mutation and reject responses from superseded requests.

### 6. P2 — Overlapping warning captures can still lose solver caveats

Location: [warncapture.py:178](C:/Users/mothe/Documents/softcad/softcad/warncapture.py:178).

Each capture independently restores process-global warning state. Deterministic events on CPython 3.13.4 produced: A enters, B enters and warns, A exits, B warns again. B collected the first warning but lost the second while its capture was still active. Both HEAD before the change and the reviewed working tree behaved this way. Existing thread tests emit their warnings before either capture exits and miss this lifecycle.

Required change: manage the process handler/filter lifecycle across overlapping captures and add a regression test for out-of-order exits.

### 7. P2 — Describe and accuracy envelopes fail in the documented dev setup

Location: [vite.config.ts:8](C:/Users/mothe/Documents/softcad/frontend/vite.config.ts:8), [api.ts:23](C:/Users/mothe/Documents/softcad/frontend/src/api.ts:23).

The Vite proxy omits `/describe` and `/envelopes`. An actual Vite server using the repository configuration returned **200 text/html**, beginning with `<!doctype html>`, for both `/describe/options` and `/envelopes`. JSON parsing fails; the catches silently remove the Describe form and accuracy strip.

Required change: proxy both API prefixes and cover route availability in an integration check.

### 8. P2 — An analysis refusal leaves the panel stuck busy

Location: [store.ts:323](C:/Users/mothe/Documents/softcad/frontend/src/store.ts:323).

The error handler clears solving/animation state but leaves `analysisRunning` and its progress intact. Asking for strain margin before solving produces the expected refusal but leaves analysis controls disabled until Cancel. Reproduced against the real store.

Required change: terminate the relevant analysis state on error, preferably using request IDs so unrelated errors cannot cancel another operation.

### 9. P2 — Undo/redo results are not persisted

Location: [ws.py:199](C:/Users/mothe/Documents/softcad/softcad/api/ws.py:199).

Undo and redo update the in-memory document without saving it. Reproduction: commit an edit, undo it, then load from a fresh ProjectStore. The running instance has the original document, but the reopened store has the edited document. A backend restart therefore reverses the user's undo.

Required change: persist successful undo/redo transitions.

### 10. P2 — P2 ignores the physical Poisson ratio when explicitly requested

Location: [p2.py:291](C:/Users/mothe/Documents/softcad/softcad/sim/p2.py:291).

The adjacent contract says `poisson_override=None` uses the material value. Instead it substitutes 0.45 and never reads the mesh's Poisson-ratio field. With a material ratio of 0.2, a small-load tetrahedron gave **0.035707 mm** for either None or 0.45 and **0.076379 mm** for explicit 0.2; all converged. Heterogeneous ratios cannot be honored through this branch.

Required change: preserve the numerical default while making explicit None use the material field, consistent with P1 semantics.

### 11. P2 — Patterns lose geometry for positioned source features

Location: [ops.py:217](C:/Users/mothe/Documents/softcad/softcad/fields/ops.py:217), [ops.py:233](C:/Users/mothe/Documents/softcad/softcad/fields/ops.py:233).

The coordinate folds assume the linear source is centered at zero and the circular source is in the zero-angle sector. A 2 mm box centered at x=20, patterned three times with 10 mm spacing, returned SDF values **[19, 9, -1]** at intended centers x=20,30,40: two instances disappeared. A sphere at (0,10,0), circularly patterned four times, returned approximately **+13.142** at all expected centers.

Required change: evaluate transformed copies or introduce a correct source frame with support for features spanning cells.

## What remains against the agenda and goal

The original priority order in `instructions_mary.md` is not the whole current agenda. [PROBLEMS.md:302](C:/Users/mothe/Documents/softcad/PROBLEMS.md:302) records the original authoring/analysis phases as completed. [LOOP.md:60](C:/Users/mothe/Documents/softcad/.claude/LOOP.md:60) points to the approved plan, which records the later **locomotion/swimmer** choice, no measured material data, and the decision to migrate the mesher. [PRODUCT.md:3](C:/Users/mothe/Documents/softcad/PRODUCT.md:3) explicitly labels itself target architecture rather than a work order.

Current order after the usability pass:

1. **Resolve the remaining qualification work:** #61, #246 freeboard, and #262 metacentric-stability gating. These remain blocked design questions. #184 identifies the recurring need for a shared trust policy. The eleven implementation defects above have fixes in this pass.
2. **Finish the remaining controls.** All six static swimmer analyses now have controls and report exports; 17 of 19 backend analysis kinds are reachable from controls. `rod` remains absent, and `material_fit` is deliberately deferred without measured data. Wall-thickness/shrinkage controls and the modulus-gradient route remain other known integration gaps.
3. **Build the missing swimmer physics.** Static buoyancy, depth loads, and cavity calculations do not predict swimming. [describe.py:284](C:/Users/mothe/Documents/softcad/softcad/describe.py:284) explicitly cannot assess thrust/speed: drag, added mass, fluid dynamics, physical viscoelastic timing, and gait/control are missing. Surrogate/data generation and measured-material ingestion remain longer-term gaps; with no measurements available, do not invent material distributions or validation claims.
4. **Execute the already approved mesher migration after validation.** [Approved plan:131](C:/Users/mothe/.claude/plans/ok-yes-gp-step-gentle-panda.md:131) records fTetWild as decided. First obtain fresh green solve-tier evidence; then migrate and remeasure Tier 2 accuracy envelopes. The existing figures were measured with TetGen and cannot simply be retained.
5. **Keep the agenda current.** At audit start there were 160 todo fixes, one question, and zero queued features; the cadence command reported FEATURE DUE. This pass adds the swimmer feature milestone, updates the decided mesher task, and corrects the stale waterline/cavity and gripper-priority descriptions. Preserve the distinction between missing controls and missing physics.

## Original audit verification and limits

- Warning/tree/analysis-note tests: **51 passed, 2 deselected**. The strengthened integration test also failed as expected when the historical dispatcher was substituted in memory.
- API/job/snapshot/queue/CI/documentation checks: **182 passed, 31 deselected** in 350.66 seconds. Together the two focused runs passed **233 tests**. Temporary-directory permission errors on sandboxed attempts were resolved by rerunning these checks with approved sandbox access.
- Frontend: production build, lint, and both `npm run check` scripts passed. Build reports a bundle-size warning; no build failure remains.
- Targeted numerical, API/storage, frontend-state, and Vite-routing reproductions support the findings above. Race tests use a controlled worker; they test lifecycle behavior, not physics accuracy.
- Test collection: **1,838 total**, partitioned into **1,645 default** and **193 solve/slow** tests. Counts describe collection, not successful execution.
- The full default suite was started and interrupted because it was progressing slowly. No complete default-suite or expensive solve-tier pass is claimed. The README's blanket verification wording must not be treated as evidence of a fresh full run.
- Temporary audit fixtures were isolated from user projects and removed. No deployment or push was performed.
