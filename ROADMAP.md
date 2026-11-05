# Roadmap: what an engineer still can't do with this

## Current delivery decision — 2026-11-05

The first release now targets the complete engineering chain for a three-chamber
soft arm, including a qualified PINN for fast prediction/control, a reference
physics model, fabrication and physical measurement. See
[docs/V1_SCOPE.md](docs/V1_SCOPE.md) for acceptance and
[docs/COMPLETION_PLAN.md](docs/COMPLETION_PLAN.md) for the full retained scope.
This supersedes the swimmer-first priority below. Existing capabilities remain
available; the historical capability measurements below are not a current
release certification. No new implementation or validation is claimed here.

## Historical swimmer-first checkpoint

The current approved target is **locomotion and swimmers**. The app now has an
editable swimmer hull and six static flotation analyses, with qualified results
and exports. It cannot yet predict swimming thrust, speed or gait: drag, added
mass, physical time-dependent material response and coupled fluid dynamics remain
missing. Material presets still describe datasheets, not measured batches.

Near-term work is qualification of freeboard/metacentric stability (queue #246 and
#262), convergence-aware comparisons (#61), remaining rod/fabrication controls,
and the planned solver/mesher extensions after full physics validation. The older
gripper-focused milestones below remain capability history, not a replacement
for that approved priority order. See `AUDIT.md` and `instructions_mary.md`.

## Capability envelope today

Being precise about this matters more than the feature list, because the
failure mode of a soft-body solver is a smooth, plausible, confidently wrong
number — not a crash.

| | works | measured limit |
|---|---|---|
| Geometry | SDF/F-Rep feature tree, CSG, smooth blends, domain warps | no explicit B-rep; no fillets on demand |
| Materials | 10 presets, Voigt/Reuss blending, graded fields, uniaxial/biaxial/planar fitting and solving for neo-Hookean / Yeoh / Ogden on both Tier 2 and P2 | Ogden needs an eigendecomposition, so it carries a 1e-8 eigenvalue split; multi-mode fitting is Yeoh/neo-Hookean only, and no measured biaxial dataset ships |
| Tier 1 (XPBD) | fast ranking of silicones | ν capped 0.45; E ≲ 1 MPa; 0.36–0.56× closed form |
| Tier 2 (hyperelastic) | Yeoh / Mooney-Rivlin / Neo-Hookean; cavities preserved | 0.58–0.73× closed form with linear tets — a spread across *parts*, not a tolerance on one (0.693 slender, 0.621 stubby at identical settings) |
| Tier 2 with `order=2` | quadratic tets — **0.873×** closed form on the same mesh | expensive: ~10 nodes/element, so coarsen the mesh when raising the order |
| Mesh symmetry | `mirror_symmetry_error()` reports the noise floor; the grid mesher's `symmetric_split` makes the element set its own mirror image (66.7% → **0.0%** unpaired), and `projection="jacobi"` removes the solver's ordering bias on top of it — together they reach **1.3e-14**, machine zero | marching cubes + tetgen give **no** mirror symmetry: 95.3% of nodes unpaired. A symmetric mesh alone still leaves a **~1% of peak** floor from XPBD's constraint ordering. Jacobi costs the XLA kernel and ~`max_valence` times the iterations, and is several times too compliant below that budget — the solver warns |
| Rods | Cosserat, 1-D; **0.80–1.20x closed form** against the analytic cantilever at 25 nodes | no twist at all; one bending direction; the cross-section is averaged and assumed rigid, so a bellows that balloons is exactly what it discards; accuracy tracks iteration count rather than converging — 80 iterations gave 1.85x true deflection, 300 gave 1.05x, 900 gave 0.99x |
| Ranking accuracy | 0.82–0.98 vs exact 1/E in bending | degrades to 0.73–0.94 under pressure |
| Tier 1 absolute accuracy | 0.36–0.56x closed form **in bending** | **0.09–0.13x** under **pressure** (mean radial displacement vs the fixed-outer closed form) — too stiff in every mode tested, and the response is **incoherent**: node scatter exceeds the mean and most motion is non-radial where the exact answer is zero. `XPBDSolver` warns |
| Tier 2 under pressure | **0.79–0.82x** the fixed-outer closed form, coherent (non-radial rms 15% of signal) | the tier to use for a pneumatic magnitude |
| Loads | force, gravity, internal pressure, rigid-obstacle contact, self-contact | contact is SDF-based, so an obstacle must be expressible as a field |
| Pneumatics | pressure as a boundary condition; fill time with the binding term named | linear RC only — refuses above Re 2300 or a choked 90.5 kPa; no venting, no multi-chamber |
| Output | STL, multi-material voxels, two-part molds, animation, engineering report in markdown or self-contained HTML with SVG figures | no PDF writer — print the HTML; figures are line charts only |
| Fabrication | undercuts, draft angle, cure-shrinkage compensation, minimum wall | min-wall pass is absence of evidence, blind below 2 grid spacings; draft decided on a 5th percentile, not the minimum |
| Peak strain | location + load-scaling verified on Tier 1 | **magnitude does not converge**: 6.8% at res 12, and p95 is worse |

**The hole is curl.** Rigid-obstacle contact works and reports a verified
reaction force, and self-contact is implemented (1.3), so "how hard does it
press on this object" is answerable and fingers no longer pass through each
other. Curl is what does not work, and 1.2 now locates why: not element
order, not signal strength, but a directional bias in the discretisation
larger than the effect. The mesh's share of that is fixed; the solver's
share is measured and open.

*(This paragraph and the Loads row claimed self-collision was missing long
after 1.3 shipped it. Found while orienting, corrected here — a stale
capability claim in the one document whose whole job is to be precise about
capability.)*

## Product decisions and remaining questions

The approved plan records two answers on **2026-09-13**. They replace the
former pneumatic-gripper assumption and the unanswered material-data question:

1. **Target: locomotion or swimmer.** Static flotation is available; physical
   time response and coupled fluid dynamics remain necessary for swimming.
2. **Material data: nothing measured.** Presets retain their datasheet
   provenance. The measurement protocol can be prepared, but batch validation
   and uncertainty cannot be invented.

Fabrication route, the specific design decision to optimise, and its required
accuracy remain choices for work that depends on them. Ask when such a choice
would change implementation or priority (rule 8); do not reopen the two answers
above. The plan favours comparative ranking with the available material data,
but that does not establish a numerical accuracy band or certify a design.


## Build instructions from Mary — these take priority over the Phase ordering below

Source: `instructions_mary.md` (blob `7426bed`), added in commit `23f7585` after
an audit of the repo at `d308abe`. Priority is by user-visible capability
gained per day of work, not by interest. The audit's central finding:

> the physics for environment interaction is finished, tested, and
> unreachable. `Contact`, `SelfContact`, `payload_capacity` and
> `grip_envelope` all exist in `softcad/sim/` and none of them appear
> anywhere in `softcad/tree/`, `softcad/api/`, or `frontend/src/`.

with the diagnosis that the rubric these sessions ran against "is five rules,
all answering *how do I know this number is right?* ... nothing in it points at
a user." Sessions 88-110 are 21% of the project and added no user-facing
capability. That is a fair reading of this log.

| item | what | state |
|---|---|---|
| **M-P0** | `Contact`/`SelfContact` as feature-tree nodes | **kernel half done (2.14)**, UI outstanding |
| **M-P1** | Surface the grip answer (`grip_envelope`, `payload_capacity`) via API + panel | not started |
| **M-P2** | Make "sketch" mean sketch — polygon editor, arcs, sketch plane, constraints | not started |
| **M-P3** | Face picking on the provenance tags already built for it | not started |
| **M-P4** | Repo hygiene: Windows-only README paths, wrong test count, two stubs documented as shipped, 165KB of committed tetgen debris, no CI, no lockfile, single-tenant backend | not started |
| **M-P5** | USD export; author here, hand off to Isaac Sim for manipulation | not started |
| **M-P6** | Four additions to the build rubric | see below |

**M-P6 is adopted for subsequent sessions.** Its four rules, kept verbatim in
`instructions_mary.md`: a finding closes when written into the code; every
session leaves one thing a user can do that they could not before, or declares
itself a validation session, with no more than two consecutively; when an
assumption would reorder the roadmap, stop and ask; and every README command
must have been run on this machine before committing.

### 2.14 M-P0, kernel half: contact reaches the feature tree

`NODE_TYPES` listed `FixedSupport`, `AppliedLoad`, `AppliedPressure` and
`Gravity`. An obstacle could not be added to a document, saved to project JSON
or survive a reload, so the roadmap's opening question — does this gripper pick
the thing up — was answerable in Python and nowhere else.

Added `_obstacle_from_params` (plane/sphere/box, following the
`_sketch_from_params` precedent so the obstacle round-trips as parameters
rather than as a second tree input), `ObstacleContactNode` and
`SelfContactNode`, both registered in `NODE_TYPES` and
`BOUNDARY_CONDITION_TYPES`.

**Verified by invariance, with the control that makes it mean something.** The
same document solved twice, differing only by the obstacle node:

| | lowest node z | nodes through the floor |
|---|---|---|
| with floor at z = -6 | **-6.000** | **0** |
| without | -8.611 | 26 |

The control is the point. My first attempt put the floor at z = -12, where the
part sags only to -8.6 and never reaches it: both runs returned -8.61 and the
test passed while proving nothing. A contact test that passes because the part
never moved is worthless, and this project has shipped that shape of error
before.

Also pinned: all three obstacle kinds decode negative-inside (the sign
`Contact` expects), an unknown kind raises, and **contact forces the numpy
backend** — the XLA kernel has no contact term, so adding an obstacle silently
drops the solve off the fast path. That last one is a test rather than a
docstring because the UI must report it; an unexplained slowdown reads as the
tool getting worse.

**Not done:** the UI half of M-P0 — Toolbar buttons, ParamPanel editors with
the two silent-failure guards (`thickness` below node spacing, `exclude_rings`
below 2), obstacle rendering in the viewport, and the backend notice in the
solve status line. The kernel is now ready for all four. `_BoundaryConditionNode.selector()`
is inherited and unused by both nodes, as specified.


### 2.15 M-P0, UI half: contact is addable and editable, with both guards

2.14 put `ObstacleContact` and `SelfContact` in the kernel's `NODE_TYPES`.
They still could not be reached from the app. This adds the three pieces that
make them usable, leaving only viewport rendering.

**Toolbar** — `+ Obstacle` and `+ Self-contact` in the boundary-condition
group, following the existing `addNode(type, params, [lastId])` pattern.

**ParamPanel** — an editor for each, registered in `FORMS`. The obstacle has a
shape select (plane/sphere/box) with the relevant sliders, and **a plane is
exposed as a height plus a solid-side choice rather than a point and a normal**
— nobody places a floor by typing a normal vector, so the translation to
`point`/`normal` lives in the editor.

**Both silent-failure guards are in the UI, not only in docstrings**, which is
what M-P0 asked for:

- `thickness` below mesh node spacing lets surfaces pass between samples. The
  panel shows a spacing figure and warns below it.
- `exclude_rings` below 2 inflates the part instead of resisting contact. The
  slider floors at 2 and needs a deliberate checkbox to go lower, which then
  warns.

A third was added unprompted: `friction = 0` warns, because a frictionless
gripper computes a payload of zero however well it wraps, and `Contact`'s own
docstring says zero is not a conservative simplification but a useless one.

**The backend notice** is in the toolbar status line — "contact present —
reference backend" — since the XLA kernel has no contact term and a document
containing contact silently drops to numpy.

**Verified.** `tsc -b --force` and `vite build` both exit 0, and `oxlint src`
is clean. The first build reported success in 406ms against a 6.13s baseline,
which was `tsc -b` reusing its incremental cache rather than checking the new
code; `--force` is what actually typechecked it.

**A green build proves nothing about the strings, though**, and that is the
real risk: the UI names node types as string literals and the kernel resolves
them through a dict, with nothing checking the two agree. A typo compiles,
ships, and fails when a user clicks the button. Two tests now close that:

- every `addNode('X')` in `Toolbar.tsx` must exist in `NODE_TYPES` — 11 types
  currently cross-checked, not just the two added here;
- every entry in `BOUNDARY_CONDITION_TYPES` must have a `ParamPanel` editor —
  a node you can add but cannot edit is half-plumbed, which is how `polygon`
  ended up unreachable while the kernel accepted it (M-P2).

**Not done:** viewport rendering of the obstacle, the last piece of M-P0. A
part sinking into an invisible floor reads as a broken solve, so this matters
for the acceptance criteria even though the physics is correct without it.
The spacing figure in the self-contact panel is the **display surface**'s
median edge length, not the solve mesh's node spacing — the store carries only
the display mesh — so it is the right order of magnitude and is labelled as a
proxy rather than quoted as the number `SelfContact` compares against.


### 2.16 M-P0 complete: the obstacle is drawn, and three cross-boundary checks hold it together

The last piece of M-P0. `ObstacleView` draws each `ObstacleContact` node's
obstacle from **the same parameter description the kernel decodes**, so the
picture cannot disagree with the physics — there is no kernel geometry to
fetch, since a rigid obstacle is never meshed.

It renders outside `Scene` deliberately: an obstacle is world geometry, not
one of the mutually exclusive part views, so it stays visible across the rest
pose, the solved pose and an animation. Translucent with `depthWrite={false}`,
because a solid obstacle would hide the contact the user added it to see. An
unrecognised kind is skipped rather than falling through to a floor — an
obstacle drawn in the wrong place is worse than one visibly absent.

**Why this piece was not optional.** Without it a part resting on a floor
looks like a part that stopped deforming for no reason, and one configured to
miss the floor entirely looks identical to one whose obstacle the solver
ignored. Both read as a broken solve while the solve is correct.

**`OBSTACLE_KINDS` is now the single source of truth**, in `tree/nodes.py`,
and three tests keep the two languages in step:

- the viewport draws every kind the kernel decodes, and no kind it rejects —
  a kernel-only kind is an *invisible wall*;
- the declared list matches the actual dispatch, or it documents a lie;
- the ParamPanel offers every kind, since a kind the kernel supports and the
  editor hides is unreachable — exactly how `polygon` became unusable (M-P2).

Verified by a negative control before being trusted: simulating a fourth
kernel kind makes the first test fail, and all three parses were confirmed to
find real content rather than matching empty sets.

**Frontend verification:** `tsc -b --force`, `vite build` and `oxlint src` all
exit 0. The `--force` matters — 2.15 recorded `tsc -b` reporting success in
406ms off its incremental cache without checking new code.

**M-P0 acceptance, against Mary's four criteria:** the floor-holds-the-part
invariance is measured in 2.14 (-6.000 with the floor, -8.611 and 26 nodes
through it without); save/reload round-trips both node types; the
`test_tree.py` round-trip test exists. **The fourth — loading the
`closing_gripper` seed, adding self-contact and animating — is not verified**,
because it needs the app running rather than a test process. The self-contact
physics has its own tests, but that specific end-to-end path does not.

**Not done:** the `closing_gripper` acceptance walkthrough above. The
self-contact spacing figure is still the display surface's median edge length
rather than the solve mesh's node spacing (2.15). Next by Mary's ordering is
**M-P1**, surfacing `grip_envelope` and `payload_capacity` — the tool's
headline question, already answered in Python and still unreachable.


## Mary's instructions updated — blob `2a27d4a`, commit `8ce82ea`

The priority order in the M-P table below is **superseded**. Mary was asked
directly what the tool should gain first and chose **"make it feel like CAD"**
— the sketch workflow, filed there as M-P2. That is a product decision, so it
outranks the audit's own ordering. P0 is marked done in her document
(`1a09cb8`, `7d1c92b`).

**The order is now:**

1. **Part 7 Phase A** — sketching. A1 is the polygon editor: no Python
   changes, and the largest change in how the tool feels.
2. **Part 7 Phase B** — cheap honesty fixes, alongside A1.
3. **Part 7 Phase C** — the parametric solve harness (`sim/harness.py`), one
   adapter that unblocks six Python-only modules at once.
4. **Part 7 Phase D** — analysis surfacing (sweep, material table, strain, report).
5. Then P3 (face picking), P4 (hygiene), P5, P6.

**M-P1 (grip) is deferred deliberately, not forgotten** — do not ship an
absolute payload figure.

### 2.17 The README made four false claims; A1 was gated on one of them

Phase A1 is the top item and Mary gates it explicitly: *"Do not ship A1 while
the README still claims a constraint solver exists."* So this fire cleared the
gate, which is P4 items 1-4.

| claim | reality |
|---|---|
| "107 tests (102 fast, 5 slow)" | **649 collected, 570 fast, 79 slow/solve** — wrong by 6x |
| `.venv/Scripts/python.exe` in every quickstart command | Windows-only; **8 occurrences** across README, `api/app.py` and four examples — every documented entry point |
| "Sketches use a real 2D geometric constraint solver" | `sketch/constraints.py` raises `NotImplementedError` |
| "dual contouring ... for interactive preview" | `mesh/dual_contour.py` raises `NotImplementedError` |

Both stubs are re-exported from their packages, so `sc.mesh.dual_contour(...)`
exists and raises — which is precisely the shape that reads as shipped. The
status line now names both as not built, and each claim carries its own
**Not built** marker where it is made.

Also removed: **165KB of tetgen debris** at the repo root (`_skipped.node`,
`_skipped.face`, the third-largest file in the repo, committed incidentally in
`751ff9e` 45 commits ago). Verified unreferenced by any module before
deleting, and `_skipped.*` is now gitignored so it cannot return.

**Verified by running the commands, not by reading them** — M-P6 rule 9. On
this machine, with the venv activated the documented way:

| command | result |
|---|---|
| `source .venv/Scripts/activate` then `python` | resolves to the venv interpreter |
| `python -m pytest tests/` | 570 passed, 79 deselected |
| `python examples/gripper_finger.py` | watertight, 66676 verts |
| `python examples/pneumatic_gripper.py` | exit 0, both mold halves watertight |
| `python examples/gripper_finger_mold.py` | exit 0, dose grid written |
| `python examples/material_comparison.py` | exit 0 |
| `python -m uvicorn softcad.api.app:app` | app imports as a `FastAPI` (not bound to a port) |

**Two commands were not run and are named as such:** `uv venv && uv pip
install -e ".[dev]"` would recreate the venv mid-fire, and `npm install && npm
run dev` starts a dev server — `npm run build` was verified clean in 2.16.

**Written into the code:** `tests/test_readme_honesty.py`, five tests that
keep the README checkable — the test count is *collected* on both sides rather
than hard-coded, so it fails on drift beyond 15 rather than needing a human to
notice; no runnable command may name a Windows-only interpreter; both stubs
must still raise and must still be named as stubs; and the tetgen debris must
stay untracked and ignored. Confirmed discriminating: the old "107 tests" line
fails the form assertion, and current drift is 0.

**Not done:** P4 items 5-7 (no CI, no Dockerfile or lockfile, single-tenant
backend) are untouched. Phase A1 is now unblocked.


### 2.18 Phase A1: the polygon editor, and the kernel guard the probe forced

Mary's top item. The kernel has accepted `{kind: 'polygon', points: [[u,v],…]}`
and extruded it since M0; the only missing piece was a UI, and `polygon` was
the one sketch kind with no editor — so the single kind that could hold a
drawn profile was unreachable from the app.

**`SketchCanvas.tsx`**: click to add a point, drag to move, select and remove,
in the sketch's own (u,v) plane with 0.5mm snapping. Mounted from
`SketchExtrudeParams` behind a new sketch-kind selector, which is also what
makes `rectangle`/`circle`/`polygon` switchable at all — previously the kind
was fixed at node creation.

**The probe changed the scope.** A1 was specified as "zero Python changes". It
should not be, and measuring first is what showed why. `Sketch.polygon` was
`cls([points])` with no validation, so every loop a click-editor can produce
was accepted. Extruded 8mm against a 10x10 square's 800 mm^3:

| loop | raises? | volume | vs closed form |
|---|---|---|---|
| square (control) | no | 784.8 | 0.981x |
| wound clockwise | no | 784.8 | 0.981x |
| two points | **no** | 2.3 | 0.003x |
| one point / collinear / coincident | **no** | 0.0 | **0.000x** |
| self-intersecting bowtie | **no** | 369.2 | **0.461x** |

Two distinct failures. The degenerate loops produce an **empty solid**, which
meshes to nothing and solves to a confident zero — indistinguishable from a
very stiff part, and the exact shape of error this project has shipped before.
The bowtie is worse: the even-odd rule cancels the crossed region, so it makes
a perfectly plausible solid of roughly half the intended area.

**Winding does not matter** — clockwise and counter-clockwise squares measured
identical at 784.8 — so the editor does not enforce it. Measured rather than
assumed, because enforcing it would have been the obvious thing to do.

**Written into the code:** `Sketch.polygon` now refuses fewer than three
points and refuses loops below `MIN_SKETCH_AREA`, and warns on
self-intersection rather than refusing it, since a crossed loop is legal and
occasionally deliberate. `SketchCanvas` mirrors all three so the user learns
before committing a parameter edit rather than after a failed solve; the
Python side is the one that cannot be bypassed.

**The check order is load-bearing and I got it wrong first.** A symmetric
bowtie's signed shoelace area is exactly zero — its lobes cancel — so an
area-first guard rejected it as degenerate and never reached the warning that
actually describes it. Shoelace area is the enclosed area only for a *simple*
polygon, so self-intersection is now tested first and the area check applies
only to loops that pass it.

**Verified** against `L^2 * d`: a drawn 10x10 square extruded 8mm measures
within 5% of 800 mm^3 in both winding directions. Frontend: `tsc -b --force`,
`vite build`, `oxlint src` all exit 0.

**Not done:** A2 (arcs and fillets) and A3 (real sketch planes) — extrude
still takes `axis: 'x'|'y'|'z'`, so profiles extrude along a world axis only
and cannot be sketched on a face. A4 (constraints) stays deferred by Mary's
instruction. The canvas has no pan or zoom; its view is a fixed ±30mm, which
is adequate for the parts in the seed library and not for a 130mm gripper.


### 2.19 Phase B: four honesty fixes, and a warning that reached no user

Mary specified Phase B as "hours not days, do alongside A1". A1 shipped in
2.18 without it, so it was overdue. All four items are done.

**1. A live mis-signal, plugged.** `actuators.gripper()` states plainly that
its fingers will not close — the whole of Phase 1 existed to establish that,
and a 30mm finger comes out **14.7x short** of the sweep needed. It raised
that as a `RuntimeWarning` **into the server log**, where the person who
placed the node never saw it. A warning that reaches no user is not a warning.

`Document._compile` now captures warnings per node id at the one place a
node's own `compile()` runs, `Document.node_notes()` exposes them, `ws.py`
attaches them to the document message, and `ParamPanel` renders them above the
node's parameters. **Capturing is not swallowing** — each warning is re-emitted
after capture, so the server log and any caller filtering on them behave
exactly as before, and a test pins that.

Notes are cached alongside the field and invalidated with it, so a parameter
edit that removes the cause clears the note: lengthening the finger past the
closing threshold drops it. Verified with a control — a plain `BoxNode`
produces no notes, because a panel that fills with noise stops being read.

**2 and 3. The two defaults flipped.** `quality` was `preview` and
`animateMode` was `dynamic` — both the least trustworthy option in their
menu. `compare_materials` already *raises* on `preview` with more than one
material, so the UI defaulted to a setting the library itself refuses for
comparison. Now `accurate` and `ramp`.

**4. `tier2_p2` demoted, not removed.** It sat in the dropdown reading as
simply the most accurate choice, while its own envelope records a seed part at
175 CPU-minutes and `ws.py` caps it at `TIER2_MAX_ITERATIONS = 40` — so the
likely outcome of picking it is a long wait ending in `converged: false`. It
is now last and labelled with its cost. Uncapped and called directly it really
is the most accurate thing here, which is why it stays.

**5. The envelope strip.** `TIER_ENVELOPES` has held measured accuracy bands
since M4 and `TierEnvelope.summary()` already formatted them; there was no way
for the browser to ask. New `GET /envelopes`, and a disclosure strip in the
toolbar keyed to the selected tier, so the strip describes what the Solve
button will actually run. Measured values it now surfaces: tier1 0.36-0.56,
tier2 0.71-0.75, tier2_p2 0.873 of closed form.

**Verified:** the gripper note reaches `node_notes()` with a `BoxNode` control
returning none; the warning is still emitted after capture; notes survive the
compile cache and clear on a fixing edit; `/envelopes` matches
`TIER_ENVELOPES` key for key and summary for summary, with every band inside
(0, 1] since every tier under-predicts. Frontend `tsc -b --force`, `vite
build`, `oxlint src` all clean.

**Not done:** `node_notes` uses `warnings.catch_warnings`, which is
process-global — a compile running concurrently in another thread could have
its notes attributed to the wrong node. Fine for the API, which compiles one
document per request, and **not** fine inside the parallel sweep Phase C
introduces. Recorded in the method's own docstring. Next by Mary's ordering is
A2/A3 (arcs, then real sketch planes) and then Phase C, the solve harness.


### 2.20 A2, fillets: verified against an exact area and a convergence rate

Mary's A2 is "arcs and fillets". This fire took fillets — the half with a
design reason rather than a drawing one. A sharp internal corner in a cast
elastomer is a tear initiation site, which is why `library/actuators.py`
already radiuses its own chambers; the sketcher could not.

`Sketch.polygon(points, fillet=r)` replaces each corner with a circular arc
tangent to both its edges, tessellated into the loop. The radius stays in the
node's params and only the tessellation reaches the kernel, so the profile
remains editable and `_loops_sdf` is untouched — which is exactly what Mary
specified.

**Verified against an exact closed form.** A square of side L with corner
radius r encloses `L^2 - (4-pi)r^2`: each corner loses a square of side r and
gains back a quarter disc.

| r | measured | exact | ratio |
|---|---|---|---|
| 0.0 | 400.0000 | 400.0000 | 1.00000 |
| 1.0 | 399.1413 | 399.1416 | 1.00000 |
| 2.5 | 394.6331 | 394.6350 | 1.00000 |
| 5.0 | 378.5318 | 378.5398 | 0.99998 |

**And by convergence rate, which is the stronger check.** An inscribed
polygon under-measures an arc, so the error must be positive and must fall as
`O(h^2)`. Measured at r=5:

| segments | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| error | 2.003 | 0.504 | 0.126 | 0.0315 | 0.0080 |
| ratio | — | 3.98 | 3.99 | **4.00** | 3.93 |

Four per doubling, from below, every time. A construction that merely matched
at one segment count would not do that, and an arc placed *outside* the corner
would overshoot rather than undershoot.

**Written into the code:** `MAX_FILLET_OVERLAP = 0.5`. A corner of interior
angle theta needs a setback of `r / tan(theta/2)` along each edge, and both
ends of an edge get filleted — so past half an edge the two overlap and the
loop folds through itself. That still meshes and still looks like a part; it
just encloses the wrong area. Refused rather than clamped, because a silently
reduced radius is a geometry change the user did not ask for and cannot see.

**Not done:** arcs as a drawable primitive — this is fillets only, so a
profile can be rounded but an arc cannot yet be authored as a segment. A3
(real sketch planes) is untouched, so profiles still extrude along a world
axis and cannot be sketched on a face; Mary calls that "the change that makes
the workflow feel like CAD rather than posing primitives". A4 (constraints)
stays deferred by her instruction.


### 2.21 A3, sketch planes — and the legacy y-axis extrusion is mirrored

Mary calls this "the change that makes the workflow feel like CAD rather than
posing primitives": `extrude` took `axis: 'x'|'y'|'z'`, so a profile could
only be lifted along a world axis and never sketched on a face.

`plane_frame(origin, normal, reference)` builds an orthonormal right-handed
frame; `extrude(..., plane=...)` transforms into it and runs the existing
logic unchanged. The **reference direction** is the part that is easy to omit
and matters: it fixes rotation *within* the plane, and without it a profile
lands at an arbitrary angle that moves whenever the normal is nudged.

**The finding: `axis="y"` has no exact plane equivalent, because it is
left-handed.** The old code takes the two remaining indices in ascending
order as (u, v):

|  | (u, v) | u x v | right-handed? |
|---|---|---|---|
| `axis="x"` | (y, z) | +x | yes |
| `axis="z"` | (x, y) | +z | yes |
| `axis="y"` | (x, z) | **-y** | **no** |

So a profile extruded along y is a **mirror image** of the same profile
extruded along x or z. Measured on an asymmetric profile: centred, so the
axial direction cancels and only in-plane handedness shows, `axis="y"` agrees
with a `-y` normal to **0.000** and differs from `+y` by **6.000**; uncentred,
the `-y` frame then extrudes the wrong way and differs by **28.5**. The
in-plane frame wants `-y` and the extrusion direction wants `+y`, and no
right-handed plane satisfies both.

**Left as it is.** Correcting the convention would silently mirror every
stored document using `axis="y"` — geometry that meshes, exports and solves
perfectly well while being the wrong part. `WORLD_PLANES` therefore contains
only `x` and `z`, and `plane_for_axis("y")` **raises** rather than returning
the nearest plane.

**How the first version of this check fooled me.** I compared frames using
`Sketch.rectangle(20, 10)`, which is symmetric about both axes — so a v-flip
is invisible to it, and `+y` and `-y` both reported exact agreement. The
profile used now is asymmetric in u and v, and a test asserts that it can
actually detect a mirror, so the equivalence checks cannot pass by comparing
a shape to its own reflection.

**Verified:** exact SDF agreement (< 1e-5 over 4000 sampled points) between
each of `x`, `z` and its plane; volume preserved to 0.5% across four plane
orientations including an arbitrary one, which is what catches a
non-orthonormal frame — an un-normalised reference or `v = u x n` instead of
`n x u` scales or shears the profile while still closing a plausible solid;
frame orthonormality and right-handedness asserted directly; and a document
with no `plane` key reproduces the legacy path exactly.

**Written into the code:** a reference parallel to the normal is refused —
its projection is the zero vector and normalising it yields NaN, which
propagates into the field as *absent geometry* rather than as an error. A
zero normal is refused. With no reference at all a deterministic one is
chosen, so the same plane round-trips to the same geometry rather than
spinning.

**Not done:** `revolve`, `loft` and `sweep_along_path` still take `axis=`
only — this is `extrude` alone. Sketching on a *face* needs the plane to be
pickable from geometry, which is P3 (face picking on the provenance tags).
The UI exposes origin and normal but not the reference direction, so a custom
plane currently uses the deterministic default reference.


### 2.22 C1, the solve harness — and a swept exponent that depends on the material

Mary's Phase C opens: *"Every deferred analysis takes a callable, not a
document... Nothing in the repo can build that callable from a `Document`.
That single missing adapter is the entire reason six modules are Python-only."*

`softcad/sim/harness.py` is that adapter: clone, set a parameter, compile,
collect boundary conditions, solve, extract one named scalar.
`response_probe` returns the `solve_at(value)` callable that
`parameter_sweep`, `solve_for_target`, `convergence_study`, `grip_envelope`,
`actuator_curve` and `cavity_compliance` all already want.

**Fidelity, checked as exact equality rather than plausibility.** The harness
must produce *the same number* as the equivalent hand-written callable — beam
theory alone would not prove it, since a slightly different mesh or boundary
condition could still land near the right exponent. On the identical beam,
identical boundary conditions, no material on either side:

| | exponent |
|---|---|
| hand-written `solve_at` | **-2.5296** |
| driven from a `Document` | **-2.5296** |
| difference | **0.0000** |

**The finding came out of that comparison failing first.** The initial run
gave -2.732 hand-written against -2.530 from the harness, a 0.20 gap — because
the hand-written case carried `E = 3.0e5` and the document carried no material
node. Removing the material from both gave exact agreement, which isolated the
cause rather than explaining it away.

**So a geometry sweep's exponent moves 0.20 with the material, and it should
not move at all.** A cantilever's composite exponent is geometric — the
modulus cancels out of the ratio:

| | exponent |
|---|---|
| composite beam theory | -2.918 |
| with `E = 3.0e5` | -2.732 |
| with no material | -2.530 |

That is `TIER1_STIFFNESS_CEILING` appearing in a **trend** rather than in an
absolute number: XPBD's compliance is `alpha/dt^2`, agreement degrades as
stiffness rises, and a thickness sweep changes effective stiffness at every
sample. The shift is over half the remaining gap to theory, so it is not a
rounding detail — **quote a swept exponent against the material it was
measured on**, and do not compare two sweeps in different silicones at this
magnitude. `EXPONENT_SHIFT_WITH_MATERIAL` carries it.

**Written into the code besides that:** the alternate-resolution solve is
**default-on**, per Mary's load-bearing point — `trustworthy` is False
whenever no alternate is supplied, so an optional second solve would make
every UI result read NOT CHECKED and train users to ignore the mark. And two
identical resolutions are **refused**: that compares a run against itself,
agrees to the known ~1.3% reproducibility, and would report every sweep as
trustworthy. `RESPONSES` is a registry rather than a free callable so a caller
cannot pick the extractor that flatters the result.

**Also verified:** a sweep never mutates the document it was given — a fresh
`Document.from_json(to_json())` clone per sample — because a sweep that left
the part at its last sampled value would look like the user's own edit and
would not be undoable as one.

**Not done:** C2 (generic analysis transport), C3 (async job dispatch, without
which a minutes-long sweep makes cancel structurally impossible), C4 (retain
the last solve on `ProjectRecord`). The registry covers displacement scalars
only — strain, volume and contact-force responses are not in it. A3's
`revolve`/`loft`/`sweep_along_path` still take `axis=` only.


### 2.23 C3, async job dispatch — cancel was structurally impossible

`handle_ws` was `while True: receive_text()` awaiting `_handle_message`
inline. The CPU work was already offloaded with `asyncio.to_thread`, so the
event loop was never blocked — but the loop did not reach `receive_text()`
again until the job finished, so **no message could arrive during one**. A
sweep is 2N solves; cancel was not unimplemented, it was unreachable.

`solve`, `animate` and `compare_materials` now dispatch into
`asyncio.create_task` with a per-connection handle, and a `cancel` message
cancels it. Everything else stays inline, deliberately: those are
milliseconds and their *order* matters — a `set_param` that overtook the
`add_node` before it would edit a node the document does not have yet.

**Verified by the invariance that was previously impossible.** Start a job,
then send a cheap `request_mesh` while it runs: the mesh must come back
*before* the job does, which cannot happen if the receive loop is awaiting the
job. Also pinned: cancel actually stops a running job (its completion flag
stays False) and leaves the socket usable; cancelling nothing reports
`was_running: False` rather than erroring; and the inline path preserves
`add_node` -> `set_param` ordering.

**Written into the code:** a second concurrent job is **refused**, not queued
or raced. Two jobs share one `record.document`, and the second would
recompile it under the first — the symptom being a solve of a shape that
never existed, which is a plausible wrong answer rather than a crash. The
refusal names the fix (`cancel` first). On disconnect the running task is
cancelled, since a client that has gone cannot read the result and the task
holds the record.

**A test artifact worth recording, because it cost the suite 300 seconds.**
The controllable stand-in for slow work blocks a worker thread on a
`threading.Event`. Cancelling the task does *not* stop that thread, and
closing the websocket joins the executor — so releasing the event after the
socket closed deadlocked teardown, and releasing it not at all made the
interpreter wait 300s at shutdown. It is released before the socket closes.
Real handlers offload work that terminates on its own; a test stand-in that
does not is a trap only in the test.

**Not done:** C2 (generic analysis transport — `run_analysis` /
`analysis_progress` / `analysis`, and the three `report.py` changes it needs)
and C4 (retain the last solve on `ProjectRecord`). The cancel is
per-connection rather than per-project, so two browser tabs on one project
have independent jobs and can still race the document — the refusal only
covers one socket. `LONG_RUNNING` will need `run_analysis` added when C2
lands.


### 2.24 C2, the analysis transport — `certifiable` is not "the job finished"

Two message types rather than ten, so adding an analysis is a registry entry
and not a protocol change:

    -> {type: "run_analysis", kind, params, request_id}
    <- {type: "analysis_progress", request_id, done, total}
    <- {type: "analysis", request_id, kind, quantities[], series[],
        overlays[], envelope, certifiable, notes[]}

Wired to `parameter_sweep`, the analysis C1 made reachable from a `Document`.
`run_analysis` joins `LONG_RUNNING`, so it is cancellable through the
dispatch C3 built — a sweep is 2N solves and would otherwise block the socket
for minutes.

**The field that carries the weight is `certifiable`, and it is deliberately
not the same as "the solve finished".** A sweep whose trend does not clear its
own discretisation noise ran perfectly and returned numbers that are not an
answer. Pinned both ways: a strong trend (response moving 3x, resolutions
agreeing to 2%) comes back `certifiable: true`; a flat one whose two
resolutions disagree by more than the response moves comes back `false`, with
a note saying it is not that the solve failed.

The number still travels in the failing case. Suppressing it would hide the
evidence; it carries `trustworthy: false` and a mark instead.

**Three `report.py` changes**, per Mary's spec, none weakening validation:

- `Quantity.to_dict()` and `TierEnvelope.to_dict()`. Constructing a `Quantity`
  is what enforces "no number without a basis", so serialising an existing one
  carries that guarantee to the wire for free. **The frontend must never
  construct one** — a client free to build its own could pick the flattering
  `trustworthy` flag.
- `TIER_ENVELOPES["geometry"]`, so an analysis reporting pure geometry still
  has to name an envelope rather than `tier` becoming optional and "no report
  without a stated envelope" quietly ending for a whole class of results. It
  is `(1.0, 1.0)` — exact in the continuum — and still carries caveats, since
  the error there is discretisation.
- `location` on `Quantity`. Peak *location* is stable across meshes while peak
  *magnitude* is a single element's value and usually is not; a field rather
  than prose lets a reader see the trustworthy half separately.

**Both traces travel** in `series`, primary and alternate resolution, so the
gap between them — which *is* the noise floor — can be drawn rather than
collapsed into a boolean.

**Verified:** every quantity on the wire carries a non-empty basis; the
envelope matches `TIER_ENVELOPES` summary-for-summary and has caveats; an
unknown kind is refused by name; progress precedes the result and counts both
resolutions. The tests fabricate the sweep's *data* but use the real
`SweepResult` class, so the attribute contract is genuinely exercised — only
the 2N solves are skipped, and those are checked in `test_harness`.

**Not done:** C4 (retain the last solve on `ProjectRecord`, which
`strain_report` needs). `ANALYSIS_KINDS` holds one entry — the other five
harness-driven analyses are not wired. No progress is emitted *during* the
sweep, only before it: `parameter_sweep` takes no callback, so a long sweep
shows 0/8 until it finishes. The frontend has no panel for any of this yet,
which is Phase D.


### 2.25 C4, retain the last solve — and the staleness that makes it dangerous

Phase C closes. `_send_solve` computed a mesh and a result, serialised them
and dropped both, while `strain_report` needs exactly `mesh.vertices`,
`mesh.tets` and `result.positions`. `tets` never goes on the wire and cannot
be rebuilt from the surface faces the client receives, so every analysis that
follows a solve had to re-solve.

`ProjectRecord.last_solve` now holds a `SolveSnapshot` — mesh, result,
quality, and the document JSON that produced it. One per project rather than a
history: a solve is tens of thousands of floats and the only consumer is the
analysis running now.

**The risk is entirely staleness, and that is what the tests are about.** A
solve held past an edit is a deformation of a shape that no longer exists.
Nothing would crash — a strain report would pair the new geometry with the old
displacements and render a plausible field on the wrong part, which is this
project's signature failure exactly.

`invalidate_solve()` is called unconditionally at **every** mutation site:
`add_node`, `set_root`, `set_param`, `undo`, `redo`. Unconditional rather than
compared by hash, because a cheap always-drop cannot be got wrong and a
stale-detection scheme can. The snapshot *also* stamps the document that
produced it, so a consumer can assert freshness rather than trusting that
every future mutation site remembers to call it — belt and braces, since the
failure is silent.

**Verified per mutation, not once**: `set_param`, `undo` and `add_node` each
solve first, confirm something was retained, mutate, and require the retained
solve to be gone. Checking once would leave the other two sites untested, and
a missed site never announces itself.

Also pinned: a solve leaves `mesh.tets` with 4 nodes per element and
`result.positions` matching `mesh.vertices` in shape — the specific pieces
`strain_report` reaches for; and `invalidate_solve()` is safe when nothing is
retained, since it runs on every mutation and most follow no solve at all.

**A test-authoring trap worth recording.** The `undo` case hung: a fresh
project has no undo point, so `record.undo()` returns False and the handler
sends *nothing at all* — no error, no document, no mesh. The test waited
forever for a reply that was never coming. The fix is a committed `set_param`
first to create an undo point. Worth noting because "the handler silently
sends nothing on a no-op" is a live property of the protocol, not just a test
problem: a client that awaits a response to `undo` at the start of a session
will hang the same way.

**Phase C is complete** — C1 (harness), C2 (transport), C3 (async dispatch),
C4 (retained solve).

**Not done:** nothing consumes `last_solve` yet; `strain_report` is not wired
to it, which is Phase D item 3. Memory is one solve per project held for the
life of the process, unbounded in project count. And the no-op `undo` silence
above is unfixed.


### 2.26 Phase D.1, the sweep UI — the question this tool can actually answer

Mary calls this the highest-value item in the repo, and the reason is worth
restating: *"what dimensions should this be?"* needs an absolute deflection,
which Tier 1 is 0.36-0.56 of and Tier 2 is 0.71-0.75 of. *"How does the
response scale with thickness?"* is an **exponent**, and a systematic factor
cancels out of a log-log slope — so it is falsifiable against beam theory
independently of how far off the absolute numbers are.

`SweepPanel.tsx` picks a scalar parameter on the selected node, a response
from `harness.RESPONSES`, and a range; `runSweep` sends `run_analysis` and the
panel renders the result. Everything under it was built in Phase C: the
harness (C1), the transport (C2), cancellation (C3).

**The load-bearing behaviour is what it does when the answer is not one.**
`certifiable` is false when the trend does not clear the sweep's own
discretisation noise. That sweep ran and returned numbers, and rendering them
as an exponent with a caveat beside it is exactly the presentation `report.py`
exists to prevent — the caveat gets read once and the number is what gets
screenshotted. The panel therefore has **two arms, not one arm plus a
warning**: the headline element lives only in the certifiable branch, and the
rejected branch says "not a result" and shows the value small and marked.
A test asserts the headline class does not appear in the rejected arm.

**Both resolution traces are drawn**, solid and dashed. The gap between them
*is* the noise floor, so collapsing it into the boolean would hide the part a
user can act on — widen the range, or refine the mesh.

**Verified across the language boundary**, the same way node types are: every
response the panel offers exists in `harness.RESPONSES` (5 of 5 matching) and
the analysis kind the store requests is in `ws.ANALYSIS_KINDS`. Confirmed
discriminating with a negative control — a fabricated `peak_stress` is caught.
Also pinned: the panel renders the server's `rendered` string and never
recomputes a displayed value from `value`, because formatting locally would
drop the uncertainty the server already attached, and it never constructs a
`Quantity` — constructing one is what enforces "no number without a basis".

Frontend `tsc -b --force`, `vite build` and `oxlint src` all clean. The
typecheck caught a real gap while doing it: `cancelled`, added to the protocol
by C3, had never been added to the `ServerMessage` union, so the store's
handler for it was unreachable by type.

**Not done:** the progress bar sits at 0 until the sweep finishes, because
`parameter_sweep` takes no callback. The panel **says so** rather than showing
a bar that looks stuck — worse-looking and more honest — but the real fix is a
callback through `parameter_sweep` into `analysis_progress`. Only scalar
parameters are sweepable from the UI; a vector such as a box size needs the
`apply` hook the API takes and the panel does not offer, which means the
thickness sweep this project keeps using as its own benchmark is not
reachable from the app. No CSS was written for `.sweep-panel`, `.right-rail`
or `.sweep-exponent`.


### 2.27 Finishing D.1: the benchmark sweep is now reachable from the app

2.26 shipped the sweep UI with a hole I recorded at the time: only *scalar*
parameters were sweepable, because a vector needs the harness's `apply` hook
and a callable cannot cross a WebSocket. The consequence was specific and
bad — **the one sweep this project checks against beam theory, deflection
against section thickness, is `size[0]` on a `Box`**, so the canonical
demonstration of the feature could not be run from the feature.

`component: Optional[int]` is the wire-safe form of the hook: an index the UI
can send. `response_probe` and `sweep_document` take it, `run_analysis`
forwards it, and the panel offers a component selector whenever the chosen
parameter is a numeric vector.

**Verified as exact agreement with the hook**, not as proximity to theory —
a subtly different sample sequence could still land near -2.5:

| route | exponent | time |
|---|---|---|
| `apply` hook | **-2.5296** | 286s |
| `component=0` | **-2.5296** | 285s |
| difference | **0.000000** | |

Responses identical at every value, and matching the -2.5296 recorded in 2.22
for this beam with no material assigned.

**Written into the code:** passing both `component` and `apply` is refused.
Silently preferring one would make the other a no-op — a sweep that varied
nothing, whose flat response reads as "this parameter does not matter" rather
than as a mistake, which is the failure shape this project keeps finding. Also
pinned without solving: sweeping `size[0]` leaves `size[1]` and `size[2]`
alone, since rebuilding the whole vector from one value would change the
cross-section at every sample and still draw a smooth curve.

**Not done:** the progress bar still sits at 0 until the sweep completes —
`parameter_sweep` takes no callback, and threading one through is the real
fix; the panel says so meanwhile. No CSS for the new panel classes. Phase D
items 2 (material comparison table), 3 (strain margin) and 4 (report export)
are untouched, and item 3 is what `last_solve` was retained for in C4.


### 2.28 Per-solve sweep progress — the item deferred twice

2.26 recorded that the progress bar sat at 0 until a sweep finished, because
`parameter_sweep` took no callback. 2.27 recorded it again. Two deferrals is
the point at which "not done" stops being a record and becomes a habit, so it
is this fire's item rather than another ROADMAP line.

`parameter_sweep(..., on_progress=None)` fires `(done, total)` after each
solve; `sweep_document` forwards it; `_run_analysis` schedules the message
onto the loop with `run_coroutine_threadsafe`, which is the pattern the
animation already used from its worker thread.

**The total counts both resolutions.** N values is 2N solves, and reporting N
would have the bar finish at 50% and then sit there — a different way of
looking broken. `parameter_sweep` computes it, because it is the function that
knows whether an alternate solve was requested; a sweep without one correctly
reports N.

**Verified end to end without solving.** `response_probe` is replaced with an
instant fake so the *real* `sweep_document` and `parameter_sweep` run and fire
their callbacks — what is under test is the callback path, not the solver.
Progress arrives as exactly `0, 1, 2, ... 2N`: monotonic, one per solve, no
gaps, ending at the total, every message carrying the originating
`request_id`. Also checked directly on `parameter_sweep`: with an alternate it
ends at 2N, without one at N, and omitting the callback still works, since
every existing caller passes nothing.

**The panel's admission is removed because the limitation is gone**, and a
test now asserts the text is *absent* — an apology for a fixed problem is its
own kind of stale documentation.

**Not done:** cancelling mid-sweep stops the job but the already-scheduled
progress messages are not drained, so a cancelled sweep can emit one or two
more `analysis_progress` frames after its `cancelled`. Harmless — the store
clears progress on `cancelled` — but the ordering is not guaranteed. No CSS
for the panel classes. Phase D items 2-4 remain.


### 2.29 Phase D.2, the material comparison table — a ratio that cancels the tier error

Mary's D.2 rests on one claim: *"a ratio on a fixed mesh, so the systematic
tier error cancels almost exactly."* That is testable, and it holds.

One shared mesh at one Poisson ratio, two silicones 2.206x apart in modulus:

| | E | peak deflection | converged |
|---|---|---|---|
| Ecoflex 00-30 | 68 900 | 6.9964 mm | yes |
| Dragon Skin 10 | 152 000 | 3.2278 mm | yes |

Deflection ratio **2.168x** against a modulus ratio of **2.206x** — **0.983 of
exact 1/E**, on a beam whose *absolute* deflections are 0.36-0.56 of closed
form. The systematic error really does divide out, which is what makes this
table quantitative where a millimetre figure is not. It also reproduces the
0.98 recorded in the README for a 2.2x gap.

`material_table` is a second `ANALYSIS_KINDS` entry, so it inherits C2's
transport, C3's cancellation and the envelope/`certifiable` contract without
new message types — which is what that design was for.

**Written into the code:** `report.comparison_quantities` marks absolute
deflections `trustworthy=False` and the ratios `True`. That split *is* the
result: the millimetres are the numbers the ratio is built from, and hiding
them would leave a reader unable to see whether both parts barely moved, but
presenting them unmarked would invite exactly the reading the tier cannot
support. A ratio is also marked untrustworthy when **any** solve in the
comparison failed to converge — a ranking against an unfinished number looks
identical to one against a finished one.

**The preview guard is pinned end to end.** `compare_materials` refuses
`quality="preview"` with more than one material, because preview reaches
*self-inconsistent* fractions of closed form (0.55 and 0.88 for two silicones
where accurate gives 0.50 and 0.56) and an error that varies with stiffness is
precisely what a ranking cannot have. The transport passes `"accurate"`
literally rather than forwarding a client's choice, so the refusal cannot be
argued past from the UI, and a test asserts both halves.

**Not done:** the table shows peak deflection, which `Comparison` itself warns
about when the peak is not a coherent feature of the field —
`tip_displacement` is the mean over the loaded region and is the honest
alternative, but it is a vector and needs a projection choice this fire did
not make. The comparison always runs the three default silicones; the UI
offers no material picker. Phase D items 3 (strain margin) and 4 (report
export) remain.


### 2.30 Phase D.3, strain margin — the location/magnitude split, measured

Mary's D.3: *"the honest form of 'will it work' — not force magnitude, but
`margin_to(elongation_at_break)`. Surface peak **location** (trustworthy) and
peak **magnitude** (usually not) separately; that split teaches more than
either number."*

The split is now the UI's central claim, so it was measured rather than
repeated. One cantilever, two resolutions:

| | tets | peak | location |
|---|---|---|---|
| resolution 8 | 768 | 0.01678 | (-5.33, 8.89, **13.96**) |
| resolution 12 | 1152 | 0.01859 | (-5.33, 8.89, **15.66**) |

**Location moved 1.70 mm — a sixth of a coarse cell, with x and y identical —
while the magnitude moved 10.8%.** The claim holds, and the asymmetry is
large enough to justify reporting the two with different marks rather than
averaging them into one confidence.

`strain_margin` is a third `ANALYSIS_KINDS` entry. It reads
`record.last_solve`, which is what C4 retained it for — `strain_report` needs
`mesh.tets`, which never goes on the wire — and runs **one** further solve at
a second resolution, because `magnitude_trustworthy` is False without one and
refuses to be talked round.

**`Quantity.location` is finally used for what it was added for.**
`strain_quantities` had been formatting coordinates into `basis` prose, and
the scalar it reported was a *distance from the origin*, which is not a
position: a viewport that wants to draw a marker cannot parse a sentence. The
coordinates now travel as data and a test asserts `basis` no longer contains
them.

**Written into the code:** `MIN_REPORTABLE_STRAIN = 1e-4`. Below it a margin
is ~100% of whatever elongation-at-break is passed — a reassuring number that
says only "this part barely moved". A synthetic 1e-7 stretch is pinned as
producing exactly that reassuring `margin_to(9.0) > 0.999`, and the transport
marks such a result not certifiable and says why. A strain margin requested
with no solve retained is refused rather than silently re-solving, since the
last edit may have changed the part.

**Not done:** the margin needs `elongation_at_break` passed by the caller and
the UI has no field for it, so the panel currently shows peak and location
without a margin. The datasheet figure lives on `Material` for some presets
and not others, and picking it up automatically would quote a margin against a
number the user did not choose. D.4 (report export) is the last Phase D item.


### 2.31 Finishing D.3: the margin the feature is named for

2.30 shipped a "strain margin" that reported peak and location and no margin,
because `elongation_at_break` had to come from somewhere and I would not
default it. That left the feature not doing the thing it is called.

**A claim in 2.30's own entry was wrong.** I wrote that the datasheet figure
"lives on `Material` for some presets and not others". It lived on none of
them — `Material` had no such field. The correction is the fix:
`elongation_at_break: Optional[float]`, as a **fraction**, populated for
exactly the two materials this repo already cites in `sim/strain.py` (Ecoflex
00-30 at 9.0, Dragon Skin 30 at 3.64) and `None` for the other eight.

**None is the point, not an omission.** `margin_to` divides the measured peak
by this number, so an estimated figure yields a margin that is confident,
plausible and invented. Eight of ten presets are not offered in the picker,
and the panel says how many and why.

**The units slip is the failure worth guarding, because it reassures.**
Measured on a 50% stretch:

| break strain used | margin |
|---|---|
| 9.0, the fraction | **94.4%** |
| 900, the percentage | **99.9%** |

A percentage entered where a fraction belongs does not error — it divides the
peak by 100x too much and reports the part as essentially safe, in the
direction that gets something built. So the figure is stored as a fraction on
the preset rather than typed by a user, the transport refuses non-positive
values with the 9.0-not-900 explanation in the message, and a test pins that
the slip moves the margin *toward* "certainly safe".

**Written into the code:** `/materials` reports the figure as `null` where
unknown so the UI can distinguish "no figure" from "a small figure"; the
transport reaches for no preset behind the caller's back, and a test asserts
`PRESETS` and `DEFAULT_MATERIAL` appear nowhere in `_run_strain_margin`; with
no break strain requested the result carries a note saying a margin was
omitted rather than defaulted.

**Not done:** the picker offers a *material's* break strain but does not check
it against the material actually assigned to the part — a user can compute an
Ecoflex margin on a Dragon Skin finger. Reading the assigned material would
need the material field sampled at the peak element, which is knowable and was
not done here. D.4 (report export) is the last Phase D item.


### 2.32 The margin now knows what the part is made of

2.31 left a hole recorded in its own entry: the break-strain picker offered a
list of materials while the transport had no idea what the part was made of,
so an Ecoflex margin could be computed on a Dragon Skin finger. Those two
break at 900% and 364% — a factor of 2.5 in a number that answers "will this
survive", in whichever direction the user happened to click.

`MaterialField.dominant_at(point)` returns the single material at a point, or
`None` where it is a blend. `_run_strain_margin` samples it at the peak
element's centroid and **refuses** a break strain that disagrees with the
material actually there, naming both figures.

**The blend case is the interesting half.** Modulus and density interpolate
and the field already mixes them; elongation at break does not. A 50/50 blend
of a silicone breaking at 900% and a plastic breaking at 6% does not break at
453%, and reporting that would be a fabricated number wearing a computed one's
clothes — so `dominant_at` returns `None` there and the result says the peak
sits in a graded region rather than picking the nearer end.

**Measured on a PLA-to-Ecoflex gradient over 40mm:**

| z | resolved as | weight |
|---|---|---|
| 0 | PLA | 1.000 |
| 2 | PLA | 0.950 |
| 20 | **blend** | 0.500 |
| 38 | Ecoflex 00-30 | 0.950 |
| 40 | Ecoflex 00-30 | 1.000 |

`DOMINANT_MATERIAL_WEIGHT = 0.9` is the threshold, named rather than inline:
below it the point is a blend, and 0.9 rather than something nearer 1.0
because a graded field never reaches exactly 1 at a sampled centroid — the
question is "is this essentially one material", not "is it purely one".

**Written into the code:** the mismatch refusal, the blend note, and a note
naming the material the peak sits in along with its volume fraction — plus,
where that material has no citable figure, a statement that any margin is the
caller's assertion rather than a datasheet's.

**Not done:** the refusal compares against the *dominant* material's figure,
so a part whose peak sits in a blend accepts any break strain the caller
passes, with only a note to say the blend has none. Refusing outright there
would be defensible and would also block a user who knows their own blend.
D.4 (report export) is the last Phase D item and is now the only one
outstanding.


### 2.33 Phase D.4, report export — Phase D closes

Mary's D.4: *"what makes 1-3 survive leaving the screen. Without it a user
screenshots a number and every caveat evaporates at the moment it gets
shared."*

`Report.to_html` and `to_markdown` already existed and were already careful,
so this fire is plumbing rather than rendering: every analysis now builds a
`Report` server-side and `ProjectRecord.last_report` retains it, with
`GET /export/{id}/report.html` and `.md` rendering it.

**Built from the live `Quantity` objects, never from the JSON that was sent.**
Rebuilding them from a wire payload would skip `Quantity.__post_init__` — the
check that refuses a number with no basis — and the export would become the
one path in the system where that guarantee did not hold. A test asserts the
route reads `last_report` and parses nothing out of a request body.

**Verified as an invariance rather than "a file came back":** for both
formats, every quantity name, every basis, the tier envelope, the note and
the **mark on the unverified number** must all appear in the output. Losing
any one of them turns a qualified result back into a bare figure, which is
what a screenshot already does for free.

**The `<` case has its own test, because HTML can make a row vanish.** An
unescaped `<` opens a tag and the browser swallows everything to the next
`>`, so a basis reading "strain < 0.05" would leave the rest of that row
*absent* rather than corrupt — the same laundering `report.py` exists to
prevent, arriving through the renderer instead of through a caller.
`&lt; 0.05` is asserted present along with the text after it.

**Written into the code:** exporting with no analysis returns 409 and says
why, including that an edit drops the retained result; an unknown format is
refused rather than defaulting to HTML; and `invalidate_solve` clears
`last_report` alongside `last_solve`, on the same reasoning — a report of a
shape that has since changed is worse than no report, because its numbers are
real and describe a part that no longer exists.

`Report.__post_init__` refusing an unknown tier is what stops an export
becoming a way for a number to escape without its accuracy band, and
`_retain_report` passes the tier explicitly rather than defaulting it.

**Phase D is complete** — sweep UI, material table, strain margin, report
export.

**Not done:** no UI button for the export; the endpoint exists and the panel
does not link to it. Only the *last* analysis is retained, so a user who runs
a sweep and then a strain margin can export only the second. Figures are not
attached — `Report.figures` and `line_chart` exist and the sweep's two traces
would be the obvious first use.


### 2.34 P3 foundation: selecting a region by the feature that made it

The README has said since M0 that provenance tags exist "for face-picking and
boundary-condition region selection", and they had never been used for either.
`tree/provenance.py` now answers the question they were built for: for each
point, which leaf feature node does it belong to.

**The property that makes it worth having, measured.** Two overlapping boxes
joined by a blend, meshed at resolution 14: box A takes 648 vertices at mean
x = -8.19 (it is centred at -8), box B takes 567 at +9.35 (centred at +8),
disjoint and complete. Widen B and remesh — 960 vertices where there were
1215 — and A's selection is re-evaluated and still lands on A. The stale index
selection from the first mesh does not: reused on the new one it drifts more
than a millimetre off the feature it was taken from, which is exactly what
`boundary.py` already warns about `indices` selections doing.

**Two things were wrong before they were measured, and both looked fine.**

*The composite competed with its own operands.* `geometry_nodes` first
returned every non-boundary node, which includes `SmoothUnion` — and a
composite compiles to the combined surface, so its distance is ~0 everywhere
on it. The winner then fell out of tie-breaking rather than geometry: all 216
mesh vertices went to one operand and none to the other. Only **leaf**
geometry nodes are candidates now, which excludes pass-throughs like
`MaterialAssign` for the same reason.

*"Nearest surface" is wrong in a volume.* The obvious rule — smallest
`|phi_i|` — is right on a surface and wrong inside one. At the centre of box
A, `|phi_A|` is 10 because A's own surface is far away, while `|phi_B|` is 6,
so the most unambiguously-A point in the part was labelled B. The rule is now
containment first: inside exactly one leaf, that leaf; inside several, the one
it is deepest inside; inside none, the nearest surface.

**Written into the code:** an unknown node id **raises** rather than returning
an all-False mask. An empty selection and a mistyped id are indistinguishable
downstream, and a boundary condition that selects nothing does not fail — it
leaves the body unconstrained and the solve then reports rigid-body drift as
deflection.

Also recorded in the docstring: at a blend the boundary between two labels
sits where the depths cross and moves with the blend radius. "Which feature is
this point part of" has no crisp answer inside a smooth join, and that is a
property of the question rather than a defect.

**Not done:** this is the mechanism, not the feature. There is no
`Selector("provenance", ...)` kind — `Selector.mask(points)` takes only
points and has no document to resolve an id against, so wiring it needs a
decision about where the document reference comes from. No click-to-select in
the viewport, and `ParamPanel` still renders "region: {kind} (edit via the
API)" for every selector that is not a half-space. Those are the rest of P3.


### 2.35 P3: `Selector("provenance")`, and where the document reference comes from

2.34 built the mechanism and stopped at a design question I did not want to
answer in the last twenty minutes of a fire: `Selector.mask(points)` takes
only points, so a selector naming a *feature* has nothing to resolve against.

**The answer: a runtime-only `context` on `Selector`, attached when the
boundary condition is built.** `Document.boundary_conditions()` already has
the document in hand and now passes it to `node.boundary_condition(document)`,
which forwards it to `selector(document)`. The node params still serialise as
`selector_kind`/`selector_params` exactly as before; the context is attached
afterwards and never reaches the saved file — a test asserts `"context"` does
not appear in the JSON and that reloading re-attaches it to the *new*
document.

That is what lets a saved project resolve against whatever the tree looks like
on reload, which a frozen coordinate or index list cannot.

**Verified through the whole boundary-condition path**, not just the mask:

| | vertices | fixed | mean x of the anchored set |
|---|---|---|---|
| as built | 1215 | 648 | **-9.21** |
| after widening the other box and remeshing | 960 | 396 | **-10.10** |

Box A is centred at -8. The anchor follows the feature across a change in
both vertex count and selected count. The mean shifts because the blend
boundary moves with the other box's width — which the rule's docstring
already records as a property of the question rather than a defect.

**Written into the code:** a `provenance` selector with no context **raises**
rather than returning an all-False mask. That failure is otherwise silent: a
boundary condition selecting nothing does not error, it leaves the body
unconstrained, and the solve then reports rigid-body drift as deflection.
Every other selector kind still works from points alone, and a test pins that
too — `context` is optional, not a new requirement on `half_space`.

**Not done:** no click-to-select in the viewport, and `ParamPanel` still
renders "region: {kind} (edit via the API)" for every selector that is not a
half-space — so the kind exists and cannot be chosen by hand. Those are the
remaining two thirds of P3. The blend-band boundary moving with an unrelated
parameter is recorded rather than solved.


### 2.36 P3: every selector kind is editable, and the API fallback is gone

`ParamPanel` printed *"region: {kind} (edit via the API)"* for any selector
that was not a half-space — the UI admitting it had no editor, called out by
line number in Mary's audit. It is the reason `provenance` stayed unreachable
by hand after 2.35 made it work: the kind existed and could not be chosen.

All six kinds now have editors: `half_space` (unchanged), `box` (lo/hi
vectors), `sphere` (centre, radius, and the inside/outside choice that anchors
a hollow part's outer surface), `all`, `indices`, and `provenance` — a picker
over the document's leaf features.

**`SELECTOR_KINDS` is now the single source of truth**, and a test asserts it
does not drift from what `Selector.mask` actually implements — declared and
handled agree at six each. A second test keeps the panel in step: a kind the
kernel evaluates and the panel cannot edit is reachable only from Python,
which is the whole failure being closed. Confirmed discriminating with a
negative control.

**The panel's leaf rule matches the kernel's, and the test says why they
agree.** `geometry_nodes` excludes any node with inputs that are nodes in the
document; the panel excludes boundary-condition types and nodes with inputs.
Those are the same set because a boundary condition always has an input — it
is chained onto the shape it applies to — and the panel needs the explicit
type list because it cannot call `isinstance`.

**Two editors carry warnings rather than just fields.** `indices` says that
the mesh is rebuilt on every parameter change, so the indices will silently
name different parts of the part — the kernel already raises about this, but
by then the user has chosen. `provenance` says what it buys: it names a
feature and is re-resolved after every edit, where a box or half-space is
coordinates and drifts when the part moves. And with no leaf feature to
select it says so instead of offering an empty dropdown.

**Not done:** click-to-select in the viewport, which is the last third of P3
and needs picking, raycasting, and resolving a picked triangle to a
provenance tag over the wire. The `indices` editor is read-only — it reports
the count and the hazard but offers no way to build a list, which is
defensible for a kind the docs steer away from and is not an editor in the
full sense.


### 2.37 P3 complete: click-to-select

The last third. `POST /projects/{id}/pick` takes a point and returns the
feature-tree node it belongs to; the viewport raycasts a click on the rest
mesh and writes the result into a provenance selector.

Resolution stays kernel-side because it compares the leaf geometry fields,
which the browser does not have — shipping every feature's SDF to the client
to avoid one round trip would be the wrong trade twice over.

**Verified as agreement, not as "a route responds."** The HTTP path and
`nearest_source` must never disagree: if they did, the boundary condition the
user sees selected and the one the solver applies would be different
features, and nothing downstream would notice. Sampled across the mesh,
**15/15 points agree**, plus the two box centres resolving to their own boxes.

**Three decisions that are each a guard:**

*Picking is on the rest mesh, not the solved one.* A solved view is
displaced, so a click on it names a point the geometry no longer occupies —
the kernel would resolve it against the undeformed field and answer about the
wrong place, confidently.

*A miss is reported, not refused.* A ray that misses still produces a point,
and the nearest-surface fallback answers about it. The endpoint returns
`inside: false` and the client ignores it, which is what stops a click on
empty space silently re-anchoring a boundary condition to whichever feature
happened to be closest. Refusing server-side would be wrong: the query is
legitimate and only the caller knows whether it was a hit.

*Picking is armed only while a provenance selector is selected.* Otherwise a
stray click on the model would re-anchor whatever node was highlighted — an
edit the user did not ask for and cannot see they made, since the part looks
identical and only the support has moved.

**P3 is complete**: the provenance mechanism (2.34), the selector kind
(2.35), editors for every kind (2.36), and click-to-select.

**Not done:** the pick returns a *feature*, not a face. Clicking two different
faces of the same box gives the same answer, which is right for "fix this
feature" and not for "fix this face" — face-level identity would need the
geometry split further than the feature tree does. No hover highlight, so
there is no feedback before the click.


### 2.38 P4.5: CI, and the tier partition it has to preserve

*"A 100-minute suite with nothing running it. The tiering in `pyproject.toml`
was designed for exactly this and is currently unused."*

`.github/workflows/tests.yml` runs the fast tier on every push and pull
request, the frontend checks alongside it, and the solve tier nightly on a
cron. The solve job is gated to `schedule` and `workflow_dispatch` only —
~100 minutes on every push would be ignored within a week, which is the same
as not having it.

**The risk in a CI file is not that it fails, it is that it passes.** If the
two tiers do not partition the suite, tests fall between them and never run
while every push reports green — and the tests that would fall are the slow
ones, which are the only thing standing between this project and a
confidently wrong number.

So the test extracts the pytest invocations *from the workflow* and runs
them, rather than reading the file and agreeing with it:

| | collected |
|---|---|
| fast tier | 673 |
| solve tier | 87 |
| union | **760** |
| whole suite | **760** |
| overlap | **0** |
| gaps | **0** |

**Two parsing bugs in that test, both of which read as an empty tier rather
than as a broken parse.** Appending `-q` to a command that already had one
gave `-qq`, which collapses pytest's output to per-file counts with no node
ids — "collected nothing". And `str.split` on `-m "slow or solve"` produces
four tokens, so the solve tier collected nothing for a second, different
reason. `shlex.split` and a single `-q` fix them; both are recorded in the
helper's docstring, because the symptom is indistinguishable from a genuinely
empty tier.

**Also pinned:** the frontend job uses `tsc -b --force`, because `tsc -b` is
incremental and reported success in 406ms from cache in session 117 without
checking the code just written; CI installs the same way the README documents,
since CI that installs differently tests a configuration nobody uses.

**Note on what this does when pushed:** the workflow runs on GitHub on every
push to this repository and nightly at 03:17 UTC, consuming Actions minutes.
That is the requested behaviour, stated here because it is the first thing in
this repo that runs automatically.

**Not done:** P4.6, no lockfile — CI resolves dependencies fresh each run, so
a dependency release can turn it red without a commit. The workflow says so
in a comment rather than pinning versions there, since pinning belongs in the
project rather than in its runner. P4.7, the single-tenant backend decision,
is untouched.


### 2.39 P4.6: a lockfile, verified before it was adopted

Every dependency was declared unpinned, so 2.38's CI resolved fresh on every
run — a release upstream could turn it red with no commit here, and a green
run described whatever the index happened to hold that morning.

`uv.lock` pins 69 packages. CI now installs with `uv sync --all-extras
--frozen`; the flag is load-bearing, because without it `uv sync` re-resolves
and the lock guarantees nothing.

**The finding that made this worth doing carefully: a lock resolved today is
not the environment that passes.** Nine direct dependencies differed from what
was installed and passing —

| | locked | was installed |
|---|---|---|
| jax / jaxlib | 0.11.1 | 0.11.0 |
| numpy | 2.5.3 | 2.5.2 |
| trimesh | 5.1.0 | 5.0.0 |
| scipy | 1.18.1 | 1.18.0 |
| pydantic | 2.13.5 | 2.13.4 |
| websockets | 17.1 | 17.0.1 |
| uvicorn | 0.52.4 | 0.52.3 |
| pyvista | 0.48.4 | *absent* |

So adopting the lock unverified would have pointed CI at an environment nobody
had ever run, while looking like an improvement in reproducibility. A
lockfile's whole claim is "this configuration works", and an unverified one is
a false guarantee rather than a missing feature.

**Verified by installing it and running the suite: 673 passed**, the same
count as the development environment, in a clean venv carrying the locked
versions (confirmed: jax 0.11.1, numpy 2.5.3, trimesh 5.1.0). The lock now
describes a measured configuration.

**Written into the code:** a test asserts the lock exists, covers every
declared dependency including the dev extras, and that CI passes `--frozen`
rather than merely `uv sync`. The README documents `uv sync --all-extras` as
the install and notes that `uv pip install -e ".[dev]"` still works and
resolves fresh — useful for finding out whether a newer dependency breaks
anything, and not what CI runs, so a green result there says less.

**Not done:** no Dockerfile, the other half of P4.6. `uv sync` itself was not
run on this machine — it replaces `.venv`, which would have destroyed the
working environment mid-fire — so the *locked set* is verified and that exact
command is not; the equivalent install was done through `uv export` plus
`uv pip install`. P4.7, the single-tenant backend, remains a decision rather
than a task.


### 2.40 The CI pipeline, actually run

2.38 shipped a workflow and 2.39 pointed it at the lock. Neither fire ran the
commands it wrote — 2.39 said so explicitly: *"I verified the locked set, not
the literal command."* A runner nobody has executed is the same class of
artefact as a lockfile nobody has installed: it looks like a guarantee and is
an assumption.

`gh` is not authenticated here, so the run status on GitHub cannot be read
from this machine (and `gh auth login` is interactive credential entry, which
is not something this loop does). What *can* be done locally is run the
pipeline itself, which is the part that would fail.

**Every command in the workflow, executed in a fresh `git clone` of the repo:**

| job | command | result |
|---|---|---|
| fast | `uv sync --all-extras --frozen` | ok |
| fast | `uv run pytest tests/ -q` | **674 passed, exit 0** |
| frontend | `npm ci` | exit 0 |
| frontend | `npx tsc -b --force` | exit 0 |
| frontend | `npx vite build` | exit 0 |
| frontend | `npx oxlint src` | exit 0 |

The clone had no `.venv` and no `node_modules` — only `uv.lock` and
`package-lock.json` — so this is the cold-start path CI takes rather than a
warm local one. The synced environment carried the *locked* versions (jax
0.11.1, numpy 2.5.3, trimesh 5.1.0, pyvista 0.48.4), confirming `--frozen`
installs what the lock says rather than re-resolving.

**Written into the code:** `uv lock --check` runs as a test. `--frozen` fails
when the lock drifts from `pyproject.toml`, and that failure would otherwise
surface in CI minutes after a push for a reason visible locally in two
seconds — someone adds a dependency and does not re-lock. A second test pins
that the workflow still contains the exact commands that were verified, so a
later edit cannot quietly diverge from what was actually tried.

**Not done:** the solve tier's command was collected (87 tests) but not run to
completion here — it is ~100 minutes and the fast tier already exercises the
same install path. Whether the workflow *has* run on GitHub is still unknown
from this machine. No Dockerfile, the remaining half of P4.6. P4.7, the
single-tenant backend, remains a decision rather than a task.


### 2.41 The report export, reachable — and the noise floor drawn to scale

2.35's own entry listed what it had not done: *"there is no button for it —
the endpoint exists and the panel does not link to it, so the feature is
reachable by URL and not by hand"*, and *"no figures are attached, though
`Report.figures` and `line_chart` both exist and the sweep's two traces are
the obvious first use."* Both are closed.

**The chart had to be built carefully, and the reason is not cosmetic.**
`line_chart` took one series. A sweep has two — the response at the primary
mesh resolution and at an alternate one — and the vertical gap between them
*is* the sweep's noise floor, the quantity `trustworthy` reduces to a boolean.
Drawing them as two charts, each scaled to its own data, maps both to the same
range: the curves land on top of each other whatever their disagreement, and
the reader sees perfect convergence exactly when there is none. That is this
project's failure mode in picture form, and it is the same mistake
`compare_animated` avoids by giving every material one deflection scale.

So `line_chart(overlay=...)` computes one range across both series, and the
shared scale is tested by construction rather than by looking at it:

| check | result |
|---|---|
| a constant +1 offset, in drawn pixels | constant 15.82 px gap, spread <= 0.02 (2dp rounding) |
| identical series | coincide exactly |
| overlay of different length | refused |
| non-finite overlay | refused |

The first two are a matched pair: the offset test alone would pass for a chart
that shifted the second trace by a fixed amount regardless of the data, and
the coincidence test alone would pass for the collapsed-scale bug.

**And then a second distortion, in the axes.** With the shared scale working,
I checked whether the gap is actually *visible* at realistic magnitudes. On an
`x**-2.5` sweep over 8..22 with a uniform **2%** difference between the two
resolutions:

| axes | pixel gap, small end | large end |
|---|---|---|
| linear | 0.30 | 3.70 |
| log-log | 1.35 | 1.36 |

The disagreement is 2% *everywhere*. On linear axes it is drawn proportional
to the response, so the picture says the noise floor grows with the value — and
at the small end it is a third of a pixel, i.e. invisible. Log-log is also the
space the exponent is fitted in, so it is the space the answer lives in. Ticks
stay in the original units and the axis names gain "(log)"; non-positive data
falls back to linear rather than losing the figure.

**The same fix on screen.** `SweepPanel`'s live trace already shared one range
across both series — correct — but was linear, so it carried this second
distortion under a caption reading "the gap between them is this sweep's noise
floor". It is now log-log too. Screen and exported document must not draw one
measurement two different shapes.

**A guard that existed only in the docstring.** `line_chart` has claimed since
it was written that "the series is clipped to the plot box, so a stray point
cannot draw over the labels and hide them". There was no `<clipPath>` in the
output and no clipping of any kind. It is now a real `clipPath`, with an id
derived from the data so two charts on one exported page cannot collide on it
— a shared id would silently apply the first chart's box to the second.

**A NameError that read as an ordinary refusal.** Wiring the figure in passed
`response`, which was not a local — the name only existed inside a
`params.get(...)` call. `_start_job` catches everything and sends
`{"type": "error", "message": str(exc)}`, so a bug in the server arrived at
the client in exactly the shape of a deliberate refusal ("nothing to compare",
"resolution must differ"), with the traceback discarded. Five transport tests
failed and all five could see only `type == "error"`. Both handlers now
`logging.exception` before relaying, so the traceback survives.

**Reachable by hand:** `SweepPanel` links to `/export/{id}/report.html` and
`.md`, inside the block that renders the analysis — only the last analysis is
retained server-side, so an always-live button could export a different run
than the one on screen. A cross-boundary test pins the UI's URL against the
registered OpenAPI path and the offered formats against the route's own guard.
Session 135 got this URL wrong in its own tests (`/projects/` for `/export/`),
which is why the two sides are checked against each other rather than each
against a literal.

*Note for a later fire:* walking `app.routes` finds nothing on this FastAPI —
included routers are wrapped in `_IncludedRouter` objects with no `.path`, so
a route test built that way passes by comparing an empty set against nothing.
Read `app.openapi()["paths"]`.

**A collision that turned out to be correct.** The clip id is a hash of the
drawn geometry, and `[1,2,3]` and `[5,6,7]` produced the same id. That is not a
bug: the y axis autoscales, so those two datasets draw *the same line* — only
the axis labels differ, and labels sit outside the clip. Identical geometry
needs an identical clip box, so sharing one is right. Pinned as a test with
the reasoning, so nobody "fixes" it by hashing raw data. Dimensions are in the
hash, so charts of different sizes do differ.

**Not done:** the material-table and strain-margin reports still carry no
figure — a bar chart per material would need a second chart type, and this
fire's whole point was that a chart which flatters is worse than none. The
`indices` selector editor is still read-only. Only the last analysis is
retained, so a sweep-then-strain sequence loses the first. No Dockerfile.


### 2.42 A3, second half: `revolve` on a real axis, and what "u < 0 folds" cost

Session 128 gave `extrude` a sketch plane and left `revolve`, `loft` and
`sweep_along_path` on `axis=`. Phase A is Mary's top priority and A3 is the
item that "makes the workflow feel like CAD rather than posing primitives", so
this closes `revolve` — the one that matters most here, since bellows,
diaphragms, bladders and tubes are all solids of revolution.

**A revolve is less constrained than an extrude, and that was measured rather
than assumed.** `WORLD_PLANES` has no `"y"` because the legacy y-extrusion uses
a left-handed (x, z) frame, so every right-handed plane mirrors the profile.
That trap cannot exist for a revolve: the radius is `norm(perpendicular
component)`, and a norm cannot see which way the in-plane frame turns.

| | measured |
|---|---|
| plane vs legacy `axis`, for x, y **and** z | max abs diff **0.000** |
| across five in-plane reference directions | spread **0.000** |
| same probe against a wrong axis | 6.325 |
| against a shifted origin | 2.000 |
| against a flipped normal | 7.000 |

The last three are what make the first two agreement rather than a comparison
that cannot fail. The flipped-normal figure is its own finding: a revolve is
indifferent to the frame's *rotation* and not to its *direction*, because the
normal sets which way the profile's height runs.

**Verified against a closed form, not only against itself.** The two paths
agreeing to 0.000 would be satisfied by two identical mistakes. Pappus's
theorem gives the volume of any solid of revolution exactly: `V = 2 pi Rbar A`.
A 3x3 section at radius 4..7 is 311.018 mm^3.

| resolution | meshed | ratio |
|---|---|---|
| 48 | 307.887 | 0.9899 |
| 64 | 307.989 | 0.9903 |
| 96 | 310.289 | 0.9977 |
| 128 | 310.579 | 0.9986 |

Approaching from below and rising, which is what marching cubes must do on a
curved surface. And **tilting the axis is a rigid motion**, so the volume must
not move: across normals at 0, 30, 45, 60 degrees and (1,1,1) the ratio stays
in 0.9978-0.9985, a spread of 0.07%. That invariance is what actually
exercises the plane path — the world axes could pass through index arithmetic
that never touches the frame.

**The volume probe was wrong first, and the divergence caught it.** Written
the obvious way, with `abs` per triangle, it read 1.5973 of the closed form —
a torus's inward-facing inner surface adds instead of subtracting. The tell
was not the value but its direction: it got *worse* with refinement, 1.5973 ->
1.6369. A wrong number that improves under refinement is much harder to catch.

**"`u < 0` folds onto `u >= 0`" was false, and it cost two silent failures.**
The docstring had said "fold" since M0. Folding would map `u = -2` onto
`r = 2` and contribute geometry. It does not — the profile is simply never
evaluated at negative `u`, so it is *clipped*:

* A profile drawn **entirely** at `u < 0` revolves to **nothing**. A 3x3
  rectangle at `u in [-7, -4]` produces a field that never crosses zero, and
  the first symptom is `marching_cubes` raising "field does not cross zero
  within bounds" much later, naming neither the profile nor the axis. Now
  **refused** at construction.
* A profile **straddling** the axis loses its negative half silently. A
  rectangle over `u in [-2, 6]` meshes to 338.878 mm^3 — identical to the same
  rectangle over `[0, 6]`, and to a solid disc of radius 6 (339.292 closed
  form), where the annulus someone drawing -2..6 may have meant is 301.593.
  Now **warns**, and the warning reaches the node in the UI through the
  existing `node_notes` path rather than only the server log.

This is reachable from the panel: `RevolveParams`' offset slider runs down to
0, and at the default width of 6 that puts the profile at `u in [-3, 3]`.

**The axis was not editable at all.** `RevolveParams` had width, height and
offset and no axis control, so every revolve placed in the app spun about
world Z whatever the document said. It now has the same world/custom selector
the extrude panel has, offering all three world axes — including `"y"`, which
the extrude panel cannot offer — plus a custom direction and through-point. No
in-plane reference control, deliberately: a control that provably cannot
change the output teaches the user that the plane is being ignored.

**Not done:** `loft` and `sweep_along_path` still take `axis=` only, so A3 is
two-thirds outstanding. `loft` needs more thought than `revolve` did — it
interpolates two profiles along an axis and a plane version has to decide
whether the second profile sits on a parallel plane or its own.


### 2.43 A3 for `loft`, and the cost of blending distance fields

`revolve` got planes last fire. `loft` is the third of four sweep nodes and
the one whose method is an approximation, so the plane work was the smaller
half of this.

**Loft takes the extrude constraint, not the revolve one — measured.** Its
(u, v) come from two world axes in ascending order, exactly as `extrude`'s do,
so `axis="y"` is left-handed. x and z reproduce exactly (max abs diff
**0.000**); every same-order plane choice for y — sixteen combinations of
origin, normal sign and reference — is off by **at least 2.000**. There is a
match at normal `-y` with the two profiles **exchanged** (1.9e-06), but that
is a different call rather than a plane a caller can be handed, so
`plane_for_axis` still refuses `"y"` and is right to.

**Verified against the frustum closed form.** A linear blend of two similar
profiles is a frustum: `V = 4L/3 (ha^2 + ha hb + hb^2)` for squares,
`pi L/3 (ra^2 + ra rb + rb^2)` for circles.

| | 64 | 96 | 128 | 160 |
|---|---|---|---|---|
| circles 4->2 | 0.9956 | 0.9977 | 0.9984 | 0.9987 |
| squares 4->2 | 0.9882 | 0.9895 | 0.9899 | 0.9904 |

Circles reach the closed form; squares stall near 0.990 on the same mesh. That
gap is not meshing — it is the finding below. Tilting the blend direction is a
rigid motion and the volume does not move (spread < 1% across four normals),
which is what exercises the plane path rather than index arithmetic.

**The blend cuts corners, between *identical* shapes.** Measured by bisection
along rays — no grid, no meshing, so this is the method's own error. Squares
of half-width 4 and 2 blended at t=0.5 should give half-width 3:

| ray | blend | interpolated square |
|---|---|---|
| 15, 30, 60, 75 deg | exact | exact (diff 0.00000) |
| 45 deg (the corner) | 4.000 | 4.2426 |

The corner is chamfered by **0.243**. Interior distance is measured to the
nearest *edge* while exterior distance near a corner is measured to the
*point*, and those do not interpolate to the same shape. Costs 1.38% of area
at mid-height for a square, 0.55% for a hexagon, 0 at either end where nothing
is blended, and **0 for circles** — the -0.018% measured there is exactly a
192-gon's own approximation of a circle. Recorded as `LOFT_CORNER_CHAMFER`.

**The obvious similarity screen is blind to the worst case.** The first metric
tried was the isoperimetric ratio `4 pi A / P^2` — scale- and
rotation-invariant, cheap, and it scores a square lofted to *the same square
turned 45 degrees* at **0.000**, which is the largest error in the whole
calibration at **-19.6%**. It was replaced by the normalised symmetric
difference between the profiles, each centred and scaled to unit area, and the
calibration re-run against the true (Minkowski) loft:

| case | gap | error |
|---|---|---|
| circle -> circle | 0.000 | -0.00% |
| square -> square | 0.000 | -1.38% |
| hexagon -> hexagon | 0.000 | -0.55% |
| circle -> hexagon | 0.074 | -2.37% |
| circle -> square | 0.184 | -7.47% |
| hexagon -> square | 0.202 | -8.86% |
| square -> square rot 45 | 0.342 | -19.60% |
| circle -> triangle | 0.365 | -10.16% |

`LOFT_SIMILARITY_FLOOR = 0.10` sits in the gap between -2.4% and -7.5%. The
relationship is monotone but not a predictor (0.365 scores -10.2% where 0.342
scores -19.6%), so it warns and does not correct. Kept as
`LOFT_SIMILARITY_CALIBRATION` data with a test that the code still reproduces
every row.

**`LoftNode`'s own docstring advertised the worst case.** It offered
"transitions from a round port to a rectangular chamber" as an example; that
pairing has a gap of 0.184 and comes out 7.5% under a real loft. It now says
so, warns, and the warning reaches the node in the UI.

**Also:** `LoftParams` had a distance slider and nothing else, so every loft
in the app blended along world Z. It now has the same world/custom selector
the extrude panel has.

**A four-failure wall with one cause, and it was my own test.** Last fire's
`test_revolve_plane` sliced `ParamPanel.tsx` from `function RevolveParams` to
the literal string `const LoftParams`. Converting `LoftParams` from a
`numericForm` constant into a real component deleted that anchor, and four
revolve tests failed for a reason with nothing to do with revolve. Both
files' slices now end at the next top-level declaration, matched structurally,
and assert that the captured block contains a component body — a slice keyed
to a neighbour's declaration form is a test that fails when unrelated code is
edited.

**Not done:** `sweep_along_path` still takes no plane — it is the last A3 item
and a different shape of problem, since a path already carries its own
directions. Loft profiles still cannot be edited in the panel ("edit the
profiles in the document for now"), so the node is only half reachable.


### 2.44 A3 complete: the swept path's frame, and a pole flip nobody could see

The last of the four sweep nodes, and the only one with no `axis=` to replace
— a path carries its own directions. What it never let a caller choose was the
profile's **roll** about the path, and the rule used instead had a hole in it.

**The bug.** Each segment took the minimal rotation from `+z` to its own
direction. That is discontinuous at `-z`, and not fixably so: approaching
straight-down from different sides gives different rolls, so no value at the
pole is the limit of all of them. Measured on an asymmetric L-profile, against
the exactly-vertical sweep:

| tilt off vertical | max abs SDF difference |
|---|---|
| 1e-2 | 4.0103 |
| 1e-4 | 4.0001 |
| 1e-6 | 4.0000 |
| 1e-7 | 4.0000 |
| 1e-8 | **0.0000** |

A discontinuity is not a large error, it is an error that **does not shrink**.
A downward channel was silently rolled 180 degrees relative to any
neighbouring non-vertical one. It meshed, solved and exported perfectly, and a
rotationally symmetric profile hides it completely — which is why nothing had
noticed. `pneumatic_channel`, the only caller in the repo, sweeps a circle.

**Two fixes, verified separately because they fix different things.**

*Frames are carried along the path.* Segments after the first are rotated from
the previous direction, so adjacent segments of one path cannot twist relative
to each other.

*`up` fixes the first segment's roll.* With it, the error is `O(tilt)` as
continuity requires — 0.120, 0.0012, 0.00001, 0 across the same four decades —
and the construction becomes **exactly equivariant under rigid rotation**:
rotating the path and its `up` together and comparing `S'(p)` against
`S(R^-1 p)` gives max abs residual **0.00000** at 30, 90 and 155 degrees.
Without `up` the same check gives 4.00000, which is what makes those zeros
evidence rather than a check that cannot fail.

**What moved, stated exactly.** Not "planar paths are unchanged" — that was
the first guess and it is wrong; a horizontal path is planar and moves by
4.000. Unchanged **iff the path lies in a plane containing the world z axis**,
because the old frame was the rotation from `+z` and transport along a great
circle *through the pole* coincides with it:

| path | max abs difference |
|---|---|
| xz plane | 0.0000 |
| yz plane | 0.0000 |
| the diagonal vertical plane x = y | 0.0000 |
| xy plane (horizontal, still planar) | 4.0000 |
| a tilted non-vertical plane | 3.9013 |
| fully 3D | 4.0138 |

Both `pneumatic_channel` paths are xz-planar, and were confirmed bit-for-bit
unchanged (max abs difference **0.000000**) against a reference implementation
of the old rule, which the test suite keeps rather than deleting.

**Also written in:** coincident consecutive path points are refused (a
zero-length segment has no direction, so it would contribute a prism with an
undefined frame); an `up` parallel to the first segment is refused rather than
normalising a zero vector into NaN; a hairpin picks its arbitrary roll
deterministically instead of pretending there is a right answer.

**A property of the construction, found while testing it.** `union` is `min`,
so at the seam between two abutting prisms both axial terms are exactly zero
and the field reports **0 for a point interior to the solid**. Subdividing a
straight path therefore leaves the solid identical and the exterior field
exact to 0.000000, while under-reporting interior depth by up to 0.857 — a
one-sided error, since `min` can only make a point look shallower.

**Not done:** the `Sweep` panel has no `up` control, so the parameter is
reachable through the document and the API but not by hand. The sharp-bend
approximation named in the docstring ("not exact at sharp path bends") is
still unmeasured — a separate item from the framing fixed here.


### 2.45 "Not exact at sharp path bends", measured

`sweep_along_path`'s docstring has carried that phrase since M0 with nothing
measuring it and nothing enforcing it — the same shape as `loft`'s "will
misbehave on dissimilar profiles", closed two fires ago. Measured, it is both
worse and more specific than the phrase suggests: the union of prisms does not
approximate a mitered joint, it **leaves the outside of every corner empty**.

**Closed form.** On the plane bisecting a corner, `P . (d_in + d_out) = 0`
gives `t_in = -t_out`. Prism 1 requires `t_in <= 0` and prism 2 requires
`t_out >= 0` — the *same* half-plane, the inner side of the bend. The outer
half lies in neither. What remains is a half-ellipse of semi-axes `R` and
`R / cos(phi/2)`, so the section is

    A / (2 cos(phi/2))

exactly **half** what a mitered joint carries, at every turn angle. Measured
against that at 15, 30, 45, 60, 90 and 120 degrees: ratio **0.994 to 0.997**.
The section's inward extent at 90 degrees measures 4.225 against a predicted
`R/cos(45) = 4.243`.

**How much is lost, in a unit that travels.** Quoted as channel length in
profile radii rather than as a percentage of a part, because the notch is
local to the corner and a percentage mostly describes how much straight run
the test part happened to have — the same defect reads 3.5% at 90 degrees on a
radius-3 channel with 20mm either side, and would read half that with twice
the run.

| turn | lost length, in profile radii |
|---|---|
| 30 deg | 0.152 |
| 60 deg | 0.283 |
| 90 deg | 0.465 |
| 120 deg | 0.772 |

**Verified scale-invariant**, which is what makes that unit legitimate rather
than convenient: measured at radius 2, 3 and 5 the ratios agree to three
decimals.

**`k` is a mitigation, not a correction.** The blend fills the notch and then
overshoots: at a 90-degree bend on a radius-3 channel the lost length runs
1.394, 1.233, 0.724 and **-1.735** mm as `k/R` goes 0, 0.33, 0.67, 1.33.
Negative means the blend puts *more* material at the corner than a mitered
joint would. So it trades a notch for a bulge and there is no value of `k`
that is simply right.

**Written into the code:** `BEND_WARN_DEGREES = 45`, and a warning naming the
sharpest corner in the path with the measured loss. 45 rather than 0 although
the defect exists at every bend — at 15 degrees it costs 0.7% of the swept
volume, below the marching-cubes error on the same part, and a warning that
fires on every non-straight path is one nobody reads. One warning per path,
not per corner, so a five-corner path does not produce a wall of near-identical
notes. It reaches the node in the UI through `node_notes`.

**Not done:** the `Sweep` panel still has no `up` control, carried over from
2.44 — the parameter is reachable through the document and the API but not by
hand. Nothing mitres the joint; that would be a real change to the sweep
construction rather than a limit on it.


### 2.46 The corner blend is a trade, not a repair — and the roll is editable

2.45 measured that a swept path leaves the outside of every corner empty, and
noted in passing that `k > 0` fills the notch and overshoots. "Overshoots" was
the same kind of unquantified aside this project keeps finding, so this fire
put a number on it and stopped the panel describing `k` as a fix.

**Measured.** Lost channel length in profile radii; negative is overfill:

| k/R | 45 deg | 90 deg | 120 deg |
|---|---|---|---|
| 0.00 | 0.226 | 0.481 | 0.786 |
| 0.25 | 0.194 | 0.450 | 0.748 |
| 0.50 | 0.095 | 0.358 | 0.623 |
| 0.75 | -0.076 | 0.194 | 0.392 |
| 1.00 | **-0.327** | **-0.057** | 0.050 |
| 1.25 | -0.662 | -0.417 | -0.395 |

Monotone in `k` at every angle, and it crosses. The zero moves with the turn —
about **0.65 R at 45 degrees, 0.95 R at 90, 1.05 R at 120** — so there is no
single correct blend, which is why this warns rather than clamps.

**Verified scale-invariant**, which is what makes `k/R` the right variable to
state a limit in: at `k/R` of 0.5 and 1.0 the figures agree to three decimals
across profile radii 2, 3 and 5. A ratio-based warning calibrated on one
profile size would otherwise be wrong for every other.

**Written into the code:** `BLEND_OVERFILL_RATIO = 1.0`, against the profile's
area-equivalent radius `sqrt(A/pi)`. Area rather than bounding box, because a
thin tall rectangle and a square of the same height have very different
material at a corner and the response follows the material. The warning is
silent on a straight path — `k` has no joint to act on there, so no amount of
it is wrong — and silent when the profile exposes no loops, which disables the
ratio rather than inventing a scale for it.

**The `Sweep` panel now has an `up` control.** Recorded as not done in 2.44
and again in 2.45; it was the oldest open item in this backlog. The panel also
no longer describes the blend as only rounding a joint: it names the 0.47
radii lost at a right-angle bend and says where blend stops helping.

**Not done:** nothing mitres the joint. Blend trades a notch for a bulge and
the crossing is angle-dependent, so a real fix means changing the sweep
construction — building the joint geometry rather than unioning prisms —
which is a different piece of work from bounding this one. The path itself is
still not editable in the panel.


### 2.47 P5: USD export, and the 41% of a seed part this project cannot solve

Mary's P5 — *author, materialize and validate here; hand off for
manipulation*. `GET /export/{project_id}/usd` writes a `.usda` stage carrying
the mesh, the material field as a per-vertex `youngsModulus` primvar in
pascals, and which configuration the points are in.

**It was built only because it could be verified.** `pxr` was absent, which is
the same position as the Dockerfile in 2.42 — and there the answer was to
refuse, because an artefact nobody can run is not a deliverable. The
difference is that `usd-core` installs (26.8, a 13MB wheel) and the Dockerfile
still has no Docker. Added as an optional `usd` extra; CI installs it through
`uv sync --all-extras`, and a test asserts that flag is still there, because
without it these tests would skip in CI while appearing to pass.

**Units are the whole risk and they are now asserted.** USD defaults
`metersPerUnit` to 1.0 and this kernel works in millimetres. A stage that
leaves it unset delivers a 30mm finger as a **30m** one — it loads, renders,
meshes and simulates perfectly, just a thousand times too large, and nothing
downstream would flag it. `metersPerUnit` is set to 0.001, the up axis to Z
(USD defaults to Y, which lays every part on its side), and both are checked
against the stage's own human-readable metadata so the two cannot drift.

**Verified by round trip, against a closed form.** A 10x6 rectangle extruded
8mm is 480 mm^3; read back out of the stage it measures within **0.5%** of
that, and within **1e-6** of the source mesh's own volume — the residual being
float32 point storage, and stated as such rather than absorbed into a loose
tolerance. Faces come back bit-identical and the material primvar exactly.

**The finding.** Exporting the seed `loaded_finger` gives a modulus range of
**68.9 kPa to 3.5 GPa**. That looked like a boundary-sampling artefact and is
not: the part is a PLA spine in Ecoflex 00-30, the weights sum to 1.0
everywhere, and the median is the soft phase. So the number is right — and
**41.3% of its surface vertices sit above `TIER1_STIFFNESS_CEILING`, at up to
3500x a limit this project's own interactive solver refuses outright**. Any
solved configuration in such a stage came from a solver that cannot represent
every phase of the part it describes.

**Written into the code:** the stage records `softcad:youngsModulusRange`,
`softcad:beyondTier1Ceiling` and `softcad:tier1StiffnessCeiling`, and
`STIFFNESS_RATIO_WARN = 1e3` warns when one part spans more than three decades
of stiffness — a conditioning limit rather than a limit of this project, since
an FEM over that range is badly conditioned whatever solves it. `loaded_finger`
spans 5.1e4, so the floor sits well below a part this project actually ships.
`configuration` is a required argument with no default, because a solved mesh
used as a reference shape starts pre-stressed and the two files are
indistinguishable by inspection.

**Not done:** binary `.usdc` (needs a filesystem path; `.usda` round-trips
through a string, which is what let the export be tested for what it contains
rather than for whether a file appeared). No UsdPhysics or PhysX deformable
schema — the stage carries the material field as data, not as a solver setup.
Isaac Sim's current deformables documentation was not consulted; Mary asks for
that before committing to the split, and it needs a network round trip rather
than a measurement. The route is not linked from the UI.


### 2.48 P5's gate: checking the consumer's schema, which changed the design

Mary's P5 says to *check Isaac Sim's current deformables documentation before
committing to the split*. 2.47 shipped the export and recorded that check as
not done. It is done now, and it was not a formality — it changed what the
export writes.

**What Omni Physics 107.3's deformables documentation says** (still Beta):

| | |
|---|---|
| simulation mesh | a **`UsdGeom.TetMesh` prim**, not a triangle mesh |
| attributes | `omniphysics:restShapePoints`, `omniphysics:restTetVtxIndices` |
| stiffness | bound via `UsdShade.Material`, `OmniPhysicsDeformableMaterialAPI` — **one scalar** `youngsModulus` per material |
| API names | current examples use `PhysxBaseDeformableBodyAPI`, not the older `PhysxDeformableBodyAPI` |
| topology | "only identical topologies", matching point counts |
| units | **none documented** for stiffness or density |

Two consequences, both acted on.

**The export was a render mesh.** A stage carrying only the surface hands the
consumer a triangle mesh it must tetrahedralise itself — so it simulates a
discretisation this project never validated, while importing and rendering
perfectly. This project already builds the tet mesh; it is now exported beside
the surface as a `UsdGeom.TetMesh` at `SOLVE_TET_RESOLUTION = 8`, matching
`ws.SOLVE_RESOLUTION` so the mesh handed off is the one the interactive solver
runs on. A test pins the two constants together.

**A per-vertex modulus cannot be consumed.** Their material API takes a single
scalar, so a graded part flattens to one number on import. That is a real loss
rather than a formatting difference, and the stage records the range so it is
at least discoverable. The last fire's decision to write
`softcad:youngsModulusUnit` explicitly is also vindicated: their schema
documents no units at all.

**What the tet mesh is worth, measured against closed forms.** Every element
positively oriented at every resolution and shape tried — zero inverted, which
is the property that matters for stability, and the exporter now **refuses** a
non-positive tet outright. A negative Jacobian is not rejected by a solver; it
is driven further inside out from the first step.

Volume is a weaker story:

| shape | res 12 | res 16 | res 24 | res 32 |
|---|---|---|---|---|
| sphere r=7.3 vs `4/3 pi R^3` | 1.0107 | 0.9961 | 0.9962 | 1.0029 |
| box 7.3 x 4.1 x 5.7, off-grid | — | **1.0551** | 0.9750 | 0.9780 |

It oscillates rather than converging, and the worst case is a *flat-faced*
solid, where a grid mesher might be expected to do best — because its faces
fall between grid planes. Hence `SIM_MESH_VOLUME_TOLERANCE = 0.08`, and a
warning when the two meshes' volumes disagree by more than that, since they
are meant to be one solid at two discretisations.

**A measurement that was an artefact.** The first version of this used a
10 x 6 x 8 box on a unit grid and reported the tet volume as *exactly*
480.0000 against the analytic 480. That is the grid aligning with the part,
not accuracy — bounds of +/-8 over 16 cells give unit cells and the part has
integer dimensions. Shapes that cannot align were what produced the table
above. The docstring records the trap so the number is not re-derived from the
flattering case.

**Not done:** the PhysX APIs themselves are deliberately not applied. They are
vendor-specific, Beta, and cannot be exercised on this machine — applying a
schema whose behaviour cannot be checked is the unverifiable artefact this
project refuses elsewhere. The stage writes USD's own types and leaves the
binding to the importer. No binary `.usdc`. No UI link to the route.


### 2.49 The solved export path, which had never been run

2.47 shipped the USD export with two configurations, `nominal` and `solved`,
and a test parametrised over both. That test covered the *function*. Nothing
populated `record.last_solve` and exported through the **route**, and that
branch had two defects.

**It raised `AttributeError` and returned 500.** `SolveSnapshot.mesh` is the
**tet** mesh — retained because `strain_report` needs `mesh.tets` — and has no
`.faces` at all. The branch asked for `mesh.faces`.

**And the fix that makes it run is not the fix that makes it right.**
`mesh.vertices` are the **rest** positions; the deformed ones are
`result.positions`. Deriving the shell with `outer_surface_faces` and
exporting `mesh.vertices` would have produced a stage that loads, renders and
simulates — carrying the undeformed shape under a `solved` label. That is
exactly the pre-stressed-reference hazard `fab.usd`'s own docstring warns
about, written by me two fires earlier and then walked into.

**Measured on `loaded_finger`** at resolution 6, 8 steps, preview quality:

| | |
|---|---|
| retained solve | 147 vertices, 366 tets |
| peak displacement | **1.5273 mm** |
| exported points vs `result.positions` | equal to 1e-4 |
| exported points vs rest positions | differ by more than 0.1 mm |
| inverted tets at that deformation | **0** |

The last two are the pair that matters: either alone passes for the wrong
implementation. Points matching the deformed array proves the right source;
points *differing* from the rest array proves the test could tell them apart
at all — on a part that barely deforms, both assertions pass whatever is
exported, so the deflection is asserted to exceed 0.1 mm first.

**The stage now also carries** `softcad:peakDisplacement` and
`softcad:solveQuality`, and hands off the solve's **own** tet mesh rather than
re-tetrahedralising — re-meshing would export a discretisation different from
the one that produced the shape, which is the failure the tet export exists to
prevent. `softcad:simulationResolution` is omitted for a solved stage, because
it would describe a mesh that is not in the file.

**Invariance pinned:** editing the document calls `invalidate_solve`, and the
export must follow it back to `nominal`. A solve held past an edit is old
displacements on new geometry — it would not crash, and it would look
entirely reasonable.

**Reachable by hand at last.** The route was recorded as unlinked in 2.47 and
again in 2.48. `ExportPanel` now offers it beside the STL, with a note naming
the two things a consumer cannot see from the file — the units, and whether
the points are the rest shape or a settled one. A cross-boundary test checks
the URL against the registered OpenAPI path rather than a literal typed twice.

**Not done:** binary `.usdc`. The PhysX APIs remain deliberately unapplied —
Beta, vendor-specific, unexercisable here. At what deformation elements begin
to invert is unmeasured; zero inverted at 1.53 mm on this part is one point,
not a limit.


### 2.50 Where Tier 1 leaves its plateau, and the inversion that never happens

2.49 left one thing open: *"the deformation at which elements invert is
unmeasured — one clean point is not an envelope."* Swept, on a uniform
60 x 10 x 8 Ecoflex cantilever at resolution 14, over a 400x load range.

| load N | peak dz mm | dz/L | ratio to `FL^3/3EI + FL/kGA` | inverted tets | volume/rest |
|---|---|---|---|---|---|
| 0.002 | 1.65 | 0.028 | **0.332** | 0 | 1.000 |
| 0.005 | 4.13 | 0.069 | **0.332** | 0 | 1.000 |
| 0.010 | 8.22 | 0.137 | **0.331** | 0 | 1.000 |
| 0.020 | 15.99 | 0.266 | 0.321 | 0 | — |
| 0.050 | 33.09 | 0.552 | 0.266 | 0 | 1.000 |
| 0.200 | 55.99 | 0.933 | 0.113 | 0 | 1.000 |
| 0.800 | 72.74 | 1.212 | 0.037 | 0 | 1.006 |

**Nothing inverts.** Across the whole range, including a tip displacement 21%
larger than the beam itself, every tetrahedron keeps positive volume. So the
export's inversion guard is a backstop that will not fire on a Tier 1 solve,
and the hazard worth guarding is the opposite one — a saturated shape handed
off as a settled one.

**What the mesh does instead is stretch, locally.** Volume is conserved to
1.000 through 0.2 N and 1.006 at 0.8 N, and *mean* edge stretch stays at
0.9998-1.0226 — while the **maximum** edge reaches 1.006, 1.032, 1.145, 1.346
and **1.852**. The deformation concentrates rather than the mesh degenerating.

**The plateau is the finding.** Three loads agreeing at 0.332, 0.332, 0.331 is
a real linear regime, and it is what makes that ratio a measurement rather
than a number that happened to pass through something plausible. It holds to
`dz/L = 0.137` and then falls: 0.321, 0.266, 0.113, 0.037.

**And the fall is not the solver degrading.** `FL^3/3EI` is small-deflection
theory; past a tenth or so of the span it stops applying, so the comparison
loses its meaning before the solver does. That is worse than a known error:
out there the tier is neither validated nor refuted, and an exported shape
carries a confidence nobody established.

**Written into the code:** `LINEAR_REGIME_DEFLECTION = 0.15`, of the part's
largest dimension. A solved stage records `softcad:peakDeflectionFraction` and
warns past it. Relative rather than absolute because 5 mm is nothing on a
metre-long part and everything on a 10 mm one, which a test pins. A nominal
stage records no fraction at all rather than a decorative zero.

**Not done:** measured on **one** cantilever. Whether 0.14 travels to other
geometries is unknown, which is why this warns rather than refuses. Tier 2 was
not swept — it fails differently and its own plateau may sit elsewhere. The
local edge stretch of 1.85 is recorded but has no guard; whether that is a
material limit (Ecoflex breaks at 900%) or a discretisation one is not
established.


### 2.51 `min_cells` promised a floor it never checked — and it retracts 2.50

2.50 recorded that its plateau came from **one** cantilever and that whether
`dz/L = 0.14` travels to other geometries was unknown. Testing that turned up
something else: the same beam measured **twice, by me, gave 0.332 and 0.161**,
and neither was right.

**Cause: the meshed part is not the drawn part when `bounds` is passed.**

| bounds | res | meshed extent | volume / nominal |
|---|---|---|---|
| default (`tight_bounds`) | 8, 14, 20 | 60.57 x 10.10 x 8.06 | **1.027** |
| `(+/-34, +/-8)` | 14 | 58.29 x 8.00 x 8.00 | 0.777 |
| `(+/-34)` cubic | 8 | 8.50 x 8.50 x 17.0 | **0.064** |
| `(+/-64)` cubic | 8 | — raises "no tets inside the field" |

The default path is exact to 3% and identical at every resolution. Explicit
bounds degrade it, and at the extreme return a **three-tetrahedron fragment
carrying 6% of the part** as a valid mesh — silently. Only when the bounds get
loose enough that *nothing* is inside does the existing check fire, which is
far too late.

`tetrahedralize(min_cells=4)` exists precisely to stop this; its docstring
says a starved beam "reads as roughly 30x too compliant". But it floors the
cell count across the **bounds**, not across the **part**, and nothing
verified the floor reached the geometry.

**Written into the code:** `MIN_PART_CELLS = 2`, checked on the built mesh
rather than assumed from the bounds — the occupied extent divided by the cell
size on each axis. It fires on the three-tet fragment, is silent on the
default path at every resolution from 6 to 28, and is silent on a merely
coarse mesh at 0.78 of nominal, which is inside the stair-stepping the tier
envelope already documents. **Zero warnings across the whole suite**, so it
catches a defect without reporting known error as a defect.

**2.50's headline number is retracted and replaced.** Re-measured on the
default-bounds mesh:

| load N | dz/L | ratio to `FL^3/3EI + FL/kGA` | vs plateau |
|---|---|---|---|
| 0.002 | 0.043 | **0.517** | +0.0% |
| 0.005 | 0.107 | **0.515** | -0.4% |
| 0.010 | 0.209 | 0.505 | -2.3% |
| 0.020 | 0.384 | 0.464 | -10.2% |
| 0.050 | 0.676 | 0.326 | -36.9% |
| 0.100 | 0.847 | 0.204 | -60.4% |

**0.517, not 0.332** — and 0.517 sits inside the project's recorded Tier 1
envelope of 0.36-0.56, where 0.332 fell below it. That the number was outside
the tier's own established band should have been the tell, and was not
treated as one.

The plateau boundary moves too, from `dz/L = 0.137` to about **0.107**.
`LINEAR_REGIME_DEFLECTION = 0.15` survives — the measured departure there is
around 1% — but its justification table in `fab/usd.py` has been replaced,
and the slow sweep test now runs on default bounds.

**Not done:** still one cantilever. The aspect-ratio question 2.50 asked is
*still* unanswered, because the sweep meant to answer it was measuring the
mesher instead: `L=120` produced a 3-tet beam and `L=24` never reached its
plateau within the load range tried. That question is open, and the guard
added here is what makes re-asking it safe.


### 2.52 It was never the aspect ratio — the envelope holds only for near-cubic cells

2.51's guard made it safe to re-ask 2.50's open question: does the plateau
boundary travel to other geometries? Three cantilevers, all on default bounds,
all verified against a load plateau, all with the mesh confirmed to be the
drawn part:

| L | L/H | cell dims (mm) | elongation | plateau ratio |
|---|---|---|---|---|
| 30 | 3.75 | 3.35 x 2.60 x 2.05 | 1.63 | **0.500** |
| 60 | 7.5 | 6.73 x 2.52 x 2.02 | 3.34 | **0.409** |
| 120 | 15 | 13.62 x 2.54 x 2.04 | 6.67 | **0.210** |

That looked like an aspect-ratio law, and it is not. **The same 60mm beam** at
resolution 5 gives **0.237** — cells 12.11 x 2.52 x 2.02, elongation 6.01,
sitting right beside the 120mm beam's 0.210. Sorted by cell elongation instead
of by shape, all five measurements line up monotonically:

| case | elongation | ratio |
|---|---|---|
| L=30 res 9 | 1.63 | 0.500 |
| L=60 res 14 | 2.15 | 0.517 |
| L=60 res 9 | 3.34 | 0.409 |
| L=60 res 5 | 6.01 | 0.237 |
| L=120 res 9 | 6.67 | 0.210 |

**The recorded Tier 1 envelope is 0.36-0.56 and carries no caveat about
this.** The last two rows sit **40% below** the band — on the default path,
with the mesh reproducing the drawn part to 1.03 of nominal, with no other
complaint.

**No shipped part trips it**, which is the blast radius the guard should have.
Measured at `SOLVE_RESOLUTION = 8`, every seed sits inside: `closing_gripper`
and `pneumatic_gripper` at 1.11, the three fingers at 1.87, `pneunet_finger`
at 1.97, and `floppy_tentacle` at **3.35** — which is essentially the 3.34
case measured above at 0.409, inside the band but near its floor. So the
guard describes a case this project can reach rather than one it currently
ships, and the tentacle is the part that would reach it first.

**Mechanism, and it is one the code already half-knew.** `tetrahedralize`
gives each axis a proportional cell count so cells stay "near-cubic", because
"anisotropic cells would make the solve stiffer in one direction for no
physical reason" — its own docstring. `min_cells=4` then floors the thin axes,
which is necessary and correct, and which *creates* exactly that anisotropy
whenever the long axis is coarse. Two documented mechanisms, each right on its
own, combining into a limit neither of them states.

**Written into the code:** `CELL_ELONGATION_WARN = 4.0`, sitting between the
last in-band row (3.34) and the first out-of-band one (6.01). It warns rather
than refuses — an elongated mesh is not wrong, it is outside what has been
characterised — and names the measured ratios so a reader can see how far out
they are.

**Not done:** the envelope in `report.TIER_ENVELOPES` still says 0.36-0.56
with no elongation caveat. Adding one means restating a headline number the
whole project quotes, and that deserves its own fire rather than a paragraph
at the end of this one. The plateau *boundary* in `dz/L` was not resolved
across geometries — the ratio question turned out to be the larger one, and
the boundary measurements that exist (0.135 at L=60 res 9, 0.163 at L=30, 0.05
at L=120) are each single-geometry.


### 2.53 The envelope now states the condition it was measured under

2.52 deferred this deliberately: `report.TIER_ENVELOPES["tier1"]` quotes
**0.36-0.56** of closed form, travels into every exported document, and said
nothing about the shape of the tet cells it was characterised on. Changing a
number the whole project quotes deserved its own fire, with the seed parts
measured rather than assumed. Both are done.

**The band is right, conditionally, and the condition is now stated.** Against
the session-154 measurements:

| elongation | ratio | inside 0.36-0.56 |
|---|---|---|
| 1.63 | 0.500 | yes |
| 2.15 | 0.517 | yes |
| 3.34 | 0.409 | yes |
| 6.01 | 0.237 | **no, 34% below** |
| 6.67 | 0.210 | **no, 42% below** |

A sixth caveat now names cell shape and carries the numbers rather than the
conclusion — a caveat reading "may be inaccurate" cannot be acted on.

**Written into the code, not only into the caveat.** `report.elongation_note`
returns the sentence a document must carry when its mesh is outside the
characterised range, and `None` when it is inside, so a caller appends
unconditionally and decides nothing. `_run_strain_margin` attaches it from
**the mesh that was actually solved**, not from the resolution that was asked
for — `min_cells` can stretch the cells regardless of the request.

**The property worth having, and it is a test rather than a claim:** the note
fires *exactly* when the published band fails to contain the measured ratio.
All five measurements, no exceptions. If either the band or the threshold
moves without the other, that test fails and says which.

`sim.tetmesh.cell_elongation` recovers the grid spacing from a mesh's own
vertices — verified to reproduce 1.63, 2.15, 3.34, 6.01 and 6.67 exactly — so
a consumer holding only a `TetMesh` can find out where it stands. The
threshold is duplicated in `report` rather than imported, because that module
deliberately depends on nothing in `sim`; a test pins the two equal.

**Which parts can reach it.** Measured across the seeds:

| seed | res 4 | res 6 | res 8 | res 12 |
|---|---|---|---|---|
| `loaded_finger` | 3.71 | 2.47 | 1.87 | 1.24 |
| `pneunet_finger` | 3.94 | 2.63 | 1.97 | 1.32 |
| `floppy_tentacle` | **6.70** | **4.46** | 3.35 | 2.23 |

Only `floppy_tentacle` crosses the threshold at a usable resolution, and it is
what the end-to-end test uses — the fingers stay inside even at resolution 4
and could not exercise the path at all.

**Not done:** the note is attached by the strain-margin analysis only. The
parameter sweep and material table build reports through the same
`_retain_report` and do not carry it; the sweep reports an exponent, which is
a ratio and cancels much of the tier's systematic error, but that is an
argument for a different note rather than for none. Tier 2's envelope is
uncharacterised for cell shape — it was never swept.


### 2.54 An exponent does not cancel an error that varies across the sweep

2.53 attached the cell-elongation note to the strain margin, left the
parameter sweep without one, and gave a reason: *"the sweep reports an
exponent, which is a ratio and cancels much of the tier's systematic error"* —
recorded explicitly as **not measured**. Measured, it is wrong.

**The exponent moves with cell shape.** Same 60 x 10 x t cantilever, same four
thicknesses, same load, only the mesh resolution differing:

| resolution | elongation across the sweep | fitted exponent |
|---|---|---|
| 12 | 3.35 -> 2.00 | **-2.629** |
| 5 | 8.03 -> 4.80 | **-1.941** |

A **26%** shift in the number the sweep exists to report.

**Why the cancellation argument fails, which is the part worth keeping.** A
systematic factor cancels from a log-log slope when it is *constant across the
sweep*. Cell elongation is not: sweeping a thickness changes the part's
proportions, so at fixed resolution the cells stretch differently at every
sample — 3.35, 2.50, 2.00, 2.00 at resolution 12, and 8.03, 6.01, 4.80, 4.80
at resolution 5. The error varies along the very axis being fitted, so it
enters the slope instead of dividing out.

That is a correction to a claim this project has leaned on since the sweep was
built: an exponent is robust to a *constant* tier error, and cell elongation
is not one.

**Written into the code:** `harness.sweep_cell_elongations` meshes at each
swept value without solving — cheap beside the 2N solves the sweep has already
done — and applies the value by cloning the document exactly as
`response_probe` does, so a second implementation cannot drift from the one
that produced these numbers. `report.sweep_elongation_note` returns the
sentence a swept report must carry, and it is deliberately **not** the note a
single solve gets: the two fail differently and are told different things.
`_run_analysis` attaches it.

**Verified by the suite, not only by a probe:** the slow test re-fits both
exponents from eight solves and asserts they land at -2.629 and -1.941 within
0.08, with the shift above 15%. If a solver change ever makes the exponent
elongation-independent, that test fails and the note should be deleted rather
than left to reassure.

**Not done:** whether the exponent is *also* elongation-sensitive **inside**
the characterised range is unmeasured — the run at resolution 18 timed out and
I did not retry it. So the note fires on samples outside the range and says
nothing about a sweep that stays inside it, which may be optimistic. The
material table still carries no elongation note at all. Tier 2 has never been
swept for cell shape.


### 2.55 The sweep measured the spread in its inputs, not in its answer

2.54's note fires when a swept sample leaves the characterised cell-elongation
range, which assumes the exponent is stable inside it. I recorded that
assumption as unmeasured and as "the same one I got wrong last fire, in a
smaller form". Measured, it is wrong again.

| resolution | max cell elongation | exponent | distance from -2.9 |
|---|---|---|---|
| 20 | 2.01 | **-2.848** | 1.8% |
| 12 | 3.35 | **-2.629** | 9.3% |
| 5 | 8.03 | -1.941 | 33% |

The first two are **both inside** the characterised range and their exponents
differ by **8.3%**, converging monotonically toward the composite bending+shear
expectation as the cells become cubic. So the range bounds the deflection
ratio and does not bound the exponent.

**The instrument was already there and pointed at the wrong quantity.**
`noise_floor` is the largest relative disagreement between the two mesh
resolutions' *responses*, and `trustworthy` asks whether the trend beats it.
Nothing measured the spread in the **slope**, which is the number a sweep
reports. `SweepResult` now fits the slope to the alternate responses it had
already solved for — free — and exposes `exponent_alternate`,
`exponent_shift` and `exponent_resolved`. `sweep_quantities` requires both the
span test and the shift test, because they check different things.

**And then the shift itself turned out to under-report.** Measuring the
application's own defaults:

| meshes | exponent | shift | distance from -2.9 |
|---|---|---|---|
| res 12 vs 20 | -2.629 | 8.33% | 9.3% |
| **res 8 vs 10 (the app default)** | **-2.347** | **7.14%** | **19.0%** |

A *smaller* shift accompanying more than twice the error, because resolutions
8 and 10 are close together and both coarse. Two meshes can agree with each
other and both be wrong, so the shift is a **lower bound on the error, not an
estimate of it** — and `exponent_resolved` means "the two meshes agree", not
"the exponent is right". The constant's docstring and the reported `basis`
both say so, quoting the 7.14%/19% case.

**Not fixed, and recorded rather than papered over:** the app's default sweep
reports an exponent **19% from the closed form** and passes both tests. The
bar rejects obvious non-convergence — it threw out the resolution-5 sweep at
26% shift and 33% error — and certifies nothing. Widening the default
resolution pair, or raising it, would change what every sweep in the app
reports and needs its own fire with the cost measured. The material table
still carries no elongation note; Tier 2 has never been swept for cell shape.


### 2.56 The sweep's second mesh is 20, not 10 — and the default now says so

2.55 found that `exponent_shift` under-reports: two resolutions close together
agree with each other while both are wrong. It left the fix as its own fire,
"with the cost measured". Measured.

**The pair, against the composite bending+shear expectation of -2.9.** The
exponent at resolution 8 is -2.347, which is **19.1%** from it:

| pair | shift | bounds the 19.1% error? | sweep cost |
|---|---|---|---|
| 8 / 10 (was) | 7.2% | no | 688 s (1.00x) |
| 8 / 12 | 12.0% | no | 814 s (1.18x) |
| 8 / 16 | 17.2% | no | 964 s (1.40x) |
| **8 / 20 (now)** | **21.3%** | **yes** | **979 s (1.42x)** |

Only the widest pair produces a shift that brackets the error it exists to
detect. It costs **1.42x**, and less than expected: resolution 20 solved in
161.7 s against resolution 16's 158.1 s, for 25% more elements.

**Confirmed end to end on a real sweep, not inferred from the pieces.** With
the new defaults, `sweep_document` reports alternate `-2.848`, shift
**21.32%** — the prediction from separately-measured exponents was 21.3% —
`exponent_resolved` **False**, and span/noise 4.12 / 0.5072, so the span test
still passes. That last one mattered: widening the pair raises the noise floor
from 0.2342 to 0.5072, and had `5 x noise` crossed the span the change would
have made every sweep untrustworthy for the wrong reason.

**What this changes for the application.** The default sweep's exponent is now
marked **unverified**. That is correct rather than a regression — the number
*is* 19% from closed form — and it is the project's stated preference: reject
a measurement rather than certify a wrong one. Before this fire it read
trustworthy.

**Why not raise the primary instead.** Resolution 12 gives -2.629, 9.3% from
theory, which is a better answer. But the 12 / 20 shift is 8.3% against that
9.3% error — still under-reporting — at 1.64x. Raising the primary improves
the number and leaves the diagnostic lying; widening the alternate fixes the
diagnostic and leaves the number honest about itself. The first is a separate
change that moves every figure the application has reported.

**Not done:** the strain margin's own second resolution is still 10, and
deliberately untouched — it checks peak strain *magnitude*, a different
quantity with its own convergence (6.8% at resolution 12), and whether a
narrow pair under-reports there too is unmeasured. Widening it on the strength
of the exponent result would be assuming exactly what has been wrong three
fires running. A comment at the call site says so.


### 2.57 The strain margin's second mesh is 16 — wider is not better here

2.56 widened the *sweep's* alternate resolution to 20 because a wider pair made
its shift bound the exponent's error, and deliberately left the strain margin
at 10 because whether the same held for peak strain was unmeasured. Measured,
it does not, and the answer inverts.

**Peak strain against the surface closed form** `eps = F L (H/2) / (E I)` =
0.01470, on a 60 x 10 x 8 Ecoflex cantilever:

| res | peak strain | / closed form | alternate solve |
|---|---|---|---|
| 8 | 0.00701 | 0.477 | 83.7 s |
| 10 | 0.00824 | 0.561 | 88.3 s |
| 12 | 0.00918 | 0.625 | 120.5 s |
| **16** | **0.01030** | **0.701** | 157.3 s |
| 20 | 0.00984 | 0.670 | 160.9 s |

**The sequence turns around at 16.** `sim.strain` already documents that peak
and p95 both fail to converge and reverse at the same refinement, because Tier
1 stair-steps its boundary so refining changes the part's *shape*; this
reproduces it on a different part.

**A correction before the error was believed.** `StrainReport.peak` is an
element-**centroid** maximum and the closed form is a **surface** strain, so
the statistic cannot reach 1.0 at any resolution. Measured rather than
derived — the outermost tet centroid sits at 3.5278 mm against a half-thickness
of 4.0, giving a ceiling of **0.8819**, identical at every resolution because
`min_cells` holds the through-thickness count at 4. Against the raw closed form
the error at resolution 8 reads 52.3%; against the achievable ceiling it is
**45.9%**, and that difference decides the constant.

| pair | shift | bounds 45.9%? |
|---|---|---|
| 8 / 10 (was) | 17.7% | no |
| **8 / 16 (now)** | **47.0%** | **yes** |
| 8 / 20 (the sweep's) | 40.5% | no |

**So the widest pair is not the best one**, which is the opposite of the
sweep's result. Resolution 20 sits back down the far side of the turn: it
reports *less* spread than 16 while being no closer to the ceiling. Wider is
better only for a quantity that converges, and this one does not.

`STRAIN_ALTERNATE_RESOLUTION = 16` is its own constant, deliberately not
`harness.ALTERNATE_RESOLUTION`. Sharing one would have been tidier and would
have hidden the fact that these two analyses want different answers. Costs
69 s more than resolution 10, once per strain margin — the primary solve is the
retained one, so only the alternate is added.

**Not done:** the ceiling correction assumes the peak element is the outermost
one and that bending is linear through the thickness; both are plausible on
this beam and neither is verified for a general part. On a part whose peak sits
at a fold rather than a clamp, 0.8819 is the wrong divisor and the constant
would need re-deriving. Tier 2's strain has never been measured this way at
all.


### 2.58 Both loft profiles are editable — and a rule-7 violation, named

**Seven consecutive validation sessions.** 2.51 through 2.57 were entirely
measurement and limits: the `min_cells` guard, the elongation finding, the
envelope caveat, the sweep note, the exponent shift, the sweep's resolution
pair, the strain margin's. Every one produced a guard and none produced
anything a user could do that they could not before.

M-P6 rule 7: *"Every session leaves one thing a user can do that they could
not before — or states in its first line that it is a validation session. No
more than two validation sessions consecutively."* Seven is not two, and the
pattern is precisely the one Mary's audit diagnosed — "sessions 88-110 are
entirely about the measurement apparatus, with no user-facing capability
added". The measurements were each worth having; running seven of them in a
row without noticing was the failure.

**The capability.** `LoftParams` had a distance slider, a blend direction, and
a note reading *"edit the profiles themselves in the document for now"*. A
loft is defined by its two profiles, and neither could be touched from the
application — for anyone not editing project JSON by hand, a Loft was frozen
as created.

The sketch editor already existed inside `SketchExtrudeParams`: kind selector,
rectangle and circle dimensions, the polygon draw canvas and the fillet guard.
It is now `SketchEditor`, and the loft has two — start profile and end
profile. Extracted rather than copied, so the two cannot drift.

**Verified against the frustum closed form, not by checking a control
appeared.** A linear blend between squares of half-width `ha` and `hb` over
`L` encloses `4L/3 (ha^2 + ha hb + hb^2)`, so editing the end profile has a
predicted volume:

| end half-width | closed form | meshed | ratio |
|---|---|---|---|
| 4.0 | 768.00 | 767.77 | 0.9997 |
| 3.0 | 592.00 | 590.66 | 0.9977 |
| 2.0 | 448.00 | 443.59 | 0.9902 |
| 1.0 | 336.00 | 326.47 | 0.9716 |

Every ratio approaches from below and the deficit **grows as the end profile
shrinks** — that is 2.43's corner chamfer becoming a larger fraction of a
smaller section, so the trend is pinned rather than a single tolerance. Both
profiles round-trip through project JSON, and all three sketch kinds compile
as a loft profile.

**A cross-boundary test** holds the kinds the panel offers against
`_sketch_from_params`' own dispatch, so the two lists cannot diverge.

**Not done:** the `Sweep` node's path is still not editable in the panel
(recorded 2.46), and the `indices` selector editor is still read-only. Both
are the same shape of gap as this one and neither is closed.


### 2.59 A sweep's path and profile are editable

Recorded as not done in 2.46 and again in 2.58. `SweepParams` had a
corner-blend slider and a profile-roll control; the two things that actually
define a swept solid — the polyline it follows and the section it carries —
could not be touched from the application at all. A Sweep placed there was
frozen as created unless the user hand-edited project JSON.

`PathEditor` gives one row of x/y/z per point, with add and remove. Number
inputs rather than the panel's usual sliders: a useful path is four or five
points and fifteen sliders is not an editor. The profile reuses the
`SketchEditor` extracted in 2.58, which is what made that extraction worth
doing rather than copying.

**Verified against closed forms, not by checking that controls appeared.**

| path length | closed form `A L` | meshed | ratio |
|---|---|---|---|
| 20 | 565.49 | 564.33 | 0.9980 |
| 30 | 848.23 | 845.80 | 0.9971 |
| 40 | 1130.97 | 1127.14 | 0.9966 |
| 60 | 1696.46 | 1692.67 | 0.9978 |

And the check worth more than those: **a 90-degree corner loses 0.473 profile
radii** of channel length, against the **0.465** measured in 2.45 by a
different probe driving `sweep_along_path` directly. Agreement to 1.7%. That an
edited path routed through the *node* reproduces a number characterised
elsewhere is the evidence that the edit lands on the geometry the kernel was
measured on, rather than on something that merely meshes.

**A probe error worth recording.** The first bend measurement read 8.676 radii
lost — 18x the expected 0.465. The bent path ran to z = +30 while the mesh
bounds stopped at z = 8, so most of the second leg was outside the box: the
"loss" was truncation, not a notch. The size of the discrepancy is what made
it obviously the probe's fault rather than the code's.

**The kernel's guards are enforced in the editor too**, rather than left to
surface as a compile error on a node the user has already placed: removing a
point stops at two, a new point extends along the last segment's direction
instead of duplicating its endpoint, and a duplicate pair is reported inline
where it was made. A test pins the panel's own default path against both
guards, since that default becomes real geometry the moment a node is placed.

**Not done:** the `indices` selector editor is still read-only — the last of
the three gaps recorded in 2.58, and now the only one.


### 2.60 The `indices` editor was read-only for a reason — and offering it was a bug

The last of the three capability gaps 2.58 listed. Looking at why it was
read-only turned up a defect rather than a missing feature.

**Choosing "explicit node indices" in the panel produced a selector that
crashed the solve.** The kind list offered it and seeded `{"indices": []}`
with no `n_nodes`. `Selector.mask` needs `n_nodes` to check the indices
against the mesh in hand, so the solve died on `KeyError: 'n_nodes'` — not
even the guard written to catch exactly this case, which raises a clear
`ValueError` when the counts disagree.

**And the read-only editor was right.** An index selection is only meaningful
against the mesh it was built from; a parameter panel has no mesh. Nothing in
`softcad` constructs one — both call sites are tests. The kind exists as an
escape hatch for Python callers holding a mesh, which is a different thing
from a control a user can operate.

**Measured, because the module's founding claim is what makes `indices` the
exception.** `boundary.py` opens by saying a selector is "a predicate over
space, not a list of vertex or face indices... index-based selections would
dangle the moment a slider moves". Across a remesh from 200 to 500 nodes:

| kind | coarse | fine | outcome |
|---|---|---|---|
| `half_space` | 0.40 | 0.55 | re-evaluates, no error |
| `box`, `sphere`, `all` | — | — | re-evaluates, no error |
| `indices` | 3 of 200 | — | **raises**: "do not transfer between meshes" |

The predicates select a comparable fraction of a differently-sampled mesh —
same region, different sampling. The index list cannot, and says so.

**Written into the code:** the panel no longer offers `indices` in the kind
list and no longer seeds one, while still *rendering* one that arrives from
the API — a document may hold an `indices` selector built in Python, and a
panel that showed nothing for it would hide a boundary condition that is
really there. The kernel replaces the bare `KeyError` with a `ValueError`
naming the four predicate kinds to use instead.

**The cross-boundary test now distinguishes displayable from creatable.**
`test_every_selector_kind_has_an_editor` asserted the panel offers every kind
the kernel evaluates, which is the assumption this fire overturns. The
exception is a named constant with the reasoning attached, so a kind cannot go
missing by accident and this one cannot come back by accident.

**Not done:** nothing in the product creates an `indices` selector, so the
kind has no producer at all — it is reachable only by a Python caller writing
one by hand. Whether it should exist is a question for whoever needs it; this
fire establishes that the UI is not where it can come from.


### 2.61 A revolve's profile can be drawn — the last of the four sweep nodes

`RevolveParams` had three sliders — width, height, offset — and never set the
sketch `kind`. A revolve placed in the application could only ever have a
rectangular section. For this project that is the wrong restriction to hold:
`RevolveNode`'s own docstring says a revolve "gives every bellows, diaphragm,
bladder and tube, which is most of what a pneumatic soft robot is made of",
and none of those has a rectangular section.

It now uses the `SketchEditor` extracted in 2.58, completing the set — extrude,
loft, sweep-along-path and revolve all have a real profile editor.

**Verified with Pappus's theorem**, `V = 2 pi Rbar A`, which holds for any
solid of revolution and therefore covers every kind the panel offers:

| profile | closed form | meshed | ratio |
|---|---|---|---|
| rectangle 4x6 at offset 10 | 1507.96 | 1505.92 | 0.9986 |
| circle r=3 at offset 9 (a torus) | 1598.88 | 1596.07 | 0.9982 |
| **drawn 8-point bellows section** | **3066.19** | **3063.44** | **0.9991** |

The third is the capability. A folded profile has no parametric form, so it
could not be authored from the panel at all before this. Its expected volume
comes from the shoelace area (56.000 mm^2) and centroid radius (8.7143 mm)
computed from the points, independently of anything the mesher did.

Two cheaper checks of the same law confirm the controls rather than the
geometry: doubling the offset doubles the volume, and doubling the profile
width doubles it, both to within 4% on a coarse mesh — exact ratios in the
continuum even where the absolute volume is not.

**`offset` is kept, and it is not a position.** For a revolve the sketch's
first coordinate *is* a radius, so `center[0]` is the profile's distance from
the axis. The control appears only for the parametric kinds; a drawn polygon
carries its own coordinates and an offset slider would be a second,
conflicting way to say where it is. Switching kind carries the existing offset
across, because a rectangle seeded at the origin straddles `u = 0` and
everything past the axis is discarded — the node warns, but handing that to
someone by default is a poor first move.

**2.42's axis guards are re-tested here**, because a drawable profile makes
them far easier to trip: a mirrored bellows (every point at `u < 0`) is
refused, and one shifted to straddle the axis warns.

**Not done:** the offset slider stops at 0, so the panel cannot author a
profile that crosses the axis through the parametric kinds — only a drawn one
can, which is where the warning matters. That asymmetry is deliberate but
untested against a user's expectations.


### 2.62 Tier 2's published accuracy band contained none of its own measurements

I went looking for whether Tier 2 had ever been swept for cell shape the way
Tier 1 was in 2.55. It has not and cannot be — Tier 2 meshes with tetgen, not
the grid mesher, so `cell_elongation` does not apply. But the search turned up
something worse in the envelope itself.

**`report.TIER_ENVELOPES["tier2"]` published `(0.71, 0.75)`, and the two
deflections it was drawn from are 0.693 and 0.725.** The low end sat *above*
the lower measurement, and nothing measured ever reached the high end. The
rotations the same entry cites, 0.707 and 0.736, do not reach 0.71 either. So
the band excluded its own evidence at the bottom and overstated it at the top,
and every report the tool emits quotes that band.

**Two numbers were being compared that are not the same quantity.**
`tier2.py`'s quality table reads 0.583 at the default ratio, which looks like a
flat contradiction of 0.725. It is not: 0.583 is the **80mm** beam (12x20
section) against a bending+shear closed form of 3.198 mm, and 0.725 is the
**100mm** beam (10x10) against a bending-only one of 3.373 mm. Different parts,
different closed forms. I confirmed the arithmetic of both before touching
anything.

**Reproduced before correcting**, because a band should not move on a re-read
of an old note:

| part | settings | elements | closed form | measured | fraction |
|---|---|---|---|---|---|
| slender 100mm 10x10 | sr32/te500 | 6521 | 3.372681 | 2.336898 | **0.6929** |
| stubby 80mm 12x20 | sr32/te500 | 9521 | 3.198262 | 1.987102 | **0.6213** |
| stubby 80mm 12x20 | sr48/te500 | 17601 | 3.198262 | — | **0.5828** |

The first reproduces session 101's 6521-element point to seven figures, and the
third reproduces the quality table's 0.583. The second is new and is the one
that matters: **the same solver at identical settings loses seven points to the
part alone.** Section aspect moves the answer as much as refinement does, so no
single number describes this tier.

**Band corrected to `(0.58, 0.73)`** — the measured spread, with a caveat
naming the part-dependence and a second naming `TIER2_ELEMENTS = 500`, which is
where the application actually solves: the coarse end of the band, not the
refinement its top came from.

**A convergence claim was refuted in passing.** The module said the tier
approaches the closed form "as the mesh refines". Tightening `quality_ratio`
is monotone (0.475, 0.525, 0.533, 0.583, 0.619). Raising `surface_resolution`
is not — 9521 elements read 0.6213 and 17601 read 0.5828, further away. The
likely reason is that `surface_resolution` changes the decimated surface's
*shape*, not only its density, so the two meshes are of subtly different
solids; that is an explanation offered, not measured. The docstring now says
convergence holds at fixed geometry only.

**And the knob the module calls its only real control could not be reached.**
`DEFAULT_QUALITY_RATIO`'s comment calls `quality_ratio` "the **only** knob that
actually controls element count", and the overshoot warning tells a caller to
"raise `quality_ratio` to relax the refinement". `solve_accurate` — the public
entry point, and the only path the application uses — did not forward it, so
passing it raised `TypeError: solve_static() got an unexpected keyword
argument`. Every Tier 2 solve in the product ran at 1.8 and could not be moved
off it, while the warning advised a control that did not exist at that layer.
Now forwarded, with a test asserting every knob the warning names is a
parameter of the entry point.

**Written into the code:** `ENVELOPE_QUALITY_RATIO_LIMIT = 1.8`, past which
`conforming_tetmesh` warns that the mesh is outside the published band — 2.2
reads 0.533 against a floor of 0.58. The solve still succeeds and still returns
a plausible deflection; it is simply no longer the accuracy the report will
claim, which is this project's standing failure mode.

**One conclusion elsewhere weakened, and it is recorded rather than absorbed.**
The gripper shortfall was bracketed 10.7x-14.0x using 0.725 as the bending end.
With the band's floor at 0.583 the bracket becomes **8.6x-14.0x**, so the
previous assertion that the part is short "by an order of magnitude at either
end" is no longer literally true at the low end. The conclusion survives — very
nearly an order of magnitude at its most favourable correction, more than one
at its least — but by less than it was stated to. `test_report.py` now asserts
8.0 rather than 10.0, with the reason in its docstring.

**Not done:** why surface refinement moves the wrong way is unresolved, and the
"different solids" explanation is untested — the check would be to hold the
decimated surface fixed and refine only the interior. `solve_accurate`'s own
default of `target_elements=6000` was left alone but appears impractical: a
single solve at it ran past 25 minutes without finishing, which is likely why
the application overrides it to 500 and means the library default is a setting
nothing uses.


### 2.63 The capability table went stale the moment the band moved — and now cannot

Orienting on this file found a superseded claim in it. 2.62 corrected Tier 2's
band from 0.71-0.75 to 0.58-0.73 in `report.TIER_ENVELOPES`, in the README and
in the module docstring, and **left the "Capability envelope today" table still
reading 0.71-0.75**. That table's own preamble says being precise about the
envelope "matters more than the feature list, because the failure mode of a
soft-body solver is a smooth, plausible, confidently wrong number". It was
carrying one.

It is also the second time. The same table already contains a parenthetical
apologising for having claimed self-collision was missing long after 1.3
shipped it — a stale capability claim in the document whose whole job is
capability. Twice is a pattern, not an accident, and the fix is not another
careful edit.

**`README.md` has had `test_readme_honesty.py` since 2.17; ROADMAP.md never got
the equivalent.** It does now. `test_roadmap_honesty.py` parses the live table
and binds it to the constants:

| claim in the table | bound to |
|---|---|
| each tier's `x closed form` band | `TIER_ENVELOPES[key].fraction_of_closed_form` |
| every band anywhere in the table | must equal *some* envelope |
| `E <~ 1 MPa` | `TIER1_STIFFNESS_CEILING` |
| `nu capped 0.45` | `DEFAULT_POISSON` |
| one row per solver tier | `set(TIER_ENVELOPES) - {geometry}` |

**Verified by reverting.** With 0.71-0.75 put back in the table, three of the
nine checks fail; with the correction restored, nine pass. A guard that has
never been shown to fail is not a guard.

**Scoped to live claims only.** Session entries under `### 2.x` headings are
deliberately not checked — 2.62's own entry quotes the superseded 0.71-0.75
while explaining why it was wrong, and rewriting the log would destroy its
value as history. A test asserts the table contains no `### 2.` heading and
that the historical mention still exists.

Also corrected: `SweepPanel.tsx`'s header comment carried the same stale band.

### 2.64 A solve that takes minutes now says so before it starts

2.62 recorded and did not fix: `solve_accurate`'s default
`target_elements=6000` ran past 25 minutes without finishing, while the
application overrides it to 500.

**Meshing is not the expensive half**, which is why nothing caught this.
Measured on the reference 80mm cantilever at `surface_resolution=64`:

| target_elements | elements | mesh time |
|---|---|---|
| 500 (what the app uses) | 19187 | 1s |
| 6000 (the library default) | **37254** | 1s |

The mesh comes back in a second either way and the Newton solve then sits
there. 37254 is larger than any point in the measured cost table, whose top
entry is 28557 elements at 373s — and the cost grows faster than the count:
1.6x the elements from 17601 to 28557 costs **3.8x** the time.

**Written into the code:** `SLOW_SOLVE_ELEMENTS = 25_000`, set below 28557 (the
first measured point past six minutes, so the warning precedes the wait rather
than following it) and above the 19187 the application's own path builds, so
the interactive route stays quiet and does not train the user to ignore it.
Both bounds are pinned by tests.

**The warning cites its anchor rather than predicting a time.** Timings are
machine- and part-specific, so it states the 28557/373s measurement and says
"minutes, not seconds" instead of extrapolating a figure for the caller's part
— which would be the exact failure this project keeps finding.

**The default is deliberately unchanged.** A caller may legitimately want the
finer mesh, and moving a public default's cost and accuracy profile is a
product decision rather than a fire's. Assumption noted: `target_elements=6000`
stays, and is now announced.

**Not done:** whether the library default should be 500 to match the
application is a decision for Mary — as it stands the default is a setting
nothing in the product uses. And 2.62's open question is still open: why
raising `surface_resolution` moves the tier *away* from the closed form. The
test would be to hold the decimated surface fixed and refine only the interior.


### 2.65 A sweep and a strain margin no longer overwrite each other

The capability rule 7 owed after two validation sessions, and the oldest
recorded not-done in this file: 2.33 wrote *"a user who runs a sweep and then a
strain margin can export only the second"*, and 2.41 repeated it as *"a
sweep-then-strain sequence loses the first"*. It survived two more UI fires
because nothing about it errors.

**`ProjectRecord` had one `last_report` slot.** The second analysis replaced
the first, and the only symptom was that the downloaded file described a
different analysis than the user meant. No exception, no warning, a perfectly
valid report of the wrong run — this project's signature failure shape, in a
place with no physics in it at all.

The three analyses answer different questions — how the response scales with a
parameter, which material bends furthest, how close the part is to tearing —
so none of them substitutes for another.

**Now `record.reports` is one slot per kind**, keyed on the `ANALYSIS_KINDS`
tuple that already existed, with insertion order as recency so `last_report`
stays the most recent and the export route can default to it. The export route
takes `?kind=`, and omitting it behaves exactly as before.

**Verified by invariance, not by a closed form**, because the claim is about
state rather than a number:

| invariant | result |
|---|---|
| sweep alone vs sweep-then-material-then-strain | report **byte-identical** (`to_markdown()`) |
| re-running one kind | replaces that kind only, other two untouched |
| `invalidate_solve()` after retaining all three | **all** dropped, `last_report` None |
| export `?kind=parameter_sweep` after a strain run | returns the sweep, and does not contain "Strain margin" |
| omitting `kind` | still the most recent |

Byte-identity is the assertion that matters. A presence check passes on a
retained-but-mutated report, which would export the wrong numbers while
looking fixed.

**Written into the code:** `_retain_report` raises if `kind` is not one of
`ANALYSIS_KINDS`, naming them. A report retained under no key would be held in
memory and unreachable from the export route — retained and unexportable is a
worse state than not retained, because nothing indicates it. That guard caught
two existing call sites in `test_report_figures.py` the moment it was added.

**The filename now carries the kind.** Two exports of one project both landed
as `<project>-report.html` and would silently overwrite each other in the
downloads folder — a second way to end up with the wrong analysis on disk.

**The panel lists what else is exportable.** `retained` is sent by the server
rather than tracked client-side, so a document edit — which drops all of them —
empties the list instead of leaving dead links behind. The on-screen analysis
is filtered out of it, so the existing button keeps meaning "the report above".
A missing `retained` falls back to an empty list: losing the export list is
acceptable, losing the results on screen is not.

**Not done:** the panel still displays only the most recent analysis. This fire
makes the older ones *exportable*, not *viewable* — a user who wants to compare
a sweep against a strain margin on screen still cannot. That is a larger
redesign of the panel and is the natural next capability. The TypeScript was
not compiled: node is not installed on this machine, so the cross-boundary
checks are the Python tests here, which is this project's existing precedent
rather than a new one.


### 2.66 The surface-refinement anomaly explained — and my own explanation refuted

2.62 found that raising `surface_resolution` moved Tier 2 *away* from the
closed form and offered a reason, explicitly labelled "an explanation offered,
not a measurement": that `surface_resolution` changes the decimated surface's
*shape*, so the two meshes were of different solids and the coarser one was
simply more compliant. 2.65 recorded it as the open question. This fire
measured it.

**The explanation was wrong.** It makes a falsifiable prediction — a
cantilever's deflection goes as `1/I`, same `E`, `L`, `F` — so geometry alone
must account for the measured ratio `0.6213/0.5828 = 1.0661`:

| surface_resolution | 32 | 48 | 64 |
|---|---|---|---|
| bbox extents (x/y/z) | 12.000/20.000/80.000 | identical | identical |
| meshed volume / exact | 0.9933 | 0.9952 | 0.9969 |
| meshed `I_yy/L` / exact | 0.9843 | 0.9901 | 0.9941 |

The geometry converges *toward* the exact box as the surface refines. It
predicts `I(48)/I(32) = 1.0059` — the finer mesh 0.6% **stiffer** — against
6.6% measured. It explains **9%** of the gap and has the sign of a correction,
not a cause. `I` is integrated exactly per tet, `V/10 (sum qi^2 + sum_{i<j} qi
qj)`, not centroid-lumped.

**Non-convergence was the other candidate and it is also refuted:** both
solves converged, both in **15 iterations** (28s and 117s).

**The cause is where the elements go, not how many there are.** A finer
surface at a fixed `target_elements` spends the budget on a boundary skin and
leaves the core coarse — and the core is where a beam's bending energy is:

| surface_resolution | 32 | 48 | 64 |
|---|---|---|---|
| elements | 9521 | 17601 | 19187 |
| half the volume sits in the largest | **4.8%** | **2.5%** | **1.7%** of elements |
| element size p5..p95 | 0.30–2.17 | 0.09–1.78 | 0.05–1.68 mm |
| fraction of closed form | **0.6213** | **0.5828** | — |

**The confirming cross-check needed no new solve.**
`QUALITY_RATIO_ACCURACY[1.4]` is the *same sr48 surface* with a tighter
radius-edge bound, so its extra elements go into the interior: 28557 elements
reading **0.619**, which recovers sr32's 0.6213. Refill the core and the
accuracy comes back; refine only the skin and it does not. That is what makes
grading a cause rather than a correlation.

**Written into the code:** `volume_concentration(vertices, elements)` returns
the fraction of elements holding half the mesh volume, and
`conforming_tetmesh` warns below `MESH_GRADING_WARN = 0.03` — between the two
measured meshes — naming `quality_ratio` as the way out. **Controlled:** a
uniform grid mesh of the same beam scores **0.5010**, so the metric is not
merely returning something small for every mesh.

Characterised on one part, so it warns rather than refuses.

**The actionable rule is the opposite of the intuitive one.** To make a Tier 2
answer better, tighten `quality_ratio`. Raising `surface_resolution` is the one
refinement measured to make it worse.

**Not done:** why a boundary-skinned mesh is stiffer in bending specifically —
whether the coarse core locks harder, or the skin/core transition produces
badly-shaped elements — is not separated here. The grading metric predicts the
direction on this part and is not yet checked against a second one, which is
why it is a warning and not a refusal. `SURFACE_GEOMETRY_FIDELITY` and
`MEASURED_VOLUME_CONCENTRATION` are one beam at one `target_elements`.


### 2.67 The warnings reached no user — and the app runs the worst configuration measured

Following 2.66's grading metric to its consequence found two things, one of
them a defect in the shipped product and one a defect in my own last fire.

**The application's Tier 2 settings are the worst configuration this project
has measured.** `api/ws.py` passes `TIER2_ELEMENTS = 500` and lets
`solve_accurate`'s `surface_resolution=64` default stand. On the reference
cantilever:

| surface_resolution | elements | concentration | fraction of closed form | seconds |
|---|---|---|---|---|
| 32 | 9521 | 0.048 | **0.6213** | **28** |
| 48 | 17601 | 0.025 | 0.5828 | 117 |
| **64 — what the app runs** | 19187 | 0.017 | **0.5221** | **588** |

It is the least accurate — **below the 0.58 floor** of the band `report.py`
publishes for this tier — and **21x slower** than a setting that is more
accurate. Strictly dominated on both axes. 2.66's concentration metric ordered
all three correctly before any of them was solved, which is the first
prediction it has made rather than described; on three points that is
consistent, not established.

**Element count is not the cost model, and 2.65's threshold was justified on
the assumption that it was.** sr64 has 9% more elements than sr48 and takes 5x
the time. `SLOW_SOLVE_ELEMENTS = 25_000` was deliberately placed above the
app's 19187 "so the interactive path stays quiet" — on the reasoning that
19187 sat below the 28557/373s anchor and was therefore fast. It is 588s, the
slowest thing measured. The threshold is kept, because it catches the
37254-element mesh it was written for, but its stated justification is
retracted in the code.

**The default is deliberately NOT changed.** A sphere is insensitive to
`surface_resolution` — 0.9793 to 0.9838 of exact volume from sr24 to sr64, with
concentration ~0.19 and well-graded at every setting. The pathology is specific
to box-like parts, and changing a shipped default on the evidence of one beam
is the generalisation session 101 exists to prevent. Recorded, with the
measurement, as a decision for Mary.

**What is fixed instead: the warnings now reach the user.** `_node_notes` has
carried this project's rule in its docstring since the gripper note — *"A
warning that reaches no user is not a warning."* Everything `sim/tier2.py` has
learned to say across four sessions went to Python's `warnings` machinery and
stopped at the server log; the solve payload had no field for it. So the one
warning that fires on the application's own default path, correctly reporting
that the mesh sits outside the published band, was invisible.

`_capturing_solver_notes` runs a solve and returns `(value, notes)`. It is
called **inside the worker thread** rather than around the `await`:
`warnings.catch_warnings` swaps global state, so on the event loop it would
also capture warnings from whatever short message was handled while the solve
ran and attribute them to the solve. Tier 1's `tetrahedralize` moved into the
threaded function with its solve — it is the call that warns about an
under-resolved part and elongated cells, the two things a Tier 1 user most
needs told, and it was running outside any capture.

**Verified by invariance:** value passes through unchanged, a quiet solve gives
`[]` rather than `None` (an absent field is indistinguishable from an older
server), repeats collapse, distinct warnings keep their order, and an exception
still propagates — a capture that swallowed the failure path would cost the
user the error message that tells them what to fix.

**Not done:** whether the application should move off `surface_resolution=64`
is a product decision and is left open with the numbers attached. The
concentration metric has now predicted an ordering it was not fitted to, but
on one part at one element budget — a second part would make it a model rather
than a statistic. And nothing yet surfaces analysis-time warnings the same way;
this covers the solve path only.


### 2.68 A second part refutes the grading metric as an accuracy predictor — and confirms it as a cost one

2.66 built `volume_concentration` on one beam. 2.67 shipped a warning on the
strength of it, and recorded the caution that it had "ordered all three
correctly before any of them was solved — on three points that is consistent,
not established". This fire ran the second part. The caution was right.

**The slender 100mm 10x10 cantilever**, against its bending-only closed form
of 3.373mm:

| surface_resolution | elements | concentration | fraction | seconds |
|---|---|---|---|---|
| 32 | 6521 | 0.1158 | 0.6929 | 31 |
| 48 | 13320 | 0.0669 | **0.7199** | 73 |
| 64 | 20342 | 0.0285 | 0.5940 | 541 |

**Concentration falls monotonically while accuracy rises and then falls.** The
sr32-to-sr48 step is ordinary convergence toward the closed form from below —
the only direction a displacement-based element may approach from — and the
metric predicted a degradation there. So the ordering was a property of the
stubby beam, not of the tier, and it is retracted.

**What survived, on all six points across both parts, is cost.** As
concentration falls, solve time rises, and much faster than element count
does: the slender beam's sr48 to sr64 step is **1.5x the elements for 7.4x the
time**, the stubby beam's is 1.09x for 5.0x. That is now the claim the warning
rests on, and it is mechanically plausible — tiny surface elements against
large interior ones are ill-conditioned for the Krylov solve — though that
clause is an explanation offered and the timings are the measurement.

**Two limits found and written down rather than left to be discovered:**

* **The threshold over-flags.** The stubby beam's sr48 is below 0.03 and reads
  0.5828, inside the published band. A flagged mesh is a reason to look, not a
  verdict — the warning said "outside the accuracy band" and no longer does.
* **The number does not transfer between parts.** The slender beam's *middle*
  mesh (0.0669) is better graded than the stubby beam's *best* (0.048), so
  concentration compares configurations of one part and never two parts
  against each other.

**What still holds at its real strength:** on each part, the least accurate of
the three configurations is flagged. Two parts, so a pattern rather than a law,
and the warning says so.

**Not done:** a third part would separate "the worst mesh is always flagged"
from "two beams happened to agree". Everything here is one element budget
(`target_elements=500`) and one load case (bending); a pressurised part, where
the tier reaches 0.955 against Lame, may not grade or converge the same way.
And the application's `surface_resolution=64` remains a product decision —
this fire strengthens the case against it on **time** (541s and 588s on two
different parts) while weakening the accuracy half of the argument.


### 2.69 The analyses now carry what their solves said — and the cap that makes that readable

2.67 routed mesher and solver warnings to the user on the **solve** path and
recorded that the analysis path still dropped them. That is where it matters
more. A parameter sweep is `2N` solves, every one of which can trip the
mesh-grading check, and none of it reached the person who ran it — nor the
exported report, whose entire reason for existing is that a caveat should not
evaporate when a number is shared.

**All three analyses are wired**: `_run_analysis` (sweep), `_run_material_table`
and `_run_strain_margin`, each capturing around the `to_thread` call that does
its solving. The notes merge into each analysis's own `notes` list rather than
taking a new field, so they render in the panel and travel into
`_retain_report` with no second mechanism to keep in step. A test asserts the
merge happens *before* `_retain_report` in all three, because the alternative —
caveat on screen, absent from the export — is the exact split `Report` exists
to prevent.

**The cap is the part that needed thought.** A single solve raises few warnings
and identical ones de-duplicate. An analysis does not: the grading warning
quotes the concentration it measured, so `2N` solves produce `2N` *distinct*
paragraphs and twenty near-identical blocks bury the result as effectively as
silence. `SOLVER_NOTE_LIMIT = 6`, and past it the remainder collapses into a
line stating **how many** were hidden and where they are.

That follows this project's standing rule against silent caps, and the tests
pin the number rather than the mere existence of a summary: hiding 1, 3 and 17
each report their own count, and one hidden warning reads singular. A cap that
misreports how much it hid is worse than one that hides nothing, because the
reader believes they have seen nearly everything.

**Verified end to end over the wire**, not just at the helper: a sweep whose
solve raises a warning returns it in the `analysis` payload's `notes`, and
`GET /export/{id}/report.md?kind=parameter_sweep` contains it too. Dedup is
checked to run *before* the cap, so fifty copies of one warning collapse to one
line and never report phantom hidden ones.

**Not done:** the notes are a flat list of strings, so a sweep that trips the
same check at eight of its sixteen solves shows eight paragraphs differing only
in a number. Grouping them — "8 of 16 solves reported mesh grading, worst
0.014" — would be better and needs the warnings to carry structure rather than
prose, which is a change to `sim/tier2.py`'s warning calls and not to this
layer. The cap keeps that readable in the meantime rather than fixing it.


### 2.70 The mesher's warnings carry their measured number, so repeats group

2.69 capped analysis solver notes at six and said plainly that the cap made
them readable rather than good: an analysis is `2N` solves, each mesh warning
quotes the value it measured, so `2N` solves produce `2N` **distinct**
paragraphs differing in a decimal. De-duplication cannot touch them, and the
reader saw six of eight plus a count.

**`MeshQualityWarning` is the fix 2.69 named.** An ordinary `RuntimeWarning`
with two attributes: `kind`, a stable key for *which* check fired, and `value`,
the number that check measured. Sixteen grading warnings now collapse to:

    [16 solves in this run reported this; measured 0.01 to 0.025] half this
    mesh's volume is in its largest 1.0% of elements, ...

**It reports the range, not the worst, and that is deliberate.** Which end is
worse depends on the check — a grading concentration is bad when *low*, an
element count when *high*. A consumer that ranked them would need a direction
per kind and would get the next check added wrong. A range needs no direction
and cannot be wrong.

**Backward compatibility is the other half.** It subclasses `RuntimeWarning`
and its `str()` is the same sentence, so every existing filter, `pytest.warns`
and log line behaves exactly as before. Tests assert all three, because the
failure mode of a warning-type change is silent: a filter stops matching and
nothing reports that it stopped.

**Verified against the real mesher, not only the helper.** A `sr64/te500`
mesh of the reference cantilever raises `mesh_grading` and `element_overshoot`
with their kinds attached, and the grading warning's `value` equals
`volume_concentration(mesh.vertices, mesh.tets)` to 1e-9 — the number in the
attribute is the number the check used, or a grouped range would be fiction.

**Written into the code:** `diagnostics.warn` refuses a `kind` outside `KINDS`
and names them. An unlisted kind would silently form a group of its own, which
is exactly the failure the key exists to prevent — two spellings of "grading"
would read as two independent problems.

`stacklevel` defaults to 3 in the helper rather than 2, because the helper adds
a frame. A warning that blames the wrong line is worse than one with no
location: the innocent line it names gets edited.

**Not done:** only the four Tier 2 checks carry structure. `sim/tetmesh.py`'s
under-resolved-part and cell-elongation warnings are on the Tier 1 path — the
default path, so the one most solves take — and still emit plain
`RuntimeWarning`, which means they group by exact text and repeats with
differing numbers still stack. The keys for them are reserved in
`diagnostics.KINDS` and the call sites are not converted.


### 2.71 The structure reaches Tier 1 — the path most solves actually take

2.70 gave the four Tier 2 checks a `kind` and a `value` so repeats collapse to
one line, and recorded that `sim/tetmesh.py` was left plain. That is the Tier 1
path, which is the **default**, so the grouping did not yet help where most
solves are. A sweep runs `2N` `tetrahedralize` calls and each raises
cell-elongation with a different aspect number — the same `2N`-paragraph
problem the structure was built for, on the busier path.

Three checks converted: under-resolved part, elongated cells, collapsed cavity.
The keys 2.70 reserved now have producers; a reserved key with no producer is
the same as no key, and a test asserts each is used.

**Measured, not assumed:**

| check | kind | value |
|---|---|---|
| bounds far larger than the part | `part_underresolved` | 1.00 cells across the thin axis |
| 120x6x6 bar at resolution 5 | `cell_elongation` | 16.09x |

In both cases the attribute equals the number quoted in the sentence — parsed
back out of the message text and compared — because a plausible-looking
placeholder would make every grouped range fiction rendered in a tidy bracket.

**`stacklevel` was the thing most easily got wrong, and it is now tested.**
Both checks sit in private helpers and used `stacklevel=3` to blame the caller
of `tetrahedralize` rather than the helper. `diagnostics.warn` adds a frame, so
they need **4**. The tests assert the blamed file is the *test file* and not
anything under `softcad/` — a warning that names the wrong line is worse than
one carrying no location, because the innocent line it names is the one that
gets edited.

**Grouping verified end to end on this path:** six meshes of the same elongated
bar produce one note reading "6 solves in this run reported this", where before
they produced six paragraphs differing only in an aspect ratio.

**Backward compatibility re-checked here too**, since `pytest.warns(RuntimeWarning)`
appears throughout the suite for exactly these two checks: they are still
`RuntimeWarning`, and the message text is unchanged.

**Not done:** the physics was not re-run in full. This changes warning emission
only — no numeric path is touched — so the assumption is that the closed-form
suite is unaffected. I ran the slow tests for the files touched (72 passed)
rather than the whole `slow`/`solve` set, which contains Tier 2 solves measured
at up to 588s each. If that assumption is wrong it will show as a physics
failure in a later fire, not as a silent drift, because those tests still exist.

**Also not done:** `softcad/tree/nodes.py` raises library-design warnings (the
gripper's "it will not grip") that are not mesh checks and remain plain. They
reach the user by a different route — `_node_notes`, attached per node — so
they do not need grouping, but the two mechanisms are now visibly separate and
nothing states which a new warning should use.

## Phase 1 — answer the gripper question

**1.1 Quadratic (P2) tetrahedra** — *done, apart from the UI*

Moved up because the pneumatic-curl investigation ended here rather than
anywhere else. Two separate causes were found and only one was fixable at
this level:

*Fixed:* Tier 2 was filling in the cavities entirely (see README). Every
pneumatic part was being solved as a solid block.

*Not fixable without P2:* with the cavities present, the chambers inflate
but the finger still does not curl. Measured on a 5-chamber finger at
60 kPa, 1.5 mm top wall against a 4.5 mm strain-limiting base:

| | measured | expected |
|---|---|---|
| top-wall bulge ÷ base bulge | **1.20** | ~27, since plate deflection goes as `t⁻³` |
| differential extension at tip | 0.157 mm | present, but mostly a local end-bulge |
| centreline z-deflection | ±0.03 mm, no arc | a monotonic curve |

The thin wall is not bulging preferentially because it is locked: 87k tets
in a 12000 mm³ part gives ~0.8 mm edges, so a 1.5 mm wall carries **about
two linear tetrahedra through its thickness**, and two linear tets cannot
represent bending. Refining to ~5 elements through the wall means ~0.3 mm
elements and roughly 3.5M tets — intractable. P2 elements get correct
bending at one or two elements through thickness.

So curl is not a geometry problem, a mesher problem, or a pressure problem.
It is an element-order problem, and it also caps every other accuracy claim
in the tool (both tiers under-predict from the stiff side for the same
reason).

**Built** (`sim/p2.py`): 10-node elements, 4-point quadrature, consistent
P2 surface pressure, and `solve_static_p2` sharing Tier 2's energy, laws,
solver and scaling so only the element order differs. On the analytic
cantilever, same mesh: 0.404 → 0.766 at 576 tets, 0.505 → **0.873** at 768.
Converges upward with refinement and approaches from below, as a
displacement element must.

**Wired:** `solve_accurate(..., order=2)` reaches it as a tier; the mesh
returned is still linear and displacements come back at the corners, so a
P2 result is indistinguishable to anything downstream.

**Cost, measured:** P2 on a *conforming* mesh at `surface_resolution=32`
ran over half an hour of CPU — tetgen's quality refinement makes tens of
thousands of elements and P2 puts ten nodes on each. Since P2 is accurate
at much coarser meshes, drop `target_elements` when raising the order
rather than paying for both.

**The curl triad was re-run on P2** — see 1.2. It did not vindicate the
diagnosis: P2 helps 14× and the result is still unmeasurable.

**Exposed in the UI** as a fourth quality option, "Tier 2 quadratic"
(`quality="tier2_p2"` over the socket), with its own element budget:
`TIER2_P2_ELEMENTS = 220` against the linear tier's 500, because ten nodes
per element is ~2.5× the degrees of freedom for the same count and P2 is
accurate at far coarser meshes.

**Cost warning, measured the hard way.** `solve_accurate(order=2)` on a
seed part cost **175 CPU-minutes** when a test called through to it —
tetgen's quality refinement produces tens of thousands of elements whatever
budget is requested, and P2 puts ten nodes on each. The interactive path is
usable only because `TIER2_MAX_ITERATIONS` caps it; treat P2-on-conforming
as a batch operation, not an interactive one.

**"Make `target_elements` bind" was the wrong goal** — measured, and closed.
Element count is set by tetgen's quality refinement, and the only way to
overrule it is to relax that refinement. What it costs, on an 80mm
cantilever with a 300-face surface:

| `quality_ratio` | 1.4 | **1.8** | 2.2 | 3.0 | 5.0 |
|---|---|---|---|---|---|
| elements | 28557 | 17601 | 12169 | 9596 | 7709 |
| seconds | 373 | 99 | 86 | 70 | 50 |
| vs closed form | 0.619 | 0.583 | 0.533 | 0.525 | 0.475 |

By 2.2 the tier is already inside **Tier 1's 0.36–0.56 band**, so a Tier 2
that honours a small element budget has stopped being worth running. There
is no setting that is both small and accurate.

Also measured: **`max_volume` is inert** while quality refinement is on —
five `quality_ratio` values × 5× volume swings gave byte-identical counts
every time. The function derived it from `target_elements` and handed tetgen
a parameter with no effect, which is exactly why the budget looked broken.

Shipped instead of a fix that cannot exist: `quality_ratio` exposed with the
trade table in its docstring, `max_volume`'s inertness documented where it
is computed, and a **warning when the mesh overshoots the request by 4×** —
so a caller asking for 200 elements and receiving 10476 learns it
immediately rather than after a 175 CPU-minute solve.

**1.2 Pneumatic curl — MEASURED.** The obstacle was never noise.

P2 helped and did not solve it. On the same 5-chamber finger at 60 kPa:

| | P1 | P2 |
|---|---|---|
| curl, asymmetric section | −0.004 mm | **−0.056 mm** (14× more) |
| curl, symmetric control | — | **−0.065 mm** |
| peak displacement | 1.995 mm | 2.492 mm |

The symmetric control is the problem. A symmetric part, symmetric supports,
symmetric load: curl must be **exactly zero** by symmetry. It is not, and it
is *larger* than the asymmetric case's curl. So the mesh is breaking
symmetry, at roughly **1.7% of peak displacement**, and any real curl below
that is unmeasurable regardless of element order.

**The next lever is a symmetric mesh**, not a better element — and one
already exists. Measured on the same symmetric PneuNet body:

| mesh | tets | mean mirror offset | median | unpaired | count imbalance |
|---|---|---|---|---|---|
| **grid (Tier 1)** | 3072 | **0.0141 mm** | **0.0000** | **0.6%** | **0.000** |
| conforming (Tier 2) | 28272 | 0.4114 mm | 0.3638 | 95.3% | 0.046 |

The axis-aligned grid is **29× more symmetric**, with a median of exactly
zero. Its noise floor is ~0.014 mm against P2's 0.056 mm curl signal — 4:1
in favour, where the conforming mesh is 7:1 against.

**So the mesh that represents the geometry worse is the right one for a
symmetry-sensitive measurement.** That is not a general rule about meshes;
it is a statement about which error dominates this particular number.

The untested combination is therefore **P2 elements on the grid mesh**:
symmetric discretisation *and* an element that can bend. Neither has been
tried with the other — P1-on-grid cannot bend, P1/P2-on-conforming has no
symmetry.

The catch is that the grid stair-steps the walls, and at resolution 20 a
1.5 mm wall is sub-cell, which is what made Tier 1 useless for curl to
begin with. So this needs either a fine grid (expensive at ten nodes per
element) or a test part with walls the grid can resolve. Thicker walls curl
less, so there is a real trade to find here rather than an obvious setting.

**Arc fitting is built and does not rescue it** (`sim/curvature.py`).
Fitting a circle to the whole centreline uses every node instead of one, and
it works well — but it cannot manufacture signal from under the noise floor.
Measured on a 50mm centreline at this project's 0.065mm mesh scatter:

| signal/noise | 0.77 | 2.3 | 7.7 | 23 | 77 |
|---|---|---|---|---|---|
| curvature error | 1106% | 126% | 10.8% | 2.3% | 0.6% |

The PneuNet curl sat at signal/noise **0.86**. So arc fitting needs roughly
S/N ≥ 8 for a 10% figure, and the measurement was never within reach of it.
`ArcFit.is_arc_like` now refuses below `MIN_SIGNAL_TO_NOISE = 8` — without
that guard the fit reported **1.216mm for a true 0.05mm bend**, a 24×
overestimate that reads as dramatic curl.

**A symmetric mesh does not exist here, and that is now measured.** The
grid's *nodes* mirror perfectly — 0.00000 mm, 0% unpaired — but it splits
each cell into six tetrahedra sharing one main diagonal, and mirroring maps
that diagonal onto a different one. **Two thirds of elements have no mirror
partner**, and that fraction is identical at every resolution: the bias is
topological, so refinement shrinks its length scale without removing it.

Run on the one untried configuration (P2 + grid, cavity sealed at 2.0 cells
through the wall, control first):

| variant | tip | kappa |
|---|---|---|
| symmetric control | +0.2431 mm | +0.000581 |
| thick base | +0.3151 | +0.003406 |
| thick top | +0.2603 | **−0.016802** |

Curvature **flips sign with the asymmetry**, which is real signal. But tip
displacement is useless (ratio 1.30 over the floor), the flip is badly
asymmetric rather than ±, and all three arc fits sit below their own S/N
threshold. Correctly reported INCONCLUSIVE.

**What is left is a mesh whose elements mirror, not just its nodes:**

* solve a **half-model with a symmetry plane** and mirror the result — the
  bias cannot appear because only one half is discretised;
* or use a **mirror-symmetric cell split** (reflect the Kuhn diagonal across
  the plane) so the six-tet pattern is its own mirror image — **BUILT**, see
  below;
* or accept the floor and use the **flip-pair differential**, `(base − top)/2`,
  which cancels any bias common to both — though on this data the common mode
  did not match the symmetric control, so that assumption needs checking
  before it is trusted.

**The mirror-symmetric cell split is built** —
`tetrahedralize(..., symmetric_split=axis)`. Cells below the mid-plane keep
the normal Kuhn split, cells above take the reflected one; reflection maps
cell `k` to cell `K-1-k`, so it maps the mesh onto itself.

**It stays conforming, and that is the part that could have failed.** Two
cells meeting across the plane share a face that *lies in* the plane, and a
reflection fixes that plane pointwise — so it fixes the face's diagonal too.
Checked rather than argued: both handednesses cut the interface along the
corner-(0,0)–(1,1) diagonal. Element count, boundary-face count and total
volume are all unchanged; only the cuts differ.

**Verified at full strength**, since matching centroids is necessary but not
sufficient — two different tetrahedra can share one. Comparing elements as
sets of node positions: the normal split differs in **all 3072** elements,
the symmetric split in **none**. Element unpaired fraction 66.7% → **0.0%**,
mean mirrored-centroid offset 0.887mm → **0.000000mm**.

**What it buys, against an exact answer of zero.** On a beam symmetric about
z=0 loaded symmetrically, `u_z` must be odd, so its even component is pure
discretisation error:

| split | peak even component of `u_z` |
|---|---|
| normal (chiral) | 5.78e-02 mm — **8.84%** of peak |
| symmetric | 6.27e-03 mm — **0.95%** of peak |

**9.2× smaller, and it does not reach zero — the remainder is not the
mesh.** The split is provably its own mirror image, so the leftover had to
come from somewhere else. It is not an unfinished solve: the residue is
identical to every digit at 60, 120, 240, 480 and 960 steps. It is the
**order XPBD visits tetrahedra in** — permuting the tet array on the *same*
mesh moves it (0.953% / 0.872% / 0.989% for original, reversed, shuffled).
Sequential constraint projection is not mirror-symmetric.

So the mesh's share of the bias is removed and a **solver-level floor of
~1% of peak** takes its place.

**That floor can be driven to machine zero, and the lever was already in the
codebase — broken.** `projection="jacobi"` projects every tet from the same
input state, so the sweep is order-independent and therefore mirror-
symmetric. On the symmetric split the spurious even component of `u_z` falls
from 6.2e-03 mm to **1.3e-14** — machine precision, not "small". Checked for
the trivial explanation, since a zero even part also follows from `u_z`
being identically zero: it is not, the odd part is the whole of `u_z`
(3.9e-02 mm), the Poisson lateral contraction that must be there.

It was broken three ways, all found this session:

* **Dead on the default path.** `solve_to_rest` routes to
  `_solve_to_rest_jax` whenever the backend is JAX — the default — and the
  XLA kernel has no Jacobi path, so the flag was accepted, stored and
  discarded. The tell was *bit-identical* answers to `"colored"` across two
  meshes and a 5x range of step counts; `_solve_constraints`, where the flag
  is read, ran **zero** times. No caller or test in the repo had ever set
  the parameter. Now it selects the backend that implements it, with a
  warning — the same rule the contact fallback directly above it applied.
* **An unrecognised value fell through to the colored branch**, so a typo
  silently bought the default. Refused now.
* **The equilibrium had moved.** Jacobi solved the same beam **7.8x too
  soft**, 5.15mm against colored's 0.657mm. The averaging was applied to the
  positions while lambda still took full steps, so the pair converges to
  `x - x_pred = (1/v) W @ lambda` instead of XPBD's `W @ lambda` — the
  colored system with compliance multiplied by the valence.

  Measured, not merely derived. If it were slow convergence, more
  iterations would close the gap:

  | iterations | 20 | 80 | 320 |
  |---|---|---|---|
  | old jacobi, ratio to colored | 7.752 | 6.753 | **6.527** |

  A **plateau** — still 6.5x after 16x the work. Relaxing `delta` itself,
  before lambda takes it, puts both back on one relation:

  | iterations | 20 | 100 | 400 |
  |---|---|---|---|
  | fixed jacobi, ratio to colored | 5.431 | 1.635 | **1.019** |

  It lands on the colored answer to **1.9%**, and the colored path is
  bit-identical before and after on both meshes, so nothing but the Jacobi
  branch moved.

**The cost is real and written into the code.** Relaxing by
`1/max_valence` means a Jacobi sweep does that fraction of a colored
sweep's work, so at `preview`'s 12 iterations the answer is smooth,
converged-looking and several times too compliant. The solver warns below
`iterations x max_valence`, keyed to the quality preset's colored budget
rather than the current setting — scaling the requirement by what the caller
just raised would make it recede as fast as they could chase it. Jacobi also
costs the XLA kernel.

**The triad was re-run on the real finger, and the bias is gone.** A
4-chamber PneuNet, 48x16x12mm, 3mm walls, 40 kPa, grid at `resolution=32`
(8 even cells through the height, wall = 2.0 cells), `symmetric_split="z"`.
The control is `strain_limiting_layer == wall`, which puts `cavity_z` at 0
and makes the part exactly z-symmetric; thick-top is thick-base rotated 180
about x, which is an exact z-reflection because the finger is y-symmetric
(checked: 0.0 difference in y, 9.5e-07 for the reflection, and the base is
genuinely asymmetric at 2.0).

| | colored | **jacobi** | exact answer |
|---|---|---|---|
| control curvature (1/mm) | −6.242e-04 | **−7.600e-12** | 0 |
| thick base | +1.642e-03 | +1.543e-02 | — |
| thick top | −1.457e-03 | −1.543e-02 | −(base) |
| top/base | −0.887 | **−1.000001** | −1 |
| peak, base vs top (mm) | 3.9549 / 3.7877 | **139.4836 / 139.4836** | identical |
| signal / control floor | 2.63 | 2.03e+09 | ≥ 8 |

Every invariance passes under Jacobi and fails under colored — including one
that needs no curvature at all: thick-base and thick-top are exact mirror
images, so their **peak deflection must be identical**, and colored has them
4.2% apart.

The progression on the floor ratio is worth stating plainly: **0.86** before
any of this work (the signal was below its own floor), **2.63** with the
symmetric split alone, and unbounded with Jacobi on top.

**And it is still not an answer, because the magnitude is meaningless.**
Peak deflection is **139mm on a 48mm finger** — the solve has ballooned, not
bent. Jacobi under-relaxes by `1/max_valence`, 1/24 here, so at `preview`'s
12 iterations each substep does about half of one effective sweep and the
material barely resists 40 kPa. The solver's own guard says so; the triad
script silences it deliberately, because **symmetry is exact at any
iteration count** and the invariances were what it was testing.

**Measured cost of doing it properly: 518s per variant at 12 iterations, so
~3.5 hours per variant at the 288 the guard asks for — 10.5 hours for a
triad.** That is the real blocker now, and it is a different one from the
five sessions before it: not "the bias is bigger than the signal" but "the
only bias-free projection is too slow to converge on a part this size".

**The flip-pair differential is the affordable route, and it is now
verified.** A part and its exact mirror carry `+true + bias` and
`-true + bias`, so half their difference is the curl. That costs two
ordinary colored solves instead of Jacobi's 3.5 hours a variant, and unlike
the symmetric control it works on an *asymmetric* part, where there is no
plane to fold along.

The roadmap carried "the common mode did not match the symmetric control, so
that assumption needs checking" for several sessions. Checked, by the test
that actually decides it — **the differential must be independent of the
bias**, so run it on two meshes whose biases differ wildly:

| 40 kPa | normal (chiral) split | symmetric split |
|---|---|---|
| control = the bias | **+1.5062e-03** | **−6.242e-04** |
| thick base | +1.8851e-03 | +1.642e-03 |
| thick top | −1.4206e-03 | −1.457e-03 |
| **differential** | **+1.652835e-03** | **+1.5495e-03** |
| common / differential | 0.1405 | 0.0597 |

The two biases differ by 2.13e-03 — **larger than the signal, and opposite
in sign** — and the differentials agree to **6.7%**. Bias sensitivity is
suppressed about 20-fold, which is what makes the cancellation real rather
than assumed. The guard's own 12.5% bound is the right order for what is
left over, and it refuses the chiral mesh at 0.1405 while accepting the
symmetric one at 0.0597.

**And then the load sweep failed, which is the finding.** Bias-independence
is necessary and not sufficient, so the differential was put through the
check this project mandates — vary the load and confirm the ratio holds:

| symmetric split | 20 kPa | 40 kPa |
|---|---|---|
| differential (1/mm) | +1.2252e-03 | +1.5495e-03 |
| curvature per kPa | **6.13e-05** | **3.87e-05** |
| common / differential | 0.1519 | 0.0597 |

Curvature is proportional to pressure at small deflection, so halving the
pressure must halve the differential. **It fell by 21%.** Fitting
`differential = a*P + b` across the two points puts the load-independent
term at **b = 9.0e-04, which is 58% of the 40 kPa answer** — and something
that does not scale with load is not curl. The flip-pair differencing does
not remove it, because it does not flip with the geometry either.

Two points cannot separate "affine with an offset" from "genuinely
nonlinear", and that distinction is not settled here — a third pressure
would settle it. But the departure is far too large to be the material:
peak deflection is 2.4mm at 20 kPa and 4.0mm at 40 kPa on a 48mm finger, a
few percent strain, where silicone is not 58% nonlinear.

**The independent second reason it is not measurable**, which was true
before the load sweep and remains true: the centreline fits sit at **S/N 3.2
and 4.4** against `MIN_SIGNAL_TO_NOISE = 8`, and this project's own table
puts S/N 2.3 at 126% curvature error. `flip_pair_curl` refuses on that
alone — differencing cancels the bias the two solves *share* and does
nothing about the scatter each carries, so two shallow fits must not become
one trustworthy answer.

Both point the same way, and not at the solver: at 40 kPa this finger sweeps
**48mm x 1.55e-3 = 4.2 degrees**, where a real PneuNet sweeps 90 or more.
The signal is tiny because the *actuator* barely bends. The next lever is
load and geometry — higher pressure, thinner top wall, more chambers — with
`actuator_curve`'s `linear_fraction` as the acceptance test, since it is the
existing check for exactly the proportionality that just failed.

**The load-independent term was found, and it is the mesh's rest shape.**
`centreline` returns absolute deformed positions, so the fitted arc includes
the *rest* centreline — and a part straight by construction does not mesh
straight: a stair-stepped grid puts a different set of nodes in each bin.
Measured with **no solve at all**, zero displacement:

| rest-shape curvature (1/mm) | |
|---|---|
| symmetric control | **+0.0000e+00** exactly |
| thick base | +9.3364e-04 |
| thick top | −9.3364e-04 |
| **rest differential** | **+9.3364e-04** |
| inferred from the load sweep | +9.005e-04 |

Two independent routes agreeing to **3.7%**. And it is *antisymmetric*, so
it flips sign with the part exactly as real curl does — which is why the
flip-pair differential preserved it perfectly and only a load sweep could
expose it.

**Fixed:** `curl_report(..., rest_corrected=True)`, on by default, subtracts
the meshed rest centreline's departure from straight. Verified against a
closed form — a synthetic wiggly rest plus a known arc: **33.34% error
before, 0.08% after**. A part whose rest centreline really is straight loses
nothing, since the control's rest curvature is exactly zero.

**It does not rescue the PneuNet, and the three-pressure sweep says why.**

| | 20 kPa | 40 kPa | 60 kPa |
|---|---|---|---|
| raw, per kPa | 6.126e-05 | 3.873e-05 | 5.402e-05 |
| corrected, per kPa | 4.583e-05 | 2.483e-05 | **−2.065e-04** |

Non-monotonic, and the corrected series **changes sign**. At S/N ~3 the
circle fit is fitting scatter, not shape — the project's own table puts S/N
2.3 at 126% curvature error. Every one of the six rows reports
`arc_like=False, trust=False`; the guards refused all of it, correctly.

**A guard of mine was fooled, and that is worth recording.**
`load_independent_fraction` returned **0.0035** on the raw series — an
apparently perfect proportional response — because a least-squares line
through scattered points can pass near the origin by luck. The ratio itself
spread **43.9%**. Added `plateau_spread` and `MAX_PLATEAU_SPREAD = 0.15`,
which measures the project's actual rule — a real linear regime shows a
plateau — and returns `inf` on a sign change rather than a small mean.
Use both: they catch different failures.

**Four blockers, now separated**, which is the actual progress: bias larger
than signal (fixed two ways); the unbiased projection too slow (3.5
h/variant); the rest-shape artifact (found, fixed, closed-form verified);
and the arc fit having nothing to bite on. Only the last remains, and it is
one fact — at 40 kPa this finger sweeps **4.2 degrees** where a real PneuNet
sweeps 90. **It is an actuator-design problem, not a solver one**, and no
further estimator work will move it.

**Still untried: the mirror-symmetric colouring**, which would keep
the XLA kernel and carry no relaxation penalty — the same exactness at
colored's speed. The obstruction is real and known: elements touching the
mirror plane share nodes with their own mirror images, so they cannot take
the same colour under the no-shared-vertex rule, which is exactly what
Jacobi sidesteps by having no colours at all. Whether those plane-adjacent
elements can be handled as a separate synchronised pass is untried.

**Written into the code meanwhile:** `curl_report(..., noise_floor=...)`
takes the control's curvature and refuses a curl that does not stand
`MIN_FLOOR_RATIO = 8` clear of it. The standing practice — run the control
first, because it measures the floor rather than passing or failing — was a
note in this file that two investigations ran past. It is a guard now, and
on the colored triad above it correctly refuses at 2.63.

**Limit written in:** an even cell count along the axis is required and
refused otherwise, because with an odd count the middle layer mirrors onto
itself and keeps the full bias while every other layer has none. A seam is
worse than a uniform bias, since it sits exactly where the plane of interest
is. Not silently rounded, because changing the resolution would move every
other number a caller is comparing against.

**Not measured:** what this does on an *asymmetric* part. The split pattern
is symmetric regardless of geometry, so there is reason to expect the bias
drops there too, but the check used here needs a symmetry plane and there
is none. `sim/mirror.py`'s two-solve averaging remains the tool for that
case.

**Standing practice this establishes:** always run the symmetric control
*first*. It does not merely pass or fail — it **measures the noise floor**,
and no asymmetric result below that floor means anything. Both curl
investigations would have ended hours earlier with that number in hand.

**1.3 Contact** — *rigid obstacles and self-contact both done*

*Rigid obstacles.* Signed-distance geometry made this unusually tractable:
the obstacle *is* an SDF, so penetration depth is `phi(x)` and the contact
normal is `grad phi(x)` — no broad phase, no closest-triangle search.
Verified against Newton's third law at 0.980×.

*Self-contact* (`SelfContact`). A part cannot query itself as a field — its
own surface moves with the solve — so this is a proximity search over
surface nodes each step, with topological neighbours excluded. Verified as a
paired invariance on a U squeezed shut, since neither half proves anything
alone:

| | min gap | peak |
|---|---|---|
| without | 0.569 mm | 39.676 mm |
| with, thickness 1.5 mm | **1.581 mm** | 39.582 mm |

The gap holds at the requested thickness, and peak displacement is unchanged
— which is the check that matters, because the failure this invites is the
surface pushing against its own neighbours and *inflating* the part, and
that arrives with a perfectly healthy-looking gap.

**Known limitation, stated rather than hidden:** node-versus-node, not
node-versus-triangle. It sees contact only at node resolution, so a
`thickness` below the mesh's node spacing lets two surfaces slip between
each other's samples. A node-triangle formulation is the correct fix and a
larger piece of work.

**1.4 Blocked force** — *done* (payload too, see 1.4b)

Support reactions are reported by both Tier 2 solvers as
`Tier2Result.reactions` / `.reaction_total(selector, vertices)`, in newtons.
No new physics was needed: the minimiser drives the energy gradient to zero
over the *free* degrees of freedom, so whatever it still is at the *fixed*
ones is exactly the force the fixture supplies — `R = dU/du|fixed − f|fixed`.
Reading it off the same energy the solve minimised means it cannot disagree
with the deformation it accompanies.

Verified by global equilibrium, which is exact and independent of whether
the elasticity is right: every applied newton comes back out through a
support. Also checked that reactions are exactly zero away from supports,
and that doubling the load doubles the reaction.

**1.4b Payload** — *done*

`XPBDSolver.payload_capacity()` returns holdable mass in kg, plus
`friction_demand`, `holding` and `margin`; `contact_force_split()` gives the
normal/tangential decomposition it rests on.

Verified against Coulomb, which is exact. Block on a floor at μ=0.5, lateral
load swept from 0.2× to 2.0× the slip threshold:

| ratio | drift | \|normal\| | \|tangent\| | demand |
|---|---|---|---|---|
| 0.80 | 0.47 mm | 0.08711 | 0.03484 | 0.400 |
| 1.20 | **146.5 mm** | 0.08711 | **0.04355** | **0.500** |
| 2.00 | **626.5 mm** | 0.08711 | **0.04356** | **0.500** |

Normal force constant across a 10× range of lateral load — a real
decomposition, not a projection artifact. Tangential tracks the applied load
below the cone and saturates at μ·N above it (0.04355 against 0.043555
predicted, identical at 1.2× and 2.0×). Drift shows the threshold directly.

**`friction_demand` saturates.** It read 0.500 at both 1.2× and 2.0× the
slip load, while drift was 146 mm and 626 mm. It says how *close* a grip is
to its limit, not how far past — "at μ" and "sliding freely" look identical.
`holding` therefore keeps `HOLDING_MARGIN = 0.02` in reserve rather than
testing `demand < μ` strictly, which had reported a sliding block as
holding. To distinguish barely-holding from sliding, check whether the part
is actually moving.

**What this does not establish.** It validates friction on a *flat rigid
floor with a uniform normal*. A real grip is a curved, deforming contact
where the normal varies across the patch, and the per-node decomposition
does more work there than this exercises. Trustworthy for a gripper on a
smooth object; unproven on a sharply curved one — which is the next thing to
measure here.

**1.5 Actuator curve** — *done*

`curvature.actuator_curve(solve_at, pressures)` sweeps the load and reports
sweep angle at each, plus **`linear_fraction`** — the plateau in
curvature-per-kPa.

That plateau is the point of sweeping at all. Curvature is proportional to
pressure while the response is linear, so the ratio must be *flat*; a
drifting one is either genuine geometric stiffening or a solver degrading
with load, and from a single pressure those are indistinguishable. Verified
to discriminate: a linear actuator reads 1.000, a saturating one 0.489 while
its raw sweep still grows.

End-to-end through the real solver (cantilever, 4× load sweep, full
debias → centreline → arc pipeline): plateau holds above 0.75. That matters
beyond this feature — a load-dependent response would undermine every
material ranking the tool makes, since comparison assumes two materials
under the same load are compared on the same footing.

**Built** — `sim.grip.grip_envelope(close_on, sizes, max_admissible)`
sweeps target size through a real contact solve and reports which sizes are
held. Verified against a synthetic gripper with a known envelope: 8–20
recovered exactly.

**Touching is not gripping**, and that is the trap it exists for. A gripper
closing on something far too small still contacts it — the fingertips meet
the object on the way to meeting each other — so a check asking "is there
contact" reports success across the whole small end. On the known gripper
**9 sizes contact and only 5 hold**. The friction demand against the cone is
what decides.

**An unbracketed sweep is refused.** If the smallest or largest size tested
still holds, that edge is outside the sweep and the numbers describe the
sweep, not the gripper — `bracketed` says which, `trustworthy` requires
both. Same discipline `inverse.solve_for_target` applies to a root.

**The geometric bound, found by violating it.** The real end-to-end sweep —
two 6×14×40 mm silicone fingers, **24 mm gap**, 0.25 N squeeze each, XPBD
`resolution=12` — reported `holding` at every radius out to 15 mm. A 30 mm
bar, in a 24 mm gap. It was never gripped; it was holding the fingers apart,
and the normal force rising monotonically with size (0.12 N → 0.76 N, ×6.3,
peaking at the largest tested) is what that looks like.

Nothing downstream caught it because **`payload_capacity` answers *does this
contact slip*, not *did the gripper close***. A wedged-open finger pair has
ample normal force and low friction demand, so it passes — correctly, for
the question it is answering. Admissibility is geometry and has to come from
geometry, so `max_admissible` is now a parameter and an inadmissible size
cannot be `holding`. With the 24 mm gap declared, the envelope becomes
3–11 mm and the impossible holds disappear.

`peak` had the same hole one level down: it ranked *all* points by capacity,
so on this sweep the gripper's headline size would have been the 30 mm bar.
It now ranks only sizes held. A test caught that, not a review.

**Still not bracketed on the real gripper.** With the gate on, 3 mm and
11 mm both still hold, so both edges lie outside the sweep and
`trustworthy` is correctly `False`. Quoting 3–11 as this gripper's envelope
would be quoting the sweep. Widening it costs ~37 s per size through the
solver and is left for a session with the time.

**Two faults found in the rig every curl number was measured on**, which
reframes all of them.

**1. `finger_actuator` had a through-hole.** The supply channel was cut at
the body's full `length`, so it reached both end faces exactly flush: the
"sealed chamber" was a tube. The part rendered as a PneuNet, meshed cleanly
and solved without complaint; a cast part would have leaked. Field on the
channel axis at the end face read **+0.0100 (void)** before, **−0.0100
(solid)** after. Fixed to `length - 2*wall`.

*It was not the cause of the pressure imbalance*, and saying so would have
been the easy wrong story: the selector box spans x ∈ [−22, 22] and never
touched the end faces, so imbalance is **identical before and after**
(12.95% vs 12.93% at res=24, 0.0000% at both at res=32). Measured rather
than assumed, after the first reading looked like a clean causal link.

**2. Refining the grid does not monotonically seal a cavity** — and that is
the one that matters. A stair-stepped grid keeps a cell when its centroid is
inside, so a wall landing near a **half-integer** number of cells is
straddled and the chamber vents. Measured on the 3mm wall:

| wall/cell | 1.47 | 1.72 | 1.96 | 2.21 | 2.45 | 2.70 | 2.94 |
|---|---|---|---|---|---|---|---|
| imbalance | **12.8%** | 0.00% | 0.00% | 0.84% | **9.99%** | 0.00% | 0.00% |

`resolution=40` is far worse than `resolution=26`. A caller refining "to be
safe" can silently unseal a chamber that was sealed, and the consequence is
not subtle: at res=24 the same finger solves to a peak of **29.06mm against
3.95mm at res=32**, a 7.4x error from a net force the real part never feels.

This also explains the erratic curl numbers across resolutions in earlier
sessions, and it means **the `resolution=32` results were the sealed ones**
(imbalance exactly 0) while other resolutions were not.

**Written into the code:** `XPBDSolver.cavity_imbalance(selector)` returns
the number *before* committing to a solve, with the measured table in its
docstring. Tier 1's warning previously advised only "widen the selector",
which is the wrong fix when the mesh is the cause; it now names both causes
and says refining is not monotonic.

**Also measured: raising the pressure does not raise the arc fit's S/N.**
The sweep gave S/N 3.2, 3.2, 2.9 at 20/40/60 kPa — flat, because the
centreline scatter grows with the deformation as fast as the bend does. So
"higher pressure" is not the lever for the remaining blocker, and the
roadmap said it was.

**The scatter blocker is solved, and it was the design after all.** A
finger with a **2mm top wall over an 8mm cavity** (36x12x16mm, 6mm
strain-limiting base, 5 chambers) at `resolution=36` — chosen with
`cavity_imbalance` *before* solving, 0.13% imbalance:

| kPa | 2.5 | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|---|
| peak (mm) | 1.353 | 2.380 | 4.296 | 8.047 | 15.683 | 31.860 |
| **S/N** | **34.1** | **21.8** | **14.9** | **11.2** | **10.2** | **10.9** |
| kappa (1/mm) | −1.96e-3 | −2.66e-3 | −3.17e-3 | −3.28e-3 | −3.04e-3 | −2.56e-3 |
| sweep | −4.14° | −5.62° | −6.70° | −6.93° | −6.41° | −5.40° |

Against the old finger's S/N 3.2, every one of these clears
`MIN_SIGNAL_TO_NOISE` — the **first trustworthy arc fits this project has
had for curl**. That confirms the diagnosis: the binding term was centreline
scatter, not load. Sagitta rose 2.8x while rms *fell*.

**And the plateau still refuses it, which is the finding.** Peak deflection
tracks pressure almost exactly (x23.5 over a x32 range), while the fitted
curvature **saturates** — kappa/P falls **24-fold**, from 7.84e-04 to
3.20e-05. A curvature that barely moves while the load changes 32-fold is
not a response to the load.

**Why, and it is physical rather than an estimator fault.** At the *lowest*
pressure tested the peak displacement is 1.35mm against a **2mm wall** — 68%
of the wall thickness. The wall is geometrically nonlinear everywhere in the
usable range, so pressure goes into ballooning the chamber rather than into
bending, and the share going to bending falls as pressure rises.

**So the two requirements are in direct tension, and for this geometry the
window is empty:** thin enough to bend measurably means thin enough to be
nonlinear at any pressure that produces measurable bend.

**The lever that remains is length, not wall thickness.** Sweep is
`kappa x L`, so a longer finger buys sweep at the same wall strain. A longer
finger with a wall thick enough to stay linear is the experiment that has
not been run, and it is the one to run next.

**Written into the code:** `CurlReport.plateau`. A single-load report now
prints "plateau not checked" the way it prints "control not run", and a
supplied spread over `MAX_PLATEAU_SPREAD` refuses with a message naming the
load sweep rather than the S/N. **Three distinct estimator failures have now
been caught only by sweeping the load**, the last with S/N 34 and every
other gate green — so one load is structurally never enough, and the report
says so instead of implying otherwise.

**Length is a real S/N lever, and it is the right one.** Sagitta goes as
`L^2 * kappa / 8` while centreline scatter is a property of the cell size,
so doubling the length buys roughly 4x the S/N at the *same* wall strain —
unlike thinning the wall, which buys S/N by leaving the linear regime.
Measured on a 96mm finger (3mm wall, 6mm base, 15mm tall, `resolution=64`
chosen by `cavity_imbalance` at 0.96%): **S/N 20.35 at 5 kPa**, against 3.2
on the 48mm finger. Converged at iteration 50.

**And the long finger saturates — not because the solve was unfinished.**

| | 5 kPa | 10 kPa |
|---|---|---|
| peak (mm) | 10.6664 | 12.5358 |
| kappa (1/mm) | −2.8882e-04 | −2.6521e-04 |
| converged | True (iter 50) | True (iter 55) |

Doubling the pressure moved the peak **1.17x** and the curvature went
*down*. The first suspect was an unfinished solve, and it was ruled out
rather than assumed: both converge, and both are **bit-identical at three
times the step budget**.

**The cause: the chamber walls pass through each other.** Peak displacement
is **10.67mm at the lowest pressure tested, against a 6mm cavity** — the
walls met and kept going, because no `SelfContact` boundary condition was
present. The solve converges to a shape that cannot exist, and the
deformation saturates precisely because the structure has stopped resisting.

**Written into the code:** `_warn_if_cavity_walls_passed_through`, on both
backends, fires when a pressurised region deforms further than the region's
own smallest span with no `SelfContact` present. And `CurlReport.converged`
— the flag that ruled the alternative out — is now a gate: `solve_to_rest`
returns it in a `SolveResult` a caller can simply not look at, which is
exactly what this project's own rig did.

**A rule this project wrote into code last session is wrong, and is
corrected.** `cavity_imbalance` claimed a *wall* near a half-integer cell
count is what gets straddled. On a 96mm finger with a 3mm wall over a 4mm
cavity the correlation inverts:

| wall/cell | 1.46 | **1.95** | 2.19 | 2.44 |
|---|---|---|---|---|
| cavity/cell | 1.95 | 2.60 | 2.92 | 3.25 |
| imbalance | 0.40% | **32.5%** | 0.84% | 11.4% |

1.95 cells of wall — the value that sealed perfectly on the other finger —
reads 32.5% here, while the *cavity's* fractional part predicts it. It is
whichever thin feature lands badly; the two coincided on the first finger by
accident of proportions. The docstring now says so and a test pins the
counterexample.

**Next:** re-run the long finger with `SelfContact` enabled, or at pressures
low enough that the deformation stays under the cavity height, and only then
read the plateau. Until the walls stop interpenetrating, no curl number from
this geometry means anything.

**The long finger below the interpenetration limit: every gate green except
the plateau.** Staying under the 6mm cavity means p <= ~1.2 kPa, calibrated
from the two measured points (0.2 kPa -> 0.971mm, 5 kPa -> 10.67mm). Four
pressures over an 8x range, `resolution=64`, `symmetric_split="z"`:

| kPa | 0.15 | 0.30 | 0.60 | 1.20 |
|---|---|---|---|---|
| peak (mm) | 0.7446 | 1.3900 | 2.4089 | 3.7475 |
| **S/N** | **129.5** | **112.3** | **72.3** | **40.4** |
| kappa/kPa | −2.475e-04 | −2.247e-04 | −1.884e-04 | −1.299e-04 |

All converged, all arc-like, no interpenetration warning, deformation only
0.8–3.9% of the finger's length. `plateau_spread = 0.595` — **refused**.

**There is no mesh-scatter floor**, which was the standing worry: `rms`
falls to **0.00029mm** at the lowest pressure and S/N reaches **129**. The
old finger's flat S/N (3.2, 3.2, 2.9) was flat because all three of those
runs sat in the large-deformation regime, not because scatter has a floor.

**And the sublinearity is not the estimator: the deformation itself is
sublinear.** peak/kPa runs 4.96, 4.63, 4.01, 3.12 — a **37% fall** over 8x,
at deformations under 4% of length where proportionality is not optional.

**The solver is not the cause.** A point-loaded cantilever over a **16x**
load range gives peak/N = 82.39, 82.54, 82.47, 82.41, 82.25 — a **0.35%
spread**. XPBD's load response is proportional. So whatever breaks
proportionality is specific to the **pressure boundary condition or the
finger's own geometry**, and that is a much smaller place to look than
"the curl pipeline".

**Next:** a pressurised thick-wall shell, where Lamé gives the closed form,
swept over pressure. Linear there means the pressure BC is sound and the
finger's chambers are the cause; sublinear there means the BC is.

**The pressure boundary condition is proportional. The chambers are the
cause.** A thick-walled sphere exercises the same BC with none of a
PneuNet's chambers, ribs or thin flats, and its cavity seals *exactly* —
**0.0000%** imbalance at every resolution tried — so the confounds are gone.
Lamé gives the closed form.

| kPa | 2.5 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| peak/kPa | 0.06866 | 0.07827 | 0.07319 | 0.07173 | 0.07592 |
| converged | **False** | True | True | True | True |

Over the converged rows — an 8x range — the spread is **8.7%**, against the
finger's **60%**. So after six sessions the search narrows to the finger's
own geometry: the chambers, ribs and thin walls, not the load path.

**The unconverged row is a finding too.** 2.5 kPa is the *smallest* load and
the only one that fails to reach rest, running all 200 steps while 5–40 kPa
settle in about 25. `solve_to_rest`'s tolerance is relative, and at tiny
deflections it never settles. Including that row inflates the spread from
**0.087 to 0.131** — which is precisely what the `converged` gate exists
for, catching a row that would otherwise have degraded a clean result.

**~~Tier 1 over-predicts under pressure~~ — WITHDRAWN, see the correction
below.** This read "peak deflection is 1.94x and 2.00x the Lamé closed
form" and concluded Tier 1 errs on the far side of 1.0 under pressure. Both
numbers came from `SolveResult.max_displacement`, a global maximum over
every node, which on a stair-stepped cavity is one noisy node rather than
the coherent expansion Lamé describes. Measured as mean *radial*
displacement instead, Tier 1 **under**-predicts at 0.09–0.13x. Left in place
rather than deleted, because the way it was wrong is the point.

**Not established, and nearly reported as fact:** whether that ratio
converges under refinement. A first pass gave 1.94, 2.00, 1.66, 2.28, **2.99**
for resolutions 10–24, which reads as a pressure load that *diverges* as the
mesh refines. But that script did not record `converged` — the same omission
a guard was written for two sessions ago — and the giveaway is runtimes of
65s, 1228s and 263s for adjacent resolutions.

The re-run settled the first suspect: resolutions 10 and 12 converge in 25
iterations, and **resolution 16 does not converge at all** —
`converged=False`, `iterations=200`, budget exhausted. Its 1.661 is a
transient. So the apparent divergence is at least partly unconverged solves.
**No claim is made from those three numbers**; re-running 16, 20 and 24 with
a step budget that actually reaches rest is the next step.

**Correction: Tier 1 does not over-predict pressure. It under-predicts, and
its pressure response is not coherent.** The previous entry here claimed
2–4.4x over-prediction. That was measured with
`SolveResult.max_displacement` — a global maximum over every node — and on a
stair-stepped cavity the maximum is one noisy node, not the coherent
expansion a closed form describes.

The right measure is the mean **radial** displacement of the cavity's
boundary nodes, since for a sphere the exact displacement is purely radial.
On a shell with its outer surface fixed, where `u(a) = C1 (a - b^3/a^2)` is
exact (derived and checked against its own `b -> infinity` limit, which
reproduces `p a (1+v)/2E` to ratio 1.00000):

| resolution | 10 | 12 |
|---|---|---|
| Tier 1 radial mean | 0.13x | 0.09x |
| Tier 1 node scatter | 0.039 | 0.043 |
| **Tier 1 non-radial rms** | **0.075** | **0.068** |
| Tier 2 radial mean | **0.82x** | **0.79x** |
| Tier 2 non-radial rms | 0.012 | 0.011 |

Two things are wrong with Tier 1 here and only one is a magnitude. It
under-predicts by **8–11x**; and its node-to-node scatter *exceeds its own
mean*, while most of the motion is **non-radial on a problem where
non-radial displacement is exactly zero**. A single node's displacement from
a Tier 1 pressure solve is not a measurement of anything.

**The direction now agrees with everything else.** A direct bulk test —
uniform pressure on a cube, against `dV/V = p/K` with `K = E/(3(1-2v))` —
has Tier 1 resisting volumetric strain about **13x too strongly** (ratio
0.079, 0.060 at 5 and 10 kPa). Too stiff volumetrically, too stiff in
bending (0.36–0.56x), too stiff under pressure (0.09–0.13x). The
over-prediction claim was the only thing that pointed the other way, and it
was an artefact of the metric.

**Written into the code:** `TIER1_PRESSURE_UNDERPREDICTION = (0.09, 0.13)`
replacing the reversed constant, and a warning that tells a caller to read a
pressure result as an average over many nodes rather than as a single node's
displacement — which is the mistake that produced the wrong claim.

**Still true from last session, and unaffected:** the pressure BC itself is
sound (the sphere is proportional to 8.7% over an 8x range), `outside: True`
on the sphere selector, and the fixed-outer closed form.

**The metric that caused the last correction is the tool's headline number,
and now it defends itself.** `SolveResult.max_displacement` is what the
websocket reports, and `sim.compare.softest`/`stiffest` **rank materials by
it**. So a peak that is one incoherent node quietly becomes a material
ranking — which is not hypothetical, since two sessions of this project's
own pressure conclusions came from exactly that number.

**The discriminator, measured.** For each node, the distance between its
displacement and the mean of its topological neighbours, over the peak
displacement. A smooth field keeps it small; a spike does not:

| case | worst-node deviation |
|---|---|
| cantilever, bending (trusted) | **0.129** |
| cube, pressure, grid-aligned | **0.110** |
| shell, pressure, stair-stepped cavity | **1.061** |

The last exceeds 1.0 — the worst node moves further from its neighbours than
the entire peak displacement. The **median** deviation is nearly identical
across cases (0.022 vs 0.024), so this is not general roughness; it is one
localised spike.

**The middle row is the useful one.** A grid-aligned pressure solve is
perfectly coherent, so the problem is not pressure — last session's warning
implied it was. It is a stair-stepped *curved* boundary. The check therefore
measures the field rather than guessing from the load type.

**Written into the code:** `PEAK_COHERENCE_LIMIT = 0.5`,
`XPBDSolver.peak_coherence()`, a warning on both backends when a solve's
peak is a spike, the value carried on `SolveResult` so it travels, and
`Comparison.softest`/`stiffest` warning that they are ordering materials by
one node each — pointing at `tip_displacement`, which is already a mean over
the loaded region.

**Not done:** nothing changes the ranking automatically. `softest` still
returns the max-displacement winner; it just says when that is one node.
Switching the ranking key to a robust measure would change every existing
comparison, and is recorded here rather than done quietly.

**The incoherent peak has a cause, and it is sliver nodes.** On a
pressurised stair-stepped shell, every one of the eight largest
neighbour-deviations belonged to exactly **2 tetrahedra** against a median of
**16**, and all eight were pressure-loaded. The worst 5% of nodes were
**100% pressure-loaded** against a 16% baseline. The peak-displacement node —
the value `max_displacement` reports and `sim.compare` ranks by — was one of
them.

A node on two tets takes its full share of `P * A * n` with almost no
material to resist it. Tier 2 holds it through a global energy minimisation
and stays coherent on the *same mesh*; Tier 1 projects positions by mass and
flings it. `largest_face_connected_component` does not catch these, because
a sliver node can be perfectly face-connected.

**And it collides with the sealing requirement.** Sweeping resolution on a
48mm PneuNet, two independent mesh-fitness tests:

| res | 22 | 24 | 26 | 28 | 30 | 32 | 34 | 36 | 40 |
|---|---|---|---|---|---|---|---|---|---|
| imbalance | 12.5% | 12.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.8% | 0.8% | 10.0% |
| sliver nodes | **0** | **0** | 9 | 16 | 88 | 105 | 141 | 152 | 27 |

**No resolution satisfies both.** Every setting that seals has slivers; the
only ones without slivers leak. Slivers generally *grow* with refinement,
because a finer staircase has more corners. This is a property of the grid
mesher on a cavity, not a setting to tune around — and it is the sharpest
statement yet of why the pneumatic path has been so hard.

**Note which resolution the curl work used.** `resolution=32` was chosen
because it seals exactly. It carries **105** pressure-loaded sliver nodes,
9.9% of the loaded set.

**Written into the code:** `MIN_LOADED_VALENCE = 4`,
`XPBDSolver.underconstrained_loaded_nodes(selector)` — callable before a
solve, like `cavity_imbalance` — and a warning that states the conflict
rather than advising a resolution sweep that cannot succeed.

**The removal repair was tried and does not work.** Dropping every tet
touching a node below `MIN_LOADED_VALENCE`, repeatedly, on the pressurised
shell at resolution 12:

| | slivers | min valence | imbalance | volume | **peak coherence** |
|---|---|---|---|---|---|
| as meshed | 12 | 2 | 0.0000% | 9139.9 | 1.061 |
| pruned (−192 tets) | **0** | **6** | 0.0000% | 8694.1 | **0.822** |

It does exactly what it claims — the slivers go, the seal survives — and the
peak is **still incoherent** against a limit of 0.5, at the cost of **4.9% of
the part's volume**. Pruning harder costs more volume and there is always a
worst node.

**Why it was never going to be enough.** Valence is the best single
predictor of a node's deviation but only at **r = −0.689** over the loaded
set, so it explains under half the variance. The natural next guess — that
what matters is tributary area over supporting mass — is **not better**, at
r = +0.671. So there is no clean node-level criterion to prune on.

**So the remaining route is the other one:** pneumatic work belongs on
Tier 2, which is coherent (non-radial rms 15% of signal) and lands at
0.79–0.82x of the closed form on the very meshes where Tier 1 gives 0.09–
0.13x incoherently. Tier 1 stays useful for ranking and preview, which is
what its warning now says.

**Not attempted:** merging sliver nodes into their neighbours rather than
deleting their tets, which would preserve volume. Given that valence
explains under half the variance, it is unlikely to fix coherence either,
and it is recorded rather than tried.

**A solver was editing the mesh it was given, and Tier 2's answer depended
on it.** The Kuhn split emits **exactly half** its tets inverted — 4346 of
8688 on a PneuNet at resolution 26 — which the project knew and had pinned
with a test. What it did not know is what fixed them:
`XPBDSolver.__init__` reordered them **in place on the caller's mesh**.

Tier 2 has no such fix. So `solve_static` of a fresh mesh ran with half its
elements inverted, and the same call after any Tier 1 solver had been
constructed ran on a corrected one:

| Tier 2, same part, 40 kPa | peak | iterations | converged |
|---|---|---|---|
| fresh mesh | **40.2179 mm** | 34 | True |
| after an `XPBDSolver` existed | **1.6942 mm** | 11 | True |

A 24x swing with no error, no warning, and `converged=True` on both. It was
found by chasing an inconsistency between two runs that should have matched.

**Fixed at the source.** `tetrahedralize` now calls `orient_positively`
before returning, and `XPBDSolver` corrects onto a copy instead of the
caller's array. Verified:

* fresh meshes now carry **0** inverted tets;
* Tier 2 is **probe-independent** — 1.6942 either way;
* the raw surface integral works: `enclosed_volume(surface_faces(...))` on a
  20mm box goes from **~0 to 8907.70**, because half the triangles were
  wound inward for the same reason;
* `oriented_surface_faces` is now a **no-op** on these meshes, returning the
  same triangles with the same winding — it stays for hand-built meshes;
* `cavity_volume` is unchanged at 886.6 against an exact 904.8.

**And it improves Tier 2's proportionality**, which is what the pneumatic
work needs. Peak per kPa across an 8x range: 0.03587, 0.03725, 0.03936,
0.04236 — a **16.8% spread**, against Tier 1's 60%.

**What this invalidates.** Any Tier 2 result in this log computed without an
`XPBDSolver` having touched the mesh first was solved on a half-inverted
mesh. That includes this session's `symmetric_split` battery, whose 16–82mm
peaks were nonsense. Session 61's fixed-outer shell numbers (Tier 2 at
0.79–0.82x of the closed form) **stand**, because that script built a probe
before solving.

**Two tests changed rather than added:** the two that pinned the old
behaviour — "the mesher produces exactly half its tets inverted" and
"unoriented faces cancel instead of summing" — now assert the corrected
state while keeping the history in their docstrings.

**The curl battery, run on Tier 2 with valid meshes — and the answer is
that the finger curls, but not proportionally.** Resolution 30,
`symmetric_split="z"`, sealed to 0.0000%, 9 solves in about two minutes:

| gate | result |
|---|---|
| cavity imbalance | **0.0000%** at every pressure |
| symmetric control (exact 0) | **−1.49887e-11** — machine zero |
| flip-pair common mode | **exactly 0.0000** at every pressure |
| converged | True everywhere |
| arc fit S/N | 13.01, 10.94, 8.14 at 5/10/20 kPa; 4.81 at 40 |
| **plateau_spread** | **0.5562** (bound 0.15) |

Every artifact check passes. `kappa/kPa` runs −1.607e-05, −1.400e-05,
−1.138e-05, −9.047e-06: a **44% fall** across an 8x range.

**And the non-proportionality is real, not numerical.** A hyperelastic solid
under pressure has one dimensionless group, `P/E`, so two solves at the same
ratio must agree. They do, to every printed digit:

| E (Pa) | kPa | P/E | peak mm | kappa |
|---|---|---|---|---|
| 3.0e5 | 10 | 3.333e-02 | 0.4541 | −1.3995e-04 |
| 6.0e5 | 20 | 3.333e-02 | 0.4541 | −1.3995e-04 |
| 1.5e5 | 5 | 3.333e-02 | 0.4541 | −1.3995e-04 |

A conditioning or meshing artifact would not survive an 8x change of modulus
untouched. So the curl coefficient genuinely varies with pressure — the
deformation shifts from bending toward ballooning as the chambers inflate.

**So the plateau gate was conflating two different things.** It was built to
catch artifacts, and a genuinely nonlinear actuator fails it forever.
`CurlReport.measurable_at_this_load` now separates them: with a **clean
control** and a converged, arc-like fit, a failing plateau reports
`"+X deg sweep AT THIS LOAD ... real but NOT proportional"` instead of
`"NOT MEASURABLE"`. Without a control it still refuses, because the claim
"the nonlinearity is the actuator's" rests on artifact evidence and a
control that was never run supplies none.

**The measured answer for this finger:** −0.22, −0.39, −0.63 degrees of
sweep at 5, 10 and 20 kPa, debiased by the flip pair, on a machine-zero
floor. It is **not** a coefficient: at 40 kPa the arc fit drops to S/N 4.81
and the number should not be quoted at all.

**The hand-tuned cavity box was deciding which designs could be evaluated
at all.** Screening seven PneuNet geometries for one that sweeps usefully,
with the selector box's padding swept from 0 to 2mm and resolution from 20
to 36, only **two of seven** had any combination that both sealed the cavity
and allowed a symmetric split.

One of the five failures was the **baseline finger measured successfully the
session before** — because that box happened to be *asymmetric* in z, 2.5mm
below the cavity and 0.5mm above, which no symmetric sweep reproduces. A
parameter that arbitrary should not sit between a design and its answer.

**Fixed by taking the cavity from mesh topology.**
`tetmesh.cavity_node_indices` returns the nodes of `cavity_surface_faces`,
and `Selector("indices", ...)` applies them. The set is exactly the cavity
wall, so its area vectors cancel by construction — `cavity_imbalance` is
**0.000000% at every resolution tried, with nothing tuned**. Empty for a
solid part, which is an answer rather than an error.

**The same screen, re-run:**

| | box selector | topological |
|---|---|---|
| evaluable candidates | **2 of 7** | **6 of 7** |
| resolutions needed | 28–34 | **20–22** |
| imbalance | 0.0000% | 0.000000% |

Cheaper as well as more permissive, because the seal no longer has to be
bought with refinement.

**And the guard it removes does not hide another.** A topological selector
seals whatever cavity the mesh contains, including one the mesh has partly
swallowed — so the meshed cavity volume was checked against the design's:
**1.08x at resolution 14 and 1.01x at 16**, so the chambers survive even a
very coarse mesh here.

**Index selections carry their node count and refuse a mesh they were not
built for**, because silently selecting the wrong nodes is the class of
failure this project keeps finding.

**Not done:** the design search itself. Six candidates are now evaluable at
~2 minutes each and none has been solved; the screen only established that
they *can* be. `"long"` (72mm, 7 chambers) still finds no even-z resolution
in the range swept.

**The design search ran, and it found a real 3x improvement it cannot rank
internally.** Six candidates, solved on Tier 2 at 20 kPa with the
topological cavity selector and `symmetric_split`, every gate read:

| candidate | vol/design | S/N | sweep | verdict |
|---|---|---|---|---|
| baseline | 0.82 | 9.69 | −0.46° | passes |
| tall cavity | 1.04 | **6.00** | −1.29° | **refused: S/N** |
| thin wall | 0.95 | 12.67 | −1.40° | passes |
| many chambers | 1.07 | 17.23 | −1.23° | passes |
| long+tall | **0.75** | 13.40 | −0.92° | **refused: mesh swallowed a quarter of the cavity** |
| deep base | 1.12 | 19.67 | −1.90° | passes |

Two candidates were refused by gates built in earlier sessions, which is
what they are for. The cavity-volume check caught `long+tall` at 0.75 —
sealed to 0.000000% while a quarter of the chambers had closed up.

**Then the ranking was tested against a second discretisation, and did not
survive.** Each survivor solved at a second valid resolution:

| candidate | sweeps | spread |
|---|---|---|
| thin wall | −1.40, −1.47 | **5%** |
| many chambers | −1.23, −1.12 | **9%** |
| deep base | −1.90, −1.53 | **21%** |

The apparent winner is the **least reproducible** candidate. At the coarse
resolution deep base led thin wall by 36%; at the finer one they read −1.53
and −1.47, a **4% gap against a 21% spread**. Ordering them is not
supportable.

**What does survive:** every improved design beats the baseline's −0.46° by
**140–300%**, far outside any spread measured. So the search found a real
factor of three and cannot say which of its three winners is best.

**Written into the code:** `discretisation_spread` (the analogue of
`plateau_spread` for meshes rather than loads, returning `inf` on a sign
change), `MAX_DESIGN_SPREAD = 0.15`, and `designs_are_distinguishable`,
which refuses to order two designs whose gap is inside the noise.

**And the answer to Phase 1's question is still no.** The best geometry here
sweeps **1.5–1.9 degrees at 20 kPa** where a useful PneuNet sweeps ninety.
Every candidate tried is a variation on one library part; the shortfall is
two orders of magnitude and will not close by tuning wall thicknesses.

**The bellows was the "fundamentally different actuator", and it runs into
the same wall — literally.** `library.bellows` claimed in its docstring that
grooves "make a bellows extend far more readily than it bulges". That had
never been measured. Hollowed to a 3.5mm bore in an 8mm tube, 20 kPa on
Tier 2, topological cavity selector, axial extension over peak radial bulge:

| groove_radius | 1.0 | 1.5 | 2.5 | 3.5 | 4.0 |
|---|---|---|---|---|---|
| root wall | 3.5mm | 3.0mm | 2.0mm | 1.0mm | 0.5mm |
| **extension/bulge** | 0.46 | 0.52 | **0.64** | — | — |

**The claim is directionally right and quantitatively false.** The effect is
real and monotonic — thinning the root from 3.5mm to 2.0mm takes the ratio
from 0.46 to 0.64 — but it never reaches parity. A plain tube of the same
wall measures **0.43**, so a shallow bellows is barely distinguishable from
no bellows: 0.52 against 0.43 is a 17% gap against a 14% discretisation
spread, marginal by this project's own `designs_are_distinguishable`. **Both
shapes bulge about twice as much as they extend.**

**The dashes are the finding.** A real bellows works because its groove
nearly severs the wall. At a 1.0mm root the stair-stepped grid punches
through it, the cavity vents, and `cavity_node_indices` returns nothing at
all. *The regime where the mechanism becomes useful is the regime this
mesher cannot represent* — the same wall-resolution limit that caps the
PneuNet, that made sealing and sliver-freedom irreconcilable, and that no
amount of refinement fixes because refining a staircase adds corners.

That is now the single named cause behind every pneumatic ceiling in this
log, rather than four separate ones.

**Written into the code:** `bellows` refuses a `groove_radius` that reaches
the axis — it would sever the tube into rings, and only `count` was
validated before — and its docstring carries the measured table instead of
the claim.

**Not done:** a mesher that can resolve a thin wall. Conforming tetgen meshes
exist in this codebase (`conforming_tetmesh`) and Tier 2 already accepts
them; whether they seal a deeply grooved bellows is untested and is the
obvious next probe.

**The wall-resolution ceiling is liftable: a conforming mesh seals what the
grid vents.** The deeply grooved bellows whose 1.0mm root the background
grid punches straight through:

| mesher | root wall | tets | cavity nodes | vol/design |
|---|---|---|---|---|
| grid, res 22 | 1.0mm | 3476 | **0** | **0.00** |
| conforming, sr 40 | 1.0mm | 31895 | 5172 | **0.99** |
| conforming, sr 64 | 1.0mm | 213388 | 94051 | **1.00** |

So the single named cause behind every pneumatic ceiling in this log is a
**Tier 1 meshing limit**, not a physical one, and Tier 2 already accepts
conforming meshes. That is the first route out of the pneumatic dead end
that has been demonstrated rather than proposed.

**`conforming_tetmesh` is brittle about it.** The same part meshes at
`surface_resolution` 40 and 64 and raises `RuntimeError: The input surface
mesh contain self-intersections` at 48 and 72. A caller cannot predict which
resolutions work, so treat a failure as "try another" rather than "this part
cannot be meshed".

**And a second unguarded degeneracy in `bellows`, found while attributing
the first.** A groove of minor radius `g` spans `2g` axially, so once that
exceeds `length/count` the grooves merge into one continuous cut and the
part is a plain thin tube. Measured on a 30mm tube of radius 8 with 5
grooves (6mm spacing), the largest outer radius still present:

| groove_radius | 1.0 | 1.5 | 2.5 | 3.0 | 3.5 | 4.0 |
|---|---|---|---|---|---|---|
| 2 x radius | 2.0 | 3.0 | 5.0 | 6.0 | 7.0 | 8.0 |
| outer radius | 7.99 | 7.99 | **7.99** | 7.57 | **6.14** | **5.30** |

**Last session's deep-groove rows were past this limit**, so their failure
was attributed entirely to the mesher when they were also a degenerate
shape. Both the docstring table and this entry now say so. `bellows` refuses
a merging groove, with the measured collapse in the message.

**Correction to "Tier 2 already accepts conforming meshes": it accepts them
and then stalls on them.** Re-measuring the bellows at legal deep grooves
(count 3, spacing 10mm, roots down to 0.5mm) produced a full table of
extension/bulge numbers — every one with **`converged=False`**. They are
transients and nothing is claimed from them.

It is not an iteration budget. The solve stops at **60 iterations whether
`max_iterations` is 400 or 2000**, at a residual force norm of **11.76 N**
against ~1e-07 on a grid mesh of the same part.

**The cause is element quality, and the two meshers differ in the tail
rather than the average:**

| mesh | tets | min q | 1st pct | median | q < 0.01 |
|---|---|---|---|---|---|
| grid | 4808 | 0.6568 | 0.6568 | 0.6568 | **0** |
| conforming | 48418 | **9.0e-04** | 0.0344 | 0.6059 | **141** |

The grid's elements are near-identical (0.6568–0.6582, a 0.21% spread from
non-cubic cells). tetgen's *median* is comparable and its tail is not —
tetgen bounds the radius-edge ratio, which does not exclude slivers, a
documented limitation of Delaunay refinement rather than a setting missed.

**So the ceiling has two halves and only one lifts.** A conforming mesh
seals a root the grid vents, at 0.99–1.00 of design volume. It cannot yet be
solved.

**Written into the code:** `tetmesh.tet_quality` (verified against a closed
form — a regular tetrahedron measures 1.0), `MIN_TET_QUALITY = 0.01`, and a
warning from `conforming_tetmesh` naming the sliver count and worst quality
*at mesh time*, before an expensive solve, and telling the caller to read
`Tier2Result.converged`.

**The slivers come from the surface, and tetgen cannot fix them.** Three
measurements locate the fault rather than guessing at it:

* **They sit on the boundary.** The 141 worst elements average **3.33 of 4**
  nodes on the surface against 2.14 for the mesh as a whole; 56 have all
  four.
* **tetgen's optimiser cannot move them.** Exposing `opt_iterations` and
  `optmaxdihedral` and sweeping them from (3, 177) to (50, 150) took the
  sliver count only from **141 to 116** and left the **worst element
  unchanged at 9.01e-04 in every configuration**. A surface vertex defines
  the geometry, so it does not get moved.
* **The surface itself is slivered:**

| boundary | triangles | min | 1st pct | median | < 0.05 |
|---|---|---|---|---|---|
| marching cubes + tetgen | 18466 | **7.0e-03** | 0.0717 | 0.8152 | **117** |
| background grid | 3404 | **0.8150** | 0.8146 | 0.8660 | **0** |

The grid's boundary is stair steps, so every triangle is half a square and
none is degenerate — the property that makes it useless for thin walls is
the same one that makes its elements uniformly well shaped.

**So the fix belongs in the surface mesh**, not the volume mesher and not
the solver, and the two earlier candidates (tetgen's optimiser, a
trust-region minimiser) were both aimed at the wrong layer. Chasing the
minimiser would have been wasted work.

**Written into the code:** `tetmesh.triangle_quality` (anchored on a closed
form — an equilateral triangle measures 1.0), `opt_iterations` and
`optmaxdihedral` exposed on `conforming_tetmesh` with their measured
ineffectiveness recorded, and the sliver warning now names the surface as
the origin with its own triangle count when that is where the fault is.

**Decimation was the wrong suspect, and the stall is fixed anyway.**
Quadric decimation minimises geometric error with no quality bound, so it
looked like the source of the sliver triangles. It is the opposite —
**marching cubes** emits them, and decimation removes them monotonically:

| stage | faces | min | 1st pct | median | < 0.05 |
|---|---|---|---|---|---|
| marching cubes (raw) | 20168 | 1.5e-02 | 0.0361 | 0.8145 | **282** |
| decimated to 4800 | 4800 | 1.7e-02 | 0.0682 | 0.7674 | 17 |
| decimated to 3000 | 3000 | 2.1e-02 | 0.0702 | 0.7848 | 7 |
| decimated to 1200 | 1200 | 5.2e-02 | 0.0768 | 0.7398 | **0** |

Every stage stays watertight. So the lever is **`target_elements`**, and it
takes Tier 2 from stalled to converged:

| target_elements | tets | surf < 0.05 | vol/design | converged | residual |
|---|---|---|---|---|---|
| 8000 | 48418 | 117 | 1.00 | **False** | 1.18e+01 |
| 3000 | 12989 | 25 | 0.99 | **True** | 5.32e-07 |
| 1500 | 7127 | 7 | 0.99 | **True** | 6.18e-07 |
| 800 | 3840 | — | — | cavity vented |

There is a floor: at 800 the cavity vents. And note the bulk sliver count
barely moves (141 → 53 → 50) while the *surface* count tracks convergence
(117 → 25 → 7), which is consistent with the boundary being where they are
pinned.

**Converging is not the same as agreeing, and the two converged meshes only
half agree:**

| | 7127 tets | 12989 tets | spread |
|---|---|---|---|
| tip extension (a mean over the end face) | 1.6130 | 1.5395 | **4.6%** |
| `max_displacement` (one node) | 4.4378 | 1.8079 | **59.3%** |

The same lesson as sessions 62–64, now confirmed on Tier 2 conforming
meshes rather than Tier 1 grids: **an averaged quantity is mesh-convergent
and the global peak is not.**

**Written into the code:** the sliver warning now names `target_elements` as
the lever with these numbers, replacing advice about `surface_resolution`
that had never been tested.

**The three candidate causes cannot be separated, and that is the answer.**
Holding `target_elements` at 3000 and varying `surface_resolution`:

| sr | tets | surf < 0.05 | tet < 0.01 | converged | residual | tip ext |
|---|---|---|---|---|---|---|
| 40 | 12989 | 25 | 53 | True | 5.32e-07 | 1.5395 |
| 56 | 17159 | 26 | 54 | True | 7.18e-07 | 1.5147 |
| 72 | 25292 | 30 | 89 | **False** | **1.81e+01** | 0.0505 |

Surface sliver count, tet sliver count and element count all rise together
and all split the stall at the same place, because surface fineness drives
every one of them — `target_elements` reaches tetgen only through
decimation and cannot overrule its refinement. There is no knob that moves
one without the others, so the question as posed has no experiment.

**What the sweep does establish is convergence.** `sr` 40 and 56 are
different surfaces and different meshes, and their tip extensions agree to
**1.6%** (1.5395 against 1.5147) — mesh convergence on an averaged quantity,
which is the thing that was missing.

**And it turned up a silent no-op.** At `surface_resolution=32` the mesh lost
the chamber, and `cavity_node_indices` returned **4 nodes enclosing 5.5e-09
mm^3** against a design volume of 924. Four is not zero, so the
`len(indices) == 0` check waved it through: the pressure load did nothing,
the part did not move, and the solve reported a residual of **4.8e-09** — a
clean number from a solve that did nothing at all.

**Written into the code:** `MIN_CAVITY_VOLUME_FRACTION = 1e-4` and a warning
from `cavity_node_indices` when the cavity it found encloses a negligible
share of the part, telling the caller to check `cavity_volume` against the
designed volume rather than checking that the selection is non-empty.

**The bellows mechanism is real and large, measured at last.** Conforming
mesh, `target_elements=3000`, Tier 2, 20 kPa, `count=3` so grooves stay
legal to 4.9. Mean axial extension of the free end:

| part | plain tube | gr=3.0 | gr=4.0 |
|---|---|---|---|
| root wall | 4.5mm | 1.5mm | **0.5mm** |
| extension (mean) | 0.1153 | 0.4495 | **1.5395** |

**A deeply grooved bellows extends 13x a plain tube of the same wall**, and
it is mesh-convergent: two different surfaces give 1.5395 and 1.5147, a
**1.6%** spread. Extension is also near-proportional in load — 1.5395 at
20 kPa against 0.7020 at 10 kPa, a factor of 2.19.

**The extension-over-bulge ratio is still not quotable, and the reason is a
metric of mine rather than the physics.** Across those same two meshes:

| quantity | sr 40 | sr 56 | spread |
|---|---|---|---|
| extension (mean) | 1.5395 | 1.5147 | **1.6%** |
| bulge (mean) | 0.2696 | 0.1341 | **67.1%** |
| ratio | 5.71 | 11.29 | **65.6%** |

The ratio tracks the bad half. ~~Bulge selected outer-surface nodes by
`radius > radius.max() - 1.0` — a **max-based threshold**, so a different
mesh puts a different population inside the shell.~~ **That attribution was
wrong and is corrected in 1.17 below.**

So earlier sessions' "both bulge about twice as much as they extend" rested
on a bulge metric that moves 67% with the mesh, and the corrected picture is
that **extension is the measurable half**.

**Written into the code:** `curvature.ratio_is_trustworthy`, which checks
`discretisation_spread` on *both* components rather than on the ratio, and
the measured deep-groove extension table now heads the `bellows` docstring.

### 1.17 The bulge spread is the thin wall, not the node selection — *cause corrected*

1.16 blamed the max-based node threshold and proposed selecting by the
analytic radius instead. Measured on the same gr=4.0 bellows, that repair
does nothing:

| selection | sr 40 | sr 56 | spread |
|---|---|---|---|
| `radius > radius.max() - 1.0` | 0.2696 | 0.1341 | 67.1% |
| `radius > R - 1.0` (design) | 0.2685 | 0.1344 | **66.6%** |

The two meshes' realised maxima are 8.0570 and 8.0616 — the shell had barely
moved, so the selection was never what varied.

**The real cause is that the two halves are different kinds of quantity.**
Extension is integrated along the whole tube; bulge is local wall
deformation at the thinnest feature, and thin features converge slowly.
Against groove-root thickness, at the same two resolutions:

| root wall | extension spread | bulge spread |
|---|---|---|
| 1.5 mm (gr=3.0) | 4.3% | **23.2%** |
| 0.5 mm (gr=4.0) | 1.6% | **66.6%** |

Both extension figures pass `MAX_DESIGN_SPREAD`; both bulge figures fail it,
and the failure roughly triples as the root thins by 3×.

**Written into the code:** the false cause is removed from
`ratio_is_trustworthy` and the `bellows` docstring and replaced with this
table, and a test pins it. `ratio_is_trustworthy` itself is unchanged — it
was right for the wrong reason, and checking each half separately is exactly
what this measurement says is necessary.

**Not done:** there is no metric fix, so a quotable extension/bulge ratio at
a 0.5mm root needs a mesh fine enough to converge the *local* quantity —
finer than the one that converges extension, and unbudgeted here. Nothing is
claimed about extension over bulge.


### 1.18 An asymmetric bellows bends, and three of the four checks could not tell — *measured*

Phase 1's blocked item was the curl: the grid-meshed finger sweeps 4.2 deg at
40 kPa where a real PneuNet sweeps 90+, and the recorded next lever was
geometry. 1.16 measured the geometry that works — a 0.5mm groove root extends
**13x** a plain tube — but symmetrically, so it only lengthens. Filling the
grooves on one side with a spine should make it bend.

**It does.** The spine is a segment of the original cylinder (`x > 3.0`), so
only the hoop material differs; verified from the field alone, before any
solve, the spined part has a **4.50mm** wall on +x and a **0.48mm** groove
root on -x, while the control is 0.48/0.48 on both sides and so has no
bending cause at all.

Bending is read as the **differential tip extension** — mean `u_z` over each
side of the tip, differenced, over the lever arm — because extension is the
quantity 1.16 showed converges. Tier 2, conforming mesh, 20 kPa:

| check | result | |
|---|---|---|
| magnitude | **+6.124 deg** over a 30mm tube | sr56, converged |
| mirror | +6.124 against **-5.29** | matched sr56, spread **13.6%** |
| mesh | -5.620 (sr40) against -5.29 (sr56) | spread **6.0%** |
| control | symmetric tube reads +0.036 (sr40), -0.261 (sr56) | leak **0.64%** and **4.26%** |
| load | `0.5326 * p ** 0.832` over 1-20 kPa | residual **5.4%** |

**The metric choice was the whole problem, and no single check found it.**
Tip mean *lateral* displacement is the obvious way to read bending. Against
the differential metric, on converged rows only:

| check | tip lateral | differential extension | better |
|---|---|---|---|
| mesh spread (sr40/56) | 1.9% | 6.0% | lateral |
| mirror (matched sr56) | 6.6% | 13.6% | lateral |
| control leak, sr40 | **30.0%** | 0.64% | differential |
| control leak, sr56 | 2.0% | 4.26% | lateral |
| `load_independent_fraction` | **+0.340** | +0.152 | differential |

The lateral metric wins three rows of five, and on sr56 alone its control
passes at 2.0%. What condemns it is that its floor is not *stable* — the leak
moves 15x between two valid resolutions, where the differential metric's
moves 6.7x and passes at both. **A single control run would have shipped the
wrong metric**; the control has to be run at every resolution the signal is
quoted at. The mirror test ranks the two backwards, because a mesh-driven
sideways drift reverses when the part does exactly as physics would.

**And a stalled solve passes both load tests.** The same part and pressures
on a mesh whose solve stalled against one that converged:

| solves | 20 kPa | 10 kPa | `plateau_spread` | `load_independent_fraction` |
|---|---|---|---|---|
| stalled | 3.081 | 1.540 | **0.032%** | **+0.000** |
| converged | 6.124 | 3.700 | 18.870% | +0.208 |

The worthless pair scores near-perfect on both gates at once. Proportionality
is a property of how the load enters the equations, not of whether they were
solved.

**The response is sub-linear, and that is physics rather than an artifact.**
`plateau_spread` fails at 48.1% while `load_independent_fraction` passes at
0.075, and both are right. The low-pressure end separates them: an offset
model (`0.2921 p + 0.4704`) predicts 0.763 deg at 1 kPa where **0.508** was
measured, and halving 2 kPa to 1 kPa dropped the response by **1.91** where
that offset allows at most 1.38 and a power law predicts 1.78.

**Written into the code:** `curvature.converged_only`, which filters a load
sweep and warns naming the dropped loads; `curvature.control_leak` and
`clears_control`, applying the existing `MIN_FLOOR_RATIO` to any directional
response; and `curvature.load_exponent`, returning a `PowerLaw` that
distinguishes sub-linear physics from a load-independent artifact.

**Where this leaves the gripper question.** Curvature, which is the
length-independent figure: **0.204 deg/mm** at 20 kPa, against the grid
finger's 0.0875 deg/mm at 40 kPa. Extrapolating this actuator to 40 kPa on
its measured exponent gives 0.387 deg/mm, about **4.4x** the finger. Real,
and still roughly an order of magnitude short of a 90 deg sweep — at this
curvature that needs ~230mm of actuator at 40 kPa.

**A caution about this session's own first pass.** Run 1 reported the lateral
metric as obviously dead — 92.5% mesh spread, a control at 367% of signal —
and every one of those figures came from rows whose solve had **stalled**,
compared against converged ones. The `converged` flag was printed into the
table and not read. On converged data the comparison is the close-run thing
above. Nothing in run 1 survived.

**Not done:** `surface_resolution` 40 and 64 both stall on the spined part
(46077 and more tets), so the mesh check rests on the mirrored part, which
converged at both 40 and 56. The sub-linear exponent is measured on one
geometry only and nothing is claimed about how it varies. No design sweep of
spine angle, groove count or depth has been run.


### 1.19 Spine width: the bend rises to the edge of what will mesh — *partly measured*

1.18 measured one asymmetric bellows and left the design unswept. The spine is
`intersect(tube, x > s)`, an arc of the original cylinder; `s` maps to a spine
arc of `2*acos(s/R)`, verified from the field alone against the analytic
prediction (158/136/112/83/52 deg predicted, 150/130/110/80/50 measured at 5
deg sampling).

Five designs at 20 kPa, sr56. **Two of the five stalled and are excluded.**

| spine arc | ext +x (spine) | ext -x (grooved) | contrast | bend | control leak |
|---|---|---|---|---|---|
| 158 deg | — | — | — | *stalled* | — |
| 136 deg | 0.2929 | 1.2651 | **4.3x** | **6.124 deg** | 4.26% |
| 112 deg | 0.3421 | 1.2511 | 3.7x | 5.132 deg | 5.08% |
| 83 deg | — | — | — | *stalled* | — |
| 52 deg | 1.0261 | 1.4057 | 1.37x | 2.110 deg | 12.35% |

~~All three converged designs are pairwise distinguishable against the 15%
design spread. **The bend rises monotonically with spine arc across the whole
measurable range**~~ — **the 136 vs 112 deg half of that is falsified in 1.21
below; the order reverses when `target_elements` changes.** The 112 vs 52 deg
gap (58.9%) stands. The control leak climbs to 12.35% against its 12.5% bound
as the part approaches the symmetric bellows, which does hold.

The extension contrast collapsing 4.3x -> 1.37x is real but must not be read
purely as the spine losing stiffness: the `+x` tip set is the geometric region
`x > 2`, so at a 52 deg spine arc most of that set is grooved material rather
than spine. The rise from 0.29 to 1.03 mixes a less-supported spine with a
changed set composition, and the two were not separated.

**The optimum was not found.** Bending must return to zero at both ends — a
spine wrapping the whole tube grooves nothing — so a maximum exists above 136
deg, and the 158 deg design is exactly the one that stalled. The best
measured design is the widest that will solve, which is a mesher limit
reported as a design answer if it is not said plainly.

### 1.20 No pre-solve mesh statistic predicts a Tier 2 stall — *four candidates refuted*

Sweeping spine width holds `surface_resolution` fixed and varies the design,
which for the first time separates statistics that had only ever been moved
together. Eleven meshes with `converged` known — the five above and six from
1.18 — and every candidate has a direct counter-example:

| predictor | counter-example |
|---|---|
| total slivers (`q < 0.01`) | 123 converged, 85 stalled |
| deep slivers (`q < 1e-03`) | 18 converged, 4 stalled |
| element count | 26431 conv, 33488 stall, 35897 conv |
| worst boundary triangle | 4.06e-03 conv, 4.43e-03 stalled |

The worst-triangle statistic separated the five sweep designs perfectly at a
5e-03 threshold, which is why it was tested against the six held-out meshes
from 1.18 rather than believed: it scored **4/6**, exactly what predicting
"converged" for everything scores. With five points and two stalls a spurious
perfect split has probability 1/10, and this was one.

Session 72 established the sliver/stall link by sweeping `surface_resolution`,
which moves sliver count, element count and surface fineness together. That
experiment supports the **within-part lever** — one part remeshed at
`target_elements` 8000 stalled where 3000 and 1500 converged — and does not
support using any of these counts to predict whether a given mesh will solve.

**Written into the code:** `conforming_tetmesh`'s sliver warning now says the
count is not a prediction and must not be used as a go/no-go gate, carries the
four counter-examples, and separates the supported within-part lever from the
unsupported cross-design inference.

**Not done:** nothing predicts the stall, so a design sweep still costs a full
solve per candidate to discover that a candidate cannot be measured. The two
stalled spine widths remain unmeasured, and one of them is where the optimum
is expected.


### 1.21 `target_elements` is not a free knob, and it reversed a design ranking — *measured*

1.19 left the wide-spine optimum unmeasurable because those designs stall. The
one un-stall lever with controlled evidence is `target_elements` (session 76:
one part remeshed, 8000 stalled where 3000 and 1500 converged), so the sweep
was repeated at te=1500 with the two already-measured designs kept in as an
overlap check.

**The lever does not un-stall anything here.** All three wide designs stall at
te=1500 as well — 202 deg at 31133 tets, 180 deg at 27236, 158 deg at 24379 —
and te=800 vents the cavity, so the lever is exhausted. Lowering
`target_elements` targets the *decimated surface*; tetgen then refines from
it, so the element count barely moved.

**And the lever is not free.** On the overlap designs:

| design | te=3000 | te=1500 | spread |
|---|---|---|---|
| 136 deg arc | 6.124 | 5.142 | **17.4%** |
| 112 deg arc | 5.132 | 5.438 | 5.8% |

One design moves 17.4% on `target_elements` alone — more than the entire 15%
`MAX_DESIGN_SPREAD`, which was calibrated across mesh *resolutions* and never
across this lever.

**So 1.19's ranking is falsified.** At te=3000 the 136 deg design led the 112
deg one by 16.2% and `designs_are_distinguishable` said yes. At te=1500 the
order **reverses** and the gap is 5.4%:

| target_elements | 136 deg | 112 deg | verdict |
|---|---|---|---|
| 3000 | 6.124 | 5.132 | distinguishable — *reported as a design result* |
| 1500 | 5.142 | 5.438 | not distinguishable, and reversed |

The 16% gap that looked like a design effect is the same size as what a mesh
setting does to a single design. The 112 vs 52 deg gap (58.9%) is unaffected
and still stands, as does the monotone fall toward the symmetric control.

**Written into the code:** `MAX_DESIGN_SPREAD` now records that it was
calibrated on resolution alone and carries the `target_elements` measurement;
`designs_are_distinguishable` carries the worked reversal and states that the
`spread` argument must bound every discretisation choice the comparison spans,
not just the one that was swept.

**Not done:** the wide-spine optimum is still unmeasurable — no lever
un-stalls those designs. The extension-contrast mechanism in 1.19 mixes spine
stiffness with tip-node-set composition and the two have not been separated;
fixed angular sectors that are spine in every design would do it.


### 1.22 The stall *was* the minimiser, and a trust region fixes it — *measured*

By this point the stall had blocked most of the design space. Counting every
design solve across 1.19-1.21 and the groove-depth sweep below, **8 of 14
stalled (57%)**; including 1.18's resolution sweeps, 10 of 21. Session 73
inferred from surface-sliver evidence that "chasing the minimiser would have
been wasted work". That inference was wrong, and only a direct test found it.

Newton-CG uses a line search and exits when its inner CG stops making progress
on an ill-conditioned Hessian — exactly session 72's symptom, stopping after
tens of iterations whatever `max_iterations` says. A trust region restricts
the step instead of giving up. Two bellows differing only in groove depth,
meshed identically at 36076 and 35897 elements:

| method | 1.5mm root | 0.5mm root |
|---|---|---|
| Newton-CG | **stalled**, 0.269 deg | 6.124 deg, 181s |
| trust-ncg | **stalled**, 0.466 deg | **stalled**, 4.096 deg |
| trust-krylov | **1.674 deg**, 1210s | **6.124 deg**, 172s |

Three separate facts. `trust-krylov` converges where the default stalls; it
**reproduces the default's answer to four figures** on the part the default
does solve, which is two methods finding one equilibrium rather than one
method being trusted; and it costs nothing where the default already works
(172s against 181s). It is slow only where the alternative is a wrong answer.

`trust-ncg` is not a substitute — it stalls on both and returns a plausible
4.096 deg where the answer is 6.124. Testing it against a case that already
*worked* is what caught that; a stalling case alone would only have shown "no
help".

**An independent check on the new number.** Session 76 measured axial
extension of *symmetric* bellows at these two depths — different part,
different node set, different session — and the ratio between depths was
3.42x there against 3.66x here, agreeing to **93%**.

**Written into the code:** `solve_static` takes `method`, translating
`tolerance` to `xtol` for Newton-CG and `gtol` for the trust-region methods,
since scipy silently ignores the wrong key and a comparison would then be
between two tolerances rather than two methods. The measured table is in the
docstring. The sliver warning gains the sharpest counter-example yet: 35897
elements converged where 36076 stalled, 0.5% apart, same design family.

**The default is unchanged.** Every solve-based result in this project was
produced under Newton-CG, several checked against closed forms, and switching
silently would move all of them. Making `trust-krylov` the default is the
obvious next step and requires revalidating those closed-form checks first.

### 1.23 Groove depth, the strongest lever — *blocked, then unblocked*

Root wall is `4.5 - gr`, verified from the field alone: 1.99/1.49/0.99/0.48mm
measured against 2.00/1.50/1.00/0.50 predicted, spine wall constant at 4.50,
merge rule satisfied throughout.

Under Newton-CG the sweep was a **null result — 3 of 4 designs stalled**, only
the already-known gr=4.0 surviving. Worth recording what the stalled rows
looked like: gr=2.5 read 0.007 deg and gr=3.5 read 0.025 deg, which
ungated would have read as "shallow grooves barely bend" — a perfectly
plausible physical conclusion drawn from dead solves.

Under `trust-krylov` three of the four solve:

| gr | root wall | bend | |
|---|---|---|---|
| 2.5 | 2.00mm | **0.695 deg** | trust-krylov, 284s |
| 3.0 | 1.50mm | **1.674 deg** | trust-krylov, 1210s |
| 3.5 | 1.00mm | *stalls under both methods* | |
| 4.0 | 0.50mm | **6.124 deg** | either method |

Both gaps clear session 80's measured 17.4% lever spread outright — 58.5% and
72.7% — so the ordering is real, unlike 1.19's spine ranking.

**Depth is by far the stronger lever.** Across its measurable range it spans
**8.8x** (0.695 to 6.124) against spine angle's 2.9x, and it is monotone.

**But it is nearly exhausted.** Root wall is `4.5 - gr`, so gr past about 4.25
breaks into the bore; the best measured design already sits at 0.5mm. Best
curvature is **0.204 deg/mm**, and 90 deg over this 30mm actuator needs 3.0
deg/mm — still **15x** short, with the strongest lever at its geometric limit.

**`trust-krylov` is a partial fix.** It solved 3 of 4 depths against
Newton-CG's 1 of 4, but gr=3.5 stalls under both while sitting between two
depths that solve, so difficulty is not monotone in the design parameter and
1.20's conclusion stands: nothing predicts which parts will solve.

**Not done:** gr=3.5 is unsolved by any available method. The spine-angle
designs that stalled in 1.19 and 1.21 have not been retried under
`trust-krylov`, and the wide-spine optimum may now be reachable for the first
time. Making `trust-krylov` the default needs the closed-form checks
revalidated.


### 1.24 The spine optimum is bracketed, and Phase 1's design question is answered — *measured*

1.23 left the wide-spine designs unmeasurable. `trust-krylov` from 1.22
solves them: **3 of 3 retried spine designs converged** where Newton-CG
stalled, and with 1.23's depths that is 5 of 6 previously-stalled designs
recovered — only gr=3.5 still resists both methods.

Rows mix methods, which is safe for a measured reason rather than an assumed
one: on the 136 deg design the two agree to **0.00%** (6.124 both ways), and
that design was re-solved under `trust-krylov` here as a standing check.
`target_elements` held at 3000 throughout, since 1.21 measured that lever
moving one design 17.4%.

| spine arc | bend | source |
|---|---|---|
| 180 deg | 4.734 | trust-krylov |
| 158 deg | 4.964 | trust-krylov |
| **136 deg** | **6.124** | trust-krylov, = Newton-CG exactly |
| 112 deg | 5.132 | 1.19 Newton-CG |
| 83 deg | 4.086 | trust-krylov |
| 52 deg | 2.110 | 1.19 Newton-CG |

**The maximum is interior**, which is the physical signature demanded up
front: bending must vanish at both ends, since a spine wrapping the tube
grooves nothing and no spine at all is a symmetric bellows that only extends.
136 deg beats 158 deg and 112 deg beats 83 deg, both outside the 17.4% spread;
136 against 112 is inside it, so the peak is **bracketed to 112-158 deg**
rather than located exactly.

**So the design question is answered, and the answer is no.** The `x > 3.0`
spine chosen arbitrarily in 1.18 was already at the optimum. Both axes are now
measured and both are at their limits:

| axis | span across its measurable range | status |
|---|---|---|
| spine arc | 2.9x, interior optimum at 136 deg | **optimised** |
| groove depth | 8.8x, best at a 0.5mm root | **at the geometric limit** |

Best curvature is **0.204 deg/mm**. A 90 deg gripper sweep over this 30mm
actuator needs 3.0 deg/mm — **15x short** — and the pressure response is
sub-linear (`0.5326 * kPa ** 0.832`), so load buys less than proportionally.
Reaching a gripper needs a longer actuator, a different mechanism or a
different material; it is not reachable by tuning these two.

**Written into the code:** `library.asymmetric_bellows`, which builds the part
these four sessions measured by hand, parameterised by spine arc and
defaulting to the measured optimum `BEST_SPINE_ARC = 136`. Verified against
the hand-built geometry: 4.50mm spine wall and 0.48mm groove root, the same
numbers 1.18 measured from the field. Its docstring carries the ceiling above,
so the 15x gap is met at the point of use rather than in a roadmap. It refuses
a groove that breaks into the bore and a spine arc outside `(0, 360)`, both of
which otherwise produce a part that meshes and solves cleanly and means
nothing. `tier2.MINIMISERS` closes the minimiser list, because scipy silently
ignores `hessp` for a gradient-only method — L-BFGS-B was measured 40x short
of the analytic cantilever after 600 iterations.

**Not done:** groove *count* is the one design axis never swept; more grooves
force shallower ones through the merge rule, so it trades against the stronger
lever and is unlikely to close a 15x gap, but that is an expectation and not a
measurement. gr=3.5 remains unsolved by any available method. Making
`trust-krylov` the default still needs the closed-form checks revalidated.


### 1.25 Groove count: the coupling is now encoded, the sweep is not finished

1.24 named groove count the last unswept axis and "the last untested thing
that could change the answer", recording the expectation — more grooves force
shallower ones, so count trades against the stronger lever — explicitly as an
expectation rather than a measurement. This fire tried to measure it and
**mostly could not**.

**What the geometry says, and this part is settled.** Two independent limits
cap the groove and which one binds flips with count: the merge rule
`2*gr < length/count`, and the bore `gr < radius - bore_radius`. On the
measured tube:

| count | 1-3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|
| root wall | 0.10mm | 0.85 | 1.60 | 2.10 | 2.72 |

The bore binds to count 3 and the merge rule takes over at 4. Since depth
spans 8.8x and is the strongest axis, any count above 3 spends most of it.

**What the solver would not give.** The sweep needed three rows and returned
none:

* **count=2 at gr=4.0**, the controlled arm — same depth as count=3, only the
  count differing, and the only row that could test whether bend is linear in
  count — **stalls under all three minimisers**. Newton-CG, trust-ncg and
  trust-krylov returned 1.473, 0.011 and 0.018 deg for the same 33074-element
  mesh. A registered prediction (2/3 of 6.124 = 4.08 deg if each groove
  contributes a fixed increment) is therefore **untested**.
* **count=4** ran past **3000s** under trust-krylov without converging and was
  abandoned; count=5 was never reached.
* **count=6** was deliberately not run: its 2.10mm root is shallower than the
  depth sweep's worst measured point (2.00mm, 0.695 deg), so it was argued out
  rather than measured. Recorded as an omission, not passed over.

So Phase 1's answer is unchanged but for a weaker reason than 1.24 implied: no
count *tested* beats count=3, and counts 2, 4 and 5 remain unmeasured. The
geometric argument that high counts spend the strong lever stands on the table
above; the direct measurement does not exist.

**Written into the code:** `deepest_legal_groove` returns what a given count
allows and names which limit binds; `asymmetric_bellows` warns above
`SHALLOW_ROOT = 1.0mm` with the measured penalty (6.124 deg at 0.50mm against
0.695 at 2.00mm) and names the merge rule or the bore as the cause, warning
rather than refusing because a shallow-grooved actuator is a legitimate part
that simply bends far less than a caller is likely to expect. `solve_static`'s
docstring records that `trust-krylov`'s runtime is unbounded in practice —
172s to beyond 3000s — and that it does not solve everything.

**Not done:** the count sweep. counts 2, 4 and 5 are unmeasured, and the
linearity of bend in count is an open question with a registered prediction
waiting for it. A background run of count=4/5 was still going when this was
written; its log is `scratchpad/count.log`.


### 1.26 The closed forms revalidate under `trust-krylov`, and nothing moved — *measured*

1.22 recorded that making `trust-krylov` the default "requires revalidating
the closed-form checks first". This is that revalidation.

**Running the suite is not the revalidation.** `test_tier2.py` including the
`slow` and `solve` tiers passes under both methods — 39 tests each — but the
cantilever test asserts only `0.55 < tier2/analytic < 1.2`, wide enough for
two minimisers to differ by 2x and both pass. Green tells you almost nothing
here. So the numbers were read directly, same meshes, both methods, against
`FL**3/3EI + FL/kGA`:

| refinement | Newton-CG | trust-krylov | relative | speedup |
|---|---|---|---|---|
| sr32/te500 | 2.336898 | 2.336898 | **1.3e-08** | 2.1x |
| sr40/te1500 | 2.445057 | 2.445057 | **1.2e-09** | 2.4x |

The same equilibrium to eight figures. Analytic is 3.372681mm, so both sit at
0.693 and 0.725 of closed form — linear tets shear-lock and approach from
below, and the minimiser does not change that. Refinement moves the answer
~100x more than the two methods differ from each other.

**And it is faster, which contradicts what 1.25 implied.** The whole
`test_tier2.py` slow+solve suite runs in **468s under trust-krylov against
619s under Newton-CG**, 24% quicker, and the cantilever solves 2.1-2.4x
faster. 1.25 recorded trust-krylov's runtime as "unbounded in practice" from
one part that ran past 3000s; that is true of *hard* parts and false in
general. On parts that solve cleanly it is simply faster.

So the case is: identical numbers, faster everywhere measured, and it solves
parts Newton-CG cannot (5 designs recovered across 1.23-1.24).

**Still not the default**, for one remaining reason: the other six test
modules that call `solve_static` — `test_sim`, `test_fit`,
`test_material_scaling`, `test_modulus_gradient`, `test_ogden_energy`,
`test_convergence_flag` — have not been run under it. A method that agrees on
a cantilever need not agree on a nearly-incompressible pressurised cavity, and
Lame thick-wall lives in `test_sim`. Switching now would be an inference
rather than a result.

**Written into the code:** `solve_static`'s docstring carries the revalidation
table and states precisely what still gates the default, replacing the earlier
"which has not been done".

**Not done:** the remaining six modules. A background comparison was running
when this was written — `scratchpad/rest.log`, with `rest_base.log` and
`rest_kry.log` beside it — and the next fire should read it before starting a
duplicate. It is the last gate on the default.


### 1.27 Phase 1's answer now reaches the caller — *written into the code*

Phase 1 exists to answer whether these fingers close. 1.24 answered it — no,
by an order of magnitude — and the answer lived entirely in this file.
`gripper()` went on building a part that meshes, molds and exports perfectly
well and cannot grip, with nothing at the call site to say so. That is the
failure mode this project names explicitly: a limit that lives only in a
document gets used past anyway.

**The bound is deliberately the generous one.** `BEST_MEASURED_CURVATURE =
0.204 deg/mm` is the asymmetric bellows at its optimum — 6.124 deg over 30mm,
converged, mirror-antisymmetric to 13.6%, control leak 0.6% — and *not* the
`finger_actuator` these fingers are actually built from, which measured 0.0875
deg/mm and was itself flagged unmeasurable at S/N 3.2. A shortfall implied by
the strong number is a floor rather than an estimate:

| finger length | optimistic sweep | short of ~90 deg by |
|---|---|---|
| 30mm | 6.1 deg | 14.7x |
| **60mm (the default)** | **12.2 deg** | **7.3x** |
| 120mm | 24.5 deg | 3.7x |

441mm of finger would sweep 90 deg at 20 kPa.

**Cross-checked against a figure from a different session.** 1.24 quoted
"~230mm at 40 kPa". Session 78's pressure law `0.5326 * kPa ** 0.832` gives
0.386 deg/mm at 40 kPa and so 233mm, against 441mm at 20 kPa here — the same
physics at two pressures, and the sub-linearity is why they are not a factor
of two apart. A test pins that agreement, so the two numbers cannot drift.

**Written into the code:** `gripper()` warns with the shortfall quantified,
naming which actuator the bound came from and that both design axes behind it
are spent. It warns rather than refuses, because the geometry is still worth
building — it molds and exports; it is a shape, not a working gripper. The
warning survives to `Document.compile()`, so the API and UI paths get it too:
`GripperNode` builds lazily, so a library-only guard would have missed exactly
the users least able to know better.

`closing_gripper`'s docstring was checked and needed nothing — it already says
these fingers are load-driven deliberately because Tier 1 cannot resolve the
chamber walls.

**Not done:** `finger_actuator` carries no equivalent bound. Its own measured
curvature is the weaker, untrustworthy one, so stating it would mean quoting a
number this project has already refused — the honest fix is to re-measure that
actuator on a conforming mesh under `trust-krylov`, which is a solve-heavy
item and was not run.


### 1.28 `trust-krylov` is the default, and my own gate was scoped wrong — *done*

1.26 left one gate on the default: the six other modules that call
`solve_static`. The comparison launched for it was still running after three
hours, ~84% through its baseline alone, with the forced half still to come.

**It was measuring the wrong thing.** `test_sim.py` makes **zero**
`solve_static` calls — 59 tests, entirely Tier 1 — and dominated the runtime.
Correctly scoped to the five modules that do call it, the gate runs in **3.5
minutes**. The seven-hour job would have spent almost all of it on tests the
minimiser cannot reach.

That also corrects 1.26's reasoning. It withheld the switch partly because
"Lame thick-wall lives in `test_sim`". It does — and that test uses
`XPBDSolver`, so it was never a gate on a Tier 2 minimiser at all.

**The gate found one real failure**, and it was worth the fright:
`test_a_real_solve_reports_convergence_by_its_residual`, on
`assert stopped.gradient_norm > APPLIED` for a solve truncated at 2
iterations. `assert not stopped.converged` passed, so the flag was right.
Measured on that beam:

| method | maxiter | residual | tip x | of full |
|---|---|---|---|---|
| Newton-CG | 2 | 3.04e-01 | 2.034 | **48.3%** |
| trust-krylov | 2 | 9.38e-03 | 0.340 | **8.1%** |

`trust-krylov` is *further* from the answer and reports a **smaller** residual,
because it takes conservative early steps. The assertion was a Newton-CG-shaped
proxy for "truncated", not a statement about being unconverged, and it inverts
under a trust region. **A small mid-solve gradient norm does not mean
proximity to the solution** — under either method, and neither is monotone in
it.

The flag is unaffected: the bar is `1e-3` of the applied load, mid-solve
residuals sit ~190x above it and converged ones ~1e-8 below, a four-order gap
with no overlap. The test now asserts the two things it meant — residual far
above the convergence bar, and displacement nowhere near the answer — and
passes under both methods.

**So the default is switched.** Full-solve numbers are identical (cantilever
1.3e-08 and 1.2e-09 relative, this beam 6.6e-08), every module that calls
`solve_static` passes, it is 24% faster on the tier2 suite and 2.1-2.4x on the
cantilever, and it solves five designs Newton-CG stalls on.

**What it costs**, recorded in `solve_static`'s docstring: truncated solves are
less far along, and runtime on genuinely hard parts is unbounded — one part
ran past 3000s. Those are parts Newton-CG returns a wrong answer for in ten
seconds, so the trade is a slow right answer against a fast wrong one.

**Not done:** the `converged` flag's four-order separation is measured on two
parts, not characterised. Nothing here revisits the parts that stall under
*every* method — gr=3.5 and the 2-groove design.


### 1.29 `finger_actuator` re-measured: still not measurable, and two real bugs found on the way

1.27 gave `gripper()` a curl bound borrowed from the asymmetric bellows,
because `finger_actuator`'s own number is the S/N-3.2 figure this project
refuses to quote, and named the honest fix: re-measure the finger on a
conforming mesh once `trust-krylov` existed. Done.

**The geometry explains the answer before any solve.** The default finger's
asymmetry is a 2.98mm base against a 2.49mm top wall — **0.49mm**, against the
bellows' 4.50 vs 0.48. Measured from the field alone.

Conforming mesh sr56, 20 kPa, differential tip extension:

| case | strain_limiting_layer | bend | vol/design |
|---|---|---|---|
| symmetric control | 2.5 (= wall) | 0.230 deg | 1.03 |
| default | 3.0 | **0.749 deg** | 0.98 |
| thick base | 6.0 | **1.745 deg** | 0.67 |

**Not measurable.** The symmetric control — a finger with the cavity centred,
verified from the field at 2.49mm on both faces, so it has no bending cause —
reads **30.7%** of the default's signal against a 12.5% bar. Even the
thick-base variant leaks **13.2%** and still fails, if only just.

**The docstring's mechanism claim is supported**, which is worth separating
from the above: `strain_limiting_layer` is documented as "the parameter that
decides whether the finger bends or merely inflates", and doubling it 3.0 ->
6.0 gives 2.3x the bend, monotone. The mechanism is real; the signal is below
the floor.

So **1.27's decision stands, now for a measured reason**: `gripper()` should
keep quoting the bellows' 0.204 deg/mm, because the finger it is built from
still cannot be quoted at all. Best measured finger curvature is 0.0291 deg/mm
at sll=6.0, 7x below the bellows.

**A caveat on the control.** Setting `sll = wall` also enlarges the cavity
(10.0mm against 9.5) and thins the base, and that control extends twice as far
(1.87 against 0.90) — a more compliant part, so its artifact reading may
overstate the floor. A cavity-matched control (`wall = sll = 2.75`, cavity
9.5mm) was run and **stalled**, so the cleaner number does not exist.

### 1.30 Two bugs found by the mirror leg of that battery — *fixed*

**`conforming_tetmesh` could not mesh a warped field.** `mirror` and `bend`
raised `AttributeError: 'numpy.ndarray' object has no attribute 'at'`: the
remaps index with `p.at[...]`, which is JAX-only, and the conforming mesher
samples on a numpy grid where `tetrahedralize` does not. `rotate` and `scale`
survived **by accident** — they compute `p - center` against a `jnp` constant
first and are handed a JAX array for free. Fixed at the two choke points
(`ops._warped`, `transform._remapped`) rather than the two call sites that
happened to fail, since which warp escapes is luck.

**`mirror` is a symmetrise, not a reflection, and had no docstring.** A box
spanning `z in [2, 8]` comes back spanning `[-8, 8]` — both halves — where a
reflection gives `[-8, -2]`. `flip_pair_curl` requires "the solve of the exact
reflection"; built with `mirror` it would receive a *symmetric* part compared
against an asymmetric one, which meshes, solves and returns a plausible
near-zero curl with nothing to catch it.

**Written into the code:** `fields.reflect`, the true flip, which did not
exist; `mirror` documented with the box example and the `flip_pair_curl` trap;
`flip_pair_curl` cross-referenced to say which to use. Reflecting twice is the
identity and mirroring twice is not, which is the invariance that separates
them and is pinned by test. All seven warps now mesh.

**Not done:** the mirror leg of the finger battery was never run — the crash
killed it, and by the time `reflect` existed the fire had spent its budget on
the bugs. The finger's bend has no flip-pair check, only a control.


### 1.31 The finger's flip pair, and three artifact estimates that agree — *closed*

1.30 left the mirror leg of the finger battery unrun: it crashed on
`sc.mirror`, and by the time `fields.reflect` existed the fire was spent. Run
now, it does more than fill a gap — it turns "one metric says no" into three
independent measurements saying the same thing.

**The flip pair is well-posed this time**, checked from the field before
solving. Minimum wall on each face:

| part | top | bottom | asymmetry |
|---|---|---|---|
| base | 2.48 | 2.98 | **+0.50** |
| `reflect(base)` | 2.98 | 2.48 | **-0.50** |
| `mirror(base)` | 2.48 | 2.48 | **0.00** |

`reflect` flips the bending cause; `mirror` annihilates it. Last fire's leg was
ill-posed before it crashed, and the crash was the lucky part.

**The result.** Default +0.749 deg against reflected **-0.141 deg**. Signs
oppose, so a bend exists and reverses with the geometry. Magnitudes do not:
half the difference is **0.445 deg** and half the sum is **0.304 deg**, a
common-mode ratio of **0.68** against `MAX_COMMON_MODE = 0.125`.

**And the cavity-matched control converged this time**, closing 1.29's
caveat. It stalled at sr56; at sr64 it reads **-0.227 deg** against the
original control's +0.230. Nearly identical, so the more-compliant control was
*not* overstating the floor and the 30% leak stands.

**Three unrelated estimates of the artifact:**

| method | artifact | leak |
|---|---|---|
| symmetric control, cavity 10.0mm, sr56 | 0.230 deg | 30.7% |
| symmetric control, cavity matched, sr64 | 0.227 deg | 30.4% |
| symmetric control, cavity matched, sr40 | 0.144 deg | 19.2% |
| flip-pair common mode | 0.304 deg | — |

From a symmetric part, a differently-symmetric part at two resolutions, and a
reflection. **They do not pin the floor down** — it spans 0.144 to 0.304, a
2.1x range, so it is mesh-dependent and not a constant to subtract. What they
agree on is the verdict: every one exceeds the 12.5% bar. That is what makes
the rejection a measurement rather than one metric's opinion.

**So the finger's curl is bounded rather than merely refused.** Debiased it is
**0.445 deg**, 0.0074 deg/mm — **28x** below the asymmetric bellows, and the
geometry said so before any solve: a 0.49mm asymmetry against the bellows'
4.50-vs-0.48.

**The mechanism claim is separately supported.** `strain_limiting_layer` is
documented as the parameter that decides whether the finger bends, and
doubling it 3.0 -> 6.0 gives 2.3x the bend, monotone. Real mechanism, signal
below the floor.

**Written into the code:** `finger_actuator`'s docstring now carries the
measured table, both rejections with their bounds, the three agreeing artifact
estimates, and why `gripper()` quotes the bellows instead. 1.27 withheld a
bound there because the only number available was the untrustworthy S/N-3.2
one; there is now a characterised one, so that item is closed.

**Not done:** the floor is not characterised, only bounded — it moves 2.1x
across the meshes measured, and no attempt was made to find what sets it. Nothing here revisits whether a *redesigned* finger could clear
the floor; the bellows already shows the asymmetry needed, and `gripper()` is
not built from one.


### 1.32 What sets the artifact floor — *characterised, and visible before the solve*

1.31 left the floor bounded but not characterised: 0.144 to 0.304 across four
estimates, with no attempt to find what drives it.

**The cause is in the mesh, and needs no solve to see.** On a *symmetric*
finger — no bending cause exists, so everything the metric reads is artifact —
the two tip faces carry **699 and 1124 nodes**, a 37.8% imbalance, at mean
heights of 5.715 and 4.991mm. Two unmatched sets sampling a deforming body
differ where the physics does not.

**The floor scales with the deformation.** One mesh, three loads:

| kPa | 5 | 10 | 20 | spread |
|---|---|---|---|---|
| floor | 0.0521 | 0.1070 | 0.2274 | **136%** |
| floor / extension | 0.1391 | 0.1420 | 0.1488 | **6.7%** |

The sign is the same at every load, so this is a systematic bias rather than
scatter. A control therefore belongs in the record as a **fraction of the
extension it accompanied**, not as an angle.

**What this does not show, and the temptation was to claim it.** Extension is
linear in load here to 1.5% (`load_exponent` 1.015 against the floor's 1.063),
so "the floor scales with the deformation" and "the floor scales with the
load" are **not separated** by that table — they coincide at this strain. The
mechanism argues for deformation and the node counts are consistent with it;
neither is a measurement of it.

**And the fraction is mesh-specific.** Across three meshes it ran 0.1241,
0.1485 and 0.1003 — a 39% spread against 6.7% within one mesh. So a control
bounds its own mesh at any load, and no other mesh at any load. That is the
practical rule and it is narrower than "run a control".

**Written into the code:** `curvature.node_set_asymmetry` reports the count
imbalance and centre offset of a differential metric's two node sets and warns
above `MAX_NODE_SET_IMBALANCE = 0.15`, with the measured consequence in the
message — it costs a mesh, not a solve. `control_leak` now says the floor is a
fraction of extension and mesh-specific.

**Not done:** whether matching the node sets deliberately — equal counts at
mirrored heights — actually lowers the floor. That is the obvious repair and
is untried; 1.16 is a standing reminder that the obvious repair sometimes does
nothing.


### 1.33 The obvious repair works this time — floor down 5.3x, signal unmoved

1.32 left the repair untried, with 1.16 as the reminder that the obvious
repair sometimes does nothing. Here it does something, and the check that
matters is not the floor.

**The trap, named before measuring:** a metric that halves the floor and
halves the signal has bought nothing. So both halves come from the same two
solves and every metric is judged on `control_leak`.

**A rotation is a gradient**, so fit it as one: `d(u_x)/dz` over every tip node
at its true height, with no sets, no binning and no balance to get wrong.
Against the two-set difference and a count-matched variant, one solve of each
part read three ways:

| metric | floor | signal | control_leak |
|---|---|---|---|
| two-set difference | -0.2274 | 0.7662 | **29.7%** fails |
| count-matched | 0.1229 | 0.9579 | 12.8% fails |
| **gradient** | **-0.0433** | 0.8125 | **5.3%** clears |

The floor falls **5.3x** while the signal moves 6%. That is a real gain rather
than both halves shrinking together.

**The mechanism, in closed form.** On synthetic fields with the measured
699/1124 imbalance and a known rotation of 1.14592 deg: all three metrics are
exact on a pure rotation *and* under a uniform stretch — a constant cancels
however lopsided the sets are. An **even** term does not, and a pressurised
symmetric part is mostly an even term. That is the floor.

**The synthetic does not rank the metrics, and a test asserting it did was
wrong.** On that distribution the gradient is the *worse* of the two — 3.9%
error against 1.2% — because how an even term perturbs each depends on where
the nodes sit. The mechanism is closed-form; the ranking is empirical and
comes only from the real mesh.

**Written into the code:** `curvature.rotation_from_gradient`, carrying the
synthetic table, the measured comparison, and the caveat below. It refuses a
single node and a selection with no span.

**Not done, and it is the important one:** this is **one mesh pair**. 1.32
measured the floor as mesh-specific (0.10 to 0.15 across three meshes) and
session 84 established that a single control run would have shipped the wrong
metric once already. Two mesh pairs at minimum before this displaces the
two-set metric anywhere it matters, so nothing that quotes a bend has been
switched over.

**Also open:** the same part on the same 106352-tet mesh read **0.749** in 1.29
and **0.766** here, a 2.2% discrepancy on what should be a deterministic solve.
It does not touch this comparison — the three metrics share one displacement
field each — but it bounds cross-session agreement at a few percent, and this
project has been quoting four figures.


### 1.34 Solves are reproducible to ~1.3%, not 1.5e-05 — and the obvious test says the wrong one

1.33 recorded a 2.2% cross-session discrepancy on the same finger and the same
106352-tet mesh as unexplained. It still is, but it is now bounded, and the
measurement corrected itself on the way.

**Two hypotheses died by inspection, before any solve.** `finger_actuator`
builds from `box` and `pneumatic_cavity`, neither of which routes through
`_remapped`, so 1.30's numpy coercion cannot have touched it; and both sessions
ran under `trust-krylov`, so 1.28's default flip is not it either.

**The obvious test gives the wrong answer.** Solving one mesh twice inside one
process says solves are essentially exact:

| part | tets | relative delta |
|---|---|---|
| cantilever | 12925 | 0.00e+00 bit-identical |
| asymmetric bellows | 35897 | 1.50e-05 |

The mesher is exactly reproducible throughout — rebuilding from the same field
gives identical vertices and tets — and the cantilever reproduces exactly
across a fresh process too.

**Re-running the same script fresh says something three orders larger.** The
finger, identical configuration:

| quantity | run A | run B | delta |
|---|---|---|---|
| ext_top | 0.9002 | 0.9108 | **1.17%** |
| ext_bot | 0.7665 | 0.7765 | **1.29%** |
| bend deg | 0.7490 | 0.7522 | 0.43% |

Both faces move the same way, so it is a **common-mode shift in where the
minimisation stopped**, not scatter — and that is exactly why the in-process
repeat misses it: JAX has already compiled and the second solve retraces the
first. A third run of the same configuration read 0.7662, giving a **2.2%
span** on the derived bend.

**Written into the code:** `tier2.SOLVE_REPRODUCIBILITY = 0.013`, the
cross-run figure, with the in-process numbers recorded beside it as the
measurement not to trust. I had already committed the constant at `1.5e-05`
inside this fire before the re-run landed; that value would have licensed
exactly the false confidence it was meant to bound.

**The consequence is uncomfortable and belongs on the record.** Several
conclusions here rest on differences of a few percent on parts of this size —
1.24's spine ranking bracketed the optimum with an 18.9% gap and is safe, but
anything nearer than ~3% between two runs is not a difference. The gradient
metric's floor/signal comparison in 1.33 is unaffected: it reads three metrics
off one displacement field each.

**Not done:** why a fresh run stops somewhere else. The candidates are XLA
reduction order and thread scheduling, and neither was tested. Nor was the
size threshold found — 12925 tets is exactly reproducible across processes,
106352 is not, and nothing between was tried.


### 1.35 Threading is most of the arithmetic cause — and none of the 1.2%

1.34 named XLA reduction order and thread scheduling as untested candidates
for cross-run variation. Tested, with a falsifiable prediction: pin XLA to one
thread and fresh runs should become identical.

**Refuted, and usefully.** Fresh subprocesses, twice each:

| part | threads | relative between runs |
|---|---|---|
| cantilever | default | 0.00e+00 identical |
| cantilever | single | 0.00e+00 identical, at a *different* value |
| bellows | default | 6.26e-06 |
| bellows | single | **2.41e-07** — 26x smaller, not zero |

Pinning threads cuts the variation 26x and leaves a residual, so threading is
the dominant arithmetic contributor and not the only one. The cantilever is
exactly reproducible either way while the two modes disagree by 3.3e-08 —
thread count changes the arithmetic without destabilising a short solve.

**And none of that explains the 1.2%.** 6.26e-06 at 35897 elements against
1.17e-02 at 106352 is a factor of **1900 for a 3x size increase**, which is
not how rounding propagates. Both finger runs reported `converged=True` while
their tip extensions differed 1.2%, and both faces moved the *same* way — a
different stopping point, not scatter.

**So the real limit is what `converged` means.** The gradient bar is being
satisfied across a flat region rather than at a point: forces balance to
`CONVERGED_RESIDUAL_FRACTION` of the load while the shape is free to sit
anywhere in a band ~1% wide. A residual bound is not a displacement bound, and
on a large or slender part they are very different statements.

**Written into the code:** the threading decomposition sits with
`SOLVE_REPRODUCIBILITY`, and `_converged` now says plainly that it bounds the
residual and not the shape, with the finger measurement as the evidence.

**Not done:** the flat direction is inferred from the common-mode shift and
the size scaling, not shown directly — a Hessian spectrum at the solution
would show it, and was not computed. The residual 2.41e-07 under single
threading is unattributed. The size threshold is still unfound: 12925 elements
reproduces exactly across processes, 35897 does not, and nothing between was
tried.


### 1.36 The flat region is real, measured, and does not predict the spread

1.35 concluded that `converged` bounds the residual and not the shape because
the gradient bar is met across a flat region. That was inferred from a
common-mode shift and a size scaling, and written into `_converged` anyway.
Now measured.

**Perturb a converged solution and read the residual back.** Same random draw
for both parts, so the columns are comparable:

| perturbation | cantilever | bellows |
|---|---|---|
| 0.1% | 5.59x bar | **0.01x bar — still converged** |
| 0.5% | 26.2x bar | 1.70x bar |
| 1.0% | 1859x bar | 1.34x bar |

The part that reproduces bit-exactly across processes leaves the bar before
0.1%; the part that does not tolerates 0.1% at a hundredth of it — roughly
**560x apart at the same displacement**. That control is the point: had both
been flat, flatness would not be what separates them.

**But flatness bounds the spread without setting it.** The bellows' region is
at least 0.1% wide and its runs differ by 6.26e-06 — it stops **160x more
precisely** than it is obliged to. So a flat region permits a spread rather
than causing one, and 1.35's story is confirmed in mechanism while remaining
unquantified.

A cheaper instrument than the Hessian spectrum 1.35 proposed: a handful of
gradient evaluations against a Lanczos solve on an ill-conditioned operator.

**Written into the code:** `_converged` now carries the measured table and
says the region is measured rather than inferred, plus the upper-bound
caveat.

**Not done:** the finger's own region was not probed — 20 minutes a solve —
so the quantitative link between region width and observed spread is still
missing, and it is the finger that shows 1.2%. Each row also draws an
independent direction, so magnitudes are not monotone down a column (the
bellows reads 1.70 at 0.5% and 1.34 at 1.0%); a single direction swept in
magnitude would be the cleaner instrument and was not used.


### 1.37 Session 93 scored against a bar 2700x too loose — corrected, and the real shape is anisotropy

1.36 named its own gap: it probed the bellows, not the finger, and used an
independent random direction per row. Fixing both found something worse first.

**The bar was wrong, in my probe and not in the library.** Session 93 compared
the *scaled* gradient against `CONVERGED_RESIDUAL_FRACTION * force_scale /
energy_scale`, which is `1e-3 / u_scale` — about **2700x too loose**. The
solver converts back to force before testing (`|scaled_grad| * force_scale`),
so the bar on the scaled gradient is the fraction itself, `1e-3`. Re-scored,
session 93's own numbers say both parts leave the bar at 0.1%, where it
reported the bellows as still converged. The relative gap it found (~650x)
survives; the absolute claim does not.

Caught because a bisection reported the region as "wider than 100%" — doubling
the entire displacement field and still passing. That is physically impossible
and was the tell. A cross-check now runs first: the reconstructed residual
must reproduce `Tier2Result.gradient_norm`, and it matches to 4 figures.

**The region is strongly anisotropic**, which is the actual result:

| part | random direction | along the solution | ratio |
|---|---|---|---|
| cantilever | — | 0.0060% | |
| bellows | 0.0075% | **1.2363%** | 165x |
| finger | 0.0061% | **1.9295%** | 316x |

In a generic direction every part sits near 0.006% and the parts are
indistinguishable. Along the *solution* direction — the whole field scaled,
the part ending up slightly more deformed — it is hundreds of times wider. And
that is the direction the observed discrepancy took: between two finger runs
**both** faces extended more.

**A linear response fixes the width exactly**, which anchors the rest. Scaling
equilibrium by `1+eps` leaves a residual of `eps` times the load, so the bar is
crossed at `eps = CONVERGED_RESIDUAL_FRACTION` = 0.1%, independent of the
part. Measured: cantilever **0.06x** (stiffens geometrically in bending),
bellows 12.4x, finger 19.3x (soften as the wall inflates). The prediction is
not confirmed as a number — it is the reference the deviations are read
against, and they span 320x.

**And the missing quantitative half.** The finger halts with a residual only
**9x** inside the bar and its runs differ 1.2% within a 1.93% region — 62% of
it. The bellows halts **71000x** inside and uses 0.05% of its 1.24%. So width
permits a spread and the stopping margin spends it. Two points, recorded as a
pattern rather than a law.

**Written into the code:** `_converged` carries the corrected table, the
anisotropy, the linear anchor and the margin observation; session 93's table
is gone rather than annotated, since it was scored wrong throughout.

**Not done:** why the finger halts so much closer to the bar than the bellows.
That is now the operative question — it is what converts a wide region into an
actual spread — and nothing here measures it.


### 1.38 The iteration cap is what separates reproducible solves — *answered*

1.37 left the operative question: region width permits a spread and the
stopping margin spends it, so what sets the margin?

**The cap does, and the correlation is exact.**

| part | tets | iterations | residual | run-to-run spread |
|---|---|---|---|---|
| cantilever | 12925 | **20 of 400** | 6.6e-10 | **0, bit-exact** |
| bellows | 35897 | **400, capped** | 2.8e-07 | 6.3e-06 |
| finger | 106352 | **400, capped** | 8.5e-03 | **1.2%** |

A solve that stops on its tolerance lands at the minimum every time. One that
stops on the cap lands wherever its trajectory had reached, and the trajectory
carries whatever arithmetic noise that run happened to have — so the capped
solves are exactly the ones that vary. That closes the chain from 1.34
onwards: threading supplies noise (1.35), the region is wide enough to hide a
1% displacement (1.37), and the cap is what lets the noise be spent.

**The registered prediction was half wrong.** I predicted the finger hit the
cap and the bellows did not. Both hit it. What differs is how far each gets on
the same budget: 2.8e-07 against 8.5e-03, a factor of **30000**.

**`converged` stays True throughout**, because it is a separate and looser
check on the physical residual. The finger is reported converged while sitting
four orders from the solver's own `gtol`.

**Why this went unnoticed:** the cap binds with size, and every closed-form
case this project validates against is small. The cantilever converges in 20
iterations, so the small cases were never going to show it.

**Written into the code:** `solve_static` warns when it stops on the cap
rather than the tolerance, naming that `converged` may still be True, that a
capped solve is run-dependent, and carrying the measured table. It is silent
on the cantilever and fires on a starved solve, so it discriminates rather
than nagging.

**Not done:** whether raising the cap actually removes the variation. A
finger at `max_iterations=1600` was still solving when this was written —
`scratchpad/iters.log` — and it is the test that would turn this from a
diagnosis into a fix.


### 1.39 The validation suite audited for capped solves — one was 47% wrong

1.38 established that a solve stopping on its iteration cap is run-dependent,
and added a warning for it. The immediate question is whether this project's
own validation runs that way, since an accuracy claim resting on a capped
solve is an accuracy claim resting on a trajectory.

**Audited: every `solve_static` call in the suite, via the new warning.**

| module | capped call sites | verdict |
|---|---|---|
| `test_tier2.py` | 2 | one harmless, one **not** |
| the other five | 1 | deliberate — the truncation test |

**The closed-form validations are clean.** Neither cantilever test nor the P2
convergence test warned, so the `TIER_ENVELOPES` fractions (0.71-0.75, 0.873)
rest on solves that finished. That was the thing most worth checking.

**But the hyperelastic law comparison was using a 47%-wrong solve:**

| cap | iters | residual | converged | max u |
|---|---|---|---|---|
| 120 | 120 | 4.32e+00 | **False** | **76.53** |
| 400 | 400 | 4.54e-01 | **False** | 136.28 |
| 1200 | 419 | 1.45e-06 | True | **144.51** |

At the cap the test used, the hard neo-Hookean solve read **53% of its own
converged answer**. It passed anyway: the assertion only needs the two laws to
differ by 5%, and capped they differ by 19% where converged they differ by
57%. The conclusion survived and the magnitude it demonstrated was wrong by
threefold — which is exactly how a stalled solve scores like a real one.

The displacement climbs monotonically with budget, so this is starvation and
not stagnation: more iterations kept buying more answer, right up to
convergence at 419.

**Written into the code:** that test now runs at `max_iterations=600` and
asserts `converged` on all four of its solves, with the measured table in a
comment saying why 120 was not enough. A test pins the cap-versus-converged
numbers so the regression cannot return quietly.

**Not done:** the non-inversion test still runs capped at 80, deliberately —
it asserts only finiteness and positive element volumes, which a capped solve
answers honestly. Left alone rather than made four times slower for nothing.
Session 1.38's raised-cap finger run was still going when this was written
(`scratchpad/iters.log`).


### 1.41 Four times the budget moves the finger 43% — agreement was never accuracy

1.38's raised-cap run finally returned, and it corrects the framing of six
fires rather than answering their question.

| | cap 400 | cap 1600 |
|---|---|---|
| iterations | 400, capped | **1600, still capped** |
| residual | 8.465e-03 | 4.197e-04 (20.2x lower) |
| peak displacement | 1.98607 | 2.28522 |
| shape moved | — | **42.87% of peak** |

**Sessions 91-96 treated the finger's 1.2% run-to-run spread as its
uncertainty. It is 43% from its own answer at four times the budget — and 1600
is still capped, so that is a lower bound.** The spread was two stops at
slightly different points on a trajectory still moving fast, not a wander
around a solution.

**Agreement between runs is not accuracy.** What bounds distance from the
answer is how far the solve stopped from `tolerance`, and that separates the
two parts cleanly:

| part | scaled residual at cap 400 | multiple of gtol | verdict |
|---|---|---|---|
| bellows | 1.408e-08 | **1.4x** | essentially done |
| finger | 1.090e-04 | **10900x** | nowhere near |

**That bounds the damage, and the bound matters.** Phase 1's design
conclusions — the bellows sweeps of 1.16 through 1.24, the 13x extension, the
spine optimum, `BEST_MEASURED_CURVATURE` — rest on the bellows, which stopped
1.4x from its tolerance and which session 96 corroborated by measuring a
comparable block converging at 419 iterations. Those stand. The finger
measurements of 1.29 through 1.36 rest on cap-400 solves and describe an
unconverged configuration.

**What that does to the finger's own conclusions.** 1.29 called its bend
unmeasurable on a 30% control leak, and 1.36 measured its converged-region
width. Both were computed at a point 43% from where more iterations lead, so
neither is a statement about the finger. The metric *comparisons* in 1.33
survive — they read three metrics off one displacement field each, so they
compare metrics rather than physics.

**Written into the code:** `SOLVE_REPRODUCIBILITY` now says plainly that
run-to-run agreement is not distance from the answer and carries the
gtol-multiple table; `_converged` marks its finger row as measured at a
non-solution; the cap warning says the same and points at the residual rather
than at reproducibility.

**Not done:** what the finger actually converges to. 1600 iterations is not
enough and cost 8819 seconds; finding the answer needs either far more budget
or a better-conditioned formulation, and neither was attempted.

### 1.42 Tier 1 audited for capped solves too, and its flag is the stronger one

1.39 audited Tier 2 for solves that stop on their budget. Tier 1 has the same
structure and had never been checked.

**It came back clean, for a structural reason.** Both tiers report `converged`
and the word does not mean the same thing:

| tier | what `converged` means |
|---|---|
| Tier 1 | the **rest detector fired** — peak deflection stable within a relative tolerance across a window. False means the budget ran out, plainly. |
| Tier 2 | a **post-hoc residual check**, independent of why the solve stopped. True is compatible with exhausting the cap 10900x from `gtol`. |

Tier 2's flag answers "is the residual small"; Tier 1's answers "did it stop
moving". Sessions 91-96 read the Tier 2 flag as the second claim when it only
supported the first — which is the root of 1.41 above.

**Measured:** six Tier 1 solves in `test_sim.py`'s default selection, three on
their budget, all three deliberate — a backend comparison held at 10 steps so
the kernels are compared step-for-step, and a metadata assertion. Both
closed-form validations, beam theory and Lame thick-wall, already assert
`converged`.

**One latent gap, fixed.** `test_resting_block_pushes_back_with_its_own_weight`
— the Newton's-third-law check, one of this project's four named verification
methods — **discarded its solve result** and never checked rest. The law holds
at rest; a settling block carries a net force. It reaches rest at **24 of 120
steps**, so the gap is latent and the guard costs nothing today. It is worth
having because a stiffer material or a finer mesh could stop it converging
while the 8% tolerance still passed.

**Not done:** the slow tier of `test_sim.py` was audited statically — by
reading which tests make quantitative claims without checking convergence —
rather than by instrumented run. Only the third-law test ran under the
recorder.


### 1.43 Iterations track load, not mesh size — so the cap cannot be defaulted by size

1.41 left two levers for the finger: far more budget, or a better-conditioned
formulation. Before spending hours on either, the cheap question is how
iterations scale — and it also decides whether `max_iterations=400` can be
fixed by a size rule.

**The experiment I designed for it failed and was stopped.** A pressurised
tube at four mesh sizes with `max_iterations=3000`: the first row ran 40
minutes at three cores without reporting. An open-ended cap on a problem of
unknown difficulty has no bound on its own runtime, which is a design error
rather than a result. No data came out of it.

**The answer was already in the record, better controlled than the experiment
would have been.** Session 96 built one 3790-element mesh and reused it for
four configurations:

| part | tets | load | iters | converged |
|---|---|---|---|---|
| block | 3790 | 0.5 N | **8** | True |
| block | 3790 | 0.5 N (yeoh) | 23 | True |
| block | 3790 | **40 N** | **419** | True |
| cantilever | 12925 | 0.05 N | 20 | True |
| bellows | 35897 | 20 kPa | 400 | True |
| finger | 106352 | 20 kPa | **>1600** | False |

The three block rows share a mesh, so 8 against 419 is controlled: **52x the
iterations for 80x the load at identical element count**.

**And element count does not order the table.** 12925 elements under a light
load converges in 20 iterations — fewer than 3790 elements under a heavy one
needs at 419. So scaling `max_iterations` with mesh size, the obvious fix,
would be the wrong model.

**Written into the code:** the cap warning now says to raise
`max_iterations` but not by a size rule, and carries the measured range.

**Not done:** what actually predicts the count. Load severity orders these six
rows and the deformation magnitude does not obviously do so — the block at
40 N reaches 144mm of displacement where the finger reaches 2mm, yet the
finger needs more iterations. Conditioning, not amplitude, is the likelier
driver and nothing here measures it. The finger's converged answer remains
unknown.


### 1.44 The iteration count is not a property of the problem — 1.43 refuted

1.43 concluded "iterations track load severity, not element count" from two
controlled points: 8 iterations at 0.5 N and 419 at 40 N on one 3790-element
mesh. Two points fit anything, and 1.34 recorded that exact trap for load
plateaus one fire before I walked into it again.

**Swept properly on the same mesh:**

| force N | iters | residual | max u mm |
|---|---|---|---|
| 0.5 | 8 | 5.590e-09 | 0.6919 |
| 2.0 | 27 | 5.941e-08 | 2.8206 |
| 5.0 | **1500 capped** | 1.110e-07 | 7.4866 |
| 10.0 | **22** | 3.043e-07 | 17.1359 |
| 20.0 | **1500 capped** | 5.511e-07 | 46.1991 |
| 40.0 | 462 | 1.146e-06 | 144.5109 |

The count runs **8, 27, 1500, 22, 1500, 462** — not monotonic in load. There
is no law here, and the one 1.43 fitted was an artefact of sampling the two
ends.

**The physics is smooth where the count is not.** Residual and displacement
both rise monotonically across all six rows. The 5 N capped solve sits at
1.110e-07, between its uncapped neighbours' 5.941e-08 and 3.043e-07, and its
displacement likewise — so it found the answer and failed to notice. The
erratic quantity is the stopping logic, not the problem.

**So hitting the cap does not imply a bad answer**, which corrects 1.38 and
1.41. Both said a capped solve stops "wherever its trajectory had reached" and
is therefore run-dependent. Two of these capped solves stopped at residuals
better than the bellows' converged 2.8e-07. The discriminator is distance from
tolerance, not the cap: 1.4x for a part essentially done against 10900x for
one 43% from where four times the budget put it.

**Written into the code:** the cap warning now computes and leads with the
residual-to-tolerance factor, says plainly that hitting the cap is not itself
a verdict, and carries both the capped-but-fine rows and the capped-and-wrong
one. It no longer claims a capped solve is run-dependent.

**Not done:** why the solver grinds to the cap at 5 N and 20 N but stops at 22
iterations at 10 N. The capped runs are also *cheap* per iteration — 1500
iterations in 9s against 462 in 26s — which suggests the trust region
collapsed to tiny steps that never satisfy the gradient test. That is a
solver-behaviour question and nothing here measures it.


### 1.45 The erratic iteration count is the Poisson default — and the docstring said the opposite

1.44 left the erratic count unexplained and pointed at a collapsed trust
region. Rebuilding the same minimisation outside the library to record its
residual trajectory gave **21, 54, 108** iterations over the same loads —
monotone, nothing near the cap, against `solve_static`'s 1500, 22, 1500.

**The difference was a parameter I passed wrong**, and it turned out to be the
answer. My probe passed `poisson_override=None`, so it solved at the
material's own `nu = 0.499` while the sweep used `DEFAULT_POISSON = 0.45`.
Re-run properly through `solve_static`, one mesh, one load sweep:

| force | nu = 0.45 (default) | nu = 0.499 (material) |
|---|---|---|
| 5 N | **1500, capped** | **21** |
| 10 N | 22 | 54 |
| 20 N | 93 | 108 |

At the material's true value the count is monotone and small. At the default
it is erratic — and erratic **between runs**: 20 N read 93 here and 1500
capped in 1.44's identical earlier sweep.

**This inverts the reason the default exists.** `xpbd.DEFAULT_POISSON` picks
0.45 because 0.499 halves Tier 1's cantilever accuracy, and Tier 2 inherits it
on the stated grounds of "none of the conditioning disaster". This module's
docstring went further: "Passing the true 0.499 is allowed and **simply costs
iterations**." Measured, it costs fewer, and the default is the ill-behaved
regime for Tier 2's minimiser.

Note this compares two different physical problems — the displacements differ,
7.49mm against 4.92mm at 5 N — and neither is wrong. What is being compared is
how hard each is to solve.

**Written into the code:** the module docstring carries the measured table and
no longer claims 0.499 costs iterations. **The default is unchanged**:
switching it moves every Tier 2 answer and needs the closed-form revalidation
that `trust-krylov` was given before it became the default in 1.28.

**Not done:** why 0.499 is better behaved. A strong volumetric penalty
plausibly regularises the energy where a weak one leaves soft modes for the
trust region to wander in — offered as an explanation, not measured. And the
revalidation that would let the default change has not been attempted.


### 1.46 The Poisson default is right, on accuracy — and 1.45 overcorrected

1.45 measured that Tier 2's minimisation behaves erratically at
`DEFAULT_POISSON = 0.45` and cleanly at the material's true 0.499, and
rewrote this module's docstring from "0.499 simply costs iterations" to "it
costs fewer". It left the revalidation open. Doing it closes the question and
reverses half of that rewrite.

**Against the analytic cantilever, same mesh, only `poisson_override`
changed:**

| mesh | nu = 0.45 | nu = 0.499 |
|---|---|---|
| 6521 elements | **0.6929** | 0.2554 |
| 21688 elements | **0.7250** | 0.2970 |

A **2.4-2.7x** accuracy loss at the true value, closely matching Tier 1's 0.50
against 0.19 — the same volumetric locking, since Tier 2 uses linear tets too.
Both arms refine toward the closed form from below, as documented.

**And on this part 0.499 is also the slower arm**: 30 and 34 iterations
against 20 and 22, at four times the wall clock. On 1.45's block the ordering
reversed. So the iteration comparison is **part-dependent and neither
direction generalises** — one part supports each. 1.45's rewrite was as
overreaching as the sentence it replaced, from the same error of measuring one
part.

**What does generalise is the accuracy table**, and it is the reason the
default exists. `xpbd.DEFAULT_POISSON` chose 0.45 because 0.499 halves Tier
1's cantilever accuracy; Tier 2 loses the same factor for the same reason. The
default is vindicated and the erratic capping at 0.45 is a price paid for
accuracy rather than a mistake.

**The closed form used here** is `F L^3 / 3EI`, which carries no `nu`, so one
target serves both arms. It omits the `FL/kGA` shear term the project's
verification description names; at `L/H = 10` that term is under 1% of bending
and nearly `nu`-independent, so it cannot affect the comparison.

**Written into the code:** the module docstring carries the accuracy table and
both iteration results, and says plainly that neither cost generalisation
holds. The default is unchanged, now for a measured reason rather than an
inherited one.

**Not done:** why 0.45 is erratic on the block specifically. That remains
unexplained — 1.45 offered a soft-volumetric-modes story and this fire did
not test it either. It is now a curiosity rather than a blocker, since the
default is settled on other grounds.


### 1.47 The gradient metric's advantage was the unconverged finger — 1.33 closed

1.33 measured `rotation_from_gradient` cutting the control floor **5.3x**
while leaving the signal at 1.06x, and said plainly that one mesh pair is not
enough to adopt a metric. It has stayed open since, and 1.41 changed what
closing it should look like: that measurement was on the finger, whose solves
stop 10900x from tolerance and sit 43% from where four times the budget puts
them.

**Repeated on the bellows, which converges 1.4x from tolerance:**

| metric | floor | signal | control_leak |
|---|---|---|---|
| two-set | 0.2607 | -6.1243 | **4.3%** |
| gradient | 0.2473 | -5.9527 | **4.2%** |

Floor **x0.95**, signal **x0.97**, leak 4.3% against 4.2%. Nothing to choose
between them. And the two-set metric already clears its control here, so there
was nothing to repair — the 5.3x reduction was a property of an unconverged
configuration rather than of the metric.

**So the metric stays available and displaces nothing.** It is the more
principled construction, and "more principled" is not a measured advantage: on
the one part whose solves finish there is none.

**Two corroborations fell out.**

The bellows bend reads **6.1243** here against **6.124** in sessions 79, 82
and 84 — four figures across four sessions. The finger read 0.749, 0.7522 and
0.7662 across three, a 2.2% span, and moved 43% on four times the budget. That
is 1.41's division confirmed from the other side: bounding by residual
distance from tolerance predicted which part would reproduce, and it did.

And the bellows converged in **46 iterations** here where earlier runs capped
at 400 — same part, same settings. The nu = 0.45 run-to-run erraticism of 1.45
and 1.46, seen once more.

**Written into the code:** `rotation_from_gradient` carries the second mesh
pair, states that the advantage does not generalise, and no longer asks to
displace the two-set metric.

**Not done:** whether either metric is right in absolute terms. Both agree
here and both clear their control, which says they agree, not that they are
correct. Nothing anchors a bend angle to a closed form the way the cantilever
anchors a deflection.


### 1.48 The bend metric is anchored to a closed form — 1.47 closed

1.47 named the gap: every bend number this project has quoted rests on a
metric checked against a symmetric control and against another metric, which
establishes agreement rather than correctness. Nothing anchored a bend angle
the way the cantilever anchors a deflection.

**The anchor was in the cantilever all along.** A tip-loaded cantilever
rotates its end section by `theta = F L^2 / 2EI`, and the metric in use —
differential axial displacement across the section over the lever arm — *is*
that rotation. Same beam and constants as `_analytic()`, and the two closed
forms are consistent by `theta/delta = 3/(2L)`, checked to 15.0 per m before
solving anything.

| mesh | deflection / closed form | rotation / closed form |
|---|---|---|
| 6521 elements | 0.6929 | **0.7070** |
| 21688 elements | 0.7250 | **0.7356** |

**The rotation falls short by the same factor the deflection does** — within
1.4 and 1.1 percentage points — and both refine toward the closed form
together. So the shortfall is the tier's shear locking in linear tets, not a
defect in the metric. It reads the section rotation faithfully and inherits
the tier's accuracy rather than adding to it.

The two metrics also agree to four decimals here (2.0492 against 2.0492, and
2.1319 against 2.1322) on nearly balanced node sets, which is 1.47's finding
again on a third part.

**Written into the code:** `rotation_from_gradient` carries the anchor;
`report.TierEnvelope.fraction_of_closed_form` records that it is a
*deflection* fraction and that rotation was measured separately at 0.707 and
0.736, so a bend angle inherits the envelope rather than needing its own.

**Not done, and it matters for the gripper numbers.** The 0.71-0.74 factor is
measured on a cantilever under a tip load. Whether a pressurised bellows
under-predicts by the same factor is *not* established — the deformation mode
is different. If it did, the measured 6.124 deg would correspond to roughly
8.3-8.7 deg of true rotation and `BEST_MEASURED_CURVATURE` would rise from
0.204 to about 0.28 deg/mm, narrowing the gripper shortfall from 15x to about
11x. That is an extrapolation and is deliberately not applied anywhere.


### 1.49 The under-prediction is bending-specific — 0.72 bent, 0.96 pressurised

1.48 anchored the bend metric and then refused the tempting next step: it
would not carry the cantilever's 0.71-0.74 shortfall to a pressurised bellows,
because the deformation mode differs. That refusal was caution. This measures
it.

Locking is a *bending* failure — a linear tet has a constant deformation
gradient, cannot bend, and fakes it by shearing. Under pressure a thick shell
deforms by membrane and volumetric action, where that failure has no purchase.
The Lame thick-wall sphere is a closed form under pressure, and it is the one
`test_sim.py` already validates Tier 1 against.

| load case | closed form | fraction |
|---|---|---|
| cantilever, tip load | `F L^3 / 3EI` | 0.725 |
| cantilever tip rotation | `F L^2 / 2EI` | 0.736 |
| **thick-wall sphere, pressurised** | **Lame** | **0.955** |

Tier 2 reaches **95.5%** under pressure against 72% in bending, at 3720
elements. The shortfall is bending-specific, and 1.48's refusal was right.

**But the opposite extrapolation is no better.** A bellows bends *because* it
is pressurised — one side extends more than the other — so it is neither pure
case. What the two closed forms give is a **bracket, not a correction**:

| assumed fraction | implied true bend | deg/mm | gripper gap |
|---|---|---|---|
| 0.725 (bending) | 8.45 deg | 0.282 | 10.7x |
| 0.955 (pressure) | 6.41 deg | 0.214 | 14.0x |

**The gripper conclusion survives the whole bracket** — 10.7x to 14.0x short,
an order of magnitude at either end. That is worth more than pinning the
factor down, because it means the Phase 1 answer never depended on it.

**Written into the code:** `TIER_ENVELOPES["tier2"]` names bending in its
basis and carries the pressurised 0.955, so the 0.71-0.75 cannot be read as
the whole story; `TierEnvelope.fraction_of_closed_form` records the mode
dependence and that a part deforming by both sits between, unresolved.

**Not done:** where a pressurised-and-bending part actually falls. P2 elements
would settle it — they do not shear-lock, so the P2/P1 ratio on the bellows
itself measures its locking directly — but `solve_accurate`'s own docstring
records a *cantilever* at 400 elements costing over half an hour of CPU, and
the bellows needs tens of thousands. Not attempted.

Both Lame solves also ran to the 1500 cap while converging to small residuals,
which is the nu = 0.45 erraticism of 1.45 through 1.47 once more.


### 1.50 The groove-count axis is unreachable, not unswept — closed as such

1.25 left groove count as the last unswept design axis after three minimisers
failed on it. Every one of those attempts was at `nu = 0.45`, and 1.45 later
measured `nu = 0.499` converging in 21/54/108 iterations on a block where 0.45
capped. That lever had never been pointed at this sweep, and it was the last
one available.

**It does not rescue it.** The controlled row — `count=2` at `gr=4.0`, same
depth as the measured `count=3` so only the count differs — ran **47 minutes
and 4953 seconds of CPU without producing a result** at a 1500-iteration cap,
and was stopped. The full record:

| session | minimiser | nu | outcome |
|---|---|---|---|
| 1.25 | Newton-CG | 0.45 | stalled, 1.473 deg |
| 1.25 | trust-ncg | 0.45 | stalled, 0.011 deg |
| 1.25 | trust-krylov | 0.45 | stalled, 0.018 deg |
| 1.50 | trust-krylov | **0.499** | **no result in 47 min** |

The three stalled answers span **130x** and all carry `converged=False` —
four different wrong numbers rather than a measurement with error bars.
`count=4` had already run past 3000s under trust-krylov and been abandoned.

**So the axis is closed as unreachable rather than left open as untried.**
That distinction is the value here: an item recorded as "not yet measured"
invites a fifth attempt, and this one has now consumed parts of two sessions
for nothing.

**What is known about the axis is geometric and stands without a solve.**
`deepest_legal_groove` shows the bore binding to count 3 and the merge rule
taking over at 4, so counts above 3 force a shallower groove — and depth spans
8.8x against spine angle's 2.9x. High counts spend the strongest lever. That
argument never needed the sweep.

**Written into the code:** `asymmetric_bellows` records which counts have
actually been solved and the four-configuration failure table, so a caller
reaching for `count=2` learns it has never been solved rather than discovering
it over an hour.

**Not done:** the linearity prediction 1.25 registered — whether bend is
linear in groove count — remains untested and now looks untestable with these
tools. Phase 1's answer is unaffected: it rests on the depth and spine sweeps,
both measured, and 1.49 showed the gripper conclusion surviving even a 30%
correction either way.

## Phase 2 — make the numbers certifiable

**2.0 The test suite was too slow to verify a fire** — *fixed*

The `slow` marker separates six closed-form validations, but the remaining
"fast" suite still takes **77 minutes**: self-contact runs paired solves at
140 steps, payload sweeps loads through multiple solves, the P2 tests run
full Newton-CG minimisations. The marker divides tests by *intent* rather
than by cost.

That was a real problem for an hourly loop, not a cosmetic one. Six
consecutive suites went stale before finishing, each obsolete by the time it
reported — a verification pass that outlasts the interval between commits
never covers the commit it was started for.

**Measured, then marked.** `--durations=0` over a full run: 43 tests carry
**97%** of the 100 minutes, and every one runs a real solve.

| bucket | tests | time |
|---|---|---|
| ≥20s | 43 | 5801s (97%) |
| 5–20s | 9 | 118s |
| <5s | 103 | 73s |

Three tiers now, sized from that rather than from intent:

| | tests | measured |
|---|---|---|
| `pytest` | 168 | **3:00** |
| `pytest -m solve` | 37 | ~60 min |
| `pytest -m slow` | 9 | ~25 min |

**33× faster**, and nothing deleted — the solve-based tests are the only
thing standing between this project and a confidently wrong number, so they
run on a slower cadence rather than not at all.

**2.1 Mesh convergence study** — *done*

`sim.convergence.convergence_study(solve_at, resolutions)` refines and
reports whether the answer settles: successive relative changes, observed
order, and a Richardson extrapolation.

Verified against constructed sequences: an `h²` error recovers order **2.00**
and extrapolates to the true limit **exactly**; an `h¹` error recovers order
**1.00**. A real cantilever refined 6→14 settles.

**`converged` requires the changes to be shrinking, not just small.** A
constructed wandering sequence — values 5.0, 9.0, 5.2, 5.21, changes 0.44,
0.73, 0.002 — has a final change that clears any threshold while plainly not
converging, and testing the last change alone called it settled. Both
conditions now, and Richardson falls back to the last value rather than
extrapolating from a sequence that is wandering.

**What it cannot tell you**, stated in the module: a systematically wrong
formulation converges beautifully to the wrong number. This rules out
*discretisation* error, one of the two things that can be wrong. Necessary,
not sufficient.

The reported `order` is the useful diagnostic: Tier 1 stair-steps its
boundary and so converges at first order against a geometric error that
refinement cannot remove — which is why its accuracy is quoted as a band
(0.36–0.56 of closed form) rather than a number.

**2.2 Material model fitting** — *done for uniaxial Yeoh and neo-Hookean*

`materials.fit.fit_uniaxial(stretch, stress, model)` fits a measured pull to
a hyperelastic law. Both laws are linear in their coefficients once the
stretch terms are evaluated, so it is one least-squares solve — no starting
guess to get wrong, no local minimum to converge into badly.

Recovers known coefficients to **1e-9** from clean data, and `E = 6*C10` for
an incompressible solid (not `2*C10` — a factor of three that would silently
third every stiffness).

**Two guards, both set from measurement:**

*Wrong law.* `MAX_RELATIVE_RESIDUAL = 0.05`, because a neo-Hookean fit to a
Yeoh curve lands at **0.095** — a 0.10 threshold would have passed a law
that cannot follow the data.

*Undetermined coefficients.* A good residual does **not** mean good
coefficients. With 2% measurement noise the fit reproduces the curve to 3%
while **C20 is 44% wrong and C30 25% wrong**, because the higher-order terms
are nearly collinear over a finite stretch range. `uncertainty` reports
one-sigma per coefficient and `well_determined` flags which the data
actually pins down — C10 only, in that case. The *curve* is the result; the
individual coefficients often are not.

*Small-strain data.* Refused below `MIN_USEFUL_STRETCH = 1.3`: every
hyperelastic law is linear near the origin, so such a fit has one number and
invents the rest — and its residual looks perfect, which is why residual
alone cannot be the check.

**Wired into `Material`** via `material_from_fit(fit, name)`, so measured
data reaches the solver. `E` comes from the fitted law (`6*C10`) rather than
being carried alongside it, so small-strain stiffness and large-strain curve
are the same material. Refuses an untrustworthy fit by default — the
resulting `Material` would be indistinguishable from a good one downstream.

**Closed loop measured** (fit → Material → Tier-2 solve → back to the
curve). It closes to **18–28%**, and getting there required removing two
measurement errors that were mine, not the solver's:

| | ratio |
|---|---|
| as first measured | 1.62–1.66 |
| using the mesh's real area (20.73 mm, stair-stepping overshoots 3.6%) | 1.51–1.54 |
| using the free gauge, 16 mm rather than the full span | **1.175–1.275** |

So ~40% of the apparent error was a nominal cross-section and another ~20%
was dividing by a span that includes clamped and loaded slabs which do not
stretch. The first result looked like a solver problem and nearly got
reported as one.

The residual drifts upward with load rather than sitting flat, which makes
it a stiffness-shape effect — consistent with volumetric locking in linear
tets at ν=0.499, a documented weakness of this tier. **The shape is
followed**: the ratio moves under 10% of itself across a 13× force sweep, so
the solve tracks the fitted curve rather than crossing it at one point.

**P2 closes the loop almost exactly**, confirming the residual was
volumetric locking rather than anything in the fit:

| force | P1 ratio | P2 ratio |
|---|---|---|
| 2 N | 1.175 | **1.004** |
| 14 N | 1.259 | **1.026** |
| 26 N | 1.275 | **1.025** |

2.6% closure, and P2's ratio is **flat** (2.2% spread across a 13× force
range) where P1's drifts. Flat is the stronger claim: the solve follows the
curve's shape rather than crossing it once. The improvement also *grows*
with load, which is what locking predicts — it worsens with strain, so
removing it should help more at higher force. A fix that helped uniformly
would have suggested a constant scaling error instead.

So the full chain is validated: **measured curve → fit → `Material` → P2
solve → back to the curve**, closing to 2.6%.

**Two limits that stay attached.** The fit's *individual coefficients* are
often undetermined even when the curve is well reproduced (C20 was 44% wrong
under 2% noise), so `well_determined` exists and C20 must not be quoted as a
material property. And this is **uniaxial only** — a pull says little about
biaxial or shear response, which is what a pressurised membrane actually
experiences.

**Ogden** — *done, and it is a different kind of fit*

`materials.fit.fit_ogden(stretch, stress, terms=2)` fits
`s = Σ μ_p (L^(α_p−1) − L^(−α_p/2−1))` by nonlinear least squares with
random restarts.

**The residual stops certifying the answer.** Yeoh and neo-Hookean are
linear in their coefficients, so each is one solve with one minimum. Ogden
is a real nonlinear search, and measured on clean two-term synthetic data
with 24 restarts, **only half the starts reach the global optimum**. The
rest land on **eleven distinct local minima with relative residuals 0.008 to
0.014 — every one inside `MAX_RELATIVE_RESIDUAL`**, one reporting
`μ = [14778, 346]` against a true `[6000, 24000]`. A single-start Ogden fit
is a coin flip that returns a plausible curve either way.

So `MIN_START_AGREEMENT = 0.25` requires a restart consensus, and
`is_trustworthy` needs it in addition to the residual.

**Three more ways the coefficients stop meaning anything**, each measured
and each refused:

* *At a bound.* With 2% noise the curve is still good to 2.1% while `α₂`
  runs to its limit and `μ = [11866, 175198]` against `[6000, 24000]`.
* *Degenerate.* Two terms whose `α` collapse together — seen directly in the
  local-minimum sweep at (3.576, 3.575).
* *Redundant.* Fitting one-term data with two drives `μ₂` to exactly 0.0 and
  then reports an `α₂` of 0.693 that predicts nothing.

**Cross-checked against the existing code path.** Neo-Hookean is Ogden with
one term at `α = 2`, and fitting the same curve both ways gives `α = 2.0000`,
`μ = 2·C10`, and the *same* Young's modulus from two expressions that share
no code: `E = 1.5·Σμα` against `E = 6·C10`, agreeing to 1e-6.

**This was refused at `material_from_fit` for one session, then fixed
properly** (see "Ogden in Tier 2" below). Tier 2 had no Ogden energy and its
unknown-model branch falls back to neo-Hookean *silently*. That fallback
carries the same E, so it agrees where nothing is at stake and diverges
where the fit was worth doing:

| stretch | 1.2 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|
| Ogden / fallback | 1.047 | 1.171 | 1.508 | 2.005 | **2.663** |

A `Material` built from an Ogden fit would solve, look entirely normal, and
throw away the large-strain curve that was the reason to fit Ogden rather
than Yeoh. Refusing was the holding action; the energy is now implemented.

**Ogden in Tier 2** — *done*

`tier2._ogden_energy` implements
`W = sum (mu_p/alpha_p)(lam1^a + lam2^a + lam3^a - 3)`. Unlike every other
law here it cannot be built from `I1`/`I2`: it needs principal stretches, so
an eigendecomposition inside the JAX energy. The `material_from_fit` refusal
is lifted.

**The numerical hazard, measured.** `eigvalsh`'s derivative carries
`1/(lam_i - lam_j)`, which is 0/0 at repeated eigenvalues -- and **uniaxial
and equibiaxial states are exactly the degenerate ones**, along with the
undeformed state every solve starts from. The first derivative survives it;
the **Hessian-vector product returns NaN**, and Tier 2's Newton-CG is built
on `hessp`, so that is fatal rather than cosmetic.

The singularity is an autodiff artifact, not physics: for an isotropic
energy the eigenvector terms cancel and the limit exists. Splitting the
eigenvalues by delta and watching the HVP *in the degenerate subspace*:

| delta | 1e-12 | 1e-10 | 1e-8 | 1e-6 | 1e-4 | 1e-2 |
|---|---|---|---|---|---|---|
| hvp | 29.5559 | 29.5609 | 29.5609 | 29.5609 | 29.5634 | 29.8108 |

It converges rather than diverging. Below ~1e-10 subtractive cancellation
shows; by 1e-2 the perturbation biases the answer.
`OGDEN_EIGEN_PERTURBATION = 1e-8` sits mid-window, at ~1e-8 relative energy
error.

**Verified by exact equivalence.** Ogden with one term at `alpha=2`,
`mu=2*C10` *is* neo-Hookean with `C10` -- the same energy, one computed from
`I1_bar` and one from an eigendecomposition, sharing no code. On one mesh
under one load: **5.527534 mm both ways, ratio 1.00000000**.

**And it caught a real bug, mine.** `stiffness_scale` -- the per-element
factor that re-imposes the material field on a law whose coefficients are
single measured numbers -- was computed only for the three invariant-based
laws and left at **1.0 for anything else**, which now included Ogden. The
beam's mesh `mu` was 51724 against a coefficient reference of 50000, so the
Ogden solve came out **2.4% softer** and reported `converged=False`. Both
symptoms cleared together once the reference came from Ogden's own
small-strain modulus, `2G = sum(mu*alpha)` -- which reduces to `2*C10` at one
term with `alpha=2`, as it must.

2.4% is the dangerous size: wrong, but small enough to read as agreement.
And on a **graded** part the same bug would have discarded the material
field entirely, giving every element the same stiffness.

**Coefficients demonstrably reach the energy.** This has to be checked at
*matched* small-strain stiffness, because `stiffness_scale` normalises every
law to the element's shear modulus and so makes them agree at small strain
by construction -- an earlier version of this check expected a difference
there and was measuring the bug above rather than the law. Two laws with
equal `sum(mu*alpha)` but `alpha = 1.2` against `alpha = 6.0`: ratio **1.008
at stretch 1.01, 8.34 at stretch 2.5**. Through a full solve a two-term
Ogden departs from neo-Hookean monotonically with load -- 1.00002, 0.99751,
0.99523, 0.99302 across a 50x force range, stiffer, as an `alpha=4.2` term
should be.

**Ogden on P2** — *now verified; it did not work when first claimed shared*

Last session's note said the energy is shared "so it should work, but no P2
Ogden solve has been run". Running one found **two** faults, both of which
that assumption would have shipped.

*Shape.* Tier 2 passes `(elements,)` invariants and P2 passes
`(elements, quadrature)`, while `F` arrives flattened either way. The Ogden
branch returned a flat `(elements*quad,)` that broadcast against the
per-element scale into `(480, 1920)` colliding with `(480, 4)`. It raised
rather than going quiet — but only because 4 ≠ 1920; a quadrature count that
divided through would have produced a number instead.

*A duplicated guard that had already diverged.* `p2.py` carried its **own
copy** of the `stiffness_scale` logic, complete with the `else: ones`
fallback. Adding Ogden to Tier 2's list last session did not touch the copy,
so a P2 Ogden solve would have silently used a scale of 1.0 — the exact bug
(2.4% on a uniform part, material field discarded on a graded one) fixed
next door one session earlier, reintroduced by copy-paste. Now a single
`tier2._stiffness_scale` imported by both, with a test asserting `p2.py`
holds no second copy.

**Verified** on one mesh, one load: P2 Ogden(α=2, μ=2·C10) against P2
neo-Hookean(C10) gives **7.587426 vs 7.587427 mm, ratio 1.0000001**, and
Tier 2's exact 1.00000000 survives the reshape unchanged. A two-term Ogden
also runs on P2.

**`converged` was not a quality signal — now fixed, on both tiers.** Those
two P2 solves agreed to 1e-7 while reporting *different* flags, with the
neo-Hookean value bit-identical at 120 and 600 iterations. Chased down in
the next session and it was worse than a P2 quirk: see "The convergence flag"
under 2.3.

**Biaxial and planar data** — *done, and the finding is not the better fit*

`fit.stress(model, coeffs, stretch, mode)` covers all three of
`uniaxial`, `equibiaxial` and `planar`, and `fit.fit_modes({mode: (L, s)})`
fits one coefficient set across several at once. For Yeoh and neo-Hookean
the mode changes only the basis functions, so it stays **one least-squares
solve** — no starting guess, no local minimum, the property that makes those
two trustworthy here.

**Cross-checked nine ways.** Ogden at one term with `α=2`, neo-Hookean, and
Yeoh with the higher terms zeroed are the same material; across three laws
and three modes they agree to **0.00e+00**.

**What uniaxial-only data costs.** Truth was a three-term Ogden — fitting a
law to data generated from itself would prove nothing. A Yeoh fit to
uniaxial alone reports relative residual **0.0056** and `is_trustworthy`
True, then predicts:

| mode | mean error | at λ=2.2 |
|---|---|---|
| uniaxial | 1.69% | 1.004 |
| planar | 6.10% | 0.948 |
| **equibiaxial** | **16.21%** | **0.874** |

Equibiaxial is the mode a pressurised chamber wall actually runs in, and it
is where the fit is worst — under-predicting stress by 13% at stretch 2.2.

**The real result: multi-mode data does not fix the fit, it exposes the
law.** Adding equibiaxial improves that mode 16.2% → 10.0% but *degrades*
uniaxial 1.7% → 6.4%; the error is redistributed, not removed. What changes
is the residual: **0.0056 → 0.0905**, which is above
`MAX_RELATIVE_RESIDUAL = 0.05`, so `is_trustworthy` flips to **False**. A
three-parameter Yeoh cannot satisfy both modes at once, and single-mode data
had no way to reveal that. The value of biaxial data is finding out the law
is not good enough — at almost exactly the residual (0.095) that set that
threshold originally, for a neo-Hookean fit to a Yeoh curve.

Controlled: a Yeoh *truth* fitted by Yeoh across two modes recovers its
coefficients to **8.4e-14**, so the 0.09 is model inadequacy and not an
artifact of fitting across modes.

**Written into the code:** `MaterialFit.modes` records what was fitted,
`covers(mode)` answers whether a mode was exercised, and
`material_from_fit` **warns** when a uniaxial-only fit is turned into a
`Material`, quoting the 16.2% figure. A warning rather than a refusal
because uniaxial-only is the common case and still useful — the caller just
should not learn the number afterwards.

**Multi-mode Ogden** — *done, and more parameters made it worse*

`fit_modes(data, model="ogden")` routes to the restart search, sharing one
`_fit_ogden_modes` core with `fit_ogden`; a mode changes only which closed
form each residual uses, so every guard carries over unchanged.

**It confirms the Yeoh inadequacy diagnosis.** Yeoh could not span uniaxial
and equibiaxial for this rubber — residual 0.0905, refused. Ogden with more
parameters gets 0.0381 and halves the membrane error:

| fit | residual | agreement | flags | equibiaxial err |
|---|---|---|---|---|
| Yeoh | 0.0905 | — | — | 9.97% |
| **Ogden 2-term** | **0.0381** | 0.50 | at_bounds | **5.27%** |
| Ogden 3-term | 0.0476 | **0.04** | degenerate | 6.18% |
| control (Ogden truth) | **2.1e-16** | — | clean | exact |

So the 0.0905 really was the law running out of parameters, not the mode
stacking — and the control settles it: an Ogden *truth* fitted by Ogden
across two modes recovers its coefficients to 2.1e-16.

**"More terms made it worse" — recorded here last session, and it was
wrong.** Going 2 to 3 terms did raise the residual (0.038 → 0.048) and
collapse the restart consensus, but that was an artifact of the exponent
bounds, not a property of Ogden. See "Negative exponents" below: with the
negative branch reachable, three terms recovers this rubber **exactly**.

**Why even the good one is refused, and correctly.** The 2-term fit clears
the residual threshold but reports `at_bounds`. That is right: this rubber
has a **negative** `alpha` and `OGDEN_ALPHA_BOUNDS` starts at 0.1, so the
optimiser pushes to the edge and says so. The residual alone would have
passed it.

**Negative exponents** — *done, and it overturned last session's headline*

`OGDEN_ALPHA_BOUNDS` now bounds |alpha|; the sign is free. Real Ogden models
routinely use negative exponents and this rubber's truth has one at -2.0.

**A plain two-sided box walks straight into the singularity.** The strain
energy carries `mu/alpha`, so `alpha = 0` is infinite energy — while the
*stress* expression stays finite there, the term simply vanishing. Measured
with bounds (-10, 10): the fit returns `alpha2 = 0.0000` with
`mu2 = 5.9e10`, **improving** the residual (0.0381 → 0.0329) while producing
coefficients Tier 2 cannot evaluate at all. A better-looking number that is
physically unusable, and it was flagged only because an unrelated redundancy
guard happened to fire.

So the search never sees that region: each restart draws a sign per term and
constrains that term to `[lo, hi]` or `[-hi, -lo]` — a box per restart,
covering both branches across restarts. Signs of `mu` and `alpha` are tied
together so `mu*alpha > 0`, which is Drucker stability and is what makes a
negative exponent *usable* rather than merely reachable (the truth pairs
`mu = -8000` with `alpha = -2.0`).

**Results:**

| fit | before | after |
|---|---|---|
| rubber, 2 terms | 0.0381, pinned at bound, refused | **0.0176**, `alpha = -0.513`, trustworthy |
| rubber, 3 terms | 0.0476, consensus 0.04, refused | **exact** — recovers `[5.0, 1.3, -2.0]` |
| membrane error, 2 terms | 5.27% | **2.11%** |
| clean 2-term control | exact | exact |

**Two bugs of mine found on the way.**

*A regression from the multi-mode refactor.* The restart-consensus tolerance
floor had been changed from `1e-9 * scale` to a bare `1e-12`, but the
residual is now weighted (dimensionless), so that floor was effectively
zero. Agreement read 0.29 where it should read 0.62 — and the test only
asserts `>= 0.25`, so it passed by 0.04.

*A flaw in the sign-pattern search itself.* Global agreement is diluted by
`2**-terms`, since a restart on the wrong branch cannot reach the best
minimum however easy the landscape is. That took an **exact** three-term
recovery to 0.12 and would have refused it. Agreement is now counted among
restarts sharing the winning sign pattern, which measures the landscape
rather than the branch count.

**Found and not fixed: allowing the negative branch removed an accidental
guard.** A 2%-noise fit used to be caught by `at_bounds` — but only because
the optimiser was pinned for want of anywhere else to go. It now finds a
negative-branch solution that reproduces the noisy curve to 2.1%, agrees
across restarts, trips nothing, and reports `is_trustworthy` True while
carrying `mu = [10400, -6001]` against a true `[6000, 24000]`.
`well_determined` still marks three of four coefficients undetermined, which
is the real check. `is_trustworthy` is documented as certifying the *curve*,
never the coefficients — that was always the module's position, and it was
being propped up by luck.

**Not done:** no real measured biaxial dataset ships — every number here is
against a synthetic Ogden standing in for rubber.

**2.3 Substep-dependent equilibrium** — *fixed point derived and confirmed; which convergence is still open*

XPBD's `α/dt²` exists so the converged equilibrium does not depend on the
timestep — at convergence `λ = −C·dt²/α` and the force is `∇Cᵀλ/dt²`, so `dt`
cancels. Measured, it does not.

Iterations held at 200 so every substep converges, every run
`converged=True`:

| substeps | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| deflection | 1.6132 | 1.4161 | 1.3485 | 1.3241 |
| change | — | −13.9% | −5.0% | −1.8% |

Doubling *iterations* instead (32 substeps, 25→50) moves it **−1%**, so this
is not under-iteration.

**Ruled out by measurement, not argument:** not truncation (a 15× longer step
budget gives bit-identical answers), not total work (spread persists at
constant `substeps × iterations`), not the per-substep damping.

**It converges.** Through `convergence_study`: `converged=True`, monotone,
order **1.47**, extrapolating to **1.3103**. So substep count is a
*time-discretisation parameter* like mesh resolution — exact only as
`sub_dt → 0`. A real limitation, not a broken formulation.

**Practical exposure is ~1%, not 14%.** The −13.9% is the 4→8 doubling and no
preset uses it. Against the extrapolated limit `preview` (16) is **2.9%** out
and `accurate` (32) is **1.1%** — the tier used for considered work is within
about one percent of its own timestep-converged answer. Preset-to-preset the
gap is ~5%, but only ~1.8% of that is substeps; the rest is their differing
iteration counts (12 vs 25).

**The suspect was wrong, and the fixed point is now derived and confirmed.**
The recorded suspect — `λ` resetting every substep and discarding accumulated
constraint force — is **refuted**. Resetting `λ` per substep is standard XPBD
(it is a per-timestep multiplier), and the fixed point does not depend on it.

At an exact fixed point of `step()` the velocity leaving each substep is
zero, so the constraints must supply `Δ = −a(1−d)·sub_dt²`, while a converged
inner solve gives `Δ = M⁻¹∇C(−C·sub_dt²/α)`. Equating them:

    f·(1 − d) = ∇C·C/α

**`sub_dt` cancels exactly.** The scheme *is* substep-independent at a
converged fixed point, so the measured dependence is a convergence deficit,
not a formulation defect.

**Confirmed by measurement.** The fixed point predicts that removing damping
multiplies the answer by `1/0.98 = 1.0204`, applied **once** — against
`1/0.98ⁿ` (1.18 at 8 substeps, 1.91 at 32) if damping compounded per substep.
With rest required, at 8 substeps:

| substeps | d=0.02 | d=0 | ratio |
|---|---|---|---|
| 8 | 2.4749 (65 steps) | 2.5243 (**235** steps) | **1.0200** |
| 16 | 2.0814 (45 steps) | 2.1234 (**390** steps) | **1.0202** |

Against 1.0204 predicted — and, decisively, **the same ratio at both substep
counts**, which is exactly what "applied once" means. Compounding would have
given 1.18 and 1.38.

**Requiring rest was the whole difficulty.** The same comparison at a 60-step
budget gave **0.956 at 8 substeps and 1.316 at 32** — matching neither
candidate and disagreeing in direction with itself. Undamped runs need 235
steps against 65 at 8 substeps and 390 against 45 at 16, so removing damping
costs nearly an order of magnitude in settling time: a budget adequate for
one arm silently truncates the other, and the ratio then describes two
different transients. The same
contamination sank the attempt to identify *which* convergence is at fault:
raising iterations 50→200 shrank the 4-vs-16-substep spread from 128% to 24%,
which looks like the inner solve, except the 4-substep arm never reached rest
at either setting.

**The convergence flag** — *fixed; it was reporting the optimiser's opinion*

`Tier2Result.converged` was `bool(scipy_result.success)` on both Tier 2 and
P2. Measured on one cantilever, four genuinely converged solves against four
deliberately truncated ones:

| solver | iters | resid/load | scipy `success` |
|---|---|---|---|
| tier2 | 21 | 2.2e-09 | False |
| tier2 | 20 | 9.0e-08 | False |
| p2 | 32 | 9.7e-08 | False |
| p2 | 32 | 6.0e-08 | **True** |
| tier2 truncated | 2 | 6.1e+00 | False |
| tier2 truncated | 6 | 7.5e-01 | False |
| p2 truncated | 2 | 3.3e+00 | False |
| p2 truncated | 8 | 2.9e-01 | False |

`success` is True **exactly once**, on one of the converged runs while three
equally converged ones say False, and it never separates a converged solve
from one stopped after two iterations. Newton-CG reports "precision loss" on
a problem it has solved to 1e-9 of the applied load. A caller trusting that
flag rejects every good answer — worse than having no flag.

`converged` is now the **residual force as a fraction of the applied load**,
which is a statement about the physics rather than the optimiser's opinion
of itself. The two groups separate by six orders of magnitude, so
`CONVERGED_RESIDUAL_FRACTION = 1e-3` ("unbalanced force under 0.1% of the
load") is not a delicate choice. All eight cases now classify correctly.

**A second bug found on the way:** P2's `gradient_norm` was returning the
*non-dimensionalised* jacobian norm while the field is documented as
newtons — Tier 2 multiplies by `energy_scale/u_scale` and P2's copy never
did. P2 and Tier 2 residuals were silently incomparable. Same copy-paste
divergence as `_stiffness_scale` last session, so `_converged` is likewise
one shared definition with a test asserting P2 holds no second copy.

**Answered: it is the inner constraint solve.** Re-run with rest *required*
on every arm rather than assumed — the earlier attempt compared a settled
16-substep run against a 4-substep one that never reached rest:

| iterations | sub=4 | sub=16 | spread |
|---|---|---|---|
| 50 | 4.8013 (rest@105) | 2.0814 (rest@45) | 130.68% |
| 200 | 2.4414 (rest@80) | 1.9671 (rest@50) | 24.11% |
| 400 | 2.1897 (rest@75) | 1.9668 (rest@55) | 11.33% |
| 800 | **2.0704** (rest@70) | **1.9682** (rest@45) | **5.19%** |

**The asymmetry is the evidence, not the shrinking spread.** `sub=16` is
stationary by 200 iterations — 1.9671 → 1.9668, 0.015% — while `sub=4` is
still moving at 400 (10%). The two are not converging toward each other from
opposite sides; one arrived long ago and the other is still walking toward
it. Every bit of the spread reduction is the low-substep arm catching up.

**The mechanism follows from the compliance.** `α̃ = α/sub_dt²` grows as
`substeps²`, so more substeps means a *softer, better-conditioned*
per-substep constraint that Gauss-Seidel resolves quickly; few substeps
means a stiff one the same iteration budget cannot reach.

**Two earlier conclusions corrected.** "Holding substeps at 32 and doubling
iterations moves it −1%, so this is not under-iteration" tested the arm that
was *already* converged — 32 substeps is the softest per-substep problem in
the sweep. At 4 substeps the same test moves the answer 10%. And "substep
count behaves as a time-discretisation parameter" overstates it: a
convergence study over substeps at fixed iterations measures both effects
together.

**Practical consequence, written into the code:** substeps and iterations
are *coupled*. Lowering substeps to save work needs **more** iterations, not
the same number.

The spread roughly **halves with each doubling** of the iteration budget and
shows no sign of flattening — which is what a purely convergence-driven
spread looks like, where a real discretisation floor would appear as the
ratio tending to 1.

**Not claimed:** that the spread reaches exactly zero. `sub=4` was still
descending at 800 iterations, so 5.27% bounds any genuine
time-discretisation floor from above rather than measuring one.

`SolveResult.substeps` now carries the count, and a test pins the behaviour
— it will **start failing if someone fixes this**, which is the signal.


### 2.4 Which convergence is at fault: both, and they are coupled — 2.3 closed

2.3 derived the fixed point, confirmed `sub_dt` cancels exactly, and left one
thing open: *which* convergence produces the measured substep dependence. Its
attempt was contaminated — raising iterations 50→200 shrank the 4-vs-16
spread from 128% to 24%, "which looks like the inner solve, except the
4-substep arm never reached rest at either setting".

**Rest required on every row, one beam, one load:**

| iterations | n=4 | n=8 | n=16 | n=32 | spread |
|---|---|---|---|---|---|
| 25 | 16.593 | 4.909 | 2.029 | 1.515 | **90.9%** |
| 100 | 4.776 | 2.003 | 1.527 | 1.339 | **72.0%** |

**Neither convergence is the culprit alone.** Quadrupling iterations moves
n=4 by **-71.2%** and n=32 by **-11.6%**, so the inner solve is badly short at
coarse substeps and nearly converged at fine ones — while the substep spread
survives quadrupled iterations at 72%.

The mechanism ties them: a larger `sub_dt` makes `alpha/dt^2` smaller, the
constraints stiffer and each substep's inner solve harder. A coarse substep
count is penalised **twice** — once by the time discretisation, once by an
inner solve it has itself made difficult. That is why 2.3's reading was
ambiguous in both directions at once.

**Requiring rest is necessary and not sufficient**, which corrects 2.3's
"requiring rest was the whole difficulty" where it is carried past the damping
test. Every row above reported `converged=True`, including n=4/25 settling at
16.593 against a converged 1.339. The rest detector says the deflection
stopped changing between steps, not that it is right: a uniformly
under-converged step sequence is stable at a wrong value.

**Written into the code:** `MIN_USEFUL_SUBSTEPS = 16` with the measured table,
and `XPBDSolver` warns below it — naming that iterations cannot buy a coarse
substep count back, and that `solve_to_rest` will report converged anyway.
Silent at both presets and at the floor itself.

**Not done:** the deflections here run 1.3 to 16.6mm on a 60mm beam, so the
worst arms sit at 28% of length, well into large deflection, while the
converged corner is small-deflection. The *ordering* is unaffected — every row
is the same load — but the spread magnitudes are inflated by the badly
converged arms being in a different regime, and a smaller load would separate
that. Both presets raise substeps and iterations together, which is why they
behave; nothing here re-derives whether their particular pairs are optimal.


### 2.5 The substep error is relative, not a large-deflection artifact — 2.4's caveat closed

2.4 measured the substep/iteration coupling and flagged its own weakness: the
worst arm sat at 28% of the beam length, well into large deflection, while the
converged corner was small-deflection. So the spread magnitudes might have
been inflated by a regime difference rather than by convergence.

**The same grid at a tenth the load says the worry does not bite:**

| quantity | load 0.02 | load 0.002 |
|---|---|---|
| spread at 25 iterations | 90.9% | **91.3%** |
| spread at 100 iterations | 72.0% | **71.7%** |
| iterations x4 at n=4 | -71.2% | -72.7% |
| iterations x4 at n=8 | -59.2% | -59.2% |
| iterations x4 at n=16 | -24.7% | -24.3% |
| iterations x4 at n=32 | -11.6% | -11.0% |

Every relative figure survives a 10x load change to within about a point.

**And the response is linear through the badly converged arms**, which is the
direct test: the eight cells track the load ratio at **9.47x to 9.98x**
against 10x. If geometric nonlinearity were inflating the coarse arms, their
ratios would depart from the fine ones. Only one cell does — n=4 at 25
iterations, the 16.6mm arm, at 9.47x — and the other seven sit within 1.4% of
each other.

**So the convergence error is a fixed *relative* error and a gentle load is no
escape from it.** That is the practically useful half: a caller might
reasonably assume light loading sidesteps a coarse substep count, and it does
not.

**Written into the code:** `MIN_USEFUL_SUBSTEPS` carries the two-load
comparison, and the solver's warning says the error is relative so a gentle
load is no escape.

**Not done:** both grids are one beam, one material, one mesh. Load is the
only axis varied here, and whether the coupling has the same shape on a
different geometry — a pressurised part rather than a tip-loaded beam — is
untested. 2.3's fixed-point derivation says `sub_dt` cancels regardless, so
there is reason to expect it, which is not a measurement.


### 2.6 The substep coupling is milder under pressure — and bending is the hard mode for both tiers

2.5 closed its own caveat but left one: both grids were a tip-loaded beam, and
whether the coupling holds on a pressurised part was untested. 2.3's
fixed-point derivation has `sub_dt` cancelling regardless of load path, which
is an argument rather than a measurement. It matters because **every Tier 1
pneumatic result in this project is a pressurised part**.

The Lame thick-wall shell serves twice: pressurised, and carrying a closed
form, so this measures the coupling *and* which corner of the grid is right —
which the beam grid could not do.

| iterations | n=4 | n=8 | n=16 | spread |
|---|---|---|---|---|
| 25 | 5.027x | 1.574x | 1.143x | **78.0%** |
| 100 | 1.161x | **1.029x** | 1.119x | **11.4%** |

**The shape does not transfer.** At 25 iterations it matches the beam — coarse
substeps over-predict badly and converge as substeps rise, 78.0% against the
beam's 90.9%. At 100 iterations it does not: the substep dependence has all
but gone at **11.4%** where the beam still had **72%**, and what remains is
non-monotonic scatter rather than a trend.

The iteration sensitivity collapses far faster too — **-76.9%, -34.6%, -2.1%**
against the beam's -71.2%, -59.2%, -24.7%. So on a pressurised part iterations
largely substitute for substeps, and on a bending part they do not. My
registered prediction was that the shape would transfer; it does not.

**Which lines up with something measured independently.** 1.49 found Tier 2
reaching 0.72 of closed form in bending against 0.955 under pressure. Two
tiers, unrelated mechanisms — P1 shear locking there, substep/iteration
coupling here — and bending is the hard mode in both.

**Rest fires at the floor and means nothing.** Every row above rested at
exactly 25 steps, `REST_MIN_STEPS + 1`, while spanning 5.03x to 1.03x of the
closed form. A row 400% wrong reported rest at the earliest step the detector
allows, because a uniformly under-converged sequence sits inside
`REST_REL_TOLERANCE` immediately.

**Written into the code:** `MIN_USEFUL_SUBSTEPS` carries the pressurised
comparison and says the floor is bending-derived and conservative under
pressure; `REST_MIN_STEPS` records that firing at the floor is not evidence of
a settled answer.

**Not done:** `n=32` at 100 iterations. The 25-iteration row took 573s and the
100-iteration one was past 20 minutes when it was stopped; the conclusion
rests on the 11.4% spread across n=4-16 and a fourth point could only refine
it. Also unmeasured: whether the accurate preset's 32 substeps buys anything
over 16 on a pressurised part, which this suggests it may not.


### 2.7 `accurate`'s cost is its substeps, not its iterations — 2.6's inference refuted

2.6 closed by inferring that "the `accurate` preset's 32 substeps may buy
nothing over 16 on a pressurised part, which needs its own measurement rather
than an inference from three cells". It got the right instinct — measure it —
and the wrong direction. **The substeps are the only thing that buys anything.**

The 2x2 on the Lame thick-wall shell (8052 tets, analytic outer growth 0.86142
mm), with the two presets as opposite corners so each knob is isolated:

| substeps | iterations | preset | /Lame | err | sec |
|---|---|---|---|---|---|
| 16 | 12 | `preview` | 1.4507 | **45.1%** | 139 |
| 16 | 25 | | 1.1432 | 14.3% | 289 |
| **32** | **12** | | **1.0998** | **10.0%** | **276** |
| 32 | 25 | `accurate` | 1.1062 | 10.6% | 574 |

**Raising substeps helps at both iteration counts; raising iterations helps
only at 16.** At 32 substeps, 12 -> 25 iterations moves the answer 0.6 points
*the wrong way* — inside what a run terminated by a relative rest tolerance
resolves — for **2.1x the wall clock**. So `(32, 12)` is the whole of
`accurate` in half the time on a pressurised part.

The equal-cost comparison is the sharp one: **`(32, 12)` at 276s beats
`(16, 25)` at 289s**, 10.0% against 14.3%. Given a fixed budget, spend it on
substeps.

**This inverts 2.6's own reading**, which had iterations largely substituting
for substeps under pressure. That reading was taken at 16 substeps and fewer,
where it holds; it does not survive to 32. Both my registered prediction (that
the iteration axis would dominate) and 2.6's inference were wrong, in opposite
directions, from the same three cells.

**The 25-iteration row reproduced to four figures across sessions** — 2.6's
n=16 cell and this run's `(16, 25)` are both 1.1432, from separate runs — so
the grid is reproducible and not merely self-consistent.

**`QUALITY_LEVELS`' accuracy annotations are uniaxial-tension figures and
understate pressurised error by about 2x**: `preview` is documented "~20% too
compliant" and is **45.1%** out here; `accurate` is documented "~5%" and is
10.6%. The *direction* transfers — too compliant in both benchmarks — the
magnitude does not. A caller sizing a pneumatic part from the preset names is
reading the wrong benchmark, and every Tier 1 pneumatic result in this project
is a pressurised part.

**Written into the code:** `PRESSURISED_PRESET_ERROR` carries the measured
per-preset error with the full 2x2 and the knob isolation; `QUALITY_LEVELS`
now says its own figures are uniaxial and points at it.

Also fixed: the `MIN_USEFUL_SUBSTEPS` block added in 2.4 had been inserted
between `QUALITY_LEVELS`' `#:` docstring and its assignment, orphaning the
preset documentation from the presets since then. Moved below.

**Not done:** neither preset pair looks efficient under pressure. 2.6's
`(8, 100)` reached **1.029x**, better than anything in this grid, at the same
nominal projection count as `accurate` (800) and *below* `MIN_USEFUL_SUBSTEPS`.
Those are different runs and not a controlled comparison, so it is a lead
rather than a result — but if it holds, the efficient direction under pressure
is fewer substeps and far more iterations than either preset offers, and the
bending-derived floor is actively pointing the wrong way. 2.6's `n=32` at 100
iterations, still unmeasured, is the cell that would settle it.


### 2.8 The agreement with Lame is a crossing, not convergence — 2.7's lead killed

2.7 ended with a lead worth acting on: 2.6's `(8, 100)` reached **1.0288x** of
the Lame closed form — better than every cell of the preset 2x2, at 8
substeps, *below* `MIN_USEFUL_SUBSTEPS`. If real, the efficient direction
under pressure is fewer substeps and far more iterations than either preset
offers, and a bending-derived floor is steering pressurised work away from its
best corner.

It reproduced to four figures across **three separate runs** (2.6, and twice
here). It is still wrong.

2.6's 100-iteration row reads n=4: 1.161, n=8: **1.029**, n=16: 1.119 —
non-monotonic *through* 1.0, which is the cancelling-errors signature rather
than convergence. Lame is linear, so a converged solve has a
pressure-independent ratio. A tenth of the load:

| corner | 2 kPa | 20 kPa | change | strain at 2 kPa |
|---|---|---|---|---|
| `(8, 100)` | 0.8297 | 1.0288 | **-19.4%** | 0.36% |
| `(32, 12)` | 0.9226 | 1.0998 | **-16.1%** | 0.40% |

**Both corners sweep through 1.0** — over-predicting at 20 kPa, under-
predicting at 2 kPa. So 1.0288 is where that corner's curve crosses at that
pressure, and the floor stays at 16.

**The ranking reverses with the load**, which is the practical harm rather
than a tidiness point. At 20 kPa `(8, 100)` is 2.9% out against `(32, 12)`'s
10.0%; at 2 kPa it is 17.0% against 7.7%. Three times apart at both ends, in
opposite directions. "Which setting is most accurate under pressure" has no
answer that does not name a pressure — and 2.6 and 2.7 both ranked settings at
a single pressure.

**Which end is trustworthy is the opposite of which end looks good.** Lame is
a small-strain linear solution, most valid at 2 kPa (0.4% strain) and least at
20 kPa (4.4%). At the pressure where the closed form is in its own domain,
Tier 1 **under**-predicts growth by 8-17%. The flattering agreement sits
exactly where the target is least entitled to be believed. This is also the
opposite sign to `QUALITY_LEVELS`' "too compliant", a uniaxial reading: under
pressure the direction of the error itself depends on the load.

**My registered prediction was wrong in its mechanism.** I predicted the ratio
would *climb* as the load fell, on the theory that a hyperelastic material
stiffening at 4.4% strain was being scored against a linear form. It fell
instead — the opposite sign — so that mechanism is refuted. Stiffening would
depress the high-pressure reading, and the high-pressure reading is the high
one. What the data show is a positive, load-growing compliance error sitting
on top of a load-independent under-prediction of roughly 8-17%.

**Written into the code:** `LAME_RATIO_BY_PRESSURE` carries the sweep, the
reversal, and the note about which end is in Lame's domain;
`PRESSURISED_PRESET_ERROR` is now labelled a 20 kPa figure rather than a
preset accuracy; and the `MIN_USEFUL_SUBSTEPS` docstring no longer says the
floor is conservative under pressure on the strength of that 1.03x — the
sentence that would have licensed going below it is replaced by the crossing.

**Not done:** where the crossing actually falls, and whether it moves with
mesh resolution. Two pressures a decade apart establish that it exists and
bracket it; they do not locate it. The mechanism behind the residual
under-prediction at small strain is also unidentified — Tier 1 already carries
a separate recorded under-prediction on pressure-driven deflection, and
whether these are the same effect is untested.

**Process note:** the first attempt ran 20+ minutes with no output at
`max_steps=3000`; at ~24s/step that cap is a 19-hour run. Killed and re-run
bounded at 60 steps with the step count printed. The light `(8, 100)` row then
rested at 55 steps where every row of 2.6 rested at 25, so the cap was doing
real work and not merely trimming.


### 2.9 The shell benchmark was never the problem Lame describes — 2.6-2.8 corrected

`TIER1_PRESSURE_UNDERPREDICTION` records that a number of exactly this kind
was wrong once before: it read `(2.0, 4.4)` "over-predicts" and was really
`(0.09, 0.13)` "under-predicts". What caught it was not a better solve but an
**invariance** — on a spherically symmetric problem the exact displacement is
purely radial, and Tier 1's non-radial motion was larger than its own radial
mean.

2.6, 2.7 and 2.8 all divide a mean outer growth by the Lame form on a shell
anchored by a `FixedSupport` **box across its bottom**. Lame assumes spherical
symmetry. A box on one side is not that, and the same invariance was never
run. It should have been.

| polar angle | 0-30 | 30-60 | 60-90 | 90-120 | 120-150 | 150-180 |
|---|---|---|---|---|---|---|
| ratio, 20 kPa | 2.089 | 1.804 | 1.402 | 0.868 | 0.316 | **0.059** |
| ratio, 2 kPa | 1.891 | 1.549 | 1.204 | 0.728 | 0.216 | **0.028** |

**A 35x pole-to-pole spread at 20 kPa and 68x at 2 kPa, whose mean lands at
1.084 and 0.921.** Non-radial rms was 0.82x the radial mean at 20 kPa and
1.05x at 2 kPa, on a problem where it is exactly zero. The agreement to within
10% of a closed form was an average over a field the clamp had distorted.

**Anchoring the whole outer surface** — `Selector("sphere", {..., "outside":
True})`, which exists for exactly this and whose docstring says so — changes
the picture completely:

| | clamped | symmetric |
|---|---|---|
| ratio at 20 kPa | 1.0839 | 0.4516 (capped, a bound) |
| ratio at 2 kPa | 0.9206 | 0.4818 |
| load dependence | **-16.1%** | **+6.7%** |
| pole-to-pole spread | 35x / 68x | 2.0x / 1.9x |

**So 2.8's crossing is substantially the clamp.** With a boundary condition
the closed form describes, the ratio sits at 0.45-0.48 at both pressures and
never approaches 1.0, so there is nothing to cross. 2.8's conclusion — that
the agreement was not accuracy — stands and is if anything understated; its
diagnosis of *why* was wrong.

**What survives from 2.6-2.8.** The growth figures are reproducible (three
runs agree to four figures) and the *relative* comparisons between solver
settings on identical geometry still describe the solver. What does not
survive is every claim of the form "N% from the closed form", including
`PRESSURISED_PRESET_ERROR`'s 45.1% and 10.6%, and 2.7's "which corner is
closest". Those needed the closed form to describe the problem, and it did
not.

**A real number, as a by-product.** On the symmetric setup Tier 1 reaches
0.45-0.48x at resolution 16, against 0.09-0.13x on record at resolution 10-12.
The shortfall narrows sharply with resolution — roughly 2x rather than 8-11x
— which reconciles two numbers in this repo that differed by 8x and were
never compared. The incoherence does not narrow: non-radial rms is still
2.4-3.6x the radial mean at 16.

**Written into the code:** `CLAMPED_SHELL_POLAR_SPREAD` carries the polar
table and the lesson; `TIER1_PRESSURE_BY_RESOLUTION` carries the resolution
trend; `PRESSURISED_PRESET_ERROR` is marked retracted as a closed-form
distance; `LAME_RATIO_BY_PRESSURE` records that its crossing is mostly the
clamp; and the runtime pressure warning now tells a caller to anchor the whole
outer surface when scoring against a symmetric closed form, and that a
one-sided support yields a mean near 1.0 that looks like agreement.

**Not done:** the symmetric 20 kPa row hit a 60-step cap without resting, so
0.4516 is a lower bound — the conclusion only needs it to be far from 1.0,
which a bound establishes, but the figure itself is soft. The symmetric setup
is also *less* coherent in relative terms (non-radial rms 2.4-3.6x the mean
against the clamped 0.82-1.05x), which is unexplained and means neither setup
yields a per-node pressure number worth quoting. Whether the resolution trend
continues past 16 is unmeasured.


### 2.10 Three candidate corrections to the pressure benchmark; two die to cheap checks

2.9 left "why is the symmetric setup *less* coherent" as an open mechanism
question, and last fire's lesson was that I answer those by proposing a
mechanism instead of first asking whether the number means anything. So this
fire audited the measurement before explaining it.

**A. "The mesh is not the nominal shape." Refuted by volume.** With no solve
at all, the node radii in the selector bands run 11.665-14.843 mm (nominal 14)
and 19.049-22.191 (nominal 20), with means of 13.616 and 20.511 — implying an
effective wall of 6.9 mm rather than 6.0 and a closed form **1.170x** the one
in use. That is a 17% systematic under every ratio in 2.6-2.9, and it is
wrong. Summing tet volumes gives 22134.8 mm^3 against a nominal 22016.3 —
**1.005x** at resolution 16, 0.980x at 12. The meshed body *is* the nominal
body. Volume is the right invariant here precisely because it does not care
how nodes are sampled. Solving the outer radius from the volume instead of
from a band mean gives 19.839 mm and a correction of **1.045x**, which is what
survives: Tier 1 at resolution 16 moves 0.4821 -> 0.4615, not to 0.412.

**B. "The incoherence is a rigid drift." Refuted by decomposition.** A rigid
translation registers as non-radial rms 0.82x its own magnitude with a radial
mean of exactly zero — it mimics incoherence perfectly while contributing
nothing to the quoted number, which made it a good candidate. It is not the
cause: the cavity's rigid translation is 0.0027 mm and explains **1.0%** of
the displacement variance. Removing it moves non-radial rms from 2.39x to
2.37x the radial mean. Tier 1's incoherence under pressure is genuine
per-node scatter and stays unexplained.

**C. "A radius band is not a surface." This one holds.** The benchmarks select
"the cavity" as `radius < inner + 1.0`, which is a band containing interior
nodes, and `u(r)` is not flat across it — in the anchored-outer case it is
exactly zero at `b`:

| r mm | 14.00 | 14.25 | 14.50 | 14.75 | 15.00 |
|---|---|---|---|---|---|
| u(r), % of surface | 100.0 | 93.8 | 87.8 | 82.1 | **76.7** |

A node 1 mm into the wall genuinely moves 76.7% as far as one on the surface,
so the band mixes true displacements differing by **23%** and biases the mean
**down**. The fix is per-node scoring against `u(r_i)` at each node's own rest
radius rather than a band mean against `u(a)`.

**Written into the code:** `PRESSURE_BAND_DISPLACEMENT_DROP` carries the
profile and the fix; `REFUTED_PRESSURE_CORRECTIONS` carries both dead
candidates with the numbers that killed them, so neither is re-derived; and
the runtime pressure warning now tells a caller to score per node.

**Not done:** the per-node rescoring is described but not applied — doing it
needs the displacement field from each benchmark solve, and the recorded
figures would all shift upward by an unmeasured amount. Tier 1's genuine
incoherence is still unexplained, with the two obvious candidates now
eliminated. The symmetric 20 kPa row from 2.9 remains a capped lower bound.


### 2.11 The per-node scorer, applied — and it overturns 2.10's sign

2.10 specified the fix for the band-averaging defect and did not apply it,
which left the docs asserting the recorded figures were biased without saying
by how much or even reliably in which direction. This applies it.

**`softcad/sim/closed_form.py`** now holds `shell_displacement` (both boundary
conditions — anchored outer and traction-free, which are different problems
and were mixed up in 2.6-2.8) and `score_shell`, which compares each node
against the closed form at **its own rest radius** instead of averaging a band
and dividing by `u(a)`. `band_mean_ratio` reproduces the old recipe on purpose,
so the gap between them stays measured rather than asserted.

**The check that decides it uses no solver.** Hand both scorers the exact
analytic field:

| scorer | on the exact field |
|---|---|
| `score_shell` | **1.000000** (sd 2.3e-14, exact to 6.1e-15) |
| `score_shell`, half the field | **0.500000** |
| `band_mean_ratio` | **1.1202** |

A scorer that cannot return 1.0 on the closed form scores nothing, and the old
recipe misses by **12.0%** on an answer that is exactly right. Nothing here
can inherit a solver error, because no solver runs.

**2.10 had the sign backwards.** It recorded that the band biases the mean
*down*, reasoning that the extra nodes sit outward in the wall where `u` is
smaller. They do not: the band's nodes are centred at radius 13.616, mostly
*inside* 14, where `u` is larger. The 23% drop across the band was correct
arithmetic attached to the wrong population, and the bias is upward.

**It is not a fixed factor.** On the real 2 kPa solve the same comparison
gives **1.0608**, not 1.1202, because the bias depends on how the measured
field is distributed across radii and the solver's field is not the exact one.
So the recorded figures are overstated by somewhere in that range and there is
no single number that corrects them.

| | band mean | per node |
|---|---|---|
| Tier 1, res 16, symmetric, 2 kPa | 0.4818 | **0.4542** |

**And the scatter is larger than the mean**: sd **0.5061** on a mean of
0.4542, 111% of it, across 398 nodes. The band mean was not merely biased —
it was quoting a central value for a distribution with no useful centre. That
is the same failure mode as the 35x pole-to-pole spread in
`CLAMPED_SHELL_POLAR_SPREAD`, reached by a different route.

**Written into the code:** the module above; `BAND_MEAN_BIAS_ON_EXACT_FIELD`
carrying both bias figures, the corrected 0.4542 and the scatter;
`PRESSURE_BAND_DISPLACEMENT_DROP` corrected for the sign error it shipped.
`score_shell` also **refuses to speak for a region it cannot resolve** — near
an anchored surface the expectation is exactly zero, so a per-node ratio
divides by nothing; those nodes are dropped, and dropping most of them warns
rather than quietly reporting on the remainder. The drop threshold references
the peak over the whole shell, not over the selection, because scaling to the
selection would let a sliver against the anchor pass by being uniformly
negligible.

**Not done:** only the resolution-16 symmetric 2 kPa figure has been rescored.
The clamped figures in 2.6-2.8 are not worth rescoring — their boundary
condition is wrong independently, and per-node scoring cannot repair that. The
per-node scatter exceeding the mean means Tier 1 still has no per-node
pressure number worth quoting at any resolution, and its cause remains the
open question from 2.9 with both obvious candidates eliminated in 2.10.


### 2.12 The valence hypothesis is untestable on this mesh — radius and valence collinear at 0.953

2.11 left Tier 1 with no per-node pressure number worth quoting: mean 0.4542,
sd 0.5061, scatter 111% of the mean. 2.9 asked why, and 2.10 eliminated rigid
drift (1.0% of variance) and the effective-geometry story (refuted by volume).

A third candidate was already written into this codebase and never tested
against the per-node ratios — `MIN_LOADED_VALENCE`, whose docstring says a
node on too few tets "takes its full share of the pressure with almost nothing
to resist it, and becomes the peak displacement without meaning anything".

**Measured, per-node ratio by tet valence:**

| valence | n | mean | sd | sd/mean |
|---|---|---|---|---|
| 1-3 | 36 | 0.1165 | 0.4314 | **3.70** |
| 4-7 | 54 | 0.4193 | 0.4011 | 0.96 |
| 8-11 | 126 | 0.4464 | 0.4407 | 0.99 |
| 12-15 | 80 | 0.4478 | 0.5084 | 1.14 |
| 16+ | 102 | 0.6065 | 0.5845 | 0.96 |

Low-valence nodes are genuinely disordered, but **filtering them does not
rescue the number**: sd/mean is 1.03 at valence >= 4, 1.03 at >= 8 and 1.04 at
>= 12, against 1.11 unfiltered. Valence accounts for **19.5%** of the
variance. It also has the wrong sign for the recorded mechanism — those nodes
*under*-shoot at 0.1165 rather than becoming the peak.

**And the hypothesis cannot be settled on this mesh at all.**
`correlation(valence, radius) = +0.953`; mean radius climbs 12.288 -> 12.779
-> 13.292 -> 13.905 -> 14.700 straight across those bands. Since the per-node
ratio divides by `u(r)`, which varies steeply with radius, a valence trend and
a radius trend are the same variable here. The under-shoot is partly this:
low-valence nodes have a mean expected displacement 1.41x the rest, which
deflates their ratio by 1/1.41 before any solver behaviour.

**A separate defect surfaced.** Those 36 nodes sit at a mean radius of
**12.288 mm**, 1.7 mm inside a nominal 14 mm cavity — outside the material,
where `u(r)` is an extrapolation that fails silently by returning a larger
expected value. Across the whole selection, **73% of the nodes called "the
cavity" lie inside the nominal cavity radius**; the meshed surface sits
systematically inward, which is consistent with 2.10's volume check (the
*volume* is nominal to 0.5% because both surfaces shift inward together).

**Excluding them is right and is not a correction.** Restricting to the
material band moves the mean 0.4542 -> 0.6080 and sd/mean 1.11 -> 0.95, which
looks like progress and is not: the 108 surviving nodes are essentially the
102 nodes of the top valence band (mean 0.6065), reached by the collinear
variable a second time. One selection effect seen twice, not two corroborating
results.

**Written into the code:** `score_shell` now excludes nodes outside the
material band and warns, having been checked to still return 1.000000
(sd 2.1e-14) on the exact analytic field — a guard that moves a known-correct
answer is a bug, not a guard. `ShellScore.usable` and `USABLE_SCATTER = 0.5`
record when a mean is worth quoting; the bar sits well below 1.0 deliberately,
because a threshold at 1.0 would pass 0.95 and fail 1.03 while both describe a
distribution whose scatter is the size of its own centre.

**Not done:** Tier 1's per-node pressure scatter remains unexplained after
four candidates — rigid drift, effective geometry, node valence and the
extrapolated nodes. Separating valence from radius needs a mesh where they are
not collinear, which this geometry does not provide: the faceted cavity puts
poorly-connected nodes at small radius by construction. A structured or
sphere-conforming mesh would decorrelate them. Not attempted.


### 2.13 The second solver exonerates the mesh — and the recorded shortfall does not reproduce

2.12 concluded the valence question needed a mesh where valence and radius are
not collinear, which is a large build. There was a cheaper and more decisive
test that had never been run: **the second solver on the same nodes**. Tier 1
and Tier 2 fail differently by construction — XPBD projects positions by mass,
Tier 2 minimises a global energy — so if the faceted mesh produces the scatter
both should show it, and if only one does the mesh is exonerated.

Identical mesh (3312 tets, resolution 12), identical cavity nodes, identical
boundary conditions, identical load, identical scoring:

| tier | n | mean | sd | sd/mean | non-radial | sec |
|---|---|---|---|---|---|---|
| 1 | 60 | 0.5920 | 0.6217 | **1.05** | 1.740 | 144 |
| 2 | 60 | 1.2052 | 0.1762 | **0.15** | 0.247 | 4 |

**Tier 2 is 7.2x tighter and 7.0x more coherent on the same nodes.** So
neither the mesh nor the per-node scoring produces the scatter — it is Tier 1's
position projection. That closes the question 2.9 opened, after four candidates
that all asked what was wrong with the *measurement* rather than which
component was at fault.

**The verification anchor failed, and that is the second finding.**
`TIER1_PRESSURE_UNDERPREDICTION` records 0.09-0.13 at this resolution and Tier
2 at 0.79-0.82. Rebuilt exactly as its docstring specifies:

| tier | per-node in-band | band mean (old method) | recorded |
|---|---|---|---|
| 1 | 0.5920 | **0.7572** | 0.09 |
| 2 | 1.2052 | **1.3169** | 0.79-0.82 |

The old method on this setup gives 0.7572 against a recorded 0.09 — **8.4x
out**, so the gap is not the scoring method. The description is missing
something that mattered: a different cavity-node selection, resolution 10
rather than 12, another material or another pressure. Until that is found the
pair is **not independently reproducible**, and it was being quoted in a
runtime warning on every pressure solve as a measured fact.

**Written into the code:** `TIER_SCATTER_ON_ONE_MESH` carries the two-tier
comparison, which is a controlled within-run result and does not depend on the
disputed figure at all; `TIER1_PRESSURE_UNDERPREDICTION`'s docstring records
the non-reproduction with both rebuilt numbers; and the runtime warning now
says the figure does not reproduce and should be read as a direction rather
than a magnitude, since it may overstate Tier 1's error by an order of
magnitude. The coherence claim in that warning is independently supported by
the table above and is still stated plainly.

**Not done:** what in the docstring's setup differs from the rebuild is
unidentified — resolution 10 is the obvious first thing to try, and a
different cavity-node selection the second. Tier 2 sits at **1.2052**,
over-predicting per node by 21%, which is its own unexplained result and was
not the subject here. And the mechanism inside Tier 1's projection that
produces the scatter is still unknown; what this fire establishes is only
which component owns it.

## Phase 3 — make it a design loop

**3.1 Parameter sweeps** — *done*

`sim.sweep.parameter_sweep(solve_at, values, alternate_solve=)` varies a
design parameter and reports the response, its **log-log exponent**, and
whether the trend exceeds the sweep's own numerical noise.

**The confound this exists for:** `compare_materials` holds one mesh fixed so
the mesh cannot contribute. A *geometry* sweep cannot — change a wall
thickness and the mesh changes with it. A smooth rising curve is persuasive
whether or not it exceeds discretisation error, so `alternate_solve` re-runs
each point at a second resolution and `trustworthy` requires the response to
span 5× the resulting floor. Omit it and `trustworthy` is **False**: an
unmeasured noise floor is not a small one.

**Why the exponent.** Structural responses are power laws — beam deflection
`t⁻³`, hoop stress `t⁻¹` — so an exponent is checkable against theory where
a raw curve is not.

Verified against the closed form. A cantilever swept 8→22 mm:

| | value |
|---|---|
| measured exponent | **−2.73** |
| analytic composite (bending + shear) | **−2.918** |
| bending-only theory | −3.000 |

6% from the right theory. The composite matters: at L=64 with t up to 22 the
beam is stubby enough that the `t⁻¹` shear term shifts the exponent, and
comparing against −3 would have made a correct answer look 9% wrong.

Noise floor 0.29 — large, worst at the thinnest section — and the trend
spans 14.7, clearing it 50×.
**3.2 Inverse design** — *done for a single parameter*

`sim.inverse.solve_for_target(solve_at, target, bounds, response_noise=)`
runs the design loop backwards: "what thickness gives 1mm of tip deflection?"

**Why this is more dangerous than a sweep.** A root-finder always returns a
number — it cannot fail loudly. An unreachable target walks to an endpoint; a
noisy response gets sixteen digits quoted on a quantity known to two; a
non-monotone response yields one root of several with no mention of the rest.
All three render as a clean answer. So three guards, each measured:

* **Unreachable → raises**, naming the achievable range. "The response spans
  only [0.005, 0.625]" is actionable; a silently clamped endpoint is not.
* **Undetermined → `uncertainty`**, from `noise / sensitivity` plus half the
  final bracket. The search *stops* once the response across the bracket
  drops into the noise instead of bisecting further, which is precision
  manufactured rather than found. On a flat response this halts in ≤4 solves.
* **Non-monotone → flagged.** Every midpoint is checked against its bracket,
  free of extra cost. On `(t-3)²` targeting 20 it finds 7.461 against a true
  7.472 — *correct*, and still refused, because with a turnaround inside the
  bracket it cannot know which root it landed on.

**Bisection, not Newton or secant**, despite each evaluation being a full
solve. Secant divides by a difference of noisy values, and that step is
least stable exactly where the response is flattest — which is where the
answer is least determined to begin with.

**Verified by a cross-resolution round trip.** Target taken from a
resolution-10 solve at 14mm, search run at resolution 8, so the truth is
genuinely perturbed by discretisation rather than exact by construction:

| | |
|---|---|
| recovered | **13.25 mm** in 7 evaluations |
| true | 14.0 mm |
| error | 0.75 mm, inside the stated **0.96 mm** band |
| relative uncertainty | 7.3%, inside the 10% bar |

**The error is a bias, not scatter**, and that changes how the noise figure
must be chosen. Resolution 8 is stiffer than 10 (1.0705 against 1.2286 at
14mm), so reaching a target set by the finer mesh needs a *thinner* beam:
the search sits consistently below the truth rather than wandering about it.
Using the largest local disagreement (0.182) leaves 22% of the band spare;
using the value at the root (0.148) leaves 9%. A conservative noise figure
is doing real work, and a best-case one leaves nothing for the bias. Written
into the module rather than here.

**Multi-parameter inverse design** — *done*

`sim.inverse.solve_for_targets(solve_at, targets, guess)` solves several
parameters against several targets at once, by Levenberg-Marquardt rather
than bisection: bracketing does not generalise past one dimension.

**Checked against bisection, which is why it waited.** On a one-dimensional
problem both methods apply and must agree — measured, the gradient result
lands within bisection's own uncertainty band, recovering `t = 4.0` to 1e-6
where bisection stops at its tolerance of 4.0016.

**Two failure modes bisection never had:**

*Under-determination.* Fewer targets than parameters leaves a **family** of
solutions; the optimiser returns one, hits every target exactly, and nothing
about it looks wrong — no residual to inspect, no bracket to fail. Refused
rather than reported, with the message saying to add targets or hold
parameters fixed.

*Parameters that trade off* — the multi-dimensional flat response. With
`[a+b, a+1.0001b]` the sum is pinned sharply and the difference barely at
all, and two confident numbers still come back.
`MAX_JACOBIAN_CONDITION = 100` catches it: at that conditioning a 1%
response error is a 100% parameter error, which is where "use 14.0mm and
60mm" stops being a design.

**A bug found by two reported numbers contradicting each other.** The first
`uncertainty` solved `J du = dr` for one chosen noise vector and reported
0.001 relative uncertainty beside a condition number of 4e+04 — because the
vector picked lay along the well-conditioned direction. Noise is a ball, not
a direction, so the tolerance is now the worst case over it,
`sum_i |J^-1_ji| eps_i`:

| problem | condition | relative uncertainty |
|---|---|---|
| ill-conditioned | 4e+04 | [25.0, 100.0] |
| well-conditioned | 4.38 | [0.001, 0.001] |

**The gradient path** — *machinery built and verified; the Tier 2 wiring is
not, and the premise needed correcting*

This item said "Tier 2 is differentiable, so analytic derivatives are
available". **Measured, that is imprecise in the way that matters.** The
*energy* is differentiable — it is how the solver gets its gradient and
Hessian-vector products — but the *solution map* `p -> u(p)` is not:
`solve_static` minimises through `scipy.optimize`, and `jax.grad` applied to
it raises `TracerArrayConversionError`, because scipy calls `__array__` on a
traced array. No amount of JAX inside the energy changes that.

What *is* available is the implicit function theorem. At equilibrium
`R(u,p) = dE/du = 0`, so differentiating the condition rather than the
solver gives `dJ/dp = -(dJ/du)^T K^-1 dR/dp`. Both pieces come from JAX on
the energy alone, and one linear solve covers **every** parameter — against
one nonlinear solve per parameter for finite differences.

`sim.adjoint.adjoint_gradient` implements it, **verified against finite
differences through real re-solves**. Sweeping the FD step gives the
textbook U — truncation above, roundoff below — with the minimum at 1e-5:

| step | 1e-4 | **1e-5** | 1e-6 | 1e-7 |
|---|---|---|---|---|
| relative difference | 2.1e-4 | **8.0e-11** | 5.8e-10 | 5.0e-01 |

The floor is the finite-difference side's, not the adjoint's — an adjoint
carrying its own error would have flattened the curve at that error instead.

**The guard is that the identity only holds at equilibrium.** Handed a state
10% from the solution it returns a gradient wrong by about 5% — plausible,
not obviously broken. `adjoint_gradient` measures the residual it was given
against the load scale and refuses, at the same bar
`tier2.CONVERGED_RESIDUAL_FRACTION` uses.

**Wiring it into Tier 2: found a reason not to, and a bug on the way.**
Setting out to extract the energy from `solve_static` so the adjoint could
use it, reading the setup raised a question worth answering first — and the
answer changes what an adjoint over coefficients would even mean.

**A Tier 2 solve is invariant to the coefficients' magnitude.**
`_stiffness_scale` divides `mu / reference_mu`, and `reference_mu` is the
shear modulus those same coefficients imply — so the magnitude cancels.
Measured on a cantilever, deflection against `C10`:

| C10 | 10 000 | 25 000 | 50 000 | 200 000 |
|---|---|---|---|---|
| deflection | 4.232981829 | 4.232981835 | 4.232981835 | 4.232981835 |

Identical to nine figures, while doubling the mesh's E halves the deflection
as it should. The same holds for Yeoh scaled ×10 and Ogden with every `mu`
×3. What survives is the **ratios** — Yeoh's C20 alone moves the answer, and
Ogden's `alpha` does.

So the material's E governs the stiffness, and the coefficients supply only
shape. A caller turning a knob labelled `C10` sees no change and no error,
and **an adjoint with respect to an absolute coefficient would be
identically zero** — which is worth knowing before building one.

**And Mooney-Rivlin was solving too stiff.** Its small-strain shear modulus
is `2(C10 + C01)`, but the reference used only `2*C10`, leaving the C01 term
unnormalised. Every law reduces to the same small-strain stiffness given the
same E, so at small strain they must agree — and they did not:

| C01 | 0 | 4 000 | 10 000 |
|---|---|---|---|
| ratio to neo-Hookean, before | 1.000000 | **0.894** | **0.773** |
| after | 1.000000 | 0.999953 | 0.999902 |

12% and 29% too stiff, with nothing in the deflection looking wrong. Fixed;
the residual 0.01% afterwards is the genuine I2-vs-I1 difference at finite
strain rather than scaling. **Seven of eight regression cases are
bit-identical** across the change — neo-Hookean, Yeoh, both Ogdens, graded,
pressure and P2 — and only Mooney moved, by +11.72%.

**Wired into Tier 2** — `tier2.modulus_gradient(mesh, bcs, result,
response)` gives `dJ/dk` for a converged solve, where `k` scales the
material's modulus.

**With respect to E, not the coefficients**, because last session measured
that a solve is invariant to the coefficients' magnitude — `C10` cancels
against `_stiffness_scale`, so an adjoint over it is identically zero. What
drives the solve is `E`.

**The energy is exactly linear in `k`.** `mu`, `bulk` and `stiffness_scale`
are all proportional to `E`, so the strain energy is too — every term but
the inversion barrier, which is inactive at equilibrium. That turns the
parameterisation into one multiplication rather than a reassembly.

**`_assemble` extracted, and the extraction verified as behaviour-neutral.**
Baselines were captured first across five constitutive laws, a graded
material, a pressure BC and P2: **8 of 8 bit-identical** afterwards. The
solver and the gradient now share one definition rather than two.

**Verified three ways.** Against the closed form (`dJ/dk = -J` at `k=1`
while deflection goes as `1/k`): ratio **0.9983**. Against finite
differences through real re-solves: **0.9996** — tighter, and it should be,
since finite differences measure the same nonlinear system where `1/k`
assumes exact linearity. And the gradient is negative, as a stiffer material
must be.

**A flag that lied, in the safe-looking direction.** `adjoint_gradient`'s
default budget of 500 CG iterations stopped at a linear residual of 1.4e-5
and reported `trustworthy=False` — on a gradient already correct to 5.8e-10.
A nearly incompressible solid needs most of its degrees of freedom in CG
steps: 579 for a 375-DOF mesh, more than the dimension because of rounding.
The budget now scales with the problem. A flag that makes a caller discard a
good answer is the same failure as one that passes a bad answer.

**Also still true: it does not help geometry parameters at all.** A wall
thickness changes the mesh, and remeshing is not differentiable by any
route — the adjoint applies to material parameters on a fixed mesh, which
is a smaller set than "inverse design" suggests.
**3.3 Stress concentration** — *location and scaling done; magnitude is not
Tier 1's to give*

`sim.strain.strain_report(vertices, tets, positions)` gives peak principal
strain, where it is, and how concentrated. Works off `positions`, so both
tiers feed it on the same vertex set.

**Engineering strain, not Green-Lagrange.** Datasheets quote elongation at
break as a percentage — Ecoflex 00-30 at 900% — and that is `L/L0 - 1`. The
Green-Lagrange measure a finite-strain formulation carries internally is
`(L²-1)/2`, which at 100% strain reads **1.5 against 1.0**. Reporting the
wrong one would condemn parts that are fine, against a datasheet number, and
look plausible doing it.

**Rotation invariance, via `C = FᵀF`.** Measured at 4e-16 for a 40° rotation.
The small-strain tensor's failure here is nastier than it looks: on a *pure*
rotation its error is entirely compressive (`cos θ - 1`), so a tension-only
peak reads a clean zero and nothing shows. Combine rotation with real stretch
— what an actuator does — and it surfaces as **under-reporting**:

| rotation | true peak | small-strain | error |
|---|---|---|---|
| 0° | 0.500 | 0.500 | 0.0% |
| 15° | 0.500 | 0.461 | −7.9% |
| 30° | 0.500 | 0.345 | −31.0% |
| 40° | 0.500 | 0.229 | **−54.2%** |

Under-reporting is the dangerous direction: it declares a part safe that is
not, and a curling finger rotates well past 40°.

**What Tier 1 delivers, verified:**

*Location* — bending theory puts the peak at the root on the outer surface.
Measured z=10.4 on a beam clamped below z=6 (first 15% of a 70 mm span) and
|x|=4.43 against a 5.06 surface. The root surface/neutral-axis ratio is 2.37,
not the ~12 linear-in-x bending suggests, and that is *correct* for a
principal strain: bending strain vanishes on the neutral axis but shear is
largest there.

*Scaling* — peak/force over an 8× range: 1.000, 0.998, 0.993, 0.983. Flat to
1.7%, drifting gently down, which is the geometric stiffening a real
large-deformation solve should show.

**What it does not deliver: the magnitude.** Refined 6/8/10/12 the peak went
0.00775, 0.01047, 0.01226, 0.01148 — 6.8% still moving at the finest pair,
and the value *reverses*. `converged=False`.

**The diagnosis is not what I assumed.** The expectation was that the peak
fails because it is a single-element extremum, and that the p95 — resting on
hundreds of elements — would be well behaved. It is **worse**: 9.7% final
change, turning around at the same refinement. Two statistics with entirely
different single-element sensitivity failing together and reversing in the
same place is not peak noise; it is the whole strain field moving, because
Tier 1 stair-steps its boundary and refining changes the part's *shape*, not
just its discretisation — worst exactly at the surface where bending strain
peaks.

Also worth flagging: `convergence_study` reported **order 4.53** on that
sequence. A linear-tet displacement solve cannot converge at fourth order, so
a flattering order is the tell that the sequence reversed rather than settled.

`magnitude_trustworthy` requires a second resolution and is False without
one; `PEAK_CONVERGENCE_CHANGE = 0.05` is set from what a fatigue number needs
(life goes as a high power of strain amplitude), and Tier 1 does not meet it.

**Fatigue: still blocked, now on a measured margin rather than an assumed
one.** The blocker said cycles-to-failure "waits on either P2 or a
conforming mesh clearing the convergence bar". P2 was never tested. Measured
on a 60mm cantilever refined 4/5/6/7 (grid mesh, so the stair-stepping is
identical across tiers):

| | changes | order | converged |
|---|---|---|---|
| Tier 2, linear tets | 0.154 → 0.122 → **0.119** | **−0.63** | no |
| **P2** | 0.201 → 0.040 → **0.025** | 2.88 | no, by 0.5pp |
| P2 p95 | 0.535 → 0.056 → 0.014 | **8.94** | *reported yes — see below* |

**Linear tets do not converge in peak strain at all.** 12% per refinement,
changes barely shrinking, and a **negative** observed order — the
differences are not decreasing. That is stress-singularity behaviour at the
clamped edge: refining resolves more of a peak with no finite limit.

**P2 is dramatically better and still misses**, at 2.5% against the 2% bar
with a plausible order of 2.88. So fatigue stays blocked — but the margin is
half a percentage point, not the open question it was, and a conforming mesh
or one more refinement level would likely close it.

**And P2's p95 reported converged, wrongly.** 1.4% final change, changes
shrinking monotonically — but the values go 0.0298 down to 0.0282 then back
up to 0.0286, and that reversal shrinks the last difference by cancellation
rather than by settling. The observed order of **8.94** is the tell.

`ORDER_PLAUSIBILITY_CEILING = 4.0` now refuses it: a degree-`p` displacement
element converges at order `p+1` at best (3 for quadratic) and a strain is a
gradient of that, so lower still. Session 24 hit the same artifact at order
4.53 and recorded "an implausibly good order is a warning"; two independent
occurrences is why it is a guard now rather than a note. It catches what
`monotone` cannot — those changes *were* shrinking. Richardson extrapolation
refuses an implausible order too.

`sim.pneumatic.fill_report(...)` gives fill time from tube resistance,
chamber capacitance and source capacity — and says **which** of them binds.

**This entry used to read "flow through tubing sets actuation speed far more
than material does". That is wrong**, measured on this project's own 12 mL
PneuNet chamber:

| | time to 60 kPa |
|---|---|
| 2 m of 2 mm tube | 5.6 ms |
| 2 m of 1.5 mm tube | 104 ms (95% of step) |
| pump at 2 L/min | **385 ms** |
| pump at 0.5 L/min | **853 ms** |

The source's flow capacity dominates by ~69×. For any tubing a person would
actually use, sizing the tube to speed up a slow actuator is the wrong
change. `dominant` names the binding term rather than returning a bare time.

**The linearisation point was wrong and a second method caught it.** Checked
against numerical integration of the exact compressible fill
`dP/dt = (Ps²-P²)/(2RV)`:

| source | ambient reference | mean(source,target) reference |
|---|---|---|
| 80 kPa | 1.57× | 0.93× |
| 150 kPa | 1.90× | 0.93× |
| 300 kPa | 2.63× | 0.95× |

Ambient is not just less accurate, it is wrong in a way that **grows with
source pressure**; the mean reference holds flat to 7% across a 4× range.
Flat is the claim — a ratio drifting through 1.0 would be two errors
cancelling at one operating point. The exact ODE's `(Ps+P)/2` coefficient is
why the mean is the right choice, so this is a derivation confirmed by
measurement rather than a fitted fudge.

**Three guards on the linear model, each checked rather than assumed:**

*Turbulence*, and it is self-referential on purpose: Reynolds is computed
from the model's **own** predicted fill, so a laminar model predicting a
fill fast enough to be turbulent has refuted itself. The unrestricted 2 mm
tube does exactly that; behind a 2 L/min pump the same tube runs at Re 1412
and is genuinely laminar.

*Choking*, at `(2/(γ+1))^(γ/(γ-1))` = 0.5283 for air — so filling from
atmosphere chokes above **90.5 kPa gauge**, inside the range soft actuators
run at. Above it mass flow stops depending on downstream pressure and the
`∝ ΔP` model over-predicts flow.

*Compliance.* A soft chamber expanding is extra capacitance, not a
correction: a chamber that doubles at 60 kPa has **2.69×** the rigid
capacitance. Pass `dV_dP`; the solver can supply it by differencing cavity
volume at two pressures.

**Units are a guard, not a convention.** This module is SI while the rest of
the project is mm, and 12000 mm³ passed as m³ is off by 10⁹ while still
returning a plausible number of seconds. Volumes and diameters outside
physical plausibility are refused, with the converted value in the message.

`fill_time` is reported as a **bound**, not a number: the two bottlenecks are
not independent, so the truth is between `max(tube, source)` and their sum.

**Cavity volume** — *done, and it needed a mesher bug fixed first*

`tetmesh.cavity_volume(vertices, tets)` measures the enclosed volume of a
part's internal chambers, which is what `dV_dP` has to be differenced from.
`cavity_surface_faces` / `outer_surface_faces` split the boundary shells,
sharing one `_surface_components` rather than two copies of the union-find —
duplicated logic between two callers has diverged three separate times in
this project.

**The mesher emits exactly half its tets inverted.** 1536 of 3072 on a box,
15282 of 30564 on a hollow sphere — systematic, a property of the Kuhn
subdivision. `surface_faces` winds triangles from fixed local orderings,
which give outward normals only for a positively oriented tet, so **half its
triangles are wound backwards**.

Invisible for as long as the only consumer was a double-sided renderer, and
fatal to any surface integral: the signed volume of a 20 mm box came out
**−2e-13 instead of 8000**, the inward and outward halves cancelling almost
exactly. `oriented_surface_faces` corrects the winding against each parent
tet's volume sign; `surface_faces` keeps its old behaviour with the defect
documented on it.

**Verified against closed forms** on a mesh that knows nothing about
spheres — shell of radius 10 around a cavity of radius 6:

| | measured | analytic | ratio |
|---|---|---|---|
| outer | 4185.79 | 4188.79 | **0.9993** |
| cavity | −903.40 | −904.78 | **0.9985** |

Plus an exact check independent of the mesher: a unit cube as twelve
triangles encloses 1.0 to 1e-12.

**The sign is kept, not taken away.** Faces wind outward *from the solid*,
so a cavity encloses a **negative** volume and the outer skin a positive
one. `abs()` would hide a caller who passed the wrong shell, and at a cavity
that sign is the difference between inflating a chamber and collapsing it.

**`dV_dP`** — *done, and it only exists in a regime*

`pneumatic.cavity_compliance(volume_at, pressures)` measures a chamber's
`dV/dP` by solving it at several pressures and differencing the cavity
volume, returning SI so it drops into `chamber_capacitance`.

**Compliance is a property of the chamber only where the response is
linear**, and the plateau test is what says so. On a hollow sphere
(shell r=10, cavity r=6, E=300 kPa):

| pressure | 1 kPa | 2 kPa | 5 kPa | | 20 kPa |
|---|---|---|---|---|---|
| dV/dP mm³/kPa | 15.106 | 14.956 | 15.183 | | **40.55** |
| dV/V₀ | 1.65% | 3.27% | 8.29% | | **89%** |

Flat to **1.5% across a 5× range**, then **2.7× larger** at 20 kPa where the
chamber has nearly doubled — the wall thins as it inflates and geometric
stiffening takes over. `MAX_COMPLIANCE_SPREAD = 0.05` refuses to call that a
compliance. It matters because `chamber_capacitance` cannot tell the two
apart: fed the 20 kPa slope it over-states capacitance, and so fill time, by
about a fifth.

**The first attempt at verifying it was my own test design.** I measured at
20 kPa and got an E-halving ratio of 1.39 against a theoretical 2.0, and
nearly recorded that as a solver problem. The 91% volume change should have
told me immediately that nothing there is linear.

**In the linear regime it is still 1.58, not 2.0.** Halving the modulus
multiplies the measured compliance by 1.579 / 1.598 / 1.638 at 1 / 2 / 5
kPa — and it does **not** approach 2.0 as pressure falls, so this is the
tier and not the regime. That is 0.79 of exact scaling, which sits inside
Tier 1's documented **0.73–0.94** band for ranking under pressure: the known
degradation showing up in a new measurement rather than a fresh defect.
Written into the function: use it to compare chambers, not to quote an
absolute fill time.

**Exhaust / venting** — *done*

`pneumatic.vent_report(...)` estimates blowdown, and it is not a fill run
backwards.

**There is no pump on the way out.** `fill_report` exists largely to say
that a source's flow capacity dominates a fill by an order of magnitude, so
tubing choice barely matters there. Nothing supplies flow during exhaust —
the chamber empties on the pressure it already holds — so venting is
**resistance-limited** and the tube that was irrelevant for filling is the
whole story. Halving the bore multiplies vent time by exactly 16.

**Which half of the cycle is slower is a property of the pump, not the
part.** Measured crossover at **15 L/min** on the 12 mL chamber through 2 m
of 2 mm tube, from 60 kPa:

| pump | fill | vent | slower |
|---|---|---|---|
| 0.5 L/min | 853 ms | 28.5 ms | fill |
| 2 L/min | 213 ms | 28.5 ms | fill, by 7.5× |
| 10 L/min | 43 ms | 28.5 ms | fill |
| 60 L/min | 7.1 ms | 28.5 ms | **vent** |

**A worse linear model than the fill, and structurally so.** Checked against
numerical integration of `dP/dt = -(P²-Pa²)/(2RV)`. A fill holds the source
fixed so the exact coefficient `(Ps+P)/2` moves over a narrow range and one
reference matches it flat to 7%; a blowdown sweeps the chamber from `P0` to
ambient, so that coefficient varies 1.44× at 90 kPa and **no reference is
flat**:

| reference | 20 kPa | 40 kPa | 60 kPa | 90 kPa |
|---|---|---|---|---|
| ambient | 1.031 | 1.060 | 1.089 | 1.130 |
| ambient + P0/2 | 0.938 | 0.886 | 0.840 | 0.783 |
| **ambient + P0/4** | **0.982** | **0.965** | **0.949** | **0.925** |

`P0/4` is chosen as the closest, not as a fit, and the docstring says to
treat a vent time as good to ten percent where a fill is good to a few.

**The same two guards carry over**, since it is the same restriction and the
same compressible flow: choking above 90.5 kPa gauge (the chamber is
upstream now, so the threshold is reached from the other side), and the
self-refuting turbulence check — an unrestricted 2 mm tube empties this
chamber at Re 10563, so the laminar resistance its own answer came from does
not apply.

**Multi-chamber networks** — *done*

`pneumatic.network_fill_report(chambers, ...)` fills `N` identical chambers
through one shared supply run. **They do not fill independently**: each
chamber drawing flow drops the pressure at the junction the others see.

By symmetry every chamber sits at the same pressure, so the network reduces
exactly to

    tau = (N * R_supply + R_branch) * C

— linear in `N` with an intercept. The shared run is what couples them; a
design with all its resistance in the branches scales for free.

**Verified three ways.** Against direct integration of the coupled network
*without* assuming symmetry (ratios 0.998–0.999 across N = 1, 2, 5, 10), and
against both limits, which are exact rather than approximate:

| | slowdown at N = 1, 5, 20 |
|---|---|
| no shared run | 1.000000, 1.000003, 1.000013 |
| no branches | 1.0000, 5.0000, 19.9999 |

A real PneuNet sits between: five chambers on 1 m of 3 mm supply and 0.3 m
of 2 mm branches fill **2.59×** slower than one — neither the naive 1× nor
the worst-case 5×.

**And on a real machine the coupling is masked.** With a 2 L/min pump the
source binds and the air required scales exactly with the chamber count, so
five chambers take exactly **5×** as long and the 2.59× tube coupling never
surfaces — it is two orders of magnitude below the binding term. Worth
knowing before optimising a manifold: the sophisticated effect is real and
the simple one is what you feel.

## Phase 4 — make it deliverable

**4.1 Engineering report** — *done*

`report.Report(...).to_markdown()` exports geometry, material, loads,
results and the accuracy envelope they sit in.

**This is the feature most likely to undo the rest of the project.** Every
module here has spent effort attaching limits to numbers — `trustworthy`,
`magnitude_trustworthy`, `well_determined`, `noise_limited`, `converged` —
and a report is exactly where those get stripped. A value under a title,
beside a unit, in a clean table, reads as a result, and nothing in the table
remembers its noise floor was never measured. So the guards are documentary,
and they are the point:

* A `Quantity` **requires a `basis`**. There is no code path that puts a bare
  float in a report.
* `trustworthy=None` means *nobody checked* and renders as unchecked, not as
  fine. Unknown is not a pass — the same reasoning that makes an unmeasured
  noise floor not a small one.
* Unqualified quantities are marked **on their own table row**, not in a
  footnote: a footnote does not travel with a copied row.
* `certifiable` is False unless every quantity was explicitly verified, and
  False for an empty report — a vacuous `all()` would make the emptiest
  document the most certifiable one.

**The envelope was prose and is now data.** Tier 1's 0.36–0.56 band lived in
three docstrings and this file; nothing could cite it programmatically, which
is the very failure this project keeps writing guards against.
`TIER_ENVELOPES` carries each tier's measured band, what it was measured
against, and the caveats that travel with any number from it. A report for a
tier with no measured envelope is refused.

**Verified by a no-laundering invariance**, since a document has no closed
form:

| check | result |
|---|---|
| value survives rendering | worst relative drift **2.0e-06** |
| mark appears **iff** unqualified | exact, all cases |
| envelope band + all caveats rendered | 5 of 5 |

**And the end-to-end result is the honest one.** Built from real objects with
nothing rigged, **2 of 5 quantities come back unverified** — the strain peak
because no second resolution was supplied, the fill time because 150 kPa is
choked. A report of this project's current tiers is *not certifiable*, and
says so above the results table rather than below it.

Adapters (`strain_quantities`, `fill_quantities`, `sweep_quantities`,
`inverse_quantities`) exist so the flag is **derived from the measurement
rather than chosen by the caller** — a caller picking `trustworthy` by hand
picks the flattering value. A test pins that the same strain field reported
with and without a second resolution yields different flags.

**HTML export with figures** — *done; PDF deliberately not*

`Report.to_html()` emits a self-contained page, and `report.line_chart` an
inline SVG for `Report.figures`. No PDF writer and no plotting library: a
browser prints the page to PDF, and adding `matplotlib` to draw four lines
would be the largest dependency in the project.

**A second renderer is a second chance to drop the qualification**, so every
guard is re-checked in HTML: the mark on each unqualified row, the
uncertifiable banner *before* the results table, and the values surviving at
`%.6g`.

**And HTML adds a failure markdown does not have.** An unescaped `<` opens a
tag and a browser swallows everything to the next `>`. A basis reading
"valid where strain < 0.05 & mesh is fine" would lose its qualification —
not corrupted, **absent** — which is precisely the laundering this module
exists to prevent, arriving through the renderer instead of the caller.
Every field is escaped, and a test asserts both that the markup characters
are gone *and* that the words after them survive.

**Self-contained is a checked property**, not an aspiration: no `<script>`,
no `<link>`, no `http` reference except the SVG namespace. A report emailed
as one file must not fetch anything, or a reader offline gets a different
document from the one that was reviewed.
**4.2 Cure shrinkage and mold compensation** — *done*

`fab.shrinkage.compensate(part, s, kind)` enlarges a part so the cured
casting lands on the drawn geometry. Pass the result to `two_part_mold`, not
the nominal part.

**The trap is the datasheet, not the arithmetic.** Shrinkage is quoted both
linearly and volumetrically, and for small strains volumetric is very nearly
**three times** linear:

| linear | 0.10% | 0.50% | 1.00% | 2.00% |
|---|---|---|---|---|
| volumetric | 0.300% | 1.493% | 2.970% | 5.881% |
| ratio | 2.997 | 2.985 | 2.970 | 2.940 |

A 3% volumetric figure entered as linear asks for 1.031x instead of 1.010x —
**+2.07 mm on a 100 mm part**, everything too big, rendering as an entirely
ordinary mold. So `kind` is **required with no default**: there is no safe
guess, and naming the convention forces a look at the datasheet. A "linear"
figure above 5% is refused outright with the volumetric conversion in the
message.

**The form is `1/(1-s)`, not `1+s`.** They agree to first order and differ by
`s²` — 0.09 mm on a 100 mm part at 3%, inside a mold register's fit
tolerance. `ShrinkageCompensation.round_trip_error` reports it: 1.1e-16 for
the exact form.

**A real bug, found because the first check was too weak.** Verified by the
invariance `cure(compensate(x)) == x` on the actual zero level set. A
`tight_bounds` version of the same check reported **exactly 0.000e+00** while
the level set was **2.6e-3 mm out** — the sampling quantisation was present
on both sides of the comparison and cancelled itself.

The cause: `compensate` and `cure` each estimated the part centre from
grid-sampled bounds, and from *different* geometry (nominal vs enlarged). Two
quantised estimates differing by `e` scale about different points, which does
not compose to the identity — the round trip keeps about `(k-1)·e`.
`part_centre` now refines the bounds by bisecting the level set, and the
residual goes to **0.000e+00** at every shrinkage tested including 4.5%.

Also checked against the closed form rather than only against itself, since
an inverse pair can both be wrong and still round-trip: the compensated face
sits at `centre + 10·factor` to **~1e-6 mm**, the underlying box field's own
level-set precision.

**Scaling about the origin also translates the part** — a chamber drawn at
`center=(0,0,35)` scaled 1.01 about the origin lands at 35.35, moved relative
to the parting plane and registration pins. `compensate` scales about the
part's own centre; measured shift 0.000e+00 against 0.389 mm for the naive
form.

**Stated, not detected:** this assumes *free isotropic* shrinkage. A real
part grips cores and corners, shrinks anisotropically and retains residual
stress. Right for a part that releases cleanly, wrong for one pulling off a
deep core, and the tool cannot tell them apart.
**4.3 Fabrication checks** — *undercuts and minimum wall done; draft
remaining*

`fab.wall.minimum_wall(part)` finds the thinnest wall by medial-axis
sampling of the SDF: distance into the solid is `-phi`, its ridge is the
medial axis, and twice the distance there is the local thickness.

**The 26-neighbour ridge test is the difference between working and not.**
Every convex edge has a bisector plane where the distance is maximal *along
one axis* while still rising toward the interior, so an axis-only test
reports the near-zero distances beside every edge. On a 20 mm cube:
**19.62** with 26 neighbours, **0.571** with 6.

**Verified against closed forms** — slab thickness, cube, sphere diameter:

| part | truth | found | error |
|---|---|---|---|
| box 3 mm | 3.00 | 2.873 | −0.18 spacings |
| box 8 mm | 8.00 | 7.810 | −0.27 spacings |
| cube 20 | 20.00 | 19.619 | −1.00 spacings |
| sphere r=5 | 10.00 | 9.670 | −1.73 spacings |

All err **low**, the safe direction for a manufacturability check, and the
residual is first order in spacing: the error/spacing ratio for the 3 mm box
is identical to six decimals across five resolutions.

**What it cannot do, measured.** A feature thinner than the sampling is not
reported as thin — it is *absent*, and absence looks like a thick part. A
0.25 mm fin on a 12 mm block at 0.86 mm spacing reports **11.7 mm**, 47×
too thick. And it was **stable across two refinements** (11.660, 11.746,
agreeing to 0.7%) before collapsing at the next, so a two-mesh convergence
check would have read it as settled.

**A constant that looked usable and was not.** A fin centred on a grid plane
is detected down to **0.2963** of the spacing — identical to four decimals
across five resolutions. That is an alignment artifact: moved 0.37 mm
off-grid or tilted 23°, the same fin scatters between 0.0084 and 0.2448, and
some of those detections are the wedge where fin meets block rather than the
fin. `MIN_RESOLVABLE_SPACINGS = 2.0` is therefore conservative against a
measured best case of 0.30, precisely because alignment cannot be assumed.

**The check is asymmetric, and no resolution fixes it.** A failure is
conclusive; a pass is not. Measured: the 0.25 mm fin returns
`certifies(2.0) == True` against a 2 mm process minimum — the process limit
clears the resolvable floor so the guard does not fire, while the violating
feature is eight times finer than the grid. Proving no wall thinner than `P`
exists would require resolving every size below `P`. `explain()` therefore
never says "clears" on a pass; it says *nothing thinner found*, names the
blind spot, and calls it absence of evidence. Pinned by a test rather than
hidden, so closing it would break that test and lead to the reasoning.

**Draft angle** — *done*

`fab.mold.draft_angles(part, parting)` reports the signed draft across the
surface: `arcsin(n . d)` with the same sampling `detect_undercuts` uses.
A wall parallel to the draw has 0 degrees and cannot release however cleanly
it passes an undercut check; a negative angle *is* an undercut, so the two
functions measure one fact and keep different halves of it.

**Verified against exact geometry, two ways.**

*A sphere*, where the normal is radial so draft is `90 - polar angle` over
the whole surface, not just at a few faces: **max error 0.001°**, mean
0.0003°.

*A cube rotated φ about y*, whose faces must land at 0, ±φ and 90−φ — which
tests the sign as well as the magnitude, one side wall gaining draft while
the opposite becomes an undercut. Every cluster median is exact to 0.01° at
φ = 5, 15, 30, accounting for 96–98% of samples.

**The minimum must not be the decision, and that is measured rather than
assumed.** A cube rotated 30° has a worst true draft of exactly −30°. The
5th percentile reports **−30.000**; the **minimum reports −34.24**, a 14%
overshoot. `detect_undercuts` already records why: a discretely sampled
surface always carries grazing-angle points near the parting line whose
numeric normal is ambiguous, and those sit at zero draft by construction, so
a minimum would report 0 for every part ever checked — including a cone.
`DRAFT_PERCENTILE = 5.0` and `passes()` decides on it.

**Cross-checked against the undercut detector**, which measures the same
geometry keeping only the sign: the share of surface with negative draft
matches its reported undercut fraction to 0.05.

**Note on what was *not* used as a check.** `extrude(taper_angle=)` and
`transform.taper` are scale-based domain warps, not per-wall draft offsets —
their own docstrings say so — so a taper angle in does not equal a draft
angle out, and using one as a closed form would have validated the check
against a coincidence.

## How this gets built

The discipline that has caught every real bug in this project so far, and the
one worth keeping:

1. **Closed form where one exists.** Cantilever, Lamé, uniaxial.
2. **Invariance where none does.** Symmetric input must give symmetric output;
   flipping a cause must flip the effect. This is what catches a PneuNet.
3. **A second solver.** Tier 2 checks Tier 1. They fail differently.
4. **Change the load and see if the ratio holds.** A real linear regime shows
   a *plateau*; agreement that sweeps through 1.0 as you vary the load is two
   errors cancelling, not accuracy.
5. **Write the envelope into the code**, not just the docs — warn above the
   stiffness ceiling, refuse `preview` for ranking. A limit that only exists
   in a README gets used past anyway.

The five rules above all answer one question: *how do I know this number is
right?* They are good rules and they caught real bugs. They are also the whole
explanation for why `Contact` was finished and never plumbed into the UI —
nothing in them points at a user.

The measurable result is in this file's own history. Sessions 88–110, a fifth
of the project, are entirely about the measurement apparatus: noise floors,
thread pinning, reproducibility, iteration caps, substep convergence, with no
user-facing capability added. Sessions 99, 101, 102, 106, 108, 109 and 110 each
refute a previous session's headline, and 110 kills the lead 109 created.
Rule 4 generates questions faster than it closes them and has no stopping
condition. So, four more:

6. **A finding closes when it is written into the code.** Reopen it only when a
   specific new capability depends on the answer. Without this, rule 4 is an
   infinite regress — a ratio can always be re-measured at one more resolution.
7. **Every session leaves one thing a user can do that they could not before**
   — or says in its first line that it is a validation session. No more than
   two validation sessions in a row.
8. **When an assumption would reorder the roadmap, stop and ask.** The four
   questions under "Questions that would change this order" went unanswered for
   110 sessions because the rubric told the loop to assume rather than ask.
   They are worth more than the last twenty sessions combined.
9. **Before committing, every command in the README must have been run on this
   machine.** Not "should still work" — run. This one gate is what catches a
   README command that names an interpreter path that only exists on one OS, or
   a documented call that raises the wrong error.

**A physics claim that reaches no user is not a shipped feature.** Rules 1–5
are the first half of that sentence. Rules 6–9 are the second.
