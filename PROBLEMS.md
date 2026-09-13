# PROBLEMS.md — what is not working

State of the repo on 2026-09-13.

Deliberately a date and not a commit hash: the previous version of this line pinned
`174521e` and went three days and 145 commits stale without anyone noticing, and a hash
written here is wrong the moment the commit that writes it lands. Sections carry their own
dates where a finding was measured on a particular day. When this file disagrees with the
code, the code is right.

Ordered by whether it is *broken*, *unfinished*, *known-wrong*, or *deferred on
purpose*. The last category is here so it stops being rediscovered as a bug.

Nothing in this file is a plan. `instructions_mary.md` holds the build order and
`PRODUCT.md` holds the target architecture.

---

## A · Broken right now

Things that are supposed to work and do not.

### A1 · The solve tier completed, once, locally — and found one real defect

For most of this project's life the physics-validation tier had never produced a single
successful result. Three runs on GitHub, three non-results:

| Run | Outcome |
|---|---|
| 2026-09-09 nightly | killed by its own 180-minute cap at **48%** |
| 2026-09-10 nightly | cancelled at 3h00m40s |
| 2026-09-10 manual (`34474280908`) | shard 1 failed; never completed |

Raising the timeout could never have fixed it: 48% in 174 minutes extrapolates to about
**six hours**, which is GitHub's hard per-job ceiling. The suite roughly doubled when the
M-P plan landed and the cap never moved.

Both nightlies recorded failures nobody could name. pytest writes its summary — and its
`--junitxml` — only at session end, and both runs were SIGTERMed before reaching it, so the
**four `F` marks** visible in the progress dots pointed at names that existed nowhere.

**Fixed as of `174521e`:** the tier is split across four runners and `tests/conftest.py`
appends each failure to `SOLVE_FAILURE_LOG` the instant it happens. That makes the failures
*visible*. It does not repair them.

**Completed 2026-09-12, on this laptop, in 3h51m of wall clock.** `scripts/solve_tier.py`
runs it in four resumable chunks, one `subprocess.run` each, in a plain sequential loop;
the chunks themselves recorded 7454s, 4002s, 852s and 1518s, which is 3h50m26s — the rest
is per-chunk process startup. The figure this replaced, 3h17m, was never anything's sum;
it also escaped into the cron prompt that drives the build loop, which is outside this
repo and still says it. That is the first end-to-end
result the tier has ever produced, and it cost nothing — the three GitHub attempts above
are why the nightly was removed rather than given a bigger cap.

**One failure, and it was worth the 3h51m.**
`tests/test_api.py::test_a_trustworthy_comparison_still_certifies` went red in chunk 1 and
passed on its own, which made it look like flakiness and was something worse: a validation
tier whose result depends on execution order validates nothing, because a green run means
the order happened to be favourable.

Diagnosed 2026-09-12 (queue #108 → #116). `peak_coherence` measures how far the peak
displacement sits from its neighbours **as a ratio**, so it is scale-free: the same field
rescaled by 1e-15 scores identically. Its only guard is an exactly-zero field. The spike
check runs on every frame a comparison solves, *including the undeformed one*, where the
displacement is numerical noise — and noise has no shape, so it scores whatever noise
scores. Four independent noise fields at peak ~3e-12 scored 1.01 to 1.11 against a limit of
0.5. The MAGNITUDE of that noise shifts by five orders with what else is loaded in the
process — `xpbd.py` records the same frame at peak 7.70e-06mm in a bare process and
1.76e-11mm with the package imported — and because the metric is scale-free the score stays
above the limit either way, at 0.53 and 0.89. **That pair is not the order-dependence.** It
is the evidence that magnitude does not decide the outcome, which is why no magnitude floor
works.

**The order-dependence is the failing test's own undeformed frames, and it does have a quiet
arm.** Queue #123's per-solve data: in the failing run those two frames score 0.9283 and
0.7476, both above the 0.5 limit; in the control run "the same two solves" score 0.330 and
0.334, both below it. Same frames, same code, different process state, opposite verdicts.
That is the whole of it.

Two corrections this section has had to make about its own evidence, kept because a reader
will otherwise repeat them. An earlier version said "the quiet arm does not exist" — true of
the 7.70e-06/1.76e-11 pair above, where both arms warn, and false of the pair that actually
made the tier order-dependent. And an earlier version sourced the order-dependence to test
22's coherence, on the strength of #123's prose; **that attribution is disputed by #123's own
evidence block**, which reads "the same two solves scoring 0.330 and 0.334" — the failing
test's own, in the control arm. That one sentence is the whole of the dispute and it is
enough to stop anyone asserting the attribution, but it does not settle it either way.

Two things it is NOT supported by, recorded so the next reader does not lean on them. #111
and #115 list "0.3341, 0.3301" under "Passing-run quiet solves", which looks like
corroboration and is not: that list holds seven values while the test runs six solves
(2 materials x 3 frames), and three of them — 0.2864, 0.3341, 0.3301 — appear nowhere in
#123's per-solve data, so the list spans more than this test and is consistent with the
reading it appears to contradict. And `1.0110` has no measurement behind it anywhere — no
evidence field, not in `.solve-tier/chunk-1.log` — though the string now occurs several
times in this file and the queue, all of them discussing the dispute rather than asserting
the number.

(This paragraph read "Whether it fired turned on floating-point detail..." until
2026-09-13, immediately above a pair in which both arms fire. An earlier version had a pair
with a quiet arm; replacing the pair with the measured one left the framing sentence
asserting something its own evidence refutes. `softcad/sim/xpbd.py`'s `_warn_if_the_peak_is_a_spike`
docstring mirrored the same framing and was corrected in the same commit. Named rather than
numbered, for the reason given further down: a line number in this file has drifted twice
already.)

**Importing chunk 1's files is sufficient to reproduce it**, and the other 21 preceding
tests are not required: running only the two relevant tests while importing all 22 files
gives the failure in 8m13s, at coherence 0.9283 and 0.7476 — the same 0.93 and 0.75 the
3h51m run recorded — while the same two tests with one file imported pass. That is
sufficiency, not exoneration: it does not show the other preceding tests are harmless. It
does clear test 22, which ran immediately before the failing test in BOTH arms — so "test
22 ran" cannot by itself be what produces the failure, since the same run order gives
opposite outcomes. That argument needs no coherence figure, which is why it survives the
attribution dispute above intact. (This sentence used to rest on test 22's "own peak coherence ... 0.3301
in the passing arm and 1.0110 in the failing one". That attribution is disputed — see above
— so the clearing now rests on the run-order argument, which does not need it. If 0.3301
turns out to be the failing test's score, this paragraph loses no force; if it turns out to
be test 22's, it regains a second line of evidence.) Which
import is responsible is still unpinned, and the floor below does not need to know.

The other candidates are ruled out, though one of them not by the evidence first written
here. The **mesh** is identical: same mesh and tet hashes at every call in both runs.
**`warnings.filters`** holds depth 13 at every setup and teardown in both runs, with the
same first ten entries at each setup — the instrumentation recorded contents only at setup
and only the first ten of thirteen, so that is a depth result with partial contents, not a
full one. The **global RNG** claim as first written — "identical at every event in both
runs" — was false, and the numbers that disprove it were in the log it cited: the hash is
constant *within* each run and differs *between* them (b6150cddb308 against 1d9fc8d6924c),
which is just numpy seeding itself from OS entropy per process. What actually rules it out
is that constancy within each run means nothing on this path draws from the global stream
between the sampled points, and that a grep across the whole of `softcad/` finds exactly
one generator: `materials/fit.py:525`, `np.random.default_rng(seed)`, seeded per call and
never touching the global state. (The first version of this sentence named
`softcad/sim`, `softcad/api` and `softcad/geom` — there is no `softcad/geom`, and never has
been, so a third of the evidence was a search that could not have run. The wider grep is
the one quoted above.) The state hash cannot see a `get_state`/`set_state` round trip or an
independent unseeded generator; the grep is what covers those.

**The assertion is right and the warning is wrong.** Fixed by asking the load: the spike
check now runs only when something is actually driving the part. `_external_forces()` is
exactly zero on a ramp's first frame, because `_scaled` multiplies force, pressure and
gravity by 0.0 and those are the only terms — so the check can know there was nothing to
deform rather than guessing from the displacement it is judging. Contact is asked for
separately, because an obstacle intersecting the undeformed mesh moves nodes with no
external force at all: measured, **1.18mm of deformation** on a 20mm cube.

That figure read "43.65mm" until 2026-09-13, and 43.65mm is not deformation. The fixture
has no `FixedSupport`, so the cube is a free body: its centre of mass translates 42.71mm
and every node moves at least 41.78mm. Peak displacement *relative to the centre of mass* --
which is the deformation -- is 1.1812mm. The caveat is still right and the mechanism is
still real; the number was measuring the part flying away.

**There is no magnitude floor, and the earlier version of this section prescribed one that
does not exist.** It said to derive the floor "from a tolerance the solver already has",
which I wrote without checking that one was there. Measured: the mesh diagonal times
machine epsilon is 1.13e-14mm against the 7.70e-06mm the frame reaches; `REST_REL_TOLERANCE`
is dimensionless; `_RestDetector.feed`'s unnamed 1e-6 falls *between* the two versions of
this same frame (7.70e-06mm in a bare process, 1.76e-11mm with the package imported), so it
would suppress one and not the other. The only expression that would work sits within 3.1x
of the smallest genuine solve peak *this one test* produces (0.1587mm) and would start
silencing real spikes. `xpbd.py`'s "NOT A MAGNITUDE FLOOR" paragraph carries the measurement, and
it covers that test rather than the chunk. (Cited as `:1525` until 2026-09-13, which drifted
when six lines were inserted above it — the same defect this file called out for
`ROADMAP.md:8335`. Named rather than numbered now, so it cannot drift again.) A floor here would have been hand-picked — the defect the band in #95 was raised
for.

**The load gate closes this failure and not the class.** The metric does not measure
smoothness.
On the mesh this test uses, perfectly smooth constant-strain fields — zero second
derivative, the smoothest things that are not rigid motion — score anywhere from 0.1816 to
0.4941 depending only on which strain state they are: a uniaxial extension along x scores
0.4941 against a limit of 0.5. What moves the number is the part's aspect ratio, not how
spiky the field is. Two further measurements say the same thing: the score falls roughly
with mesh spacing (0.2222 at resolution 6 against 0.1333 at resolution 10, on one exact
linear field), so identical physics warns on a coarse mesh and is silent on a fine one; and
the numerator is translation-invariant while the denominator is not, so rigid translation
drives the score toward zero however spiky the field is (the same field plus 1mm scores
0.1027, plus 10mm scores 0.0148). #113 carries that; #116 is only the floor.

An earlier version of this paragraph called the 0.2845 of one particular uniform-strain
field "the smoothest non-trivial displacement there is" and derived 1.76x of headroom from
it. It is one smooth field's score, not a floor — three thousand random constant-strain
fields on the same mesh span 0.1816 to 0.4634 — and the headroom on the uniaxial case is
1.01x, not 1.76x.

**Still open, and it is not the floor.** This paragraph said "the floor itself is unfixed,
so the tier is still order-dependent" until 2026-09-13, which contradicted the two
paragraphs above it: there is no floor, there will not be one, and the order-dependence was
closed by the load gate (#123, done; #116, the floor task, is obsolete). What is open is
the **metric** -- #113, still todo, the aspect-ratio and translation sensitivity described
above -- and the fact that the tier has not been run end to end since the gate landed on
2026-09-12. So every accuracy figure in `ROADMAP.md` and `report.TIER_ENVELOPES` rests on a
tier that has completed exactly once, and completed once *before* the fix that made it
order-independent.

### A2 · The build loop stopped for a day and a half, and is running again

The loop stopped after `baf5bf5`, 2026-09-09 00:52, and resumed at `56de6e2`, 2026-09-10
13:50 — a gap of **1 day 13 hours**. This section's title said "two days" from the day the
file was created until 2026-09-13; it now gives the measured figure, and this sentence
records what it used to say so the correction is legible rather than silent. The hourly run before it began 2026-09-06 10:56, so it was **2 days 14 hours** of
roughly hourly commits, not four days; the commit before that is 2026-08-28. Both figures
were stated here for three days without being measured. Cause was never established — it
may have been stopped deliberately, or it may have fallen over.

**Closed.** The loop has been running since, driven by `.claude/LOOP.md`, and was still
committing every cycle on 2026-09-13. Nothing diagnosed the original stop, so nothing prevents it
recurring; what changed is that the protocol now lives in a version-controlled file rather
than in a cron prompt, so a loop that stops can be restarted against the same instructions.

### A3 · Interactive is seconds, not frames

`README.md` states it plainly: *"still seconds rather than the milliseconds the architecture
sketch hoped for — the colored projection serializes into many small kernels, so the
remaining win is a better coloring or a GPU, not a different algorithm."* `api/ws.py` treats
solve as request/response *because* it takes seconds rather than the ~16 ms a drag frame
allows.

So grab-and-drag, poking, and squeezing — the interaction model `PRODUCT.md` describes as
the most proven capability on the list — are not possible at any frame rate today.

### A4 · `dynamic` animation is a time control that does not measure time

`sim/animate.py` ships a `dynamic` mode whose own docstring says frames *"are not equilibria
and the settling time depends on the damping chosen, so read it for character, not for
numbers."* It is a time-domain control whose timing comes from a numerical damping constant
rather than from the material.

There is no viscoelastic *model* anywhere in the codebase. Searching `softcad/`,
`frontend/src` and `tests/` for Prony, viscoelastic or Mullins returns seven hits, every one
of them prose recording the absence — and **five of the seven were added by the caveat work
described below**, in a single commit (`sim/animate.py` x3, `Transport.tsx:150`,
`tests/test_animate.py:177`). Two are independent: `describe.py:350` and
`tests/test_describe.py:157`. So the search mostly finds the caveat's own disclaimers rather
than corroboration from elsewhere. (It read "five hits, only one independent" until
2026-09-13 — true under `softcad/` and `frontend/src` alone, which is a scope the sentence
did not state.) So nothing about rate can be physical yet. (This sentence said "zero
occurrences" until 2026-09-13, which running the search falsifies; the claim that matters
is that no model exists, and that one holds.) `PRODUCT.md` names this
exact failure ("shipping a speed slider on a quasi-static solve would be a lie the interface
tells"); it is already shipped.

**Partly addressed:** the *interface* no longer states it silently. `sim/animate.py` attaches
`DYNAMIC_CAVEAT` to every `dynamic` animation — naming the damping constant the run actually
used — the WebSocket carries it in the `animation` payload, and the transport bar's mode chip
reads `dynamic — timing not physical` in amber instead of `dynamic`. `ramp` deliberately
carries no note, because its frames are true equilibria and marking both would erase the only
distinction that matters. Three checks at the module level and one over the wire, since a
caveat that stops at the API boundary is the bug rather than the fix.

**Still open, and it is the substance:** there is still no rate model, so `dynamic` still
cannot answer how long anything takes. The millisecond labels remain on the frames — they are
the integrator's honest arithmetic — and what changed is that the screen now says whose clock
they are. This closes the "lie the interface tells" and does not close A4.

### A5 · Accurate overwrites approximate instead of showing the delta

`frontend/src/store.ts` replaces the solve result outright, so running the accurate tier
discards the approximate picture rather than diffing against it. The fidelity *indicator*
exists (Phase B added the `TIER_ENVELOPES` strip, and the quality selector names its tier);
the *comparison* does not.

This is the cheapest unbuilt item in the repo — a second slot in the store and a diff view,
no physics involved — and it is the specific mechanism that stops the interactive tier from
being quietly authoritative.

**Fixed, in the readout half.** `store.ts` keeps `baselineSolve` — the last result from a
*different* tier — and the toolbar reads `max 11.40 mm  vs Tier 1 refined 4.82 mm (+137%)`.
Only a different tier is retained, so a repeat solve cannot quietly collapse the pair; every
geometry edit drops the baseline, since one outliving its geometry would render as a confident
percentage comparing two different parts. The rule lives in `tierDelta.ts`, which imports
nothing — keeping it to pure arithmetic `npm run check` can call, rather than
something only `tsc` ever reads. (Import-freeness is not what makes it runnable;
`tierDiff.ts`'s header carries the measured rule.)

**Closed.** The viewport now draws the retained tier beside the current one, on one shared
deflection scale. Not superimposed: `Viewport.tsx` had already recorded that two surfaces in
the same place z-fight and read as rendering corruption, which is why the material comparison
lays its copies out side by side. And not a coloured per-vertex difference, which is
*undefined* for the pair `baselineSolve` holds -- both Tier 1 qualities mesh the seed part
identically at 191 nodes, but Tier 2 goes through tetgen and produced 42705 elements on the
same part, so five of the six tier pairs have no vertex correspondence.

The shared scale is the part that matters: `displacementNormalized` is each surface's own
peak, so drawing both straight from it paints the under-predicting tier exactly like the
stiffer one and hides the gap the readout quantifies.

### A6 · P6 was never applied

As written, `ROADMAP.md`'s rubric carried only the original five rules. None of the four
additions from `instructions_mary.md` had landed: no exit condition for a finding, no
per-session shipping obligation, no "stop and ask when an assumption would reorder the
roadmap", no README-commands-must-have-been-run gate.

(That sentence read "`ROADMAP.md:8335` still carries the original five-rule rubric" until
2026-09-13, nine lines above this section's own "**Fixed.** Rules 6–9 are in the rubric".
`ROADMAP.md:8335` today is `## How this gets built`, with rules 1–5 at :8340-8349 and 6–9 at
:8364-8377. The citation was refreshed from `:8331` in the same pass that left the claim
around it false — looking up a line number is not the same as reading what is at it.)

The loop implemented every *code* item it was given — P0, P3, P4, P5 and all of Phases A–D —
and skipped the only item that would change how it decides what to do next.

**Fixed.** Rules 6–9 are in the rubric, and the assume-and-proceed line above the four open
questions is gone — that deletion is the half that bites, since it is why those questions went
110 sessions without being asked. Ten checks in `test_roadmap_honesty.py` bind all nine rules
and assert the deleted line has not returned, for the reason rule 5 already gives: a limit that
exists only in a document gets used past anyway.

---

## B · Built as far as a stub, and no further

Declared in `README.md`, so these are honest rather than hidden — but they are not built.

- **2D sketch constraint solving.** `softcad/sketch/constraints.py` — `ConstraintSolver`
  raises `NotImplementedError`. Deferred deliberately (see E), but it means sketching is
  literal coordinates plus fillets, with no dimensions or constraints.
- **Dual contouring.** `softcad/mesh/dual_contour.py` — raises `NotImplementedError`. The
  interactive preview is marching cubes throughout, so sharp features are not preserved.

Both are re-exported from their packages, so `sc.mesh.dual_contour(...)` exists and raises
rather than being absent.

That sentence was false for `dual_contour` until now: `mesh/__init__.py` re-exported the
*module*, which shadowed the function inside it, so the call spelled out above raised
`TypeError: 'module' object is not callable` rather than `NotImplementedError`. The existing
stub test passed throughout because it reaches the stub via `softcad.mesh.dual_contour`, where
the module is the right object. Fixed, with a test that uses the README's own spelling.

---

## C · Working as designed, and the design is known to be wrong

These are measured, documented, and warned about in code. They are listed because a user who
does not read the warnings will be misled.

### C1 · Curl does not work

Best measured actuator curvature is **0.204 deg/mm** at 20 kPa. A PneuNet needs about
**3.0** — roughly 15x short. `library.gripper()` raises a `RuntimeWarning` saying that at
default dimensions it sweeps ~12° against the ~90° needed, and that closing would require a
**441 mm** finger.

Worse than the shortfall is that it is **not cleanly attributable**: linear tets cannot
represent bending in a thin wall, so an unknown share of the 15x is solver rather than
design. A user cannot tell "your design is impossible" from "our solver cannot see it."

### C2 · Absolute numbers are not trustworthy; rankings are

| Tier | Fraction of closed form |
|---|---|
| Tier 1, bending | 0.36–0.56 |
| Tier 1, **under pressure** | **0.09–0.13** (under-predicts ~8–11x, and incoherent) |
| Tier 2, bending | 0.58–0.73 |
| Tier 2, pressure vs Lamé | 0.955 |
| Tier 2 P2 | 0.873 |

Where a mixed-mode part sits between the bending and pressure figures **has not been
resolved**, so the headline `maxDisplacement` is wrong by a factor nobody has pinned down.
It is also the most quotable thing on screen.

(The Tier 2 bending row read `0.71–0.75` until 2026-09-13. `report.py`'s own comment
records why that is wrong — "This band was 0.71-0.75 and contained none of its own
measurements. The two deflections behind it are 0.693 and 0.725" — and it was corrected in
the code *before* this file was first written, so the row has been wrong since the day it
was typed. The Tier 2 bending row now matches `report.TIER_ENVELOPES`, which is what the app
shows. The Tier 1 bending and Tier 2 P2 rows come from the same place — `TIER_ENVELOPES["tier1"]`
and `["tier2_p2"]` — and are unchanged. The only row from outside it is Tier 1 under
pressure, which is `xpbd.TIER1_PRESSURE_UNDERPREDICTION`; the 0.955 Lamé figure is inside
`TIER_ENVELOPES` too, in `tier2`'s `basis` string rather than in a band.)

### C3 · Peak strain magnitude does not converge on Tier 1

6.8% change at resolution 12, and it *reverses* under refinement. The p95 is worse at 9.7%.
The peak's **location** and its **scaling with load** do converge and are useful; the
magnitude is not.

### C4 · Minimum wall gives a conditional pass and a conclusive failure

`fab/wall.minimum_wall` documents its own blind spot: it reported **11.7 mm** on a part
containing a 0.25 mm fin — 47x thicker than reality, smooth and plausible — and that answer
was stable across two refinements before collapsing. A failure means something; a pass means
"no evidence was found."

---

## D · Architectural debt

Recorded in full as the collisions section of `PRODUCT.md`. The headline:

### D1 · Of the three "cannot be added later" commitments, two are unmet and one is partly met

| Commitment | Status |
|---|---|
| Differentiable by default | **Partly. What is left is one wiring gap and one structural block, and they need different answers.** Three adjoint gradients exist. Two reach a user: `load_gradient` (`sim/tier2.py:1654`) as the `load_sensitivity` analysis, and `fraction_gradient` (`sim/tier2.py:1806`) as `fraction_sensitivity`, giving `dJ/d(load)` and per-element `dJ/d(material fraction)` from one linear solve on a retained state. **The wiring gap:** `modulus_gradient` (`sim/tier2.py:1929`) computes `dJ/dk` and no route reaches it — built, tested, callable from nothing, and the last one left in this row's subject; D1b tracks it. **The structural block:** no gradient reaches a GEOMETRY parameter, and that one is *not* a wiring gap and will not be closed by wiring — the mesh is regenerated rather than morphed, so there is nothing to wire to. See below. Geometry studies still go through `harness.sweep_document`, which clones and **re-solves**: finite differences, not gradients. |
| Tier-1 licences only | **No.** `tetgen` (`pyproject.toml:21`; imported at `sim/tier2.py:506`, called at `:539`) is all of Tier 2's meshing, and `PRODUCT.md` classes it AGPL. |
| Surrogate infrastructure | **No.** Zero surrogate, neural or offline-data-generation code. |

**Why no gradient reaches a geometry parameter, and why that is structural rather than
unbuilt.** The mesh is *regenerated* from the SDF rather than morphed, so nothing relates a
feature-tree parameter to where the nodes went and there is no `dX/dp` for a chain rule to pass
through. The discretisation also moves in steps rather than smoothly: measured on one part — a
40×20×20 shelled box at resolution 24, wall 2.0 mm — a +0.1% and a +1.0% wall change both left
it at 3294 nodes / 9612 tets, and +10% moved the *element* count to 9936 with the node count
unchanged. A changed element count re-assembles a different `K` over different elements, so the
residual the implicit function theorem needs is not the same function either side of it. That is
one measurement on one part at one resolution and is quoted as such; the row rests on the
structural argument, not on the step sizes.

This is what `fraction_sensitivity` answers instead. Density on a fixed grid gives "where should
material be" on the retained mesh, which is a different question from "how thick should this wall
be" — answered honestly, rather than the original question answered badly.

Swapping TetGen for fTetWild is not a dependency change: **every Tier 2 accuracy figure was
measured on TetGen meshes** and would need re-measuring — which needs A1 fixed first.

### D1b · Built physics the app cannot reach — closed at module grain

Separate from D1 because it was never a missing capability, only a missing wire. **Every module
this section listed now has a route into the app**, where none of `materials/fit.py`,
`sim/rod.py` or `sim/adjoint.py` did when it was written. But a route is not a control: three
registered analyses have no button, two export routes have no caller, and one function in a
module the table does not list is reached by nothing at all — so the column of yeses below is
not "nothing left".
What remains is finer than a module, and is recorded under the table rather than deleted with it.

Four of these are not in `PRODUCT.md`'s stage list at all. `PRODUCT.md:372` names rod
mode, the curvature gate collection and the convergence study among "roughly a dozen
shipped capabilities absent from the stage list"; `fab/shrinkage.py` is a fourth, and a
plainer case — `PRODUCT.md` contains no occurrence of "shrink" anywhere, and Stage 9's
thirteen items name nothing about cure-shrinkage compensation. This table used to assign
all four stages that do not contain them.

| module | `PRODUCT.md` calls it | reachable |
|---|---|---|
| `sim/pneumatic.py` | Stage 4 chamber fluid dynamics (`PRODUCT.md:138`) — though `:372` also lists it as absent from the stage list | **now yes** |
| `sim/curvature.py` | *not in the stage list* — see `PRODUCT.md:372` | **now yes** |
| `materials/fit.py` | Stage 2 material fitting, "the moat" | **yes**, as the `material_fit` analysis — no panel, deliberately, see E |
| `sim/inverse.py` | Stage 7 inverse design | **now yes** |
| `sim/rod.py` | *not in the stage list* — see `PRODUCT.md:372` | **registered**, as the `rod` analysis — no UI control, see below |
| `fab/wall.py` | Stage 4 minimum wall in the deformed state | **HTTP route only** — no UI control calls it, see below |
| `fab/shrinkage.py` | *not in the stage list* — see `PRODUCT.md:372` | **HTTP route only** — no UI control calls it, see below |
| `sim/convergence.py` | *not in the stage list* — see `PRODUCT.md:372` | **now yes** |
| `sim/adjoint.py` | Stage 7 gradients | **now yes**, via `load_sensitivity` and `fraction_sensitivity` |

`sim/pneumatic.py` already held **Hagen-Poiseuille** tube resistance, the choked-flow
limit, gas compressibility, soft-chamber capacitance, fill and vent timing and a Reynolds
regime estimator — most of Stage 4's fluid-dynamics list, measured. Two corrections to what
this paragraph used to say: the module is Hagen-Poiseuille and says so throughout
(`pneumatic.py:91`), while *Darcy-Weisbach* is what `PRODUCT.md:141` asks for, so naming
the requirement as though it were the implementation hid a real gap — Hagen-Poiseuille is
laminar-only and `pneumatic.py:33` records that it stops holding above `Re = 2300`. And the
list is not "whole": "coupled to the structural solver per timestep" has no implementation,
and chamber volume from the deformed FEM lives in `sim/tetmesh.py`, not here. It reached the app as the `chamber_fill` analysis, `sim/convergence.py` as
`convergence`, `sim/curvature.py` as `curl_curve`, and `sim/inverse.py` as `inverse_design`.
`materials/fit.py` reaches it as `material_fit`, `sim/rod.py` as `rod`, and `sim/adjoint.py`
through both gradient analyses.

**What is still unreachable, at a grain the table above cannot show.** Do not read the column of
yeses as "nothing left":

- **`modulus_gradient` (`sim/tier2.py:1929`) is reachable from no route at all.** Nothing under
  `softcad/api/` imports it; the only occurrence there is a sentence about it in `ws.py:2405`. It
  is a function inside `sim/tier2.py`, which is not a row in the table at all — the table
  tracks `sim/adjoint.py`, the module `modulus_gradient` would call. A per-module table
  cannot show a gap at this grain, which is why it is written out here.
- **`fab/wall.py` and `fab/shrinkage.py` have HTTP routes that no UI control calls** — `POST
  /export/{id}/wall` (`api/export.py:487`) and `POST /export/{id}/shrinkage` (`:533`). The front
  end calls `/mold`, `/stl`, `/usd`, `/undercuts`, `/volume` and `/report.*`, and nothing else
  under `/export/`. Note for anyone checking: `ExportPanel.tsx:93-98` *does* offer `wall` and
  `shrink` inputs, but they feed `two_part_mold` (`api/export.py:314`) — mould geometry. The mould's
  `shrink` does compensate cure shrinkage (`fab/mold.py:97`, "grows the cavity to compensate for
  cure shrinkage"), the same purpose `fab/shrinkage.py` serves, but it is a cavity offset computed
  inside `fab/mold.py` and never routed through that module — `compensate` is imported into
  `api/export.py` for the `/shrinkage` route alone (imported at `:23`, called at `:556`;
  `:555` is the neighbouring `compensation`). The word appears in the UI; the module
  is still unreached.
- **Three registered analyses have no UI control at all**: `material_fit`, `rod` and
  `mass_properties`. Each is allowlisted, dispatched and handled, and each has a display label in
  `SweepPanel.tsx`'s `ANALYSIS_LABELS` — which is what makes this easy to miss, since the label
  makes a retained report render with a proper name. But `store.ts` sends exactly ten kinds
  (`parameter_sweep`, `material_table`, `chamber_fill`, `inverse_design`, `interface_strain`,
  `load_sensitivity`, `fraction_sensitivity`, `curl_curve`, `convergence`, `strain_margin`) against
  thirteen in `ANALYSIS_KINDS`, and there is no dynamic-kind send. For `materials/fit.py` that is
  deliberate — section E defers the panel for want of tensile data. For `rod` and `mass_properties`
  nothing records a decision either way.

The shrinkage one closed a gap that was worse than unreachable: `fab/__init__` says to pass
the *compensated* part to `two_part_mold` rather than the drawn one, and the mold route was
reachable while the compensation was not -- so the documented instruction could not be followed
at all. It is now followable **by an HTTP client**, and still not from the UI: nothing in the
front end calls `POST /export/{id}/shrinkage`, so a user clicking through the app still cannot
do what `fab/__init__` instructs.

**The first thing the convergence study said was about this repo.** Run on the project's own
`loaded_finger` validation seed, peak displacement at resolutions 5/10/20 gives 2.03, 2.09
and 2.89 mm -- changes of 2.9% then 27.7%, growing rather than shrinking, at an observed
order of -3.76. That quantity is **not mesh-converged at Tier 1**, and nothing before now
could have said so from the app. It belongs next to C3, which already records peak strain
failing to converge and reversing under refinement.

---

### D2 · One product stage is at zero; two have started

**Stage 1 (Describe) now exists.** `softcad/describe.py` plus `/describe`,
`/describe/options` and `/describe/project`. The geometry half of the stage is a wizard and
worth little -- the feature tree could always be built by hand. The half that earns it is
`feasibility()`, which checks each stated target against what this project has *measured*
and returns one of `reachable`, `out_of_reach`, `unmodelled` or `unverified`.

`unmodelled` is the verdict that pays for the stage. A submerged design asking for thrust,
swim speed and cycle life is told, before any geometry exists, that **1 of 4 targets is
answerable** -- because searching this codebase for drag, added mass or a Reynolds number
outside the pneumatic tube model finds nothing, so a submerged part is SOLVED exactly as a
part in air. (Buoyancy is measured since #174, as a static readout beside the solve rather
than inside it, which is why the count is unchanged: added mass is the dominant term for a
soft body accelerating in water and is still absent.) A closing gripper is told at the same point that 90 deg needs 441 mm of
actuator, which is C1 stated where it can still change the design rather than after it.

**Stage 3 (Internals) has two pieces.** The first is `sim/interface.py` plus the
`interface_strain` analysis: strain at the elements spanning a stiffness change, which is
where `library.gripper` already says a soft robot tears -- "a sharp re-entrant corner between
a rigid palm and a compliant finger is exactly where the part tears first". A whole-part peak
answers a different question, finding the sharpest *geometry* rather than the stiffest
*gradient*. Measured on a PLA-into-Ecoflex beam the two coincide, at a share of 1.00.

Three ways that number is known to be wrong are reported rather than buried: a linear tet
spanning a modulus jump carries one constant strain and so smears a genuinely discontinuous
field, and refining never removes that; the interface's width comes from `MaterialField`'s
blend rather than from the design; and peak strain does not converge on Tier 1 anyway (C3).
What survives is the ranking and the location, which is what a design change acts on.

**The second is typed rigid inclusions.** `sim/inclusion.py` carries `INCLUSION_KINDS`
-- endcap, pcb, barb, magnet, stiffener, ballast -- with a tree node (`tree/nodes.py`), a
document query, a mould seat (`fab/mold.py`) and a UI control (`ParamPanel.tsx`). Its own
docstring names the stage in its opening lines: "PRODUCT.md Stage 3 opens with typed rigid
inclusions".

`PRODUCT.md:110-120` lists eleven items for Stage 3. Two are built (the two above). The
other nine were at zero. **Buoyancy elements are now partly built** — #174 gives
centre-of-buoyancy against centre-of-mass, net weight in water and a righting-moment
readout (`PRODUCT.md:119`), for a part held FULLY SUBMERGED; a floating part needs a
waterline solve and is not built. So eight remain at zero: interlock generation,
delamination risk flagging, the insert-cast flag, embedded sensors, sensor response
modelling, wire and tube egress, seal and gland placement, and sealed-cavity flagging.

Sealed-cavity flagging is now load-bearing rather than merely missing: the buoyancy
readout cannot tell a flooded chamber from a gas-filled one, so it reports both bounds and
makes the user choose. Stage 8 (Control) is at zero
entirely. (This paragraph listed four of the nine and called them "the rest".)

**Stage 8 (Control) has no code at all**, and neither do the eight remaining parts of
Stage 3 listed above. Searching `softcad/` and `frontend/src` for tendons, fibre winding,
electrodes, SMA, sensors, glands, MJCF or MuJoCo returns nothing. Buoyancy is no longer
among them: #174 shipped `softcad/buoyancy.py`, `measure.displaced_volume` and a
`buoyancy` analysis with two UI controls. It is HYDROSTATICS and changes no solve — a
submerged part is still solved as a part in air, with no added mass and no drag — so the
`unmodelled` verdicts on thrust and swim speed are unmoved and the sentence above stands
for everything except buoyancy.

(This paragraph read "Stage 1, Stage 3 and Stage 8 have no code at all" until 2026-09-13,
twenty-nine lines below the text recording that Stage 1 exists and Stage 3 had started. It
dated to the original writing and was never updated. Its first correction, the same day,
still listed typed rigid inclusions among the things at zero when `sim/inclusion.py` had
shipped -- so the first fix re-asserted half of what it was fixing.)

### D3 · The compounding moat does not exist

`PRODUCT.md` closes by arguing the measurement-ingest loop is the only thing that compounds
and the only defence against a competitor with the same stack. There is no ingest, no
predicted-versus-actual, no batch tracking, and no batch variance carried anywhere. Every
other gap is catch-up-able; this one is a clock that has not started.

### D4 · The backend is single-tenant by construction

Module-level `store = ProjectStore()` (`api/store.py`), in-memory per-record undo stacks,
`allow_origins=["*"]` (`api/app.py`, whose own comment says to tighten it before any real
deployment), no auth. Fine locally; blocks anything hosted.

---

## E · Deferred on purpose

Not defects. Listed so they are not re-opened as bugs.

- **Sketch constraints (Phase A4).** `python-solvespace` is a separate project and nothing
  in the current build order needs it.
- **Grip envelope and payload in kg (P1).** `grip.grip_envelope`'s own docstring records a
  case where *every* size reported `holding`, including a 30 mm bar in a 24 mm gap, because
  `payload_capacity` answers "does this contact slip", not "did the gripper close." Do not
  ship an absolute payload figure.
- **Curl as an absolute number.** See C1. If it ships at all it should be a ratio between
  two of the user's own designs, gated on `curvature.designs_are_distinguishable`.
- **A material-fitting UI.** `materials/fit.py` is reachable as the `material_fit` analysis,
  and correct to stay without a panel until someone has tensile data to fit. (It was described
  here as "a Python API" until D1b was corrected; it has been reachable over the wire for
  longer than that.)
- **STEP export.** No permissive library exists; everything routes through OpenCASCADE.

---

## The short version

This section stated three things that its own sections had already contradicted. Rewritten
2026-09-13; if it disagrees with a section above, the section is right and this is stale.

One thing is still not settled: **the validation tier has completed exactly once, and that
once was before it was fixed.** It finished a run on this laptop on 2026-09-12 in 3h51m,
and that run found a real defect. The order-dependence that defect caused has since been
closed by the load gate, but the tier has not been re-run end to end since, and the
coherence metric it exposed is still wrong in its own right (A1, #113). So every accuracy
figure in section C rests on one completed run of a tier that has changed since.

One thing is closed that this summary called stalled: **the loop** (A2). It has been
committing every cycle since.

One thing is closed that this summary called skipped: **P6** (A6). Rules 6–9 are in the
rubric and `test_roadmap_honesty.py` binds them.

Everything else is either declared, deferred, or a decision waiting on you.
