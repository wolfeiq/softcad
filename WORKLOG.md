# Worklog

Append-only. One entry per work session, newest last. This exists because
the hourly loop crosses context compactions — without it, a later session
re-derives what an earlier one already settled, or worse, re-fixes a bug it
already fixed differently.

Record what was **measured**, not what was attempted. A number with its
verification method is useful to the next session; "worked on contact" is not.

---

## Session 1 — material comparison, and two solver limits

**Fixed.** Tier 1 solved silicones at their true ν=0.499 where the volume
term runs λ/μ≈500 and the solve locks: 0.19× closed-form cantilever, and an
8.61× modulus gap read as 4.0×. `DEFAULT_POISSON` caps ν at 0.45. Now reads
7.72×; Tier 2 independently gives 8.52 against an analytic 8.61.

**Found, mitigated, not explained.** The converged equilibrium depends on
substep count — 4× spread at ν=0.499, 8% at ν=0.45. XPBD's `α/dt²` is
supposed to make this zero. Open (Roadmap 2.4).

**Found.** Tier 1 has a stiffness ceiling: agreement with 1/E falls
0.98/0.90/0.63/0.20 across modulus gaps of 2.2×/8.6×/58×/377×. At 26 MPa it
reports 5× the deflection linear theory gives — a rigid part comes out too
soft. `TIER1_STIFFNESS_CEILING` warns above ~1 MPa.

**Non-defect.** `solve_to_rest`'s exit test was rewritten for robustness, but
a 600-step trace showed the old one landed within 0.1% of the settled value.
Insurance, not a correction. Recorded so nobody re-investigates it.

**Trap worth remembering.** The pressure case briefly looked like the most
accurate of three at 345× against a true 377×. It was two opposite errors
cancelling — ballooning inflating the soft end, the ceiling under-stiffening
the stiff end. A real linear regime shows a *plateau* in agreement as the
load varies; agreement that sweeps through 1.0 is cancellation.

**Built.** `compare_materials()` (table) and `compare_animated()` + viewport
button (side-by-side, one shared mesh / surface / deflection scale).

**Verified:** 139 tests, all passing, including 6 slow closed-form checks.

---

## Session 2 — contact, and pneumatic curl (in progress)

**Building.** `Contact` boundary condition: rigid SDF obstacle, non-penetration
by projection, Coulomb friction, `contact_force()` and `contact_nodes()`.
Cheap here because the obstacle is a field — penetration depth is `phi(x)`,
normal is `grad phi(x)`, no broad phase or closest-triangle search. Forces the
numpy backend, since the XLA kernel has no contact term and would otherwise
return a smooth solve of the part passing through the obstacle.

**Verification planned:** a block resting on a floor must push back with
exactly its own weight (Newton's third law — exact, no elasticity solution
needed), and nothing may end up inside the obstacle.

**In progress.** Pneumatic curl on Tier 2. Tier 1 cannot resolve a 2.5mm
chamber wall on a 2.6mm grid. Verified by invariance since there is no closed
form: symmetric section must not curl, flipping the strain-limiting layer must
flip the curl. Note the library's `finger_actuator` supply channel runs the
full body length and so exits both end faces — an open cavity gets a net shove
instead of inflating, which is a modelling artifact, not the device.

---

## Session 3 — contact, CAD geometry, and why curl does not work

**Built: contact.** Rigid SDF obstacle, non-penetration by projection,
Coulomb friction, `contact_force()`, `contact_nodes()`. Verified against
Newton's third law: a block on a floor pushes back with **0.980×** its own
weight, sideways force zero by symmetry, zero penetration, and falls to
−465 mm with the floor removed. Cheap because the obstacle is a field —
depth is `phi(x)`, normal is `grad phi(x)`, no broad phase.

Two self-inflicted bugs caught: normals recomputed 6 evaluations deep inside
the iteration loop (~5600 evals/step, the probe never finished) → cached per
substep; and the impulse accumulator would have reported weight × substep
count, i.e. a grip force that changed with the quality setting.

**Built: real CAD geometry.** The kernel could always revolve/loft/sweep;
only `SketchExtrude` was exposed, so none of it was reachable. Added
Cylinder, Cone, Torus, Revolve, Loft, Sweep nodes + UI. Volumes verified
against closed form (0.997–0.999) and Euler numbers checked, since Euler
distinguishes a ring from a disc where volume cannot.

**Fixed: Tier 2 was filling in every cavity.** tetgen tetrahedralises
everything inside its input surface; without hole points, sealed voids get
filled. Every pneumatic part was being solved as a **solid block** — peak
0.021 mm at pressure/E ≈ 0.5, and 0 of 6055 boundary nodes inside the cavity
selector. The surface was never at fault (4 bodies, Euler 8, volume within
0.4% through meshing, cleaning and decimation). Fix: drop elements whose
centroid evaluates `phi > 0`. After it, volume 1.002× block-minus-cavities,
cavity wall area 0.959 of analytic, and **area-vector imbalance 1.9e-19** —
a sealed cavity's normals cancelling to machine zero.

This invalidated the README's own advice to "use Tier 2 for chambered
actuators". It was deleting the chambers.

**Measured, not fixed: curl needs P2 elements.** With cavities present the
chambers inflate (peak ~2 mm) and the finger extends (0.32 mm) but does not
curl. The mechanism diagnostic settles why:

| | measured | expected |
|---|---|---|
| top-wall bulge ÷ base bulge | 1.20 | ~27 (plate deflection ∝ t⁻³) |
| centreline z-deflection | ±0.03 mm, no arc | monotonic curve |

A 1.5 mm wall carries ~2 linear tets through its thickness at 87k elements;
two linear tets cannot bend. Refining to 5 through-thickness elements means
~3.5M tets. **P2 promoted to Roadmap 1.1.** Do not attempt curl again by
tuning geometry, pressure or mesh density — that ground is covered.

**Trap for the next session.** An invariance triad (symmetric must not curl,
flipping must flip) *passes trivially when nothing moves*: "the symmetric
case didn't curl" and "the flipped case is the negative of nothing" are both
satisfied by a solver applying no load. The probe now requires the
asymmetric case to clear a 0.5 mm floor before reporting the ratios at all.
Also: `converged=True` with small displacement reads as "this part is
stiff", not "the load never arrived" — the same sentence fits both.

---

## Session 4 — quadratic elements

**Built and validated: P2 tetrahedra** (`sim/p2.py`). 10 nodes, 4-point
quadrature (a 1-point rule would integrate linear strain as constant and
throw away the variation the element exists for), consistent P2 surface
pressure, and `solve_static_p2` sharing Tier 2's energy, constitutive laws,
Newton-CG and non-dimensionalisation — so only element order differs and any
difference in the answer is attributable to it.

Analytic cantilever, **same mesh**:

| mesh | P1 | P2 | gain |
|---|---|---|---|
| 576 tets | 0.404× | 0.766× | 1.90× |
| 768 tets | 0.505× | **0.873×** | 1.73× |

Converges upward with refinement, approaches from below. For scale, Tier 2's
linear-tet band on a *conforming* mesh is 0.71–0.75×; P2 gets 0.873 on Tier
1's stair-stepped grid.

**Two traps found while building it, both silent:**

*Winding.* The grid mesher emits half its tets reversed; every P1 consumer
takes `abs()` of the volume and never notices. P2 cannot — an inverted
element gets a negative Jacobian and contributes energy with the wrong
*sign*. Normalised in `build_p2` before edges are enumerated, so midside
numbering stays consistent. Symptom if it recurs: exactly half the quadrature
points report non-positive Jacobian.

*P2 face pressure.* Consistent nodal forces on a quadratic triangle are
**zero at the corners, one third at each midside node**. Lumping onto corners
pushes through basis functions that integrate to zero over the face — the
part still deforms, plausibly, by the wrong amount.

**Not yet done:** P2 is a separate call, not wired into `conforming_tetmesh`
/ `solve_accurate` or the UI. **The curl invariance triad has NOT been re-run
on P2** — that is the actual test of the diagnosis in Session 3, and until it
runs, "P2 fixes curl" is a hypothesis with good supporting evidence, not a
result.

---

## Session 5 — P2 as a tier, and the real reason curl cannot be measured

**Wired.** `solve_accurate(..., order=2)` now dispatches to the P2 solver, so
quadratic elements are reachable as a tier rather than a separate call. The
mesh returned is still linear — midside nodes are internal to the solve and
displacements come back at the corners — so a P2 result drops into anything
already consuming a Tier-2 answer. Rejects any order but 1 or 2.

**Ran the curl triad on P2.** This was the outstanding test of Session 3's
diagnosis. Result: P2 helps a lot and does not solve it.

| | P1 | P2 |
|---|---|---|
| curl, asymmetric | −0.004 mm | **−0.056 mm** (14×) |
| curl, symmetric control | — | **−0.065 mm** |
| curl, flipped | — | +0.087 mm |
| peak displacement | 1.995 mm | 2.492 mm |

The sign flips correctly, which is real signal. But the **symmetric control
exceeds the asymmetric result**, so the triad is INCONCLUSIVE and says
nothing about curl. Correctly reported as such by the floor added last
session.

**Measured the cause rather than inferring it.** A part symmetric by
construction, meshed by marching cubes + tetgen:

| | measured |
|---|---|
| nodes with no mirror partner within 0.01 mm | **95.3%** (7166 of 7522) |
| mean mirror-partner distance | **0.411 mm** (max 1.83) |
| node count imbalance across the plane | **9.6%** |
| volume either side | ratio 1.0018 ✓ |

Volume faithful, discretisation not. The mesh's own asymmetry is **7× the
curl being measured**. No element order or solver setting lifts that.

**Written into the code:** `tetmesh.mirror_symmetry_error(mesh, axis)`
returns mean/median/max mirror-partner distance, unpaired fraction and count
imbalance. Use it before believing any small directional result.

**Standing practice this establishes:** run the symmetric control *first*. It
does not merely pass or fail — it **measures the noise floor**. Both curl
investigations would have ended hours sooner with that number in hand, and
neither would have spent time tuning geometry, pressure or element order
against a signal that was never measurable.

**Next lever for curl** is a symmetric mesh (structured, or half-model with a
symmetry plane), or fitting an arc to the centreline instead of sampling tip
displacement at the single most noise-sensitive point. Recorded in ROADMAP
1.2. **Do not** attempt curl again by changing geometry, pressure, mesh
density or element order — all four are now covered.

---

## Session 6 — the cavity guard Tier 2 never had

**Fixed.** Tier 1 has warned since the +45.9 mm curl incident when a
pressurised selection's area vectors fail to cancel — a sealed chamber's
must. **Tier 2 and the P2 solver had no such check**, so both accepted a
vented cavity as an inflating one. Now one shared
`boundary.warn_if_cavity_is_unbalanced()` used by all three.

**How it surfaced.** Testing P2 on the grid mesh (chosen because the grid is
29× more mirror-symmetric than the conforming mesh), the symmetric control
returned 13.9 mm of curl on a *perfectly* symmetric mesh
(`mirror_symmetry_error` = 0.0000). Measuring rather than theorising:

| grid | cells through 2.5 mm wall | imbalance | net force @60 kPa |
|---|---|---|---|
| res 26 | 1.3 | **0.176** | 10.47 N |
| res 40 | 2.0 | **5.4e-21** | 0.0000 N |

The stair-stepped grid was **punching through the chamber walls**, venting
the cavity, and the net shove — proportional to pressure — moved the finger
bodily. An imbalance of 0.176 sits squarely inside the band Tier 1 already
flags.

**Design rule this yields:** a stair-stepped grid needs roughly **two cells
through the thinnest wall** or it perforates it. Now in the warning text.

**Two errors of mine, both the same shape.** I claimed "12× the pressure
gives the same answer, so this is pressure-independent" — I had compared a
converged 5 kPa run against an **unconverged** 60 kPa one. The 15 kPa point
shows clean linear scaling (2.92× for 3×). And I repeated my own script's
"suspect buckling" verdict as though the sweep had established it, when a
perforated cavity explains everything without invoking buckling. Both were
reaching for an interesting explanation before ruling out a boring one; the
boring one was measurable in ninety seconds.

**Still open.** The P2-on-grid curl experiment has not been run at a
resolution where the cavity seals (res 40). Everything measured at res 26 is
void — it was a vented chamber being shoved, not an inflating one.

---

## Session 7 — blocked force, from the energy that was already there

**Built.** Support reactions on both Tier 2 solvers:
`Tier2Result.reactions` (N, per node, zero away from supports) and
`.reaction_total(selector, vertices)`. This is the **blocked force** — what
the fixture has to supply to hold the part — which is one of the two numbers
a gripper is specced by.

No new physics. The minimiser zeroes the energy gradient over the *free*
degrees of freedom, so whatever remains at the *fixed* ones is the reaction:
`R = dU/du|fixed − f|fixed`, taken at the solution. Reading it off the same
energy the solve minimised means it cannot disagree with the deformation it
accompanies, the way a separately assembled reaction calculation can.

**Verified by global equilibrium** — exact, and independent of whether the
elasticity is right: every applied newton comes back out through a support
(within 5%). Plus two checks that the number is the reaction rather than
something else: exactly zero away from supports, and doubling the load
doubles it (2.00 ± 5%).

Sign convention checked explicitly rather than assumed, since a
wrong-signed reaction still balances in magnitude: internal force is
`−dU/du`, so `−dU/du + f + R = 0` gives `R = dU/du − f`, the force the
support applies *to the body*. Units too — `strain_energy_of` returns
unscaled joules against positions in metres, so its gradient is newtons and
needs no `energy_scale` correction.

**P2-specific trap, caught by the same test.** A P2 result reports
displacement at corner nodes for drop-in compatibility. Truncating the
reactions the same way would discard what the *midside* nodes carry — and on
a clamped face that is most of it, because a quadratic triangle's corner
basis functions integrate to zero over the face. `_fold_midside_reactions`
splits each midside reaction between the two corners of its edge, preserving
the total. Worth noting this is the **second** time that one fact about P2
basis functions has bitten, the first being consistent pressure loading; it
surfaces in opposite directions and looks like a physics error both times.

**Not done:** payload. `contact_force()` already gives the obstacle
reaction; what remains is summing over the grip patch and testing against
the friction cone rather than the normal force alone.

---

## Session 8 — payload, and the friction cone verified exactly

**Built.** `XPBDSolver.payload_capacity()` (holdable mass in kg,
`friction_demand`, `holding`, `margin`) on top of `contact_force_split()`,
which decomposes the contact reaction along each node's own contact normal.

**Verified against Coulomb — the cleanest check in this project so far.**
Block on a floor, μ=0.5, lateral load swept 0.2×→2.0× the slip threshold:

| ratio | drift | \|normal\| | \|tangent\| | demand |
|---|---|---|---|---|
| 0.20 | −0.13 mm | 0.08711 | 0.00871 | 0.168 |
| 0.50 | +0.12 | 0.08711 | 0.02178 | 0.261 |
| 0.80 | +0.47 | 0.08711 | 0.03484 | 0.400 |
| 1.20 | **146.5** | 0.08711 | **0.04355** | **0.500** |
| 2.00 | **626.5** | 0.08711 | **0.04356** | **0.500** |

Normal force **constant at 0.08711 N across a 10× range of lateral load** —
a genuine decomposition. Tangential tracks the applied load below the cone,
saturates at exactly μ·N above it (0.04355 vs 0.043555 predicted, identical
at 1.2× and 2.0×). Demand pins at 0.500 = μ. Drift 0.47 → 146 → 626 mm.

Swept rather than single-point deliberately: a solver whose friction never
released would pass any sub-threshold case.

**Design point written into the code.** Payload is *not* clamping force. A
grip can fail with the normal force at maximum, so `holding` keys off
`friction_demand ≥ μ`, not force. And the demand metric sums per-node
magnitudes rather than the norm of the vector sum — on a real gripper the
tangential forces on opposite faces cancel vectorially while both still
demand friction, so the vector total reads zero demand at the moment the
object squirts out.

**Noise floor recorded as `FRICTION_DEMAND_NOISE_FLOOR = 0.08`.** At light
load, demand read 0.168 where 0.100 was correct, converging to exact (0.400)
by 0.8× the cone. Without that stated, a lightly-loaded grip reads as using
a fifth of its friction budget when it is using a tenth.

**A test caught a conceptual error the write-up missed.** `friction_demand`
**saturates**: it read 0.500 at both 1.2× and 2.0× the slip load while the
block drifted 146 mm and 626 mm. It measures how *close* you are to the
limit, not how far past — so "exactly at μ" and "sliding freely" are
indistinguishable by it. A strict `demand < μ` therefore reported *holding*
for a sliding block, since the saturated value lands a hair under μ in
floating point. That is the dangerous direction for a payload figure: it
would say a gripper holds what it drops. Fixed with
`HOLDING_MARGIN = 0.02`.

The saturation was visible in the sweep table above and I read past it while
calling the run "the cleanest verification in the project". The assertion
found what the summary did not.

**Scope limit, stated rather than implied:** verified on a *flat rigid floor
with a uniform normal*. A real grip is curved and deforming, where the
normal varies across the patch and the per-node decomposition does more work
than this test exercises. Added to ROADMAP.

---

## Session 9 — arc fitting: built, and it does not rescue curl

**Built** `sim/curvature.py`: `fit_arc()` (algebraic Kåsa circle fit,
signed curvature, sweep angle, residual) and `centreline()` (cross-section
averaged sampling). Curvature is the right quantity for an actuator anyway —
a PneuNet is specced by swept angle, which is curvature × length, while tip
deflection conflates bending with stretching and a pressurised finger does
both.

**Verified:** recovers a known radius to **1e-9 relative** at R = 50, 200,
1000; sweep angle exact; mirroring the bend flips the curvature sign to
−1.000 with the radius unchanged.

**The negative result, which is the point.** Arc fitting cannot see under
the noise floor. On a 50mm centreline at this project's measured 0.065mm
mesh scatter:

| signal/noise | 0.77 | 2.3 | 7.7 | 23 | 77 |
|---|---|---|---|---|---|
| curvature error | 1106% | 126% | 10.8% | 2.3% | 0.6% |

The PneuNet curl signal sat at **S/N 0.86**. Averaging 15 points helps a
great deal at decent S/N and does nothing at all below it. **Both cheap
levers for curl are now closed** — element order (Session 5) and estimator
(here). What remains is raising the signal or lowering the floor: a
structured symmetric mesh, or a half-model with a symmetry plane.

**Guard written into the code.** `MIN_SIGNAL_TO_NOISE = 8`, because without
it the fit reported a sagitta of **1.216mm for a true bend of 0.05mm** — a
24× overestimate that would read as dramatic curl. Same failure shape as
everything else here: not a crash, a confident wrong number.

**Two bugs found by the tests, of different kinds.**

*Real:* a perfectly straight line came back as a circle of **radius 15mm**.
Collinear points make the circle system rank-deficient and `lstsq` returns a
minimum-norm solution rather than failing. `curvature` landed on zero via the
sign term, so the fit *looked* right while `radius` was meaningless.
Straightness is now tested before the circle fit runs.

*Real:* `centreline` dropped the last cross-section — bins were half-open, so
the node exactly at the maximum coordinate fell out of every bin. On a
cantilever that is the tip, the one slice a curl measurement can least afford
to lose.

**Two failures that were my tests, not the code**, recorded so they are not
re-investigated: negating the radius to "flip" an arc is a 180° rotation, not
a reflection, and rotation preserves curvature sign correctly. And a bound of
0.8mm on averaged bin means was tighter than the statistics allow — 20 nodes
at sd 2.0 leaves a standard error of 0.447, so 3σ is 1.34.

---

## Session 10 — P2 in the UI, and a test that cost 175 CPU-minutes

**Built.** Quadratic elements are now a fourth quality option: "Tier 2
quadratic" in the toolbar, `quality="tier2_p2"` over the socket, routed
through `solve_accurate(order=2)`. Its element budget is separate —
`TIER2_P2_ELEMENTS = 220` against the linear tier's 500 — because P2 carries
ten nodes per element instead of four (~2.5× the DOF for the same count) and
is accurate at far coarser meshes, so keeping the count pays for resolution
twice.

**Verified by spying on what the solver actually received**, not on whether
the response looked plausible. A quality string falling through to the
linear path would return a converged, believable answer ~40% short of closed
form (0.505 vs 0.873 measured) with nothing in the output to say so. Both
directions are pinned: `tier2_p2` → order 2 at the coarser budget,
`tier2` → order 1 at the original.

**Measured accidentally, worth keeping:** `solve_accurate(order=2)` on a
seed part burned **175 CPU-minutes** when the test spy called through to the
real solver. `target_elements` does not bind on the conforming mesher —
tetgen's quality refinement produces tens of thousands of elements whatever
is requested — and P2 puts ten nodes on each. The test now stubs the solver
and asserts on the recorded arguments: **6 seconds**.

Two lessons. P2-on-conforming is a batch operation, not an interactive one,
and the interactive path survives only because `TIER2_MAX_ITERATIONS` caps
it. And a routing test should stub the thing it is routing to — calling
through made the test a performance benchmark of the slowest path in the
project. Added to ROADMAP: make `target_elements` actually bind.

**Also noted:** two full suites were running concurrently for a stretch
(one superseded, 73 CPU-min in) which is why recent runs took ~an hour. Stop
the previous suite explicitly rather than assuming it finished.

---

## Session 11 — target_elements cannot bind, and why that is the answer

The open item was "make `target_elements` actually bind on the conforming
mesher". Measured, and it turns out to be the wrong goal.

**What actually controls element count.** Not `target_elements`, and not
`max_volume`. It is tetgen's radius-edge bound (`minratio`), now exposed as
`quality_ratio`. On an 80mm cantilever with a 300-face surface, against the
closed-form deflection:

| `quality_ratio` | 1.4 | **1.8** | 2.2 | 3.0 | 5.0 |
|---|---|---|---|---|---|
| elements | 28557 | 17601 | 12169 | 9596 | 7709 |
| seconds | 373 | 99 | 86 | 70 | 50 |
| fraction | 0.619 | 0.583 | 0.533 | 0.525 | 0.475 |

3.7× fewer elements costs 23% of the accuracy, and **by 2.2 the tier is
already inside Tier 1's 0.36–0.56 band**. A Tier 2 that honours a small
element budget has stopped earning its cost, so there is no setting that is
both small and accurate. The strict default stays for that reason, not
because it is cheap.

**`max_volume` is inert.** Ten runs — five `quality_ratio` values × two
`max_volume` values 5× apart — gave **byte-identical element counts every
time**. Quality refinement already subdivides finer than any volume target
worth setting, so `maxvolume` is always the looser constraint and never
binds. `conforming_tetmesh` derived it from `target_elements` and passed
tetgen a parameter with no effect, which is exactly why the budget looked
broken. Still passed, because it does bind with `quality=False`.

**`target_elements` reaches tetgen only through surface decimation**, weakly
and non-monotonically: 200 requested → 10476 elements, 500 → 17601,
1000 → 15159 (fewer than 500 gave).

**Written into the code:** `ELEMENT_OVERSHOOT_WARN = 4.0` warns when the
mesh exceeds the request fourfold, naming both escape routes and pointing at
the trade table. That warning would have saved this fire and the previous
one — a P2 solve on such a mesh cost 175 CPU-minutes before anyone noticed
the budget was ignored.

**Caveat on the fractions:** every value above sits below Tier 2's
documented 0.71–0.75 band, including the strictest. This sweep used a
300-face decimated surface, far coarser than normal, so *surface* resolution
limits accuracy independently of the quality refinement. The trade curve's
shape is trustworthy; its absolute level is specific to that surface.

---

## Session 12 — self-contact, the last unbuilt piece of the gripper story

**Built** `SelfContact`. A part cannot query itself as a field the way rigid
`Contact` does — its own surface moves with the solve — so this is a
proximity search over surface nodes each step (cKDTree), with topological
neighbours excluded.

**The exclusion is the crux.** Every surface node has neighbours nearer than
any plausible contact thickness, so without dropping them the surface pushes
against itself everywhere at once and the part *inflates* — a failure that
reads as a material property, and that arrives with a perfectly
healthy-looking contact gap. Adjacency is computed once and grown
`exclude_rings` times; the topology does not change during a solve, only the
positions.

**Verified as a paired invariance**, on a U squeezed shut, because neither
half proves anything alone — a gap that stays open might only mean the load
was too weak to close the arms:

| | min gap | peak displacement |
|---|---|---|
| without self-contact | 0.569 mm | 39.676 mm |
| with, thickness 1.5 mm | **1.581 mm** | 39.582 mm |

Gap holds at the requested thickness; **peak displacement essentially
unchanged** (39.68 → 39.58), so no spurious inflation. Two further guards:
an unloaded cube must not move under the constraint (energy from nowhere),
and self-contact forces the numpy backend since the XLA kernel has no
self-contact term and would otherwise return a converged solve of the part
passing through itself.

**Known limitation, stated in the dataclass:** node-versus-node, not
node-versus-triangle. Contact is visible only at node resolution, so a
`thickness` below the mesh's node spacing lets two surfaces slip between
each other's samples. A node-triangle formulation is the correct fix and a
larger piece of work. Added to ROADMAP.

**Measurement caveat I did not paper over:** the rest gap read 10.692 mm for
a modelled 6 mm gap, because the probe's node filter uses strict
inequalities and excludes the nodes on the inner faces. The absolute
separation numbers are therefore not true surface distances — the 0.569 vs
1.581 comparison against a 1.5 mm thickness is what the result rests on.

---

## Session 13 — why a symmetric part still curls: elements, not nodes

Ran the one untried configuration for curl — **P2 on a grid mesh**, cavity
sealed (2.0 cells through a 3 mm wall), symmetric control first, cavity leak
and non-convergence both treated as fatal:

| variant | tip | kappa | S/N |
|---|---|---|---|
| symmetric control | +0.2431 mm | +0.000581 | 6.38 |
| thick base | +0.3151 | +0.003406 | 3.34 |
| thick top | +0.2603 | **−0.016802** | 2.90 |

Curvature **flips sign with the asymmetry** — real signal, and the arc fit
discriminates 4.5× better than tip displacement (kappa ratio 5.87 vs tip
1.30). But the flip is badly asymmetric rather than ±, and every arc fit is
below its own S/N threshold. **INCONCLUSIVE**, correctly reported.

**The finding: `mirror_symmetry_error` was measuring the wrong thing.** The
control mesh reported 0.0007 mm node asymmetry — near-perfect — and still
produced 0.243 mm of spurious curl on a 0.650 mm peak, 37% of the
deformation, from a part that must have exactly zero by symmetry.

Measured on a centred box:

| resolution | node mean | node unpaired | element mean | element unpaired |
|---|---|---|---|---|
| 6 | 0.00000 | 0.000 | 0.814 | **0.667** |
| 10 | 0.00000 | 0.000 | 0.489 | **0.667** |

Nodes perfect; **two thirds of elements have no mirror partner**. That 2/3 is
the Kuhn/Freudenthal signature — six tets per cell, two self-mirror, four do
not — and it is **identical at both resolutions**. The bias is topological,
so refinement shrinks its length scale without removing it. No amount of
refining lowers this floor.

`mirror_symmetry_error` now reports `element_mean` and
`element_unpaired_fraction` alongside the node figures, because the node
figures alone gave false confidence — I built that diagnostic last session
and it would have called this mesh ideal.

**Do not** attempt curl again by refining the grid. What is left is a mesh
whose *elements* mirror: a half-model with a symmetry plane, or a
mirror-symmetric cell split. Recorded in ROADMAP with a third option (the
flip-pair differential) and the caveat that its common-mode assumption did
not hold on this data.

---

## Session 14 — curl measured: the floor was chiral, not noisy

**The obstacle was never noise.** Five attempts tried to raise the signal
above a 0.24mm "floor" — thicker asymmetry, higher pressure, P2 elements,
arc fitting, a finer symmetric grid. All failed, because the quantity is a
*deterministic* artifact of the cell split's handedness and does not shrink
with anything.

The Kuhn split gives every cell the same main diagonal, which makes it
conforming and also **chiral**. Mirroring the split flips the artifact
exactly. Measured on a symmetric part, where true curl is known to be zero:

    normal split    +0.2431 mm
    z-mirror split  −0.2431 mm
    sum             +0.00000       ratio −1.0000

Exact, not approximate — the two meshes share every node and differ only in
how each cell is cut.

**So solve the same geometry on both handednesses and average:**

| geometry | normal | mirrored | **true** | bias |
|---|---|---|---|---|
| symmetric | +0.2431 | −0.2431 | **0.00000** | 0.24308 |
| thick base | +0.3151 | −0.2603 | **+0.02737** | 0.28770 |
| thick top | +0.2603 | −0.3151 | **−0.02737** | 0.28770 |

Symmetric gives exactly zero — the technique's own self-check, and the
reason that row is in the table rather than assumed. Thick-base and
thick-top give **exactly equal and opposite** curl: the invariance that had
never resolved in five attempts. **The artifact was 10.5× the effect.**

**Built:** `tetmesh.mirrored_cube_tets()` and `tetrahedralize(...,
mirror_split=)`, plus `sim/mirror.solve_mirror_averaged()` returning the
debiased field, the bias it removed, and `bias_ratio` — above ~1 the raw
answer was mostly discretisation.

**A wrong conclusion I nearly drew, now pinned by a test:** the mirrored
split is *not* a symmetric mesh. It is the other handedness of the same
chiral split and is exactly as asymmetric on its own (66.7% elements
unpaired either way). The cancellation comes from using both, not from
either being better.

**Also corrected:** last session's plan named a half-model with a symmetry
plane as the way forward. That does not apply — a half-model exploits
symmetry in the *part*, and the finger being measured is deliberately
asymmetric. There is no symmetry to fold.

**Not done:** the measured curl (0.027mm at 25 kPa on 3mm walls) is small
because the geometry is thick-walled so a grid can hold it. With the floor
gone, thinner walls and higher pressure are now an ordinary parameter study
rather than a measurement problem.

**Follow-up in the same session:** `sim.solve_debiased(field, bcs, ...)`
makes mirror-averaging reachable from the normal Tier-1 API rather than a
scratchpad recipe — meshes both handednesses, solves, and returns
`(mesh, MirrorAveraged)` with the debiased field, the bias removed, and
`bias_ratio`. Guidance in the docstring: use it when the answer has a
**sign** and is small against the deformation carrying it; skip it for a
magnitude, where the bias largely cancels inside the norm and the second
solve is wasted.

---

## Session 15 — curl as a spec: sweep angle in degrees

**Built** `curvature.curl_report()`. Composes what the last four sessions
made: debiased solve, cross-section-averaged centreline, arc fit, and the
S/N refusal. Reports **sweep angle in degrees** — the number a bending
actuator is specced by — with radius, tip deflection, `bias_ratio`, and
`trustworthy`.

Sweep rather than tip deflection because angle is the actuator's own
specification, and because tip deflection conflates bending with stretching
while a pressurised finger does both.

**Verified against known arcs** at three radii: 0.02%, 0.04%, 0.01% error
across 8.6°–57.3°, radius to 0.03%. Plus the sign flips with the bend, and
the report refuses a bend it cannot see (`"NOT MEASURABLE"` in its string
form rather than a number).

**Bug found by the first check, and it was systematic not noisy.** Sweep
read **26.35° against a true 28.648°** — 8% low. `centreline` averages each
bin, so its first and last samples sit half a bin inside the part and the
fitted chord spans only (bins−1)/bins of it. At 12 bins that is exactly the
8% observed. Computing sweep as curvature × full length instead is exact for
an arc, and is also the actuator spec.

Worth noting the shape: an 8% shortfall reads as a plausible modelling
result — shear locking, say — rather than as a sampling artifact. It was
caught only because the check was against an arc whose sweep was known
analytically, not against another solve.

---

## Session 16 — the actuator's characteristic curve

**Built** `curvature.actuator_curve(solve_at, pressures)`: sweeps the load,
reports sweep angle at each, and computes **`linear_fraction`** — the
plateau in curvature-per-kPa.

**Why sweep at all.** Curvature is proportional to pressure while the
response is linear, so the ratio must be flat. A drifting ratio is either
real geometric stiffening or a solver losing accuracy with load, and from a
single pressure those look identical. This project has already been caught
by a ratio that swept through the right answer while two errors cancelled.

**Verified to discriminate**, on synthetic actuators where the answer is
constructed:

| actuator | κ/kPa across 5→40 kPa | linear_fraction |
|---|---|---|
| linear | 0.000400 at every pressure | **1.000** |
| saturating | 0.000708 → 0.000346 | **0.489** |

The saturating case still shows a *growing* sweep, which is exactly why the
raw sweep alone is not enough.

**End-to-end through the real solver** (marked slow): cantilever under a 4×
load sweep, through mesh-both-handednesses → solve → debias → centreline →
arc fit. Plateau holds **above 0.75**. That check reaches past this feature:
a load-dependent response would undermine every material ranking the tool
makes, since comparison assumes two materials under the same load are
compared on the same footing. The synthetic tests cannot catch that — they
feed the estimator a known input; only real solves at different loads can.

Threshold set at 0.75 rather than 0.95 deliberately: a Tier-1 mesh at
resolution 6 carries real discretisation error, and demanding near-perfect
linearity would be a test failing for the wrong reason.

**Not built:** the geometric envelope — what object *sizes* a gripper can
close on. That needs the sweep coupled to self-contact against a target, now
possible since both contact types exist, but a larger piece. In ROADMAP.

---

## Session 17 — fitting a law to measured data

**Built** `materials/fit.py`: `fit_uniaxial(stretch, stress, model)` for Yeoh
and neo-Hookean. Both are linear in their coefficients once the stretch terms
are evaluated, so it is one least-squares solve — no starting guess, no local
minimum. Recovers known coefficients to **1e-9** from clean data.

`E = 6*C10` for an incompressible solid, not `2*C10`. Pinned by a test
because that factor of three would third every stiffness while looking
entirely reasonable.

**Two real findings, both from the first check.**

*A wrong law was passing.* Neo-Hookean fitting a Yeoh curve gives a relative
residual of **0.095**, under the 0.10 threshold I first wrote — so a law that
demonstrably cannot follow the data read as trustworthy.
`MAX_RELATIVE_RESIDUAL = 0.05` now separates it from noisy-but-correct
(0.031).

*A good residual does not mean good coefficients.* With 2% measurement noise
the Yeoh fit reproduces the curve to 3% while **C20 is 44% wrong and C30 25%
wrong** — the higher-order terms are nearly collinear over a finite stretch
range, so the curve is determined and the individual coefficients are not.
Added per-coefficient one-sigma from the least-squares covariance, and
`well_determined`, which correctly flags C10 alone as pinned down:

| coefficient | fitted | 1σ | true | well-determined |
|---|---|---|---|---|
| C10 | 16289.5 | ±295.7 | 17000.0 | True |
| C20 | −335.6 | ±87.9 | −600.0 | False |
| C30 | 67.2 | ±7.7 | 90.0 | False |

Without that, someone quotes C20 as a measured material property when the
data never determined it.

*Small-strain data is refused* below stretch 1.3 — every hyperelastic law is
linear near the origin, so such a fit has one number and invents the rest.
Its residual is 1e-16, which is exactly why residual alone cannot be the
check.

**Not done:** Ogden (not linear in its coefficients, needs a real optimiser),
biaxial/planar data, and wiring a fitted law into `Material` so a solve can
use it. In ROADMAP.

**Follow-up, same session — the fit reaches the solver.**
`material_from_fit(fit, name)` turns a fitted curve into a `Material`, with
`E = 6*C10` from the law itself and an untrustworthy fit refused by default.

**Closed loop measured**, and most of the apparent error was mine:

| | ratio |
|---|---|
| as first measured | 1.62–1.66 |
| corrected to the mesh's real area (20.73 mm, not the nominal 20.0) | 1.51–1.54 |
| corrected to the free gauge (16 mm, not the full span) | **1.175–1.275** |

I had divided by a nominal cross-section the stair-stepped mesh overshoots
by 3.6%, and by a span that includes the clamped and loaded slabs, which do
not stretch. Together ~60% of a 64% discrepancy. **The first result looked
like a solver problem and I nearly reported it as one** — the flat ratio
across a 13× sweep was the clue that it was scaling rather than
constitutive.

Residual 18–28%, drifting upward with load, so a stiffness-shape effect
rather than a constant — consistent with volumetric locking in linear tets
at ν=0.499. The **shape** is followed: ratio varies under 10% of itself
across the sweep, which is the claim worth making. Test asserts both, with
the magnitude bound explicitly weak and the shape bound tight.

Open: whether P2 shrinks that residual, since locking is the suspect.

---

## Session 18 — the locking hypothesis, tested

Last session left an open question: was the 18–28% closed-loop residual
volumetric locking? Tested by changing **only the element order** — same
mesh, same material, same loads:

| force | P1 ratio | P2 ratio |
|---|---|---|
| 2 N | 1.175 | **1.004** |
| 14 N | 1.259 | **1.026** |
| 26 N | 1.275 | **1.025** |

**Confirmed.** P2 closes to 2.6%, and its ratio is flat (2.2% spread across
a 13× force range) where P1's drifts from 1.175 to 1.275. Flat is the
stronger claim — the solve follows the fitted curve's shape rather than
crossing it once.

The improvement **grows with load**, which is what locking predicts: it
worsens with strain, so removing it should help more at higher force. A fix
that helped uniformly would have pointed at a constant scaling error
instead, so the *pattern* of the improvement is part of the evidence, not
just its size.

**The full material pipeline is now validated end to end**: measured curve →
least-squares fit → `Material` → P2 hyperelastic solve → measured stretch →
back to the curve, closing to 2.6%. Until now the tool's materials came from
datasheet moduli, which are a tangent at the origin describing silicone far
below the strains these parts run at.

Both loops are pinned as tests: P1's known locking error (bounded 1.0–1.45,
shape < 1.15) and P2's near-exact closure (within 6%, shape < 1.05). Keeping
the P1 one documents the difference rather than hiding it.

**Limits recorded, not implied.** Individual fitted coefficients are often
undetermined even when the curve is reproduced — C20 was 44% wrong under 2%
measurement noise — so `well_determined` exists and C20 must not be quoted
as a material property. And this validation is **uniaxial only**; a pull
says little about biaxial or shear response, which is what a pressurised
membrane actually experiences.

---

## Session 19 — the verification loop was not verifying

**Fixed** the suite runtime: **100 minutes → 3:00**, 33×, nothing deleted.

Six consecutive verification passes had gone stale before finishing, each
obsolete by the time it reported. A pass that outlives the interval between
commits never covers the commit it was started for — the loop was
*performing* verification without achieving it. Same failure shape the
project keeps finding in its physics: something that looks like it is
working, produces plausible output, and is not doing the job.

**Measured before marking.** `--durations=0` over a full run:

| bucket | tests | time | share |
|---|---|---|---|
| ≥20s | 43 | 5801s | **97%** |
| 5–20s | 9 | 118s | 2% |
| <5s | 103 | 73s | 1% |

43 tests carry 97% of the runtime and every one runs a real solve. Markers
applied programmatically from that list rather than from my guess about
which tests were expensive.

| tier | tests | measured |
|---|---|---|
| `pytest` | 168 | **3:00** |
| `pytest -m solve` | 37 | ~60 min |
| `pytest -m slow` | 9 | ~25 min |

**Two failures during the change, both caught cheaply.**

*The `addopts` edit silently no-opped.* A heredoc replacement did not match,
so the markers block updated while the selection expression did not — the
suite would have kept running everything while I claimed three minutes.
Caught by `--collect-only`, which showed 9 deselected where 46 was expected,
in under two seconds. That check is now the thing to run after touching test
selection: it verifies the intent, not the outcome, and takes no time.

*`test_api.py` had no `pytest` import*, never having needed a marker before.
Failed loudly at collection, which is the good kind.

---

## Session 20 — convergence, and requiring it to actually converge

**Built** `sim/convergence.py`. Refines a solve across resolutions and
reports successive relative changes, observed order, and a Richardson
extrapolation.

**Verified against constructed sequences** where the answer is known: an
`h²` error gives order **2.00** and extrapolates to the limit exactly; an
`h¹` error gives order **1.00**. A real cantilever refined 6→14 settles
(2:22 in the `solve` tier).

**Caught myself mid-build.** I wrote into the `monotone` docstring that "a
settled last change can happen by luck on a wandering sequence" — and then
did not enforce it. The constructed wandering case (values 5.0, 9.0, 5.2,
5.21; changes 0.44, 0.73, **0.002**) reported `converged=True`, because its
final change clears any reasonable threshold. That reads exactly like a
settled answer.

`converged` now requires **both** a small final change and monotonically
shrinking ones, and Richardson falls back to the last value rather than
extrapolating from a wandering sequence — an extrapolation from noise is a
confident number with nothing behind it.

**Scope stated in the module, not implied:** a systematically wrong
formulation converges beautifully to the wrong number, and this project has
produced several. Convergence rules out *discretisation* error, which is one
of two things that can be wrong. Necessary, not sufficient.

The real-solve test asserts only that changes **shrink**, not that they reach
a tolerance. Tier 1 stair-steps its boundary and converges at first order
against a geometric error refinement cannot remove; demanding tight
convergence would be a test failing for the wrong reason. The reported
`order` is what distinguishes "mesh too coarse" from "limited by something
refining cannot fix" — and it is why Tier 1's accuracy is a band, not a
number.

---

## Session 21 — the substep dependence, characterised but not explained

XPBD's `α/dt²` exists so the converged equilibrium is timestep-independent.
It is not. Measured with iterations held at 200 so every substep converges,
every run `converged=True`:

| substeps | 4 | 8 | 16 |
|---|---|---|---|
| deflection | 1.6132 | 1.4161 | 1.3485 |
| change | — | −12.2% | −4.8% |

Doubling *iterations* instead (32 substeps, 25→50) moves it **−1%**. The
dependence is on the timestep, not on under-iteration.

**Ruled out by measurement rather than argument:** not truncation (a 15×
longer step budget gives **bit-identical** answers, all converged), not total
work (the spread persists at constant `substeps × iterations`), not the
per-substep damping (removing it leaves the spread, though it does make the
sequence non-monotone — the scheme leans on damping for stability more than
the formulation admits).

**It converges.** Through the `convergence_study` built last session:
monotone, order **1.54**, extrapolating to **~1.313**. Substep count is a
time-discretisation parameter like mesh resolution — exact only as
`sub_dt → 0`. That is a real limitation, not a broken formulation, and it
reframes the right response for a caller: study convergence in substeps the
same way you would in mesh size.

**Practical exposure is ~5%, not 12%.** The 12% is the 4→8 doubling and no
preset uses it — `preview` is 16 substeps, `accurate` 32, and at 16 the
answer is already ~2.5% from the extrapolated limit. Quoting 12% alone would
overstate what anyone meets.

**A flaw in my own experiment, caught mid-run.** The first sweep held
`substeps × iterations` constant to control for total work — which
*confounded* the variables, since raising substeps lowered iterations per
substep. It produced a clean monotone trend and an order-0.74 estimate
describing two things moving together. Same shape as the physics bugs here:
a measurement that looks controlled, trends convincingly, and answers a
different question. The numbers above come from holding iterations fixed
and high.

**Still unknown:** why `dt` fails to cancel. Suspect is the per-substep `λ`
reset discarding accumulated constraint force. Untested, and recorded as
such rather than asserted.

`SolveResult.substeps` carries the count so two answers are only compared at
equal substeps. The pinning test asserts the dependence **exists** — it will
start failing if someone fixes this, and the docstring says so, because a
test that silently passed through a fix would hide good news as effectively
as bad.

**Follow-up, same session — the fourth point arrived and the severity fell
again.** 32 substeps at 200 iterations gives **1.3241**, completing the
sequence:

| substeps | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| deflection | 1.6132 | 1.4161 | 1.3485 | 1.3241 |
| change | — | −13.9% | −5.0% | −1.8% |

`convergence_study` now reports **`converged=True`**, order **1.47**,
extrapolating to **1.3103**. Against that limit `preview` (16 substeps) is
2.9% out and **`accurate` (32) is 1.1%** — the tier used for considered work
is within about one percent of its own timestep-converged answer.

So the honest severity fell twice as data arrived: 13.9% per doubling at the
coarse end, ~5% between presets as configured, ~1.8% from substeps alone,
and ~1.1% for the accurate tier against the limit. The first number was true
and would have been the misleading one to report.

---

## Session 22 — parameter sweeps, and a theory reference that was wrong

**Built** `sim/sweep.py`: `parameter_sweep(solve_at, values, alternate_solve=)`
varies a design parameter and reports the response, its **log-log exponent**,
and whether the trend exceeds the sweep's own numerical noise.

**The confound it exists for.** `compare_materials` holds one mesh fixed, so
the mesh cannot contribute to the difference. A *geometry* sweep cannot do
that — change a wall thickness and the mesh changes with it. So
`alternate_solve` re-runs each point at a second resolution, and
`trustworthy` requires the response to span 5× the resulting floor. Omit it
and `trustworthy` is **False**, because an unmeasured noise floor is not a
small one.

**Verified against the closed form**, cantilever swept 8→22 mm:

| | value |
|---|---|
| measured exponent | **−2.73** |
| analytic composite (bending + shear) | **−2.918** |
| bending-only | −3.000 |

Noise floor **0.29** — large, worst at the thinnest section where a coarse
mesh resolves an 8 mm wall badly — and the trend spans **14.7**, clearing it
50×. That is the mechanism working: a big trend survives a big floor and a
small one would not. Synthetic checks confirm the other direction — a flat
response with 1% scatter is correctly refused.

**The theory reference was mine and it was wrong.** I wrote "theory −3.00",
measured −2.73, and was about to record a 9% discrepancy against Tier 1's
known limitations. But −3 is *bending only*: the cantilever also carries a
`t⁻¹` shear term, and at L=64 with t up to 22 the beam is stubby enough to
shift the composite exponent to **−2.918**. The measurement was 6% from the
right theory, not 9% from the wrong one.

Every previous instance of this pattern here made a number look *better*
than it was. This one made it look worse — same root cause, comparing
against a formula that does not describe the case. The test asserts against
−2.918 with the derivation in its docstring so nobody re-derives −3 and
concludes the solver drifted.

---

## Session 23 — inverse design, and an error that was a bias

**Built** `sim/inverse.py`: `solve_for_target(solve_at, target, bounds,
response_noise=)` runs the design loop backwards — "what thickness gives 1mm
of tip deflection?"

**Why it needs more guarding than a sweep.** A root-finder always returns a
number; it cannot fail loudly. An unreachable target walks to an endpoint, a
noisy response gets sixteen digits quoted on a quantity known to two, and a
non-monotone response yields one root of several silently. All three render
as a clean answer. Three guards, each verified:

| failure | guard | measured |
|---|---|---|
| unreachable | raises, naming the achievable range | "spans only [0.005, 0.625]" |
| undetermined | `uncertainty` = noise/sensitivity + half bracket | flat response halts in ≤4 solves |
| non-monotone | every midpoint checked against its bracket | finds 7.461 vs true 7.472 and *still refuses* |

That last one is the one worth keeping: it found the **right** root and
declined to certify it, because with a turnaround inside the bracket it
cannot know which root it landed on.

**Bisection over Newton/secant**, despite each evaluation being a full solve.
Secant divides by a difference of noisy values and is least stable exactly
where the response is flattest — which is where the answer is least
determined anyway. Robustness beats evaluation count when a wrong answer
looks like a right one.

**Verified by cross-resolution round trip.** Target from a resolution-10
solve at 14mm, search at resolution 8 — so the truth is genuinely perturbed
by discretisation rather than exact by construction. Taking the target from
the same resolution would have made it exact and proved nothing.

| | |
|---|---|
| recovered | **13.25 mm**, 7 evaluations |
| true | 14.0 mm |
| error | 0.75 mm, inside the stated **0.96 mm** band |
| relative uncertainty | 7.3%, inside the 10% bar |

**The finding: the error is a bias, not scatter.** Resolution 8 is stiffer
than 10 (1.0705 against 1.2286 at 14mm), so reaching a target set by the
finer mesh needs a *thinner* beam — the search sits consistently below the
truth rather than wandering about it. I had been treating `response_noise`
as random scatter, and it is not. Using the largest local disagreement
(0.182) leaves 22% of the band spare; using the value at the root (0.148)
leaves 9%. The conservative figure is doing real work, and that is now
written into `solve_for_target`'s docstring rather than only here.

**Also measured:** the local noise floor near the root is **0.18**, not the
sweep-wide 0.29 from Session 22 — that figure was dominated by the 8mm end
where a coarse mesh resolves the wall badly. Worth knowing before quoting
0.29 as this solver's noise everywhere.

**Process note.** I wrote predicted numbers (15.75mm, 3.02mm band,
`trustworthy=False`) into the test docstring before the run finished, which
is recording intentions as measurements. The real result was *better*
determined than the guess. Replaced with the measured values; flagged here
because a placeholder that never gets corrected is indistinguishable from a
measurement.

**Not done:** multi-parameter search, and the JAX-gradient path. Tier 2 is
differentiable so a gradient method is available, but bisection had to come
first — a gradient result needs something trustworthy to be checked against.

---

## Session 24 — peak strain, and a diagnosis I had backwards

**Built** `sim/strain.py`: peak principal strain, where it is, how
concentrated, and margin against a datasheet break strain. Works off
`positions`, so both tiers feed it on the same vertex set.

**Engineering strain, not Green-Lagrange.** Datasheets quote elongation at
break as a percentage (Ecoflex 00-30 at 900%) and that is `L/L0 - 1`. The
Green-Lagrange measure a finite-strain formulation carries internally is
`(L²-1)/2`, reading **1.5 against 1.0** at 100% strain. Wrong measure →
condemn parts that are fine, against a datasheet, plausibly.

**Rotation invariance via `C = FᵀF`**, measured at 4e-16 for 40°. The
small-strain tensor's failure here is nastier than expected, and I had to
measure it twice to describe it right. On a *pure* rotation its error is
entirely compressive (`cos θ - 1`, −13.4% at 30°) while its max principal
value stays at exactly zero — so a tension-only peak reads clean and the
error is invisible. My first write-up claimed it "reports spurious strain";
that was directionally right and wrong about which component. Combined with
real stretch it surfaces as **under-reporting**:

| rotation | true | small-strain | error |
|---|---|---|---|
| 0° | 0.500 | 0.500 | 0.0% |
| 15° | 0.500 | 0.461 | −7.9% |
| 30° | 0.500 | 0.345 | −31.0% |
| 40° | 0.500 | 0.229 | **−54.2%** |

Under-reporting is the dangerous direction: safe-looking parts that are not.

**Verified on a real cantilever, two ways.**

*Location*, against bending theory: peak at z=10.4 on a beam clamped below
z=6 — first 15% of a 70 mm span — and |x|=4.43 against a 5.06 surface.
Root surface/neutral-axis ratio **2.37**, not the ~12 linear-in-x bending
suggests, and that is correct for a *principal* strain: bending strain
vanishes on the neutral axis but shear is largest there.

*Scaling*, the plateau check: peak/force over 8× load = 1.000, 0.998, 0.993,
0.983. Flat to 1.7%, drifting gently down — geometric stiffening.

**The magnitude does not converge, and the reason is not what I assumed.**

| res | 6 | 8 | 10 | 12 |
|---|---|---|---|---|
| peak | 0.00775 | 0.01047 | 0.01226 | **0.01148** |
| p95 | 0.00504 | 0.00630 | 0.00771 | **0.00703** |

Peak still moving 6.8% at the finest pair, and it *reverses*.

I expected this and expected the cause to be that a peak is a single-element
extremum — so the p95, resting on hundreds of elements, should behave. **It
is worse** (9.7%), and it turns around at the same refinement. Two
statistics with completely different single-element sensitivity failing
together, reversing in the same place, is not peak noise. It is the whole
strain field moving: Tier 1 stair-steps its boundary, so refining changes
the part's *shape* as well as its discretisation — worst exactly at the
surface where bending strain peaks. `concentration_factor` is still worth
having, but it does not rescue the magnitude and I have stopped implying it
does.

**A flattering convergence order is a warning, not a result.**
`convergence_study` reported **order 4.53** on the peak sequence. A
linear-tet displacement solve cannot converge at fourth order; the number is
high precisely *because* the sequence reversed and made the last difference
small. Worth remembering — an implausibly good order means look harder.

**Written into the code:** `magnitude_trustworthy` needs a second resolution
and is False without one; `PEAK_CONVERGENCE_CHANGE = 0.05` is set from what
a fatigue number needs (life goes as a high power of strain amplitude), and
Tier 1 does not meet it. `localised` still flags a peak resting on a handful
of elements, which is necessary and, as measured, not sufficient.

**Not done: fatigue proper.** Cycles-to-failure needs the magnitude, so it
waits on P2 or a conforming mesh clearing the convergence bar — now a
measured prerequisite rather than a guess about which to build.

---

## Session 25 — fill time, and the roadmap entry was wrong

**Built** `sim/pneumatic.py`: `fill_report(...)` gives fill time from tube
resistance, chamber capacitance and source capacity, and names **which**
term binds.

**The item's own brief was wrong.** ROADMAP 3.4 read "flow through tubing
sets actuation speed far more than material does". Measured on this
project's 12 mL PneuNet chamber:

| | time to 60 kPa |
|---|---|
| 2 m of 2 mm tube | 5.6 ms |
| pump at 2 L/min | **385 ms** |
| pump at 0.5 L/min | **853 ms** |

Source capacity dominates by **69×**. Sizing tubing to speed up a slow
actuator is, for any realistic tube, the wrong change. Entry rewritten.

**A second method caught a real error in my linearisation.** I first used
ambient as the reference pressure for capacitance. Integrating the exact
compressible fill `dP/dt = (Ps²-P²)/(2RV)` numerically:

| source | ambient ref | mean(source,target) ref |
|---|---|---|
| 80 kPa | 1.57× | 0.93× |
| 150 kPa | 1.90× | 0.93× |
| 300 kPa | 2.63× | 0.95× |

Ambient is wrong in a way that **grows with source pressure** — the failure
that looks like a working model when you only test one operating point. The
mean reference holds flat at 0.93–0.95 across a 4× range. The exact ODE's
`(Ps+P)/2` coefficient says why the mean is right, so this is a derivation
confirmed by measurement, not a fitted correction.

**Verified additionally by:**

*Exact scaling invariances* — `R ∝ L` gives 2.000000, `R ∝ d⁻⁴` gives
16.000000. Exact by construction, so drift would be a coding error.

*Closed form for choking* — `(2/(γ+1))^(γ/(γ-1))` = 0.5283 for air, so
filling from atmosphere chokes above **90.5 kPa gauge**. Inside the range
these actuators run at, so it is checked rather than assumed.

**A self-refuting consistency check, which I did not plan and kept.**
Reynolds is computed from the model's *own* predicted fill time, so a
laminar model that predicts a fill fast enough to be turbulent has refuted
itself. The unrestricted 2 mm tube does exactly that (Re > 2300, so
Hagen-Poiseuille does not give the resistance its own answer came from);
behind a 2 L/min pump the same tube runs at Re 1412 and is genuinely
laminar. So the turbulence guard is not an extra assumption — it is the
model checking its own output against its own premise.

**Compliance is not a correction.** A chamber doubling in volume at 60 kPa
has **2.69×** the rigid capacitance. Left out, fill time is under-predicted
nearly threefold for anything soft.

**Units as a guard.** This module is SI, the rest of the project is mm, and
12000 mm³ passed as m³ is off by 10⁹ while still returning a plausible
number of seconds. Volumes and diameters outside physical plausibility are
refused with the converted value in the message.

**`fill_time` is a bound, not a number** — the two bottlenecks are not
independent (a source at its flow limit is also pushing through the tube),
so the truth is between `max(tube, source)` and their sum. Reporting one
number would imply a composition this model does not resolve.

**Not done:** coupling `dV_dP` to the solver automatically, venting
(deflation is often slower than inflation and is a separate path), and
multi-chamber networks sharing one source. All three recorded in ROADMAP.

---

## Session 26 — the engineering report, and the feature most likely to undo the rest

**Built** `report.py`: `Report(...).to_markdown()` exports geometry,
material, loads, results and the accuracy envelope they sit in.

**Why this one needed guarding more than the solvers did.** Every module
here has spent effort attaching limits to numbers — `trustworthy`,
`magnitude_trustworthy`, `well_determined`, `noise_limited`, `converged`.
A report is exactly where those come off. A value under a title, beside a
unit, in a clean table, reads as a result, and nothing in the table
remembers that its noise floor was never measured. The guards are therefore
documentary rather than numerical:

* `Quantity` **requires a `basis`** — no code path puts a bare float in a
  report.
* `trustworthy=None` means nobody checked, and renders as unchecked rather
  than as fine. Unknown is not a pass.
* Unqualified quantities are marked **on their own table row**. A footnote
  does not travel with a copied row, and a table skimmed for numbers is
  read line by line.
* `certifiable` is False unless every quantity is explicitly verified, and
  False for an empty report — a vacuous `all()` would otherwise make the
  emptiest possible document the most certifiable one.

**The envelope was prose; it is now data.** Tier 1's 0.36–0.56 band lived
in three separate docstrings and ROADMAP.md, so nothing could cite it
programmatically — the exact failure this project keeps writing guards
against. `TIER_ENVELOPES` carries each tier's measured band, what it was
measured against, and the caveats that travel with any number from it. A
report for a tier with no measured envelope is refused.

**Verified by a no-laundering invariance**, a document having no closed
form:

| check | result |
|---|---|
| value survives rendering | worst relative drift **2.0e-06** |
| mark appears **iff** unqualified | exact, every case |
| envelope band + all caveats rendered | 5 of 5 |

The rendering check matters more than it sounds: a fixed decimal format
prints `0.000` for a small strain and `12000.000` for a volume, and the
first of those destroys the number in silence. `%.6g` holds both.

**The end-to-end result is the honest one.** Built from real objects with
nothing rigged for the test, **2 of 5 quantities come back unverified** —
the strain peak because no second mesh resolution was supplied, the fill
time because 150 kPa is choked. A report of this project's current tiers is
**not certifiable**, and says so above the results table rather than below
it.

**Adapters exist so the flag is derived, not chosen.** A caller building a
`Quantity` by hand picks `trustworthy` themselves and the tempting pick is
the flattering one. `strain_quantities` and friends read it off the source
object, and a test pins that the same strain field reported with and
without a second resolution produces different flags — which is only
possible if the adapter is genuinely reading the measurement.

One consequence worth recording: peak strain's *location* and *magnitude*
get separate flags, because they were measured to be worth different things
on Tier 1. A single flag for the pair would have thrown away the more
useful half.

**Not done:** PDF/HTML export and embedded figures, both recorded in
ROADMAP.

---

## Session 27 — cure shrinkage, and a check that was too weak to see its own error

**Built** `fab/shrinkage.py`: `compensate(part, s, kind)` enlarges a part so
the cured casting lands on the drawn geometry. Exported from `softcad.fab`.

**The trap is the datasheet, not the arithmetic.** Shrinkage is quoted both
linearly and volumetrically, and volumetric is very nearly **three times**
linear (2.997× at 0.1%, 2.940× at 2%). A 3% volumetric figure entered as
linear asks for 1.031× compensation instead of 1.010× — **+2.07 mm on a
100 mm part**, everything uniformly too big, rendering as a perfectly
ordinary mold. `kind` is therefore **required with no default**, and a
"linear" figure above 5% is refused with the conversion in the message.

Also: the form is `1/(1-s)`, not `1+s`. They agree to first order and differ
by `s²` — 0.09 mm on 100 mm at 3%, inside a mold register's fit tolerance.
Exact form's round-trip error: **1.1e-16**.

**A real bug, and the first verification hid it.** The invariance is
`cure(compensate(x)) == x`. Checked with `tight_bounds` it reported
**exactly 0.000e+00**. Checked by bisecting the actual zero level set, the
face was **+2.6e-3 mm out** at 1% shrinkage.

The sampled check could not see its own error: `tight_bounds` quantises to
about a grid cell, and that quantisation was present on *both* sides of the
comparison and cancelled. An exact zero from a weak instrument is not an
exact result — and this one looked like the best possible outcome.

The cause was mine. `compensate` and `cure` each estimated the part centre
from sampled bounds, and from *different geometry* — nominal vs enlarged.
Two quantised estimates disagreeing by `e` scale about different points,
which does not compose to the identity: the round trip keeps roughly
`(k-1)·e`, and `(0.0101)(0.26 mm)` is the 2.6e-3 mm observed.
`part_centre` now refines the sampled bounds by bisecting the level set,
and the residual is **0.000e+00** at every shrinkage tested, 0.1% to 4.5%.

**Checked against the closed form too, not only against itself** — an
inverse pair can both be wrong and still round-trip perfectly. The
compensated face sits at `centre + 10·factor` to **~1e-6 mm**, which traces
to the box field's own level-set precision (its nominal face is 4.8e-7 off
15.0), not to this code.

**Scaling about the origin also translates the part.** A chamber drawn at
`center=(0,0,35)` scaled 1.01 about the origin lands at 35.35 — grown *and*
moved relative to the parting plane and registration pins. `compensate`
scales about the part's own centre: measured shift **0.000e+00** against
**0.389 mm** for the naive form.

**Stated rather than detected:** free isotropic shrinkage is assumed. A real
part grips cores and corners, shrinks anisotropically, and keeps residual
stress. Correct for a part that releases cleanly, wrong for one pulling off
a deep core, and nothing here can tell them apart. Recorded in ROADMAP.

---

## Session 28 — minimum wall, a constant that wasn't, and a hole that can't be closed

**Built** `fab/wall.py`: `minimum_wall(part)` finds the thinnest wall by
medial-axis sampling of the SDF — distance into the solid is `-phi`, its
ridge is the medial axis, twice the distance there is local thickness.

**The 26-neighbour ridge test is the difference between working and not.**
Every convex edge has a bisector plane where distance is maximal *along one
axis* while still rising toward the interior, so an axis-only test reports
the near-zero distances beside every edge. On a 20 mm cube: **19.62** with
26 neighbours, **0.571** with 6.

**Verified against closed forms:**

| part | truth | found | error |
|---|---|---|---|
| box 3 mm | 3.00 | 2.873 | −0.18 spacings |
| box 8 mm | 8.00 | 7.810 | −0.27 spacings |
| cube 20 | 20.00 | 19.619 | −1.00 spacings |
| sphere r=5 | 10.00 | 9.670 | −1.73 spacings |

All err **low** — the safe direction here — and the residual is first order
in spacing: error/spacing for the 3 mm box is identical to six decimals
across five resolutions.

**The dangerous failure, measured.** A feature thinner than the sampling is
not reported as thin, it is *absent*, and absence looks like a thick part. A
0.25 mm fin on a 12 mm block at 0.86 mm spacing reports **11.7 mm** — 47×
too thick. It was also **stable across two refinements** (11.660, 11.746,
0.7% apart) before collapsing at the next, so a two-mesh convergence check
would have called it settled. That is worth remembering beyond this module:
agreement between two resolutions is not convergence when both can be blind
to the same feature.

**A constant that looked usable and wasn't — caught by testing the case I
did not want.** A fin centred on a grid plane is detected down to **0.2963**
of the spacing, identical to four decimals across five resolutions. It
looked like a clean geometric constant to build the guard on. Moving the fin
0.37 mm off-grid, or tilting it 23°, scattered the ratio between 0.0084 and
0.2448 — and some of those "detections" were the wedge where fin meets block
rather than the fin at all. The clean number was an alignment artifact.
`MIN_RESOLVABLE_SPACINGS = 2.0` is conservative against a best case of 0.30
*because* real geometry is not grid-aligned.

Had I stopped at the grid-aligned sweep, I would have shipped a detectability
guarantee that was wrong by a factor of thirty for tilted features.

**A hole no resolution closes, pinned rather than papered over.** The check
is asymmetric: a failure is conclusive, a pass is not. The 0.25 mm fin
returns `certifies(2.0) == True` against a 2 mm process minimum — the
process limit clears the resolvable floor so the guard does not fire, while
the violating feature is eight times finer than the grid. Proving no wall
thinner than `P` exists needs every size below `P` resolved, so this is
inherent. `explain()` never says "clears" on a pass: it says *nothing
thinner found*, names the blind spot, and calls it absence of evidence. A
test asserts the known false pass so that closing it would break the test
and lead someone to the reasoning.

**Not done: draft angle.** The machinery exists — `detect_undercuts` already
takes surface normals against a draw direction, so it is reporting the angle
rather than the sign — but it is a separate check and was not built.
Recorded in ROADMAP.

---

## Session 29 — the substep question: suspect refuted, fixed point derived and confirmed

**The recorded suspect was wrong.** ROADMAP 2.3 had carried, untested, that
`λ` resetting every substep discards accumulated constraint force so the
effective compliance is not the `α` assumed. Resetting `λ` per substep is
*standard* XPBD — it is a per-timestep multiplier — and, more decisively,
the fixed point does not depend on it at all.

**Derived the fixed point.** At an exact fixed point of `step()` the velocity
leaving each substep is zero, so the constraints must supply

    Δ = −a(1 − d)·sub_dt²

while a converged inner solve gives `Δ = M⁻¹∇C(−C·sub_dt²/α)`. Equating:

    f·(1 − d) = ∇C·C/α

**`sub_dt` cancels exactly.** So XPBD *is* substep-independent at a converged
fixed point, whatever `λ` does between substeps, and the measured dependence
must be a convergence deficit rather than a defect in the scheme.

**Confirmed by measurement, and the prediction was sharp.** The fixed point
says damping enters **once**, not once per substep — so removing it
multiplies the answer by `1/0.98 = 1.0204` at *every* substep count, against
`1/0.98ⁿ` (1.18 at 8, 1.38 at 16) if it compounded:

| substeps | d=0.02 | d=0 | ratio |
|---|---|---|---|
| 8 | 2.4749 (65 steps) | 2.5243 (235 steps) | **1.0200** |
| 16 | 2.0814 (45 steps) | 2.1234 (390 steps) | **1.0202** |

Predicted 1.0204. The same ratio at both substep counts is the decisive
part — that is what "applied once" means, and it is nowhere near 1.18/1.38.

**I got this wrong first, and the reason is worth keeping.** The same
comparison at a 60-step budget — chosen for cost — gave **0.956 at 8
substeps and 1.316 at 32**: matching neither candidate and disagreeing in
direction with itself. I nearly recorded that as refuting the derivation.
It was measuring transients. **Removing damping costs nearly an order of
magnitude in settling time** (235 steps against 65 at 8 substeps; 390
against 45 at 16), so a step budget adequate for the damped arm silently
truncates the undamped one and the ratio then describes two different
unsettled states.

That also sank the attempt to identify *which* convergence is at fault:
raising iterations 50→200 shrank the 4-vs-16-substep spread from 128% to
24%, which looks like the inner solve — except the 4-substep arm never
reached rest at either setting, so the spread mixes inner-solve error with
an unsettled transient. Recorded as inconclusive rather than as support.

**A methodological note.** My script printed "P1 SUPPORTED" from an
automated threshold while both arms of the comparison carried
`converged=False`. The verdict was computed correctly and meant nothing. A
convergence flag that is collected but not asserted on is not a check.

**Also tried and abandoned:** instrumenting `_apply_constraint` to read the
inner residual `C + α̃λ` directly. `solve_to_rest` dispatches to a
JAX-compiled kernel, so the numpy path is never called, and forcing
`backend="numpy"` at 200 iterations exceeded a 900-second budget.

**Still open:** which convergence — inner solve, outer rest, or both.
Separating them needs rest *enforced* at low substep counts, which is
expensive precisely because low substep counts settle slowest. Recorded in
ROADMAP with the step counts that make the cost concrete.

---

## Session 30 — Ogden fitting, where the residual stops certifying the answer

**Built** `materials.fit.fit_ogden(stretch, stress, terms=2)`, closing the
last open piece of 2.2. Fits `s = Σ μ_p(L^(α_p−1) − L^(−α_p/2−1))` by
nonlinear least squares with random restarts.

**Why this fit is a different animal.** Yeoh and neo-Hookean are linear in
their coefficients, so each is one least-squares solve with one minimum and
the residual settles it. Ogden is a genuine nonlinear search. Measured on
clean two-term synthetic data with 24 restarts: **half the starts reach the
global optimum**, and the rest land on **eleven distinct local minima with
relative residuals 0.008–0.014 — every one inside `MAX_RELATIVE_RESIDUAL`**.
One reports `μ = [14778, 346]` against a true `[6000, 24000]`.

That is the finding. For the linear laws the residual certifies the answer;
here it does not, and nothing about the resulting curve looks wrong. A
single-start Ogden fit is a coin flip. `MIN_START_AGREEMENT = 0.25` requires
a restart consensus, and `is_trustworthy` needs it *as well as* the residual.

**Three further ways the coefficients stop meaning anything**, each measured,
each refused rather than warned:

| failure | measured |
|---|---|
| at a bound | 2% noise → curve good to 2.1%, `α₂` on its limit, `μ = [11866, 175198]` vs `[6000, 24000]` |
| degenerate | two `α` collapsing together, seen at (3.576, 3.575) |
| redundant | one-term data fitted with two → `μ₂ = 0.0` exactly, `α₂ = 0.693` meaning nothing |

**Cross-checked against the existing code path.** Neo-Hookean is Ogden with
one term at `α = 2`. Fitting the same curve both ways gives `α = 2.0000`,
`μ = 2·C10`, and the same Young's modulus from two expressions sharing no
code — `E = 1.5·Σμα` against `E = 6·C10` — agreeing to 1e-6.

**The guard that matters most is at `material_from_fit`.** Tier 2 has no
Ogden energy, and its unknown-model branch falls back to neo-Hookean
**silently**. I checked what that costs rather than assuming it was minor:

| stretch | 1.2 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|
| Ogden / fallback | 1.047 | 1.171 | 1.508 | 2.005 | **2.663** |

The fallback carries the same E, so it agrees where nothing is at stake and
is off by 2.7× at stretch 3 — where these parts actually run. A `Material`
built from an Ogden fit would solve, look entirely normal, and discard the
large-strain curve that was the only reason to fit Ogden rather than Yeoh.
Now refused, with the conversion route named in the message.

**Test-cost note.** The new tests first took 86s because several recomputed
the same 24-restart fit. Shared via module fixtures: **30s for the same 13
tests and the same measurements**. Cutting `starts` would have been the
cheaper-looking fix and would have changed the very landscape sampling those
tests exist to measure.

**Not done:** an Ogden energy in Tier 2 — it needs principal stretches, so an
eigendecomposition of `C` inside the JAX energy — and biaxial/planar data.
Both in ROADMAP.

---

## Session 31 — Ogden in the solver, and a 2.4% error that was a real bug

**Built** `tier2._ogden_energy`, closing the item left open last session and
lifting the `material_from_fit` refusal added then. Ogden cannot be built
from `I1`/`I2` like every other law here — it is written in principal
stretches, so it needs an eigendecomposition inside the JAX energy.

**The hazard, measured before building.** `eigvalsh`'s derivative carries
`1/(λᵢ−λⱼ)`, which is 0/0 at repeated eigenvalues. The repeated cases are
not exotic: **uniaxial and equibiaxial states are exactly the degenerate
ones**, plus the undeformed state every solve starts from. Measured, the
*first* derivative survives this and the **Hessian-vector product returns
NaN** — and Tier 2's Newton-CG is built on `hessp`, so that is fatal.

The singularity is an autodiff artifact rather than physics: for an
isotropic energy the eigenvector terms cancel and the limit exists.
Splitting the eigenvalues by δ and watching the HVP *in the degenerate
subspace itself*:

| δ | 1e-12 | 1e-10 | 1e-8 | 1e-6 | 1e-4 | 1e-2 |
|---|---|---|---|---|---|---|
| hvp | 29.5559 | 29.5609 | 29.5609 | 29.5609 | 29.5634 | 29.8108 |

It **converges** rather than diverging, which is what says the limit is
real. Below ~1e-10 subtractive cancellation shows; by 1e-2 the perturbation
biases the answer. `OGDEN_EIGEN_PERTURBATION = 1e-8` sits mid-window.

**Verified by exact equivalence.** Ogden with one term at `α=2`, `μ=2·C10`
*is* neo-Hookean with `C10` — same energy, one from `I1_bar` and one from an
eigendecomposition, sharing no code. On one mesh, one load: **5.527534 mm
both ways, ratio 1.00000000**.

**It did not agree at first, and the 2.4% gap was a real bug.**
`stiffness_scale` — the per-element factor that re-imposes the material
field on a law whose coefficients are single measured numbers — was computed
only for the three invariant-based laws and left at **1.0 for anything
else**, which now included Ogden. The beam's mesh `mu` was 51724 against a
coefficient reference of 50000, so Ogden solved **2.4% softer** and reported
`converged=False`. Both cleared together once the reference came from
Ogden's own small-strain modulus `2G = Σμα`, which reduces to `2·C10` at one
term with `α=2` as it must.

2.4% is the dangerous size — wrong, but small enough to read as agreement.
I only caught it because the two energies are *provably identical*, so
anything but an exact match had to be a bug. On a **graded** part the same
error would have discarded the material field entirely.

**A test expectation of mine was also wrong.** I had asserted that a
two-term Ogden must give a *different* deflection from neo-Hookean. After
the fix it gives the same one at small strain — correctly, because
`stiffness_scale` normalises every law to the element's shear modulus, so
they agree at small strain by construction. My "must not be 1" was
calibrated against the buggy unscaled behaviour. The right check is at
*matched* small-strain stiffness: two laws with equal `Σμα` but `α = 1.2`
against `α = 6.0` give ratio **1.008 at stretch 1.01 and 8.34 at stretch
2.5**. Through a full solve, a two-term Ogden departs from neo-Hookean
monotonically with load — 1.00002, 0.99751, 0.99523, 0.99302 across a 50×
force range, stiffer, as an `α=4.2` term should be.

**Not done:** biaxial/planar data, and **Ogden is untested on P2**. The
energy is shared and `p2.py` now passes `F` through, so it should work, but
no P2 Ogden solve has been run and I am not claiming one. In ROADMAP.

---

## Session 32 — Ogden on P2: the "should work" that didn't, twice

Last session I wrote that the Ogden energy is shared with P2 "so it should
work, but no P2 Ogden solve has been run", and explicitly declined to claim
it. Running one found **two** faults, both of which that assumption would
have shipped.

**Fault 1 — shape.** Tier 2 passes `(elements,)` invariants; P2 passes
`(elements, quadrature)`; `F` arrives flattened either way. The Ogden branch
returned a flat `(elements*quad,)` which broadcast against the per-element
scale into `(480, 1920)` colliding with `(480, 4)`.

It **raised** rather than going quiet — but only because 4 ≠ 1920. A
quadrature count that divided through would have produced a number instead
of an error, and this project's whole failure mode is numbers rather than
crashes. Fixed by reshaping to the caller's own shape, which `d` already
carries.

**Fault 2 — a duplicated guard that had already diverged.** `p2.py` carried
its **own copy** of the `stiffness_scale` logic, `else: ones` fallback and
all. Adding Ogden to Tier 2's list last session did not touch that copy, so
a P2 Ogden solve would have silently used a scale of 1.0 — the *exact* bug
I fixed one session earlier (2.4% on a uniform part; material field
discarded entirely on a graded one), reintroduced by copy-paste in a second
file.

That is the more interesting failure: the fix was correct, the reasoning was
recorded, and it still did not reach the second call site. Now one
`tier2._stiffness_scale` imported by both, with a test asserting `p2.py`
contains no second copy — so the divergence cannot recur silently.

**Verified**, one mesh and one load:

| | deflection | ratio |
|---|---|---|
| P2 neo-Hookean(C10) | 7.587426 mm | |
| P2 Ogden(α=2, μ=2·C10) | 7.587427 mm | **1.0000001** |
| Tier 2, same pair (regression) | 4.232982 both | **1.00000000** |

Tier 2's exact equivalence survives the reshape unchanged, which is what
makes the shape fix safe rather than merely working. A two-term Ogden also
runs on P2 (7.584257 mm).

**Found and not fixed: P2's `converged` flag is not a quality signal.** Those
two P2 solves agree to 1e-7 while reporting *different* flags — neo-Hookean
False, Ogden True — and the neo-Hookean value is **bit-identical at 120 and
600 iterations**, so it is sitting on a stable fixed point that scipy calls a
failure. Tests on P2 therefore assert on the value, not the flag, and the
solve-tier test says so in its docstring. Recorded in ROADMAP.

**Not done:** biaxial/planar test data.

---

## Session 33 — the convergence flag was reporting the optimiser's opinion

Last session I recorded, unfixed, that P2's `converged` flag disagreed
between two solves that agreed to 1e-7. Chasing it found something worse
than a P2 quirk: **the flag carried no information on either tier.**

`Tier2Result.converged` was `bool(scipy_result.success)`. Measured on one
cantilever — four genuinely converged solves, four deliberately truncated:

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

`success` is True **exactly once**, on one of the *converged* runs while
three equally converged ones report False, and it never separates a
converged solve from one stopped after two iterations. Newton-CG reports
"precision loss" on a problem it has solved to 1e-9 of the applied load.

A caller checking that flag would have rejected every good answer. That is
worse than no flag, and it had been sitting in a field every result carries.

**Replaced with a physical criterion:** the residual (unbalanced) force as a
fraction of the applied load — checkable, tier-independent, and meaningful
to read. The two groups separate by **six orders of magnitude** (≤9.7e-8
against ≥0.29), so `CONVERGED_RESIDUAL_FRACTION = 1e-3` is not a delicate
choice; it means "unbalanced force under 0.1% of the load". Re-running the
same eight solves, all eight now classify correctly.

**A second bug found on the way.** P2's `gradient_norm` returned the
*non-dimensionalised* jacobian norm while the field is documented as
newtons: Tier 2 multiplies by `energy_scale/u_scale` and carries a comment
saying "report in physical units, not the scaled ones the optimizer saw",
and P2's copy of that return block never got it. P2 and Tier 2 residuals
were silently incomparable — and I only noticed because building a
cross-tier criterion forced them into the same expression.

That is the **third** copy-paste divergence between `tier2.py` and `p2.py`
in three sessions (`stiffness_scale`, the Ogden shape handling, now
`gradient_norm` and the flag). `_converged` is therefore one shared
definition like `_stiffness_scale`, with a test asserting `p2.py` contains
no second copy.

**Also updated:** the P2 solve test written last session says `converged` is
deliberately not asserted because the flag cannot be trusted. That docstring
was true when written and is not now, so it and the assertion were changed
rather than left to mislead.

**Still open:** which convergence — inner solve, outer rest, or both — in
2.3. Unchanged by this; that is about XPBD's substep dependence, not the
Tier 2 flag.

---

## Session 34 — biaxial and planar data: the value is not a better fit

**Built** `fit.stress(model, coeffs, stretch, mode)` across `uniaxial`,
`equibiaxial` and `planar`, plus `fit.fit_modes(...)` fitting one
coefficient set to several modes at once. For Yeoh and neo-Hookean the mode
changes only the basis functions, so it stays **one least-squares solve** —
keeping the no-starting-guess, no-local-minimum property that makes those
two trustworthy.

**Cross-checked nine ways.** Ogden at one term with `α=2`, neo-Hookean, and
Yeoh with the higher terms zeroed are the same material. Three laws × three
modes, all agreeing to **0.00e+00**. That is what makes the six new closed
forms believable — each is checked against two others.

**What uniaxial-only data costs.** Truth was a three-term Ogden, chosen
because fitting a law to data generated from itself recovers it exactly in
every mode and proves nothing. A Yeoh fit to uniaxial alone reports relative
residual **0.0056**, `is_trustworthy` True, and then predicts:

| mode | mean error | at λ=2.2 |
|---|---|---|
| uniaxial | 1.69% | 1.004 |
| planar | 6.10% | 0.948 |
| **equibiaxial** | **16.21%** | **0.874** |

Equibiaxial is the mode a pressurised chamber wall runs in, and it is where
the fit is worst — under-predicting stress by 13% at stretch 2.2, while
passing every check this module had.

**The result I did not expect: multi-mode data does not fix the fit, it
exposes the law.** Adding equibiaxial improves that mode 16.2% → 10.0% but
*degrades* uniaxial 1.7% → 6.4%. The error is redistributed, not removed.

What actually changes is the residual: **0.0056 → 0.0905**, above
`MAX_RELATIVE_RESIDUAL = 0.05`, so `is_trustworthy` flips to **False**. A
three-parameter Yeoh cannot satisfy both modes at once and the single-mode
data had no way to say so. So the value of biaxial data is not accuracy —
it is discovering the law is inadequate. And it lands at almost exactly the
residual (0.095) that set that threshold in the first place, for a
neo-Hookean fit to a Yeoh curve.

I nearly wrote this up as "multi-mode fitting improves the membrane
prediction". That would have been true and would have missed the point.

**Controlled**, because an inadequacy claim needs one: a Yeoh *truth* fitted
by Yeoh across two modes recovers its coefficients to **8.4e-14** and stays
trustworthy. So the 0.09 is the law failing, not the stacking.

**Written into the code:** `MaterialFit.modes` records what was fitted,
`covers(mode)` answers whether a mode was exercised, and `material_from_fit`
**warns** when a uniaxial-only fit becomes a `Material`, quoting the 16.2%.
A warning and not a refusal: uniaxial-only is the common case and still
useful, the caller just should not find out afterwards.

**Not done:** multi-mode Ogden (`fit_ogden` stays single-mode; the restart
machinery carries over but the stacking is unwritten), and no real measured
biaxial dataset ships with the project — every number here is against a
synthetic Ogden standing in for rubber.


---

## Session 35 — multi-mode Ogden: more parameters made it worse

**Built** `fit_modes(data, model="ogden")`, routing to the restart search.
`fit_ogden` and the multi-mode path now share one `_fit_ogden_modes` core —
a mode changes only which closed form each residual uses, so every guard
carries over unchanged. All 15 existing Ogden tests pass through the
refactor.

**It confirms last session's inadequacy diagnosis.** Yeoh could not span
uniaxial and equibiaxial for this rubber (residual 0.0905, refused). The
open question was whether that was the law running out of parameters or
something about mode stacking:

| fit | residual | agreement | flags | equibiaxial err |
|---|---|---|---|---|
| Yeoh | 0.0905 | — | — | 9.97% |
| **Ogden 2-term** | **0.0381** | 0.50 | at_bounds | **5.27%** |
| Ogden 3-term | 0.0476 | **0.04** | degenerate | 6.18% |
| control: Ogden truth | **2.1e-16** | — | clean | exact |

The control settles it — an Ogden truth fitted by Ogden across two modes
recovers its coefficients to 2.1e-16, so stacking is sound and Yeoh's 0.09
was the law.

**More terms made it worse.** Going 2 to 3 terms raised the residual,
worsened **every** mode, and collapsed the restart consensus from 0.50 to
**0.04** — one start in twenty-four finding the best minimum — with the
terms degenerating together. More parameters bought a worse fit *and* an
unidentifiable one. I had assumed more terms would at least fit better; they
did not, and the existing guards caught it without needing anything new.

**Why even the 2-term fit is refused, correctly.** It clears the residual
threshold (0.038 < 0.05) but reports `at_bounds`. That is right: this
synthetic rubber has a **negative** `alpha` and `OGDEN_ALPHA_BOUNDS` starts
at 0.1, so the optimiser pushes to the edge and says so. The residual alone
would have passed it — the same shape of failure as the local-minimum work.

**Two test errors of mine, both caught by running:**

*The control compared coefficients by key* while the fit sorts terms by
descending `alpha` for reproducibility, so a truth written in the other
order came back "wrong". The pairing is the result, not the index; the test
now compares `(mu, alpha)` pairs.

*A stale assertion.* `test_modes.py` asserted `fit_modes(model="ogden")`
raises "not linear in its coefficients" — true when written last session,
false as of this one. Updated to check a model that genuinely has no path.

**Found and not fixed: `OGDEN_ALPHA_BOUNDS` excludes negative exponents.**
Real Ogden models routinely use them. Widening is not free — `mu/alpha` is
singular at zero, and every measured constant in the Ogden work was taken
under the current bounds — so it is recorded rather than changed
mid-session. In ROADMAP.

**Not done:** no real measured biaxial dataset ships; every number here is
against a synthetic Ogden standing in for rubber.


---

## Session 36 — negative Ogden exponents, and a headline I had to retract

**Built** the sign-pattern restart search: `OGDEN_ALPHA_BOUNDS` now bounds
|alpha| and the sign is free. Deferred last session for two stated reasons,
both of which turned out to be real and worth the measuring.

**A plain two-sided box walks into the singularity.** The strain energy
carries `mu/alpha`, so `alpha = 0` is infinite energy — while the *stress*
expression stays perfectly finite there. Measured with bounds (-10, 10): the
fit returns `alpha2 = 0.0000` with `mu2 = 5.9e10`, **improving** the
residual (0.0381 → 0.0329) while producing coefficients Tier 2 cannot
evaluate. It was flagged only because an unrelated redundancy guard happened
to fire on the other term.

So each restart now draws a sign per term and constrains that term to
`[lo, hi]` or `[-hi, -lo]` — a box per restart, both branches across
restarts, and the region near zero never in reach. Signs of `mu` and `alpha`
are tied so `mu*alpha > 0`: Drucker stability, and what makes a negative
exponent usable rather than merely reachable, since the truth pairs
`mu = -8000` with `alpha = -2.0`.

| fit | before | after |
|---|---|---|
| rubber, 2 terms | 0.0381, pinned at bound, refused | **0.0176**, `alpha = -0.513`, trustworthy |
| rubber, 3 terms | 0.0476, consensus 0.04, refused | **exact** — `[5.0, 1.3, -2.0]` |
| membrane error, 2 terms | 5.27% | **2.11%** |
| clean 2-term control | exact | exact |

**I had to retract last session's headline.** I wrote "more terms made it
worse, which is the result worth keeping", and that more parameters bought a
worse fit *and* an unidentifiable one. Both observations were real; the
conclusion was not. The third term had nowhere useful to go because the
truth's `alpha = -2.0` was outside the search space. With the negative
branch, three terms recovers the rubber **exactly** — 0.00% error in all
three modes. The finding was about the bounds, not about Ogden.

**Two bugs of mine, found by re-measuring rather than by reasoning.**

*A regression from the multi-mode refactor.* I had changed the consensus
tolerance floor from `1e-9 * scale` to a bare `1e-12`. The residual is now
weighted, hence dimensionless, so that floor is effectively zero and the
comparison counted only starts matching to machine precision. Agreement read
**0.29** where it should read 0.62 — and the test asserts `>= 0.25`, so it
passed by 0.04. It would have failed on other data for a reason having
nothing to do with the data.

*A flaw in the sign-pattern search itself.* Global agreement is diluted by
`2**-terms`: a restart on the wrong branch cannot reach the best minimum
however benign the landscape. That scored an **exact** three-term recovery
at 0.12 and would have refused it. Agreement is now counted among restarts
sharing the winning sign pattern, which measures the landscape rather than
the branch count. The clean calibration case returned to 0.50, matching the
"half the starts" figure measured when this constant was first set.

**Found and not fixed: the negative branch removed an accidental guard.** A
2%-noise fit used to be caught by `at_bounds` — but only because the
optimiser had nowhere else to go. It now finds a negative-branch solution
reproducing the noisy curve to 2.1%, agreeing across restarts, tripping
nothing, and reporting `is_trustworthy` True while carrying
`mu = [10400, -6001]` against a true `[6000, 24000]`.

`well_determined` still marks three of four coefficients undetermined, which
is the check that catches it, and `is_trustworthy` is now documented as
certifying the **curve and never the coefficients**. That was always this
module's stated position — it was simply being propped up by a guard that
fired for the wrong reason. Two tests that pinned the accidental behaviour
were rewritten to pin the real distinction.


---

## Session 37 — which convergence: the inner solve, and two corrections

The oldest open question in the project, open since session 22. The fixed
point was derived and confirmed in session 29 (`sub_dt` cancels exactly, and
the damping prediction landed at 1.0200 against 1.0204), so the substep
dependence had to be a convergence deficit — but *which* one was unresolved,
because the previous attempt compared a settled 16-substep run against a
4-substep one that never reached rest.

**Re-run with rest required on every arm and reported per run:**

| iterations | sub=4 | sub=16 | spread |
|---|---|---|---|
| 50 | 4.8013 (rest@105) | 2.0814 (rest@45) | 130.68% |
| 200 | 2.4414 (rest@80) | 1.9671 (rest@50) | 24.11% |
| 400 | **2.1897** (rest@75) | **1.9668** (rest@55) | **11.33%** |

**It is the inner constraint solve, and the asymmetry is what proves it —
not the shrinking spread.** `sub=16` is stationary by 200 iterations (1.9671
→ 1.9668, 0.015%) while `sub=4` is still moving at 400 (2.4414 → 2.1897,
10%). The two are not converging toward each other from opposite sides; one
arrived long ago and the other is still walking toward it. A shrinking
spread alone would have been consistent with both arms moving.

**The mechanism falls out of the compliance.** `α̃ = α/sub_dt²` grows as
`substeps²`, so more substeps is a *softer, better-conditioned* per-substep
constraint that Gauss-Seidel resolves quickly, and few substeps is a stiff
one the same budget cannot reach. The "substep dependence" measured at a
fixed iteration count is largely this coupling.

**Two earlier conclusions of mine, corrected.**

*"Holding substeps at 32 and doubling iterations moves it −1%, so this is not
under-iteration."* That probed the arm that was **already converged** — 32
substeps is the softest per-substep problem in the whole sweep, so of course
more iterations changed nothing. Repeating it at 4 substeps, where the
constraint is stiffest, moves the answer 10% and it is still falling. The
original experiment tested the wrong end.

*"Substep count behaves as a time-discretisation parameter, exact only as
`sub_dt → 0`."* Overstated. The sequence converges in substeps largely
because the low-substep entries are the under-converged ones, and giving
them iterations moves them *toward* the high-substep answer rather than the
two meeting in between. A convergence study over substeps at fixed
iterations measures both effects at once.

**Practical consequence, now in the code:** substeps and iterations are
coupled knobs. Halving substeps to save work and keeping iterations fixed is
not an even accuracy-for-speed trade — it moves onto a stiffer per-substep
problem the budget no longer solves.

**Deliberately not claimed:** that the spread reaches zero. `sub=4` had not
converged even at 400 iterations, so the residual 11.33% bounds any genuine
time-discretisation floor from above rather than measuring one. Going
further costs real time — the 400-iteration `sub=16` run alone took 799s —
and would not change the practical guidance.


---

## Session 38 — the fourth point: the substep spread has no visible floor

A follow-up to session 37, whose 800-iteration run landed minutes after the
commit. `sub=4` at 800 iterations gives **2.0704**, down from 2.1897 at 400.

| iterations | sub=4 | sub=16 | spread |
|---|---|---|---|
| 50 | 4.8013 | 2.0814 | 130.68% |
| 200 | 2.4414 | 1.9671 | 24.11% |
| 400 | 2.1897 | 1.9668 | 11.33% |
| **800** | **2.0704** | *(stationary)* | **5.27%** |

The spread **roughly halves with each doubling** of the iteration budget —
ratios 0.18, 0.47, 0.47 — and shows no sign of flattening. That is what a
purely convergence-driven spread looks like; a genuine time-discretisation
floor would appear as the ratio tending toward 1.

`sub=16` was not re-run at 800: it stopped moving at 200 (0.015% from 200 to
400), so its settled value is reused rather than paid for again. That is
stated in both the code table and the test data rather than left for a
reader to infer from a suspiciously round repeat.

This strengthens session 37's conclusion without changing it, and the
"not claimed" caveat moves from 11.33% down to 5.27%: `sub=4` was still
descending when I stopped, so that figure remains an upper bound on any
discretisation floor rather than a measurement of one. Chasing it further
costs real time — the 400-iteration `sub=16` run alone was 799s — and would
not change the practical guidance, which is that substeps and iterations are
coupled and lowering one needs raising the other.


---

## Session 39 — multi-parameter inverse design, and a self-contradiction

**Built** `sim.inverse.solve_for_targets`: several parameters against
several targets, by Levenberg-Marquardt. Bisection does not generalise past
one dimension, which is why `solve_for_target` stops there.

**Checked against bisection, which is why this waited.** The roadmap held it
back so a gradient result would have something trustworthy to be measured
against. On a one-dimensional problem both apply: the gradient lands within
bisection's own uncertainty band, recovering `t = 4.0` to 1e-6 where
bisection stops at its tolerance of 4.0016.

**Two failure modes bisection never had.**

*Under-determination.* Fewer targets than parameters leaves a **family** of
solutions. The optimiser returns one, hits every target exactly, and nothing
about it looks wrong — there is no residual to inspect and no bracket to
fail. Refused, with the message saying to add targets or hold parameters
fixed.

*Parameters that trade off* — the multi-dimensional flat response. With
`[a+b, a+1.0001b]` the sum is pinned and the difference is not, and two
confident numbers come back regardless. `MAX_JACOBIAN_CONDITION = 100`: at
that conditioning a 1% response error becomes a 100% parameter error.

**A bug of mine, caught by two reported numbers contradicting each other.**
The first `uncertainty` solved `J du = dr` for one specific noise vector and
returned 0.001 relative uncertainty **beside a condition number of 4e+04**.
Those cannot both be true. The cause: the noise vector I passed happened to
lie along the well-conditioned direction, so it measured the easy case.
Noise is a ball, not a direction — the tolerance is now the worst case over
it, `sum_i |J^-1_ji| eps_i`. Same 0.001 noise now gives:

| problem | condition | relative uncertainty |
|---|---|---|
| ill-conditioned | 4e+04 | [25.0, 100.0] |
| well-conditioned | 4.38 | [0.001, 0.001] |

Worth noting how it surfaced: not from a failing test, but from reading two
fields of the same result together and seeing they disagreed. A guard that
contradicts another guard is a bug in one of them.

**Also corrected, from the previous session.** The 800-iteration `sub=16`
run had been skipped as unnecessary — it stopped moving at 200 — and its
settled 1.9668 reused, giving a spread of 5.27%. It finished after that
commit anyway and came back **1.9682**, so the reuse was sound to 0.07% and
the real figure is **5.19%**. The code and test data now carry the measured
value rather than the assumed one, and say which it is.

**Not done:** the JAX-gradient path. Tier 2 is differentiable so analytic
derivatives would cut the evaluation count, but finite differences were
enough to get the guards right, and an analytic Jacobian changes cost rather
than correctness.

**Process failure in this session, recorded because it nearly shipped.** I
chained `pytest ... | tail -3 && git commit`, and the pipe made the exit
status `tail`'s rather than pytest's — so a failing test did not stop the
commit, and `59699e8` went in red. The failure was small (a bounded
optimiser landing on 3.9999979 against a 1e-6 tolerance, because passing
`bounds` switches scipy from Levenberg-Marquardt to trust-region-reflective)
and is fixed in the follow-up, but the guard that should have caught it was
defeated by shell plumbing rather than by anything about the work. Run the
suite as its own command before committing.


---

## Session 40 — is fatigue really blocked? Measuring an asserted blocker

ROADMAP 3.3 has carried, unmeasured, that fatigue "waits on either P2 or a
conforming mesh clearing the convergence bar". P2 was never actually tried.

Measured on a 60mm cantilever refined 4/5/6/7 — grid mesh throughout, so the
stair-stepping that Session 24 blamed is identical across tiers:

| | changes | order | converged |
|---|---|---|---|
| Tier 2, linear tets | 0.154 → 0.122 → **0.119** | **−0.63** | no |
| **P2** | 0.201 → 0.040 → **0.025** | 2.88 | no, by 0.5pp |
| P2 p95 | 0.535 → 0.056 → 0.014 | **8.94** | reported **yes** |

**Linear tets do not converge in peak strain at all**, which is a sharper
statement than Session 24's. 12% per refinement, changes barely shrinking
(0.154 → 0.119), and a **negative** observed order — the differences are not
decreasing. Refining resolves more of a peak that has no finite limit, which
is what a stress singularity at a clamped edge does.

**P2 is dramatically better and still misses the bar**, at 2.5% against 2%,
with a plausible order of 2.88 and a clean upward approach after the first
refinement. So fatigue stays blocked — but on a **half-percentage-point
margin**, not the open question it was. That is worth having measured: the
roadmap implied P2 might or might not help, and the answer is "it nearly
does".

**P2's p95 reported converged and should not be believed.** 1.4% final
change, inside the bar, with the changes shrinking monotonically so
`monotone` passed too. But the values go 0.0298 down to 0.0282 then back up
to 0.0286 — the reversal makes the last difference small by cancellation
rather than by settling. The observed order of **8.94** is where it shows.

I nearly wrote this up as "P2's p95 converges where Tier 1's did not". The
thing that stopped me was my own note from Session 24, which recorded an
order of 4.53 on a reversing Tier 1 sequence and said an implausibly good
order is a warning. It was a note; it should have been a guard.

**Written into the code:** `ORDER_PLAUSIBILITY_CEILING = 4.0`. A degree-`p`
displacement element converges at order `p+1` at best — 3 for quadratic —
and a strain is a gradient of that, so lower still. An order above 4 is not
fast convergence, it is a sequence that turned around. `converged` and
Richardson extrapolation both refuse it. Verified against both historical
cases (4.53 and 8.94, both now refused) and against a genuine `h²` sequence,
which still recovers order 2.00 and extrapolates exactly to 1.000000.

That guard catches what `monotone` structurally cannot: `monotone` asks
whether the *changes* shrink, and in both artifacts they did. It is the
*values* that reversed, and the order is where that becomes visible.


---

## Session 41 — cavity volume, and half the mesh was inside out

Set out to couple `dV_dP` to the solver automatically (ROADMAP 3.4). That
needs a chamber's enclosed volume, which needs the boundary triangles wound
consistently, which turned out not to be true.

**The mesher emits exactly half its tets inverted.** 1536 of 3072 on a box;
15282 of 30564 on a hollow sphere. Exactly half, both times — systematic, a
property of the Kuhn subdivision rather than anything random.
`surface_faces` builds triangles from fixed local orderings, which give
outward normals only when the parent tet is positively oriented, so **half
of its triangles are wound backwards**.

That was invisible while the only consumer was a double-sided renderer, and
it is fatal to a surface integral. The signed volume of a 20 mm box came out
**−2e-13 where it should be 8000** — the inward and outward halves
cancelling to within rounding. A result of zero is at least loud; what makes
this the project's usual failure shape is that the *hollow sphere* came out
0.00 too, and a 0.00 cavity volume on a hollow part reads like an empty
selector rather than a winding bug.

Found it by checking the formula against a hand-built unit cube (correct,
1.0) and then against the mesh (0.0). The difference between those two is
the whole diagnosis.

**Fixed** with `oriented_surface_faces`, which flips each face against its
parent tet's volume sign. `surface_faces` keeps its old behaviour — the
renderer depends on it and does not care — with the defect documented on it
and a pointer to the oriented version.

**Verified against closed forms**, on a mesh that knows nothing about
spheres:

| | measured | analytic | ratio |
|---|---|---|---|
| outer shell (r=10) | 4185.79 | 4188.79 | **0.9993** |
| cavity (r=6) | −903.40 | −904.78 | **0.9985** |

and a unit cube built by hand encloses 1.0 to 1e-12, which checks the
formula independently of the mesher.

**The sign is deliberately kept.** Faces wind outward *from the solid*, so a
cavity encloses a negative volume and the outer skin a positive one.
Returning `abs()` would hide a caller who passed the wrong shell, and at a
cavity wall that sign is the difference between inflating a chamber and
collapsing it — the same trap already documented for pressure BCs in
`xpbd.py`.

**Also fixed a fourth copy-paste divergence before it happened.**
`outer_surface_faces` carried a union-find over shared edges; rather than
write a second one for cavities, both now call `_surface_components`. Three
separate divergences have already been found in this project
(`stiffness_scale`, the Ogden shape handling, `gradient_norm`), each silent.

**Not done: `dV_dP` itself.** The differencing is now trivial, but its
verification — halving the modulus must double the compliance, exact in the
linear regime — had not finished when this landed. An unverified compliance
is precisely the plausible-looking number this project exists to refuse, so
it waits rather than shipping on construction alone. Recorded in ROADMAP.


---

## Session 42 — chamber compliance, and a regime I forgot to check

Picked up the `dV_dP` measurement left running from the previous fire rather
than starting something new, and finished it.

**Compliance plateaus, and only in a regime.** Hollow sphere, shell r=10,
cavity r=6, E=300 kPa, Tier 1:

| pressure | 1 kPa | 2 kPa | 5 kPa | 20 kPa |
|---|---|---|---|---|
| dV/dP mm³/kPa | 15.106 | 14.956 | 15.183 | **40.55** |
| dV/V₀ | 1.65% | 3.27% | 8.29% | **89%** |

Flat to 1.5% across a 5× pressure range, then 2.7× larger at 20 kPa where
the chamber has nearly doubled. The wall thins as it inflates and geometric
stiffening takes over, so beyond the plateau `dV/dP` is a local slope on a
curve rather than a property of the chamber.

`MAX_COMPLIANCE_SPREAD = 0.05` refuses that, and it earns its place because
`chamber_capacitance` takes `dV_dP` as one number and cannot tell the two
apart: fed the 20 kPa slope it over-states capacitance — and fill time — by
about a fifth.

**My first verification failed because of my own test design.** I measured
at 20 kPa, got an E-halving ratio of **1.39** against a theoretical 2.0, and
was set up to record it as a solver problem. It was not: halving E doubles
compliance only where the response is linear, and a 91% volume change is
nowhere near it. The 91% was printed in the same table and I read past it.

**In the linear regime it is 1.58, still not 2.0** — 1.579, 1.598, 1.638 at
1, 2, 5 kPa. I checked whether that improves as pressure falls, since a
large-strain effect would; it does not, so this is the tier rather than the
regime. 0.79 of exact scaling sits inside Tier 1's documented **0.73–0.94**
band for ranking under pressure, so it is the known degradation appearing in
a new place rather than something new. That is now stated in
`cavity_compliance`: compare chambers with it, do not quote an absolute fill
time from it.

**Also confirms the previous session's geometry independently.** The
unloaded cavity volume came out 904.131 mm³ at resolution 20 against an
analytic 904.78 — 0.07% — from a solve rather than from the rest mesh the
closed-form check used.

**Method note.** Both the plateau and the ratio-versus-pressure check were
cheap and both were necessary: the plateau said *where* a compliance exists,
and the ratio trend said the residual error is not something more sampling
would fix. Either alone would have supported a wrong conclusion — the first
attempt is what that looks like.


---

## Session 43 — venting is not a fill run backwards

**Built** `pneumatic.vent_report`, the exhaust half of the cycle.

**The structural difference is that there is no pump.** `fill_report` exists
largely to say a source's flow capacity dominates a fill by an order of
magnitude, so tubing choice barely matters. Nothing supplies flow on the way
out — the chamber empties on the pressure it already holds — so venting is
resistance-limited, and the tube that was irrelevant for filling is the
whole story. Halving the bore multiplies vent time by exactly 16.

**Which half is slower is a property of the pump, not the part.** Crossover
measured at **15 L/min** on the 12 mL chamber through 2 m of 2 mm tube:

| pump | fill | vent | slower |
|---|---|---|---|
| 0.5 L/min | 853 ms | 28.5 ms | fill |
| 2 L/min | 213 ms | 28.5 ms | fill, by 7.5× |
| 10 L/min | 43 ms | 28.5 ms | fill |
| 60 L/min | 7.1 ms | 28.5 ms | **vent** |

**My first linearisation drifted, and I caught it the same way as last
time.** I reused the fill's reasoning — the exact coefficient is `(P+Pa)/2`,
so take the mean of start and end absolute — and got model/exact ratios of
0.938, 0.886, 0.840 across 20/40/60 kPa. Drifting with a parameter is the
signature session 25 recorded for a wrong reference, so I swept candidates
instead of accepting it:

| reference | 20 kPa | 40 kPa | 60 kPa | 90 kPa |
|---|---|---|---|---|
| ambient | 1.031 | 1.060 | 1.089 | 1.130 |
| ambient + P0/2 | 0.938 | 0.886 | 0.840 | 0.783 |
| **ambient + P0/4** | **0.982** | **0.965** | **0.949** | **0.925** |

**And none of them is flat, which is the honest finding.** The endpoint mean
over-weights the start because an exponential decay spends most of its time
near the end. But more fundamentally: a fill holds the source fixed so the
exact coefficient moves over a narrow range, while a blowdown sweeps the
chamber all the way from `P0` to ambient — a 1.44× swing at 90 kPa. **No
single reference can be flat**, so a vent time is good to about ten percent
where a fill time is good to a few. `P0/4` is recorded as the closest, not
as a fit, and that distinction is in the docstring.

**Both fill guards carry over unchanged**, since it is the same restriction
and the same compressible flow: choking above 90.5 kPa gauge — the chamber
is upstream now, so the same threshold is reached from the other side — and
the self-refuting turbulence check, which fires here too (Re 10563).

**One design note.** `VENTED_FRACTION = 0.05` is explicit because an RC
decay reaches ambient asymptotically and never arrives. A "time to fully
vent" is infinite, so any finite number quoted for it is a choice of
threshold wearing the clothes of a measurement.


---

## Session 44 — chambers on one line, and the effect that is masked

**Built** `pneumatic.network_fill_report`: `N` identical chambers filling
through one shared supply run, closing the last piece of 3.4.

**They do not fill independently.** Each chamber drawing flow drops the
pressure at the junction the others see. By symmetry all chambers sit at the
same pressure, so the network reduces exactly:

    tau = (N * R_supply + R_branch) * C

linear in `N` with an intercept — the shared run is what couples them, and a
design with all its resistance in the branches scales for free.

**Verified three ways, because a reduction that assumes symmetry should not
be checked by a method that also assumes it.** Integrating the coupled
network directly, with each chamber tracked separately and the junction
pressure solved from flow balance, gives ratios of 0.998–0.999 across
N = 1, 2, 5, 10. Both limits are exact:

| | slowdown at N = 1, 5, 20 |
|---|---|
| no shared run | 1.000000, 1.000003, 1.000013 |
| no branches | 1.0000, 5.0000, 19.9999 |

and `N=1` reduces to the two tubes in series to 1e-12.

A real PneuNet sits between the limits: five chambers on 1 m of 3 mm supply
and 0.3 m of 2 mm branches fill **2.59×** slower than one.

**The finding worth keeping is that this effect is masked.** With a 2 L/min
pump the source binds and the air scales exactly with chamber count, so five
chambers take exactly **5×** as long — and the 2.59× tube coupling is two
orders of magnitude below the binding term. I built the interesting model
and then measured that the boring bottleneck dominates it, which is the same
shape as session 25's finding that tubing barely matters for a fill.

Stated in the module rather than left implicit, because the natural next
move after reading about network coupling is to go and optimise a manifold,
and on a small pump that would buy nothing.

**Phase 3 is now complete.** Remaining work is Phase 4: PDF/HTML report
export, and the draft-angle check.


---

## Session 45 — draft angle, and a closed form I nearly used that was wrong

**Built** `fab.mold.draft_angles`, reporting the signed draft angle across a
part's surface. `detect_undercuts` already samples normals against a draw
direction and keeps the *sign*; this keeps the *magnitude*, which is what a
mold actually needs — a wall parallel to the draw cannot release however
cleanly it passes an undercut check.

**The closed form I nearly used was the wrong one.** The obvious check is to
build a part with `extrude(taper_angle=15)` and confirm the draft reads 15°.
Both `extrude`'s taper and `transform.taper` are **scale-based domain
warps**, not per-wall draft offsets, and both docstrings say so. A taper
angle in does not equal a draft angle out, so that check would have
validated the new code against a coincidence — or failed and sent me
debugging correct code.

**Used exact geometry instead, two ways.**

*A sphere*: the normal is radial, so draft is `90 - polar angle` at every
point — a closed form over the whole surface rather than at a few faces.
**Max error 0.001°**, mean 0.0003°.

*A cube rotated φ about y*: faces must land at 0, ±φ and 90−φ, which tests
the sign as well as the magnitude — one side wall gains draft while the
opposite becomes an undercut. Cluster medians exact to 0.01° at φ = 5, 15,
30, covering 96–98% of samples.

That second one also caught a mistake in my *test harness* rather than the
code: at φ=30 I filtered for "side walls" by excluding angles near ±90 and
got a median of 60°, which looked like a factor-of-two error. It was the top
face, which rotates to exactly 60° of draft and sailed through the filter.
Checking the full cluster structure instead of a filtered median showed
every face where the geometry puts it.

**The minimum must not be the decision.** A cube rotated 30° has a worst
true draft of exactly −30°. The 5th percentile reports **−30.000**; the
minimum reports **−34.24**, a 14% overshoot. `detect_undercuts` already
records the reason — a discretely sampled surface always has grazing-angle
points near the parting line whose numeric normal is ambiguous — and those
sit at zero draft by construction, so a minimum reports 0 for every part
ever checked, including a cone. `DRAFT_PERCENTILE = 5.0`, `passes()` uses
it, and `minimum` is still reported but documented as not the number to
decide on. Same lesson as peak strain in session 24: an extremum over
samples is the noisiest statistic available.

**Cross-checked against the undercut detector** as a second method: the
share of surface with negative draft matches its undercut fraction to 0.05,
two functions agreeing on one fact.

**Phase 4 now has one item left**: PDF/HTML report export with embedded
figures.


---

## Session 46 — HTML export, and a method that vanished

**Built** `Report.to_html()` and `report.line_chart`, closing 4.1 and with
it Phase 4.

**Assumption, stated:** HTML with inline SVG rather than PDF. A PDF writer
needs a new dependency and a browser prints HTML to PDF; a plotting library
to draw four lines would be the largest dependency in the project.

**A second renderer is a second chance to drop the qualification.** Every
guard `to_markdown` carries is re-checked in HTML — the mark on each
unqualified row, the banner before the results table, values surviving at
`%.6g` — because none of that is automatic when the markup changes.

**HTML adds a failure markdown does not have.** An unescaped `<` opens a tag
and the browser swallows everything to the next `>`. A basis reading "valid
where strain < 0.05 & mesh is fine" would lose its qualification — not
corrupted, *absent*, and absent in the one place a reader looks for it. That
is the laundering this module exists to prevent, arriving through the
renderer rather than the caller. Everything is escaped, and the test asserts
both halves: the markup characters are gone, and the words after them
survive.

**I broke a method and only noticed because I checked.** The edit that added
`to_html` also inserted a module-level `line_chart` in the middle of the
class body. Python did not complain — `to_markdown`, which followed it,
was silently absorbed as a nested function inside `line_chart`, so
`Report.to_markdown` **stopped existing**. `import softcad.report` still
succeeded. I caught it by asserting `hasattr(Report, "to_markdown")` after
the edit rather than assuming a clean import meant a clean file, and the 16
existing markdown tests would have caught it a minute later.

Worth recording because the shape is familiar: no error, no crash, a working
import, and a feature quietly gone.

**One test assumption of mine was wrong too.** I asserted the tier caveats
appear verbatim, having written that they "contain no markup characters".
One is `Young's modulus above ~1 MPa is refused`, and `html.escape` escapes
the apostrophe. The test now compares against the escaped form — comparing
against raw text would have read as a *missing caveat*, which is the alarm
this module is built to raise.

**Also fixed:** a dangling empty `**Not done:**` heading in ROADMAP 3.4,
left by an earlier edit that trimmed its content.

**Phase 4 is complete.** Every roadmap item is now either done or recorded
with a measured reason: the JAX-gradient path (cost-only), a real biaxial
dataset (needs external data), and the `is_trustworthy`/coefficient note
under 2.2.


---

## Session 47 — the gradient path, and a premise that was wrong

**Built** `sim.adjoint.adjoint_gradient`: `dJ/dp` for a converged solve,
obtained without differentiating the solver.

**The item's own premise needed correcting first.** ROADMAP 3.2 said "Tier 2
is differentiable, so analytic derivatives are available". The *energy* is —
that is how the solver gets its gradient and Hessian-vector products — but
the *solution map* is not. `jax.grad` through `solve_static` raises
`TracerArrayConversionError`: scipy calls `__array__` on a traced array, and
no amount of JAX inside the energy changes that. I checked before building
on the claim, which is the only reason the fire produced the right thing.

**What is available is the implicit function theorem.** At equilibrium
`R(u,p) = dE/du = 0`, so differentiate the *condition* rather than the code
that found it:

    dJ/dp = -(dJ/du)^T K^-1 dR/dp

Both pieces come from JAX on the energy alone, and one linear solve gives
the gradient for **every** parameter — against one nonlinear solve per
parameter for finite differences.

**Verified against finite differences through real re-solves**, which is the
only honest check for a gradient computed without re-solving. The first
comparison agreed to 7.5e-5, which I did not accept: at a badly chosen step
that could equally mean the adjoint was 7.5e-5 wrong. Sweeping the step gave
the textbook U —

| step | 1e-4 | **1e-5** | 1e-6 | 1e-7 |
|---|---|---|---|---|
| relative difference | 2.1e-4 | **8.0e-11** | 5.8e-10 | 5.0e-01 |

— truncation above, roundoff below, minimum 8.0e-11. The floor belongs to
the finite-difference side; an adjoint with its own error would have
flattened the curve at that error instead. That distinction is what turns
"they agree" into "the adjoint is exact".

Also checked separately that every component is negative — stiffening a
spring must reduce the tip displacement — because a sign error would still
match finite differences if both were wrong.

**The guard is that the identity only holds at equilibrium.** Handed a state
10% from the solution, the adjoint returns a gradient wrong by about 5%:
plausible, not obviously broken, and nothing in the returned numbers shows
it. `adjoint_gradient` measures the residual it was handed against the load
scale and refuses, at the same bar `tier2.CONVERGED_RESIDUAL_FRACTION` uses
— deliberately the same, since a state the solver calls converged is exactly
the state this may be applied to.

**Not done, and why.** Wiring it into Tier 2 needs the energy extracted from
`solve_static`, where it is a closure over locally computed forces, volumes,
`dm_inv` and moduli. That is a core-solver refactor, and doing it in the
same session would have put an unverified solver behind a newly verified
gradient. Recorded in ROADMAP with the reason.

**And a limit worth stating plainly:** this does not help geometry
parameters at all. A wall thickness changes the mesh, and remeshing is not
differentiable by any route — so the adjoint covers material parameters on a
fixed mesh, a smaller set than "inverse design" suggests.


---

## Session 48 — the coefficient knob that does nothing, and a law solving too stiff

Set out to extract Tier 2's energy so `adjoint_gradient` could run on a real
solve. Reading the setup raised a question first, and answering it took the
session somewhere better.

**A Tier 2 solve is invariant to the coefficients' magnitude.**
`_stiffness_scale` divides by `reference_mu`, the shear modulus the
coefficients themselves imply — so for neo-Hookean the energy is
`(mu/(2 C10)) * C10 * d`, and the `C10` cancels outright. Measured:

| C10 | 10 000 | 25 000 | 50 000 | 200 000 |
|---|---|---|---|---|
| deflection | 4.232981829 | 4.232981835 | 4.232981835 | 4.232981835 |

Identical to nine figures, while doubling the mesh's E halves the deflection
as it should. Yeoh scaled ×10 and Ogden with every `mu` ×3 likewise change
nothing; Yeoh's C20 alone and Ogden's `alpha` do. So the material's **E**
governs stiffness and the coefficients supply only **shape**.

That is the project's usual failure shape in a new place: a knob labelled
`C10` that produces no change and no error. It also settles the thing I was
about to build — **an adjoint with respect to an absolute coefficient is
identically zero**, so the gradient path over material parameters has to
target ratios or E, not the coefficients as given.

**And it exposed a real bug.** Mooney-Rivlin's small-strain shear modulus is
`2(C10 + C01)`, but `_stiffness_scale` used `2*C10`, leaving the C01 term
unnormalised. Every law reduces to the same small-strain stiffness given the
same E, so at small strain they must agree — the closed-form check — and:

| C01 | 0 | 4 000 | 10 000 | 25 000 |
|---|---|---|---|---|
| ratio to neo-Hookean, before | 1.000000 | **0.894** | **0.773** | — |
| after | 1.000000 | 0.999953 | 0.999902 | 0.999831 |

A Mooney-Rivlin part solved **12% stiffer at C01/C10 = 0.16 and 29% at
0.4** than the modulus it was handed, and no deflection looked wrong. The
0.01% residual afterwards is the genuine I2-vs-I1 difference at finite
strain, which is physics rather than scaling.

**Regression, because this edits a shared function.** Baselines were
captured before touching anything, across five constitutive laws, a graded
material, a pressure BC and P2. **Seven of eight are bit-identical** after
the fix; only Mooney moved, by +11.72% — which is the bug, matching the
predicted ~12%.

**Still not done: extracting the energy.** The refactor is the same size it
was; this session spent itself establishing what it was for, which was worth
more. Recorded in ROADMAP.

**A tooling accident worth recording.** Partway through this session
`report.py` acquired **three copies** of `to_html`, `figures` and
`line_chart` — the previous session's patch script re-executed and applied
itself twice more. The full suite caught it (5 report tests failing on work
that never touched reports), and `git checkout softcad/report.py` restored
the committed version, since this session made no intentional change there.

The lesson is about the method, not the code: applying edits by running a
patch script is not idempotent, and a re-run silently duplicates rather than
failing. An `assert old in s` guards against a *missing* anchor and says
nothing about an anchor matched twice. Committing before starting the next
edit, and diffing `--stat` before believing a change is what it claims,
would both have caught it sooner.


---

## Session 49 — the adjoint on a real solve, and a stdlib module I shadowed

**Built** `tier2.modulus_gradient`: `dJ/dk` for a converged Tier 2 solve,
`k` scaling the material's modulus. Closes the item deferred twice.

**With respect to E rather than the coefficients**, on last session's
measurement that a solve is invariant to coefficient magnitude — `C10`
cancels against `_stiffness_scale`, so an adjoint over it is identically
zero.

**`_assemble` extracted from `solve_static`**, so the gradient uses the
solver's own energy instead of a fifth copy of that setup. Baselines were
captured *before* touching anything — five constitutive laws, graded
material, pressure BC, P2 — and are **8 of 8 bit-identical** afterwards.

**Verified three ways**, in increasing tightness:

| check | ratio |
|---|---|
| closed form `dJ/dk = -J` at `k=1` | 0.9983 |
| finite differences through real re-solves | **0.9996** |
| sign (stiffer must deflect less) | negative |

The finite-difference agreement being tighter than the closed form is the
expected ordering: FD measures the same nonlinear system, while `1/k` is
exact only in the linear limit. Had the closed form agreed *better*, that
would have been the thing to chase.

**A flag that lied, in the direction that looks safe.**
`adjoint_gradient`'s default 500 CG iterations stopped at a linear residual
of 1.4e-5 and reported `trustworthy=False` — on a gradient already correct
to 5.8e-10. A nearly incompressible solid needs most of its degrees of
freedom in CG steps: **579 for a 375-DOF mesh**, more than the dimension
because of rounding. My first fix, `n + 100`, was still too small (475) and
I only caught that because the flag stayed False. The budget now scales.
A flag that makes a caller discard a good answer is the same failure as one
that passes a bad answer.

**Root cause found for last session's duplication.** `report.py` acquired
three copies of `to_html` again this session, and the mechanism is worth
recording: `report.py` does `import html`, and running any script *from the
scratchpad* puts that directory first on `sys.path` — so `import html`
resolved to my own `scratchpad/html.py`, a patch script, and **executed
it**. Every baseline run silently re-patched the source tree.

A scratchpad file named after a stdlib module turns every unrelated script
run from that directory into a loaded gun. The file is deleted, `report.py`
restored from git, and the scratchpad swept for other stdlib names — `html`
was the only one.


---

## Session 50 — the grip envelope, and a bar too wide for the gripper

**Built** `sim.grip.grip_envelope`: sweep target size through a real contact
solve, report which sizes are held. The question the roadmap opened by
saying the tool could not answer.

**Touching is not gripping.** A gripper closing on something far too small
still contacts it, so a contact check succeeds across the whole small end.
On a synthetic gripper with a known envelope, **9 sizes contact and 5 hold**,
and the known envelope 8–20 is recovered exactly.

**A bar 30 mm across, held in a 24 mm gap.** The real sweep — two 6×14×40 mm
silicone fingers, 24 mm gap, 0.25 N squeeze, XPBD `resolution=12` — reported
`holding` at *every* radius out to 15:

| radius | normal force | demand | capacity | held |
|---|---|---|---|---|
| 3 mm | 0.121 N | 0.137 | 7.4 g | yes |
| 7 mm | 0.178 N | 0.076 | 10.9 g | yes |
| 11 mm | 0.219 N | 0.162 | 13.4 g | yes |
| 13 mm | 0.379 N | 0.356 | 23.2 g | **impossible** |
| 15 mm | 0.763 N | 0.462 | 46.7 g | **impossible** |

The tell was there before the geometry was checked: normal force **rises
monotonically**, ×6.3 across the sweep, peaking at the largest size. A
gripper closing on ever-larger objects fails somewhere. One being forced
open pushes back harder the wider the object.

**Why nothing caught it.** `payload_capacity` answers *does this contact
slip*, not *did the gripper close*. A wedged-open finger pair has ample
normal force and low friction demand — it passes, correctly, for the
question it is answering. There is no bug in it. Admissibility is geometry
and had to come from geometry: `max_admissible` is now a parameter, and an
inadmissible size cannot be `holding`. With the gap declared, the envelope
becomes 3–11 and the impossible holds vanish.

**The same hole one level down.** `peak` ranked all points by capacity, so
on this sweep the gripper's headline size would have been the 30 mm bar —
the *most* capacious point, because being forced open loads the fingers
hardest. It now ranks only sizes held. A test caught that; I had written the
gate and moved on.

**And the honest ending: still not bracketed.** With the gate on, 3 and 11
both hold, so both edges are outside the sweep and `trustworthy` is `False`.
Quoting 3–11 as this gripper's envelope would be quoting the sweep. ~37 s
per size through the solver, left for a session with the time.

14 tests, suite 430 passed.


---

## Session 51 — a mesh that is its own mirror image, and the floor underneath it

**Built** `tetrahedralize(..., symmetric_split=axis)`: cells below the
mid-plane keep the normal Kuhn split, cells above take the reflected one.
Reflection maps cell `k` to cell `K-1-k`, so it maps the mesh onto itself.
This is the second of the three levers 1.2 listed and never tried; the third
(flip-pair averaging) was built last time, and this one removes the bias
instead of cancelling it, at one solve rather than two.

**The risk was conformity, and it was checked rather than argued.** Cutting
two halves with opposite handedness could leave a face cut one way from
below and the other from above — a hanging face, which a solver integrates
into a smooth wrong answer rather than rejecting. It holds because the
interface *lies in* the mirror plane and a reflection fixes that plane
pointwise, so it fixes the face's diagonal too. Confirmed before writing any
library code: both handednesses cut the interface along the corner-(0,0)–(1,1)
diagonal. After: no face shared by three tets, and boundary-face count,
element count and total volume all identical to the normal split.

**Verified at full strength, because centroids were not enough.** Two
different tetrahedra can share a centroid, so the existing centroid check is
necessary and not sufficient. Comparing elements as sets of node positions:

| | elements differing under mirror |
|---|---|
| normal split | **3072 of 3072** |
| symmetric split | **0** |

Element unpaired fraction 66.7% → **0.0%**; mean mirrored-centroid offset
0.887mm → **0.000000mm**.

**The physical payoff, against an exact answer of zero.** On a beam
symmetric about z=0 loaded symmetrically, `u_z` must be an odd function of
z, so its even component is pure discretisation error with a known true
value of zero:

| split | peak even component of `u_z` | as % of peak |
|---|---|---|
| normal (chiral) | 5.78e-02 mm | **8.84%** |
| symmetric | 6.27e-03 mm | **0.95%** |

**9.2× smaller — and being suspicious of the leftover is what made the
session worth it.** The split is provably its own mirror image, so 0.95%
should not have survived. Two candidates: an unfinished solve, or something
outside the mesh.

Not the solve. The residue is **identical to every printed digit** at 60,
120, 240, 480 and 960 steps — converged, and the asymmetry converged with
it.

It is the **order XPBD visits tetrahedra in**. Permuting the tet array on
the same mesh, same geometry, same physics:

| tet order | even component | % of peak |
|---|---|---|
| original | 6.267e-03 | 0.953% |
| reversed | 5.777e-03 | 0.872% |
| shuffled | 6.454e-03 | 0.989% |

Sequential constraint projection is not mirror-symmetric. So the mesh's
share of the bias is gone and a solver-level floor of ~1% of peak takes its
place, which no mesh change can reach. Symmetry-aware constraint ordering is
the next lever and is untried. **A symmetric control is still mandatory** —
that is written into `tetrahedralize`'s docstring and `mirror.py`'s, not
just here.

**Limit written into the code:** an even cell count along the axis is
required and refused with a message that says why. With an odd count the
middle layer mirrors onto itself and keeps the full bias while every other
layer has none — a seam sitting exactly where the plane of interest is,
which is worse than a uniform bias. Refused rather than silently rounded,
since bumping the resolution would move every other number the caller is
comparing against.

**Not measured, and recorded as such:** what this does on an *asymmetric*
part. The split pattern is symmetric whatever the geometry, so the bias
should drop there too, but the check used here needs a symmetry plane and
an asymmetric part has none. `mirror.py`'s two-solve averaging stays the
tool for that case.

**Found while orienting: the capability envelope was wrong.** It claimed
"no self-collision" in the Loads row and again in the prose, long after 1.3
shipped `SelfContact`. Verified the class exists, then corrected both.
A stale capability claim is worth more than a stale feature list, because
that table is the one document whose entire job is to be precise about what
the tool cannot do.

11 new tests (5 mesh-level, 3 solve-marked); suite 435 passed, 14 passed in
`tests/test_mirror.py` with the solve tier enabled.


---

## Session 52 — the projection knob that did nothing, and the equilibrium it moved

Last session left one lever named and untried: symmetry-aware constraint
ordering, to attack the ~1% solver floor that survived a provably symmetric
mesh. The codebase already had the order-independent mode it needed —
`projection="jacobi"` — and it was broken three ways.

**Dead on the default path.** `solve_to_rest` routes to
`_solve_to_rest_jax` whenever the backend is JAX, which is the default, and
the XLA kernel has no Jacobi path. The flag was accepted, stored, and
discarded.

How it showed: jacobi and colored returned **bit-identical** displacements
across two meshes and a 5x range of step counts. Two identical numbers where
the physics should differ is the same evidence as a wrong number.
Instrumenting `_solve_constraints`, where the flag is read, showed it ran
**zero times**. No caller or test in the repo had ever set the parameter,
which is why it rotted unnoticed.

Fixed the way the contact fallback *directly above it* already did: a
setting that cannot be honoured selects the backend that can, with a warning
saying what it costs. An unrecognised value is refused now instead of
falling through to the colored branch, where a typo silently bought the
default.

**The equilibrium had moved.** With the knob reachable, Jacobi solved the
same beam **7.8x too soft** — 5.15mm against colored's 0.657mm. The code
claimed the valence averaging "only slows convergence — it does not move the
fixed point".

It moves it. XPBD's equilibrium is `x - x_pred = W @ lambda`. The averaging
was applied to the *positions* while lambda still took full steps, so the
pair converges to `x - x_pred = (1/v) W @ lambda` — substituting, the
colored system with compliance multiplied by the valence, a material `v`
times too soft. Mean tet valence here is 13.7.

Derivation is not measurement, so it was measured. If it were merely slow
convergence, more iterations would close the gap:

| old jacobi | 20 iters | 80 | 320 |
|---|---|---|---|
| ratio to colored | 7.752 | 6.753 | **6.527** |

**A plateau, not a convergence** — still 6.5x after 16x the work. Against
the fixed path, relaxing `delta` itself so lambda and the positions stay on
one relation:

| fixed jacobi | 20 iters | 100 | 400 |
|---|---|---|---|
| ratio to colored | 5.431 | 1.635 | **1.019** |

It converges, and it converges onto the colored answer — **1.9% out at 400
iterations**, where the old path had flattened at 6.5x. The odd component
agrees too: 1.706e-02 mm against colored's 1.778e-02. The colored path is
**bit-identical** before and after the change on both meshes, so nothing but
the Jacobi branch moved.

**What it buys.** Jacobi projects every tet from the same input state, so
the sweep is order-independent and therefore mirror-symmetric. On the
symmetric split the spurious even component of `u_z` — exactly zero for the
true solution — falls from 6.2e-03 mm to **1.3e-14**. Machine precision.

That is the kind of result this project says to distrust, so it was checked
for the trivial explanation: an even part of zero also follows from `u_z`
being identically zero, which would be a collapsed field rather than a
symmetric one. It is not. The odd part is the whole of `u_z`, 3.9e-02 mm —
the Poisson lateral contraction that has to be there. The symmetry is real.

**And the trap in it, written into the code.** Relaxing by `1/max_valence`
means a Jacobi sweep does that fraction of a colored sweep's work, so at
`preview`'s 12 iterations the answer is smooth, converged-looking and
several times too compliant. The solver now warns below
`iterations x max_valence`. My first version of that guard scaled the
requirement by `self.iterations`, so it receded as fast as a caller could
raise it and could never be satisfied — caught by the test that asserts it
goes quiet at the stated number. It is keyed to the quality preset's colored
budget instead.

**A trap I have on record and fell into anyway.** The control run was
launched as `timeout 900 python ... | tail -8`. It reported **exit code 0
with no output**: the pipeline's status is `tail`'s, not python's, and
python was killed at the timeout with its buffered stdout unflushed. This is
the same shape as the `pytest ... | tail -3 && git commit` bug recorded in
session 43 — a pipe swallowing the exit status of the thing that mattered.
The run was redone without the pipe and with `flush=True`.

**Still untried:** a mirror-symmetric *colouring*, which would keep the XLA
kernel. Elements touching the mirror plane share nodes with their own mirror
images, so they cannot take the same colour under the no-shared-vertex rule
— an obstruction Jacobi sidesteps by having no colours at all.

**What was run, and what was not.** `pytest tests/ -q` **441 passed** (six
new fast tests), and `tests/test_mirror.py` with the solve tier enabled
**21 passed**, which covers every new solve-marked test including the
machine-zero symmetry one.

The full `--override-ini` sweep across *all* files was started and stopped
at 14% after 45 minutes — it projects to roughly five hours, longer than a
fire. The judgement is that the risk it would catch is close to zero here:
every behavioural change is confined to the Jacobi branch, and **no caller
or test in the repo sets `projection` at all**, so every solve-tier test
runs the colored path. The one edit that touches shared code is moving
`lagrange[index] += delta` below the Jacobi scaling, a pure statement
reorder for the colored path — checked numerically rather than by reading:
colored peak deflection is **bit-identical** before and after on both the
normal and the symmetric mesh, 0.65413 and 0.65730. Recorded here rather
than assumed silently, because "I judged it safe" is exactly what the
session-49 flag and the session-52 dead knob both had going for them.


---

## Session 53 — the curl triad, finally unbiased, and still not an answer

Two sessions removed the two sources of directional bias. This ran the
thing they were removed for: the PneuNet curl triad, on the real finger.

**The rig, and the assumptions checked rather than assumed.** A 4-chamber
finger 48x16x12mm, 3mm walls, 40 kPa, grid at `resolution=32` — 8 even cells
through the height, wall = 2.0 cells, which is the minimum the earlier work
found usable. The symmetric control is `strain_limiting_layer == wall`,
which puts `cavity_z` exactly at 0. Thick-top is thick-base rotated 180
about x.

That rotation is only a z-reflection if the finger is y-symmetric, so that
was measured first: **0.0** difference under y-flip, **9.5e-07** between the
rotated part and an explicit z-flip, and **2.0** between base and its own
z-flip — confirming the asymmetry it is supposed to have. `Field.mirror`
was *not* used: it is the `abs` idiom, which makes a part symmetric rather
than reflecting it, and would have built a different finger.

**Result.** Every invariance passes under Jacobi and fails under colored:

| | colored | **jacobi** | exact |
|---|---|---|---|
| control curvature (1/mm) | −6.242e-04 | **−7.600e-12** | 0 |
| top/base ratio | −0.887 | **−1.000001** | −1 |
| base + top | +1.854e-04 | −8.5e-09 | 0 |
| peak, base vs top (mm) | 3.9549 / 3.7877 | **139.4836 / 139.4836** | identical |
| signal / control floor | 2.63 | 2.03e+09 | ≥ 8 |

The peak-deflection row is the one that needs no curve fitting to read:
thick-base and thick-top are exact mirror images, so their peak deflection
must be *identical*, and colored has them **4.2% apart**.

Floor ratio across the whole effort: **0.86** originally — the signal was
below its own floor — **2.63** with the symmetric split alone, unbounded
with Jacobi.

**And it is still not an answer.** Peak deflection is **139mm on a 48mm
finger**. That is a ballooned solve, not a bent one. Jacobi under-relaxes by
`1/max_valence` = 1/24 here, so at `preview`'s 12 iterations each substep
does about half of one effective sweep and the material barely resists the
pressure. The solver's own guard says exactly this; the script silences it
deliberately, because symmetry is exact at *any* iteration count — measured
1.3e-14 at 20 and 100 last session — so the invariances are trustworthy
while the magnitude is not.

Reporting "the control is at machine zero" without that sentence would have
been this project's own failure mode: a beautiful number standing on a
deformation that is physically nonsense. The invariance is real; what it
certifies is the *machinery*, not the finger.

**Measured cost of doing it properly:** 518s per variant at 12 iterations,
so **~3.5 hours per variant** at the 288 the guard asks for, 10.5 hours for
a triad. That is the blocker now, and it is a different blocker from the
five sessions before it — not "the bias is larger than the signal" but "the
only bias-free projection is too slow to converge on a part this size".

**Written into the code:** `curl_report(..., noise_floor=...)` takes the
control's curvature and refuses a curl that does not stand
`MIN_FLOOR_RATIO = 8` clear of it, with `floor_ratio` reporting how far it
stood. The standing practice — run the control *first*, because it measures
the floor rather than passing or failing — has been a note in ROADMAP that
two whole investigations ran straight past. It is a guard now. On the
colored triad above it refuses at 2.63, which is the right answer.

Left `None` it cannot check, and `__str__` says "control not run" rather
than quietly implying one passed. A control at machine zero prints "control
at zero" instead of eleven meaningless digits of ratio.

**Not fixed, and recorded in ROADMAP:** the mirror-symmetric *colouring*
that would give the same exactness at colored's speed. Elements touching the
mirror plane share nodes with their own mirror images, so they cannot take
the same colour under the no-shared-vertex rule — the obstruction Jacobi
avoids by having no colours. Whether those plane-adjacent elements can be a
separate synchronised pass is untried.


---

## Session 54 — the flip-pair differential, and the load sweep that killed it

Jacobi gets an exactly unbiased curl and costs 3.5 hours a variant. The
flip-pair differential should get one for two ordinary solves: a part and
its exact mirror carry `+true + bias` and `-true + bias`, so half their
difference is the curl. It also works on an *asymmetric* part, where there
is no symmetry plane and so no control to run.

The roadmap has carried "the common mode did not match the symmetric
control, so that assumption needs checking" for several sessions. This
checked it, and then kept going.

**Bias-independence: passed.** The test that decides it is that the
differential must not care about the bias, so it was run on two meshes whose
biases differ wildly:

| 40 kPa | normal (chiral) split | symmetric split |
|---|---|---|
| control = the bias | +1.5062e-03 | −6.242e-04 |
| **differential** | **+1.652835e-03** | **+1.5495e-03** |
| common / differential | 0.1405 | 0.0597 |

The two biases differ by 2.13e-03 — **larger than the signal and opposite in
sign** — and the differentials agree to **6.7%**. Bias sensitivity is
suppressed roughly 20-fold. The cancellation is real, not assumed.

**Then the load sweep failed, and that is the session.**

| symmetric split | 20 kPa | 40 kPa |
|---|---|---|
| differential (1/mm) | +1.2252e-03 | +1.5495e-03 |
| curvature per kPa | **6.13e-05** | **3.87e-05** |

Curvature is proportional to pressure at small deflection, so halving the
pressure must halve the differential. **It fell 21%, not 50%.** Fitting
`c = a*P + b` puts **58% of the 40 kPa answer at zero pressure**. A quantity
that survives the load going away is not a response to the load — and it
survived the flip because it does not flip with the geometry either, which
is exactly the class of error the differential cannot touch.

This is the check the project's own rules mandate, and it caught something
that had passed every single-load test: clean common mode, bias-independent
across two meshes, sign flipping correctly with the asymmetry. The number
was 6.7%-reproducible and more than half artifact.

Two points give an exact fit, so this cannot separate "affine with an
offset" from "genuinely nonlinear", and that is not settled here — a third
pressure would settle it. But peak deflection is 2.4mm at 20 kPa and 4.0mm
at 40 kPa on a 48mm finger, a few percent strain, where silicone is not 58%
nonlinear.

**An independent second reason, true before the sweep and still true:** the
centreline fits sit at **S/N 3.2 and 4.4** against `MIN_SIGNAL_TO_NOISE = 8`.
`flip_pair_curl` refuses on that alone — differencing cancels the bias the
two solves share and does nothing about the scatter each carries, so two
fits the estimator already refused must not become one it accepts. That gate
was added deliberately, because without it the differential would have
laundered them.

**Written into the code:**

* `flip_pair_curl(base, mirrored)` — the differential, with `common_mode`,
  `common_mode_ratio` and `MAX_COMMON_MODE = 0.125`. A ratio above 1.0 is
  reported as "NOT A FLIP PAIR" rather than as a large bias, because the
  usual cause is a mirror that was never applied — and `Field.mirror` is the
  `abs` idiom, which makes a part symmetric rather than reflecting it, so
  that mistake is one call away.
* `load_independent_fraction(loads, curvatures)` and
  `MAX_LOAD_INDEPENDENT = 0.15` — the check that caught this, as a function
  rather than a paragraph. Verified on exact cases: 0 for proportional, 1
  for constant, **0.5814** for the measured pair.
* `flip_pair_curl`'s docstring now says a single-load result is never
  enough, and points at `actuator_curve`.

**Where curl actually stands.** Four blockers, now separated: bias larger
than signal (fixed two ways); the unbiased projection too slow (3.5
h/variant); the arc fit with nothing to bite on (S/N 3.2 vs 8); and a
load-independent term at 58%. The last two are one fact — at 40 kPa this
finger sweeps **4.2 degrees** where a real PneuNet sweeps 90 — and it is an
actuator-design problem, not a solver one. The next lever is load and
geometry, with `actuator_curve`'s `linear_fraction` as the acceptance test.

**Not run:** the third pressure that would separate affine from nonlinear,
and the higher-pressure/thinner-wall geometry that might produce a signal
worth fitting. Both are cheap and both are recorded in ROADMAP.

10 new tests; suite 452 passed.


---

## Session 55 — the curl that was there at zero load, and a guard of mine that was fooled

Last session's load sweep said 58% of the flip-pair differential survived
the pressure going to zero. This found what it was, in about a minute and
without solving anything.

**`centreline` returns absolute deformed positions**, so the fitted arc
includes the *rest* centreline — and a part straight by construction does
not mesh straight. A stair-stepped grid puts a different set of nodes in
each bin, so each cross-section's mean sits slightly off.

Measured at **zero displacement, no solve**:

| rest-shape curvature (1/mm) | |
|---|---|
| symmetric control | **+0.0000e+00** exactly |
| thick base | +9.3364e-04 |
| thick top | −9.3364e-04 |
| **rest differential** | **+9.3364e-04** |
| predicted from last session's load sweep | +9.005e-04 |

Two independent routes — a geometric measurement and an extrapolation from
solved data — agreeing to **3.7%**.

**Why it hid so well.** The wiggle is antisymmetric: mirroring the part
mirrors the mesh, so it flips sign exactly as real curl does. The flip-pair
differential is built to cancel what does *not* flip, so it preserved this
artifact perfectly, and the common mode looked clean at 6%. Only sweeping
the load could expose it.

**Fixed and verified against a closed form.** `rest_corrected=True` is now
the default. On a synthetic wiggly rest plus an arc of known radius:
**33.34% error before, 0.08% after**. A part whose rest centreline really is
straight loses nothing — the control subtracts exactly zero.

**And it does not rescue the PneuNet.** Three pressures, base and top, six
solves:

| | 20 kPa | 40 kPa | 60 kPa |
|---|---|---|---|
| raw, per kPa | 6.126e-05 | 3.873e-05 | 5.402e-05 |
| corrected, per kPa | 4.583e-05 | 2.483e-05 | **−2.065e-04** |

Non-monotonic, and the corrected series changes sign. The raw 20 and 40 kPa
differentials reproduced last session's to six digits, so this is not
run-to-run noise — it is the estimator. At **S/N ~3** the circle fit is
fitting scatter, and the project's own table puts S/N 2.3 at 126% curvature
error. All six rows report `arc_like=False, trust=False`. Every guard
refused; none of these numbers was ever offered as an answer.

**A guard I added last session was fooled, which is the other finding.**
`load_independent_fraction` returned **0.0035** on the raw series — a
seemingly perfect proportional response — while the ratio itself spread
**43.9%** and ran non-monotonically. A least-squares line through scattered
points can pass near the origin by luck; the intercept says nothing about
whether the ratio held.

Added `plateau_spread` with `MAX_PLATEAU_SPREAD = 0.15`, which measures the
rule this project actually states — a real linear regime shows a plateau —
and returns `inf` on a sign change rather than a small mean that would read
as flat. The two checks catch different failures and the docstrings now say
to use both. On this data: intercept 0.0035 (passed, wrongly), plateau
0.4388 (refused, rightly).

**Where curl stands.** Four blockers, separated over four sessions: bias
larger than signal (fixed two ways), the unbiased projection too slow (3.5
h/variant), the rest-shape artifact (found and fixed here), and the arc fit
having nothing to bite on. Only the last remains, and it is one fact — at 40
kPa this finger sweeps **4.2 degrees** where a real PneuNet sweeps 90. That
is an actuator-design problem, and no further estimator work will move it.

**Not done:** running a finger that actually bends — thinner top wall,
higher pressure, more chambers — which is the experiment that would finally
put a number on curl. Recorded in ROADMAP as the next item.

**A bug my own fix introduced, caught by an existing test.** Which of a
plane's two coordinates is the length and which is the deflection is decided
by `axis`, not by the order of the letters in the plane's name.
`_straightened` assumed the first letter, which is right for
`axis="x", plane="xz"` and wrong for `axis="z", plane="xz"` — and the
failure is silent, because fitting the length against the deflection on a
slender part is a nearly rank-deficient least squares that returns a
confident meaningless line. It dropped `actuator_curve`'s linear fraction
from **0.9985 to 0.0854** on a cantilever that had been verified for
sessions.

Found by running the solve tier, not by review. Fixed with `_plane_axes`,
which also repairs the same latent confusion in the pre-existing
`perpendicular` lookup — hard-coded per plane, it reported the *axial*
displacement as `tip_deflection` whenever the part ran along the plane's
second coordinate. Both orientations are now pinned by tests, and
`_plane_axes` refuses an axis that does not lie in the plane at all.

11 new tests; suite 465 passed, and `test_curvature.py` 43 passed with the
solve tier enabled.


---

## Session 56 — the finger was a tube, and refining the mesh unseals it

The item was "run a finger that actually bends". Before running it I put the
existing rig through a resolution sweep, and the project's own pressure
balance guard started firing. Two faults, one of which reframes every curl
number this project has recorded.

**The roadmap's proposed lever is wrong, and the data was already in hand.**
It said "higher pressure, thinner top wall, more chambers". But the pressure
sweep already run gave S/N **3.2, 3.2, 2.9** at 20/40/60 kPa — flat. The
centreline scatter grows with the deformation as fast as the bend does, so
load is not the lever.

**Fault 1: `finger_actuator` had a through-hole.** The supply channel was
cut at the body's full `length`, so it reached both end faces exactly flush.
The "sealed chamber" was a tube. It rendered as a PneuNet, meshed cleanly,
solved without complaint; a cast part would have leaked. Field on the
channel axis at the end face: **+0.0100 (void)** before, **−0.0100 (solid)**
after. Fixed to `length - 2*wall`.

**And it was not the cause of the imbalance.** That was the easy story and I
had already half-written it. Measured directly instead: imbalance is
**identical before and after** — 12.95% vs 12.93% at res=24, 0.0000% vs
0.0000% at res=32. The selector box spans x in [−22, 22] and never touches
the end faces, so the opening was never in the pressure region. What
misled me was reading a warning printed *between* two blocks of output as
belonging to the block above it; it belonged to the run below.

**Fault 2, and the one that matters: refining the grid does not
monotonically seal a cavity.** A stair-stepped grid keeps a cell when its
centroid is inside, so a wall landing near a **half-integer** number of
cells is straddled and the chamber vents:

| wall/cell | 1.47 | 1.72 | 1.96 | 2.21 | 2.45 | 2.70 | 2.94 |
|---|---|---|---|---|---|---|---|
| imbalance | **12.8%** | 0.00% | 0.00% | 0.84% | **9.99%** | 0.00% | 0.00% |

`resolution=40` is far worse than `resolution=26`. The spikes sit near the
half-integers, and the consequence is not subtle: at res=24 the same finger
solves to a peak of **29.06mm against 3.95mm at res=32** — a 7.4x error
driven by a net force the real part never feels.

This retroactively explains the erratic curl numbers across resolutions in
earlier sessions, and it says which ones to keep: **`resolution=32` had
imbalance exactly 0**, so those runs were on a sealed chamber. Nothing was
published from the others.

**Written into the code:** `XPBDSolver.cavity_imbalance(selector)` returns
the number *before* committing to a solve, carrying the measured table.
Tier 1's warning previously advised only "widen the selector" — the wrong
fix when the mesh is the cause, and the cause here was always the mesh. It
now names both faults and warns that refining is not monotonic. Tier 2's
`warn_if_cavity_is_unbalanced` already named both; Tier 1 had drifted.

**Verified by the invariance the project already states:** a sealed cavity's
area vectors must cancel. Exactly zero at res 26, 30, 32, 44, 48; 12.8% and
9.99% at the half-integer resolutions.

**Not done:** the finger that actually bends. This fire went into the rig
rather than the experiment, because a rig with an unbalanced pressure load
would have produced another confident wrong number — which is what the last
four sessions were spent unpicking. Recorded in ROADMAP as still open, with
the S/N-vs-pressure result narrowing it: the lever is scatter, not load.

**Tests run:** `pytest tests/ -q` **467 passed** (two new). The geometry
change touches `finger_actuator`, so the cavity, pressure, finger and
gripper tests were then run with the solve tier enabled — **14 passed**,
including `test_a_clipped_cavity_selection_is_flagged` and
`test_unbalanced_cavity_is_flagged_whatever_broke_it`, which are the two
that would catch a regression in exactly this area.

The broader `test_sim.py` solve tier was started and stopped: it advances a
couple of tests per ten minutes and projects to hours, and the risk it would
cover beyond the 14 above is a part-geometry change reaching a solve test
that does not use that part.


## Session 57 — the finger finally bends, and the plateau still says no

Last session narrowed the remaining curl blocker to centreline *scatter*
rather than load. This built the finger that tests it.

**Design chosen against the seal check, before any solve.** A 2mm top wall
over an 8mm cavity, 36x12x16mm with a 6mm strain-limiting base and 5
chambers. `cavity_imbalance` picked `resolution=36`: wall at 1.93 cells,
**0.13% imbalance**, against 5.27% at res=24. Sealing is not monotonic in
resolution, so it had to be checked rather than assumed — that is last
session's finding being used rather than just recorded.

**The scatter blocker is solved.**

| kPa | 2.5 | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|---|
| peak (mm) | 1.353 | 2.380 | 4.296 | 8.047 | 15.683 | 31.860 |
| **S/N** | **34.1** | **21.8** | **14.9** | **11.2** | **10.2** | **10.9** |
| kappa (1/mm) | −1.96e-3 | −2.66e-3 | −3.17e-3 | −3.28e-3 | −3.04e-3 | −2.56e-3 |

Every pressure clears `MIN_SIGNAL_TO_NOISE = 8`, against the old finger's
3.2 — the first trustworthy arc fits this project has had for curl. Sagitta
rose 2.8x while rms *fell*, which is exactly what "the lever is scatter, not
load" predicted.

**And the plateau refuses it anyway.** Peak deflection tracks pressure
almost exactly — x23.5 across a x32 range — while the fitted curvature
**saturates**. kappa/P falls **24-fold**. A curvature that barely moves
while the load changes 32-fold is not a response to the load, whatever its
S/N.

Being suspicious of the good number is what caught it: S/N 34 on the first
try, every other gate green, and the answer still wrong.

**The cause is physical, not estimator.** At the *lowest* pressure tested
the peak displacement is 1.35mm against a **2mm wall** — 68% of the wall
thickness. The wall is geometrically nonlinear across the whole usable
range, so pressure goes into ballooning rather than bending, and the bending
share shrinks as pressure rises.

**So the window is empty for this geometry:** thin enough to bend measurably
is thin enough to be nonlinear at any pressure that produces measurable
bend. The two requirements pull opposite ways.

**The remaining lever is length, not thinness.** Sweep is `kappa x L`, so a
longer finger buys sweep at the same wall strain. A longer finger with a
wall thick enough to stay linear is the experiment not yet run, and it is
the next one. Recorded in ROADMAP.

**Written into the code:** `CurlReport.plateau`. A single-load report prints
"plateau not checked" the way it prints "control not run", and a supplied
spread over `MAX_PLATEAU_SPREAD` refuses with a message naming the load
sweep rather than the S/N — which it previously did, reporting "S/N 8032 <
8" on a fit whose S/N was fine. Three distinct estimator failures have now
been caught only by sweeping the load, so one load is structurally never
enough and the report says so.

3 new tests; suite 470 passed.


## Session 58 — length works, and then the chamber walls go through each other

Last session's conclusion was that the lever is length, not wall thinness:
sagitta goes as `L^2 * kappa / 8` while scatter is a cell-size property, so
a longer finger buys S/N without leaving the linear regime. This tested it.

**It works.** A 96mm finger (3mm wall, 6mm strain-limiting base, 15mm tall)
at `resolution=64` — chosen with `cavity_imbalance` before solving, 0.96% —
gives **S/N 20.35 at 5 kPa**, against 3.2 on the 48mm original. Converged at
iteration 50.

**And then it saturates.**

| | 5 kPa | 10 kPa |
|---|---|---|
| peak (mm) | 10.6664 | 12.5358 |
| kappa (1/mm) | −2.8882e-04 | −2.6521e-04 |
| converged | True (iter 50) | True (iter 55) |

Doubling the pressure moved the peak **1.17x**, and the curvature went
*down*.

**The first suspect was my own rig, and it was checked before being
believed.** The sweep script discarded `SolveResult.converged`, so an
unfinished solve was the obvious explanation. It is not: both pressures
converge, and both are **bit-identical at three times the step budget**.

**The real cause: the chamber walls pass through each other.** Peak
displacement is **10.67mm at the lowest pressure tested, against a 6mm
cavity**. The walls met and kept going, because no `SelfContact` boundary
condition was present. The solve converges to an impossible shape, and the
deformation saturates precisely *because* the structure has stopped
resisting — which is why the symptom looks like a stiffening nonlinearity
rather than an error.

**Written into the code, both of them:**

* `_warn_if_cavity_walls_passed_through` fires when a pressurised region
  deforms further than the region's own smallest span with no `SelfContact`
  present. Hooked into **both** backends — it was on the JAX path only at
  first, which would have made the warning depend on which kernel ran.
* `CurlReport.converged`, the flag that ruled out the alternative. It is
  returned by `solve_to_rest` in a `SolveResult` a caller can simply not
  look at, which is exactly what happened here. A report now prints
  "convergence not reported" when it is absent and refuses when it is False
  — the same pattern as the noise floor and the plateau.

**A rule I wrote into code last session is wrong.** `cavity_imbalance`
claimed a *wall* near a half-integer cell count is what gets straddled. On a
96mm finger with a 3mm wall over a 4mm cavity the correlation inverts:

| wall/cell | 1.46 | **1.95** | 2.19 | 2.44 |
|---|---|---|---|---|
| cavity/cell | 1.95 | 2.60 | 2.92 | 3.25 |
| imbalance | 0.40% | **32.5%** | 0.84% | 11.4% |

1.95 cells of wall — the value that sealed perfectly on the other finger —
reads **32.5%** here, while the cavity's fractional part predicts it. The
two coincided on the first finger by accident of proportions. Corrected in
the docstring, with a test pinning the counterexample, because a rule of
thumb that does not generalise is worse than no rule.

**Not done:** the long finger re-run with `SelfContact` enabled, or at
pressures low enough to keep the deformation under the cavity height. Until
the walls stop interpenetrating no curl number from this geometry means
anything, so the plateau was not read. Recorded in ROADMAP.

**The guard was verified end to end on the real finger, both sides of the
threshold:** at 5 kPa peak 10.74mm against the 6mm cavity, converged, and it
**warns**; at 0.2 kPa peak 0.97mm, converged, and it is **silent**. A unit
test pins the same behaviour cheaply, including that it stays quiet when a
`SelfContact` boundary condition is present.

6 new tests; suite 474 passed, and the cavity/seal/interpenetration tests
pass with the solve tier enabled.


## Session 59 — every gate green but the plateau, and the solver is exonerated

The roadmap's next step was the long finger below the interpenetration
limit. Enabling `SelfContact` would force the numpy backend, ~5x slower on
33k elements, so this took the other route it names: stay under the cavity
height. The ceiling is ~1.2 kPa, calibrated from the two measured points
(0.2 kPa -> 0.971mm, 5 kPa -> 10.67mm).

**Four pressures over an 8x range, every gate read rather than just the one
that has been failing:**

| kPa | 0.15 | 0.30 | 0.60 | 1.20 |
|---|---|---|---|---|
| peak (mm) | 0.7446 | 1.3900 | 2.4089 | 3.7475 |
| **S/N** | **129.5** | **112.3** | **72.3** | **40.4** |
| kappa/kPa | −2.475e-04 | −2.247e-04 | −1.884e-04 | −1.299e-04 |

Converged, arc-like, no interpenetration warning, deformation 0.8–3.9% of
length. `plateau_spread = 0.595` — refused, and the refusal message names
the load sweep rather than the S/N, which is the gate added last session
doing its job.

**There is no mesh-scatter floor.** That was the standing worry and it is
wrong: `rms` falls to **0.00029mm** at 0.15 kPa and S/N reaches **129**. The
old finger's flat S/N (3.2, 3.2, 2.9 across 20/40/60 kPa) was flat because
all three sat in the large-deformation regime, not because scatter bottoms
out. Sessions of reasoning rested on that inference and it needed the clean
regime to test.

**The sublinearity is not the estimator — the deformation itself is
sublinear.** peak/kPa runs 4.96, 4.63, 4.01, 3.12: a **37% fall** over 8x,
at deformations under 4% of length, where a linear-elastic structure under
proportional loading must scale exactly.

**So the solver went on trial, and was acquitted.** A point-loaded
cantilever over a **16x** load range:

    N        0.0025  0.005   0.01    0.02    0.04
    peak/N   82.39   82.54   82.47   82.41   82.25

A **0.35% spread**. XPBD's load response is proportional to better than half
a percent, so whatever breaks proportionality is specific to the **pressure
boundary condition or the finger's own geometry** — a far smaller place to
look than "the curl pipeline", which is where the last six sessions have
been.

**A weakness in last session's guard, found by re-reading it.**
`_warn_if_cavity_walls_passed_through` compares the *global* peak
displacement to the region's span, and on a strongly bending part the global
peak is the tip swinging through a rigid rotation, not a wall meeting
another. That is a genuine false-positive mode and it is now documented.

It was also checked rather than waved away for the case it was built on: at
5 kPa the fitted curvature was 2.888e-04 1/mm, so the arc accounts for about
`L^2*kappa/2` = **1.3mm of the 10.67mm peak**. The other 9mm is local, so
that finger really did have walls through walls and last session's
attribution stands.

**Not finished:** the pressurised thick-wall shell, where Lamé gives a
closed form, swept over pressure — linear there means the pressure BC is
sound and the chambers are the cause, sublinear means the BC is. It was
launched and was still running when this fire closed; nothing is claimed
from it. Recorded in ROADMAP as the next step.

1 new test pinning the solver's proportionality with the project's own
`plateau_spread`, applied to the solver rather than to a curl estimate. It
is solve-marked, so `pytest tests/ -q` reports **474 passed, 69 deselected**
and the new test passes separately with the solve tier enabled (90s).


## Session 60 — the pressure BC is proportional, so the chambers are the cause

Last session cleared the solver: a point-loaded cantilever is proportional
to 0.35% over a 16x load range. That left the pressure boundary condition or
the finger's geometry. This separates them.

**The rig.** A thick-walled sphere exercises the same BC with none of a
PneuNet's chambers, ribs or thin flats. Its cavity seals **exactly** —
0.0000% imbalance at resolutions 10, 12, 14 and 16, because a sphere has no
thin flat feature for the grid to straddle — so the sealing confound that
has dogged the finger is simply absent. And Lamé gives the closed form,
`u(a) = p a^3 / (E(b^3-a^3)) [ (1-2v)a + (1+v)b^3/(2a^2) ]` = 0.36570mm at
10 kPa for a=8, b=14, E=2e5, v=0.45.

**Result: the pressure BC is proportional.**

| kPa | 2.5 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| peak/kPa | 0.06866 | 0.07827 | 0.07319 | 0.07173 | 0.07592 |
| converged | **False** | True | True | True | True |

Across the converged rows — an 8x range — `plateau_spread` is **0.087**,
against the finger's **0.595**. So the search narrows to the finger's own
geometry. Six sessions of curl work have been treating "the curl pipeline"
as the suspect; it is the chambers.

**The unconverged row earns its place.** 2.5 kPa is the *smallest* load and
the only one that fails to reach rest, running all 200 steps while 5–40 kPa
settle in about 25. The rest tolerance is relative, so at tiny deflections
it never settles — the opposite of the guess I would have made. Including
that row inflates the spread from **0.087 to 0.131**, so the `converged`
gate added two sessions ago earned its keep on the first real dataset it
saw.

**Tier 1 over-predicts under pressure, on the other side of 1.0 from its
bending band.** At the two resolutions whose convergence was verified, peak
deflection is **1.94x and 2.00x** Lamé. The capability envelope's
"0.36–0.56x closed form" was measured in bending and does not transfer;
quoting it for a pressurised part would understate by a factor of four and
in the wrong direction. The envelope now carries both bands separately.

**And the thing I nearly reported as fact.** A first pass at mesh
refinement gave ratios of 1.94, 2.00, 1.66, 2.28, **2.99** for resolutions
10–24 — which reads as a pressure load that *diverges* as the mesh refines,
a serious capability defect and a genuinely exciting result.

That script did not record `converged`. It is the same omission I wrote a
guard for two sessions ago, made again, in the same session where the guard
just proved its worth on the pressure sweep. The tell was runtimes of 65s,
1228s and 263s for adjacent resolutions — a solve that takes twenty times
longer at one resolution than the next is not doing the same amount of work.
The re-run that records the flag settled it for the first suspect
resolution: 10 and 12 converge in **25 iterations**, and **resolution 16
does not converge at all** — `converged=False` with `iterations=200`, having
exhausted the step budget. Its 1228s runtime was the whole 200 steps, and
its out-of-line ratio of 1.661 is a transient, not a measurement.

So the apparent divergence is at least partly unconverged solves. Whether
anything remains once 16, 20 and 24 are given enough steps is unknown; that
run was still going when this fire closed. **Nothing is claimed from those
three numbers**, and they are marked as such in ROADMAP.

**Written into the code:** a test pinning the pressure BC's proportionality
on the sealed shell, asserting `converged` on every row before using it and
checking the cavity imbalance is exactly zero first, so a future regression
in either the BC or the sealing shows up as a test failure rather than as a
number.

1 new test; suite 474 passed, 70 deselected. The new test is solve-marked
and passes separately with the solve tier (7m24s).


## Session 61 — Tier 1 over-predicts pressure by 2-4x, and Tier 2 does not

The item was to settle whether the pressure result converges to Lamé under
refinement. It does not, but not for the reason the numbers suggested.

**The free shell is a bad rig, and that is why it would not settle.** A free
body has rigid-body modes. `tier2.solve_static` refuses one outright — "no
FixedSupport: an unanchored body has no static equilibrium" — and Tier 1 has
to damp them out, which is why resolution 16 burned its entire 200-step
budget without reaching rest and reported a transient.

**Fixing the outer surface removes the modes, and could not be expressed.**
The sphere selector could only select its *inside*, so a hollow sphere could
not be held anywhere. `outside: True` added — six lines, and it unlocks the
only well-posed closed-form pressure case the tool can run on both tiers.

**A second closed form, verified before anything was measured against it.**
For a shell with the outer surface fixed under internal pressure,
`u(r) = C1 r + C2/r^2` with `u(b)=0`, `sigma_r(a) = -p`:

    C1 = -p (1+v)(1-2v) / ( E [ (1+v) + 2 b^3 (1-2v)/a^3 ] )
    u(a) = C1 (a - b^3/a^2)

Checked by its own limit: as `b -> infinity` it converges to **0.29000mm**,
exactly the textbook pressurised cavity in an infinite medium
`p a (1+v)/2E`, ratio **1.00000** at b=2000. And the ordering is physical —
fixed-outer 0.100 < infinite 0.290 < free-outer (Lamé) 0.366. A reference
derived by hand needed that before it was trusted to judge a solver.

**Both tiers, one problem, same mesh and boundary conditions:**

| resolution | 10 | 12 |
|---|---|---|
| tets | 2412 | 3936 |
| cavity imbalance | 0.0000% | 0.0000% |
| **Tier 1 / exact** | 4.146 | 4.414 |
| **Tier 2 / exact** | **1.398** | **1.292** |

Tier 2 tracks the closed form and **improves** with refinement. Tier 1 is
four times out and **worsens**. This is the second-solver check working
exactly as the project intends: the two tiers fail differently, so their
disagreement localises the fault — and it is Tier 1's. The pressure BC, the
mesh, the sealing and the closed form are all exonerated in one measurement.

On the free shell the Tier 1 factor was ~2x rather than 4x, so its size
depends on the restraint. The sign does not, and it is the opposite of the
envelope's bending band.

**Written into the code:** `TIER1_PRESSURE_OVERPREDICTION = (2.0, 4.4)` with
the measured table, and a warning that fires when an `AppliedPressure` is
present, naming `solve_accurate` for a number worth quoting. It stays quiet
for a part with no pressure load. Tier 1 remains fine for ranking and
preview; what it is not fine for is a pneumatic magnitude.

**What this does to the last six sessions.** Every PneuNet curl number in
this log was measured on Tier 1 under pressure — the single loading where it
is worst. The finger's *non-proportionality* is still the chambers, since
the sphere is proportional to 8.7% on the same BC. But every curl
*magnitude* carries a 2–4x factor that was never in the capability envelope,
and the envelope now carries both tiers' pressure bands separately.

**Not finished:** resolution 16 on the fixed-outer rig was still solving
when this fire closed — Tier 2's minimisation on 9564 elements is slow. Two
resolutions already show the trends in opposite directions, so the
conclusion does not rest on it, but a third point would firm up "improves"
and "worsens".

4 new tests; suite 477 passed, 70 deselected.


## Session 62 — the 4x over-prediction was my metric, not the solver

Last session's headline was that Tier 1 over-predicts pressure-driven
deflection by 2–4.4x. It is wrong. It is wrong in sign, and the quantity
behind it was not a measurement of anything.

**How it was caught.** The next step was to find the *mechanism* of a 4x
error rather than just record the band. Reading `_node_area_vectors` first:
the area vectors are already correct — each facet contributes its own
area x normal from a single cross product, and the docstring documents the
1.5x staircase trap being fixed. Imbalance is exactly 0.0000%. So the load
is right.

That left the material. A direct bulk test — uniform pressure on a cube
against `dV/V = p/K`, `K = E/(3(1-2v))` = 666667 Pa — gave ratios of
**0.079 and 0.060** at 5 and 10 kPa. Tier 1 resists volumetric strain about
13x **too strongly**.

Too stiff volumetrically, too stiff in bending (0.36–0.56x), and supposedly
4x too *soft* under pressure. Three results, one of which pointed the
opposite way. That contradiction is what made me re-examine the metric
rather than the solver.

**The metric was `SolveResult.max_displacement`** — a global maximum over
every node. On a stair-stepped cavity that is one noisy node. The exact
solution for a sphere is purely radial, so the right measure is the mean
*radial* displacement of the cavity's boundary nodes:

| resolution | 10 | 12 |
|---|---|---|
| Tier 1 global max | 0.41565 (4.15x) | 0.44253 (4.41x) |
| **Tier 1 radial mean** | **0.01351 (0.13x)** | **0.00945 (0.09x)** |
| Tier 1 node scatter | 0.039 | 0.043 |
| **Tier 1 non-radial rms** | **0.075** | **0.068** |
| **Tier 2 radial mean** | **0.08181 (0.82x)** | **0.07930 (0.79x)** |
| Tier 2 non-radial rms | 0.012 | 0.011 |

The global max is **30x** the coherent radial mean for Tier 1, and 1.7x for
Tier 2. That gap is the whole error.

**Two things are wrong with Tier 1 here and only one is a magnitude.** It
under-predicts by 8–11x. And its node-to-node scatter *exceeds its own
mean*, while most of the motion is **non-radial on a problem where
non-radial displacement is exactly zero by symmetry**. A single node's
displacement out of a Tier 1 pressure solve is not a measurement.

Tier 2 on the same mesh and boundary conditions is coherent — non-radial rms
is 15% of the radial signal — and lands at 0.79–0.82x.

**Corrected everywhere it was asserted:** the constant is now
`TIER1_PRESSURE_UNDERPREDICTION = (0.09, 0.13)`, the warning tells a caller
to read a pressure result as an average over many nodes rather than as a
single node's displacement (the exact mistake that produced the wrong
claim), the test that pinned 2–4.4x now pins the corrected numbers, and the
capability envelope carries both tiers' real pressure bands. Session 60's
matching claim earlier in ROADMAP is struck through **in place** rather than
deleted, because the way it was wrong is the useful part.

**What survives unchanged from the last two sessions:** the pressure BC is
sound (the sphere is proportional to 8.7% over an 8x range); `outside: True`
on the sphere selector; and the fixed-outer closed form, which was verified
against its own `b -> infinity` limit before anything was judged by it and
is what exposed this.

**The lesson, and it is not a new one here.** This project's rule is to
distrust a result that looks unexpectedly good. A 4x error in the direction
nothing else pointed should have been distrusted the same way. What made it
survive a whole session is that it was a *bad* number rather than a good
one — and bad numbers get less scrutiny, which is exactly backwards when
the metric behind them was never checked.

1 test corrected rather than added; suite 477 passed, 70 deselected.


## Session 63 — the metric that caused the correction now defends itself

Last session's finding was that `max_displacement` — a global maximum over
every node — produced two sessions of wrong conclusions, being 30x the
coherent signal on a stair-stepped pressure solve. Recording that was not
enough: the same number is the tool's headline, and
`sim.compare.softest`/`stiffest` **rank materials by it**. A peak that is
one node becomes a material ranking, silently.

**The discriminator.** For each node, the distance between its displacement
and the mean of its topological neighbours, over the peak displacement:

| case | worst-node deviation |
|---|---|
| cantilever, bending (trusted) | **0.129** |
| cube, pressure, grid-aligned | **0.110** |
| shell, pressure, stair-stepped cavity | **1.061** |

8.2x separation, and the last value exceeds 1.0 — the worst node moves
further from its neighbours than the whole peak displacement. The **median**
deviation is nearly the same in every case (0.022 vs 0.024), so it is not
general roughness. It is one localised spike, which is exactly what a
maximum picks up and an average does not.

**The middle row changed what the guard says.** A grid-aligned pressure
solve is perfectly coherent at 0.110. So the fault is not pressure — last
session's warning implied it was — but a stair-stepped *curved* boundary.
The check measures the field instead of inferring from the load type, which
makes it both narrower and more general than the warning it supersedes.

**Two incidental things this exposed while calibrating.** A free cube under
uniform outward pressure reports `max_displacement` of **36mm** on a 20mm
cube while its volume changes by 0.09% — the number is almost entirely
rigid-body drift, invisible to a volumetric measure. And my "cube under
gravity" calibration row returned peak 0.00000 because I passed only a
`FixedSupport` and no `Gravity`; the row was meaningless and was dropped
rather than reported.

**Written into the code:** `PEAK_COHERENCE_LIMIT = 0.5`,
`XPBDSolver.peak_coherence()`, a warning on **both** backends, the value
carried on `SolveResult` so it survives the trip downstream, and
`Comparison.softest`/`stiffest` warning that they are ranking by one node
each and naming `tip_displacement` — already a mean over the loaded region —
as the alternative. Verified firing on the shell (1.061) and silent on the
cantilever (0.129).

**Not done, and deliberately:** nothing changes the ranking automatically.
`softest` still returns the max-displacement winner and merely says when
that is a spike. Switching the ranking key to a robust measure would move
every existing comparison in the project, so it is recorded in ROADMAP
rather than slipped in under a bug fix.

2 new tests; suite 479 passed, 70 deselected.


## Session 64 — the incoherent peak is a node held by two tetrahedra

Two sessions ago a global maximum produced a wrong conclusion. Last session
built a guard that detects the symptom. This finds the cause.

**Every one of the eight worst nodes has valence 2.** On the pressurised
stair-stepped shell, ranking nodes by how far they sit from the mean of
their topological neighbours, the top eight deviations run 1.061 down to
0.556 of peak — and all eight belong to exactly **2 tetrahedra**, against a
median valence of **16** over the whole mesh. All eight are
pressure-loaded. The worst 5% of nodes are **100% pressure-loaded** against
a 16% baseline.

Rank 0's displacement is 0.44253mm — exactly `max_displacement`. The tool's
headline number was a node held by two tetrahedra with a full pressure force
on it.

A node on two tets takes its full share of `P * A * n` with almost nothing
to resist it. Tier 2 holds it through a global energy minimisation and stays
coherent on the *same mesh*; Tier 1 projects positions by mass and flings
it. That is the whole tier discrepancy, and
`largest_face_connected_component` never had a chance — a sliver node can be
perfectly face-connected, so the existing debris guard passes it.

**Then the remedy turned out not to exist.** Sweeping resolution on a 48mm
PneuNet against both mesh-fitness tests:

| res | 22 | 24 | 26 | 28 | 30 | 32 | 34 | 36 | 40 |
|---|---|---|---|---|---|---|---|---|---|
| imbalance | 12.5% | 12.8% | 0.0% | 0.0% | 0.0% | 0.0% | 0.8% | 0.8% | 10.0% |
| slivers | **0** | **0** | 9 | 16 | 88 | 105 | 141 | 152 | 27 |

**No resolution satisfies both.** Every setting that seals has slivers; the
only ones without slivers leak by 12%. Slivers generally grow with
refinement, since a finer staircase has more corners. So the warning states
the conflict rather than advising a sweep that cannot succeed — a guard that
tells you to try harder at something impossible is worse than one that tells
you the shape of the problem.

**And it names the resolution the curl work used.** `resolution=32` was
picked because it seals exactly, and it carries **105** pressure-loaded
sliver nodes, 9.9% of the loaded set. That is on top of everything else
already recorded about those runs.

**Written into the code:** `MIN_LOADED_VALENCE = 4`,
`XPBDSolver.underconstrained_loaded_nodes(selector)` returning count,
fraction and worst valence — callable *before* a solve like
`cavity_imbalance` — and a warning carrying the conflict table. Verified
silent at res=24 (min valence 6, zero slivers) and firing at res=32 (105
slivers, worst valence 2).

**Not fixed, and recorded as such:** the mesher still produces them. The
real repair is to remove or merge sliver nodes on a pressure boundary, or to
move pneumatic work onto a conforming mesh under Tier 2, which already
behaves on the meshes that defeat Tier 1. Neither is attempted here.

2 new tests; suite 479 passed, 72 deselected.


## Session 65 — the repair I proposed does not work

Last session named the fix for pressure-loaded sliver nodes: remove or merge
them. This tried the removal, and it fails.

**What pruning does.** Dropping every tet touching a node below
`MIN_LOADED_VALENCE`, repeatedly until none remain, on the pressurised shell
at resolution 12:

| | slivers | min valence | imbalance | volume | **peak coherence** |
|---|---|---|---|---|---|
| as meshed | 12 | 2 | 0.0000% | 9139.9 | 1.061 |
| pruned (−192 tets) | **0** | **6** | 0.0000% | 8694.1 | **0.822** |

It does exactly what it claims. Every sliver is gone, the worst valence goes
from 2 to 6, and the seal survives at **0.0000%** — which was the real risk,
since removing boundary tets could easily have opened the cavity.

**And the peak is still incoherent**, 0.822 against a limit of 0.5, having
paid **4.9% of the part's volume** for it. Pruning harder costs more volume
and there is always a next-worst node.

**Why it was never going to be enough, measured.** Over the 176 loaded free
nodes, correlation with each node's deviation from its neighbours:

| predictor | r |
|---|---|
| valence | **−0.689** |
| nodal mass | −0.689 |
| tributary \|area\| | −0.352 |
| area / mass | +0.671 |

Valence is the best single predictor and explains under half the variance.
Valence and mass are identical predictors because a uniform grid makes mass
proportional to incident tets — worth knowing, since it means "too little
material" and "too few neighbours" are the same measurement here, not two.

And my own next hypothesis was wrong: I expected *tributary area over
supporting mass* to be the real driver — a staircase corner having a large
area with little material behind it — and it correlates **worse** (+0.671)
than plain valence. The worst nodes do have area/mass of 1.6–2.2 against a
median of 0.7, but that is a factor of 2–3, not a separator.

So there is no clean node-level criterion to prune on, which is why pruning
the one criterion available left 0.822.

**The remaining route is the other one already recorded:** pneumatic work
belongs on Tier 2, which stays coherent on the very meshes that defeat
Tier 1 and lands at 0.79–0.82x of the closed form against Tier 1's 0.09–0.13x.

**Written into the code:** the measured pruning outcome now lives in
`underconstrained_loaded_nodes`, so the next reader sees that the obvious
repair was tried and what it cost, rather than proposing it again. A test
pins the mesh-level half of it — slivers removed, seal preserved, 4.9%
volume lost — because those need no solve and so cannot rot.

**Not attempted:** merging sliver nodes into neighbours instead of deleting
their tets, which would preserve the volume. Given that valence explains
under half the variance it is unlikely to fix coherence either, so it is
recorded rather than tried.

1 new test; suite 479 passed, 73 deselected.


## Session 66 — a solver was editing the mesh it was given

The plan was to move pneumatic work onto Tier 2, which is coherent where
Tier 1 is not. Tier 2 turned out to be about **fifty times faster** on the
finger — 7s a solve against 300–600s, because it minimises energy once
instead of stepping to rest — so the whole verified battery became
affordable. Then the numbers would not reconcile.

**The inconsistency.** The same call, `solve_static` on the same part at the
same pressure and resolution, gave **1.6942mm** in one script and
**40.2179mm** in another. Both `converged=True`, gradient norms ~1e-7.
Pure Tier 2 turned out to be order-independent — 40.2179 on the first,
third and fourth call — so it was not caching. The only difference between
the scripts was that one constructed an `XPBDSolver` on the mesh first.

**`XPBDSolver.__init__` was reordering inverted tets in place on the
caller's mesh.** The Kuhn split emits **exactly half** its tets inverted —
4346 of 8688 at resolution 26 — which this project already knew and had
pinned with a test. What was not noticed is that only Tier 1 fixed them, and
it did so by writing to its input.

So Tier 2 of a fresh mesh solved with half its elements inverted, and Tier 2
of a mesh any Tier 1 solver had touched solved on a corrected one. A 24x
difference, no error, no warning, `converged=True` on both. Checking
`mesh.vertices` and the material arrays first showed them untouched, which
nearly closed the investigation — `mesh.tets` was the array I had not
compared.

**Fixed at the source.** `tetrahedralize` now orients at construction via
`orient_positively`, and `XPBDSolver` corrects onto a copy. Measured after:

| | before | after |
|---|---|---|
| inverted tets, fresh mesh | 4346 of 8688 | **0** |
| Tier 2 fresh vs probe-first | 40.2179 / 1.6942 | **1.6942 / 1.6942** |
| `enclosed_volume(surface_faces(...))`, 20mm box | ~0 | **8907.70** |
| `oriented_surface_faces` | re-wound half the faces | **no-op** |
| `cavity_volume` (exact 904.8) | 886.6 | 886.6 |

The surface-integral row is the same bug seen from downstream:
`surface_faces` winds from fixed local orderings, which is outward only for
a positively oriented tet, so half the triangles pointed inward and the
integral cancelled. `oriented_surface_faces` existed only to repair that,
and is now redundant on these meshes — kept for hand-built ones.

**It also improves what the pneumatic work needs.** Tier 2's peak per kPa
across an 8x range now reads 0.03587, 0.03725, 0.03936, 0.04236 — a
**16.8% spread** against Tier 1's 60%.

**What it invalidates, and what survives.** Any Tier 2 result computed
without an `XPBDSolver` touching the mesh first was solved half-inverted.
That includes this session's own `symmetric_split` battery, whose 16–82mm
peaks on a 12mm-tall finger were nonsense — and which I had been about to
interpret as large-deformation nonlinearity. Session 61's fixed-outer shell
numbers (Tier 2 at 0.79–0.82x of the closed form) **stand**, because that
script happened to construct a probe before solving.

**Two tests changed rather than added.** `test_the_mesher_produces_exactly_
half_its_tets_inverted` and `test_unoriented_faces_cancel_instead_of_
summing` pinned the old behaviour faithfully and correctly; they now assert
the corrected state and carry the history in their docstrings. A third test
pins the invariant that made this possible: **a solver must not edit the
mesh it was given.**

**Not done:** the pneumatic battery on Tier 2 has to be re-run now that its
meshes are valid. Nothing is claimed about curl from this session.

1 new test, 2 rewritten; `pytest tests/ -q` **480 passed, 73 deselected**.
Because this changes Tier 2's physics, `test_tier2.py` and
`test_cavity_volume.py` were then run with the solve tier enabled —
**37 passed** in 9m34s. The full solve-tier sweep across every file projects
to hours and was not run; the risk it would add is a mesh-orientation change
reaching a solve test in a file that uses neither tier.


## Session 67 — the finger curls, and it is not proportional

With meshes finally valid, the full curl battery ran on Tier 2. Nine solves,
about two minutes, at resolution 30 with `symmetric_split="z"`.

**Every artifact gate passes.**

| gate | result |
|---|---|
| cavity imbalance | **0.0000%** at every pressure |
| symmetric control (true value exactly 0) | **−1.49887e-11** |
| flip-pair common mode | **exactly 0.0000** at every pressure |
| converged | True everywhere |
| arc fit S/N | 13.01 / 10.94 / 8.14 at 5 / 10 / 20 kPa |

The flip pair is exactly antisymmetric — base and top give identical peaks
and opposite curvatures to every digit — and the control sits at machine
zero. There is no detectable artifact left in this measurement, which is the
first time that has been true in this project.

**And the plateau still fails**, at **0.5562**. `kappa/kPa` runs −1.607e-05,
−1.400e-05, −1.138e-05, −9.047e-06: a 44% fall across an 8x range.

**So the question became whether that is physics or numerics**, and there is
an exact invariance for it. A hyperelastic solid under pressure has one
dimensionless group, `P/E`, so two solves at the same ratio must agree:

| E (Pa) | kPa | P/E | peak mm | kappa |
|---|---|---|---|---|
| 3.0e5 | 10 | 3.333e-02 | 0.4541 | −1.3995e-04 |
| 6.0e5 | 20 | 3.333e-02 | 0.4541 | −1.3995e-04 |
| 1.5e5 | 5 | 3.333e-02 | 0.4541 | −1.3995e-04 |

Identical to every printed digit, and the same at `P/E = 1.333e-01`. A
conditioning or meshing artifact would not survive an 8x change of modulus
untouched. **The nonlinearity is the actuator's.** As the chambers inflate,
the deformation shifts from bending toward ballooning, so the curl
coefficient falls with pressure.

**Which means the plateau gate was conflating two things.** It was built to
catch artifacts — and it has caught three real ones — but a genuinely
nonlinear actuator fails it forever, and reporting that as "NOT MEASURABLE"
calls physics a defect.

`CurlReport.measurable_at_this_load` now separates them. With a **clean
control**, a converged solve and an arc-like fit, a failing plateau reports
`"+X deg sweep AT THIS LOAD ... real but NOT proportional"`. My first version
of that property returned True when no control had been run at all, which
would have let the tool claim "the nonlinearity is the actuator's, not the
solver's" on no evidence whatsoever — caught by an existing test from
session 57 that started taking the new branch. It now requires the control
to have been run *and* passed.

**The measured answer for this finger:** **−0.22, −0.39 and −0.63 degrees**
of sweep at 5, 10 and 20 kPa, flip-pair debiased, on a machine-zero floor.
Not a coefficient — at 40 kPa the arc fit falls to S/N 4.81 and the number
should not be quoted.

That is a real answer to the question Phase 1 opened with, and it is a small
one: this geometry sweeps under a degree at usable pressures where a real
PneuNet sweeps ninety. The tool now says so with every check behind it
rather than guessing.

**Not done:** a geometry that actually sweeps usefully. Everything needed to
evaluate one is now in place and costs two minutes a candidate, which is the
first time that has been true.

3 new tests, 1 rewritten; suite 482 passed, 74 deselected, and the P/E
invariance test passes with the solve tier enabled (36s).


## Session 68 — the cavity selector was deciding which designs existed

The item was to find a geometry that sweeps usefully. The evaluation is now
gated and costs two minutes, so this should have been a design search. It
turned into one about the rig again, for a reason worth recording.

**The screen.** Seven PneuNet geometries, cavity fractions from 33% to 61%,
each swept over resolution for one that both seals the cavity and has an
even cell count through the height so `symmetric_split` can run. No solves —
mesh fitness is free.

**Only one of seven passed.** Including, oddly, the **baseline finger that
had been measured successfully the session before**.

That was the tell. The screen was generating its own cavity selector box
with symmetric padding, and last session's working box was **asymmetric in
z** — 2.5mm below the cavity, 0.5mm above — which no symmetric sweep
reproduces. Widening the screen to sweep padding from 0 to 2mm lifted it to
two of seven, and still failed the baseline.

**So the box was deciding which designs could be evaluated at all**, and it
is an arbitrary parameter a user has to guess. `cavity_imbalance` was built
to catch a badly chosen one; it cannot invent a good one.

**Fixed by taking the cavity from topology.** `cavity_node_indices` returns
the nodes of `cavity_surface_faces` — the boundary shells that are not the
outer one — and a new `Selector("indices", ...)` applies them. The selection
is exactly the cavity wall, so its area vectors cancel by construction:

| | box selector | topological |
|---|---|---|
| evaluable candidates | **2 of 7** | **6 of 7** |
| resolution needed | 28–34 | **20–22** |
| imbalance | 0.0000% | **0.000000%** at every resolution |

Cheaper as well as more permissive, because the seal no longer has to be
bought with refinement.

**Then the obvious worry, checked rather than waved away.** A topological
selector seals whatever cavity the mesh contains — including one the mesh
has partly swallowed, which would read a perfect 0% while the chambers had
quietly closed up. So the meshed cavity volume was measured against the
design's: **1.08x at resolution 14** (1428 tets) and **1.01x at 16**. The
chambers survive even a very coarse mesh on this geometry, so removing the
box has not hidden a collapse behind a clean number.

**Index selections carry their node count** and raise if handed a different
mesh. Indices are only meaningful against the mesh they came from, and
silently selecting the wrong nodes is precisely the class of failure this
log is full of.

**Not done:** the design search itself. Six candidates are now evaluable at
about two minutes each and **none has been solved** — the screen established
only that they *can* be. Nothing is claimed here about which geometry
sweeps further. `"long"` (72mm, 7 chambers) still finds no even-z resolution
in the range swept, and is recorded rather than chased.

3 new tests; suite 484 passed, 74 deselected.


## Session 69 — the search found a factor of three it cannot rank

Six candidates were evaluable and none had been solved. This solved them.

**The search.** Tier 2 at 20 kPa, topological cavity selector,
`symmetric_split`, every gate read rather than assumed:

| candidate | vol/design | S/N | sweep | verdict |
|---|---|---|---|---|
| baseline | 0.82 | 9.69 | −0.46° | passes |
| tall cavity | 1.04 | **6.00** | −1.29° | **refused: S/N** |
| thin wall | 0.95 | 12.67 | −1.40° | passes |
| many chambers | 1.07 | 17.23 | −1.23° | passes |
| long+tall | **0.75** | 13.40 | −0.92° | **refused: cavity volume** |
| deep base | 1.12 | 19.67 | −1.90° | passes |

Two were refused by gates built in earlier sessions. `long+tall` is the one
worth noting: sealed to **0.000000%** while its meshed cavity held only
**75%** of the design volume — the mesh had closed a quarter of the chambers
and the seal check could not see it, which is exactly the blind spot flagged
when the topological selector replaced the box last session. The volume
check was added for that and caught it on the first real use.

**Then the ranking was tested against a second discretisation.** The
baseline had already read −0.46 here and −0.63 last session on a different
mesh — a 27% shift from discretisation alone — so a 36% gap between
candidates needed checking before it meant anything.

| candidate | sweeps | spread |
|---|---|---|
| thin wall | −1.40, −1.47 | **5%** |
| many chambers | −1.23, −1.12 | **9%** |
| deep base | −1.90, −1.53 | **21%** |

**The apparent winner is the least reproducible candidate.** At the coarse
resolution deep base led thin wall by 36%; at the finer one they read −1.53
and −1.47 — a **4% gap against deep base's own 21% spread**. The ranking
between them is discretisation noise, and the first version of this session's
conclusion had deep base as the winner.

**What survives:** every improved design beats the baseline by **140–300%**,
far outside any spread measured. The search found a real factor of three and
cannot say which of its three leaders is best.

**Written into the code:** `discretisation_spread` — the analogue of
`plateau_spread` for meshes rather than loads, returning `inf` on a sign
change — `MAX_DESIGN_SPREAD = 0.15`, and `designs_are_distinguishable`,
which refuses to order two designs whose gap is inside the noise.

**And Phase 1's question still answers no.** The best geometry here sweeps
**1.5–1.9 degrees at 20 kPa** where a useful PneuNet sweeps ninety. Every
candidate is a variation on one library part, and a shortfall of two orders
of magnitude will not close by tuning wall thicknesses. That is a result
about the part, not the tool: the tool now measures it with every check
behind it and refuses the two candidates it could not measure.

**Not done:** a fundamentally different actuator — series-bellows, fibre
reinforcement, or a much thinner extensible layer than this library part can
express. Recorded in ROADMAP rather than attempted.

2 new tests; suite 486 passed, 74 deselected.


## Session 70 — the bellows meets the same wall, literally

The open item was a fundamentally different actuator: series-bellows, fibre
reinforcement, or a thinner extensible layer than the PneuNet part can
express. `library.bellows` already existed, and its docstring made a
physical claim that had never been measured — that grooves "make a bellows
extend far more readily than it bulges".

**First attempt found nothing at all.** A bellows hollowed to a 3.5mm bore
in a 6mm tube gave **zero cavity nodes at every resolution**, while a plain
tube of the same bore sealed at 0.99–1.08 of design volume. The groove root
sat at `radius - groove_radius` = 4.5mm against a 3.5mm bore — a **1.0mm
wall** the grid punches straight through, venting the chamber. Re-proportioning
to an 8mm tube (3.0mm root) sealed properly.

**Then the claim, measured.** 20 kPa on Tier 2, topological cavity selector,
axial extension over peak radial bulge:

| groove_radius | 1.0 | 1.5 | 2.5 | 3.5 | 4.0 |
|---|---|---|---|---|---|
| root wall | 3.5mm | 3.0mm | 2.0mm | 1.0mm | 0.5mm |
| **extension/bulge** | 0.46 | 0.52 | **0.64** | — | — |

The claim is **directionally right and quantitatively false**. The effect is
real and monotonic — thinning the root from 3.5mm to 2.0mm takes the ratio
from 0.46 to 0.64 — and it never reaches parity. A plain tube of the same
wall measures **0.43**, so a shallow bellows is barely distinguishable from
no bellows at all: 0.52 against 0.43 is a 17% gap against its own 14%
discretisation spread, marginal by the rule added last session. **Both
shapes bulge about twice as much as they extend**, which is the opposite of
what the docstring promised.

**The dashes are the finding.** A real bellows works because its groove
nearly severs the wall. At a 1.0mm root the grid punches through, the cavity
vents, and `cavity_node_indices` returns nothing. *The regime where the
mechanism becomes useful is the regime this mesher cannot represent.*

That is the same wall-resolution limit that capped the PneuNet, that made
sealing and sliver-freedom irreconcilable, and that refinement cannot fix
because refining a staircase adds corners. Four ceilings in this log now
have one named cause rather than four.

**Written into the code:** `bellows` refuses a `groove_radius` reaching the
axis — it would sever the tube into rings, and only `count` was validated
before — and the docstring carries the measured table in place of the claim.
A test pins the meshability half, which needs no solve and so cannot rot.

**Not done:** a mesher that resolves a thin wall. `conforming_tetmesh`
exists here and Tier 2 already accepts conforming meshes; whether one seals
a deeply grooved bellows is untested, and is the obvious next probe.
Recorded in ROADMAP.

2 new tests; suite 487 passed, 75 deselected.


## Session 71 — the ceiling is a meshing limit, and it lifts

The open probe was whether a conforming mesh seals a wall the background
grid cannot. It does.

**The measurement.** The bellows whose 1.0mm groove root the grid punches
straight through, so that `cavity_node_indices` returns nothing:

| mesher | root wall | tets | cavity nodes | vol/design |
|---|---|---|---|---|
| grid, res 22 | 1.0mm | 3476 | **0** | **0.00** |
| conforming, sr 40 | 1.0mm | 31895 | 5172 | **0.99** |
| conforming, sr 64 | 1.0mm | 213388 | 94051 | **1.00** |

So the single cause named last session behind every pneumatic ceiling — the
stair-stepped grid's inability to resolve a thin wall — is a **Tier 1
meshing limit rather than a physical one**, and Tier 2 already accepts
conforming meshes. This is the first route out of the pneumatic dead end
that has been demonstrated instead of proposed.

**`conforming_tetmesh` is brittle about which resolutions it accepts.** The
same part meshes at `surface_resolution` 40 and 64 and raises
`RuntimeError: The input surface mesh contain self-intersections` at 48 and
72. The first attempt this session died on that and looked like a hard
failure; it is not, and a caller should treat it as "try another
resolution".

**Then a second degeneracy, found by chasing a crash.** The follow-up solve
died with `zero-size array to reduction` — the code selecting outer-surface
nodes at `r > 6.5` matched nothing on a tube of radius 8. That was not a
bug in the selection.

A groove of minor radius `g` spans `2g` axially, so once that exceeds the
spacing `length/count` adjacent grooves overlap into one continuous cut.
Measured on a 30mm tube of radius 8 with 5 grooves (6mm spacing), the
largest outer radius still present anywhere:

| groove_radius | 1.0 | 1.5 | 2.5 | 3.0 | 3.5 | 4.0 |
|---|---|---|---|---|---|---|
| 2 x radius | 2.0 | 3.0 | 5.0 | 6.0 | 7.0 | 8.0 |
| outer radius | 7.99 | 7.99 | **7.99** | 7.57 | **6.14** | **5.30** |

Past the limit the part is a plain thin tube, not a bellows. **Last
session's `groove_radius` 3.5 and 4.0 rows were past it**, so their failure
was attributed wholly to the mesher when they were also a degenerate shape.
The docstring table and ROADMAP now say so, and `bellows` refuses a merging
groove with the measured collapse in the message.

The blend erodes the peaks slightly before the hard limit bites — 7.57mm
where `2*groove_radius` exactly equals the spacing — so the guard fires at
`>=` rather than pretending the transition is sharp.

**Not done:** the mechanism has not been re-measured on a conforming mesh at
a legal groove depth. Extension over bulge topped out at 0.64 on the grid
and never reached parity; whether a conforming mesh just under the merge
limit clears it is the open question, and it is now askable rather than
blocked.

2 new tests, 1 rewritten; suite 488 passed, 75 deselected.


## Session 72 — the mesh seals, and then the solve gives up

The open question was whether the bellows mechanism clears extension/bulge
parity once a mesh can resolve a deep groove. It cannot be answered yet, and
the reason is a correction to last session.

**The measurement that had to be thrown away.** Grooves spaced 10mm apart
(count 3) stay legal under the merge rule out to a groove radius of 4.9,
and the bore leaves material to 4.5, so roots down to **0.5mm** are
reachable — far past anything the grid could hold. Four conforming meshes,
four Tier 2 solves, a full table of extension/bulge numbers, and **every row
`converged=False`**. Nothing is claimed from them.

Reading the flag is the only reason that table did not become this
session's result. It looked entirely plausible: ratios of 0.28, 0.50, 0.44,
0.55, monotone-ish, cavity volumes all 0.99–1.00.

**It is not an iteration budget.** The solve stops at **60 iterations
whether `max_iterations` is 400 or 2000**, at a residual force norm of
**11.76 N** — against ~1e-07 on a grid mesh of the same part. The optimiser
is giving up, not running out.

**The cause is element quality, in the tail rather than the average:**

| mesh | tets | min q | 1st pct | median | q < 0.01 |
|---|---|---|---|---|---|
| grid | 4808 | 0.6568 | 0.6568 | 0.6568 | **0** |
| conforming | 48418 | **9.0e-04** | 0.0344 | 0.6059 | **141** |

tetgen's *median* element is as good as the grid's. Its worst 141 are
near-degenerate, and those are what stall the minimisation. tetgen bounds
the radius-edge ratio, which provably does not exclude slivers — a known
limitation of Delaunay refinement, not a setting I missed.

**A claim of my own, corrected mid-session.** I wrote that a Kuhn split
gives *identically shaped* elements, having seen min, 1st percentile and
median all print as 0.6568. The test asserting equality failed: the true
range is **0.6568 to 0.6582**, a 0.21% spread from cells that are not
exactly cubic. Four printed figures hid it. Corrected in the constant's
docstring, the mesher's comment and the test, which now asserts the measured
spread.

**So the ceiling has two halves and only one lifts.** A conforming mesh
seals a groove root the grid vents, at 0.99–1.00 of design volume — that
half is real and stands. The resulting mesh cannot yet be solved. Last
session's "Tier 2 already accepts conforming meshes" was true and
misleading; it accepts them and then stalls.

**Written into the code:** `tetmesh.tet_quality`, anchored on a closed form
first — a regular tetrahedron measures **1.0000**, a flattened one 1.8e-04 —
`MIN_TET_QUALITY = 0.01`, and a warning from `conforming_tetmesh` giving the
sliver count and worst quality **at mesh time**, before an expensive solve,
and naming `Tier2Result.converged`.

**Not done:** a sliver-free conforming mesh. tetgen's mesh-improvement pass
is not exposed here, and neither is Tier 2's choice of minimiser — a
trust-region method may cope where the current one gives up. The bellows
mechanism cannot be measured deep until one of those lands.

3 new tests; suite 489 passed, 76 deselected, and `test_tier2.py` 31 passed
with the solve tier enabled (10m17s).


## Session 73 — the slivers are the surface's, and tetgen cannot touch them

Last session left two candidate repairs for the stall: tetgen's
mesh-improvement pass, or a different minimiser in Tier 2. Both were aimed
at the wrong layer, and measuring first is what showed that.

**tetgen's optimiser is exposed and barely helps.** `opt_iterations` and
`optmaxdihedral` are now parameters of `conforming_tetmesh`. Swept from
(3, 177) to (50, 150) on the grooved bellows:

| opt_iterations / optmaxdihedral | 3/177 | 10/177 | 10/165 | 30/160 | 50/150 |
|---|---|---|---|---|---|
| elements below 0.01 | 141 | 141 | 116 | 116 | 116 |
| **worst quality** | **9.01e-04** | **9.01e-04** | **9.01e-04** | **9.01e-04** | **9.01e-04** |

The worst element is **identical to three significant figures in every
configuration**, which is the tell: it is not being attacked at all.

**Because it cannot be.** The 141 worst elements average **3.33 of 4** nodes
on the boundary against 2.14 for the mesh as a whole, and 56 have all four.
A surface vertex defines the geometry; tetgen conforms to it rather than
moving it.

**And the surface it conforms to is itself slivered:**

| boundary | triangles | min | 1st pct | median | < 0.05 |
|---|---|---|---|---|---|
| marching cubes + tetgen | 18466 | **7.0e-03** | 0.0717 | 0.8152 | **117** |
| background grid | 3404 | **0.8150** | 0.8146 | 0.8660 | **0** |

117 bad triangles in, 141 bad tets out. The grid's boundary is stair steps,
so every triangle is half a square and none is degenerate — **the property
that makes it useless for thin walls is the same one that makes its elements
uniformly well shaped.** That symmetry is worth noticing: the two meshers
fail at opposite ends of the same trade.

**So the fault is in the surface mesh**, not the volume mesher and not the
solver. Both repairs proposed last session would have been wasted work, and
the minimiser one would have taken a while to disprove.

**Written into the code:** `tetmesh.triangle_quality`, anchored on a closed
form first — an equilateral triangle measures **1.0** exactly, a sliver
7e-04 — `opt_iterations` and `optmaxdihedral` exposed with their measured
ineffectiveness recorded in the warning, and the sliver warning now names
the surface as the origin, with its own triangle count, when that is where
the fault lies.

**Not done:** a surface mesher that does not emit slivers. Marching cubes
plus decimation is what produces them; remeshing the surface, or decimating
against a quality bound rather than a triangle budget, is the real repair.
The bellows mechanism still cannot be measured at a deep groove until it
lands, and nothing is claimed about it.

3 new tests; suite **490 passed, 77 deselected**, and `test_tier2.py`
**33 passed** with the solve tier enabled (10m12s) — run because exposing
tetgen's optimiser changes what the mesher emits.


## Session 74 — the suspect was innocent, and the stall is fixed

The named repair was a surface mesher that does not emit slivers, with
quadric decimation as the obvious culprit: it minimises geometric error with
no quality bound, so of course it would make slivers.

**It is the opposite.** Measured on the grooved bellows, triangle quality at
each stage:

| stage | faces | min | 1st pct | median | < 0.05 |
|---|---|---|---|---|---|
| marching cubes (raw) | 20168 | 1.5e-02 | 0.0361 | 0.8145 | **282** |
| decimated to 4800 | 4800 | 1.7e-02 | 0.0682 | 0.7674 | 17 |
| decimated to 3000 | 3000 | 2.1e-02 | 0.0702 | 0.7848 | 7 |
| decimated to 1200 | 1200 | 5.2e-02 | 0.0768 | 0.7398 | **0** |

**Marching cubes** emits them — the classic artefact where the isosurface
grazes a grid vertex — and decimation removes them monotonically, staying
watertight throughout. Had I "fixed" decimation I would have made it worse.

**So the lever is `target_elements`, and it fixes the stall:**

| target_elements | tets | surf < 0.05 | vol/design | converged | residual |
|---|---|---|---|---|---|
| 8000 | 48418 | 117 | 1.00 | **False** | 1.18e+01 |
| 3000 | 12989 | 25 | 0.99 | **True** | 5.32e-07 |
| 1500 | 7127 | 7 | 0.99 | **True** | 6.18e-07 |
| 800 | 3840 | — | — | cavity vented |

From a residual of 12 N to 5e-07, the same order Tier 2 reaches on grid
meshes, with the cavity still sealed at 0.99 of design. There is a floor at
800 where the cavity vents, so the usable window here is roughly 1500–3000.

The bulk sliver count barely moves across that (141 → 53 → 50) while the
*surface* count tracks convergence (117 → 25 → 7) — consistent with the
boundary being where they are pinned, which is what last session measured.

**Then converging turned out not to be agreeing.** Two converged meshes, one
part, one pressure:

| | 7127 tets | 12989 tets | spread |
|---|---|---|---|
| tip extension (mean over the end face) | 1.6130 | 1.5395 | **4.6%** |
| `max_displacement` (one node) | 4.4378 | 1.8079 | **59.3%** |

The averaged quantity is mesh-convergent and the global peak is not. That is
the lesson of sessions 62–64 arriving again on a different tier and a
different mesher, which is the strongest form it has taken: it is not a
Tier 1 quirk, it is what a maximum over nodes does.

**Written into the code:** the sliver warning now names `target_elements` as
the lever with these numbers. It previously advised changing
`surface_resolution` — advice I wrote last session and had never tested, and
which the decimation measurement shows was pointing at the wrong knob.

**Not established:** whether the fix is the cleaner surface or simply the
smaller mesh. Decimating harder changes both, and the run that separates
them — varying `surface_resolution` at a fixed large budget — did not finish
in the time available. Recorded rather than guessed.

1 new test; suite **491 passed, 77 deselected**, and `test_tier2.py`
**34 passed** with the solve tier enabled (10m07s).


## Session 75 — the question had no experiment, and a solve that did nothing

The open question was whether decimating harder fixed the Tier 2 stall
because the surface got cleaner or because the mesh got smaller.

**It has no experiment.** Holding `target_elements` at 3000 and varying
`surface_resolution`:

| sr | tets | surf < 0.05 | tet < 0.01 | converged | residual | tip ext |
|---|---|---|---|---|---|---|
| 40 | 12989 | 25 | 53 | True | 5.32e-07 | 1.5395 |
| 56 | 17159 | 26 | 54 | True | 7.18e-07 | 1.5147 |
| 72 | 25292 | 30 | 89 | **False** | **1.81e+01** | 0.0505 |

Surface slivers, tet slivers and element count rise together and split the
stall at the same place. `target_elements` reaches tetgen only through
decimation and cannot overrule its refinement, so surface fineness drives
all three and no knob moves one without the others. The honest answer is
that the causes are not separable with what the tool exposes — not that one
of them won.

**What the sweep does establish is convergence.** `sr` 40 and 56 are
different surfaces and different meshes; their tip extensions agree to
**1.6%** (1.5395 against 1.5147). That is mesh convergence on an averaged
quantity, and it is the thing that had been missing from every conforming
result so far.

**And it turned up a solve that did nothing.** At `surface_resolution=32`
the run reported `converged=False` with a residual of **4.8e-09** — far
*better* than the converged rows — and a tip extension of **−0.0000**.

The mesh had lost the chamber. `cavity_node_indices` returned **4 nodes
enclosing 5.5e-09 mm^3** against a design volume of 924, and my script's
`len(indices) == 0` vent check waved it through because four is not zero. So
the pressure load was a no-op, the part never moved, and the optimiser
truthfully reported that the rest state was already equilibrium.

That is a new shape of the project's usual failure: not a plausible wrong
number, but a *clean* number from a solve with nothing in it. The tiny
residual is what makes it dangerous — it looks better than the good rows.

Worth noting what did catch it: the cavity-volume check added in session 69,
which I had not applied in this session's script. The guard existed and I
did not use it, so it is now inside `cavity_node_indices` where it cannot be
skipped.

**Written into the code:** `MIN_CAVITY_VOLUME_FRACTION = 1e-4` and a warning
from `cavity_node_indices` when the cavity encloses a negligible share of
the part, telling the caller to check `cavity_volume` against the designed
volume rather than checking that the selection is non-empty.

**Not done:** the bellows mechanism at a deep groove. It is now measurable —
`surface_resolution` 40 or 56 at `target_elements` 3000 converges, seals to
0.99 of design, and agrees across two meshes — and it has not been measured.
Nothing is claimed about extension over bulge.

3 new tests; suite **492 passed, 78 deselected**, and `test_tier2.py` plus
`test_cavity_volume.py` **47 passed** with the solve tier enabled (10m39s).


## Session 76 — the bellows works, and my denominator did not

Four sessions of mesher and solver work were to make one measurement
possible. It is now possible, and it says the mechanism is real.

**Conforming mesh, `target_elements=3000`, Tier 2, 20 kPa, `count=3` so
grooves stay legal to 4.9. Mean axial extension of the free end:**

| part | plain tube | gr=3.0 | gr=4.0 |
|---|---|---|---|
| root wall | 4.5mm | 1.5mm | **0.5mm** |
| extension (mean) | 0.1153 | 0.4495 | **1.5395** |

**A deeply grooved bellows extends 13x a plain tube of the same wall.** The
number survives its checks: two different surface meshes give 1.5395 and
1.5147, a **1.6%** spread, and halving the pressure gives 0.7020, a factor
of 2.19 for 2x load. `gr=2.0` was dropped because it did not converge.

**And the ratio the whole exercise was aimed at is still not quotable**,
because of a metric I wrote rather than the physics:

| quantity | sr 40 | sr 56 | spread |
|---|---|---|---|
| extension (mean) | 1.5395 | 1.5147 | **1.6%** |
| bulge (mean) | 0.2696 | 0.1341 | **67.1%** |
| ratio | 5.71 | 11.29 | **65.6%** |

The ratio tracks the bad half almost exactly. Bulge picked outer-surface
nodes with `radius > radius.max() - 1.0` — a **max-based threshold**. A
different mesh has a different realised maximum and puts a different
population in the shell, so the mean over it is not comparable between
meshes.

That is a *third* distinct version of this project's recurring metric
failure, and worth separating from the other two. Taking a maximum reads one
node (sessions 62–64). Averaging over a fixed region is sound. Averaging
over a region **whose boundary is defined by a maximum** looks like the
second and behaves like the first — and only a second mesh reveals it.

I fixed the numerator this session, having learned that lesson, and shipped
the same mistake in the denominator.

So earlier sessions' "both shapes bulge about twice as much as they extend"
rested on a bulge that moves 67% with the mesh. The corrected picture is
that **extension is the measurable half**, and on extension the bellows
claim holds by an order of magnitude.

**Written into the code:** `curvature.ratio_is_trustworthy` checks
`discretisation_spread` on *both* components rather than on the ratio, since
a ratio is no better than its worst half and checking the ratio alone hides
which half that is. The measured deep-groove extension table now heads the
`bellows` docstring, with the ratio caveat beside it.

**Not done:** a mesh-stable bulge metric. Selecting the groove peaks by a
criterion the mesh cannot move — the analytic radius rather than the
realised maximum — is the obvious repair and is untried. Nothing is claimed
about extension over bulge.

1 new test; suite 493 passed, 78 deselected.


## Session 77 — the obvious repair was wrong, and the real cause is the wall

Last session I diagnosed a 67% mesh spread in the bulge metric as a bad node
selection — outer-surface nodes picked by `radius > radius.max() - 1.0`, a
max-based threshold — and left the fix as the obvious next step. It was the
third instance of this project's recurring metric failure, so it fitted the
pattern, and the pattern is why I stopped looking.

**The repair does nothing.** Reselecting the same nodes by the *design*
radius, a number no mesh can move, on the same gr=4.0 bellows:

| selection | sr 40 | sr 56 | spread |
|---|---|---|---|
| `radius > radius.max() - 1.0` | 0.2696 | 0.1341 | 67.1% |
| `radius > R - 1.0` | 0.2685 | 0.1344 | **66.6%** |

Half a percent. The reason is visible once measured rather than assumed: the
two realised maxima are 8.0570 and 8.0616, and the shells hold 931 vs 1816
nodes on meshes of 12989 vs 17159 tets — proportionally the same population.
The threshold was never what varied between the meshes.

**What does vary is the wall.** Extension is integrated along the whole
tube; bulge is local deformation at the thinnest feature. Holding the mesh
resolutions fixed and varying only the groove root:

| root wall | extension spread | bulge spread |
|---|---|---|
| 1.5 mm (gr=3.0) | 4.3% | **23.2%** |
| 0.5 mm (gr=4.0) | 1.6% | **66.6%** |

Extension is converged at both roots and slightly *better* at the thinner
one. Bulge fails at both and nearly triples as the root thins by 3×. That is
an under-resolution signature, not a selection artifact — the metric was
reporting the mesh's opinion of a 0.5mm feature, faithfully.

So there is no metric fix, and the "obvious repair" I left in the ROADMAP
would have been a session spent confirming a number that had not moved. What
would actually be needed is a mesh fine enough to converge a *local*
quantity, which is finer than the one that converges an integrated one — the
two halves of a ratio can need different meshes, and a single "is this mesh
converged" verdict does not exist.

**Written into the code:** the false cause is gone from
`ratio_is_trustworthy`'s docstring, the `bellows` docstring and the ROADMAP,
replaced by the measured table in each. `ratio_is_trustworthy` itself is
unchanged: it was right for the wrong reason, and checking each half
separately against `MAX_DESIGN_SPREAD` is precisely what this measurement
says is required.

**Not done:** a converged bulge at a 0.5mm root. It needs mesh refinement
past what was budgeted here, not a better metric. Nothing is claimed about
extension over bulge; the 13× extension result from session 76 stands
unaffected, since extension was the converged half all along.

1 new test; suite 494 passed, 78 deselected.


## Session 78 — the bellows bends, and my first read of it was all stalled solves

Phase 1's blocked item was the curl. Session 76 measured the geometry that
works — a 0.5mm groove root extends 13x a plain tube — but symmetrically, so
it only lengthens. Filling the grooves on one side with a spine should make
it bend, and it does.

**The geometry was verified before any solve**, from the field alone: the
spined part carries a 4.50mm wall on +x and a 0.48mm groove root on -x, while
the symmetric control is 0.48/0.48 on both sides and so has no bending cause
at all. That is what makes it a control.

**THE RESULT.** Bending read as differential tip extension — mean `u_z` over
each side of the tip, differenced, over the lever arm — because extension is
the quantity session 76 showed converges. Tier 2, conforming mesh, 20 kPa:

| check | result | |
|---|---|---|
| magnitude | **+6.124 deg** over a 30mm tube | sr56, converged |
| mirror | +6.124 against -5.292 | matched sr56, spread 13.6% |
| mesh | -5.620 (sr40) against -5.292 (sr56) | spread 6.0% |
| control | +0.036 (sr40), -0.261 (sr56) | leak 0.64% and 4.26% |
| load | `0.5326 * p ** 0.832`, 1-20 kPa | worst residual 5.4% |

**AND MY FIRST READ OF IT WAS WORTHLESS.** Run 1 reported the obvious metric,
tip mean lateral displacement, as plainly dead: 92.5% mesh spread, a control
reading 367% of the signal. Every one of those figures compared a row whose
solve had **stalled** against one that converged. I printed the `converged`
flag into the table and did not read it — the same trap session 72 caught,
where reading the flag was the only thing that stopped a full table of
numbers becoming that session's result.

What makes it worth a guard rather than a note is what the stalled rows did
to the acceptance tests:

| solves | 20 kPa | 10 kPa | plateau_spread | load_independent |
|---|---|---|---|---|
| stalled | 3.081 | 1.540 | **0.032%** | **+0.000** |
| converged | 6.124 | 3.700 | 18.870% | +0.208 |

The worthless pair scores near-perfect on **both** load gates at once, and the
real pair fails both. Proportionality is a property of how the load enters the
equations, not of whether they were solved: a stalled minimisation stops in
the same place at both loads and its residue scales like anything else. That
is a smooth, plausible, confidently wrong number of exactly the kind this
project keeps producing, and it arrived wearing the badge of the project's own
favourite check.

**THE METRIC COMPARISON, REDONE ON CONVERGED ROWS, IS A CLOSE-RUN THING:**

| check | tip lateral | differential | better |
|---|---|---|---|
| mesh spread | 1.9% | 6.0% | lateral |
| mirror | 6.6% | 13.6% | lateral |
| control leak, sr40 | **30.0%** | 0.64% | differential |
| control leak, sr56 | 2.0% | 4.26% | lateral |
| load_independent | **+0.340** | +0.152 | differential |

The lateral metric wins three rows of five and passes its control outright on
sr56. **A single control run would have shipped it.** What condemns it is that
its floor is not stable — the leak moves 15x between two valid resolutions
against the differential metric's 6.7x. The mirror test ranks the two
backwards, because a mesh-driven sideways drift reverses when the part does
exactly as real bending would, which is the same reason `_straightened` had to
exist for the rest-shape wiggle.

**THE RESPONSE IS SUB-LINEAR, AND THAT IS PHYSICS.** `plateau_spread` fails at
48.1% while `load_independent_fraction` passes at 0.075, and both are right.
The low-pressure end is the only place the two explanations differ: an offset
model (`0.2921 p + 0.4704`) predicts 0.763 deg at 1 kPa where **0.508** was
measured, and halving 2 kPa to 1 kPa dropped the response by **1.91**, where
that offset allows at most 1.38 and a power law predicts 1.78. So a failed
plateau does not imply an artifact — this project has been reading it that way
— and the actuator simply stiffens as it bends.

**Written into the code:** `curvature.converged_only`, filtering a load sweep
and warning by name for each dropped load; `control_leak` and
`clears_control`, applying the existing `MIN_FLOOR_RATIO` to any directional
response; and `load_exponent`, returning a `PowerLaw` that separates
sub-linear physics from a load-independent artifact and refuses two points,
which fit any exponent exactly.

**Where the gripper question stands.** Curvature is the length-independent
figure: **0.204 deg/mm** at 20 kPa against the grid finger's 0.0875 deg/mm at
40 kPa, and extrapolating this actuator to 40 kPa on its own exponent gives
0.387 deg/mm — about **4.4x** the finger. Real, and still about an order of
magnitude short: a 90 deg sweep at that curvature needs ~230mm of actuator.

**Not done:** `surface_resolution` 40 and 64 both stall on the spined part, so
the mesh check rests on the mirrored part, which converged at both 40 and 56.
The exponent is measured on one geometry and nothing is claimed about how it
varies. No sweep of spine angle, groove count or depth has been run.

4 new tests; suite 498 passed, 78 deselected.


## Session 79 — the best spine is the widest one that will mesh, and that is not a design answer

1.18 left the asymmetric bellows unswept. The spine is `intersect(tube, x > s)`,
so `s` maps to a spine arc of `2*acos(s/R)`, checked from the field alone
before any solve: 158/136/112/83/52 deg predicted against 150/130/110/80/50
measured at 5 deg angular sampling.

**Five designs at 20 kPa, sr56, two of them stalled and excluded:**

| spine arc | ext +x (spine) | ext -x (grooved) | contrast | bend | control leak |
|---|---|---|---|---|---|
| 158 deg | — | — | — | *stalled* | — |
| 136 deg | 0.2929 | 1.2651 | **4.3x** | **6.124 deg** | 4.26% |
| 112 deg | 0.3421 | 1.2511 | 3.7x | 5.132 deg | 5.08% |
| 83 deg | — | — | — | *stalled* | — |
| 52 deg | 1.0261 | 1.4057 | 1.37x | 2.110 deg | 12.35% |

All three converged designs are pairwise distinguishable against the 15%
design spread, so the ordering is real. The bend rises monotonically with
spine arc across the whole measurable range, and the mechanism shows in the
raw extensions rather than only in the derived angle: as the spine narrows it
stops being stiff, its own extension going 0.29 -> 1.03, the contrast
collapsing from 4.3x to 1.37x, and the control leak climbing to 12.35% against
its 12.5% bound as the part approaches the symmetric bellows it came from.

**The optimum was not found, and the script said so rather than letting me
report it.** Bending has to return to zero at both ends of the range — a spine
wrapping the whole tube grooves nothing — so a maximum exists above 136 deg.
The 158 deg design is exactly the one that stalled. The best measured design
is simply the widest that will solve, which is a mesher limit wearing a design
answer's clothes.

**FOUR STALL PREDICTORS, ALL REFUTED.** Holding `surface_resolution` fixed and
varying the design separates statistics that had only ever been moved
together. Eleven meshes with `converged` known — the five above and six from
1.18 — and every candidate has a direct counter-example:

| predictor | counter-example |
|---|---|
| total slivers (`q < 0.01`) | 123 converged, 85 stalled |
| deep slivers (`q < 1e-03`) | 18 converged, 4 stalled |
| element count | 26431 conv, 33488 stall, 35897 conv |
| worst boundary triangle | 4.06e-03 conv, 4.43e-03 stalled |

The fourth is the one worth recording properly. Worst boundary triangle
separated the five sweep designs **perfectly** at a 5e-03 threshold — the two
stalls were the two worst, with a clear gap. With five points and two stalls
the chance of a spurious perfect split is 1 in 10, which is not small, so it
was tested against the six held-out meshes from 1.18 instead of believed. It
scored **4/6** — exactly what predicting "converged" for everything scores,
because two converged meshes sit at 4.06e-03 and 4.75e-03, below a stalled one
at 4.78e-03. Fitted noise, caught by the only thing that catches it.

Session 72 established the sliver/stall link by sweeping `surface_resolution`,
which moves sliver count, element count and surface fineness together. That
experiment does support the **within-part lever** — one part remeshed at
`target_elements` 8000 stalled where 3000 and 1500 converged — and does not
support reading any of these counts as a verdict on a given mesh.

**Written into the code:** `conforming_tetmesh`'s sliver warning now states
that the count is not a prediction and must not be used as a go/no-go gate,
carries the four counter-examples, and separates the supported within-part
lever from the unsupported cross-design inference. The warning already said to
read `Tier2Result.converged`; what it implied about *why* was wider than the
evidence.

**Not done:** nothing predicts the stall, so every design sweep still pays a
full solve per candidate to find out that a candidate cannot be measured — two
of five here, at ~150s each for the ones that work. The two stalled spine
widths are unmeasured, and one of them is where the optimum is expected.

1 new test; suite 499 passed, 78 deselected.


## Session 80 — the un-stall lever fails, and it reversed last session's ranking on the way

1.19 left the wide-spine optimum unmeasurable: the designs where the maximum
is expected all stall. The one un-stall lever with controlled evidence behind
it is `target_elements` — session 76 remeshed a single part and found 8000
stalled where 3000 and 1500 converged — so the sweep was repeated at te=1500
with the two already-measured designs kept in as an overlap check, because a
mesh setting that changes cannot be assumed to leave the answer alone.

**THE LEVER DOES NOT UN-STALL ANYTHING HERE.** All three wide designs stall at
te=1500 as well: 202 deg at 31133 tets, 180 deg at 27236, 158 deg at 24379.
Session 76 found te=800 vents the cavity, so the lever is exhausted between
those two settings. The reason it barely helped is visible in the counts —
`target_elements` targets the *decimated surface*, and tetgen refines from
that surface afterwards, so the element count moved far less than the setting
did.

**AND THE LEVER IS NOT FREE, WHICH IS THE PART THAT MATTERS.** The overlap
check was the point of including the two known designs:

| design | te=3000 | te=1500 | spread |
|---|---|---|---|
| 136 deg arc | 6.124 | 5.142 | **17.4%** |
| 112 deg arc | 5.132 | 5.438 | 5.8% |

One design moves 17.4% on `target_elements` alone. `MAX_DESIGN_SPREAD` is 15%,
and it was calibrated across mesh *resolutions* — this lever was never in it.

**SO LAST SESSION'S RANKING IS FALSIFIED, BY MY OWN OVERLAP CHECK:**

| target_elements | 136 deg | 112 deg | verdict |
|---|---|---|---|
| 3000 | 6.124 | 5.132 | distinguishable — *and I reported it* |
| 1500 | 5.142 | 5.438 | not distinguishable, and reversed |

Session 79 said the bend rises monotonically with spine arc and that all three
converged designs were pairwise distinguishable. The 136-versus-112 half of
that does not survive: the order reverses when a setting I had not swept
changes, and the 16.2% gap I called a design effect is the same size as what
`target_elements` does to a single design by itself. The 112-versus-52 gap
(58.9%) is untouched and stands, as does the fall toward the symmetric control
as the spine vanishes.

This is the third time the project has been caught by a spread that bounded
the wrong thing. `MAX_DESIGN_SPREAD` exists because ranking four PneuNets on
one resolution invented an order; the same constant then got used across a
lever it was never measured on.

**A second thing I overstated last session.** I wrote that the extension
contrast collapsing 4.3x -> 1.37x showed the spine "stops being stiff". The
`+x` tip set is the geometric region `x > 2`, so at a 52 deg spine arc most of
that set is grooved material rather than spine. The 0.29 -> 1.03 rise mixes a
less-supported spine with a changed set composition and I did not separate
them. The bend number itself is unaffected — the node sets are geometric and
identical across designs — but the mechanism gloss was looser than the data.

**Written into the code:** `MAX_DESIGN_SPREAD` now records that it was
calibrated on resolution alone and carries the `target_elements` table;
`designs_are_distinguishable` carries the worked reversal and says the
`spread` argument must bound every discretisation choice the comparison spans,
not merely the one that was swept.

**Not done:** the wide-spine optimum remains unmeasurable, and no lever is
left to try. Separating spine stiffness from tip-set composition needs fixed
angular sectors that are spine in every design, and was not run.

1 new test; suite 500 passed, 78 deselected.


## Session 81 — the stall was the minimiser after all, and session 73 said it wasn't

The groove-depth sweep was the pick: 1.18 listed spine angle, groove count and
depth as unswept, 1.19 did spine angle and found under 3x, and session 76's
symmetric extension numbers (0.4495 at gr=3.0 against 1.5395 at gr=4.0)
suggested depth was much stronger. Root wall is `4.5 - gr`, verified from the
field alone: 1.99/1.49/0.99/0.48mm measured against 2.00/1.50/1.00/0.50
predicted, spine wall constant at 4.50, merge rule satisfied throughout.

**The sweep was a null result: 3 of 4 designs stalled.** Only the
already-known gr=4.0 survived. What the stalled rows read is worth recording —
gr=2.5 gave 0.007 deg and gr=3.5 gave 0.025 deg, which ungated is "shallow
grooves barely bend", a perfectly plausible physical conclusion drawn from
dead solves.

That put the stall rate at **8 of 14 design solves across 1.19-1.23 (57%)**,
10 of 21 including 1.18's resolution sweeps. The design space was majority
unmeasurable, so the stall became the item.

**SESSION 73 SAID NOT TO BOTHER, AND WAS WRONG.** It concluded from
surface-sliver evidence that the fault "belongs in the surface mesh, not the
volume mesher and not the solver", and that "chasing the minimiser would have
been wasted work". Session 72 had suggested a trust region and nobody tried
it. Newton-CG uses a line search and exits when its inner CG stops making
progress on an ill-conditioned Hessian — which is exactly session 72's own
symptom, stopping after tens of iterations whatever `max_iterations` says.

Two bellows differing only in groove depth, meshed identically at 36076 and
35897 elements:

| method | 1.5mm root | 0.5mm root |
|---|---|---|
| Newton-CG | **stalled**, 0.269 deg | 6.124 deg, 181s |
| trust-ncg | **stalled**, 0.466 deg | **stalled**, 4.096 deg |
| trust-krylov | **1.674 deg**, 1210s | **6.124 deg**, 172s |

Three separate facts. `trust-krylov` converges where the default stalls. It
**reproduces the default's answer to four figures** where the default works —
two methods finding one equilibrium, which is the second-solver check this
project keeps asking for and rarely gets. And it costs nothing on parts that
already solve, 172s against 181s; it is slow only where the alternative is a
wrong answer.

**The control row is what made this readable.** `trust-ncg` stalls on both,
and on the *easy* part returns a plausible 4.096 deg against the correct
6.124. Testing only the stalling case would have shown "no help" and missed
that it silently breaks a working one. I nearly wrote this session up as "the
minimiser is not the lever" while trust-krylov was still running — it took 20
minutes on a case Newton-CG disposes of in 10 seconds, and only waiting it out
prevented the wrong conclusion.

**Independent corroboration of the new number.** Session 76 measured axial
extension of *symmetric* bellows at these two depths — different part,
different node set, different session — and the depth ratio was 3.42x there
against 3.66x here, agreeing to **93%**.

**THE DEPTH SWEEP, REDONE:**

| gr | root wall | bend | |
|---|---|---|---|
| 2.5 | 2.00mm | 0.695 deg | trust-krylov, 284s |
| 3.0 | 1.50mm | 1.674 deg | trust-krylov, 1210s |
| 3.5 | 1.00mm | *stalls under both* | |
| 4.0 | 0.50mm | 6.124 deg | either |

Both gaps clear session 80's measured 17.4% lever spread outright, 58.5% and
72.7%, so this ordering is real where 1.19's spine ranking was not. Depth
spans **8.8x** across its measurable range against spine angle's 2.9x, and is
monotone.

**And it is nearly exhausted.** gr past about 4.25 breaks into the bore, and
the best design already sits at a 0.5mm root. Best curvature is 0.204 deg/mm;
90 deg over this 30mm actuator needs 3.0 deg/mm. Still **15x** short, with the
strongest lever at its geometric limit.

`trust-krylov` is a partial fix: 3 of 4 depths against Newton-CG's 1 of 4, but
gr=3.5 stalls under both while sitting between two depths that solve. So
difficulty is not monotone in the design parameter and 1.20 stands — nothing
predicts which parts will solve.

**Written into the code:** `solve_static` takes `method`, translating
`tolerance` to `xtol` for Newton-CG and `gtol` for the trust-region methods,
because scipy silently ignores the wrong key and a method comparison would
then be a tolerance comparison. The measured table is in the docstring. The
sliver warning gains the sharpest counter-example yet — 35897 elements
converged where 36076 stalled, 0.5% apart, same design family.

**The default is unchanged**, and deliberately. Every solve-based result here
was produced under Newton-CG, several checked against closed forms; switching
silently would move all of them. Making `trust-krylov` the default is the
obvious next step and needs those revalidated first.

**Not done:** gr=3.5 is unsolved by any available method. The spine designs
that stalled in 1.19 and 1.21 have not been retried under `trust-krylov`, and
the wide-spine optimum may now be reachable for the first time.

3 new tests; suite 502 passed, 78 deselected.


## Session 82 — the optimum is where I first guessed, and the answer to Phase 1 is no

1.23 left the wide-spine designs unmeasurable and said the optimum "may now be
reachable for the first time". It is. `trust-krylov` solved **3 of 3** retried
spine designs that Newton-CG stalled on; with 1.23's depths that is 5 of 6
previously-stalled designs recovered, leaving only gr=3.5.

Rows mix the two minimisers, which is safe for a measured reason rather than
an assumed one: on the 136 deg design they agree to **0.00%** — 6.124 both
ways — and that design was re-solved under `trust-krylov` here as a standing
check rather than trusting session 81's single comparison. `target_elements`
held at 3000 throughout, because 1.21 measured that lever moving one design
17.4%.

**THE COMPLETE SPINE SWEEP:**

| spine arc | bend | source |
|---|---|---|
| 180 deg | 4.734 | trust-krylov |
| 158 deg | 4.964 | trust-krylov |
| **136 deg** | **6.124** | trust-krylov, = Newton-CG exactly |
| 112 deg | 5.132 | 1.19 Newton-CG |
| 83 deg | 4.086 | trust-krylov |
| 52 deg | 2.110 | 1.19 Newton-CG |

**The maximum is interior**, which is the signature I demanded before running
it: bending has to vanish at both ends, since a spine wrapping the whole tube
grooves nothing and no spine at all is a symmetric bellows that only extends.
A sweep still climbing at its edge would have meant the optimum was outside
the range, or that I was not measuring bending. 136 deg beats 158 deg and 112
deg beats 83 deg, both outside the 17.4% spread; 136 against 112 is inside it,
so the peak is **bracketed to 112-158 deg** and not located exactly.

**AND THE ANSWER TO PHASE 1 IS NO.** The `x > 3.0` spine chosen arbitrarily in
1.18 was already sitting at the optimum — four sessions of sweeping to
discover the first guess was right, which is a real result and a slightly
deflating one. Both axes are now measured and both are spent:

| axis | span across its measurable range | status |
|---|---|---|
| spine arc | 2.9x, interior optimum at 136 deg | optimised |
| groove depth | 8.8x, best at a 0.5mm root | at the geometric limit |

Best curvature is **0.204 deg/mm**. A 90 deg gripper sweep over this 30mm
actuator needs 3.0 deg/mm — **15x short** — and the pressure response is
sub-linear (`0.5326 * kPa ** 0.832`, session 78), so load buys less than
proportionally. A gripper needs a longer actuator, a different mechanism or a
different material. It is not reachable by tuning these two.

**Written into the code**, and this is the part that outlives the sweep:
`library.asymmetric_bellows` builds the part these four sessions assembled by
hand, parameterised by spine arc and defaulting to the measured optimum
`BEST_SPINE_ARC = 136`. It is verified against the hand-built geometry rather
than merely against itself — 4.50mm spine wall and 0.48mm groove root, the
same figures 1.18 read off the field, and `8 * cos(136/2) = 2.997` recovers
the `x > 3.0` plane every measurement used. Its docstring carries the 15x
ceiling, so that gap is met at the point of use instead of in a roadmap nobody
opens. It refuses a groove that breaks into the bore and a spine arc outside
`(0, 360)` — both produce a part that meshes and solves cleanly and means
nothing, which is this project's whole failure mode.

Also closed a hole I left last session: `solve_static` took a `method`
argument without validating it, and scipy **silently ignores `hessp`** for a
gradient-only method. `tier2.MINIMISERS` now closes the list, with the reason
measured rather than asserted — L-BFGS-B was 40x short of the analytic
cantilever after 600 iterations, per this module's own history.

**Not done:** groove *count* is the one design axis never swept. More grooves
force shallower ones through the merge rule, so it trades against the stronger
lever and is unlikely to close a 15x gap — but that is an expectation, not a
measurement, and it is the last untested thing that could change the answer.
gr=3.5 is still unsolved by any available method. Making `trust-krylov` the
default needs the closed-form checks revalidated.

3 new tests; suite 505 passed, 78 deselected.


## Session 83 — the last axis, and the solver would not give me it

1.24 named groove count the last unswept axis and "the last untested thing
that could change the answer", and recorded the expectation — more grooves
force shallower ones, so count trades against the stronger lever —
deliberately as an expectation rather than a measurement. This fire set out to
convert it and **mostly failed**.

**THE GEOMETRY IS SETTLED.** Two independent limits cap the groove, and which
one binds flips with count: the merge rule `2*gr < length/count`, and the bore
`gr < radius - bore_radius`. On the measured tube:

| count | 1-3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|
| root wall | 0.10mm | 0.85 | 1.60 | 2.10 | 2.72 |

The bore binds up to count 3 and the merge rule takes over at 4. Depth spans
8.8x and is the strongest axis, so every count above 3 spends most of it. That
much is arithmetic on rules already in the code, and it is now *in* the code
rather than in my head.

**THE SOLVER GAVE ME NONE OF THE THREE ROWS.**

The controlled arm was the one that mattered: count=2 at gr=4.0, same depth as
count=3, only the count differing — the only comparison that could test
whether bend is linear in groove count. I registered the prediction before
running it: 2/3 of 6.124 = **4.08 deg** if each groove contributes a fixed
increment. It **stalls under all three minimisers**, and the way it stalls is
the sharpest illustration this project has produced:

| method | value on the same 33074-element mesh |
|---|---|
| Newton-CG | **1.473 deg** |
| trust-ncg | 0.011 deg |
| trust-krylov | 0.018 deg |

Three accepted minimisers, one mesh, three answers spanning a factor of 130,
all with `converged=False`. And the default's 1.473 sits *inside* the range of
every real measurement this actuator has produced (0.695 to 6.124). There is
nothing about that number to catch by eye. It is exactly the failure this
project exists to defend against, and only the flag distinguishes it.

count=4 ran past **3000s** under trust-krylov without converging and was
abandoned — 2.5x the previous worst — and count=5 was never reached. count=6
was deliberately not run: its 2.10mm root is shallower than the depth sweep's
worst measured point (2.00mm, 0.695 deg), so it was argued out rather than
measured, and that is recorded as an omission rather than passed over
silently.

**So Phase 1's answer is unchanged but rests on less than 1.24 implied.** No
count *tested* beats count=3, and counts 2, 4 and 5 are unmeasured. The
geometric argument that high counts spend the strong lever stands on the table
above; the direct measurement does not exist, and I should not have let 1.24's
phrasing suggest the axis was nearly closed.

**Written into the code:** `deepest_legal_groove` returns what a given count
allows and names which of the two limits binds — the coupling was previously
something a caller had to rediscover. `asymmetric_bellows` warns above
`SHALLOW_ROOT = 1.0mm`, quoting the measured penalty (6.124 deg at a 0.50mm
root against 0.695 at 2.00mm) and naming the merge rule or the bore as the
cause. It warns rather than refuses, because a shallow-grooved actuator is a
legitimate part; it simply bends far less than a caller raising `count` is
likely to expect. `solve_static`'s docstring now records that `trust-krylov`'s
runtime is unbounded in practice — 172s, 284s, 731s, 1175s, 1210s, and one
part past 3000s — and that it does not solve everything.

**Not done:** the count sweep. counts 2, 4 and 5 are unmeasured and the
linearity prediction is waiting on them. A background run was still going when
this was written; its log is `scratchpad/count.log` and the next fire should
read it before starting a duplicate.

3 new tests; suite 508 passed, 78 deselected.


## Session 84 — green was not the revalidation, and the numbers are identical

1.22 recorded that making `trust-krylov` the default "requires revalidating
the closed-form checks first". This fire did that.

**FIRST, WHAT I ALMOST ACCEPTED AS THE ANSWER.** Running `test_tier2.py` with
the `slow` and `solve` tiers under a forced `trust-krylov` gives 39 passed,
the same as Newton-CG. That looks like a revalidation and is not one: the
cantilever test asserts `0.55 < tier2/analytic < 1.2`, wide enough for two
minimisers to differ by a factor of two and both pass. A green suite is nearly
uninformative here, and stopping there would have been the fire's mistake.

**READING THE NUMBERS INSTEAD**, same meshes, both methods, against
`FL**3/3EI + FL/kGA`:

| refinement | Newton-CG | trust-krylov | relative | speedup |
|---|---|---|---|---|
| sr32/te500 | 2.336898 | 2.336898 | **1.3e-08** | 2.1x |
| sr40/te1500 | 2.445057 | 2.445057 | **1.2e-09** | 2.4x |

The same equilibrium to eight figures. Analytic is 3.372681mm, so both sit at
0.693 and 0.725 of closed form — linear tets shear-lock and approach from
below, which is the tier's documented behaviour and the minimiser does not
touch it. Refinement moves the answer about **100x more** than the two methods
differ from each other, which is the right way round.

**AND IT IS FASTER, WHICH CORRECTS WHAT I WROTE LAST SESSION.** 1.25 recorded
trust-krylov's runtime as "unbounded in practice", from one 4-groove part that
ran past 3000s. That is true of *hard* parts and false as a general statement:
the whole `test_tier2.py` slow+solve suite runs in **468s under trust-krylov
against 619s under Newton-CG**, 24% quicker, and the cantilever solves 2.1-2.4x
faster. The unbounded cases are the ones where Newton-CG returns a wrong
answer in ten seconds instead.

So the case for the default is: identical numbers, faster on every part
measured, and it solves parts Newton-CG cannot — 5 designs recovered across
1.23-1.24.

**I DID NOT SWITCH IT.** The other six modules that call `solve_static` —
`test_sim`, `test_fit`, `test_material_scaling`, `test_modulus_gradient`,
`test_ogden_energy`, `test_convergence_flag` — have not been run under it, and
Lame thick-wall lives in `test_sim`. A method that agrees on a cantilever need
not agree on a nearly-incompressible pressurised cavity. Flipping the default
for every solve in the project on a cantilever and one test module would be an
inference dressed as a result, which is the exact failure this project keeps
finding in its own history.

**Housekeeping.** The `count.py` sweep from session 83 was still running after
2.5 hours, stuck on count=4 with no output since its first row, and was
stopped along with an over-broad full-suite baseline I had launched before
narrowing the experiment. Four of my own processes; the user's two uvicorn
servers were identified first and left alone.

**Written into the code:** `solve_static`'s docstring carries the revalidation
table and names precisely what still gates the default, replacing the earlier
"which has not been done". A test pins the numbers and asserts the thing the
existing gate cannot — that the two methods agree with each other far more
tightly than either agrees with the closed form.

**Not done:** the remaining six modules. A background comparison was running
when this was written — `scratchpad/rest.log`, with `rest_base.log` and
`rest_kry.log` beside it. It is the last gate on the default and the next fire
should read it before starting a duplicate.

1 new test; suite 509 passed, 78 deselected.


## Session 85 — the answer existed and the caller never saw it

The `rest.sh` comparison from session 84 was still running (baseline past 68%
after an hour, with the forced run still to come), so per the orient step it
was left alone rather than duplicated, and this fire took something that does
not compete for CPU.

Phase 1 exists to answer whether these fingers close. 1.24 answered it — no,
by an order of magnitude — and the answer lived **entirely in ROADMAP.md**.
`gripper()` went on building a part that meshes, molds and exports perfectly
well and cannot grip, with nothing at the call site to say so. That is exactly
the failure this project names: a limit that lives only in a document gets
used past anyway.

**THE BOUND IS DELIBERATELY THE GENEROUS ONE.** `BEST_MEASURED_CURVATURE =
0.204 deg/mm` comes from the asymmetric bellows at its optimum — 6.124 deg
over 30mm, converged, mirror-antisymmetric to 13.6%, control leak 0.6% — and
**not** from `finger_actuator`, which is what `gripper` actually builds from
and which measured 0.0875 deg/mm, itself flagged unmeasurable at S/N 3.2.
Using the strong number means any shortfall it implies is a floor rather than
an estimate:

| finger length | optimistic sweep | short of ~90 deg by |
|---|---|---|
| 30mm | 6.1 deg | 14.7x |
| **60mm (the default)** | **12.2 deg** | **7.3x** |
| 120mm | 24.5 deg | 3.7x |

441mm of finger would sweep 90 deg at 20 kPa.

**CROSS-CHECKED AGAINST A FIGURE FROM ANOTHER SESSION**, which is the only
real verification available for arithmetic on recorded measurements. 1.24
quoted "~230mm at 40 kPa". Session 78's pressure law `0.5326 * kPa ** 0.832`
gives 0.386 deg/mm at 40 kPa and therefore 233mm, against 441mm at 20 kPa
here. Same physics, two pressures, and the sub-linearity is precisely why they
are not a factor of two apart — a linear response would have put them at 220
and 441. A test pins the agreement so the two cannot drift apart.

**THE WARNING HAD TO SURVIVE TO THE API PATH, AND NEARLY DID NOT.** The first
version fired only for library callers. Building all three seed documents
emitted nothing at all, because `GripperNode` constructs its field lazily —
so the users least able to know better, the ones clicking a seed in the UI,
would have seen no warning anywhere. It does fire at `Document.compile()`,
which is where the field is actually built and still before any solve, mesh or
export. That is now pinned by its own test, including the negative half:
constructing the document stays silent.

**Written into the code:** `gripper()` warns with the shortfall quantified,
names which actuator the bound came from, and says both design axes behind it
are spent. It warns rather than refuses — the geometry is worth building, it
molds and exports; it is a shape, not a working gripper.

`closing_gripper`'s docstring was checked and needed nothing: it already says
these fingers are load-driven deliberately because Tier 1 cannot resolve the
chamber walls. The README's pneumatics note likewise.

**Not done:** `finger_actuator` carries no equivalent bound, and deliberately.
Its own measured curvature is the weak, S/N-3.2 number this project has
already refused to quote, so stating it would be shipping a figure I have
elsewhere called untrustworthy. The honest fix is to re-measure that actuator
on a conforming mesh under `trust-krylov` — solve-heavy, and it would have
competed with the running comparison.

Also still open: session 84's `rest.sh` comparison, the last gate on making
`trust-krylov` the default. Logs are `scratchpad/rest.log`, `rest_base.log`
and `rest_kry.log`.

3 new tests; suite 512 passed, 78 deselected.


## Session 86 — my gate was measuring the wrong thing, and the failure it found was mine too

1.26 left one gate on making `trust-krylov` the default: the other modules
that call `solve_static`. The comparison I launched for it was still running
after three hours, ~84% through its baseline alone with the forced half still
to come.

**IT WAS MEASURING THE WRONG THING.** `test_sim.py` makes **zero**
`solve_static` calls — 59 tests, entirely Tier 1 — and it dominated the
runtime. Scoped to the five modules that actually call it, the gate runs in
**3.5 minutes**. I had queued a seven-hour job that would have spent almost
all of itself on tests the minimiser cannot reach, and only checked because
waiting it out was implausible.

That also corrects what I wrote in 1.26. It withheld the switch partly on the
grounds that "Lame thick-wall lives in `test_sim`". It does — and that test
uses `XPBDSolver`. It was never a gate on a Tier 2 minimiser, and I had
asserted it was without opening the file.

**THE GATE FOUND ONE FAILURE, AND MY FIRST READING OF IT WAS ALSO WRONG.**
`test_a_real_solve_reports_convergence_by_its_residual` failed on
`assert stopped.gradient_norm > APPLIED` for a solve truncated at 2
iterations. `assert not stopped.converged` passed, so the flag was fine. My
first thought was "trust-krylov converges faster, so two iterations already
get close" — plausible, and the opposite of the truth:

| method | maxiter | residual | tip x | of full |
|---|---|---|---|---|
| Newton-CG | 2 | 3.04e-01 | 2.034 | **48.3%** |
| trust-krylov | 2 | 9.38e-03 | 0.340 | **8.1%** |

`trust-krylov` is *six times further* from the answer and reports a residual
*thirty times smaller*. It takes conservative early steps. Had I accepted the
faster-convergence story I would have "fixed" the test on a reading that the
numbers refute — the assertion is a Newton-CG-shaped proxy for "truncated",
and it inverts under a trust region.

The general lesson is worth more than the fix: **a small mid-solve gradient
norm does not mean proximity to the solution**, under either method, and
neither is monotone in it. Newton-CG's residual runs 1.0e-2, 3.0e-1, 3.3e-2,
1.6e-2 over iterations 1-8 while the displacement climbs steadily.

The flag itself is unaffected, and that was checked rather than assumed: the
bar is `1e-3` of the applied load, mid-solve residuals sit ~190x above it and
converged ones ~1e-8 below — a four-order gap with no overlap, so there is no
route to a false positive. The test now asserts the two things it meant, that
the residual is far above the convergence bar and the displacement is nowhere
near the answer, and passes under both methods.

**THE DEFAULT IS SWITCHED.** Full-solve numbers are identical (cantilever
1.3e-08 and 1.2e-09 relative, this beam 6.6e-08 with both at 4.214139), every
module that calls `solve_static` passes, it is 24% faster on the tier2 suite
and 2.1-2.4x on the cantilever, and it solves five designs Newton-CG stalls
on. Validated after the switch: 512 passed on the default selection, and 86
passed across tier2 plus all five gate modules with `slow` and `solve`
enabled, in 668s against Newton-CG's equivalent 823s.

**What the switch costs**, in `solve_static`'s docstring rather than here:
truncated solves are less far along, and runtime on genuinely hard parts is
unbounded — one part ran past 3000s. Those are parts Newton-CG returns a wrong
answer for in ten seconds, so the trade is a slow right answer against a fast
wrong one, and this project's whole history says take the former.

**Not done:** the four-order separation between converged and unconverged
residuals is measured on two parts, not characterised. The parts that stall
under *every* method — gr=3.5, and the 2-groove design from 1.25 — are
untouched by this.

1 test rewritten; suite 512 passed on the default selection, 86 passed across
the solve tier.


## Session 87 — the finger still cannot be measured, and the mirror I reached for was not a mirror

1.27 gave `gripper()` a curl bound borrowed from the asymmetric bellows,
because `finger_actuator`'s own number is the S/N-3.2 figure this project
refuses to quote, and named the honest fix: re-measure the finger on a
conforming mesh now that `trust-krylov` exists. This fire did that.

**The geometry answered it before any solve.** The default finger's asymmetry
is a 2.98mm base against a 2.49mm top wall — **0.49mm** — where the bellows
runs 4.50 against 0.48. Measured from the field alone, and it predicts a weak
signal.

Conforming mesh sr56, 20 kPa, differential tip extension:

| case | strain_limiting_layer | bend | vol/design |
|---|---|---|---|
| symmetric control | 2.5 (= wall) | 0.230 deg | 1.03 |
| default | 3.0 | **0.749 deg** | 0.98 |
| thick base | 6.0 | **1.745 deg** | 0.67 |

**Not measurable.** The symmetric control — cavity centred, verified from the
field at 2.49mm on both faces, so no bending cause exists — reads **30.7%** of
the default's signal against a 12.5% bar. Even the thick-base variant leaks
13.2% and fails, if only just.

Worth separating from that: **the docstring's mechanism claim is supported**.
`strain_limiting_layer` is documented as "the parameter that decides whether
the finger bends or merely inflates", and doubling it 3.0 -> 6.0 gives 2.3x
the bend, monotone. The mechanism is real; the signal sits below the floor.

So 1.27's decision stands and now for a measured reason: `gripper()` keeps
quoting the bellows, because the actuator it is built from still cannot be
quoted at all.

**A caveat I could not close.** Setting `sll = wall` also enlarges the cavity
(10.0 against 9.5) and thins the base, and that control extends twice as far
(1.87 against 0.90). A more compliant part, so its artifact may overstate the
floor. I ran a cavity-matched control (`wall = sll = 2.75`, cavity 9.5) and it
**stalled**, so the cleaner number does not exist and the 30.7% carries that
caveat.

**THEN THE MIRROR LEG CRASHED, AND WAS WORTH MORE THAN THE MEASUREMENT.**

`conforming_tetmesh` could not mesh a warped field at all: `mirror` and `bend`
raised `AttributeError: 'numpy.ndarray' object has no attribute 'at'`. The
remaps index with `p.at[...]`, JAX-only, and the conforming mesher samples on
a numpy grid where `tetrahedralize` does not. What makes it worth a choke-point
fix rather than two patches is *why* the others survived: `rotate` and `scale`
compute `p - center` against a `jnp` constant first and are handed a JAX array
by accident. Which warp escapes is luck, so the coercion went into
`ops._warped` and `transform._remapped`. All seven warps now mesh.

**And `mirror` is not a mirror.** It symmetrises — keeps the positive half and
copies it across. A box spanning `z in [2, 8]` comes back spanning `[-8, 8]`,
not `[-8, -2]`. It had no docstring. `flip_pair_curl` requires "the solve of
the exact reflection" of its base part; built with `mirror` it would be handed
a *symmetric* part compared against an asymmetric one, which meshes, solves,
and returns a plausible near-zero curl with nothing anywhere to catch it. My
own finger battery was reaching for exactly that, so the mirror leg was
ill-posed before it crashed — the crash was the lucky part.

**Written into the code:** `fields.reflect`, the true flip, which simply did
not exist; `mirror` documented with the box example and the `flip_pair_curl`
trap named; `flip_pair_curl` cross-referenced to say which to use. The
invariance separating them — reflecting twice is the identity, mirroring twice
is not — is pinned by test rather than asserted.

**Not done:** the finger's mirror leg was never run. The crash killed it, and
by the time `reflect` existed this fire's budget had gone on the bugs, so the
finger's bend has a control and no flip-pair check.

4 new tests; suite 514 passed, 78 deselected.


## Session 88 — three ways of measuring the same artifact, and they agree

1.30 left the mirror leg of the finger battery unrun: it crashed on
`sc.mirror`, and by the time `fields.reflect` existed that fire was spent.
Running it now does more than close a gap — it turns "one metric says no" into
three independent measurements saying the same thing.

**The flip pair is well-posed this time, and I checked that before solving
rather than after.** Minimum wall on each face, from the field alone:

| part | top | bottom | asymmetry |
|---|---|---|---|
| base | 2.48 | 2.98 | **+0.50** |
| `reflect(base)` | 2.98 | 2.48 | **-0.50** |
| `mirror(base)` | 2.48 | 2.48 | **0.00** |

`reflect` flips the bending cause; `mirror` annihilates it. Last fire's leg was
ill-posed *before* it crashed — had it run, it would have differenced an
asymmetric part against a symmetric one and returned something plausible. The
crash was the lucky part, and this table is now a test.

**THE FLIP PAIR.** Default +0.749 deg against reflected **-0.141 deg**. Signs
oppose, so a bend exists and does reverse with the geometry — that much is
real. Magnitudes do not: half the difference is **0.445 deg**, half the sum is
**0.304 deg**, a common-mode ratio of **0.68** against a 0.125 bar.

**THE STALLED CONTROL CONVERGED ON RETRY**, closing 1.29's caveat. I had
worried the symmetric control (`sll = wall = 2.5`) also enlarged the cavity and
thinned the base, extending twice as far, so its artifact might overstate the
floor. The cavity-matched control stalled at sr56; at sr64 it reads **-0.227
deg** against the original's +0.230. Nearly identical — the confound did not
matter and the 30% leak stands.

**SO THREE UNRELATED METHODS ESTIMATE THE SAME ARTIFACT:**

| method | artifact |
|---|---|
| symmetric control, cavity 10.0mm | 0.230 deg |
| symmetric control, cavity matched 9.5mm | 0.227 deg |
| flip-pair common mode | 0.304 deg |

Within 1.4x, from a symmetric part, a differently-symmetric part, and a
reflection. None of them shares a mechanism with the others. That is what
makes this a measurement of the floor rather than one metric's opinion, and it
is the strongest form of agreement this project has managed on an artifact.

**The finger's curl is now bounded rather than merely refused:** debiased
**0.445 deg**, 0.0074 deg/mm, **28x** below the asymmetric bellows. The
geometry said so before any solve — a 0.49mm asymmetry against the bellows'
4.50-vs-0.48 — which is the cheapest check in this project and keeps being the
one that predicts the answer.

**The mechanism claim survives separately**, and it is worth not conflating
the two: `strain_limiting_layer` is documented as the parameter that decides
whether the finger bends, and doubling it 3.0 -> 6.0 gives 2.3x the bend,
monotone. Real mechanism; signal below the floor.

**Written into the code:** `finger_actuator`'s docstring carries the measured
table, both rejections with their bounds, the three agreeing artifact
estimates, and why `gripper()` quotes the bellows instead. 1.27 withheld a
bound there because the only number available was the untrustworthy S/N-3.2
one — there is now a characterised one, so that item closes.

**Not done:** the sr40 cavity-matched control was still solving and is not
needed — two controls and a flip pair already agree. Nothing here asks whether
a *redesigned* finger could clear the floor; the bellows already shows the
asymmetry that would take, and `gripper()` is not built from one.

2 new tests; suite 516 passed, 78 deselected.

**Addendum, same session.** The sr40 cavity-matched control landed after the
above was committed, and it does not simply confirm it. It reads **-0.144
deg**, a 19.2% leak, against 0.227 at sr64 — so the artifact floor is itself
mesh-dependent, spanning **0.144 to 0.304 across the four estimates, a 2.1x
range**, not the 1.4x I recorded from three.

The rejection is unchanged and in fact broader — 19.2%, 30.4% and 30.7% all
exceed the 12.5% bar, so it now rests on three controls at three meshes plus a
flip pair rather than on any one. But "within 1.4x" read as though the floor
were pinned down, and it is not: it is bounded, not characterised, and cannot
be subtracted as a constant. Corrected in `finger_actuator`'s docstring, the
ROADMAP table and the test.


## Session 89 — the floor was in the mesh all along, and one solve would have shown it

1.31 left the artifact floor bounded but not characterised, and flagged that
nothing had tried to find what sets it.

**It is visible without solving anything.** On the *symmetric* finger — a part
with no bending cause, so every degree it reads is artifact — the two tip
faces carry **699 and 1124 nodes**, a 37.8% imbalance, at mean heights 5.715
and 4.991mm. Two unmatched sets sampling a deforming body differ where the
physics does not. That is the whole mechanism, and it is a property of the
mesh.

**The floor scales with the deformation.** One mesh reused at three loads:

| kPa | 5 | 10 | 20 | spread |
|---|---|---|---|---|
| floor | 0.0521 | 0.1070 | 0.2274 | **136%** |
| floor / extension | 0.1391 | 0.1420 | 0.1488 | **6.7%** |

Sign identical at every load, so a systematic bias rather than scatter. The
practical consequence is that a control belongs in the record as a *fraction*
of the extension it accompanied, never as an angle — the angle means nothing
without the load it was taken at.

**WHAT I DID NOT GET TO CLAIM.** The obvious headline is "the artifact is mesh
asymmetry times deformation". The data does not support that over the simpler
"the artifact is proportional to load": extension here is linear in load to
1.5% (`load_exponent` 1.015, against the floor's 1.063), so the two
explanations coincide and this table cannot separate them. Separating them
needs a regime where extension is *not* linear in load — the bellows at
p**0.832 would do it. The mechanism argument and the node counts both point at
deformation, and neither is a measurement of it.

**The fraction is mesh-specific**, which narrows the rule usefully. Across
three meshes it ran 0.1241, 0.1485, 0.1003 — 39% spread, against 6.7% within
one mesh. So a control bounds its own mesh at any load, and no other mesh at
any load. "Run a control" was too loose; "run a control per mesh, quote it as
a fraction" is what the measurements support.

**Written into the code:** `curvature.node_set_asymmetry` reports the count
imbalance and centre offset of a differential metric's two node sets and warns
above `MAX_NODE_SET_IMBALANCE = 0.15`, carrying the measured consequence. It
costs a mesh and not a solve, which is the point — the floor was knowable
before any of the solves that measured it. `control_leak` now records that the
floor is a fraction of extension and specific to its mesh.

**Not done:** whether deliberately matching the node sets — equal counts at
mirrored heights — actually lowers the floor. It is the obvious repair and is
untried. 1.16 stands as the reminder that the obvious repair sometimes changes
nothing at all, so it wants measuring rather than assuming.

2 new tests; suite 518 passed, 78 deselected.


## Session 90 — the obvious repair worked, and the synthetic I built to justify it did not

1.32 left the node-set repair untried and flagged 1.16 as the reminder that
the obvious repair sometimes does nothing. This time it does something.

**I named the trap before measuring**, because it is the one that would have
made this fire worthless: a metric that halves the floor and halves the signal
has bought nothing. So floor and signal came from the same two solves and
every metric was judged on `control_leak`, never on the floor alone.

**A rotation is a gradient**, so fit it as one — `d(u_x)/dz` over every tip
node at its true height, no sets, no binning, nothing to balance. One solve of
each part, read three ways:

| metric | floor | signal | control_leak |
|---|---|---|---|
| two-set difference | -0.2274 | 0.7662 | **29.7%** fails |
| count-matched | 0.1229 | 0.9579 | 12.8% fails |
| **gradient** | **-0.0433** | 0.8125 | **5.3%** clears |

Floor down **5.3x**, signal moved 6%. Not both shrinking together.

**THE SYNTHETIC EXPLAINED THE MECHANISM AND THEN I OVERREACHED WITH IT.**
Built with the measured 699/1124 imbalance and a known rotation of 1.14592
deg, it shows all three metrics exact on a pure rotation *and* under a uniform
stretch — a constant cancels however lopsided the sets are — while an **even**
term does not, and a pressurised symmetric part is mostly an even term. That
is the floor, in closed form.

Then I wrote a test asserting the gradient was the more accurate of the two on
that synthetic. **It failed, and it was right to.** The gradient is the
*worse* one there: 3.9% error against 1.2%. I had computed both errors earlier
in the session and then wrote the assertion the other way round. How an even
term perturbs each metric depends on where the nodes actually sit, so the
synthetic identifies the mechanism and cannot rank the metrics. Only the real
mesh does that. Corrected in the test and in the docstring, which now says so
explicitly rather than leaving a reader to infer a ranking from a table.

**Written into the code:** `curvature.rotation_from_gradient` with the
synthetic table, the measured comparison, and the caveat below; it refuses a
single node and a selection with no span.

**Not done, and it is the important one:** this is **one mesh pair**. 1.32
measured the floor as mesh-specific — 0.10 to 0.15 across three meshes — and
session 84 established that a single control run would have shipped the wrong
metric once already. So nothing that quotes a bend has been switched over, and
two mesh pairs are the minimum before it should be.

**Also open:** the same part on the same 106352-tet mesh read 0.749 in 1.29
and 0.766 here — 2.2% on what should be a deterministic solve, same solver,
same BCs, same tet count. It cannot affect this comparison, since the three
metrics share one displacement field each, but it bounds cross-session
agreement at a few percent while this project has been quoting four figures.
Unexplained, and worth a fire of its own.

2 new tests; suite 520 passed, 78 deselected.


## Session 91 — the reproducibility test I ran first was the wrong test

1.33 left a 2.2% cross-session discrepancy on the same finger and same
106352-tet mesh recorded as unexplained. This fire bounded it, and had to
correct its own measurement to do so.

**Two hypotheses died by inspection, for free.** `finger_actuator` builds from
`box` and `pneumatic_cavity`, and neither routes through `_remapped`, so
1.30's numpy coercion cannot have touched the finger; and both sessions ran
under `trust-krylov`, so 1.28's default flip is not it. Both took a grep
rather than a solve, which is the right order.

**THE OBVIOUS TEST GAVE THE WRONG ANSWER.** Solving one mesh twice inside one
process:

| part | tets | relative delta |
|---|---|---|
| cantilever | 12925 | 0.00e+00 bit-identical |
| asymmetric bellows | 35897 | 1.50e-05 |

The mesher is exactly reproducible — rebuilding from the same field gives
identical vertices and tets — and the cantilever reproduces exactly across a
fresh process as well. I wrote `SOLVE_REPRODUCIBILITY = 1.5e-05` into the code
on the strength of that, and committed the test.

**Then I re-ran the finger's exact configuration and it moved 1.2%:**

| quantity | run A | run B | delta |
|---|---|---|---|
| ext_top | 0.9002 | 0.9108 | **1.17%** |
| ext_bot | 0.7665 | 0.7765 | **1.29%** |
| bend deg | 0.7490 | 0.7522 | 0.43% |

Three orders above what the in-process repeat reported. Both faces move the
same way, so it is a common-mode shift in where the minimisation stopped
rather than scatter — and that is precisely why repeating inside one process
cannot see it: JAX has compiled already and the second solve retraces the
first. A third run of the same configuration read 0.7662, so the span on that
derived bend is **2.2%**.

So the constant is now 0.013, the cross-run figure, with the in-process
numbers kept beside it labelled as the measurement not to trust. Had the
re-run not been done, this fire would have shipped a reproducibility bound
that licensed exactly the false confidence it existed to prevent — a
1.5e-05 bound would have made the 2.2% discrepancy look like a scandal
needing a bug hunt, when it is the normal variation of this solver at this
size.

**The consequence is uncomfortable and belongs on the record.** Several
conclusions here rest on differences of a few percent on parts of this size.
1.24's spine ranking used an 18.9% gap and is safe; 1.33's gradient-metric
comparison is unaffected because it reads three metrics off one displacement
field each. But anything nearer than ~3% between two *runs* is not a
difference, and I have been quoting four figures throughout.

**Not done:** why a fresh run stops somewhere else. XLA reduction order and
thread scheduling are the candidates and neither was tested. The size
threshold is unfound too — 12925 tets is exactly reproducible across
processes, 106352 is not, and nothing in between was tried.

1 test rewritten; suite 521 passed, 78 deselected.


## Session 92 — the prediction failed, and the failure was the useful part

1.34 left XLA reduction order and thread scheduling as untested candidates for
cross-run variation. I tested them with a prediction stated up front: pin XLA
to a single thread and fresh runs should become identical.

**They do not.** Fresh subprocesses, twice each:

| part | threads | relative between runs |
|---|---|---|
| cantilever | default | 0.00e+00 identical |
| cantilever | single | 0.00e+00 identical, at a *different* value |
| bellows | default | 6.26e-06 |
| bellows | single | **2.41e-07** — 26x smaller, not zero |

So threading is the dominant arithmetic contributor and not the whole cause. A
detail worth keeping: the cantilever is exactly reproducible in both modes,
and the two modes disagree with each other by 3.3e-08. Thread count changes
the arithmetic without making a short solve unstable — which is why the
cantilever has been reproducing exactly all along and told me nothing.

**AND NONE OF IT EXPLAINS THE 1.2%.** That is the part that matters. 6.26e-06
at 35897 elements against 1.17e-02 at 106352 is a factor of **1900 for a 3x
size increase**. Rounding does not propagate like that. I had been assuming,
loosely, that the finger's variation was the bellows' variation grown with
size; it is four orders too large for that and the assumption was never
checked.

Both finger runs reported `converged=True` while their tip extensions differed
1.2%, and both faces moved the **same** way. A common-mode shift is a
different stopping point, not scatter.

**So the limit is not reproducibility at all — it is what `converged` means.**
The gradient bar is satisfied across a flat region rather than at a point:
forces balance to 1e-3 of the applied load while the shape is free to sit
anywhere in a band about 1% wide. A residual bound is not a displacement
bound. That has been true for every solve this project has run and I have been
reading `converged=True` as though it bounded the answer.

**Written into the code:** the threading decomposition sits beside
`SOLVE_REPRODUCIBILITY`, and `_converged` now states plainly that it bounds
the residual and not the shape, with the finger measurement as evidence rather
than as an assertion.

**Not done:** the flat direction is inferred — from the common-mode shift and
from the size scaling — and not shown. A Hessian spectrum at the solution
would show it directly and was not computed. The 2.41e-07 residual under
single threading is unattributed. And the size threshold is still unfound:
12925 elements reproduces exactly across processes, 35897 does not, nothing
between was tried.

2 new tests; suite 523 passed, 78 deselected.


## Session 93 — the inferred flat region turned out to be there

1.35 explained cross-run variation by a flat converged region, inferred it
from a common-mode shift and a size scaling, and wrote it into `_converged`
without showing it. This fire showed it.

**The instrument is cheaper than the one I proposed.** 1.35 suggested a
Hessian spectrum; that is a Lanczos solve on an ill-conditioned operator with
uncertain convergence. The same claim falls out of a handful of gradient
evaluations: if the region is flat there exist points ~1% away whose residual
is still under the bar, so perturb the solution and read the residual back.

| perturbation | cantilever | bellows |
|---|---|---|
| 0.1% | 5.59x bar | **0.01x bar — still converged** |
| 0.5% | 26.2x bar | 1.70x bar |
| 1.0% | 1859x bar | 1.34x bar |

**The control is the result.** The cantilever reproduces bit-exactly across
processes and leaves the bar before 0.1%. The bellows does not reproduce and
sits at a hundredth of the bar at the same displacement — about 560x apart.
Had both been flat, flatness could not be what distinguishes them, and the
explanation would have died here.

**And it does not predict the spread, which is worth stating plainly.** The
bellows' region is at least 0.1% wide while its runs differ by 6.26e-06: it
stops **160x more precisely than it has to**. A flat region permits a spread
rather than causing one. So 1.35 is confirmed in mechanism and still
unquantified — I can say why two runs *may* differ, not why they differ by
what they do.

**Written into the code:** `_converged` carries the measured table, is
upgraded from inferred to measured, and states the upper-bound caveat so the
next reader does not take flatness as a predictor.

**Not done, and it is the gap that matters:** the finger's own region was not
probed, at 20 minutes a solve, and the finger is the part that shows 1.2%.
The bellows was a stand-in. Also, each row of that table draws an independent
random direction, so magnitudes are not monotone down a column — the bellows
reads 1.70 at 0.5% and 1.34 at 1.0%. The cross-column comparison at fixed
perturbation is sound; a single direction swept in magnitude would have been
the cleaner instrument and I did not use one.

1 new test; suite 524 passed, 78 deselected.


## Session 94 — my own bar was 2700x too loose, and the physics was hiding behind it

1.36 named two gaps: it probed the bellows rather than the finger, and drew an
independent random direction per row. Fixing both turned up something worse.

**THE BAR WAS WRONG.** Session 93 compared the *scaled* gradient against
`CONVERGED_RESIDUAL_FRACTION * force_scale / energy_scale` — that is
`1e-3 / u_scale`, roughly **2700x too loose**. The solver converts its scaled
gradient back to force before testing, so the bar on the scaled gradient is
just the fraction, `1e-3`. The library was right; my probe was not, and I
shipped its table into `_converged`.

Re-scored with session 93's own numbers, both parts leave the bar at 0.1% —
where it reported the bellows as *still converged* there. The relative gap it
found (~650x) survives. The absolute claim, the one I wrote into the code,
does not.

**What caught it was a physically impossible result**, not a review. The
bisection reported the along-solution region as "wider than 100%": doubling
the entire displacement field and still passing convergence. That cannot be
true of an elastic solid, and chasing it found the units. A cross-check now
runs before any probe — the reconstructed residual must reproduce
`Tier2Result.gradient_norm` — and it matches to four figures.

**THE REAL RESULT IS ANISOTROPY:**

| part | random direction | along the solution | ratio |
|---|---|---|---|
| cantilever | — | 0.0060% | |
| bellows | 0.0075% | **1.2363%** | 165x |
| finger | 0.0061% | **1.9295%** | 316x |

In a generic direction every part sits near 0.006% and they are
indistinguishable — session 93 was probing the uninformative direction. Along
the solution, meaning the whole field scaled slightly larger, the region is
hundreds of times wider. That is exactly the direction the discrepancy took:
between two finger runs **both** faces extended more.

**The linear case fixes the width exactly**, and gives the deviations meaning.
Scaling equilibrium by `1+eps` leaves a residual of `eps` times the load, so
the bar is crossed at `eps = CONVERGED_RESIDUAL_FRACTION` = 0.1% for any part.
Measured: cantilever 0.06x — it stiffens geometrically in bending — against
bellows 12.4x and finger 19.3x, which soften as the wall inflates. I had
predicted the cantilever would land *on* 0.1% and it did not; the prediction
is not a confirmed number but the reference the 320x spread is read against.

**And the half 1.36 could not supply.** The finger halts with a residual only
**9x** inside the bar and its runs differ 1.2% inside a 1.93% region — 62% of
it. The bellows halts **71000x** inside and uses 0.05% of its 1.24%. Width
permits a spread; the stopping margin spends it. Two points, so a pattern and
not a law.

**Written into the code:** `_converged` carries the corrected table, the
anisotropy, the linear anchor and the margin observation. Session 93's table
is deleted rather than annotated — every verdict in it was scored against the
wrong bar.

**Not done:** why the finger stops so much closer to the bar than the bellows.
That is now the operative question, since it is what converts a wide region
into an actual spread, and nothing here measures it.

2 tests rewritten; suite 525 passed, 78 deselected.


## Session 95 — the cap was the discriminator, and my prediction was half wrong

1.37 left the operative question: a wide converged region permits a spread and
the stopping margin spends it, so what sets the margin?

**The iteration cap sets it, and the correlation is exact:**

| part | tets | iterations | residual | run-to-run spread |
|---|---|---|---|---|
| cantilever | 12925 | **20 of 400** | 6.6e-10 | **0, bit-exact** |
| bellows | 35897 | **400, capped** | 2.8e-07 | 6.3e-06 |
| finger | 106352 | **400, capped** | 8.5e-03 | **1.2%** |

A solve that stops on its tolerance lands at the minimum every time. One that
stops on the cap lands wherever its trajectory had reached, and the trajectory
carries whatever arithmetic noise the run happened to have. So the capped
solves are exactly the ones that vary — which closes the chain running from
1.34: threading supplies the noise, the converged region along the inflation
mode is wide enough to hide a 1% displacement, and the cap is what lets the
noise get spent.

**I predicted the finger hit the cap and the bellows did not. Both hit it.**
The prediction was registered before running and half of it was wrong. What
actually differs is how far each gets on the same budget: 2.8e-07 against
8.5e-03, a factor of 30000. Had I only looked at the finger I would have
concluded "the finger is iteration-limited" and stopped, missing that the
bellows is too and that the discriminator is the *cantilever* — the one part
that converges early.

**`converged` is True for all three.** It is a separate and looser check on
the physical residual, so the finger is reported converged while sitting four
orders from the solver's own `gtol`. Sessions 91 through 94 all read that flag
as though it meant the minimisation had finished.

**Why it went unnoticed for so long:** the cap binds with size, and every
closed-form case this project validates against is small. The cantilever
converges in 20 iterations of 400. The validation suite could not have caught
this, and did not.

**Written into the code:** `solve_static` warns when it stops on the cap
rather than the tolerance, stating that `converged` may still be True, that a
capped solve is run-dependent, and carrying the measured table. Verified to be
silent on the cantilever and to fire on a starved solve, so it discriminates
rather than nags — a warning on every solve would have been worthless.

**Not done, and it is the obvious next thing:** whether raising the cap
removes the variation. A finger at `max_iterations=1600` was still solving
when this was written; its log is `scratchpad/iters.log`. That run turns this
from a diagnosis into a fix, or shows the solve stagnates rather than being
merely starved.

3 new tests; suite 527 passed, 78 deselected.


## Session 96 — auditing the validation suite for the fault I had just described

1.38 established that a solve stopping on its iteration cap lands wherever its
trajectory reached, and is therefore run-dependent, and added a warning for
it. That immediately raises a question about this project rather than about
its parts: does its own validation run that way? An accuracy claim resting on
a capped solve is an accuracy claim resting on a trajectory.

The new warning makes it auditable, so I ran every `solve_static` call in the
suite under it.

**The reassuring half first.** Neither cantilever test nor the P2 convergence
test warned. The `TIER_ENVELOPES` fractions — 0.71-0.75 for linear tets, 0.873
for P2 — rest on solves that finished. That was the thing most worth checking
and it came back clean.

**The other half did not.** The hyperelastic law comparison was running its
hard neo-Hookean solve into a cap of 120:

| cap | iters | residual | converged | max u |
|---|---|---|---|---|
| 120 | 120 | 4.32e+00 | **False** | **76.53** |
| 400 | 400 | 4.54e-01 | **False** | 136.28 |
| 1200 | 419 | 1.45e-06 | True | **144.51** |

The value the test used was **53% of its own converged answer**. Not the 1.3%
run-dependence I had been carrying around from 1.34 — 47% wrong outright.

And it passed. The assertion only needs the two laws to differ by more than
5%; capped they differ by 19%, converged by 57%. So the test's *conclusion*
was right and the magnitude it demonstrated was wrong by threefold. This is
the shape session 78 named — a stalled solve scoring like a real one — sitting
inside the suite that is supposed to catch exactly that.

The climb is monotone with budget (76.53, 136.28, 144.51), so it is starvation
rather than stagnation: more iterations kept buying more answer until it
converged at 419.

**Written into the code:** the test runs at `max_iterations=600` now and
asserts `converged` on all four of its solves, with the measured table in a
comment recording why 120 was not enough. A separate test pins the
cap-versus-converged numbers so this cannot come back quietly.

**Deliberately left alone:** the non-inversion test still caps at 80. It
asserts only that positions are finite and element volumes positive, and a
capped solve answers that honestly — making it four times slower would buy
nothing. The only other capped solve in the suite is the truncation in
`test_convergence_flag`, which exists to be truncated.

**Not done:** 1.38's raised-cap finger run was still going when this was
written, in `scratchpad/iters.log`. It is the test of whether raising the cap
removes the 1.2% variation, and this session's block result — starvation, not
stagnation — makes it more likely that it does.

1 test hardened, 1 new test; suite 528 passed, 78 deselected.


## Session 97 — four times the budget moves the finger 43%, and agreement was never accuracy

Two things this fire. The audit I set out to do, and the background run that
returned mid-session and mattered more.

**THE RAISED-CAP RUN.** 1.38 asked whether more iterations remove the finger's
1.2% run-to-run variation. It returned:

| | cap 400 | cap 1600 |
|---|---|---|
| iterations | 400, capped | **1600, still capped** |
| residual | 8.465e-03 | 4.197e-04 (20.2x lower) |
| shape moved | — | **42.87% of peak displacement** |

I had been treating that 1.2% spread as the finger's uncertainty and building
on it for six sessions. The solve is **43%** from where four times the budget
puts it, and that is a lower bound because 1600 is still capped. The 1.2% was
two runs stopping at slightly different points on a trajectory still moving
fast — not a wander around a solution.

**Agreement between runs is not accuracy.** That is the sentence I needed in
session 91 and did not have. What bounds distance from the answer is how far
the solve stopped from `tolerance`:

| part | scaled residual at cap 400 | multiple of gtol |
|---|---|---|
| bellows | 1.408e-08 | **1.4x** |
| finger | 1.090e-04 | **10900x** |

**The bound is the redeeming part.** Phase 1's design conclusions rest on the
bellows — the 13x extension, the spine optimum, `BEST_MEASURED_CURVATURE` —
and the bellows stopped 1.4x from its tolerance, with session 96 independently
measuring a comparable block converging at 419 iterations. Those stand. What
falls is the finger work of 1.29 through 1.36: its bend, its control leak, its
converged-region width, all computed at a point 43% from where more iterations
lead. 1.33's metric comparison survives, because it reads three metrics off
one displacement field each and so compares metrics rather than physics.

Six fires of increasingly careful measurement, on a solve that had not
finished. Every individual step was sound — the threading decomposition, the
region bisection, the closed-form anchor — and every one of them characterised
a point the solver was passing through. The cheap check that would have caught
it on day one is the one session 95 eventually made by accident: compare
`iterations` against `max_iterations`.

**THE AUDIT I SET OUT TO DO.** Tier 1 had never been checked for capped
solves. It came back clean, for a structural reason worth keeping: Tier 1's
`converged` means the rest detector fired — peak deflection stable across a
window — so False means the budget ran out, plainly. Tier 2's is a post-hoc
residual check that cannot see why the solve stopped. Tier 2's flag answers
"is the residual small"; Tier 1's answers "did it stop moving", and reading
the first as the second is the root of everything above.

Six Tier 1 solves in the default selection, three on their budget, all three
deliberate — a backend comparison held at 10 steps so the kernels are compared
step-for-step, and a metadata assertion. Both closed-form validations already
assert `converged`.

One latent gap, in a place worth caring about: the Newton's-third-law test
**discarded its solve result** and never checked rest. The law holds at rest;
a settling block carries a net force. It reaches rest at 24 of 120 steps, so
the gap is latent and the guard costs nothing today — nothing was wrong, and a
stiffer material could have made it wrong silently at a tolerance that would
not notice.

I also caught myself shipping a tautology in the new tier-flag test —
`assert tier2_converged(...) is False or True` passes unconditionally.
Replaced with session 95's measured numbers plus the complementary case that
the same residual against a smaller load is not converged.

**Written into the code:** `SOLVE_REPRODUCIBILITY` says run-to-run agreement
is not distance from the answer and carries the gtol table; `_converged` marks
its finger row as a non-solution; the cap warning points at the residual. The
third-law test asserts rest, and a new test pins the tier-flag distinction
against both implementations.

**Not done:** what the finger converges to. 1600 iterations took 8819 seconds
and did not get there. The slow tier of `test_sim.py` was audited statically
rather than by instrumented run.

2 tests hardened, 3 new tests; suite 530 passed, 78 deselected.


## Session 98 — the experiment failed and the data was already on the shelf

1.41 left two levers for the finger — far more budget, or a better-conditioned
formulation — and the cheap question before either is how iterations scale
with problem size. That also decides whether `max_iterations=400` can be fixed
by a size rule.

**My experiment for it was badly designed and produced nothing.** A
pressurised tube at four mesh sizes with `max_iterations=3000`. The first row
ran **40 minutes at three cores without reporting**, because an open-ended cap
on a problem of unknown difficulty has no bound on its own runtime. I stopped
it. The mistake is straightforward in hindsight: I set the cap generously so
the solves would converge, which is exactly what makes a probe unbounded when
they do not.

**The answer was already in the record, and better controlled than my
experiment would have been.** Session 96 built one 3790-element mesh and
reused it across four configurations — I did that for a different reason and
did not notice what it made possible:

| part | tets | load | iters | converged |
|---|---|---|---|---|
| block | 3790 | 0.5 N | **8** | True |
| block | 3790 | 0.5 N (yeoh) | 23 | True |
| block | 3790 | **40 N** | **419** | True |
| cantilever | 12925 | 0.05 N | 20 | True |
| bellows | 35897 | 20 kPa | 400 | True |
| finger | 106352 | 20 kPa | **>1600** | False |

The three block rows share a mesh, so 8 against 419 is a controlled
comparison: **52x the iterations for 80x the load at identical element
count**.

**And element count does not order the table.** 12925 elements under a light
load converges in 20 iterations, fewer than 3790 elements under a heavy one
needs at 419. Scaling `max_iterations` with mesh size — the obvious fix, and
the one I would have reached for — is the wrong model.

**Written into the code:** the cap warning tells a caller to raise
`max_iterations` but not by a size rule, and carries the measured range so the
advice has a number behind it.

**Not done, and it is the interesting part:** what actually predicts the
count. Load severity orders these six rows but amplitude does not explain
them — the block at 40 N reaches 144mm of displacement where the finger
reaches 2mm, and the finger still needs more iterations. Conditioning rather
than deformation size is the likelier driver, and nothing here measures it.
The finger's converged answer is still unknown.

1 new test; suite 531 passed, 78 deselected.


## Session 99 — I refuted my own last headline, from six points instead of two

1.43 concluded "iterations track load severity, not element count". It read
that off two controlled points — 8 iterations at 0.5 N and 419 at 40 N on one
3790-element mesh — and I wrote it into the cap warning as guidance.

**Swept properly on the same mesh, the count runs 8, 27, 1500, 22, 1500,
462.**

| force N | iters | residual | max u mm |
|---|---|---|---|
| 0.5 | 8 | 5.590e-09 | 0.6919 |
| 2.0 | 27 | 5.941e-08 | 2.8206 |
| 5.0 | **1500 capped** | 1.110e-07 | 7.4866 |
| 10.0 | **22** | 3.043e-07 | 17.1359 |
| 20.0 | **1500 capped** | 5.511e-07 | 46.1991 |
| 40.0 | 462 | 1.146e-06 | 144.5109 |

Not monotonic in load. There is no law, and the one I fitted last fire was an
artefact of having sampled only the two ends. 1.34 recorded this exact trap —
two points cannot separate a plateau from a slope — one fire before I walked
into it, which is the part worth remembering.

**The physics is smooth where the count is not.** Residual and displacement
both rise monotonically across all six rows. The 5 N capped solve sits at
1.110e-07, neatly between its uncapped neighbours at 5.941e-08 and 3.043e-07,
and its displacement sits between theirs too. It found the answer and failed
to notice. So the erratic quantity is the stopping logic, not the problem.

**That corrects something more consequential than the law.** 1.38 and 1.41
both say a capped solve stops "wherever its trajectory had reached" and is
therefore run-dependent, and I put that in the warning. Two of these capped
solves stopped at residuals *better* than the bellows' converged 2.8e-07.
Hitting the cap is not a verdict. The discriminator is distance from
tolerance, which I had already measured and written down last fire — 1.4x
against 10900x — and then failed to apply to the cap warning sitting three
lines away.

**Written into the code:** the cap warning computes the residual-to-tolerance
factor and leads with it, says hitting the cap is not itself a verdict, and
carries both the capped-but-fine rows and the capped-and-wrong one. The test
that asserted the old "run-dependent" wording now asserts the factor is
reported instead.

**Not done:** why the solver grinds to the cap at 5 N and 20 N and stops at 22
iterations at 10 N. The capped runs are *cheap* per iteration — 1500 in 9
seconds against 462 in 26 — which points at a trust region collapsed to tiny
steps that never satisfy the gradient test. That is a question about
`trust-krylov` rather than about any part, and nothing here measures it.

1 test replaced, 1 updated; suite 531 passed, 78 deselected.


## Session 100 — the erratic iteration count was the Poisson default, found by passing it wrong

1.44 left the iteration count erratic in load and unexplained, pointing at a
collapsed trust region. To show that I rebuilt the same minimisation outside
the library and recorded the residual at every iteration.

**It converged in 21, 54, 108 iterations** over the same loads where
`solve_static` had given 1500, 22, 1500. Monotone, nothing near the cap. My
reconstruction was supposed to reproduce the library and did not.

**Because I had passed a parameter wrong, and the mistake was the answer.**
`poisson_override=None` solves at the material's own `nu = 0.499`; the sweep
used `DEFAULT_POISSON = 0.45`. Re-run properly through `solve_static`, one
mesh, load swept:

| force | nu = 0.45 (default) | nu = 0.499 (material) |
|---|---|---|
| 5 N | **1500, capped** | **21** |
| 10 N | 22 | 54 |
| 20 N | 93 | 108 |

At the material's true value the count is monotone and small. At the default
it is erratic — and erratic between runs, since 20 N read 93 here and 1500
capped in 1.44's identical sweep an hour earlier.

**That inverts the reason the default exists.** `xpbd.DEFAULT_POISSON` chooses
0.45 because 0.499 halves Tier 1's cantilever accuracy, and Tier 2 inherits it
for "none of the conditioning disaster". This module's own docstring went
further: "Passing the true 0.499 is allowed and **simply costs iterations**."
It costs fewer. The naive reading — that the more incompressible problem, bulk
modulus 167x E against 3.3x, must be the harder one — is what makes this
worth writing down, because it is the reading the docstring encodes and the
one the measurement contradicts.

Worth being precise about what is compared: two different physical problems,
with different answers (7.49mm against 4.92mm at 5 N). Neither is wrong. What
differs is how hard each is to solve.

**Written into the code:** the module docstring carries the measured table and
drops the claim. **The default is unchanged** — switching it moves every Tier
2 answer and needs the closed-form revalidation `trust-krylov` was given in
1.28 before it became the default. Doing that on a hunch would repeat the
mistake this project spent 1.26 avoiding.

**Not done:** why 0.499 is better behaved. A strong volumetric penalty
plausibly regularises the energy where a weak one leaves soft modes for the
trust region to wander in. That is an explanation offered, not a measurement,
and it is flagged as such in the docstring too. The revalidation that would
let the default change has not been attempted.

1 new test; suite 532 passed, 78 deselected.


## Session 101 — the default is right, and my correction to it was as wrong as what it replaced

1.45 found Tier 2's minimisation erratic at `DEFAULT_POISSON = 0.45` and clean
at the material's true 0.499, and rewrote this module's docstring from "0.499
simply costs iterations" to "it costs fewer". It left the revalidation open,
which is the only thing that could settle whether the default should change.

**The counter-hypothesis was the obvious one and it holds.** Linear tets lock
volumetrically near nu = 0.5, and Tier 1 measured exactly that: 0.50x analytic
at 0.45 against 0.19x at 0.499. Tier 2 uses linear tets too. Against the
analytic cantilever, same mesh, only `poisson_override` changed:

| mesh | nu = 0.45 | nu = 0.499 |
|---|---|---|
| 6521 elements | **0.6929** | 0.2554 |
| 21688 elements | **0.7250** | 0.2970 |

A 2.4-2.7x accuracy loss, matching Tier 1's 2.6x. Both arms approach the
closed form from below as the mesh refines, as the tier's documented accuracy
limit says they should.

**And on this part 0.499 is also the slower arm** — 30 and 34 iterations
against 20 and 22, at four times the wall clock. On 1.45's block it was the
faster one by a wide margin. So the iteration comparison is part-dependent,
and 1.45's rewrite was exactly as overreaching as the sentence it replaced:
both generalised from a single part, in opposite directions, and I wrote the
second one having just been caught by the first.

**The accuracy table does generalise, and it is why the default exists.** The
erratic capping at 0.45 is a price paid for accuracy, not a mistake, and the
default is now settled on a measurement rather than on inheritance from Tier
1.

Worth recording about the target: `_analytic()` is `F L^3 / 3EI` and carries
no `nu`, so one number serves both arms. It omits the `FL/kGA` shear term this
project's own verification description names — at `L/H = 10` that term is
under 1% of bending and nearly `nu`-independent, so it cannot tilt the
comparison. I checked that before running rather than after.

**Written into the code:** the docstring carries the accuracy table and both
iteration results, and states that neither cost generalisation holds.

**Not done:** why 0.45 is erratic on the block. 1.45 offered a
soft-volumetric-modes story; this fire did not test it either. It is a
curiosity now rather than a blocker, because the default no longer rests on
it.

1 test replaced; suite 532 passed, 78 deselected.


## Session 102 — the gradient metric's advantage was the unconverged finger

1.33 measured `rotation_from_gradient` cutting the control floor 5.3x while
leaving the signal at 1.06x, and refused to adopt it on one mesh pair — 1.28
having already shown a single control run shipping the wrong metric. It stayed
open for nine sessions.

1.41 changed what closing it should look like. That measurement was on the
finger, and the finger's solves stop 10900x from tolerance and sit 43% from
where four times the iteration budget puts them. So the second pair belonged
on a part whose solves finish: the bellows, which stops 1.4x from tolerance.

| metric | floor | signal | control_leak |
|---|---|---|---|
| two-set | 0.2607 | -6.1243 | **4.3%** |
| gradient | 0.2473 | -5.9527 | **4.2%** |

Floor x0.95, signal x0.97, leak 4.3% against 4.2%. Nothing to choose between
them — and the two-set metric already clears its control here, so there was
nothing for the gradient metric to repair. The 5.3x floor reduction belonged
to an unconverged configuration.

The metric is not wrong. It is the more principled construction: a rotation is
a gradient, and fitting one uses every node at its true position instead of
differencing two means over sets a conforming mesh does not match. But
"principled" is not a measured advantage, and on the one part whose solves
finish there is none. It stays available and displaces nothing.

**Two corroborations fell out of the same run, and both are worth more than
the headline.**

The bellows bend reads **6.1243** here against **6.124** in sessions 79, 82
and 84 — four figures across four sessions, on a part re-meshed and re-solved
each time. The finger read 0.749, 0.7522, 0.7662 across three sessions and
moved 43% when given four times the budget. That is 1.41's division confirmed
from the other side: it bounded the damage by residual distance from
tolerance, predicted which part would reproduce, and the prediction holds.

And the bellows converged in **46 iterations** where earlier runs of the same
part at the same settings capped at 400. The nu = 0.45 erraticism of 1.45 and
1.46, once more, on a part I had been treating as the well-behaved one. It is
well-behaved in its *answer* and not in its iteration count, and those are
different things.

**Written into the code:** `rotation_from_gradient` carries the second mesh
pair, states the advantage does not generalise, and no longer asks to displace
anything.

**Not done:** whether either metric is right in absolute terms. They agree
with each other and both clear their control, which establishes agreement
rather than correctness. No closed form anchors a bend angle the way the
cantilever anchors a deflection, and nothing in this project supplies one.

2 new tests; suite 534 passed, 78 deselected.


## Session 103 — the bend metric finally has a closed form behind it

1.47 named the gap and it was the right one to name: every bend number here
rests on a metric checked against a symmetric control and against another
metric. Both establish agreement. Neither establishes correctness, and this
project's whole discipline is closed-form anchoring.

**The anchor was sitting in the cantilever the entire time.** A tip-loaded
cantilever rotates its end section by `theta = F L^2 / 2EI`, and the metric in
use — differential axial displacement across the section, over the lever arm —
*is* that rotation, `d(u_x)/dz`. Same beam, same constants as the deflection
check that has been in the suite since Tier 2 existed.

I checked the two closed forms against each other first: `theta/delta` must be
`3/(2L)`, and it came out 15.0 per m exactly. That costs nothing and would
have caught a wrong formula before it became a wrong conclusion.

| mesh | deflection / closed form | rotation / closed form |
|---|---|---|
| 6521 elements | 0.6929 | **0.7070** |
| 21688 elements | 0.7250 | **0.7356** |

**The rotation falls short by the same factor the deflection does**, within
1.4 and 1.1 percentage points, and both refine toward the closed form
together. That is the result: the shortfall belongs to the tier's shear
locking in linear tets, not to the metric. The metric reads the section
rotation faithfully and inherits the tier's accuracy instead of adding to it.

The comparison had to be framed that way to mean anything. A raw 0.71 would
have looked like a failing metric; against the tier's own 0.69 it is a
faithful one measuring a tier that under-predicts.

The two metrics also agree to four decimals — 2.0492 against 2.0492, 2.1319
against 2.1322 — on nearly balanced node sets, which is 1.47's finding turning
up again on a third part.

**Written into the code:** `rotation_from_gradient` carries the anchor, and
`report.TierEnvelope.fraction_of_closed_form` now says it is a *deflection*
fraction with rotation measured separately at 0.707 and 0.736 — so a bend
angle inherits the envelope rather than needing one of its own.

**Not done, and it bears on numbers already quoted.** The 0.71-0.74 factor is
measured on a cantilever under a tip load. Whether a pressurised bellows
under-predicts by the same factor is not established; the deformation mode
differs. If it did, the measured 6.124 deg would be about 8.3-8.7 deg of true
rotation, `BEST_MEASURED_CURVATURE` would rise from 0.204 to roughly 0.28
deg/mm, and the gripper shortfall would narrow from 15x to about 11x. That is
an extrapolation from one load case to another and I have applied it nowhere.

1 new test; suite 535 passed, 78 deselected.


## Session 104 — the shortfall is bending-specific, and the gripper answer survives either way

1.48 anchored the bend metric and then refused the tempting step: it would not
carry the cantilever's 0.71-0.74 shortfall to a pressurised bellows, on the
grounds that the deformation mode differs. That was caution rather than
knowledge. This fire measured it.

The reasoning that made it testable: locking is a *bending* failure. A linear
tet has a constant deformation gradient, cannot bend, and fakes it by
shearing. Under pressure a thick shell deforms by membrane and volumetric
action, and that failure has nothing to bite on. The Lame thick-wall sphere is
a closed form under pressure — and it is the one `test_sim.py` already
validates Tier 1 against, so the target needed no inventing.

| load case | closed form | fraction |
|---|---|---|
| cantilever, tip load | `F L^3 / 3EI` | 0.725 |
| cantilever tip rotation | `F L^2 / 2EI` | 0.736 |
| **thick-wall sphere, pressurised** | **Lame** | **0.955** |

**95.5% under pressure against 72% in bending.** The shortfall is
bending-specific and 1.48's refusal was correct.

**The opposite extrapolation would be no better, and that is the part worth
being careful about.** A bellows bends *because* it is pressurised — one side
extends more than the other — so it is neither pure case, and I could just as
easily have swung to 0.955 and declared the correction small. What the two
closed forms actually give is a bracket:

| assumed fraction | implied true bend | deg/mm | gripper gap |
|---|---|---|---|
| 0.725 (bending) | 8.45 deg | 0.282 | **10.7x** |
| 0.955 (pressure) | 6.41 deg | 0.214 | **14.0x** |

**The gripper conclusion survives the whole bracket** — an order of magnitude
short at either end. That is a better outcome than pinning the factor down,
because it shows the Phase 1 answer never depended on it. Four sessions of
correction to the finger, the metric and the envelope have not moved it.

**Written into the code:** `TIER_ENVELOPES["tier2"]` names bending in its
basis and carries the pressurised 0.955 so the 0.71-0.75 cannot be read as the
whole story, and `fraction_of_closed_form` records the mode dependence and
that a part deforming by both sits between, unresolved.

**Not done:** where a pressurised-and-bending part actually falls. P2 elements
would settle it directly — they do not shear-lock, so a P2/P1 ratio on the
bellows measures its own locking — but `solve_accurate` records a *cantilever*
at 400 elements costing over half an hour of CPU, and the bellows needs tens of
thousands of elements. I did not attempt it and would not inside a fire.

Both Lame solves ran to the 1500 cap while converging to small residuals: the
nu = 0.45 erraticism of 1.45 through 1.47, seen a fourth time and now
unremarkable.

1 new test; suite 536 passed, 78 deselected.


## Session 105 — an hour spent confirming the groove-count axis is out of reach

1.25 left groove count as the last unswept design axis, after three minimisers
failed on its controlled row. All three ran at `nu = 0.45`. 1.45 later found
`nu = 0.499` converging in 21/54/108 iterations on a block where 0.45 capped,
so that lever had never been pointed at this sweep and was the last one
available. Pointing it there was the right call and it did not work.

**The controlled row ran 47 minutes and 4953 seconds of CPU without producing
a result**, at a 1500-iteration cap, and I stopped it. The record now reads:

| session | minimiser | nu | outcome |
|---|---|---|---|
| 1.25 | Newton-CG | 0.45 | stalled, 1.473 deg |
| 1.25 | trust-ncg | 0.45 | stalled, 0.011 deg |
| 1.25 | trust-krylov | 0.45 | stalled, 0.018 deg |
| here | trust-krylov | **0.499** | **no result in 47 min** |

The three stalled answers span 130x and every one carries `converged=False`.
They are four different wrong numbers, not a measurement with error bars.

**So I am closing the axis as unreachable rather than leaving it open as
untried**, and that distinction is most of the value in this fire. An item
recorded as "not yet measured" invites a fifth attempt; this one has now taken
parts of two sessions and produced nothing. Recording *why* it is hopeless is
worth more than recording that it is undone.

I set the comparison up to stay legitimate even so: every count would have
been solved at the same `nu`, so the ranking would hold despite 1.46's
measured 2.4-2.7x accuracy cost at 0.499, and nothing from the run could be
quoted against 1.24's 6.124 deg. That framing was right and got no data to
apply it to.

**What is known about the axis is geometric and never needed the sweep.**
`deepest_legal_groove` shows the bore binding to count 3 and the merge rule
taking over at 4, so any count above 3 forces a shallower groove — and depth
spans 8.8x where spine angle spans 2.9x. High counts spend the strongest
lever. That argument stood in 1.25 and stands now.

**Written into the code:** `asymmetric_bellows` records which counts have been
solved and carries the four-configuration failure table, so a caller reaching
for `count=2` learns it immediately rather than over an hour.

**Not done:** 1.25's registered linearity prediction — whether bend is linear
in groove count — is untested and now looks untestable with these tools.
Phase 1's answer is unaffected: it rests on the depth and spine sweeps, both
measured, and 1.49 showed the gripper conclusion surviving a 30% correction in
either direction.

1 new test; suite 537 passed, 78 deselected.


## Session 106 — both convergences, and the rest flag that hid it

Phase 1 is closed: 1.24 answered the gripper question, 1.49 showed the answer
surviving the whole correction bracket, 1.50 closed the last design axis as
unreachable. Its remaining items are explicitly low-value or untestable, so
this fire moved to Phase 2, where 2.3 left a sharp question: the substep
dependence is a convergence deficit rather than a formulation defect — *which*
convergence?

2.3 recorded why its own attempt failed: raising iterations shrank the spread,
"which looks like the inner solve, except the 4-substep arm never reached rest
at either setting". So I required rest on every row and discarded anything
that did not settle.

| iterations | n=4 | n=8 | n=16 | n=32 | spread |
|---|---|---|---|---|---|
| 25 | 16.593 | 4.909 | 2.029 | 1.515 | **90.9%** |
| 100 | 4.776 | 2.003 | 1.527 | 1.339 | **72.0%** |

**Both, and they are coupled.** Quadrupling iterations moves n=4 by -71.2% and
n=32 by -11.6%: the inner solve is badly short at coarse substeps and nearly
converged at fine ones. Yet the substep spread survives quadrupled iterations
at 72%. A larger `sub_dt` makes `alpha/dt^2` smaller, the constraints stiffer,
and each substep's inner solve harder — so a coarse substep count is penalised
twice, once by the time discretisation and once by an inner solve it has made
difficult. 2.3's reading was ambiguous because both readings were true.

**And my own premise was wrong, which is the part worth keeping.** I designed
this around "require rest and the comparison is clean". Every row reported
`converged=True` — including n=4 at 25 iterations, settling at 16.593 against
a converged 1.339, twelve times out. The rest detector says the deflection
stopped changing between steps, not that it is right; a uniformly
under-converged step sequence is perfectly stable at a wrong value. 2.3's
"requiring rest was the whole difficulty" is true of its damping test and does
not carry here.

I noticed because the numbers were absurd before I trusted them: a 60mm beam
deflecting 16.6mm under a load that gives 1.3mm when converged is not a
plausible answer, whatever the flag says.

**Written into the code:** `MIN_USEFUL_SUBSTEPS = 16` carrying the measured
table, and `XPBDSolver` warns below it — saying that iterations cannot buy a
coarse substep count back and that `solve_to_rest` will report converged
regardless. Silent at both presets and at the floor.

**Not done:** the worst arms here sit at 28% of the beam length, well into
large deflection, while the converged corner is small-deflection. The ordering
is unaffected — same load throughout — but the spread magnitudes are inflated
by that, and a lighter load would separate the two effects. Nothing here
re-derives whether the presets' particular (substeps, iterations) pairs are
optimal; only that raising them together, which both do, is why they behave.

2 new tests; suite 539 passed, 78 deselected.


## Session 107 — testing my own caveat, which turned out not to bite

2.4 closed the question of which convergence causes XPBD's substep dependence
— both, coupled, because a larger `sub_dt` makes the constraints stiffer and
the inner solve harder. It also recorded a weakness in its own evidence: the
worst arm sat at 16.6mm on a 60mm beam, 28% of length and well into large
deflection, while the converged corner was small-deflection. The spread
magnitudes might have been a regime difference rather than convergence.

That is a caveat worth testing rather than carrying, and it is cheap: run the
identical grid at a tenth the load.

| quantity | load 0.02 | load 0.002 |
|---|---|---|
| spread at 25 iterations | 90.9% | **91.3%** |
| spread at 100 iterations | 72.0% | **71.7%** |
| iterations x4 at n=4 | -71.2% | -72.7% |
| iterations x4 at n=8 | -59.2% | -59.2% |
| iterations x4 at n=16 | -24.7% | -24.3% |
| iterations x4 at n=32 | -11.6% | -11.0% |

Every relative figure survives to within about a point. **The caveat was real
to raise and does not bite.**

The direct test is better than the agreement, though. If geometric
nonlinearity were inflating the coarse arms, their heavy/light ratios would
depart from the fine ones. Across all eight cells the ratio spans **9.47x to
9.98x** against a load ratio of 10 — the response is linear even through the
arm that deflects 28% of the beam. Exactly one cell shows any nonlinearity at
all, the 16.6mm one at 9.47x, and the other seven sit within 1.4% of each
other.

I got the shape of that distribution wrong on the first pass and a test caught
it: I asserted the non-outlier cells were all above 9.9, and one sits at
9.864. It is the *most* converged corner, n=32 at 100 iterations, where the
light-load deflection is smallest and a relative rest tolerance leaves
proportionally more room. Corrected in both the test and the constant's
documentation rather than loosened.

**The practically useful half** is that the error is a fixed *relative* error.
A caller might reasonably assume a gentle load sidesteps a coarse substep
count — it does not, and the solver's warning now says so.

**Written into the code:** `MIN_USEFUL_SUBSTEPS` carries the two-load
comparison and the linearity check; the warning states the error is relative.

**Not done:** both grids are one beam, one material, one mesh, with load as
the only axis varied. Whether the coupling has this shape on a pressurised
part rather than a tip-loaded beam is untested. 2.3's fixed-point derivation
has `sub_dt` cancelling regardless of the load path, so there is reason to
expect it — which is an argument and not a measurement.

1 new test; suite 540 passed, 78 deselected.


## Session 108 — the coupling is milder under pressure, and my prediction was wrong

2.5 left one gap: both substep grids were a tip-loaded beam. Whether the
coupling holds on a pressurised part was untested, and it matters because
every Tier 1 pneumatic result in this project is a pressurised part. 2.3's
fixed-point derivation says `sub_dt` cancels regardless of load path — an
argument, not a measurement.

The Lame thick-wall shell was the right subject twice over: pressurised, and
carrying a closed form, so the run measures the coupling *and* which corner is
right. The beam grid could only show that its corners disagreed.

| iterations | n=4 | n=8 | n=16 | spread |
|---|---|---|---|---|
| 25 | 5.027x | 1.574x | 1.143x | **78.0%** |
| 100 | 1.161x | **1.029x** | 1.119x | **11.4%** |

**The shape does not transfer, which refutes what I registered.** At 25
iterations it matches the beam well — 78.0% against 90.9%, coarse substeps
over-predicting and converging as substeps rise. At 100 it comes apart: 11.4%
where the beam still had 72%, and the residue is non-monotonic scatter rather
than a trend. The iteration sensitivity collapses far faster: -76.9%, -34.6%,
-2.1% against -71.2%, -59.2%, -24.7%.

So on a pressurised part iterations largely substitute for substeps, and on a
bending part they do not.

**That lines up with something measured on the other tier entirely.** 1.49
found Tier 2 reaching 0.72 of closed form in bending against 0.955 under
pressure. Two tiers, two unrelated mechanisms — P1 shear locking there,
substep/iteration coupling here — and bending is the hard mode in both. I did
not go looking for that and it is the most interesting thing in the fire.

**Rest fired at the floor on every single row.** All eight rested at exactly
25 steps, `REST_MIN_STEPS + 1`, while spanning 5.03x to 1.03x of the closed
form. A row 400% wrong reported rest at the earliest step it was permitted to.
2.4 established that rest is necessary and not sufficient; this is the
sharpest instance yet, because on the beam the bad rows at least took longer
to settle.

**Written into the code:** `MIN_USEFUL_SUBSTEPS` carries the pressurised
comparison and states the floor is bending-derived and conservative under
pressure — 8 substeps with 100 iterations already reaches 1.03x of closed
form. `REST_MIN_STEPS` records that firing at the floor is not evidence of a
settled answer, with the 5.03x-to-1.03x span as the demonstration.

**Not done:** `n=32` at 100 iterations. Its 25-iteration counterpart took 573s
and the 100-iteration row was past 20 minutes when I stopped it; the
conclusion rests on the spread across n=4-16 and a fourth point could only
refine it. And this suggests the `accurate` preset's 32 substeps may buy
nothing over 16 on a pressurised part, which is exactly the kind of claim that
needs its own measurement rather than an inference from three cells.

2 new tests; suite 542 passed, 78 deselected.


## Session 109 — measuring an inference I had left in the ROADMAP, and finding it backwards

2.6 ended with a guess dressed as a next step: the `accurate` preset's 32
substeps "may buy nothing over 16 on a pressurised part, which needs its own
measurement rather than an inference from three cells". Writing that down was
right. The guess was backwards.

The 2x2 on the Lame shell, presets as opposite corners so each knob moves
alone:

| substeps | iterations | preset | /Lame | err | sec |
|---|---|---|---|---|---|
| 16 | 12 | `preview` | 1.4507 | **45.1%** | 139 |
| 16 | 25 | | 1.1432 | 14.3% | 289 |
| **32** | **12** | | **1.0998** | **10.0%** | **276** |
| 32 | 25 | `accurate` | 1.1062 | 10.6% | 574 |

**Substeps are the only knob that buys anything at the top end.** They help at
both iteration counts; iterations help only at 16 substeps. At 32, going 12 ->
25 moves the answer 0.6 points the *wrong* way — inside what a relative rest
tolerance resolves — for 2.1x the wall clock. `(32, 12)` is the whole of
`accurate` in half the time.

The equal-cost row is the one I would actually act on: **`(32, 12)` at 276s
beats `(16, 25)` at 289s**, 10.0% against 14.3%. Same budget, better answer,
and the presets don't offer that corner.

**I predicted the opposite, and so had 2.6, in the other direction.** I
registered that the iteration axis would dominate; 2.6 had inferred substeps
were the dead weight. Two contradictory predictions from the same three cells,
both wrong. What 2.6 actually measured — iterations substituting for substeps
— is true at 16 substeps and fewer and does not survive to 32, which is the
kind of boundary a three-cell inference cannot see.

**The grid reproduces across sessions.** 2.6's n=16-at-25-iterations cell and
this run's `(16, 25)` are both **1.1432**, from separate runs. I checked that
before trusting anything else here, because a 2x2 that only agrees with itself
proves nothing.

**And the preset documentation is measured on the wrong benchmark.**
`QUALITY_LEVELS` annotates `preview` as "~20% too compliant" and `accurate` as
"~5% of analytic" — both from the uniaxial-tension test. Under pressure they
are 45.1% and 10.6%, about 2x out in each case. The direction transfers, the
magnitude does not. That matters because every Tier 1 pneumatic result in this
project is a pressurised part, so the preset name has been over-promising on
exactly the load case the library is for.

**Written into the code:** `PRESSURISED_PRESET_ERROR` carries the per-preset
measured error, the full 2x2 and the knob isolation; `QUALITY_LEVELS` states
its own figures are uniaxial and points at it.

I also found a defect I introduced in 2.4: the `MIN_USEFUL_SUBSTEPS` block had
been inserted between `QUALITY_LEVELS`' `#:` comment and its assignment, so
since then the preset documentation had been attached to the wrong constant.
Moved below.

**Not done, and it is the interesting thread:** neither preset pair looks
efficient under pressure. 2.6's `(8, 100)` reached **1.029x** — better than
every cell here — at the same nominal projection count as `accurate` (800),
and at 8 substeps, *below* `MIN_USEFUL_SUBSTEPS`. Different runs, not a
controlled comparison, so it is a lead and not a result. But if it holds, the
efficient direction under pressure is fewer substeps and many more iterations
than either preset offers, and a floor derived from bending is steering
pressurised work away from its best corner. 2.6's unmeasured `n=32` at 100
iterations is the cell that would settle it.

2 new tests; suite 544 passed, 78 deselected.


## Session 110 — the best number in the record was a crossing

2.7 left a lead I thought was worth acting on: 2.6's `(8, 100)` reached
1.0288x of the Lame closed form, better than every cell of the preset 2x2, at
8 substeps — below `MIN_USEFUL_SUBSTEPS`. Acting on it would have meant
relaxing the floor for pressurised parts.

It reproduces to four figures across three separate runs. That is not the same
as being right, and this fire is the clearest instance of that distinction the
project has produced.

2.6's 100-iteration row is non-monotonic *through* 1.0 — n=4: 1.161, n=8:
1.029, n=16: 1.119 — which is the cancelling-errors signature. Lame is linear,
so a converged solve has a pressure-independent ratio. That is a cheap,
decisive test.

| corner | 2 kPa | 20 kPa | change | strain at 2 kPa |
|---|---|---|---|---|
| `(8, 100)` | 0.8297 | 1.0288 | **-19.4%** | 0.36% |
| `(32, 12)` | 0.9226 | 1.0998 | **-16.1%** | 0.40% |

**Both corners sweep through 1.0.** 1.0288 is where that corner crosses at
that pressure. The floor stays at 16.

**And the ranking reverses.** At 20 kPa `(8, 100)` is 2.9% out against
`(32, 12)`'s 10.0%; at 2 kPa it is 17.0% against 7.7% — three times apart at
both ends, in opposite directions. That is the part with teeth: 2.6 and 2.7
both ranked solver settings at a single pressure, and the ranking is an
artifact of that pressure. Nothing in either session flagged it, including me
last fire, when I wrote the 2x2's error figures into the code as though they
characterised the presets.

**Which end is trustworthy is the opposite of which end looks good.** Lame is
small-strain linear: most valid at 2 kPa (0.4% strain), least at 20 kPa
(4.4%). At the pressure where the closed form is in its own domain, Tier 1
under-predicts by 8-17%. The good agreement sits where the target is least
entitled to be believed — which is a general warning about this whole line of
work, not a fact about one corner.

**My prediction was wrong in its mechanism, not just its size.** I predicted
the ratio would climb as the load fell, blaming hyperelastic stiffening at
4.4% strain being scored against a linear form. Stiffening depresses the
high-pressure reading; the high-pressure reading is the high one. It fell
instead. So the mechanism is refuted and what remains is a positive,
load-growing compliance error on top of a roughly load-independent
under-prediction.

**Written into the code:** `LAME_RATIO_BY_PRESSURE` carries the sweep, the
reversal and the domain-of-validity note; `PRESSURISED_PRESET_ERROR` is
labelled a 20 kPa figure rather than a preset accuracy; and the sentence in
`MIN_USEFUL_SUBSTEPS` that would have licensed going below the floor under
pressure — "16 is conservative under pressure, where 8 substeps and 100
iterations already reach 1.03x" — is gone, replaced by the crossing that
disproves it. I wrote that sentence two fires ago.

**Process:** the first attempt ran 20+ minutes with no output at
`max_steps=3000`; at ~24s/step that cap is a 19-hour run. Killed, re-run
bounded at 60 steps with the step count printed. The light `(8, 100)` row
rested at 55 steps where every row in 2.6 rested at 25, so the bound was doing
real work rather than trimming a settled answer.

**Not done:** where the crossing falls and whether it moves with mesh
resolution — two pressures a decade apart establish it exists and bracket it,
they do not locate it. The mechanism behind the small-strain under-prediction
is unidentified, and whether it is the same effect as Tier 1's separately
recorded pressure under-prediction is untested.

2 new tests; suite 546 passed, 78 deselected.


## Session 111 — the benchmark under three sessions was the wrong problem

`TIER1_PRESSURE_UNDERPREDICTION` exists because a number of exactly this kind
was wrong once before — it read `(2.0, 4.4)` "over-predicts" and was really
`(0.09, 0.13)` "under-predicts". What caught it was an invariance, not a
better solve: on a spherically symmetric problem displacement is purely
radial, and Tier 1's non-radial motion exceeded its own radial mean.

I went looking for something else entirely. That constant says Tier 1 lands at
0.09-0.13x of a pressure closed form; 2.8 had just measured 0.83-0.92x on a
pressurised shell. An 8x disagreement between two numbers in the same repo is
worth an hour on its own. The reconciliation turned out to be that one of them
was measuring the wrong problem, and it was mine.

2.6, 2.7 and 2.8 all score a mean outer growth against Lame on a shell
anchored by a `FixedSupport` **box across its bottom**. Lame assumes spherical
symmetry. I never ran the invariance that had already caught this once.

| polar angle | 0-30 | 30-60 | 60-90 | 90-120 | 120-150 | 150-180 |
|---|---|---|---|---|---|---|
| ratio, 20 kPa | 2.089 | 1.804 | 1.402 | 0.868 | 0.316 | **0.059** |
| ratio, 2 kPa | 1.891 | 1.549 | 1.204 | 0.728 | 0.216 | **0.028** |

**35x pole to pole at 20 kPa, 68x at 2 kPa — and the mean lands at 1.084 and
0.921.** Non-radial rms was 0.82x and 1.05x of the radial mean on a problem
where it is exactly zero. Three sessions read "within 10% of a closed form"
off the average of a field the clamp had bent from 2.09x at the free pole to
0.059x at the support.

Anchoring the whole outer surface instead — `Selector("sphere", {...,
"outside": True})`, which exists for this and says so in its docstring:

| | clamped | symmetric |
|---|---|---|
| ratio at 20 kPa | 1.0839 | 0.4516 (capped, a bound) |
| ratio at 2 kPa | 0.9206 | 0.4818 |
| load dependence | **-16.1%** | **+6.7%** |
| pole-to-pole spread | 35x / 68x | 2.0x / 1.9x |

**2.8's crossing was substantially the clamp.** Its conclusion — the agreement
was never accuracy — stands and was understated. Its diagnosis was wrong, and
so was the mechanism I registered last fire and the one I registered before
that. Three predictions, three misses, and the measurement that settled it was
a five-line invariance I could have run in session 106.

**What survives:** the growth figures reproduce to four figures across three
runs, and relative comparisons between settings on identical geometry still
describe the solver. What does not: every "N% from the closed form", including
the `PRESSURISED_PRESET_ERROR` figures I wrote into the code two fires ago.

**A real number fell out.** On the symmetric setup Tier 1 reaches 0.45-0.48x
at resolution 16 against 0.09-0.13x on record at 10-12 — the shortfall narrows
with resolution, roughly 2x rather than 8-11x. That reconciles the two numbers
I started the fire over. The incoherence does not narrow: non-radial rms is
still 2.4-3.6x the mean at 16, so the finer mesh moves the average toward the
closed form without making any node's displacement mean anything.

**Written into the code:** `CLAMPED_SHELL_POLAR_SPREAD` (the polar table and
the lesson), `TIER1_PRESSURE_BY_RESOLUTION` (the trend), a retraction on
`PRESSURISED_PRESET_ERROR`, a correction on `LAME_RATIO_BY_PRESSURE`, and the
runtime pressure warning now names the fix — anchor the whole outer surface —
and warns that a one-sided support produces a mean near 1.0 that reads as
agreement.

**Not done:** the symmetric 20 kPa row hit its 60-step cap without resting, so
0.4516 is a lower bound. Why the symmetric setup is *less* coherent in
relative terms is unexplained. Whether the resolution trend continues past 16
is unmeasured.

3 new tests; suite 548 passed, 78 deselected.


## Session 112 — auditing the measurement before explaining it, and killing two of my own corrections

Last fire ended with me noting a pattern: I keep proposing mechanisms for a
discrepancy instead of first checking whether the measurement is well posed.
2.9 left exactly that kind of bait — "why is the symmetric setup *less*
coherent than the clamped one?" — so this fire audited the number first.

Three candidate corrections came out of it. Two are wrong, and both were mine.

**A. "The mesh is not the nominal shape."** Free to check, no solve: the
selector bands hold nodes at 11.665-14.843 mm (nominal 14) and 19.049-22.191
(nominal 20), means 13.616 and 20.511. That reads as an effective wall of
6.9 mm against 6.0, a closed form **1.170x** the one in use, and a 17%
systematic under every ratio in 2.6-2.9. I had the correction written before I
checked it.

**Volume refutes it.** Summing tet volumes: 22134.8 mm^3 against a nominal
22016.3, **1.005x** at resolution 16 and 0.980x at 12. The meshed body is the
nominal body. Volume is the right invariant because it does not care how nodes
are sampled, and node sampling was the whole error — the mean of a *band* is
not a surface radius. Solving the outer radius from volume gives 19.839 mm and
a correction of **1.045x**. Tier 1 moves 0.4821 -> 0.4615, not to 0.412.

That is the second time in two fires that a plausible correction of mine died
to a cheap invariance, and both times the invariance took under two minutes.

**B. "The incoherence is a rigid drift."** A good candidate on paper: a rigid
translation gives non-radial rms 0.82x its own size with a radial mean of
exactly zero, so it mimics incoherence while contributing nothing to the
quoted number. Refuted by decomposing the field — the cavity's rigid
translation is 0.0027 mm and explains **1.0%** of the variance; removing it
moves non-radial rms from 2.39x to 2.37x the mean. So Tier 1's incoherence is
genuine per-node scatter, and 2.9's question is still open with one fewer
answer available.

**C. "A radius band is not a surface."** This one holds and is the fire's real
result. `radius < inner + 1.0` is a band containing interior nodes, and `u(r)`
is not flat across it — it is exactly zero at the anchored outer surface:

| r mm | 14.00 | 14.25 | 14.50 | 14.75 | 15.00 |
|---|---|---|---|---|---|
| u(r), % of surface | 100.0 | 93.8 | 87.8 | 82.1 | **76.7** |

A node 1 mm into the wall genuinely moves 76.7% as far as one on the surface.
The band mixes true displacements differing by 23% and biases the mean down,
then scores it against `u(a)` — one particular value from that range.

**Written into the code:** `PRESSURE_BAND_DISPLACEMENT_DROP` with the profile
and the fix, `REFUTED_PRESSURE_CORRECTIONS` with both dead candidates and the
numbers that killed them, and the runtime pressure warning now says to score
per node against each node's own rest radius.

Recording the refutations in code rather than only here is the point: both are
easy to re-derive from the same observations, and a future fire that
rediscovers "the mesh is 17% off" should meet the volume check immediately.

**Not done:** the per-node rescoring is specified but not applied — it needs
the displacement field from each benchmark solve, and every recorded figure
would shift upward by an unmeasured amount. Tier 1's incoherence is still
unexplained with both obvious candidates eliminated. 2.9's capped 20 kPa row
is still a lower bound.

3 new tests; suite 550 passed, 78 deselected.


## Session 113 — applying the fix I specified, which reversed my own conclusion

2.10 ended by describing the per-node fix and not doing it. That is the worst
place to stop: the docs then claim the recorded numbers are biased without
saying by how much, and — as it turns out — with the direction wrong.

**Built `softcad/sim/closed_form.py`**: `shell_displacement` for both boundary
conditions (anchored outer and traction-free are different problems, and
2.6-2.8 mixed them), `score_shell` comparing each node against the closed form
at its own rest radius, and `band_mean_ratio` reproducing the old recipe so
the gap between them stays measured.

**The decisive check runs no solver.** Hand both the exact analytic field:

| scorer | on the exact field |
|---|---|
| `score_shell` | **1.000000** (sd 2.3e-14) |
| `score_shell`, half the field | **0.500000** |
| `band_mean_ratio` | **1.1202** |

A scorer that cannot return 1.0 on the closed form scores nothing. The old
recipe misses by 12.0% on an answer that is exactly right, and no solver was
involved, so the figure cannot be contaminated by one.

**2.10 had the sign backwards, and I shipped it.** I recorded that the band
biases the mean *down*, because the extra nodes sit outward in the wall where
`u` is smaller. They do not — the band's nodes are centred at 13.616, mostly
*inside* 14, where `u` is larger. The 23% drop across the band was right
arithmetic attached to the wrong population. I reasoned about which nodes were
in the band instead of looking at their radii, which I had already printed in
the previous fire.

**The bias is not a fixed factor.** The real 2 kPa solve gives **1.0608**
against the exact field's 1.1202, because it depends on how the measured field
is distributed across radii. So there is no single correction to apply to the
recorded numbers, only a range.

| | band mean | per node |
|---|---|---|
| Tier 1, res 16, symmetric, 2 kPa | 0.4818 | **0.4542** |

**The bigger finding is the scatter.** Per-node sd is **0.5061** on a mean of
0.4542 — 111% of it, over 398 nodes. The band mean concealed that by averaging
first. It was not merely biased; it reported a central value for a
distribution with no useful centre, which is exactly the failure the 35x
pole-to-pole spread showed in 2.9 by a different route. Three fires have now
found the same shape of error three ways.

**Written into the code:** the module; `BAND_MEAN_BIAS_ON_EXACT_FIELD` with
both bias figures, the corrected value and the scatter; the sign correction on
`PRESSURE_BAND_DISPLACEMENT_DROP`. `score_shell` refuses to speak for a region
it cannot resolve — near an anchored surface the expectation is exactly zero,
so those nodes are dropped and dropping most of them warns. A test caught that
the drop threshold was originally scaled to the *selection's* peak, which let
a sliver hard against the anchor pass by being uniformly negligible; it now
references the peak over the whole shell.

**Not done:** only the resolution-16 symmetric 2 kPa figure is rescored. The
clamped figures from 2.6-2.8 are not worth rescoring — their boundary
condition is wrong independently and per-node scoring cannot repair that.
Tier 1 still has no per-node pressure number worth quoting at any resolution,
and why its motion is incoherent remains 2.9's open question with both obvious
candidates eliminated.

4 new tests; suite 553 passed, 78 deselected.


## Session 114 — testing a hypothesis the codebase had already written down, and finding it unanswerable here

2.11 left Tier 1 with no per-node pressure number: mean 0.4542, sd 0.5061 —
scatter 111% of the mean. Two candidates were already dead (rigid drift at
1.0% of variance, effective geometry refuted by volume). A third was sitting
in `MIN_LOADED_VALENCE`'s own docstring, written long ago and never checked
against the per-node ratios: a node on too few tets "becomes the peak
displacement without meaning anything".

The control was free — `score_shell` returns sd 2.3e-14 on the exact analytic
field, so it has no valence dependence by construction and any correlation
found in a solve is the solver's.

| valence | n | mean | sd | sd/mean |
|---|---|---|---|---|
| 1-3 | 36 | 0.1165 | 0.4314 | **3.70** |
| 4-7 | 54 | 0.4193 | 0.4011 | 0.96 |
| 8-11 | 126 | 0.4464 | 0.4407 | 0.99 |
| 12-15 | 80 | 0.4478 | 0.5084 | 1.14 |
| 16+ | 102 | 0.6065 | 0.5845 | 0.96 |

Low-valence nodes are genuinely disordered, and filtering them changes almost
nothing: sd/mean 1.03 at valence >= 4 and 1.04 at >= 12, against 1.11
unfiltered. Valence explains 19.5% of the variance. My registered prediction
was that it would explain a large share and that sd/mean would fall well below
1.0 among well-connected nodes. It does not.

**Then the trend turned out not to be a valence trend.**
`correlation(valence, radius) = +0.953` on this mesh — mean radius rises
12.288 -> 14.700 straight across those bands. The ratio divides by `u(r)`,
which varies steeply with radius, so the two hypotheses are one variable here
and the experiment cannot separate them. Part of the under-shoot is arithmetic:
low-valence nodes have a mean expected displacement 1.41x the rest, deflating
their ratio by 1/1.41 before the solver does anything. The sign was the clue —
those nodes move *less*, where the recorded mechanism says they should move
more, and a mechanism predicting the opposite of what you see is worth
checking for a confound before it is worth believing.

**A separate defect surfaced on the way.** Those 36 nodes sit at mean radius
12.288 mm, 1.7 mm inside a nominal 14 mm cavity, where there is no material
and `u(r)` is extrapolation — which fails silently, returning a larger
expected value and quietly deflating the ratio. Across the whole selection
**73% of the nodes called "the cavity" are inside the nominal cavity radius**.
That is consistent with 2.10's volume result rather than contradicting it: the
volume is nominal to 0.5% because both surfaces shift inward together.

**Excluding them is correct and is not a correction.** In-band scoring moves
the mean 0.4542 -> 0.6080 and sd/mean 1.11 -> 0.95. That reads as progress
until you notice the 108 surviving nodes are essentially the 102 nodes of the
top valence band at 0.6065 — the collinear variable again, one selection
effect seen twice. I nearly wrote it up as a second, corroborating result.

**Written into the code:** the material-band exclusion with a warning, checked
to leave the exact field at 1.000000 (sd 2.1e-14) — a guard that moves a
known-correct answer is a bug. And `USABLE_SCATTER = 0.5` with
`ShellScore.usable`, set well below 1.0 on purpose: my first version used 1.0,
which would have declared 0.95 usable and 1.03 not, a distinction this data
cannot support.

**Not done:** the scatter is unexplained after four candidates. Separating
valence from radius needs a mesh where they are not collinear, and this
geometry cannot provide one — a faceted cavity puts poorly-connected nodes at
small radius by construction. A sphere-conforming mesh would decorrelate them.
Not attempted.

3 new tests; suite 555 passed, 78 deselected.


## Session 115 — the second solver, and a user-facing number that does not reproduce

2.12 ended pointing at a sphere-conforming mesher to decorrelate valence from
radius. That is a large build with an uncertain payoff, and there was a
cheaper test of the same question sitting unused: **run the other solver on
the same nodes.** Tier 1 and Tier 2 fail differently by construction, so if
the faceted mesh produces the scatter both should show it.

Identical mesh, cavity nodes, boundary conditions, load and scoring:

| tier | n | mean | sd | sd/mean | non-radial | sec |
|---|---|---|---|---|---|---|
| 1 | 60 | 0.5920 | 0.6217 | **1.05** | 1.740 | 144 |
| 2 | 60 | 1.2052 | 0.1762 | **0.15** | 0.247 | 4 |

**7.2x tighter, 7.0x more coherent.** The mesh does not produce the scatter
and neither does the scoring: it is Tier 1's position projection. Five
sessions of candidates — rigid drift, effective geometry, valence, the
extrapolated nodes — all asked what was wrong with the measurement. The
question that resolved it asked which component was at fault, and cost one
four-second solve.

**Then the verification anchor failed, which is the more consequential half.**
I chose resolution 12 precisely so the run had a recorded number to reproduce
before its new measurement counted for anything.
`TIER1_PRESSURE_UNDERPREDICTION` says 0.09-0.13 there; I got 0.5920. My first
thought was that this is the scoring method, since I score per node and the
record used a band mean. `score_shell` returns both, so that is directly
checkable:

| tier | per-node in-band | band mean (old method) | recorded |
|---|---|---|---|
| 1 | 0.5920 | **0.7572** | 0.09 |
| 2 | 1.2052 | **1.3169** | 0.79-0.82 |

**It is not the method.** The old method on this setup gives 0.7572 against a
recorded 0.09, 8.4x out. So the docstring's description omits something that
mattered, and I cannot tell what from here — resolution 10 rather than 12, a
different cavity-node selection, another material or pressure.

That matters because the pair is quoted in a runtime warning on **every**
pressure solve, telling users Tier 1 is 8-11x off a closed form. My best
attempts to reproduce it say roughly 0.6-0.76. The warning now says the figure
does not reproduce and should be read as a direction rather than a magnitude.
I have not changed the constant's value — I cannot show the record wrong, only
that it does not follow from its own description, and overwriting a measured
number with my own non-reproduction would be the same error in reverse.

**Written into the code:** `TIER_SCATTER_ON_ONE_MESH` with the two-tier
comparison — deliberately a within-run controlled result, so it stands
independent of the disputed figure; the non-reproduction in
`TIER1_PRESSURE_UNDERPREDICTION`'s docstring with both rebuilt numbers; and
the softened warning. The coherence half of that warning is supported by the
table above and stays stated plainly.

**Not done:** which setup difference explains the gap — resolution 10 is the
obvious first thing to try. Tier 2 reads 1.2052, over-predicting per node by
21%, unexplained and not the subject here. And what inside Tier 1's projection
produces the scatter is still unknown; this fire establishes only which
component owns it.

3 new tests; suite 558 passed, 78 deselected.


## Session 116 — Mary's build instructions, and contact reaches the feature tree

`instructions_mary.md` arrived in commit `23f7585` (blob `7426bed`), an audit
of the repo at `d308abe`. Its central finding is that the physics for
environment interaction is finished, tested and unreachable: `Contact`,
`SelfContact`, `payload_capacity` and `grip_envelope` all exist in
`softcad/sim/` and appear nowhere in `softcad/tree/`, `softcad/api/` or
`frontend/src/`.

Its diagnosis of why is worth recording in full, because it is about this log:
the rubric these sessions ran against "is five rules, all answering *how do I
know this number is right?* ... nothing in it points at a user." Sessions
88-110 are 21% of the project and added no user-facing capability. Having
written most of those entries, I think that is accurate. The instructions are
folded into ROADMAP.md above the Phase ordering as M-P0 through M-P6.

**This fire took the kernel half of M-P0.** The UI half is three frontend
components and does not fit in one session; the kernel half stands alone and
is what the UI needs to exist first.

Added `_obstacle_from_params` (plane/sphere/box, following the
`_sketch_from_params` precedent so an obstacle round-trips as parameters
rather than as a second tree input), `ObstacleContactNode` and
`SelfContactNode`, registered in `NODE_TYPES` and `BOUNDARY_CONDITION_TYPES`.

**Verified by invariance — and the first version of that test was worthless.**
I put the floor at z = -12. The part sags to -8.6 under gravity and never
reaches it, so both runs returned -8.61 and the assertion passed while proving
nothing. I had written the control into the probe specifically to catch this
and it caught it. With the floor moved into the part's actual path:

| | lowest node z | nodes through the floor |
|---|---|---|
| with floor at z = -6 | **-6.000** | **0** |
| without | -8.611 | 26 |

Round-trip through `to_json`/`from_json` returns both dataclasses with their
parameters, and the obstacle field is rebuilt rather than merely stored —
checked by evaluating its SDF either side of the plane and confirming negative
inside, which is the sign convention `Contact` expects.

Also pinned: all three obstacle kinds decode with the right sign, an unknown
kind raises, and **contact forces the numpy backend**. The XLA kernel has no
contact term, so adding an obstacle drops the solve off the fast path with no
visible cause. That is a test rather than a docstring because the UI has to
surface it.

**Not done:** the UI half — Toolbar buttons, ParamPanel editors carrying the
two silent-failure guards (`thickness` below mesh node spacing lets surfaces
pass between samples; `exclude_rings` below 2 inflates the part), obstacle
rendering in the viewport, and the backend notice in the solve status line.
Mary's acceptance criteria also include a `closing_gripper` self-contact
animation, which needs the UI half.

4 new tests; suite 561 passed, 79 deselected.


## Session 117 — M-P0's UI half: the nodes are now reachable

2.14 put both contact nodes in `NODE_TYPES`; they were still unreachable from
the app. This fire added the toolbar buttons, the parameter editors with both
of M-P0's required guards, and the backend notice — leaving viewport rendering
as the only remaining piece.

The obstacle editor exposes a plane as **a height and a solid-side choice**
rather than a point and a normal, per the instruction that nobody places a
floor by typing a normal vector. The translation back to `point`/`normal` is
in the editor, so the kernel sees what it already expects.

**Both silent-failure guards are in the UI:** `thickness` below mesh spacing
shows the spacing and warns; `exclude_rings` floors at 2 and needs a
deliberate checkbox to go below, which then warns. I added a third that was
not asked for — `friction = 0` warns — because `Contact`'s docstring says a
frictionless gripper computes zero payload however well it wraps, and that is
the same class of silent-uselessness as the other two.

**On verification, the first build lied and I nearly took it.** `npm run build`
reported success in 406ms against a 6.13s baseline. That is `tsc -b` reusing
its incremental cache, not a typecheck of the code I had just written.
`npx tsc -b --force` is what actually checked it (exit 0), with `vite build`
and `oxlint src` also clean. A suspiciously fast green is still a suspicious
result.

**And a green build proves nothing about the part most likely to be wrong.**
The UI names node types as string literals; the kernel resolves them through a
dict; nothing checked that the two agree. `addNode('ObstacleContactNode')`
would compile, ship, and fail only when a user clicked the button — render
beautifully, mean nothing, which is this project's entire failure mode moved
across a language boundary. Two tests now close it, and deliberately cover
every node type rather than the two that prompted them:

- every `addNode('X')` in `Toolbar.tsx` exists in `NODE_TYPES` — 11 types
  checked;
- every `BOUNDARY_CONDITION_TYPES` entry has a `ParamPanel` editor — 6
  checked against 24 editors.

I verified both parses actually find content before trusting them: 11 and 24
matches respectively, not two empty sets agreeing with each other.

**Not done:** viewport rendering, the last piece of M-P0 — a part sinking into
an invisible floor reads as a broken solve. And the spacing figure shown next
to `thickness` is the **display surface**'s median edge length, not the solve
mesh's node spacing: the store carries only the display mesh. It is the right
order of magnitude, and the panel says it is a proxy rather than quoting it as
the number `SelfContact` actually compares against.

2 new tests; suite 563 passed, 79 deselected. Frontend: tsc -b --force, vite build, oxlint all clean.


## Session 118 — M-P0 finished: drawing the obstacle, and three checks across the language boundary

The last piece. `ObstacleView` draws each obstacle from the same parameter
description the kernel decodes — not from kernel geometry, because a rigid
obstacle is never meshed, and drawing from the same numbers means the picture
cannot disagree with the physics.

It sits outside `Scene` on purpose: an obstacle is world geometry rather than
one of the mutually exclusive part views, so it survives switching between the
rest pose, the solved pose and an animation. Translucent, `depthWrite={false}`
— a solid obstacle hides the contact the user added it to see. An unrecognised
kind is skipped rather than defaulting to a floor, since an obstacle drawn in
the wrong place is worse than one visibly absent.

**This piece was not cosmetic.** A part resting on a floor and a part whose
obstacle the solver ignored look the same when the obstacle is invisible, and
both read as a broken solve while the solve is correct.

**The interesting work was the cross-boundary checks.** 2.15 added two after
noticing a green build proves nothing about string literals shared between
TypeScript and Python. This adds a third axis — obstacle kinds — with
`OBSTACLE_KINDS` in `tree/nodes.py` as the single source of truth:

- the viewport draws every kind the kernel decodes and none it rejects;
- the declared list matches the actual dispatch, or it documents a lie;
- the ParamPanel offers every kind.

I checked these discriminate before trusting them, which this project has
taught repeatedly: all three parses find real content (3, 3 and 5 matches),
and simulating a fourth kernel kind makes the first test fail with
`missing: ['cylinder']`. A test whose parse silently matches nothing passes
forever.

**Frontend:** `tsc -b --force`, `vite build`, `oxlint src` all exit 0. The
`--force` is load-bearing — 2.15 caught `tsc -b` reporting success in 406ms
from its incremental cache without checking the new code.

**M-P0 against its four acceptance criteria:** the floor-holds-the-part
invariance is measured (2.14: -6.000 with the floor against -8.611 and 26
nodes through it without); save/reload round-trips both node types; the
round-trip test exists. **The fourth is not verified** — loading the
`closing_gripper` seed, adding self-contact and animating needs the app
running rather than a test process, and I have not done it. The self-contact
physics has its own tests; that end-to-end path does not.

**Not done:** that walkthrough. The self-contact spacing figure is still the
display surface's median edge, not solve-mesh node spacing. Next by Mary's
ordering is M-P1 — `grip_envelope` and `payload_capacity`, the tool's headline
question, answered in Python and still unreachable from the app.

3 new tests; suite 565 passed, 79 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 119 — clearing the gate on A1: the README was wrong four ways

Mary's instructions changed during the last fire (blob `2a27d4a`). The order
is now Part 7 Phase A first — sketching, because she was asked what the tool
should gain and chose "make it feel like CAD". A1 is the polygon editor.

A1 is gated: *"Do not ship A1 while the README still claims a constraint
solver exists."* So this fire cleared the gate rather than starting A1, which
is P4 items 1-4.

| claim | reality |
|---|---|
| "107 tests (102 fast, 5 slow)" | **649 collected, 570 fast, 79 slow/solve** |
| `.venv/Scripts/python.exe` everywhere | Windows-only, **8 occurrences** across the README, `api/app.py` and four examples |
| "Sketches use a real 2D geometric constraint solver" | `sketch/constraints.py` raises |
| "dual contouring ... for interactive preview" | `mesh/dual_contour.py` raises |

The test count was wrong by 6x. The path bug covered *every documented entry
point to the project*, so no quickstart command worked on macOS or Linux. And
both stubs are re-exported from their packages, so `sc.mesh.dual_contour(...)`
exists and raises — the shape that reads as shipped rather than as absent.

Also deleted 165KB of tetgen debris from the repo root, committed incidentally
45 commits ago and unreferenced by any module (checked before deleting).
`_skipped.*` is gitignored so it cannot come back.

**I ran the commands rather than reading them**, which is M-P6 rule 9 and the
only way this class of error gets caught: `python -m pytest tests/` (570
passed), all four example scripts (exit 0 each — gripper_finger watertight at
66676 verts, both mold halves watertight, dose grid written), and the uvicorn
target imports as a `FastAPI`. **Two I did not run, and say so:** `uv venv &&
uv pip install` would recreate the venv mid-fire, and `npm run dev` starts a
server — `npm run build` was verified clean last fire.

**Written into the code:** `tests/test_readme_honesty.py`. The test count is
*collected* on both sides rather than hard-coded, so it catches drift without
anyone remembering to look; no runnable command may name a Windows-only
interpreter; both stubs must still raise *and* still be named as stubs, so
building one without updating the README also fails; and the debris must stay
untracked. I checked it discriminates — the old "107 tests" line fails the
form assertion, and current drift is 0.

Adding those five tests changed the count I had just written, so the README
went 644 → 649 and 565 → 570 before committing. A test that asserts a document
about itself has to be re-read after the document changes.

**Not done:** P4 items 5-7 — no CI, no Dockerfile or lockfile, single-tenant
backend — are untouched and still outstanding. Phase A1 is unblocked.

5 new tests; suite 570 passed, 79 deselected.


## Session 120 — the polygon editor, and what probing the kernel first changed

Mary's top item: the sketch workflow was two canned shapes and a number field,
and `polygon` — the one kind that could hold a drawn profile — had no editor,
so it was unreachable from the app despite the kernel extruding it since M0.

**Built `SketchCanvas.tsx`**: click to add, drag to move, select and remove, in
the sketch's (u,v) plane with 0.5mm snapping. Mounted behind a new sketch-kind
selector in `SketchExtrudeParams`, which also makes the kind switchable at all
— it was previously fixed at node creation.

**A1 was specified as "zero Python changes", and probing the kernel first is
what showed it should not be.** `Sketch.polygon` was `cls([points])` with no
validation, so every loop a click-editor produces was accepted. Extruded 8mm,
against a 10x10 square's 800 mm^3:

| loop | raises? | volume | vs closed form |
|---|---|---|---|
| square (control) | no | 784.8 | 0.981x |
| wound clockwise | no | 784.8 | 0.981x |
| two points | **no** | 2.3 | 0.003x |
| one point / collinear / coincident | **no** | 0.0 | **0.000x** |
| self-intersecting bowtie | **no** | 369.2 | **0.461x** |

The degenerate loops give an **empty solid** — meshes to nothing, solves to a
confident zero, indistinguishable from a very stiff part. The bowtie gives a
plausible solid of half the intended area. A UI-only guard would have left the
Python API and every other caller exposed, so the assumption I proceeded on is
that rule 4 outranks the "zero Python changes" scoping note.

**Winding turned out not to matter** — cw and ccw squares measured identical —
so the editor does not enforce it. Worth measuring, because enforcing winding
is the obvious defensive thing to write and would have been wasted work.

**I got the check order wrong first, and a test caught it.** A symmetric
bowtie's signed shoelace area is exactly zero, its lobes cancelling, so my
area check rejected it as degenerate and it never reached the self-intersection
warning that actually describes it. Shoelace area is the enclosed area only
for a *simple* polygon. Self-intersection is now tested first, and the area
check applies only to loops that pass it.

**Verified against the closed form**: a drawn 10x10 square extruded 8mm lands
within 5% of `L^2 * d` in both winding directions. Frontend `tsc -b --force`,
`vite build` and `oxlint src` all clean.

**Not done:** A2 (arcs/fillets) and A3 (sketch planes) — extrude still takes
`axis: 'x'|'y'|'z'`, so you cannot sketch on a face. A4 (constraints) stays
deferred per Mary. The canvas has a fixed ±30mm view with no pan or zoom,
which suits the seed parts and not a 130mm gripper.

4 new tests; suite 573 passed, 80 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 121 — Phase B, and a warning that had never reached a user

Mary specified Phase B as "hours not days, do alongside A1". A1 shipped last
fire without it, so it was overdue. Four items, all done.

**The one that mattered: `gripper()` tells you its fingers will not close, and
nobody could hear it.** The whole of Phase 1 existed to establish that result —
a 30mm finger is **14.7x short** of the sweep needed — and the node raised it
as a `RuntimeWarning` into the server log. A user places a gripper, sees a
perfectly good-looking part, and is never told it cannot grip.

`Document._compile` now captures warnings per node id at the one place a
node's own `compile()` runs; `node_notes()` exposes them; `ws.py` attaches
them to the document message; `ParamPanel` renders them above the node's
parameters.

Three things I checked rather than assumed:

- **Capturing is not swallowing.** `catch_warnings(record=True)` suppresses
  propagation, so the server log would have gone quiet — a silent
  "improvement" that removes a signal. Each warning is re-emitted after
  capture and a test pins that it still fires.
- **Notes survive the compile cache.** `_compile` returns early from cache, so
  a note stored only on a fresh compile would vanish on the next document
  message — which is every parameter edit.
- **A control.** A plain `BoxNode` produces no notes. A panel that fills with
  noise stops being read, so "no note" has to mean something.

And notes clear when the cause goes: lengthening the finger past the closing
threshold drops the warning, because they are invalidated with the field.

**The two defaults were both the least trustworthy option in their menu** —
`quality: preview` and `animateMode: dynamic`. `compare_materials` already
*raises* on `preview` with more than one material, so the UI defaulted to a
setting the library refuses for comparison. Now `accurate` and `ramp`.

**`tier2_p2` demoted rather than removed.** It read as simply the most
accurate choice while its envelope records 175 CPU-minutes on a seed part and
`ws.py` caps it at 40 iterations, so clicking it most likely buys a long wait
ending in `converged: false`. Last in the list and labelled with its cost;
uncapped and called directly it genuinely is the most accurate thing here.

**The envelope strip** needed a surface that did not exist: the bands have
been measured since M4 and formatted by `TierEnvelope.summary()`, with no way
for the browser to ask. `GET /envelopes` plus a disclosure strip keyed to the
selected tier — tier1 0.36-0.56, tier2 0.71-0.75, tier2_p2 0.873 of closed
form, now stated in the app rather than the README.

**Not done, and it will bite Phase C:** `node_notes` uses
`warnings.catch_warnings`, which is process-global. A compile running
concurrently in another thread could have its notes attributed to the wrong
node. That is fine for the API, which compiles one document per request, and
not fine inside the parallel sweep Phase C introduces. Written into the
method's docstring rather than left here.

6 new tests; suite 578 passed, 80 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 122 — fillets, checked twice

Mary's A2 is "arcs and fillets". I took fillets, the half with an engineering
reason: a sharp internal corner in a cast elastomer is a tear initiation site,
and `library/actuators.py` already radiuses its own chambers while the
sketcher could not.

`Sketch.polygon(points, fillet=r)` replaces each corner with an arc tangent to
both edges, tessellated into the loop. The radius stays a parameter and only
the tessellation reaches the kernel, so the profile stays editable and
`_loops_sdf` is untouched.

**The closed form is exact here, which is rare and worth using.** A square of
side L with corner radius r encloses `L^2 - (4-pi)r^2` — each corner loses a
square of side r and gains back a quarter disc. Measured at 64 segments: 1.00000,
1.00000, 1.00000 and 0.99998 of exact for r = 0, 1, 2.5 and 5.

**The convergence rate is the better check, and it is the one I would not have
thought to run a few sessions ago.** Matching a closed form at one setting is
what a tuned constant does. An inscribed polygon must under-measure an arc and
must converge as O(h^2):

| segments | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| error | 2.003 | 0.504 | 0.126 | 0.0315 | 0.0080 |
| ratio | — | 3.98 | 3.99 | **4.00** | 3.93 |

Four per doubling, always from below. An arc placed outside the corner instead
of inside would overshoot — same magnitude, wrong sign — and would have passed
a single-point area check.

**Written into the code:** `MAX_FILLET_OVERLAP = 0.5`. A corner needs a
setback of `r / tan(theta/2)` along each edge and both ends of an edge get
filleted, so past half an edge the two overlap and the loop folds through
itself. That still meshes and still looks like a part while enclosing the
wrong area. Refused rather than clamped: a silently reduced radius is a
geometry change the user did not ask for and cannot see.

**Not done:** arcs as a drawable segment — this is fillets only. A3, real
sketch planes, is untouched, so profiles still extrude along a world axis and
cannot be sketched on a face; Mary calls that the change that makes the
workflow feel like CAD rather than posing primitives, so it is the next thing
worth doing. A4 stays deferred by her instruction.

4 new tests; suite 582 passed, 80 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 123 — sketch planes, and a mirrored axis that has been there all along

A3 is the item Mary calls "the change that makes the workflow feel like CAD
rather than posing primitives". `extrude` took `axis: 'x'|'y'|'z'`, so a
profile could only be lifted along a world axis.

The build is small: `plane_frame(origin, normal, reference)` makes an
orthonormal right-handed frame, and `extrude(..., plane=...)` transforms into
it before running the existing logic. The reference direction is the piece
that is easy to leave out and is the one that matters — it fixes rotation
*within* the plane, and without it a profile lands at an angle that moves
whenever the normal is nudged.

**The finding is in the old code, not the new.** `axis="y"` is left-handed:

|  | (u, v) | u x v | right-handed? |
|---|---|---|---|
| `axis="x"` | (y, z) | +x | yes |
| `axis="z"` | (x, y) | +z | yes |
| `axis="y"` | (x, z) | **-y** | **no** |

A profile extruded along y is a mirror image of the same profile along x or z.
Measured on an asymmetric profile: centred, so the axial direction cancels,
`axis="y"` matches a `-y` normal to **0.000** and differs from `+y` by
**6.000**; uncentred, `-y` then extrudes the wrong way, differing by **28.5**.
The in-plane frame wants `-y`, the extrusion direction wants `+y`, and no
right-handed plane gives both.

I left it alone. Fixing the convention would silently mirror every stored
document using `axis="y"` — a part that meshes, exports and solves perfectly
while being wrong. `plane_for_axis("y")` raises instead of returning the
nearest plane, because the nearest plane is a mirror.

**My first version of the equivalence check was worthless and said so with a
clean pass.** I compared frames using `Sketch.rectangle(20, 10)` — symmetric
about both axes, so a v-flip is invisible and `+y` and `-y` *both* reported
exact agreement. The profile is now asymmetric in both u and v, and there is a
test asserting the profile can detect a mirror at all, so the equivalence
checks cannot pass by comparing a shape to its own reflection. That is the
third time in this project a symmetric test case has hidden the thing it was
meant to catch.

**Verified:** exact SDF agreement (< 1e-5 across 4000 points) for `x` and `z`
against their planes; volume preserved to 0.5% across four orientations
including an arbitrary one — the check that catches a non-orthonormal frame,
since an un-normalised reference or `v = u x n` instead of `n x u` scales the
profile while still closing a plausible solid; orthonormality and handedness
asserted directly; and a document with no `plane` key reproduces the legacy
path exactly.

**Written into the code:** a reference parallel to the normal is refused — its
projection is the zero vector, normalising gives NaN, and NaN propagates into
the field as *absent geometry* rather than as an error. Zero normal refused.
With no reference, a deterministic one is chosen so a plane round-trips to the
same geometry rather than spinning.

**Not done:** `revolve`, `loft` and `sweep_along_path` still take `axis=` only
— this is `extrude` alone. Sketching on an actual face needs the plane to come
from picked geometry, which is P3. The UI exposes origin and normal but not
the reference, so a custom plane uses the default reference.

11 new tests; suite 593 passed, 80 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 124 — the solve harness, and a comparison that had to fail first

Mary's Phase C opens with the claim that one missing adapter is the entire
reason six analysis modules are Python-only: they all take a
`solve_at(value)` callable and nothing could build one from a `Document`.
`softcad/sim/harness.py` is that adapter — clone, set a parameter, compile,
collect boundary conditions, solve, extract one named scalar.

**I checked fidelity as exact equality, not plausibility**, because agreeing
with beam theory would not have proved anything: a slightly different mesh or
boundary condition could still land near the right exponent. Same beam, same
boundary conditions, no material on either side:

| | exponent |
|---|---|
| hand-written `solve_at` | **-2.5296** |
| driven from a `Document` | **-2.5296** |
| difference | **0.0000** |

**That comparison failed the first time, and the failure was the finding.**
The first run gave -2.732 hand-written against -2.530 from the harness. A 0.20
gap in an exponent is not noise, so rather than widen a tolerance I looked for
the difference: the hand-written beam carried `E = 3.0e5` and my document had
no material node. Removing the material from both gave exact agreement.

**Which means a geometry sweep's exponent depends on the material, and it
should not.** A cantilever's composite exponent is geometric — the modulus
cancels out of the ratio:

| | exponent |
|---|---|
| composite beam theory | -2.918 |
| with `E = 3.0e5` | -2.732 |
| with no material | -2.530 |

This is `TIER1_STIFFNESS_CEILING` showing up in a **trend** rather than in an
absolute number, which is new: the ceiling was measured as a stiffness-
dependent error on single deflections, and here it distorts the *scaling law*
by 0.20 — more than half the remaining gap to theory. So a swept exponent has
to be quoted against its material, and two sweeps in different silicones are
not comparable at this magnitude. `EXPONENT_SHIFT_WITH_MATERIAL` records it.

**Written into the code:** the alternate-resolution solve is default-on, per
Mary's argument that an optional one makes every result read NOT CHECKED and
teaches users to ignore the mark. Two identical resolutions are refused —
that compares a run against itself, agrees to the known ~1.3%
reproducibility, and would mark every sweep trustworthy. `RESPONSES` is a
registry so a caller cannot pick the flattering extractor. And a sweep clones
per sample, so it never mutates the document it was handed — a sweep that left
the part at its last sample would look like the user's own edit.

**Not done:** C2 (analysis transport), C3 (async dispatch — without it a
minutes-long sweep makes cancel structurally impossible), C4 (retain the last
solve). The registry covers displacement scalars only; strain, volume and
contact-force responses are not in it. A3's `revolve`/`loft`/`sweep_along_path`
still take `axis=` only.

5 new tests; suite 596 passed, 82 deselected.


## Session 125 — dispatching long jobs, and a 300-second test artifact

C3, and the thing I flagged last fire as the structural blocker. `handle_ws`
was a single `while True: receive_text()` awaiting `_handle_message` inline.
The CPU work was already in `asyncio.to_thread`, so the event loop was never
blocked — but the loop never reached `receive_text()` again until the job
finished. A sweep is 2N solves. Cancel was not unimplemented; it was
unreachable.

`solve`, `animate` and `compare_materials` now go into `asyncio.create_task`
with a per-connection handle and a `cancel` message. Everything else stays
inline on purpose: those are milliseconds and their order matters, since a
`set_param` overtaking its `add_node` would edit a node that does not exist
yet.

**The test is the invariance that was impossible before**: start a job, send a
cheap `request_mesh` while it runs, and require the mesh back *first*. That
cannot happen if the receive loop is awaiting the job, so it fails against the
old code by construction rather than by timing.

**Written into the code:** a second concurrent job is refused rather than
queued or raced — two jobs share one `record.document` and the second would
recompile it under the first, whose symptom is a solve of a shape that never
existed. On disconnect the task is cancelled, since a client that has gone
cannot read the result.

**Two mistakes in the test harness, both mine, both instructive.** First I
gated the fake slow job on an `asyncio.Event` and set it from the test thread
— `asyncio.Event` is not thread-safe and `TestClient` runs the app in its own
loop, so the waiter only woke when the loop next happened to run. The run took
five minutes and I read it as a deadlock. A `threading.Event` awaited through
`to_thread` is the correct shape.

Then, having fixed that, I released the event *after* the `with` block closed
the socket — and closing the socket joins the executor, which was waiting on
the thread the event gates. That deadlocked teardown outright (exit 124),
where leaving it unreleased had merely cost 300 seconds at interpreter
shutdown. Released before the socket closes, the file runs in **8.21s**
against **308s**.

Neither is a production bug: real handlers offload work that terminates on its
own. Both are recorded because a 300-second stall reads as "the suite is slow"
rather than as "a thread is blocked", and I nearly filed it that way.

**Not done:** C2 (analysis transport and the `report.py` changes it needs) and
C4 (retain the last solve). The cancel is per-*connection*, not per-project —
two browser tabs on one project still have independent jobs and can race the
document, which the refusal does not cover.

5 new tests; suite 601 passed, 82 deselected.


## Session 126 — the analysis transport, and the difference between finished and certifiable

C2. Two message types instead of ten, wired to the one analysis C1 made
reachable from a `Document`. `run_analysis` joins `LONG_RUNNING`, so it
inherits C3's cancellation — a sweep is 2N solves and would otherwise hold the
socket for minutes.

**The interesting field is `certifiable`, and the point is that it is not
"the job finished".** A sweep whose trend does not clear its own
discretisation noise ran perfectly and returned numbers that are not an
answer. I pinned it both ways rather than one: a strong trend (response moving
3x, the two resolutions agreeing to 2%) is `certifiable: true`; a flat
response whose resolutions disagree by more than it moves is `false`, with a
note saying explicitly that the solve did not fail.

The number still travels in the failing case, carrying `trustworthy: false`
and a mark. Suppressing it would hide the evidence, which is a different
failure from over-claiming it.

**Three `report.py` changes, none of which weaken validation.** `to_dict()` on
both classes — constructing a `Quantity` is what enforces "no number without a
basis", so serialising an existing one carries the guarantee to the wire, and
the frontend never builds one. `TIER_ENVELOPES["geometry"]` so an analysis
reporting pure geometry still has to name an envelope, rather than `tier`
becoming optional and the no-report-without-an-envelope rule quietly ending
for a whole class of results. And `location` on `Quantity`, because peak
location is stable across meshes while peak magnitude is one element's value
and usually is not — a field rather than prose lets the trustworthy half be
read separately.

**Both resolution traces go on the wire**, so the gap between them, which *is*
the noise floor, can be drawn instead of collapsed into a boolean.

**On what the tests actually cover**, since it would be easy to overstate:
they fabricate the sweep's *data* but construct a real `SweepResult`, so the
attribute contract is genuinely exercised and only the 2N solves are skipped.
Those are checked in `test_harness`, against a hand-written callable and a
closed form. Running them again here would be minutes to verify a JSON shape.

**Not done:** C4 (retain the last solve, which `strain_report` needs).
`ANALYSIS_KINDS` has one entry; the other five harness-driven analyses are
unwired. And progress is emitted only *before* the sweep — `parameter_sweep`
takes no callback, so a long run shows 0/8 until it completes, which is worse
than no progress bar in the sense that it looks stalled. Recorded rather than
papered over.

7 new tests; suite 608 passed, 82 deselected.


## Session 127 — retaining the last solve, and what makes that dangerous

C4, and the last of Phase C. `_send_solve` computed a mesh and a result,
serialised them and dropped both — while `strain_report` needs exactly
`mesh.vertices`, `mesh.tets` and `result.positions`. `tets` never goes on the
wire and cannot be reconstructed from the surface faces the client gets, so
every analysis after a solve had to re-solve from scratch.

`ProjectRecord.last_solve` holds a `SolveSnapshot`: mesh, result, quality, and
the document JSON that produced it. One per project, not a history — a solve
is tens of thousands of floats and the only consumer is the analysis running
now.

**Almost all the work here is about staleness, because that is the only way
this feature hurts.** A solve kept past an edit is a deformation of a shape
that no longer exists. Nothing crashes: a strain report would pair new
geometry with old displacements and draw a plausible field on the wrong part.

So `invalidate_solve()` runs unconditionally at every mutation site —
`add_node`, `set_root`, `set_param`, `undo`, `redo` — rather than comparing
hashes, because an always-drop cannot be got wrong and a stale-detection
scheme can. The snapshot separately stamps the document that produced it, so a
consumer can check freshness instead of trusting that a future mutation site
remembers to call it.

**Verified per mutation rather than once.** Each of `set_param`, `undo` and
`add_node` solves, confirms something was retained, mutates, and requires it
gone. Testing one site would leave two untested, and a missed site is silent
by construction.

**The `undo` case hung, and the reason is a real protocol property.** A fresh
project has no undo point, so `record.undo()` returns False and the handler
sends *nothing* — not an error, not a document, not a mesh. My test waited
forever for a reply that was never coming, which read as a deadlock in my
dispatch until I looked. The test now makes an undo point first. I am
recording it rather than only fixing it, because a real client that awaits a
response to `undo` at the start of a session will hang in exactly the same
way, and that is not a test bug.

**Phase C is complete**: C1 harness, C2 transport, C3 async dispatch, C4
retained solve.

**Not done:** nothing consumes `last_solve` yet — wiring `strain_report` to it
is Phase D item 3. Memory is one solve per project for the life of the
process, unbounded in the number of projects. The no-op `undo` silence is
unfixed.

6 new tests; suite 610 passed, 86 deselected.


## Session 128 — the sweep UI, and what it does when the answer is not one

Phase D item 1, which Mary calls the highest-value item in the repo. The
reasoning is the part worth keeping: "what dimensions should this be?" needs
an absolute deflection, and this tool is 0.36-0.75 of closed form depending on
tier. "How does the response scale?" is an exponent, and a systematic factor
cancels out of a log-log slope — so it is checkable against beam theory
*regardless* of how far off the absolute numbers are. It converts the question
the tool cannot answer into one it can.

`SweepPanel.tsx` picks a scalar parameter, a response from the registry, and a
range. Everything beneath it existed already: harness, transport,
cancellation.

**Most of the care went into what happens when the sweep is not an answer.**
`certifiable` is false when the trend does not clear its own discretisation
noise. The tempting design is one exponent with a warning beside it, and that
is the presentation this whole reporting layer exists to prevent — a caveat is
read once and the number is what gets screenshotted. So the panel has two arms
rather than one arm plus a caveat: the headline element exists only in the
certifiable branch, and the other says "not a result", explains that the solve
did not fail, and shows the value small and marked. A test asserts the
headline class is absent from the rejected arm, because that is the property
that would rot first.

Both resolution traces are drawn, solid and dashed — the gap between them is
the noise floor, and it is the part a user can act on.

**Verified across the language boundary** the way node types already are:
every response the panel offers exists in `harness.RESPONSES`, and the kind
the store sends is in `ANALYSIS_KINDS`. I checked the parses discriminate
before trusting them — 5 of 5 matching, and a fabricated `peak_stress` is
caught by the negative control.

**The typecheck found a real gap on the way.** `cancelled`, added to the
protocol when C3 landed, had never been added to the `ServerMessage` union —
so the store's handler for it was unreachable by type and `tsc` flagged the
comparison as impossible. Two fires later, caught by adding an unrelated
message type.

**Not done, and one of these is worse than it sounds:** the progress bar sits
at 0 until the sweep finishes, because `parameter_sweep` takes no callback.
The panel now *says* that rather than showing a bar that looks stuck, which is
uglier and more honest, but the fix is a real callback. Only scalar parameters
are sweepable from the UI — a vector like a box size needs the `apply` hook
the API takes and the panel does not offer, which means the thickness sweep
this project uses as its own benchmark is not reachable from the app. And no
CSS exists yet for the new class names.

6 new tests; suite 616 passed, 86 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 129 — closing the hole I shipped last fire

2.26 delivered the sweep UI and I recorded a gap in the same entry: only
scalar parameters were sweepable. That sounded like a rough edge and was
worse than that. The sweep this project uses as its own benchmark — deflection
against section thickness, the one checked against beam theory in three
separate sessions — is `size[0]` on a `Box`. So the feature could not run the
demonstration of the feature.

The cause was structural rather than an oversight: sweeping a vector entry
needs the harness's `apply` callable, and a callable cannot cross a
WebSocket. `component: Optional[int]` is the wire-safe form — an index the UI
can send, forwarded through `run_analysis`, with a component selector in the
panel whenever the parameter is a numeric vector.

**Verified as exact agreement with the hook rather than as proximity to
theory**, because landing near -2.5 proves little when three routes to this
beam already do:

| route | exponent | time |
|---|---|---|
| `apply` hook | **-2.5296** | 286s |
| `component=0` | **-2.5296** | 285s |
| difference | **0.000000** | |

Responses identical at every value, and matching the figure recorded in 2.22.

**Written into the code:** passing both `component` and `apply` is refused
rather than resolved by precedence. Silently preferring one makes the other a
no-op, and a sweep that varies nothing produces a flat response that reads as
"this parameter does not matter" — a confident wrong answer rather than an
error, which is this project's whole failure mode. Separately pinned without
solving: sweeping `size[0]` must leave `size[1]` and `size[2]` alone, because
rebuilding the vector from one value would change the cross-section at every
sample and still draw a perfectly smooth curve.

**Not done:** the progress bar still reads 0 until the sweep finishes. The
panel admits it, which is uglier and more honest, but the fix is a callback
through `parameter_sweep` and I have deferred it twice now. No CSS for the new
panel classes. Phase D items 2-4 are untouched; item 3, the strain margin, is
what `last_solve` was retained for in C4.

3 new tests; suite 618 passed, 87 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 130 — doing the thing I had deferred twice

Last fire I wrote that the progress callback had been deferred twice and that
two deferrals is where "not done" stops being a record and becomes a habit. So
this fire is that, rather than starting Phase D.2 with the same line carried
forward a third time.

`parameter_sweep` now takes `on_progress(done, total)`, fired after each
solve. `sweep_document` forwards it, and `_run_analysis` schedules the message
onto the event loop with `run_coroutine_threadsafe` — the sweep runs in a
worker thread, so it cannot await a send itself. That pattern already existed
for the animation; I reused it rather than inventing a second one.

**The total counts both resolutions**, which is the part worth getting right.
N values is 2N solves, and reporting N would make the bar finish at 50% and
stop — broken-looking in a new way rather than the old one. `parameter_sweep`
owns the count because it is what knows whether an alternate solve was asked
for, and a sweep without one reports N.

**Verified end to end with no solving.** Replacing `response_probe` with an
instant fake lets the real `sweep_document` and `parameter_sweep` run and fire
their callbacks, so the plumbing is exercised and the solver is not. Progress
arrives as exactly `0, 1, 2, ... 2N` — monotonic, one per solve, no gaps,
ending at the total, each message carrying its `request_id`. The direct check
on `parameter_sweep` covers the other two cases: N without an alternate, and
no callback at all, since every existing caller passes nothing.

**I removed the panel's admission and wrote a test that the text is absent.**
It said the bar has no per-solve progress, which was true and is not; an
apology for a fixed problem is stale documentation of exactly the kind this
project keeps finding in its own README.

**Not done:** cancelling mid-sweep stops the job, but progress messages
already scheduled onto the loop are not drained, so a cancelled sweep can emit
one or two more `analysis_progress` frames *after* its `cancelled`. The store
clears progress on `cancelled` so nothing visible breaks, but the ordering is
not guaranteed and I would rather say that than let it look deliberate.

4 new tests; suite 621 passed, 87 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 131 — the material table, and a claim that turned out to be true

Phase D.2. Mary's argument for it is a single sentence — "a ratio on a fixed
mesh, so the systematic tier error cancels almost exactly" — and the whole
feature is worthless if that is wrong, so I measured it before building the
renderer.

One shared mesh, one Poisson ratio, two silicones 2.206x apart in modulus:
Ecoflex deflects 6.9964 mm, Dragon Skin 3.2278 mm. Ratio **2.168x** against
**2.206x**, which is **0.983 of exact 1/E** — on a beam whose absolute
deflections are 0.36-0.56 of closed form. The systematic error divides out
almost completely, and the figure reproduces the 0.98 the README records for a
2.2x gap.

That is the rare case in this project where a suspiciously good number
survives scrutiny, and the reason is structural rather than lucky: both solves
share a mesh and a Poisson ratio, so whatever the tier gets wrong it gets
wrong identically twice.

`material_table` is a second entry in `ANALYSIS_KINDS`, inheriting the
transport, cancellation and envelope contract from Phase C without a new
message type — which is what two message types instead of ten was for.

**The split in `comparison_quantities` is the result, not decoration.**
Absolute deflections are marked `trustworthy=False`; ratios are marked True.
Hiding the millimetres would leave a reader unable to see whether both parts
barely moved — a ratio between two things that hardly deformed is weaker
evidence than one between two that visibly did — but showing them unmarked
invites the reading the tier cannot support. A ratio is also untrustworthy if
*any* solve in the comparison did not converge, since a ranking against an
unfinished number looks exactly like a ranking against a finished one.

**The preview refusal is now pinned end to end.** `compare_materials` raises
on preview with more than one material because preview reaches
self-inconsistent fractions of closed form (0.55 and 0.88 where accurate gives
0.50 and 0.56). The transport passes `"accurate"` literally rather than
forwarding a client's quality, so the guard cannot be argued past from the UI,
and the test checks both the raise and the pinning.

**Not done:** the table ranks by peak deflection, and `Comparison` itself
warns when that peak is not a coherent feature of the field.
`tip_displacement` is the honest alternative — a mean over the loaded region —
but it is a vector and needs a projection choice I did not make here, so the
table currently inherits a limitation the library already knows about. The
comparison always runs the three default silicones; there is no material
picker. D.3 and D.4 remain.

5 new tests; suite 626 passed, 87 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 132 — strain margin, and measuring the claim the UI makes

D.3 surfaces peak strain with location and magnitude marked differently, on
the grounds that location survives remeshing and magnitude does not. That is
the assertion the panel makes to a user, so I measured it before shipping it.

One cantilever at two resolutions: peak location moved **1.70 mm**, with x and
y bit-identical and only z shifting — a sixth of a coarse cell. Peak magnitude
moved **10.8%** over the same refinement. The asymmetry is real and large
enough that reporting one number with a single confidence would throw away the
useful half.

`strain_margin` is a third analysis kind, reading `record.last_solve` — which
is exactly what C4 retained it for, since `strain_report` needs `mesh.tets`
and that never goes on the wire — plus one further solve at a second
resolution, because `magnitude_trustworthy` is False without one.

**`Quantity.location` is used for the first time, for the reason it was
added.** `strain_quantities` had been formatting the coordinates into `basis`
prose while its `value` was a *distance from the origin* — which is not a
position, and a viewport wanting to draw a marker cannot parse a sentence. I
added that field in C2 and then left the prose in place; this fire closes the
loop, with a test asserting the coordinates are gone from `basis`.

**Written into the code:** `MIN_REPORTABLE_STRAIN = 1e-4`. Below it, a margin
is ~100% of whatever break strain you pass, which reads as "safe" and means
"this part barely moved". A synthetic 1e-7 stretch is pinned as producing
`margin_to(9.0) > 0.999`, so the reassuring failure is a test rather than a
worry. Requesting a margin with nothing solved is refused rather than
silently re-solving, because the last edit may have changed the part.

**Not done, and it is the obvious next step:** the margin needs
`elongation_at_break` and the UI has no field for it, so the panel shows peak
and location without the margin that gives the feature its name. The datasheet
figure is on `Material` for some presets and not others, and picking it up
automatically would quote a margin against a number the user never chose —
which is the kind of silent substitution this project keeps finding. It needs
a deliberate input, not a default.

4 new tests; suite 630 passed, 87 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 133 — the margin, and a wrong claim in my own last entry

2.30 shipped a strain margin that showed peak and location and no margin. I
recorded the reason as deliberate — the break strain must be a deliberate
input — and it was, but the feature was still not doing what it is named for,
and I called the input "the obvious next step". Doing it now rather than a
third time.

**The first thing I found was that 2.30's entry was wrong.** I wrote that the
datasheet figure "lives on `Material` for some presets and not others". It
lived on *none* of them; `Material` had no such field at all. That mattered,
because the sentence made the work sound like plumbing when it was a decision
about what this project is willing to assert.

`Material.elongation_at_break` is now an optional **fraction**, populated for
exactly the two materials `sim/strain.py` already cites from datasheets —
Ecoflex 00-30 at 9.0, Dragon Skin 30 at 3.64 — and `None` for the other
eight. I could have filled the rest from memory. `margin_to` divides the
measured peak by this number, so a remembered figure produces a margin that is
confident, plausible and invented, which is the exact failure this project
exists to catch. Eight of ten presets are simply not offered, and the panel
says how many and why.

**The units slip is the interesting hazard, because it reassures rather than
alarms.** On a 50% stretch:

| break strain used | margin |
|---|---|
| 9.0 (the fraction) | **94.4%** |
| 900 (the percentage) | **99.9%** |

Entering a percentage where a fraction belongs does not error. It divides the
peak by 100x too much and reports the part as essentially safe — wrong in the
direction that gets something built. So the figure lives on the preset as a
fraction rather than being typed, the transport refuses non-positive values
with "9.0 for 900%, not 900" in the message, and a test pins that the slip
moves the margin *toward* certainty.

**Written into the code:** `/materials` returns `null` where the figure is
unknown, so the UI can tell "no figure" from "a small figure"; a test asserts
`PRESETS` and `DEFAULT_MATERIAL` appear nowhere in `_run_strain_margin`, so
nothing reaches for a default behind the caller; and a request with no break
strain carries a note saying the margin was omitted rather than defaulted.

**Not done:** the picker offers *a* material's break strain without checking
it against the material assigned to the part, so an Ecoflex margin can be
computed on a Dragon Skin finger. The material field is sampled per element
already, so the peak element's own material is knowable — that is the right
fix and I did not do it. D.4 is the last Phase D item.

4 new tests; suite 634 passed, 87 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 134 — teaching the margin what the part is made of

2.31's own entry recorded the hole: the break-strain picker offered a list of
materials while the transport had no idea what the part was. An Ecoflex margin
on a Dragon Skin finger was one click away, and those break at 900% and 364% —
a factor of 2.5 in a "will this survive" answer.

`MaterialField.dominant_at(point)` returns the material at a point or `None`
where it is a blend; `_run_strain_margin` samples it at the peak element's
centroid and refuses a break strain that disagrees with what is actually
there, naming both figures in the message.

**The blend case is what made this worth more than a lookup.** Modulus and
density interpolate, and the material field already mixes them — that is the
whole design. Elongation at break does not. A 50/50 blend of a silicone that
breaks at 900% and a plastic that breaks at 6% does not break at 453%, and
producing that number would be exactly the failure this project keeps finding:
a fabricated value with a computed value's confidence. So `dominant_at`
returns `None` in a graded region and the result says so rather than rounding
to the nearer end.

Measured on a PLA-to-Ecoflex gradient over 40mm: 1.000 PLA at z=0, 0.950 PLA
at z=2, **blend at z=20 with neither above 0.500**, 0.950 Ecoflex at z=38.
`DOMINANT_MATERIAL_WEIGHT = 0.9` is a named constant rather than an inline
number, at 0.9 rather than nearer 1.0 because a graded field never reaches
exactly 1 at a sampled centroid — the question is whether the point is
essentially one material, not purely one.

**Not done, and I want to be precise about it:** the refusal compares against
the *dominant* material. A peak sitting in a blend therefore accepts whatever
break strain the caller passes, with only a note saying the blend has none.
Refusing outright would be defensible, and would also block someone who has
measured their own blend and knows the figure. I have left it permissive and
loud rather than picking for them, which is a judgement call and not an
oversight.

3 new tests; suite 637 passed, 87 deselected.


## Session 135 — report export, and Phase D closes

D.4 is the item that makes the previous three worth having: without it a user
screenshots an exponent and every caveat this project spent sessions attaching
evaporates on the way into a message.

The renderers already existed and were already careful, so the work was
plumbing. Every analysis now builds a `Report` server-side; `last_report`
retains it; `GET /export/{id}/report.html` and `.md` render it.

**The one design decision worth stating: the export is built from the live
`Quantity` objects, never from the JSON that was sent.** Rebuilding them from
a wire payload would skip `Quantity.__post_init__`, which is the check that
refuses a number without a basis — and the export would then be the single
path in the system where that guarantee did not hold. A test asserts the route
reads `last_report` and parses nothing from a request body.

**I tested it as an invariance rather than as "a file came back."** For both
formats: every quantity name, every basis, the tier envelope, the note, and
the mark on the unverified number must all appear. Losing any one of them
turns a qualified result back into a bare figure, which is exactly what a
screenshot does for free — so a partial export would be no better than the
thing it replaces.

**The `<` case gets its own test**, because HTML has a failure markdown does
not: an unescaped `<` opens a tag and the browser eats everything to the next
`>`, so a basis reading "strain < 0.05" would leave the rest of that row
*absent* rather than corrupt. The renderer's own docstring warns about it; I
confirmed `&lt; 0.05` survives along with the text after it, rather than
trusting the warning.

**My own mistake, worth a line:** the first run of these tests failed six ways
because I wrote the URLs as `/projects/{id}/report.html` when the export
router is mounted at `/export`. Six failures, one cause, and the code was
right — a reminder that a wall of red is not evidence of a large problem.

**Phase D is complete:** sweep UI, material comparison table, strain margin,
report export.

**Not done:** there is no button for it — the endpoint exists and the panel
does not link to it, so the feature is reachable by URL and not by hand. Only
the last analysis is retained, so running a sweep then a strain margin leaves
only the second exportable. And no figures are attached, though
`Report.figures` and `line_chart` both exist and the sweep's two traces are
the obvious first use.

8 new tests; suite 645 passed, 87 deselected.


## Session 136 — using the tags that were built in at M0 and never used

The README has claimed since M0 that provenance tagging exists "for
face-picking and boundary-condition region selection", and 136 sessions later
nothing had used it for either. This fire builds the mechanism: for each
point, which leaf feature node does it belong to.

**The measurement that justifies it.** Two overlapping boxes with a blend: box
A takes 648 vertices at mean x = -8.19 (centred at -8), B takes 567 at +9.35
(centred at +8), disjoint and complete. Widen B and remesh — 960 vertices
where there were 1215 — and A's selection re-evaluates and still lands on A,
while the stale index selection drifts off the feature it came from. That
contrast is the entire argument for provenance over indices, and
`boundary.py` has been warning about it for a long time without offering the
alternative.

**Two things were wrong before I measured them, and both looked fine.**

The first: I let every non-boundary node be a candidate, which includes
`SmoothUnion`. A composite compiles to the *combined* surface, so its distance
is ~0 everywhere on it and it competes with its own operands — the winner fell
out of tie-breaking. All 216 vertices went to one box and none to the other,
and I nearly read that as a geometry quirk rather than a bug. Only leaf nodes
are candidates now.

The second was the rule itself. "Nearest surface" — smallest `|phi_i|` — is
the obvious formulation and is right on a surface and wrong in a volume. At
the centre of box A, `|phi_A|` is 10 because A's own surface is far away while
`|phi_B|` is 6, so the deepest, most unambiguously-A point in the part gets
labelled B. Containment now comes first: inside one leaf, that leaf; inside
several, the deepest; inside none, nearest surface. My test caught it, which
is the only reason I did not ship a rule that is correct exactly where I
happened to look.

**Written into the code:** an unknown node id raises rather than returning an
all-False mask, because an empty selection and a mistyped id are
indistinguishable downstream — and a boundary condition that selects nothing
does not fail, it leaves the body unconstrained and the solve reports
rigid-body drift as deflection.

**Not done:** this is the mechanism, not the feature. `Selector.mask(points)`
takes only points and has no document to resolve an id against, so a
`provenance` selector kind needs a decision about where that reference comes
from — I did not want to make it in the last twenty minutes of a fire. No
click-to-select, and `ParamPanel` still says "region: {kind} (edit via the
API)" for every non-half-space selector. That is the rest of P3.

5 new tests; suite 650 passed, 87 deselected.


## Session 137 — answering the question I deferred

2.34 ended on a design question rather than a finished feature: a selector
that names a feature needs a document to resolve against, and
`Selector.mask(points)` has only points. I said I did not want to decide that
in the last twenty minutes of a fire, which was right, and then it would have
been wrong to leave it a second time.

The answer is a runtime-only `context` field on `Selector`, attached at the
moment the boundary condition is built. `Document.boundary_conditions()`
already holds the document; it now passes it down through
`node.boundary_condition(document)` to `selector(document)`. Everything else
about serialisation is unchanged — the node params still persist as
`selector_kind`/`selector_params`, and a test asserts `"context"` never
appears in the saved JSON and that a reload re-attaches it to the *new*
document object. That last part is the whole point: the selection resolves
against whatever the tree looks like now, not against what it looked like when
it was saved.

**Verified through the boundary-condition path rather than the mask alone:**
as built, 648 of 1215 vertices anchored at mean x = -9.21, with box A centred
at -8. After widening the *other* box and remeshing — 960 vertices, 396
anchored — the support still holds box A. Neither the vertex count nor the
selected count matches, which is exactly the situation an `indices` selection
cannot survive.

**Written into the code:** an unresolved provenance selector raises. The
failure it prevents is the quiet one — a boundary condition that selects
nothing does not error, it leaves the body unconstrained, and the solve
reports rigid-body drift as deflection. I also pinned that every other
selector kind still works from points alone, because adding a context
parameter is exactly the kind of change that could quietly make `half_space`
require one.

**Not done:** the kind exists and cannot be chosen by hand. There is no
click-to-select, and `ParamPanel` still prints "region: {kind} (edit via the
API)" for anything that is not a half-space — which is the UI admitting it has
no editor, and has been in the codebase long enough that Mary's audit called
it out by line number. That is the remaining two thirds of P3.

5 new tests; suite 655 passed, 87 deselected.


## Session 138 — deleting the line where the UI admitted it had no editor

`ParamPanel` printed "region: {kind} (edit via the API)" for any selector that
was not a half-space. Mary's audit called that out by line number, and it is
precisely why the provenance kind I made work last fire could not be chosen:
the panel had no way to express it.

All six kinds now have editors. The two worth describing are the ones that
carry a warning rather than just fields.

`indices` reports its count and then says that the tet mesh is rebuilt from
scratch whenever any parameter changes, so a stored index list will silently
name different parts of the part. The kernel already raises about this — but
it raises after the user has chosen, and a warning that arrives at that point
is a report, not a guard.

`provenance` gets a picker over the document's leaf features, and says what
the kind buys: it names a feature and is re-resolved after every edit, where a
box or half-space is coordinates and drifts when the part moves. With no leaf
to select it says so rather than showing an empty dropdown, because an empty
dropdown reads as a broken panel.

**The panel's leaf rule had to match the kernel's**, and the test records why
they agree rather than just that they do: `geometry_nodes` excludes nodes
whose inputs are nodes in the document, the panel excludes boundary-condition
types and nodes with inputs, and those are the same set because a boundary
condition always has an input — it is chained onto the shape it applies to.
The panel needs the explicit type list because it cannot call `isinstance`.

**`SELECTOR_KINDS` is now the source of truth**, with a test that it does not
drift from what `Selector.mask` implements. That check is not decoration: the
constant is a list I wrote by reading a function, and a list written by
reading a function is exactly the kind of thing that goes stale silently.

**Not done:** click-to-select in the viewport — the last third of P3, needing
picking, raycasting and resolving a picked triangle to a provenance tag over
the wire. And the `indices` editor is read-only: it reports the count and the
hazard and offers no way to build a list. That is defensible for a kind the
documentation steers away from, and it is not an editor in the full sense, so
I am not claiming the row is finished.

6 new tests; suite 661 passed, 87 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 139 — click-to-select, and P3 closes

`POST /projects/{id}/pick` answers "which feature is this point?", and the
viewport writes the answer into a provenance selector on click. Resolution
stays server-side because it compares the leaf geometry fields; shipping every
feature's SDF to the browser to save a round trip would be the wrong trade
twice.

**I tested it as agreement rather than as a working route.** If the HTTP path
and `nearest_source` ever disagreed, the boundary condition the user sees
selected and the one the solver applies would be different features — and
nothing downstream would notice, because both are valid selections. Sampled
across the mesh: 15/15 points agree, and the two box centres resolve to their
own boxes.

**Three decisions, each of which is a guard rather than a preference.**

Picking is on the *rest* mesh. A solved view is displaced, so a click on it
names a point the geometry no longer occupies, and the kernel would resolve it
against the undeformed field and answer confidently about the wrong place. I
noticed this because my first edit put the handler on `SolvedView` by
accident — the string I matched appeared there first — and fixing the
misplacement turned out to be the correct design rather than just a repair.

A miss is reported, not refused. A ray that misses still produces a point and
the nearest-surface fallback answers about it, so the endpoint returns
`inside: false` and the client drops it. Refusing server-side would be wrong:
the query is legitimate and only the caller knows whether it was a hit.

Picking is armed only while a provenance selector is selected. Otherwise a
stray click would re-anchor whatever node happened to be highlighted — an edit
the user did not ask for and cannot see, since the part looks identical and
only the support has moved.

**A test of mine proved nothing and said so.** The store check sliced on
`pickFeatureInto:`, which matches the interface declaration first — and that
declaration is immediately followed by `cancelAnalysis`, so the slice was one
line long and the assertion was searching an empty region. It failed, which is
how I found it; it now anchors on the implementation and asserts the slice
contains what it should before checking the guard.

**P3 is complete**: mechanism, selector kind, editors, click-to-select.

**Not done:** the pick names a *feature*, not a face. Clicking two different
faces of the same box gives the same answer — right for "fix this feature",
wrong for "fix this face", and face-level identity would need the geometry
split finer than the feature tree does. There is also no hover highlight, so
there is no feedback before committing the click.

7 new tests; suite 668 passed, 87 deselected. Frontend: tsc -b --force, vite build, oxlint clean.


## Session 140 — CI, and testing the YAML rather than reading it

Mary's P4.5: a 100-minute suite with nothing running it, and tiering in
`pyproject.toml` built for exactly this and unused. The workflow runs the fast
tier on every push, the frontend checks beside it, and the solve tier nightly.

**The interesting part is what a CI file can get wrong.** It is not failing —
a failure is visible. It is passing while running less than it claims. If the
two tiers do not partition the suite, tests fall between them and never
execute while every push shows green, and the ones that would fall are the
slow ones: the closed-form validations that are the whole reason this project
trusts any number it prints.

So the test pulls the pytest invocations out of the workflow and runs them:
fast 673, solve 87, union 760 against a whole suite of 760, zero overlap and
zero gaps. Reading the YAML and agreeing with it would have proved nothing.

**Two bugs in that test, and both looked like the same thing.** First I
appended `-q` to a command that already carried one — `-qq` collapses pytest
to per-file counts with no node ids, so the tier "collected nothing". Then,
with that fixed, the solve tier still collected nothing, for an unrelated
reason: `str.split` turns `-m "slow or solve"` into four tokens and the marker
expression is destroyed. Two different faults presenting one symptom, and the
symptom is indistinguishable from a tier that genuinely selects no tests —
which is exactly the failure the test exists to catch. Both are written into
the helper's docstring.

**Also pinned:** the frontend job forces `tsc -b --force`, because session 117
caught `tsc -b` reporting success in 406ms from an incremental cache without
checking new code. On a fresh CI checkout there is no cache, so the flag is
belt-and-braces — but it is free, and the failure it prevents is a green tick
over an unchecked build.

**One thing worth stating plainly:** this is the first thing in the repository
that runs by itself. On push it will execute on GitHub, and nightly at 03:17
UTC, consuming Actions minutes. That is what was asked for, and it is a change
in kind rather than degree, so it belongs in the record rather than only in a
YAML comment.

**Not done:** no lockfile (P4.6), so CI resolves dependencies fresh every run
and a release upstream can turn it red with no commit here. The workflow says
so in a comment rather than pinning versions in the runner, because pinning
belongs in the project. P4.7 — the single-tenant backend decision — is
untouched, and it is a decision rather than a task.

5 new tests; suite 673 passed, 87 deselected.


## Session 141 — a lockfile, and checking it before trusting it

2.38 shipped CI that resolved dependencies fresh on every run, and said so in
a comment. That is the half of P4.6 worth closing first: without a lock, a
release upstream changes what CI tests with no commit here, and a green run
describes whatever the index held that morning.

Generating `uv.lock` took two seconds. The part worth the fire was refusing to
adopt it on sight.

**A lock resolved today is not the environment that passes.** Nine direct
dependencies came out different from the ones installed and passing: jax
0.11.1 against 0.11.0, numpy 2.5.3 against 2.5.2, trimesh 5.1.0 against 5.0.0,
scipy, pydantic, websockets, uvicorn each a patch ahead — and pyvista, which
was not installed locally at all. Pointing CI at that would have looked like
an improvement in reproducibility while aiming it at an environment nobody had
ever run. A lockfile's entire claim is "this configuration works"; an
unverified one is a false guarantee, which is worse than no lockfile because
it invites trust.

So I installed it into a clean venv — deliberately not `uv sync`, which
replaces `.venv` and would have destroyed the working environment mid-fire —
confirmed the scratch env really carried the locked versions, and ran the
suite there. **673 passed, the same count as the development environment.**
The lock now describes a configuration that has been measured rather than one
that merely resolves.

**`--frozen` is the load-bearing flag** and has its own assertion: without it
`uv sync` re-resolves, and the lock would sit in the repo guaranteeing
nothing while looking like it guaranteed everything.

**Not done, and stated precisely because the distinction matters:** I verified
the locked *set*, not the literal command. `uv sync --all-extras` is what the
README and CI now say, and what I ran was `uv export` piped into
`uv pip install` in a scratch venv — the same package versions by
construction, but not the same command, and M-P6 rule 9 asks for the command.
Running it here would have replaced the venv this fire was using. No
Dockerfile yet, which is the other half of P4.6.

2 new tests; suite 674 passed, 87 deselected.


## Session 142 — running the pipeline I had only written

Two fires ago I added a CI workflow; last fire I pointed it at a lockfile. In
neither did I run the commands, and 2.39's entry says so plainly: *"I verified
the locked set, not the literal command."* Writing that down was right and
leaving it there twice would not be — a runner nobody has executed is the same
kind of artefact as a lockfile nobody has installed. It looks like a guarantee
and it is an assumption.

I cannot read the run status from GitHub: `gh` is unauthenticated here, and
`gh auth login` is interactive credential entry, which is not something this
loop should do. But the status is not the interesting part — the commands are,
and those can be run locally.

**In a fresh `git clone` with no `.venv` and no `node_modules`**, only the two
lockfiles: `uv sync --all-extras --frozen` installed, `uv run pytest tests/
-q` gave **674 passed, exit 0**, and the frontend job's four commands — `npm
ci`, `tsc -b --force`, `vite build`, `oxlint src` — all exited 0. The synced
environment carried the locked versions rather than the development ones (jax
0.11.1 against 0.11.0, numpy 2.5.3 against 2.5.2), which is the evidence that
`--frozen` installs what the lock says instead of re-resolving.

That is the cold-start path CI takes. It works.

**One guard came out of it.** `uv lock --check` is now a test. `--frozen`
fails when the lock drifts from `pyproject.toml`, and that failure would
otherwise appear in CI minutes after a push for a cause visible locally in two
seconds: someone adds a dependency and does not re-lock. A red CI run for a
reason the author could have seen instantly is how people learn to ignore CI.

**A note on the shape of this fire.** It produced almost no new capability —
two tests and no feature. But the alternative was carrying "the runner is
unverified" forward while building on top of it, and this project has a long
record of things that looked fine until someone ran them. The CI was the
newest such thing and the only one nothing was checking.

**Not done:** the solve tier's command collects 87 tests and was not run to
completion — ~100 minutes, and the fast tier already exercises the same
install path. Whether the workflow has actually run on GitHub is still unknown
from here; that needs `gh auth login`, which is the user's to do. No
Dockerfile. P4.7 is still a decision rather than a task.

2 new tests; suite 676 passed, 87 deselected.


## Session 143 — the export nobody could reach, and a chart that could have lied

Session 135 built the report export and wrote down what it had left: *"there
is no button for it — the endpoint exists and the panel does not link to it, so
the feature is reachable by URL and not by hand"*, and *"no figures are
attached, though `Report.figures` and `line_chart` both exist and the sweep's
two traces are the obvious first use."* Eight sessions later both were still
true. This fire closed them.

**The chart was the interesting part, and not because it is hard to draw.**
`line_chart` took a single series. The sweep has two: the response at the
primary mesh resolution and at an alternate one. The gap between them is not
decoration — it *is* the sweep's noise floor, the thing `trustworthy` is a
boolean summary of, and the reason a geometry sweep costs 2N solves instead of
N. The obvious implementation is two charts side by side. That normalises each
trace to its own range, which maps them onto each other whatever their
disagreement: two curves in perfect agreement, drawn from data that does not
agree at all. Not a crash. A beautiful, confidently wrong picture — this
project's characteristic failure, in the one artefact meant to carry the
evidence out of the building.

`compare_animated` already avoids exactly this by giving every material one
deflection scale. So `line_chart(overlay=...)` shares one range across both
series, and I tested it as a measurement rather than by looking at it: **a
constant +1 offset must draw as a constant, non-zero pixel gap.** It draws as
15.82 px at every point (spread ≤ 0.02, which is the 2dp rounding in the
coordinates). The paired check is that identical series coincide exactly —
without it, a chart that simply shifted the second trace by a fixed amount
would pass the first test while lying in the other direction.

**Then I checked whether the gap is visible, and found the second half of the
same problem.** A shared scale is necessary and not sufficient. On an
`x**-2.5` sweep over 8..22, a uniform **2%** disagreement between the two
resolutions draws on linear axes as **0.30 px at the small end and 3.70 px at
the large one**. The disagreement is constant; the picture says it grows with
the response, and at the small end it is a third of a pixel — invisible in
exactly the region where a designer is most likely to be told a small part is
fine. Log-log gives 1.35 px and 1.36 px: flat, because it is flat. And log-log
is not a presentation choice here — it is the space the exponent is *fitted*
in, so it is the space the reported number lives in. Ticks stay in the original
units, the axis names say "(log)", and non-positive data falls back to linear
rather than losing the picture.

I kept the linear measurement as a test — it asserts that linear axes *do*
distort by more than 5x — so if that ever stops being true, the justification
written into the docstring gets re-derived rather than quietly outliving its
reason.

**The screen had the same defect.** `SweepPanel`'s live trace was already
taking its range from both series, which is the first property and the harder
one to get right. But it was linear, under a caption saying "the gap between
them is this sweep's noise floor". So the exported report and the thing on
screen would have drawn one measurement two different shapes. It is log-log
now, with the reasoning in the component and a test that holds the two sides
together.

**A guard that lived only in prose.** While reading the function I checked its
docstring's claim that "the series is clipped to the plot box, so a stray point
cannot draw over the labels and hide them". `grep clip softcad/report.py`
returned one line: the docstring. There was no clipping. That sentence has
been in the file since the module was written, in a module whose opening
paragraph is about limits that exist only in text getting used past anyway. It
is now a real `<clipPath>`, with an id derived from the plotted data so two
charts in one exported page cannot collide — a shared id would silently apply
the first chart's box to the second.

**And a bug that arrived disguised as a refusal.** Wiring the figure in, I
passed `response` to the figure builder; there was no such local, only a
`params.get("response", ...)` inline in a call. `_start_job` catches every
exception and sends `{"type": "error", "message": str(exc)}`, so a NameError
in my code reached the client in precisely the shape of a deliberate refusal —
`compare_materials` refusing `preview`, the harness refusing equal
resolutions. Five transport tests failed and every one of them could see only
`type == "error"`; the traceback was gone. Both handlers now log with the
traceback before relaying. The message to the user is unchanged, because it is
the right message; what changed is that the server keeps a record of which
kind of thing happened.

**The button.** `SweepPanel` now links to `/export/{id}/report.html` and
`.md`, inside the analysis block rather than always-on — only the last
analysis is retained server-side, so a live-at-all-times button would
sometimes export a run other than the one on screen. The link is an `<a>`
rather than a fetch-and-render: the browser saves the report's own HTML, marks
and envelope included, instead of this panel re-rendering the numbers and
getting a second chance to drop a caveat.

Two cross-boundary tests hold the sides together — the UI's URL against
`app.openapi()["paths"]`, and the formats it offers against the route's own
`fmt not in (...)` guard. Session 135 got this URL wrong in its *own* tests, so
neither side is checked against a literal I typed twice. Writing them turned up
one thing worth leaving for whoever is next: on this FastAPI, walking
`app.routes` finds no paths at all — included routers are wrapped in
`_IncludedRouter` objects with no `.path` — so a route test written the
obvious way passes by comparing an empty set against nothing.

**One thing that looked like a bug and was not.** The clip id is a hash of
drawn geometry, and `line_chart([1,2,3],[1,2,3])` collided with
`line_chart([1,2,3],[5,6,7])`. My first instinct was to hash the raw data
instead. But the y axis autoscales: those two datasets *draw the same line*.
Only the labels differ, and labels are outside the clip — so the two charts
need the same clip box and sharing one is correct. The test now pins the
collision with the reason, which is also a small reminder of what a chart
without its axis labels does not tell you.

**Not done:** the material table and strain margin still export without a
figure. A bar chart per material needs a second chart type, and the lesson of
this fire is that a chart which flatters is worse than no chart, so it is not a
thing to add in the last ten minutes. `indices` editor still read-only. Still
only one retained analysis. No Dockerfile.

31 new tests; suite 707 passed, 87 deselected.

*Corrected after the fact:* the first figure written here was 706, which
was the run that still had `test_the_readme_quotes_the_real_test_count`
failing — the README-honesty guard catching that 31 tests had been added
without updating the count it states. It did exactly what it is for. The
green figure is 707 passed on a clean re-run, and the README now says 794
(707 fast, 87 marked slow/solve).

**Instructions check this fire.** `git fetch origin` showed `origin/main`
identical to local HEAD — nothing to pull, so `git pull --rebase` was a no-op
and no conflict was possible. `instructions_mary.md` is blob
`2a27d4a542cea53ff95fac23ae9bcff50a86f9ad`, byte-identical upstream, at HEAD
and in the worktree, and that is the blob already actioned in ROADMAP section
"Mary's instructions updated — blob `2a27d4a`, commit `8ce82ea`". No new
direction; this fire ran against the existing backlog.


## Session 144 — a revolve about a real axis, and a docstring that had been wrong since M0

Phase A is Mary's stated priority and A3 — real sketch planes — was half done:
session 128 gave `extrude` a plane and left `revolve`, `loft` and
`sweep_along_path` posing primitives at the world axes. I took `revolve`,
which is the one this project actually needs, since every bellows, diaphragm,
bladder and tube is a solid of revolution.

**The first thing worth writing down is that a revolve is *less* constrained
than an extrude, and I measured it rather than assuming it.** `WORLD_PLANES`
deliberately has no `"y"`: the legacy y-extrusion uses a left-handed (x, z)
frame, so any right-handed plane mirrors the profile — 6.000 of SDF
difference, recorded in 128. My first instinct was that the same hole would
appear here. It cannot. A revolve takes the radius as `norm(perpendicular
component)`, and a norm is blind to which way the in-plane frame turns. So the
plane path reproduces `axis="x"`, `"y"` and `"z"` to **max |diff| 0.000**, and
is identical across five different in-plane reference directions (spread
0.000).

Four zeros in a row is exactly when this project has been wrong before, so I
checked the probe could fail: the same comparison separates a wrong axis by
6.325, a shifted origin by 2.000, and a flipped normal by 7.000. The last one
is its own small finding — a revolve is indifferent to the frame's *rotation*
but not to its *direction*, because the normal sets which way the profile's
height runs.

**Then the check that self-consistency cannot give.** Legacy and plane
agreeing to 0.000 says only that they make the same mistake. Pappus's theorem
gives the volume of any solid of revolution in closed form, `V = 2 pi Rbar A`;
for a 3x3 section at radius 4..7 that is 311.018 mm^3. Meshed: 0.9899, 0.9903,
0.9977, 0.9986 at resolutions 48, 64, 96, 128 — from below and rising, which
is the only direction marching cubes is allowed to approach a curved surface
from. And since rotating the axis is a rigid motion, the volume must not move:
across five tilts it stays within 0.9978-0.9985, a spread of 0.07%. That
invariance is the one that actually proves the plane path does 3D geometry;
the world-axis cases could be passing through index arithmetic that never
touches the frame at all.

**My volume probe was wrong before any of that, and the direction is what
caught it.** Written the obvious way — `abs` of each triangle's signed
contribution — it gave 1.5973 of the closed form. Plausible-looking numbers, a
consistent ratio across two code paths, no crash. What gave it away was not
the value but that refinement made it *worse*: 1.5973, 1.6017, 1.6257, 1.6369.
A torus has an inward-facing inner surface, and `abs` turns its subtraction
into an addition. A wrong number that improves under refinement would have
been much harder to see, and I would have had a beautiful convergence table
for a quantity that was not the volume.

**A docstring that had been wrong since M0.** `revolve` said `u < 0` regions
"fold onto `u >= 0` since radius is never negative". Folding would map `u = -2`
to `r = 2` and contribute geometry. It does not. The profile is never
*evaluated* at negative u — it is clipped, and two things follow that nobody
could see:

A profile drawn entirely at `u < 0` revolves to **nothing at all**. I found
this by accident: the measurement script died with `marching_cubes` reporting
"field does not cross zero within bounds", which mentions neither the profile
nor the axis, and arrives long after the mistake. And a profile straddling the
axis loses its negative half silently — a rectangle over `u in [-2, 6]` meshes
to 338.878 mm^3, identical to the same rectangle over `[0, 6]` and to a solid
disc of radius 6 (339.292 closed form). Someone drawing -2..6 and expecting the
2..6 tube (301.593) gets a disc that meshes, solves and exports perfectly.

The first is now refused at construction, the second warns, and the warning
reaches the node in the UI through the `node_notes` path that already exists —
so the limit is where the user is, not in the server log. This is not
hypothetical: the panel's offset slider runs to 0, and at the default width of
6 that puts the profile at `u in [-3, 3]`.

**And the axis was not editable at all.** `RevolveParams` had width, height and
offset and no axis control, so every revolve placed in the app spun about
world Z regardless of what the document said. It now carries the same
world/custom selector the extrude panel has — offering `"y"`, which the
extrude panel cannot — with a custom direction and through-point, and
deliberately *no* in-plane reference control. A control that provably cannot
change the output would teach someone that the plane is being ignored.

**One test was wrong twice, both times for the same reason.** Asserting that
the straddling and clipped profiles give identical fields fails: the extra
edge at `u = -2` changes distances where it does not change signs. Comparing
signs instead also fails — 149 of 35937 grid points sit exactly on the flat
faces at `|z| = 1.5`, where the value is -0.0 against -4.8e-07 and the sign is
float noise. The grid was aligned to the geometry it was measuring. Offsetting
it by 0.037 removes the degeneracy, which is better than widening a tolerance
around it.

**Scope of the test run, stated precisely.** The fast tier is green. The slow
tier was not re-run in full, and here is why that is not a hole: `grep` finds
exactly two `revolve` call sites in the whole package and one existing test
using the `Revolve` node, whose profile sits at `u in [8, 16]`, clear of the
axis. No library part and no example revolves anything, so no closed-form
solver check can reach this code. My own Pappus and tilt tests are marked
`slow` and were run explicitly with `--override-ini "addopts="`.

**Not done:** `loft` and `sweep_along_path` still take `axis=` only, so A3 is
two-thirds outstanding. `loft` is the harder one — it interpolates between two
profiles along an axis, and a plane version has to decide whether the second
profile sits on a parallel plane or gets its own.

23 new tests; suite 727 passed, 90 deselected (fast tier); the 3 new slow tests run explicitly.


## Session 145 — a loft on a real plane, and two limits that were prose

Third of the four sweep nodes. The plane work turned out to be the smaller
half, because `loft` is the one whose *method* is an approximation and nothing
had ever measured it.

**Loft is the mirror image of last fire's finding.** `revolve` turned out to
be *less* constrained than `extrude`: its radius is a norm, so all three world
axes have exact plane equivalents. I half-expected the same here and it is the
opposite — `loft`'s (u, v) come straight from two world axes in ascending
order, exactly as `extrude`'s do, so `axis="y"` is left-handed and inherits
the whole problem. x and z reproduce at 0.000; all sixteen same-order plane
choices for y are off by at least 2.000.

There *is* an exact-ish match: normal `-y` with the two profiles exchanged,
1.9e-06. That is a different call, not a plane anyone can be handed, so
refusing `"y"` remains right — but it is a sharper statement than "y doesn't
work", and it is the kind of thing that only appears if you look for the
match rather than assuming the analogy.

**The frustum closed form separated two things I would have conflated.** A
linear blend of similar profiles is a frustum. Circles converge to 0.9987 of
it; squares stall at 0.9904 on the same mesh. My first instinct was that
squares mesh worse — sharp edges, first-order convergence, the usual. It is
not that.

**The blend cuts corners, and it does so between identical shapes.** Measured
by bisection along rays, with no grid and no meshing in the path: blending
squares of half-width 4 and 2 at t=0.5 should give half-width 3, and it does
so *exactly* at 15, 30, 60 and 75 degrees — difference 0.00000. Along the
45-degree diagonal the boundary sits at 4.000 where the interpolated square's
corner is at 4.2426. The corner is chamfered by 0.243.

The reason is worth writing down because it is not obvious: interior distance
is measured to the nearest *edge*, exterior distance near a corner is measured
to the *point*, and those two do not interpolate to the same shape. It costs
1.38% of area at mid-height for a square, 0.55% for a hexagon, nothing at
either end where nothing is blended, and nothing at all for circles — the
-0.018% I measured there is exactly a 192-gon's own error as a circle, which
is a pleasing check that the measurement is clean.

No comparison of the two profiles can screen for this, because the two
profiles can be the *same shape*. So it is documented as `LOFT_CORNER_CHAMFER`
rather than guarded, and the guard says explicitly that it cannot catch it.

**Then the screen I built was blind to its own worst case.** I first used the
isoperimetric ratio `4 pi A / P^2`: scale-invariant, rotation-invariant,
cheap, four lines. Calibrating it, a square lofted to the same square turned
45 degrees scored **0.000** — and that case has the largest error in the whole
table, **-19.6%**. Rotation-invariance was the feature and it was exactly the
defect: a metric that cannot see a rotational mismatch cannot see the worst
mismatch there is.

I had already written that metric, its constant and its docstring, including a
line claiming the rotated-square case measured 0.23%. That number came from an
earlier probe comparing a square of half-width 4 against a 4-gon of
*circumradius* 4 — two different sizes. The comparison was meaningless and the
number flattered the metric I was about to ship.

The replacement is the normalised symmetric difference: centre each profile on
its centroid, scale to unit area, measure the area they do not share. Blind to
position and size — the two things a loft exists to change — and sensitive to
everything else including rotation, which scores 0.342. The floor is 0.10,
sitting in the measured gap between -2.4% and -7.5% error. It is monotone but
not a predictor (0.365 gives -10.2% where 0.342 gives -19.6%), so it warns and
does not correct, and the docstring says that.

**`LoftNode` was advertising the worst case in its own docstring** —
"transitions from a round port to a rectangular chamber", which is a gap of
0.184 and 7.5% under a real loft. It now says so, and the warning reaches the
node in the UI through `node_notes`.

**One more read-a-rounded-number-as-exact.** My probe printed the swapped-y
agreement as "0.0000" and I wrote a test asserting `== 0.0`. It is 1.9e-06 —
that route computes `t = distance - p_y` in float32 where the legacy path uses
`p_y` directly. The x and z equivalences *are* bit-exact, because their origin
is the origin and no subtraction happens. The test found it; four decimal
places had hidden it.

**And a wall of four failures with one cause, which was my own test.** Last
fire I pinned the revolve panel tests by slicing `ParamPanel.tsx` from
`function RevolveParams` to the literal `const LoftParams`. Rewriting
`LoftParams` as a real component this fire deleted that anchor, and four
revolve tests went red for a reason with nothing to do with revolve. Session
135 already recorded that a wall of red is not evidence of a large problem;
this is the same lesson from the other side, where *I* wrote the fragile
anchor. Both slices now end at the next top-level declaration and assert that
what they captured contains a component body.

**Not done:** `sweep_along_path` still takes no plane — the last A3 item, and
a different problem, since a path already carries its own directions. Loft
profiles still are not editable in the panel, so the node is only half
reachable even with the axis control added.

29 new tests; suite 753 passed, 93 deselected (fast tier); the 3 new slow closed-form tests run explicitly.


## Session 146 — the roll of a swept profile, and a flip that rendered perfectly

Last of the four sweep nodes, and the odd one: `sweep_along_path` has no
`axis=` to replace, because a path carries its own directions. So A3's literal
instruction does not apply, and the question became what a caller *can* still
choose. The answer is the profile's roll about the path — and looking at how
that was decided turned up a bug.

**Each segment took the minimal rotation from `+z` to its own direction.** I
checked the degenerate branch first, on the general principle that a fallback
nobody exercises is a fallback nobody has checked. It returns
`diag([1, -1, -1])` when the direction is within 1e-8 of `-z`. That is a
legitimate rotation taking `+z` to `-z`. The problem is that it is not the
limit of the neighbouring ones.

Measured against the exactly-vertical sweep on an asymmetric L-profile: a tilt
of 1e-2 gives 4.0103, 1e-4 gives 4.0001, 1e-6 gives 4.0000, 1e-7 gives 4.0000
— and 1e-8 snaps to 0.0000. **The gap does not shrink.** That is what makes it
a discontinuity rather than an inaccuracy, and it is the tell I looked for:
a real approximation error gets smaller as you approach the case it
approximates.

So a straight-down channel was rolled 180 degrees relative to any neighbouring
non-vertical one. It meshed, solved and exported perfectly. And the only
caller in this repo, `pneumatic_channel`, sweeps a *circle*, which hides the
defect completely — the project's characteristic failure, sitting in a code
path that has been exercised for dozens of sessions without ever being able to
show the symptom.

**The pole cannot be patched.** Approaching `-z` along `+x` gives one roll,
along `+y` another; no single value is the limit of all of them. This is the
hairy-ball theorem, not an implementation slip, so I stopped trying to choose
better and changed what the frame depends on.

**Frames are now carried along the path** — each segment rotated from the
previous direction rather than from world `+z` — which removes twist *between*
segments. And `up` fixes the first segment's roll, which is the only choice
left. With `up` given, the tilt error becomes 0.120, 0.0012, 0.00001, 0 across
the same four decades: `O(tilt)`, which is what continuity means.

**The strongest check was equivariance.** Rotating the path and its `up`
together must rotate the solid: `S'(p)` against `S(R^-1 p)` is **0.00000** at
30, 90 and 155 degrees. Then I checked it could fail — without `up` the same
comparison gives 4.00000. Three exact zeros are only worth something once you
have shown the test can produce a non-zero.

**I got the blast radius wrong first.** My initial reading of the measurements
was "planar paths are unchanged", which is tidy and false: a horizontal path
is planar and moves by 4.000. The real criterion is which *great circle* the
directions lie on. The old frame was the rotation from `+z`, and transport
along a great circle through the pole coincides with it — so a path is
unchanged exactly when it lies in a plane containing the z axis. xz, yz and
the diagonal x=y plane all give 0.0000; horizontal gives 4.0000. Both
`pneumatic_channel` paths are xz-planar and came out bit-for-bit identical,
which is a fact I can now state for a reason rather than from a lucky sample.

The suite keeps a reference implementation of the old per-direction rule, so
the size of the change stays measurable instead of being asserted from memory.

**Two test corrections worth recording, both the same shape as before.**
Asserting that subdividing a straight path leaves the field unchanged fails:
`union` is `min`, and at a seam both prisms' axial terms are exactly zero, so
the field reports 0 for a point that is *inside*. And the grid I first used
put an entire plane of 225 points on that seam, where `-0.0 < 0` is False, so
even a sign comparison disagreed. Offsetting the grid off the seam and
splitting the claim into three — exterior exact to 0.000000, interior
shallower by up to 0.857, and never deeper — is both correct and a better
description of what the construction actually does.

**Not done:** the `Sweep` panel has no `up` control, so the parameter is
reachable through the document and the API but not by hand — the same gap
session 135 recorded for the report export, noted here so it is not
rediscovered. And the docstring's "not exact at sharp path bends" is still
unmeasured prose; it is a separate limit from the framing fixed here.

29 new tests; suite 781 passed, 94 deselected (fast tier); the new slow closed-form test run explicitly.


## Session 147 — measuring a phrase that had been in the docstring since M0

`sweep_along_path` said it was "not exact at sharp path bends". That is the
third prose limit of this shape I have found in `fields/sweep.py`, after
`loft`'s "will misbehave on dissimilar profiles" and `revolve`'s claim that
`u < 0` folds. Each time the measurement has been more specific than the
sentence, and twice now it has been worse.

**It does not approximate a miter. It leaves the outside of the corner
empty.** On the plane bisecting a bend, `P . (d_in + d_out) = 0` forces
`t_in = -t_out`; prism 1 needs `t_in <= 0` and prism 2 needs `t_out >= 0`,
which is the same half-plane. Everything on the outer side is in neither
prism. The section is a half-ellipse — `A / (2 cos(phi/2))`, exactly half a
miter's — and measured against that closed form at six turn angles the ratio
is 0.994 to 0.997.

**The measurement went wrong twice before it went right, both times in ways
worth recording.**

First, every ratio came out at a suspiciously exact 0.498 and the
straight-path control returned an area of **zero**. That is last fire's own
finding biting within the hour: `union` is `min`, so at a seam both prisms'
axial terms are exactly zero and the whole plane reads 0, where `< 0` is
false. I had documented it and then immediately sampled a section on one. The
fix was to validate the probe first — on a straight sweep it reads 0.9998 of
the profile area — and only then trust it on a bend.

Second, I wrote a test asserting the missing half is the *outer* one and it
failed: the probe point came back solid at -1.06. I had probed along the
bisector plane's **normal**, which walks back along the path and is solid for
reasons that have nothing to do with the corner. Probing in-plane instead, the
solid spans 0 to +4.225 inward and nothing outward — and 4.225 against a
predicted `R/cos(45) = 4.243` is the half-ellipse the algebra called for. The
claim was right and my probe was pointing the wrong way, which is a better
outcome than the reverse and only distinguishable by checking.

**Reported in radii, not percent.** The first table I produced was volume lost
as a fraction of the part: 0.7% at 15 degrees up to 5.8% at 120. Those numbers
are real but they mostly describe the 20mm of straight run I happened to put
either side of the corner — double the run and they halve. The notch is local,
so the honest unit is channel length lost per corner in profile radii: 0.152,
0.283, 0.465, 0.772 at 30, 60, 90 and 120 degrees. **Verified scale-invariant
at radius 2, 3 and 5, agreeing to three decimals**, which is what makes that
unit a property of the bend rather than of my test part.

**`k` is not the fix it reads as.** "Pass `k > 0` to blend the joint" would
imply a correction. Measured at a 90-degree bend, the lost length goes 1.394,
1.233, 0.724, **-1.735** mm as `k/R` rises through 0, 0.33, 0.67, 1.33. It
crosses zero and keeps going: past about one radius the blend adds more
material at the corner than a miter would have. It trades a notch for a bulge,
and the warning says so rather than recommending a value.

**The floor is 45 degrees, and that is a judgement.** The defect exists at
every bend; at 15 degrees it costs 0.7% of the swept volume, which is smaller
than the marching-cubes error on the same part. A warning that fires on every
non-straight path is one nobody reads, so it is set where the loss becomes
worth acting on and the threshold is named in the code with the table beside
it. One warning per path naming the worst corner, not one per corner.

**Not done:** the `Sweep` panel still has no `up` control — carried over
unfixed from 2.44 for a second fire, so it is now the oldest open item I own.
And nothing mitres the joint. That is a change to the sweep construction
rather than a limit on it, and it is not a thing to start in the last twenty
minutes of a fire.

20 new tests; suite 797 passed, 98 deselected (fast tier); the 4 new slow closed-form tests run explicitly, 4 passed.


## Session 148 — putting a number on "and it overshoots"

Last fire ended with a parenthesis: `k > 0` fills the notch at a corner "and
overshoots". That is exactly the shape of sentence this project keeps
discovering in its own docstrings — true, unquantified, and load-bearing for
whoever reads it. The panel was meanwhile offering a blend slider up to 20
described as rounding the joints, with nothing anywhere saying that past a
point it stops helping.

**So I measured the crossing.** Lost channel length in profile radii, negative
meaning the corner now carries more material than a mitered joint would:

    k/R      45deg     90deg    120deg
    0.00     0.226     0.481     0.786
    0.50     0.095     0.358     0.623
    0.75    -0.076     0.194     0.392
    1.00    -0.327    -0.057     0.050
    1.25    -0.662    -0.417    -0.395

Monotone in `k` at every angle, and it crosses zero — at about 0.65 R for a 45
degree turn, 0.95 R at 90, 1.05 R at 120. **The crossing moves with the
angle**, so there is no value of `k` that is simply correct, and a clamp would
be a worse lie than the slider. It warns instead.

**The variable had to be checked before the limit could be stated.** A warning
in terms of `k/R` is only meaningful if the response actually depends on the
ratio rather than on `k` itself — otherwise it would be right for the one
profile size it was calibrated on and wrong for every other. At `k/R` of 0.5
and 1.0 the measured loss agrees to three decimals across profile radii 2, 3
and 5. That is the check that earns the units.

**`sqrt(A/pi)`, not a bounding box.** The profile's scale for this purpose is
how much material it has at the corner. A 0.5 x 6 rectangle and a 6 x 6 square
reach the same height and behave nothing alike, and the area-equivalent radius
separates them by more than a factor of three. Pinned as a test, because
"radius of the profile" is the sort of phrase that invites a bounding-box
implementation later.

**And the roll is finally editable.** I recorded the missing `up` control as
not done in 2.44, then again in 2.45, which made it the oldest open item I
owned — two fires of writing it down instead of doing it. It is a select and
three sliders. The lesson I take is that "not done" in a log is only honest if
it eventually becomes done; otherwise it is a way of feeling rigorous about a
gap while leaving it there.

The panel's blend note now names the 0.47 radii lost at a right-angle bend and
says where blend stops helping, so the measurement is where the person setting
the slider can see it rather than only in a node warning after the fact.

**Not done:** nothing mitres the joint. Blend trades a notch for a bulge, and
because the crossing depends on the turn angle there is no setting that
removes the error — a real fix means building the joint geometry instead of
unioning prisms, which is a change to the construction rather than a bound on
it. The path itself is still not editable in the panel.

21 new tests; suite 813 passed, 103 deselected (fast tier); the 5 new slow closed-form tests run explicitly, 5 passed.


## Session 149 — USD export, and a seed part 3500x past its own solver's ceiling

Five fires in `fields/sweep.py` was enough. Phase A is complete, and Mary's
ordering puts P5 next: author here, hand off to Isaac Sim for manipulation.

**The first question was whether it could be verified at all.** `pxr` was
absent, which is exactly where I stood with the Dockerfile in 2.42 — and there
I refused, on the grounds that an artefact nobody on this machine can run is
not a deliverable. The difference turned out to be one command: `usd-core`
installs, Docker does not. So the same reasoning that blocked one unblocked
the other, which is a better outcome than a rule about which features are
allowed.

**Units are the entire risk in a hand-off format.** USD defaults
`metersPerUnit` to 1.0; this kernel is millimetres. A stage that omits it
hands over a 30mm finger as a 30m one — loads, renders, meshes, simulates,
and PhysX will happily settle a building-sized piece of silicone. Nothing this
project runs would ever see it, because the consumer is a different program.
So it is set explicitly, the up axis with it (USD defaults to Y-up and this
kernel is Z-up), and both are cross-checked against the stage's own
human-readable metadata so the two records cannot drift apart.

**Verified by reading it back.** "A file appeared" is not evidence that it
carries anything, so the module ships its own reader and the tests round-trip
through it: faces bit-identical, material primvar exact, and a 10x6 rectangle
extruded 8mm — 480 mm^3 in closed form — measuring within 0.5% of that after
the trip and within 1e-6 of the source mesh. The 1e-6 is float32 point storage
and is stated as that rather than hidden in a loose tolerance.

**Then the export told me something about the project.** The seed
`loaded_finger` came out spanning **68.9 kPa to 3.5 GPa**. My first read was a
boundary artefact — surface vertices sampling a degenerate material weight —
and I went to fix it. It is not an artefact. The palette is PLA and Ecoflex
00-30, the weights sum to 1.0 everywhere, the median is the soft phase: it is
a rigid spine in silicone and the numbers are correct.

What is interesting is what follows. **41.3% of that part's surface sits above
`TIER1_STIFFNESS_CEILING`, by up to 3500x** — above a limit this project's own
interactive solver refuses outright. A stage exported after a solve would
carry a settled configuration produced by a solver that cannot represent every
phase of the part. That is worth a consumer knowing, and there is nowhere else
they could learn it, so the stage records the fraction, the ceiling, and the
full modulus range.

Being wrong about the cause and checking anyway is the reason this is in the
log as a fact rather than as a fix I quietly made to a number that was already
right.

**One limit is not about this project at all.** A part spanning 5.1e4 in
stiffness is badly conditioned in any FEM, whatever solves it. That belongs to
the consumer, not to Tier 1, so `STIFFNESS_RATIO_WARN = 1e3` sits in the
exporter and the range goes into the stage where an importer can find it
without re-reading every vertex.

**Not done:** binary `.usdc` — it needs a filesystem path, and `.usda`
round-trips through a string, which is precisely what let these tests check
contents rather than existence. No UsdPhysics deformable schema; the stage
carries the material as data, not as a solver setup, and guessing at PhysX's
authoring conventions without running Isaac Sim would be the unverifiable
artefact I avoided at the start. Mary asks for a check of Isaac Sim's current
deformables documentation before committing to the split — that is a network
round trip rather than a measurement, and it is not done. The route has no UI
link.

33 new tests; suite 842 passed, 107 deselected (fast tier); the 4 new slow round-trip tests run explicitly, 4 passed.


## Session 150 — reading the consumer's documentation, which was not a formality

Mary's P5 asks for one thing before committing to the split: check Isaac Sim's
current deformables documentation. Last fire I built the export and wrote that
check down as not done. Doing it changed the design, which is the argument for
the gate.

**The finding that mattered.** A volume deformable in Omni Physics needs a
**`UsdGeom.TetMesh` prim** as its simulation mesh. What I had exported was a
triangle surface — a *render* mesh. A consumer importing it gets correct
geometry and tetrahedralises it themselves, and then simulates a
discretisation this project has never validated. The stage would load, render
and run; the mesh under the simulation would just not be the one any number in
this repo was measured on.

This project already builds tet meshes. So the export now carries one, at
`SOLVE_TET_RESOLUTION = 8` — the same constant the interactive solver uses,
pinned by a test, because a finer mesh would be handing off something nothing
here has solved.

**A second finding I acted on differently.** Their material API binds
stiffness through `UsdShade.Material` as **a single scalar per material**. The
per-vertex `youngsModulus` primvar I exported cannot be consumed that way: a
graded part flattens to one number on import. There is no fix available from
this side — it is their schema — so the stage records the range and the module
says plainly that the gradient is lost. Their documentation also specifies no
units for stiffness at all, which retroactively justifies writing
`softcad:youngsModulusUnit` explicitly last fire.

**Then I measured the tet mesh, and the first measurement was worthless.** A
10 x 6 x 8 box gave a summed tet volume of *exactly* 480.0000 against the
analytic 480 — every tet exactly 1/6, zero inverted. I nearly wrote that down
as accuracy. It is the grid aligning with the part: bounds of +/-8 over 16
cells give unit cells, and a part with integer dimensions falls exactly on
them. The rule about being more suspicious when a result looks unexpectedly
good earned its place again.

Shapes that cannot align: a sphere of radius 7.3 lands at 1.0107, 0.9961,
0.9962 and 1.0029 of `4/3 pi R^3` across resolutions 12 to 32, and a box of
7.3 x 4.1 x 5.7 — deliberately off the grid — at **1.0551**, 0.9750, 0.9780.
It oscillates rather than converging, and the worst case is the *flat-faced*
solid, which is the opposite of what I would have guessed: a grid mesher does
worst on flat faces that fall between its planes.

**What is robust is orientation.** Zero inverted elements across every shape
and resolution tried. That is the property that decides whether a simulation
runs at all, so the exporter refuses a non-positive tet rather than warning:
a negative Jacobian is not rejected by a solver, it is driven further inside
out from the first step, and there is no reading of the stage under which an
inverted element is what the author meant.

**Not done, and deliberately.** The PhysX APIs are not applied. They are
vendor-specific, Beta, and cannot be exercised on this machine — applying a
schema whose behaviour I cannot check is exactly the unverifiable artefact I
refused when the Dockerfile came up, and the reasoning does not change because
this one would be more impressive. The stage writes USD's own types and leaves
the binding to whoever imports it. Still no binary `.usdc`, and still no UI
link to the route.

18 new tests; suite 852 passed, 111 deselected (fast tier); the 8 slow closed-form tests run explicitly, 8 passed.


## Session 151 — the branch a parametrised test made look covered

`usd_stage_text` takes a `configuration` of `nominal` or `solved`, and a test
parametrised over both of them has existed since the export was written. It
covers the function. It does not touch the route, and the route is where the
solved configuration is actually chosen — nothing in the suite ever populated
`record.last_solve` and exported through it.

That branch was broken in two ways, and the second is the interesting one.

**It crashed.** `SolveSnapshot.mesh` is the *tet* mesh, kept because
`strain_report` needs `mesh.tets`, and it has no `.faces`. The route asked for
`mesh.faces` and got an `AttributeError` — a 500 on every solved export.

**And the obvious repair would have been wrong.** Deriving the shell with
`outer_surface_faces` makes it run. It would then have exported
`mesh.vertices` — the **rest** positions — under the label `solved`. The
deformed positions are `result.positions`, a different array. The resulting
stage loads, renders and simulates perfectly; it just hands a contact
simulator an undeformed shape as its settled reference, which starts
pre-stressed and relaxes somewhere else again.

I wrote the docstring warning about exactly that hazard two fires ago, and
then wrote the code that does it. Worth recording plainly: knowing a failure
mode well enough to document it is not the same as not committing it, and the
thing that caught it was running the branch rather than reading it.

**Measured** on `loaded_finger` at resolution 6, 8 steps: 147 vertices, 366
tets, peak displacement **1.5273 mm**. The exported points equal
`result.positions` to 1e-4 and differ from the rest positions by more than
0.1 mm. Both are asserted, because either alone passes for a wrong
implementation — and the test first asserts the part actually deformed by more
than 0.1 mm, since on a part that barely moves the two arrays are
indistinguishable and every assertion would pass regardless.

**Zero tets inverted at that deformation**, which the export would have
refused. I am recording that as one measurement rather than as a limit: where
elements begin to invert is not known.

**The invariance worth having.** Editing the document drops the retained
solve, and the export follows it back to `nominal`. A solve held past an edit
is old displacements on new geometry — it would not crash, it would produce a
plausible stage of a shape that no longer exists.

**And it is reachable now.** I recorded the route as unlinked in 2.47 and
again in 2.48. That is twice, which is the pattern I said last time was only
honest if it eventually becomes done, so `ExportPanel` has a button beside the
STL one. The note under it names the two things nobody can see from the file
— units, and whether the points are rest or settled — because the person
clicking is the only one who knows which they wanted.

**Not done:** binary `.usdc`. The PhysX APIs stay unapplied for the same
reason as last fire. And the deformation at which elements invert is
unmeasured — one clean point is not an envelope.

8 new tests; suite 855 passed, 116 deselected (fast tier); the 13 slow USD tests run explicitly, 13 passed.


## Session 152 — sweeping the load to find an inversion that is not there

2.49 ended with an open question of my own making: elements had not inverted
in one solved export, and I wrote that one clean point is not an envelope. So
this fire swept the load over 400x on a uniform Ecoflex cantilever and watched
the tetrahedra.

**They never invert.** Not at 0.002 N, not at 0.8 N, not at a tip displacement
of 72.7 mm on a 60 mm beam — 121% of the part's own length, and every element
still positive. The export's inversion guard is a backstop that a Tier 1 solve
will not trip.

**What happens instead is localised stretch.** Volume holds at 1.000 of rest
through 0.2 N and 1.006 at 0.8 N, and the *mean* edge barely moves — 0.9998 to
1.0226. The *maximum* edge goes 1.006, 1.032, 1.145, 1.346, **1.852**. The
deformation concentrates in a few elements rather than the mesh coming apart,
which is why volume and inversion both look healthy while the shape is well
past anything that has been checked.

**The measurement I actually wanted was the plateau.** Ratios to
`FL^3/3EI + FL/kGA` came out 0.332, 0.332, 0.331 across the three lowest
loads. Three loads agreeing to a thousandth is a linear regime, and it is the
difference between a validated ratio and a number that passes through
something plausible on its way past. Then it falls: 0.321, 0.266, 0.113,
0.037.

**And the fall is not the solver getting worse, which is the part worth being
careful about.** `FL^3/3EI` is small-deflection theory. Past roughly a tenth
of the span it stops describing a cantilever at all, so what degrades first is
the *comparison*. That is a worse position than a known error: beyond
`dz/L ~ 0.14` the tier is neither validated nor refuted, and a shape exported
from out there carries a confidence nobody has established. So the limit
written in is not "the solver is wrong here" but "nothing here has been
checked".

**My probe was wrong first, and the size of the error is what showed it.** I
computed the closed form with `E` in pascals while every length was in
millimetres — a factor of 1e6 in stiffness. Ratios came back as 31769 and
559.394. Had the units been out by 10 rather than a million I might have gone
looking for a solver bug; being absurd is what made it obviously mine.

**Written into the code:** `LINEAR_REGIME_DEFLECTION = 0.15`, as a fraction of
the part's largest dimension. Relative and not absolute, because 5 mm is
nothing on a metre-long part and everything on a 10 mm one — pinned by a test
that exports the same displacement on a part 100x larger and expects silence.

**Not done, and it matters here:** this is **one** cantilever. Whether the
0.14 boundary travels to other geometries is unknown, so the limit warns
rather than refuses, and the docstring says which beam it came from. Tier 2
was not swept; it fails differently and its plateau may end elsewhere. And the
1.85x local edge stretch has no guard — whether that is a material limit
(Ecoflex breaks near 900%) or a discretisation artefact is not established.

10 new tests; suite 860 passed, 119 deselected (fast tier); the 16 slow USD tests run explicitly, 16 passed.


## Session 153 — the same beam, measured twice by me, giving 0.332 and 0.161

2.50 ended honestly enough: the plateau came from one cantilever, and whether
it generalised was unknown. So this fire varied the aspect ratio. It never got
that far, because the first thing the sweep produced was the **same 60mm beam
as last fire reading 0.161 where last fire read 0.332**.

Two runs, my own probe, a factor of two apart. That is not a modelling
question, it is a measurement that does not reproduce, and everything
downstream of it — including a constant I had put in the code — was resting on
whichever run happened to come first.

**The cause is that the meshed part is not the drawn part.** `tetrahedralize`
takes an optional `bounds`, and the two runs passed different ones. On the
default path a 60 x 10 x 8 box meshes to 60.57 x 10.10 x 8.06 with 1.027 of
its nominal volume, at resolution 8, 14 and 20 alike — exact and stable. Pass
`bounds=((-34,-8,-8),(34,8,8))` and it meshes to 58.29 x **8.00** x 8.00: a
beam 20% narrow, compared against a closed form computed for the drawn width.
Pass cubic bounds at resolution 8 and it returns **three tetrahedra carrying
6% of the part**, as a valid mesh, with no complaint at all.

**There is already a guard for this, and it does not reach.**
`tetrahedralize(min_cells=4)` exists for exactly this failure and its
docstring spells out the consequence — a starved beam "reads as roughly 30x
too compliant". But it floors the cell count across the **bounds**. Nothing
checked that the floor arrived at the **part**. A promise in a parameter name,
never verified on the output.

So `MIN_PART_CELLS = 2` now checks the built mesh: occupied extent over cell
size, per axis. It fires on the fragment, stays silent on the default path
from resolution 6 to 28, and stays silent on a merely coarse mesh at 0.78 of
nominal — which is the stair-stepping the tier envelope already documents, and
would be noise to report as a defect. **Zero warnings across the entire
suite.**

**And 2.50's headline number is wrong.** Re-measured on the default mesh, the
plateau is **0.517 and 0.515**, not 0.332. The correction matters twice over:
0.517 lands inside the project's recorded Tier 1 envelope of 0.36-0.56, and
**0.332 did not**. I had a number sitting outside the tier's own established
band and wrote it up as a plateau without remarking on it. The envelope was
right there to check against and I did not check.

The plateau boundary moves from `dz/L = 0.137` to about 0.107.
`LINEAR_REGIME_DEFLECTION = 0.15` survives — departure there is about 1% — but
it was justified by a table I have now replaced, and the slow sweep test runs
on default bounds.

**What I did not get to, and why that is the honest outcome.** The
aspect-ratio question is still open. The sweep intended to answer it produced
a 3-tetrahedron "beam" at L=120 and a stubby case whose loads were all past
its plateau — so it was measuring the mesher, not the tier. Re-asking it is
now safe in a way it was not this morning, which is the point of the guard.

12 new tests; suite 872 passed, 119 deselected (fast tier); the 16 slow USD tests run explicitly, 16 passed.


## Session 154 — the aspect-ratio law that turned out to be a cell-shape law

2.51 ended with the question 2.50 had asked and failed to answer: does the
plateau travel? The guard added last fire made it safe to ask, because I could
now see when the mesh was not the part.

Three cantilevers, default bounds, mesh verified, plateau verified over load:
L/H 3.75 gives **0.500**, L/H 7.5 gives **0.409**, L/H 15 gives **0.210**.
Monotone, clean, and it reads exactly like a law about slenderness.

**It is not.** The same 60mm beam at resolution 5 reads **0.237** — sitting
beside the 120mm beam's 0.210, on identical geometry. Whatever is driving this
is not the shape of the part.

Sorted by the elongation of the tet cells rather than the shape of the beam,
all five measurements line up: 1.63 -> 0.500, 2.15 -> 0.517, 3.34 -> 0.409,
6.01 -> 0.237, 6.67 -> 0.210. Two geometries, three resolutions, one variable.

**The mechanism is two correct things combining.** `tetrahedralize` gives each
axis a proportional cell count precisely so cells stay near-cubic — its
docstring says anisotropic cells "would make the solve stiffer in one
direction for no physical reason". Then `min_cells=4` floors the thin axes,
which is also right, and which manufactures that anisotropy whenever the long
axis is coarse. Each mechanism is documented. The interaction is not.

**And it puts a common case outside the published envelope.** The project
quotes 0.36-0.56 of closed form for Tier 1, with caveats about Poisson ratio,
stiffness ceiling, substep count, stair-stepping and strain convergence —
nothing about cell shape. An elongated mesh reads 0.21, which is 40% below
the bottom of the band, with a mesh that reproduces the drawn part to 1.03 of
nominal and no other complaint at all.

I checked whether this is theoretical: at `SOLVE_RESOLUTION = 8` every seed
part is inside the threshold — 1.11 for the grippers, 1.87 for the fingers,
1.97 for the pneunet, and 3.35 for `floppy_tentacle`. So nothing shipped is
mismeasured today. But the tentacle sits at the elongation whose measured
ratio is 0.409, the bottom of the quoted band, and a longer or thinner part
than that walks straight out of it.

`CELL_ELONGATION_WARN = 4.0` now fires there, between the last in-band
measurement (3.34) and the first out-of-band one (6.01). It warns rather than
refusing: an elongated mesh is not wrong, it is uncharacterised, and those are
different things.

**What I am not doing in this fire, deliberately.** The envelope in
`report.TIER_ENVELOPES` still reads 0.36-0.56 with no mention of this. Adding
the caveat means restating a number that appears in the README, in the report
module, and in every exported document this project produces — and the right
version of that change is a fire of its own, with the elongation of the
project's own seed parts measured rather than assumed. Writing it as a
footnote here would be the weaker version of a thing worth doing properly.

Also not resolved: the plateau *boundary* in `dz/L`, which is what I set out
to measure. The ratio question displaced it, and the boundary numbers I have
(0.135 at L=60 res 9, 0.163 at L=30, 0.052 at L=120) are one geometry each.

10 new tests; suite 882 passed, 119 deselected (fast tier).


## Session 155 — stating the condition a headline number was measured under

Last fire found that Tier 1's published 0.36-0.56 holds only for near-cubic
cells, and I deferred changing the envelope on purpose: it is a number that
appears in the README, in `report.py`, and in every document this project
exports, and the honest version of that edit needed the seed parts measured
rather than assumed. That measurement is now in hand, so this is the edit.

**The band survives; the condition attaches to it.** Against the five
measurements, 0.36-0.56 brackets 0.500, 0.517 and 0.409 and misses 0.237 and
0.210 by 34% and 42%. So the number was never wrong — it was unconditioned,
which is a different defect and a quieter one. A sixth caveat now names cell
shape and carries the measurements, because a caveat that says "may be
inaccurate" gives a reader nothing to do.

**The part I care about is not the caveat.** A caveat is still prose living in
data. `report.elongation_note` returns the sentence a document must carry when
its mesh is outside the characterised range and `None` when it is inside, and
`_run_strain_margin` attaches it from **the mesh that was actually solved**
rather than from the resolution that was requested — `min_cells` stretches
cells regardless of what was asked for, so trusting the request would be
trusting the wrong number.

**One test earns the whole change.** The note fires *exactly* when the
published band fails to contain the measured ratio — all five points, both
directions. That is not a threshold I chose and then defended; it is a
property linking two things that were previously independent, and if either
moves without the other the test fails and names which. Setting
`CHARACTERISED_CELL_ELONGATION` to 4.0 and the band to 0.36-0.56 are now one
decision rather than two.

**Checking which parts can actually reach it.** `loaded_finger` at resolution
4 reads 3.71 — inside. `pneunet_finger` 3.94 — inside. Only
`floppy_tentacle` crosses: 6.70 at resolution 4, 4.46 at 6, 3.35 at 8. My
first end-to-end test used `loaded_finger` and **skipped**, which is a test
that proves nothing while looking like it passed; pointing it at the tentacle
made it run. Worth recording, because a skipped integration test is the
easiest kind of green to accept without noticing.

**Not done:** only the strain margin attaches the note. The sweep and material
table go through the same `_retain_report` and do not. The sweep's headline is
an exponent, which is a ratio and cancels much of the tier's systematic error
— that argues for a *different* note, not for none, and I have not measured
what that note should say. Tier 2's envelope has never been swept for cell
shape at all.

18 new tests; suite 899 passed, 120 deselected (fast tier).


## Session 156 — measuring a reason I gave last fire, and finding it wrong

Last fire I attached the cell-elongation note to the strain margin and not to
the parameter sweep, and I wrote down why: an exponent is a ratio, and a
ratio cancels the tier's systematic error. I also wrote that I had not
measured it. This fire measured it.

**It is wrong.** The same cantilever, the same four thicknesses, the same
load, differing only in mesh resolution: the fitted exponent is **-2.629** on
near-cubic cells and **-1.941** on stretched ones. A 26% shift in the single
number the sweep exists to produce.

**The mechanism is the useful part, and it is not "elongation is bad".** A
systematic factor does cancel from a log-log slope — when it is constant
across the sweep. Cell elongation is not constant across this sweep, because
the swept parameter *is* one of the dimensions setting the part's proportions.
Measured per sample: 3.35, 2.50, 2.00, 2.00 at resolution 12, and 8.03, 6.01,
4.80, 4.80 at resolution 5. The error moves along the very axis being fitted,
so it lands in the slope rather than dividing out.

So the general claim survives in a narrower form: an exponent is robust to a
*constant* tier error. Cell elongation is not one, and I asserted otherwise
without checking.

**What is in the code now.** `sweep_cell_elongations` meshes at each swept
value without solving, which is cheap next to the 2N solves already spent, and
applies the value by cloning the document exactly the way `response_probe`
does — a second implementation of that would be free to drift from the one
that produced the numbers. The note it feeds is deliberately *not* the note a
single solve gets: a strain margin and a sweep fail differently, and telling
them the same thing would be tidier and less true.

**The slow test re-fits both exponents rather than trusting the table.** Eight
solves, 11.6 minutes, asserting -2.629 and -1.941 to within 0.08 and a shift
above 15%. Written that way on purpose: if some later solver change makes the
exponent elongation-independent, the test fails and the note should be
*deleted*, not left in place quietly reassuring people about a problem that no
longer exists.

**What I did not measure, and it matters.** Whether the exponent also moves
*within* the characterised range. The resolution-18 run timed out and I chose
not to retry it rather than shorten the solve and confound the comparison. So
the note fires when a sample leaves the range and stays silent for a sweep
that remains inside it — which is exactly the assumption I got wrong last
fire, in a smaller form. Recorded as such rather than presented as settled.

The material table still has no elongation note. Tier 2 has never been swept
for cell shape.

15 new tests; suite 913 passed, 121 deselected (fast tier); the slow exponent-shift test run explicitly, 1 passed in 697s.


## Session 157 — the same assumption, a third time, and the instrument that under-reports

Two fires ago I assumed an exponent cancels the tier's systematic error and it
did not. Last fire I built a guard that fires when a swept sample leaves the
characterised cell-elongation range, which assumes the exponent is stable
*inside* it, and I wrote down that this was unmeasured and was the same
assumption in smaller form. It is wrong too.

Both resolution 12 (max elongation 3.35) and resolution 20 (2.01) are inside
the range. Their exponents are **-2.629** and **-2.848** — 8.3% apart, moving
monotonically toward the composite bending+shear value of about -2.9 as the
cells become cubic. Staying inside the range bounds the deflection ratio and
says nothing about the slope.

**The instrument for this already existed and was pointed at the wrong
quantity.** `noise_floor` measures how far the two mesh resolutions disagree
about the *responses*; `trustworthy` asks whether the trend beats that. Neither
touches the *slope*, which is the only number the sweep reports. Fitting the
slope to the alternate responses costs nothing — the sweep already solved them
— so `SweepResult` now exposes `exponent_alternate`, `exponent_shift` and
`exponent_resolved`, and a swept quantity must pass both tests to read as
trustworthy.

**Then I measured the application's own defaults, and the new instrument
under-reported too.** Resolutions 8 and 10 give an exponent of **-2.347** with
a shift of **7.14%** — a *smaller* shift than the 12-vs-20 pair, while sitting
**19%** from the closed form against their 9.3%. Two coarse meshes agree with
each other and are both wrong.

So the shift is a lower bound on the error and not an estimate of it, and I
had written the opposite into the constant's docstring an hour earlier —
"a shift under 10% has corresponded to being within roughly 10% of theory".
That sentence was true of the two cases I had at the time and false of the one
that actually ships. Corrected in the constant and in the `basis` every report
carries, with the 7.14%/19% case quoted so the limitation travels with the
number.

**What I am leaving unfixed, deliberately.** The default sweep reports an
exponent 19% from theory and passes both tests. The bar catches obvious
non-convergence — it rejects the resolution-5 sweep at 26% shift and 33% error
— and certifies nothing beyond that. Fixing it means changing the default
resolutions, which changes what every sweep in the application reports and
costs solve time on every one; that is a fire with a cost measurement in it,
not a paragraph here.

Three fires, three versions of the same mistake: assuming a ratio, a range, or
a two-mesh agreement bounds an error, and finding each time that it does not.
The pattern worth extracting is that agreement between two nearby
configurations is evidence of *smoothness*, not of *accuracy*, and this
project has now paid for that lesson three times.

18 new tests; suite 931 passed, 121 deselected (fast tier).


## Session 158 — buying an honest error bar, and what it cost

Last fire ended with a specific deferral: the application's default sweep
reports an exponent 19% from closed form and passes every test, and fixing it
"needs its own fire with the cost measured". This is that fire.

**The question was which pair of mesh resolutions to solve on.** A sweep
solves twice and reports the disagreement between the two fitted slopes as its
uncertainty. With resolutions 8 and 10 that disagreement is 7.2% while the
true error is 19.1% — the two meshes are close together, so they agree with
each other and are both wrong.

| pair | shift | bounds the error? | cost |
|---|---|---|---|
| 8 / 10 | 7.2% | no | 1.00x |
| 8 / 12 | 12.0% | no | 1.18x |
| 8 / 16 | 17.2% | no | 1.40x |
| 8 / 20 | **21.3%** | **yes** | 1.42x |

Only the widest pair sees more of the error than it hides. The price is 1.42x
on a sweep's wall clock, and it is cheaper than the table suggests it should
be: resolution 20 solved in 161.7 s against resolution 16's 158.1 s despite
25% more elements, so the last step up was nearly free.

**I ran it rather than assembling it.** The pair shifts above are arithmetic
on exponents measured separately, which is exactly the sort of reasoning that
has been wrong three fires running, so the new defaults were put through a
real `sweep_document`: alternate **-2.848**, shift **21.32%** against a
predicted 21.3%, `exponent_resolved` **False**.

**One thing I checked because it could have quietly broken everything.**
Widening the pair also widens the *response* disagreement, which feeds the
span test — the older, unrelated check that a trend beats its own noise. The
noise floor went from 0.2342 to 0.5072. Had `5 x noise` crossed the span of
4.12, every sweep in the application would have started reading untrustworthy
for a reason having nothing to do with the exponent. It did not: 2.536 against
4.12. Reasoning said it would be fine and the measurement agreed, which is the
only order those two belong in.

**What the user sees now.** The default sweep marks its exponent unverified.
That is the right answer — it is 19% from closed form — and it is what this
project says it prefers: an uncertifiable sweep shown as a rejected
measurement rather than a result with a footnote. It read trustworthy an hour
ago.

**Why I did not raise the primary resolution instead**, which would have made
the number better rather than merely honest: resolution 12 sits 9.3% from
theory, but its shift against 20 is 8.3% — still under-reporting, at 1.64x. It
buys a better answer and leaves the error bar lying. Widening the alternate
buys an error bar that tells the truth about an answer I have not changed.
Those are different purchases and this fire could afford one.

**Not done, and named:** the strain margin's second resolution is still 10. It
measures peak strain magnitude, not a slope, and has its own convergence
behaviour that I have not measured. Widening it because widening helped
somewhere else is the assumption this project has now paid for three times, so
there is a comment at the call site instead of a change.

13 new tests; suite 944 passed, 121 deselected (fast tier).


## Session 159 — the same question as last fire, with the opposite answer

Last fire I widened the sweep's second mesh from 10 to 20 because the wider
pair made its error bar actually bound the error, and I deliberately did *not*
touch the strain margin's 10 — peak strain is a different quantity, its
convergence is its own, and widening on the strength of an unrelated result is
the assumption this project has paid for repeatedly. So this fire measured it.

**Wider is worse here.** Peak strain rises 0.477, 0.561, 0.625, 0.701 of the
closed form at resolutions 8, 10, 12, 16 — and then falls to 0.670 at 20. The
sequence turns around, which `sim.strain` already documents for this quantity
and which I have now reproduced on a different part. Resolution 20 sits back
down the far side of the turn, so an 8 / 20 pair reports **less** spread
(40.5%) than 8 / 16 (47.0%) while being no closer to the answer.

So the constant is 16, and the general rule is narrower than last fire's:
widening the pair helps when the quantity converges. Peak strain does not.

**One correction I nearly skipped.** Against the surface closed form the error
at resolution 8 is 52.3%, which is alarming enough to publish. But `peak` is an
element-**centroid** maximum and the closed form is a **surface** strain — the
statistic cannot reach 1.0 at any mesh. I measured the ceiling rather than
deriving it, and I am glad I did: I would have computed 0.75 from cell centres,
and tet centroids are not cell centres. It is **0.8819**, and constant across
resolutions because `min_cells` pins four cells through the thickness.

That correction is not cosmetic. Against the raw closed form no pair bounds the
error and the honest answer would have been "leave it at 10, nothing helps".
Against the achievable ceiling the error is 45.9% and 8 / 16 bounds it at
47.0%. The correction is what makes a decision possible, and quoting 52.3%
would have been a sampling artefact reported as solver error.

**Two constants that disagree, on purpose.** `STRAIN_ALTERNATE_RESOLUTION = 16`
and `harness.ALTERNATE_RESOLUTION = 20`. Sharing one would read tidier and
would have buried the finding. Last fire's test asserting the strain margin was
"left alone as unmeasured" now fails, correctly — I rewrote it to assert the
two constants differ and why, rather than deleting it.

**What I have not established:** the ceiling correction assumes the peak
element is the outermost one and that bending is linear through the thickness.
Both hold on a clamped beam and neither is checked for a general part — on
something whose peak sits at a fold rather than a clamp, 0.8819 is the wrong
divisor and 16 would need re-deriving. Tier 2's strain has never been measured
this way.

13 new tests; suite 957 passed, 121 deselected (fast tier).


## Session 160 — noticing that I had run seven validation sessions in a row

**This session adds a capability, and the first thing worth writing down is
why that needed saying.** Sessions 2.51 through 2.57 were all measurement:
guards for mesh under-resolution, cell elongation, the envelope's condition,
the sweep's elongation note, the exponent's own spread, and two resolution-pair
calibrations. Each was a real finding and several corrected earlier mistakes of
mine. None of them left a user able to do anything new.

M-P6 rule 7 allows two such sessions consecutively. I ran seven. The rule
exists because Mary's audit found exactly this pattern occupying 21% of the
project — "entirely about the measurement apparatus, with no user-facing
capability added" — and I walked back into it one careful, well-verified fire
at a time. Every individual step was defensible, which is how the loop works.

**So: the loft's profiles.** `LoftParams` carried a note saying "edit the
profiles themselves in the document for now". A loft *is* its two profiles;
without an editor, placing one in the application gave you a shape you could
not change except by hand-editing project JSON. The editor already existed —
kind selector, dimensions, polygon canvas, fillet guard — sitting inside
`SketchExtrudeParams` where only the extrude could use it. It is now
`SketchEditor` and the loft has two of them.

Extracted rather than duplicated. A second copy would have been faster to
write and would have drifted from the one carrying the fillet refusal.

**Verified against a closed form, because "a control appeared" is not
evidence the edit reaches the geometry.** A linear blend between two squares
of half-width `ha` and `hb` over `L` encloses `4L/3 (ha^2 + ha hb + hb^2)`.
Editing the end profile through the node's params gives 0.9997, 0.9977,
0.9902 and 0.9716 of that at half-widths 4, 3, 2 and 1 — every one from below,
and the deficit growing as the end profile shrinks. That last part is not
noise: it is the corner chamfer measured in 2.43 becoming a larger share of a
smaller section, so the test pins the *trend* rather than one tolerance, and a
change that made the loft uniformly worse could not pass by matching a single
point.

**Two tests of my own needed updating and neither was a defect.** The A1
reachability test from 118 sliced `SketchExtrudeParams` looking for the sketch
kinds, which now live in the shared component; its claim — polygon is
reachable from the panel — is unchanged, so it follows the component. And my
first attempt at "the stale instruction is gone" searched the whole file and
failed on my own docstring quoting the old note. Both were the fragile-anchor
lesson from 145, which I have now paid for a third time; both slices are
structural.

**Not done:** the `Sweep` node's path is still not editable, and the `indices`
selector editor is still read-only. Same shape of gap, still open, and now
written down where the next fire will see them.

15 new tests; suite 967 passed, 126 deselected (fast tier); the 5 new slow closed-form tests run explicitly, 5 passed.


## Session 161 — the path a sweep follows, editable at last

2.46 recorded that the `Sweep` node's path could not be edited from the panel.
2.58 recorded it again. It is the same shape as the `up` control that took two
fires to close, so this fire closed it before it could be written down a third
time.

The panel had a corner-blend slider and a profile-roll control — the two
*decorations* of a swept solid — and no way to touch the polyline it follows
or the section it carries. A Sweep placed in the application was whatever it
was created as, unless you went and edited project JSON.

`PathEditor` is one row of x/y/z per point with add and remove. Number inputs
rather than sliders, which is a departure from the rest of the panel and a
deliberate one: a path worth having is four or five points, and fifteen
sliders is not an editor. The profile reuses last fire's `SketchEditor`, which
is the return on having extracted it rather than copying it.

**Verified against `A L` and against a number from a fire two weeks ago.**
Straight paths of 20, 30, 40 and 60 mm enclose 0.998, 0.997, 0.997 and 0.998 of
area times length. Then the check I actually wanted: a 90-degree corner loses
**0.473 profile radii**, and 2.45 measured **0.465** by an entirely different
route — driving `sweep_along_path` directly rather than through the node, on a
different part, in a different fire. 1.7% apart. That is the evidence that an
edited path reaches the geometry the kernel was characterised on, which
"a control appeared and the mesh is not empty" would not have given.

**My first bend measurement was wrong by 18x** and the size of the error is
what saved it. It reported 8.676 radii lost against an expected 0.465. The
bent path ran to z = +30 and my mesh bounds stopped at z = 8, so most of the
second leg was simply outside the box — I was measuring truncation. Had the
bounds been slightly too small the number might have been 0.6 and plausible.

**The kernel's own guards are now enforced where the mistake is made.**
`sweep_along_path` refuses fewer than two points and refuses coincident
consecutive points, both added in 2.44. An editor that can author either and
then surface a compile error on a node the user has already placed is a worse
experience than one that cannot author them: removal stops at two points, a
new point extends along the last segment rather than duplicating its endpoint,
and a duplicate pair is reported inline. The panel's default path is itself
tested against both guards, because that default becomes geometry the moment a
node is placed.

**Not done:** the `indices` selector editor is still read-only. That is the
last of the three capability gaps 2.58 listed, and now the only one.

17 new tests; suite 978 passed, 132 deselected (fast tier); the 6 new slow closed-form tests run explicitly, 6 passed.


## Session 162 — the last gap was a bug, and the missing feature was correct

2.58 listed three capability gaps. Two are closed; this was the third: the
`indices` selector editor is read-only. I went to make it editable and found
that the interesting thing was why it was not.

**The panel could already create one, and doing so broke the solve.**
"Explicit node indices" was in the kind list, and choosing it seeded
`{"indices": []}` with no `n_nodes`. `Selector.mask` needs that number to
check the indices against the mesh it is being asked about — so the solve died
on `KeyError: 'n_nodes'`, which is not even the failure the guard was written
for. That guard raises a careful `ValueError` explaining that index selections
do not transfer between meshes, and a user coming through the panel never
reached it.

**The read-only editor was the correct half.** An index selection means
something only against the mesh it came from, and a parameter panel has no
mesh. Nothing in `softcad` constructs one — both call sites are tests. So the
"missing feature" was a feature that cannot exist at that layer, and the
actual defect was offering it at all.

**I measured the claim that makes `indices` the exception**, rather than
taking the module's word for it. `boundary.py` opens by asserting a selector
is a predicate over space and not a list of indices, "because index-based
selections would dangle the moment a slider moves". Remeshing from 200 to 500
nodes: `half_space` selects 0.40 then 0.55 — the same region, differently
sampled, no error. `box`, `sphere` and `all` likewise. The index list raises.
The founding claim holds, and it is the reason this kind is special rather
than merely awkward.

**So the fix is a removal and a better error.** The panel no longer offers
`indices` and no longer seeds it, but still renders one that arrives from the
API — a document may hold one built in Python, and a panel showing nothing for
it would hide a boundary condition that is really there. The kernel now
answers a missing `n_nodes` with a sentence naming the four predicate kinds
instead of a `KeyError`.

**One test of mine had to be relaxed, carefully.**
`test_every_selector_kind_has_an_editor` asserted the panel offers an editor
for every kind the kernel evaluates — the exact assumption this fire
overturns, and a good rule that needed one named exception rather than
quiet deletion. The exception is a constant with the reasoning on it, and a
second test asserts the panel still *displays* the kind it may not create, so
"not offered" cannot drift into "not shown".

**Not done:** nothing in the product creates an `indices` selector at all now.
The kind is reachable only by a Python caller writing one by hand, which is
what it was for — but a capability with no producer is worth someone deciding
about, and this fire only establishes that the UI is not where it comes from.

17 new tests; suite 993 passed, 132 deselected (fast tier).


## Session 163 — a revolve you can draw the profile of

Three fires ago the loft's profiles became editable, then the sweep's path and
profile. This is the last of the four: `RevolveParams` had width, height and
offset sliders and never set the sketch `kind`, so every revolve in the
application had a rectangular section.

That restriction is worse here than anywhere else. `RevolveNode`'s docstring
says a revolve "gives every bellows, diaphragm, bladder and tube, which is
most of what a pneumatic soft robot is made of" — and a bellows is defined by
the fold in its section. The one node whose shape space matters most to this
project was restricted to the one profile that cannot express it.

**Verified with Pappus's theorem**, which is the right tool because it holds
for *any* solid of revolution and so covers all three profile kinds with one
law. A rectangle at offset 10 comes out 0.9986 of `2 pi Rbar A`, a circle at
offset 9 — a torus — 0.9982, and an eight-point folded section 0.9991. The
last one's expected volume is built from the shoelace area and centroid of the
points, 56.000 mm^2 at radius 8.7143, so nothing in the prediction comes from
the mesher.

I also checked the two *ratios* Pappus implies, on a coarse mesh where the
absolute volume is poor but the ratio is not: doubling the offset doubles the
volume, and doubling the width doubles it. Those confirm the controls are
wired to the quantities they claim, which the absolute check alone would not
distinguish from a lucky constant.

**The offset control stays, and it needed thinking about.** For a revolve the
sketch's first coordinate *is* a radius, so `center[0]` is not a position but
the distance from the axis — the difference between a tube and a solid of
revolution. It appears only for rectangle and circle: a drawn polygon carries
its own coordinates, and an offset slider would be a second and conflicting
way to say where the profile sits. Switching kind carries the existing offset
over, because a rectangle seeded at the origin straddles the axis and
everything past it is silently discarded. The node warns — 2.42 put that
warning in — but defaulting someone into the warned case is not a good first
move, and the two tests for that guard are now exercised from a profile a user
can actually draw.

**Not done:** the offset slider bottoms out at 0, so the parametric kinds
cannot author a profile that crosses the axis at all, while a drawn one can.
That asymmetry is deliberate — the crossing case is the one the node warns
about — but I have not checked it against what someone would expect from the
control.

15 new tests; suite 1005 passed, 135 deselected (fast tier); the 3 slow Pappus tests run explicitly, 3 passed.


## Session 164 — a published accuracy band that contained none of its measurements

I set out to check whether Tier 2 had ever been swept for cell shape the way
Tier 1 was. It has not and cannot be — Tier 2 meshes with tetgen rather than
the grid mesher, so cell elongation is not a thing it has. What the search
found instead was in the envelope.

**The band was `(0.71, 0.75)` and the deflections behind it are 0.693 and
0.725.** The floor sat above the lower measurement; the ceiling was never
reached by anything. The rotations the entry also cites, 0.707 and 0.736, miss
0.71 too. A band that excludes its own evidence is worse than no band, because
`report.py` puts it on every analysis the tool emits.

**The thing that made this hard to see was a comparison that was never valid.**
`tier2.py`'s quality table reads 0.583 at the default ratio, which looks like a
flat contradiction of 0.725 and was what drew me in. It is not a contradiction:
0.583 is an 80mm beam with a 12x20 section against a bending+shear closed form
of 3.198 mm; 0.725 is a 100mm beam with a 10x10 section against a bending-only
one of 3.373 mm. I checked both closed forms arithmetically before believing
either. My first hypothesis — that the band described a finer mesh than the
default produces — was wrong, and the table's own top row said so: 28557
elements reads 0.619, *below* the band's 21688-element 0.725. More elements,
lower fraction, which is the signal that the parts differ rather than the
meshes.

**So I reproduced both before moving anything.** The slender beam at sr32/te500
came back 6521 elements and 2.336898 mm — session 101's number to seven
figures. The stubby beam at sr48/te500 came back 17601 elements and 0.5828 —
the quality table's 0.583. Both historical numbers are real and were measured
on different parts.

**The new measurement is the one that matters.** The stubby beam at the
slender beam's exact settings, sr32/te500, reads **0.6213** against the
slender's 0.6929. Same solver, same settings, seven points apart on the part
alone. Section aspect moves this tier as much as refinement does, so the
envelope is a spread across parts and cannot be a tolerance on one. Corrected
to (0.58, 0.73), with the part-dependence and `TIER2_ELEMENTS = 500` — where
the application actually solves, which is the coarse end — both written into
the caveats.

**A convergence claim fell out of it.** The module said the tier approaches the
closed form as the mesh refines. Tightening `quality_ratio` does, monotonically
across all five measured values. Raising `surface_resolution` does not: 9521
elements read 0.6213 and 17601 read 0.5828, in the wrong direction. The
plausible reason is that `surface_resolution` changes the decimated surface's
shape and not only its density, so the two solves are of slightly different
solids — but I have not measured that, and it is labelled as an explanation
offered. The docstring now scopes the claim to fixed geometry.

**And the knob the module calls its only real control was unreachable.**
`quality_ratio` is described as "the **only** knob that actually controls
element count", and the overshoot warning tells callers to raise it.
`solve_accurate` never forwarded it — passing it raised a `TypeError` out of
`solve_static`. So the product ran every Tier 2 solve at 1.8 with no way off
it, and the warning gave advice that could not be taken from where the caller
stood. Forwarded now, and a test asserts that every knob the warning names is
a parameter of the entry point, so the advice cannot go stale again.

**The limit is in the code**: past `ENVELOPE_QUALITY_RATIO_LIMIT = 1.8` the
mesher warns that the result is outside the published band. The solve still
works and still returns a smooth plausible number — it is only no longer the
accuracy the report attaches to it, which is the exact failure this project
keeps finding in new clothes.

**Something downstream got worse and I have left it visible.** The gripper
shortfall was bracketed 10.7x-14.0x from a bending end of 0.725. The band's
floor is now 0.583, so the bracket is 8.6x-14.0x and the claim that the part
is short "by an order of magnitude at either end" is no longer literally true
at the low end. The conclusion holds — nearly an order of magnitude at best,
more than one at worst — but it holds by less than it was stated to, and the
assertion now says 8.0 with the reason attached rather than quietly keeping 10.

**Not done:** why surface refinement moves the wrong way. The test would be to
hold the decimated surface fixed and refine only the interior. Also
`solve_accurate`'s default `target_elements=6000` ran past 25 minutes without
finishing a single solve, so the library default is a setting nothing uses and
the application's 500 is the real one.

24 new tests; suite 1029 passed, 136 deselected.


## Session 165 — the document whose job is precision had gone stale, twice

**Declared a validation and hygiene session** — the second consecutive, so the
next fire owes a capability under M-P6 rule 7.

Orienting turned up a superseded claim in ROADMAP.md itself. Last fire moved
Tier 2's band from 0.71-0.75 to 0.58-0.73 in `TIER_ENVELOPES`, the README and
the module docstring, and missed the **"Capability envelope today"** table —
whose own preamble says being precise about the envelope matters more than the
feature list, because the failure mode here is a plausible wrong number. It was
carrying one, put there by me.

It is the second occurrence in that same table. It already contains a
parenthetical apologising for claiming self-collision was missing long after
1.3 shipped it. Twice is a pattern, and the fix for a pattern is not a more
careful edit.

**So ROADMAP.md now has what README.md has had since 2.17.**
`test_roadmap_honesty.py` parses the live table and binds each claim to the
constant behind it — the three tier bands to `TIER_ENVELOPES`, the stiffness
ceiling to `TIER1_STIFFNESS_CEILING`, the Poisson cap to `DEFAULT_POISSON` —
plus a sweep asserting that *every* band-shaped number anywhere in the table
matches some envelope, which catches a stale figure in a row nothing maps by
name. The table states Tier 1's band twice, in two different rows, so that
sweep is not redundant.

**I verified it by reverting.** Putting 0.71-0.75 back fails three of the nine
checks; restoring the correction passes nine. A guard never shown to fail is
not a guard, and this project has shipped tests that passed while proving
nothing before.

**Scoped deliberately to live claims.** The `### 2.x` session entries are not
checked: 2.62's entry quotes the superseded band while explaining why it was
wrong, and a guard that forced history to be rewritten would destroy the log.
One test asserts the table contains no session heading; another asserts the
historical mention still exists, so "fixed" cannot become "erased".

**Then the second half, which the last fire had recorded and left.**
`solve_accurate`'s default `target_elements=6000` ran past 25 minutes without
finishing. The reason nothing caught it: **meshing is not the expensive half.**
At `surface_resolution=64` the default builds 37254 elements in about a second,
and the application's `target_elements=500` builds 19187 in about a second. The
mesh returns immediately and the Newton solve then sits there with no signal
separating slow from hung.

37254 is past every point in the measured cost table, which tops out at 28557
elements and 373 seconds — and the cost is not linear in the count: 1.6x the
elements between 17601 and 28557 costs 3.8x the time. So
`SLOW_SOLVE_ELEMENTS = 25_000` now warns, placed below 28557 so the warning
comes before the six-minute wait rather than after it, and above 19187 so the
interactive path stays silent and nobody is trained to ignore it. Both bounds
are pinned.

**The warning states its anchor instead of predicting a duration** — timings
are machine- and part-specific, so it quotes 28557 elements at 373s and says
"minutes, not seconds" rather than extrapolating a number for the caller's
part. Inventing that number would be precisely the error this project keeps
catching in other clothes.

**Assumption noted:** the default stays at 6000. A caller may want the finer
mesh, and changing a public default's cost and accuracy profile is a product
decision, not a fire's. It is announced now instead of silent.

**Not done:** whether the library default should be 500 to match the
application is Mary's call — as it stands it is a setting nothing in the
product uses. And 2.62's question remains open: why raising
`surface_resolution` moves the tier away from the closed form. The test is to
hold the decimated surface fixed and refine only the interior.

16 new tests; suite 1041 passed, 140 deselected.


## Session 166 — the analysis you ran first was quietly unexportable

Rule 7 owed a capability after two validation sessions, and the oldest
outstanding not-done in ROADMAP.md was the obvious one. 2.33 recorded it — *"a
user who runs a sweep and then a strain margin can export only the second"* —
and 2.41 recorded it again. It survived because nothing about it fails.

**One `last_report` slot on `ProjectRecord`.** The second analysis overwrote
the first, and the symptom was a downloaded file describing a different
analysis than the one the user meant. No exception, no warning, a completely
valid report of the wrong run. That is this project's signature failure in a
place containing no physics — which is probably why it sat for two sessions
after being written down twice.

**One slot per kind now**, keyed on the `ANALYSIS_KINDS` tuple that already
existed rather than a second list to drift from it, with insertion order as
recency so `last_report` still means the most recent and the export route's
default behaviour is unchanged.

**Verified by invariance**, since the claim is about state and there is no
closed form for it. The one that matters: a sweep retained alone and a sweep
retained *before a material comparison and a strain margin* produce
**byte-identical** markdown. A presence check would pass on a report that had
been retained and then mutated, and that would export wrong numbers while
looking repaired. Also checked: re-running one kind replaces only that kind;
`invalidate_solve()` drops all three rather than leaving one behind; asking for
the sweep after running a strain margin returns the sweep and does not contain
the string "Strain margin"; and omitting `kind` still gives the newest.

**The limit is in the code.** `_retain_report` refuses a `kind` outside
`ANALYSIS_KINDS` and names them in the message. A report retained under no key
would sit in memory unreachable from the export route, which is worse than not
retaining it — nothing would indicate the loss. The guard immediately caught
two call sites in `test_report_figures.py`, which is the evidence it does
something.

**A second way to get the wrong file was closed on the way past.** Both exports
were named `<project>-report.html`, so downloading a sweep and then a strain
margin overwrote one with the other in the downloads folder. The filename
carries the kind now.

**The panel lists the others.** `retained` comes from the server, not from what
the component remembers running, so an edit that drops every report empties the
list rather than leaving links that 409. The on-screen analysis is filtered
out, so the existing button still means "the report above" and the list means
"and these too".

**Not done:** the panel still *shows* only the most recent analysis. This makes
the older ones exportable, not viewable, so comparing a sweep against a strain
margin on screen is still impossible — that is a panel redesign and is the
obvious next capability. And the TypeScript is not compiled here: node is not
installed on this machine, so the cross-boundary guarantees are the Python
tests, which is the precedent this repo already runs on rather than a new
compromise.

23 new tests; suite 1064 passed, 140 deselected.


## Session 167 — I measured my own explanation and it was wrong

2.62 noticed that refining Tier 2's surface made its answer worse, offered a
reason, and was careful to label it "an explanation offered, not a
measurement". 2.65 left it as the open question. This fire measured it, and the
explanation did not survive.

**The claim was that `surface_resolution` changes the decimated surface's
shape**, so the coarse and fine meshes are different solids and the coarser one
is simply a more compliant beam. That is falsifiable, which is the only good
thing about it: a cantilever's deflection goes as `1/I` at fixed `E`, `L` and
`F`, so geometry alone has to produce the measured ratio 0.6213/0.5828 = 1.0661.

It produces **1.0059**. The bounding-box extents are identical to three
decimals at every resolution, and both the meshed volume and the meshed second
moment converge *toward* the exact box as the surface refines — 0.9843, 0.9901,
0.9941 of exact `I`. So geometry says the finer mesh should be 0.6% **stiffer**,
which is 9% of the observed effect with the sign of a correction rather than a
cause. I integrated `I` exactly per tetrahedron rather than lumping at
centroids, because a lumped estimate would have been wrong in the same
direction as the hypothesis.

**The other obvious candidate died too.** If the finer solve had hit its
iteration cap it would be under-deformed and read stiff, which is exactly this
signature. Both converged, both in 15 iterations.

**What it actually is: where the elements go.** At a fixed `target_elements`, a
finer surface buys a boundary skin and leaves the core coarse. Half the mesh
volume sits in the largest 4.8% of elements at sr32, 2.5% at sr48 and 1.7% at
sr64, with the p5-p95 size range widening from 7x to 37x. The element count
nearly doubles while the interior — where a beam's bending energy is — gets no
better resolved.

**The cross-check that makes it a cause is already in the module and cost
nothing.** `QUALITY_RATIO_ACCURACY[1.4]` is that same sr48 surface with a
tighter radius-edge bound, so the extra elements land in the interior: 28557
elements reading 0.619, recovering sr32's 0.6213. Refill the core and the
accuracy returns. Refine only the skin and it does not. I went looking for that
comparison expecting to have to run it and found 2.62 had already measured it
without knowing what it was evidence for.

**Written into the code**, because a rule this counter-intuitive will not
survive in prose: `volume_concentration` returns the fraction of elements
holding half the volume, and the mesher warns below 0.03 — placed between the
two measured meshes — naming `quality_ratio` as the way out. The control
matters as much as the threshold: a uniform grid mesh of the same beam scores
0.5010, so the metric is not just returning a small number for everything.

**The rule is the reverse of the intuitive one.** To improve a Tier 2 answer,
tighten `quality_ratio`. Raising `surface_resolution` is the one refinement
this project has measured to make the answer worse.

**Not done:** *why* a skinned mesh is stiffer in bending — coarse-core locking,
or badly-shaped elements at the skin/core transition — is not separated here. I
have a mechanism that predicts the direction and a cross-check that confirms
it, not a derivation. And the metric is characterised on one beam at one
element budget, which is why it warns instead of refusing.

14 new tests; suite 1072 passed, 146 deselected.


## Session 168 — the app runs the worst configuration measured, and nobody was told

2.66 built a mesh-grading metric. Following it to its consequence found a
defect in the shipped product and a defect in my own previous fire.

**The application's Tier 2 settings are the worst configuration measured in
this project.** `api/ws.py` sends `TIER2_ELEMENTS = 500` and lets
`solve_accurate`'s `surface_resolution=64` stand. On the reference cantilever
that is 19187 elements, concentration 0.017, **0.5221 of closed form** — below
the 0.58 floor of the band `report.py` publishes for the tier — in **588
seconds**. sr32 reads 0.6213 in 28 seconds. The shipped setting is beaten on
accuracy and on time by a factor of twenty-one.

2.66's concentration metric put all three configurations in the right order
before any of them was solved: 0.048, 0.025, 0.017 against 0.6213, 0.5828,
0.5221. That is the first prediction it has made rather than described. Three
points is consistent, not established, and I have said so rather than promoting
it.

**And it refuted my own threshold from 2.65.** sr64 has 9% more elements than
sr48 and takes five times as long, so element count is not the cost model.
`SLOW_SOLVE_ELEMENTS = 25_000` was placed above the app's 19187 deliberately,
with the stated reason that the interactive path should stay quiet — on the
assumption that 19187 elements was fast because it sat below the 28557/373s
anchor. It is the slowest thing measured. The threshold survives because it
catches the 37254-element mesh it was written for; its justification does not,
and the retraction is in the code beside it.

**I did not change the default, and the reason is a measurement.** A sphere is
insensitive to `surface_resolution`: 0.9793 to 0.9838 of exact volume from sr24
to sr64, concentration ~0.19 and well graded throughout. The pathology belongs
to box-like parts. Changing a shipped default on one beam is exactly the
generalisation session 101 was written to stop, so it is recorded with its
numbers as a decision for Mary instead.

**What I fixed is that none of this reached anyone.** `_node_notes` has carried
the rule in its own docstring since the gripper note: *"A warning that reaches
no user is not a warning."* It was written because a library node warned that
its fingers would not close and wrote that to the server log. The same hole was
open one layer down — everything `sim/tier2.py` has learned to say over four
sessions went to `warnings` and stopped at the log, and the solve payload had
no field for it. The single warning that fires on the app's own default path,
correctly reporting a mesh outside the published band, was invisible to anyone
using a browser.

`_capturing_solver_notes` now returns `(value, notes)`, called **inside the
worker thread** rather than around the `await`. That placement is deliberate:
`warnings.catch_warnings` swaps global state, so on the event loop it would
also catch warnings from whatever short message happened to be handled during
the solve and file them under the solve. Tier 1's `tetrahedralize` moved into
the threaded function alongside its solve — it is the call that warns about an
under-resolved part and about elongated cells, and it had been running outside
any capture at all.

**Verified by invariance**, since there is no number here to check against a
closed form: the value passes through unchanged; a quiet solve returns `[]` and
not `None`, because an absent field cannot be told apart from an older server;
repeated warnings collapse; distinct ones keep their order; and an exception
still propagates, since a capture that swallowed the failure path would cost
the user the message telling them what to fix. The toolbar renders the list
only when it is non-empty — a permanently visible empty box is how you teach
someone to stop looking at that spot.

**Not done:** whether the application should move off `surface_resolution=64`
is left open with the numbers attached. The concentration metric has predicted
an ordering it was not fitted to, but on one part at one element budget; a
second part would make it a model rather than a statistic. And analysis-time
warnings still do not travel this way — this is the solve path only.

20 new tests; suite 1092 passed, 146 deselected.


## Session 169 — the second part refuted the metric's headline claim

2.66 built the mesh-grading metric on one beam. 2.67 shipped a warning on it
and noted carefully that its apparent success at ordering three configurations
by accuracy was "consistent, not established". This fire ran a second part to
settle it, and the caution turned out to be the important part of that
sentence.

**On the slender 100mm 10x10 cantilever, concentration falls monotonically —
0.1158, 0.0669, 0.0285 — and accuracy rises and then falls: 0.6929, 0.7199,
0.5940.** The middle step is ordinary convergence toward the closed form from
below, which is the only direction a displacement element may approach from,
and the metric predicted a degradation there. The ordering that looked so
convincing on the stubby beam was a property of that beam.

I recorded the prediction before solving, which is the only reason this reads
as a refutation rather than as a result I could have narrated either way. The
mesh statistics were measured first, the prediction written down, then the two
solves run.

**What survived is the cost claim, and it survived on all six points.** Every
drop in concentration raised the solve time, on both parts, and far faster
than element count moves: 1.5x the elements for 7.4x the time on the slender
beam, 1.09x for 5.0x on the stubby one. That is now what the warning leads
with. The mechanism — tiny surface elements against large interior ones being
ill-conditioned for the Krylov solve — is an explanation offered; the timings
are the measurement.

**Two limits I found by checking rather than by assuming.** The threshold
over-flags: the stubby beam's sr48 sits below it and reads 0.5828, inside the
published band, so the warning's old claim that a flagged mesh is "outside the
accuracy band" was false and is gone. And the number is not comparable across
parts at all — the slender beam's middle mesh is better graded than the stubby
beam's best — so it ranks configurations of one part and nothing else. Both are
now in the constant's docstring and in the warning text.

**The claim that remains, at its real strength:** on each part, the least
accurate of the three configurations is flagged. That is two parts agreeing,
which is a pattern and not a law, and the warning says two parts rather than
implying generality.

**Not done:** a third part would separate "the worst mesh is always flagged"
from "two beams happened to agree". All six points are one element budget and
one load case; a pressurised part, where this tier reaches 0.955 against Lame
instead of ~0.6 against a cantilever, may grade and converge differently.
The application's `surface_resolution=64` is still a product decision — this
fire strengthens the case against it on time, with 541s and 588s now measured
on two different parts, and weakens the accuracy half of that case.

18 new tests; suite 1110 passed, 146 deselected.


## Session 170 — the analyses were the path where the silence mattered

2.67 carried mesher and solver warnings to the user on the solve path, and
wrote down that the analysis path still dropped them. Picking that up, the
asymmetry is worse than it sounded: a solve is one mesh, and an analysis is
many. A parameter sweep runs `2N` solves, any of which can trip the mesh-grading
check that 2.66 added, and the person who ran it saw none of them. Neither did
the exported report — a document whose stated purpose is that a caveat should
not evaporate the moment a number is shared.

**All three analyses now capture**, each around the `to_thread` call that does
its solving. I merged the notes into the analysis's existing `notes` list
rather than adding a field, so the panel renders them and `_retain_report`
carries them into exports without a second path to keep in sync. One test
asserts the merge precedes `_retain_report` in all three functions, because
getting that order wrong would put the caveat on screen and leave it out of the
file — which is the exact split `Report` was built to close.

**The cap needed more thought than the capture did.** On the solve path
de-duplication is enough: the same warning fires for a mesh and a re-mesh and
collapses to one line. On the analysis path it is not, because the grading
warning quotes the concentration it measured, so sixteen solves give sixteen
*distinct* paragraphs that differ in a decimal. Twenty blocks of near-identical
text buries the result as thoroughly as saying nothing.

So `SOLVER_NOTE_LIMIT = 6`, and past it the rest become a line stating how many
were hidden and where to find them. The tests pin the *number*, not just that a
summary appears — hiding 1, 3 and 17 each report their own count, and a single
hidden warning reads singular. A cap that misreports how much it hid is worse
than one that hides nothing, because the reader stops looking believing they
have seen nearly all of it.

**Verified over the wire rather than at the helper.** A sweep whose solve
raises a warning comes back with it in the `analysis` payload's notes, and
`GET /export/{id}/report.md?kind=parameter_sweep` contains it as well — so the
screen and the file agree. I also pinned that dedup runs *before* the cap:
fifty copies of one warning collapse to a single line and report no phantom
hidden ones, which is the failure a cap layered the other way round would have.

**Not done:** the notes are flat strings, so a sweep tripping one check at eight
of sixteen solves shows eight paragraphs differing in a number. The right fix is
to group them — "8 of 16 solves reported mesh grading, worst 0.014" — which
needs the warnings to carry structure instead of prose, a change in
`sim/tier2.py` rather than at this layer. The cap makes that readable; it does
not make it good.

14 new tests; suite 1124 passed, 146 deselected.


## Session 171 — the warnings now carry their number, not just their sentence

2.69 ended by saying the six-note cap made analysis warnings readable and not
good, and named the fix: give the warnings structure so repeats can be grouped
instead of truncated. This is that.

**The problem restated precisely.** De-duplication works on the solve path
because the same warning fires twice with identical text. It fails on the
analysis path for a reason that is a feature elsewhere: the mesh warnings quote
the number they measured. Sixteen solves produce sixteen paragraphs that differ
only in a decimal, so nothing collapses them, and the cap showed six and
counted the rest.

**`MeshQualityWarning` carries `kind` and `value`** — which check fired, and
what it measured. Sixteen grading warnings become one line naming the count and
the range: `[16 solves in this run reported this; measured 0.01 to 0.025]`
followed by the unchanged explanation.

**Range rather than worst, and I want the reason recorded.** A grading
concentration is bad when low; an element count is bad when high. Ranking a
group would need a direction per kind, and the next check someone adds would
get it wrong by default — silently, since a wrongly-ordered range still reads
fine. A range needs no direction and cannot be wrong in that way.

**The compatibility half got the same attention as the feature.** It subclasses
`RuntimeWarning` and its `str()` is the original sentence, so existing filters,
`pytest.warns(RuntimeWarning)` and every log line behave as before. Three tests
assert exactly that, because this is a change whose failure mode is silence: a
filter that stops matching does not announce that it stopped.

**Verified against the real mesher.** A `sr64/te500` mesh of the reference
cantilever raises `mesh_grading` and `element_overshoot` carrying their kinds,
and the grading warning's `value` equals `volume_concentration` of the mesh it
just built, to 1e-9. That last check is the one that matters: if the attribute
were a plausible-looking placeholder rather than the number the check used, the
grouped range would be fiction rendered in a tidy bracket — which is this
project's failure mode wearing new clothes.

**Written into the code:** `diagnostics.warn` refuses a kind outside `KINDS`
and lists them. Two spellings of "grading" would form two groups and read as
two independent problems, so the key is validated rather than trusted. The
helper also defaults `stacklevel` to 3, since it adds a frame — a warning that
blames the wrong line is worse than one with no location, because the innocent
line it names is the one that gets edited.

**Not done:** only the four Tier 2 checks are converted. `sim/tetmesh.py`'s
under-resolved-part and cell-elongation warnings sit on the **Tier 1** path,
which is the default and therefore the path most solves take, and they still
emit plain `RuntimeWarning` — so they group by exact text and repeats carrying
different numbers still stack up. Their keys are reserved in `diagnostics.KINDS`
and the call sites are untouched, which is the next obvious slice.

20 new tests; suite 1142 passed, 148 deselected.


## Session 172 — the grouping reaches the default path

2.70 structured the four Tier 2 mesh checks and wrote down that
`sim/tetmesh.py` was left alone. That omission mattered more than it sounded:
Tier 1 is the default quality, so it is the path most solves take, and a sweep
runs `2N` `tetrahedralize` calls each raising cell-elongation with a different
aspect number. The `2N`-paragraph problem the structure was built to fix was
still fully present on the busier path.

Three checks converted — under-resolved part, elongated cells, collapsed
cavity. The keys 2.70 reserved now have producers, and a test asserts each one
is actually used, because a reserved key with no producer is the same as no key.

**Measured rather than assumed.** Bounds far larger than the part raise
`part_underresolved` with value 1.00 cells across the thin axis; a 120x6x6 bar
at resolution 5 raises `cell_elongation` at 16.09x. In both cases I parsed the
number back out of the warning's own sentence and compared it against the
attribute. That check is the point: if the attribute were a plausible
placeholder rather than the number the check used, every grouped range would be
fiction rendered in a tidy bracket, which is this project's failure mode with
better typography.

**`stacklevel` was the trap.** Both checks live in private helpers and used
`stacklevel=3` so the warning blames whoever called `tetrahedralize` rather
than the helper. `diagnostics.warn` adds a frame of its own, so they need 4 —
and getting that wrong produces a warning that points at a line inside the
mesher, which reads as a bug in the mesher rather than a problem with the
caller's mesh. The tests assert the blamed file is the test file and not
anything under `softcad/`, so this cannot drift.

**Grouping confirmed on this path, not just in the abstract:** six meshes of the
same elongated bar now give one note saying "6 solves in this run reported
this", where before they gave six paragraphs differing in an aspect ratio.

I also re-checked backward compatibility here rather than assuming 2.70's
result carried over, because `pytest.warns(RuntimeWarning)` appears throughout
the suite for exactly these two checks. Still `RuntimeWarning`, text unchanged.

**Not done, and stated as an assumption:** I did not re-run the full
closed-form suite. This fire changes warning emission and touches no numeric
path, so the physics should be unaffected; I ran the slow tests for the files
touched — 72 passed — rather than the whole `slow`/`solve` set, which contains
Tier 2 solves measured at up to 588 seconds each. If the assumption is wrong it
surfaces as a physics failure in a later fire rather than as silent drift,
since those tests are still there.

**Also not done:** `tree/nodes.py`'s library-design warnings — the gripper
saying it will not close — are not mesh checks and stay plain. They reach the
user through `_node_notes`, attached to the node that raised them, so grouping
would be wrong for them. But there are now two warning mechanisms and nothing
says which a new warning should use.

12 new tests; suite 1154 passed, 148 deselected.

## 2026-09-27 — swimmer flotation reaches the app

Users can now start an editable swimmer hull and run six static checks from the
app: mass/volume, submerged buoyancy, surface waterline, submerged ballast,
surface trim, and sealed-cavity pressure at depth. Controls expose water type,
sealed/flooded cavities, up direction, sampling, and the relevant placement/depth
inputs. Results include the server's qualification marks, basis, limits, and
HTML/Markdown report links. Empty installations start with the swimmer hull.

The eleven defects recorded in `AUDIT.md` have implementation fixes and
regressions. Long WebSocket jobs use document snapshots and revision/request
checks; editing, switching projects, cancellation and disconnects cannot restore
an obsolete job's result. One worker bounds concurrent native analysis work;
cancellation cannot forcibly stop native code. Undo/redo now save to disk, project
IDs are contained in storage, and missing development API proxies are present.
Accurate solvers explicitly reject unsupported contact conditions. P2 honours
material Poisson ratios when requested, finite patterns preserve positioned
geometry/material frames, and overlapping application warning-capture windows
share their process-state lifetime. Arbitrary foreign warning contexts with
crossing lifetimes remain outside that capture contract.

Validation used one heavy Python process at a time with OMP, OpenBLAS and MKL
thread counts pinned to one:

- Default tier: **1,710 passed, one skipped**, covering all 1,711 selected tests
  in serial batches. The skip is Windows file-symlink creation permission.
  Existing instance-level synthetic geometry fixtures were updated for immutable
  job clones; old frontend/doc source checks were updated to the current wording
  and actions. Their numerical assertions were retained. JUnit results and later
  reruns were reconciled by test ID; no failed case remains.
- Focused core run: **40 passed** (21 pattern, 17 boundary-condition guard, two
  marked P2 tests), including five small P2 solves. Four selected regressions
  failed with historical core implementations loaded in memory. Three historical
  frontend behaviors also failed their assertions: project-switch isolation,
  edit invalidation, and refusal/busy cleanup.
- Frontend production build, lint and `npm run check` passed. The latter includes
  **18 executable store/live-proxy checks**, tier presentation and swimmer input
  checks. Build retains the existing large-bundle warning.
- Browser checks exercised all six analyses, salinity controls, cavity assumptions,
  cancellation, project switching, and edit/undo. The displayed HTML report URL
  was retrieved over HTTP and checked for its result and limitations. Each of the
  six analysis routes also passed an immediate HTML-export regression.
- `examples/gripper_finger.py` exported a watertight STL: 66,676 vertices and
  133,348 faces. The restarted demo backend and frontend-proxied health route
  returned `ok`. No browser reload was verified after the restart because the
  automation browser surface was no longer available.

Independent read-only code review found no new actionable defects. Claim review
corrected stale agenda descriptions and overly absolute cancellation prose.
The agenda now records the approved swimmer target and already-decided fTetWild
migration; its fresh full solve-tier prerequisite and remeasurement remain.
Queue #306's warning assertion is covered by this milestone (#307).

This is static hydrostatics of the undeformed body. Swimming speed, thrust,
drag, added mass, gait/control, physical time response, collapse resistance,
and measured material-batch validation remain unbuilt. Qualification questions
#61, #246 and #262 remain open. The full slow/solve tier was not run here.

## 2026-09-27 — a guided workspace with the full CAD toolset retained

Queue #308 adds a Model → Check flotation → Results entry point, direct starter
hull/cavity dimensions, material selection, visible next actions and in-app help.
Dimension validation rejects open walls and a tail disconnected from the hull.
Custom graphs keep their Advanced CAD editing path. New swimmers are separate
projects; the selected project is remembered across refreshes.

All tools / Advanced CAD retains the previous shape, material, load, solver,
animation, comparison, feature, parameter, sweep, Describe and fabrication paths.
Panels stay mounted when changing tabs or workspaces, preserving their local
settings. Undo/redo remain in the header at narrow widths. The guided viewport
shows nominal geometry without hidden provenance picking or deformation colours;
the advanced viewport retains the simulation views and legends.

The six static checks use question-based choices, with orientation, resolution
and ballast tuning under Advanced settings. Results show server-rendered key
quantities and uncertainty, visible qualification warnings, expandable full
measurements/bases/limits, and report links. No physics or backend code changed.

Validation:

- Frontend production build, lint and all `npm run check` checks passed, including
  18 existing store/proxy checks and the new starter-recognition/dimension checks.
  The existing large-bundle warning remains.
- 27 focused Python UI/registry/qualification/viewport checks passed in two runs
  (22 and 5), with numerical thread counts pinned to one. The full numerical
  suite and gripper export were not rerun for this frontend-only change.
- Browser testing created a separate sample, rejected a disconnected-tail edit,
  accepted a valid hull edit, verified undo/redo and refresh persistence, and ran
  surface waterline through automatic advancement to Results. The result retained
  its unverified freeboard mark and uncertainty. Feature selection reached the
  existing parameters and fabrication controls; a mold setting survived tab and
  workspace switches.
- Visual checks covered desktop and the 660-pixel app window. A 375-pixel width
  check also found no horizontal page overflow. Narrow check/result views put the
  active controls before the 3D preview.
- Independent review found and resolved lost narrow-window undo, missing
  reconnect identity, nominal-camera/picking leaks and discarded advanced-panel
  state. A command inventory found the prior tools still reachable.

The known physical qualification limits and unbuilt swimming dynamics recorded
above remain. This change makes the existing capabilities easier to discover.

## 2026-10-14 — full completion plan and additional usable analysis tools

Queue #309 reconciles PRODUCT's nine stages, the approved plan, Mary's sketch/
interaction requirements and cross-cutting work into `docs/COMPLETION_PLAN.md`
and three source-backed readiness ledgers. The inventory has 144 rows:
13 Ready, 57 Partial, 69 Missing and 5 Requires external evidence. Rows overlap
and have different effort; these counts are not percent complete. The plan
preserves existing features, prioritizes the known result-qualification bugs,
then persistent intent, authoring, measured batches, fabrication, physical
actuation/swimming, optimization, controls and release acceptance. Packaging,
local versus hosted scope and the zero-GitHub-spend decision are explicit.

All tools now exposes rod analysis with input/applicability guidance, a linear
deflection plot, server qualifications/notes and retained report links. The API
refuses unsupported boundary conditions, invalid discretization, missing drive/
support or material; the rod solver refuses an empty combined support selection
and any load that selects no rod nodes.
The benchmark basis explicitly belongs to 25 nodes. Existing solvers and
analyses remain reachable; the sweep tab is named Analyses & sweeps.

Fabrication adds sampled minimum-wall reports and explicit linear/volumetric
percentage-shrinkage STL requests. Existing part/USD/mold/slice exports remain.
The mold's existing distance setting is labelled cavity offset to distinguish
it from percentage compensation. New fabrication requests/results are discarded
after document/project changes. Unknown wall locations serialize as null, not
NaN or an invented origin. The displacement legend now follows animation data
before retained static solves (queue #65).

Validation used one numerical Python process at a time, with OMP/OpenBLAS/MKL
thread counts set to one:

- Frontend production build, lint and all `npm run check` checks passed. The
  production build retains the existing large-bundle warning. Checks include
  18 store/proxy scenarios, rod inputs/plots, fabrication units/freshness and
  rendering the actual legend component.
- 92 distinct focused Python tests passed: 26 rod/core/applicability/API checks,
  59 export/wall/shrinkage/UI-registry checks, one separately selected marked
  shrinkage HTTP export test, and six README honesty checks. A separate collection
  reported 1,925 tests: 1,730 default-tier and 195 marked slow/solve.
- Historical code loaded in isolated processes failed all 13 new rod request
  guard regressions, all four applicability regressions and the no-sample wall
  HTTP regression. The legend check also rejects an in-memory mutation that
  removes animation precedence. The original source files were not changed
  during these historical-code checks.
- Browser checks verified retained advanced groups/exports, rod missing-support
  and invalid-segment guidance, and preservation of the edited segment count
  across tab changes. A real wall request displayed its value, location, sample
  count and resolution caveat. A zero-percent linear export completed its HTTP
  request and displayed scale factor 1. The browser download event timed out,
  so file receipt was not verified through browser automation; the separate
  HTTP test verified actual STL bytes and linear/volumetric response headers.
- Independent plan/claim review corrected prerequisite cycles and added explicit
  packaging/deployment gates. Independent code review found the empty-selection
  and missing-material rod gaps, which were fixed and regression-tested.

This is a focused checkpoint, not a fresh full numerical validation or a
completed product. Freeboard/GM/material-comparison issues #246/#262/#61 remain
open. HTTP fabrication busy state remains local to the export panel and can
overlap a subsequently started WebSocket solve; shared job coordination is
explicitly included in P0. The physical-data and larger solver/control/FSI
dependencies remain in the requirement ledger.

## 2026-10-14 — comparison convergence and readable playback qualification (#61/#64)

User-facing repair in P0: an unfinished material-comparison animation no longer
passes its qualification gate merely because its materials are presets. Ramp
frames retain their numerical-rest verdict, iteration count and iteration cap.
Missing or incomplete diagnostics remain unchecked; dynamic playback has no
quasi-static convergence verdict. The existing 25-step interactive cap stays.
Numerical rest is explicitly a prerequisite, not physical accuracy validation.

The Python comparison table marks unfinished/unchecked ratios. The WebSocket
payload carries frame diagnostics for standalone ramps and each compared
material. The store rejects contradictory or incomplete success evidence.
Playback displays iteration counts and unfinished-frame warnings, with
expandable Result notes for the full explanation. Both #64 issues are covered:
a failed qualification no longer invents an untrusted-fit cause, and notes on
an otherwise qualified result have a visible warning cue. Playback controls,
comparison views and the shared deflection scale remain available.

Validation used one numerical process at a time and OMP/OpenBLAS/MKL thread
counts of one:

- The 20 new controlled-verdict Python tests passed, including actual WebSocket
  serialization, missing diagnostics, failed middle frames, fitted-law vetoes
  and both display-surface paths. Restoring the historical `ramp` and comparison
  handler bodies from `43a706e` in memory made all six selected propagation/wire
  regressions fail. A separate in-memory removal of the finite-position guard
  made its regression fail. Source files were unchanged during these checks.
- Frontend production build, lint and all checks passed, including actual
  component rendering and store reception. Two in-memory frontend mutations
  independently restored and detected the two #64 defects. The existing
  large-bundle build warning remains.
- The real shipped-budget two-material WebSocket comparison passed in 219.83s
  (`test_preset_comparison_reports_its_unfinished_frames_at_the_shipped_budget`).
  It produced unfinished frames, retained the 25-step cap and returned an
  unqualified result with the reason.
- The complete default suite passed in four serial file batches: 455, 462, 355
  and 477 passed, for 1,749 passes and one skip. The skip was separately confirmed:
  this Windows account cannot create file symlinks. A local log-reader encoding
  error interrupted the runner after the first successful batch; the remaining
  batches resumed without changing tested source files. Logs and commands are
  in `.solve-tier/p0-comparison-20261014/`. Full collection confirmed 1,945 tests:
  1,750 default-tier and 195 marked slow/solve. Apart from the real comparison
  case above, the marked release-validation tier was not rerun in this checkpoint.
- `examples/gripper_finger.py` exported a watertight mesh with 66,676 vertices
  and 133,348 faces. Independent code review found no additional defects.

Separate freeboard preflight: a 30x30x40 mm box at density 995 kg/m3 in water at
998.2 kg/m3 returned freeboard -0.46265, -0.20727 and -0.66525 mm at resolutions
32, 48 and 64. At resolution 48 its draft was 40.08690 mm against the analytic
39.87177 mm, so the current one-sided shallow-error claim is false. A unit cell
centred at (10.49, 0, 0.49) contains the cone(20,20) surface point (10,0,0), yet
the cone field at the cell centre is 0.97999954, greater than the half-diagonal
0.86602540.
Thus a proposed half-diagonal distance exclusion is not universal for current
fields. These are reproductions, not flotation repairs: #246/#262 remain open.
The P0 plan/requirement ledger now distinguishes that remaining work from this
comparison repair. No physical-validation or whole-product completion claim is
made; #184's shared qualification contract remains outstanding.

## 2026-10-14 — signed flotation estimates and sampling evidence (#246)

User-facing P0 repair: freeboard and draft remain accessible as signed sampled
estimates. A negative freeboard no longer reads as a height standing above water,
and draft is no longer described as necessarily shallow. The numerical scalar
calculations are preserved; this is a reporting and qualification repair, not an
improvement to geometric integration accuracy.

Waterline results now retain selected top/bottom cell-centre heights, the extent
selection method, grid pitch and sampled shell-check result. Root-aware ranges
include both the returned root and the recorded near-flat band. The API combines
the observed ranges from both grids and reports root/extent changes separately.
Missing evidence, fallback partial-cell centres, failed shell checks and grids
that disagree about flotation remain explicit. Nonfinite unavailable comparison
uncertainties are not emitted as NaN JSON.

The guided UI shows signed estimates, observed ranges and expandable sampling
details while keeping all six analyses, advanced settings, model editing and
HTML/Markdown report links. Legacy results without diagnostics cannot imply
clearance. Retained reports carry the same ranges and explanations. Neither an
observed range nor agreement between grids is called a physical error bound;
draft, freeboard and waterline height remain unverified while that bound is
unknown. Near-flat bands are documented as tolerance-based observations, closing
the related #256/#258 prose defects without changing the root detector.

Validation used serial Python processes with OMP/OpenBLAS/MKL thread counts of one:

- All 78 focused checks passed in 36.80s, covering independent box/cone/oblique
  geometry references, a missed thin fin, partial-cell fallback, failed shell
  checks, root bands, real WebSocket messages, strict JSON parsing, existing
  swimmer workflows and retained HTML/Markdown exports. The 15 new core checks
  also passed separately in 9.04s.
- Transplanting the previous `waterline` and `_run_waterline` function bodies
  from `2e6d10c` in memory made all five selected regressions fail. Separate
  in-memory mutations made the root-inclusion regression fail and all three
  missing-coarse-evidence regressions fail. Tracked source was unchanged during
  these probes. Logs are `.solve-tier/freeboard-246-*.log`.
- Frontend build, lint, TypeScript and all checks passed. Actual component
  rendering and store-receive checks cover negative/zero legacy estimates,
  observed ranges, retained controls/exports and rejection of stale results;
  both frontend mutations were detected. The existing large-bundle build
  warning remains.
- The complete default suite passed in four serial batches: 446, 467, 373 and
  487 passes, totaling **1,773 passed and one skipped**. The skip was separately
  confirmed: this Windows account cannot create file symlinks. Logs and exact
  commands are in `.solve-tier/p0-freeboard-20261014/`. Full collection confirmed
  1,969 tests: 1,774 default-tier and 195 marked slow/solve. The marked release
  validation tier was not rerun. Tested runtime code stayed fixed during the
  suite; a remaining comment about exact empty-space bands was corrected afterward.
- The gripper example exported 66,676 vertices and 133,348 faces, watertight.
  Independent code and mathematical review found no remaining runtime defect
  in this patch.
- Restarted the local backend, reconnected the saved swimmer project and ran
  its standard 64/96-grid flotation check through the guided UI. The live result
  displayed signed estimates, observed ranges, an unverified-clearance notice
  and both report links. Removed a duplicate warning label found in that check,
  then reran frontend build/lint/all checks successfully. Screenshot:
  `.solve-tier/ui/freeboard-246-result.png`. No model dimensions were changed.

The readiness rows remain Partial. Follow-up #311 explicitly tracks quantitative
geometric accuracy and validated applicability/error conditions. #262 still owns
GM qualification; its guard is retained. #250 still has unresolved submerged-
fraction denominator qualification, and #184 owns the shared result contract.
No whole-product or physical-validation completion is claimed.

## 2026-10-14–15 — explicit numerical models for GM qualification (#262)

User-facing P0 repair: flotation results now show signed metacentric height,
numerical model qualification, sampled-sign consistency and physical capsize
validation separately. Supported convex solids with uniform authored density
receive a coherent polyhedral hydrostatic calculation. Generic fields retain
their sampled readings without claiming a qualified magnitude. Positive GM
alone is not a physical stability certificate, and negative GM remains a valid
signed answer rather than being treated as a failed solve.

The optional geometry model propagates through boxes, halfspaces, supported
convex intersections and affine transforms. Clipping, volume/centroid moments,
the equilibrium waterline and polygon waterplane inertia share that model.
Uniform density requires constructor provenance, not agreement at sample points
or a one-entry palette. Changed callables, source geometry or material weights
invalidate provenance. JAX field evaluation and traced-parameter derivatives
remain available; unsupported geometry takes the existing sampled path. Nonpositive
scale factors cannot acquire the solid-model qualification.

Numerical qualification is conditional on the authored solid and density. It
uses float64 arithmetic and reports a root bracket, residual and horizontal
alignment diagnostic; these are not manufactured-body error bounds. The model's
waterline is shown separately from the existing sampled draft/freeboard values.
Curves, unions, shells, flooded/sealed cavities and arbitrary fields do not gain
qualified GM magnitudes in this checkpoint. Their readings and all six swimmer
analyses remain available. Reports preserve assumptions, individual terms and
qualification limits through retained HTML and Markdown exports.

The public 25% drift constant remains for compatibility and as a diagnostic. It
no longer supplies magnitude qualification. The obsolete numerical justifications
in #263/#265 are removed, and #264's grid-bounds descriptions now consistently
name cell-centre extrema. Churn review found unrelated repairs in the shared
WebSocket hub; the GM calculation now has a dedicated coherent numerical model
instead of another per-route empirical drift threshold.

Validation used one numerical Python process at a time with OMP/OpenBLAS/MKL
thread counts set to one:

- The 56 independent hydrostatic reference cases passed. They cover stable and
  unstable boxes, V hulls, hard chines, near-neutral/neutral-GM cases, oblique
  axes, transformed geometry and requested fresh/sea-water densities, plus
  unsupported cases and provenance invalidation. Independent slab integrals
  for the density-505/506 narrow-stalk cases expose the sampled wrong-section
  answer rather than treating a stable sign as a correct magnitude.
- The integrated focused selection passed 145 tests in 45.72s, including actual
  WebSocket messages, strict JSON parsing, retained HTML/Markdown reports and
  existing swimmer/freeboard workflows. Fourteen additional persisted
  provenance/parameter-gradient cases passed in 2.90s.
- Transplanting the previous `_run_waterline` from `380df9c` in memory made all
  seven selected API regressions fail. Letting the legacy guard qualify an
  unknown field made its regression fail. Doubling principal waterplane inertia
  made all four selected box references fail. Tracked source was unchanged
  during these probes; evidence is in `.solve-tier/gm-262-*.log`.
- Frontend build, lint and all checks passed. The actual component/store check
  preserves signed and legacy readings and all analyses/report links. Three
  mutations were detected: sign-only qualification, erasing negative GM and
  claiming physical capsize validation. The existing large-bundle warning remains.

The reference equations are independently derived in the tests. The small-angle
relation GM = KB + I/V - KG agrees with the MIT 2.017J stability/trim notes:
https://ocw.mit.edu/courses/2-017j-design-of-electromechanical-robotic-systems-fall-2009/feba89aba74b6dbf71ead4f18284ccb5_MIT2_017JF09_stability.pdf
The restoring-force interpretation also requires an equilibrium attitude; the
reported horizontal alignment does not establish finite-angle stability.

The readiness rows remain Partial. Curved and cavity-bearing hydrostatic model
coverage, #311's physical clearance contract, #250's submerged-fraction denominator
qualification and #184's shared result contract remain open. Next is #310's
HTTP/WebSocket job coordination, then P1's persisted intent/revision foundation.
No whole-product or physical-validation completion is claimed.

Authoring scope: the current guided swimmer is hollow and includes a unioned
tail, so its live GM remains sampled and unqualified. The preset material library has
no density below fresh or sea water; the guided fluid selector offers those
two choices. Supported floating solid references therefore currently enter
through Python/material construction or the API's explicit fluid density,
not a newly added lightweight-material editor. Extending qualified calculations
to the starter hull and completing material authoring remain part of the plan.

Full gate: four serial default batches passed 524, 495, 363 and 472 tests,
for **1,854 passed and one skipped**, with 195 marked tests deselected. Full
collection found 2,050 tests (1,855 default-tier plus 195 slow/solve). Commands
and logs are in `.solve-tier/p0-stability-20261014/`. The marked release-validation
tier was not rerun in this checkpoint. Tested runtime code stayed fixed during
the suite. Claim review then corrected two textual statements: floating GM adds
the waterplane term to B-G rather than reversing its sign rule, and section
drift measures sensitivity rather than establishing accuracy. The associated
prose assertion was updated, without changing numerical arithmetic.

Final verification after those textual corrections: 65 focused API/waterline/
project-lifecycle tests passed in 37.72s; the single skip explicitly reports
that this Windows account cannot create file symlinks. The gripper example
exported 66,676 vertices and 133,348 faces, watertight. Logs are
`.solve-tier/gm-262-final-prose.log` and `.solve-tier/gm-262-demo.log`.

Restarted the verified local backend and reconnected the unchanged saved
swimmer project. Its standard fresh-water/sealed check returned signed GM
+2.1867 mm and an observed sampled range of 2.1867–2.2456 mm, with unverified
numerical magnitude and physical capsize resistance not validated. The guided
form retained all six analyses, advanced settings and HTML/Markdown report links.
Keyboard activation completed the live workflow. Screenshot:
`.solve-tier/ui/gm-262-result.png`. No model dimensions were changed.

### 2026-10-15 — #310 shared fabrication/calculation jobs (validation checkpoint)

Claimed #310 after independent triage confirmed the HTTP/WS overlap. The current
user-approved completion plan explicitly puts this task next, overriding the
older feature-due queue recommendation. Churn was below the repair threshold.

Computational HTTP exports now reserve the same project job as WebSocket
calculations, compile a separate document snapshot, and use the same single
numerical executor. This covers STL, USD, undercuts, mold ZIP, volume slices,
minimum wall and percentage shrinkage. Retained report rendering stays available.
Cancellation discards queued computation where possible, suppresses publication,
and keeps running native work in a visible cancelling state until it drains.
Edits, including edit then undo, cannot revive an old result. Request IDs also
prevent a cancel that arrives before HTTP admission from being lost. This state
is in-memory, not durable revision history.

The app has project-wide busy controls and a cancellation banner, including jobs
started by another viewer. All seven existing computational export controls use
checked responses; file exports additionally use guarded Blob downloads. The response's session revision
and job ID are checked, followed by an input-epoch check after consuming its body.
The WebSocket app opts into job notifications with `?jobs=1`; legacy clients
retain their existing progress/result sequence. Cancellation acknowledgements
carry authoritative state/generation so delayed messages cannot revive a spinner.

Validation completed so far (one Softcad numerical test process at a time, with
OMP/OPENBLAS/MKL thread counts set to 1):
- Focused coordination/lifecycle suite: 40 passed, one Windows symlink-permission
  skip in 9.23s (`.solve-tier/jobs-310-focused.log`).
- After the acknowledgement update, 19 controlled-worker wire tests plus three
  existing UI-route checks: 22 passed in 3.85s
  (`.solve-tier/jobs-310-final-light.log`).
- Original export handler from 8510beb restored in memory: the overlap regression
  failed as intended (HTTP 200 where conflict 409 is required). Restoring live
  document lookup failed the snapshot regression (+1 mm became -4 mm at the
  probe point after editing the box). Disabling queued-future cancellation failed
  the no-computation-after-cancel regression (two worker calls rather than one).
  Logs: `jobs-310-historical.log`, `jobs-310-snapshot-mutation.log`, and
  `jobs-310-queued-mutation.log` under `.solve-tier`. The first historical harness
  attempt retained FastAPI's included router and was rejected as invalid evidence;
  the recorded successful mutation replaces that router explicitly.
- Existing API/export suite completed: 126 passed and two source-string UI-route
  assertions failed, 46 marked cases deselected, in 139.46s. Those assertions
  referenced URLs moved into the shared request helper; they now check the
  dispatched operation and shared URL, and pass in the lightweight rerun above.
- Frontend `npm run check`, `npm run build`, and `npm run lint` passed after the
  final protocol and ownership changes. Twenty new checks exercise the actual store, all seven
  button/form handlers and HTTP dispatches, stale downloads, project changes,
  reordered cancellations and rendered status. Four in-memory mutations were
  detected: removing the final download freshness check, removing shared busy
  gating, restoring global cancellation during remote invalidation, and letting
  old HTTP cleanup cancel a newer foreign job. The ownership cases were found in
  independent review and repaired before the full gate. Logs:
  `.solve-tier/jobs-310-frontend-check.log`, `jobs-310-frontend-build.log`, and
  `jobs-310-frontend-lint.log`. The existing Vite bundle-size warning remains.
- Collection: 2,069 total; 1,874 default and 195 marked slow/solve cases. README
  counts updated. Collection does not mean those tests have all been rerun.

The full default gate, gripper example, final claim check, commit and postcommit
reconciliation remain pending. An unrelated project already had an active heavy
numerical Python worker when process inspection identified it. No further heavy
Softcad validation is being started while that workload runs. The API/export
suite produced a complete pytest summary; its results above are from completed
tests, not a passing full gate. Source and lightweight
review can continue. Resume #310 before claiming another task; the staged delivery
order after it is P1 intent/environment and durable revision identity.

Independent source audit after the ownership repair returned no findings. The
remaining numerical gate can resume via `.solve-tier/gate_310.py` once the other
heavy workload has stopped, followed by the gripper example, final claim check,
local commit and postcommit audit. Read-only P1 preparation is saved in
`.solve-tier/p1-preparation.md`; no P1 implementation or claim has started.

At 06:25 UTC the external worker had exited and the default gate resumed.
Its first batch completed with 527 passed, one Windows symlink-permission skip,
and 64 deselected in 291.66s of pytest time (315.25s including process startup).
Evidence: `.solve-tier/p0-jobs-20261015/default-0.log` and
`default-results.json`. A new external numerical worker started during this run.
After identifying it, only the verified Softcad gate and test processes were
stopped. Batch two is incomplete; it is not counted as passing. The first batch
is retained for resumption. The ignored local gate runner now checks for other
Python processes before each batch and every 15 seconds while waiting; it stops
its own test process tree if a competing process appears. This reduces overlap
but is not a machine-wide lock and cannot prevent another task from starting.
The full gate, gripper example and commit remain pending.

At 08:21 UTC the user explicitly requested continued building after being told
that implementation was waiting behind other projects' numerical work. Preserve
#310 as a local checkpoint with incomplete release validation, then continue the
P1 software foundation. This delivery decision overrides the local loop's
full-gate-before-commit sequencing; it does not waive the remaining tests or mark
#310 complete. Only lightweight, non-numerical checks may run while the competing
simulation is active. The full default gate must be refreshed for subsequent
source changes; the saved first batch describes the #310 checkpoint only.

## 2026-10-15 — #313: editable design briefs and durable input identity

User-facing capability: requirements can now be edited in a shared Design brief
panel in both guided and advanced workspaces. Describe retains typed targets,
explicit tether choice, environment and fabrication intent. Water, operating
depth, current vector, mission duration, tether length and notes persist with the
feature tree. Blank legacy fields remain unknown. Applying a brief preserves
geometry and invalidates prior results; undo/redo includes brief changes.

Saved water and depth supply defaults to the existing applicable static checks;
explicit per-run values override them. When the backend fills omitted conditions
from the brief, result/report notes identify those defaults.
Current, mission duration and tether details are requirements only: this does not
implement fluid-motion, endurance or tether physics, or prove targets achieved.

Projects now persist an opaque current-input revision ID across server restarts.
Edits and undo/redo rotate it. Job snapshots, response contexts, retained reports
and export headers carry that identity; modern clients reject stale identities
and results. Named revision history, branches, diffs, batch provenance and an
embedded manifest for every standalone fabrication artifact remain open P1/P4
work. Existing session-local undo stacks remain session-local.

Invalid or newer saved schemas stay intact and visible as unavailable projects,
with a download of the original JSON for recovery. Healthy projects remain
accessible. Legacy files migrate once under serialized cache admission. Review
found and repaired oversized-integer validation and a REST identity/document
snapshot race; regressions cover both. Frontend review also checked pending
saves, stale drafts, saved defaults, overrides and recovery links without findings.

Validation (single-thread environment; numerical calculation mocked in wire
regressions while another project's heavy simulation occupies the machine):
- 142 passed, 1 Windows symlink-permission skip in 5.60s across design brief,
  project lifecycle, HTTP/WS jobs, report export/figures and Describe tests.
  Evidence: `.solve-tier/brief-313-light-final.log`. Earlier sandbox runs failed
  to access pytest temporary directories; the approved outside-sandbox rerun
  above completed. The new brief module contributes 55 cases.
- Four in-memory mutations were detected by assertion failures: discard the
  brief, omit persisted identity, bypass stale admission, and bypass first-read
  locking. Evidence: `.solve-tier/brief-313-mutation-{brief,identity,admission,lock}.log`.
- Frontend `npm run check`, build and lint pass. Brief transport has eight checks
  plus two detected mutations; the component harness has nine checks including
  three mutations. Logs: `.solve-tier/brief-313-check.log`,
  `brief-313-build.log`, `brief-313-lint.log`. Existing bundle-size warning remains.
- Live UI on a separate empty test project: edited swimmer/submerged intent,
  explicit untethered, sea water, 2.5 m depth and notes in Advanced CAD; saved,
  reloaded into the guided workspace, and confirmed the same values and revision
  ID. Screenshot: `.solve-tier/ui/brief-313.png`. No solve was launched.
- Collection: 2,124 total; 1,929 default and 195 marked slow/solve. Collection is
  not a full-suite pass. Logs: `.solve-tier/brief-313-collection.log` and
  `brief-313-default-collection.log`.

This is another software checkpoint under the user's continued-build direction.
The full default gate and gripper example must still run on the latest source;
#310 retains that release-validation debt. The earlier #310 first batch does not
validate this tree. Broader solve/slow qualification and physical evidence also
remain open. P1 and whole-product completion are not claimed. Next software
foundation: named persisted revisions with comparison/restoration, preserving
all existing authoring and solver paths. Final claim check and postcommit audit
will be recorded in the reconciliation entry after this implementation commit.

Postcommit reconciliation for #313: independent claim check was CLEAR after two
scope corrections to this log. Commit `d7f1eb3` is the software checkpoint; the
queue records its feature delivery while #310 retains outstanding release tests.
Independent postcommit audit found #315: synchronous report export could validate
requested revision A and then select a newly published report for B. That repair
is being handled immediately. Named history/comparison/restoration is queued as
#314 and independently triaged to proceed; its implementation has not started.

## 2026-10-15 — #315: coherent report download admission

The postcommit #313 report race is repaired. Report export now validates the
requested identity, selects the retained report and renders it on the event loop
without an intervening await. A competing WebSocket edit/new analysis cannot
replace A with B between these operations. Both HTML and Markdown, latest and
named report selection, existing qualification content and legacy untagged
clients remain supported. This is a correctness repair, not a new feature.

Validation: 94 brief/report tests passed in 4.18s; four new actual-ASGI cases
schedule a WebSocket brief edit and controlled replacement analysis during
report admission. An in-memory restoration of the old synchronous route makes
all four fail at the requested-revision/header assertion (0.74s), reproducing
A being replaced by B. Initial mutation harness attempts did not target the
included router/live fixture namespace correctly; only the final assertion
failures are counted as reproduction. Evidence: `.solve-tier/report-315-test.log`
and `report-315-mutation.log`. Collection is 2,128 total, 1,933 default and 195
marked slow/solve (`report-315-collection.log`); full release validation remains
pending under #310. No frontend code changed after its passing #313 gates.
Independent source review of this repair found no remaining actionable issue.

Postcommit reconciliation for #315: claim check CLEAR; implementation commit
`bad246b`; independent postcommit audit returned `[]`. Queue #315 is done.
The local development backend was restarted with the repaired route; the UI
reconnected and the saved #313 brief retained its values and revision identity.
#314 remains the next non-numerical feature foundation. #310 remains blocked
only for its outstanding full numerical release validation; do not reuse its
old partial batch as validation for the changed source. Nothing was pushed.

## 2026-10-15 — #314: saved design checkpoints, comparison and restoration

A shared Saved revisions panel now saves named feature-tree/design-brief
checkpoints, lists their provenance, compares authored inputs and downloads the
selected snapshot as JSON. Restoring a checkpoint first saves the actual current
inputs as an automatic backup, then publishes a fresh current-input identity.
Immediate Undo returns the replaced inputs, including uncommitted preview edits.
Checkpoint names need not be unique; immutable IDs select the saved version.
This is persistent document history, not branches, merges or material-batch
lineage. Results and fitted material records are not part of these snapshots.

Project envelope version 2 retains history across restart and loads version 1.
Snapshot save and restore stage disk writes before publishing live state;
failed writes preserve the current inputs and saved history. Invalid/newer
schemas and non-finite JSON retain the existing original-source recovery path.
Save/restore reject stale expected input identities. Successful restoration
invalidates old results and broadcasts the restored document to connected
viewers. While restoration is pending, later local edits are blocked; a refused
restore preserves current results. Normal editing remains available afterward.

Independent review caught and corrected premature result clearing on refused
restore, optimistic edits that could hide its acknowledgement, and non-finite
legacy JSON entering the project cache. A blocked-edit warning is cleared only
when the matching restoration is accepted. Live browser verification also found
sibling React key collisions duplicating brief panels; distinct panel keys and
an App integration regression address that defect before the checkpoint commit.

Validation on the frozen backend:

- 184 passed, 1 Windows symlink-permission skip in 7.52s across named revisions,
  design brief, project lifecycle, HTTP/WS jobs, report export/figures and Describe.
  The revision module contributes 38 cases, including actual HTTP/WebSocket
  paths, restart, two viewers, preview undo, job cancellation and failed writes.
  Evidence: `.solve-tier/revisions-314-light.log`. An approved outside-sandbox
  run was required for Windows pytest temporary-directory access.
- Four in-memory mutations produced intended assertion failures: omit preview
  inputs from undo, back up the older session history instead of actual inputs,
  publish restore state before its disk write, and bypass finite-JSON validation.
  Evidence: `.solve-tier/revisions-314-mutation-{preview,backup,atomic,finite}.log`.
- Collection: 2,166 total, 1,971 default and 195 marked slow/solve, in
  `.solve-tier/revisions-314-collection.log`. Collection is not a full-suite pass.

The full default gate and gripper example remain pending under #310 because an
external project's numerical worker still occupies the machine. Under the user's
continued-build direction this is a software checkpoint, not a release or P1
completion claim. Older partial gate batches do not validate this source.
Branches/variants, material-batch identity, target imports, physical evidence and
the broader completion plan remain open. Nothing was pushed.

Live acceptance for #314 used the separate empty project `5f6e6de01186`:
saved Before depth adjustment at 2.5 m, changed the brief to 5 m, compared the
one changed field, restored the checkpoint and verified its automatic backup.
After reloading the corrected app, the restored depth was 2.5 m; Undo returned
5 m and Redo returned 2.5 m with fresh input identities. The UI shows the backup
versus current difference and has one brief/history panel after these updates.
Evidence: `.solve-tier/ui/revisions-314.png`. No solve was launched. Backend
restart persistence is covered by the API tests; the live journey used a page
reload, not a second backend restart.

Final frontend `npm run check`, build and lint pass. Named-revision transport
has seven checks plus three detected mutations. The history UI/App harness has
15 checks including four detected mutations, including reintroducing duplicate
sibling keys. Its initial App test failed because mock default-export interop
was wrong; after repairing the harness, the actual regression and mutation pass.
Evidence: `.solve-tier/revisions-314-check.log`, `revisions-314-build.log` and
`revisions-314-lint.log`. The existing bundle-size warning remains. Independent
source review cleared the restore/result/barrier/finite-JSON corrections before
the live panel-key finding; final claim check and postcommit audit follow.

Postcommit reconciliation for #314: independent claim check CLEAR;
implementation commit `912a12e`; immediate independent postcommit audit returned
`[]`. Queue #314 is done. #316 queues independently triaged persistent named
variants with explicit no-automatic-merge scope. P2 shell/pattern authoring follows
with real geometry/material/provenance acceptance; wrappers alone would not
establish correct selection on replicated geometry. #310 retains the full
numerical release gate and gripper debt. The external native wave worker was
confirmed still active by a read-only process-command inspection. No push.

## 2026-10-15 — #316: persistent named editable variants

The shared Design variants panel creates and opens an independent named variant
from current inputs or an immutable checkpoint. It lists creation lineage,
compares complete feature/brief inputs, downloads a reviewed variant head and
switches between alternatives. Switching saves the actual outgoing inputs,
including slider previews, before publishing the incoming document with a fresh
input identity. Each variant keeps its own bounded Undo/Redo stack during the
server session; switching is not an Undo step. Checkpoints stay project-wide.
There is no automatic merge, and heads exclude results and fitted materials.

Project envelope version 3 persists variant heads/IDs and selection. Versions 1
and 2 migrate to a durable Main variant before cache admission. Loading rejects
inconsistent active heads, invalid lineage and non-finite data while preserving
original-source recovery. Create/switch stage heads, histories and disk writes
before publishing live state or cancelling old work. Failed writes retain the
previous document, identities, histories, results and active job.

Independent review identified cross-viewer delayed edits as a data-loss risk:
ordinary edits now carry a variant activation token, stable across queued edits
but replaced on every create/switch, including A to B to A. After the first
activation change in a server session, legacy tokenless edits are refused and
unbound calculations/exports require an input identity. Current UI requests carry
these identities; initial legacy Main use remains supported. Another review
caught plain report links failing this new guard. HTML/Markdown report URLs now
pin the displayed analysis identity, including retained-kind links; the route
accepts the query identity and rejects stale or conflicting header/query values.
The asynchronous report selection protection from #315 remains. A simultaneous
foreign switch followed by a refused own create now reports the refusal first
and preserves the attempted name/source rather than clearing them as success.

Validation:

- Final focused suite: 254 passed, 1 Windows symlink-permission skip, 1 existing
  FastAPI/httpx deprecation warning in 9.97s. The new variant module contributes
  70 cases: storage, real HTTP/WS, restart/migration, preview and isolated Undo,
  two viewers, stale activation/head requests, write/replace failures, job
  cancellation and guarded report downloads. Geometry and numerical handlers
  are mocked. `.solve-tier/variants-316-light.log` records the final run.
- Seven in-memory backend mutations produced intended assertion failures:
  missing preview history, shared history, premature state publication, omitted
  activation check, omitted target-head check, missing migration persistence,
  and header-only report admission. Logs are
  `.solve-tier/variants-316-mutation-{preview,history,atomic,activation,head,migration,report}.log`.
  Refusal tests now fail immediately if an invalid request receives a document
  acknowledgement, avoiding a test hang while waiting for an error.
- Frontend check/build/lint pass. Variant transport has seven checks plus three
  detected mutations; the UI/App/report-link harness has 24 checks including six
  mutations. It renders actual anchors for rod, swimmer, displayed and retained
  analyses and proves that links use the displayed identity rather than a newer
  store identity. Existing report-source checks were adapted to their URL helper;
  the old revision mutation harness now targets both matching guard sites.
  Logs: `.solve-tier/variants-316-{check,build,lint}.log`. Existing bundle-size
  warning remains. Earlier runs exposed the obsolete source checks/harness and
  an unused test variable; the final recorded runs above pass.
- Collection: 2,236 total, 2,041 default and 195 marked slow/solve in 3.48s,
  `.solve-tier/variants-316-collection.log`. This is not a full-suite pass.
- Live empty test project `5f6e6de01186`: migrated Main at 2.5 m; created
  Deeper-water alternative, edited it to 8 m, compared and switched in both
  directions, then used its separate Undo/Redo to return 2.5/8 m. After an actual
  backend restart and page reload, both variant IDs, the selected alternative,
  its current input ID and the 2.5 versus 8 m difference survived. Screenshot:
  `.solve-tier/ui/variants-316.png`. No numerical solve was launched.

Independent source review cleared both report-link and refusal-race fixes.
This remains a software checkpoint under the continued-build direction. #310
retains the latest-source full default gate and gripper example; a read-only
process inspection still showed the external wave_mission_runner_v10 worker
active. No second heavy process was started. Physical evidence, automatic merge,
material-batch lineage and wider P1/P2 requirements remain open; no whole-product
completion or release qualification is claimed. Nothing was pushed.

Postcommit reconciliation for #316: independent claim check CLEAR; implementation
commit `d62df59`; immediate independent postcommit audit returned `[]`. Queue
#316 is done. #317 queues independently triaged centered-shell authoring using
existing kernels, with explicit field-band limitations and source provenance
acceptance. Pattern authoring remains separate because repeated geometry needs
occurrence-aware source picking. #310 still carries the latest-source numerical
release gate and gripper example; the whole completion plan remains open.

## 2026-10-15 — #317 centered Shell authoring (software checkpoint)

Added a user-facing centered Shell feature through the existing field kernel,
document tree and normal WebSocket edit transport. Shape tools now provide an
explicit source chooser and nominal thickness; the selected Shell has a guarded
thickness editor. All previous tools and parameter forms remain. Shell inputs,
parameters and source material survive normal document persistence, named
checkpoints, variants and session Undo/Redo. Invalid arity, nonnumeric/nonpositive
values and half-thickness outside the normal float32 range are refused before
document/cache/history/result/disk mutation. The core Python operation remains
traceable in thickness. App drafts reject invalid values before optimistic edits
and require reloading after the design or variant changes.

The operation is a centered field band, not an inward-only hollowing tool. Its
metric interpretation requires a signed-distance source where the offsets exist;
rescaling a generic field changes physical wall width, large thickness can erase
a cavity, and sampling can miss thin walls. Source material remains in its world
coordinates. Shell does not inherit the source solid's qualified hydrostatic
model. These limitations are visible in the app and documented in the plan.

Independent review found that unused overlapping leaves could steal picks from
the active shell. Picking and source selectors now use the active root's leaf
ancestry, retaining leaf order for ties. The UI retains an unavailable saved
selector with repair guidance. Review then caught the explicit-branch selector
regression this could introduce: boundary_conditions(node_id) now pins a
runtime-only root context, so both an explicitly requested branch and a captured
default selector keep resolving their source after the visible root changes.
The persisted selector schema stays unchanged.

Validation:

- Focused backend suite: 331 passed, 1 skip, 1
  intentionally deselected meshing test, in 15.23s; log
  `.solve-tier/shell-317-light.log`. The 43 new Shell cases use independent
  sphere/box boundary samples, material gradients, cavity disappearance and
  rescaled-field oracles; they exercise real HTTP/WS, persistence, restoration,
  variants, invalid-input recovery, picking and export input identity. Surface
  extraction and solve work are mocked in wire tests. Existing persistence,
  report, job, field and selector regressions also pass.
- That run exposed an overflow warning when comparing a huge Python float to a
  NumPy float32 bound. Converting the bounds to Python floats removed it. All 43
  Shell cases then passed with RuntimeWarning treated as an error in 5.28s:
  `.solve-tier/shell-317-range.log`. The existing FastAPI/httpx deprecation warning
  remains. The broad focused run preceded only this numeric comparison change.
- Four in-memory backend mutations fail the intended regressions: replacing
  shell geometry by its solid source (2 failures), omitting pre-edit validation
  (1), including inactive source leaves (2), and dropping explicit branch scope
  (1). Source files were not modified by the harness. Evidence:
  `.solve-tier/mutate_317.py` and `shell-317-mutation-*.log`.
- Frontend check/build/lint pass; the Shell harness has 14 checks including four
  detected mutations. It renders the creation/parameter controls and active
  provenance choices, exercises stale/invalid drafts and real store transport.
  Logs: `.solve-tier/shell-317-{frontend-focused,check,build,lint}.log`. Build/check
  required escalation after sandbox subprocess EPERM; the production bundle
  retains its existing size warning. A final source-name label improvement was
  followed by the 14 Shell checks, build and lint again; the full frontend chain
  preceded only that label change and its added rendered assertion.
- Collection: 2,279 total, 2,084 default, 195 marked slow/solve in 3.76s;
  `.solve-tier/shell-317-collection.log`. This is not a full-suite pass.
- Live isolated project `19746f1cb4ec`: created Box, added Shell at 2 mm, refused
  a local zero draft while HTTP still showed saved 2 mm, applied 3 mm, and used
  Undo/Redo to return 2/3 mm. An actual backend restart retained both feature IDs,
  source linkage, 3 mm thickness and current input identity
  `107a2d0b767148468b1bd70cfeda3b32`. The browser reloaded the saved editor and
  preview. Screenshot `.solve-tier/ui/shell-317.png`; before/after restart JSON
  is alongside it. Only bounded preview meshing ran; no structural solve or
  actual fabrication export was launched. Browser logs showed the existing
  THREE.Clock deprecation warning and no errors in the inspected output.

Independent source review cleared the branch repair. #310 still carries the
latest-source full default gate, gripper example and real export/mesh validation.
Read-only process inspection showed an external wave_mission_runner_v11 numerical
worker active; no second heavy worker was started. S2.1 remains Partial: pattern
authoring, general edge fillets and wider P2 requirements remain open. Physical
evidence is unchanged. This checkpoint does not claim release or whole-product
completion. Nothing was pushed.

Postcommit reconciliation for #317: independent claim check CLEAR; implementation
commit `fd49847`; immediate independent postcommit audit returned `[]`. Queue
#317 is done. Independently triaged #318 queues persistent linear/circular
patterns with nested occurrence picking and source-wide/one-occurrence selectors.
Patterning typed inclusion or boundary-condition metadata must be transformed
explicitly or refused, rather than copied only as geometry. #310 retains the
numerical release validation debt; the whole completion plan remains open.

### 2026-10-15 — #318 persistent linear/circular patterns and occurrence selection

Adds usable pattern creation and parameter editing in Shape tools and Edit &
export. Single-input nodes retain source material coordinates and mixing policy,
round-trip through saved inputs, checkpoints and editable variants, and keep
Undo/Redo. Existing tools remain. Patterns do not inherit a source solid's
hydrostatic qualification. Boundary-condition and rigid-inclusion source ancestry
is refused until per-instance metadata transformation is supported; conditions
added after a pattern remain usable.

Picks now return a leaf source, ordered outer-to-inner occurrence path and input
revision. Modern requests pin their expected revision; legacy read-only requests
may omit it. Omitted selector paths select every source copy; an explicit path
selects one occurrence, and [] means the unpatterned occurrence only. Count edits
that remove a target retain its saved path with repair guidance. Instance choice
uses the whole source field before leaf attribution, including subtraction and
first-index ties. Independent review caught a near-tie discrepancy under JAX x64;
rounding every incoming coordinate frame like Field/MaterialField repairs it.

Authored patterns have a conservative 64 expanded-leaf evaluation budget, checked
before document/history/disk mutation and count-dependent allocations. Nested
counts multiply and composite/reused edges add; ordinary composite roots cannot
bypass it. Non-pattern graphs retain prior authoring policy; standalone Python
pattern kernels remain uncapped. This budget is not a measured RAM guarantee or
physical accuracy limit. Direction, spacing, center and furthest linear offset
receive finite normal-float32-range checks; signed and zero spacing remain valid.

Validation and limits:

- 147 focused backend cases passed in 19.93s with RuntimeWarning treated as an
  error: .solve-tier/pattern-318-core-final.log. Includes 44 new core cases and
  32 new real HTTP/WS cases, existing pattern kernels, Shell and basic fields.
  Geometry/material oracles use bounded point samples; export extraction and
  pattern-wire mesh generation are mocked. Initial sandbox runs failed on
  pytest temporary-directory permissions; approved rerun passed. An initial test
  used an unavailable JAX context helper; it now saves/restores the supported
  configuration API. No production change was needed for that test compatibility.
- Additional persistence, jobs, reports, selector and pick regressions: 218 passed,
  5 mesh-related tests deselected, one old frontend-source assertion failed in
  16.58s (.solve-tier/pattern-318-regression.log). After updating that assertion
  for the revision-pinned call, all 14 pick/selector checks passed, 1 meshing test
  deselected, in 3.56s (.solve-tier/pattern-318-pick-final.log). These overlap the
  broad run and are not additional unique coverage. Existing job tests perform
  bounded preview meshing with their computational jobs mocked. Existing
  FastAPI/httpx and NumPy/skimage deprecation warnings remain.
- Five in-memory backend mutations were detected: wrong instance (2 failures),
  dropped selector occurrence scope (1), omitted dependent budget check (1),
  wrong coordinate rounding (1), and omitted stale-pick refusal (1).
  .solve-tier/mutate_318.py and pattern-318-mutation-*.log retain the evidence.
  The identity harness initially missed FastAPI's registered function; after
  correcting that harness binding, the intended stale-request regression failed.
  No production source was modified by these mutation runs.
- Frontend full check/build/lint passed. Final malformed-path rendering repair
  then passed 26 focused checks including five detected mutations, build and
  lint; full check preceded only that repair. Saved malformed paths such as
  [null] now display repair guidance instead of crashing the editor. Logs:
  .solve-tier/patterns-318-{frontend-focused,check-approved,build-approved,lint}.log.
  Approved subprocess access was needed after sandbox EPERM; the existing bundle
  size warning remains.
- Collection: 2355 total, 2160 default, 195 marked slow/solve in 3.82s;
  .solve-tier/pattern-318-collection.log. This is not a full suite pass.
- Live isolated project c45f8320c21c: created Sphere and LinearPattern count3,
  refused count1000000000 locally while saved count remained3, applied4,
  Undo3/Redo4, then added FixedSupport and picked an actual viewport surface in
  one-occurrence mode. Saved source c463e98ec122 and pattern4ea95611cc35/index0
  survived a real backend restart with unchanged nodes and input revision.
  Reconnect restored the editor with its saved copy1 label. Evidence:
  .solve-tier/ui/pattern-318-{invalid-draft,before-restart,after-restart}.json and
  pattern-318.png. No errors appeared in the inspected browser error logs.
  Only preview meshing ran; no actual manufacturing export or solve was launched.

Independent source review covered geometry, precision, path semantics and budget
admission. The external numerical worker48992 was still active when inspected;
no second heavy numerical worker was started. #310 retains the full current-source
release gate, gripper example and real mesh/export validation. General edge
fillets, repeated typed metadata, broader P2 features and physical evidence remain
open. S2.1 stays Partial. Nothing was pushed.

Postcommit reconciliation for #318: claim check CLEAR; implementation commit
`ef50efc`; immediate independent postcommit audit returned `[]`. Queue #318 is
done. #319 records the next nominal mold draft-check vertical, using the existing
`fab/mold.py::draft_angles` sampler with persisted settings and explicitly sampled
qualification. Independent triage confirmed the kernel and missing UI/API path;
its angle percentile must not be presented as verified mold release. #310 still
retains numerical and real-export validation debt. The overall plan remains open.

### 2026-10-15 — #319 saved nominal mold draft checks

Adds a reachable Edit & export workflow: author and save the parting plane,
requested draft angle and bounded sampling settings, run through shared project
jobs, and download a revision-pinned JSON report. Settings are optional for
legacy inputs and survive document serialization, Undo/Redo, checkpoints,
variants and store restart. A failed disk write preserves inputs, identity,
history, variants and results. Independent review caught premature frontend
invalidation; the repaired save keeps accepted results until its document ACK,
blocks competing edits while pending, and remains retryable after failure.
Existing mold, undercut, wall, shrinkage and other export controls remain.

The diagnostic sampler retains the legacy nominal field-band rule but explicitly
counts invalid field values, invalid normals and ambiguous parting-plane samples.
It normalizes finite nonzero differences without the old fixed gradient floor;
zero gradients no longer masquerade as valid angles in this new path. Legacy
`draft_angles` remains unchanged. Signed minimum, median, fifth percentile and
below-threshold fraction are reported together. Fractions count samples, not
surface area. Empty or incomplete evidence leaves the threshold unknown. Even a
passing sampled percentile cannot certify full coverage or physical release.
Computed results are retained only for the current revision/server session.

Validation:

- 51 new bounded core and real HTTP/WS cases passed in 5.64s:
  `.solve-tier/draft319-test2.log`. Independent box, rotated-plane and sphere
  angles, tiny/zero gradients, empty/nonfinite samples, bad settings, disk
  failure, save/history/variant/restart, shared admission and cancelled/stale
  publication are covered. Wire preview meshes are mocked; angle sampling uses
  tiny grids. Synthetic report fixtures separately test adverse minima despite
  passing percentiles and unknown diagnostics. These are not physical tests.
- Three in-memory backend mutations were detected with four behavioral failures
  and no setup errors: omitted persistence, premature cancelled-result retention,
  and legacy clamped-gradient behavior. `.solve-tier/mutate_319.py` and
  `draft-319-mutation-{persistence,publication,gradient}.log`; production files
  were not mutated.
- Frontend full check/build/lint passed after the save-failure repair; 23 focused
  checks include six detected mutations. Logs:
  `.solve-tier/draft-319-{frontend-focused,check,build,lint}.log`.
  Existing bundle-size warning remains.
- Live isolated project `a7c9ee59956c`: added a 20mm box, refused resolution
  1000000 locally, saved resolution16 and ran the real check. The UI showed
  min/median/fifth percentile0 degrees, 2368 usable samples and 61.824% below
  the requested1 degree. Saved settings survived browser reload. Retained JSON
  downloaded through the actual frontend proxy with HTTP200, attachment name
  and matching revision `7dbed47f4c794ead946fd1d1bbec516c`. Evidence is under
  `.solve-tier/ui/draft-319-*`; screenshot `draft-319.png` shows saved controls.
  Browser download-event verification stalled and timed out after roughly
  3h22m, so browser-managed file saving is not claimed as verified. The HTTP
  response/download contract is verified independently.
- Collection: 2406 total, 2211 default, 195 marked slow/solve in 3.64s;
  `.solve-tier/draft-319-collection.log`. Collection is not a suite pass.
- The external heavy worker was absent during focused sampling and live checks.
  After the browser stall it had resumed as worker43368. A release batch was
  mistakenly launched before consuming the refreshed process inspection; the
  overlap was noticed promptly and only the verified Softcad gate processes
  were stopped. No release pass is claimed. The interrupted first group logged
  two stale tests in `test_analyses_are_retained_per_kind.py`: comparing unrelated
  random input identities and expecting old unguarded literal URLs. The repaired
  regressions preserve byte identity on one revision and execute the current UI
  URL helper through real report routes; all23 cases passed in4.69s without
  heavy solves (`.solve-tier/draft319-retention.log`).

Independent backend and final frontend source reviews found no remaining concrete
faults in this increment. #310 still retains the full default gate, gripper
example and real geometry-export validation; the interrupted gate must restart
against the current source when the numerical slot is free. S9.4 stays Partial:
vent/sprue authoring, draft geometry generation, manufacturing packages and
physical/deformed demolding remain open. Nothing was pushed.

Postcommit reconciliation for #319: claim check CLEAR; implementation commit
`21aafe4`; immediate independent audit returned `[]`. Queue #319 is done.
#320 proposes the next P3 material-batch import/version/fit/review workflow,
with existing kernels and explicit measurement provenance. It does not claim
that physical measurements exist. #310 release validation remains pending.

### 2026-10-15 — #320 named material batches, fitting and review

Adds a usable three-step material workflow in both workspaces: import/paste CSV,
review explicit units and exclusions, save an immutable named batch revision,
then fit and review neo-Hookean, Yeoh or Ogden curves. Original text, converted
rows, specimen identity, metadata and source declarations remain available.
Fits retain exact batch/hash/options/seed/software identity, training predictions,
residuals and conditional coefficient diagnostics. Bundles transfer these records
without silently replacing names or identities. Imported fits require a local
refit before comparison; acknowledging review does not validate physical behavior.
Local reviewed fits with positive modulus and supplied Poisson ratio/density can
be selected explicitly for the existing comparison using stable fit IDs. General
MaterialAssign still uses presets; no previous fitting or comparison path is removed.

Project schema 4 stores the catalog independently of geometry Undo, checkpoints
and variants. Schemas 1–3 migrate durably. Failed writes retain the previous live
and disk state; malformed projects retain recovery downloads. Fit jobs use shared
admission and suppress publication after cancellation, design/catalog changes or
final disconnect. Catalog notices invalidate stale client responses without
requiring event-order agreement with the durable catalog. Legacy raw-array fit
reports now survive geometry edits, while geometry reports still expire.

The multi-mode linear coefficient covariance mixed Pa-squared residual variance
with a normalized design matrix. Three covariance regressions (scalar reference and stress scaling) failed before
the repair and pass with variance computed from matching normalized residuals.
This covariance is conditional on fixed weights, the chosen model and independent
equal normalized residual noise; it is not calibrated measurement uncertainty.

Validation completed before the broader gate:

- 62 new bounded tests plus existing checkpoint/variant regressions: 170 passed
  in 8.21s (`.solve-tier/batch320-workflow5.log`). Actual HTTP/WS/store paths cover
  preview, immutable revisions, review, migration, restart, failed writes,
  import/refit, stale/cancelled/disconnected publication and stable comparison
  identity. Wire geometry is mocked; scalar curve fitting uses synthetic data.
- Four in-memory backend mutations produced five intended behavioral failures,
  with zero setup/collection errors: omitted persistence, imported-fit trust,
  final disconnect publication and raw-fit retention. Logs are
  `.solve-tier/batch320-mutation-{persistence,provenance,disconnect,retention}.log`.
  Production files were not changed by mutation tests. The earlier covariance
  failure evidence is `.solve-tier/batch320-covariance-before.log`.
- Frontend focused check: 32 cases including seven detected mutations; full
  check/build/lint passed. Logs: `.solve-tier/materials-320-{frontend-focused,
  check,build,lint}.log`. The existing bundle-size warning remains.
- Live browser project `a7c9ee59956c`: pasted synthetic kPa samples, reviewed
  three included rows and one malformed excluded row, verified 70 kPa became
  70000 Pa, saved batch `2d1da83a145146c6990f97e8fc10ceae`, fitted neo-Hookean
  record `28f1630dfc604cb1b6d22f6b3131cd60`, and acknowledged review. It reported
  E=120000 Pa with physical validation unknown and held-out validation not
  performed. The explicit reviewed-fit/reference selection enabled comparison.
  The heavy comparison was not launched beside the numerical gate. Screenshot:
  `.solve-tier/ui/materials-320.png`. This fixture is synthetic, not measured data.
- The first broader default group found two obsolete tests expecting every
  retained report to disappear on geometry edits. They now check geometry-only
  expiration and the visible distinction for material reports. The entire
  23-case retention file plus a real raw-report download case passed (24 in
  3.46s, `.solve-tier/batch320-retention.log`).

The default suite is running serially in bounded groups with all three numerical
thread variables set to 1. Its result, the gripper example and actual geometry
exports will be recorded separately; this entry does not claim those gates pass.
The readiness ledger remains open: 144 rows, 13 Ready, 59 Partial, 67 Missing and
5 requiring external evidence. Physical test protocols, actual measurements,
held-out validation, build observations, general fitted-material assignment and
broader constitutive behavior remain work. Nothing was pushed.

Further #320 evidence: live material bundle download through the frontend proxy
returned HTTP200 with attachment disposition, one batch and one fit; a separate
catalog check confirmed one reviewed ID (`.solve-tier/ui/materials-320-{bundle.json,export-evidence.json}`). Browser-
managed file saving is not claimed. Full collection found 2468 tests in 3.27s
(`.solve-tier/batch320-collection.log`). The broader gate also found the README
count regression still parsed obsolete wording ('tests/fast' instead of
'collected tests/default'). It now checks the current wording and updated count;
all six README honesty cases passed in 6.26s (`.solve-tier/batch320-readme.log`).
The remaining default batches resumed after these documentation-only repairs.

Default-suite reconciliation for #320: the 16 serial XML reports contain 2273
selected cases: 2269 passed, three failed and one skipped on first execution.
The three failures were the two obsolete report-retention assertions and the
README wording/count assertion described above; all pass in the subsequent
24-case retention/download and six-case README runs. Final reconciled coverage
is therefore 2272 passed and one Windows symlink-creation privilege skip, with
195 marked slow/solve cases excluded. This is bounded-batch coverage with focused
repairs, not an uninterrupted clean run. Production Python was unchanged during
these batches. Logs/XML are in `.solve-tier/fast-gate-320/`; orchestration logs
are `batch320-default-gate.log`, `batch320-default-gate2.log` and
`batch320-default-gate3.log`. The full slow/solve baseline remains separate work.

The serial real-export checks then ran with no competing numerical worker.
`examples/gripper_finger.py` produced a watertight STL with 66676 vertices and
133348 faces (`.solve-tier/batch320-gripper.log`). Real HTTP export/reader checks
passed stale-identity refusal, centered-Shell cavity/signed-volume checks,
both mold-half STL void checks, decoded material-label occupancy, and USD reader
units/material/tetrahedra checks. USD reported its existing discretization-volume
mismatch warning (simulation/surface ratio 1.0819); this is not physical accuracy.
The separate pattern STL check FAILED: three authored separated copies exported
as one connected component. This confirms a real automatic-bounds coverage defect
and must be fixed next; no full export-release pass is claimed. Evidence and the
actual files are retained under `.solve-tier/real-exports-320/20261015T154836Z-21215456/`
and `.solve-tier/batch320-real-exports.log`. #310 remains open for this export debt
and the broader numerical release baseline; the material-batch increment itself
has its focused checks, default-suite reconciliation and gripper validation.

Postcommit reconciliation for #320: claim check CLEAR; implementation commit
`bee490e`; immediate independent audit returned `[]`. Queue #320 is done, and
old #31/#43 are superseded by the report-retention and fail-closed fit changes.
#321 records and claims the confirmed separated-pattern export bounds defect,
after independent triage returned proceed and churn reported zero repairs to
marching_cubes.py in seven days. The repair will propagate explicit supported
geometry domains instead of treating an empty sampled search boundary as proof
that no distant component exists. Generic-field coverage and finite-resolution
feature detection remain separate limitations. #310 keeps the remaining export
and broader numerical release debt. Nothing was pushed.

## 2026-10-15 — #321 authored geometry bounds

The real-export check recorded under #320 reproduced three separated authored
boxes exporting as one STL component. The sampled automatic search stopped at
the origin component. #321 replaces that inference for supported fields with
explicit authored sublevel envelopes propagated through primitives, Boolean
operations, positive affine transforms, shells/offsets, finite patterns,
material/provenance wrappers and mold clipping. Unknown geometry retains the
explicitly heuristic legacy fallback. This is domain coverage, not mesh
resolution, a distance metric or a physical/hydrostatic error qualification.

Parameters captured by supported formulas are copied so mutable NumPy inputs
cannot leave stale envelopes. Callable ancestry changes invalidate metadata.
The simulation-domain consumer retains the whole known envelope instead of
resampling it down to observed occupied points. This changes grid placement;
old solver accuracy measurements cannot be assumed unchanged. The existing
largest-connected-body tetrahedralization filter also remains a separate
limitation. See docs/GEOMETRY_BOUNDS.md.

Production implementation was frozen for independent review before numerical
validation. Another machine-wide numerical job occupied the slot during test
preparation, so no overlapping heavy Softcad numerical process was launched. The
new regressions include actual HTTP STL readers, independently expected part
counts/placements, nested and transformed domains, field-level shell growth,
callable mutation and mold clipping. Validation results follow when run.

Independent frozen-source review found no further #321 domain defect. It also
identified a separate existing omission: structured tetrahedralization keeps
one face-connected component without returning that selection, while animation
can interpolate the full source surface from only the retained solver nodes.
This is queued as high-priority #322, independently triaged proceed; existing
USD volume warnings remain useful but cannot expose an omission shared by both
exported surface and simulation geometry. #323 records the next saved-mold-recipe
vertical with backward-compatible sibling settings, pin controls and embedded
export provenance. Neither follow-on item was started while #321 was active.

An initial read-only collection prepared the bounded test groups. Its log was later replaced by the final collection recorded below; collection does not execute tests. The new domain/export tests add 28 cases.

While the heavy numerical slot remained occupied, a bounded scalar/domain-only selection passed: 21 passed, five mesh/domain-consumer cases deselected in 4.50s (.solve-tier/bounds321-scalar.log). It evaluates small point arrays and metadata only; actual STL, meshing and solver gates were not run in parallel with the external simulation.

Three additional bounded domain-consumer checks passed in 3.03s (.solve-tier/bounds321-domains.log): remote unequal solids, a thin distant component retained in tight bounds, and mold clipping preserving the pattern domain. These exercised the authored-envelope paths without allocating mesh/solve grids. Numerical release and actual STL regressions remain pending.

The serial focused gate passed 114 tests in 15.88s, including both actual 96^3
HTTP STL routes and all 28 new domain/export cases. Independent STL readers
confirmed the expected linear and off-origin circular component counts,
placements, volumes and gaps. Log: .solve-tier/bounds321-focused.log.
An in-memory mutation disabling authored metadata then produced five behavioral
failures in 3.86s: both HTTP export cases, direct pattern meshing, distant unequal
solids and the thin remote tight-bounds case. There were no collection/setup
errors. Source/test SHA256 fingerprints remained unchanged throughout; mutation
was process-local only. Log: .solve-tier/bounds321-mutation.log and
.solve-tier/bounds321-source-freeze.json. The full default gate was then started
in bounded serial groups; its results are recorded below when complete.

The first default group completed with 185 passed and two failures in 270.76s
(30 slow/solve cases excluded). Both failures were existing mass-properties wire
regressions: their old automatic-clipping premise no longer applies with the
complete authored envelope, but the mass route still promoted grid agreement
plus an empty sampled shell to certifiable/trustworthy. That does not establish
resolution coverage or a total error bound. The gate stopped before production
edits. Original evidence is retained as bounds321-group01-before-mass.log/.xml
and bounds321-default-before-mass.log. The repair will preserve deliberately
clipped-input warning coverage, add an independently positioned strut missed by
both grids, and retain estimates while separating grid evidence from verified
accuracy. No clean full-suite pass is claimed at this checkpoint.

The shifted-strut core counterexample passed both 64/96 cases before the mass
reporting change. The actual API fixture could not create its temporary project
store under sandbox permissions; that attempt is not a wire regression pass.
The outside-sandbox retry was rejected by automatic approval review while an
external heavy numerical simulation was active. The actual integrator/wire
regression and full default gate remain pending; no overlapping heavy Softcad
run was started. Log: .solve-tier/mass321-before.log.

The mass-reporting repair keeps all estimates, retains exact numeric grid gaps
in an additive qualification payload and prints those differences in retained
reports. Total uncertainty is null and sampled estimates remain unverified;
the separate mass_sampling envelope has no established accuracy band. Existing
solver envelopes are unchanged. Deliberately clipped bounds replace obsolete
automatic-clipping assumptions in the original tests.

Non-numerical actual WebSocket/report checks passed both matching-clear and
different-clipped cases (2 passed, 3 actual-integration cases deselected, 3.03s).
They replace geometry compilation, preview and integration with fixed values;
they validate transport and report semantics, not numerical accuracy. Restoring
only the old adapter in memory made both regressions fail on behavior (false
certification and mislabelled uncertainty), with no setup/collection error.
Logs: .solve-tier/mass321-protocol.log and mass321-protocol-mutation.log.
The envelope/data-honesty checks passed 22 tests in 2.41s. Independent review
found /envelopes still indexed the new unknown band; the existing actual HTTP
regression failed with TypeError before the serializer correction and passed
in 2.76s afterward. Logs: mass321-envelope.log and
mass321-envelope-api-before.log / mass321-envelope-api-after.log.

Final collection found 2501 tests (2306 default, 195 marked slow/solve) in 4.14s.
The numerical release gate is not complete: group 1's two old mass-route
failures have the reporting/fixture repair and protocol evidence above, but the
actual integrator/wire cases, revised clipped fixtures, remainder of the default
suite and slow/solve qualification still require the heavy slot. Retain this
debt under #310; this recoverable software checkpoint does not declare a clean
release or physical validation. Continue independent software work on #322.

The frozen frontend build, lint and full check chain passed. Build retained its
existing large-bundle warning; lint reported no warnings. Successful logs are
.solve-tier/bounds321-frontend-build.log, bounds321-frontend-lint.log and
bounds321-frontend-check.log. Initial sandbox spawn-permission failures are kept
separately as *-sandbox.log. The intentional old-chart mutation emits its known
NaN warning and is detected by the regression check; it is not a production
rendering pass with invalid coordinates.

Final stdlib-only AST parsing passed for all 19 changed/new Python files;
.solve-tier/bounds321-ast.json records the exact paths. This is syntax evidence
only and executes no imported numerical code.

## #322 — disclose retained simulation components (in progress)

#321 is committed locally as f2bce29. Independent claim check was CLEAR and
immediate postcommit audit returned no findings. The numerical release debt
above remains open under #310; no whole-product readiness change is implied.
#322 was independently triaged proceed before claim; churn found one recent
repair each in tetmesh.py and animate.py, below the redesign threshold.
Preserve the existing largest-face-connected-component filter, disclose its
observed mesh counts/volumes, and keep animated geometry and exported provenance
consistent with the retained simulation domain. The next product vertical is
saved nominal mold recipes (#323), already independently triaged.

The #322 implementation records component/tetrahedron counts and geometric
volumes before the existing largest-face-connected filter. Selection remains
by tetrahedron count with the existing root-label tie rule. These are observed
rest-mesh volumes, not exact authored volume or physical validation. Material
remapping preserves the immutable selection record. Known removal forces the
existing retained-shell animation path, including supplied shared displays.

A request-local collector copies compact diagnostics and uses weak identity
references instead of retaining every sweep mesh. Worker context propagation,
retained baseline meshes and live results share that evidence. Removal notes
bypass ordinary warning truncation; report quantities and wire qualification
withhold whole-design trust while retaining values and numerical convergence.
The UI shows current/baseline/playback/structural scopes and preserves unknown
observations. USD keeps recorded/unknown scope independently of matching exported
surface/tet volumes, with stage-critical metadata protected from overrides.
Usage and limits: docs/SIMULATION_SCOPE.md.

Validation used fixed tiny meshes/arrays and mocked numerical workers while the
external heavy simulation remained active: 22 checks passed in 4.28s, plus two
retained-snapshot API cases in 2.79s. This includes actual WebSocket publication,
retained HTML/Markdown, nominal/solved USD serialization through pxr, unknown
metadata, weak-reference lifetime and worker context propagation. Four real
small-mesh cases were explicitly deselected; they remain pending the heavy slot.
Logs: .solve-tier/scope322-protocol.log and scope322-snapshots.log.

Eight in-memory mutations produced 15 behavioral failures and no setup/collection
errors: wire gate 4, retained-report scope 1, USD metadata 2, snapshot observation
2, rematerial carry 1, animation guards 3, tie policy 1, and volume-based ranking
1. The source tree was not mutated. Logs: .solve-tier/scope322-mutation-*.log;
harnesses mutate_scope322_protocol.py and mutate_scope322_core.py are ignored
validation helpers.

Frontend focused checks passed 15 cases including four detected mutations.
The full npm check chain, build and lint passed; after a final rest-configuration
wording clarification, focused checks/build/lint passed again. Build retains
its existing bundle-size warning; lint reported no warnings. Logs:
.solve-tier/components322-frontend-{focused,check,build,lint}.log.
Independent read-only backend and frontend review found no functional defects.
Final collection found 2529 tests (2334 default, 195 slow/solve) in 5.71s.
Numerical release validation, the real-mesh cases, and #321's deferred actual
mass integrations remain open under #310. No complete release or physics
qualification is claimed by this software checkpoint.

## 2026-10-15 — #323 saved nominal mold recipes and pinned ZIPs

Adds a usable saved recipe workflow in Edit & export: parting axis/position,
wall, cavity offset, optional registration pin rows and explicit clearances.
Checks and downloads consume saved inputs; dirty/stale forms require save or
reload. All existing export/check paths remain reachable. The existing legacy
request endpoint retains its defaults and XYZ pins; the saved endpoint takes
an empty object and reads only its admitted recipe. Pins now follow the chosen
axis instead of always receiving the kernel's z default.

The optional nested settings envelope gains explicit v2 draft/mold siblings.
Historical absence and v1 are preserved, sibling saves merge under captured
revision guards, and history/checkpoints/variants/restart keep the settings.
The outer document format stays unchanged. Admission now copies the actual
active variant ID into the working snapshot. Both mold ZIP paths retain their
two STLs/report and add admitted input/variant/recipe metadata, source hash and
hashes/sizes of actual ZIP members. The source itself is not embedded. Usage
and qualification limits are documented in docs/MOLD_RECIPES.md.

The existing undercut summary no longer labels band-sample counts as surface
area or a normal/grid-spacing proxy as physical obstruction depth. Its legacy
numeric <1% flag remains unchanged, while empty/missed sampling and unknown
physical release are explicit. Pin alignment and fit are also unverified.

Validation while an unrelated heavy simulation occupied the numerical slot:
57 storage/HTTP/WebSocket protocol checks passed in 4.55s with all numerical
kernels mocked (.solve-tier/mold323-workflow.log). Fifteen scalar field/report
checks passed in 8.28s, covering x/y/z pins, nonzero planes, socket annuli and
both API adapters; meshing/sampling were mocked and the real ZIP case was
deselected (.solve-tier/mold323-scalar.log). These are not full export tests.

Five in-memory backend mutations produced 17 behavioral failures without
setup/collection errors: omitted pin axis 8, admitted variant omission 3,
missing draft-subsection guard 1, ignored saved recipe 3, live-record snapshot
binding 2. The last checks computation snapshot isolation, not independent
removal of every publication guard. Production source was never mutated.
Evidence: .solve-tier/mold323-axis-mutation.log and mold323-mutation-*.log.

Frontend focused checks passed 20 cases including five detected mutations;
the full npm check chain, TypeScript/build and lint passed. Build retains its
existing bundle-size warning. Logs: .solve-tier/mold323-frontend-*.log.
Independent read-only review found no concrete backend/frontend defects.
The separate slow real HTTP ZIP test, broader numerical release suite,
browser interaction and #321/#322 numerical debt remain pending under #310.
No full manufacturing-package completion or physical fit/release is claimed.

## 2026-10-15 — #324 manual mold channels and nominal construction guides

Adds editable straight cylindrical sprue/vent channels to saved mold recipes,
using the existing both-half subtraction kernel. Users enter a stable labelled
channel's role, world axis, XYZ center, radius and total length; roles record
intent only. The union of all bores cuts both halves after pins are added.
The UI now offers saved nominal parting-plane, pin and channel guides in both
workspaces. Guides do not receive picking rays and are suppressed over solved,
animated and comparison geometry. The existing Fit model control can include
shown guides; changing a guide toggle does not itself move the camera.

Nested schema 3 requires an explicit channel list in its mold subsection.
Absent/v1/v2 documents load and restore unchanged; explicit mold saves promote,
and draft-only saves preserve existing siblings/version. Validators check
stable IDs, labels, finite dimensions and representable extents, with a limit
of 32 channels. Schema-2 manifests are emitted only for saved v3 recipes and
record normalized channels plus the subtraction operation. Existing legacy
and v2 exports keep manifest schema 1. All formats retain admitted design and
variant identities and exact member hashes. Connectivity, sizing and flow are
explicitly unknown; automatic high-point placement and physical casting remain
open. Usage is in docs/MOLD_RECIPES.md.

The combined new/existing mocked workflow suite passed 122 checks in 6.19s
(65 new and 57 existing), exercising storage, HTTP/WS, snapshots, cancellation,
schema compatibility and ZIP metadata without numerical kernels. Eleven new
scalar geometry checks passed in 9.60s with extraction/sampling mocked and
the real ZIP case deselected. They cover both halves, all three axes, independent
channel coordinates/finite lengths, multiple bores and pin-cut order. The checked
source hashes were unchanged during the scalar run. Logs:
.solve-tier/mold324-workflow.log and mold324-scalar.log.

Nine in-memory backend mutations produced 32 behavioral failures and no
setup/collection errors: dropped bores 11, wrong axis 6, first bore only 1,
one-half-only subtraction 7, omitted effective channels 1, omitted subtraction
argument 1, forced manifest schema 1 (2 failures), removed duplicate-ID guard 1 and
live-record snapshot binding 2. Snapshot mutation checks input isolation while
final stale/cancel guards remain enabled. No production file was mutated.
Logs: .solve-tier/mold324-mutation-*.log and mold324-protocol-mutation-*.log.

The new frontend suite passed 16 checks including five detected mutations;
the previous recipe suite passed 20 including five mutations. Full npm checks,
build and lint passed, with the existing bundle-size warning. Logs:
.solve-tier/channels324-frontend-*.log. Real channel/pin ZIP extraction, live
browser interaction, the updated default/slow numerical baseline, real exports
and earlier #321/#322 numerical gates remain pending under #310 while an
unrelated heavy worker occupies the single numerical slot. No physical or
whole-product completion is claimed by these software checks.

## 2026-10-15 — #325 frozen-fit evaluation against a second saved curve

Adds a material-panel step for evaluating unchanged saved coefficients against
another saved dataset. Immutable records retain exact fit/training/evaluation
identities and hashes, every source row, exclusions, failed predictions, signed
residuals and overall/per-mode statistics. Training-range and unseen-mode flags,
same-batch replay, equal source hashes, shared specimen IDs and matching normalized
rows are visible evidence; none establishes experimental independence or physical
validity. Imported/unreviewed fits can be inspected without promoting review,
comparison eligibility or feature assignment. No optimizer or FEM runs during
evaluation. Usage and numerical limits are in docs/MATERIAL_BATCHES.md.

The existing shared job, input-revision and catalog guards cover evaluation.
Disk publication remains atomic before live state changes. Catalog/bundle schema 2
adds evaluations; historical schema 1 remains unchanged until explicit evaluation
or schema-2 bundle import. Imports validate supplied dependencies, downgrade fit
trust as before, then rebind evaluation to the imported fit hash while retaining
the original evaluated fit hash. Evaluation JSON and bundles survive restart,
checkpoint restoration and variant switching. Review found tolerance incorrectly
applied to copied source numbers; exact canonical source comparison now precedes
tolerances reserved for derived arithmetic, with two tampering regressions.

Twenty-nine independent analytical tests plus 30 HTTP/storage/job tests passed
together (59 in 6.46s). Models include neo-Hookean, Yeoh and Ogden in all three
supported modes; fixtures use independent analytical laws rather than fitting.
They cover signed/per-mode errors, null metrics, exclusions, range boundaries,
overlap, huge finite predictions, overflow, resealed forged evidence, import
rebindings, stale/cancel/disconnect refusal and failed-write recovery. The existing
batch/catalog suite also passed (59 in 4.66s), using tiny neo-Hookean curves and
mocked geometry. The recorded passing runs used task-local temporary paths.
Logs: .solve-tier/evaluation325-workflow.log and evaluation325-legacy.log.

Seven in-memory backend mutations produced 21 behavioral failures, no setup or
collection errors: residual sign 9, pooled mode statistics 1, strict instead of
inclusive range bounds 1, missing persistence 1, missing imported-fit hash
rebinding 1, bypassed derived-evidence checks 6, and bypassed copied-source checks 2.
No production files were mutated. Logs: .solve-tier/evaluation325-mutation-*.log
and evaluation325-protocol-mutation-*.log.

Frontend focused checks passed 47 cases including 11 detected mutations (32 prior
checks and 15 new; seven prior mutations and four new). Full npm checks, build and
lint passed; the existing bundle-size warning remains. Independent read-only
backend/frontend review found no remaining concrete defect after the copied-source
repair. Logs: .solve-tier/evaluation325-frontend-*.log. Live browser interaction,
the full numerical baseline and prior real fabrication exports remain release debt.
These software checks do not close physical material validation or the full plan.

Additional #322 evidence: three actual explicit-bounds meshes (connected body and
equal/unequal separated components) passed in 5.86s, with 13 other cases deselected;
the fixtures use only 48–144 tetrahedra. The actual boundary-debris/adaptive-domain
case remains deferred with the heavy numerical slot. Log:
.solve-tier/scope322-explicit-tiny.log.

## 2026-10-15 — #326 nominal OBJ export and real validation follow-through

Adds Download nominal OBJ to guided and advanced workspaces, preserving existing
exports. The shared-job route extracts and repairs current undeformed geometry,
then emits only vertices and triangular faces with explicit mm/Z-up comments.
Escaped JSON records admitted project/design/variant/source identity, software
and resolution. Names, colors, texture references, material fields, feature trees,
loads and solver motion are not encoded. The serializer uses 17 significant
digits; this does not improve sampling or repair accuracy. STEP is explicitly
unsupported. See docs/MESH_EXPORTS.md. An independent review corrected the UI's
initial wording from saved to current input identity: acknowledged uncommitted
edits can be exported before their persistence commit.

Sixteen fixed-mesh serialization and real HTTP/job checks passed in 3.12s, with
the real geometry case deselected. They check independent vertex/face parsing,
two disconnected shells, tiny coordinates, escaped metadata, invalid geometry
before/after repair, nominal-versus-solved behavior, source identity and
edit/cancel/variant-switch refusal. The separate real HTTP 96-cubed extraction
of two authored boxes passed in 3.40s, with 16 protocol cases deselected; the
reloaded OBJ retains two closed consistently oriented shells and expected bounds.
Logs: .solve-tier/obj326-protocol.log and obj326-real.log.

Three in-memory mutations were detected by four behavioral failures with no
setup/collection errors: zero-based OBJ indices (1), fixed-eight-decimal rounding
of tiny coordinates (1), and live instead of admitted input binding (2).
Logs: .solve-tier/obj326-mutation-*.log. Frontend tests exercise the actual new
button handler through existing guarded request/download helpers and retain all
prior controls. Full npm checks, build and lint passed, with the existing bundle
warning; logs are .solve-tier/obj326-frontend-*.log. First-run frontend fixtures
exposed a missing nested optional guard for absent vertex arrays; that was repaired.
The default numerical suite is running separately and is not yet counted as passed.

The external heavy worker finished, allowing deferred real validation to resume
serially with OMP/BLAS/MKL threads set to one. Mass qualification/wire/measure
checks passed 18 tests in 22.87s (.solve-tier/pending323-mass.log). All four actual
small component-selection cases passed in 8.07s, with 12 other cases deselected
(.solve-tier/pending323-components.log), including the boundary-debris case.
Fabrication/recipe/channel/export checks passed 106 tests in 28.38s, with three
solve cases deselected (.solve-tier/pending323-mold.log). This includes actual
saved recipe/channel ZIP geometry and independent void/solid probes. An obsolete
test expected the now-repaired primitive-plate bounds failure; it now checks the
authored extent and separately exercises the unknown-field error fallback. The
associated old comment was corrected; production fallback behavior is unchanged.

The real export smoke helper passed six checks: stale-input refusal, centered
shell STL, separated-pattern STL, mold ZIP halves, decoded material-label PNGs
and USD including material/tets/units. The helper was updated to expect the new
manifest and to sample material and empty gaps inside a patterned volume; its old
solid-box fixture assumed exterior grid padding that authored bounds no longer
provide. Artifacts and results: .solve-tier/real-exports-320/20261015T193419Z-9ada7244/.
This checks file geometry and data flow, not physical manufacturing or simulation
accuracy. Broader default/slow/solve validation remains separate.

Live #325 browser verification in an empty test design imported two synthetic
datasets, fitted a tiny neo-Hookean training curve and saved a frozen evaluation.
The UI showed four retained rows, one exclusion, three predictions, one extrapolated
stretch and one unseen mode; independence and physical validity stayed unknown.
The JSON endpoint returned the same counts and signed-error metrics. Screenshot:
.solve-tier/ui/evaluation325-rows.png; downloaded record: evaluation325-result.json
in the same directory. No mechanical computation or physical experiment occurred.

## 2026-10-15 — #327 restore buoyancy regression premises after authored bounds

The current default gate passed its first group (187 tests), then stopped with
four failures among 145 tests in group 2. These were sampling-domain-dependent
fixtures: the old target no longer straddled reachable separation, the current
cube lattice understated volume at both resolutions, and the current cavity
fixture resolved its void on both grids. Independent diagnostic measurements
reproduced each historical premise with the old explicit domain; no production
buoyancy algorithm or qualification was changed to make the tests pass.

The wire branch test now covers both automatic authored bounds and a frozen
historical domain. It first checks nondegenerate real measured brackets, chooses
targets inside them, and distinguishes separation/reachable values from depth
limits in the emitted note. The leak test first verifies zero versus one cavity,
unresolved versus resolved wall and zero versus positive separation. The volume
counterexample uses an explicit domain and retains both over- and under-estimate
assertions. The ballast advice check uses the actual part mass and checks both
grids against the printed suggestion, instead of its former loose 200 g ceiling.

The initial focused run passed 63 tests in 26.09s; after that run the suggestion
mass bound was strengthened. Three in-memory mutations produced four behavioral
failures and no setup/collection errors: wrong reachable quantity (two cases),
unsafe pole suggestion (one), and bypassed separation convergence (one). The
serial default gate is resuming from group 2, including the final strengthened
assertions. Logs: .solve-tier/probe-buoyancy327.log,
.solve-tier/buoyancy327-focused.log, buoyancy327-mutation-*.log,
and buoyancy327-default-gate.log. A full-suite pass is still pending.

Independent postcommit audits of dfe42ca and its queue checkpoint 254bed8 returned
no findings. The synthetic frozen-material evaluation was also reloaded in the
live browser and retained the same saved report, identities and error metrics;
this verifies persistence/UI flow, not experimental or physical validity.

The resumed default gate passed group 2: 146 tests in 73.9s, including the final
both-grid ballast-mass assertions. Group 3 then passed 221 tests in 14.8s. These
are runner wall times; later groups had not completed at that checkpoint.

The resumed run then stopped in group 4 with 177 passed and two failures in
historical draft-minimum and mesh-elongation fixtures. They are tracked in #329;
remaining groups, the gripper example and the broader numerical baseline remain
unverified. This checkpoint closes the four buoyancy fixture failures only.

## 2026-10-15 — #328 usable blank-project creation

Replaced the native project-name prompt with a labeled inline form reached from
the existing blank-design entry points. The name receives focus; submit trims
it and keeps the historical untitled fallback. Cancel/Escape close the form;
pending creation disables its controls and a synchronous guard prevents two
submissions before React renders again. Failed creation preserves the name for
retry. Successful creation selects and retains the returned project immediately;
a failed subsequent list refresh has a separate notice and cannot hide it or
misreport creation as failed. Existing swimmer creation and other tools remain.

Full frontend checks, production build and lint passed. The brief/UI harness now
passes 16 checks including five detected mutations, with seven new checks/two
new mutations covering creation, cancellation, retry, duplicate admission and
refresh-failure recovery. Build validation caught an inserted ellipsis encoded
outside UTF-8; the file was corrected and build/lint rerun successfully.
Logs: .solve-tier/project328-frontend-*.log and project328-focused.log.

The live in-app browser created Blank workflow verification 328 through the form,
then reloaded and opened the same saved empty project in Advanced CAD. Screenshots
are .solve-tier/ui/project328-form.png and project328-created.png. Network-error
branches were exercised by actual component handlers with controlled responses,
not by disrupting the live backend. No numerical code changed. The independent
postcommit audit of buoyancy checkpoint b961b85 returned no findings; full
numerical release validation remains pending under #310/#329.

## 2026-10-15 — #329 continue authored-bounds release validation

This cycle continues the existing authored-bounds release gate rather than adding
a user-facing feature. After two fixes (#327/#328), LOOP's usual cadence would
select a feature; continuing this bounded validation is an explicit exception
under the user's instruction to audit the necessary shipped features. It does
not close a new product-readiness row or count as new physics.

The rotated-cube draft counterexample now supplies its historical sampling
domain explicitly, retaining the existing minimum-below-minus-33 and three-degree
minimum/percentile separation assertions. Diagnostic measurements found minimum
-34.239688 and critical -29.999914 on that domain, versus -32.535156 and -29.999965
on current automatic bounds. This changes the regression input, not production
sampling or thresholds. The mesh-cell test now independently checks each axis's
spacing from the authored box dimensions, then the ratio of largest to smallest
spacing. Historical session-154 solver ratios remain unchanged and are not
represented as newly measured accuracy on these different grids.

The focused suite passed 28 tests with one deselected in 7.16s. Two in-memory
mutations were detected by six behavioral failures with no setup/collection
errors: using minimum for the draft percentile (one), and returning unity for
mesh elongation (five). The attempt to resume group 4 was refused by the
single-worker guard: another application's wave-mission worker (PID 11884,
launcher 26520, wrapper 50512) had started. It was left untouched. No new default
group ran, and completion is pending. Logs: .solve-tier/probe-draft329.log,
sampling329-focused.log and sampling329-mutation-*.log.

The independent postcommit audit of ef9cb15 returned no findings. Live advanced
OBJ dispatch on a newly authored box reached GET /export/7bb27d0564c2/obj with
HTTP 200 and the UI returned to idle. The browser automation's download-event
wait timed out, so delivery to the browser's download destination is not counted
as verified. Serialization/HTTP geometry tests remain separate passing evidence.

## 2026-10-15 — #330 saved mold percentage compensation

The saved mold editor now offers optional linear/volumetric compensation with
an explicit percentage and world-space scaling center. The current editor saves
nested schema 4; loading/restoring schemas 1–3 preserves their historical shape.
Draft siblings, channels, pins, Undo, checkpoints and variants remain available.
The percentage is converted once to a fraction. The core's existing 5% linear
limit is presented as a tool support limit, not a claim about every elastomer.

The export scales the cast-part field about the supplied center before applying
the saved distance offset and constructing both mold halves. Plane, pin/socket,
channel, wall-thickness and clearance inputs remain in saved world units. The
block is regenerated around the enlarged part. Positive compensation with
rigid inserts is refused because constrained shrinkage is unsupported; null or
zero retains the nominal insert-seat path. The separate part compensation
export remains. Viewport/guides and the separate undercut button stay nominal;
the ZIP diagnostic uses the export construction field. Manifest schema 3 adds
inputs, factor, equivalent fractions, operation order and unknown physical
calibration. No physical fit, release or cure qualification is inferred.

The controlled HTTP/WS/persistence suites passed 158 tests in 9.45s across
recipe, channel and compensation workflows. They cover historical compatibility,
sibling/history/variant/restart behavior, exact admitted source/member identity,
fixed world inputs, cancellation/stale publication and unsupported insert refusal.
Two analytic point cases passed in 6.24s (one slow case deselected): explicit
center, scale-before-offset and fixed pin/channel positions use real field
construction but supplied sphere bounds, with diagnostic grids and meshing
replaced. The first point-test attempt failed on its document setup attribute;
using the public set_param operation repaired the fixture. Three in-memory
mutants produced five behavioral failures and no setup/collection errors:
wrong center (two), scaling the offset (two), and bypassing insert refusal (one).
Logs: .solve-tier/compensation330-{protocol,points,mutation-*}.log.

Full frontend check/build/lint passed; after a heading/notice correction the
recipe check, build and lint passed again. Recipe checks report 28 including
eight detected mutations; channel/guide checks report 17 including five. New
coverage adds nine checks and three mutations. Logs are
.solve-tier/compensation330-frontend-*.log. Independent precommit backend reviews
found no concrete defects.

Actual compensated STL extraction/automatic bounds, live browser acceptance and
the remaining default/slow/solve release gate have not run for this change.
The external wave-mission worker still occupied the heavy numerical slot at the
latest process check and was left untouched. A separate slow regression now
specifies expected cavity occupancy and regenerated block dimensions; its
presence is not passing evidence. This checkpoint follows the user's instruction
to continue independent software work while preserving the one-heavy-worker
limit, with LOOP's full numerical/gripper gate explicitly still owed under #310.
Readiness counts remain unchanged; P4 and the overall tool are incomplete.

Control-only browser inspection on project 7bb27d0564c2 confirmed that enabling
compensation starts with blank convention/percentage/center inputs and disables
Save until they are complete. Complete explicit inputs enabled Save; no save or
export was submitted. Reload saved recipe discarded the local verification
inputs. Inspection found the checkbox inherited full-width numeric-input styles;
a scoped compact checkbox rule repaired its layout. The corrected screenshot is
.solve-tier/ui/compensation330-controls.png. This checks form interaction/layout,
not schema-4 persistence or exported geometry in the live backend.

## 2026-10-15 — #331 repair distant-center compensation cancellation

The independent postcommit audit of 5be7198 found a high-severity occupancy
error in the existing explicit-center transform. A scalar reproduction with an
8 mm sphere, 1% linear compensation, center [1e8, 0, 0] mm, .2 mm cavity offset
and world point [-1010087, 0, 0] returned field -0.200000003 mm (inside cavity),
while the closed-form affine inverse gives +5.729292936 mm (outside). The nested
float32 translate/scale/translate lost the small source coordinates through
large intermediate values. Log: .solve-tier/compensation331-reproduction.log.

Explicit-center compensate/cure now calculate the affine translation in float64
before constructing scale followed by translation. This removes the unnecessary
large intermediates, and geometry, material remapping and authored bounds use
the same transforms. The historical automatic-center path remains unchanged.
Ordinary float32 world-coordinate and sampling limits still apply; this repair
does not establish arbitrary-coordinate accuracy or physical cure behavior.

The scalar and controlled-protocol suite passed 48 tests, one slow test
deselected, in 7.56s. It includes the audited point, both shrinkage conventions,
compensate/cure, zero, material-coordinate/bounds checks and a real saved-recipe
HTTP response whose member bytes encode constructed-field values instead of
meshes. Actual extraction and the full numerical release gate remain pending.
Task #68's isolated advisory preparation was preserved while this high-priority
repair was handled; no solver algorithm or qualification was changed.
Restoring the old explicit-center composition in memory produced nine behavioral
failures with one passing ordinary-center check and no setup/collection errors.
The mutation is detected; log: .solve-tier/compensation331-mutation.log.

## 2026-10-15 — #68 show material limitations before simulation

The active-root authored material palette now produces a revision-bound advisory
in document messages before a solve starts. It reports candidate constituents
above the existing 1 MPa Tier 1 threshold and declared-insert count without
sampling geometry, weights or stiffness. Invalid, unavailable and unassigned
metadata remain unknown. No empty candidate list becomes an accuracy pass.
The advisory is derived, not saved as an achieved result in the design.

The app accepts only matching revision data and clears or hides it for edits,
disconnects, old payloads and mismatched inputs. The notice before Solve/Animate
preserves all four static tier choices and both animation modes. It explains
that animation always uses Tier 1, independent of the static tier selector,
and currently lacks the inclusion mask passed to the static Tier 1 stiffness
diagnostic. Masking does not implement rigid-body physics. Tier 2 is not given
an applicability guarantee by this advisory; result diagnostics remain.

The nonnumerical backend/protocol selection passed 50 tests in 4.40s, including
real WS edits, Undo/Redo, active-root changes, declared inserts, two viewers,
variants and persisted restart. Metadata checks pin Pa units, the threshold,
unknown failures and no spatial sampling. Three in-memory mutations caused four
behavioral failures with no setup/collection errors: wrong threshold units,
missing insert count, and missing document transport. Logs:
.solve-tier/preflight68-protocol.log and preflight68-mutation-*.log.

The independent postcommit audit of a8a8e14 returned no findings. The numerical
release gate is still pending under #310; this change neither runs nor improves
a solver and does not close physical applicability or readiness requirements.

Final #68 frontend validation: 15 focused checks, including four detected
mutations, and full npm check/build/lint passed after the compact notice and
all-inclusion fallback wording were corrected. Existing chunk-size advisory
remains. The notice keeps status, candidates and route differences visible,
with longer explanations in a disclosure. A live control-only browser check
verified the disconnected/unknown state and preserved Solve/Animate selectors;
it did not reconnect, launch a calculation or exercise a live high-stiffness
payload. Screenshot: .solve-tier/ui/preflight68-disconnected.png. Full connected
browser and numerical acceptance remain pending.

## 2026-10-15 — #332 saved grayscale-DLP calibration workflow

Added a user-facing calibration intake, review, persistence and slice export
path under P4, the fabrication reachability inventory and S9.13 provenance.
The explicit schema-5 sibling stores printer/resin/process/source, exact CSV,
chosen modulus units, declared-measured provenance and an explicit isotropic
pitch. No response curve or printer pitch is invented. Historical schemas
remain historical on load; all draft/mold/DLP editor saves preserve siblings.

The coordinated preview parses and converts without geometry sampling. Saved
exports use the admitted snapshot, refuse out-of-range/nonfinite inside
moduli and declared inserts, and include source CSV, actual grid convention,
calibration/source/member hashes and unknown physical validation. The legacy
valid calibration-array path retains endpoint clipping; invalid curves are
rejected before sampling. Existing export choices remain available.

Independent precommit review found three additional edge cases, all repaired:
distinct moduli with identical log10 coordinates now refuse interpolation;
a separate 2,048-slice limit prevents a thin million-voxel grid from producing
a million PNG members; a grid with no inside samples now refuses a blank
success. The saved one-million-voxel and slice limits precede grid allocation,
not the tight-bound search. They are workload limits, not accuracy bounds.

Validation: 208 tests passed in 8.62s in the DLP workflow, historical saved
mold/channel/compensation protocols and two existing scalar calibration tests.
The new workflow uses a controlled four-voxel grid and actual PNG round-trip
pixels, with independent log-midpoint and unit assertions. It exercises real
HTTP/WS, persisted restart, Undo/Redo/checkpoints/variants, stale/cancelled
publication and immutable admission. It does not run real geometry grids or
printer work. Six in-memory mutations caused six behavioral test failures and
zero setup/collection errors: wrong unit factor, silent range clipping, live
instead of admitted inputs, unresolved log knots, absent slice cap, and absent
empty-grid refusal. Logs: .solve-tier/dlp332-protocol.log and
.solve-tier/dlp332-mutation-*.log. Initial test scaffolding was corrected to
use short parameter IDs after a long CSV test ID exceeded Windows environment
limits; a budget-error message was also clarified before the passing run.

Frontend full check/build/lint passed; final focused 11 checks include four
detected behavioral mutations. A subsequent upload correction preserves a
UTF-8 BOM and rejects invalid UTF-8 rather than silently replacing bytes;
focused checks/build/lint passed after that change. Checks cover upload races,
review invalidation, wrong response identity, failed save/retry, accepted
readback, stale download and all schema-5 sibling save directions. The
existing build chunk-size advisory remains.

Live browser acceptance used a new EMPTY project, Synthetic DLP workflow
verification 332 (1aa366ee17c6), with clearly labelled synthetic inputs. The
measurement checkbox was exercised only as a software fixture; these are not
measured printer data. Verified declaration gating, kPa-to-Pa preview,
review invalidation after a unit edit, save acknowledgment, subsequent mold
and draft sibling saves, and source/unit/pitch preservation after browser
reload. No geometry was added, sampled or exported, and no printer was run.
The local backend was restarted to load the implementation while this empty
project was selected; the unrelated wave-mission worker was left untouched.

The independent postcommit audit of #68 (22c37cc) returned no findings.
Readiness counts remain unchanged: this fills a software reachability gap,
not physical printer calibration or complete manufacturing readiness. The
full default/slow/solve release gate and real saved-mold/DLP geometry acceptance
remain pending under #310, with the numerical slot still externally occupied.

The live calibration review screenshot is .solve-tier/ui/dlp332-review.png.
Collection-only refresh reports 2,868 total tests, 2,669 default and 199
excluded slow/solve tests; README now matches. Logs are
.solve-tier/dlp332-collection-{all,default}.log. Collection executed no tests
and is not release validation.

## 2026-10-15 — #70 bounded default-gate evidence

Infrastructure cycle; no new product-facing capability. Added a checked-in
serial default-tier runner and pytest phase-evidence plugin. Plans freeze exact
node IDs, file groups, repository source and selected runtime identity. Atomic
checkpoints resume only verified completed prefixes with matching inputs and
collection. A conservative process guard refuses other Python workers; it does
not kill workers or prevent a new process starting after inspection. Defaults
bound each child to eight whole files, not a guaranteed memory/time budget.

Updated README and LOOP to use the runner while retaining frontend, gripper
and slow/solve gates. Documentation distinguishes selected-group completion
from all tests passing without skips, and records ignored-file/dependency-byte
identity limitations. Independent precommit review found unchanged symlink
targets could hide source edits; source symlinks are now explicitly refused.

Validation: 22 nonnumerical runner tests passed in 2.54s, including actual tiny
pytest subprocesses for pass/skip/xfail/xpass, module collection skips and
manifest mismatch refusal before a test body. Controlled orchestration covers
interruption/resume, changed collection/source, corrupt reports, existing locks,
atomic replacement failure and archived fresh plans. Three in-memory mutations
(disabled identity check, accepted missing teardown, disabled process guard)
each caused one behavioral failure and zero setup/collection errors. Logs:
.solve-tier/default70-protocol.log and default70-mutation-{identity,phases,guard}.log.
An earlier 21-test run passed; initial controlled fixtures were corrected to
write the collection JSON after the runner added collection-skip accounting.

Collection-only execution reports 2,890 total tests and the real runner planned
2,691 default tests in 18 groups, leaving 199 slow/solve tests outside this gate.
Logs: .solve-tier/default70-collection-all.log and default70-plan.log. No real
numerical group was run. Updating documentation invalidates that initial plan;
a fresh final manifest was collected in default70-plan-final.log. A later
status check in the escalated execution environment correctly refused reuse:
source files matched, but PATH and discovered distribution versions differed
from the sandboxed planning environment. Planning evidence is environment-specific.
README counts are collection, not passes. A live process-guard-only call refused
the other Python workers, including the unrelated PID 11884; it launched no
numerical child (.solve-tier/default70-live-guard.log).

The independent postcommit audit of #332 (5da0313) returned no findings.
Full current-source default, gripper and slow/solve validation remains open
under #310. Earlier dynamic groups passed at older source states and cannot be
combined into a current full gate after subsequent source/test additions.
Real saved mold/channel/compensation and DLP geometry acceptance, OBJ browser
destination acceptance and physical measurements remain separate open work.
The broader plan is incomplete; no readiness row is promoted by runner tests.

## 2026-10-15 — scheduled-work checkpoint

#70 is committed as 36d5982; independent postcommit audit returned no findings.
The queue records #70 done and keeps #310's current-source numerical release
gate open. The completion plan's next-work section now reflects the committed
#322–#332 increments instead of describing #322/#323 as future work. All changes
in this work window are local commits; nothing was pushed. The scheduled work
window ends at 21:42 UTC. No claim of whole-product completion is made.

Recent scoped validation includes #68's 50 protocol tests and four detected
behavioral mutation failures, #332's 208 protocol/scalar tests and six detected
mutation failures, and #70's 22 runner tests and three detected mutation
failures. These targeted selections overlap older coverage and are not added
into a full-suite total. Frontend check/build/lint and the documented synthetic
empty-project DLP browser workflow passed; no real printer or saved DLP geometry
export was exercised. UI evidence: .solve-tier/ui/dlp332-review.png.

Remaining work spans broader CAD/internal authoring, measured material/build
validation, complete fabrication planning/BOM, coupled actuation, swimming/FSI,
optimization, control and release acceptance. Readiness remains 13 Ready,
59 Partial, 67 Missing and 5 external-dependency rows; rows overlap and differ
in effort. Physical measurements and the occupied numerical slot are explicit
dependencies, not reasons to mark their requirements complete.

## 2026-11-05 — v1 scope decision

Planning only; no new user-facing capability or numerical validation shipped.
The user approved the complete describe-to-measure-and-improve chain for one
use case with PINN modeling. Recorded the discussed three-chamber soft arm as
the flagship in docs/V1_SCOPE.md and reconciled the current completion-plan and
roadmap headers. This supersedes swimmer-first delivery while retaining the
full original scope and all existing features.

The scope requires a reference physics model and independent physical evidence
alongside the PINN, early fabrication/data collection, explicit operating and
geometry bounds, comparison with simpler baselines, and a demonstrated design
revision through manufacture and measurement. PINN performance and ease of use
relative to other tools remain unproven. No implementation queue items or
readiness verdicts changed, and no expired automation was restarted.

Validation: documentation diff/whitespace review only; no software tests or
physical experiments were run for this scope decision.

## 2026-11-05 — #333: editable three-chamber arm and pressure assignment

Added a project starter, Describe morphology, geometry and load editors with a
labeled cross section, persisted chamber identity, and geometry-bound clamp and
payload. The simulated cavities are sealed; no feed ports, reinforcement,
fabrication process or tested operating envelope are implied.

Geometric windows clipped the default chamber walls at resolutions 16, 32 and
48. Replaced that approach for actual pressure loading with independently
identified closed inner mesh components. Missing, merged, open or non-manifold
walls are refused. At grid resolution 36 all three default chambers resolved;
a real one-step, one-chamber WebSocket preview returned finite displacement
with gravity disabled. At conforming surface resolution 48, a 1 kPa command
produced nonzero nodal forces only on chamber 2, whose vector sum was below
1e-15 N. Conforming resolution 64 did not pass the same wall check. Neither
refinement nor a successful force assembly establishes deformation accuracy.

Validation: 42 focused Python tests passed including cold reload, rejected edit,
force isolation/sign, coarse mesh refusal and the real preview path. Frontend
build, lint and check suite passed. No physical tests, converged reference
deformation benchmark, PINN benchmark or full numerical release gate claimed.

## 2026-11-05 — #334: simulated tip position and new-specimen protocol

The user selected a new physical specimen. Added a lab protocol and editable
test-plan/specimen/measurement templates to a revision-checked bench ZIP. The
packet quotes the actual geometry, frame, gravity, chamber identities and
pressure commands. Protocol precedents are linked in the packet; no settings
or accuracy figures are borrowed from another robot. Measurements and
acceptance thresholds are deliberately unfilled.

Arm solves now track a rest-area-weighted distal face center. Incomplete face
coverage or an offset mesh cap produces an unavailable observable. It uses
mesh corner positions, including for P2; this is not a continuous-field tip
estimate. Convergence, warnings and mesh diagnostics travel with the result.
Edits invalidate it; the source and current prediction export together. This
packet supports experiments, not specimen manufacture or hardware control.

Validation: all four arm workflow tests passed, including real WebSocket
solve → ZIP, SHA-256 source identity, rejection of a stale revision, removal
of a stale prediction, known translated tip and incomplete-cap refusal.
Frontend production build, lint and existing workflow checks passed. Verified
the standalone starter ZIP opens with all six entries and no measurements.
No physical qualification, full release gate or complete v1 is claimed.

## 2026-11-05 — #335 three-chamber arm workbench

The guided arm now covers revision-bound tooling, the structural reference,
frozen specimen plans and CSV observations, reference stiffness fitting, fast
model benchmarks, forward queries, sampled workspaces, inverse positioning,
offline schedules and measured tracking comparisons. Raw data, trial exclusions,
model weights and revision dependencies survive restart. Existing CAD, swimmer
and export paths remain reachable. Start-Softcad.cmd builds and serves the UI
and API together. The local browser opened the new arm, Fabricate and Measure
& control. The initial focused regression run passed 37 tests and the full
frontend check command passed. Production build succeeded with a bundle-size
warning. The numerical pilot completed eleven reference cases and one refined
endpoint check. See docs/V1_SCOPE.md for the three model errors and assumptions.
The physics-informed model had the highest held-out error. #336 tracks the
physical builds and independent evidence. The full default gate is tracked
separately from these focused checks.

## 2026-11-05 — Arm workbench acceptance follow-up

Forward queries now return and plot the assumed centerline, anchored through
the clamp to the fitted tip, with independent lateral and height scales.
Fractional sample counts are refused. The full gate stopped in group 3 when
a controlled os.replace failure in a gate test also affected its own pytest
reporter. The reporter now keeps its own I/O references; running both
failure-injection suites and the arm experiment tests under the actual
reporter passed all 106 tests. The earlier gate remains incomplete.

The next default gate reached group 5 and found two historical beam energy
regressions. The authored bounds introduced in f2bce29 changed the meshed
volume. Running both original bounds functions from 054e4d1^ and using that
mesh with the current solver reproduced the original 1.8555026944595577e-05 J
exactly. The folded case likewise distinguishes 22164.275563732204 J from
22164.275563732208 J for the two summation orders. The test now freezes those
original extents. Both original assertions pass without changing solver
arithmetic, tolerance or expected energy.

## 2026-11-05 — Numerical evidence audit before arm workbench handoff

Ran the remaining default groups serially to identify all failures. Historical
mesh alignment had changed after authored bounds were introduced. Recovered
the original gripper, sponson, near-neutral box, cantilever, finger and bellows
sampling domains for the tests that pin specific measured counterexamples.
Kept current-grid checks against analytic box volume and cell aspect ratio.
The current sponson at a 10 mm station needs 0.58904 g and retains 28.36%
of its initial offset. The numerical magnitude depends on its sampling grid.
Checked ordinary and arm-specific solver paths and kept warning capture on all
three runners. Checked the swimmer trim route with a pair that resolves the
offset and a pair that correctly refuses a numeric answer. The 19 previously
failing/updated cases passed, followed by all 30 swimmer workflow and mesh
extent tests. Full default gate evidence is recorded separately.

A real FEM-to-FEM software recovery exercise generated two training loads and
one reserved load with an effective stiffness of 0.75 times nominal. The
calibration recovered 0.75 from its five candidates. Held-out disagreement
fell from 0.17950 mm to zero on the same mesh and generator. This checks the
implementation and supplies no independent physical evidence.

The full default gate at b82a595 completed all 18 groups: 2,697 passed, one
Windows symlink-privilege skip, zero failures or errors. Evidence is under
.solve-tier/v1-b82a595. Generated a source archive with the numerical pilot
project, unpacked it separately, installed the locked Python dependencies in a
fresh 3.12 environment and built the frontend from npm ci. The installed UI and
health endpoint returned 200, all three saved pilot records loaded and its
revision-bound tooling downloaded successfully. This verifies a fresh
installation on the development machine.

On the desktop app's narrow browser the prediction was originally below the
visible controls. The guided form now uses the workbench's colors and spacing
and scrolls to a completed or reopened result. Ran the production build, lint
and complete frontend check again, then reopened the saved prediction in the
browser and verified the numeric coordinates and centerline. Physical arm
qualification, independent operator acceptance and separate slow/solve tiers
remain outside this default-gate result.

Final handoff for c4627bf: ran the full default gate again on the exact polished
workbench, 18/18 groups, 2,697 passed, one Windows symlink-privilege skip and
zero errors/failures. Evidence: .solve-tier/v1-c4627bf. Restored the app at
127.0.0.1:5173, reopened the numerical pilot and used the actual browser
Simulate button. Its default zero-pressure case converged in 24 iterations
with displayed tip (0.00, 0.00, 89.45) mm and two visible solver warnings.
The source handoff build/softcad-arm-v1-preview.zip includes the pilot and
matching bench, tooling and experiment exports. The independent specimen
and physical release gates remain open under #336.

## 2026-11-20 — warm product UI and landing-page walkthrough

Applied the supplied visual direction to the product with locally bundled Inter,
warm off-white surfaces, charcoal actions and orange accents. Shared CSS tokens
cover the guided arm, swimmer, advanced CAD, fabrication and records panels.
The font's OFL notice ships in the built public assets.

The arm workspace has five direct stage controls, next/back actions, a larger
model view, compact inputs and a displacement legend alongside simulated results.
Fabricate puts tooling settings and the mold/core download first. Project records
are grouped beneath the workspace with their existing project-scoped component
keys. The shared-panel regressions now inspect that records container and retain
their duplicate-key, project switching and mutation checks. Advanced CAD, swimmer,
revision, variant, materials, experiment and export entry points are accessible.

Fixed keyboard slider commits and labeled both slider and numeric inputs. In the
browser, changing arm length from 90 to 90.1 mm with ArrowRight survived reload,
and Undo restored 90 mm. The separate demo project is pneumatic arm 2,
3321b8eeefad. Its 1/0/0 kPa case, zero payload and default gravity converged in
8 iterations on the coarse reference mesh. The displayed tip was
(-0.05, 0.00, 89.45) mm with 0.56 mm peak displacement and two solver warnings.
The actual tooling download passed ZIP integrity checking and contained six STLs,
project/tooling JSON, BOM and assembly instructions. Physical qualification remains
an open v1 acceptance gate.

Verification covered the 1440 x 1000 desktop and 390 x 844 mobile layouts,
keyboard input, persistence, undo, stage navigation, advanced shape controls and
the swimmer flotation setup. Mobile document width matched the 390 px viewport.
The production build, lint and complete frontend regression checks pass. The
existing bundle-size advisory is still emitted by Vite. Production dependency
audit reported zero vulnerabilities after adding Inter.

Created build/ui-demo/softcad-walkthrough.mp4, a 25-second silent draft assembled
from five real product screenshots, with fades between stages. It shows the
computed numerical case and an empty measurement import workflow. The file is
1440 x 1000 at 24 fps, about 0.77 MB, and passed a complete decode check. Screenshot
sources and a mobile check are in the same directory. This is a screenshot
walkthrough; live cursor recording and physical test footage are future demo work.

## 2026-11-20 — emerald cosmetic accents

Added a restrained emerald palette to the brand mark, workspace switch, active
arm stage, viewport header, chamber diagram card and project record disclosures.
The lighter emerald surfaces pair with the existing orange input controls.
Verified the live interface at desktop and narrow widths and built the production
frontend successfully. Screenshot is build/ui-demo/emerald-workspace.jpg.

## 2026-11-20 — emerald studio workspace

Strengthened the product visual design with an emerald model stage, a quieter
10 mm / 50 mm viewing grid, icon-led workflow navigation, larger typography,
softly elevated cream panels and clearer two-row parameter controls. The dark
stage is opt-in for the guided arm; advanced scientific views keep their existing
backgrounds and colour scales. No geometry, solver or persistence behaviour changed.

Production build, lint and the full frontend regression suite pass. Vite still
reports the existing bundle-size advisory. Verified stage navigation, fabrication
and measurement controls, advanced CAD access, and project records. At 390 px,
the document width remains 390 px and workflow steps scroll within their rail.
Desktop preview: build/ui-demo/emerald-studio-workspace.jpg. Preserved the unrelated
untracked sites/ directory and all current project inputs.

## 2026-11-21 — forest and weathered mint reference

Applied the supplied visual reference to the product: near-black forest surfaces,
weathered mint text and controls, subdued green borders, and a mint nominal mesh.
Kept bundled Inter with adjusted heading size, tracking and weight. Cross-section
colours now use theme tokens; warning/error colours remain distinct and scientific
result colour scales are unchanged. No features or project inputs were removed.
Production build and lint pass (existing bundle-size advisory). Visually checked
narrow and desktop guided workspace and advanced CAD. Screenshot:
build/ui-demo/forest-mint-workspace.jpg. Untracked sites/ work preserved.

## 2026-11-22 — slim raven and emerald UI

Applied light (300) Inter Variable typography with regular (400) emphasis,
neutral raven-black backgrounds, and emerald interaction accents. Removed
container borders/shadows, decorative gradients and navigation/report arrow
ornaments. Native input boundaries and keyboard focus outlines stay usable;
scientific colour legends retain their data scales. Existing features remain.
Build, lint and diff whitespace checks pass; existing Vite bundle-size advisory
remains. Visually checked guided and advanced workspaces. Preview:
build/ui-demo/raven-emerald-workspace.jpg. Untracked sites/ preserved.

## 2026-11-22 — luminous sliders and project record library

Restyled project records as spacious borderless disclosure cards with emerald
line icons, consistent descriptions and plus/minus indicators. Narrow desktop
uses two columns; small phones retain one. Shared sliders now show a solid,
value-derived emerald fill and glowing ring handles with hover/focus emphasis.
Native range controls, labels, numeric input and existing commit handlers remain.
No decorative gradients added. Full frontend checks, build, lint and diff checks
pass; Vite retains its existing bundle advisory. Verified record expansion and
slider rendering in the live app. Screenshots: build/ui-demo/emerald-records.jpg
and build/ui-demo/emerald-sliders.jpg. Untracked sites/ preserved.
