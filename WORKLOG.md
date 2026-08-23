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
