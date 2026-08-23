# Roadmap: what an engineer still can't do with this

The tool models soft parts, assigns real materials, and ranks them under load.
It cannot yet answer the question most soft-robotics work exists to answer:
**does this gripper pick the thing up?**

Everything below is ordered by that gap, not by how interesting it is to build.

## Capability envelope today

Being precise about this matters more than the feature list, because the
failure mode of a soft-body solver is a smooth, plausible, confidently wrong
number — not a crash.

| | works | measured limit |
|---|---|---|
| Geometry | SDF/F-Rep feature tree, CSG, smooth blends, domain warps | no explicit B-rep; no fillets on demand |
| Materials | 10 presets with datasheet moduli, Voigt/Reuss blending, graded fields | no fitting from your own test data |
| Tier 1 (XPBD) | fast ranking of silicones | ν capped 0.45; E ≲ 1 MPa; 0.36–0.56× closed form |
| Tier 2 (hyperelastic) | Yeoh / Mooney-Rivlin / Neo-Hookean static equilibrium | 0.71–0.75× closed form; linear tets shear-lock |
| Rods | Cosserat, matches analytic cantilever | 1-D only |
| Ranking accuracy | 0.82–0.98 vs exact 1/E in bending | degrades to 0.73–0.94 under pressure |
| Loads | force, gravity, internal pressure | **no contact, no self-collision** |
| Pneumatics | pressure as a boundary condition | no flow, no fill time, no source model |
| Output | STL, multi-material voxels, two-part molds, animation | no engineering report |

**The single largest hole is contact.** Fingers pass through each other and
through the object. Grip force, payload, contact patch, and whether the part
touches itself when it curls are all unanswerable, and those are the specs a
gripper is actually designed to.

## Questions that would change this order

I am proceeding on the stated assumption for each rather than blocking. If an
assumption is wrong, say so and the order changes.

1. **What are you building?** Gripper, wearable, locomotion, haptics?
   *Assuming: a pneumatic gripper.* This is what drives contact to the top.
2. **Fabrication route?** Cast silicone in printed molds, or direct
   multi-material print?
   *Assuming: cast silicone* — molds already exist and grading is secondary.
3. **Do you have measured material data**, or are datasheet moduli enough?
   *Assuming: datasheets for now*, so material fitting is Phase 2 not Phase 1.
4. **What decision must the tool make?** Choose a material, size a chamber,
   or predict grip force?
   *Assuming: all three, in that order of maturity.*
5. **Accuracy bar: ranking (±20%) or certification (±5%)?**
   *Assuming: ranking now, certification later* — which is why P2 elements sit
   in Phase 2 rather than Phase 1.

## Phase 1 — answer the gripper question

**1.1 Pneumatic curl on Tier 2** *(in progress)*
Tier 1 cannot resolve a 2.5 mm chamber wall on a 2.6 mm grid, so PneuNet curl
is currently below the noise floor. Tier 2's conforming mesh should resolve
it. Verified by invariance, since there is no closed form: symmetric section
must not curl, and flipping the strain-limiting layer must flip the curl.

**1.2 Contact and self-collision**
The big one. Signed-distance geometry makes rigid-obstacle contact unusually
tractable — the object *is* an SDF, so penetration depth and contact normal
are a field evaluation rather than a mesh query. Start with a rigid obstacle
as a non-penetration constraint in XPBD, then self-contact between fingers.

**1.3 Blocked force and payload**
Two numbers a gripper is specced by. Blocked force: constrain the tip and
report the reaction at pressure. Payload: close on an object and integrate
the contact tractions against friction. Both fall out of 1.2.

**1.4 Grip envelope**
Sweep pressure, record tip trajectory. Answers "what sizes can this hold" and
is the actuator equivalent of a robot arm's reachable workspace.

## Phase 2 — make the numbers certifiable

**2.1 Quadratic (P2) tetrahedra**
The known reason both tiers under-predict. Linear tets shear-lock in bending,
which is why Tier 2 reaches 0.72× rather than 1.0×. This is the single change
that moves the tool from ranking to certification.

**2.2 Mesh convergence study**
Refine until the answer stops moving, and report that rather than asserting
accuracy. Should become a standing test, not a one-off.

**2.3 Material model fitting**
Load a uniaxial test curve, fit Yeoh/Ogden coefficients, report the fit
residual. Datasheet moduli describe silicone at small strain; these parts run
at 100%+ strain where the curve shape dominates.

**2.4 Explain the substep-dependent equilibrium**
XPBD's `α/dt²` is meant to make the converged answer timestep-independent. It
isn't: 8% spread at ν=0.45, 4× at ν=0.499. Currently mitigated, not
understood, and an unexplained solver behaviour is a standing liability.

## Phase 3 — make it a design loop

**3.1 Parameter sweeps** — vary wall thickness or chamber count, plot the
response. The actual design activity.
**3.2 Inverse design** — "find the wall thickness giving 90° curl at 40 kPa".
Tier 2 is differentiable via JAX, so gradient-based search is available rather
than brute force.
**3.3 Stress concentration and fatigue** — silicone actuators fail at membrane
folds. Report peak strain and where.
**3.4 Pneumatic system model** — flow through tubing sets actuation speed far
more than material does. Pressure source, resistance, fill time.

## Phase 4 — make it deliverable

**4.1 Engineering report** — geometry, material, loads, results, *and the
stated accuracy envelope*, exportable.
**4.2 Cure shrinkage and mold compensation.**
**4.3 Fabrication checks** — draft, undercuts (partly done), minimum wall vs
process capability.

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
