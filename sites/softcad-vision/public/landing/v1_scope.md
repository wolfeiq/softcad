# Softcad v1: one complete robot engineering workflow

Scope decision recorded 2026-11-05 from the user-approved conversation. This is
a delivery target, not a statement of implemented or validated capability.

## Product outcome

Deliver **describe → model → add internals → actuate → simulate → validate →
optimize → control → fabricate → measure and improve** for one supported robot
family. The flagship case is a single-segment soft arm with three independently
pressurized chambers, a rigid base and a defined tip payload/attachment.
The engineering task is to reach specified positions under specified payloads,
compare design variants, manufacture the arm, and improve predictions using
measurements of the physical prototype.

Initial acceptance covers slow deformation and positioning under gravity.
An active gripper, additional segments, arbitrary contact, fast dynamics and
swimming are later extensions unless separately qualified. Custom geometry
authoring remains available; supported predictions require explicit applicability.
Choose and document one reproducible material and construction/reinforcement
recipe before generating the reference dataset.

This decision supersedes swimmers as the first release use case. Swimming and
all other original requirements remain in the full completion plan. Preserve
existing editors, solvers, analyses, exports and scripting access.

## What each stage must deliver

| Stage | v1 user outcome and acceptance evidence |
| --- | --- |
| Describe | Save/edit requirements for target positions, dimensions, pressure limits, mounting and payload, with units. |
| Model | Create the arm from an editable template; parameter changes, variants, undo and reload preserve geometry and identity. |
| Add internals | Author three distinct chambers and their channels, material regions, supported reinforcement and rigid interfaces; detect broken assignments after edits. |
| Actuate | Address each chamber independently with pressure inputs and slow schedules. Record commanded versus measured pressure and the assumed pressure-source model. |
| Simulate | Produce inspectable shape, tip-position and workspace predictions using a reference physics model and a qualified PINN within declared bounds. Retain convergence and applicability information. |
| Validate | Compare with numerical references and independent physical measurements; report errors by condition and separate calibration data from acceptance data. |
| Optimize | Improve a specified reach/positioning objective over bounded geometry or pressure variables while enforcing supported manufacturing constraints. Check optimized candidates with an independent reference solve and physical acceptance cases. |
| Control | Generate and export a bounded pressure-to-position map or inverse positioning controller for the supported arm. Verify tracking on the prototype; record pressure limits, controller/model versions and measured errors. |
| Fabricate | Generate revision-bound molds/cores, alignment features, quantities/BOM and assembly/test instructions. Build the documented reference arm and record discrepancies. |
| Measure and improve | Import pressure and position/shape measurements linked to specimen, material batch, fixture, payload and revision; refit/retrain as needed, retain previous models and reassess on independent experiments. |

## PINN role and qualification

Use a physics-informed neural network as the intended fast prediction layer
for interactive exploration, bounded optimization and positioning control.
Keep the reference physics solver: it supplies comparisons, numerical checks
and supported fallback calculations. A PINN does not replace geometry,
fabrication planning, experimental validation or the reference mechanics.

Select a rod or volumetric formulation based on the observables and physical
construction. The current rod implementation must not be assumed to support
general three-dimensional bending, chamber expansion or reinforcement without
verification. A centerline surrogate cannot certify local wall stress or failure.

Before production integration, benchmark the PINN against the reference model,
a reduced physics model and a comparable data-only surrogate. Record training
cost, inference hardware/latency, prediction errors, physics/boundary residuals
and derivative checks where gradients drive optimization or control. Separate
solver approximation error from disagreement with physical measurements.

Freeze acceptance tolerances and the pressure, payload, material and geometry
envelope before fitting. Reserve complete experimental conditions/trajectories
and independent prototypes for evaluation; avoid random-frame leakage. Record
measurement uncertainty and repeatability. Low training loss is not acceptance.

Start with one geometry. Generalization to geometry variants is a separate
gate requiring held-out designs. Until it passes, design changes invalidate or
require rebuilding the learned model. Do not silently reuse a network for a
different geometry, construction, material or operating range. Outside supported
bounds, clearly refuse the fast prediction or route to an applicable reference
calculation, which still needs its own qualification.

If the PINN misses agreed accuracy, robustness or performance requirements,
record the result and reconsider the model strategy explicitly. Do not mark
the approved PINN requirement complete merely because another method runs.

## Execution order and release gate

**Implementation checkpoint — #333.** Use **+ New three-chamber arm**, or choose
**arm** in Describe. Edit the dimensions in the arm feature, then the three
pressures and tip payload in ArmSetup. The starter uses closed, unported bores
and a datasheet material. The clamp and gravity direction are fixed; the
payload is a distributed tip weight, not a modeled rigid attachment. Solvers
resolve each pressure onto a separate closed cavity of the actual mesh or
refuse the solve. A resolved mesh is not a calibrated pressure–shape model.
Channels, reinforcement, fixtures, independent measurements, PINN and control
remain open; the other project workflows remain available.

**Bench handoff — #334.** The ArmSetup editor reports the rest-area-weighted
distal-face center from a current structural solve, or explains why its mesh
does not support that observable. Download the bench packet before or after a
solve for the exact source, pressure case, current prediction if available,
blank specimen/measurement sheets, and [new-specimen protocol](../softcad/protocols/new_arm_specimen.md).
Cold restart or design edits require a new solve to include a prediction. The
case file records convergence and mesh limitations. There is no experimental
dataset, calibrated model or tested pressure rating in this packet.

**Workbench and numerical pilot — #335.** The guided arm workspace has geometry,
load, simulation, fabrication and experiment panels. The nominal construction
is a straight, unreinforced, two-pour bonded arm. Tooling includes a keyed
three-core carrier, ported-cap mold, two locating jaws and nominal arm STL.
The structural calculation idealizes the ports as sealed pressure surfaces
and the fixture as a fixed base. Actual adhesion, leaks, fit and compliance
require a build. The software checks mesh closure and export geometry.

The experiment archive saves frozen plans, raw measurements, trial exclusions,
fitted parameters, held-out errors, sampled workspaces, schedules and tracking
comparisons. Reference fitting searches five effective stiffness scales using
only calibration specimens. The fast model uses a clamped beam equilibrium
residual and 12 fixed tanh units. Its validity is restricted to one geometry,
material and construction and the convex hull of observed pressure/payload
combinations. The exported ramp assumes settled states at each sample.

The default 90 mm arm pilot used 0–1 kPa per chamber, gravity and zero tip
payload. Eight coarse-mesh cases supplied training and three interior cases
were reserved for evaluation. RMS tip discrepancy against those three cases
was 0.28034 mm for the physics-informed network, 0.06250 mm for the data-only
network and 0.15103 mm for the beam. The refined structural calculation at
one optimized endpoint differed from the fast prediction by 0.01739 mm.
The PINN performed worst on the reserved cases. Keep it experimental, require
comparison with both baselines, and collect independent conditions before
choosing a production fast model. Solver warnings are retained per case.
Reproduce with `python -m scripts.arm_pilot build/arm-pilot` from the repository
environment with the dev extra. Physical accuracy, controller tracking,
tooling fit, repeatability and hands-on setup time await independent trials.

The user-facing chain is iterative. Fabrication and measurement start early
to establish the reference model and dataset; they cannot wait until after
optimization and control. Develop in this order:

1. Audit reusable implementation, define the physical specimen/test protocol,
   freeze acceptance metrics and close blocking numerical correctness issues.
2. Complete arm authoring, independent chambers, project persistence and the
   reference model; generate the first fabrication package and collect data.
3. Calibrate and validate the reference model; run the bounded PINN benchmark.
4. Integrate the qualified fast model, design comparisons, optimization and
   positioning control with visible limitations and revision protection.
5. Demonstrate a design change, new fabrication, measurement and model update;
   validate installation, recovery, exports and handoff to an external engineer.

The benchmark must measure hands-on setup/repair effort as well as prediction
quality. Easier use than SOFA/Cushion remains an unproven product objective.
Physical prototypes, pressure hardware, measurement equipment and independent
evaluation data are external dependencies to track, not evidence to fabricate.

This v1 crosses scoped portions of P0–P5 and P7–P9. It does not require P6 or
close the full-product P9 gate. Preserve the existing readiness ledgers and
queue; link implementation tasks to this scope without introducing a second
bug queue. No readiness row is promoted by this planning decision.
