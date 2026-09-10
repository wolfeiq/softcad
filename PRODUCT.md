# What softcad is actually supposed to be

> **Status: target architecture, not current state, and not yet a work order.**
>
> This document describes where the product is going. It is not a description of the
> repo as it stands, and nothing here should be built from until it has been reconciled
> against what already ships — `ROADMAP.md` for capability, `instructions_mary.md` for the
> active build order. Several commitments below contradict the current codebase directly;
> the known collisions are listed at the end. Do not start ripping out working subsystems
> on the strength of this file alone.

Three architectural commitments come first, because everything else depends on them and
none can be added later.

**Differentiable by default.** You want general inverse geometry and topology optimization,
so gradients must flow from design parameter through geometry, meshing, physics, to
objective. Meshing isn't differentiable, so geometry is implicit on a fixed background grid
with density interpolation — nothing ever remeshes. This is also why SOFA can't be your core
solver.

**Tier-1 licenses only.** Your constraint rules out SOFA (LGPL), CalculiX, OpenFOAM, Gmsh
(GPL), preCICE (LGPL), OpenCASCADE (LGPL), CGAL (GPL), TetGen and SoftRobots.Inverse (AGPL).
Everything below is MIT, BSD, Apache 2.0 or MPL2. Convenient, since the differentiability
decision already cost you SOFA.

**Surrogate infrastructure from the start.** Real-time interaction and fast swimming thrust
both need trained surrogates. That means offline data generation is a permanent part of the
system, not a bolt-on.

---

## The stack

| Role | Tool | License |
|---|---|---|
| Implicit geometry, mesh ops | `libigl` | MPL2 |
| Volumetric SDF grids | `OpenVDB` | MPL2 |
| Robust booleans | `Manifold` | Apache 2.0 |
| Tet meshing | `fTetWild` | MPL2 |
| Differentiable physics kernel | `Taichi` or `NVIDIA Warp` | Apache 2.0 / BSD-3 |
| Autodiff and surrogates | `JAX` or `PyTorch` | Apache 2.0 / BSD-3 |
| Validation-grade FEM, hyperelastic + viscoelastic + damage + SMA | `FEBio` | MIT |
| Parallel fluid, immersed FSI | `MFEM` | BSD |
| SPH fluid and FSI | `SPHinXsys` | Apache 2.0 |
| Granular DEM, multibody | `Project Chrono` | BSD-3 |
| Cosserat rods | `PyElastica` | MIT |
| Policy training export | `MuJoCo` | Apache 2.0 |
| Multi-objective optimization | `pymoo` | Apache 2.0 |
| Numerics | `SciPy`, `NumPy` | BSD |
| Rendering | `three.js` / `VTK` | MIT / BSD |

Two honest gaps: **STEP export has no clean permissive library** — everything routes through
OpenCASCADE (LGPL). Either accept Tier 2 for that one export path, or ship mesh formats
only. And **circuit simulation** (`ngspice`) has mixed BSD/GPL components; skip electronics
simulation or isolate it.

I couldn't re-verify these licenses — search was failing. Check each LICENSE file before
committing.

---

## Stage 1 · Describe

Turns intent into a typed, editable parametric model.

- Target shape input: curve, sketch, text description, or uploaded mesh
- Morphology class: finger, gripper, arm, crawler, swimmer, burrower
- Performance targets: reach, curvature, payload, tip force, operating pressure, cycle count, speed
- Environment spec: air, submerged with depth and fluid type, granular substrate, confined space
- Tether presence and length
- Fabrication route selected up front, since it constrains everything downstream
- Emits a parametric model, never a dead-end wizard output

All build. Nothing exists to wrap.

---

## Stage 2 · Soft body

Geometry and material, authored in the frame that matters.

- Feature-based authoring — sketch, extrude, revolve, shell, fillet, pattern — compiling to implicit SDF underneath
- Fixed background grid with density interpolation, so the chain stays differentiable
- Author in the actuated frame; solve rest shape backwards
- Material as a spatial field: graded stiffness, multi-durometer, lattice infill
- Full parametric history with rollback and branching
- Live mass, volume, density and material-cost readout

**Material system** — the moat:
- Hyperelastic constants fit to data running to failure, so the model holds past 300% strain rather than drifting
- Prony series for viscoelasticity
- Mullins damage parameters
- Strain at break, with distribution
- Friction coefficients per material-surface pair
- Water permeation rate
- Thermal expansion, conductivity, and cure kinetics where measured
- Batch variance carried as a distribution throughout
- Add-your-own-batch pipeline with documented cheap test protocol
- Parameter identifiability reporting, since multiple Ogden fits match equally well at high strain

Wrap `OpenVDB`, `libigl`, `Manifold`. Fitting leans on `SciPy` and `FEBio`. Everything else
is build.

---

## Stage 3 · Internals

Rigid and non-structural elements inside the soft body.

- Typed rigid inclusions: endcaps, PCBs, barbs, magnets, stiffeners, ballast
- Automatic interlock generation — through-holes, undercuts, keying surfaces
- Interface strain readout at every soft-rigid boundary under actuation
- Delamination risk flagging at stress concentrations
- Insert-cast flag propagating to mold split and pour sequence
- Embedded sensors as typed features with routing and strain limits
- Sensor response modeling: strain from FEM mapped through calibration curves, with piezoresistive nonlinearity and hysteresis
- Wire and tube egress with strain relief
- Seal and gland placement for submerged use
- Buoyancy elements, with center-of-buoyancy versus center-of-mass and righting-moment readout
- Sealed unpressurized cavity flagging, since those collapse at depth

Interface strain wraps `FEBio`. Everything else is build. No prior art anywhere in this
stage.

---

## Stage 4 · Actuation

- Chambers with manifold topology — which cavities share a supply
- Tendon paths with anchors, routing constraints, friction
- Fiber reinforcement with winding-angle field
- Electrodes for DEA, wires for SMA, magnetic domains — describable regardless of backend coverage
- Clearance and minimum-wall rules enforced in the **deformed** state
- Automatic negative geometry matched to fabrication route
- Multi-chamber sequencing and antagonistic pairs
- Gait parameterization for crawling, swimming, burrowing

**Chamber fluid dynamics** — the cheapest high-value item on the list:
- Chamber volume from the deformed FEM
- Orifice flow through valves via the isentropic nozzle equation
- Tube resistance via Darcy-Weisbach
- Gas compressibility
- Coupled to the structural solver per timestep
- Outputs inflation timing, flow-rate requirements, valve sizing, tubing losses, response bandwidth

Chamber and tendon constraint physics: build into your own kernel, since SOFA is off the
table. Fluid dynamics: build, textbook, weeks.

---

## Stage 5 · Simulate

Fidelity tiers off one model.

**Tier 0 — surrogate, milliseconds.** Neural surrogate trained across the parameter space.
This is what makes the tool feel interactive. Ships with a validity envelope indicator,
because surrogates generalize poorly outside their training range.

**Tier 1 — differentiable FEM, seconds.** Your own `Taichi`/`Warp` kernel. Fast,
approximate, and the thing gradients flow through. Reduced fidelity, full differentiability.

**Tier 2 — validation FEM, minutes.** `FEBio`. Hyperelastic, viscoelastic, damage, SMA
constitutive models, thermomechanical coupling.

**Tier 3 — coupled multiphysics, hours.** FSI, granular, full thermal.

**Environments and coupling:**
- Free space, gravity with arbitrary orientation, contact plane, payload, confined gap
- Frictional contact against rigid obstacles, plus self-contact, with measured friction coefficients
- Submerged, drag-only tier: added mass plus quadratic drag, no CFD
- Submerged, full two-way FSI: `SPHinXsys` or `FEBio`+`MFEM`
- Reynolds regime estimator that tells the user whether the cheap tier is even valid
- Swimming thrust: Lighthill elongated body theory for closed-form estimates, neural operator surrogate trained on offline FSI runs for speed, full FSI for validation
- Wake and vortex visualization
- Currents and flow disturbance as scenarios
- Granular: resistive force theory for the fast tier, `Project Chrono` DEM for accuracy
- Thermal: `FEBio` coupled thermomechanical for expansion and SMA heating; cure kinetics via Kamal-Sourour if you gather DSC data
- Real-time interaction with a fixed design via precomputed reduced basis
- Parameter sweeps, variant comparison, batch runs

Wrap `FEBio`, `MFEM`, `SPHinXsys`, `Chrono`, `PyElastica`, `MuJoCo`. Build the tiering,
scenario library, surrogate training pipeline, RFT model, Lighthill model, regime estimator.

---

## Interaction model — what you can touch, and what you can only watch

Yes to all three, but they live in different tiers, and the tier you can touch is not the
tier you can trust.

**Squeezing it yourself — yes, and this is the most proven capability on the list.**
Real-time interactive FEM on soft bodies is what SOFA was built for; surgical simulators
have let people poke and deform tissue in real time for twenty years. Your Taichi/Warp
kernel on a GPU does the same thing. You grab a point, drag it, the body responds at 30–60
fps for a reasonable mesh. Drop in an obstacle and push the actuator through it. Place two
boards and close the gap until it jams.

**Watching it submerge — partly.** Buoyancy, hydrostatic loading, drag deflection and the
free surface all render fine in the fast tier, interactively. What you cannot do
interactively is see the *water* — wake, vortices, flow separation. That's FSI, it takes
hours, and it comes back as a movie you scrub. There's no version where you interactively
swim something and watch a real wake form.

**Speed — and this is where there's a genuine trap.** Two different things get called speed:

*Playback speed* is a scrubber. Trivial, no physics involved.

*Actuation rate* is a physical parameter, not a display setting. Silicone is viscoelastic —
inflate fast and it behaves stiffer than inflating slow. Same geometry, same final pressure,
different shape on the way there. So if you want a rate slider that means anything, you need
dynamic viscoelastic simulation with the Prony series active, not quasi-static.

Most soft robot FEM is quasi-static, where rate literally doesn't exist in the model.
Shipping a speed slider on a quasi-static solve would be a lie the interface tells. Either
run dynamic, or don't offer the control.

**What's interactive versus playback**

Interactive: chamber pressure, tendon tension, depth, gravity orientation, obstacle
position, poking and squeezing, gait parameters, actuation rate if you're running dynamic.

Playback only: full-fidelity stress fields, wake and vortices, granular flow, anything from
the FEBio or FSI tiers.

**The thing that needs designing carefully**

The interactive view and the accurate view will disagree, sometimes badly — this is the
SPADA gap showing up in your UI. You squeeze something interactively, it looks fine, then
the validation run says the wall thins to 0.2 mm and it bursts.

So the interactive viewport needs a persistent fidelity indicator and a "run accurate"
action that shows the delta rather than silently replacing the picture. Otherwise you've
built exactly the false-confidence failure mode — a tool that feels responsive and
authoritative while being approximate.

Handled well, the interactive tier is for exploration and the accurate tier is for
decisions, and the interface makes that distinction impossible to miss.

---

## Stage 6 · Validate

Nearly all build. This is where the product lives.

- Burst margin against measured strain at break, as a distribution with safety factor — never a point number
- Depth-adjusted burst under hydrostatic load
- Collapse pressure for sealed unpressurized cavities
- Minimum wall thickness in the deformed state
- Self-collision in the actuated pose
- Tendon binding and friction losses at working curvature
- Interface strain criterion at every rigid inclusion
- Delamination risk scoring
- Cycle-life estimate with Mullins and progressive damage — crude at launch, improving with ingested data
- Fatigue hotspot localization
- Creep and permanent set under sustained load
- Water permeation over mission duration
- Leak-path and bond-line checks
- Thermal limits for SMA and electronics
- Validity envelope warnings when a surrogate is queried outside its training range
- Pass/fail report tied to a named material batch, exportable

Stress fields, damage models and self-collision wrap `FEBio` and your kernel. Every
criterion is build — none exist.

---

## Stage 7 · Inverse design and optimization

The reason the kernel is differentiable.

- General inverse geometry: target behavior in, geometry out, gradients through the whole chain
- Topology optimization for pressure-driven and tendon-driven actuators, using published nonlinear formulations
- Simultaneous shape and topology optimization
- Multi-objective search with Pareto fronts and sensitivity analysis
- **Fabrication constraints inside the objective**, so the optimizer can't return something that won't demold — this is what the papers don't do
- Material distribution optimization for graded stiffness
- Actuator placement optimization
- Gait optimization for swimming, crawling, burrowing
- Hyperelastic parameter calibration against measured data

Wrap `pymoo` and `JAX`. The differentiable chain and the fabrication constraints are build.

---

## Stage 8 · Control

- Reduced-order model auto-fit from the validated FEM
- Inverse kinematics — build your own, since SoftRobots.Inverse is AGPL plus a live patent
- Frictional contact in the inverse formulation is an open research problem; ship frictionless and say so
- Open-loop pressure lookup tables generated from sim
- Workspace and reachability maps
- Buoyancy-compensated tables for submerged operation
- Gait controllers for locomotion modes
- Export to MJCF for RL, and to your own format for model-based control
- Controller regenerates on geometry change rather than silently invalidating

Wrap `MuJoCo` for export. Everything else build.

---

## Stage 9 · Fabricate

- Fabrication route selection driving everything upstream
- Mold set generation: parting surfaces, cavity, alignment pins, screw bosses
- Typed core assignment — soluble PVA, wax, pullable rigid — per cavity. No prior art. Second moat.
- Vents at cavity high points, sprue sizing, draft where affordable
- Pour sequence and bond layers for multi-durometer parts
- Insert placement and fixturing for rigid components
- Seal and gland geometry at every egress
- Potting and encapsulation callouts
- Print-ready mold STLs, plus part STL for printed routes
- Material volume calculation and BOM
- Step-by-step assembly sheet with cure times
- Demoldability check against the deformed geometry
- Full regeneration when the part changes

Booleans and offsets wrap `libigl`, `Manifold`, `OpenVDB`. Parting surfaces reimplemented
from the Metamolds and CoreCavity papers — read them, don't copy the code, since research
artifacts often carry no license at all. Everything else build.

---

## Cross-cutting

- Version history, branching, diffing designs
- Measurement ingest after every build: predicted versus actual, burst pressure, failure cycle count, observed shape
- That data refits material models, retrains surrogates, and tightens validation distributions
- Offline data generation infrastructure for surrogate training — permanent, not a one-off
- Export: STL, OBJ, mesh formats freely. STEP requires OpenCASCADE (LGPL) or gets dropped.
- Import: mesh formats. Parametric CAD import arrives as dead geometry.
- Scripting API for users who want to script the model directly

---

## What still won't work, even now

Faster and broader math doesn't make predictions truer. Bubbles still dominate burst. Wake
recapture still dominates swimming. Packing history still dominates burrowing. Batch
variance is still real.

Every item above widens coverage or cuts latency. Accuracy only improves through the
measurement loop — which is why that loop is the only thing on this list that compounds, and
the only reason a competitor with the same stack can't catch you.

---

# Known collisions with the current codebase

Recorded here so this document can be acted on deliberately rather than by surprise. Written
against the repo at `baf5bf5`. None of these are resolved.

**1. TetGen is a hard dependency and the licence rule forbids it.** `pyproject.toml:21` lists
`tetgen`, and `softcad/sim/tier2.py:473` imports it. It is the entire meshing basis of
`conforming_tetmesh` → `solve_accurate` — that is, of Tier 2, the tier the tool currently
tells users to trust for a real number. Replacing it with `fTetWild` is a real project, and
every Tier 2 accuracy figure in `ROADMAP.md` and `report.TIER_ENVELOPES` was measured on
TetGen meshes and would need re-measuring. This is the largest single collision.

**2. "Nothing ever remeshes" contradicts Tier 2 by construction.** Tier 1 (`sim/xpbd.py`)
already works on a fixed background grid and is close to what Stage 2 describes. Tier 2 is
conforming-mesh-based and is not. The differentiability commitment therefore does not merely
add a tier — it reclassifies the existing accurate tier as the thing to be replaced by
FEBio.

**3. The existing solver kernels are JAX, not Taichi/Warp.** `sim/xpbd_jax.py`, `sim/tier2.py`
and `sim/p2.py` are all JAX. The stack table lists JAX for autodiff and surrogates but names
Taichi or Warp for the physics kernel. Either is defensible; the point is that choosing
Taichi/Warp discards working, validated code, and `sim/adjoint.py` already establishes that
the energy is differentiable and the solution map is not — which is the same problem this
document proposes to solve by construction.

**4. Roughly a dozen shipped capabilities are absent from the stage list.** Rod mode, mirror
de-biasing, the curvature gate collection, the convergence study, the pneumatic network
model, grayscale-DLP volume export, USD export and the whole `report.py` trust layer all
exist and appear nowhere above. That is not necessarily wrong — a target architecture may
legitimately drop things — but it should be a decision rather than an omission.

**5. Interactive means seconds here, not 30-60 fps.** Tier 1 is a JAX/XLA kernel and
`README.md` already records the shortfall: "still seconds rather than the milliseconds the
architecture sketch hoped for -- the colored projection serializes into many small kernels,
so the remaining win is a better coloring or a GPU, not a different algorithm." Grabbing and
dragging a point is not currently possible at any frame rate, and `ws.py` treats solve as
request/response precisely because it takes seconds rather than the ~16 ms a drag frame
allows. Poking and squeezing needs the Taichi/Warp-on-GPU move, not a tuning pass.

**6. The rate-slider trap already exists in the shipped UI.** `sim/animate.py` offers a
`dynamic` mode with a `damping` parameter, and its own docstring says frames "are *not*
equilibria and the settling time depends on the damping chosen, so read it for character,
not for numbers." That is the lie this section warns against, already on screen: a
time-domain control whose timing is set by a numerical constant rather than by the material.
There is no viscoelasticity anywhere in the codebase -- zero hits for Prony, viscoelastic or
Mullins -- so no rate control can mean anything physical until that lands.

**7. The fidelity indicator is half-built and the delta view is not built.** Phase B added a
persistent `TIER_ENVELOPES` strip and the quality selector names its tier, so "which tier am
I looking at" is answered. "Run accurate and show me the delta" is not: `store.ts` replaces
the solve result outright, so an accurate run overwrites the approximate picture rather than
diffing against it. That is the specific mechanism this section asks for, and it is the
cheapest item in it.

**8. The licence list is unverified.** The document says so directly. `tetgen`'s Python
wrapper and TetGen itself are separately licensed and worth checking before treating item 1
as settled.
