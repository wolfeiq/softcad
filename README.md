# softcad — a general-purpose CAD tool for soft robotics

Status: **M0–M5 implemented; swimmer flotation workflow available.** The kernel, feature tree, meshing/export pipeline, FastAPI backend, React/Three.js editor, material fields, solver tiers, rod mode, and fabrication tools have 2890 collected tests (2691 default, 199 marked `slow`/`solve`). Collection is not a passing release gate or a guarantee of physical accuracy; use each result's qualification and measured fidelity envelope. Current validation and remaining release checks are recorded in `WORKLOG.md`.

Two things named in the architecture below are **not built**, and are listed here so the status line above is not read as covering them:

- **2D sketch constraint solving.** `softcad/sketch/constraints.py` is a stub whose `ConstraintSolver` raises `NotImplementedError`. Sketches take literal coordinate loops (`Sketch.rectangle`/`circle`/`polygon`).
- **Dual contouring.** `softcad/mesh/dual_contour.py` is a stub whose `dual_contour` raises `NotImplementedError`. The interactive preview is marching cubes throughout.

Both are re-exported from their packages, so `sc.mesh.dual_contour(...)` exists and raises rather than being absent.

Known limits, stated plainly:

- Tier 1 and linear Tier 2 shear-lock in bending and under-predict deflection. **Quadratic Tier 2 (P2) is available**, with higher computational cost. Accurate solves explicitly refuse obstacle/self-contact, which is implemented only in Tier 1; switching tiers never silently discards those conditions.
- **Tier-2 cost scales with material stiffness contrast.** Newton-CG's iteration count follows the system's condition number, so a part grading rigid PLA into soft silicone — a ~10⁴ ratio — takes far longer than a uniform one. Uniform parts solve in a minute or two; strongly graded ones can take much longer, which is why the interactive path caps iterations and reports non-convergence rather than hanging.
- The material presets are **literature values, not your batch**, and the grayscale-DLP path deliberately refuses to run without your printer's own measured calibration.

Treat the numbers as good for comparing designs, and validate against a physical sample before trusting one.

## Running it

**Try the three-chamber arm on Windows.** Install uv and Node.js with npm,
then run `Start-Softcad.cmd` from this checkout. Open
[the local workbench](http://127.0.0.1:5173/) once the server starts.
For subsequent launches with the same dependencies and built interface,
run `.venv\Scripts\python.exe -m softcad`. The same server hosts the editor,
project API and WebSocket. Projects are saved under `projects/`.

Choose **+ New three-chamber arm**. Set the dimensions in **Geometry**, then
open **Pressure & payload** and change one chamber pressure. In **Simulate**,
run the coarse hyperelastic reference and inspect the tip and solver warnings.
To try inverse positioning, open **Measure & control → Try positioning before
building a specimen**. Generate the reference cases, enter a target near the
predicted tip, then export a schedule and check the endpoint on the refined mesh.
The fast models are experimental. For a real specimen, **Fabricate** exports
the molds, cores, fixture, BOM, assembly instructions and a bench protocol.
Freeze the lab's limits and reserve independent specimens before collecting data.
See the [arm acceptance record](docs/V1_SCOPE.md) for measured benchmark results.
Swimmer projects and the full **Advanced CAD** workspace are also available.

For the two-server development setup:

```bash
# backend (kernel + solve + export; owns all physics)
uv sync --all-extras             # from uv.lock: the versions CI tests against
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m uvicorn softcad.api.app:app --reload --port 8000

# frontend (in a second terminal)
cd frontend && npm install && npm run dev   # http://localhost:5173
cd frontend && npm run check               # tier, project lifecycle, API routing and swimmer controls
cd frontend && npm run build               # tsc -b + production bundle

# tests + the M0 scripted demo
python scripts/default_gate.py --plan        # collection only; freeze default-tier manifest
python scripts/default_gate.py --run         # serial groups; resume only matching inputs
python examples/gripper_finger.py            # writes a watertight gripper_finger.stl
```

Stop the backend and other Python workers before running numerical tests. The
default runner refuses competing Python processes, pins numerical thread counts
to one, and reports skipped/expected-failure outcomes separately. See
[default-gate usage and recovery](docs/DEFAULT_GATE.md). This default tier does
not replace the frontend checks, gripper demo or separate slow/solve validation.

`uv sync` installs the pinned set in `uv.lock`. `uv pip install -e ".[dev]"`
still works and resolves fresh instead, which is useful for checking whether a
newer dependency breaks anything — but it is not what CI runs, so a green
result there says less.

Every `python` above assumes the venv is active. The activate line differs by
platform and the rest do not, which is why the interpreter is not spelled as a
path — `.venv/Scripts/python.exe` is Windows-only and used to be written into
every command here.

## Context

The [completion plan](docs/COMPLETION_PLAN.md) maps the whole product to repair priorities, implementation milestones, dependencies and acceptance checks. The [readiness ledger](docs/readiness/README.md) records what each requirement still needs; the full tool is not yet complete.

### Start a swimmer flotation study

The app opens in a guided workspace:

1. **Model:** choose **+ New swimmer** to create a separate project, then edit the hull, air pocket and material. Press Enter or leave a dimension field to apply it. An empty installation starts with this model automatically.
2. **Check flotation:** keep **Will it float?** selected for a first check, choose water and sealed/flooded air pockets, then press **Check flotation**.
3. **Results:** read the signed draft/freeboard estimates and sampling limits. The **Small-angle stability** section separates signed GM, numerical model qualification and physical capsize validation. Open the explanation or all measurements for detail, or export the report. The cavity-bearing starter hull currently has an unverified sampled GM estimate; a positive value alone does not establish capsize resistance.

**All tools / Advanced CAD** keeps the full editor available. Its groups contain shapes, soft-robot primitives, materials, loads, structural solves, animation, comparisons and view controls. Select a feature under **Features**, then use **Edit selected feature** to reach its parameters and fabrication exports, including sampled wall checks and percentage-shrinkage STL export. The other tabs expose flotation, analyses and sweeps, rod analysis and Describe. Rod mode is for straight slender bodies with a support and force/gravity; it does not support twist, pressure or contact. Advanced panel settings survive tab and workspace changes. **How to use** explains the guided workflow and viewport controls appear below the model.

The hull, sealed cavity, tail and silicone assignment remain ordinary editable features; selecting **swimmer** in Describe creates the same starter. Guided dimension editing applies only to the recognised starter layout; custom feature graphs remain editable through Advanced CAD.

**Make a centered shell:** In **All tools / Advanced CAD → Shape tools**, choose a **Shell input feature**, enter its nominal thickness in millimetres and press **+ Add centered shell**. Select the new Shell in the feature tree to edit it with **Apply shell thickness**. The source remains editable and its material is retained. The band extends half the thickness inward and half outward from a signed-distance surface, where those offsets exist. General fields can give a different wall width; a large thickness can remove the cavity, and the sampled preview/export can miss a thin wall. Shell is saved with the document, checkpoints and variants. General edge fillets remain planned work.

**Repeat a shape:** In **Shape tools → Repeat a feature**, choose a linear or circular pattern and its input feature. Count includes the original. Linear copies use a normalized direction and signed spacing; circular copies fill a complete circle around the chosen center and axis. Select the pattern in the tree and use **Edit & export** to apply parameter changes. Copies retain source material coordinates, and patterns survive save/restart, Undo/Redo, checkpoints and variants. Pattern geometry before adding supports, loads or contacts; repeating their metadata or rigid inclusions is not supported yet. The interactive limit is 64 expanded leaf evaluations: nested counts multiply and combined inputs add work. This is a conservative resource limit, not a memory or physical-accuracy guarantee. Supported primitive-based patterns carry their full authored envelope into automatic meshing; sketch-derived and other unknown fields still use a heuristic search, and finite grids can miss small copies. See [Automatic geometry bounds](docs/GEOMETRY_BOUNDS.md) for coverage and simulation-mesh limits.

**Select repeated features:** A provenance selector can target all copies of its source or one picked occurrence. Nested paths identify each surrounding pattern and copy. If a count edit removes that copy, the saved selector remains visible with repair guidance; pick a current copy or choose all copies. The API stores zero-based occurrence indices, while the editor labels copies from 1. Pattern geometry does not inherit the source solid's hydrostatic qualification.

The flotation question selector runs mass/volume, submerged buoyancy, surface waterline, submerged ballast, surface trim, and sealed-cavity pressure at depth. Choose fresh or sea water and the sealed/flooded assumption explicitly. Depth is in metres; geometry and ballast placement are in millimetres. **Advanced settings** exposes orientation, sampling and ballast tuning. Standard and fine sampling each compare two grids.

Results, qualification marks, interpretation and HTML/Markdown exports appear in the panel. Editing geometry or the design brief clears outdated results; project switching clears the previous model's analysis and animation. Undo/redo saves the resulting document to disk; the undo stack itself is still in memory. Calculations and computational exports share a document snapshot/job mechanism and a single numerical worker. The project status banner shows work from any open viewer and provides cancellation. Cancelled native work may finish in the background; the project stays busy until it stops, and its result is discarded. Downloads are checked against their original project and input revision before delivery. The current input revision ID survives server restarts and changes on edits and undo/redo. Named checkpoints, feature/brief differences and restoration survive restarts. Named editable variants retain separate inputs and session Undo histories; automatic merging and complete downstream material-batch lineage remain planned work.

**Fit your material curves:** Open **Material batches and curve fits** in either workspace. Import or paste CSV, choose explicit stress units and provenance, review conversions/exclusions, then save a named immutable revision. Fit neo-Hookean, Yeoh or Ogden and inspect training curves and diagnostics. Review acknowledgement enables explicit comparison only for locally fitted records with positive modulus and supplied Poisson ratio/density. Physical and held-out validation remain unknown/unperformed; presets and existing raw-array fitting remain available. See [Material batches and fits](docs/MATERIAL_BATCHES.md) for the CSV contract, revisioning, bundles and limitations. Catalog records survive geometry edits and restarts independently of checkpoints and variants.

Open **Saved revisions** above either workspace to name a checkpoint, compare it with the current design or another saved checkpoint, and download its JSON. Restoring first saves the current inputs as an automatic backup, then creates a fresh input revision. Immediate Undo returns the replaced inputs; the original checkpoint remains available after restart. Checkpoints contain the feature tree and brief, not solve results or fitted material batches.

**Design variants:** Use the shared Design variants panel to create and open a named alternative from current inputs or a saved checkpoint. Compare another variant with the current design before switching. Switching saves the outgoing inputs and preserves each variant's Undo history for this server session; switching itself is not an Undo step. Head downloads include their input identity and refuse an outdated selection. Checkpoints remain immutable and project-wide. Variant heads persist across restart; session Undo does not. There is no automatic merge, and results or fitted material records are not stored in variant heads.

Open **Design brief** above either workspace to save requirements, target values and units, fabrication intent, tether details and environment conditions. Applying it preserves the geometry. Saved water and depth supply static-check defaults; the check form shows any per-run overrides. Current, mission duration and tether details are stored requirements, not added physical models. Older projects acquire unknown requirements rather than guessed ones. If a saved project uses an invalid or newer schema, the app shows a recovery message and offers the original JSON without replacing it.

These are **static checks of the undeformed shape**, not swimming predictions. Speed, thrust, drag, gait, collapse resistance and measured material-batch validation remain outside this workflow.

Mainstream parametric CAD (SolidWorks, Solid Edge) is built for rigid, discretely-jointed mechanisms and linear-elastic FEA — it can't represent continuous deformation or hyperelastic materials well (SolidWorks Student edition can't even run hyperelastic simulation), and no dedicated soft-robotics CAD tool exists commercially or open-source today. Researchers currently stitch together Fusion360/SolidWorks/Rhino+Grasshopper for geometry and separate ANSYS/COMSOL for FEA by hand. This is a greenfield, clean-room project — general tool for the soft-robotics research community, not tied to any single robot design.

Design decisions locked in before planning:
1. **Scope**: general-purpose, for the field — not tied to any one personal robot.
2. **Representation**: hybrid of (a) parametric feature-tree authoring (SolidWorks-style sketch/extrude/pattern UX) over (b) an implicit/signed-distance-field geometric kernel — chosen because implicit fields handle smooth deformation, multi-material gradients, and simulation/optimization coupling naturally.
3. **Output**: tightly coupled design → simulate → fabricate loop in one tool, not three disconnected tools.

Closest prior art: **libfive/Antimony** (Matt Keeter) — the only real precedent for "parametric authoring over a compiled implicit/F-Rep kernel," including its real-time dual-contouring preview and JIT-compiled field evaluation. Also referenced: VoxCAD/Voxelyze (voxel-based soft robot design), PyElastica/DisMech (Python Cosserat-rod solvers, the community's existing physics-tooling style), and arXiv:2509.15562 (implicit multi-material design for fabrication).

## Architecture

### Two-layer kernel
- **Authoring layer**: an editable, named feature-tree DAG (`Sketch`, `Extrude`, `Revolve`, `Loft`, `Pattern`, `Boolean`, `Fillet/Blend`, `Shell`, `MaterialAssign`, `MaterialGradient`), parameters as expressions not just constants. This is the source of truth, serialized to JSON, and what supports undo/redo and parameter-drag editing.
- **Compiled layer**: each feature-tree node lowers to a node in a pure implicit-field expression graph (`Field: (x,y,z) -> (signed_distance, material)`), rebuilt via dirty-propagation on edit — the direct analogue of libfive's `Tree`.
- Every field node carries **provenance** (which feature-tree node produced it) from day one — needed later for face-picking and boundary-condition region selection; retrofitting this later is much harder than building it in from M0.
- Sketches are **intended** to use a real 2D geometric constraint solver (e.g. `python-solvespace`) rather than inventing implicit sketching — 2D constraint solving is a solved, bounded problem, lift the resulting profile into 3D via extrude/revolve/loft/sweep. **Not built:** `sketch/constraints.py` is a stub, and sketches currently take literal coordinate loops.

### Primitive & op set
Primitives: `box`, `sphere`, `cylinder`, `cone`, `torus`, `sketch_profile`, `half_space`.
Ops (closed under composition, all `Field × Field -> Field` or `Field -> Field`): `union/intersect/subtract` (standard SDF CSG), `smooth_union(a,b,k)` (compliant/rounded blends — the operation rigid CAD doesn't have), `offset`/`shell` (mold walls, membrane thickness), `linear/circular_pattern` (finite unions of transformed instances, including material fields) and `mirror`, and soft-robotics-specific **domain warps** `bend`/`twist`/`taper` (coordinate-space warps before evaluating the child field — free "what does this look like pre-curled" previews with no solve).

### Material as a co-located second field
Material `M(x,y,z) -> (E, ν, ρ, hyperelastic model+coeffs)` evaluated at the same point as the SDF, not bolted on as a mesh attribute. Every geometry-combining op has a matched material-combining rule — critically, `smooth_union`'s blend weight `t` is reused to `lerp` materials, so a rigid mount smoothly grading into a silicone tip is one continuous field operation. Ship a materials preset library (Ecoflex/Dragon Skin/TPU/PLA with literature hyperelastic coefficients) so users don't hand-enter Yeoh/Ogden coefficients.

## Tech stack

- **Kernel + solver: Python + JAX.** Target community is Python-native (PyElastica, DisMech, most FEA post-processing); `jax.jit` XLA-compiles the field graph (the Python analogue of libfive's own JIT); `jax.grad` gives free differentiability through geometry+material+solve for future gradient-based actuator/topology optimization — a real capability edge over both libfive and SolidWorks. On a CUDA machine, `jax[cuda12]` gets GPU acceleration for free with no code changes — grid evaluation, meshing, and PBD solves all benefit directly.
- **Meshing**: dual contouring (sharp-feature-preserving, libfive's approach) was planned for interactive preview once perf mattered; `scikit-image` marching cubes is fine to start with in M0. **Not built** — `mesh/dual_contour.py` is still a stub and marching cubes carries the preview, including mid-drag. Export path always through **Trimesh** for manifold repair (`fix_normals`, `fill_holes`, `fix_winding`) before STL export — don't hand-roll mesh repair.
- **UI**: web-based (zero-install, shareable — bigger adoption lever for a community tool than a native app), **React + Three.js (`@react-three/fiber`, WebGPU renderer)**. Raymarch the raw field directly in a shader while a parameter is actively being dragged (cheap, no remesh), snap to a real dual-contoured mesh ~100–200ms after interaction settles.
- **Backend**: **FastAPI**, REST for project CRUD (feature-tree JSON save/load) + WebSocket for the live edit loop (client sends parameter change → server recompiles affected subgraph → streams back mesh/field data). Backend owns the JAX kernel and all solve/export logic; nothing physics-related lives in the browser. Because the UI talks to the kernel over FastAPI/WebSocket instead of running in-process, the backend can move to any machine (e.g. a remote GPU box) later with zero redesign.

## Watching it move

A static deflection number is not what a soft-robotics designer is looking at
a part for. `sim/animate.py` computes deformation as a sequence of frames the
viewport plays back, in two modes that answer genuinely different questions:

- **`ramp`** (quasi-static) solves the part at a series of load fractions and
  plays the equilibria back. Every frame is a true static solution, so the
  sequence is the real deformation *path* — this is the one to trust for a
  design decision. Each solve warm-starts from the previous frame, which is
  both faster and better behaved than jumping straight to full load.
- **`dynamic`** integrates forward in time under constant load with light
  damping. This is where a soft part looks soft: it overshoots, wobbles and
  settles, and that inertial response is most of what "moves like silicone"
  means. Frames are *not* equilibria and the settling time depends on the
  damping chosen, so read it for character, not for numbers.

**Solve on the analysis mesh, display on a presentation mesh** — ordinary FEA
post-processing. The tet mesh is coarse and stair-stepped, and on a part with
thin features it perforates walls it cannot resolve: the chambered gripper
rendered straight from it looks sawtoothed, which reads as a broken model
rather than a deforming one. Animations therefore draw a decimated
marching-cubes surface of the same geometry, with displacement carried onto
it by inverse-distance weighting from the solved nodes. The physics is
unchanged and the only error introduced is interpolation *between* solved
nodes. Note that `peak_displacement` is still taken from those nodes, not
from the interpolated surface, since an average of node values is never
larger and reporting it would understate the real deflection.

Deliberately not offered: playing back the solver's own convergence
iterations. They look like motion and are nearly free to capture, but XPBD's
path to equilibrium is a numerical relaxation, not the material moving —
showing it as animation would be dressing up the solver's internals as
physics.

A note on the demo geometry. The seeds used for *validation* (`loaded_finger`,
`graded_finger`) are deliberately stiff and undramatic: small deflections are
where linear beam theory applies and the solver can be checked against a
closed-form answer. That makes them a poor advertisement for what the tool is
for. Two counterparts exist for showing motion:

- **`floppy_tentacle`** — slender, soft, loaded hard enough to bend right
  over, which is the regime these parts actually work in.
- **`closing_gripper`** — the 3-finger gripper held at the palm with an
  inward load on each fingertip, closing the grip from 18.8mm radius to
  8.8mm. Load-driven rather than pressure-driven on purpose: these fingers
  are chambered PneuNets, and pressure-driven curl is exactly what Tier 1
  cannot resolve (see above), so pushing the fingertips is the regime it *is*
  validated for. Note the force is calibrated at 0.08 N/finger — turn it up
  to 0.2 N and the fingers overshoot past the axis, so total displacement
  doubles while radial closure actually *decreases*.

## Simulation coupling — two-tier solve

- **Tier 1 (real-time preview, <50–100ms, runs continuously on edit)**: coarse tetrahedralization straight from the SDF (regular background grid, keep tets whose centroid is inside the field), material from the co-located field, solved with **PBD/XPBD** (unconditionally stable at large timesteps, cheap per iteration) rather than a literal linear FEM solve. Answers "roughly how does this bend" live in the viewport.
- **Tier 2 (on-demand accurate solve, seconds-minutes)**: proper tet mesh via `tetgen`/`fTetWild`, full nonlinear hyperelastic FEM (Neo-Hookean/Mooney-Rivlin/Yeoh/Ogden). **Reuse an existing backend rather than writing a nonlinear FEM Newton solver from scratch** — with a CUDA GPU available, NVIDIA `warp` is the natural first choice (it's CUDA-first for real speed); SOFA remains a CPU-only fallback. Only build a bespoke JAX hyperelastic solver later if differentiable-through-simulation optimization becomes load-bearing.
- **Rod mode**: for slender swept parts (tentacles, bending fingers), offer an explicit toggle to simulate as a 1D Cosserat rod (PyElastica/DisMech-style) instead of full 3D continuum FEM — orders of magnitude cheaper and the representation the community already trusts for this case. Plausibly vendor/wrap PyElastica as this backend rather than reimplementing.
- **Boundary conditions** are first-class feature-tree nodes, not a side channel: `FixedSupport(face_selector)`, `AppliedPressure(cavity_selector, kPa, time_profile)` (primary actuation input for pneumatic soft robots), `AppliedLoad(face_selector, force)`. Selectors are field-based region predicates keyed on provenance tags, so they survive remeshing/parameter changes. Both solver tiers consume the same BC node list.
- **Pressure was wrong in two ways** until it was checked against a closed-form pressure vessel, and neither was visible without one:
  - *Area.* Nodal area came from the selection's bounding box divided by its node count — wrong by the ratio of that box to the curved surface inside it, enough on a sphere to drive the cavity wall clean through the far side. Both tiers now use each node's real tributary area, a third of every boundary triangle it belongs to.
  - *Sign.* The field's gradient points out of the solid and therefore *into* a cavity. Pressure pushes solid away from fluid, so it acts along the *negative* gradient. Using the gradient directly made internal pressure **collapse** chambers instead of inflating them — backwards for the entire class of device this tool exists to design, and a plain sign flip to fix.
  - *Mismatched surfaces.* Nodal force is `P·A·n`, and both factors must come from the same surface. Taking `A` from the stair-stepped mesh while taking `n` from the exact SDF gradient over-counts, because a staircase around a sphere has 1.5x the sphere's area — measured 2.18x the closed-form answer. Using each facet's own area-weighted normal makes the faceting cancel instead: `sum(A_i n_i)` over a closed surface depends only on the enclosed volume, so a coarse mesh carries the same net pressure load as a smooth one.
  - After all three, a pressurized thick-walled sphere lands **within 11–18% of the Lamé closed-form solution** across two mesh resolutions on a coarse Tier-1 mesh (`pytest -m slow`).
  - A second check that does not depend on knowing the right answer in advance: a PneuNet finger with a **symmetric** section under chamber pressure elongates 14mm along its length while its tip moves 0.3mm vertically — pure extension, no spurious bending. That is the actuator's real mechanism, pressure pushing the inter-chamber ribs apart.

### Quadratic elements, and what linear ones were costing

A linear tetrahedron has a **constant** deformation gradient, so it cannot represent bending at all — it fakes it by shearing and comes out far stiffer than the material it stands for. That is the single reason both tiers under-predict, and it is what makes pneumatic curl invisible, since a PneuNet's motion *is* thin-wall bending from end to end.

How much it was costing, on the analytic cantilever — same mesh, same energy, same solver, same material, only the element order differs:

| mesh | linear (P1) | quadratic (P2) | gain |
|---|---|---|---|
| 576 tets | 0.404× | 0.766× | 1.90× |
| 768 tets | 0.505× | **0.873×** | 1.73× |

Three things make that trustworthy rather than merely larger. It converges **upward** with refinement (0.766 → 0.873); it approaches the closed form **from below**, as a displacement-based element must; and it beats P1 on the *identical* mesh, so the gain is the element rather than the discretisation. For scale, Tier 2's linear-tet band on a *conforming* mesh is 0.58–0.73× — P2 reaches 0.873 on Tier 1's cruder stair-stepped grid.

Overshooting 1.0 would have been a bug, not a triumph: it would mean the shape functions, quadrature and node ordering disagree, which produces a plausibly soft element rather than an obviously broken one. `test_p2_approaches_the_closed_form_from_below` exists to catch exactly that.

Two details that are easy to get wrong and silent when you do:

- **Winding.** The background-grid mesher emits half its tets with reversed orientation; every P1 consumer takes `abs()` of the volume and never notices. P2 cannot — an inverted element gets a negative Jacobian and contributes energy with the wrong *sign*. `build_p2` normalises winding before enumerating edges, so the midside numbering stays consistent with it.
- **Pressure on a quadratic face.** The consistent nodal forces are **zero at the corners and one third at each midside node**. Lumping the load onto corners — the obvious thing to write — pushes through basis functions that integrate to zero over the face. The part still deforms, plausibly, by the wrong amount.

### Tier 2 was filling in the cavities

tetgen tetrahedralises everything inside the surface it is handed. A part with sealed voids arrives as several nested shells, and without hole points the voids get filled too — so **every pneumatic part solved on Tier 2 was solved as a solid block**. The chamber walls became interior faces with no tributary area, `AppliedPressure` found nothing to push on, and the solve converged immediately to near-zero displacement. A wrong answer wearing a converged answer's clothes.

Measured on a 3-chamber finger at 40 kPa, before the fix: **peak displacement 0.021 mm** on a material with E = 82.7 kPa, where pressure/E ≈ 0.5 should have deformed it enormously. Nodes selected by the cavity selector that were also on a boundary: **zero, out of 6055 boundary nodes**.

The surface was never the problem — marching cubes, `repair.clean` and decimation all preserved the cavities exactly (4 bodies, Euler 8, volume within 0.4%). The loss was entirely in the fill.

The fix uses what this kernel has and a mesh-based tool does not: the field. An element whose centroid evaluates `phi > 0` is inside a cavity, exactly, so those elements are dropped after tetrahedralisation. The elements are already conformal to the cavity walls, since tetgen conformed to a surface that included them. After the fix:

| | measured | expected |
|---|---|---|
| mesh volume | 8850.5 mm³ | 8835.0 (block minus cavities) — 1.002 |
| boundary nodes inside the cavity selector | 3042 | was 0 |
| cavity wall area | 1.897e-3 m² | 1.979e-3 analytic — 0.959 |
| area-vector imbalance | **1.9e-19** | 0 — a sealed cavity's normals must cancel |

**This invalidated a recommendation in this README.** The pneumatic-curl section below said to *"use Tier 2's conforming mesh for chambered actuators"*. That advice was wrong for the whole time it stood: Tier 2 was not better for chambered parts, it was deleting the chambers.

Two lessons, both about the test rather than the solver. First, `converged=True` with a small displacement reads as "this part is stiff", not as "the load never arrived" — the same sentence fits both. Second, the invariance triad written to check the curl (symmetric must not curl, flipping must flip) **passes trivially when nothing moves at all**: "the symmetric case didn't curl" and "the flipped case is the negative of nothing" are both satisfied by a solver applying no load. An invariance test needs a floor on the effect it is testing the symmetry of, and that floor is now in the probe.

### Seeing the difference, not just reading it

`compare_materials()` prints a table. `compare_animated()` and the toolbar's **Compare materials** button answer the same question visually: the part deforms in three silicones at once, laid out side by side, playing on one transport.

Three things are shared across every copy, and each one would otherwise put a difference on screen that is not the material:

- **the tet mesh**, so the discretisation is identical;
- **the display surface**, so the drawn geometry is identical (and the marching-cubes pass runs once, not once per material);
- **the deflection scale**, so a colour means the same millimetres in every part.

The third is the one that matters. Normalising each material against its own peak — the obvious implementation — would paint Ecoflex and Smooth-Sil in identical colours and identical apparent motion when one deflects 17× further than the other. That is precisely the false equivalence a stiffness-slider animation tool produces, and reproducing it here would undo the entire point of the feature. The legend states the shared peak in millimetres, so the scale is readable rather than decorative.

Quasi-static `ramp` only. A dynamic comparison would look better — soft parts wobble — but settling time depends on the damping constant rather than the material, so two silicones would oscillate at rates chosen by the solver. That would be an animation that looks like a material property and is not one.

### Tier 1 was validated in a regime it was never used in

Every closed-form check in `tests/test_sim.py` — cantilever, uniaxial, Lamé pressure vessel, rod — ran at **ν = 0.45**. Every material preset ships the physical **ν ≈ 0.499** of a real silicone. So the tier was validated where it works and used where it does not, and nothing failed.

At ν = 0.499 the volume term runs λ/μ ≈ 500 and the solve locks up. Measured on an 80mm cantilever, 12×20mm section, 0.02N tip load, against `FL³/3EI + FL/kGA`:

| | ν = 0.45 | ν = 0.499 |
|---|---|---|
| deflection | 6.996 mm | 2.705 mm |
| vs closed form | 0.50× *(in band)* | **0.19×** *(out of band)* |

Worse than the absolute error is that the error is **stiffness-dependent**, so it corrupts the one thing this tier is meant to be trusted for. Agreement with 1/E scaling, where 1.00 is exact:

| modulus gap | ν = 0.45 | ν = 0.499 |
|---|---|---|
| 2.2× | 0.98 | 0.73 |
| 8.6× | 0.90 | **0.46** |
| 58× | 0.63 | 0.26 |

It degrades *as the gap widens* — backwards for a comparison tool, since the wider the stiffness gap you are trying to judge, the more it understates it. An 8.6× modulus difference read as 4.0×.

`xpbd.DEFAULT_POISSON` now caps ν at 0.45, the same trade Tier 2 already made for the same reason and now shares as one constant. A cap, not a replacement: a genuinely compressible foam keeps its own value. Independently confirmed — Tier 2 on the same problem returns a ratio of **8.52 against the analytic 8.61**, and 0.72× absolute.

**The equilibrium depends on substep count, which it should not.** At ν=0.499, ramping the budget gives 5.72 → 2.71 → 1.56 → 1.32 mm. These are *converged* values, not truncated ones: a 600-step run with convergence testing disabled settles at 2.708 mm by step 40 and is flat to step 600, against the 2.705 mm the solver reported at step 15. XPBD's `α/dt²` compliance is meant to make the equilibrium timestep-independent, and under near-incompressible conditioning it is not. The ν cap suppresses most of it — the same spread at ν=0.45 is 8% (7.614 vs 6.996) rather than 4× — but the residual is why `preview` and `accurate` disagree at all, and it is not fully understood.

`solve_to_rest`'s exit test was also rewritten, and honestly this was a fix in search of a bug. It stopped when per-step movement fell below an absolute threshold, which in damped *dynamic* relaxation hits zero at every oscillation turning point rather than only at rest. That is a real hazard, and the trace above shows it was not actually firing early here — the old criterion landed within 0.1% of the settled value. `REST_WINDOW` now tests the spread of peak deflection over a window, relative to the deflection itself: robust against an instantaneous pause, and not biased toward whichever material moves less per step. It changed the validated ν=0.45 result from 6.9959 mm to 6.9964 mm, i.e. not at all. Recorded as insurance, not as a correction.

**`quality="preview"` cannot rank materials**, and this is now enforced rather than documented. Measured on the same two silicones:

| | Ecoflex frac | Dragon Skin frac | ratio (truth 8.61) |
|---|---|---|---|
| `preview` | 0.547 | 0.876 | 5.37 |
| `accurate` | 0.502 | 0.560 | **7.72** |

On a shared mesh at one ν, linear elasticity requires both materials to reach the *same* fraction of closed form — the fraction is a property of the element, not the modulus. `accurate` does; `preview` does not, and a fraction that varies with stiffness is exactly what a comparison must not have. `compare_materials` raises on `preview` whenever more than one material is passed. The residual 7.72 against 8.61 is linear tetrahedra shear-locking: bounded, known in direction, and understood.

**Tier 1 also has a ceiling at the stiff end**, found in the same investigation and previously undocumented. XPBD's compliance is `α/dt²` with `α = 1/(2μV)`, so a stiff element drives it toward zero, the constraint approaches a rigid one that a finite iteration budget cannot enforce, and the material stops getting stiffer. Agreement with 1/E scaling, measured at ν=0.45 against the softest material in the set:

| modulus gap | 2.2× | 8.6× | 58× | 377× |
|---|---|---|---|---|
| agreement | 0.98 | 0.90 | 0.63 | **0.20** |

At 377× — TPU 95A at 26 MPa against Ecoflex 00-30 — the tier reports **five times** the deflection linear theory gives, and the error is in the dangerous direction: a stiff part comes out too soft. `TIER1_STIFFNESS_CEILING` now warns above ~1 MPa. Silicones sit below it; rigid plastics do not, and belong on Tier 2.

The ceiling lives in the compliance formulation, so it applies whatever the load type is — it is not a bending or shear-locking effect. Ranking accuracy against exact 1/E, measured in each case's verified linear regime:

| | linear regime | agreement |
|---|---|---|
| cantilever tip load | ≤ 0.05 N | 0.82 – 0.98 |
| internal pressure | ≤ 3 kPa | 0.73 – 0.94 |

**Both load cases must be sized to the softest material**, which is the one that leaves the linear regime first. At 0.5 N the softest silicone deflected 100% of the beam's length; at 30 kPa the tube ballooned at p/E = 0.44. In both cases the ratios were meaningless, and in the pressure case they were meaningless in a way that looked *right*: ballooning inflates the soft end while the ceiling under-stiffens the stiff end, the two cancel, and agreement sweeps through 1.0 at around 8 kPa. A real linear regime shows a **plateau** in agreement as the load changes — verified here by 1 kPa and 3 kPa giving identical ratios with deflections scaling exactly 3×. Agreement that passes through 1.0 is cancellation, not accuracy.

This one had a compounding failure of judgement behind it. TPU was in the comparison demo "to show the range", and because it was the stiffest material it became the *reference* column every other ratio was divided by — so the least trustworthy number in the table set the scale for all of it. The demo is now silicones only, 68.9 kPa to 1.4 MPa, which is the span the tier can actually resolve.

The lesson is about the tests, not the solver. Four closed-form validations passed throughout, and they were measuring a configuration the software never ran in. Both defects produced smooth, plausible, confidently wrong numbers — and the first explanation that fit the data (large-deflection saturation) was itself wrong, and would have closed the investigation before either bug was found.

### Pneumatic curl does not work on Tier 1, and here is why

Elongation is right; **bending is not modelled**. A PneuNet finger gives 9–14mm of extension and under 0.4mm of tip deflection whether its thick layer is on the bottom, on the top, or absent — the curl is below the noise floor and does not respond to the asymmetry that is supposed to cause it.

That is a mesh limitation, not a solver bug. Curl comes from the thin chamber wall (2mm) bulging more than the thick base (5mm), and Tier 1's uniform grid has ~2.6mm cells at the resolutions these solve in — the wall is *sub-cell*, so the differential wall stiffness that drives the curl simply is not represented. The mesh is also 116% of true volume at coarse settings, partly filling the chambers in. Use Tier 2's conforming mesh for chambered actuators; Tier 1 is for solid parts under external load.

**A trap worth knowing about**, because it manufactures exactly the result you were hoping for. A sealed chamber's surface area vectors cancel to zero, so it feels no *net* force — it inflates through differential stiffness. A selector that misses part of the cavity wall leaves the rest uncancelled and the model gets a large net shove instead. On this finger a box **1mm short of the chamber floor** measured 8.8% unbalanced and produced a confident **+45.9mm** curl, against **−0.5mm** properly enclosed: a hundredfold error from a millimetre, with nothing in the output looking wrong.

`AppliedPressure` now warns when a selection is *nearly* closed but not quite. The band is the point — a fully open face is a legitimate thing to pressurize and reads ~100% unbalanced, so warning on any imbalance would just be noise. Only the 1–50% middle has no innocent reading. Note also that mesh resolution decides where chamber walls land, so a box that encloses a cavity at one resolution can clip it at another.
  - The first attempt to validate this was itself invalid, which is worth recording: at that resolution the grid cell size exceeded the shell's wall thickness, so there was *less than one element through the wall* and the geometry was not represented at all — and the test passed anyway, for the wrong reason. A test can be wrong in exactly the way the code is.

## Fabrication export

- **STL**: mesh + Trimesh repair + export (M0 deliverable).
- **Mold cavity/core generation** (silicone casting — the most soft-robotics-specific fab feature): pure SDF-space ops — `cavity = subtract(mold_block, offset(part, +shrink))`, split into halves via a user-authored parting-surface field (default a plane, can be arbitrary), auto-generated registration pins via `smooth_union`'d cylinder pairs along the parting surface, user-placed sprue/vent cuts. **Undercut detection** (sample `dot(gradient(part_field), parting_normal)` sign changes) flags unmoldable regions to the user rather than silently failing — an honest, shippable scope for a hard sub-problem.
- **Multi-material/grayscale export**: sample the material field on the print's voxel grid, export either a labeled multi-material volume or a grayscale-DLP dose-calibration texture (E → grayscale via calibration curve) — directly operationalizes the arXiv:2509.15562 approach, uniquely enabled by material being a first-class field.

### USD, for hand-off to a contact simulator

`GET /export/{project_id}/usd` writes a `.usda` stage carrying the mesh, the
material field as a per-vertex `youngsModulus` primvar in pascals, and which
configuration the points are in — `nominal`, or `solved` when a retained solve
supplies the settled mesh. It carries **no feature tree, no boundary
conditions and no accuracy envelope**, and says so in its own metadata.

Two things about it are load-bearing and both are asserted by tests, because
each failure produces a file that loads and simulates perfectly:

- `metersPerUnit` is **0.001**. USD defaults to metres and this kernel works
  in millimetres, so an unset stage delivers a 30 mm finger as a 30 m one.
- The stage records `softcad:beyondTier1Ceiling`, the fraction of vertices
  whose modulus exceeds `TIER1_STIFFNESS_CEILING`. The seed `loaded_finger` is
  a PLA spine in Ecoflex 00-30: **41%** of its surface is past a limit this
  project's own interactive solver refuses, and the part spans 5.1e4 in
  stiffness, which is a conditioning problem for any FEM downstream.

The stage also carries a **`UsdGeom.TetMesh` simulation mesh** at the
resolution the interactive solver uses, because a volume deformable needs
tetrahedra — without it a consumer tetrahedralises the surface itself and
simulates a discretisation this project never validated. Every element is
checked for positive orientation and an inverted one is **refused**: a
negative Jacobian is not rejected by a solver, it is driven further inside out
from the first step.

Its own volume fidelity is modest and is recorded per export
(`softcad:simulationVolumeRatio`): measured against closed forms, a sphere
lands within 1% and a deliberately off-grid box reaches **5.5%** at resolution
16, oscillating rather than converging.

**Checked against the consumer's schema** (Omni Physics 107.3 deformables,
which is Beta): a volume deformable wants `UsdGeom.TetMesh` plus
`OmniPhysicsVolumeDeformableSimAPI`, and binds stiffness through a
`UsdShade.Material` as a **single scalar** — so the per-vertex gradient this
project exports flattens to one number on import, which is a real loss and is
stated in the stage. Those PhysX APIs are deliberately **not** applied here:
they are vendor-specific, Beta, and cannot be exercised on this machine.

A solved stage also records `softcad:peakDeflectionFraction` and warns past
`LINEAR_REGIME_DEFLECTION = 0.15` of the part's largest dimension. That is not
a stability limit — swept over 400x load on an Ecoflex cantilever, **no
tetrahedron ever inverts**, even at a tip displacement 21% larger than the
beam. It is the edge of the regime that has been *checked*: the ratio to
`FL^3/3EI + FL/kGA` plateaus at 0.517 up to `dz/L = 0.107` and then falls,
because small-deflection theory stops applying — so beyond it the tier is
neither validated nor refuted.

When a solve is retained the stage carries the **settled** points and the
solve's own tet mesh, labelled `solved`, with the peak displacement recorded.
Editing the document drops the solve, so an export after an edit reverts to
`nominal` rather than describing a shape that no longer exists.

Needs the optional `usd-core` extra (`uv sync --all-extras`, or
`uv pip install usd-core`). Without it the route returns 503 and names the
extra rather than failing on an import.

## Roadmap

- ~~**M0 — Pipeline proof, no material/sim.**~~ **Done.** Sketch (literal coords, no constraint solver yet) → Extrude/Loft/taper → CSG/`smooth_union` → field graph compiles/evaluates in JAX → marching-cubes mesh → Trimesh export. No UI beyond a scripted demo. **Demo**: `examples/gripper_finger.py` builds a tapered gripper finger, exports a watertight STL, `tests/test_mesh_export.py` asserts `mesh.is_watertight`.
- ~~**M1 — Interactive web editing, still no material/sim.**~~ **Done.** FastAPI + React/Three.js, feature-tree panel, live remeshed viewport, WebSocket edit loop, undo/redo, save/load JSON. **Demo**: build the same finger interactively, drag the taper slider live, reload the saved project. Shader raymarching during drag is deferred — mid-drag remeshing at a reduced grid resolution is already interactive at this model size, so it isn't yet the bottleneck it was scoped to solve.
- ~~**M2 — Material fields.**~~ **Done.** `MaterialAssign`/`MaterialGradient`, material-aware `smooth_union`, preset library, stiffness-color viewport mode. **Demo**: finger with rigid base grading into Ecoflex-00-30 tip. Material is represented as blend *weights* over a palette rather than raw (E, nu, rho), so the discrete constitutive law (Yeoh vs. linear — not interpolable) stays recoverable alongside the continuously-graded scalars. The Voigt/Reuss mixing law is a user-facing parameter on `MaterialGradient`, not a hidden default: for the rigid/soft pairs this tool targets the two bounds differ by >100x, so picking one silently would misrepresent the design.
- ~~**M3 — Tier 1 real-time solve.**~~ **Done.** Coarse tet + XPBD, boundary conditions as first-class feature-tree nodes. **Demo**: fix the base, apply a load, watch it bend. Solving the seeded `loaded_finger` gives a 1.59 mm tip deflection against ~1.0–1.4 mm from Euler–Bernoulli/Timoshenko for the equivalent uniform section (the real part tapers, so it is more compliant than that estimate), with a clean cantilever displacement field.
  - **Co-rotational, not Neo-Hookean.** The Neo-Hookean deviatoric constraint drives `||F||` toward zero and leans entirely on the volume constraint to push back; at the `lambda/mu ~ 5000` of a near-incompressible elastomer that term does not converge in a real-time iteration budget, and elements invert irrecoverably. Comparing `F` against the nearest rotation has no collapsing mode and represents the large rotations of a bending finger exactly.
  - **Colored Gauss–Seidel, not Jacobi.** Projecting all tets at once overshoots on shared vertices (up to 14 here) and diverges to NaN. Averaging the corrections is stable but silently softens the material by the valence factor — measured ~8.7x — making stiffness a function of the mesh rather than of `E`. Graph coloring keeps the batched projection exactly equivalent to a sequential solve.
  - **Solver quality is a correctness parameter, not a quality dial** — under-convergence reads as extra stiffness, and the error grows with `E`, so under-resolved materials cannot even be ranked against each other. Hence the two explicit `QUALITY_LEVELS` with measured accuracy, and nothing cheaper than `preview` offered.
  - **Accuracy caveat:** coarse linear tets shear-lock, so bending converges toward the analytic answer *from the stiff side* as the mesh refines. Tier 1 answers "roughly how does this bend", which is its stated job; M4 is where a number is meant to be trusted.
  - Solves run on a JAX/XLA-compiled kernel (`sim/xpbd_jax.py`, ~4x the numpy reference, cross-checked against it in `tests/test_sim.py`). Still seconds rather than the milliseconds the architecture sketch hoped for — the colored projection serializes into many small kernels, so the remaining win is a better coloring or a GPU, not a different algorithm.
- ~~**M4 — Tier 2 accurate solve + fabrication export.**~~ **Done.** **Demo**: `examples/gripper_finger_mold.py` solves the finger, then exports a watertight STL, both mold halves, and a grayscale-DLP volume.
  - **Mold generation** is pure SDF-space work: each half is `block ∩ parting-side − part`, with `shrink` growing the cavity to compensate cure contraction, `smooth_union`'d registration pins (cut from the opposite half with clearance, since a zero-clearance socket is an interference fit that will not seat), and subtracted sprue/vent channels. Verified by sign-probing every region — the parting-side test is easy to invert, and inverting it yields two halves that are each their own complement: a hollow block around a solid cavity, which still meshes watertight and still looks plausible.
  - **Undercut detection** compares the surface normal against each half's draw direction and reports a *fraction of sampled surface*, not a boolean: a discretely sampled surface always shows a few grazing-angle points near the parting line, so a hard zero would cry wolf on every part. It stays a warning — whether an undercut is fatal depends on the intended parting surface, how much the cured silicone can flex on demolding, and the user's tolerance for tearing, none of which geometry alone decides. The report is zipped alongside the STLs because an unmoldable part still exports perfectly valid files, and shipping those silently is how a user finds out at the casting bench.
  - **Volume export** samples the co-located material field directly on the printer's voxel grid — no mesh attributes to interpolate. Grayscale-DLP output requires the printer's *measured* dose calibration and there is deliberately no default curve: a generic ramp produces plausible-looking slices that cure to the wrong stiffness on every real machine, and the mistake only surfaces after casting. Interpolation is in log-modulus, since cure-dose response spans orders of magnitude.
  - **Tier-2 accurate solve** (`sim/tier2.py`): conforming `tetgen` meshes plus static equilibrium by minimizing total potential energy, with the real hyperelastic laws the presets carry (Yeoh, Mooney-Rivlin, Neo-Hookean). Measured on the analytic cantilever it reaches 0.58–0.73 of the closed-form deflection where Tier 1 reaches 0.36–0.56 (linear tets shear-lock in bending, so both approach from the stiff side). That band is a spread across *parts*, not a tolerance on one: the same solver at the same settings reads 0.693 on a slender 100mm beam and 0.621 on a stubby 80mm one. It was published as 0.71–0.75 until a re-measurement found the band contained neither of the two deflections it had been drawn from; Tier 2 converges upward when the *interior* is refined (`quality_ratio`), and moves the wrong way when only the surface is (`surface_resolution`) — a finer surface at a fixed element budget buys a boundary skin over a coarse core, and the core is where a bending part's energy is. Both bands assume ν capped at 0.45 — see *Tier 1 was validated in a regime it was never used in* for what happens at a silicone's true ν and why both tiers now share one `DEFAULT_POISSON`.
    - Energy *and* gradient come from `jax.value_and_grad` of one expression, and curvature from forward-over-reverse `jax.jvp`, so forces and stiffness are consistent with the energy by construction. A hand-differentiated residual is the classic place for a sign or factor slip to hide, and that kind of error converges confidently to the wrong answer rather than failing.
    - The optimizer is SciPy's **Newton-CG**, not L-BFGS-B: a nearly incompressible solid is stiff and badly conditioned, and the quasi-Newton method was still 40x short of the analytic deflection after 600 iterations, where Newton-CG converges in ~30.
    - The problem is **non-dimensionalized** first. In SI a soft part's strain energy is on the order of 1e-10 J — smaller than the optimizer's own default tolerances — so the untransformed problem "converged" after one iteration having moved nothing and returned a confident zero.
    - The marching-cubes surface is **decimated before tetrahedralizing**, because tetgen conforms to every surface vertex and `maxvolume` can only refine further. Without that step a simple beam produces six-figure element counts.
    - tetgen's quality refinement stays **on** despite costing an order of magnitude in element count. Turning it off is tempting — it makes meshes match the requested size and solves ten times faster — but the resulting slivers dropped the cantilever to 0.09–0.21 of closed form without converging, i.e. *worse than Tier 1*, which would defeat the point of the tier entirely.
    - A named hyperelastic law's coefficients are single numbers measured on one material, so they are **scaled per element** by that element's own shear modulus. Applied unscaled they hand every element the average stiffness and silently discard the material field: the graded finger reported 0.002 mm of deflection instead of ~1.5 mm, because a part that is mostly soft silicone inherited an average dominated by rigid PLA.
    - Solves take roughly a minute or two, which is the tier's design point. The interactive path caps its iteration count and reports `converged: false` rather than appearing to hang; call `sim.tier2.solve_accurate` directly, uncapped, when a number has to be final.
  - Still to do: quadratic (P2) elements to remove the shear locking that makes both tiers under-predict bending, and `AppliedPressure`-driven pneumatic actuation validated against a literature benchmark.
- ~~**M5 — Soft-robotics feature library.**~~ **Done.** `pneumatic_channel`/`pneumatic_cavity`, `bellows`, `compliant_hinge`, `finger_actuator`, `gripper`, plus a Cosserat rod mode. **Demo**: `examples/pneumatic_gripper.py` builds a 3-finger gripper + rigid palm entirely from the library, solves it, and exports STLs and molds; the same thing is authorable in the UI from the `pneumatic_gripper` seed or the toolbar.
  - Templates are **functions returning `Field`s**, wrapped by thin feature-tree nodes, rather than a bespoke geometry type each. Every one is a composition of existing ops, so they inherit material propagation, domain warps, meshing, solving and mold export with no per-feature plumbing, and stay editable after placement instead of being frozen into geometry.
  - Their defaults encode domain knowledge rather than round numbers: chamber corners are radiused because a sharp internal corner in an elastomer is a tear initiation site; fingers meet the palm through a blend because a sharp rigid-to-compliant corner is both where the part tears and where a mold traps; `strain_limiting_layer` is exposed because it is the parameter that decides whether a PneuNet finger curls or merely inflates.
  - **Rod mode** reduces a slender part to a 1D rod, matching the analytic cantilever within test tolerance. Two findings: the stretch and bending compliances have to be *derived* from each constraint's energy (`L/EA` and `h³/4EI`) rather than guessed — an initial guess was ~10⁵ times too soft, and because the error scales with segment length the rod's stiffness would otherwise depend on how many segments the user asked for. And a rod whose support covers only one node is a *pendulum*, not a cantilever: it swings about that node and "deflects" by most of its length, which looks like a smooth bend rather than an obvious failure, so it is now refused outright.
  - Rod mode is an explicit toggle, never automatic. The reduction is valid only while the cross-section stays roughly rigid, and switching silently would discard exactly the behaviour some parts are designed around — a bellows that balloons, a chamber that bulges.

## Repo layout (as built through M1)

```
softcad/
├── pyproject.toml        # jax, jaxlib, numpy, trimesh, scikit-image, fastapi, uvicorn
├── LICENSE                # MIT (community-tool intent)
├── softcad/
│   ├── fields/
│   │   ├── core.py         # Field class: JAX-traceable fn wrapper, CSG ops as overloaded operators
│   │   ├── primitives.py   # box/sphere/cylinder/cone/half_space
│   │   ├── ops.py          # union/intersect/subtract/smooth_union/offset/shell
│   │   ├── sweep.py        # extrude/revolve/loft/sweep_along_path
│   │   └── transform.py    # translate/rotate/scale, bend/twist/taper warps
│   ├── sketch/
│   │   ├── profile.py      # Sketch: 2D primitives -> 2D SDF via distance-to-polyline
│   │   └── constraints.py  # stub in M0
│   ├── tree/
│   │   ├── node.py         # FeatureNode base: params, inputs, compile()->Field
│   │   ├── nodes.py        # ExtrudeNode, LoftNode, BooleanNode, ...
│   │   ├── document.py     # Document: dirty-tracking recompile, to/from_json — the linchpin file
│   │   └── provenance.py   # tags field nodes with originating FeatureNode id
│   ├── mesh/
│   │   ├── marching_cubes.py  # skimage wrapper + auto bounds detection
│   │   ├── dual_contour.py    # stub, still pending
│   │   └── repair.py          # trimesh repair + STL export — M0 success criterion lives here
│   ├── api/                # M1 backend
│   │   ├── app.py          # FastAPI app: REST router + WebSocket endpoint
│   │   ├── routes.py       # project CRUD
│   │   ├── ws.py           # live edit loop: set_param -> recompile -> stream mesh
│   │   ├── store.py        # file-backed projects + undo/redo snapshot stack
│   │   └── seeds.py        # demo documents a new project can start from
│   ├── materials/          # M2: material as a co-located second field
│   │   ├── model.py        # Material value type + literature preset library
│   │   └── field.py        # MaterialField: palette + per-point blend weights
│   ├── sim/                # M3: Tier-1 real-time solve
│   │   ├── tetmesh.py      # coarse tets straight off the SDF + debris removal
│   │   ├── boundary.py     # BCs as re-evaluatable region predicates
│   │   ├── xpbd.py         # co-rotational XPBD (readable numpy reference)
│   │   ├── xpbd_jax.py     # the same solve, XLA-compiled (default backend)
│   │   ├── animate.py      # deformation as playable frames: ramp / dynamic
│   │   ├── tier2.py        # conforming mesh + hyperelastic statics
│   │   └── rod.py          # M5: 1D Cosserat-style rod mode for slender parts
│   ├── fab/                # M4: fabrication export
│   │   ├── mold.py         # two-part molds + undercut detection
│   │   └── volume.py       # multi-material labels / grayscale-DLP doses
│   └── library/            # M5: soft-robotics templates
│       └── actuators.py    # channels, cavities, bellows, hinges, fingers, grippers
├── frontend/               # M1 UI: React + Three.js (@react-three/fiber), zustand, Vite
│   └── src/
│       ├── store.ts        # WebSocket client + document/mesh state
│       ├── api.ts          # REST calls
│       └── components/     # Viewport, FeatureTreePanel, ParamPanel, Toolbar, Slider
├── examples/gripper_finger.py   # M0 demo, defines "done"
├── tests/{test_fields,test_sweep,test_mesh_export,test_tree,test_api}.py
└── scripts/view_stl.py     # pyvista dev viewer
```

M0 demo sketch:
```python
import softcad as sc
base = sc.box((20, 10, 8))
tip = sc.Sketch.rectangle(20, 10).extrude(distance=40, taper_angle=15)
finger = sc.smooth_union(base, tip, k=3.0)
mesh = sc.mesh.marching_cubes(finger, resolution=(128, 128, 128))
mesh = sc.mesh.repair.clean(mesh)
mesh.export("gripper_finger.stl")
assert mesh.is_watertight
```

## Biggest risks (accepted, not hidden)

1. **Implicit-rep direct editing is a known hard problem** (libfive/Antimony hit this too). Mitigated by keeping the *editable* source of truth in the parametric feature-tree layer and building provenance tagging in from M0; true arbitrary "grab the implicit surface and drag it" editing is out of scope through M5 — intentional, not an oversight.
2. **Real-time nonlinear FEM isn't achievable in general.** Mitigated by the hard two-tier split (M3 ships cheap-and-live before M4 attempts accurate-and-slow), so perf work on one tier never blocks correctness work on the other.
3. **Mold generation (undercuts, parting-surface validity) is genuinely hard geometry.** Scoped honestly at M4, after CSG/offset/shell primitives are battle-tested on several prior milestones' worth of real geometry; undercut detection is a warning to the user, not a promised auto-fix.

## Verification (per milestone)

- M0 (done): `pytest tests/`, plus `python examples/gripper_finger.py` then open `gripper_finger.stl` in an external viewer (or `scripts/view_stl.py`) to visually confirm a sane, watertight tapered-finger shape. Verified: exports watertight (Euler number 2) at a 21.5 x 11.5 x 44 bounding box.
- M1 (done): start both servers, open the app, and confirm the seeded finger renders, the taper slider reshapes it live mid-drag, undo reverts it, and a reload restores the saved project. Verified in-browser end to end.
- M2 (done): open the `graded_finger` seed and toggle Stiffness view — the rigid base and soft tip read as distinct colors with a continuous grade across the geometric blend band. Switching a `MaterialGradient`'s mixing law between Voigt and Reuss visibly inverts which phase dominates. Verified in-browser.
- M4 Tier 2 (done): `pytest -m slow tests/test_tier2.py` runs the validations that need a full solve — the cantilever against closed form and against Tier 1, deflection proportional to load, deflection inversely proportional to `E`, and hyperelastic laws agreeing at small strain while diverging at large. They are excluded from the default run because each takes about a minute, which is the tier's design point rather than a defect.
- M5 (done): `pytest tests/test_library.py tests/test_rod.py`, then `python examples/pneumatic_gripper.py`. In the app, open the `pneumatic_gripper` seed and toggle Stiffness — a rigid palm grading up into soft fingers. Changing a `Gripper` node's `finger_count` reshapes the model, which is the check that a template is still a live parameter rather than baked geometry.
- M4 fabrication (done): `pytest tests/test_fab.py tests/test_export_api.py`, then `python examples/gripper_finger_mold.py` — both mold halves come out watertight, and each half's volume matches half-the-block-minus-half-the-part (28177 / 27958 mm³ against ~28307 predicted), which is the check that actually catches an inverted parting side. In the app, the Fabrication panel's undercut check turns amber on a bad split (17.5% for the finger cut mid-tip, where the taper traps the lower half against the wider base) and green on a good one.
- M3 (done): `pytest tests/test_sim.py` checks the solve against closed-form load cases — uniaxial tension within 15% of `sigma/E`, deflection proportional to load, stiffness inversely proportional to `E`, no element inversion under heavy load, and the finger's bending deflection in the analytic band with a monotonic displacement profile. Then open the `loaded_finger` seed and press Solve. A soft-body solver will happily produce smooth, plausible-looking motion while being wrong by an order of magnitude, so the analytic comparisons — not the animation — are the verification.
- Each later milestone's own demo (above) is its verification — e.g. M3 verified by watching the live-preview deformation respond to a dragged load parameter; M4 verified by comparing Tier-2 solved deflection against a hand-computed or literature-benchmark cantilever-bend sanity check before trusting mold output.

## Notes for continuing on a CUDA machine

Nothing in the architecture requires CUDA to start — M0 was scoped to run comfortably on a CPU-only laptop. On a CUDA-equipped machine, two things get better for free with no redesign: `jax[cuda12]` accelerates field evaluation/meshing/Tier-1 PBD automatically, and Tier-2 (M4) can default to `warp`'s CUDA path instead of the CPU-only SOFA fallback.
