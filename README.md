# softcad — a general-purpose CAD tool for soft robotics

Status: **M0–M2 complete** — the kernel, feature tree, meshing/export pipeline, FastAPI backend, React/Three.js interactive editor, and material fields all work and are verified. Pick up at M3 (real-time solve) in the Roadmap section below.

## Running it

```bash
# backend (kernel + solve + export; owns all physics)
uv venv && uv pip install -e ".[dev]"
.venv/Scripts/python.exe -m uvicorn softcad.api.app:app --reload --port 8000

# frontend (in a second terminal)
cd frontend && npm install && npm run dev   # http://localhost:5173

# tests + the M0 scripted demo
.venv/Scripts/python.exe -m pytest tests/
.venv/Scripts/python.exe examples/gripper_finger.py   # writes a watertight gripper_finger.stl
```

## Context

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
- Sketches use a real 2D geometric constraint solver (e.g. `python-solvespace`) rather than inventing implicit sketching — 2D constraint solving is a solved, bounded problem, lift the resulting profile into 3D via extrude/revolve/loft/sweep.

### Primitive & op set
Primitives: `box`, `sphere`, `cylinder`, `cone`, `torus`, `sketch_profile`, `half_space`.
Ops (closed under composition, all `Field × Field -> Field` or `Field -> Field`): `union/intersect/subtract` (standard SDF CSG), `smooth_union(a,b,k)` (compliant/rounded blends — the operation rigid CAD doesn't have), `offset`/`shell` (mold walls, membrane thickness), `linear/circular_pattern`/`mirror` (domain-repetition, cheap), and soft-robotics-specific **domain warps** `bend`/`twist`/`taper` (coordinate-space warps before evaluating the child field — free "what does this look like pre-curled" previews with no solve).

### Material as a co-located second field
Material `M(x,y,z) -> (E, ν, ρ, hyperelastic model+coeffs)` evaluated at the same point as the SDF, not bolted on as a mesh attribute. Every geometry-combining op has a matched material-combining rule — critically, `smooth_union`'s blend weight `t` is reused to `lerp` materials, so a rigid mount smoothly grading into a silicone tip is one continuous field operation. Ship a materials preset library (Ecoflex/Dragon Skin/TPU/PLA with literature hyperelastic coefficients) so users don't hand-enter Yeoh/Ogden coefficients.

## Tech stack

- **Kernel + solver: Python + JAX.** Target community is Python-native (PyElastica, DisMech, most FEA post-processing); `jax.jit` XLA-compiles the field graph (the Python analogue of libfive's own JIT); `jax.grad` gives free differentiability through geometry+material+solve for future gradient-based actuator/topology optimization — a real capability edge over both libfive and SolidWorks. On a CUDA machine, `jax[cuda12]` gets GPU acceleration for free with no code changes — grid evaluation, meshing, and PBD solves all benefit directly.
- **Meshing**: dual contouring (sharp-feature-preserving, libfive's approach) for interactive preview once perf matters; `scikit-image` marching cubes is fine to start with in M0. Export path always through **Trimesh** for manifold repair (`fix_normals`, `fill_holes`, `fix_winding`) before STL export — don't hand-roll mesh repair.
- **UI**: web-based (zero-install, shareable — bigger adoption lever for a community tool than a native app), **React + Three.js (`@react-three/fiber`, WebGPU renderer)**. Raymarch the raw field directly in a shader while a parameter is actively being dragged (cheap, no remesh), snap to a real dual-contoured mesh ~100–200ms after interaction settles.
- **Backend**: **FastAPI**, REST for project CRUD (feature-tree JSON save/load) + WebSocket for the live edit loop (client sends parameter change → server recompiles affected subgraph → streams back mesh/field data). Backend owns the JAX kernel and all solve/export logic; nothing physics-related lives in the browser. Because the UI talks to the kernel over FastAPI/WebSocket instead of running in-process, the backend can move to any machine (e.g. a remote GPU box) later with zero redesign.

## Simulation coupling — two-tier solve

- **Tier 1 (real-time preview, <50–100ms, runs continuously on edit)**: coarse tetrahedralization straight from the SDF (regular background grid, keep tets whose centroid is inside the field), material from the co-located field, solved with **PBD/XPBD** (unconditionally stable at large timesteps, cheap per iteration) rather than a literal linear FEM solve. Answers "roughly how does this bend" live in the viewport.
- **Tier 2 (on-demand accurate solve, seconds-minutes)**: proper tet mesh via `tetgen`/`fTetWild`, full nonlinear hyperelastic FEM (Neo-Hookean/Mooney-Rivlin/Yeoh/Ogden). **Reuse an existing backend rather than writing a nonlinear FEM Newton solver from scratch** — with a CUDA GPU available, NVIDIA `warp` is the natural first choice (it's CUDA-first for real speed); SOFA remains a CPU-only fallback. Only build a bespoke JAX hyperelastic solver later if differentiable-through-simulation optimization becomes load-bearing.
- **Rod mode**: for slender swept parts (tentacles, bending fingers), offer an explicit toggle to simulate as a 1D Cosserat rod (PyElastica/DisMech-style) instead of full 3D continuum FEM — orders of magnitude cheaper and the representation the community already trusts for this case. Plausibly vendor/wrap PyElastica as this backend rather than reimplementing.
- **Boundary conditions** are first-class feature-tree nodes, not a side channel: `FixedSupport(face_selector)`, `AppliedPressure(cavity_selector, kPa, time_profile)` (primary actuation input for pneumatic soft robots), `AppliedLoad(face_selector, force)`. Selectors are field-based region predicates keyed on provenance tags, so they survive remeshing/parameter changes. Both solver tiers consume the same BC node list.

## Fabrication export

- **STL**: mesh + Trimesh repair + export (M0 deliverable).
- **Mold cavity/core generation** (silicone casting — the most soft-robotics-specific fab feature): pure SDF-space ops — `cavity = subtract(mold_block, offset(part, +shrink))`, split into halves via a user-authored parting-surface field (default a plane, can be arbitrary), auto-generated registration pins via `smooth_union`'d cylinder pairs along the parting surface, user-placed sprue/vent cuts. **Undercut detection** (sample `dot(gradient(part_field), parting_normal)` sign changes) flags unmoldable regions to the user rather than silently failing — an honest, shippable scope for a hard sub-problem.
- **Multi-material/grayscale export**: sample the material field on the print's voxel grid, export either a labeled multi-material volume or a grayscale-DLP dose-calibration texture (E → grayscale via calibration curve) — directly operationalizes the arXiv:2509.15562 approach, uniquely enabled by material being a first-class field.

## Roadmap

- ~~**M0 — Pipeline proof, no material/sim.**~~ **Done.** Sketch (literal coords, no constraint solver yet) → Extrude/Loft/taper → CSG/`smooth_union` → field graph compiles/evaluates in JAX → marching-cubes mesh → Trimesh export. No UI beyond a scripted demo. **Demo**: `examples/gripper_finger.py` builds a tapered gripper finger, exports a watertight STL, `tests/test_mesh_export.py` asserts `mesh.is_watertight`.
- ~~**M1 — Interactive web editing, still no material/sim.**~~ **Done.** FastAPI + React/Three.js, feature-tree panel, live remeshed viewport, WebSocket edit loop, undo/redo, save/load JSON. **Demo**: build the same finger interactively, drag the taper slider live, reload the saved project. Shader raymarching during drag is deferred — mid-drag remeshing at a reduced grid resolution is already interactive at this model size, so it isn't yet the bottleneck it was scoped to solve.
- ~~**M2 — Material fields.**~~ **Done.** `MaterialAssign`/`MaterialGradient`, material-aware `smooth_union`, preset library, stiffness-color viewport mode. **Demo**: finger with rigid base grading into Ecoflex-00-30 tip. Material is represented as blend *weights* over a palette rather than raw (E, nu, rho), so the discrete constitutive law (Yeoh vs. linear — not interpolable) stays recoverable alongside the continuously-graded scalars. The Voigt/Reuss mixing law is a user-facing parameter on `MaterialGradient`, not a hidden default: for the rigid/soft pairs this tool targets the two bounds differ by >100x, so picking one silently would misrepresent the design.
- **M3 — Tier 1 real-time solve.** Coarse tet + PBD/XPBD, BC nodes authored via viewport face-picking (built on M0's provenance tagging). **Demo**: fix the base, apply a load, watch it bend live.
- **M4 — Tier 2 accurate solve + fabrication export.** `tetgen`/`fTetWild` + warp/SOFA hyperelastic backend, mold generator with parting-surface authoring + undercut warnings, multi-material/grayscale export. **Demo**: accurately solve the finger's pneumatic-pressure-actuated bend, export both an STL and a two-part mold.
- **M5 — Soft-robotics feature library.** `PneumaticChannel`, `BellowsPattern`, `CompliantHinge`/`Flexure`, `FingerActuator` template; Cosserat rod-mode toggle. **Demo**: build a 3-finger pneumatic gripper + rigid palm entirely from the feature library, solve, export STL + molds.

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
│   └── materials/          # M2: material as a co-located second field
│       ├── model.py        # Material value type + literature preset library
│       └── field.py        # MaterialField: palette + per-point blend weights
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
- Each later milestone's own demo (above) is its verification — e.g. M3 verified by watching the live-preview deformation respond to a dragged load parameter; M4 verified by comparing Tier-2 solved deflection against a hand-computed or literature-benchmark cantilever-bend sanity check before trusting mold output.

## Notes for continuing on a CUDA machine

Nothing in the architecture requires CUDA to start — M0 was scoped to run comfortably on a CPU-only laptop. On a CUDA-equipped machine, two things get better for free with no redesign: `jax[cuda12]` accelerates field evaluation/meshing/Tier-1 PBD automatically, and Tier-2 (M4) can default to `warp`'s CUDA path instead of the CPU-only SOFA fallback.
