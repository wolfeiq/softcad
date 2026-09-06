# instructions_mary.md

Build instructions, written after an audit of the repo at `d308abe` (110 sessions, 137 commits).

**The finding that drives this document:** the physics for environment interaction is
finished, tested, and unreachable. `Contact`, `SelfContact`, `payload_capacity` and
`grip_envelope` all exist in `softcad/sim/` and none of them appear anywhere in
`softcad/tree/`, `softcad/api/`, or `frontend/src/`. The roadmap's opening question —
*does this gripper pick the thing up?* — is answerable today by anyone willing to write
Python against the library, and unanswerable by anyone using the app.

So the work below is mostly plumbing, not research. That is the point. Priority order is
by user-visible capability gained per day of work, not by interest.

---

## STATUS AND CURRENT PRIORITY — read this before picking up any P-item

**P0 is done.** Contact and SelfContact reached the feature tree and the UI in commits
`1a09cb8` and `7d1c92b`. `ObstacleContactNode` and `SelfContactNode` are in `NODE_TYPES`,
both are in `BOUNDARY_CONDITION_TYPES`, and both have toolbar buttons and param editors
with the two silent-failure guards. Do not rebuild it.

**The priority order below is superseded.** Mary was asked directly what the tool should
gain first and chose **"make it feel like CAD"** — the sketch workflow, which this document
filed as P2. That is a product decision, not a guess, so it outranks the ordering above.

**The order is now:**

1. **Part 7, Phase A** — sketching. Start with A1, the polygon editor: an afternoon, no
   Python changes, and the largest change in how the tool feels.
2. **Part 7, Phase B** — the cheap honesty fixes. Hours, do them alongside A1.
3. **Part 7, Phase C** — the parametric solve harness. One adapter that unblocks six
   Python-only modules at once.
4. **Part 7, Phase D** — the analysis surfacing (sweep, material table, strain, report).
5. Then P3 (face picking), P4 (hygiene — still all outstanding), P5, P6.

**P1 (grip) is deferred deliberately**, not forgotten — see *What not to build* in Part 7.
Do not ship an absolute payload figure.

Part 7 at the end of this document is the full reasoning, written against a capability
audit of every module in `sim/` and `fab/`. Read it before starting Phase A.

---

## P0 — Contact and SelfContact as feature-tree nodes

**Gap.** `softcad/sim/boundary.py:126` defines `Contact` (rigid obstacle as an SDF, with
Coulomb friction) and `:156` defines `SelfContact`. Both are wired into the solver at
`softcad/sim/xpbd.py:792-797` and exercised by ~9 tests in `tests/test_sim.py`.
`NODE_TYPES` at `softcad/tree/nodes.py:342` lists `FixedSupport`, `AppliedLoad`,
`AppliedPressure`, `Gravity` — and neither contact type. `grep -rn 'Contact' softcad/tree
softcad/api frontend/src` returns nothing.

Consequence: an obstacle cannot be added in the UI, cannot be saved to a project JSON,
and cannot survive a reload.

### Build

**1. `softcad/tree/nodes.py`**

Add a param-described obstacle decoder next to `_sketch_from_params` (`:39`), following
the same shape — this is the precedent for "a JSON-serializable description of a thing
the kernel wants as an object":

```python
def _obstacle_from_params(params: Dict[str, Any]) -> Field:
    """The obstacle an ObstacleContact node holds back.

    Described by parameters rather than taken as a second tree input, so it
    round-trips through project JSON with no new serialization rules. Fields
    are negative inside, which is the sign convention Contact expects.
    """
    kind = params["kind"]
    if kind == "plane":
        # half_space is negative on the -normal side, so point=(0,0,0) with
        # normal=(0,0,1) is a floor: everything below z=0 is solid.
        return primitives.half_space(
            tuple(params.get("point", (0.0, 0.0, 0.0))),
            tuple(params.get("normal", (0.0, 0.0, 1.0))),
        )
    if kind == "sphere":
        return primitives.sphere(params["radius"], tuple(params.get("center", (0.0, 0.0, 0.0))))
    if kind == "box":
        return primitives.box(tuple(params["size"]), tuple(params.get("center", (0.0, 0.0, 0.0))))
    raise ValueError(f"unknown obstacle kind: {kind!r}")
```

Signatures verified against `softcad/fields/primitives.py`: `half_space(point, normal)`
at `:99`, `sphere(radius, center)` at `:33`, `box(size, center)` at `:19`.

Then two nodes. Both subclass `_BoundaryConditionNode` (`:270`), which already passes
geometry through untouched and collects into `document.boundary_conditions()`:

```python
class ObstacleContactNode(_BoundaryConditionNode):
    """A rigid thing in the world that the part cannot pass through.

    Named ObstacleContact rather than Contact because the UI needs to say
    which of the two contact kinds this is, and "Contact" next to
    "SelfContact" in a toolbar reads as the same feature twice.
    """
    node_type = "ObstacleContact"

    def boundary_condition(self):
        return Contact(
            obstacle=_obstacle_from_params(self.params["obstacle"]),
            friction=self.params.get("friction", 0.5),
            stiffness_scale=self.params.get("stiffness_scale", 1.0),
            name=self.name,
        )


class SelfContactNode(_BoundaryConditionNode):
    node_type = "SelfContact"

    def boundary_condition(self):
        return SelfContact(
            thickness=self.params.get("thickness", 1.0),
            exclude_rings=self.params.get("exclude_rings", 2),
            stiffness_scale=self.params.get("stiffness_scale", 1.0),
            name=self.name,
        )
```

Note that `_BoundaryConditionNode.selector()` is unused by both — contact is not a region
predicate. Leave it inherited rather than overriding it to raise; it costs nothing and
the base class is shared.

Register in `NODE_TYPES` (`:342`) and add both to `BOUNDARY_CONDITION_TYPES` (`:369`).
Import `Contact` and `SelfContact` from `..sim.boundary` alongside the existing BC imports.

**2. `frontend/src/components/Toolbar.tsx`**

Add two buttons in the boundary-condition group (after `+ Fix`, around `:225`), matching
the existing `addNode(type, params, [lastId])` pattern:

```tsx
<button
  disabled={!lastId}
  onClick={() => lastId && addNode('ObstacleContact',
    { obstacle: { kind: 'plane', point: [0, 0, 0], normal: [0, 0, 1] }, friction: 0.5 },
    [lastId])}
  title="A rigid obstacle the part presses against"
>
  + Obstacle
</button>
<button
  disabled={!lastId}
  onClick={() => lastId && addNode('SelfContact', { thickness: 1.0, exclude_rings: 2 }, [lastId])}
  title="Stop the part passing through itself — required for a closing gripper"
>
  + Self-contact
</button>
```

Defaults sized to be visible and immediately editable, per the comment already at the top
of `SHAPES`.

**3. `frontend/src/components/ParamPanel.tsx`**

An editor for each. Obstacle needs a `kind` select (plane/sphere/box) switching between
the relevant sliders, plus a friction slider (0 to 1.5). For the plane case, expose it as
a floor height plus an up/down direction rather than as a raw point and normal — nobody
places a floor by typing a normal vector. Self-contact needs `thickness`
and `exclude_rings`.

**Two guards that must be in the UI, not just the docstrings**, because both failure
modes are silent:

- `thickness` below the mesh node spacing lets surfaces pass between samples
  (`boundary.py:172`). Show the current node spacing next to the slider and warn below it.
- `exclude_rings` below 2 makes the part inflate instead of resisting
  (`boundary.py:178`). Make 2 the floor unless the user overrides deliberately.

**4. `frontend/src/components/Viewport.tsx`**

Draw the obstacle. A part sinking into an invisible floor reads as a broken solve. Render
it as a translucent surface from the same param description — a plane as a large quad, a
sphere/box as the corresponding three.js geometry. It does not need to come from the
kernel mesh.

**5. Performance note the UI must surface**

`softcad/sim/xpbd.py:701` forces the numpy backend whenever a `Contact` or `SelfContact`
is present — the XLA kernel has no contact term. So adding an obstacle silently drops the
solve off the fast path. Report this in the solve status line ("contact present — running
on the reference backend") rather than letting the user conclude the tool got slower for
no reason.

### Acceptance

- Add a finger, fix its base, add a floor obstacle, apply gravity, solve → the finger
  rests on the floor instead of passing through.
- Save the project, reload the page → the obstacle is still there.
- Load the `closing_gripper` seed, add self-contact, animate → the fingers stop at each
  other rather than interpenetrating.
- A test in `tests/test_tree.py` that round-trips both node types through
  `Document.to_json()` / `from_json()` and asserts `boundary_conditions()` returns the
  right dataclasses.

---

## P1 — Surface the grip answer

**Gap.** `softcad/sim/grip.py` implements `grip_envelope()` and `GripEnvelope`, and
`XPBDSolver.payload_capacity` converts contact reaction force to holdable mass. None of
it is reachable from the API or UI. This is the tool's headline question and it is
already answered in Python.

### Build

- A WebSocket message type `grip_envelope` in `softcad/api/ws.py`, alongside the existing
  `solve` / `animate` / `compare_materials` handlers. It is a long-running sweep, so use
  the same `asyncio.to_thread` + progress-callback pattern as `_run_animation` (`:340`).
- A results panel showing the envelope: holdable size range, payload in kg per size, and
  — critically — `bracketed` and `trustworthy`. `grip.py`'s own docstring is explicit that
  an envelope with an unfound edge is a statement about the search range, not about the
  gripper. Do not render an unbracketed result as an answer.
- Show `contacting` separately from `holding`. The module warns that conflating them makes
  a gripper look like it works across sizes it cannot pick up. That distinction has to
  survive into the UI or the whole guard was wasted.

---

## P2 — Make "sketch" mean sketch

**Gap.** The sketch → solid workflow is the reason to build parametric CAD rather than a
script, and right now it is two canned shapes and a number field.

- `softcad/sketch/profile.py` — `Sketch` accepts literal coordinate loops only.
- `softcad/tree/nodes.py:39` — `_sketch_from_params` accepts `rectangle`, `circle`,
  `polygon`.
- `frontend/src/components/ParamPanel.tsx:184-192` — renders sliders for rectangle
  width/height and circle radius. **`polygon` has no editor at all**, so the one kind that
  could hold a drawn profile is unreachable from the UI.
- No sketch plane. `extrude` takes `axis: 'x'|'y'|'z'`, so profiles extrude along a world
  axis only; you cannot sketch on a face of an existing solid.
- No lines, arcs, or splines. No constraints — `softcad/sketch/constraints.py` is a
  `NotImplementedError` stub.

Build in this order; each step is usable on its own.

**P2a — a polygon editor.** Click points in an orthographic view to build the loop, drag
to move, delete to remove. Writes `{ kind: 'polygon', points: [[u,v], ...] }`, which the
kernel already accepts and extrudes today. This alone takes the tool from two shapes to
arbitrary profiles and touches no Python.

**P2b — arcs and fillets in the profile.** `Sketch` stores polygon loops, so an arc is a
tessellated run of points plus the parameters that generated it. Keep both: the parameters
so the arc stays editable, the tessellation so `_loops_sdf` is unchanged. Sharp internal
corners in a cast elastomer are tear initiation sites — the library's own defaults already
radius them (`library/actuators.py`), so the sketcher should be able to as well.

**P2c — a real sketch plane.** Replace `axis: 'x'|'y'|'z'` on the sweep nodes with a plane
— origin plus normal plus an in-plane reference direction — defaulting to the three world
planes so existing documents keep working. This is the change that makes the workflow feel
like CAD rather than like posing primitives.

**P2d — constraints.** Fill in `sketch/constraints.py` with `python-solvespace`, as its
own docstring says. Coincident, horizontal/vertical, parallel, perpendicular, tangent,
equal, plus dimensional constraints. Do this last: it is the largest piece and the least
valuable until there is something to constrain.

**Do not** ship P2 while the README still claims a constraint solver exists (see P4).

---

## P3 — Face picking, and the provenance already built for it

**Gap.** Boundary-condition regions are geometric predicates — `half_space`, `box`,
`sphere`, `indices` (`softcad/sim/boundary.py:22`). "Fix this face" is currently "fix
everything below z=5". And `ParamPanel.tsx:317` literally renders
`region: {kind} (edit via the API)` for anything that is not a half-space, which is the UI
admitting it has no editor.

The infrastructure for the real thing is already there and was built for exactly this:
every field node carries a provenance tag from M0 (`softcad/tree/provenance.py`), and the
README states the reason was face-picking and boundary-condition region selection.

### Build

- A `provenance` selector kind: select every node whose nearest surface point came from a
  given feature-tree node id.
- Click-to-select in the viewport, resolving the picked triangle to its provenance tag.
- Keep the existing predicate kinds. They survive remeshing in a way a face id does not,
  and the `indices` kind already warns loudly that index selections do not transfer between
  meshes (`boundary.py:165-175`). Provenance selection should carry the same guarantee —
  that is why it is the right mechanism.
- Give every selector kind a real editor in `ParamPanel`, and delete the
  "edit via the API" fallback.

---

## P4 — Repo hygiene, all of it pre-existing

These are small, and each one is something a new user hits before they reach any feature
above.

1. **Every quickstart command in the README fails on macOS and Linux.**
   `.venv/Scripts/python.exe` is a Windows path. 8 occurrences: `README.md:18,24,25`,
   `softcad/api/app.py:3`, `examples/gripper_finger.py:4`,
   `examples/gripper_finger_mold.py:5`, `examples/material_comparison.py:15`,
   `examples/pneumatic_gripper.py:5`. Use `.venv/bin/python`, or just `python` with a note
   to activate the venv first.

2. **README status line is wrong by 5x.** `README.md:3` claims "107 tests (102 fast, 5
   slow Tier-2 validations)". Actual: 594 test functions, 79 marked slow/solve; the
   WORKLOG's last entry reports 546 passed, 78 deselected. Regenerate this line from a
   real run, and do not hand-write a count again.

3. **README documents two stubs as shipped.** It states sketches use a real 2D geometric
   constraint solver (`sketch/constraints.py` is a stub that says "lands in M1") and that
   dual contouring backs the interactive preview (`mesh/dual_contour.py`, same). M1 is
   marked **Done** in the roadmap. Both stubs are re-exported from their packages, so
   `sc.mesh.dual_contour(...)` exists and raises. Either build them or mark them clearly
   as not built.

4. **165KB of tetgen debug output committed at repo root.** `_skipped.node` (164738 bytes,
   third-largest file in the repo) and `_skipped.face`, added in the session-71 commit
   `751ff9e`. Delete both and add `_skipped.*` to `.gitignore`.

5. **No CI.** A 100-minute suite with nothing running it. Add a GitHub Actions workflow
   running the fast tier (`pytest`, ~3 min) on every push, and the `solve` tier nightly.
   The tiering in `pyproject.toml` was designed for exactly this and is currently unused.

6. **No Dockerfile, no Python lockfile.** Install is `uv venv` by hand against unpinned
   deps.

7. **The backend is single-tenant by construction.** Module-level `store = ProjectStore()`
   (`softcad/api/store.py:105`), in-memory per-record undo stacks, `allow_origins=["*"]`
   (`api/app.py:19`, whose own comment says to tighten it before any real deployment), no
   auth. Fine for local use; blocks anything hosted. Decide which this is before building
   more surface on top of it.

---

## P5 — USD export, and not competing with Isaac Sim

Isaac Sim can simulate soft bodies — PhysX has FEM deformables, cloth and particle-based
soft bodies — and it is genuinely strong at robot-environment contact and grasping. It is
not CAD: no parametric feature tree, no sketch-to-solid, no editable design history, and
no fabrication path at all. Geometry is authored elsewhere and imported as USD.

So the split worth building toward is: **author, materialize and validate here; hand off
for manipulation.** Add USD export next to the existing STL and voxel exports in
`softcad/api/export.py`, carrying the material field and the solved rest state.

Do not reimplement a contact-rich environment simulator. P0 covers the contact needed to
answer fabrication and grip questions, which is a different and much smaller problem.

(This assessment is from knowledge current to roughly mid-2026; check Isaac Sim's current
deformables documentation before committing to the split.)

---

## P6 — The build loop's own instructions

`ROADMAP.md:4714` ("How this gets built") is the rubric the last 110 sessions ran against.
It is five rules, all answering *how do I know this number is right?* — closed forms,
invariance, a second solver, load-ratio plateaus, writing envelopes into code. It is a
good rubric and it caught real bugs. It is also the complete explanation for why
`Contact` was finished and never plumbed: nothing in it points at a user.

The measurable result: sessions 88–110 (21% of the project) are entirely about the
measurement apparatus — noise floors, thread pinning, reproducibility, iteration caps,
substep convergence — with no user-facing capability added. Sessions 99, 101, 102, 106,
108, 109 and 110 each refute a previous session's headline; 110 kills the lead 109
created. Rule 4 generates new questions faster than it closes them and has no termination
condition.

Keep all five rules. Add four:

6. **A finding closes when it is written into the code.** Reopen it only when a specific
   new capability depends on the answer. Without this, rule 4 is an infinite regress.

7. **Every session leaves one thing a user can do that they could not before** — or states
   in its first line that it is a validation session. No more than two validation sessions
   consecutively.

8. **When an assumption would reorder the roadmap, stop and ask.** Delete
   "I am proceeding on the stated assumption for each rather than blocking"
   (`ROADMAP.md:46`). The four questions listed there — what is being built, fabrication
   route, whether measured material data exists, what decision the tool must make — are
   still unanswered after 110 sessions because the rubric instructed the loop never to ask.
   They are worth more than the last twenty sessions combined.

9. **Before committing, every command in the README must have been run on this machine.**
   This one gate catches P4 items 1, 2 and 3 on the first pass.

A physics claim that reaches no user is not a shipped feature. Both halves of that
sentence need to be in the rubric; right now only the first is.

---

# Part 7 — What the tool should let a user do, and the build path

### Context

You are building a soft robot and SolidWorks cannot help you: it is built for rigid bodies
with discrete joints and linear-elastic FEA, and it cannot represent continuous deformation
or hyperelastic materials. That gap is real and softcad aims at it correctly. But using
softcad does not feel like using a design tool, and this document says why and what to do.

**What you told me, which shapes everything:** you are still deciding what the robot is,
you have not picked a fabrication route, you need all four design questions answered (will
it work / what dimensions / which material / how much force), and you do not know what
measuring your own material would involve.

That is the defining constraint. **You need a tool that helps you decide, not one that
certifies a design you have already committed to.** Those are different products. A
certification tool optimises for absolute accuracy; an exploration tool optimises for
letting you try ten things and see which direction is better. softcad's accuracy is
0.71–0.75x closed form in bending — mediocre for certification, entirely adequate for
ranking. The exploration product is the one the physics can already support.

**The finding that explains the whole experience.** The WebSocket exposes four message
types — `solve`, `animate`, `compare_materials`, geometry edits — and HTTP exposes four
export endpoints. Everything else is Python-only:

> parameter sweeps · inverse design · strain and failure margin · curl/sweep angle ·
> grip force and payload · pneumatic fill and vent time · minimum wall · draft angle ·
> shrinkage compensation · the engineering report · material fitting · rod mode ·
> quantitative material comparison · convergence studies

All built, tested, each with a measured accuracy envelope. A UI user reaches none of them.
The app shows a shape that deforms and one number (`maxDisplacement`). **The physics library
is largely finished; the tool around it is not.**

---

## 7.1 — The nine things this tool must let you do

#### 1. Draw the thing — **the gap you chose to close first**

**You should be able to:** pick a plane, draw a profile with lines and arcs, dimension and
constrain it, extrude or revolve it, and change any of it later.

**Today:** the feature tree, rollback, undo/redo and parametric re-evaluation are real CAD
and work properly. The *drawing* does not exist. `Sketch` accepts literal coordinate loops;
the node layer accepts `rectangle`, `circle`, `polygon`; and `ParamPanel.tsx:184-192`
renders sliders for rectangle width/height and circle radius only. **`polygon` — the one
kind that could hold a profile you drew — has no editor**, though the kernel accepts it
today. No sketch plane (extrude takes a world axis), no arcs, no constraint solver
(`sketch/constraints.py` is a stub).

"Sketch" currently means: choose rectangle or circle, type two numbers.

#### 2. Say what it is made of

**Today: works, and it is the best-finished stage.** Ten presets (five cast silicones, TPU,
three rigid plastics, aluminium) with Yeoh/Mooney-Rivlin coefficients. Material is a
co-located field, not a mesh attribute, so a rigid mount grading into a silicone tip is one
continuous field operation. `MaterialAssign`, `MaterialGradient`, Voigt/Reuss mixing and
stiffness-colour viewport are all in the UI.

**Gap:** small. `GET /materials` omits `coeffs`; `materials/fit.py` is Python-only (and
should stay that way for you — see *What not to build*).

#### 3. Say how it is held and driven

**Today: works.** Boundary conditions are feature-tree nodes, so they re-evaluate after a
parameter edit rather than breaking, and both tiers read one list.

**Gap:** regions are geometric predicates, so "fix this face" is "fix everything below
z = 5", and `ParamPanel.tsx:317` renders `region: {kind} (edit via the API)` — the UI
declining to edit its own data. Face picking was designed for in M0 (every field node
carries a provenance tag; the README says face-picking is why) and nothing uses it.

#### 4. Watch it move

**Today: works, and the honest distinction is built in.** `ramp` plays back true static
equilibria — trustworthy for a decision. `dynamic` integrates forward with light damping so
it wobbles — its own module says read it for character, not numbers.

**Gap, and it is a one-line bug:** the UI defaults to `dynamic` (`Toolbar.tsx:85`) and to
`preview` quality (`Toolbar.tsx:84`). **Both defaults select the least trustworthy option** —
`preview` is the tier `compare_materials` outright *refuses* to use for ranking.

#### 5. Measure the thing you actually care about

**Today: none of this reaches you.** This is the largest capability gap, and it is exposure
work, not research.

| You want to know | What computes it | Status |
|---|---|---|
| Will it tear? | `strain.strain_report` → `margin_to(elongation_at_break)` | Python-only |
| How many degrees does it curl? | `curvature.curl_report` (1415 lines of gates) | Python-only — **and should stay suppressed**, see below |
| How hard does it grip? | `grip.grip_envelope`, `payload_capacity` | Python-only *and* structurally unreachable |
| How fast does it inflate/vent? | `pneumatic.fill_report` / `vent_report` | Python-only |
| Has the answer stopped moving? | `convergence.convergence_study` | Python-only |

The solve response carries `maxDisplacement`, per-node magnitude, `converged`, `steps`. No
strain, force, angle, uncertainty or trust flag crosses the socket.

#### 6. Let it touch the world

**Today: the physics is finished and completely unreachable.** `Contact` (rigid obstacle as
an SDF, Coulomb friction) and `SelfContact` are implemented in `sim/boundary.py`, wired into
the solver, covered by tests — and absent from `NODE_TYPES`. `ws.py` never imports them. No
node, so no obstacle can be added, saved or reloaded. Four pieces of plumbing, already
specced as P0 in `instructions_mary.md`.

#### 7. Change it until it is right

**Today: built, well validated, Python-only.** `sweep.parameter_sweep` reports a log-log
exponent — checkable against theory, since structural responses are power laws — plus a
measured noise floor and a `trustworthy` flag that is False when the floor was never
measured. Verified to 6% of closed form. `inverse.solve_for_target` runs it backwards with
three real guards: unreachable targets raise rather than clamp, undetermined answers report
uncertainty instead of sixteen fake digits, non-monotone responses are refused.

**This is the strongest capability in the codebase and the app cannot reach it.**

#### 8. Make it

**Today: partly reachable.** STL, undercut detection, two-part mold (registration pins,
sprue channels) and multi-material voxel export are HTTP endpoints — a genuinely complete
casting path, better than most research groups have.

**Gap: the three checks that decide whether a cast part comes out right are Python-only** —
`fab/wall.minimum_wall` ("is any wall too thin to cast", framed as *the* go/no-go),
`fab/mold.draft_angles` (not even re-exported from `softcad.fab`), and the whole
`fab/shrinkage` scale-factor layer. The API's `MoldRequest.shrink` is a different, cruder
mechanism — a raw SDF offset in mm.

#### 9. Know whether to believe it

**Today: the machinery is exceptional and has zero UI surface.** `Quantity` refuses to be
constructed without a basis, renders unchecked numbers as `**[NOT CHECKED]**`, and treats
unknown as failure rather than pass. `TIER_ENVELOPES` carries each tier's measured fraction
of closed form as data. `Report.certifiable` is False for an empty report, because a vacuous
`all()` would make the emptiest document the most certifiable.

Every analysis module returns a `trustworthy` flag defaulting to False when the corroborating
measurement was not run. **This is the best thing about the project and no user has seen it.**

---

## 7.2 — Build path

You chose **make it feel like CAD** first. Committing to that, with one note: sketching is
where the tool *feels* broken, and stages 5/7 are where the *answers* live. The plan below
front-loads the cheap sketch wins so you feel the change in days, then interleaves the
analysis exposure rather than waiting weeks for it.

#### Phase A — Sketching (your priority)

**A1. Polygon editor — start here.** An afternoon, and the single biggest felt change. The
kernel already accepts `{kind: 'polygon', points: [[u,v], …]}` and extrudes it today; the
only missing piece is a UI. Click points in an orthographic view to build a loop, drag to
move, delete to remove. **Zero Python changes.** Files: `frontend/src/components/ParamPanel.tsx`,
a new `SketchCanvas.tsx`.

**A2. Arcs and fillets.** `Sketch` stores polygon loops, so an arc is a tessellated run plus
the parameters that generated it. Keep both — parameters so it stays editable, tessellation
so `_loops_sdf` is untouched. Sharp internal corners in cast elastomer are tear-initiation
sites; the library already radiuses them, so the sketcher should too.

**A3. Real sketch planes.** Replace `axis: 'x'|'y'|'z'` on the sweep nodes with origin +
normal + in-plane reference, defaulting to the three world planes so existing documents keep
working. This is the change that makes the workflow feel like CAD rather than posing
primitives. Files: `softcad/fields/sweep.py`, `softcad/tree/nodes.py`, `ParamPanel.tsx`.

**A4. Constraints — defer deliberately.** `sketch/constraints.py` should stay a stub for
now. `python-solvespace` is a separate project, and nothing else in this plan needs it. Do
it once A1–A3 are in your hands and you know what you actually want to constrain.

**Do not ship A1 while the README still claims a constraint solver exists** (it does, and
`sketch/constraints.py` is a stub — see the hygiene items in `instructions_mary.md`).

#### Phase B — Cheap honesty fixes (do alongside A1, hours not days)

- **Flip the two defaults.** `animateMode` → `'ramp'`, `quality` → `'accurate'`
  (`Toolbar.tsx:84-85`). Currently both point at the least trustworthy option.
- **Plug a live mis-signal.** `GripperNode` is in `NODE_TYPES` and placeable today, and
  `actuators.gripper()` raises its "will not grip — 7.4x short" `RuntimeWarning` **into the
  server log**. A user places a gripper and never sees it. Route library-node warnings into
  the document as node-level notes.
- **Demote or gate `tier2_p2`.** It sits in the quality dropdown beside `preview`, but its
  own envelope records a seed part at **175 CPU-minutes**, and `ws.py` caps it at
  `TIER2_MAX_ITERATIONS = 40`. The likely outcome of clicking the most-accurate-sounding
  option is a long wait ending in `converged: false`.
- **Persistent envelope strip** near the solve controls. `TIER_ENVELOPES[…].summary()`
  already returns the line; caveats behind a disclosure triangle. Zero new prose.

#### Phase C — Infrastructure that unblocks six modules at once

**C1. The parametric solve harness — one function, six modules.** Every deferred analysis
takes a *callable*, not a document: `parameter_sweep(solve_at, …)`,
`solve_for_target(solve_at, …)`, `convergence_study(solve_at, …)`, `grip_envelope(close_on, …)`,
`actuator_curve(solve_at, …)`, `cavity_compliance(volume_at, …)`. **Nothing in the repo can
build that callable from a `Document`.** That single missing adapter is the entire reason six
modules are Python-only. `Document.from_json(doc.to_json())` already gives a lossless deep
clone (`store.py:29` proves it). The harness is: clone → `set_param` → `compile` →
`boundary_conditions()` → solve → extract a named scalar. New file: `softcad/sim/harness.py`.

Ship with it a **named response registry** (the UI needs a vocabulary for "which scalar"),
and make the **alternate-resolution second solve default-on**. That second point is
load-bearing: `SweepResult.trustworthy` is False whenever `alternate is None`, so an
optional second solve means *every result in the UI reads NOT CHECKED*, and users learn to
ignore the mark within a day — training exactly the behaviour `report.py` exists to prevent.

**C2. Generic analysis transport.** Two message types, not ten:

```
→ {type: "run_analysis", kind, params, request_id}
← {type: "analysis_progress", request_id, done, total}
← {type: "analysis", request_id, kind, quantities[], series[], overlays[], envelope, certifiable, notes[]}
```

`quantities` is `Quantity` verbatim — its no-empty-basis guard then travels to the wire for
free. `series` carries curves `Quantity` cannot (plot the sweep *and* its alternate-resolution
trace; the gap between them **is** the noise floor, made visible). Three changes to
`report.py`: add `to_dict()` on both classes without weakening validation; let `tier` accept
a non-solver envelope (add `TIER_ENVELOPES["geometry"]` rather than making it optional, so
"no report without a stated envelope" survives); add `location` to `Quantity` so
`strain_quantities` stops encoding coordinates in prose.

**The frontend must never construct a `Quantity`** — the four adapters are functions
precisely so a caller cannot pick the flattering flag.

**C3. Async job dispatch.** `handle_ws` is a single `while True: receive_text()` loop
awaiting `_handle_message` inline. Fine for a seconds-long solve; a sweep is 2N solves —
minutes during which the socket cannot process anything, so **cancel is structurally
impossible**. Dispatch into `asyncio.create_task` with a per-project cancel token; the
progress pattern at `ws.py:186-192` generalises directly.

**C4. Retain the last solve on `ProjectRecord`.** `_send_solve` computes `mesh` and `result`,
sends JSON, drops both — and `strain_report` needs exactly `mesh.vertices`, `mesh.tets`,
`result.positions`. One attribute plus invalidation on `set_param`. Cheapest item here.

#### Phase D — The answers (all parallel once C lands)

1. **Parameter sweep UI.** The highest-value item in the repo. It converts "what dimensions?"
   — which the tool cannot answer absolutely — into "how does the response scale?", which it
   can. The exponent is falsifiable against theory independent of solver accuracy.
2. **Quantitative material comparison table.** A ratio on a *fixed* mesh, so the systematic
   tier error cancels almost exactly. The animated variant is already wired; this is a table
   renderer.
3. **Strain margin.** The honest form of "will it work" — not force magnitude, but
   `margin_to(elongation_at_break)`. Surface peak **location** (trustworthy) and peak
   **magnitude** (usually not) separately; that split teaches more than either number.
4. **Report export.** What makes 1–3 survive leaving the screen. Without it a user
   screenshots a number and every caveat evaporates at the moment it gets shared.

Then: inverse design (**after** sweep — its `response_noise` should come from a sweep's
measured `noise_floor`, and a user who hasn't seen the curve can't pick sensible bounds),
`minimum_wall` + `draft_angles` panels, real shrinkage compensation replacing
`MoldRequest.shrink`, fill/vent time.

#### Phase E — Gated

Contact/SelfContact nodes → grip envelope. Sequential and four levels deep; gate on physical
validation before showing anyone a force.

---

### What not to build

- **Curl / "will my finger close."** The most tempting thing in the repo and the most
  dangerous. 0.204 vs ~3.0 deg/mm is 15x short, but the shortfall is **not cleanly
  attributable** — linear tets cannot bend a thin wall, so an unknown share is solver rather
  than design. A user gets a number that could mean "your design is impossible" or "our
  solver can't see it." If ever shipped: as a **ratio between two of your own designs**,
  absolute suppressed, gated on `curvature.designs_are_distinguishable`.
- **Payload capacity in kg.** `grip_envelope`'s own docstring records every size reporting
  `holding`, including a 30 mm bar in a 24 mm gap.
- **Absolute deflection as the headline.** Already shipped and already the most quotable
  thing on screen. Pair it with the mode-labelled band; the project explicitly has not
  resolved where a mixed-mode part sits between 0.71–0.75x and 0.955x.
- **A material-fitting UI.** You said you're unsure what's involved — a fitting UI demands
  uniaxial test data you don't have. Presets plus the comparison table is the right answer;
  `materials/fit.py` is correct to stay a Python API. *(What it would involve, for later: a
  dumbbell specimen pulled to ~200% strain on a tensile tester, force and extension logged.
  `fit_uniaxial` then fits Yeoh coefficients in one least-squares solve.)*

### How trust marks should surface

The failure mode is **habituation**, not under-warning. Mark inline next to the value, never
in a separate panel — a footnote does not travel with a copied row. Unchecked should read as
*incomplete* (grey), not *dangerous* (red). **Make the mark actionable**: the dominant reason
for `trustworthy=False` here is that the corroborating measurement was not run, so the mark
should carry its fix as a button ("Run second resolution"). A mark you can click is a task; a
mark you can only read is nagging, and nagging gets tuned out. **Don't block interaction —
block extraction**: fire the `certifiable=False` banner at the export/copy boundary, the one
moment worth interrupting.

### Verification

- **A1:** draw a five-point polygon, extrude it, confirm the mesh matches the drawn profile;
  save and reload, confirm the points round-trip through project JSON.
- **A3:** existing seed projects (`gripper_finger`, `pneumatic_gripper`) must open and solve
  unchanged — sketch planes default to the world planes.
- **B:** place a `Gripper` node and confirm the "will not grip" warning appears in the UI,
  not just the server log.
- **C1:** harness round-trip — clone a document, set a param, solve, and confirm the result
  matches an equivalent hand-built solve. Add to `tests/test_tree.py`.
- **D:** sweep a cantilever thickness 8→22 mm and confirm the exponent lands near −2.9
  (the composite bending+shear value, already verified in `sim/sweep.py`); confirm
  `trustworthy` is False when the alternate resolution is skipped.
- Run `pytest` (fast tier, ~3 min) throughout; `pytest -m solve` before merging anything
  touching the solve path.
