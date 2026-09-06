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
