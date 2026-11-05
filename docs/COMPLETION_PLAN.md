# Softcad: patch and completion plan

Prepared 2026-10-14 from the 2026-09-27 repository audit and the changes in queue #309.

## Outcome and scope

Build the complete soft-robotics design tool described in `PRODUCT.md`, the approved phased plan, `instructions_mary.md`, and the current agenda in `ROADMAP.md`. The working path is **describe → model → internals → actuate → simulate → validate → optimize → control → fabricate → measure and improve**. The 2026-11-05 user decision makes a three-chamber soft arm the first complete application, with a qualified PINN fast model alongside reference physics and physical measurements; see [v1 scope and acceptance](V1_SCOPE.md). Swimming/locomotion and the other documented morphologies and physics remain part of the eventual product.

Preserve existing capabilities throughout. Guided workflows and an organized All tools workspace must both remain available. A new screen does not replace a working solver, editor, analysis, export or scripting function. Existing JAX, XPBD, rod, Tier 2 and P2 implementations stay useful parts of the system. No framework rewrite is a prerequisite.

This is an execution plan, not a declaration of readiness. The current app is useful for geometry, selected structural analyses, fabrication exports and static swimmer hydrostatics. It does not yet deliver the complete product. In particular, static flotation is not swimming simulation; an animation playback rate is not physical actuation speed; sensitivity at one material fraction is not a topology optimizer; and USD asset export is not controller export.

## What remains, and how it is tracked

V1 arm implementation has started: #333 supplies persistent parametric arm geometry,
independent chamber pressures, fixture/payload assumptions and a structural preview
with mesh closure checks. See the [v1 implementation checkpoint](V1_SCOPE.md).
This is not a promotion of an entire milestone or evidence of physical accuracy.
The #334 bench packet now carries a revision-specific load case, available
simulated tip coordinates, measurement templates and a new-specimen protocol.
The #335 arm workbench exports nominal tooling and runs the reference, fast-model,
calibration and offline tracking workflows. Physical builds, independent trials
and release qualification remain open. See the pilot results and limitations in
[the v1 scope](V1_SCOPE.md).

The linked audit contains 144 requirement rows: **13 Ready, 59 Partial, 67 Missing and 5 Requires external evidence**. Rows overlap where the source documents overlap and differ greatly in effort. These counts are neither distinct feature counts nor a completion percentage. Many Partial/Missing rows also require measurements before their predictions can be validated.

| Requirements and implementation evidence | Scope |
| --- | --- |
| [Describe, soft body and internals](readiness/stages-1-3.md) | Stages 1–3, differentiability commitment, Mary's sketch and picking requirements |
| [Actuation, simulation and validation](readiness/stages-4-6.md) | Stages 4–6, interactive behavior and fidelity requirements |
| [Optimization, control and fabrication](readiness/stages-7-9.md) | Stages 7–9, history, data, imports, exports and scripting |

Each row states the present evidence and missing acceptance criteria. Keep these ledgers current when a feature ships. Use `.claude/queue.json` for small executable tasks linked to ledger IDs; do not create a second conflicting bug queue. The old queue needs reconciliation before its task count is used as a workload estimate.

Source precedence: current user instructions and approved decisions control implementation; current agenda headers supersede historical roadmap entries. The approved plan at `C:/Users/mothe/.claude/plans/ok-yes-gp-step-gentle-panda.md` preserves existing solvers, chooses fixed-grid density for the differentiable design path and historically prioritized swimmers. The 2026-11-05 v1 decision supersedes that first-application priority without deleting the broader scope. PRODUCT's historical stack proposal does not authorize deleting those implementations. Formerly deferred items remain in the full completion scope.

## Delivery order

The milestones below track the full product. For the first release, deliver the
bounded cross-stage workflow in [V1_SCOPE.md](V1_SCOPE.md): scoped P0–P5 and
P7–P9 work, with P6 retained for later delivery. A complete v1 does not mean all
milestones or readiness rows are complete. Physical data collection precedes
PINN acceptance, optimization qualification and physical control acceptance.

| Milestone | Deliverable | Prerequisites to start | Exit evidence |
| --- | --- | --- | --- |
| P0 | Trustworthy software baseline and complete command access | Current checkpoint | Reproduced defects fixed; feature inventory preserved; focused and release regression gates pass |
| P1 | Persistent design intent, environment and revision identity | P0 | Create/save/reload/edit/undo round-trips; analyses and exports identify the exact input revision |
| P2 | Complete authoring and typed internals | P1 | Editable feature examples round-trip and regenerate; supported selectors and imports work in UI/API |
| P3 | Batch materials and the measurement loop | P1; physical measurements for validation | Versioned measurements, fit quality/identifiability and prediction-versus-measurement reports |
| P4 | Complete fabrication preparation | P2; P3 for calibrated process values | Reproducible manufacturing package regenerated from a changed design and checked on a real build |
| P5 | Physical actuation and dynamic structural validation | P1, P2, P3 | Coupled pressure/structure, material time response and failure analyses pass reference cases |
| P6 | Swimming and environmental simulation | P5; specialized backends for high fidelity | Validated swimmer scenarios and qualification by regime; other planned environments implemented |
| P7 | Differentiable inverse design and optimization | P2, P4, P5; P6 for locomotion objectives | Derivative checks, objective improvement, manufacturability and independent re-solves |
| P8 | Interaction, reduced models and control | P5; P6 for swimming; P7 where optimization is used | Measured interactive behavior, validated control models and regenerating controller exports |
| P9 | Complete release and full-spec acceptance | All milestones | Every ledger row closed with evidence; reproducible install and full user journeys validated |

The table gives the order to start work, not a demand to serialize every milestone. P2 authoring, P3 data infrastructure, and P4 fabrication can overlap once their shared schemas are stable. P5 needs the P2 feature/schema foundation, not completion of P2's inverse rest-shape workflow. Likewise P7 needs P4's fabrication constraints, not its final deformed demolding validation. P2's rest-shape acceptance closes after P5/P7; P4's deformed-state acceptance closes after P5. These later gates must remain open while their foundation work ships. Physical data collection starts early. Licensing/validation-tier preparation starts during P0 and must complete before release or a dependent backend change. Heavy numerical validation runs one process at a time on this machine.

## P0 — repair trust, preserve features, establish the baseline

1. **Checkpoint #309.** The existing rod, minimum-wall and percentage-shrinkage routes gain UI access with applicability, input checks, errors and stale-result protection. The animation displacement legend is corrected. Prior export buttons and analysis paths remain. Verification and its limits are recorded in `WORKLOG.md`; this checkpoint does not complete P0.
2. **Repair freeboard/draft qualification (#246).** The reporting repair preserves signed scalar estimates and now carries sampled extents, root bands, shell checks and observed ranges through the API, guided UI and retained reports. Reference cases cover near-neutral boxes, cones, oblique axes, missed thin features and partial-cell fallback. Negative freeboard no longer reads as above-water clearance; grid differences are separate from total physical uncertainty, which remains unknown. Draft/freeboard and waterline height remain unverified rather than gaining a pass from grid agreement. This closes the reporting/qualification defect, not geometric integration accuracy: establishing a validated field/domain contract and a physical error bound remains necessary before these estimates can certify clearance. Verification is recorded in `WORKLOG.md`.
3. **Repair waterplane/GM qualification (#262, related #263/#265).** Supported convex polyhedral solids with uniform authored density now use coherent clipped-volume, centroid and polygon-waterplane calculations. Independent references cover stable/unstable boxes, V hulls, hard chines, near-neutral bodies and oblique axes at the requested fluid density. The API, guided UI and retained reports distinguish numerical model qualification, sampled-sign consistency, equilibrium alignment and unvalidated physical capsize resistance. Generic fields, curves, unions and cavity-bearing hulls retain signed sampled readings without a magnitude qualification; the legacy drift guard remains a diagnostic only. The narrow-stalk regressions demonstrate why grid/section agreement cannot establish accuracy. This repairs the qualification defect within an explicit supported model, not the entire hydrostatic coverage requirement: extending coherent qualified calculations to curved and cavity-bearing swimmers remains necessary. Verification is recorded in `WORKLOG.md`.
4. **Repair material-comparison qualification (#61, #64).** Carry per-frame convergence and validity through ramp/comparison/report paths. A fitted material alone cannot certify an unconverged solve. Exit: an under-iterated comparison cannot receive the successful qualification of a converged one; iteration-budget behavior is visible and tested. The repair retains the interactive 25-step cap, carries each frame's numerical-rest verdict and iteration count, and exposes result notes in playback. This is a convergence prerequisite, not physical validation or completion of the shared qualification contract in #184. Verification is recorded in `WORKLOG.md`.
5. **Unify result identity, qualification and job coordination gradually.** Resolve the repeated per-route trust problem described in #184 using an explicit result contract: input revision, solver/settings, convergence, applicability, calibration provenance and uncertainty. Convert one route family at a time while preserving existing fields and exports. The #310 coordinator now gives computational HTTP exports and WebSocket calculations shared project admission, document snapshots and one numerical executor. Cancellation suppresses results while retaining busy state until native work drains. The app exposes project-wide status/cancellation, guards downloads against changed inputs, and observes jobs from other viewers. Legacy WebSocket clients retain their message sequence; the app opts into job-state notifications. The #313 foundation adds durable current-input identity across restarts; named revision history and the complete qualification contract remain P1/#184 work. The #310 checkpoint still carries unfinished numerical release validation, recorded in WORKLOG.md. Verification is recorded in `WORKLOG.md`.
6. **Reconcile the old queue.** Reproduce high-severity findings first, close duplicates against actual commits, and retain unresolved evidence. Do not let minor audit wording tasks indefinitely displace product delivery. Keep a feature-access inventory covering guided and advanced UI, API and Python paths.
7. **Refresh the validation baseline.** Run default tests in bounded serial batches as needed, then the resumable full solve/slow validation explicitly for numerical readiness. Record commit, environment, selected tests, skips and results; old passing counts do not validate new code. This full baseline is a prerequisite for the already-approved fTetWild migration (#6), followed by equivalent tests and remeasurement of accuracy envelopes. Check the actual dependency licences when executing the migration; do not remove working Tier 2 first.

The #70 validation runner freezes default-tier node IDs, serial file groups
and source/runtime identity, with recoverable checkpoints and explicit skipped
outcomes. This supplies validation infrastructure only: collection and runner
regressions do not complete the current-source numerical release gate (#310).
Historical partial batches cannot be combined across later source changes.
See `DEFAULT_GATE.md` and `WORKLOG.md` for usage and remaining acceptance.

## P1 — connect the stages with persistent design data

The #313 foundation adds a versioned, editable design brief and durable current-input revision identity. Describe preserves its structured intent, legacy projects retain unknown requirements, and saved water/depth feed existing static checks with explicit overrides. Jobs, results and export responses carry the input identity. The #314 increment adds persistent named document checkpoints, feature/brief differences, original JSON download and restoration with an automatic backup of replaced inputs. The #316 increment adds independent named editable variants, comparison, guarded head downloads and switching that preserves outgoing inputs and per-variant session Undo. These establish persistence and stale-result protection; automatic merging, batch identity, target-shape imports and physical environment models remain open. Validation and remaining release gates are recorded in `WORKLOG.md`.

- Version the project schema for requirements, morphology, target shape, performance targets and units, fabrication route, tether presence/length, fluid type/depth/current and mission conditions. Keep editable requirements distinct from claims about the current geometry: editing a body may invalidate a target's achieved status without deleting the target.
- Add a visible Design brief/environment editor; populate it from Describe and existing projects through backward-compatible migration. Include the existing structured choices and later text/curve/sketch/mesh input. Imported text produces reviewable typed requirements and editable features; an unavailable interpreter must not silently choose a different design.
- Bind analyses, sweeps, manufacturing packages, datasets and controllers to a stable design revision and material-batch revision. Mark downstream artifacts stale on relevant changes, including edit → undo, project switching and reconnect.
- Add durable saved revisions, named branches/variants and parameter/feature differences. Keep current undo/redo. Provide explicit recovery when loading an invalid or newer schema.

Exit: a swimmer's brief survives create → save → restart → edit → export. Every emitted result identifies its inputs; no old project or revision can supply a current result. A target failing validation is visible, not overwritten as achieved.

## P2 — complete geometry, materials authoring and internals

The #317 increment exposes a centered Shell feature in the tree and app. It retains the source material and uses the existing field-band operation. Thickness is a metric wall distance only where the source is a signed-distance field; a large thickness can eliminate the cavity, and sampled meshes can miss thin bands. The #318 increment adds persistent linear/circular patterns, material-coordinate repetition, nested occurrence picking and source-wide or individual-copy selectors. Removed occurrences retain repairable selectors. Interactive authoring has a conservative 64 expanded-leaf evaluation budget; repeating boundary-condition or rigid-inclusion metadata remains unsupported and is refused. The #321 repair gives supported primitive-based patterns complete authored envelopes before automatic meshing, with actual HTTP STL part-count regressions. Unknown sketch-derived/warped fields retain heuristic bounds and finite-resolution coverage remains limited; this does not add multi-body simulation or physical qualification. General edge fillets and wider P2 work remain open. Validation and release-gate limits are recorded in `WORKLOG.md`.

The bounds change also exposed a mass-reporting qualification defect: agreement between two partial-cell grids and a clear sampled shell do not verify integration error. The #321 reporting correction preserves mass, volume, density and centroid estimates and their observed grid differences, while leaving total uncertainty and physical validity unknown. It uses a separate mass-sampling envelope without an asserted accuracy band. Numerical release validation remains a separate gate.

The #326 increment adds nominal OBJ export in both workspaces, preserving existing formats. Its shared-job route records admitted revision/variant/source provenance and explicit mm/Z-up coordinates; it excludes material fields, animation and parametric history. Actual separated-box extraction and serialization checks are recorded in WORKLOG. STEP remains explicitly unsupported; broader mesh interchange and release acceptance remain tracked in X.5.

- Finish sketch arcs and fillets as editable entities, constraints and dimensions with under/over-constraint reporting. Select a suitable constraint-solver dependency only after checking licence/distribution compatibility. Preserve arbitrary sketch planes, historical axis conventions, polygon editing, provenance picking and predicate selectors. For mesh-index selection, require mesh identity rather than making an unsafe raw list editable.
- Expose missing shell/pattern/fillet operations as persistent feature nodes and UI tools. Add mesh import with units, placement, validity diagnostics and an explicit imported-mesh feature. Imported CAD is allowed to remain nonparametric. Add agreed mesh export formats; STEP remains an explicit optional exception until there is a suitable boundary representation.
- Complete graded/multi-durometer/lattice material authoring; give live mass/volume/density/cost feedback appropriate to the available material and price data. Build the fixed-grid density representation separately from conforming validation meshes.
- Add typed tendons/routes/anchors, fiber directions, sensor elements and wiring, DEA electrodes, SMA wires and magnetic domains. Persist and edit unsupported actuator metadata with explicit solver coverage; a type label does not count as implemented physics.
- Extend inclusions with editable interlocks, insert-cast/fixturing intent, seal/gland and wire/tube egress/strain relief. Add explicit cavity state and buoyancy/ballast elements; proposed ballast must be applicable to the feature tree and rechecked afterward.
- Implement design-in-actuated-frame/rest-shape recovery once P5 can validate the inverse mechanical problem. This item remains open when the ordinary feature editor ships.

Exit: representative pressure finger, reinforced/tendon arm, instrumented swimmer and multi-material part are editable, serializable and regenerating. Each feature's physics/fabrication coverage is visible. Geometry changes preserve intended selectors or give actionable repair errors.

## P3 — material batches and measurement-driven validation

The #320 increment adds a saved CSV batch-to-fit workflow: explicit units, specimen identity and exclusions, immutable revisions and fits, measured-versus-fit training plots, model/seed/source evidence, review acknowledgement, bundles and stable comparison identities. Imported fits require a local refit before comparison. Catalog data survives geometry edits, checkpoints, variants and restarts. A regression repairs the stress scaling of conditional coefficient covariance. The new workflow preserves raw-array fitting and presets; it does not implement general fitted-material assignment or establish physical/held-out validation. See `docs/MATERIAL_BATCHES.md` and `WORKLOG.md` for usage, evidence and remaining gates.

The #325 increment evaluates frozen coefficients against another saved material curve, retaining every row, signed residuals, per-mode errors, extrapolation and known overlap evidence. Immutable reports, downloads and schema-2 bundles retain exact input identities through restart and import. Same-batch replay is explicit; imported/unreviewed fits remain usable for inspection without changing comparison eligibility. This supplies the curve-evaluation software path; experimental independence, physical validity, general feature assignment and post-build mechanical observations remain open.

- Ship a documented affordable test protocol and versioned batch/build dataset schema: specimen geometry, units, test mode, equipment, calibration, temperature, cure history, raw samples, uncertainty and exclusions. Add import/preview/validation, batch selection, and measured-versus-predicted plots.
- Expose the existing fitting and identifiability tools in the app. Extend only where required for hyperelastic fits through the measured strain range, break-strain distributions, Prony relaxation, Mullins/damage, permanent set, material–surface friction, permeation and thermal/cure properties. Keep fitted, literature, assumed and measured quantities distinct.
- Store replicate variation and uncertainty; propagate it into the analyses that consume it. Do not invent population distributions from one sample or extrapolate a calibrated range without qualification.
- After a fabricated build, ingest shape/deflection/pressure/burst/failure-cycle observations. Compare against the saved prediction, refit with version history, evaluate held-out data and retain failures. Build reproducible offline dataset generation for future reduced models and surrogates.

Exit: the same measured batch can be imported, fitted, used in a design, exported with provenance and compared with a held-out experiment. Software/data-flow acceptance can finish before measurements arrive; physical-validation rows remain open until real evidence exists.

## P4 — complete fabrication planning and regeneration

The #323 increment adds saved nominal two-part mold recipes and editable registration pins, including axis-correct pin construction, sibling-preserving draft settings and exact variant admission. Mold ZIPs retain both halves and the existing report and add a manifest of admitted inputs and member hashes. The app exposes saved-only checks/exports with stale-form and job guards; the legacy explicit-request API remains available. This is a partial fabrication foundation, not a complete manufacturing package or physical fit/release qualification. See `docs/MOLD_RECIPES.md` and WORKLOG.md for validation and remaining gates.

The #324 increment exposes manual straight sprue/vent channels through those saved recipes and the existing subtraction kernel. A nominal construction preview shows saved pins, channels and the parting plane without changing source geometry or picking. Explicit nested schema 3 and manifest schema 2 retain channel inputs while historical recipes and legacy exports remain compatible. Role labels do not add flow physics: automatic high-point placement, sizing rules, connectivity and physical casting validation remain open.

The #330 increment adds optional linear/volumetric percentage compensation to saved mold exports with an explicit world-space center. Nested schema 4 and manifest schema 3 preserve the inputs, scale basis and unknown calibration. Compensation enlarges the cast-part field before the distance offset; the plane, pins, channels and clearances remain in saved world coordinates. Positive compensation with declared rigid inserts is refused because constrained shrinkage is unsupported; zero/off and legacy insert exports remain. Protocol and analytic point checks are recorded in WORKLOG; real meshing, browser acceptance and physical cure/fit remain separate gates. This does not complete the manufacturing package.

The #319 increment adds saved nominal mold draft-check settings, shared-job execution and revision-pinned JSON reports in Edit & export. Signed minimum, median, fifth percentile, sample fractions and missing-evidence counts remain visible. Invalid normals, invalid field samples, empty sampling and ambiguous parting-plane samples leave the threshold verdict unknown. A percentile meeting the requested angle is only sampled evidence; physical release, complete surface coverage and deformed demolding remain unverified. Settings participate in Undo, saved revisions and variants; computed reports remain session-only. The existing mold export, undercut and wall controls remain separate. Broader fabrication preparation and the release gates remain open; validation is recorded in `WORKLOG.md`.

- Make the selected fabrication route constrain design choices and validation, rather than only select an export button. Preserve STL, USD, multi-material slices and mold ZIP exports.
- Complete mold parting choices, registration pins, screw bosses, core assignment/removal method, sprues, vents and draft checks. Existing Python/API pieces must gain usable controls before replacement algorithms are considered. Add high-point vent/sprue sizing and route-specific negative geometry with visible assumptions.
- Plan multi-durometer pours and bond layers, rigid insert placement/fixturing, seals/glands at egress, potting/encapsulation and assembly order. Generate a bill of materials and material-volume estimate, with cure times tied to actual process/batch data.
- Add printer calibration import for grayscale-DLP and expose it only with valid measured calibration. Keep linear/volumetric shrinkage percentages distinct from geometric mold offsets. Evaluate deformed-state clearances, wall thickness and demoldability using P5 results when required.
- Produce a versioned manufacturing package: geometry, mold/core files, checks, BOM and step-by-step assembly sheet. Regenerate it after a design or material/process change, showing what changed.

Exit: fabricate one documented reference part from the generated package, capture assembly/demolding issues and feed measurements into P3. Software generation is complete only when all supported routes retain coherent units, material/insert identity and revision information.

The #332 increment adds saved printer/resin/process calibration intake, unit review and grayscale-DLP slice export in the app. Explicit schema 5 retains draft/mold siblings and the exact source CSV. Revision-bound ZIPs contain actual grid conventions, calibration/source/member hashes and unknown physical validation. Saved exports refuse out-of-range sampled moduli, empty sampled interiors and declared inserts, with visible voxel/slice workload limits. This supplies the calibration-input software path; actual printer compatibility, measured response and spatial/physical acceptance remain open. See `docs/DLP_CALIBRATION.md` and WORKLOG.md.

## P5 — physical actuation, dynamics and structural safety analyses

The #68 repair exposes revision-bound authored-material advisories before Solve and Animate. It identifies constituent candidates above Tier 1's existing stiffness threshold without sampling their occupied region or claiming physical applicability. The UI distinguishes the selected static tier from Tier-1 animation and describes the current inclusion-mask difference; it preserves every launch choice and the existing result diagnostics. Unknown inputs and stale information remain unknown. This usability repair does not change solver physics, validate stiff materials, or resolve animation's missing inclusion handling (#76).

The #322 increment makes the existing structured mesher's largest-component selection explicit. Observed component/tetrahedron counts and rest-state geometric volumes reach live results, retained reports, baselines and USD exports. Known removal withholds whole-design qualification while preserving numerical convergence and values. Animation uses the retained tetrahedral shell when bodies were removed; the full source remains in the editor. Unknown selection and finite-grid coverage remain unknown. This does not add multi-body mechanics or complete P5; see `docs/SIMULATION_SCOPE.md` and WORKLOG.md for evidence and pending numerical gates.

- Add independently addressed chambers, manifolds, supply/valve topology and actuation schedules. Implement the planned nozzle-flow and tube-loss laws with regime checks and conservation tests. The current laminar RC fill estimate remains available; it does not satisfy the complete valve/network requirement.
- Couple chamber mass/pressure/volume to structural motion over physical time. Add the material time-response models supported by P3 data. Verify timestep/refinement behavior and energy/mass balance; keep playback speed separate from actuator-rate inputs.
- Implement tendon forces/friction/binding, fiber anisotropy, and the documented active-material models using suitable validated backends. Expose what each solver supports and refuse unsupported loads rather than silently ignoring them.
- Complete validated contact/self-contact, payload/gap scenarios, deformed wall/clearance checks, interface strain coverage and sensor response. Add calibrated burst/depth/collapse, bond/delamination/leak, cycle-life/fatigue, creep/permanent-set, permeation and thermal-limit analyses. A stress hotspot alone is not fatigue life or delamination probability.
- Extend the validation tier with the approved FEBio/other constitutive adapters where justified; preserve existing solvers and comparison baselines. Define jobs, cancellation, supported features and result import before exposing a backend.

Exit: analytic and published/reference cases plus appropriate physical measurements establish each model's operating range. Reports tie margins to the named batch, scenario, solver and revision; unsupported or uncalibrated cases cannot display an unconditional pass.

## P6 — actual swimming and other environmental physics

1. Build a qualified submerged tier: hydrostatic loading on the relevant shape, drag, added mass, fluid-relative motion, currents, depth and Reynolds/regime estimation. Validate forces and motion before presenting a predicted swimming speed.
2. Add independent actuator schedules, antagonistic pairs and swimmer gait parameters. Implement a qualified slender-body thrust estimate where applicable and test net motion/energy over cycles. A gait preview without coupled forces does not complete this step.
3. Add an asynchronous full two-way FSI backend with conservative transfer, validated reference cases, result import and scrubbable flow/wake/vorticity playback. Use its results and measurements to assess the cheaper tier. Select the exact adapter through a bounded technical/licence evaluation at implementation time.
4. Implement the remaining planned environments: granular RFT plus accurate DEM, crawling/burrowing scenarios, and thermal/SMA/cure cases. Add uncertainty and measured coefficients. Swimming priority changes the order, not their inclusion in the final scope.
5. Train the documented FSI/neural surrogate only after P3's dataset and qualified higher-fidelity models exist. Require held-out validation and out-of-domain refusal.

Exit: a specified swimmer can be simulated under a defined gait and environment, compared against higher fidelity and physical measurements, and reported with speed/thrust/energy and explicit limits. Other documented environment rows must also close before P9.

## P7 — inverse design and optimization

- Expose the existing multi-parameter inverse solver with bounded inputs, convergence/conditioning and editable output; retain scalar search.
- Implement an iterative fixed-grid density/material-distribution optimizer with filtering/regularization, physical volume bounds and geometry recovery. Check objective derivatives against independent perturbation re-solves. Do not call the present local fraction sensitivity a geometry derivative.
- Complete nonlinear pressure- and tendon-actuated topology formulations, simultaneous shape/topology design, actuator placement and multi-objective Pareto exploration. Include P4's fabrication constraints in the optimization problem.
- Add target-actuated-shape/rest-shape recovery and gait optimization once their forward models pass P5/P6. Carry uncertainty and calibration validity into objective evaluation.

Exit: an optimization demonstrably improves the requested objective, produces an editable manufacturable design, and survives an independent forward solve and relevant higher-fidelity/physical checks. Failed or out-of-envelope iterations remain visible.

## P8 — interaction, reduced models, surrogates and control

- Fit reduced-order models to validated, versioned FEM datasets. Provide measured interactive grab/poke/squeeze, obstacle manipulation, chamber pressure, tendon tension, gravity/depth and gait controls for supported domains. Verify the requested 30–60 fps on a declared reference workload instead of inferring it from a small solver.
- Add Tier 0 surrogate inference with training/version provenance, held-out error, uncertainty and visible validity limits. Keep a persistent fidelity indicator and the existing preview-versus-accurate comparison. Full stress, wake, granular and expensive coupled results use accurate playback where realtime is not supported.
- Build inverse kinematics with the stated contact approximation, workspace/reachability maps and open-loop pressure lookup tables. Add submerged buoyancy compensation and locomotion gait controllers.
- Export MJCF/RL assets and the native model-based-control format with units, actuator limits, sensors, controller metadata and simulation checks. Regenerate or invalidate models/tables/controllers when geometry, material, actuators or environment changes.

Exit: a controlled reference design follows targets within measured error and stated bounds, imports into its destination simulator, and cannot reuse a controller for incompatible geometry without a visible invalidation. USD geometry export alone does not satisfy this gate.

## P9 — release gate for the whole tool

- Close every ledger acceptance criterion with a code/UI path, tests and, where required, physical evidence. Trace historical agenda items to these rows; resolve omissions explicitly rather than silently reduce scope.
- Run full numerical validation on the release candidate, including solver/backends and cross-tier envelopes. Archive reproducible inputs, dependencies and results. Recheck all three high-severity trust fixes and failure/cancellation/reconnect/project-switch paths.
- Exercise end-to-end journeys from an empty installation: describe/model, set up, simulate/compare, validate, optimize, control, fabricate, measure and revise. Include the approved swimmer and representative non-swimmer cases. Preserve all pre-existing functions and explain unsupported conditions in the UI.
- Finish installation/launch/recovery/update documentation, example projects, tool discovery and accessible responsive layouts. Check exports by reading them with their consumers, not only by asserting that a file exists.
- Complete Mary's P4 packaging/hygiene requirements: retain the existing lockfile and CI workflows, add reproducible container packaging with durable project storage, and test installation/start/restart/recovery from a clean environment. Preserve the recorded zero-GitHub-spend decision: heavy numerical validation is local/manual, not a newly scheduled paid CI workload.
- Resolve Mary's deployment decision explicitly. Plan the first release for local, single-user operation, with loopback binding and documented storage/backup behavior. This is a proposed release scope, not an approval for hosted deployment. Before a hosted release, replace global shared-project access with authenticated, authorized project isolation, restrict CORS and WebSocket origins, and test isolation and resource limits. Current open CORS/global store/no-auth behavior does not qualify for hosting. Confirm hosted scope before that separate deployment work; it does not block completing the local tool.
- Complete dependency/licence review for distribution; no paid service, proprietary material dataset or unapproved heavy dependency becomes an implicit requirement.

**Definition of complete:** all intended workflows are implemented, reachable, persisted, appropriately validated and documented; all relevant measurements are present; there are no unresolved release-blocking defects; and the entire requirement ledger has evidence-backed closure. A green unit-test suite or a polished interface alone does not meet this definition.

## Coverage map

Each ledger group has a primary delivery milestone; several have prerequisite work elsewhere.

| Ledger IDs | Primary milestone(s) |
| --- | --- |
| S1.1–S1.7 | P1 intent/workflow; P2 input geometry and morphology features |
| S2.1, S2.4–S2.6; M1–M8 | P2 authoring; P1 revision history |
| S2.2, S2.3; A1 | P7 differentiable design/rest-shape recovery, using P2/P5 |
| S2.M1–S2.M10 | P3 material data; P5 constitutive implementations |
| S3.1–S3.11 | P2 typed internals; P4 manufacture; P5/P6 physical qualification |
| S4.01–S4.14 | P5 actuation; P4 negatives; P6 locomotion gaits |
| S5.01–S5.16 | P5 structure/validation tiers; P6 environments; P7 gradients; P8 surrogates/reduced models |
| I.01–I.17 | P8 interaction/fidelity, with P5/P6 physical models |
| S6.01–S6.16 | P5 validation; P3 measured properties; P8 surrogate envelope |
| S7.1–S7.9 | P7 optimization; P3 calibration |
| S8.1–S8.9 | P8 control |
| S9.1–S9.13 | P4 fabrication, using P2/P3/P5 |
| X.1 | P1 history/branches/diffs |
| X.2–X.4 | P3 measurements/refitting/datasets; P8 surrogate retraining |
| X.5–X.7 | P2 import/export/scripting; preservation checks in P0/P9 |
| Mary P4 repository hygiene, packaging, CI and deployment decision | P0 baseline/honesty; P9 reproducible local release and explicit hosted prerequisites |

## Next executable work and review rhythm

The October 15 checkpoint includes the P0 comparison/freeboard/supported-model GM repairs and shared jobs, P1 brief/revision/variant persistence (#313/#314/#316), P2 shell/pattern authoring and OBJ export (#317/#318/#326), and P3 material batches/fitting/frozen curve evaluation (#320/#325). The #322 component-discard disclosure repair is committed; it is no longer the active task. P4 now includes saved draft settings, mold recipes, pins, channels, explicit cure compensation and DLP calibration/slice exports (#319/#323/#324/#330/#332). These are scoped software capabilities; their physical and broader acceptance gaps remain in the sections above and WORKLOG.md.

The #70 resumable default runner is committed and independently audited. No implementation task remains in progress at this checkpoint. Next, obtain an exclusive numerical slot and run the current-source default manifest, gripper and explicit slow/solve gates under #310; earlier partial batches belong to older source states. Retain separate real saved-mold/compensation/DLP export acceptance and physical evidence. Continue the supported-domain hydrostatic work (#311/#312) and triage the remaining P2/P3/P4 vertical features when their prerequisites are available. Do not treat waiting for numerical capacity as evidence that the software plan is complete. Deliver persistence, API, UI and tests together, with one queue task in progress and stable ledger references. Broader P0 qualification, queue reconciliation and P5–P9 work remain open.
The broader hydrostatic requirements remain open. The freeboard calculation still produces negative sampled clearance and draft errors in both directions; those estimates remain explicitly unverified. A validated geometric/error contract is required for physical clearance qualification (#311). Do not substitute a universal half-diagonal bound: built-in cone/loft fields and general `Field` callables do not all provide a conservative distance metric. GM qualification currently covers supported convex solids with uniform density, with its own waterline separate from sampled draft/freeboard. Curved, nonconvex and cavity-bearing swimmer models need coherent independent validation before gaining that qualification. Two grids agreeing on the wrong side of a section transition is still not qualification, and numerical GM qualification does not establish physical capsize resistance.

For each patch: reproduce the defect, fix it, confirm the regression fails without the fix, run relevant checks, review code and factual claims, commit locally, update the queue/ledger, and audit the commit. Do not push without instruction. For each numerical milestone: run its physical/reference validation in addition to ordinary software tests. Preserve unknowns instead of assigning an unsupported trust mark.

Re-estimate remaining work after each milestone from completed vertical features and measured solver performance. There is no defensible full-product finish date yet: controls, FSI, optimization and physical calibration are substantial subsystems, not final UI polish. Missing specimens, measured batch/printer data, equipment or external licences must be recorded as explicit dependencies with the software work that can proceed independently.
