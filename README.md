# Softcad

**From a changing soft-robot design to a better next build.**

[![Status: research preview](https://img.shields.io/badge/status-research%20preview-174d38?style=flat-square)](docs/V1_SCOPE.md)
[![First workflow: three-chamber arm](https://img.shields.io/badge/first%20workflow-three--chamber%20arm-347c5a?style=flat-square)](docs/V1_SCOPE.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-355f75?style=flat-square)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-425b50?style=flat-square)](LICENSE)

Softcad is an engineering workspace for soft robots. It brings a performance target, an editable design, simulation inputs and results, fabrication outputs, and prototype measurements into a revision-aware project. The first guided workflow is a **three-chamber pneumatic arm** for researchers and small R&D teams. Advanced CAD and a separate static swimmer flotation workflow are also available.

The repository currently has **2,897 collected tests (2,698 default, 199 marked `slow`/`solve`)**. Collection is an inventory, not a passing release gate or evidence of physical accuracy; current validation and remaining checks are recorded in [WORKLOG.md](WORKLOG.md).

The longer-term goal is a **calibrated design–build–test loop**: record what was actually made, use each specimen to test and improve the model, then choose a better next design or experiment. This is the product vision, not a claim that the full loop is physically validated today. See the [v1 scope](docs/V1_SCOPE.md), [full product vision](PRODUCT.md), and [completion plan](docs/COMPLETION_PLAN.md).

## Why this exists

A soft actuator can bend differently from its simulation because the model is incomplete, the material batch changed, or the built wall differs from CAD. Meanwhile, a geometry edit may leave an old mold, pressure case, or measurement attached to the wrong version. Teams can end up spending another fabrication cycle just to learn which assumption failed.

Softcad's product bet is to keep **the design, its model, the physical specimen, and the evidence from that specimen** connected. The intended outcome is measurable: reach a specified behavior with fewer builds and better predictions. That outcome still needs independent physical pilot evidence.

## Inside the current prototype

| Area | Available now | Still to prove or build |
| --- | --- | --- |
| **Design** | Guided three-chamber arm geometry; three independent chamber pressures and a payload; design briefs, saved revisions and variants; Advanced CAD feature editing. | A fully supported set of actuator families, internals, and manufacturing constraints. |
| **Predict** | Numerical structural solves, predicted shape and tip position, solver warnings, and experimental fast-model and positioning workflows within narrow conditions. | Prediction accuracy against independent physical specimens and a qualified fast model over declared design and operating ranges. |
| **Prepare a build** | Nominal arm, mold, core and fixture exports, plus a bench packet and specimen protocol. | Verified tooling fit, process-aware fabrication rules, and a repeatable build recipe. |
| **Record and compare** | Experiment plans and records, material-batch curve fitting, measurements, and model-comparison tools. | Reliable as-built calibration, uncertainty estimates, and diagnosis of model error versus fabrication variation. |
| **Choose what is next** | Numerical design and pressure exploration. | Validated, manufacturable next-build or next-test recommendations that reduce builds-to-spec. |
| **Other workflows** | Static swimmer flotation checks and broader CAD, material, meshing and export tools. | Swimming or locomotion predictions and other actuator workflows, each qualified separately. |

The arm's starter material and geometry are **not a calibrated physical specimen**. Numerical examples demonstrate the software path; they do not establish physical accuracy, controller tracking, tooling fit, or a reduction in fabrication iterations. [Read the pilot's assumptions and results](docs/V1_SCOPE.md).

**Not built:** `softcad/sketch/constraints.py` contains the `ConstraintSolver` stub, and `softcad/mesh/dual_contour.py` contains the `dual_contour` stub. Both APIs are exported but currently raise `NotImplementedError`; sketches use literal coordinate loops and preview meshing uses marching cubes.

### Screenshots

These are captures of the current guided workbench, not renders of the product vision.

| Three-chamber arm workspace | Project records |
| :---: | :---: |
| <img src="docs/assets/readme/arm-workspace.jpg" alt="Softcad guided three-chamber arm geometry workspace" width="430"> | <img src="docs/assets/readme/project-records.jpg" alt="Softcad design brief, saved revisions, variants, and material-batch panels" width="430"> |

## The product vision

The planned workflow for **supported** soft robots is:

**Describe a target → design the robot → add materials and internals → actuate → simulate → validate → optimize → prepare control → fabricate → measure and improve.**

The key step is the return path. A build record should carry its design revision, material batch, process settings, as-built measurements, model inputs, prediction, and test result. Calibration should report uncertainty and distinguish a model mismatch from specimen variation. Given a target behavior, the system should propose a feasible design change or, when evidence is thin, the most informative next test. The first complete route is the pneumatic arm; other actuators and environments would follow only as their models and fabrication routes are validated.

<a href="docs/softcad-product-loop.png"><img src="docs/softcad-product-loop.png" alt="Softcad product-vision loop from target to the next build" width="900"></a>

*Product-vision diagram. It illustrates the intended loop, not a release-status map.*

## Seven questions about Softcad

### What is Softcad?

An engineering workspace that connects soft-robot design, model inputs and predictions, fabrication files, and physical test records in one revision-aware project.

### Who is it for?

Researchers and small R&D teams who design and test soft actuators. The first focused application is a multi-chamber pneumatic arm; the product scope extends beyond pneumatics.

### What problem does it solve?

When a prototype and a simulation disagree, the cause can be hard to isolate. Design revisions, material batches, molds, solver runs, and measurements can also drift apart. Without a reliable link between them, the next build becomes an expensive guess.

### How is it meant to solve it?

Define a target, design and simulate, prepare fabrication, record the actual specimen, measure its response, check and calibrate the model, and choose the next build or test. Every result should retain its specimen, assumptions, and revision. **The complete closed loop is a goal; today's prototype implements selected parts of it.**

### What is new in the proposed workflow?

The distinctive bet is the connection between **the physical specimen and the next engineering decision**: process-aware inputs, traceable build records, uncertainty, mismatch diagnosis, and manufacturable next-build suggestions in one repeatable process. CAD, simulation, material fitting, and optimization already exist as techniques; Softcad aims to connect their outputs around the build-and-test cycle.

### What does the current version look like?

The guided arm workspace lets a user edit geometry, set independent chamber pressures and a payload, run numerical structural predictions, export nominal molds and cores, and keep experiment records. Advanced CAD, saved variants, material curve fitting, and static swimmer flotation are also present. Physical prediction accuracy, as-built calibration, and automatic next-build recommendations are **not yet validated capabilities**.

### What is the long-term product vision?

A qualified pipeline for supported soft robots, from target and design through simulation, control, fabrication, measurement, and model improvement. Success means reaching specified behavior with fewer physical builds and better predictions, not merely putting more features in one interface.

## Run the workbench

**Windows quick start.** Install [uv](https://docs.astral.sh/uv/) and Node.js with npm, then run `Start-Softcad.cmd` from this checkout. The launcher installs pinned Python dependencies, installs and builds the interface, and starts the workbench at **http://127.0.0.1:5173/**. Projects are stored locally in `projects/`.

For an existing installation with a built frontend, start it again with:

```bash
uv run python -m softcad
```

To explore the arm, choose **+ New three-chamber arm**, edit **Geometry**, set **Pressure & payload**, then run a structural calculation in **Simulate**. **Fabricate** prepares nominal tooling and a bench packet. **Measure & control** contains experiment and experimental positioning workflows. Read each result's warnings and applicability before using it for a build.

**Development setup** (two servers):

```bash
uv sync --all-extras
uv run python -m uvicorn softcad.api.app:app --reload --port 8000
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

The development frontend runs at **http://localhost:5173/** and uses the backend on port 8000. For a single-server production-style build, run `npm run build` in `frontend/`, then `uv run python -m softcad` from the repository root.

## Checks and documentation

```bash
cd frontend && npm run check && npm run build
```

```bash
uv run python scripts/default_gate.py --plan  # inspect the default test manifest
uv run python scripts/default_gate.py --run   # run its bounded serial groups
uv run python examples/gripper_finger.py     # export the example STL
```

Stop the workbench and other Python workers before the numerical gate; its runner checks for competing processes. The default gate excludes the heavier `slow` and `solve` numerical tests. A successful collection is not a passing release gate, and a passing numerical test is not physical validation. See [default-gate usage](docs/DEFAULT_GATE.md) and [validation notes](WORKLOG.md).

| Document | Use it for |
| --- | --- |
| [V1 scope](docs/V1_SCOPE.md) | First arm workflow, current numerical pilot, limits and acceptance evidence. |
| [Product vision](PRODUCT.md) | Full target architecture; explicitly not a description of current capability. |
| [Completion plan](docs/COMPLETION_PLAN.md) and [readiness ledger](docs/readiness/README.md) | Open work and requirement-level evidence. |
| [Material batches](docs/MATERIAL_BATCHES.md) | CSV import, fitting, revisioning and limitations. |
| [Landing page](sites/verdant-form/README.md) | Research-pilot site and local preview instructions. |

## License

Softcad is available under the [MIT License](LICENSE).
