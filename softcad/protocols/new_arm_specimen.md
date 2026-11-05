# Bench protocol: a new three-chamber arm

**Question:** At a stated payload and three measured gauge pressures, how close
is the predicted static tip position to that of an independently built arm?
This protocol produces comparison data. It does not establish a safe pressure,
qualify a controller or supply instructions to manufacture a pressure vessel.

## 1. Freeze the case before fitting

Export a bench packet for the chosen revision. Preserve `case.json` and
`project.json` together. Give each cast its own specimen ID. Plan at least one
calibration specimen and a separately cast held-out specimen; with one specimen
you can study repeatability, but cannot test transfer to another build. Reserve
whole trials, pressure combinations and specimens before fitting. Do not split
neighboring video frames between training and evaluation.

Complete `test-plan.json`: owner, design revision, specimen assignments, intended
payloads (g), permitted pressure range per chamber (gauge kPa), actual fixture
limits, trial order, settling tolerances, repeat count and acceptance limits.
Leave unknowns blank. Obtain hardware limits and operating procedures from the
lab responsible for the rig; values in the editor or another paper are not limits.
Record the signed-off plan with the raw data before collecting acceptance runs.

## 2. Build and record the specimen

The structural model uses three **closed** cavities. Open **Fabricate** and
download the separate tooling package for the three-core carrier, ported cap,
nominal bonded arm, clamp jaws, BOM and assembly sequence. Trial-fit the tooling
and document the bond, port tubing, sealing and actual fixture contact.
Record the drawing/mold revision, chamber labels, build method, port paths, cap
and bond geometry, any reinforcement, tubing loads and unmodeled features.

Record batch/lot, mix and cure history, ambient and test temperature, unloaded
mass and measured external dimensions. Record wall and cavity measurements and
how they were obtained; mark inaccessible dimensions unknown. Photograph the
base, tip, port labels and fixture with a scale. Keep the as-built record separate
from nominal CAD. Resolve fit, sealing and instrumentation under the lab's own
approved procedure before starting motion trials.

## 3. Calibrate the measurement frame

Mount the arm with its base fixed. Match the CAD clamp region (from the base to
half the nominal end-cap thickness), or document the actual contact area and
update the model. World +Z points from base to nominal tip, +X toward chamber 1;
chamber 2 lies 120° counterclockwise viewed from +Z, and +Y completes the frame.
The model applies gravity along −Z. A different fixture orientation is a different
load case. Measure tip payload including marker and attachment mass.

Log the camera/tracker-to-base rigid transform, scale check, sensor IDs,
pressure zero/reference, synchronization method, sample rates and uncertainties.
Measure all three chamber pressures independently; record where each transducer
sits relative to its chamber. Preserve raw sensor logs and images. Track the
distal face center. If using an offset marker, measure its offset and orientation
so it can be transformed back to the center. Do not silently equate a surface
sticker with the computed area-weighted tip. Record both absolute pose and the
unpressurized baseline **under the same payload**. Do not subtract away gravity
sag when comparing absolute positions.

## 4. Collect slowly varying cases

1. Define low/mid/high targets within the lab-approved range; record their actual
   kPa values in the frozen plan. They are not supplied by Softcad.
2. For each payload, collect zero-command baselines, isolated actuation of each
   chamber, selected pairs and a common-mode case. Reserve distinct mixed cases
   for evaluation. Repeat in rising and falling order to expose hysteresis;
   record run order and return-to-baseline observations. Include independent
   repeats (a proposed starting design is three per condition).
3. Use the predeclared observation window and drift thresholds for measured
   pressure and tip motion. Keep raw transients; flag trials that never settled,
   leaked, slipped or lost tracking. Do not discard them without a recorded reason.
4. Store data in `measurements.csv`: one timestamped observation per row, actual
   pressures separate from commands, tip XYZ in the base frame in mm, payload in
   g, specimen/batch/fixture IDs, trial and split (`calibration` or `held_out`).
   Document uncertainty estimates and whether they are limits or standard
   deviations. Never substitute commands, predictions or zeros for missing data.

## 5. Compare and decide

Use settled measured pressures as model inputs for an equilibrium comparison;
command tracking error is a separate result. Match frame, gravity, fixture,
payload and material. Record model revision, solve tier, convergence, mesh
warnings and the exact tip observable. Keep an unconverged run as diagnostic
evidence, not an accepted prediction. If the measured pressures differ from the
saved case, run and save the corresponding load case before comparing.

For each held-out trial report the signed XYZ differences and Euclidean tip
error in mm. Summarize median, RMS and largest error by specimen, payload,
pressure combination and loading direction. Report repeated-trial scatter,
measurement uncertainty and missing/failed trials alongside accuracy. Compare
against the frozen tolerance, never a threshold chosen after seeing errors. Fit
only on the calibration set. Preserve earlier model/data versions and re-run
the evaluation on a fresh specimen after a design change. No prediction, PINN,
controller or fabricated arm is qualified merely by exporting this packet.

Method precedents: [three-chamber pressure and position calibration](https://asu.elsevierpure.com/en/publications/design-and-control-of-a-3-chambered-fiber-reinforced-soft-actuato/)
and [single-chamber, steady-state and combined-actuation experiments](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2023.1056118/full).
Their operating settings and validation results do not transfer to this specimen.
