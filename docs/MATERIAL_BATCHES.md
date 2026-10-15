# Material batches and fits

The material-batch panel keeps experimental inputs separate from geometry. Import
a curve, review the preview, save a named batch revision, then fit and inspect it.
Saving a catalog record does not edit the part or create a geometry Undo step.
The catalog survives project restarts, checkpoint restoration and variant changes.

## Prepare and review the data

Use UTF-8 CSV with these headers:

```csv
stretch,stress,mode,specimen_id,included,exclusion_reason
```

`included` and `exclusion_reason` are optional columns. The other four are required.
Select the engineering-stress unit explicitly: Pa, kPa or MPa. Stretch is a ratio
(1 plus engineering strain), not a percentage. Supported modes are `uniaxial`,
`equibiaxial` and `planar`. Give every specimen a stable identifier so repeated
measurements remain distinguishable. The workflow retains duplicate stretches;
it does not infer that they are independent specimens or average them away.

An excluded row needs `included=false` and a reason. Its original text remains
available even when its numbers cannot be converted. Included numeric samples
must be finite, with positive stretch. Preview shows original values, converted
stress in Pa, inclusion choices and row errors. Fix errors before saving.

Declare the source as unknown, measured, literature or synthetic. Optional fields
record specimen geometry, equipment, calibration, temperature, cure history,
uncertainty, a source reference and notes. Missing information remains unknown.
Declaring data measured does not establish its accuracy or validate a model.

Save a new name for a new batch. To correct or extend the same batch, explicitly
select its existing revision as the parent. Previous revisions remain immutable.
Each retains the original CSV, units, metadata, converted rows, source hash and
content hash. Hashes detect changes; they do not authenticate who collected data.

## Fit and inspect

Select a saved revision and choose neo-Hookean, Yeoh or Ogden fitting. Fit records
retain the exact batch revision/hash, model options, restart count, seed, software
version, coefficients, diagnostics and predictions for every included sample.
The interactive range is stretch 0.05–20 and absolute stress at most 1e12 Pa;
samples outside it can remain in the batch but cannot be fitted by this workflow.

Review the measured-versus-predicted curves, residuals, coefficient diagnostics
and the measured stretch range for each mode. Residuals describe training data.
They are not held-out validation. Conditional coefficient covariance assumes the
chosen model, fixed mode weights and independent noise with equal variance after
normalization. It is not a measurement-uncertainty estimate supplied by the lab.
Unknown or unidentifiable coefficients must not be treated as known properties.

Poisson ratio and density are explicit user inputs, not inferred from these
curves. They may remain unknown while fitting. Both are required, along with a
positive fitted modulus and review acknowledgement, before a locally computed
fit is offered to the existing material comparison. This does not assign the fit
to a feature: the existing MaterialAssign path still uses presets. Comparison
results using a batch fit retain an unverified physical qualification.

Review acknowledges that the result was inspected. It does not validate the
material, its unmeasured modes, extrapolated strains or the simulation consuming
it. The separate evaluation step below checks predictions against another saved
curve; experimental independence and physical validity require additional evidence.

## Compare unchanged coefficients with another dataset

In step 4 of the material-batch panel, select a saved fit and a saved evaluation
batch, enter a new report name, then evaluate. Import and save the second CSV
through the same preview workflow first. No optimizer or mechanical solver runs:
the selected coefficients predict engineering stress at each included sample's
stretch and mode. Evaluation also works for unreviewed or imported fits and does
not make them eligible for comparison or feature assignment.

The saved report contains both exact dataset revisions and hashes, the fit's
coefficients and hash, provenance, and every evaluation row in original order.
Excluded or failed rows remain visible with their reason; an unavailable
prediction is null, not zero. The interactive prediction bounds match fitting:
stretch 0.05–20 and absolute supplied stress at most 1e12 Pa. Outside those bounds,
the row is retained without prediction. Nonfinite predictions are also retained
as failures. Error statistics use only computed rows and identify that subset.

Review per-mode curves, signed residuals (prediction minus supplied stress),
RMSE, mean absolute error, signed mean error and maximum absolute error. Relative
RMSE divides RMSE by supplied-stress RMS over those same computed rows; it is
unknown when the denominator is zero or the ratio cannot be represented. There
is no automatic acceptance threshold. Training ranges are sample ranges, not
validated material domains; new modes and stretches outside those ranges are
explicitly identified as extrapolation.

The same training batch can be selected for a replay, which is labelled as such.
The report also identifies equal source hashes, shared included specimen IDs and
matching normalized (mode, stretch, stress) rows. These are overlap indicators:
matching values do not prove sample identity, and different values or IDs do not
prove independent experiments. Experimental independence and physical validation
remain unknown even when prediction errors are small. Synthetic curve checks
cannot establish measured material accuracy.

Download the immutable report as JSON or include it in a material bundle. Loading
an old catalog does not migrate it; saving the first evaluation promotes the
material catalog to schema 2. Bundles with evaluations use schema 2; schema-1
bundles remain accepted. Import checks consistency against the supplied records,
then marks fits and evaluations as imported. The evaluation links to the newly
sealed imported fit while retaining the original evaluated fit hash. Hashes and
recomputation check consistency, not authenticity or experimental validation.

## Export, import and recover

Export a material bundle to retain batch revisions and fit records together.
Preview a bundle before importing it into another project. Conflicting names or
identities are refused rather than silently replaced. Imported fits retain their
data and curves but are marked externally supplied and unverified. Review alone
cannot enable comparison; perform a new local fit of the imported batch first.

Catalog edits are guarded against a changed catalog revision. Refresh and review
the current catalog if another viewer changed it. A failed save preserves the
previous saved and live data. Cancelling a fit suppresses publication while its
worker drains; changing design inputs or the catalog during fitting also prevents
stale publication. Saved fit evidence remains immutable after later edits.

Interactive limits are 262144 bytes and 2048 rows per CSV, 128 batch revisions and
128 fit records and 128 evaluation records per project, and an 8 MiB catalog. These are application limits,
not a scientific minimum or maximum for collecting measurements.

This guide specifies the software data contract. A validated, affordable physical
test protocol, general fitted-material assignment, build-observation ingestion,
experimentally independent held-out validation, population variation and additional constitutive properties
remain requirements in the completion plan.
