# Saved grayscale-DLP calibration

In **Edit & export → Fabrication → Grayscale DLP calibration**, enter the
printer, resin, process and measurement source. Paste or upload the measured
calibration CSV, choose the modulus unit recorded by those measurements, and
enter an isotropic voxel pitch in millimetres. There is no default response
curve or inferred printer pitch.

The CSV header is `modulus,level`. It accepts 2–256 rows, up to 64 KiB of UTF-8
text, including an optional BOM, blank lines and quoted numeric cells. Moduli
must be positive, finite and unique after conversion from Pa, kPa or MPa.
Grayscale levels must be integers from 0 to 255. Moduli must also remain
distinct after the logarithm used for interpolation. Source row order is kept;
interpolation sorts the paired values by modulus. No monotonic dose response
is inferred or enforced.

Confirm the measurement declaration and choose **Review calibration**. The
server returns the converted Pa values, range and source identity without
sampling the design. Review the rows and units before choosing **Save DLP
recipe**. Editing any input invalidates that review. A changed design or
connection requires reloading the saved recipe before continuing. Save, Undo,
named checkpoints and variants use the existing guarded document workflow.

Once the design has an authored material and the recipe is saved, choose
**Download saved DLP slices (zip)**. Unsaved local edits disable this download.
Existing multi-material labels, STL, OBJ, USD and mold exports remain available.

## What the output means

The saved export samples the nominal active design. Inside samples use the
calibration's interpolation in log10 Young's modulus (Pa), then truncate the
interpolated grayscale value to an unsigned 8-bit integer. Outside samples use
level 0. An inside modulus outside the saved range, or a nonfinite value,
refuses this export instead of clipping to an endpoint. A grid with no inside
samples also refuses export; decrease the pitch and inspect the geometry.
Declared rigid inserts are unsupported by this single-resin workflow.

The grid has one explicit pitch in all three directions. Nodes start at the
lower computed tight bound and each axis uses `ceil(extent / pitch)` nodes.
PNG rows represent y, columns represent x, and successive files ascend z.
The manifest records the actual origin, spacing and dimensions. These are
sampling conventions, not a guaranteed match to a particular printer's
pixel/layer origin or resin exposure settings.

Saved exports have workload limits of **1,000,000 voxels and 2,048 z-slices**.
Both limits are checked before allocating the voxel grid. The tight-bound
search precedes these checks and has its own cost. Limits do not establish
spatial accuracy, coverage of thin features, or a suitable manufacturing pitch.

The ZIP contains the PNG layers, `volume.txt`, the exact source
`calibration.csv` and a version-1 `manifest.json`. The manifest records:

- Admitted project, design revision, variant and source-document hash.
- Saved printer/resin/process/source information, declared units and pitch.
- Original-order converted values, source CSV hash and complete recipe hash.
- Actual grid convention, interpolation, range policy and workload limits.
- Member names, byte lengths and SHA-256 hashes, excluding the manifest itself.
- Unknown physical validation and the unsupported manufacturing effects.

The CSV hash covers exact UTF-8 bytes, including its BOM and line endings. The
recipe hash covers validated recipe JSON with sorted keys, compact separators
and non-ASCII characters encoded directly as UTF-8. Metadata strings are
trimmed before that hash; source CSV text is preserved.

The measurement declaration is **user supplied and unverified**. Software
validation checks the data format and supported mapping; it does not establish
that measurements were taken correctly, that a resin matches a target material,
or that a printer will achieve the specified modulus. Optics, separate layer
and pixel pitches, exposure timing, supports, cure kinetics and dimensional
accuracy are not modeled. Real printer import, specimens and measured results
remain acceptance gates. Synthetic software fixtures cannot close them.

## Persistence and API

The optional nested fabrication schema 5 adds `dlp` alongside `draft` and
`mold`. Its mold shape is unchanged from schema 4. Loading historical schemas
1–4 preserves them; explicitly saving DLP upgrades the envelope and adds
missing historical mold channel/compensation fields as empty/off. All three
editors preserve their saved siblings under the captured revision guard.

`POST /export/{project_id}/dlp-preview` accepts the recipe fields directly and
returns the reviewed inputs and derived calibration. It does not save them.
The existing `set_fabrication_settings` WebSocket command saves schema 5.
`POST /export/{project_id}/volume-recipe` accepts only `{}` and uses the
admitted saved recipe. Both HTTP operations use shared jobs and design revision
checks; cancelled or stale output is refused.

The legacy `/volume` route remains available with explicit request calibration
arrays and retains endpoint clipping for valid curves. Invalid curves are now
rejected before geometry sampling. Label export remains separate. The stricter
saved-route range policy does not silently replace these legacy semantics.
