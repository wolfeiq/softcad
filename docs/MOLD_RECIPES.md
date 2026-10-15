# Saved nominal mold recipes

In **Edit & export**, open **Saved nominal mold recipe**. Choose a parting axis
and position, block wall thickness and cavity offset, then save the recipe.
The existing undercut check and mold-halves download use the saved inputs.
Unsaved edits must be saved or reloaded before either operation. Part STL,
USD, volume-label exports, wall checks, percentage-compensated part export and
the separate draft check remain available.

Registration pins are optional. Expand their section, choose radius, total
height and socket clearance, then add positions in the parting plane:

| Normal axis | First position | Second position | Fixed coordinate |
| --- | --- | --- | --- |
| x | y | z | x = parting position |
| y | x | z | y = parting position |
| z | x | y | z = parting position |

All lengths are in mm. Changing the axis reinterprets the entered plane
coordinates. Each cylinder is centered on the plane, so half its total height
projects into the other mold half. Place pins in the mold wall, away from the
part cavity, and inspect the exported geometry. No automatic placement or
unique-alignment guarantee is provided. Positive clearance is an unmeasured
input, not evidence of a physical fit.

The cavity offset is a signed constant implicit-field offset. It is separate
from the percentage cure compensation in the part-STL export. General composed
fields need not represent metric signed distance. The defaults are suggestions,
not measured process tolerances. Saved recipes accept 8–96 samples per axis and
at most 32 pins as interactive workload limits; these limits do not establish
adequate resolution of thin walls or pins.

## Persistence and compatibility

Recipe saves use the existing design revision guard and participate in Undo,
named checkpoints, variant heads and restart persistence. A failed or stale
save leaves the previous saved inputs in place. After another edit, variant
switch or reconnect, a stale local form retains its text and requires a reload.

Only the optional nested `fabrication_settings` envelope changes:

- Historical absent settings remain absent until explicitly saved.
- Version 1 remains the existing draft-only shape and is not eagerly migrated.
- Version 2 contains `draft`, `mold`, or both. At least one is required; unknown
  keys and null sections are refused. Adding a mold recipe explicitly promotes
  the envelope, preserving any saved draft section. A mold-only save does not
  manufacture a draft configuration. Later draft saves preserve the mold.

The outer document format is unchanged. Restoring a historical checkpoint
restores its historical settings shape. Draft and mold parting settings remain
independent; changing one does not silently synchronize the other.

## Export contract

`POST /export/{project_id}/mold-recipe` accepts an empty JSON object. It reads
the recipe from the admitted document snapshot and returns 409 if no recipe is
saved. Request overrides are refused. The shared calculation coordinator and
revision checks reject stale or cancelled publication. The legacy
`POST /export/{project_id}/mold` still uses its explicit request parameters and
defaults, including XYZ pin positions; `{}` does not select a saved recipe.
Both paths now pass the requested parting axis into the pin builder.

Both mold ZIP paths contain the existing core STL, cavity STL and
`undercut_report.txt`, plus `manifest.json`. The schema-1 manifest records:

- The admitted project, design revision, project revision and active variant;
  software version, mm units, recipe source and complete effective inputs.
- The original UV recipe for a saved export and the effective XYZ pin centers.
- A SHA-256 of the admitted source document, serialized as UTF-8 JSON with
  sorted keys, compact separators, `ensure_ascii=False` and `allow_nan=False`.
- Names, byte sizes and SHA-256 hashes of the actual non-manifest ZIP members.
- Nominal diagnostic values and their separate sampling resolutions: undercut
  sampling uses 48, seat reachability uses 40, and STL sampling uses the recipe
  resolution. The manifest is not self-hashed.

The existing download and diagnostic headers remain available. The source hash
identifies the document; the ZIP does not embed that source document. Keep the
project or its checkpoint to regenerate it. The manifest is provenance, not an
independent reproducibility or manufacturing certificate.

## Evidence boundaries

Undercut fractions count selected field-band samples, not surface area. The
legacy `isMoldable`/`X-Moldable` flag still compares this fraction with 1%; it
does not establish physical release or complete sampling. Empty sampling can
also produce zero. The depth value is a normal/grid-spacing indicator, not a
measured obstruction or extraction distance. Seat reachability is also a
sampled nominal diagnostic. Pin placement, fit, unresolved features and flexible
demolding require further evidence.

This feature is a foundation for a manufacturing package. Arbitrary parting
surface authoring, screw bosses, core-removal planning, sprues/vents, BOM,
assembly/cure instructions, calibrated process tolerances and deformed-state
release remain open in the completion plan. Validation and outstanding release
gates are recorded in `WORKLOG.md`.
