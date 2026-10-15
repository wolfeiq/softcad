# Saved mold recipes

In **Edit & export**, open **Saved mold recipe**. Choose a parting axis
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
from percentage cure compensation and is applied after that scaling. General composed
fields need not represent metric signed distance. The defaults are suggestions,
not measured process tolerances. Saved recipes accept 8–96 samples per axis and
at most 32 pins as interactive workload limits; these limits do not establish
adequate resolution of thin walls or pins.

## Optional percentage cure compensation

Expand **Percentage cure compensation** and enable it only when you have an
explicit shrinkage input. Choose linear or volumetric, enter a percentage, and
enter all three world coordinates of the scaling center in mm. No convention,
percentage or center is inferred. For example, 1% is stored as the fraction
0.01. The UI supports 0–5% linear shrinkage and volumetric values below 100%;
these are tool input limits, not validated material ranges.

The cast-part field is enlarged by `1/(1-s)` for linear fraction `s`, or
`(1-s)^(-1/3)` for volumetric fraction `s`, about the specified center. The saved
cavity offset is then applied. The surrounding block is regenerated around the
enlarged part using the saved wall thickness. The parting plane, registration
pins, pin/socket clearance and manually positioned channels remain in their
saved world positions and dimensions. Review their intersections and connections
after changing compensation. An off-center scaling center also moves the part.

This assumes free isotropic shrinkage. Physical calibration and constrained
shrinkage are unknown. Positive compensation with declared rigid inserts is
refused: this model cannot predict shrinkage around a rigid insert. Disable
compensation for the existing nominal insert-seat workflow; an explicit zero
also preserves that workflow. The saved inputs remain editable after refusal.

The viewport, construction guides and separate **Check undercuts** operation
remain nominal. The ZIP's undercut diagnostic samples the compensated part when
positive compensation is enabled; it does not inspect channel connectivity or
establish physical release. Inspect both exported halves and the manifest.
The separate percentage-compensated part STL remains available.

## Manual sprues, vents and construction preview

The recipe editor also accepts manually placed straight cylindrical channels.
Add a channel, give it an optional label, choose **sprue** or **vent**, then set
its own world axis, XYZ center, radius and total length in mm. The cylinder
extends half its total length in each direction from its center. Its axis is
independent of the parting axis. Channels retain stable IDs when edited.

The sprue/vent role records intended use; both roles generate the same kind of
negative cylindrical geometry. All declared channels are unioned and subtracted
from both mold halves after pins are added. A channel can therefore cut through
a pin as well as a mold wall. No clearance or sizing adjustment is inferred.
At most 32 channels can be saved, as a workload limit. Each requires positive,
finite dimensions and coordinates whose derived extents remain representable.

Use the **mold construction** view control to inspect the saved parting plane,
pins and channels against the nominal design. These are construction guides,
not a computed mold mesh, flow solution or predicted deformation. They do not
intercept feature picking. Guides are suppressed in simulation/animation and
comparison views; return to the nominal view to inspect placement. The editor's
unsaved text is not shown as if it were saved geometry. Use the existing fit
control to frame the displayed guides.

Placement, connection from cavity to exterior, adequate venting, fill behavior
and process-specific sizes remain unverified. The existing undercut and seat
diagnostics do not establish those properties. Export and inspect the actual
halves, and retain the physical casting/assembly validation gate.

## Persistence and compatibility

Recipe saves use the existing design revision guard and participate in Undo,
named checkpoints, variant heads and restart persistence. A failed or stale
save leaves the previous saved inputs in place. After another edit, variant
switch or reconnect, a stale local form retains its text and requires a reload.

Only the optional nested `fabrication_settings` envelope changes:

- Historical absent settings remain absent until explicitly saved.
- Version 1 remains the existing draft-only shape and is not eagerly migrated.
- Version 2 contains `draft`, `mold`, or both. At least one is required; unknown
  keys and null sections are refused. This is the historical recipe format
  without channels. A mold-only save does not manufacture a draft configuration.
  Later draft saves preserve the mold.
- Version 3 retains those siblings and requires an explicit `channels` list in
  its mold section, including an empty list when none are declared.
- Version 4 additionally requires `compensation` in its mold section: `null`
  when off, or `{kind, shrinkage, about_xyz_mm}` with a fraction and explicit
  center. Saving from the current mold editor explicitly promotes the envelope
  to version 4, or preserves version 5 when a DLP sibling exists. Loading or restoring older settings never promotes them.
  Draft-only saves preserve the existing version and mold sibling.
- Version 5 adds optional saved DLP calibration while retaining the version-4
  mold shape. Draft, mold and DLP saves preserve their other saved siblings.
  See `DLP_CALIBRATION.md` for calibration provenance and export limits.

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
`undercut_report.txt`, plus `manifest.json`. Legacy explicit-request and saved
version-2 exports retain manifest schema 1. Saved version-3 recipes emit schema
2, including when their channel list is empty. Version-4/5 recipes emit manifest
schema 3, including when compensation is off. All manifest versions record:

- The admitted project, design revision, project revision and active variant;
  software version, mm units, recipe source and complete effective inputs.
- The original UV recipe for a saved export and the effective XYZ pin centers.
- A SHA-256 of the admitted source document, serialized as UTF-8 JSON with
  sorted keys, compact separators, `ensure_ascii=False` and `allow_nan=False`.
- Names, byte sizes and SHA-256 hashes of the actual non-manifest ZIP members.
- Diagnostic values and their separate sampling resolutions: undercut
  sampling uses 48, seat reachability uses 40, and STL sampling uses the recipe
  resolution. The manifest is not self-hashed.

Manifest schema 2 additionally records the complete normalized channels, their
operation as a union subtracted from both halves after pins, and explicit
unknown connectivity, flow and sizing qualification. The legacy request
endpoint does not silently adopt saved channels.

Manifest schema 3 additionally records unknown physical shrinkage qualification
and `compensation: null` when off. An explicit compensation object records the
exact inputs, scale factor, equivalent linear and volumetric fractions, operation
order and fixed world inputs. Positive compensation uses
kind `cure_compensated_two_part_mold`; null/zero retains
`nominal_two_part_mold`. The source hash always identifies the admitted original
document, not a silently modified design. Legacy request exports do not adopt
saved compensation.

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
surface authoring, screw bosses, core-removal planning, automatic high-point
vent placement and process-specific sprue sizing, BOM, assembly/cure
instructions, calibrated process tolerances and deformed-state release remain
open in the completion plan. Validation and outstanding release gates are
recorded in `WORKLOG.md`.
