# Mesh exports

Use **Download nominal OBJ** in either the guided workspace or **All tools →
Edit & export** to save the current undeformed surface. The advanced workspace
also retains part STL, simulation USD, mold ZIP, material slices and compensated
STL controls. No existing export is replaced.

OBJ contains triangular faces and XYZ vertex coordinates in **millimetres,
Z-up**. Importers may ignore comments, so explicitly select millimetres in the
receiving program. The file has no material library, colors, textures, feature
tree, boundary conditions or animation. A retained solve does not deform this
export; USD retains its separately documented nominal/settled behavior.

A JSON comment records the admitted project, design revision, variant, canonical
source hash, software version and extraction resolution. This is the current
input snapshot, which can include an acknowledged edit before its persistence
commit. Revision checks and shared-job cancellation prevent a changed input from
being published as current. Hashes identify inputs; they do not certify physical
accuracy or manufacturing readiness.

The HTTP path is `GET /export/{project_id}/obj`, using the same optional
`X-Design-Revision`, `X-Project-Revision` and request identity headers as existing
exports. The app supplies those guards. Extraction uses the existing 96×96×96
marching-cubes and mesh-repair path. Supported authored domains bound sampling;
generic fields retain heuristic bounds, and finite grids can miss thin details.
Empty or nonfinite geometry is refused. The OBJ writer preserves finite vertex
coordinates to 17 significant decimal digits; this serialization precision does
not improve the sampled geometry or bypass mesh-repair tolerances.

**STEP is unsupported.** The current field model has no boundary-representation
export path; saving an OBJ/STL does not create parametric CAD history.
