"""USD export: author here, hand off to Isaac Sim for manipulation.

Mary's P5. Isaac Sim simulates soft bodies well and is not CAD — no feature
tree, no sketch-to-solid, no fabrication path — so the split worth building
toward is authoring and validating here and exporting geometry for contact
work there. That means this module has one job and a sharp edge around it: it
carries geometry, the material field, and which configuration the points are
in. It carries none of the design intent, and it says so in the file.

**Units are the whole risk.** USD's default `metersPerUnit` is 1.0 and this
project works in millimetres. A stage written without setting it imports a
30 mm finger as a 30 m one — which loads, renders, meshes and simulates
perfectly well, just as a part a thousand times too large. Nothing downstream
would flag it; PhysX would happily settle a building-sized silicone finger.
That is exactly this project's characteristic failure, so `metersPerUnit` is
set explicitly, asserted by a test, and recorded in the stage's own metadata
rather than assumed from the default.

The second risk is quieter: exporting a *solved* mesh while labelling it a
rest state, or the reverse. A deformed configuration used as the reference
shape gives a simulation that starts pre-stressed and settles somewhere else
again. `configuration` is written into the stage as custom data and is
required rather than defaulted.

**What the consumer's schema actually wants**, from Omni Physics 107.3's
deformables documentation (checked because Mary's P5 asks for it before
committing to the split, and it changed the design):

* A volume deformable needs a **`UsdGeom.TetMesh` prim as its simulation
  mesh** — not a triangle mesh. A stage carrying only the surface hands over
  a *render* mesh, and the consumer tetrahedralises it itself, simulating a
  discretisation this project never validated. So the tet mesh this project
  already builds is exported alongside the surface.
* Stiffness binds through a `UsdShade.Material` with
  `OmniPhysicsDeformableMaterialAPI`, whose `youngsModulus` is **one scalar
  for the whole material**. The per-vertex primvar here cannot be consumed
  that way, and a graded part flattens to a single number on import. That is
  a real loss and it is recorded in the stage rather than papered over.
* The API names have moved: current examples use `PhysxBaseDeformableBodyAPI`
  and `OmniPhysicsVolumeDeformableSimAPI`, not the older
  `PhysxDeformableBodyAPI`. Deformables are still marked Beta.
* Their schema documents **no units** for stiffness or density, which is why
  `softcad:youngsModulusUnit` is written explicitly here.

This module does not apply those PhysX APIs. It writes the geometry and the
data in USD's own types; applying a beta, vendor-specific schema that cannot
be exercised on this machine would be the unverifiable artefact the rest of
this project refuses.
"""

from __future__ import annotations

import warnings
import json
from typing import Optional, Sequence

import numpy as np

#: This project's length unit. USD stores `metersPerUnit`, so millimetres are
#: 0.001. Not a style choice: see the module docstring.
MILLIMETRE = 0.001

#: Stiffness ratio across one part above which the stage warns.
#:
#: Not a USD limit and not a limit of this project's solvers — a conditioning
#: one. An FEM whose element stiffnesses span several decades is badly
#: conditioned however it is solved, and a consumer that imports the stage and
#: meshes it has no other way to find out before it diverges or, worse,
#: converges to something plausible.
#:
#: 1e3 because that is roughly where iterative solvers start needing
#: preconditioning rather than more iterations. The seed `loaded_finger` is a
#: PLA spine in Ecoflex 00-30 and spans **5.1e4**, so this is not a
#: hypothetical shape of part for this project.
STIFFNESS_RATIO_WARN = 1.0e3

#: How far the tet mesh's volume may sit from the surface mesh's before the
#: export warns that the two describe different solids.
#:
#: 8% because the tet mesh is a stair-stepped sampling of the field and its
#: own volume error is neither small nor monotone. Measured against closed
#: forms: a sphere of radius 7.3 lands at 1.0107, 0.9961, 0.9962 and 1.0029 of
#: `4/3 pi R^3` at resolutions 12, 16, 24 and 32, and a box of 7.3 x 4.1 x 5.7
#: — deliberately off the grid — at **1.0551**, 0.9750 and 0.9780. It
#: oscillates rather than converging, so a tight bound here would fire on
#: correct meshes.
#:
#: An earlier version of this measurement used a 10 x 6 x 8 box on a unit
#: grid and reported the volume as *exactly* 480.0000. That was the grid
#: aligning with the part, not accuracy.
SIM_MESH_VOLUME_TOLERANCE = 0.08

#: Peak displacement, as a fraction of the part's largest dimension, beyond
#: which a solved stage carries no validated accuracy claim.
#:
#: Not a stability limit — Tier 1 does not fall over out here, and across a
#: 400x load sweep no tetrahedron ever inverts. It is the edge of the regime
#: where the tier has been *checked against anything*. Measured on a
#: 60 x 10 x 8 Ecoflex cantilever at resolution 14, sweeping the tip load:
#:
#:      load N   peak dz   dz/L   ratio to FL^3/3EI + FL/kGA
#:      0.002       2.57  0.043   0.517
#:      0.005       6.40  0.107   0.515
#:      0.010      12.55  0.209   0.505
#:      0.020      23.07  0.384   0.464
#:      0.050      40.56  0.676   0.326
#:      0.100      50.84  0.847   0.204
#:
#: The plateau — two loads agreeing to 0.4% — is the linear regime, and it is
#: what makes 0.517 a measurement rather than a coincidence. It also lands
#: inside the recorded Tier 1 envelope of 0.36-0.56, which an isolated ratio
#: could not have told you. Past `dz/L` of about 0.11 the ratio falls, and
#: **that is not the solver getting worse**: `FL^3/3EI` is small-deflection
#: theory and stops applying. Which is the problem — beyond here the tier is
#: neither validated nor refuted, and an exported shape carries a confidence
#: nobody established.
#:
#: **These numbers replace the ones first recorded here.** The original sweep
#: passed explicit `bounds` to `tetrahedralize`, which starved the mesh: the
#: beam came out 58.3 x 8.0 x 8.0 for a part drawn 60 x 10 x 8, and the ratio
#: read 0.332 — *below* the tier's own envelope, which should have been the
#: tell. See `sim.tetmesh.MIN_PART_CELLS`. On the default bounds the same beam
#: meshes to 60.6 x 10.1 x 8.1 and reads 0.517.
#:
#: **Measured on one cantilever.** Whether the boundary travels to other
#: geometries is not known, so this warns rather than refuses.
LINEAR_REGIME_DEFLECTION = 0.15

#: Configurations a stage may be in. Required at the call site — a stage that
#: does not say whether its points are the nominal shape or a settled one is
#: ambiguous in a way that silently changes what a simulation means.
CONFIGURATIONS = ("nominal", "solved")


def _require_pxr():
    try:
        from pxr import Sdf, Usd, UsdGeom, Vt
    except ImportError as exc:  # pragma: no cover - exercised by absence only
        raise RuntimeError(
            "USD export needs the `pxr` module, from the `usd-core` package. "
            "It is an optional dependency: `uv pip install usd-core`. Without "
            "it this export is unavailable rather than approximate."
        ) from exc
    return Sdf, Usd, UsdGeom, Vt


def usd_stage_text(
    vertices,
    faces,
    *,
    configuration: str,
    youngs_modulus: Optional[Sequence[float]] = None,
    sim_points=None,
    sim_tets=None,
    rest_points=None,
    prim_name: str = "part",
    extra_metadata: Optional[dict] = None,
    component_selection: Optional[dict] = None,
) -> str:
    """A `.usda` stage carrying the part, in millimetres.

    `rest_points` is the undeformed position of every exported point. Given,
    the stage records how far the part moved relative to its own size and
    warns past `LINEAR_REGIME_DEFLECTION` — the edge of the regime where this
    project has checked its solver against a closed form at all.

    `sim_points`/`sim_tets` add a `UsdGeom.TetMesh` prim — the simulation
    mesh a volume deformable actually needs. Without it a consumer
    tetrahedralises the surface itself and simulates a discretisation this
    project never validated.

    ASCII rather than binary `.usdc`: it round-trips through
    `ExportToString`/`Open` without touching the filesystem, which is what
    lets the export be tested for what it *contains* rather than for whether a
    file appeared. Isaac Sim reads both.

    `youngs_modulus` is written as a per-point primvar in **pascals**, the
    unit the material model already uses. Per point rather than per face
    because the field is continuous and the mesh is a sampling of it; a
    consumer that wants per-face can average, and one that averages first
    cannot recover the variation.
    """
    Sdf, Usd, UsdGeom, Vt = _require_pxr()

    if configuration not in CONFIGURATIONS:
        raise ValueError(
            f"configuration must be one of {CONFIGURATIONS}, got "
            f"{configuration!r}. A stage that does not say whether its points "
            "are the nominal shape or a settled one is ambiguous: used as a "
            "simulation reference, a solved mesh starts pre-stressed and "
            "settles somewhere else again."
        )

    points = np.asarray(vertices, dtype=np.float64)
    indices = np.asarray(faces, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"vertices must be (N, 3), got {points.shape}")
    if indices.ndim != 2 or indices.shape[1] != 3:
        raise ValueError(f"faces must be (M, 3) triangles, got {indices.shape}")
    if len(points) == 0 or len(indices) == 0:
        raise ValueError("nothing to export: the mesh has no vertices or no faces")
    if indices.max() >= len(points) or indices.min() < 0:
        raise ValueError(
            f"face indices run outside the vertex array "
            f"({indices.min()}..{indices.max()} against {len(points)} vertices)"
        )

    stage = Usd.Stage.CreateInMemory()
    # Set before anything is authored, and both of them: `metersPerUnit`
    # alone leaves the up axis at USD's default, which is not what a Z-up
    # kernel produced.
    UsdGeom.SetStageMetersPerUnit(stage, MILLIMETRE)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    root = UsdGeom.Xform.Define(stage, "/root")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, f"/root/{prim_name}")

    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(indices.reshape(-1).astype(np.int32)))
    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray.FromNumpy(np.full(len(indices), 3, dtype=np.int32)))
    # A closed triangle mesh from marching cubes is not a subdivision cage.
    # Left at the default, a consumer is entitled to smooth the corners away.
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

    deflection_fraction = None
    if rest_points is not None:
        rest = np.asarray(rest_points, dtype=np.float64)
        if rest.shape != points.shape:
            raise ValueError(
                f"rest_points must match the exported points, got {rest.shape} "
                f"against {points.shape}; they index the same mesh"
            )
        extent = float(np.ptp(rest, axis=0).max())
        if extent > 0.0:
            peak = float(np.linalg.norm(points - rest, axis=1).max())
            deflection_fraction = peak / extent
            if deflection_fraction > LINEAR_REGIME_DEFLECTION:
                warnings.warn(
                    f"peak displacement is {deflection_fraction:.2f} of the "
                    "part's largest dimension, past the "
                    f"{LINEAR_REGIME_DEFLECTION} where this project has "
                    "checked its solver against anything. The measured "
                    "cantilever held a ratio of 0.332 to closed form up to "
                    "0.137 and then fell away — not because the solver "
                    "degrades but because small-deflection theory stops "
                    "applying, so out here the tier is neither validated nor "
                    "refuted. The shape is exported; the confidence in it is "
                    "not established.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    sim_volume = None
    if (sim_points is None) != (sim_tets is None):
        raise ValueError(
            "a simulation mesh needs both `sim_points` and `sim_tets`; one "
            "without the other is not a mesh"
        )
    if sim_points is not None:
        sim_pts = np.asarray(sim_points, dtype=np.float64)
        sim_idx = np.asarray(sim_tets, dtype=np.int64)
        if sim_pts.ndim != 2 or sim_pts.shape[1] != 3:
            raise ValueError(f"sim_points must be (N, 3), got {sim_pts.shape}")
        if sim_idx.ndim != 2 or sim_idx.shape[1] != 4:
            raise ValueError(f"sim_tets must be (M, 4), got {sim_idx.shape}")
        if len(sim_idx) == 0:
            raise ValueError("the simulation mesh has no tetrahedra")
        if sim_idx.max() >= len(sim_pts) or sim_idx.min() < 0:
            raise ValueError(
                f"tet indices run outside the simulation vertex array "
                f"({sim_idx.min()}..{sim_idx.max()} against {len(sim_pts)})"
            )

        # Signed volume per tet. An inverted element is not a rounding
        # problem: PhysX will take it, and a negative-volume element has a
        # negative Jacobian, so the first step drives it further inside out.
        # Refused rather than warned about, because there is no reading of the
        # stage under which it is what the author meant.
        corner = sim_pts[sim_idx]
        signed = np.einsum(
            "ij,ij->i", corner[:, 1] - corner[:, 0],
            np.cross(corner[:, 2] - corner[:, 0],
                     corner[:, 3] - corner[:, 0])) / 6.0
        inverted = int((signed <= 0.0).sum())
        if inverted:
            raise ValueError(
                f"{inverted} of {len(signed)} tetrahedra have non-positive "
                "volume. An inverted element has a negative Jacobian, so a "
                "solver does not reject it — it drives it further inside out "
                "from the first step. The mesh is wrong, not imprecise."
            )
        sim_volume = float(signed.sum())

        sim_mesh = UsdGeom.TetMesh.Define(stage, f"/root/{prim_name}_sim")
        sim_mesh.CreatePointsAttr(
            Vt.Vec3fArray.FromNumpy(sim_pts.astype(np.float32)))
        sim_mesh.CreateTetVertexIndicesAttr(
            Vt.Vec4iArray.FromNumpy(sim_idx.astype(np.int32)))

    modulus_range = None
    if youngs_modulus is not None:
        values = np.asarray(youngs_modulus, dtype=np.float32)
        if values.shape != (len(points),):
            raise ValueError(
                f"youngs_modulus must carry one value per vertex, got "
                f"{values.shape} against {len(points)} vertices"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(
                "the material field gave a non-finite modulus at some vertex; "
                "exporting it would put NaN into a simulation input"
            )
        if float(values.min()) <= 0.0:
            raise ValueError(
                f"the material field gave a modulus of {float(values.min()):.4g} "
                "Pa; a non-positive stiffness is not a material"
            )
        primvars = UsdGeom.PrimvarsAPI(mesh)
        primvar = primvars.CreatePrimvar(
            "youngsModulus", Sdf.ValueTypeNames.FloatArray,
            UsdGeom.Tokens.vertex)
        primvar.Set(Vt.FloatArray.FromNumpy(values))

        low, high = float(values.min()), float(values.max())
        modulus_range = (low, high)
        ratio = high / low
        if ratio > STIFFNESS_RATIO_WARN:
            warnings.warn(
                f"this part spans {ratio:.3g}x in Young's modulus "
                f"({low:.4g} to {high:.4g} Pa). An FEM over that range is "
                "badly conditioned whatever solves it, so a consumer may get "
                "slow convergence or a plausible wrong answer rather than a "
                "failure. The range is recorded in the stage's "
                "`softcad:youngsModulusRange` so it is discoverable without "
                "re-reading every vertex.",
                RuntimeWarning,
                stacklevel=2,
            )

    custom = {
        "softcad:configuration": configuration,
        "softcad:lengthUnit": "millimetre",
        # Written out even though `metersPerUnit` already says it. The
        # metadata is for a human reading the file; the stage metadata is for
        # the importer. They must agree, and a test checks that they do.
        "softcad:metersPerUnit": MILLIMETRE,
        "softcad:carries": "geometry and material field only — no feature "
                           "tree, no boundary conditions, no accuracy envelope",
        "softcad:componentSelectionStatus": "recorded" if component_selection is not None else "unknown",
        "softcad:componentSelection": json.dumps(component_selection, sort_keys=True, allow_nan=False),
        "softcad:componentSelectionCoordinates": "rest configuration; geometric mesh volumes in mm^3; complete authored coverage unverified",
    }
    if component_selection is not None and component_selection["discarded_tet_count"] > 0:
        warnings.warn(
            f"the simulation mesh retained {component_selection['retained_tet_count']} of "
            f"{component_selection['candidate_tet_count']} observed tetrahedra and discarded "
            f"{component_selection['discarded_volume_mm3']:.12g} mm^3 of rest mesh geometry. "
            "Matching exported surface and simulation volumes do not clear this component omission.",
            RuntimeWarning, stacklevel=2)
    if deflection_fraction is not None:
        custom["softcad:peakDeflectionFraction"] = deflection_fraction
        custom["softcad:linearRegimeLimit"] = LINEAR_REGIME_DEFLECTION

    if sim_volume is not None:
        surface = np.asarray(vertices)[np.asarray(faces)]
        surface_volume = float(np.einsum(
            "ij,ij->i", surface[:, 0],
            np.cross(surface[:, 1], surface[:, 2])).sum() / 6.0)
        custom["softcad:simulationMeshVolume"] = sim_volume
        custom["softcad:surfaceMeshVolume"] = surface_volume
        custom["softcad:simulationTetCount"] = len(np.asarray(sim_tets))
        if surface_volume > 0.0:
            ratio = sim_volume / surface_volume
            custom["softcad:simulationVolumeRatio"] = ratio
            if abs(ratio - 1.0) > SIM_MESH_VOLUME_TOLERANCE:
                warnings.warn(
                    f"the simulation mesh encloses {ratio:.4f} of the surface "
                    "mesh's volume. They are meant to be the same solid at "
                    "two discretisations, so a gap this size means the "
                    "consumer will simulate a part that is not the one shown. "
                    "Both volumes are recorded in the stage.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    if modulus_range is not None:
        custom["softcad:youngsModulusRange"] = list(modulus_range)
        custom["softcad:youngsModulusUnit"] = "pascal"
    if extra_metadata:
        overlap = set(extra_metadata) & set(custom)
        if overlap:
            raise ValueError(
                f"extra_metadata would overwrite stage-critical keys: "
                f"{sorted(overlap)}"
            )
        custom.update(extra_metadata)
    stage.SetMetadata("customLayerData", custom)

    return stage.GetRootLayer().ExportToString()


def read_stage_text(text: str):
    """Read a `.usda` back: `(points, faces, primvars, metadata)`.

    Here rather than in the tests because a round-trip is the only honest
    check that an export carries what it claims, and a reader written inside
    the test file would be free to drift from the writer.
    """
    Sdf, Usd, UsdGeom, Vt = _require_pxr()

    layer = Sdf.Layer.CreateAnonymous(".usda")
    # `ImportFromString` returns False for some malformed input and *raises*
    # `pxr.Tf.ErrorException` from the text parser for the rest, so both have
    # to be handled or a caller sees a PEGTL parse trace instead of a sentence.
    try:
        imported = layer.ImportFromString(text)
    except Exception as exc:  # noqa: BLE001 — pxr raises its own error type
        raise ValueError(f"this is not a readable USD stage: {exc}") from exc
    if not imported:
        raise ValueError("this is not a readable USD stage")
    stage = Usd.Stage.Open(layer)

    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    if len(meshes) != 1:
        raise ValueError(f"expected exactly one mesh prim, found {len(meshes)}")
    mesh = UsdGeom.Mesh(meshes[0])

    tet_prims = [p for p in stage.Traverse() if p.IsA(UsdGeom.TetMesh)]
    if len(tet_prims) > 1:
        raise ValueError(
            f"expected at most one simulation mesh, found {len(tet_prims)}; "
            "the deformable schema binds to a single mesh"
        )

    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    flat = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if counts.size and not np.all(counts == 3):
        raise ValueError("the stage carries a non-triangular face")
    faces = flat.reshape(-1, 3)

    primvars = {}
    for primvar in UsdGeom.PrimvarsAPI(mesh).GetPrimvars():
        value = primvar.Get()
        if value is not None:
            primvars[primvar.GetPrimvarName()] = np.asarray(value)

    metadata = dict(stage.GetMetadata("customLayerData") or {})
    metadata["metersPerUnit"] = UsdGeom.GetStageMetersPerUnit(stage)
    metadata["upAxis"] = UsdGeom.GetStageUpAxis(stage)

    if tet_prims:
        tet = UsdGeom.TetMesh(tet_prims[0])
        metadata["simulationPoints"] = np.asarray(
            tet.GetPointsAttr().Get(), dtype=np.float64)
        metadata["simulationTets"] = np.asarray(
            tet.GetTetVertexIndicesAttr().Get(), dtype=np.int64)

    return points, faces, primvars, metadata
