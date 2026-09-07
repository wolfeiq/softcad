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
"""

from __future__ import annotations

import warnings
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
    prim_name: str = "part",
    extra_metadata: Optional[dict] = None,
) -> str:
    """A `.usda` stage carrying one mesh, in millimetres.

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
    }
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
    return points, faces, primvars, metadata
