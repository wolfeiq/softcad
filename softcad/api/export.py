"""Export endpoints: STL of the part, STL of each mold half, and the
multi-material / grayscale volume as a zipped slice stack.

Files are streamed back rather than written into the project directory: an
export is a build artifact of a particular parameter set, and leaving stale
ones around next to the project would make it ambiguous which STL matches
the current tree.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import io
import json
import zipfile
from typing import Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict

from ..fab import (
    DoseCalibration,
    compensate,
    compensation,
    detect_undercuts,
    grayscale_doses,
    material_labels,
    minimum_wall,
    parting_plane,
    registration_pins,
    sample_volume,
    seat_reachability,
    two_part_mold,
)
from ..mesh import repair
from ..mesh.marching_cubes import marching_cubes
from .store import store
from . import jobs

router = APIRouter(prefix="/export", tags=["export"])

EXPORT_RESOLUTION = (96, 96, 96)
_EXPORT_RECORD = contextvars.ContextVar("export_record", default=None)


def _record(project_id):
    snapshot = _EXPORT_RECORD.get()
    if snapshot is not None and snapshot.id == project_id:
        return snapshot
    return store.get(project_id)


async def _coordinated(request, project_id, kind, build, *args, retain_kind=None, publish=None):
    try:
        record = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    design_revision = request.headers.get("X-Design-Revision")
    try:
        jobs.check_revision(record, design_revision)
    except jobs.RevisionMismatch as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    revision = request.headers.get("X-Project-Revision")
    if revision is not None:
        try:
            expected = int(revision)
        except ValueError:
            raise HTTPException(400, "X-Project-Revision must be a nonnegative integer")
        if expected < 0 or str(expected) != revision.strip():
            raise HTTPException(400, "X-Project-Revision must be a nonnegative integer")
        if expected != record.revision:
            raise HTTPException(409, "the project changed; refresh before starting this export")
    try:
        execution = jobs.admit(record, kind, request.headers.get("X-Request-ID"))
    except (jobs.JobBusy, jobs.JobCancelled) as exc:
        raise HTTPException(409, str(exc))
    headers = {"X-Job-ID": execution["id"],
               "X-Project-Revision": str(execution["revision"]),
               "X-Design-Revision": execution["revision_id"]}

    def compute():
        token = _EXPORT_RECORD.set(execution["working"])
        try:
            result = build(project_id, *args)
            return result if isinstance(result, Response) else JSONResponse(result)
        finally:
            _EXPORT_RECORD.reset(token)

    async def run():
        execution["started"] = True
        try:
            if execution["cancelled"]:
                raise asyncio.CancelledError
            await jobs.broadcast(record)
            result = await jobs.run_in_worker(compute)
            if not jobs.current(record, execution):
                raise HTTPException(409, "export cancelled or project changed; discard this result",
                                    headers=headers)
            result.headers.update(headers)
            return result
        finally:
            await jobs.finish(record, execution)

    async def watch_disconnect():
        while not execution["task"].done():
            if await request.is_disconnected():
                await jobs.cancel(record, execution)
                return
            await asyncio.sleep(0.05)

    task = asyncio.create_task(run())
    execution["task"] = task
    watcher = asyncio.create_task(watch_disconnect())
    try:
        result = await asyncio.shield(task)
        if publish is not None and await request.is_disconnected():
            # The watcher can miss a disconnect queued during the final idle
            # broadcast. Durable publication must also check this boundary.
            execution["cancelled"] = True
        # finish broadcasts before returning, so edits can arrive during that
        # await. Recheck the snapshot at the final HTTP publication boundary.
        if (execution["cancelled"] or record.revision != execution["revision"]
                or record.revision_id != execution["revision_id"]
                or record.document.to_json() != execution["source"]):
            raise HTTPException(409, "export cancelled or project changed; discard this result",
                                headers=headers)
        if retain_kind is not None:
            # Publish only on the event loop after the final snapshot check.
            # Workers cannot install stale evidence into the live project.
            record.fabrication_reports[retain_kind] = json.loads(result.body)
        if publish is not None:
            # Synchronous publication runs after final identity/cancellation
            # checks, with no await between checking and atomic persistence.
            result = publish(record, result)
            result.headers.update(headers)
        return result
    except asyncio.CancelledError:
        if task.done() and task.cancelled():
            raise HTTPException(409, "export cancelled; no result was published", headers=headers)
        # ASGI cancellation must not orphan a running native computation.
        # The independently owned task keeps admission until its worker exits.
        await jobs.cancel(record, execution)
        raise
    finally:
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass


class MoldRequest(BaseModel):
    axis: str = "z"
    value: float = 0.0
    wall: float = 8.0
    shrink: float = 0.0
    pin_positions: Optional[list] = None
    pin_radius: float = 2.0
    pin_height: float = 8.0
    pin_clearance: float = 0.15
    resolution: int = 80
    #: Added to a declared insert's seat so the insert actually drops in.
    #:
    #: Mirrors `pin_radius`'s neighbour `mold.pin_clearance` at 0.15 and
    #: carries the same status: it is the same physical fit -- a printed socket
    #: receiving a rigid body -- and the same UNMEASURED number. It is
    #: deliberately not derived from `fab/shrinkage.py`, which compensates the
    #: CAST material and points the other way physically: silicone shrinks onto
    #: an insert and grips it. Naming the coupling to the pin figure is honest;
    #: manufacturing a tolerance out of the shrinkage model would not be.
    seat_clearance: float = 0.15


class VolumeRequest(BaseModel):
    mode: str = "grayscale"          # "grayscale" or "labels"
    spacing_mm: Optional[float] = None
    resolution: int = 48
    # measured (modulus, level) pairs from the printer's calibration ladder
    calibration_moduli: Optional[list] = None
    calibration_levels: Optional[list] = None


#: Tet resolution for the exported simulation mesh.
#:
#: 8, matching `ws.SOLVE_RESOLUTION`, so the mesh handed off is the
#: discretisation this project's own solver runs on rather than a finer one it
#: has never validated. A test pins the two together; they drifting apart
#: would mean exporting a mesh nothing here has solved.
SOLVE_TET_RESOLUTION = 8


def _compile(project_id: str):
    try:
        record = _record(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    if record.document.is_empty:
        raise HTTPException(400, "project has no geometry")
    return record.document.compile()


def _compile_with_document(project_id: str):
    """`(field, document)`, for routes that need design intent as well as shape.

    `_compile` returns a `Field`, and a Field cannot say which of its volume is
    a declared rigid insert -- a union erases which operand a point came from
    and every op in `fields/ops.py` drops `provenance`. That erasure is why
    `Document.inclusions()` exists at all, and why a route needing the fact has
    to keep the document rather than the compiled shape.

    Separate from `_compile` so routes that genuinely only need geometry are
    not handed a document they might start guessing from.
    """
    try:
        record = _record(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    if record.document.is_empty:
        raise HTTPException(400, "project has no geometry")
    return record.document.compile(), record.document


def _stl_bytes(field, resolution) -> bytes:
    try:
        mesh = marching_cubes(field, resolution=resolution)
    except ValueError as exc:
        raise HTTPException(400, f"nothing to mesh: {exc}")
    mesh = repair.clean(mesh)
    return mesh.export(file_type="stl")


def _build_stl(project_id: str):
    field = _compile(project_id)
    data = _stl_bytes(field, EXPORT_RESOLUTION)
    return Response(
        content=data,
        media_type="model/stl",
        headers={"Content-Disposition": f'attachment; filename="{project_id}.stl"'},
    )


def _build_obj(project_id: str):
    """Nominal geometry only, with the admitted document's identity."""
    from importlib.metadata import PackageNotFoundError, version
    from ..mesh.obj import geometry_obj, validate_mesh

    field, document = _compile_with_document(project_id)
    record = _record(project_id)
    try:
        mesh = marching_cubes(field, resolution=EXPORT_RESOLUTION)
        validate_mesh(mesh)
        mesh = repair.clean(mesh)
        validate_mesh(mesh)
    except ValueError as exc:
        raise HTTPException(400, f"cannot export OBJ geometry: {exc}") from exc
    source = json.dumps(json.loads(document.to_json()), sort_keys=True,
                        separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    try:
        software = version("softcad")
    except PackageNotFoundError:
        software = "unknown"
    provenance = {
        "schema_version": 1, "project_id": project_id,
        "design_revision_id": record.revision_id, "variant_id": record.active_variant_id,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_canonicalization": "UTF-8 JSON; sorted keys; compact separators; ensure_ascii=False; allow_nan=False",
        "software": {"name": "softcad", "version": software},
        "configuration": "nominal", "units": "mm", "up_axis": "Z",
        "resolution": list(EXPORT_RESOLUTION),
        "vertices": len(mesh.vertices), "triangles": len(mesh.faces),
        "physical_validation": "unknown",
        "limitations": [
            "Geometry only: no material field, textures, feature tree, boundary conditions or solver motion.",
            "Supported authored domains bound extraction; generic fields retain heuristic bounds. Finite grids can miss thin features.",
            "Mesh serialization does not qualify manufacturing or physical behavior.",
        ],
    }
    return Response(geometry_obj(mesh, provenance), media_type="model/obj",
                    headers={"Content-Disposition": f'attachment; filename="{project_id}.obj"'})


def _build_usd(project_id: str):
    """The part as a USD stage, for hand-off to a contact simulator.

    Mary's P5: author, materialize and validate here; hand off for
    manipulation. So this carries geometry, the material field sampled at the
    vertices, and which configuration the points are in — and nothing else.
    It is not a project format and cannot round-trip a design: no feature
    tree, no boundary conditions, no accuracy envelope. The stage says so in
    its own `customLayerData` rather than leaving a consumer to discover it.

    **Points are the nominal shape unless a solve is retained**, in which case
    they are the settled one and the stage is labelled `solved`. The
    distinction is not cosmetic: a deformed mesh used as a simulation's
    reference starts pre-stressed and settles somewhere else again, and the
    two files are indistinguishable by inspection.

    503 rather than 500 when `usd-core` is absent, because that is a
    deployment fact and not a bad request — the message names the extra.
    """
    from ..fab.usd import usd_stage_text

    try:
        record = _record(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    if record.document.is_empty:
        raise HTTPException(400, "project has no geometry")

    # Compiled either way: the material lives on the field, not on the
    # document, so the solved branch needs it too. Compiling is cheap next to
    # meshing, and reusing the retained mesh is what makes the solved export
    # the settled shape rather than a re-mesh of the nominal one.
    field = record.document.compile()

    snapshot = getattr(record, "last_solve", None)
    solved_tets = None
    if snapshot is not None and getattr(snapshot, "mesh", None) is not None:
        # `SolveSnapshot.mesh` is the **tet** mesh — it is retained because
        # `strain_report` needs `mesh.tets`, and it has no `.faces` at all.
        # Two things follow, and getting either wrong produces a stage that
        # loads and renders:
        #
        #   * the shell has to be derived, with `outer_surface_faces`;
        #   * `mesh.vertices` are the **rest** positions. The deformed ones
        #     are `result.positions`. Exporting the former under the label
        #     "solved" is exactly the pre-stressed-reference hazard
        #     `fab.usd` warns about, and it is invisible in the file.
        from ..sim.tetmesh import outer_surface_faces

        rest = np.asarray(snapshot.mesh.vertices, dtype=np.float64)
        tets = np.asarray(snapshot.mesh.tets, dtype=np.int64)
        vertices = np.asarray(snapshot.result.positions, dtype=np.float64)
        if vertices.shape != rest.shape:
            raise HTTPException(
                500,
                f"the retained solve has {len(vertices)} positions for "
                f"{len(rest)} mesh vertices; they index the same array and "
                "cannot disagree",
            )
        faces = np.asarray(outer_surface_faces(rest, tets), dtype=np.int64)
        solved_tets = tets
        configuration = "solved"
    else:
        try:
            mesh = marching_cubes(field, resolution=EXPORT_RESOLUTION)
        except ValueError as exc:
            raise HTTPException(400, f"nothing to mesh: {exc}")
        mesh = repair.clean(mesh)
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        configuration = "nominal"

    # `field.material` is the same handle the solver samples at `ws.py`'s
    # strain-margin path, so the exported modulus is the one the solve used
    # rather than a second reading of the palette.
    modulus = None
    material = getattr(field, "material", None)
    if material is not None:
        modulus = np.asarray(
            material.youngs_modulus(vertices.astype(np.float32)),
            dtype=np.float32)

    # The simulation mesh, at the resolution the interactive solver uses. A
    # volume deformable needs a tet mesh; without one the consumer
    # tetrahedralises the surface itself and simulates a discretisation this
    # project never validated. Built rather than retained because
    # `SolveSnapshot` keeps the surface mesh and the result, not the tets.
    from ..sim.tetmesh import tetrahedralize

    sim_points = sim_tets = None
    component_selection = None
    if solved_tets is not None:
        # The solve's own mesh, in its solved positions — the same array the
        # surface above indexes. Re-tetrahedralising here would hand off a
        # different discretisation from the one that produced the shape.
        sim_points, sim_tets = vertices, solved_tets
        component_selection = getattr(snapshot.mesh, "component_selection", None)
    else:
        try:
            tet_mesh = tetrahedralize(field, resolution=SOLVE_TET_RESOLUTION)
            sim_points = np.asarray(tet_mesh.vertices, dtype=np.float64)
            sim_tets = np.asarray(tet_mesh.tets, dtype=np.int64)
            component_selection = getattr(tet_mesh, "component_selection", None)
        except Exception:  # noqa: BLE001 — the surface is still worth exporting
            sim_points = sim_tets = None

    metadata = {"softcad:project": project_id}
    if sim_points is not None and solved_tets is None:
        metadata["softcad:simulationResolution"] = SOLVE_TET_RESOLUTION
    if solved_tets is not None:
        metadata["softcad:solveQuality"] = str(snapshot.quality)
        metadata["softcad:peakDisplacement"] = float(
            np.linalg.norm(vertices - rest, axis=1).max())
    if modulus is not None:
        # Stated because it is the sharpest thing a consumer can be told about
        # this hand-off: the part carries material that *this* project's
        # interactive tier refuses outright, so any solved configuration in
        # the stage came from a solver that could not represent every phase of
        # it. The seed `loaded_finger` is a PLA spine at 3500x the ceiling.
        from ..sim.xpbd import TIER1_STIFFNESS_CEILING

        beyond = float((np.asarray(modulus) > TIER1_STIFFNESS_CEILING).mean())
        if beyond > 0.0:
            metadata["softcad:beyondTier1Ceiling"] = beyond
            metadata["softcad:tier1StiffnessCeiling"] = float(
                TIER1_STIFFNESS_CEILING)

    try:
        text = usd_stage_text(
            vertices, faces,
            configuration=configuration,
            youngs_modulus=modulus,
            sim_points=sim_points,
            sim_tets=sim_tets,
            # Only for a solved stage: a nominal one has not moved, so a
            # deflection fraction there would be a decorative zero.
            rest_points=(rest if solved_tets is not None else None),
            extra_metadata=metadata,
            component_selection=(component_selection.to_dict() if component_selection is not None else None),
        )
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))

    return Response(
        content=text,
        media_type="model/vnd.usda",
        headers={"Content-Disposition":
                 f'attachment; filename="{project_id}.usda"'},
    )


def _build_undercuts(project_id: str, body: MoldRequest):
    field = _compile(project_id)
    report = detect_undercuts(field, parting_plane(body.axis, body.value), resolution=48)
    return {
        "fraction": report.fraction,
        "worstDepth": report.worst_depth,
        "isMoldable": report.is_moldable,
        "summary": report.summary(),
        "pointCount": int(len(report.points)),
    }


class DraftRequest(BaseModel):
    """Saved settings are authoritative; request-time overrides are refused."""
    model_config = ConfigDict(extra="forbid")


def _build_draft(project_id: str):
    from ..fab.mold import DRAFT_PERCENTILE, sample_draft_angles

    field, document = _compile_with_document(project_id)
    settings = document.fabrication_settings
    if settings is None or "draft" not in settings:
        raise HTTPException(409, "save the draft-check settings before running this check")
    draft = settings["draft"]
    try:
        samples = sample_draft_angles(field, parting_plane(draft["axis"], draft["position_mm"]),
                                     resolution=draft["resolution"], bounds=draft["bounds_mm"])
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    angles = samples.angles
    usable = len(angles)
    statistics = {
        "minimum_degrees": float(np.min(angles)) if usable else None,
        "median_degrees": float(np.median(angles)) if usable else None,
        "percentile_degrees": float(np.percentile(angles, DRAFT_PERCENTILE)) if usable else None,
        "percentile": DRAFT_PERCENTILE,
        "fraction_below_required": float(np.mean(angles < draft["required_degrees"])) if usable else None,
    }
    known = bool(usable and not samples.invalid_normal_count and not samples.invalid_field_count
                 and not samples.parting_line_count)
    notes = [
        "Nominal geometry only. This is sampled angle evidence, not a physical mold-release "
        "or deformed-demolding qualification.",
        f"Each half pulls outward along its own +/-{draft['axis']} direction from the "
        f"parting plane at {draft['position_mm']:g} mm. Signed draft is asin(normal dot pull): "
        "0 degrees is parallel, negative opposes the pull, and 90 degrees is perpendicular.",
        "The requested threshold is compared only with the fifth percentile of usable samples; "
        "a small adverse region can be missed even when that percentile meets the threshold. "
        "Review the minimum and below-threshold sample fraction too.",
        "Fractions count field-band samples, not surface area. General implicit fields do not "
        "guarantee metric distance, so abs(phi) < grid spacing is not a guaranteed physical "
        "surface band. Gradients use finite differences; sharp edges and thin features may be unresolved.",
        "Automatic or supplied bounds define the inspected region; neither proves that every "
        "feature was included. A clean sampled result does not establish complete coverage.",
        "Invalid field/normal samples and samples exactly on the parting plane have no angle verdict. "
        "When any are present, displayed statistics describe only the usable subset and the "
        "threshold verdict remains unknown.",
        "Saved settings persist with the design. Computed results are retained only for the "
        "current input revision in this server session and are invalidated by edits.",
    ]
    return {
        "kind": "mold_draft", "revision_id": _record(project_id).revision_id,
        "settings": settings, "status": "sampled" if known else "unknown",
        "statistics": statistics,
        "sample_count": samples.sample_count, "valid_normal_count": usable,
        "invalid_normal_count": samples.invalid_normal_count,
        "invalid_field_count": samples.invalid_field_count,
        "parting_line_count": samples.parting_line_count,
        "sampled_threshold_met": bool(statistics["percentile_degrees"] >= draft["required_degrees"]) if known else None,
        "sampling": {"resolution": draft["resolution"], "bounds_mm": samples.bounds_mm,
                     "spacing_mm": samples.spacing_mm, "gradient_step_mm": samples.spacing_mm * .25},
        "qualification": {"certifiable": False, "physical_release": "unknown"},
        "notes": notes,
    }


@router.post("/{project_id}/draft")
async def check_draft(project_id: str, body: DraftRequest, request: Request):
    return await _coordinated(request, project_id, "mold_draft", _build_draft, retain_kind="draft")


@router.get("/{project_id}/draft.json")
async def retained_draft(project_id: str, request: Request, expected_revision_id: Optional[str] = None):
    """Download the retained server result, without recomputing or client data."""
    try:
        record = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    header = request.headers.get("X-Design-Revision")
    try:
        # Query support permits ordinary download anchors. Both supplied
        # identities must agree; no awaits separate this check and selection.
        if expected_revision_id is not None:
            jobs.check_revision(record, expected_revision_id)
        if header is not None:
            jobs.check_revision(record, header)
        expected = expected_revision_id if expected_revision_id is not None else header
        if expected is None:
            raise ValueError("a retained draft download requires expected_revision_id or X-Design-Revision")
        if header is not None and expected_revision_id is not None and header != expected_revision_id:
            raise ValueError("query and header design revision identities disagree")
    except jobs.RevisionMismatch as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    report = record.fabrication_reports.get("draft")
    if report is None or report["revision_id"] != record.revision_id:
        raise HTTPException(404, "no draft check retained for these inputs; run the check first")
    return JSONResponse(report, headers={
        "X-Design-Revision": record.revision_id,
        "Content-Disposition": f'attachment; filename="{project_id}-draft.json"',
    })


def _effective_request_mold(body: MoldRequest) -> dict:
    """Normalize legacy request names without changing their defaults or XYZ pins."""
    return {"axis": body.axis, "position_mm": body.value, "wall_mm": body.wall,
            "cavity_offset_mm": body.shrink, "resolution": body.resolution,
            "seat_clearance_mm": body.seat_clearance,
            "pins": {"centres_xyz_mm": [list(position) for position in (body.pin_positions or [])],
                     "radius_mm": body.pin_radius, "height_mm": body.pin_height,
                     "clearance_mm": body.pin_clearance}}


def _effective_saved_mold(recipe: dict, *, schema_version=2) -> dict:
    from ..fabrication_settings import mold_pin_positions, validate_mold_recipe

    recipe = validate_mold_recipe(recipe, schema_version=schema_version)
    effective = {key: recipe[key] for key in ("axis", "position_mm", "wall_mm",
            "cavity_offset_mm", "resolution", "seat_clearance_mm")} | {
        "pins": {"centres_xyz_mm": mold_pin_positions(recipe),
                 **{key: recipe["pins"][key] for key in ("radius_mm", "height_mm", "clearance_mm")}}}
    if schema_version >= 3:
        effective["channels"] = recipe["channels"]
    if schema_version >= 4:
        effective["compensation"] = recipe["compensation"]
    return effective


def _build_mold(project_id: str, body: MoldRequest):
    """Legacy explicit-request export; saved recipes do not replace its inputs."""
    return _build_mold_package(project_id, _effective_request_mold(body), "request")


class MoldRecipeRequest(BaseModel):
    """The admitted saved recipe is authoritative; no request overrides."""
    model_config = ConfigDict(extra="forbid")


def _build_saved_mold(project_id: str):
    settings = _record(project_id).document.fabrication_settings
    if settings is None or "mold" not in settings:
        raise HTTPException(409, "save a mold recipe before downloading its mold halves")
    return _build_mold_package(project_id, _effective_saved_mold(
        settings["mold"], schema_version=settings["schema_version"]), "saved")


def _mold_channel_field(channels):
    """Union centered straight bores; sprue/vent roles do not alter geometry."""
    from ..fields.ops import union
    from ..fields.primitives import cylinder

    combined = None
    for channel in channels:
        bore = cylinder(channel["radius_mm"], channel["total_length_mm"],
                        center=channel["center_xyz_mm"], axis=channel["axis"])
        combined = bore if combined is None else union(combined, bore)
    return combined


def _build_mold_package(project_id: str, effective: dict, recipe_source: str):
    """Both existing STL halves and diagnostics, pinned to the reserved inputs.

    The manifest describes nominal construction and sampled diagnostics. It
    does not qualify physical release, fit, pin placement or unique alignment.
    """
    field, document = _compile_with_document(project_id)
    record = _record(project_id)
    parting = parting_plane(effective["axis"], effective["position_mm"])

    pins = None
    pin_settings = effective["pins"]
    if pin_settings["centres_xyz_mm"]:
        pins = registration_pins(
            [tuple(p) for p in pin_settings["centres_xyz_mm"]],
            radius=pin_settings["radius_mm"], height=pin_settings["height_mm"],
            axis=effective["axis"],
        )

    # Declared inserts are placed, not cast: the cavity leaves them a seat
    # rather than a void to fill. Read off the DOCUMENT, because the
    # compiled field cannot say which volume was declared rigid.
    inclusions = document.inclusions()
    compensation_inputs = effective.get("compensation")
    compensation_evidence = None
    if compensation_inputs is not None:
        if compensation_inputs["shrinkage"] > 0 and inclusions:
            raise HTTPException(400, "Positive mold cure compensation with declared rigid inserts "
                                "is unsupported: this free-shrinkage model cannot predict constrained "
                                "shrinkage around an insert. Disable compensation for the existing "
                                "nominal insert-seat export.")
        try:
            factors = compensation(compensation_inputs["shrinkage"], compensation_inputs["kind"])
            if compensation_inputs["shrinkage"] > 0:
                field = compensate(field, compensation_inputs["shrinkage"], compensation_inputs["kind"],
                                   about=compensation_inputs["about_xyz_mm"])
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        compensation_evidence = {
            **compensation_inputs, "factor": factors.factor,
            "equivalent_linear_fraction": factors.linear,
            "equivalent_volumetric_fraction": factors.volumetric,
            "operation": "scale_cast_part_about_explicit_world_center_before_cavity_offset",
            "fixed_world_mm": ["parting_plane", "registration_pins", "pin_clearance", "channels",
                               "wall_thickness", "seat_clearance"],
            "physical_calibration": "unknown", "constrained_shrinkage": "unsupported",
        }
    channels = effective.get("channels", [])
    bores = _mold_channel_field(channels)
    halves = two_part_mold(field, parting, wall=effective["wall_mm"], shrink=effective["cavity_offset_mm"],
                           pins=pins, inclusions=inclusions,
                           sprues=bores,
                           pin_clearance=pin_settings["clearance_mm"],
                           seat_clearance=effective["seat_clearance_mm"])
    report = detect_undercuts(field, parting, resolution=48)
    seats = seat_reachability(halves, parting)
    resolution = (effective["resolution"],) * 3
    limitations = [
        "Geometric construction only; physical release and fit have not been validated.",
        "Clearances are saved inputs, not measured manufacturing tolerances. Pin height is the total "
        "centered cylinder height; half protrudes beyond the parting plane for saved recipes.",
        "Pin placement, overlap with the cavity, unique alignment and adequate sampling are unverified.",
        "Cavity offset is an implicit-field offset in mm, separate from percentage cure compensation; "
        "general fields need not be metric distance fields.",
        "Undercut fractions count sampled field-band points, not surface area; worst_depth is a "
        "normal-projection/grid-spacing proxy, not a measured obstruction or extraction distance.",
        "Seat reachability is a sampled nominal diagnostic and may miss thin enclosing skins.",
        "The manifest identifies inputs and member bytes; it is not a manufacturing or reproducibility certificate.",
    ]
    channel_recipe = recipe_source == "saved" and "channels" in effective
    if channel_recipe:
        limitations.extend([
            "Channels are manually placed centered cylinders, subtracted from both mold halves after "
            "pin construction. Sprue and vent roles record intent only; no size, flow or placement rule is applied.",
            "Channel connectivity from cavity to exterior, high-point venting, fill/vent flow and structural "
            "effects on pins or seats are unverified. Bores outside the mold may have no effect; thin bores may be unresolved.",
            "The undercut and seat diagnostics above inspect the construction part/seat geometry, not channel connectivity.",
        ])
    if compensation_evidence is not None:
        limitations.extend([
            "Cure compensation assumes free isotropic shrinkage using an explicit user-supplied "
            "convention, fraction and world-space center; physical calibration is unknown.",
            "Only the cast-part field is scaled before the saved cavity offset. Parting plane, "
            "pins, sockets, channels, wall thickness and clearances stay in saved world millimetres. "
            "The surrounding block is regenerated from the enlarged part plus the saved wall.",
            "Review pin/cavity intersections and channel connections after compensation. The app's "
            "nominal part preview and separate undercut button do not show the enlarged cavity. "
            "This ZIP's undercut sampling uses the export construction field.",
        ])
    members = {
        f"{project_id}_core.stl": _stl_bytes(halves.core, resolution),
        f"{project_id}_cavity.stl": _stl_bytes(halves.cavity, resolution),
        "undercut_report.txt": (report.summary() + "\n" + seats.summary() + "\n\n"
                                 + "\n".join(limitations) + "\n").encode("utf-8"),
    }
    canonical_source = json.dumps(json.loads(document.to_json()), sort_keys=True,
                                  separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    from importlib.metadata import PackageNotFoundError, version
    try:
        software_version = version("softcad")
    except PackageNotFoundError:
        software_version = "unknown"
    manifest = {
        "schema_version": 3 if "compensation" in effective else (2 if channel_recipe else 1),
        "kind": ("cure_compensated_two_part_mold" if compensation_inputs is not None and
                 compensation_inputs["shrinkage"] > 0 else "nominal_two_part_mold"),
        "project_id": record.id, "revision_id": record.revision_id,
        "project_revision": record.revision, "active_variant_id": record.active_variant_id,
        "software": {"name": "softcad", "version": software_version}, "units": "mm",
        "recipe_source": recipe_source, "effective_recipe": effective,
        "saved_recipe": (document.fabrication_settings["mold"] if recipe_source == "saved" else None),
        "source_document": {
            "sha256": hashlib.sha256(canonical_source).hexdigest(),
            "canonicalization": "UTF-8 JSON; sorted keys; compact separators; ensure_ascii=False; allow_nan=False",
        },
        "members": [{"name": name, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
                    for name, data in members.items()],
        "diagnostics": {
            "undercuts": {"fraction": report.fraction, "worst_depth_mm": report.worst_depth,
                          "flagged_sample_count": len(report.points),
                          "legacy_is_moldable": bool(report.is_moldable), "resolution": 48,
                          "basis": "sampled field-band normals relative to the nominal parting plane; not area or physical release"},
            "seats": {"declared_count": len(halves.seats), "all_reachable": bool(seats.all_reachable),
                      "checks": [{"label": label, "reachable": bool(reachable)} for label, reachable in seats.seats],
                      "resolution": 40, "basis": "sampled face-adjacent path from declared insert to cast-volume exterior"},
        },
        "qualification": {"certifiable": False, "physical_release": "unknown", "physical_fit": "unknown"},
        "limitations": limitations,
    }
    if "compensation" in effective:
        manifest["compensation"] = compensation_evidence
        manifest["qualification"]["physical_shrinkage"] = "unknown"
        if compensation_inputs is not None and compensation_inputs["shrinkage"] > 0:
            manifest["diagnostics"]["undercuts"]["basis"] = (
                "sampled compensated-part field-band normals relative to the saved world-space "
                "parting plane; not area or physical release")
    if channel_recipe:
        manifest["channel_operation"] = "subtract_union_from_both_halves_after_pins"
        manifest["qualification"].update(channel_connectivity="unknown", channel_flow="unknown",
                                          channel_sizing="unknown")

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True, indent=2,
                                                     ensure_ascii=False, allow_nan=False).encode("utf-8"))
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{project_id}_mold.zip"',
            "X-Undercut-Fraction": f"{report.fraction:.4f}",
            "X-Moldable": "true" if report.is_moldable else "false",
            # Beside X-Moldable and deliberately not folded into it: a
            # floating seat does not make the mold unmoldable, it makes the
            # insert un-pre-seatable. Conflating them would tell a user
            # their mold is broken when what they need is a pour order.
            "X-Inserts-Seated": str(len(halves.seats)),
            "X-Seats-Reachable": "true" if seats.all_reachable else "false",
        },
    )


def _build_volume(project_id: str, body: VolumeRequest):
    if body.mode not in ("labels", "grayscale"):
        raise HTTPException(400, "volume mode must be labels or grayscale")
    calibration = None
    if body.mode == "grayscale":
        if not body.calibration_moduli or not body.calibration_levels:
            raise HTTPException(400, "grayscale export needs the printer's measured calibration "
                                "(calibration_moduli and calibration_levels)")
        try:
            calibration = DoseCalibration(body.calibration_moduli, body.calibration_levels)
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from None
    field = _compile(project_id)
    if field.material is None:
        raise HTTPException(400, "no material authored; add a Material or Gradient feature first")

    try:
        grid = sample_volume(field, resolution=body.resolution, spacing_mm=body.spacing_mm)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None

    if body.mode == "labels":
        volume = material_labels(field, grid)
        palette = [m.name for m in field.material.palette]
    else:
        volume = grayscale_doses(field, grid, calibration)
        palette = None

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        import imageio.v3 as iio

        for z in range(volume.shape[2]):
            png = iio.imwrite("<bytes>", np.ascontiguousarray(volume[:, :, z].T), extension=".png")
            archive.writestr(f"slice_{z:04d}.png", png)
        meta = [
            f"mode: {body.mode}",
            f"shape: {volume.shape[0]} x {volume.shape[1]} x {volume.shape[2]}",
            f"origin_mm: {np.round(grid.origin, 4).tolist()}",
            f"spacing_mm: {np.round(grid.spacing, 4).tolist()}",
        ]
        if palette:
            meta.append("palette: " + ", ".join(f"{i}={n}" for i, n in enumerate(palette)))
        archive.writestr("volume.txt", "\n".join(meta) + "\n")
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{project_id}_{body.mode}.zip"'},
    )


def _build_dlp_preview(project_id: str, body: dict):
    """Parse declared measurements without sampling geometry or printing."""
    from ..dlp_calibration import calibration_details, validate_dlp_recipe

    try:
        recipe = validate_dlp_recipe(body)
        details = calibration_details(recipe)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return {"kind": "dlp_calibration_preview", "revision_id": _record(project_id).revision_id,
            "recipe": recipe, "calibration": details}


def _build_saved_volume(project_id: str):
    """Export the admitted saved calibration and pitch, without endpoint clipping."""
    from ..dlp_calibration import DLP_MAX_SLICES, DLP_MAX_VOXELS, calibration_details, validate_dlp_recipe

    record = _record(project_id)
    settings = record.document.fabrication_settings
    if settings is None or "dlp" not in settings:
        raise HTTPException(409, "save a DLP calibration recipe before downloading calibrated slices")
    try:
        recipe = validate_dlp_recipe(settings["dlp"])
        details = calibration_details(recipe)
        calibration = DoseCalibration(details["moduli_pa"], details["levels"])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    # RigidInclusion declarations must be checked before their material intent
    # is erased in a compiled union. A single-resin dose map cannot represent it.
    if record.document.inclusions():
        raise HTTPException(400, "saved DLP export does not support declared rigid inserts; "
                            "use a process that handles the separate insert bodies")
    field = _compile(project_id)
    if field.material is None:
        raise HTTPException(400, "no material authored; add a Material or Gradient feature first")
    try:
        grid = sample_volume(field, spacing_mm=recipe["spacing_mm"], max_voxels=DLP_MAX_VOXELS,
                             max_slices=DLP_MAX_SLICES)
        if not np.any(grid.inside):
            raise ValueError("saved DLP grid contains no inside samples; decrease spacing_mm and check the geometry")
        volume = grayscale_doses(field, grid, calibration, strict=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    import imageio.v3 as iio

    members = {}
    for z in range(volume.shape[2]):
        members[f"slice_{z:04d}.png"] = iio.imwrite(
            "<bytes>", np.ascontiguousarray(volume[:, :, z].T), extension=".png")
    members["volume.txt"] = ("\n".join([
        "mode: grayscale", f"shape: {volume.shape[0]} x {volume.shape[1]} x {volume.shape[2]}",
        f"origin_mm: {grid.origin.tolist()}", f"spacing_mm: {grid.spacing.tolist()}",
        "axis_order: xyz; PNG rows=y, columns=x; slices ascend z",
        "physical_validation: unknown; measured calibration is user-declared",
    ]) + "\n").encode("utf-8")
    # Retain the actual submitted evidence, not merely a fitted/interpolated curve.
    members["calibration.csv"] = recipe["csv"].encode("utf-8")
    canonical_source = json.dumps(json.loads(record.document.to_json()), sort_keys=True,
                                  separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    manifest = {
        "schema_version": 1, "kind": "grayscale_dlp_volume", "project_id": record.id,
        "revision_id": record.revision_id, "project_revision": record.revision,
        "variant_id": record.active_variant_id, "recipe": recipe, "calibration": details,
        "source_document": {"sha256": hashlib.sha256(canonical_source).hexdigest(),
                            "canonicalization": "UTF-8 JSON; sorted keys; compact separators; ensure_ascii=False; allow_nan=False"},
        "grid": {"shape": list(volume.shape), "origin_mm": grid.origin.tolist(),
                 "spacing_mm": grid.spacing.tolist(), "axis_order": "xyz",
                 "slice_image_axes": "rows=y, columns=x", "slice_order": "ascending z",
                 "sampling": "nodes start at lower tight bound; ceil(extent / spacing) nodes per axis"},
        "interpolation": {"basis": "linear in log10 Youngs modulus (Pa)", "out_of_range": "refuse",
                          "quantization": "truncate to uint8", "outside_level": 0},
        "qualification": {"physical_validation": "unknown"},
        "limits": {"maximum_voxels": DLP_MAX_VOXELS, "maximum_slices": DLP_MAX_SLICES,
                   "basis": "interactive voxel-allocation budget; tight-bound search precedes this check"},
        "limitations": ["Calibration measurements and printer/resin/process metadata are user-declared and unverified.",
                        "One isotropic grid pitch is supported. Printer optics, anisotropic pixel/layer pitch, "
                        "exposure timing, supports, cure kinetics and dimensional accuracy are not modeled.",
                        "Inside samples must lie within the calibration modulus range; this does not prove "
                        "unsampled regions or a physical print meet their target modulus.",
                        "Empty voxels use level 0; the selected printer must interpret the slice convention appropriately."],
        "members": [{"name": name, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
                    for name, data in members.items()],
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True, indent=2,
                                                     ensure_ascii=False, allow_nan=False).encode("utf-8"))
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{project_id}_grayscale.zip"'})


@router.get("/{project_id}/report.{fmt}")
async def export_report(project_id: str, fmt: str, kind: str = None, request: Request = None,
                        expected_revision_id: Optional[str] = None):
    """A retained analysis as a self-contained document.

    `kind` names which one — `parameter_sweep`, `material_table` or
    `strain_margin`. Omitted, it is the most recent, which is what this route
    always did and is what the panel's own button means.

    One report used to be retained in total, so running a strain margin after
    a sweep left the sweep unexportable: the second overwrote the first and
    the only symptom was that the downloaded file described a different
    analysis than the one the user meant. They answer different questions and
    neither replaces the other.

    This is what stops a caveat evaporating the moment a number is shared. A
    screenshot of an exponent carries no envelope, no mark and no note about
    why it might not be an answer; the exported page carries all three, and
    `Report.to_html` escapes every field so a basis mentioning "strain < 0.05"
    cannot silently swallow the rest of a row.

    Rendered from the `Report` the analysis built server-side, not from the
    JSON the client received — the client cannot edit a number into the
    export, and every `Quantity` in it went through the validation that
    refuses a missing basis.
    """
    # No await between revision validation, retained-report selection and
    # rendering. WebSocket edits/results publish on this same event loop;
    # a worker-thread route could check revision A and then select report B.
    if fmt not in ("html", "md"):
        raise HTTPException(400, f"unknown report format {fmt!r}; expected html or md")

    try:
        record = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    try:
        # Download anchors cannot set headers. Their query identity pins the
        # displayed report just as an API caller's header does; neither may
        # silently override a different identity supplied through the other.
        header_identity = request.headers.get("X-Design-Revision") if request else None
        if (header_identity is not None and expected_revision_id is not None
                and header_identity != expected_revision_id):
            raise ValueError("report header and query revision identities disagree; refresh before downloading")
        jobs.check_revision(record, expected_revision_id if expected_revision_id is not None else header_identity)
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    retained = getattr(record, "reports", {})

    if kind is None:
        report = getattr(record, "last_report", None)
    else:
        report = retained.get(kind)
        if report is None and retained:
            # Name what *is* there. A bare 409 here reads as "nothing has been
            # run", which sends the user off to re-run an analysis they have
            # already got.
            raise HTTPException(
                409,
                f"no retained {kind!r} analysis. Available now: "
                f"{', '.join(retained)}. Document edits drop geometry-dependent reports; "
                "material-fit evidence is retained independently.",
            )

    if report is None:
        raise HTTPException(
            409,
            "no analysis to export. Run a sweep, a material comparison or a "
            "strain margin first. Document edits drop geometry-dependent results; "
            "material-fit evidence is retained independently.",
        )

    # The kind is in the filename because two analyses of one project are now
    # exportable, and both landing in the downloads folder as
    # `<project>-report.html` would silently overwrite each other.
    stem = f"{project_id}-{kind}-report" if kind else f"{project_id}-report"
    provenance = getattr(report, "provenance", {})
    identity = provenance.get("revision_id")
    if identity is not None and (identity != record.revision_id or provenance.get("project_id") != record.id):
        raise HTTPException(409, "retained report belongs to an earlier design revision; run the analysis again")
    headers = {"X-Design-Revision": identity} if identity is not None else {}

    if fmt == "html":
        return Response(content=report.to_html(), media_type="text/html",
                        headers={**headers, "Content-Disposition":
                                 f'attachment; filename="{stem}.html"'})
    return Response(content=report.to_markdown(), media_type="text/markdown",
                    headers={**headers, "Content-Disposition":
                             f'attachment; filename="{stem}.md"'})


class WallRequest(BaseModel):
    """`process_minimum` is optional because a measurement and a verdict are
    different questions. Without one this reports the thinnest wall found;
    with one it also answers whether the part clears that process -- and a
    True there means far less than it looks."""
    resolution: int = 64
    process_minimum: Optional[float] = None


class ShrinkageRequest(BaseModel):
    #: Fraction, not percent. 0.01 is 1%.
    shrinkage: float
    #: "linear" or "volumetric" -- a datasheet quotes one or the other and they
    #: differ by roughly 3x, which is the whole reason this is not a bare number.
    kind: str = "linear"
    resolution: int = 96


def _build_minimum_wall(project_id: str, body: WallRequest):
    """The thinnest wall this sampling could find, and what that is worth.

    `fab/wall.py` has been reachable only from Python. It is the Stage 4
    minimum-wall rule, and the reason it is a route rather than an analysis is
    that it needs no solve -- it is a property of the geometry.

    **A failure means something; a pass means "no evidence was found".** The
    module documents its own blind spot: it reported 11.7 mm on a part
    containing a 0.25 mm fin -- 47x thicker than reality, smooth and plausible
    -- and that answer was stable across two refinements before collapsing. No
    resolution closes the gap, because proving no wall thinner than `P` exists
    would require resolving every size below `P`. So `certifies` travels with
    the number, and so does `resolvable_below`, which is the size under which
    this sampling sees nothing at all.
    """
    field = _compile(project_id)
    try:
        report = minimum_wall(field, resolution=body.resolution)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # No medial ridge means both the thickness and its location are unknown.
    # JSON cannot carry NaN, and substituting the origin would invent a place
    # at which no wall was measured. Preserve the unknown as null instead.
    location = np.asarray(report.location, dtype=float).ravel()
    payload = {
        "minWall": None if not np.isfinite(report.min_wall) else float(report.min_wall),
        "spacing": float(report.spacing),
        "resolvableBelow": float(report.resolvable_below),
        "measurable": bool(report.measurable),
        "ridgeSamples": int(report.ridge_samples),
        "resolution": int(report.resolution),
        "location": ([float(v) for v in location]
                     if np.all(np.isfinite(location)) else None),
        "caveat": (
            "A failure here is conclusive; a pass is not. A wall thinner than "
            f"{report.resolvable_below:.4g} mm is invisible to this sampling, and "
            "its absence is indistinguishable from a thick part -- measured, a "
            "0.25 mm fin on a 12 mm block passed a 2 mm minimum at 0.86 mm "
            "spacing. Read a pass as 'nothing thinner was found, down to "
            f"{report.resolvable_below:.4g} mm'."
        ),
    }
    if body.process_minimum is not None:
        payload["processMinimum"] = float(body.process_minimum)
        payload["certifies"] = bool(report.certifies(float(body.process_minimum)))
    return payload


def _build_shrinkage_compensated(project_id: str, body: ShrinkageRequest):
    """The part enlarged so the cured casting lands on the drawn geometry.

    Stage 9. `fab/shrinkage.py` has been Python-only, which meant the mold
    route was the one people could reach and it takes the *nominal* part --
    `fab/__init__` says plainly "pass the compensated part to `two_part_mold`,
    not the drawn one", and from the app there was no way to make one.

    **Linear against volumetric is the trap this route exists to close.** A
    datasheet quotes one or the other, they differ by roughly 3x, and a 3%
    volumetric shrinkage read as linear over-compensates by about 2%. The
    factor is returned alongside the STL so the number can be checked against
    the datasheet it came from rather than trusted.

    **Scaled about the part's own centre.** Scaling a field about the origin
    translates anything not centred there -- a chamber drawn at z=35 and scaled
    1.01 lands at 35.35, having grown *and* moved relative to the parting plane
    and the registration pins.
    """
    field = _compile(project_id)
    try:
        factors = compensation(body.shrinkage, body.kind)
        enlarged = compensate(field, body.shrinkage, body.kind)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    resolution = (body.resolution,) * 3
    data = _stl_bytes(enlarged, resolution)
    return Response(
        content=data,
        media_type="model/stl",
        headers={
            "Content-Disposition":
                f'attachment; filename="{project_id}_compensated.stl"',
            # The factor rides on the response so it can be checked against the
            # datasheet, rather than being an invisible property of the file.
            "X-Shrinkage-Kind": body.kind,
            "X-Linear-Shrinkage": f"{factors.linear:.6f}",
            "X-Scale-Factor": f"{factors.factor:.6f}",
        },
    )


@router.get("/{project_id}/stl")
async def export_stl(project_id: str, request: Request):
    return await _coordinated(request, project_id, "export_stl", _build_stl)


@router.get("/{project_id}/usd")
async def export_usd(project_id: str, request: Request):
    return await _coordinated(request, project_id, "export_usd", _build_usd)


@router.get("/{project_id}/obj")
async def export_obj(project_id: str, request: Request):
    return await _coordinated(request, project_id, "export_obj", _build_obj)


def _build_arm_packet(project_id):
    from ..arm_bench import bench_packet
    try:
        data = bench_packet(_record(project_id))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Response(data, media_type='application/zip', headers={
        'Content-Disposition': f'attachment; filename="{project_id}-arm-bench.zip"'})


@router.get("/{project_id}/arm-bench.zip")
async def export_arm_bench(project_id: str, request: Request):
    return await _coordinated(request, project_id, "export_arm_bench", _build_arm_packet)


class ArmToolingRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    port_radius_mm: float | None = None
    radial_clearance_mm: float | None = None


class ArmExperimentRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: str
    parent_id: str = ''
    inputs: dict = {}
    csv: str = ''


def _arm_experiment(project_id, body):
    from ..arm_trials import arm_context, freeze_plan, import_trials
    from ..arm_model import fit_models, position_plan, predict
    record = _record(project_id)
    try:
        if body.action == 'simulate-study':
            from ..arm_reference import numerical_study
            live = store.get(project_id)
            execution = live.active_job
            return numerical_study(record,body.inputs,lambda: execution is not None and execution['cancelled'])
        if body.action == 'freeze':
            return freeze_plan(record, body.inputs)
        parent = record.arm_studies.get(body.parent_id)
        expected = {'import':'plan','train':'observations','calibrate':'observations',
                    'position':'model','predict':'model','workspace':'model','reference':'schedule','tracking':'schedule'}
        if not parent or parent['kind'] != expected.get(body.action):
            raise ValueError('Choose a saved parent record for this operation.')
        if body.action in ('reference','tracking'):
            model = record.arm_studies[parent['model_id']]
            context = model['context']
        elif body.action in ('position', 'predict', 'workspace'):
            context = parent['context']
        else:
            plan = parent if body.action == 'import' else record.arm_studies[parent['plan_id']]
            context = plan['context']
        if arm_context(record) != context:
            raise ValueError('Geometry, material, mounting or gravity changed. Freeze a plan for this design.')
        if body.action == 'import':
            return import_trials(plan, body.parent_id, body.csv)
        if body.action == 'calibrate':
            from ..arm_reference import calibrate_reference
            execution = store.get(project_id).active_job
            return calibrate_reference(record, plan, parent, body.parent_id,
                                       lambda: execution is not None and execution['cancelled'])
        if body.action == 'train':
            calibration_id = body.inputs.get('calibration_id')
            scale = 1.
            if calibration_id:
                calibration = record.arm_studies.get(calibration_id)
                if (not calibration or calibration['kind'] != 'calibration'
                        or calibration['observations_id'] != body.parent_id):
                    raise ValueError('Choose a calibration fitted to these observations.')
                scale = calibration['stiffness_scale']
            return {**fit_models(plan, parent, body.parent_id, stiffness_scale=scale),
                    'calibration_id': calibration_id}
        if body.action == 'predict':
            from ..arm_model import centerline
            inputs = body.inputs['loads']
            tip = predict(parent, inputs)
            return {'kind':'prediction','model_id':body.parent_id,'inputs':inputs,
                    'predicted_tip_mm':tip,'centerline_mm':centerline(parent,tip),
                    'shape_basis':'Assumed quadratic transverse bending and uniform axial extension above the clamp. Only tip positions enter the fit.',
                    'evidence_source':parent['evidence_source']}
        if body.action == 'workspace':
            from ..arm_model import workspace_points
            return workspace_points(parent, body.parent_id, float(body.inputs['payload_g']))
        if body.action == 'reference':
            return _arm_reference_check(record, parent, body.parent_id)
        if body.action == 'tracking':
            from ..arm_trials import compare_tracking
            if not model.get('plan_id'):
                raise ValueError('Tracking requires a model linked to a frozen specimen plan.')
            return compare_tracking(record.arm_studies[model['plan_id']],parent,body.parent_id,body.csv)
        steps = body.inputs['steps']
        if type(steps) is not int:
            raise ValueError('The number of schedule samples must be a whole number.')
        return position_plan(parent, body.parent_id, body.inputs['target_mm'], float(body.inputs['payload_g']),
                             float(body.inputs['duration_s']), steps)
    except (ValueError, TypeError, OverflowError, KeyError, ArithmeticError) as exc:
        raise HTTPException(422, str(exc)) from exc


def _arm_reference_check(record, schedule, schedule_id):
    from ..arm_bench import active_setup
    from ..arm_reference import solve_case
    from ..tree.document import Document
    from .ws import _capturing_solver_notes
    doc = Document.from_json(record.document.to_json())
    setup = active_setup(doc)
    endpoint = schedule['samples'][-1]
    for i, value in enumerate(endpoint['pressure_kpa'],1):
        doc.set_param(setup.id,f'pressure_{i}',value)
    doc.set_param(setup.id,'payload_g',schedule['payload_g'])
    scale = record.arm_studies[schedule['model_id']].get('stiffness_scale', 1.)
    result, notes = _capturing_solver_notes(solve_case, doc, 2, scale)
    tip = result['tip']
    entry = {'kind':'reference', 'schedule_id':schedule_id, 'source':json.loads(doc.to_json()),
             **result,'solver_notes':notes,'physical_validation':'awaiting bench measurements'}
    if tip['status']=='computed':
        entry['comparison_error_mm'] = float(np.linalg.norm(np.asarray(tip['predicted_mm'])-endpoint['predicted_tip_mm']))
    else:
        entry['reason'] = tip['reason']
    return entry


def _publish_arm_study(record, response):
    entry = json.loads(response.body)
    try:
        key = store.publish_arm_study(record.id, entry)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return JSONResponse({'id':key, 'entry':{k:v for k,v in entry.items() if k not in ('source','csv')}})


@router.post("/{project_id}/arm-experiment")
async def arm_experiment(project_id: str, body: ArmExperimentRequest, request: Request):
    if not request.headers.get('X-Design-Revision'):
        raise HTTPException(400, 'Refresh the design before saving experiment evidence.')
    return await _coordinated(request, project_id, 'arm_experiment', _arm_experiment, body, publish=_publish_arm_study)


@router.get("/{project_id}/arm-studies")
def arm_studies(project_id: str):
    try:
        record = store.get(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, 'Project not found') from exc
    return {'design_revision':record.revision_id, 'records':[
        {'id':key,'kind':v['kind'],'parent':v.get('model_id') or v.get('observations_id') or v.get('plan_id'),
         'revision':v.get('design_revision'), 'owner':v.get('plan',{}).get('owner'),
         'evidence_source':v.get('evidence_source')}
        for key,v in record.arm_studies.items()]}


@router.get("/{project_id}/arm-studies/{study_id}")
def arm_study(project_id: str, study_id: str):
    try:
        record = store.get(project_id)
        entry = record.arm_studies[study_id]
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(404, 'Experiment record not found.') from exc
    return {'design_revision':record.revision_id, 'id':study_id,
            'entry':{k:v for k,v in entry.items() if k not in ('source','csv')}}


def _export_arm_archive(project_id):
    record = _record(project_id)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('archive.json',json.dumps({'schema_version':1,'project_id':project_id,
                  'design_revision':record.revision_id,'records':record.arm_studies},indent=2,allow_nan=False))
        for key, entry in record.arm_studies.items():
            if entry['kind']=='schedule':
                lines = ['time_s,p1_kpa,p2_kpa,p3_kpa,tip_x_mm,tip_y_mm,tip_z_mm']
                for row in entry['samples']:
                    lines.append(','.join(str(v) for v in [row['time_s'],*row['pressure_kpa'],*row['predicted_tip_mm']]))
                z.writestr(f'{key}-offline-schedule.csv','\n'.join(lines)+'\n')
    return Response(stream.getvalue(),media_type='application/zip')


@router.get("/{project_id}/arm-studies.zip")
async def arm_archive(project_id: str, request: Request):
    return await _coordinated(request,project_id,'arm_archive',_export_arm_archive)


def _build_arm_tooling(project_id, settings):
    from ..arm_tooling import tooling_packet
    from ..arm_bench import active_setup
    try:
        record = _record(project_id)
        setup = active_setup(record.document)
        if setup is None:
            raise ValueError('Select the arm setup as output before exporting.')
        saved = setup.tooling_settings()
        if any(value != saved[key] for key,value in settings.model_dump(exclude_none=True).items()):
            raise ValueError('Save these tooling dimensions on the arm before exporting.')
        data = tooling_packet(record, saved['port_radius_mm'], saved['radial_clearance_mm'])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Response(data, media_type='application/zip', headers={
        'Content-Disposition': f'attachment; filename="{project_id}-arm-tooling.zip"'})


@router.post("/{project_id}/arm-tooling.zip")
async def export_arm_tooling(project_id: str, settings: ArmToolingRequest, request: Request):
    return await _coordinated(request, project_id, "export_arm_tooling", _build_arm_tooling, settings)


@router.post("/{project_id}/undercuts")
async def check_undercuts(project_id: str, body: MoldRequest, request: Request):
    return await _coordinated(request, project_id, "check_undercuts", _build_undercuts, body)


@router.post("/{project_id}/mold")
async def export_mold(project_id: str, body: MoldRequest, request: Request):
    return await _coordinated(request, project_id, "export_mold", _build_mold, body)


@router.post("/{project_id}/mold-recipe")
async def export_mold_recipe(project_id: str, body: MoldRecipeRequest, request: Request):
    return await _coordinated(request, project_id, "export_mold", _build_saved_mold)


@router.post("/{project_id}/volume")
async def export_volume(project_id: str, body: VolumeRequest, request: Request):
    return await _coordinated(request, project_id, "export_volume", _build_volume, body)


@router.post("/{project_id}/dlp-preview")
async def preview_dlp_calibration(project_id: str, body: dict, request: Request):
    return await _coordinated(request, project_id, "dlp_preview", _build_dlp_preview, body)


@router.post("/{project_id}/volume-recipe")
async def export_volume_recipe(project_id: str, body: MoldRecipeRequest, request: Request):
    return await _coordinated(request, project_id, "volume_recipe", _build_saved_volume)


@router.post("/{project_id}/wall")
async def check_minimum_wall(project_id: str, body: WallRequest, request: Request):
    return await _coordinated(request, project_id, "minimum_wall", _build_minimum_wall, body)


@router.post("/{project_id}/shrinkage")
async def export_shrinkage_compensated(project_id: str, body: ShrinkageRequest, request: Request):
    return await _coordinated(request, project_id, "export_shrinkage",
                              _build_shrinkage_compensated, body)
