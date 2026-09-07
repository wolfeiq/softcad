"""Export endpoints: STL of the part, STL of each mold half, and the
multi-material / grayscale volume as a zipped slice stack.

Files are streamed back rather than written into the project directory: an
export is a build artifact of a particular parameter set, and leaving stale
ones around next to the project would make it ambiguous which STL matches
the current tree.
"""

from __future__ import annotations

import io
import zipfile
from typing import Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from ..fab import (
    DoseCalibration,
    detect_undercuts,
    grayscale_doses,
    material_labels,
    parting_plane,
    registration_pins,
    sample_volume,
    two_part_mold,
)
from ..mesh import repair
from ..mesh.marching_cubes import marching_cubes
from .store import store

router = APIRouter(prefix="/export", tags=["export"])

EXPORT_RESOLUTION = (96, 96, 96)


class MoldRequest(BaseModel):
    axis: str = "z"
    value: float = 0.0
    wall: float = 8.0
    shrink: float = 0.0
    pin_positions: Optional[list] = None
    pin_radius: float = 2.0
    pin_height: float = 8.0
    resolution: int = 80


class VolumeRequest(BaseModel):
    mode: str = "grayscale"          # "grayscale" or "labels"
    spacing_mm: Optional[float] = None
    resolution: int = 48
    # measured (modulus, level) pairs from the printer's calibration ladder
    calibration_moduli: Optional[list] = None
    calibration_levels: Optional[list] = None


def _compile(project_id: str):
    try:
        record = store.get(project_id)
    except FileNotFoundError:
        raise HTTPException(404, "project not found")
    if record.document.is_empty:
        raise HTTPException(400, "project has no geometry")
    return record.document.compile()


def _stl_bytes(field, resolution) -> bytes:
    try:
        mesh = marching_cubes(field, resolution=resolution)
    except ValueError as exc:
        raise HTTPException(400, f"nothing to mesh: {exc}")
    mesh = repair.clean(mesh)
    return mesh.export(file_type="stl")


@router.get("/{project_id}/stl")
def export_stl(project_id: str):
    field = _compile(project_id)
    data = _stl_bytes(field, EXPORT_RESOLUTION)
    return Response(
        content=data,
        media_type="model/stl",
        headers={"Content-Disposition": f'attachment; filename="{project_id}.stl"'},
    )


@router.post("/{project_id}/undercuts")
def check_undercuts(project_id: str, body: MoldRequest):
    field = _compile(project_id)
    report = detect_undercuts(field, parting_plane(body.axis, body.value), resolution=48)
    return {
        "fraction": report.fraction,
        "worstDepth": report.worst_depth,
        "isMoldable": report.is_moldable,
        "summary": report.summary(),
        "pointCount": int(len(report.points)),
    }


@router.post("/{project_id}/mold")
def export_mold(project_id: str, body: MoldRequest):
    """Both mold halves as STLs in a zip, together with the undercut report —
    the report travels with the files because an unmoldable geometry still
    produces perfectly valid-looking STLs, and silently handing those over is
    how a user finds out at the casting bench instead of at the screen."""
    field = _compile(project_id)
    parting = parting_plane(body.axis, body.value)

    pins = None
    if body.pin_positions:
        pins = registration_pins(
            [tuple(p) for p in body.pin_positions], radius=body.pin_radius, height=body.pin_height
        )

    halves = two_part_mold(field, parting, wall=body.wall, shrink=body.shrink, pins=pins)
    report = detect_undercuts(field, parting, resolution=48)
    resolution = (body.resolution,) * 3

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{project_id}_core.stl", _stl_bytes(halves.core, resolution))
        archive.writestr(f"{project_id}_cavity.stl", _stl_bytes(halves.cavity, resolution))
        archive.writestr("undercut_report.txt", report.summary() + "\n")
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{project_id}_mold.zip"',
            "X-Undercut-Fraction": f"{report.fraction:.4f}",
            "X-Moldable": "true" if report.is_moldable else "false",
        },
    )


@router.post("/{project_id}/volume")
def export_volume(project_id: str, body: VolumeRequest):
    field = _compile(project_id)
    if field.material is None:
        raise HTTPException(400, "no material authored; add a Material or Gradient feature first")

    grid = sample_volume(field, resolution=body.resolution, spacing_mm=body.spacing_mm)

    if body.mode == "labels":
        volume = material_labels(field, grid)
        palette = [m.name for m in field.material.palette]
    else:
        if not body.calibration_moduli or not body.calibration_levels:
            # No default curve: a generic ramp prints to the wrong stiffness on
            # every real machine, and the mistake only surfaces after curing.
            raise HTTPException(
                400,
                "grayscale export needs the printer's measured calibration "
                "(calibration_moduli and calibration_levels)",
            )
        calibration = DoseCalibration(body.calibration_moduli, body.calibration_levels)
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


@router.get("/{project_id}/report.{fmt}")
def export_report(project_id: str, fmt: str):
    """The last analysis as a self-contained document.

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
    if fmt not in ("html", "md"):
        raise HTTPException(400, f"unknown report format {fmt!r}; expected html or md")

    record = store.get(project_id)
    report = getattr(record, "last_report", None)
    if report is None:
        raise HTTPException(
            409,
            "no analysis to export. Run a sweep, a material comparison or a "
            "strain margin first — and note that any document edit drops the "
            "retained result, because a report of a shape that has since "
            "changed is worse than no report.",
        )

    if fmt == "html":
        return Response(content=report.to_html(), media_type="text/html",
                        headers={"Content-Disposition":
                                 f'attachment; filename="{project_id}-report.html"'})
    return Response(content=report.to_markdown(), media_type="text/markdown",
                    headers={"Content-Disposition":
                             f'attachment; filename="{project_id}-report.md"'})
