"""Multi-material and grayscale-DLP volume export.

Because material is a field co-located with the geometry rather than a mesh
attribute, exporting a graded part means sampling that field on the printer's
voxel grid — no interpolation between mesh attributes, no per-face material
assignment, no lossy intermediate representation. This is what operationalizes
the implicit multi-material approach of arXiv:2509.15562.

Two outputs:

- **Labeled volume** for discrete multi-material printers: each voxel gets
  the index of its dominant palette material.
- **Grayscale dose map** for DLP: each voxel gets an 8-bit exposure level
  from a stiffness -> grayscale calibration curve. Grayscale DLP tunes local
  modulus by varying cure dose, so the export needs the *printer's* measured
  curve, not a generic ramp — see `DoseCalibration`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from ..fields.core import Field


@dataclass
class VoxelGrid:
    """Sampled volume. `origin` and `spacing` are in CAD units (mm), so a
    consumer can place the grid in the printer's coordinate system."""

    inside: np.ndarray            # (nx, ny, nz) bool
    origin: np.ndarray            # (3,)
    spacing: np.ndarray           # (3,)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.inside.shape

    def points(self) -> np.ndarray:
        axes = [self.origin[d] + np.arange(self.shape[d]) * self.spacing[d] for d in range(3)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


@dataclass
class DoseCalibration:
    """Maps Young's modulus to an 8-bit grayscale exposure level.

    `moduli` and `levels` are measured pairs from a printer's own calibration
    ladder — print a strip at each grayscale level, measure its modulus. The
    mapping is interpolated in log-modulus, because cure-dose response spans
    orders of magnitude and a linear fit would waste nearly the whole range on
    the stiffest end.

    There is deliberately no default curve. A generic ramp would produce
    plausible-looking output that prints to the wrong stiffness on every real
    machine, and the failure would only show up after casting.
    """

    moduli: Sequence[float]
    levels: Sequence[int]

    def __post_init__(self):
        if len(self.moduli) != len(self.levels) or len(self.moduli) < 2:
            raise ValueError("DoseCalibration needs at least two matching (modulus, level) pairs")
        order = np.argsort(np.asarray(self.moduli, dtype=np.float64))
        self._log_moduli = np.log10(np.asarray(self.moduli, dtype=np.float64)[order])
        self._levels = np.asarray(self.levels, dtype=np.float64)[order]

    def to_grayscale(self, E: np.ndarray) -> np.ndarray:
        log_E = np.log10(np.clip(E, 10.0 ** self._log_moduli[0], 10.0 ** self._log_moduli[-1]))
        return np.clip(np.interp(log_E, self._log_moduli, self._levels), 0, 255).astype(np.uint8)


def sample_volume(
    field: Field,
    resolution: int = 64,
    bounds: Optional[Tuple] = None,
    spacing_mm: Optional[float] = None,
) -> VoxelGrid:
    """Sample `field`'s interior on a regular grid. Give either `resolution`
    (cells along the longest axis) or `spacing_mm` (the printer's voxel
    pitch); `spacing_mm` is what you want for a real print, since the grid has
    to match the machine rather than a round number of cells."""
    from ..sim.tetmesh import tight_bounds

    if bounds is None:
        bounds = tight_bounds(field)
    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    extent = hi - lo

    if spacing_mm is not None:
        counts = np.maximum(np.ceil(extent / spacing_mm).astype(int), 1)
        spacing = np.full(3, float(spacing_mm))
    else:
        counts = np.maximum(np.round(extent / extent.max() * resolution).astype(int), 1)
        spacing = extent / np.maximum(counts - 1, 1)

    axes = [lo[d] + np.arange(counts[d]) * spacing[d] for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    values = np.asarray(field(grid.reshape(-1, 3))).reshape(grid.shape[:3])
    return VoxelGrid(inside=values < 0, origin=lo, spacing=spacing)


def material_labels(field: Field, grid: VoxelGrid, outside_label: int = 255) -> np.ndarray:
    """Per-voxel index into the material field's palette; `outside_label`
    marks empty voxels. For discrete multi-material printers."""
    if field.material is None:
        raise ValueError("field has no material; add a MaterialAssign or MaterialGradient first")
    points = grid.points()
    labels = np.full(len(points), outside_label, dtype=np.uint8)
    inside = grid.inside.reshape(-1)
    if inside.any():
        dominant = np.asarray(field.material.dominant_index(points[inside]))
        labels[inside] = dominant.astype(np.uint8)
    return labels.reshape(grid.shape)


def grayscale_doses(
    field: Field,
    grid: VoxelGrid,
    calibration: DoseCalibration,
    outside_level: int = 0,
) -> np.ndarray:
    """Per-voxel 8-bit exposure level for grayscale DLP."""
    if field.material is None:
        raise ValueError("field has no material; add a MaterialAssign or MaterialGradient first")
    points = grid.points()
    doses = np.full(len(points), outside_level, dtype=np.uint8)
    inside = grid.inside.reshape(-1)
    if inside.any():
        E = np.asarray(field.material.youngs_modulus(points[inside]))
        doses[inside] = calibration.to_grayscale(E)
    return doses.reshape(grid.shape)


def write_slice_stack(volume: np.ndarray, directory, prefix: str = "slice") -> list:
    """Write a voxel volume as one 8-bit PNG per z-slice — the form DLP
    printers actually consume."""
    from pathlib import Path

    import imageio.v3 as iio

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for z in range(volume.shape[2]):
        path = directory / f"{prefix}_{z:04d}.png"
        # transpose so image rows are y and columns are x, the usual
        # convention for a projector bitmap
        iio.imwrite(path, np.ascontiguousarray(volume[:, :, z].T))
        paths.append(path)
    return paths
