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
import math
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
        if any(isinstance(value, (bool, np.bool_)) for value in (*self.moduli, *self.levels)):
            raise ValueError("calibration modulus and level pairs cannot contain booleans")
        try:
            moduli = np.asarray(self.moduli, dtype=np.float64)
            levels = np.asarray(self.levels, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("calibration modulus and level pairs must be numeric") from None
        if (moduli.ndim != 1 or levels.ndim != 1 or not np.all(np.isfinite(moduli))
                or not np.all(moduli > 0) or len(np.unique(moduli)) != len(moduli)):
            raise ValueError("calibration moduli must be unique, positive and finite")
        if (not np.all(np.isfinite(levels)) or not np.all(levels == np.floor(levels))
                or not np.all((levels >= 0) & (levels <= 255))):
            raise ValueError("calibration levels must be integers from 0 to 255")
        order = np.argsort(moduli)
        self._moduli = moduli[order]
        self._log_moduli = np.log10(self._moduli)
        if not np.all(np.diff(self._log_moduli) > 0):
            raise ValueError("calibration moduli need more numerical separation in log10 space")
        self._levels = levels[order]

    def to_grayscale(self, E: np.ndarray, *, strict: bool = False) -> np.ndarray:
        E = np.asarray(E)
        if strict and (not np.all(np.isfinite(E)) or
                       not np.all((E >= self._moduli[0]) & (E <= self._moduli[-1]))):
            raise ValueError("sampled material modulus lies outside the saved calibration range or is nonfinite")
        log_E = np.log10(np.clip(E, 10.0 ** self._log_moduli[0], 10.0 ** self._log_moduli[-1]))
        return np.clip(np.interp(log_E, self._log_moduli, self._levels), 0, 255).astype(np.uint8)


def sample_volume(
    field: Field,
    resolution: int = 64,
    bounds: Optional[Tuple] = None,
    spacing_mm: Optional[float] = None,
    max_voxels: Optional[int] = None,
    max_slices: Optional[int] = None,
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

    if (lo.shape != (3,) or hi.shape != (3,) or not np.all(np.isfinite(lo))
            or not np.all(np.isfinite(hi)) or not np.all(extent > 0)):
        raise ValueError("volume bounds must be finite and strictly increasing on all three axes")

    if spacing_mm is not None:
        if not np.isfinite(spacing_mm) or spacing_mm <= 0:
            raise ValueError("volume spacing_mm must be positive and finite")
        with np.errstate(over="ignore", divide="ignore"):
            count_values = np.maximum(np.ceil(extent / spacing_mm), 1)
        spacing = np.full(3, float(spacing_mm))
    else:
        if isinstance(resolution, bool) or not isinstance(resolution, (int, np.integer)) or resolution <= 0:
            raise ValueError("volume resolution must be a positive integer")
        count_values = np.maximum(np.round(extent / extent.max() * resolution), 1)
    if max_voxels is not None:
        if isinstance(max_voxels, bool) or not isinstance(max_voxels, int) or max_voxels < 1:
            raise ValueError("volume voxel budget must be a positive integer")
        if not np.all(np.isfinite(count_values)) or np.any(count_values > max_voxels):
            raise ValueError(f"saved DLP volume exceeds the interactive limit of {max_voxels} voxels; increase spacing_mm")
    if not np.all(np.isfinite(count_values)) or np.any(count_values >= np.iinfo(np.intp).max):
        raise ValueError("volume grid dimensions exceed the supported allocation range")
    counts = tuple(int(value) for value in count_values)
    if max_voxels is not None and math.prod(counts) > max_voxels:
        raise ValueError(f"saved DLP volume exceeds the interactive limit of {max_voxels} voxels; increase spacing_mm")
    if max_slices is not None:
        if isinstance(max_slices, bool) or not isinstance(max_slices, int) or max_slices < 1:
            raise ValueError("volume slice budget must be a positive integer")
        if counts[2] > max_slices:
            raise ValueError(f"saved DLP volume exceeds the interactive limit of {max_slices} slices; increase spacing_mm")
    if spacing_mm is None:
        counts = np.asarray(counts)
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
    *,
    strict: bool = False,
) -> np.ndarray:
    """Per-voxel 8-bit exposure level for grayscale DLP."""
    if field.material is None:
        raise ValueError("field has no material; add a MaterialAssign or MaterialGradient first")
    points = grid.points()
    doses = np.full(len(points), outside_level, dtype=np.uint8)
    inside = grid.inside.reshape(-1)
    if inside.any():
        E = np.asarray(field.material.youngs_modulus(points[inside]))
        doses[inside] = calibration.to_grayscale(E, strict=strict)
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
