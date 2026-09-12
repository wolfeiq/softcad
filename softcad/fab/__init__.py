"""Fabrication export.

`mold.py` generates two-part silicone casting molds in SDF space and reports
undercuts. `shrinkage.py` enlarges the part so the cured casting lands on
nominal -- pass the compensated part to `two_part_mold`, not the drawn one.
`wall.py` measures the thinnest wall it can find, and is explicit that a
feature finer than its sampling is absent rather than reported. `volume.py` samples the co-located material field on a printer's
voxel grid for multi-material or grayscale-DLP output. `usd.py` writes a USD
stage for hand-off to a contact simulator -- geometry, the material field and
which configuration the points are in, and explicitly nothing else. STL export
itself lives in `softcad.mesh.repair`, since it is a meshing concern.

`usd.py` needs the optional `usd-core` package and is imported lazily, so the
rest of `fab` works without it.
"""

from .wall import (
    MinWallReport,
    minimum_wall,
)
from .shrinkage import (
    ShrinkageCompensation,
    compensate,
    compensation,
    cure,
    linear_from_volumetric,
    part_centre,
    volumetric_from_linear,
)
from .mold import (
    MoldHalves,
    UndercutReport,
    detect_undercuts,
    seat_reachability,
    parting_plane,
    registration_pins,
    two_part_mold,
)
from .volume import (
    DoseCalibration,
    VoxelGrid,
    grayscale_doses,
    material_labels,
    sample_volume,
    write_slice_stack,
)

__all__ = [
    "MoldHalves",
    "two_part_mold",
    "parting_plane",
    "registration_pins",
    "UndercutReport",
    "detect_undercuts",
    "seat_reachability",
    "VoxelGrid",
    "sample_volume",
    "DoseCalibration",
    "material_labels",
    "grayscale_doses",
    "write_slice_stack",
]
