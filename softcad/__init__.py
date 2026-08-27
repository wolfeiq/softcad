"""softcad — a general-purpose CAD tool for soft robotics.

Public API: parametric feature-tree authoring (`fields`, `sketch`) over a
JAX-compiled implicit-field kernel, with material as a co-located second
field (`materials`), meshed via `mesh.marching_cubes` and exported through
`mesh.repair` (Trimesh). See README.md for the full architecture and
roadmap.
"""

from .fields.core import Field
from .fields.primitives import box, sphere, cylinder, cone, torus, half_space
from .fields.ops import (
    union,
    intersect,
    subtract,
    smooth_union,
    smooth_intersect,
    smooth_subtract,
    offset,
    shell,
    mirror,
    reflect,
    linear_pattern,
    circular_pattern,
)
from .fields.transform import translate, rotate, scale, bend, twist, taper
from .fields.sweep import extrude, revolve, loft, sweep_along_path
from .sketch.profile import Sketch
from .tree.document import Document
from .materials.model import Material, PRESETS, preset
from .materials.field import MaterialField
from . import mesh, materials, library, fab, sim

__all__ = [
    "Field",
    "box", "sphere", "cylinder", "cone", "torus", "half_space",
    "union", "intersect", "subtract",
    "smooth_union", "smooth_intersect", "smooth_subtract",
    "offset", "shell", "mirror",
    "reflect", "linear_pattern", "circular_pattern",
    "translate", "rotate", "scale", "bend", "twist", "taper",
    "extrude", "revolve", "loft", "sweep_along_path",
    "Sketch", "Document",
    "Material", "MaterialField", "PRESETS", "preset",
    "mesh", "materials", "library", "fab", "sim",
]
