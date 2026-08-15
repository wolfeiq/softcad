"""Material as a co-located second field, not a mesh attribute.

`model.py` holds the `Material` value type (E/nu/rho + hyperelastic model
and coefficients) and the preset library of literature values.
`field.py` holds `MaterialField`, which evaluates at the same points as the
geometry SDF, and the combining rules the geometry ops in
`softcad.fields.ops` use to keep material blending locked to geometry
blending.
"""

from .model import DEFAULT_MATERIAL, PRESETS, Material, blend, preset, stiffness_range
from .field import MaterialField, combine, gradient, uniform, warp

__all__ = [
    "Material",
    "MaterialField",
    "PRESETS",
    "DEFAULT_MATERIAL",
    "preset",
    "blend",
    "stiffness_range",
    "uniform",
    "gradient",
    "combine",
    "warp",
]
