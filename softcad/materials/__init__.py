"""Material fields — stub, fleshed out in M2.

Will define `Material: (x, y, z) -> (E, nu, rho, hyperelastic model+coeffs)`
co-located with the geometry SDF (not bolted on as a mesh attribute), plus
a preset library (Ecoflex/Dragon Skin/TPU/PLA with literature hyperelastic
coefficients) and a material-combining rule matched to every geometry op in
`fields/ops.py` — critically, `smooth_union`'s blend weight is reused to
lerp materials, so a rigid mount grading into a silicone tip is one
continuous field operation. Nothing here yet.
"""
