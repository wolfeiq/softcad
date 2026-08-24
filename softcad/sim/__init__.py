"""Simulation. Tier 1 (this package) is the cheap-and-live preview: a
coarse tet mesh sampled straight off the SDF, solved with XPBD, answering
"roughly how does this bend" inside the interactive edit loop.

Tier 2 (accurate nonlinear hyperelastic FEM via tetgen/fTetWild + an
existing solver backend) lands in M4 and reuses the same boundary-condition
nodes — the split exists so perf work on one tier never blocks correctness
work on the other.
"""

from .boundary import (
    AppliedLoad,
    AppliedPressure,
    Contact,
    FixedSupport,
    Gravity,
    Selector,
    SelfContact,
)
from .mirror import MirrorAveraged, solve_debiased, solve_mirror_averaged
from .rod import RodProperties, RodResult, reduce_to_rod, solve_as_rod, solve_rod
from .tetmesh import TetMesh, tetrahedralize
from .xpbd import SolveResult, XPBDSolver, solve

__all__ = [
    "Selector",
    "FixedSupport",
    "AppliedLoad",
    "AppliedPressure",
    "Contact",
    "solve_debiased",
    "solve_mirror_averaged",
    "MirrorAveraged",
    "SelfContact",
    "Gravity",
    "TetMesh",
    "tetrahedralize",
    "XPBDSolver",
    "SolveResult",
    "solve",
    "RodProperties",
    "RodResult",
    "reduce_to_rod",
    "solve_rod",
    "solve_as_rod",
]
