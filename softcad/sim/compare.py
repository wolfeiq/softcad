"""Material comparison: the same part under the same load, in several
materials, so the numbers can be read against each other.

This is the question a soft-robotics designer actually asks — "what happens if
I cast this in Dragon Skin instead of Ecoflex" — and it is a *quantitative*
one. It is also the question a game or animation engine fundamentally cannot
answer: Blender's soft body is a mass-spring network whose stiffness is a
dimensionless 0-1 slider, and Unreal's Chaos Flesh is tuned for real-time
character deformation. Neither takes Young's modulus as an input, so neither
can tell you that one silicone deflects 8x more than another. They would
render it beautifully and mean nothing by it.

Everything here runs on the same solver that is checked against closed-form
load cases in `tests/test_sim.py`, so a comparison inherits that validation
rather than inventing its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..materials import field as mfield
from ..materials.model import Material, preset
from .tetmesh import TetMesh, tetrahedralize
from .xpbd import XPBDSolver


@dataclass
class MaterialResult:
    material: Material
    max_displacement: float          # mm
    tip_displacement: np.ndarray     # (3,) mm, mean over the loaded region
    converged: bool
    steps: int

    @property
    def youngs_modulus(self) -> float:
        return self.material.E


@dataclass
class Comparison:
    results: List[MaterialResult]
    load_description: str

    def softest(self) -> MaterialResult:
        return max(self.results, key=lambda r: r.max_displacement)

    def stiffest(self) -> MaterialResult:
        return min(self.results, key=lambda r: r.max_displacement)

    def table(self) -> str:
        """A plain-text table, ordered stiffest first.

        Ratios are anchored on the *softest* material, not the stiffest.
        Every displayed ratio is a pairwise comparison against whichever
        material is the reference, so the reference should be the one the
        solver resolves best -- and Tier 1's error grows with stiffness (see
        `xpbd.TIER1_STIFFNESS_CEILING`). Anchoring on the stiffest entry made
        the least trustworthy number in the set the divisor for all of it.
        """
        ordered = sorted(self.results, key=lambda r: -r.youngs_modulus)
        softest = max(r.max_displacement for r in self.results)
        lines = [
            f"{self.load_description}",
            f"{'material':<22}{'E':>12}{'deflection':>13}{'x stiffer':>13}",
            "-" * 60,
        ]
        for r in ordered:
            # "how many times less does this move than the softest option"
            ratio = softest / r.max_displacement if r.max_displacement > 0 else float("nan")
            lines.append(
                f"{r.material.name:<22}{_format_modulus(r.youngs_modulus):>12}"
                f"{r.max_displacement:>10.2f} mm{ratio:>12.1f}x"
            )
        return "\n".join(lines)


def _format_modulus(E: float) -> str:
    if E >= 1e9:
        return f"{E / 1e9:.1f} GPa"
    if E >= 1e6:
        return f"{E / 1e6:.1f} MPa"
    return f"{E / 1e3:.1f} kPa"


def compare_materials(
    geometry,
    bcs: List,
    materials: Sequence,
    resolution: int = 10,
    quality: str = "accurate",
    max_steps: int = 80,
    load_description: str = "same geometry, same load",
    measure_region=None,
) -> Comparison:
    """Solve `geometry` under `bcs` once per material.

    `materials` accepts `Material` objects or preset keys. `geometry` should
    carry *no* material — each one is applied in turn, so the comparison
    varies exactly one thing.

    The tet mesh is built once and reused. That is not only faster: a mesh
    rebuilt per material could differ slightly between runs, and then part of
    the difference in deflection would be the mesh rather than the material,
    which is precisely what the comparison is meant to isolate.

    `quality` must be `"accurate"` when ranking two or more materials; see the
    check below for the measurement behind that.
    """
    resolved = [preset(m) if isinstance(m, str) else m for m in materials]
    if not resolved:
        raise ValueError("compare_materials needs at least one material")
    if quality != "accurate" and len(resolved) > 1:
        # Not a speed/accuracy dial when the output is a *ranking*. Measured
        # on an 80mm cantilever with two silicones 8.61x apart in modulus:
        # "accurate" returns 7.72x, "preview" returns 5.37x. Preview reaches
        # self-inconsistent fractions of the closed-form deflection for the
        # two materials (0.55 and 0.88) where accurate agrees with itself
        # (0.50 and 0.56) -- and a fraction that depends on stiffness is
        # precisely what a comparison must not have. Preview is for watching
        # something move, not for deciding what to cast it in.
        raise ValueError(
            f"compare_materials needs quality='accurate', got {quality!r}: "
            "preview does not resolve stiffness consistently enough to rank "
            "materials against each other (8.6x modulus gap reads as 5.4x)"
        )

    # one mesh, shared by every run
    probe = geometry.with_material(mfield.uniform(resolved[0]))
    mesh = tetrahedralize(probe, resolution=resolution)

    results = []
    for material in resolved:
        field = geometry.with_material(mfield.uniform(material))
        run_mesh = _remeshed_material(mesh, field)
        solver = XPBDSolver(run_mesh, bcs, quality=quality)
        solver.field = field
        result = solver.solve_to_rest(max_steps=max_steps)

        if measure_region is not None:
            selected = measure_region.mask(mesh.vertices)
            tip = result.displacement[selected].mean(axis=0) if selected.any() else np.zeros(3)
        else:
            tip = result.displacement[np.argmax(np.linalg.norm(result.displacement, axis=1))]

        results.append(
            MaterialResult(
                material=material,
                max_displacement=float(result.max_displacement),
                tip_displacement=np.asarray(tip, dtype=float),
                converged=bool(result.converged),
                steps=int(result.iterations),
            )
        )

    return Comparison(results=results, load_description=load_description)


def _remeshed_material(mesh: TetMesh, field) -> TetMesh:
    """The same tet mesh with this material's properties sampled onto it."""
    centroids = mesh.vertices[mesh.tets].mean(axis=1)
    return TetMesh(
        vertices=mesh.vertices,
        tets=mesh.tets.copy(),
        youngs_modulus=np.asarray(field.material.youngs_modulus(centroids), dtype=np.float64),
        density=np.asarray(field.material.density(centroids), dtype=np.float64),
        poisson_ratio=np.asarray(field.material.poisson_ratio(centroids), dtype=np.float64),
    )
