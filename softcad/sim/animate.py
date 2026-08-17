"""Animated deformation — watching a part move, rather than reading one
static number off it.

Two modes, because "how does it move" has two honest answers and they are not
interchangeable:

- **`ramp`** (quasi-static): solve the part at a sequence of load fractions
  and play the equilibria back. Every frame is a true static solution, so the
  sequence shows the real deformation *path* — how the shape evolves as you
  pressurize a chamber or push a fingertip. This is the one to trust for a
  design decision.

- **`dynamic`**: integrate forward in time under a constant load with light
  damping, capturing the motion as it happens. This is where a soft part
  actually looks soft — it overshoots, wobbles and settles, because that
  inertial response is most of what "moves like silicone" means. Individual
  frames are *not* equilibria and the settling time depends on the damping
  chosen, so read it for character, not for numbers.

What is deliberately *not* offered is playing back the solver's own
convergence iterations. Those look like motion and are cheap to capture, but
XPBD's path to equilibrium is a numerical relaxation, not the material moving
— presenting it as animation would be showing the solver's internals dressed
up as physics.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, List, Optional

import numpy as np

from .boundary import AppliedLoad, AppliedPressure, FixedSupport, Gravity
from .tetmesh import TetMesh, surface_faces, tetrahedralize
from .xpbd import XPBDSolver

DEFAULT_FRAMES = 24


@dataclass
class Animation:
    mesh: TetMesh
    faces: np.ndarray                # (n_faces, 3) surface triangles
    frames: List[np.ndarray]         # each (n_verts, 3) in mm
    displacement: List[np.ndarray]   # each (n_verts,) magnitude in mm
    mode: str
    peak_displacement: float
    labels: List[str]                # what each frame represents

    @property
    def n_frames(self) -> int:
        return len(self.frames)


def _scaled(bcs: List, factor: float) -> List:
    """Every driving load scaled by `factor`; supports stay fixed.

    A support is not a load — scaling it would un-anchor the part partway
    through the ramp and the "deformation" would include it drifting away.
    """
    out = []
    for bc in bcs:
        if isinstance(bc, AppliedLoad):
            out.append(replace(bc, force=tuple(np.asarray(bc.force, dtype=float) * factor)))
        elif isinstance(bc, AppliedPressure):
            out.append(replace(bc, kilopascals=bc.kilopascals * factor))
        elif isinstance(bc, Gravity):
            out.append(replace(bc, magnitude=bc.magnitude * factor))
        else:
            out.append(bc)
    return out


def _finalize(mesh, frames, mode, labels) -> Animation:
    rest = mesh.vertices
    magnitudes = [np.linalg.norm(f - rest, axis=1) for f in frames]
    peak = float(max((m.max() for m in magnitudes), default=0.0))
    return Animation(
        mesh=mesh,
        faces=surface_faces(mesh.tets),
        frames=frames,
        displacement=magnitudes,
        mode=mode,
        peak_displacement=peak,
        labels=labels,
    )


def ramp(
    field,
    bcs: List,
    resolution: int = 10,
    frames: int = DEFAULT_FRAMES,
    max_steps: int = 60,
    quality: str = "preview",
    mesh: Optional[TetMesh] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Animation:
    """Quasi-static load ramp: an equilibrium at each of `frames` load levels.

    Each solve warm-starts from the previous frame, which is both faster and
    better-behaved than restarting from rest — a large load applied in one
    step can drive elements through inversion, whereas walking up to it keeps
    every intermediate state near its own equilibrium.
    """
    if mesh is None:
        mesh = tetrahedralize(field, resolution=resolution)
    if not any(isinstance(bc, FixedSupport) for bc in bcs):
        raise ValueError("a ramp needs a FixedSupport; without one the part just accelerates away")

    solver = XPBDSolver(mesh, bcs, quality=quality)
    solver.field = field

    captured, labels = [], []
    for index in range(frames + 1):
        fraction = index / frames
        solver.bcs = _scaled(bcs, fraction)
        solver.solve_to_rest(max_steps=max_steps)
        captured.append(solver.positions / 1e-3)
        labels.append(f"{fraction * 100:.0f}% load")
        if progress:
            progress(index, frames)

    return _finalize(mesh, captured, "ramp", labels)


def dynamic(
    field,
    bcs: List,
    resolution: int = 10,
    frames: int = 60,
    steps_per_frame: int = 2,
    damping: float = 0.004,
    quality: str = "preview",
    mesh: Optional[TetMesh] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Animation:
    """Forward-in-time motion under a constant load.

    `damping` defaults far below the quasi-static solver's, which is the whole
    point: the static path damps hard to reach equilibrium quickly, and that
    damping is exactly what removes the overshoot and wobble that make a soft
    part read as soft.
    """
    if mesh is None:
        mesh = tetrahedralize(field, resolution=resolution)

    solver = XPBDSolver(mesh, bcs, quality=quality, damping=damping, backend="jax")
    solver.field = field

    captured, labels = [solver.positions / 1e-3], ["t = 0 ms"]
    for index in range(frames):
        solver.advance(steps_per_frame)
        captured.append(np.asarray(solver.positions) / 1e-3)
        elapsed_ms = (index + 1) * steps_per_frame * solver.dt * 1000
        labels.append(f"t = {elapsed_ms:.0f} ms")
        if progress:
            progress(index + 1, frames)

    return _finalize(mesh, captured, "dynamic", labels)
