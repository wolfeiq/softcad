"""Animated deformation — watching a part move, rather than reading one
static number off it.

Two modes, because "how does it move" has two honest answers and they are not
interchangeable:

- **`ramp`** (quasi-static): attempt numerical rest at a sequence of load
  fractions. Each frame records whether its solve reached rest within the
  iteration cap. Unfinished frames remain visible, but cannot qualify a
  material ranking. Numerical rest is not an independent accuracy check.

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
from dataclasses import field as dc_field
from typing import Callable, List, Optional

import numpy as np

from .boundary import AppliedLoad, AppliedPressure, FixedSupport, Gravity
from .tetmesh import TetMesh, outer_surface_faces, tetrahedralize
from .xpbd import XPBDSolver

DEFAULT_FRAMES = 24

#: Why `dynamic`'s clock is not the material's clock.
#:
#: The elapsed figure on each frame is honest arithmetic — steps times the
#: solver's `dt` — so it is the integrator's own time and not invented. What it
#: cannot be is a prediction of how long THIS material takes to settle, because
#: nothing in this codebase models rate: there is no viscoelastic term, no Prony
#: series, no Mullins effect. The settling behaviour is governed by `damping`,
#: a numerical constant chosen to make motion look right.
#:
#: This is stated here, in a note that travels with the animation, rather than
#: only in a docstring, because the millisecond figure is rendered per frame and
#: is the single most quotable thing on the screen. A caveat that lives where
#: the number does not is not a caveat.
DYNAMIC_CAVEAT = (
    "The times on these frames are the integrator's, not the material's. "
    "Settling is governed by the solver's damping constant ({damping}), and "
    "no viscoelastic model exists in this tool — so the wobble is qualitative. "
    "Read this mode for character; use `ramp` for any number you intend to act on."
)


@dataclass(frozen=True)
class FrameSolve:
    """The numerical rest verdict for one load level, including the zero load."""

    converged: bool
    steps: int
    max_steps: int


@dataclass
class Animation:
    mesh: TetMesh                    # the solver mesh the motion was computed on
    faces: np.ndarray                # (n_faces, 3) triangles of the *display* surface
    frames: List[np.ndarray]         # each (n_display_verts, 3) in mm
    displacement: List[np.ndarray]   # each (n_display_verts,) magnitude in mm
    mode: str
    peak_displacement: float         # over the whole animation, in mm
    labels: List[str]                # what each frame represents
    display_vertices: np.ndarray     # the display surface at rest
    #: Mode limitations and, for a ramp, the numerical-rest qualification.
    notes: List[str] = dc_field(default_factory=list)
    #: None means not checked, including dynamic motion. Never assume success
    #: for an older caller or for a diagnostic list missing even one frame.
    frame_solves: Optional[List[FrameSolve]] = None

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def converged(self) -> Optional[bool]:
        if (self.mode != "ramp" or not self.frames or self.frame_solves is None
                or len(self.frame_solves) != self.n_frames):
            return None
        return all(frame.converged is True for frame in self.frame_solves)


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


#: Triangle budget for the display surface. Every frame carries a full set of
#: vertex positions, so this multiplies by the frame count on the wire — a raw
#: marching-cubes surface of the gripper is ~43k vertices, which at 32 frames
#: is several megabytes of JSON for a mesh no one can see the detail of.
DISPLAY_FACE_BUDGET = 6000


def _display_surface(field, mesh, resolution: int = 64):
    """A smooth surface to draw the solved motion on.

    The tet mesh is a *solver* mesh: coarse, stair-stepped, and on a part with
    thin features it perforates walls it cannot resolve — a chambered gripper
    renders as a sawtoothed mess that reads as a broken model rather than as a
    deforming one. Marching cubes gives a clean surface of the same geometry,
    and the displacement field is carried onto it.

    A presentation surface changes no solver values, but its interpolated
    motion is not an independently solved geometry. When component removal is
    known, the whole-field surface includes unsolved bodies and is refused.
    Returns `None` then, or when a surface cannot be built, so the caller draws
    the retained tet shell. Unrecorded selection remains unrecorded.
    """
    selection = getattr(mesh, "component_selection", None)
    if selection is not None and selection.discarded_tet_count:
        return None
    try:
        from scipy.spatial import cKDTree

        from ..mesh import repair
        from ..mesh.marching_cubes import marching_cubes

        surface = repair.clean(marching_cubes(field, resolution=(resolution,) * 3))
        if len(surface.faces) > DISPLAY_FACE_BUDGET:
            reduced = repair.clean(surface.simplify_quadric_decimation(face_count=DISPLAY_FACE_BUDGET))
            if len(reduced.vertices) > 0:
                surface = reduced
    except Exception:
        return None
    if len(surface.vertices) == 0:
        return None

    # inverse-distance weighting over a few nearest solver nodes, rather than
    # snapping to the single nearest: a coarse tet mesh has widely spaced
    # nodes, and nearest-node lookup would render a smooth bend as facets
    neighbours = min(4, len(mesh.vertices))
    distances, indices = cKDTree(mesh.vertices).query(np.asarray(surface.vertices), k=neighbours)
    distances = np.atleast_2d(distances.T).T
    indices = np.atleast_2d(indices.T).T
    weights = 1.0 / np.maximum(distances, 1e-6)
    weights /= weights.sum(axis=1, keepdims=True)
    return surface, indices, weights


def _finalize(field, mesh, frames, mode, labels, display_resolution: int = 64,
              display=None, notes: Optional[List[str]] = None,
              frame_solves: Optional[List[FrameSolve]] = None) -> Animation:
    rest = mesh.vertices
    magnitudes = [np.linalg.norm(f - rest, axis=1) for f in frames]
    peak = float(max((m.max() for m in magnitudes), default=0.0))

    selection = getattr(mesh, "component_selection", None)
    if selection is not None and selection.discarded_tet_count:
        # A caller's shared display may describe the whole authored field too.
        # Do not interpolate retained-body motion onto removed components.
        display = None
    elif display is None:
        display = _display_surface(field, mesh, resolution=display_resolution)
    if display is not None:
        surface, indices, weights = display
        surface_rest = np.asarray(surface.vertices)
        display_frames, display_magnitudes = [], []
        for frame, magnitude in zip(frames, magnitudes):
            node_shift = frame - rest
            display_frames.append(surface_rest + (node_shift[indices] * weights[..., None]).sum(axis=1))
            display_magnitudes.append((magnitude[indices] * weights).sum(axis=1))
        return Animation(
            mesh=mesh,
            faces=np.asarray(surface.faces),
            frames=display_frames,
            displacement=display_magnitudes,
            mode=mode,
            peak_displacement=peak,
            labels=labels,
            display_vertices=surface_rest,
            notes=list(notes or []),
            frame_solves=frame_solves,
        )

    return Animation(
        mesh=mesh,
        # fallback: the solver shell, minus internal cavity walls
        faces=outer_surface_faces(mesh.vertices, mesh.tets),
        frames=frames,
        displacement=magnitudes,
        mode=mode,
        peak_displacement=peak,
        labels=labels,
        display_vertices=mesh.vertices,
        notes=list(notes or []),
        frame_solves=frame_solves,
    )


def ramp(
    field,
    bcs: List,
    resolution: int = 10,
    frames: int = DEFAULT_FRAMES,
    max_steps: int = 60,
    quality: str = "preview",
    mesh: Optional[TetMesh] = None,
    display_resolution: int = 64,
    progress: Optional[Callable[[int, int], None]] = None,
    display=None,
) -> Animation:
    """Quasi-static load ramp with a rest verdict at each load level.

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

    captured, labels, frame_solves = [], [], []
    for index in range(frames + 1):
        fraction = index / frames
        solver.bcs = _scaled(bcs, fraction)
        result = solver.solve_to_rest(max_steps=max_steps)
        if not np.isfinite(result.positions).all():
            raise ValueError(f"ramp frame {index} produced non-finite positions")
        captured.append(np.asarray(result.positions).copy())
        frame_solves.append(FrameSolve(bool(result.converged), int(result.iterations), max_steps))
        labels.append(f"{fraction * 100:.0f}% load")
        if progress:
            progress(index, frames)

    unfinished = sum(not frame.converged for frame in frame_solves)
    qualification = (
        f"{unfinished} of {len(frame_solves)} load frames did not reach numerical rest "
        f"within the {max_steps}-step per-frame cap. These unfinished frames cannot "
        "support a material ranking."
        if unfinished else
        f"All {len(frame_solves)} load frames reached numerical rest within the "
        f"{max_steps}-step per-frame cap."
    )
    return _finalize(
        field, mesh, captured, "ramp", labels, display_resolution, display,
        notes=[qualification, "Numerical rest does not establish mesh or time-step accuracy, "
               "material calibration, or physical validity."],
        frame_solves=frame_solves,
    )


def dynamic(
    field,
    bcs: List,
    resolution: int = 10,
    frames: int = 60,
    steps_per_frame: int = 2,
    damping: float = 0.004,
    quality: str = "preview",
    mesh: Optional[TetMesh] = None,
    display_resolution: int = 64,
    progress: Optional[Callable[[int, int], None]] = None,
    display=None,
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

    return _finalize(
        field, mesh, captured, "dynamic", labels, display_resolution, display,
        notes=[DYNAMIC_CAVEAT.format(damping=damping)],
    )
