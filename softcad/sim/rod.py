"""Rod mode: simulate a slender part as a 1D Cosserat rod instead of a 3D
continuum.

For a tentacle or a bending finger — anything whose length dominates its
cross-section — a 3D tet solve spends nearly all of its effort resolving a
cross-section that barely deforms. A rod discretization carries the same
bending physics in a handful of elements, and it is the representation the
soft-robotics community already trusts for this case (PyElastica, DisMech).

This is a *mode*, chosen explicitly, not an automatic optimization. The
reduction is only valid while the cross-section stays roughly rigid, and only
the user knows whether their part's cross-section does. Silently switching
would quietly discard exactly the behaviour some parts are designed around
(a bellows that balloons, a chamber that bulges).

Implementation: discrete elastic rods with stretch and bending, solved with
the same XPBD machinery as the 3D tier so both tiers share a solver style and
a boundary-condition list. Twist is not modelled — see `RodProperties`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .boundary import AppliedLoad, FixedSupport, Gravity, Selector
from .xpbd import MM_TO_M

DEFAULT_SEGMENTS = 24


@dataclass
class RodProperties:
    """Cross-section properties reduced from the 3D part.

    `bending_stiffness` is `E*I` in N·m^2 and `axial_stiffness` is `E*A` in N.
    Torsion is deliberately absent: capturing it needs a per-node material
    frame, and for the planar bending these actuators are designed for it
    contributes nothing. A part meant to twist should use the 3D tier rather
    than get a rod result that silently ignores its primary mode.
    """

    bending_stiffness: float
    axial_stiffness: float
    mass_per_length: float

    @classmethod
    def from_section(cls, E: float, area_mm2: float, inertia_mm4: float, density: float) -> "RodProperties":
        return cls(
            bending_stiffness=E * inertia_mm4 * 1e-12,
            axial_stiffness=E * area_mm2 * 1e-6,
            mass_per_length=density * area_mm2 * 1e-6,
        )


@dataclass
class RodResult:
    positions: np.ndarray      # (n_nodes, 3) deformed, in mm
    rest: np.ndarray           # (n_nodes, 3) in mm
    displacement: np.ndarray   # (n_nodes, 3) in mm
    max_displacement: float
    tip_displacement: float
    converged: bool
    iterations: int


def reduce_to_rod(
    field,
    axis: str = "z",
    segments: int = DEFAULT_SEGMENTS,
    samples: int = 48,
) -> Tuple[np.ndarray, RodProperties]:
    """Measure a part's centreline and average cross-section properties.

    The cross-section is measured by sampling the field on slices along
    `axis`, so a tapered or graded part reduces to averaged properties. That
    averaging is the approximation being made, and it is why the rod result is
    a fast estimate rather than a replacement for the 3D tier.
    """
    from .tetmesh import tight_bounds

    axis_idx = {"x": 0, "y": 1, "z": 2}[axis]
    other = [i for i in range(3) if i != axis_idx]

    lo, hi = tight_bounds(field)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)

    stations = np.linspace(lo[axis_idx], hi[axis_idx], segments + 1)
    grid_a = np.linspace(lo[other[0]], hi[other[0]], samples)
    grid_b = np.linspace(lo[other[1]], hi[other[1]], samples)
    A, B = np.meshgrid(grid_a, grid_b, indexing="ij")
    cell_area = float((grid_a[1] - grid_a[0]) * (grid_b[1] - grid_b[0]))

    centreline = np.zeros((segments + 1, 3))
    areas, inertias, moduli, densities = [], [], [], []

    for i, station in enumerate(stations):
        points = np.zeros((A.size, 3))
        points[:, other[0]] = A.reshape(-1)
        points[:, other[1]] = B.reshape(-1)
        points[:, axis_idx] = station
        inside = np.asarray(field(points)) < 0

        centreline[i, axis_idx] = station
        if not inside.any():
            # An empty slice means the sampled span overshoots the solid (the
            # bounds include padding). Fall back to the axis so the centreline
            # stays continuous rather than jumping to the origin.
            centreline[i, other[0]] = centreline[i - 1, other[0]] if i else 0.0
            centreline[i, other[1]] = centreline[i - 1, other[1]] if i else 0.0
            continue

        pts = points[inside]
        centroid_a = pts[:, other[0]].mean()
        centroid_b = pts[:, other[1]].mean()
        centreline[i, other[0]] = centroid_a
        centreline[i, other[1]] = centroid_b

        area = inside.sum() * cell_area
        # second moment about the axis that bends in the `other[0]` direction
        inertia = float(((pts[:, other[0]] - centroid_a) ** 2).sum() * cell_area)
        areas.append(area)
        inertias.append(max(inertia, 1e-9))

        if field.material is not None:
            moduli.append(float(np.mean(np.asarray(field.material.youngs_modulus(pts)))))
            densities.append(float(np.mean(np.asarray(field.material.density(pts)))))

    if not areas:
        raise ValueError("field has no interior to reduce to a rod")

    E = float(np.mean(moduli)) if moduli else 1.0e5
    density = float(np.mean(densities)) if densities else 1000.0
    properties = RodProperties.from_section(
        E=E, area_mm2=float(np.mean(areas)), inertia_mm4=float(np.mean(inertias)), density=density
    )
    return centreline, properties


def solve_rod(
    centreline: np.ndarray,
    properties: RodProperties,
    bcs: List,
    substeps: int = 24,
    iterations: Optional[int] = None,
    dt: float = 1.0 / 60.0,
    damping: float = 0.05,
    max_steps: int = 200,
    tolerance: float = 1e-9,
) -> RodResult:
    """XPBD over stretch and bending constraints along the rod.

    `iterations` defaults to scaling with the *square* of the node count.
    Gauss-Seidel moves information one neighbour per iteration, and bending
    couples nodes through a fourth-order operator, so convergence along a beam
    is diffusive rather than linear in the node count. A fixed count silently
    under-converges finer discretizations, and under-convergence reads as a
    softer material rather than as an error — measured on a 41-node analytic
    cantilever, 80 iterations gave 1.85x the true deflection, 300 gave 1.05x
    and 900 gave 0.99x.

    That cost is the reason rod mode uses few segments by default: the point
    is a fast estimate for a slender part, and a finer rod is both slower and
    no more useful than switching to the 3D tier.
    """
    rest_mm = np.asarray(centreline, dtype=np.float64)
    rest = rest_mm * MM_TO_M
    positions = rest.copy()
    velocities = np.zeros_like(rest)

    n = len(rest)
    if n < 3:
        raise ValueError("a rod needs at least three nodes to bend")
    if iterations is None:
        iterations = int(np.clip(n * n / 5.0, 60, 400))

    seg_vectors = rest[1:] - rest[:-1]
    rest_lengths = np.linalg.norm(seg_vectors, axis=1)
    if np.any(rest_lengths <= 0):
        raise ValueError("centreline has coincident nodes")

    # lump each segment's mass onto its endpoints
    seg_mass = properties.mass_per_length * rest_lengths
    mass = np.zeros(n)
    np.add.at(mass, np.arange(n - 1), seg_mass / 2.0)
    np.add.at(mass, np.arange(1, n), seg_mass / 2.0)
    mass = np.maximum(mass, 1e-12)

    fixed = np.zeros(n, dtype=bool)
    for bc in bcs:
        if isinstance(bc, FixedSupport):
            fixed |= bc.selector.mask(rest_mm)

    if not fixed.any():
        raise ValueError(
            "FixedSupport selects no rod nodes, so nothing anchors the body. "
            "Move or widen the support region to cover at least two "
            "centreline nodes, and check the rod axis and segment count."
        )

    # A rod pinned at a single node is a pendulum, not a cantilever: nothing
    # fixes its orientation there, so it rotates freely about that node and
    # "deflects" by most of its own length. That looks like an enormous but
    # smooth bend rather than an obvious failure, so it has to be caught
    # rather than left to be misread as a soft material. Two adjacent nodes
    # are the minimum that fixes a direction as well as a position.
    if fixed.sum() == 1:
        raise ValueError(
            "a FixedSupport covering only one rod node pins it without fixing "
            "its orientation, so the rod swings about it instead of bending. "
            "Widen the support region to cover at least two nodes "
            f"(node spacing is about {float(np.mean(rest_lengths)) / MM_TO_M:.2f} mm)."
        )
    inv_mass = np.where(fixed, 0.0, 1.0 / mass)

    forces = np.zeros_like(rest)
    for bc in bcs:
        if isinstance(bc, Gravity):
            direction = np.asarray(bc.direction, dtype=np.float64)
            direction /= np.linalg.norm(direction)
            forces += mass[:, None] * bc.magnitude * direction
        elif isinstance(bc, AppliedLoad):
            selected = bc.selector.mask(rest_mm)
            count = int(selected.sum())
            if not count:
                raise ValueError(
                    f"AppliedLoad {bc.name!r} selects no rod nodes, so its force "
                    "would be ignored. Move or widen the load region to reach "
                    "the centreline, and check the rod axis and segment count."
                )
            forces[selected] += np.asarray(bc.force, dtype=np.float64) / count
    accel = forces * inv_mass[:, None]

    # Compliances derived from each constraint's energy, not guessed — XPBD's
    # energy is C^2/(2*alpha), so alpha has to be whatever makes that equal
    # the real elastic energy for this constraint's particular C. Getting the
    # power of the segment length wrong here is not a tuning error: it scales
    # with the discretization, so the rod's stiffness would silently depend on
    # how many segments the user asked for.
    #
    # Stretch: C = dL, and axial energy is (EA/2)*dL^2/L, so alpha = L/(EA).
    alpha_stretch = rest_lengths / max(properties.axial_stiffness, 1e-12)

    # Bending: C is the offset of an interior node from its neighbours'
    # midpoint, which for curvature k over segment length h is h^2*k/2.
    # Matching C^2/(2*alpha) to the bending energy (EI/2)*k^2*h over the
    # node's tributary length h gives alpha = h^3/(4*EI).
    mid_lengths = (rest_lengths[:-1] + rest_lengths[1:]) / 2.0
    alpha_bend = mid_lengths ** 3 / (4.0 * max(properties.bending_stiffness, 1e-18))

    sub_dt = dt / substeps
    previous = positions.copy()
    converged = False
    step = 0

    for step in range(1, max_steps + 1):
        for _ in range(substeps):
            velocities += accel * sub_dt
            velocities *= 1.0 - damping
            velocities[fixed] = 0.0
            predicted = positions + velocities * sub_dt
            predicted[fixed] = rest[fixed]

            lam_stretch = np.zeros(n - 1)
            lam_bend = np.zeros(n - 2)
            for _ in range(iterations):
                _project_stretch(predicted, rest_lengths, inv_mass, alpha_stretch, lam_stretch, sub_dt)
                _project_bend(predicted, inv_mass, alpha_bend, lam_bend, sub_dt)
                predicted[fixed] = rest[fixed]

            velocities = (predicted - positions) / sub_dt
            positions = predicted

        movement = float(np.abs(positions - previous).max())
        previous = positions.copy()
        if movement < tolerance:
            converged = True
            break

    positions_mm = positions / MM_TO_M
    displacement = positions_mm - rest_mm
    return RodResult(
        positions=positions_mm,
        rest=rest_mm,
        displacement=displacement,
        max_displacement=float(np.linalg.norm(displacement, axis=1).max()),
        tip_displacement=float(np.linalg.norm(displacement[-1])),
        converged=converged,
        iterations=step,
    )


def _project_stretch(pos, rest_lengths, inv_mass, alpha, lam, dt):
    """Segments are projected in two interleaved passes (even then odd) so no
    node is touched twice within a pass — the same reason the 3D solver colors
    its tets. Doing all segments at once would overshoot shared nodes."""
    alpha_tilde = alpha / (dt * dt)
    for parity in (0, 1):
        idx = np.arange(parity, len(rest_lengths), 2)
        if len(idx) == 0:
            continue
        a, b = idx, idx + 1
        delta_p = pos[b] - pos[a]
        length = np.linalg.norm(delta_p, axis=1)
        safe = np.maximum(length, 1e-12)
        direction = delta_p / safe[:, None]
        C = length - rest_lengths[idx]
        w = inv_mass[a] + inv_mass[b]
        denom = w + alpha_tilde[idx]
        step = (-C - alpha_tilde[idx] * lam[idx]) / np.maximum(denom, 1e-18)
        lam[idx] += step
        pos[a] -= (inv_mass[a] * step)[:, None] * direction
        pos[b] += (inv_mass[b] * step)[:, None] * direction


def _project_bend(pos, inv_mass, alpha, lam, dt):
    """Straightening constraint on each interior node: penalize the offset of
    a node from the midpoint of its neighbours, which is zero for a straight
    rod and grows with curvature."""
    alpha_tilde = alpha / (dt * dt)
    for parity in (0, 1):
        idx = np.arange(parity, len(alpha), 2)
        if len(idx) == 0:
            continue
        a, b, c = idx, idx + 1, idx + 2
        offset = pos[b] - 0.5 * (pos[a] + pos[c])
        magnitude = np.linalg.norm(offset, axis=1)
        active = magnitude > 1e-12
        if not active.any():
            continue
        a, b, c, idx = a[active], b[active], c[active], idx[active]
        offset, magnitude = offset[active], magnitude[active]
        direction = offset / magnitude[:, None]
        C = magnitude
        w = 0.25 * inv_mass[a] + inv_mass[b] + 0.25 * inv_mass[c]
        denom = w + alpha_tilde[idx]
        step = (-C - alpha_tilde[idx] * lam[idx]) / np.maximum(denom, 1e-18)
        lam[idx] += step
        pos[a] -= (0.5 * inv_mass[a] * step)[:, None] * direction
        pos[b] += (inv_mass[b] * step)[:, None] * direction
        pos[c] -= (0.5 * inv_mass[c] * step)[:, None] * direction


def solve_as_rod(field, bcs: List, axis: str = "z", segments: int = DEFAULT_SEGMENTS, **kwargs):
    """Reduce `field` to a rod and solve it. Returns
    `(centreline, RodProperties, RodResult)`."""
    centreline, properties = reduce_to_rod(field, axis=axis, segments=segments)
    return centreline, properties, solve_rod(centreline, properties, bcs, **kwargs)
