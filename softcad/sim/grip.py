"""What object sizes a gripper can actually close on.

The question the roadmap opens by saying this tool cannot answer: *does this
gripper pick the thing up?* Contact reports a verified reaction force and
`payload_capacity` converts it to holdable mass, so what was missing is the
sweep over target size and the honesty about what the result means.

**Touching is not gripping, and that is the whole trap.** A gripper closing
on an object far too small still *contacts* it — the fingertips meet the
object on their way to meeting each other — and a check that asks "is there
contact" reports success across the entire small end of the range. The
number that decides is the friction demand against the cone, which
`payload_capacity` already computes and which this sweeps.

**An envelope needs both edges, and a sweep that finds neither has measured
its own range.** If the smallest size tested still holds, the lower edge is
below the sweep; if the largest still holds, the upper edge is above it. In
either case the honest report is the range tested, not an envelope —
`bracketed` says which, and `trustworthy` requires both. This is the same
discipline `inverse.solve_for_target` applies to a root: an answer at the
edge of the search is a statement about the search.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np


@dataclass
class GripPoint:
    """One target size, and what the gripper did with it."""
    size: float
    #: Holdable mass in kg, from `XPBDSolver.payload_capacity`.
    capacity_kg: float
    #: Whether the grip holds — friction demand inside the cone with margin.
    holding: bool
    friction_demand: float
    normal_force: float
    #: Whether the target is small enough for the gripper to take in at all.
    #: `True` when no geometric span was supplied, which is why supplying
    #: one matters.
    admissible: bool = True

    @property
    def contacting(self) -> bool:
        """Whether the fingers touched at all.

        Reported separately from `holding` on purpose: an object too small
        to grip is still touched, and conflating the two is what makes a
        gripper look like it works across sizes it cannot pick up.
        """
        return self.normal_force > 0.0


@dataclass
class GripEnvelope:
    """The range of target sizes a gripper holds."""
    points: List[GripPoint]

    @property
    def holding(self) -> List[GripPoint]:
        return [p for p in self.points if p.holding]

    @property
    def contacting_but_not_holding(self) -> List[GripPoint]:
        """Sizes the fingers touch and cannot hold — the population a
        contact-only check would have counted as successes."""
        return [p for p in self.points if p.contacting and not p.holding]

    @property
    def smallest(self) -> float:
        held = self.holding
        return min(p.size for p in held) if held else float("nan")

    @property
    def largest(self) -> float:
        held = self.holding
        return max(p.size for p in held) if held else float("nan")

    @property
    def contiguous(self) -> bool:
        """Whether the holding sizes form one unbroken run.

        A gap in the middle is not a physical envelope — it means a solve
        failed, or the sweep is too coarse to resolve what is happening.
        Reported rather than smoothed over.
        """
        held = self.holding
        if len(held) < 2:
            return True
        sizes = sorted(p.size for p in self.points)
        held_sizes = sorted(p.size for p in held)
        first = sizes.index(held_sizes[0])
        run = sizes[first:first + len(held_sizes)]
        return run == held_sizes

    @property
    def bracketed(self) -> bool:
        """Whether both edges fall inside the sizes tested.

        False when the smallest or largest size tested still holds: the edge
        is then outside the sweep, and the numbers describe the sweep rather
        than the gripper.
        """
        if not self.points or not self.holding:
            return False
        ordered = sorted(self.points, key=lambda p: p.size)
        return not ordered[0].holding and not ordered[-1].holding

    @property
    def trustworthy(self) -> bool:
        return bool(self.holding and self.bracketed and self.contiguous)

    @property
    def peak(self) -> Optional[GripPoint]:
        """The size held with the most margin — the middle of the envelope
        rather than either edge.

        Ranks only sizes actually held. It ranked every point until a test
        caught what that meant: on the real sweep, capacity rose with size
        because the fingers were being forced apart, so the *most*
        capacious point was the 30 mm bar in the 24 mm gap. A gripper's
        headline number should not be a size it cannot take in.
        """
        held = self.holding
        if not held:
            return None
        return max(held, key=lambda p: p.capacity_kg)

    def contains(self, size: float) -> bool:
        held = self.holding
        if not held:
            return False
        return bool(self.smallest <= size <= self.largest)

    def summary(self) -> str:
        if not self.holding:
            tested = sorted(p.size for p in self.points)
            return (f"holds nothing between {tested[0]:.2f} and "
                    f"{tested[-1]:.2f}")
        if not self.bracketed:
            tested = sorted(p.size for p in self.points)
            return (f"holds {self.smallest:.2f} to {self.largest:.2f}, but the "
                    f"edge is outside the sweep ({tested[0]:.2f} to "
                    f"{tested[-1]:.2f}) — widen it before quoting an envelope")
        touched = len(self.contacting_but_not_holding)
        return (f"holds {self.smallest:.2f} to {self.largest:.2f}"
                + (f"; touches but cannot hold {touched} other size(s)"
                   if touched else ""))


def grip_envelope(close_on: Callable[[float], dict], sizes: Sequence[float],
                  max_admissible: Optional[float] = None) -> GripEnvelope:
    """Sweep target size and report which sizes the gripper holds.

    `close_on(size)` closes the gripper on a target of that size and returns
    the dict `XPBDSolver.payload_capacity()` produces — `normal_force`,
    `friction_demand`, `capacity_kg`, `holding`, `margin`.

    `max_admissible` is the largest target the gripper can physically take
    in — half the clear span between the fingers, for a two-finger grip.
    **Pass it.** Measured on a real gripper with a 24 mm finger gap swept to
    radius 15, every size reported `holding`, including a 30 mm bar that
    cannot fit in a 24 mm gap at all. It was not being gripped; it was
    holding the fingers apart, and the normal force rising monotonically
    with size (0.12 N to 0.76 N, peaking at the largest) is what that looks
    like.

    The reason nothing downstream caught it is worth stating plainly:
    `payload_capacity` answers *does this contact slip*, not *did the
    gripper close*. A wedged-open finger pair has ample normal force and low
    friction demand, so it passes — correctly, for the question it is
    answering. Admissibility is geometry and has to come from geometry.

    Read `trustworthy` before quoting the range. It requires both edges to
    lie inside the sizes tested, because an envelope whose edge is at the
    end of the sweep is a fact about the sweep.
    """
    sizes = [float(s) for s in sizes]
    if len(sizes) < 3:
        raise ValueError(
            "an envelope needs at least three sizes: one that holds and one "
            "on each side that does not, or there is nothing to bracket"
        )

    points = []
    for size in sizes:
        report = close_on(size)
        admissible = max_admissible is None or size <= max_admissible
        points.append(GripPoint(
            size=size,
            capacity_kg=float(report.get("capacity_kg", 0.0)),
            # a target the gripper cannot take in was never grasped, however
            # firmly the contact holds
            holding=bool(report.get("holding", False)) and admissible,
            friction_demand=float(report.get("friction_demand", 0.0)),
            normal_force=float(report.get("normal_force", 0.0)),
            admissible=admissible,
        ))
    return GripEnvelope(points=points)
