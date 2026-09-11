"""A rigid body placed inside the soft one, declared rather than inferred.

PRODUCT.md Stage 3 opens with *typed rigid inclusions* — endcaps, PCBs, barbs,
magnets, stiffeners, ballast. A rigid region is expressible today without any
of this: a `MaterialAssign` node with a stiff preset. So the question this
module has to answer is what *declaring* an inclusion buys over spelling it
that way, and the answer is not the type label.

**It buys the difference between a boundary the design states and a boundary
the tool guesses.** Three places currently guess, and each guesses differently:

- `sim/interface.py` finds the soft-rigid boundary by thresholding a modulus
  ratio at `DEFAULT_CONTRAST = 3.0`, which its own docstring calls "not a
  physical constant — a threshold on a continuum".
- `materials/field.py` answers "which material is this element" by volume
  fraction against `DOMINANT_MATERIAL_WEIGHT`, which is a good answer for a
  graded region and an unnecessary one for a part someone declared.
- `sim/xpbd.py` takes `max(E)` over every element and warns that the *part* is
  too stiff for Tier 1, when what it has found is one deliberate insert.

A declaration is not a better guess. It is a different kind of fact, and the
third case is why this module exists rather than a heuristic: a node whose
entire meaning is "this region is deliberately rigid" cannot ship while the
solver still reports that rigidity as a mistake.

**What this module is not.** It does not close the ordering half of that
warning — the solve still runs before anything is said, and the modulus was
knowable before it started (queue #68). And the type is carried but unused
here: it is the hook the interlock rules and per-type attributes will hang
from, and nothing in this slice reads it. Both are stated so the feature is
not read as claiming more than it does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

#: The inclusion kinds PRODUCT.md Stage 3 names, in its order.
#:
#: Carried, validated, and otherwise unread in this slice. It is a label here
#: and the feature does not rest on it — what the solver and the mesher act on
#: is that an inclusion was declared at all. The enum earns its place later,
#: when interlock generation needs to know that a barb keys differently from a
#: magnet, and per-type attributes (a PCB's keep-out, a ballast's density
#: target) need somewhere to live.
INCLUSION_KINDS = ("endcap", "pcb", "barb", "magnet", "stiffener", "ballast")


@dataclass(frozen=True)
class RigidInclusion:
    """One declared insert: its own geometry, its material, and its kind.

    `field` is the insert's OWN signed-distance function, not the combined
    part's. That is the whole point — asked whether a point is inside the
    insert, this answers from the shape the user placed, at any point, on any
    mesh, without reference to how the surrounding body was built or how the
    two blend where they meet.
    """

    field: object
    preset: str
    kind: str
    node_id: str = ""

    def contains(self, points) -> np.ndarray:
        """`(n, 3)` points -> `(n,)` bool, True strictly inside the insert.

        `< 0.0` and not `<= 0.0`: a point exactly on the surface belongs to
        the boundary, and a tet centroid landing precisely on an SDF zero is a
        measure-zero coincidence that should not tip an element's material one
        way or the other. Ties go to the soft body, which is the conservative
        direction — it keeps an element in the population the stiffness
        ceiling checks rather than exempting it.
        """
        return np.asarray(self.field(points)) < 0.0


def inclusion_mask(
    inclusions: Optional[Sequence[RigidInclusion]], points
) -> Optional[np.ndarray]:
    """`(n,)` bool: is each point inside ANY declared inclusion?

    `None` ONLY for `None` in. The distinction is load-bearing downstream and
    the first version of this function destroyed it: `if not inclusions` also
    catches the empty list, so "asked, and this document declares none" — the
    common case, since `Document.inclusions()` returns `[]` for every part
    without an insert — came back indistinguishable from "never asked". The
    all-False branch the consumers' comments are written against was then
    unreachable from the normal path.

    So: `None` in means "built without inclusion information", and every
    consumer must treat it as "behave exactly as before", because a path that
    does not thread inclusions through has not established that every element
    is soft and must not claim it. An empty sequence in means the question was
    asked and the answer is none, which is a fact, and it is returned as one.
    """
    if inclusions is None:
        return None
    points = np.asarray(points)
    if not inclusions:
        return np.zeros(len(points), dtype=bool)
    mask = np.zeros(len(points), dtype=bool)
    for inclusion in inclusions:
        mask |= inclusion.contains(points)
    return mask
