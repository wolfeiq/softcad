"""Stage 3 — strain where a soft part meets a rigid one.

`PRODUCT.md` lists "interface strain readout at every soft-rigid boundary under
actuation" and "delamination risk flagging at stress concentrations" under
Stage 3, and notes there is no prior art anywhere in that stage.

The reason it matters is already written down elsewhere in this project.
`library.gripper` attaches its fingers with `smooth_union` rather than a plain
union and says why: "a sharp re-entrant corner between a rigid palm and a
compliant finger is exactly where the part tears first, and it is also where a
mold would trap." That is the failure this module measures. A peak strain
reported over the whole part answers a different question -- it finds the
sharpest *geometry*, which is often nowhere near the stiffest *gradient*.

**Three things about this number are wrong in known directions, and all three
are reported rather than buried.**

*A linear tet cannot represent a strain discontinuity.* At a modulus jump the
true strain field is discontinuous -- the soft side stretches, the rigid side
does not -- and a single linear tet spanning that jump has one constant strain
across it. What it reports is a volume-weighted smear of both sides, which
under-states the soft side's peak. Refining helps only by making the smeared
elements smaller; it never removes the smearing, because every mesh has
elements on the boundary.

*The interface has a width this project chose, not one the design has.*
`MaterialField` blends materials by weight, so a "boundary" is a graded band
whose width comes from the blend function. A narrower blend concentrates the
same contrast into fewer elements and raises the reported strain. The band is
therefore a modelling parameter appearing as a result.

*Peak strain does not converge on Tier 1.* PROBLEMS.md C3 records 6.8% change at
resolution 12, reversing under refinement. Everything here inherits that, which
is why `magnitude_trustworthy` needs a second resolution before the number may
be quoted at all.

What survives all three is the **ranking and the location**: which interface in
a part is the worst one, and where it sits. That is what a design change acts
on, and it is what this is for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

#: Ratio of Young's modulus across one element above which it counts as
#: spanning an interface.
#:
#: Not a physical constant -- a threshold on a continuum. 3x is well past the
#: spread within any one material's own grading and well below the ~10^4 of PLA
#: against Ecoflex, so it catches a real material change without firing on a
#: gentle gradient. Parts whose whole point is a smooth stiffness ramp will
#: report most of their elements as interface, which is correct: for those the
#: interface *is* the part.
DEFAULT_CONTRAST = 3.0

#: Contrast above which linear tets are known to be badly wrong at the jump,
#: rather than merely approximate.
#:
#: At 100x the stiff side is effectively rigid, so essentially all the
#: displacement a spanning element sees belongs to its soft half while the
#: element reports one averaged strain. The smear is then not a correction, it
#: is most of the answer. PLA into Ecoflex is ~10^4 and sits far past this.
SEVERE_CONTRAST = 100.0


@dataclass
class InterfaceReport:
    """Strain at the elements spanning a stiffness change."""

    #: Indices of elements whose modulus ratio exceeds the contrast threshold.
    elements: np.ndarray
    #: Largest principal engineering strain at each of those elements.
    strains: np.ndarray
    #: Modulus ratio across each of those elements.
    contrasts: np.ndarray
    #: Rest-configuration centroids of those elements.
    centroids: np.ndarray
    #: Peak strain over the whole part, for comparison -- the number
    #: `strain_margin` reports.
    part_peak: float
    contrast_threshold: float
    #: Peak interface strain from the same part at a different mesh
    #: resolution, or nan. Without it the magnitude cannot be quoted, for the
    #: reason `StrainReport` gives: this is a single-element extremum.
    alternate_peak: float = float("nan")

    @property
    def found(self) -> bool:
        return bool(len(self.elements))

    @property
    def peak(self) -> float:
        """Worst strain at any interface element, or nan if there are none."""
        return float(self.strains.max()) if self.found else float("nan")

    @property
    def location(self) -> Optional[np.ndarray]:
        if not self.found:
            return None
        return self.centroids[int(np.argmax(self.strains))]

    @property
    def worst_contrast(self) -> float:
        return float(self.contrasts.max()) if self.found else float("nan")

    @property
    def severe(self) -> bool:
        """Whether any interface is stiff enough that a linear tet spanning it
        is badly wrong rather than approximate."""
        return bool(self.found and self.worst_contrast >= SEVERE_CONTRAST)

    @property
    def share_of_part_peak(self) -> float:
        """Interface peak over whole-part peak.

        The ranking this exists to produce. Near 1.0 the worst place in the
        part *is* an interface, which is the case Stage 3 is about. Well below
        1.0 the part's worst strain is somewhere else -- a sharp corner, a thin
        wall -- and the interface is not what will fail first.
        """
        if not self.found or not np.isfinite(self.part_peak) or self.part_peak <= 0:
            return float("nan")
        return float(self.peak / self.part_peak)

    @property
    def magnitude_trustworthy(self) -> bool:
        """Whether the peak may be quoted as a magnitude.

        Requires a second resolution, and requires the two to agree to better
        than 10%. Peak strain is a single-element extremum that PROBLEMS.md C3
        records failing to converge and *reversing* under refinement, so one
        mesh is never enough -- and at an interface it is worse, because the
        element is also smearing a discontinuity.
        """
        if not self.found or not np.isfinite(self.alternate_peak):
            return False
        peak = self.peak
        if peak <= 0:
            return False
        return bool(abs(peak - self.alternate_peak) / peak < 0.10)

    def __str__(self) -> str:
        if not self.found:
            return (f"no interface elements above {self.contrast_threshold:g}x "
                    "modulus contrast")
        return (
            f"{len(self.elements)} interface elements, worst contrast "
            f"{self.worst_contrast:.3g}x\n"
            f"  peak interface strain {self.peak:.4g} "
            f"({self.share_of_part_peak:.2f} of the part's own peak)\n"
            f"  trustworthy={self.magnitude_trustworthy}  severe={self.severe}"
        )


def interface_strain(vertices: np.ndarray, tets: np.ndarray,
                     positions: np.ndarray, material_field,
                     contrast_threshold: float = DEFAULT_CONTRAST,
                     alternate_peak: Optional[float] = None) -> InterfaceReport:
    """Strain at the elements that span a stiffness change.

    `material_field` is the part's `MaterialField`; the modulus is evaluated at
    each tet's own four vertices and the ratio across them is that element's
    contrast. Vertices rather than centroids deliberately: a centroid sits in
    the middle of the blend and reports one interpolated stiffness, which is
    exactly the value that hides the jump the element is spanning.
    """
    from .strain import strain_report

    vertices = np.asarray(vertices, dtype=float)
    tets = np.asarray(tets)
    if material_field is None:
        raise ValueError(
            "interface strain needs a material field: with one material there "
            "is no interface, and reporting every element as one would be a "
            "confident answer to a question the part does not pose."
        )
    if contrast_threshold <= 1.0:
        raise ValueError(
            f"contrast_threshold must exceed 1.0, got {contrast_threshold}. At "
            "1.0 every element spans an 'interface' including a uniform part, "
            "since a ratio is at least 1 by construction."
        )

    report = strain_report(vertices, tets, positions)

    modulus = np.asarray(material_field.youngs_modulus(vertices), dtype=float)
    per_tet = modulus[tets]                       # (n_tets, 4)
    low = np.maximum(per_tet.min(axis=1), 1e-30)
    contrasts = per_tet.max(axis=1) / low

    mask = contrasts >= contrast_threshold
    elements = np.flatnonzero(mask)

    return InterfaceReport(
        elements=elements,
        strains=report.per_element[mask],
        contrasts=contrasts[mask],
        centroids=report.centroids[mask],
        part_peak=float(report.peak),
        contrast_threshold=float(contrast_threshold),
        alternate_peak=(float("nan") if alternate_peak is None
                        else float(alternate_peak)),
    )
