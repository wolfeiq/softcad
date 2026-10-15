"""A warning that carries the number it measured, not only a sentence.

2.69 routed mesher warnings through the analyses and had to cap them at six,
because an analysis is not one solve. A parameter sweep is `2N` solves, and
each mesh warning quotes the value it measured — the grading check names the
concentration it saw — so `2N` solves produce `2N` *distinct* paragraphs that
differ in a decimal. De-duplication cannot collapse them, and twenty
near-identical blocks bury the result as effectively as saying nothing.

The cap made that readable. It did not make it good: the reader still saw
eight paragraphs where one sentence would do, and the eight were truncated to
six plus a count.

`MeshQualityWarning` is the fix. It is an ordinary `RuntimeWarning` — the
message text is unchanged, and anything catching `RuntimeWarning` or reading
`str(w.message)` keeps working — with two attributes attached:

* `kind`, a stable key naming *which* check fired, so repeats of the same
  check can be recognised across solves whose numbers differ;
* `value`, the number that check measured, so a group of them can report the
  range it spanned rather than one arbitrary member.

Deliberately not carried: which is the *worse* end. A grading concentration is
worse when low and an element count is worse when high, so a consumer that
ranked them would need a direction per kind and would get it wrong for the
next check added. Reporting the observed range needs no direction and cannot
be wrong.
"""

from __future__ import annotations

from typing import Optional


class MeshQualityWarning(RuntimeWarning):
    """A mesher or solver warning with its measured value attached.

    Subclasses `RuntimeWarning` rather than replacing it so that every
    existing `catch_warnings` filter, test and log line behaves exactly as it
    did. The structure is additive: a consumer that does not know about it
    sees the same sentence it always saw.
    """

    def __init__(self, message: str, *, kind: str, value: Optional[float] = None):
        super().__init__(message)
        if not kind:
            raise ValueError(
                "a MeshQualityWarning needs a `kind`; it is the key that lets "
                "repeats of one check be grouped across solves, and without it "
                "the warning is a plain string with extra machinery"
            )
        self.kind = kind
        self.value = value

    def __str__(self) -> str:  # the sentence is still the message
        return super().__str__()


#: Stable keys for the checks that currently carry structure. Named here
#: rather than spelled inline at each `warn` call so a typo cannot silently
#: create a second group for the same check — two spellings of "grading" would
#: read as two independent problems.
MESH_GRADING = "mesh_grading"
SLOW_SOLVE = "slow_solve"
QUALITY_RATIO_ENVELOPE = "quality_ratio_envelope"
ELEMENT_OVERSHOOT = "element_overshoot"
PART_UNDERRESOLVED = "part_underresolved"
CELL_ELONGATION = "cell_elongation"
CAVITY_COLLAPSED = "cavity_collapsed"
COMPONENT_REMOVAL = "component_removal"

KINDS = (
    MESH_GRADING,
    SLOW_SOLVE,
    QUALITY_RATIO_ENVELOPE,
    ELEMENT_OVERSHOOT,
    PART_UNDERRESOLVED,
    CELL_ELONGATION,
    CAVITY_COLLAPSED,
    COMPONENT_REMOVAL,
)


def warn(message: str, *, kind: str, value: Optional[float] = None,
         stacklevel: int = 3) -> None:
    """Raise a `MeshQualityWarning`, so call sites read like `warnings.warn`.

    `stacklevel` defaults to 3 rather than 2: this helper adds a frame, so 3
    here points at the same caller that `stacklevel=2` pointed at before. A
    warning that blames the wrong line is worse than one with no location,
    because the line it names looks innocent and gets edited.
    """
    import warnings as _warnings

    if kind not in KINDS:
        raise ValueError(
            f"unknown mesh-quality kind {kind!r}; expected one of "
            f"{', '.join(KINDS)}. The kind is the grouping key — an unlisted "
            "one would silently form a group of its own."
        )
    _warnings.warn(MeshQualityWarning(message, kind=kind, value=value),
                   stacklevel=stacklevel)
