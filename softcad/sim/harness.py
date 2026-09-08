"""Build a `solve_at(value)` callable from a `Document`.

Six analyses in this package take a *callable*, not a document —
`parameter_sweep`, `solve_for_target`, `convergence_study`, `grip_envelope`,
`actuator_curve`, `cavity_compliance`. Nothing could build that callable from
a feature tree, which is the whole reason those modules were reachable only
from Python. This is the adapter: clone, set a parameter, compile, collect the
boundary conditions, solve, extract one named scalar.

The clone is what makes it safe to call repeatedly.
`Document.from_json(doc.to_json())` is a lossless deep copy — the project
store already relies on that for undo — so a sweep never touches the document
the user is editing. A sweep that mutated its input would leave the part at
whatever value the last sample happened to use, which looks like the user's
own edit and is not undoable as one.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np

from ..tree.document import Document
from .sweep import SweepResult, parameter_sweep
from .tetmesh import tetrahedralize
from .xpbd import XPBDSolver

#: Resolution the primary sweep solves at, and the *different* one its
#: alternate-resolution trace uses.
#:
#: They must differ. A second solve at the same resolution measures run-to-run
#: reproducibility (~1.3% here) rather than discretisation, so the gap between
#: the traces would collapse to noise and every sweep would report
#: `trustworthy=True` regardless of whether its trend survives remeshing.
#: `_require_distinct_resolutions` refuses that rather than producing a
#: confident answer.
DEFAULT_RESOLUTION = 8

#: The second mesh a sweep solves on, used only to measure how far the answer
#: moves with discretisation. **20, not 10**, and the gap is the whole point.
#:
#: A sweep reports a log-log slope and `SweepResult.exponent_shift` is the
#: disagreement between the two meshes' slopes — the only thing standing
#: between a reported exponent and an unexamined one. Two resolutions close
#: together agree with each other while both are wrong, so a narrow pair makes
#: that diagnostic under-report.
#:
#: Measured on a 60 x 10 x t cantilever, t = 6..12, against the composite
#: bending+shear expectation of about -2.9. The exponent at resolution 8 is
#: -2.347, which is **19.1%** from it:
#:
#:      pair      shift   bounds the 19.1% error?   sweep cost
#:      8 / 10     7.2%   no                          688 s  (1.00x)
#:      8 / 12    12.0%   no                          814 s  (1.18x)
#:      8 / 16    17.2%   no                          964 s  (1.40x)
#:      8 / 20    21.3%   **yes**                     979 s  (1.42x)
#:
#: Only the widest pair produces a shift that actually brackets the error it
#: is meant to detect, and it costs 1.42x — the primary solves are unchanged,
#: and resolution 20 turned out barely slower than 16 (161.7s against 158.1s
#: for 25% more elements).
#:
#: **This changes what the application reports.** At 8 / 10 the default sweep
#: read `trustworthy`; at 8 / 20 its 21.3% shift exceeds
#: `EXPONENT_RESOLVED_SHIFT` and the exponent is marked unverified. That is
#: the correct outcome — the number *is* 19% from closed form — and it is the
#: project's stated preference: reject a measurement rather than certify a
#: wrong one.
#:
#: Raising `DEFAULT_RESOLUTION` instead would improve the answer (resolution
#: 12 sits 9.3% from theory) but not the diagnostic: the 12 / 20 shift is 8.3%
#: against a 9.3% error, still under-reporting, at 1.64x. That is a separate
#: change, and it moves every number the application has ever reported.
ALTERNATE_RESOLUTION = 20

#: How far a geometry sweep's exponent moves when only the *material* changes.
#:
#: It should not move at all. A cantilever's deflection goes as `t^-3` in
#: bending and `t^-1` in shear; the composite exponent is a property of the
#: geometry and the load, not of the modulus, which cancels out of the ratio.
#:
#: Measured on one beam (L=64, t=8..22, identical boundary conditions), the
#: same sweep run twice:
#:
#:      composite beam theory        -2.918
#:      with E = 3.0e5 assigned      -2.732
#:      with no material assigned    -2.530
#:
#: **0.20 of exponent, from the material alone.** That is
#: `TIER1_STIFFNESS_CEILING` showing up in a *trend* rather than in an
#: absolute number: XPBD's compliance is `alpha/dt^2`, so agreement with
#: linear theory degrades as stiffness rises, and a sweep that changes the
#: section thickness changes the effective stiffness at every sample.
#:
#: The practical consequence, which is why this is a constant and not a
#: comment: **quote a swept exponent against the material it was measured
#: on.** Two sweeps of the same geometry in different silicones are not
#: directly comparable at this magnitude, and the difference is roughly the
#: size of the gap to theory.
EXPONENT_SHIFT_WITH_MATERIAL = 0.20

#: Scalars a sweep can watch, by name.
#:
#: A registry rather than a free callable because the UI needs a vocabulary
#: for "which number", and because a caller choosing its own extractor can
#: quietly pick the flattering one. Each takes `(mesh, result)`.
#:
#: `peak_displacement` is the single largest node displacement. It is the
#: least trustworthy of these per-node — Tier 1's pressure scatter runs larger
#: than its own mean — so it is here because it is what beam theory predicts
#: for a tip-loaded cantilever, not because a single node is reliable in
#: general. `mean_displacement` averages over every node and is steadier.
RESPONSES: Dict[str, Callable[[object, object], float]] = {
    "peak_displacement": lambda mesh, r: float(r.max_displacement),
    "mean_displacement": lambda mesh, r: float(
        np.linalg.norm(np.asarray(r.displacement), axis=1).mean()
    ),
    "peak_displacement_x": lambda mesh, r: float(
        np.abs(np.asarray(r.displacement)[:, 0]).max()
    ),
    "peak_displacement_y": lambda mesh, r: float(
        np.abs(np.asarray(r.displacement)[:, 1]).max()
    ),
    "peak_displacement_z": lambda mesh, r: float(
        np.abs(np.asarray(r.displacement)[:, 2]).max()
    ),
}


def _require_distinct_resolutions(resolution: int, alternate: int) -> None:
    if resolution == alternate:
        raise ValueError(
            f"the alternate resolution must differ from the primary one (both "
            f"{resolution}). A second solve at the same resolution measures "
            "run-to-run reproducibility, not discretisation, so the two traces "
            "would agree by construction and every sweep would report "
            "trustworthy=True whether or not its trend survives remeshing."
        )


def response_probe(
    document: Document,
    node_id: str,
    parameter: str,
    response: str = "peak_displacement",
    *,
    resolution: int = DEFAULT_RESOLUTION,
    quality: str = "preview",
    max_steps: int = 80,
    component: Optional[int] = None,
    apply: Optional[Callable[[Document, str, float], None]] = None,
) -> Callable[[float], float]:
    """`solve_at(value) -> scalar`, built from a feature tree.

    `component` sweeps one entry of a vector parameter — `size` on a `Box` is
    a 3-vector, and section thickness is `size[0]`. It exists because the
    hook below cannot cross a wire: a UI can send an integer, not a callable,
    and without it the single most useful sweep in this project (deflection
    against section thickness, the one checked against beam theory) was
    reachable from Python and not from the app.

    `apply` still overrides everything, for the cases an index cannot express.
    """
    if component is not None and apply is not None:
        raise ValueError("pass component or apply, not both — they would fight "
                         "over how the value reaches the document")
    if response not in RESPONSES:
        raise ValueError(
            f"unknown response {response!r}; choose one of {sorted(RESPONSES)}"
        )
    extract = RESPONSES[response]
    source = document.to_json()

    def solve_at(value: float) -> float:
        # Fresh clone per sample: the caller's document is never touched, and
        # neither is the previous sample's, so a sweep cannot accumulate.
        doc = Document.from_json(source)
        if apply is not None:
            apply(doc, node_id, float(value))
        elif component is not None:
            current = list(doc.get_node(node_id).params[parameter])
            current[component] = float(value)
            doc.set_param(node_id, parameter, current)
        else:
            doc.set_param(node_id, parameter, float(value))

        field = doc.compile()
        mesh = tetrahedralize(field, resolution=resolution)
        solver = XPBDSolver(mesh, doc.boundary_conditions(), quality=quality)
        solver.field = field
        return extract(mesh, solver.solve_to_rest(max_steps=max_steps))

    return solve_at


def sweep_cell_elongations(
    document,
    node_id: str,
    parameter: str,
    values,
    *,
    resolution: int = DEFAULT_RESOLUTION,
    component: Optional[int] = None,
    apply: Optional[Callable[[Document, str, float], None]] = None,
):
    """Cell elongation at each swept value, meshing but not solving.

    Exists because a sweep's error is only cancelled by the log-log fit if it
    is **constant across the sweep**, and cell elongation is not: changing a
    thickness changes the part's proportions, so at fixed `resolution` the
    cells stretch differently at each sample. Measured on a 60 x 10 x t box
    over t = 6, 8, 10, 12:

        resolution 12:  3.35, 2.50, 2.00, 2.00   exponent -2.629
        resolution  5:  8.03, 6.01, 4.80, 4.80   exponent -1.941

    A meshing pass is cheap next to the sweep it describes — the sweep has
    already solved twice per sample.

    Applies the value exactly as `response_probe` does, by cloning the
    document; a second implementation of that would be free to drift from the
    one that produced the numbers.
    """
    from .tetmesh import cell_elongation

    source = document.to_json()
    out = []
    for value in values:
        doc = Document.from_json(source)
        if apply is not None:
            apply(doc, node_id, float(value))
        elif component is not None:
            current = list(doc.get_node(node_id).params[parameter])
            current[component] = float(value)
            doc.set_param(node_id, parameter, current)
        else:
            doc.set_param(node_id, parameter, float(value))
        mesh = tetrahedralize(doc.compile(), resolution=resolution)
        out.append(cell_elongation(mesh.vertices))
    return out


def sweep_document(
    document: Document,
    node_id: str,
    parameter: str,
    values: Sequence[float],
    response: str = "peak_displacement",
    *,
    resolution: int = DEFAULT_RESOLUTION,
    alternate_resolution: int = ALTERNATE_RESOLUTION,
    quality: str = "preview",
    max_steps: int = 80,
    component: Optional[int] = None,
    apply: Optional[Callable[[Document, str, float], None]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> SweepResult:
    """Sweep a feature-tree parameter, with the second resolution **on**.

    `parameter_sweep` reports `trustworthy=False` whenever no alternate solve
    is supplied, and rightly so — a geometry sweep remeshes at every point, so
    without a second resolution there is no way to tell a design trend from a
    meshing trend. Making that opt-in would mean every result in the UI reads
    NOT CHECKED, and a mark that is always on is a mark nobody reads. It costs
    2N solves instead of N, which is the price of the answer meaning anything.
    """
    _require_distinct_resolutions(resolution, alternate_resolution)
    common = dict(response=response, quality=quality, max_steps=max_steps,
                  component=component, apply=apply)
    return parameter_sweep(
        response_probe(document, node_id, parameter, resolution=resolution, **common),
        values,
        parameter=parameter,
        alternate_solve=response_probe(
            document, node_id, parameter, resolution=alternate_resolution, **common
        ),
        on_progress=on_progress,
    )
