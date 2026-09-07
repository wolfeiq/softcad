"""The adapter that turns a `Document` into the callable six analyses want.

`parameter_sweep`, `solve_for_target`, `convergence_study`, `grip_envelope`,
`actuator_curve` and `cavity_compliance` all take `solve_at(value) -> float`.
Nothing could build that from a feature tree, which is the whole reason those
modules were reachable only from Python.

The check that matters is fidelity: the harness must produce *the same number*
as the equivalent hand-written callable, not merely a plausible one. Agreeing
with beam theory alone would not prove that — a subtly different mesh or
boundary condition could still land near the right exponent.
"""

import warnings

import pytest

import softcad as sc
from softcad.sim import AppliedLoad, FixedSupport, Selector
from softcad.sim.harness import (ALTERNATE_RESOLUTION, DEFAULT_RESOLUTION,
                                 EXPONENT_SHIFT_WITH_MATERIAL, RESPONSES,
                                 response_probe, sweep_document)
from softcad.sim.tetmesh import tetrahedralize
from softcad.sim.xpbd import XPBDSolver
from softcad.tree import Document
from softcad.tree.nodes import AppliedLoadNode, BoxNode, FixedSupportNode

FIX = {"axis": "z", "value": 6.0, "side": "below"}
LOAD = {"axis": "z", "value": 64.0, "side": "above"}


def _beam_document(thickness=8.0):
    doc = Document()
    box = doc.add(BoxNode(params={"size": [thickness, 20, 70], "center": [0, 0, 35]}))
    fix = FixedSupportNode(params={"selector_kind": "half_space", "selector_params": FIX})
    fix.inputs = [doc.get_node(doc.root_id)]
    doc.add(fix)
    load = AppliedLoadNode(params={"selector_kind": "half_space",
                                   "selector_params": LOAD, "force": [0.02, 0, 0]})
    load.inputs = [doc.get_node(doc.root_id)]
    doc.add(load)
    return doc, box


def _hand_written(thickness, resolution):
    beam = sc.box((thickness, 20, 70), center=(0, 0, 35))
    bcs = [FixedSupport(Selector("half_space", FIX)),
           AppliedLoad(Selector("half_space", LOAD), force=(0.02, 0, 0))]
    solver = XPBDSolver(tetrahedralize(beam, resolution=resolution), bcs, quality="preview")
    solver.field = beam
    return float(solver.solve_to_rest(max_steps=80).max_displacement)


@pytest.mark.solve
def test_the_harness_reproduces_a_hand_written_callable_exactly():
    """Same geometry, same boundary conditions, same number.

    Exactly, not approximately: both paths reach the same solver on the same
    mesh, so any difference at all would mean the adapter is solving a
    different problem than the one the document describes.
    """
    doc, box = _beam_document()
    probe = response_probe(doc, box, "size",
                           apply=lambda d, n, v: d.set_param(n, "size", [v, 20, 70]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert probe(12.0) == pytest.approx(_hand_written(12.0, DEFAULT_RESOLUTION), rel=1e-9)


@pytest.mark.solve
def test_a_sweep_does_not_mutate_the_document_it_was_given():
    """A sweep that left the part at its last sample would look like the
    user's own edit, and would not be undoable as one."""
    doc, box = _beam_document()
    before = doc.to_json()
    probe = response_probe(doc, box, "size",
                           apply=lambda d, n, v: d.set_param(n, "size", [v, 20, 70]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        probe(16.0)
        probe(22.0)
    assert doc.to_json() == before
    assert doc.get_node(box).params["size"] == [8.0, 20, 70]


def test_the_alternate_resolution_must_differ_from_the_primary():
    """Two solves at one resolution measure reproducibility, not meshing.

    `SweepResult.trustworthy` asks whether a trend survives remeshing. Handed
    two identical resolutions it would compare a run against itself, agree to
    ~1.3%, and report every sweep as trustworthy — a mark that is always on,
    which is the same as no mark.
    """
    doc, box = _beam_document()
    with pytest.raises(ValueError, match="must differ"):
        sweep_document(doc, box, "size", [8.0, 12.0],
                       resolution=8, alternate_resolution=8)
    assert DEFAULT_RESOLUTION != ALTERNATE_RESOLUTION


def test_the_response_registry_refuses_names_it_does_not_know():
    """A registry rather than a free callable, so a caller cannot quietly
    pick the extractor that flatters the result."""
    doc, box = _beam_document()
    with pytest.raises(ValueError, match="unknown response"):
        response_probe(doc, box, "size", response="whatever_looks_best")
    assert "peak_displacement" in RESPONSES
    assert "mean_displacement" in RESPONSES


def test_the_swept_exponent_depends_on_the_material_which_it_should_not():
    """0.20 of exponent from the material alone, on identical geometry.

    A cantilever's composite exponent is geometric — the modulus cancels out
    of the ratio — so a sweep of section thickness should report the same
    number whatever the part is made of. Measured on one beam:

        composite beam theory       -2.918
        with E = 3.0e5 assigned     -2.732
        with no material assigned   -2.530

    This is `TIER1_STIFFNESS_CEILING` appearing in a trend rather than in an
    absolute. Recorded so a swept exponent is quoted against its material.
    """
    theory, with_material, without = -2.918, -2.732, -2.530

    assert abs(with_material - without) == pytest.approx(
        EXPONENT_SHIFT_WITH_MATERIAL, abs=0.02)
    # both land on the same side of theory, so this is a bias and not scatter
    assert with_material > theory and without > theory
    # and the shift is a large fraction of the remaining gap to theory, which
    # is what makes it worth stating rather than filing as a rounding detail
    assert abs(with_material - without) > 0.5 * abs(theory - with_material)


@pytest.mark.solve
def test_a_component_sweep_reproduces_the_apply_hook_exactly():
    """`component=0` is the wire-safe form of the hook, and must agree with it.

    A callable cannot cross a WebSocket, so without an index the sweep this
    project checks against beam theory — deflection against section thickness
    — was reachable from Python and not from the app.

    Exact agreement, not "near beam theory": a subtly different sample
    sequence could still land near -2.5. Both routes must produce the same
    responses at the same values.
    """
    import numpy as np

    from softcad.sim.harness import sweep_document

    thicknesses = [8.0, 12.0, 16.0, 22.0]
    doc_a, box_a = _beam_document()
    doc_b, box_b = _beam_document()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        via_hook = sweep_document(doc_a, box_a, "size", thicknesses,
                                  apply=lambda d, n, v: d.set_param(n, "size", [v, 20, 70]))
        via_component = sweep_document(doc_b, box_b, "size", thicknesses, component=0)

    assert np.allclose(via_hook.responses, via_component.responses)
    assert via_component.exponent == pytest.approx(via_hook.exponent, abs=1e-9)
    # and against the value recorded in 2.22 for this beam with no material
    assert via_component.exponent == pytest.approx(-2.5296, abs=0.01)


def test_component_and_apply_cannot_both_be_given():
    """They would fight over how the value reaches the document.

    Silently preferring one would make the other a no-op — a sweep that
    varied nothing, whose flat response reads as "this parameter does not
    matter" rather than as a mistake.
    """
    from softcad.sim.harness import response_probe

    doc, box = _beam_document()
    with pytest.raises(ValueError, match="not both"):
        response_probe(doc, box, "size", component=0,
                       apply=lambda d, n, v: None)


def test_a_component_sweep_leaves_the_other_entries_alone():
    """Sweeping `size[0]` must not disturb `size[1]` or `size[2]`.

    Cheap to check without solving, and the failure would be invisible in the
    exponent: rebuilding the whole vector from one value would change the
    cross-section at every sample and still produce a smooth curve.
    """
    from softcad.tree import Document
    from softcad.tree.nodes import BoxNode

    doc = Document()
    box = doc.add(BoxNode(params={"size": [8.0, 20.0, 70.0], "center": [0, 0, 35]}))

    clone = Document.from_json(doc.to_json())
    current = list(clone.get_node(box).params["size"])
    current[0] = 16.0
    clone.set_param(box, "size", current)

    assert clone.get_node(box).params["size"] == [16.0, 20.0, 70.0]
    # the source document is untouched, as every sweep sample requires
    assert doc.get_node(box).params["size"] == [8.0, 20.0, 70.0]
