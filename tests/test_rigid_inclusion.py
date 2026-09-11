"""A rigid insert the tool was told about, rather than one it inferred.

PRODUCT.md Stage 3's first bullet. The objection this feature has to answer is
that a rigid region is already expressible — `MaterialAssign` with a stiff
preset — so a "typed inclusion" is a label and not a capability.

It is not a label, and the measurement that settles it is
`test_the_old_spelling_loses_a_nested_insert_entirely` below: authored the
existing way, a rigid insert *buried inside* a soft body comes out of the
compile at the SOFT modulus. `ops.union` merges materials by "whichever
operand's surface is closer", and for a point inside a small insert deep in a
large body that is the body. So the insert is not stiff, is not rigid, and
contributes nothing to the solve — 68.9 kPa where the user wrote PLA.

The declaration fixes that because it is not a proximity rule. It is a
containment test against the insert's own geometry, which is the shape the
user placed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from fastapi.testclient import TestClient

from softcad.api.app import app
from softcad.sim.inclusion import INCLUSION_KINDS, RigidInclusion, inclusion_mask
from softcad.sim.tetmesh import tetrahedralize
from softcad.sim.xpbd import XPBDSolver
from softcad.tree.document import Document
from softcad.tree.nodes import (AppliedLoadNode, BooleanNode, BoxNode,
                                FixedSupportNode, MaterialAssignNode,
                                RigidInclusionNode)



def _fresh_store(tmp_path, monkeypatch):
    """Local rather than imported from `test_api`: `tests/` is not a package,
    so a relative import fails at collection and an absolute one depends on
    pytest's sys.path insertion. Six lines is cheaper than either."""
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr("softcad.api.routes.store", fresh)
    monkeypatch.setattr("softcad.api.ws.store", fresh)
    return fresh


def _beam_with_insert(declared: bool, doc: Document = None) -> Document:
    """A soft cantilever with an 8mm cube buried near its base.

    Buried, not surface-mounted, and that is the case the feature is for: an
    endcap or a PCB sits INSIDE the body. A surface-flush insert happens to
    work under the old spelling, which is why the gap went unnoticed — the
    seed part's rigid base is flush.
    """
    doc = doc or Document()
    beam = doc.add(BoxNode(name="Beam", params={"size": [14.0, 10.0, 60.0],
                                                "center": [0.0, 0.0, 30.0]}), set_root=False)
    soft = doc.add(MaterialAssignNode(name="Soft", params={"preset": "ecoflex_00_30"},
                                      inputs=[doc.get_node(beam)]), set_root=False)
    insert = doc.add(BoxNode(name="Insert", params={"size": [8.0, 8.0, 8.0],
                                                    "center": [0.0, 0.0, 8.0]}), set_root=False)
    if declared:
        top = doc.add(RigidInclusionNode(name="Mount",
                                         params={"preset": "pla", "kind": "endcap"},
                                         inputs=[doc.get_node(soft), doc.get_node(insert)]),
                      set_root=False)
    else:
        rigid = doc.add(MaterialAssignNode(name="Rigid", params={"preset": "pla"},
                                           inputs=[doc.get_node(insert)]), set_root=False)
        top = doc.add(BooleanNode(name="Join", params={"op": "union"},
                                  inputs=[doc.get_node(soft), doc.get_node(rigid)]), set_root=False)
    held = doc.add(FixedSupportNode(
        name="Base",
        params={"selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 4.0, "side": "below"}},
        inputs=[doc.get_node(top)]), set_root=False)
    doc.add(AppliedLoadNode(
        name="Tip",
        params={"selector_kind": "half_space",
                "selector_params": {"axis": "z", "value": 54.0, "side": "above"},
                "force": [0.02, 0.0, 0.0]},
        inputs=[doc.get_node(held)]))
    return doc


#: Dead centre of the buried insert.
INSERT_CENTRE = np.array([[0.0, 0.0, 8.0]])


class TestTheDeclarationIsNotALabel:

    def test_the_old_spelling_loses_a_nested_insert_entirely(self):
        """The measurement the whole feature rests on.

        `MaterialAssign(pla)` on a buried insert, unioned into the body, is
        reported by the compiled field as Ecoflex. Not approximately, not
        blended — the full soft modulus, 50000x under what was authored.
        """
        field = _beam_with_insert(declared=False).compile()
        E = float(np.asarray(field.material.youngs_modulus(INSERT_CENTRE))[0])
        assert E == pytest.approx(6.89e4, rel=0.01), (
            "premise of this feature: the old spelling silently returns the "
            f"soft modulus inside a nested insert, got {E:.4g} Pa")

    def test_a_declared_inclusion_keeps_the_modulus_it_was_given(self):
        field = _beam_with_insert(declared=True).compile()
        E = float(np.asarray(field.material.youngs_modulus(INSERT_CENTRE))[0])
        assert E == pytest.approx(3.5e9, rel=0.01), (
            f"the declared insert should be PLA, got {E:.4g} Pa")

    def test_the_body_around_it_is_still_soft(self):
        """The other half — a declaration that made the whole part rigid
        would pass the test above and be useless."""
        field = _beam_with_insert(declared=True).compile()
        outside = np.array([[0.0, 0.0, 45.0]])
        E = float(np.asarray(field.material.youngs_modulus(outside))[0])
        assert E == pytest.approx(6.89e4, rel=0.01)


class TestTheMeshCarriesTheDeclaration:

    def test_the_mask_marks_the_insert_and_nothing_else(self):
        doc = _beam_with_insert(declared=True)
        mesh = tetrahedralize(doc.compile(), resolution=6, inclusions=doc.inclusions())
        assert mesh.inclusion is not None
        assert mesh.inclusion.dtype == bool
        assert len(mesh.inclusion) == mesh.n_tets
        marked = int(mesh.inclusion.sum())
        assert 0 < marked < mesh.n_tets, (
            f"{marked} of {mesh.n_tets} marked — an insert is part of the body, "
            "not all of it and not none of it")
        # every marked element must actually be stiff, which ties the mask to
        # the material rather than letting it drift into a decorative flag
        assert mesh.youngs_modulus[mesh.inclusion].min() > 1.0e6
        assert mesh.youngs_modulus[~mesh.inclusion].max() < 1.0e6

    def test_a_mesh_built_without_inclusions_says_None_not_all_False(self):
        """`None` and an all-False mask are different claims. A path that does
        not thread inclusions through has not established that every element
        is soft, and must not assert it."""
        doc = _beam_with_insert(declared=True)
        mesh = tetrahedralize(doc.compile(), resolution=6)
        assert mesh.inclusion is None

    def test_never_asked_and_none_declared_are_different_answers(self):
        """The distinction the module is built around, asserted rather than
        described. The first version of `inclusion_mask` collapsed them --
        `if not inclusions` catches the empty list too -- so the all-False
        branch every consumer's comment is written against was unreachable
        from the normal path, `Document.inclusions()` returning `[]` for any
        part without an insert."""
        points = np.zeros((4, 3))
        assert inclusion_mask(None, points) is None, "never asked"
        answered = inclusion_mask([], points)
        assert answered is not None, "asked, and the answer is none"
        assert answered.dtype == bool and not answered.any()

    def test_the_document_scopes_inclusions_to_the_active_branch(self):
        """Same rule as boundary conditions: rolling the tree back to a
        feature placed before the insert must not carry the insert."""
        doc = _beam_with_insert(declared=True)
        assert len(doc.inclusions()) == 1
        beam_id = doc._order[0]
        assert doc.inclusions(beam_id) == []

    def test_the_declaration_carries_its_kind_and_preset(self):
        doc = _beam_with_insert(declared=True)
        (declared,) = doc.inclusions()
        assert isinstance(declared, RigidInclusion)
        assert declared.kind == "endcap"
        assert declared.preset == "pla"
        assert declared.kind in INCLUSION_KINDS

    def test_an_unknown_kind_is_refused(self):
        doc = Document()
        box = doc.add(BoxNode(name="B", params={"size": [10.0, 10.0, 10.0]}), set_root=False)
        ins = doc.add(BoxNode(name="I", params={"size": [2.0, 2.0, 2.0]}), set_root=False)
        doc.add(RigidInclusionNode(name="X", params={"preset": "pla", "kind": "flange"},
                                   inputs=[doc.get_node(box), doc.get_node(ins)]))
        with pytest.raises(ValueError, match="unknown inclusion kind"):
            doc.compile()


class TestTheSolverStopsAccusingTheUser:
    """A node whose whole meaning is "this region is deliberately rigid"
    cannot ship while the first thing the solver does afterwards is report
    that rigidity as a mistake."""

    def _ceiling_warnings(self, mesh) -> list:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            XPBDSolver(mesh, [], quality="preview")
        return [str(w.message) for w in caught if "ceiling" in str(w.message)]

    def test_a_declared_insert_does_not_trip_the_stiffness_ceiling(self):
        doc = _beam_with_insert(declared=True)
        mesh = tetrahedralize(doc.compile(), resolution=6, inclusions=doc.inclusions())
        assert self._ceiling_warnings(mesh) == []

    def test_without_the_declaration_the_same_mesh_does_trip_it(self):
        """The half that makes the test above mean something: the exclusion is
        what silences it, not the part being innocent."""
        doc = _beam_with_insert(declared=True)
        blind = tetrahedralize(doc.compile(), resolution=6)   # no inclusions threaded
        found = self._ceiling_warnings(blind)
        assert len(found) == 1, "the unaware mesh must still warn"
        assert "3500.0 MPa" in found[0]

    def test_a_part_that_is_all_inclusion_still_warns(self):
        """The case that had no test, and the regression it let through.

        Narrowing the ceiling check to the soft elements makes `soft` EMPTY
        when every element is inside an inclusion, and `max` of nothing was
        taken as 0.0 — on the safe side of the threshold, so the check stopped
        firing on the stiffest part it will ever see. Reachable without any
        degenerate geometry: an overmolded rigid core whose soft skin is
        thinner than one grid cell masks 100% of elements at every resolution.

        Measured on the mesh below before the fallback: Tier 1 returned
        0.7624 mm with `converged=True` against a closed form of 0.000146 mm
        for the all-PLA beam — 5200x too much, and not one warning. The
        sentinel for "nothing to judge" must never be a value that passes.
        """
        doc = Document()
        body = doc.add(BoxNode(name="Body", params={"size": [14.0, 10.0, 60.0],
                                                    "center": [0.0, 0.0, 30.0]}), set_root=False)
        skin = doc.add(MaterialAssignNode(name="Skin", params={"preset": "ecoflex_00_30"},
                                          inputs=[doc.get_node(body)]), set_root=False)
        # 0.5mm of skin all round: under one cell at every solve resolution
        core = doc.add(BoxNode(name="Core", params={"size": [13.0, 9.0, 59.0],
                                                    "center": [0.0, 0.0, 30.0]}), set_root=False)
        doc.add(RigidInclusionNode(name="Core", params={"preset": "pla", "kind": "stiffener"},
                                   inputs=[doc.get_node(skin), doc.get_node(core)]))
        mesh = tetrahedralize(doc.compile(), resolution=6, inclusions=doc.inclusions())

        assert mesh.inclusion is not None
        assert mesh.inclusion.all(), (
            "premise: this part must mask every element, or the test is not "
            "exercising the empty-soft case")
        found = self._ceiling_warnings(mesh)
        assert len(found) == 1, (
            "a part made entirely of declared rigid material is the LAST thing "
            "Tier 1 should solve quietly")
        assert "3500.0 MPa" in found[0], found[0]

    def test_soft_material_past_the_ceiling_still_warns_with_inclusions_present(self):
        """Narrowing the population must not disable the check. A soft body
        genuinely too stiff for Tier 1 is still the thing this warns about."""
        doc = Document()
        beam = doc.add(BoxNode(name="Beam", params={"size": [14.0, 10.0, 60.0],
                                                    "center": [0.0, 0.0, 30.0]}), set_root=False)
        stiff = doc.add(MaterialAssignNode(name="Stiff", params={"preset": "tpu_95a"},
                                           inputs=[doc.get_node(beam)]), set_root=False)
        insert = doc.add(BoxNode(name="Insert", params={"size": [8.0, 8.0, 8.0],
                                                        "center": [0.0, 0.0, 8.0]}), set_root=False)
        doc.add(RigidInclusionNode(name="Mount", params={"preset": "pla", "kind": "endcap"},
                                   inputs=[doc.get_node(stiff), doc.get_node(insert)]))
        mesh = tetrahedralize(doc.compile(), resolution=6, inclusions=doc.inclusions())
        found = self._ceiling_warnings(mesh)
        assert len(found) == 1, "tpu_95a at 26 MPa is the soft body and is over the ceiling"
        assert "26.0 MPa" in found[0], found[0]
        assert "declared rigid inclusions are excluded" in found[0]


class TestItReachesTheApp:
    """#1 and #2 were both rewritten for landing at the Python layer, so the
    wire is the assertion that matters."""

    def test_a_rigid_inclusion_can_be_placed_over_the_websocket(self, tmp_path, monkeypatch):
        _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        # no `seed`: an empty document, so the only nodes in the tree are the
        # four this test places, and `nodes[-1]` is unambiguous
        project = client.post("/projects", json={"name": "insert"}).json()

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()   # document
            ws.receive_json()   # mesh

            def add(node_type, params, inputs=()):
                ws.send_json({"type": "add_node", "node_type": node_type,
                              "params": params, "input_ids": list(inputs)})
                doc = ws.receive_json()
                assert doc["type"] == "document", doc
                ws.receive_json()   # mesh
                return doc

            doc = add("Box", {"size": [14.0, 10.0, 60.0], "center": [0.0, 0.0, 30.0]})
            beam = doc["nodes"][-1]["id"]
            doc = add("MaterialAssign", {"preset": "ecoflex_00_30"}, [beam])
            soft = doc["nodes"][-1]["id"]
            doc = add("Box", {"size": [8.0, 8.0, 8.0], "center": [0.0, 0.0, 8.0]})
            insert = doc["nodes"][-1]["id"]
            doc = add("RigidInclusion", {"preset": "pla", "kind": "endcap"}, [soft, insert])

        placed = doc["nodes"][-1]
        assert placed["type"] == "RigidInclusion"
        assert placed["params"]["kind"] == "endcap"
        assert placed["params"]["preset"] == "pla"
        assert len(placed["inputs"]) == 2

    def test_the_frontend_can_place_and_edit_one(self):
        """The node type has to exist in both registries or the button adds a
        node the panel cannot edit. Checked against the source because the
        frontend has no component test runner — same pattern as
        `test_sweep_ui.py`."""
        from pathlib import Path
        frontend = Path(__file__).resolve().parents[1] / "frontend" / "src"
        panel = (frontend / "components" / "ParamPanel.tsx").read_text(encoding="utf-8")
        toolbar = (frontend / "components" / "Toolbar.tsx").read_text(encoding="utf-8")
        assert "RigidInclusion: RigidInclusionParams," in panel, (
            "the param panel has no editor for the node the toolbar can place")
        assert "addNode('RigidInclusion'" in toolbar, (
            "nothing in the app can place a RigidInclusion")
        for kind in INCLUSION_KINDS:
            assert f"'{kind}'" in panel, f"the editor cannot select {kind}"
