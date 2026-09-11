"""A rigid insert the tool was told about, rather than one it inferred.

PRODUCT.md Stage 3's first bullet. The objection this feature has to answer is
that a rigid region is already expressible — `MaterialAssign` with a stiff
preset — so a "typed inclusion" is a label and not a capability.

**The objection is answered, and the answer survived four attempts to make
it unnecessary.** `ops.union` gives a point the material of whichever operand
has the smaller `phi`, which inside a buried insert is the BODY — so a
`MaterialAssign`-authored insert reads 68.9 kPa where PLA was written. #78
tried the opposite comparison to fix that and broke the overlap case that
ships (`graded_finger` read PLA/Ecoflex/PLA down its own axis); #84 reverted
it after measuring that no pointwise function of two distances can serve both.
So the undeclared spelling is still wrong for a contained insert, deliberately,
and `test_a_contained_insert_compiles_to_the_outer_material_and_that_is_accepted`
pins that as a price rather than an oversight.

What the declaration buys, none of which follows from a material assignment:

- The solver learns which elements are *deliberately* rigid, so Tier 1's
  stiffness ceiling is judged on the soft body rather than accusing the user
  of the insert they just placed.
- The mesh carries that as a channel, so anything downstream can ask.
- The mold will have somewhere to read an insert seat from, which
  `two_part_mold` — taking geometry alone — has no way to know today.

None of those follow from a material assignment, which is why the node is not
a `MaterialAssign` with a label on it.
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
    endcap or a PCB sits INSIDE the body.

    The undeclared spelling is wrong here and stays wrong: `union` hands the
    insert's interior to the body, flush or buried, because the body's `phi`
    is the smaller one throughout. That is #84's accepted cost, not a defect
    awaiting a fix — see the module docstring. Nothing in the repo's own parts
    exercises it, since no seed uses `BooleanNode` at all.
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

    def test_a_contained_insert_compiles_to_the_outer_material_and_that_is_accepted(self):
        """The cost #84 accepts, pinned so it is deliberate rather than lost.

        No pointwise rule can serve both overlap cases: this fixture's insert
        centre (pa=-5, pb=-4 — the beam's nearest face is y at 5mm) wants
        `pb > pa`, and `graded_finger` at z=3.5
        (pa=-0.50, pb=-3.50) wants `pb < pa`. Both are inside both operands.
        #78 spent three commits looking for the rule that does both before
        measuring that it cannot exist.

        So a `MaterialAssign`-authored insert buried in a body reads the
        BODY's modulus, 50000x under what was written. That is not a defect to
        be fixed here — it is the price of getting the overlap case right, and
        `RigidInclusion` is the path that resolves containment by declaring it
        rather than inferring it. #85 adds the warning for a user who reaches
        this without reading the docstring.

        This test exists so that price stays visible. If it starts failing,
        someone has reached for the impossible pointwise rule again.
        """
        field = _beam_with_insert(declared=False).compile()
        E = float(np.asarray(field.material.youngs_modulus(INSERT_CENTRE))[0])
        assert E == pytest.approx(6.89e4, rel=0.01), (
            f"expected the outer material at a contained insert, got {E:.4g} Pa")

        # and the declared path is unaffected, which is what makes the trade
        # acceptable rather than a plain loss
        declared = _beam_with_insert(declared=True).compile()
        E_declared = float(np.asarray(declared.material.youngs_modulus(INSERT_CENTRE))[0])
        assert E_declared == pytest.approx(3.5e9, rel=0.01)

    def test_k_zero_agrees_with_the_limit_of_smooth_union(self):
        """The discontinuity #79 was filed for, closed by construction.

        `1 - clip(0.5 + 0.5*(pb-pa)/k, 0, 1)` tends to deepest-inside as
        k -> 0+, so restoring that comparison makes `smooth_union(k=0)` — which
        routes to `union` — agree with `k=1e-6` instead of differing by 50000x.
        Not a special case: the two now agree because they are the same rule.

        Asserted at a contained insert's centre and NOT on a tie surface. At
        `graded_finger` z=2.0 the SDFs are exactly equal, where k=0 gives the
        first operand and every k>0 gives 0.5 blend weight, so the two differ
        there for a reason that has nothing to do with this.
        """
        from softcad.fields import ops, primitives
        from softcad.materials import field as material_field
        from softcad.materials.model import preset

        body = primitives.box((14.0, 10.0, 60.0), center=(0.0, 0.0, 30.0)).with_material(
            material_field.uniform(preset("ecoflex_00_30")))
        insert = primitives.box((8.0, 8.0, 8.0), center=(0.0, 0.0, 8.0)).with_material(
            material_field.uniform(preset("pla")))

        at_k0 = float(np.asarray(
            ops.smooth_union(body, insert, 0.0).material.youngs_modulus(INSERT_CENTRE))[0])
        at_tiny = float(np.asarray(
            ops.smooth_union(body, insert, 1e-6).material.youngs_modulus(INSERT_CENTRE))[0])
        assert at_k0 == pytest.approx(at_tiny, rel=1e-6), (
            f"k=0 gives {at_k0:.4g} Pa and k=1e-6 gives {at_tiny:.4g} Pa; the "
            "blend weight's limit is the k=0 rule, so they must agree")

    def test_the_material_along_graded_finger_is_monotone_at_every_k(self):
        """The live regression this task exists for.

        `987af3f` made `union` rank nearest surfaces inside an overlap, and on
        the seed's own axis those surfaces are the base's top face and the
        tip's bottom face — both interior to the union, neither on the part.
        The result read PLA, Ecoflex, PLA, PLA, Ecoflex down the finger: a
        50000x sandwich, reachable by dragging k to 0 on the M2 seed the
        README calls verified in-browser.

        Monotone is the right assertion rather than exact values: the seed
        grades rigid base into soft tip, so modulus must fall along +z and
        never climb, at any blend radius.
        """
        from softcad.api.seeds import graded_finger
        from softcad.fields import ops

        doc = graded_finger()
        base = doc.get_node(doc._order[1])
        tip = doc.get_node(doc._order[3])
        fa, fb = doc.compile(base.id), doc.compile(tip.id)

        # Premise, because the operands are selected by POSITION. Insert a node
        # into the seed and an index lands on a bare Box or SketchExtrude,
        # `_combined_material` passes the single surviving material through
        # unchanged, E is constant along z, np.diff is zero — and this test
        # reports green while testing nothing. Every other test in this file
        # pins its premise first; this one is the regression test for the live
        # defect and has the most to lose by not.
        assert fa.material is not None and fb.material is not None, (
            "premise: both union operands must carry a material, or this test "
            "is comparing one material against itself")

        zs = np.linspace(0.0, 5.0, 11)
        pts = np.column_stack([np.zeros_like(zs), np.zeros_like(zs), zs])
        for k in (0.0, 1e-6, 0.1, 0.5, 3.0, 10.0):
            joined = ops.union(fa, fb) if k == 0.0 else ops.smooth_union(fa, fb, k)
            E = np.asarray(joined.material.youngs_modulus(pts))
            # Premise: the probe must actually traverse the grade. Not "spans
            # both presets" — at k=10 the blend is wider than the part, so the
            # probe legitimately never reaches either pure material and the
            # span is 3.4x rather than 5e4. What must hold at every k is that
            # the base end is stiffer than the tip end; without it a constant
            # E would satisfy the monotonicity check below vacuously.
            assert E[0] / E[-1] > 2.0, (
                f"premise: at k={k} the probe does not traverse the grade "
                f"(base {E[0]:.4g} Pa, tip {E[-1]:.4g} Pa)")
            climbs = np.diff(E) > 1e-6
            assert not climbs.any(), (
                f"at k={k} the modulus climbs toward the soft tip at "
                f"z={zs[1:][climbs]}: {E}")

    def test_abutting_shapes_each_keep_their_own_material(self):
        """The regression nothing in this repo could catch.

        Measured during #78's triage: the tempting one-line fix — flipping
        union's comparison to `b(p) > a(p)` — hands a point that is inside
        `a` ALONE the material of `b`, inverting both sides of two shapes
        placed side by side. The whole suite passed under that rule exactly as
        it passed under the correct one, because no test anywhere asserted
        what a hard union of two *adjacent* materials should produce.

        So this is not a test of the fix. It is a test of the thing the fix
        could plausibly have broken, and it is the one that would have caught
        the wrong rule before it shipped.
        """
        from softcad.fields import ops, primitives
        from softcad.materials import field as material_field
        from softcad.materials.model import preset

        left = primitives.box((20.0, 20.0, 20.0), center=(-10.0, 0.0, 0.0)).with_material(
            material_field.uniform(preset("ecoflex_00_30")))
        right = primitives.box((20.0, 20.0, 20.0), center=(10.0, 0.0, 0.0)).with_material(
            material_field.uniform(preset("pla")))
        joined = ops.union(left, right)

        probes = np.array([[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        E = np.asarray(joined.material.youngs_modulus(probes))
        assert E[0] == pytest.approx(6.89e4, rel=0.01), (
            f"the left box is Ecoflex and must stay so, got {E[0]:.4g} Pa")
        assert E[1] == pytest.approx(3.5e9, rel=0.01), (
            f"the right box is PLA and must stay so, got {E[1]:.4g} Pa")

        flipped = ops.union(right, left)
        F = np.asarray(flipped.material.youngs_modulus(probes))
        assert F[0] == pytest.approx(E[0], rel=1e-6)
        assert F[1] == pytest.approx(E[1], rel=1e-6)

    def test_a_point_just_outside_a_surface_reads_that_surface_s_material(self):
        """The region the first version of this fix broke, and the tests that
        version shipped with could not see.

        Every probe in the two tests above is a strict interior point, so
        three rules that differ only on the boundary and outside were
        indistinguishable to them. Meanwhile the exterior is not a don't-care:
        `sim/interface.py` samples modulus per VERTEX, and a surface vertex
        lands AT phi == 0, which `inside = phi < 0` excludes. Returning the
        first operand's material there made 97.7% of the stiff half's surface
        vertices read soft, and `interface_strain` flag 4164 elements as
        spanning a stiffness change instead of 864.
        """
        from softcad.fields import ops, primitives
        from softcad.materials import field as material_field
        from softcad.materials.model import preset

        soft = primitives.box((20.0, 20.0, 20.0), center=(-10.0, 0.0, 0.0)).with_material(
            material_field.uniform(preset("ecoflex_00_30")))
        rigid = primitives.box((20.0, 20.0, 20.0), center=(10.0, 0.0, 0.0)).with_material(
            material_field.uniform(preset("pla")))
        joined = ops.union(soft, rigid)

        # Well clear of both, to pin the exterior region itself. The boundary
        # case that actually produced the regression is phi == 0 exactly, and
        # it is asserted separately below — no vertex lands 0.2mm out.
        outside_rigid = np.array([[20.2, 0.0, 0.0], [10.0, 10.2, 0.0]])
        outside_soft = np.array([[-20.2, 0.0, 0.0], [-10.0, -10.2, 0.0]])
        E_rigid = np.asarray(joined.material.youngs_modulus(outside_rigid))
        E_soft = np.asarray(joined.material.youngs_modulus(outside_soft))
        assert np.allclose(E_rigid, 3.5e9, rtol=0.01), (
            f"just outside the PLA box must read PLA, got {E_rigid}")
        assert np.allclose(E_soft, 6.89e4, rtol=0.01), (
            f"just outside the Ecoflex box must read Ecoflex, got {E_soft}")

    def test_a_point_exactly_on_a_surface_takes_that_surface_s_material(self):
        """The boundary case that actually caused the regression, which the
        first round of these tests missed by probing 0.2mm out.

        Measured: of 10092 marching-cubes vertices in the stiff half of the
        abutting pair at resolution 64, NONE has phi > 0 and 97.74% have
        phi == 0.0 exactly. So the failing population was never "just outside"
        — it was exactly on the surface, excluded by the strict `phi < 0`
        that defines "inside". A rule that is right for phi = +0.2 and wrong
        for phi = 0 would still corrupt every vertex-sampled analysis.
        """
        from softcad.fields import ops, primitives
        from softcad.materials import field as material_field
        from softcad.materials.model import preset

        soft = primitives.box((20.0, 20.0, 20.0), center=(-10.0, 0.0, 0.0)).with_material(
            material_field.uniform(preset("ecoflex_00_30")))
        rigid = primitives.box((20.0, 20.0, 20.0), center=(10.0, 0.0, 0.0)).with_material(
            material_field.uniform(preset("pla")))
        joined = ops.union(soft, rigid)

        on_rigid = np.array([[20.0, 0.0, 0.0], [10.0, 10.0, 0.0]])
        assert np.allclose(np.asarray(rigid(on_rigid)), 0.0, atol=1e-6), (
            "premise: these probes must be exactly on the PLA surface")
        E = np.asarray(joined.material.youngs_modulus(on_rigid))
        assert np.allclose(E, 3.5e9, rtol=0.01), (
            f"a vertex on the PLA surface must read PLA, got {E}")

    def test_a_coincident_face_is_a_real_tie_and_the_first_operand_wins(self):
        """Documents a limit rather than asserting a virtue.

        Where two surfaces are coincident the SDFs are exactly equal -- not
        equal-to-within-noise, exactly equal over a pyramid of one sixth the
        insert's volume -- so there is no geometric fact to settle the
        material and the rule falls through to the first operand. Swapping the
        inputs swings the modulus by 50000x.

        Asserted so the behaviour is known and so nobody goes looking for a
        float tolerance to widen, which an earlier version of union's
        docstring wrongly implied would help. `RigidInclusion` is the answer
        for a flush insert: it tests containment against the insert's own
        geometry instead of comparing two distances.
        """
        from softcad.fields import ops, primitives
        from softcad.materials import field as material_field
        from softcad.materials.model import preset

        beam = primitives.box((14.0, 10.0, 60.0), center=(0.0, 0.0, 30.0)).with_material(
            material_field.uniform(preset("ecoflex_00_30")))
        # x=+7 face coincident with the beam's
        insert = primitives.box((8.0, 8.0, 8.0), center=(3.0, 0.0, 8.0)).with_material(
            material_field.uniform(preset("pla")))
        tied = np.array([[6.0, 0.0, 8.0]])

        phi_beam = float(np.asarray(beam(tied))[0])
        phi_insert = float(np.asarray(insert(tied))[0])
        assert phi_beam == phi_insert, (
            f"premise: this probe must be an exact tie, got {phi_beam} vs {phi_insert}")

        first_wins = float(np.asarray(ops.union(beam, insert).material.youngs_modulus(tied))[0])
        flipped = float(np.asarray(ops.union(insert, beam).material.youngs_modulus(tied))[0])
        assert first_wins == pytest.approx(6.89e4, rel=0.01)
        assert flipped == pytest.approx(3.5e9, rel=0.01)

    def test_rigid_inclusion_resolves_the_flush_case_union_cannot(self):
        """Two docstrings offer `RigidInclusion` as the answer for a flush
        insert. Nothing asserted it until now.

        `union` gives the whole insert the body's material, so "how much of it
        is soft" is not the interesting quantity any more — all of it is. The
        exactly-tied pyramid under a coincident face is a sixth of the volume
        and is now only where the TIE is, not where the loss is. What this
        pins is that the declared path is unaffected by either.
        """
        beam = BoxNode(name="Beam", params={"size": [14.0, 10.0, 60.0],
                                            "center": [0.0, 0.0, 30.0]})
        doc = Document()
        b = doc.add(beam, set_root=False)
        soft = doc.add(MaterialAssignNode(name="Soft", params={"preset": "ecoflex_00_30"},
                                          inputs=[doc.get_node(b)]), set_root=False)
        # x=+7 face coincident with the beam's
        ins = doc.add(BoxNode(name="Insert", params={"size": [8.0, 8.0, 8.0],
                                                     "center": [3.0, 0.0, 8.0]}), set_root=False)
        doc.add(RigidInclusionNode(name="Flush", params={"preset": "pla", "kind": "endcap"},
                                   inputs=[doc.get_node(soft), doc.get_node(ins)]))

        rng = np.random.default_rng(0)
        pts = np.column_stack([
            rng.uniform(-1.0, 7.0, 4000), rng.uniform(-4.0, 4.0, 4000),
            rng.uniform(4.0, 12.0, 4000)])
        E = np.asarray(doc.compile().material.youngs_modulus(pts))
        soft_fraction = float(np.mean(E < 1.0e6))
        assert soft_fraction == 0.0, (
            f"a declared flush insert must be rigid throughout, {soft_fraction:.4f} soft")

    def test_the_material_of_an_overlap_does_not_depend_on_operand_order(self):
        """Commutativity has to be asserted where the rule actually differs.

        The obvious place to test it is the abutting pair above, and that is
        useless: every candidate rule — including the order-dependent
        one-liner `b(p) < 0` — is commutative when the shapes do not overlap,
        because each point is inside exactly one operand. Measured: the
        one-liner passes every assertion in the abutting test, in both orders.

        Order-dependence only shows where a point is inside BOTH. Under
        `b(p) < 0` the second operand wins the whole overlap, so swapping a
        Boolean node's two inputs changes the insert's modulus by 50000x with
        the geometry unchanged. That is the rule this asserts against, and the
        reason `union` settles the overlap by geometry instead.
        """
        from softcad.fields import ops, primitives
        from softcad.materials import field as material_field
        from softcad.materials.model import preset

        body = primitives.box((40.0, 40.0, 40.0), center=(0.0, 0.0, 0.0)).with_material(
            material_field.uniform(preset("ecoflex_00_30")))
        insert = primitives.box((6.0, 6.0, 6.0), center=(0.0, 0.0, 0.0)).with_material(
            material_field.uniform(preset("pla")))
        centre = np.array([[0.0, 0.0, 0.0]])

        forward = float(np.asarray(ops.union(body, insert).material.youngs_modulus(centre))[0])
        reverse = float(np.asarray(ops.union(insert, body).material.youngs_modulus(centre))[0])
        assert reverse == pytest.approx(forward, rel=1e-6), (
            f"union's geometry is commutative and its material must be too: "
            f"{forward:.4g} Pa one way, {reverse:.4g} Pa the other")
        # WHICH material this is belongs to the test above, not here: since #84
        # the deepest operand wins an overlap, so a contained insert reads the
        # body. What this pins is that the answer does not depend on which
        # input the user happened to connect first — `b(p) < 0` would give the
        # insert one way round and the body the other, for identical geometry.
        assert forward == pytest.approx(6.89e4, rel=0.01)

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
