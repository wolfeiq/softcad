"""Per-element material fraction sensitivity: dJ/d(fraction) on a retained solve.

Slice 1 of the density-on-a-fixed-grid decision of 2026-09-13. The question it
answers is "where should material be", which is not the question
`PROBLEMS.md` D1 asks — a feature-tree parameter has no gradient at this tier,
because the mesh is regenerated from the SDF rather than morphed, so nothing
relates the parameter to where the nodes went. Measured on a shelled box, a
0.1% and a 1% wall change left both mesh counts untouched while a 10% change
moved the element count: the discretisation moves in steps, not smoothly. This
answers a different question honestly instead.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize as opt

import softcad as sc
from softcad.materials.model import Material
from softcad.materials import field as mfield
from softcad.sim import AppliedLoad, FixedSupport, Selector
from softcad.sim import tier2
from softcad.sim.tetmesh import tetrahedralize

#: `strain_energy_of(rest * 1.001)` on the beam below, captured by running the
#: code as it stood BEFORE the elastic/barrier split -- recovered from git and
#: executed, not copied from the split.
#:
#: The whole point of the number is that it does not come from the split: a
#: test written afterwards would be comparing the split to itself and would
#: pass against any regrouping, and floating-point addition is not associative,
#: so a regrouping is exactly what would move the solver.
#:
#: It is settings-sensitive, which cost one wrong value: captured first with
#: `poisson_override=None` it read 1.8555022520733475e-05, and the test passes
#: DEFAULT_POISSON. Same code, different bulk modulus, eighth significant
#: figure. A golden value has to be captured under the configuration that reads
#: it back.
GOLDEN_STRAIN_ENERGY = 1.8555026944595577e-05

#: Tolerance for the barrier test. Loose enough to absorb the reassociation of
#: a 384-term sum, tight enough that the weighted-barrier defect is four orders
#: outside it -- which that test asserts rather than trusting.
REL = 1e-9


def _beam():
    material = mfield.uniform(Material(name="m", E=2.0e5, nu=0.45, rho=1070.0))
    return sc.box((60.0, 10.0, 10.0)).with_material(material)


def _bcs():
    return [
        FixedSupport(Selector("half_space", {"axis": "x", "value": -28.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "x", "value": 28.0, "side": "above"}),
                    force=(0.0, 0.0, -0.05)),
    ]


def _assembled():
    # Freeze the original sampled grid as well as its golden energy.
    # Recovered by running tight_bounds and _auto_bounds from 054e4d1^.
    # Today's authored box enclosure has a different volume.
    bounds = ([-30.28368794326241, -5.0476190476190474, -5.0476190476190474],
              [30.283687943262404, 5.047619047619044, 5.047619047619044])
    mesh = tetrahedralize(_beam(), resolution=4, bounds=bounds)
    return mesh, tier2._assemble(mesh, _bcs(), "neo_hookean", None, tier2.DEFAULT_POISSON)


def test_the_energy_split_reproduces_a_value_measured_before_it():
    """The split has to be checked against something that is not the split.

    `strain_energy_of` used to be one expression; it now sums
    `elastic_density_of` and the barrier separately. Asserting that the new
    code equals the new code's own pieces is a tautology that passes against
    any regrouping — and floating-point addition is not associative, so a
    regrouping is exactly what would break the solver bit-for-bit.

    So the number is a golden value captured from the pre-split code.
    """
    mesh, built = _assembled()
    pos = np.asarray(mesh.vertices, dtype=np.float64) * tier2.MM_TO_M * 1.001

    assert float(built.strain_energy_of(pos)) == GOLDEN_STRAIN_ENERGY, (
        "the split changed the energy; the solver is no longer bit-for-bit")


def test_a_fraction_of_one_is_the_solvers_own_energy():
    """The regression gate, and its exactness is measured rather than assumed.

    The VALUE is bitwise equal, because `1.0 * x` is exact and the summation
    grouping is unchanged. The GRADIENT is not, quite: measured, 3 of 300
    entries differ by 6.9e-18 absolute, 1.73e-16 relative — about one ulp —
    and that holds whether the fraction is an argument or closed over. An
    earlier version of this test asserted bitwise equality on the gradient and
    failed against a correct implementation. That has happened repeatedly in
    this project; no ledger counts the instances, so this does not claim an
    ordinal it cannot support.

    It does not matter, and the reason is worth stating rather than assuming:
    this gradient is not the one the solver descends. `total_potential` is
    never re-traced — the fraction lives in a SECOND energy built beside it —
    so the solve is untouched by construction, which the golden-value test
    above is what actually pins. This one pins that the beside-energy is the
    same function, to the precision the arithmetic allows.

    A separate pilot -- a DIFFERENT part, `box((10, 20, 60))` at E=1.5e5 with
    C10=2.5e4, which happens to have the same 300 free dofs -- threaded the
    fraction into `total_potential` and found that under
    `jax.jit(jax.value_and_grad(...))`, which is what the solver calls, 56 of
    300 entries moved. That is a different part AND a different construction
    from the 3 above, so the two are not a like-for-like contrast; it is
    recorded because it is why the energy is built beside rather than threaded
    through, not as a measurement of this beam.
    """
    mesh, built = _assembled()
    u = jnp.zeros(int(built.free.sum()) * 3)
    ones = jnp.ones(len(mesh.tets))

    def beside(u_free, fractions):
        pos, u_full = built.positions_from(u_free)
        elastic, J = built.elastic_density_of(pos)
        strain = jnp.sum(
            (fractions * elastic + built.barrier_density_of(J)) * built.volumes_j)
        return (strain - jnp.sum(built.forces_j * u_full)) / built.energy_scale

    assert float(beside(u, ones)) == float(built.total_potential(u)), (
        "the energy value moved, so the grouping changed")

    mine = np.asarray(jax.grad(beside, argnums=0)(u, ones))
    theirs = np.asarray(jax.grad(built.total_potential)(u))
    scale = max(float(np.abs(theirs).max()), 1e-30)
    assert float(np.abs(mine - theirs).max()) / scale < 1e-15, (
        "the beside-energy is no longer the same function to within rounding")


def _folded(mesh, built):
    """A DISPLACEMENT that drags one tet through its own opposite face, and the
    positions it produces.

    Needed because on a healthy mesh the inversion barrier is IDENTICALLY
    ZERO, so nothing that involves it is observable — measured: two mutation
    proofs of barrier-related behaviour both survived until this fixture
    existed, because `barrier == 0` makes a regrouping arithmetically
    identical and makes weighting it a no-op.

    Returned as `u_free` rather than as positions because that is what the
    shipped energy takes. An earlier version returned positions, which could
    only be fed to a local re-implementation — and a fixed node's fold is
    silently dropped by `positions_from`, so the node is chosen from the free
    set and the caller asserts the barrier actually fires.
    """
    pos = np.asarray(mesh.vertices, dtype=np.float64) * tier2.MM_TO_M
    free = np.asarray(built.free)
    tets = np.asarray(mesh.tets)
    for tet in tets:
        node = int(tet[3])
        if not free[node]:
            continue
        centre = pos[tet].mean(axis=0)
        target = centre - (pos[node] - centre) * 3.0
        delta = np.zeros_like(pos)
        delta[node] = target - pos[node]
        u_free = jnp.asarray(delta[free].ravel() / float(built.u_scale))
        return u_free, built.positions_from(u_free)[0]
    raise AssertionError("no tet has a free fourth node; the fixture cannot fold")


def test_the_fraction_does_not_weaken_the_inversion_barrier():
    """A weighted barrier would let a near-void element invert for free.

    `K` then stops being positive definite and the adjoint reports it only as a
    CG that will not converge, which is a long way from the cause. The
    behaviour is invisible at fraction 1.0 on a healthy mesh — the barrier is
    zero there — so this folds a tet through its own face to make it fire.

    It matters for the optimiser of slice 5, which drives fractions toward
    zero. Pinning it here means that slice inherits the guarantee rather than
    rediscovering it as a broken solve.
    """
    mesh, built = _assembled()
    u, folded = _folded(mesh, built)
    elastic, jac = built.elastic_density_of(folded)
    barrier = built.barrier_density_of(jac)

    assert float(jnp.max(barrier)) > 0.0, "the fixture stopped inverting anything"

    # the SHIPPED energy, not a local transcription of it. Written locally the
    # first time, this assertion held against a `fraction_gradient` whose own
    # arithmetic weighted the barrier, because it was checking the expression
    # the test had copied rather than the one the code runs.
    energy = tier2.fraction_energy(built)
    work = float(jnp.sum(built.forces_j * built.positions_from(u)[1]))
    barrier_energy = float(jnp.sum(barrier * built.volumes_j))
    elastic_energy = float(jnp.sum(elastic * built.volumes_j))

    def strain_at(fraction):
        # `energy` returns (strain - work) / scale; recover the strain part
        potential = float(energy(u, fraction * jnp.ones(len(mesh.tets))))
        return potential * float(built.energy_scale) + work

    unweighted = 0.5 * elastic_energy + barrier_energy   # what must happen
    weighted = 0.5 * (elastic_energy + barrier_energy)   # the defect

    # The fixture is only worth anything if the assertion below can tell those
    # apart AT THE TOLERANCE IT USES, and that is checkable rather than
    # assumed. On this mesh the barrier is 0.193 J against 22164 J of elastic
    # energy, so the two differ by 8.7e-6 relative -- four orders OUTSIDE the
    # tolerance, which is what lets the assertion see the defect, but small
    # enough that a guess at "the barrier must be 1% of the elastic energy"
    # would have rejected a fixture that works fine.
    assert weighted != pytest.approx(unweighted, rel=REL), (
        "this fixture no longer separates a weighted barrier from an "
        "unweighted one, so the assertion below proves nothing")

    # halving the fraction halves the elastic part and leaves the barrier whole
    assert strain_at(0.5) == pytest.approx(unweighted, rel=REL), (
        "the fraction reached the barrier; a void element could invert for free")


def test_the_split_keeps_the_summation_grouping_where_it_is_observable():
    """`(elastic + barrier) * volumes` summed once, not two sums added.

    Floating-point addition is not associative, so the grouping is part of the
    solver's arithmetic. The golden-value test above cannot see this on a
    healthy mesh, because `barrier == 0` makes both groupings identical — that
    mutation survived until this case existed.
    """
    mesh, built = _assembled()
    folded = _folded(mesh, built)[1]
    elastic, jac = built.elastic_density_of(folded)
    barrier = built.barrier_density_of(jac)

    together = float(jnp.sum((elastic + barrier) * built.volumes_j))
    apart = float(jnp.sum(elastic * built.volumes_j) + jnp.sum(barrier * built.volumes_j))

    assert float(built.strain_energy_of(folded)) == together, (
        "strain_energy_of no longer sums the combined density in one pass")
    assert together != apart, (
        "this fixture no longer distinguishes the two groupings, so the "
        "assertion above proves nothing — find one that does")


@pytest.mark.solve
def test_the_per_element_gradient_agrees_with_a_resolved_central_difference():
    """The identity, checked the way #86 checked the load gradient.

    A finite difference has to re-minimise the same energy at fraction 1 ± h on
    one element, because the fraction is deliberately not threaded into
    `solve_static`. Measured on the three largest-|gradient| elements: 0.169%,
    0.683% and 0.079%.

    One CG solve covers all 384 elements. The finite-difference sweep this
    replaces is 768 full re-solves.
    """
    mesh = tetrahedralize(_beam(), resolution=4)
    bcs = _bcs()
    result = tier2.solve_static(mesh, bcs, model="neo_hookean")
    gradients, report = tier2.fraction_gradient(mesh, bcs, result, model="neo_hookean")

    assert gradients.shape == (len(mesh.tets),)
    assert np.isfinite(gradients).all()
    assert report.trustworthy is True and report.at_equilibrium is True
    # a cantilever stiffened anywhere deflects less, so the sensitivity of tip
    # deflection to added material is negative where it is largest
    assert gradients.min() < 0.0

    built = tier2._assemble(mesh, bcs, "neo_hookean", None, tier2.DEFAULT_POISSON)
    displacement = np.asarray(result.displacement, dtype=np.float64) * tier2.MM_TO_M
    u0 = np.asarray(displacement[built.free].ravel() / built.u_scale, dtype=np.float64)
    mm_per_unit = float(built.u_scale) * 1.0e3
    peak = int(np.argmax(np.linalg.norm(displacement[built.free] * 1.0e3, axis=1)))

    def energy(u_free, fractions):
        pos, u_full = built.positions_from(u_free)
        elastic, J = built.elastic_density_of(pos)
        strain = jnp.sum(
            (fractions * elastic + built.barrier_density_of(J)) * built.volumes_j)
        return (strain - jnp.sum(built.forces_j * u_full)) / built.energy_scale

    def tip_after(fractions):
        fn = jax.jit(jax.value_and_grad(lambda u: energy(u, jnp.asarray(fractions))))

        def objective(x):
            value, grad = fn(jnp.asarray(x))
            return float(value), np.asarray(grad, dtype=np.float64)

        out = opt.minimize(objective, u0, jac=True, method="L-BFGS-B",
                           options={"maxiter": 4000, "ftol": 1e-16, "gtol": 1e-12})
        at_peak = np.asarray(out.x)[3 * peak:3 * peak + 3] * mm_per_unit
        return float(np.sqrt(np.sum(at_peak * at_peak)))

    element = int(np.argmax(np.abs(gradients)))
    step = 0.02
    plus = np.ones(len(mesh.tets)); plus[element] += step
    minus = np.ones(len(mesh.tets)); minus[element] -= step
    difference = (tip_after(plus) - tip_after(minus)) / (2.0 * step)

    assert gradients[element] == pytest.approx(difference, rel=0.02), (
        f"element {element}: adjoint {gradients[element]:.6e} against a "
        f"re-solved central difference of {difference:.6e}")


def test_a_result_whose_node_count_does_not_match_is_refused_by_name():
    """A P2 snapshot has its own node count and `_assemble` is P1.

    Nothing downstream would raise on the mismatch — the free mask would index
    a shorter vector and the gradient would come back the wrong length but
    finite, which is the shape of failure this project exists to catch.
    """
    mesh = tetrahedralize(_beam(), resolution=4)
    bcs = _bcs()
    result = tier2.solve_static(mesh, bcs, model="neo_hookean")
    result.displacement = np.vstack([result.displacement, result.displacement])

    with pytest.raises(ValueError, match="P2"):
        tier2.fraction_gradient(mesh, bcs, result, model="neo_hookean")


def _fresh_store(tmp_path, monkeypatch):
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr("softcad.api.routes.store", fresh)
    monkeypatch.setattr("softcad.api.ws.store", fresh)
    return fresh


def _document():
    """A document whose boundary conditions are `_bcs()`.

    The route reads loads from the DOCUMENT and the state from the snapshot,
    so a test injecting one must supply the other. Mismatch them and the
    gradient is of a load the solve never saw — which would still come back as
    a plausible array of 384 finite numbers.
    """
    from softcad.tree.document import Document
    from softcad.tree.nodes import (AppliedLoadNode, BoxNode, FixedSupportNode,
                                    MaterialAssignNode)

    doc = Document()
    beam = doc.add(BoxNode(name="Beam", params={"size": [60.0, 10.0, 10.0]}),
                   set_root=False)
    soft = doc.add(MaterialAssignNode(name="Soft", params={"preset": "ecoflex_00_30"},
                                      inputs=[doc.get_node(beam)]), set_root=False)
    held = doc.add(FixedSupportNode(
        name="Base",
        params={"selector_kind": "half_space",
                "selector_params": {"axis": "x", "value": -28.0, "side": "below"}},
        inputs=[doc.get_node(soft)]), set_root=False)
    doc.add(AppliedLoadNode(
        name="Tip",
        params={"force": [0.0, 0.0, -0.05], "selector_kind": "half_space",
                "selector_params": {"axis": "x", "value": 28.0, "side": "above"}},
        inputs=[doc.get_node(held)]))
    return doc


def _await_type(ws, *wanted: str) -> dict:
    """Read until one of `wanted` arrives, skipping whatever else arrives first.

    `error` is accepted alongside the expected type on purpose: a route that
    refuses is a real outcome, and swallowing it would hang until the socket
    closed.
    """
    seen = []
    for _ in range(64):
        message = ws.receive_json()
        seen.append(message.get("type"))
        if message.get("type") in wanted:
            return message
    raise AssertionError(f"never saw any of {wanted}; saw {seen}")


class TestItReachesTheApp:
    """A gradient nothing can call is not a capability — PROBLEMS.md D1b."""

    @pytest.mark.solve
    def test_the_ranking_reaches_the_browser_with_a_basis(self, tmp_path, monkeypatch):
        """The route's contract, on a snapshot this test solves itself.

        It deliberately does NOT solve over the wire: `_run_tier2` never passes
        `surface_resolution`, so a wire solve meshes at 64, and the equivalent
        test for `load_sensitivity` was OS-killed twice for memory before it
        was written this way. The accuracy of the numbers is the
        finite-difference test's job; this is the wiring.
        """
        from fastapi.testclient import TestClient

        from softcad.api.app import app
        from softcad.api.store import SolveSnapshot

        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": "fractions"}).json()
        record = fresh.get(project["id"])

        mesh = tetrahedralize(_beam(), resolution=4)
        result = tier2.solve_static(mesh, _bcs(), model="neo_hookean")
        assert result.converged, "premise: the snapshot must be a converged solve"

        record.document = _document()
        record.last_solve = SolveSnapshot(
            mesh=mesh, result=result, quality="tier2",
            document_json=record.document.to_json())

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()   # document
            ws.receive_json()   # mesh
            ws.send_json({"type": "run_analysis", "kind": "fraction_sensitivity",
                          "request_id": "fractions", "params": {}})
            msg = _await_type(ws, "analysis", "error")

        assert msg["type"] == "analysis", msg
        assert msg["kind"] == "fraction_sensitivity"
        assert msg["quantities"], "no gradient reached the browser"

        for quantity in msg["quantities"]:
            assert quantity["basis"].strip(), "a number without a basis is a float"

        names = [q["name"] for q in msg["quantities"]]
        assert any("concentration" in n for n in names), (
            "the concentration is the number that says whether the ranking "
            "means anything; without it a flat field reads like an answer")

        ranked = [q for q in msg["quantities"] if q["name"].startswith("#")]
        assert len(ranked) == 5, names
        assert all(q["location"] is not None for q in ranked), (
            "a ranked element without its centroid is unusable: the index is "
            "meaningless to a reader, and the centroid is the half of a "
            "per-element answer that survives a mesh change")
        assert [abs(q["value"]) for q in ranked] == sorted(
            (abs(q["value"]) for q in ranked), reverse=True), "not ranked"
        for quantity in ranked:
            assert quantity["unit"] == "mm per unit fraction"
            assert "not a wall thickness" in quantity["basis"], (
                "the basis must refuse the reading a designer reaches for "
                "first, or this ships as a thickness derivative")

        joined = " ".join(msg["notes"])
        assert "NOT a wall thickness" in joined
        assert "768 full solves" in joined, (
            "the saving is the claim, so state it in the units of the thing "
            "saved rather than as 'efficient'")

    def test_a_p2_solve_is_refused_by_name(self, tmp_path, monkeypatch):
        """`mesh` and `result` are None deliberately: the guard must fire
        BEFORE anything touches them. Move it below a mesh access and this
        fails with AttributeError instead of passing — a guard that runs too
        late does not guard."""
        from fastapi.testclient import TestClient

        from softcad.api.app import app
        from softcad.api.store import SolveSnapshot

        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects",
                              json={"name": "p2", "seed": "loaded_finger"}).json()
        record = fresh.get(project["id"])
        record.last_solve = SolveSnapshot(
            mesh=None, result=None, quality="tier2_p2",
            document_json=record.document.to_json())

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "run_analysis", "kind": "fraction_sensitivity",
                          "request_id": "fractions", "params": {}})
            msg = _await_type(ws, "analysis", "error")

        assert msg["type"] == "error", msg
        assert "tier2_p2" in msg["message"], "the message must name what was retained"
        # NOT `"tier2" in message` — that is a substring of "tier2_p2" and so is
        # already true from the line above.
        assert "re-solve at Tier 2" in msg["message"], (
            "the message must say what to do, not only what is wrong")

    def test_an_unsolved_project_is_refused(self, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        from softcad.api.app import app

        _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects",
                              json={"name": "cold", "seed": "loaded_finger"}).json()

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "run_analysis", "kind": "fraction_sensitivity",
                          "request_id": "fractions", "params": {}})
            msg = _await_type(ws, "analysis", "error")

        assert msg["type"] == "error", msg
        assert "solve first" in msg["message"]

    def test_the_app_can_launch_it(self):
        """Check panel wiring and the generic action's registered kind.

        The real store lifecycle is exercised by frontend/store.check.mjs.
        """
        from pathlib import Path

        frontend = Path(__file__).resolve().parents[1] / "frontend" / "src"
        store = (frontend / "store.ts").read_text(encoding="utf-8")
        panel = (frontend / "components" / "SweepPanel.tsx").read_text(encoding="utf-8")
        assert "runAnalysis('fraction_sensitivity'," in store, "nothing sends the request"
        assert "runFractionSensitivity" in panel, "the panel has no launcher"
        assert "fraction_sensitivity: 'Fraction sensitivity'" in panel, (
            "the retained-report list would show the raw kind name")

    def test_the_route_is_registered_and_dispatched(self):
        """A kind in ANALYSIS_KINDS with no dispatch branch falls through to
        the parameter-sweep path and raises KeyError on `node_id` — an
        unknown-analysis error would at least have been honest."""
        from softcad.api import ws

        assert "fraction_sensitivity" in ws.ANALYSIS_KINDS
        source = open(ws.__file__, encoding="utf-8").read()
        assert 'if kind == "fraction_sensitivity":' in source
        assert "_run_fraction_sensitivity(websocket, record, params, request_id)" in source


class TestTheConcentration:
    """The number that says whether the ranking means anything.

    Pinned on synthetic gradients rather than on a solve, because the property
    is arithmetic and a solve would only make it slow and mesh-dependent.
    """

    @staticmethod
    def _report():
        import types

        return types.SimpleNamespace(
            trustworthy=True, at_equilibrium=True, linear_residual=1e-11,
            iterations=486, residual_norm=1e-12, load_scale=1.0)

    @staticmethod
    def _value(quantities):
        found = [q for q in quantities if "concentration" in q.name]
        assert len(found) == 1, [q.name for q in quantities]
        return found[0].value

    def test_a_flat_field_reads_exactly_one(self):
        """The load-bearing case, and the reason it is a RATIO.

        If every element matters equally there is no "where to put material"
        to answer, and the honest readout is 1.0 rather than a ranking whose
        top entry is indistinguishable from its median. Reporting the raw
        share instead would read 0.1 here — a number whose meaning depends on
        a head size nobody chose for a reason.
        """
        from softcad.report import fraction_sensitivity_quantities

        gradients = -np.ones(20)
        centroids = np.zeros((20, 3))
        built = fraction_sensitivity_quantities(
            gradients, centroids, self._report(), "peak deflection")

        assert self._value(built) == pytest.approx(1.0, rel=1e-12), (
            "a flat field must read 1.0; anything else invites a designer to "
            "act on a ranking that is pure tie-breaking")

    @pytest.mark.parametrize("count", [20, 384, 125, 7, 1, 33])
    def test_a_flat_field_reads_one_at_any_element_count(self, count):
        """The bug the first version of the test above could not see.

        `head` is `max(1, round(0.1n))` and the baseline was the literal 0.1,
        so they agreed only when `0.1n` was a whole number. Measured before the
        fix: 384 elements read 0.9896, 125 read 0.96, and 7 read 1.43 — a flat
        field reporting itself as 43% concentrated. The original test used
        n=20, a multiple of ten, which is precisely the case where the two
        agree.

        384 is the reference beam's element count and the reason this matters:
        every number this commit quotes was read off a mesh whose baseline was
        not 1.0.
        """
        from softcad.report import fraction_sensitivity_quantities

        built = fraction_sensitivity_quantities(
            -np.ones(count), np.zeros((count, 3)), self._report(),
            "peak deflection")

        assert self._value(built) == pytest.approx(1.0, rel=1e-12), (
            f"a flat field of {count} elements must read 1.0; the baseline has "
            f"to be the head actually taken, not the nominal tenth")

    def test_a_concentrated_field_reads_its_measured_ratio(self):
        """Two elements of 10 among eighteen of 1: the head of 2 carries
        20/38 of the total, against the 10% a flat field gives."""
        from softcad.report import fraction_sensitivity_quantities

        gradients = np.array([-10.0, -10.0] + [-1.0] * 18)
        centroids = np.zeros((20, 3))
        built = fraction_sensitivity_quantities(
            gradients, centroids, self._report(), "peak deflection")

        assert self._value(built) == pytest.approx((20.0 / 38.0) / 0.1, rel=1e-12)

    def test_the_ranking_is_by_magnitude_and_not_by_signed_value(self):
        """A positive entry is real — the response is one node's deflection,
        not whole-part compliance, so stiffening somewhere can push that node
        further. Ranking by signed value would put the weakest such entry at
        the top of a list a designer reads as "act here first"."""
        from softcad.report import fraction_sensitivity_quantities

        gradients = np.array([+0.001] + [-5.0, -4.0, -3.0] + [-0.1] * 16)
        centroids = np.arange(60, dtype=float).reshape(20, 3)
        built = fraction_sensitivity_quantities(
            gradients, centroids, self._report(), "peak deflection")

        ranked = [q for q in built if q.name.startswith("#")]
        assert [q.value for q in ranked][:3] == [-5.0, -4.0, -3.0]
        assert ranked[0].location == (3.0, 4.0, 5.0), (
            "the centroid must belong to the element the row names")

    def test_every_element_gets_counted_in_the_direction_report(self):
        from softcad.report import fraction_sensitivity_quantities

        gradients = np.array([+1.0, +2.0] + [-1.0] * 8)
        built = fraction_sensitivity_quantities(
            gradients, np.zeros((10, 3)), self._report(), "peak deflection")

        found = [q for q in built if "reduces" in q.name]
        assert len(found) == 1
        assert found[0].value == 8.0
        assert "of 10 elements" in found[0].unit
