"""The adjoint must differentiate the energy the solve actually minimised.

#161. Both adjoint routes — `fraction_sensitivity` and `load_sensitivity` —
called their gradient with no `model` and no `coeffs`, so `_assemble` mapped
`"auto"` to `neo_hookean` while `_run_tier2` had solved with the dominant
material's own law. Every soft preset in this repo is `yeoh`.

The consequence was not a slightly-off number. `R(u*) != 0` against the wrong
energy, so the route reported "the retained state is not at equilibrium ...
Re-solve before acting on these numbers" — advice that cannot work, because
re-solving reproduces the same state. `certifiable` was False on essentially
every real part.

MEASURED on a 60x10x10 ecoflex_00_30 beam at resolution 4:

    shipped (no model, no coeffs)   at_equilibrium False   residual 3.408e-03
    model only, coeffs=None         at_equilibrium False   residual 3.408e-03
    the pair, from the result       at_equilibrium True    residual 1.317e-08

The middle row is why `Tier2Result.constitutive` returns a PAIR and refuses to
hand out half of one. `_resolve_coefficients` fills a missing `C20`/`C30` with
0.0, and a Yeoh with `C20 = C30 = 0` *is* neo-Hookean — measured, it produces
the identical residual and identical gradients to passing no model at all, at
C10 11879.31 against the fitted 12500. The half-pair is the same bug wearing
the right label, which is strictly harder to catch than the original.

Why the existing wire test could not see any of this: it injected a snapshot
solved with `model="neo_hookean"` while handing the route a document that
assigns preset `ecoflex_00_30` — a document/snapshot pairing `_run_tier2`
never produces. The tests here build the snapshot from the document's own
palette, which is the invariant that was actually broken.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from fastapi.testclient import TestClient

import softcad as sc
from softcad.api.app import app
from softcad.materials import field as mfield
from softcad.materials.model import PRESETS
from softcad.sim import AppliedLoad, FixedSupport, Selector
from softcad.sim import tier2
from softcad.sim.tetmesh import tetrahedralize

PRESET_NAME = "ecoflex_00_30"

#: What `_resolve_coefficients` invents for ecoflex when handed no
#: coefficients: `C10 = mean(mu)/2` with the Yeoh terms zeroed. Measured
#: through the shipped path at DEFAULT_POISSON, which is 0.45 and NOT the
#: preset's own nu of 0.499 — the first draft of this figure used the preset's
#: nu and read 11.49 kPa. That is not a number nothing produces: passing
#: `poisson_override=None`, which `solve_static`, `fraction_gradient` and
#: `load_gradient` all accept, gives exactly 11490.99. Nothing in `ws.py` ever
#: passes it, so no SHIPPED path reaches that figure — which is the narrower
#: claim, and the true one.
INVENTED_C10 = 11879.310344827589


def _preset():
    return PRESETS[PRESET_NAME]


def _beam():
    return sc.box((60.0, 10.0, 10.0)).with_material(mfield.uniform(_preset()))


def _bcs():
    return [
        FixedSupport(Selector("half_space", {"axis": "x", "value": -28.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "x", "value": 28.0, "side": "above"}),
                    force=(0.0, 0.0, -0.05)),
    ]


def _solved_as_the_app_would():
    """A snapshot solved the way `_run_tier2` solves: the palette's own law."""
    preset = _preset()
    mesh = tetrahedralize(_beam(), resolution=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = tier2.solve_static(mesh, _bcs(), model=preset.model,
                                    coeffs=preset.coeffs)
    return mesh, result


def _document():
    """A document whose material is the preset the snapshot is solved with.

    That agreement is the whole point: the test this replaces solved
    `neo_hookean` against an ecoflex document, so the mismatch under test was
    baked into the fixture and could not fail.
    """
    from softcad.tree.document import Document
    from softcad.tree.nodes import (AppliedLoadNode, BoxNode, FixedSupportNode,
                                    MaterialAssignNode)

    doc = Document()
    beam = doc.add(BoxNode(name="Beam", params={"size": [60.0, 10.0, 10.0]}),
                   set_root=False)
    soft = doc.add(MaterialAssignNode(name="Soft", params={"preset": PRESET_NAME},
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


def _fresh_store(tmp_path, monkeypatch):
    from softcad.api import store as store_module

    fresh = store_module.ProjectStore(tmp_path)
    monkeypatch.setattr(store_module, "store", fresh)
    monkeypatch.setattr("softcad.api.routes.store", fresh)
    monkeypatch.setattr("softcad.api.ws.store", fresh)
    return fresh


def _await_type(ws, *wanted: str) -> dict:
    seen = []
    for _ in range(64):
        message = ws.receive_json()
        seen.append(message.get("type"))
        if message.get("type") in wanted:
            return message
    raise AssertionError(f"never saw any of {wanted}; saw {seen}")


class TestTheResultDescribesItsOwnLaw:
    """`Tier2Result` has to carry enough to rebuild the energy it came from."""

    def test_a_default_solve_does_not_report_the_literal_auto(self):
        """Characterisation, NOT a regression: this already held.

        `model="auto"` is the default and `_assemble` maps it to
        `neo_hookean`, and `solve_static` rebinds its own `model` to
        `built.model` before constructing the result, so the resolution has
        always been what gets recorded. An earlier draft of this file asserted
        the opposite and "fixed" it; the mutation proof survived, which is how
        the non-bug was found.

        It is kept because `constitutive` now depends on it: if that rebinding
        were dropped, a default solve would pair a literal "auto" with real
        coefficients and the adjoint would build a law the caller never chose.
        """
        mesh = tetrahedralize(sc.box((20.0, 10.0, 10.0)).with_material(
            mfield.uniform(_preset())), resolution=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = tier2.solve_static(mesh, [
                FixedSupport(Selector("half_space",
                                      {"axis": "x", "value": -8.0, "side": "below"})),
                AppliedLoad(Selector("half_space",
                                     {"axis": "x", "value": 8.0, "side": "above"}),
                            force=(0.0, 0.0, -0.01)),
            ], max_iterations=60)

        assert result.model == "neo_hookean", (
            "the result recorded the argument, not the law that was built")
        assert result.coeffs is not None and "C10" in result.coeffs

    def test_constitutive_refuses_to_hand_out_half_a_pair(self):
        """A model name without its coefficients is worse than neither.

        Measured: `model="yeoh", coeffs=None` produces the IDENTICAL residual
        and gradients as passing no model at all, because
        `_resolve_coefficients` zeroes C20/C30 and a Yeoh with those zeroed is
        neo-Hookean. It would report the right law and compute the wrong
        energy.
        """
        import dataclasses

        mesh, result = _solved_as_the_app_would()
        assert result.constitutive() == (result.model, result.coeffs)

        stripped = dataclasses.replace(result, coeffs=None)
        assert stripped.model == "yeoh", "premise: the model survives"
        assert stripped.constitutive() == ("auto", None), (
            "a result with no coefficients must not hand back its model name; "
            "'yeoh' with coeffs=None is neo-Hookean wearing a Yeoh label")

    def test_the_invented_coefficients_are_not_the_presets(self):
        """Pins the gap the fix closes, so it cannot silently shrink to zero."""
        preset = _preset()
        mesh = tetrahedralize(_beam(), resolution=3)
        built = tier2._assemble(mesh, _bcs(), "yeoh", None, tier2.DEFAULT_POISSON)

        assert built.coeffs["C10"] == pytest.approx(INVENTED_C10, rel=1e-9)
        assert built.coeffs["C20"] == 0.0 and built.coeffs["C30"] == 0.0
        assert preset.coeffs["C10"] == 12500.0
        assert preset.coeffs["C20"] == -717.0, (
            "the preset's own C20 is non-zero, which is exactly what the "
            "invented coefficients throw away")


class TestTheAdjointUsesTheSolvedLaw:
    """The bug, at the level it actually bit: over the wire."""

    @pytest.mark.solve
    def test_fraction_sensitivity_is_certifiable_on_a_yeoh_part(self, tmp_path,
                                                                monkeypatch):
        """The regression. Without the fix this reports `certifiable: False`
        and tells the user to re-solve, which cannot help."""
        from softcad.api.store import SolveSnapshot

        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": "yeoh"}).json()
        record = fresh.get(project["id"])

        mesh, result = _solved_as_the_app_would()
        assert result.converged, "premise: the snapshot must be a converged solve"
        assert result.model == "yeoh", "premise: the app solves the palette's law"

        record.document = _document()
        record.last_solve = SolveSnapshot(
            mesh=mesh, result=result, quality="tier2",
            document_json=record.document.to_json())

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "run_analysis", "kind": "fraction_sensitivity",
                          "request_id": "fractions", "params": {}})
            msg = _await_type(ws, "analysis", "error")

        assert msg["type"] == "analysis", msg
        joined = " ".join(msg["notes"])
        assert "not at equilibrium" not in joined, (
            "the adjoint is differentiating a different energy than the solve "
            "minimised, and is blaming the solve for it")
        assert msg["certifiable"] is True, (
            "a converged Yeoh solve must yield a certifiable sensitivity")

    @pytest.mark.solve
    def test_load_sensitivity_is_certifiable_on_a_yeoh_part(self, tmp_path,
                                                            monkeypatch):
        """The same omission shipped in #86. One fix, two routes, two tests —
        a shared fix with one test leaves the other free to regress."""
        from softcad.api.store import SolveSnapshot

        fresh = _fresh_store(tmp_path, monkeypatch)
        client = TestClient(app)
        project = client.post("/projects", json={"name": "yeoh-loads"}).json()
        record = fresh.get(project["id"])

        mesh, result = _solved_as_the_app_would()
        record.document = _document()
        record.last_solve = SolveSnapshot(
            mesh=mesh, result=result, quality="tier2",
            document_json=record.document.to_json())

        with client.websocket_connect(f"/ws/{project['id']}") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "run_analysis", "kind": "load_sensitivity",
                          "request_id": "loads", "params": {}})
            msg = _await_type(ws, "analysis", "error")

        assert msg["type"] == "analysis", msg
        joined = " ".join(msg["notes"])
        assert "not at equilibrium" not in joined
        assert msg["certifiable"] is True

    def test_both_routes_read_the_pair_and_neither_reads_model_alone(self):
        """Source check, because the failure mode is a half-used pair.

        `result.model` on its own at either call site is the trap this whole
        task is about, and it would pass every behavioural test above on a
        part whose preset happens to carry complete coefficients.
        """
        from softcad.api import ws

        source = open(ws.__file__, encoding="utf-8").read()
        assert source.count("snapshot.result.constitutive()") == 2, (
            "both adjoint routes must take the pair from the result")
        for call in ("fraction_gradient(snapshot.mesh, bcs, snapshot.result)",
                     "load_gradient(snapshot.mesh, bcs, snapshot.result)"):
            assert call not in source, (
                f"{call} passes no law and assembles neo_hookean")
