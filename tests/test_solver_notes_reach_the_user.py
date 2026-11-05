"""What the mesher says about a solve now reaches the person who ran it.

`_node_notes` states this project's rule in its own docstring: *"A warning that
reaches no user is not a warning."* It was written when a library node warned
that its gripper would not close and wrote that to the server log, where the
person who placed it never saw it.

The same hole was open one layer down. `sim/tier2.py` has learned to say a
great deal over the last four sessions — that a mesh is graded badly enough to
sit outside the published accuracy band, that a solve will take minutes rather
than seconds, that `quality_ratio` has left the envelope — and every one of
those went to Python's `warnings` machinery and stopped at the server log. The
solve payload had no field for them at all.

It is not hypothetical. The application's own Tier 2 settings — `solve_accurate`'s
default `surface_resolution=64` with `TIER2_ELEMENTS = 500` — build the mesh
measured at 0.5221 of closed form, below the 0.58 floor `report.py` publishes
for the tier, and take 588 seconds. That mesh trips `MESH_GRADING_WARN`, and
until now the user was told none of it.
"""

from __future__ import annotations

import warnings

import pytest

from softcad.api import ws


class TestTheCaptureItself:
    def test_it_returns_the_value_and_the_warnings(self):
        def noisy():
            warnings.warn("a mesh note", RuntimeWarning)
            return "the answer"

        value, notes = ws._capturing_solver_notes(noisy)
        assert value == "the answer"
        assert notes == ["a mesh note"]

    def test_a_quiet_solve_produces_an_empty_list(self):
        """Not None. An absent field is indistinguishable from an older
        server; an empty list says "nothing was flagged"."""
        value, notes = ws._capturing_solver_notes(lambda: 42)
        assert value == 42
        assert notes == []

    def test_repeats_are_collapsed(self):
        """`conforming_tetmesh` can raise the same warning more than once in
        a single solve, and a list that repeats itself reads as noise."""
        def twice():
            for _ in range(3):
                warnings.warn("the same thing", RuntimeWarning)
            return None

        _, notes = ws._capturing_solver_notes(twice)
        assert notes == ["the same thing"]

    def test_distinct_warnings_are_all_kept_in_order(self):
        def several():
            warnings.warn("first", RuntimeWarning)
            warnings.warn("second", RuntimeWarning)
            warnings.warn("first", RuntimeWarning)
            return None

        _, notes = ws._capturing_solver_notes(several)
        assert notes == ["first", "second"]

    def test_an_exception_still_propagates(self):
        """Capturing warnings must not swallow a failure — the solve's error
        path is what turns a broken document into a message the user can act
        on."""
        def broken():
            warnings.warn("noted", RuntimeWarning)
            raise ValueError("solve failed for a real reason")

        with pytest.raises(ValueError, match="a real reason"):
            ws._capturing_solver_notes(broken)

    def test_arguments_are_passed_through(self):
        def add(a, b, c=0):
            return a + b + c

        value, _ = ws._capturing_solver_notes(add, 1, 2, c=3)
        assert value == 6


class TestBothTiersGoThroughIt:
    """A capture wired to one tier only would leave the other silent, and
    Tier 1 is the default — it is the path most solves take."""

    def test_the_solve_payload_declares_notes(self):
        import inspect

        source = inspect.getsource(ws._send_solve)
        assert '"notes": solver_notes' in source

    def test_tier_one_meshes_inside_the_worker(self):
        """`tetrahedralize` warns about an under-resolved part and about
        elongated cells — the two things a Tier 1 user most needs told. It ran
        on the event loop, outside any capture."""
        import inspect

        source = inspect.getsource(ws._run_tier1)
        assert "tetrahedralize" in source
        assert "solve_to_rest" in source

    @pytest.mark.parametrize("tier_fn", ["_run_tier1", "_run_tier2"])
    def test_each_runner_returns_mesh_and_result(self, tier_fn):
        """Both are handed to the same capture, so both must have the same
        shape or one of them silently unpacks wrong."""
        import inspect

        source = inspect.getsource(getattr(ws, tier_fn))
        assert "return mesh, " in source or "return mesh," in source

    def test_both_branches_capture(self):
        import ast
        import inspect

        tree = ast.parse(inspect.getsource(ws._send_solve))
        wrapped = {call.args[1].id for call in ast.walk(tree) if isinstance(call,ast.Call)
                   and isinstance(call.func,ast.Name) and call.func.id == '_run_in_worker'
                   and len(call.args) >= 2 and isinstance(call.args[0],ast.Name)
                   and call.args[0].id == '_capturing_solver_notes' and isinstance(call.args[1],ast.Name)}
        assert {'_run_tier1','_run_tier2','solve_structural'} <= wrapped


class TestTheyAreRendered:
    """Server-side capture with nothing displaying it would reproduce the
    exact bug this fire is closing, one layer further out."""

    def _source(self, name: str) -> str:
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        return (root / "frontend" / "src" / name).read_text(encoding="utf-8")

    def test_the_toolbar_renders_them(self):
        toolbar = self._source("components/Toolbar.tsx")
        assert "solve.notes.map" in toolbar
        assert "about this solve" in toolbar

    def test_it_shows_nothing_when_there_is_nothing_to_show(self):
        """A permanently visible empty box trains people to ignore the spot
        where the warnings appear."""
        assert "solve.notes.length > 0" in self._source("components/Toolbar.tsx")

    def test_the_store_defaults_a_missing_field(self):
        """An older server sends no `notes`; `.length` on undefined would take
        down the whole toolbar, including the deflection reading."""
        assert "msg.notes ?? []" in self._source("store.ts")

    def test_the_store_keeps_them_on_the_solve(self):
        """Not in a separate slot — they describe this solve and must be
        cleared with it when the document changes."""
        store = self._source("store.ts")
        assert "notes: msg.notes ?? []" in store
        assert "notes: string[]" in store


class TestTheApplicationsOwnMeshIsTheMotivatingCase:
    """This is not a hypothetical channel for a warning nothing raises."""

    def test_the_app_settings_are_below_the_grading_threshold(self):
        from softcad.sim.tier2 import MESH_GRADING_WARN, MEASURED_VOLUME_CONCENTRATION

        assert MEASURED_VOLUME_CONCENTRATION[64] < MESH_GRADING_WARN

    def test_the_app_settings_read_below_the_published_floor(self):
        from softcad.report import TIER_ENVELOPES
        from softcad.sim.tier2 import APP_CONFIGURATION_COST

        _, _, fraction, _ = APP_CONFIGURATION_COST[64]
        assert fraction < TIER_ENVELOPES["tier2"].fraction_of_closed_form[0]

    def test_the_app_really_does_use_that_surface_resolution(self, monkeypatch):
        """Ordinary solids retain the measured default; sealed chambers use a separate sampling setting."""
        import inspect
        from types import SimpleNamespace
        from softcad.sim import tier2
        from softcad.sim.boundary import AppliedPressure, Selector
        resolutions = []
        default = inspect.signature(tier2.solve_accurate).parameters['surface_resolution'].default
        def capture(field, bcs, **kw):
            resolutions.append(kw.get('surface_resolution',default))
            return None, None
        monkeypatch.setattr(tier2,'solve_accurate',capture)
        field = SimpleNamespace(material=None)
        ws._run_tier2(field, [], ws.TIER2_ELEMENTS)
        pressure = AppliedPressure(Selector('all',{}), kilopascals=1, sealed_chamber=True)
        ws._run_tier2(field, [pressure], ws.TIER2_ELEMENTS)
        assert resolutions == [64,48]
        assert ws.TIER2_ELEMENTS == 500

    def test_a_better_configuration_exists_on_both_axes(self):
        """sr32 is more accurate AND faster, which is why this is worth
        telling someone rather than filing as a tolerance."""
        from softcad.sim.tier2 import APP_CONFIGURATION_COST

        _, _, app_fraction, app_seconds = APP_CONFIGURATION_COST[64]
        _, _, alt_fraction, alt_seconds = APP_CONFIGURATION_COST[32]
        assert alt_fraction > app_fraction
        assert alt_seconds < app_seconds / 10
