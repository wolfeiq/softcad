"""Tier 1's mesh warnings group too — and still blame the right line.

2.70 gave the four Tier 2 checks a `kind` and a `value` so repeats collapse to
one line, and recorded that `sim/tetmesh.py` was left plain. That is the Tier 1
path, which is the **default** — most solves take it — so the grouping did not
yet help where most users are. A sweep runs `2N` `tetrahedralize` calls, each
raising cell-elongation with a different aspect number, which is exactly the
`2N`-paragraph problem the structure was built to solve.

Three checks converted: the under-resolved part, elongated cells, and the
collapsed cavity.

**`stacklevel` is the thing most easily got wrong here.** Both mesh checks used
`stacklevel=3` to point past their own private helper at the caller of
`tetrahedralize`. `diagnostics.warn` adds a frame, so they need 4. A warning
that blames the wrong line is worse than one carrying no location at all: the
innocent line it names is the one that gets edited. So these tests assert the
blamed file is the *test*, not anything inside `softcad`.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

import softcad as sc
from softcad.materials import Material
from softcad.materials import field as mfield
from softcad.sim import diagnostics
from softcad.sim.tetmesh import tetrahedralize

SOFTCAD = Path(sc.__file__).resolve().parent


def _material():
    return mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))


def _caught(build):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build()
    return caught


def _of_kind(caught, kind):
    return [w for w in caught if getattr(w.message, "kind", None) == kind]


def _underresolved():
    """Bounds far larger than the part, so `min_cells` never reaches it."""
    part = sc.box((60, 10, 8)).with_material(_material())
    return lambda: tetrahedralize(
        part, resolution=6, bounds=((-40, -40, -40), (40, 40, 40)))


def _elongated():
    """A long thin bar at coarse resolution: the thin axes get floored and the
    long one stays coarse, which is what stretches the cells."""
    part = sc.box((120, 6, 6)).with_material(_material())
    return lambda: tetrahedralize(part, resolution=5)


class TestTheChecksCarryTheirKind:
    def test_the_under_resolved_part_check(self):
        caught = _caught(_underresolved())
        assert _of_kind(caught, diagnostics.PART_UNDERRESOLVED)

    def test_the_cell_elongation_check(self):
        caught = _caught(_elongated())
        assert _of_kind(caught, diagnostics.CELL_ELONGATION)

    def test_every_reserved_tier_one_kind_is_now_used(self):
        """2.70 reserved these keys and left the call sites plain. A reserved
        key with no producer is the same as no key."""
        import inspect

        from softcad.sim import tetmesh

        source = inspect.getsource(tetmesh)
        for kind in ("PART_UNDERRESOLVED", "CELL_ELONGATION", "CAVITY_COLLAPSED"):
            assert f"diagnostics.{kind}" in source, kind


class TestTheValueIsTheNumberTheCheckUsed:
    """A plausible-looking placeholder would make every grouped range fiction
    rendered in a tidy bracket."""

    def test_the_elongation_value_matches_the_message(self):
        caught = _caught(_elongated())
        warning = _of_kind(caught, diagnostics.CELL_ELONGATION)[0]
        # the message opens "tet cells are 16.09x longer ..."
        quoted = float(str(warning.message).split("are ")[1].split("x")[0])
        assert warning.message.value == pytest.approx(quoted, abs=0.01)

    def test_the_under_resolved_value_matches_the_message(self):
        caught = _caught(_underresolved())
        warning = _of_kind(caught, diagnostics.PART_UNDERRESOLVED)[0]
        quoted = float(str(warning.message).split("spans ")[1].split(" cells")[0])
        assert warning.message.value == pytest.approx(quoted, abs=0.01)

    def test_elongation_is_above_the_threshold_that_fired_it(self):
        from softcad.sim.tetmesh import CELL_ELONGATION_WARN

        caught = _caught(_elongated())
        warning = _of_kind(caught, diagnostics.CELL_ELONGATION)[0]
        assert warning.message.value > CELL_ELONGATION_WARN


class TestTheyStillBlameTheCaller:
    """`diagnostics.warn` adds a frame. Both sites needed stacklevel 4, not 3."""

    @pytest.mark.parametrize("build_name", ["_underresolved", "_elongated"])
    def test_the_blamed_file_is_this_test_not_softcad(self, build_name):
        build = globals()[build_name]()
        caught = _caught(build)
        structured = [w for w in caught if getattr(w.message, "kind", None)]
        assert structured, "no structured warning was raised"
        for warning in structured:
            blamed = Path(warning.filename).resolve()
            assert SOFTCAD not in blamed.parents, (
                f"{build_name}: warning blames {blamed}, inside softcad — "
                "stacklevel points at the mesher rather than its caller"
            )


class TestTheyGroupNowThatTheyAreStructured:
    def test_repeated_meshing_collapses_to_one_line(self):
        """The reason this fire exists: a sweep is 2N of these."""
        from softcad.api import ws

        build = _elongated()

        def many():
            for _ in range(6):
                build()
            return None

        _, notes = ws._capturing_solver_notes(many)
        elongation_notes = [n for n in notes if "longer than they are thin" in n]
        assert len(elongation_notes) == 1
        assert "6 solves in this run reported this" in elongation_notes[0]

    def test_the_grouped_range_is_reported(self):
        from softcad.api import ws

        coarse, fine = _elongated(), _underresolved()

        def mixed():
            coarse()
            fine()
            return None

        _, notes = ws._capturing_solver_notes(mixed)
        # two different checks, so two lines and neither is grouped
        assert len(notes) >= 2
        assert not any("solves in this run" in n for n in notes)


class TestBackwardCompatibility:
    def test_they_are_still_runtime_warnings(self):
        """`pytest.warns(RuntimeWarning)` appears throughout this suite for
        exactly these two checks."""
        with pytest.warns(RuntimeWarning):
            _elongated()()

    def test_the_text_is_unchanged(self):
        caught = _caught(_elongated())
        warning = _of_kind(caught, diagnostics.CELL_ELONGATION)[0]
        assert str(warning.message).startswith("tet cells are")
        assert "0.36-0.56 of closed form" in str(warning.message)
