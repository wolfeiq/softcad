"""Repeats of one check collapse to one line, with the range they spanned.

2.69 capped analysis solver notes at six because an analysis is `2N` solves and
each mesh warning quotes the number it measured — so `2N` solves give `2N`
*distinct* paragraphs that de-duplication cannot touch. The cap made that
readable and 2.69 recorded that it did not make it good: eight paragraphs
differing in a decimal, truncated to six plus a count.

`MeshQualityWarning` carries a `kind` (which check fired) and a `value` (what
it measured), so repeats are recognisable across solves whose numbers differ.
Sixteen grading warnings become one line naming the count and the range.

It reports the **range**, not the worst. Which end is worse depends on the
check — a grading concentration is bad when low, an element count when high —
so ranking would need a direction per kind and would get the next one wrong.

Backward compatibility is the other half: it subclasses `RuntimeWarning` and
its `str()` is the same sentence, so every existing filter, test and log line
behaves as before.
"""

from __future__ import annotations

import warnings

import pytest

from softcad.api import ws
from softcad.sim import diagnostics
from softcad.sim.diagnostics import MeshQualityWarning


def _capture(fn):
    return ws._capturing_solver_notes(fn)[1]


class TestGrouping:
    def test_repeats_of_one_check_become_one_line(self):
        def many():
            for i in range(16):
                diagnostics.warn(f"graded badly {i}", kind=diagnostics.MESH_GRADING,
                                 value=0.010 + i / 1000)
            return None

        notes = _capture(many)
        assert len(notes) == 1
        assert "16 solves in this run reported this" in notes[0]

    def test_the_range_is_the_true_minimum_and_maximum(self):
        def spread():
            for v in (0.028, 0.011, 0.019):
                diagnostics.warn("graded badly", kind=diagnostics.MESH_GRADING, value=v)
            return None

        notes = _capture(spread)
        assert "measured 0.011 to 0.028" in notes[0]

    def test_a_single_occurrence_gets_no_prefix(self):
        """One solve, one warning — a count of 1 would be noise."""
        def once():
            diagnostics.warn("graded badly", kind=diagnostics.MESH_GRADING, value=0.02)
            return None

        notes = _capture(once)
        assert notes == ["graded badly"]

    def test_identical_values_read_as_one_number(self):
        def same():
            for _ in range(4):
                diagnostics.warn("graded badly", kind=diagnostics.MESH_GRADING, value=0.02)
            return None

        notes = _capture(same)
        assert "measured 0.02]" in notes[0]
        assert " to " not in notes[0].split("]")[0]

    def test_different_kinds_stay_separate(self):
        """Two checks firing is two problems, not one."""
        def mixed():
            diagnostics.warn("graded badly", kind=diagnostics.MESH_GRADING, value=0.02)
            diagnostics.warn("graded badly", kind=diagnostics.MESH_GRADING, value=0.01)
            diagnostics.warn("too many elements", kind=diagnostics.ELEMENT_OVERSHOOT,
                             value=19187)
            return None

        notes = _capture(mixed)
        assert len(notes) == 2
        assert any("graded badly" in n for n in notes)
        assert any("too many elements" in n for n in notes)

    def test_first_seen_order_is_kept(self):
        """The order the checks fired in is information — a grading warning
        before an overshoot says something different from the reverse."""
        def ordered():
            diagnostics.warn("second check", kind=diagnostics.ELEMENT_OVERSHOOT, value=1)
            diagnostics.warn("first check", kind=diagnostics.MESH_GRADING, value=2)
            diagnostics.warn("second check", kind=diagnostics.ELEMENT_OVERSHOOT, value=3)
            return None

        notes = _capture(ordered)
        assert "second check" in notes[0]
        assert "first check" in notes[1]

    def test_a_group_with_no_values_still_reports_its_count(self):
        def valueless():
            for _ in range(3):
                diagnostics.warn("something", kind=diagnostics.SLOW_SOLVE)
            return None

        notes = _capture(valueless)
        assert "3 solves" in notes[0]
        assert "no value reported" in notes[0]


class TestUnstructuredWarningsStillWork:
    """Additive, not a replacement: anything outside the mesher keeps its old
    behaviour."""

    def test_they_pass_through(self):
        def plain():
            warnings.warn("an ordinary note", RuntimeWarning)
            return None

        assert _capture(plain) == ["an ordinary note"]

    def test_they_still_de_duplicate_by_text(self):
        def repeated():
            for _ in range(9):
                warnings.warn("the same thing", RuntimeWarning)
            return None

        assert _capture(repeated) == ["the same thing"]

    def test_structured_and_unstructured_coexist(self):
        def both():
            for i in range(5):
                diagnostics.warn("graded", kind=diagnostics.MESH_GRADING, value=i / 100)
            warnings.warn("unrelated", RuntimeWarning)
            return None

        notes = _capture(both)
        assert len(notes) == 2
        assert "5 solves" in notes[0]
        assert notes[1] == "unrelated"


class TestTheWarningTypeIsBackwardCompatible:
    def test_it_is_a_runtime_warning(self):
        """Every existing filter and `pytest.warns(RuntimeWarning)` must still
        match, or this change breaks callers silently."""
        assert issubclass(MeshQualityWarning, RuntimeWarning)

    def test_its_text_is_unchanged(self):
        w = MeshQualityWarning("the sentence", kind=diagnostics.MESH_GRADING, value=1.0)
        assert str(w) == "the sentence"

    def test_an_existing_catch_still_sees_it(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            diagnostics.warn("x", kind=diagnostics.MESH_GRADING, value=1.0)
        assert isinstance(caught[0].message, RuntimeWarning)
        assert str(caught[0].message) == "x"


class TestTheKindIsGuarded:
    def test_an_unlisted_kind_is_refused(self):
        """An unlisted kind would silently form a group of its own, which is
        the failure this key exists to prevent."""
        with pytest.raises(ValueError, match="unknown mesh-quality kind"):
            diagnostics.warn("x", kind="typo_grading")

    def test_an_empty_kind_is_refused(self):
        with pytest.raises(ValueError):
            MeshQualityWarning("x", kind="")

    def test_the_message_names_the_valid_kinds(self):
        with pytest.raises(ValueError) as caught:
            diagnostics.warn("x", kind="nope")
        for kind in diagnostics.KINDS:
            assert kind in str(caught.value)


class TestTheCapStillAppliesAfterGrouping:
    def test_grouping_runs_first_so_the_cap_rarely_fires(self):
        """The point of the structure: 40 warnings of two kinds is two lines,
        not a truncated six."""
        def many():
            for i in range(20):
                diagnostics.warn("a", kind=diagnostics.MESH_GRADING, value=i)
                diagnostics.warn("b", kind=diagnostics.ELEMENT_OVERSHOOT, value=i)
            return None

        notes = _capture(many)
        assert len(notes) == 2
        assert not any("further distinct" in n for n in notes)

    def test_many_distinct_kinds_still_hit_the_cap(self):
        """The cap is not removed — it is just no longer the first line of
        defence."""
        def lots():
            for i in range(ws.SOLVER_NOTE_LIMIT + 3):
                warnings.warn(f"distinct note {i}", RuntimeWarning)
            return None

        notes = _capture(lots)
        assert len(notes) == ws.SOLVER_NOTE_LIMIT + 1
        assert "3 further distinct solver warnings" in notes[-1]


@pytest.mark.slow
class TestTheRealMesherEmitsStructuredWarnings:
    def test_the_grading_and_overshoot_checks_carry_their_kinds(self):
        import softcad as sc
        from softcad.materials import Material
        from softcad.materials import field as mfield
        from softcad.sim.tier2 import conforming_tetmesh

        beam = sc.box((12, 20, 80), center=(0, 0, 40)).with_material(
            mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            conforming_tetmesh(beam, surface_resolution=64,
                               target_elements=500, quality=True)

        kinds = {getattr(w.message, "kind", None) for w in caught}
        assert diagnostics.MESH_GRADING in kinds
        assert diagnostics.ELEMENT_OVERSHOOT in kinds

    def test_the_grading_value_is_the_concentration_it_measured(self):
        """Not a placeholder: the number in the attribute must be the number
        the check actually used, or a grouped range is fiction."""
        import softcad as sc
        from softcad.materials import Material
        from softcad.materials import field as mfield
        from softcad.sim.tier2 import conforming_tetmesh, volume_concentration

        beam = sc.box((12, 20, 80), center=(0, 0, 40)).with_material(
            mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mesh = conforming_tetmesh(beam, surface_resolution=64,
                                      target_elements=500, quality=True)

        grading = next(w.message for w in caught
                       if getattr(w.message, "kind", None) == diagnostics.MESH_GRADING)
        assert grading.value == pytest.approx(
            volume_concentration(mesh.vertices, mesh.tets), abs=1e-9)
