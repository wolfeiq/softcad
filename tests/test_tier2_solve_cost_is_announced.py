"""A Tier 2 mesh that will take minutes to solve now says so before it starts.

Session 2.62 recorded, without fixing it: `solve_accurate`'s default
`target_elements=6000` ran past 25 minutes without finishing a single solve,
while the application overrides it to 500. Nothing warned. Meshing is not the
expensive half — it returns in about a second either way — so a caller taking
the library default got a mesh instantly and then an unexplained wait with no
signal distinguishing "slow" from "hung".

Measured on the reference 80mm cantilever at `surface_resolution=64`:

    target_elements=500    19187 elements   mesh 1s
    target_elements=6000   37254 elements   mesh 1s

37254 is larger than any point in `MEASURED_SOLVE_COST`, whose top entry is
28557 elements at 373s. The cost grows faster than the count — 1.6x the
elements from 17601 to 28557 costs 3.8x the time — so past that the honest
statement is "minutes, not seconds".

The default is deliberately unchanged: a caller may legitimately want the finer
mesh, and moving a public default's cost and accuracy profile is a product
decision rather than a fire's. It simply no longer happens silently.
"""

import warnings

import pytest

import softcad as sc
from softcad.materials import Material
from softcad.materials import field as mfield
from softcad.sim.tier2 import (
    MEASURED_SOLVE_COST,
    SLOW_SOLVE_ELEMENTS,
    conforming_tetmesh,
)


def _beam():
    return sc.box((12, 20, 80), center=(0, 0, 40)).with_material(
        mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    )


def _warnings_from(**kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mesh = conforming_tetmesh(_beam(), **kwargs)
    return mesh, [str(w.message) for w in caught]


class TestTheThresholdIsWhereTheMeasurementsPutIt:
    def test_it_sits_below_the_first_six_minute_point(self):
        """28557 elements measured 373s. A threshold above that would only
        warn once the wait had already happened."""
        assert SLOW_SOLVE_ELEMENTS < max(MEASURED_SOLVE_COST)
        assert MEASURED_SOLVE_COST[max(MEASURED_SOLVE_COST)] > 300

    def test_it_sits_above_the_applications_own_mesh(self):
        """`api/ws.py` uses target_elements=500, which builds 19187 elements.

        This was justified as "warning on the interactive path every solve
        would train the user to ignore the warning", on the assumption that
        19187 elements was fast because it sits below the 28557/373s anchor.
        **That assumption was wrong**: 2.67 measured that mesh at 588 seconds,
        the slowest configuration in the module. The threshold is kept — it
        catches the 37254-element mesh it was written for — but it is no
        longer claimed to leave only fast solves quiet, and `MESH_GRADING_WARN`
        is what actually fires on the application's path.
        """
        assert SLOW_SOLVE_ELEMENTS > 19187

    def test_element_count_is_not_the_cost_model(self):
        """The refutation, as a measurement rather than a note. 19187 elements
        cost 588s where 17601 cost 117s — 9% more elements, 5x the time — so
        no threshold on count alone can separate fast from slow."""
        from softcad.sim.tier2 import APP_CONFIGURATION_COST

        _, _, _, mid = APP_CONFIGURATION_COST[48]
        big_n, _, _, big = APP_CONFIGURATION_COST[64]
        mid_n = APP_CONFIGURATION_COST[48][0]
        assert big_n / mid_n < 1.15
        assert big / mid > 4.0

    def test_the_cost_table_grows_faster_than_the_element_count(self):
        """The reason a count alone is not an answer: it is not linear."""
        elements = sorted(MEASURED_SOLVE_COST)
        big, small = elements[-1], elements[-2]
        element_ratio = big / small
        time_ratio = MEASURED_SOLVE_COST[big] / MEASURED_SOLVE_COST[small]
        assert time_ratio > 2 * element_ratio


@pytest.mark.slow
class TestItFiresOnTheDefaultAndNotOnTheApplicationPath:
    def test_the_library_default_warns(self):
        """target_elements=6000 — the default nothing in the product uses."""
        mesh, messages = _warnings_from(surface_resolution=64, target_elements=6000)
        assert len(mesh.tets) > SLOW_SOLVE_ELEMENTS
        assert any("stops being interactive" in m for m in messages), messages

    def test_the_warning_names_a_way_out(self):
        _, messages = _warnings_from(surface_resolution=64, target_elements=6000)
        slow = next(m for m in messages if "stops being interactive" in m)
        assert "target_elements" in slow
        assert "the application uses 500" in slow

    def test_the_warning_states_measured_cost_rather_than_predicting_one(self):
        """Timings are machine- and part-specific. The warning cites the
        anchor it measured; it does not extrapolate a number for this part."""
        _, messages = _warnings_from(surface_resolution=64, target_elements=6000)
        slow = next(m for m in messages if "stops being interactive" in m)
        assert "28557" in slow and "373s" in slow
        assert "minutes, not" in slow

    def test_the_application_path_stays_quiet(self):
        """target_elements=500 builds 19187 elements — under the threshold."""
        mesh, messages = _warnings_from(surface_resolution=64, target_elements=500)
        assert len(mesh.tets) < SLOW_SOLVE_ELEMENTS
        assert not any("stops being interactive" in m for m in messages), messages
