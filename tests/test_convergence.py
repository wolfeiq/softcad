"""Refine until the answer stops moving — and check it really stopped.

Every accuracy figure in this project is quoted against a closed form, which
works only where one exists. For a real part there is none, and a
convergence study is the honest substitute: necessary, not sufficient, since
a systematically wrong formulation converges beautifully to the wrong number.
"""

import numpy as np
import pytest

from softcad.sim.convergence import CONVERGED_CHANGE, convergence_study


def test_recovers_the_order_and_limit_of_a_known_sequence():
    """Error ~ h^2 with each refinement halving h: successive differences
    must fall by 4, and Richardson must land on the true limit."""
    limit = 7.0
    report = convergence_study(lambda n: limit - 12.0 / n ** 2, [4, 8, 16, 32])

    assert report.order == pytest.approx(2.0, abs=0.02)
    assert report.extrapolated == pytest.approx(limit, abs=1e-6)
    assert report.converged and report.monotone


def test_first_order_convergence_is_reported_as_such():
    """A stair-stepped boundary converges at first order however fine the
    mesh gets, so the reported order is a check on the *formulation* rather
    than on the mesh — p far from 2 means something other than element size
    is limiting the answer."""
    report = convergence_study(lambda n: 7.0 - 3.0 / n, [4, 8, 16, 32])
    assert report.order == pytest.approx(1.0, abs=0.02)


def test_a_wandering_sequence_is_not_reported_as_converged():
    """The failure this module exists to catch.

    Values 5.0, 9.0, 5.2, 5.21 give changes of 0.44, 0.73, 0.002 — the last
    one clears any reasonable threshold while the sequence plainly is not
    converging. Testing only the final change would call that settled, which
    reads exactly like a converged answer.
    """
    values = iter([5.0, 9.0, 5.2, 5.21])
    report = convergence_study(lambda n: next(values), [4, 8, 16, 32])

    assert report.changes[-1] < CONVERGED_CHANGE      # the trap
    assert not report.monotone
    assert not report.converged                        # ... and it is refused
    # extrapolating from a wandering sequence would be a confident number
    # with nothing behind it, so it falls back to the last value
    assert report.extrapolated == report.values[-1]


def test_study_rejects_input_that_would_make_the_report_meaningless():
    with pytest.raises(ValueError, match="at least two"):
        convergence_study(lambda n: 1.0, [8])
    with pytest.raises(ValueError, match="strictly increase"):
        convergence_study(lambda n: 1.0, [16, 8, 32])


@pytest.mark.solve
def test_a_real_cantilever_converges_under_refinement():
    """The study on an actual solve. A cantilever refined 6 -> 14 must settle,
    and the observed order says what is limiting it: Tier 1 stair-steps its
    boundary, so first-order behaviour here is the expected answer rather
    than a defect, and it is why the tier's accuracy is quoted as a band
    (0.36-0.56 of closed form) rather than as a number.
    """
    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    beam = sc.box((12, 20, 70), center=(0, 0, 35)).with_material(
        mfield.uniform(Material(name="m", E=3.0e5, nu=0.45, rho=1070.0))
    )
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 64.0, "side": "above"}),
                    force=(0.05, 0, 0)),
    ]

    def solve_at(resolution):
        mesh = tetrahedralize(beam, resolution=resolution)
        solver = XPBDSolver(mesh, bcs, quality="preview")
        solver.field = beam
        return float(solver.solve_to_rest(max_steps=60).max_displacement)

    report = convergence_study(solve_at, [6, 8, 10, 14])

    # the answer must move less as the mesh refines, whatever the limit is
    assert report.changes[-1] < report.changes[0], f"not settling: {report.changes}"
    # and stay physical throughout
    assert np.all(report.values > 0)
