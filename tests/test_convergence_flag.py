"""What `Tier2Result.converged` means, and why it stopped being scipy's opinion.

A status flag that is wrong is worse than no flag: a caller who checks it
either rejects good answers or accepts truncated ones. Measured on one
cantilever, scipy's `success` did the first.
"""

import numpy as np
import pytest

from softcad.sim.tier2 import CONVERGED_RESIDUAL_FRACTION, _converged

APPLIED = 0.05          # N, the load in the measurements below


# (label, residual force in N, scipy's success, what it should be)
MEASURED = [
    ("tier2 neo-Hookean, 21 iters", 1.100e-10, False, True),
    ("tier2 ogden, 20 iters", 4.501e-09, False, True),
    ("p2 neo-Hookean, 32 iters", 4.866e-09, False, True),
    ("p2 ogden, 32 iters", 2.987e-09, True, True),
    ("tier2 truncated at 2", 3.040e-01, False, False),
    ("tier2 truncated at 6", 3.730e-02, False, False),
    ("p2 truncated at 2", 1.671e-01, False, False),
    ("p2 truncated at 8", 1.457e-02, False, False),
]


@pytest.mark.parametrize("label,residual,scipy_success,expected", MEASURED)
def test_the_residual_classifies_what_scipy_could_not(label, residual,
                                                      scipy_success, expected):
    assert _converged(residual, APPLIED) is expected, label


def test_scipy_success_was_measured_to_be_noise():
    """The reason for replacing it rather than combining with it.

    Across eight solves it is True exactly once — on one of the *converged*
    runs, while three equally converged ones report False — and it never
    distinguishes a converged solve from one stopped after two iterations.
    Newton-CG reports precision loss on a problem it has solved to 1e-9 of
    the applied load.
    """
    converged = [row for row in MEASURED if row[3]]
    truncated = [row for row in MEASURED if not row[3]]

    # it rejects good answers
    assert sum(1 for _, _, ok, _ in converged if ok) == 1
    assert len(converged) == 4
    # and carries no signal at all on the truncated ones
    assert not any(ok for _, _, ok, _ in truncated)


def test_the_two_groups_are_separated_by_orders_of_magnitude():
    """So the threshold is not delicate — anything from 1e-6 to 1e-2 works,
    and 1e-3 is picked because "under 0.1% of the applied load" is a
    statement about the physics."""
    converged = max(r / APPLIED for _, r, _, ok in MEASURED if ok)
    truncated = min(r / APPLIED for _, r, _, ok in MEASURED if not ok)

    assert converged < 1e-6
    assert truncated > 1e-2
    assert truncated / converged > 1e5
    assert converged < CONVERGED_RESIDUAL_FRACTION < truncated


def test_a_non_finite_residual_is_not_convergence():
    assert _converged(float("nan"), APPLIED) is False
    assert _converged(float("inf"), APPLIED) is False


def test_a_zero_applied_load_does_not_divide_by_zero():
    """Gravity-only or displacement-driven problems have no applied force to
    scale against; the floor keeps the comparison meaningful instead of
    raising."""
    assert _converged(1e-15, 0.0) is True
    assert _converged(1.0, 0.0) is False


def test_the_criterion_is_one_definition_used_by_both_solvers():
    """Same lesson as `_stiffness_scale`: the previous duplicate diverged."""
    import inspect

    from softcad.sim import p2

    source = inspect.getsource(p2)
    assert "_converged(residual_force, force_scale)" in source
    assert "converged=bool(result.success)" not in source


@pytest.mark.solve
def test_a_real_solve_reports_convergence_by_its_residual():
    """End to end: a converged solve says so, a truncated one does not, and
    the flag now agrees with the physics on both tiers.

    Before this change the first of these reported `converged=False` with an
    unbalanced force of 2.2e-9 of the applied load.
    """
    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.tier2 import solve_static

    material = Material(name="m", E=1.5e5, nu=0.45, rho=1070.0)
    beam = sc.box((10, 20, 60), center=(0, 0, 30)).with_material(
        mfield.uniform(material))
    mesh = tetrahedralize(beam, resolution=5)
    bcs = [
        FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
        AppliedLoad(Selector("half_space", {"axis": "z", "value": 54.0, "side": "above"}),
                    force=(APPLIED, 0, 0)),
    ]

    full = solve_static(mesh, bcs, model="neo_hookean", coeffs={"C10": 2.5e4})
    assert full.converged
    assert full.gradient_norm < CONVERGED_RESIDUAL_FRACTION * APPLIED

    stopped = solve_static(mesh, bcs, model="neo_hookean", coeffs={"C10": 2.5e4},
                           max_iterations=2)
    assert not stopped.converged

    # What "truncated" means has to be stated in a solver-independent way. The
    # obvious proxy -- that the residual still exceeds the applied load -- is a
    # property of Newton-CG's line search, not of being unconverged. Measured
    # on this beam at 2 iterations:
    #
    #     method         residual   tip x   of full
    #     Newton-CG      3.04e-01   2.034     48.3%
    #     trust-krylov   9.38e-03   0.340      8.1%
    #
    # trust-krylov takes conservative early steps: it is much *further* from
    # the answer and reports a much smaller residual, so the proxy inverts.
    # Assert the two things actually meant instead -- the residual is far above
    # the convergence bar, and the displacement is nowhere near the answer.
    assert stopped.gradient_norm > 100 * CONVERGED_RESIDUAL_FRACTION * APPLIED
    travelled = (np.abs(stopped.displacement[:, 0]).max()
                 / np.abs(full.displacement[:, 0]).max())
    assert travelled < 0.6
