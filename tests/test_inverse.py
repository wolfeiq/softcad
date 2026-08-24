"""Running the design loop backwards — and the three ways it lies.

A root-finder always returns a number; it cannot fail loudly. These pin the
guards that decide whether the number means anything: was the target
reachable, is the root determined against the response's own noise, and was
the response monotone enough for bisection's single-root assumption to hold.
"""

import numpy as np
import pytest

from softcad.sim.inverse import MAX_RELATIVE_UNCERTAINTY, solve_for_target


def test_finds_a_known_root():
    """Bounds chosen so bisection cannot land on the answer exactly.

    With (2, 10) the midpoints are 6 then 4.0, so a test of `5/t**3` at
    t=4 passes to machine precision by arithmetic accident rather than by
    the method working. (1.7, 11.3) has no such luck in it.
    """
    target = 5.0 / 4.0 ** 3
    r = solve_for_target(lambda t: 5.0 / t ** 3, target, (1.7, 11.3),
                         parameter="thickness", response_noise=0.002,
                         tolerance=0.002)
    assert r.value == pytest.approx(4.0, abs=0.01)
    assert r.trustworthy
    # the band must contain the truth — that is what makes it a band
    assert abs(r.value - 4.0) < r.uncertainty


def test_finds_a_root_of_a_rising_response():
    """Bisection must not assume the response falls with the parameter."""
    r = solve_for_target(lambda t: 2.0 * t, 7.0, (0.0, 10.0),
                         response_noise=0.001, tolerance=0.001)
    assert r.value == pytest.approx(3.5, abs=0.01)


def test_an_unreachable_target_refuses_instead_of_clamping():
    """The failure this module exists for. A root-finder handed an
    impossible target walks to an endpoint and returns it, and an endpoint
    is indistinguishable from a solution."""
    with pytest.raises(ValueError, match="not achievable"):
        solve_for_target(lambda t: 5.0 / t ** 3, 99.0, (2.0, 10.0),
                         parameter="thickness")


def test_the_refusal_names_the_achievable_range():
    """"Between 0.005 and 0.625" is actionable; "failed" is not."""
    with pytest.raises(ValueError) as excinfo:
        solve_for_target(lambda t: 5.0 / t ** 3, 99.0, (2.0, 10.0))
    message = str(excinfo.value)
    assert "0.005" in message and "0.625" in message


def test_a_flat_response_does_not_determine_the_parameter():
    """A root exists and bisection will find one, but with the response
    barely moving the parameter is not pinned by it. The bracket can be
    made as tight as you like; that is precision manufactured, not found."""
    r = solve_for_target(lambda t: 1.0 + 1e-5 * t, 1.00005, (1.0, 10.0),
                         parameter="thickness", response_noise=0.01)
    assert r.relative_uncertainty > MAX_RELATIVE_UNCERTAINTY
    assert not r.trustworthy
    assert r.noise_limited          # stopped early rather than bisecting noise


def test_a_flat_response_stops_early_instead_of_burning_solves():
    """Each evaluation is a full solve, so recognising an undetermined root
    early is a cost result as well as an honesty one."""
    calls = []

    def response(t):
        calls.append(t)
        return 1.0 + 1e-5 * t

    solve_for_target(response, 1.00005, (1.0, 10.0), response_noise=0.01,
                     max_evaluations=24)
    assert len(calls) <= 4


def test_without_a_noise_floor_nothing_is_trustworthy():
    """Same discipline as `SweepResult`: an unmeasured uncertainty is not a
    small one. The root is still computed and still correct — it just does
    not come with a claim about how well it is known."""
    target = 5.0 / 4.0 ** 3
    r = solve_for_target(lambda t: 5.0 / t ** 3, target, (1.7, 11.3),
                         tolerance=0.002)
    assert not np.isfinite(r.uncertainty)
    assert not r.trustworthy
    assert r.value == pytest.approx(4.0, abs=0.01)      # still found


def test_a_response_that_turns_around_is_flagged():
    """`(t-3)^2` on (0, 10) straddles a target of 20 at its ends but dips to
    zero in between, so bisection's single-root assumption does not hold.
    It happens to find the right root here — 7.46 against a true 7.472 —
    which is exactly why the flag is needed: the answer looks fine."""
    r = solve_for_target(lambda t: (t - 3.0) ** 2, 20.0, (0.0, 10.0),
                         parameter="t", response_noise=0.001)
    assert not r.monotone
    assert not r.trustworthy
    assert r.value == pytest.approx(3 + 20 ** 0.5, abs=0.05)   # right anyway


def test_achieved_is_a_value_the_solver_really_produced():
    """`value` is inferred; `achieved` is measured. Reporting an
    interpolated response would mean quoting a number no solve produced."""
    seen = []

    def response(t):
        seen.append(t)
        return 5.0 / t ** 3

    r = solve_for_target(response, 5.0 / 4.0 ** 3, (1.7, 11.3),
                         response_noise=0.002, tolerance=0.002)
    assert r.value in seen
    assert r.achieved == pytest.approx(5.0 / r.value ** 3)


def test_rejects_inverted_bounds():
    with pytest.raises(ValueError, match="bounds must increase"):
        solve_for_target(lambda t: t, 1.0, (10.0, 2.0))


@pytest.mark.solve
def test_a_real_cross_resolution_round_trip_lands_inside_its_own_band():
    """The check that matters: does the stated uncertainty contain the truth?

    The target is taken from a **resolution-10** solve at 14mm and the
    search runs at **resolution 8**, so the true answer is genuinely
    perturbed by discretisation — the real situation, where the target comes
    from a spec and the solver has its own error. Taking the target from the
    same resolution would make the answer exact by construction and prove
    nothing about the band.

    Measured: found **13.25mm** against a true 14.0 in 7 evaluations, an
    error of 0.75mm inside a stated band of 0.96mm.

    The error is **systematic, not scatter**. Resolution 8 is stiffer than
    resolution 10 (1.0705 against 1.2286 at 14mm), so reaching a target set
    by the finer mesh requires handing the coarser solver a *thinner* beam.
    The search therefore sits consistently below the truth rather than
    wandering about it, which is why the noise figure passed here is the
    largest local disagreement (0.182) and not the one at the root (0.148):
    the first leaves 22% of the band spare, the second only 9%.
    """
    import softcad as sc
    from softcad.materials import field as mfield
    from softcad.materials.model import Material
    from softcad.sim import AppliedLoad, FixedSupport, Selector
    from softcad.sim.tetmesh import tetrahedralize
    from softcad.sim.xpbd import XPBDSolver

    material = Material(name="m", E=3.0e5, nu=0.45, rho=1070.0)

    def solve_at(thickness, resolution):
        beam = sc.box((thickness, 20, 70), center=(0, 0, 35)).with_material(
            mfield.uniform(material)
        )
        bcs = [
            FixedSupport(Selector("half_space", {"axis": "z", "value": 6.0, "side": "below"})),
            AppliedLoad(Selector("half_space", {"axis": "z", "value": 64.0, "side": "above"}),
                        force=(0.02, 0, 0)),
        ]
        solver = XPBDSolver(tetrahedralize(beam, resolution=resolution), bcs, quality="preview")
        solver.field = beam
        return float(solver.solve_to_rest(max_steps=80).max_displacement)

    true_thickness = 14.0
    target = solve_at(true_thickness, 10)

    # Largest measured local disagreement near the root (at 12mm), not the
    # sweep-wide 0.29 which is dominated by the 8mm end where a coarse mesh
    # resolves the wall badly, and not the 0.148 at the root itself — see
    # the docstring on why the conservative figure is the right one.
    noise = 0.1823

    r = solve_for_target(lambda t: solve_at(t, 8), target, (8.0, 22.0),
                         parameter="thickness", response_noise=noise,
                         tolerance=0.02, max_evaluations=10)

    assert abs(r.value - true_thickness) < r.uncertainty      # band holds
    assert r.value == pytest.approx(13.25, abs=0.5)
    assert r.monotone
    assert r.noise_limited          # stopped where the noise stopped it
    assert r.trustworthy            # 7.3% uncertainty, inside the 10% bar

    # the recovered thickness is biased LOW, not scattered: a stiffer mesh
    # needs a thinner beam to reach the same deflection
    assert r.value < true_thickness
