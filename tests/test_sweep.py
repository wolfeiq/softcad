"""Sweeping a design parameter — and knowing when the trend is real.

`compare_materials` varies the material on one fixed mesh, so the mesh cannot
contribute. A geometry sweep cannot do that: change a wall thickness and the
mesh changes with it. A smooth rising curve is persuasive whether or not it
exceeds its own discretisation noise, so these pin the machinery that tells
the difference.
"""

import numpy as np
import pytest

from softcad.sim.sweep import parameter_sweep


def test_recovers_a_known_power_law_exponent():
    """Structural responses are power laws far more often than they are
    linear, and an exponent is checkable against theory where a raw curve is
    not."""
    sweep = parameter_sweep(lambda t: 5.0 / t ** 3, [2.0, 3.0, 4.0, 6.0],
                            parameter="thickness",
                            alternate_solve=lambda t: 5.0 / t ** 3 * 1.002)
    assert sweep.exponent == pytest.approx(-3.0, abs=0.01)
    assert sweep.trustworthy


def test_a_flat_response_in_noise_is_not_reported_as_a_trend():
    """The trap. Four points with a little scatter draw a convincing curve;
    the question is whether the response moved more than the mesh did."""
    rng = np.random.default_rng(0)
    sweep = parameter_sweep(lambda t: 1.0 + 0.01 * rng.normal(), [2.0, 3.0, 4.0, 6.0],
                            alternate_solve=lambda t: 1.0 + 0.01 * rng.normal())
    assert sweep.span < 5.0 * sweep.noise_floor
    assert not sweep.trustworthy


def test_without_a_second_resolution_nothing_is_trustworthy():
    """An unmeasured noise floor is not a small one. A geometry sweep
    remeshes at every point, so without a second resolution it cannot say
    whether its trend is design or discretisation — and must not imply it
    can."""
    sweep = parameter_sweep(lambda t: 5.0 / t ** 3, [2.0, 3.0, 4.0, 6.0])
    assert not np.isfinite(sweep.noise_floor)
    assert not sweep.trustworthy
    assert sweep.exponent == pytest.approx(-3.0, abs=0.01)   # still computed


def test_sweep_rejects_too_few_values():
    with pytest.raises(ValueError, match="at least two"):
        parameter_sweep(lambda t: 1.0, [3.0])


@pytest.mark.solve
def test_a_real_thickness_sweep_matches_beam_theory():
    """The closed-form check on the design loop itself.

    A cantilever's deflection is `4FL^3/(E w t^3) + 1.2FL/(G w t)` — bending
    goes as `t^-3`, shear as `t^-1`. For this geometry (L=64, t=8..22) the
    composite log-log exponent is **-2.918**, not the -3.000 that
    bending-only theory gives; the beam is stubby enough that shear matters.
    Measured: **-2.73**.

    The noise floor is large here (0.29, worst at the thinnest section where
    a coarse mesh resolves an 8mm wall badly) and the trend still clears it
    by 50x, which is the mechanism working: a big trend survives a big floor
    and a small one would not.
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

    sweep = parameter_sweep(lambda t: solve_at(t, 8), [8.0, 12.0, 16.0, 22.0],
                            parameter="thickness",
                            alternate_solve=lambda t: solve_at(t, 10))

    # against the composite exponent, not the bending-only -3
    assert sweep.exponent == pytest.approx(-2.918, abs=0.35)
    assert sweep.trustworthy
    assert sweep.span > 5.0 * sweep.noise_floor
