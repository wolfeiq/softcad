"""Mass properties against closed forms.

Every number here has an exact answer, which is rarer in this repo than it
sounds and is the reason this feature could be built at all: a volume, a
centroid and a density-weighted centre of mass are arithmetic, not physics, so
the tests check a measurement rather than a plausibility.
"""

import numpy as np
import pytest

import softcad as sc
from softcad.fields.ops import union
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.measure import mass_properties

LIGHT = Material(name="light", E=1.0e6, nu=0.45, rho=1000.0)
HEAVY = Material(name="heavy", E=1.0e6, nu=0.45, rho=3000.0)


def test_a_uniform_box_has_its_exact_volume_mass_and_centre():
    """The trivial case, which is also the one the print sampler fails.

    `fab.volume.sample_volume` reports this same bar 17.992% light at
    resolution 64 and 43.998% light at 32, because it counts each boundary cell
    whole from a corner sample. A readout someone will quote as a mass cannot
    be built on that.
    """
    bar = sc.box((60.0, 10.0, 10.0)).with_material(mfield.uniform(LIGHT))
    result = mass_properties(bar, resolution=96)

    assert result.volume_mm3 == pytest.approx(6000.0, rel=2e-3)
    # 6000 mm^3 of a 1000 kg/m^3 material is 6 grams
    assert result.mass_g == pytest.approx(6.0, rel=2e-3)
    assert result.mean_density_kg_m3 == pytest.approx(1000.0, rel=1e-6)
    assert result.centre_of_mass_mm == pytest.approx((0.0, 0.0, 0.0), abs=0.01)
    assert result.contained is True


def test_a_graded_bar_balances_where_its_density_puts_it_not_at_its_middle():
    """The assertion that catches a centroid which forgot to weigh anything.

    A bar graded 1000 -> 3000 kg/m^3 along x has density linear in position, so
    both closed forms are exact: the mass is A*L*(rho_a + rho_b)/2, and the
    centre of mass sits at L*(rho_b - rho_a)/(6*(rho_a + rho_b)) from the
    GEOMETRIC CENTRE, which for this bar is +5.000 mm. The datum matters: from
    the low-density END the same point is 35.000 mm, and the two differ by
    exactly L/2, so quoting one against the other is an easy way to write a
    formula that looks checked.

    An unweighted centroid would answer 0.0 here, and would pass every other
    test in this file.
    """
    bar = sc.box((60.0, 10.0, 10.0)).with_material(
        mfield.gradient(LIGHT, HEAVY, axis="x", start=-30.0, end=30.0))
    result = mass_properties(bar, resolution=160)

    assert result.mass_g == pytest.approx(100.0 * 60.0 * 2000.0 * 1e-6, rel=2e-3)
    assert result.centre_of_mass_mm[0] == pytest.approx(5.0, abs=0.02)
    assert result.centre_of_mass_mm[1] == pytest.approx(0.0, abs=0.02)
    # and the unweighted centroid is still the middle of the box
    assert result.centroid_mm[0] == pytest.approx(0.0, abs=0.02)


def test_a_sphere_and_a_union_hit_their_closed_forms():
    """A curved surface and a hard-`min` union, which is where a partial-cell
    fraction should be weakest.

    The union matters because `fields/ops.py` builds one from a `min`, which
    understates depth inside overlapping solids — the property behind five
    separate findings in `fab/mold.py`. It does not bite here: the seam is a
    curve, so the cells it misjudges vanish as O(h^2) and the bias does not
    accumulate.
    """
    sphere = sc.sphere(10.0)
    assert mass_properties(sphere, resolution=160).volume_mm3 == pytest.approx(
        4.0 / 3.0 * np.pi * 1000.0, rel=1e-3)

    merged = union(sc.box((14.0, 14.0, 14.0)), sc.sphere(10.0))
    assert mass_properties(merged, resolution=160).volume_mm3 == pytest.approx(
        4270.6314, rel=1e-3)


def test_the_error_falls_across_a_wide_gap_but_not_at_every_step():
    """Convergence asserted as a bound plus a wide-gap improvement, because
    step-to-step tightening is measurably false.

    The bar's error runs 0.779, 0.283, 0.439, 0.131, 0.085, 0.018 percent over
    resolutions 32, 48, 64, 96, 160, 200 — it rises between 48 and 64. The
    linear fraction is exact only where the surface cuts a cell near its
    centre, so the error oscillates inside a shrinking envelope. Two earlier
    drafts of this feature asserted a monotone ladder; it fails on a correct
    implementation, which is the sort of test that gets deleted later for
    flaking rather than read.
    """
    bar = sc.box((60.0, 10.0, 10.0))
    errors = {res: abs(mass_properties(bar, resolution=res).volume_mm3 - 6000.0) / 6000.0
              for res in (32, 96, 160)}

    for res, error in errors.items():
        assert error < 0.01, f"resolution {res} is outside the envelope at {error:.4%}"
    assert errors[160] < errors[32] / 5.0, (
        f"a wide gap must improve: {errors[32]:.4%} at 32 against "
        f"{errors[160]:.4%} at 160")


def test_a_part_the_bounds_clip_says_so_instead_of_reporting_a_number():
    """The failure this integrator exists to prevent: silently low, no error.

    Deliberately supplied bounds stop at x=32, while the 0.4mm fin reaches x=70.
    Supported automatic bounds now include the fin, so use explicit clipping
    to exercise the shell warning independently of automatic domain coverage.

    So the outer shell of the grid is checked, and a shell holding part of the
    solid means the box clipped. `contained` is False here and stays False:
    growth doubles the margin from two cells to thirty-two and the fin is far
    past that.
    That is the honest answer rather than a recoverable one, and it is why the
    flag exists instead of a silent retry.
    """
    fin = union(sc.box((60.0, 10.0, 10.0)),
                sc.box((100.0, 0.4, 10.0), center=(20.0, 0.0, 0.0)))

    clipped = mass_properties(fin, resolution=64,
                              bounds=((-32, -6, -6), (32, 6, 6)))
    assert clipped.contained is False, (
        "the bounds cut the fin off; the shell check must notice")

    # given bounds that do contain it, the number is usable — loosely, because
    # a 0.4mm fin is thinner than the 0.65mm cell at this resolution and a
    # cell whose centre sits just outside a thin wall still reads a fraction
    held = mass_properties(fin, resolution=160, bounds=((-32.0, -6.0, -6.0),
                                                       (72.0, 6.0, 6.0)))
    assert held.contained is True
    assert held.volume_mm3 == pytest.approx(6160.0, rel=0.02)


def test_a_strut_thin_in_two_axes_does_not_pass_the_containment_check():
    """The hole the shell test had, and the reason it reads the SDF now.

    `clip(0.5 - d/h, 0, 1)` is zero unless a cell CENTRE lies within half a
    cell of the solid. A strut thin in ONE axis always has centres near it; one
    thin in TWO sits between four of them and registers nothing. So a 0.25mm
    square strut whose tip sits 37mm past the sampled box contributed nothing
    to the volume AND left the shell reading empty — the readout certified
    itself on a part with most of a limb outside the box.

    The shell now asks whether any point of a shell cell could be solid, which
    for a cubic cell is the SDF against `sqrt(3)/2 * h` from its centre.
    """
    bar = sc.box((60.0, 10.0, 10.0))
    strut = union(bar, sc.box((100.0, 0.25, 0.25), center=(20.0, 0.0, 0.0)))
    inside_box = ((-32.0, -6.0, -6.0), (32.0, 6.0, 6.0))

    clipped = mass_properties(strut, resolution=64, bounds=inside_box)
    assert clipped.contained is False, (
        "37mm of strut is outside this box; the shell must say so")
    # and it really is invisible to the integral, which is why the shell is the
    # only thing that could have caught it
    assert clipped.volume_mm3 == pytest.approx(6000.0, abs=0.5), (
        "the strut contributes nothing at this cell size — that is the point")


def test_the_seed_parts_are_not_all_declared_unbounded():
    """The other pole: a shell test that fires on everything is a mute button.

    The threshold is `sqrt(3)/2 * h` from a cell centre, which is conservative
    by construction — so the risk is not that it misses things, it is that it
    catches everything. A plain box and all seven seeds must read contained.
    """
    from softcad.api.seeds import SEEDS

    plain = mass_properties(sc.box((60.0, 10.0, 10.0)), resolution=64)
    assert plain.contained is True, "a plain box is not unbounded"
    assert plain.cell_mm > 0.0, "the resolvability condition travels with the result"

    for name, build in sorted(SEEDS.items()):
        result = mass_properties(build().compile(), resolution=64)
        assert result.contained is True, (
            f"seed {name} reported unbounded; the threshold is too aggressive")


def test_an_unclipped_part_is_integrated_once_rather_than_twice(monkeypatch):
    """What the two-cell starting margin actually buys, which is not correctness.

    The task prescribing this change said the margin "is not optional" and that
    at one cell every seed part reports unbounded. That was measured on the
    PREDICATE in isolation. Measured through the function it is false: the
    growth loop recovers, every seed still ends `contained=True` at one cell,
    and the only difference is a second integration — 2 passes against 1 on all
    seven seeds. On graded_finger that is about 6.6s at one cell against 5.3s
    at two, in fresh processes with threads pinned -- the 1.3s difference
    reproduces while the absolute pair moves with cache warmth.

    So the thing to pin is the cost, not a correctness claim that does not hold.
    A mutation dropping the margin to one cell makes this test fail and leaves
    every other test in the file green, which is exactly the shape of the real
    difference.
    """
    import softcad.measure as measure

    passes = {"n": 0}
    original = measure._integrate

    def counting(*args, **kwargs):
        passes["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(measure, "_integrate", counting)
    result = measure.mass_properties(sc.box((60.0, 10.0, 10.0)), resolution=64)

    assert result.contained is True
    assert passes["n"] == 1, (
        f"a part nothing clipped was integrated {passes['n']} times; the "
        "starting margin is too small and every call pays for the retry")


def test_an_allocation_past_the_cap_is_refused_rather_than_quietly_shrunk():
    """The entry allocation was never checked — only the next growth was.

    Clamping the resolution instead would contradict this module's own rule
    that the cell size never changes once chosen: a caller who asked for a fine
    grid would silently get a coarse one. There is no volume to return without
    allocating, so it raises and says what to change.
    """
    with pytest.raises(ValueError, match="cells"):
        mass_properties(sc.box((60.0, 10.0, 10.0)), resolution=4000)


def test_a_part_with_no_material_reports_volume_and_no_mass():
    """`Field.material` defaults to None, and a default density would be a
    number nobody chose reported as though someone had."""
    plain = sc.box((10.0, 10.0, 10.0))
    result = mass_properties(plain, resolution=64)

    assert result.volume_mm3 == pytest.approx(1000.0, rel=5e-3)
    assert result.mass_g is None
    assert result.centre_of_mass_mm is None
    assert result.mean_density_kg_m3 is None
    assert result.has_material is False
