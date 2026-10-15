"""The report is where uncertainty gets laundered, so these test the laundry.

Every module in this project attaches limits to its numbers. A report is
where a value gets copied under a title, beside a unit, into a clean table —
and nothing in that table remembers the noise floor was never measured.
These pin the guards that stop it.
"""

import re

import numpy as np
import pytest

import softcad as sc
from softcad.materials import field as mfield
from softcad.materials.model import Material
from softcad.report import (
    TIER_ENVELOPES,
    UNCHECKED_MARK,
    UNVERIFIED_MARK,
    Quantity,
    Report,
    fill_quantities,
    inverse_quantities,
    strain_quantities,
    sweep_quantities,
)
from softcad.sim.inverse import solve_for_target
from softcad.sim.pneumatic import fill_report
from softcad.sim.strain import strain_report
from softcad.sim.sweep import parameter_sweep
from softcad.sim.tetmesh import tetrahedralize


@pytest.fixture(scope="module")
def strained():
    """A real strain report with no second resolution, so its magnitude is
    genuinely unverified rather than made so for the test."""
    material = Material(name="m", E=3.0e5, nu=0.45, rho=1070.0)
    part = sc.box((10, 10, 40), center=(0, 0, 20)).with_material(mfield.uniform(material))
    mesh = tetrahedralize(part, resolution=8)
    lam = 1.2
    positions = mesh.vertices * np.array([lam, 1 / np.sqrt(lam), 1 / np.sqrt(lam)])
    return mesh, positions


def _quantity(**kwargs):
    base = dict(name="q", value=1.0, unit="mm", basis="a stated basis")
    base.update(kwargs)
    return Quantity(**base)


def test_a_number_without_a_basis_is_refused():
    """The central guard. There is no way to put a bare float in a report."""
    with pytest.raises(ValueError, match="no basis"):
        _quantity(basis="")
    with pytest.raises(ValueError, match="no basis"):
        _quantity(basis="   ")


def test_a_non_finite_value_is_refused():
    with pytest.raises(ValueError, match="not a\n?.*reportable|reportable"):
        _quantity(value=float("nan"))


def test_unchecked_is_not_the_same_as_verified():
    """`None` means nobody looked. Treating it as acceptable is the same
    mistake as treating an unmeasured noise floor as a small one."""
    unchecked = _quantity(trustworthy=None)
    assert not unchecked.qualified
    assert unchecked.mark == UNCHECKED_MARK

    failed = _quantity(trustworthy=False)
    assert not failed.qualified
    assert failed.mark == UNVERIFIED_MARK

    passed = _quantity(trustworthy=True)
    assert passed.qualified
    assert passed.mark == ""


def test_an_empty_report_is_not_certifiable():
    """A vacuous `all()` would make the emptiest possible document the most
    certifiable one."""
    assert not Report(title="nothing", tier="tier1").certifiable


def test_a_report_needs_a_tier_with_a_measured_envelope():
    with pytest.raises(ValueError, match="unknown tier"):
        Report(title="x", tier="tier3")
    with pytest.raises(ValueError, match="unknown tier"):
        Report(title="x", tier="")


def test_values_survive_rendering():
    """No transcription drift. A fixed decimal format would print 0.000 for
    a small strain and destroy the number silently, which is why the
    renderer uses %.6g."""
    values = [0.01148, 7.1058475e-06, 1.2286, 385.07, 1e-12, 123456.789]
    for value in values:
        quantity = _quantity(value=value, trustworthy=True)
        parsed = float(quantity.rendered_value())
        assert abs(parsed - value) / abs(value) < 1e-5


def test_every_unqualified_quantity_is_marked_on_its_own_line():
    """The laundering invariance.

    A footnote does not travel with a copied table row, and a table skimmed
    for numbers is read line by line. So the mark must appear on the same
    line as the value — and must *not* appear when the quantity is verified,
    or the marks stop meaning anything.
    """
    quantities = [
        _quantity(name="verified", trustworthy=True),
        _quantity(name="failed", trustworthy=False),
        _quantity(name="unchecked", trustworthy=None),
    ]
    report = Report(title="t", tier="tier1", quantities=quantities)
    markdown = report.to_markdown()

    for quantity in quantities:
        rows = [line for line in markdown.splitlines()
                if line.startswith(f"| {quantity.name} |")]
        assert len(rows) == 1
        marked = "UNVERIFIED" in rows[0] or "NOT CHECKED" in rows[0]
        assert marked is (not quantity.qualified)


def test_an_uncertifiable_report_says_so_before_the_numbers():
    """The warning has to precede the results table, because a reader who
    has already read the number has already taken it."""
    report = Report(title="t", tier="tier1",
                    quantities=[_quantity(trustworthy=False)])
    markdown = report.to_markdown()
    assert "not certifiable" in markdown
    assert markdown.index("not certifiable") < markdown.index("## Results")


def test_the_envelope_and_all_its_caveats_are_rendered():
    """The tier's limits are inherited by every number in the document, so
    they are stated once, in full, rather than summarised away."""
    report = Report(title="t", tier="tier1", quantities=[_quantity(trustworthy=True)])
    markdown = report.to_markdown()
    envelope = TIER_ENVELOPES["tier1"]

    assert "0.36-0.56" in markdown
    for caveat in envelope.caveats:
        assert caveat in markdown


def test_every_tier_envelope_is_self_consistent():
    """Guards the data itself: a band whose low exceeds its high, or an
    entry with no caveats, would render as a confident envelope."""
    for key, envelope in TIER_ENVELOPES.items():
        if envelope.fraction_of_closed_form is None:
            assert not envelope.solver
            assert envelope.caveats and envelope.basis.strip()
            assert "no established accuracy band" in envelope.summary()
            assert envelope.to_dict()["low"] is None
            assert envelope.to_dict()["high"] is None
            continue
        low, high = envelope.fraction_of_closed_form
        # `<= 1.0` was an unstated extra. The docstring guards "a band whose
        # low exceeds its high, or an entry with no caveats" -- the upper cap
        # was a property of the three tiers that existed when this was written,
        # all of which under-predict because linear tets shear-lock. A rod does
        # not shear-lock: its error is iteration count, and under-iterated it
        # reads 1.85x the true deflection, which `sim/rod.py` measures. A cap
        # at 1.0 would force a band that lies about which way the tier is wrong.
        assert 0.0 < low <= high, key
        assert envelope.caveats, key
        assert envelope.basis.strip(), key
        # A tier that can exceed closed form has to say why, in its own
        # caveats. Dropping the cap without this would let any future band
        # claim to beat the analytic answer with nothing behind it.
        if high > 1.0:
            joined = " ".join(envelope.caveats).lower()
            assert "iteration" in joined or "over-predict" in joined, (
                f"{key} claims a band above closed form and never explains how")


def test_strain_adapter_takes_its_flags_from_the_measurement(strained):
    """Adapters exist so the flag is derived rather than chosen.

    A caller building a `Quantity` by hand picks `trustworthy` themselves,
    and the tempting pick is the flattering one. Here the same strain field
    reported with and without a second resolution must produce different
    flags, which is only possible if the adapter is reading the source.
    """
    mesh, positions = strained

    unverified = strain_quantities(strain_report(mesh.vertices, mesh.tets, positions))
    peak = next(q for q in unverified if q.name == "peak principal strain")
    assert peak.trustworthy is False        # no second resolution given

    settled = strain_quantities(
        strain_report(mesh.vertices, mesh.tets, positions, alternate_peak=0.2 * 1.01)
    )
    settled_peak = next(q for q in settled if q.name == "peak principal strain")
    assert settled_peak.trustworthy is True


def test_location_and_magnitude_get_different_flags(strained):
    """They were measured to be worth different things: on Tier 1 the peak's
    location is verified against bending theory while its magnitude does not
    converge. One flag for both would lose that."""
    mesh, positions = strained
    quantities = strain_quantities(strain_report(mesh.vertices, mesh.tets, positions))

    magnitude = next(q for q in quantities if q.name == "peak principal strain")
    location = next(q for q in quantities if "location" in q.name)
    assert magnitude.trustworthy is False
    assert location.trustworthy is True


def test_fill_adapter_carries_the_choked_verdict():
    """A choked fill is not described by the linear model, and the report
    has to say so rather than print the time it computed anyway."""
    choked = fill_report(volume=12e-6, target_gauge_pressure=60e3, tube_length=2.0,
                         tube_diameter=2e-3, source_gauge_pressure=150e3,
                         source_flow=2.0 / 60000)
    quantity = fill_quantities(choked)[0]
    assert choked.choked
    assert quantity.trustworthy is False
    assert "limited by source" in quantity.basis


def test_sweep_and_inverse_adapters_carry_their_verdicts():
    trend = parameter_sweep(lambda t: 5.0 / t ** 3, [2.0, 3.0, 4.0, 6.0],
                            parameter="thickness")
    # no alternate resolution -> the sweep refuses to call itself trustworthy
    assert sweep_quantities(trend)[0].trustworthy is False

    root = solve_for_target(lambda t: 5.0 / t ** 3, 5.0 / 4.0 ** 3, (1.7, 11.3),
                            parameter="thickness", response_noise=0.002,
                            tolerance=0.002)
    quantity = inverse_quantities(root)[0]
    assert quantity.trustworthy is True
    assert quantity.uncertainty is not None      # a root without a band is not one


def test_an_end_to_end_report_from_real_measurements_is_not_certifiable(strained):
    """The integration check, and the honest outcome.

    Nothing here was made untrustworthy for the test: the strain peak has no
    second resolution and the fill is choked, both decided by the source
    objects. A report built from this project's current tiers comes out
    uncertifiable, and that is the correct answer.
    """
    mesh, positions = strained
    quantities = strain_quantities(strain_report(mesh.vertices, mesh.tets, positions))
    quantities += fill_quantities(
        fill_report(volume=12e-6, target_gauge_pressure=60e3, tube_length=2.0,
                    tube_diameter=2e-3, source_gauge_pressure=150e3,
                    source_flow=2.0 / 60000)
    )
    report = Report(title="Pneumatic finger", tier="tier1", quantities=quantities,
                    geometry={"chamber volume": "12 mL"},
                    material={"name": "Ecoflex 00-30"},
                    loads=["60 kPa internal pressure"])

    assert not report.certifiable
    assert len(report.unqualified) == 2

    markdown = report.to_markdown()
    assert "## Unverified quantities" in markdown
    for quantity in report.unqualified:
        assert quantity.name in markdown.split("## Unverified quantities")[1]


def test_uncertainty_is_rendered_when_it_exists():
    quantity = _quantity(value=13.25, uncertainty=0.961, trustworthy=True)
    assert "±" in quantity.rendered_value()
    assert "0.961" in quantity.rendered_value()

    bare = _quantity(value=13.25, trustworthy=True)
    assert "±" not in bare.rendered_value()


def test_the_tier2_fraction_is_mode_dependent_and_says_so():
    """Bending locks; pressure does not. One number would mislead.

    Measured against two closed forms with the same tier and solver:

        load case                        closed form        fraction
        cantilever, tip load             F L^3 / 3EI          0.725
        cantilever tip rotation          F L^2 / 2EI          0.736
        thick-wall sphere, pressurised   Lame                 0.955

    Linear tets have a constant deformation gradient, cannot bend, and fake it
    by shearing — which is why the bending cases sit near 0.72. Under pressure
    the deformation is membrane and volumetric and that failure has no
    purchase, so the same tier reaches 0.955.

    The consequence for the actuator work: no single factor corrects a
    pressurised bellows that bends. Applying the cantilever's 0.725 would put
    its true rotation at 8.45 deg; applying Lame's 0.955 puts it at 6.41.

    **The bending end of that bracket moved, and it weakened the claim.** The
    tier's published band was 0.71-0.75 and contained none of its own
    measurements; widened to the measured spread (0.58-0.73), the lowest
    bending fraction is 0.583 rather than 0.725, and the gripper shortfall
    then spans **8.6x to 14.0x** instead of 10.7x to 14.0x. It was previously
    asserted here that the part is short "by an order of magnitude at either
    end", and at 8.6x that is no longer literally true at the low end.

    The conclusion still survives — the gripper is short by very nearly an
    order of magnitude at its most favourable correction and by more than one
    at its least — but it survives by less than it was stated to, and the
    assertion below now says 8.0 rather than 10.0 so that the weakening is
    recorded rather than absorbed.
    """
    from softcad.report import TIER_ENVELOPES

    envelope = TIER_ENVELOPES["tier2"]
    low, high = envelope.fraction_of_closed_form
    assert (low, high) == (0.58, 0.73)

    # the basis names the mode and carries the pressurised figure, so a reader
    # cannot take the bending number for the whole story
    assert "bending" in envelope.basis
    assert "0.955" in envelope.basis
    assert "Lame" in envelope.basis

    # the bracket, and the conclusion that survives it
    measured_bend, length, needed = 6.124, 30.0, 3.0
    gaps = sorted(needed / (measured_bend / f / length) for f in (0.583, 0.955))
    assert gaps[0] == pytest.approx(8.6, abs=0.2)
    assert gaps[1] == pytest.approx(14.0, abs=0.2)
    assert gaps[0] > 8.0         # still very nearly an order of magnitude

    # and the old bending end is inside the new bracket rather than replaced
    old = needed / (measured_bend / 0.725 / length)
    assert gaps[0] < old < gaps[1]
