"""What object sizes a gripper closes on — and why touching is not gripping.

The question the roadmap opens by saying the tool cannot answer. Contact and
`payload_capacity` were already verified; what these pin is the sweep over
target size and the two ways its result misleads.
"""

import numpy as np
import pytest

from softcad.sim.grip import GripEnvelope, GripPoint, grip_envelope


def _gripper(low=8.0, high=20.0, touches_from=2.0, peak=14.0):
    """A gripper with a known envelope: holds `low..high`, and touches
    anything from `touches_from` up."""
    def close_on(size):
        contacting = size >= touches_from
        holding = low <= size <= high
        span = (high - low) / 2.0
        capacity = max(0.0, 1.0 - abs(size - peak) / span) if holding else 0.0
        return dict(normal_force=0.5 if contacting else 0.0,
                    friction_demand=0.2 if holding else 0.9,
                    capacity_kg=capacity, holding=holding, margin=0.1)
    return close_on


def test_a_known_envelope_is_recovered_exactly():
    envelope = grip_envelope(_gripper(), [4, 6, 8, 12, 14, 18, 20, 22, 26])

    assert envelope.smallest == 8.0
    assert envelope.largest == 20.0
    assert envelope.bracketed
    assert envelope.contiguous
    assert envelope.trustworthy
    assert envelope.contains(14.0)
    assert not envelope.contains(30.0)


def test_touching_is_not_gripping():
    """The trap the module exists for. A gripper closing on something far
    too small still touches it — the fingertips meet the object on the way
    to meeting each other — so a check asking "is there contact" reports
    success across the whole small end.

    Measured on the known gripper: **9 sizes contact and only 5 hold**.
    """
    envelope = grip_envelope(_gripper(), [4, 6, 8, 12, 14, 18, 20, 22, 26])

    contacting = [p for p in envelope.points if p.contacting]
    assert len(contacting) == 9
    assert len(envelope.holding) == 5
    assert [p.size for p in envelope.contacting_but_not_holding] == [4, 6, 22, 26]


def test_an_unbracketed_sweep_is_refused():
    """An envelope whose edge sits at the end of the sweep is a fact about
    the sweep. Same discipline as `inverse.solve_for_target` refusing a root
    it did not bracket."""
    envelope = grip_envelope(_gripper(), [10, 14, 18])

    assert envelope.holding                 # everything held
    assert not envelope.bracketed
    assert not envelope.trustworthy
    assert "outside the sweep" in envelope.summary()
    assert "widen it" in envelope.summary()


def test_each_edge_is_bracketed_separately():
    """Missing either edge is enough to refuse — checked on both sides, so
    a sweep that happens to catch one is not mistaken for a measurement."""
    low_open = grip_envelope(_gripper(), [8, 12, 18, 22, 26])     # holds at the floor
    high_open = grip_envelope(_gripper(), [4, 6, 8, 12, 20])      # holds at the top

    assert not low_open.bracketed
    assert not high_open.bracketed

    both = grip_envelope(_gripper(), [4, 8, 14, 20, 26])
    assert both.bracketed


def test_a_gap_in_the_middle_is_not_an_envelope():
    """A physical envelope is one unbroken run. A hole in it means a solve
    failed or the sweep is too coarse, and smoothing over that would hide
    whichever it was."""
    def gappy(size):
        holding = size in (8.0, 12.0, 20.0)     # 16 missing
        return dict(normal_force=0.5, friction_demand=0.2,
                    capacity_kg=1.0 if holding else 0.0,
                    holding=holding, margin=0.1)

    envelope = grip_envelope(gappy, [4, 8, 12, 16, 20, 24])
    assert not envelope.contiguous
    assert not envelope.trustworthy


def test_the_peak_is_the_middle_not_an_edge():
    """A gripper is specced by what it holds best, and that is not either
    end of its range."""
    envelope = grip_envelope(_gripper(peak=14.0), [4, 8, 12, 14, 18, 20, 26])
    assert envelope.peak.size == 14.0
    assert envelope.peak.capacity_kg > 0.0


def test_a_gripper_that_holds_nothing_says_so():
    def useless(size):
        return dict(normal_force=0.5, friction_demand=0.95,
                    capacity_kg=0.0, holding=False, margin=0.0)

    envelope = grip_envelope(useless, [4, 10, 20])
    assert not envelope.holding
    assert not envelope.bracketed          # nothing to bracket
    assert not envelope.trustworthy
    assert np.isnan(envelope.smallest)
    assert "holds nothing" in envelope.summary()


def test_too_few_sizes_to_bracket_anything():
    with pytest.raises(ValueError, match="at least three sizes"):
        grip_envelope(_gripper(), [10, 14])


def test_contacting_reads_the_normal_force():
    assert GripPoint(size=1.0, capacity_kg=0.0, holding=False,
                     friction_demand=0.9, normal_force=0.0).contacting is False
    assert GripPoint(size=1.0, capacity_kg=0.0, holding=False,
                     friction_demand=0.9, normal_force=1e-6).contacting is True


def test_an_empty_envelope_is_handled():
    envelope = GripEnvelope(points=[])
    assert not envelope.trustworthy
    assert envelope.peak is None
    assert not envelope.contains(5.0)


# The real gripper, measured: two 6x14x40 mm silicone fingers, 24 mm gap,
# squeezed 0.25 N each, XPBD resolution 12, closing on a bar of each radius.
# Every size reported holding, including radii that cannot fit in the gap.
REAL_SWEEP = {
    3.0: (0.12079, 0.137, 0.00739), 5.0: (0.13680, 0.253, 0.00837),
    7.0: (0.17752, 0.076, 0.01086), 9.0: (0.20208, 0.057, 0.01236),
    11.0: (0.21856, 0.162, 0.01337), 13.0: (0.37936, 0.356, 0.02320),
    15.0: (0.76272, 0.462, 0.04665),
}
FINGER_GAP = 24.0


def _real(size):
    normal, demand, capacity = REAL_SWEEP[size]
    return dict(normal_force=normal, friction_demand=demand,
                capacity_kg=capacity, holding=True, margin=0.1)


def test_a_bar_too_wide_for_the_gap_is_not_being_gripped():
    """The finding this module's geometric guard exists for.

    Measured on a real gripper with a **24 mm finger gap**: the sweep
    reported `holding` at every radius out to 15 mm — a 30 mm bar, in a
    24 mm gap. It was not gripped. It was holding the fingers apart.

    Nothing downstream caught it because `payload_capacity` answers *does
    this contact slip*, not *did the gripper close*, and a wedged-open
    finger pair has ample normal force and low friction demand. It passes,
    correctly, for the question it is answering. Admissibility is geometry
    and must come from geometry.
    """
    sizes = sorted(REAL_SWEEP)

    ungated = grip_envelope(_real, sizes)
    assert ungated.largest == 15.0                  # the wrong answer
    assert 2 * ungated.largest > FINGER_GAP         # ... and it is impossible

    gated = grip_envelope(_real, sizes, max_admissible=FINGER_GAP / 2)
    assert gated.largest == 11.0
    assert 2 * gated.largest <= FINGER_GAP
    assert [p.size for p in gated.points if not p.admissible] == [13.0, 15.0]


def test_the_normal_force_rising_with_size_is_what_wedging_looks_like():
    """Why the sweep should have been suspected before the gap was checked.
    A gripper closing on ever-larger objects fails at some size; one being
    forced open pushes back harder the wider the object. Measured 0.12 N to
    0.76 N, a factor of 6.3, peaking at the largest size tested — and the
    ungated envelope puts its peak capacity there too, at the edge.
    """
    sizes = sorted(REAL_SWEEP)
    forces = [REAL_SWEEP[s][0] for s in sizes]
    assert forces == sorted(forces)                 # monotone, never fails
    assert forces[-1] / forces[0] > 6.0

    ungated = grip_envelope(_real, sizes)
    assert ungated.peak.size == max(sizes)          # peak at the sweep edge
    assert grip_envelope(_real, sizes, max_admissible=FINGER_GAP / 2).peak.size == 11.0


def test_an_inadmissible_size_still_reports_its_contact():
    """The measurement is not discarded, only its interpretation. The
    contact was real; calling it a grasp was the error."""
    gated = grip_envelope(_real, sorted(REAL_SWEEP), max_admissible=12.0)
    too_big = [p for p in gated.points if p.size == 15.0][0]

    assert not too_big.holding
    assert too_big.contacting                       # it did touch, hard
    assert too_big.normal_force == pytest.approx(0.76272)


def test_without_a_declared_span_nothing_is_gated():
    """`max_admissible` is optional so existing callers keep working, which
    is exactly why the default is the unsafe one — recorded here so it is a
    known cost rather than a surprise."""
    envelope = grip_envelope(_gripper(), [4, 8, 14, 20, 26])
    assert all(p.admissible for p in envelope.points)
