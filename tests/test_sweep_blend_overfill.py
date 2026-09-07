"""What the corner blend does after it has finished filling the notch.

Session 147 measured that a swept path leaves the outside of every corner
empty, and noted in passing that `k > 0` fills it and overshoots. This pins
where the overshoot starts, and stops the panel describing `k` as a repair.

`k` is not a correction. It fills the notch, crosses zero, and keeps going —
past about one profile radius the corner carries *more* material than a
mitered joint would, so the part is larger there than the path describes. The
crossing moves with the turn angle, so no single value of `k` is right, which
is why this warns rather than clamps.
"""

import math
import warnings

import numpy as np
import pytest

from softcad.fields.sweep import (
    BLEND_OVERFILL_RATIO,
    BLEND_RESPONSE,
    profile_radius,
    sweep_along_path,
)
from softcad.sketch.profile import Sketch

RADIUS = 3.0
BEND = [(-20.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 20.0)]
STRAIGHT = [(0.0, 0.0, 0.0), (20.0, 0.0, 0.0)]


def _circle(radius=RADIUS, segments=64):
    return Sketch.circle(radius, segments=segments)


def _bend_path(turn_degrees, run):
    phi = math.radians(turn_degrees)
    d_in = np.array([1.0, 0.0, 0.0])
    d_out = np.array([math.cos(phi), 0.0, math.sin(phi)])
    return [tuple(-d_in * run), (0.0, 0.0, 0.0), tuple(d_out * run)]


def _warnings_for(sketch, path, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sweep_along_path(sketch, path, **kwargs)
    return [str(w.message) for w in caught if "overfills" in str(w.message)]


class TestProfileRadius:
    """`sqrt(A/pi)`, from the loop area rather than a bounding box."""

    def test_a_square_matches_the_closed_form(self):
        assert profile_radius(Sketch.rectangle(6.0, 6.0)) == pytest.approx(
            math.sqrt(36.0 / math.pi), abs=1e-4)

    def test_a_circle_recovers_its_own_radius(self):
        """A 64-gon is slightly inside the circle it approximates, so this is
        a little under 3 — checked as such rather than rounded away."""
        got = profile_radius(_circle())
        assert got == pytest.approx(3.0, abs=0.01)
        assert got < 3.0, "an inscribed polygon cannot have more area"

    def test_it_uses_area_and_not_extent(self):
        """A thin tall rectangle and a square of the same height have very
        different material at a corner, and the blend response follows the
        material."""
        thin = profile_radius(Sketch.rectangle(0.5, 6.0))
        square = profile_radius(Sketch.rectangle(6.0, 6.0))
        assert thin < square / 3.0

    def test_a_sketchless_profile_disables_the_guard_rather_than_guessing(self):
        class Bare:
            def sdf(self, uv):
                raise AssertionError("not called")

        assert profile_radius(Bare()) == 0.0
        # And with no scale to compare against, no warning is produced.
        assert not _warnings_for(Bare(), BEND, k=50.0, up=(0.0, 1.0, 0.0))


class TestTheWarning:
    def test_it_is_silent_below_the_ratio(self):
        assert not _warnings_for(_circle(), BEND, k=0.5 * RADIUS, up=(0.0, 1.0, 0.0))

    def test_it_fires_at_and_above_the_ratio(self):
        for multiple in (1.0, 2.0):
            messages = _warnings_for(_circle(), BEND, k=multiple * RADIUS,
                                     up=(0.0, 1.0, 0.0))
            assert len(messages) == 1, f"k/R = {multiple}"
            assert "overfills" in messages[0]

    def test_it_is_silent_with_no_blend(self):
        assert not _warnings_for(_circle(), BEND, k=0.0, up=(0.0, 1.0, 0.0))

    def test_it_is_silent_on_a_straight_path(self):
        """`k` has no joint to act on there, so no amount of it is wrong."""
        assert not _warnings_for(_circle(), STRAIGHT, k=10.0 * RADIUS)

    def test_the_message_carries_the_ratio_and_the_measurement(self):
        messages = _warnings_for(_circle(), BEND, k=2.0 * RADIUS, up=(0.0, 1.0, 0.0))
        assert "2.00 times" in messages[0]
        assert "0.327" in messages[0], "the message should quote what was measured"

    def test_the_ratio_scales_with_the_profile(self):
        """The whole point of expressing the limit in radii: the same `k` is
        fine on a large profile and an overfill on a small one."""
        big, small = _circle(6.0), _circle(1.5)
        assert not _warnings_for(big, BEND, k=4.0, up=(0.0, 1.0, 0.0))
        assert _warnings_for(small, BEND, k=4.0, up=(0.0, 1.0, 0.0))


@pytest.mark.slow
class TestTheBlendResponse:
    """The measurements the limit rests on."""

    def _lost_radii(self, radius, turn, k_over_r, resolution=140):
        from softcad.mesh.marching_cubes import marching_cubes

        area = math.pi * radius * radius
        run = 7.0 * radius
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            field = sweep_along_path(Sketch.circle(radius, segments=64),
                                     _bend_path(turn, run), k=k_over_r * radius)
        margin = run + 3 * radius
        mesh = marching_cubes(
            field,
            bounds=((-margin, -2.5 * radius, -margin),
                    (margin, 2.5 * radius, margin)),
            resolution=(resolution,) * 3)
        v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        t = v[f]
        volume = float(np.einsum("ij,ij->i", t[:, 0],
                                 np.cross(t[:, 1], t[:, 2])).sum() / 6.0)
        return (area * 2 * run - volume) / area / radius

    def test_the_recorded_table_still_describes_the_code(self):
        for k_over_r, at45, at90, at120 in BLEND_RESPONSE:
            for turn, recorded in ((45.0, at45), (90.0, at90), (120.0, at120)):
                measured = self._lost_radii(RADIUS, turn, k_over_r)
                assert measured == pytest.approx(recorded, abs=0.03), (
                    f"k/R={k_over_r} turn={turn}: recorded {recorded}, "
                    f"measured {measured:.3f}")

    def test_more_blend_always_adds_material(self):
        for column, turn in ((1, 45.0), (2, 90.0), (3, 120.0)):
            losses = [row[column] for row in BLEND_RESPONSE]
            assert losses == sorted(losses, reverse=True), (
                f"turn {turn}: blend is not monotone: {losses}")

    def test_it_crosses_from_notch_to_bulge(self):
        """The claim that makes `k` a trade rather than a fix."""
        for column in (1, 2, 3):
            losses = [row[column] for row in BLEND_RESPONSE]
            assert losses[0] > 0.0, "no notch at k = 0"
            assert losses[-1] < 0.0, "the largest blend does not overfill"

    def test_the_response_is_scale_invariant_at_fixed_ratio(self):
        """Which is what makes `k/R` the right variable for the limit.

        If the response depended on absolute `k`, a ratio-based warning would
        be wrong for every profile but the one it was calibrated on.
        """
        for k_over_r, turn in ((0.5, 90.0), (1.0, 45.0)):
            values = [self._lost_radii(r, turn, k_over_r) for r in (2.0, 3.0, 5.0)]
            assert max(values) - min(values) < 0.02, (
                f"k/R={k_over_r} turn={turn}: varies with size: {values}")

    def test_the_ratio_is_where_overfill_actually_begins(self):
        """The floor, checked against the table rather than asserted."""
        at_ratio = [row for row in BLEND_RESPONSE
                    if row[0] == BLEND_OVERFILL_RATIO]
        assert at_ratio, "the floor is not one of the measured rows"
        _, at45, at90, _at120 = at_ratio[0]
        assert at45 < 0.0 and at90 < 0.0, (
            "the floor sits below the crossing at 45 and 90 degrees, so the "
            "warning would fire while the corner is still under-filled")


class TestItReachesTheNode:
    def _doc(self, params):
        from softcad.tree.document import Document
        from softcad.tree.nodes import NODE_TYPES

        doc = Document()
        doc.add(NODE_TYPES["Sweep"](params=params))
        return doc

    def _notes(self, blend):
        doc = self._doc({"sketch": {"kind": "circle", "radius": RADIUS},
                         "path": [[-20, 0, 0], [0, 0, 0], [0, 0, 20]],
                         "up": [0, 1, 0], "blend": blend})
        return [m for msgs in doc.node_notes().values() for m in msgs]

    def test_an_overfilled_blend_says_so_on_the_node(self):
        assert any("overfills" in m for m in self._notes(2.0 * RADIUS))

    def test_a_reasonable_blend_does_not(self):
        assert not any("overfills" in m for m in self._notes(0.5 * RADIUS))

    def test_an_empty_up_falls_back_to_the_default(self):
        """The panel writes `[]` to clear the control, matching how `plane`
        is cleared elsewhere; the node must read that as absent."""
        doc = self._doc({"sketch": {"kind": "circle", "radius": RADIUS},
                         "path": [[0, 0, 10], [0, 0, 0]], "up": []})
        notes = [m for msgs in doc.node_notes().values() for m in msgs]
        assert any("arbitrary convention" in m for m in notes), (
            "an empty `up` should take the historical path, which warns near "
            "vertical")


class TestThePanelSaysWhatWasMeasured:
    def _block(self):
        import re
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        source = (root / "frontend" / "src" / "components"
                  / "ParamPanel.tsx").read_text(encoding="utf-8")
        start = source.index("function SweepParams")
        nxt = re.search(r"^(?:function|const|class)\s", source[start + 1:], re.M)
        assert nxt, "no declaration follows SweepParams"
        block = source[start:start + 1 + nxt.start()]
        assert "setParam" in block, "the slice captured no component body"
        return block

    def test_the_roll_is_editable(self):
        """Recorded as not done in 2.44 and again in 2.45; closed here."""
        assert "setParam('up'" in self._block()

    def test_clearing_the_roll_writes_an_empty_value(self):
        block = self._block()
        assert "[]" in block, (
            "the control must clear to something the node reads as absent")

    def test_the_blend_note_does_not_call_itself_a_repair(self):
        block = self._block()
        assert "overfill" in block, (
            "the panel still describes the blend as only rounding the joint")
