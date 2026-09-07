"""A3, third part: `loft` on a sketch plane, and what blending SDFs costs.

`revolve` got planes last fire and turned out to be *less* constrained than
`extrude` — its radius is a norm, so it cannot see the frame's handedness.
`loft` is the opposite: its (u, v) come straight from two world axes in
ascending order, exactly as `extrude`'s do, so it inherits the same
left-handed `axis="y"` that no right-handed plane reproduces.

The more interesting half is that `loft`'s docstring has claimed since M0 that
a linear SDF interpolation is "fine for near-similar profiles, will misbehave
on dissimilar ones" — with nothing measuring "misbehave" and nothing enforcing
"near-similar". Both are measured here, and both turned out to have a sharper
edge than the prose:

* Between *identical* shapes the blend is exact along edges and **cuts
  corners**, which no comparison of the two profiles can screen for.
* The obvious similarity metric is **blind to the worst case**.
"""

import math
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from softcad.fields.sweep import (
    LOFT_CORNER_CHAMFER,
    LOFT_SIMILARITY_CALIBRATION,
    LOFT_SIMILARITY_FLOOR,
    loft,
    plane_for_axis,
    profile_shape_gap,
)
from softcad.mesh.marching_cubes import marching_cubes
from softcad.sketch.profile import Sketch

DISTANCE = 12.0


def _ngon(n, radius, rotation=0.0):
    return [(radius * math.cos(2 * math.pi * i / n + rotation),
             radius * math.sin(2 * math.pi * i / n + rotation)) for i in range(n)]


def _square(half):
    """Axis-aligned square of the given half-width, as a 4-gon."""
    return _ngon(4, half * math.sqrt(2.0), math.pi / 4.0)


def _circle(radius, segments=96):
    return _ngon(segments, radius)


def _grid(n=25, lo=-9.0, hi=15.0):
    axis = np.linspace(lo, hi, n, dtype=np.float32)
    return jnp.asarray(np.stack(np.meshgrid(axis, axis, axis, indexing="ij"),
                                axis=-1).reshape(-1, 3))


def _quiet_loft(*args, **kwargs):
    """`loft` with the similarity warning suppressed.

    Used only where the test is about geometry rather than about the warning;
    the warning has its own tests below.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return loft(*args, **kwargs)


def _volume(field, n, half=10.0):
    mesh = marching_cubes(field,
                          bounds=((-half, -half, -2.0), (half, half, DISTANCE + 2.0)),
                          resolution=(n, n, n))
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    t = v[f]
    return float(np.einsum("ij,ij->i", t[:, 0],
                           np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


#: Asymmetric, so a mirrored frame is visible. Both profiles share the
#: asymmetry, because a symmetric one would agree with its own reflection.
ASYM_A = [(-4.0, -4.0), (6.0, -4.0), (6.0, 2.0), (1.0, 5.0), (-4.0, 1.0)]
ASYM_B = [(-2.0, -2.0), (3.0, -2.0), (3.0, 1.0), (0.5, 2.5), (-2.0, 0.5)]


class TestLoftSharesExtrudesConstraintNotRevolves:
    """`revolve` accepts all three world axes; `loft` accepts two."""

    @pytest.mark.parametrize("axis", ["x", "z"])
    def test_the_plane_reproduces_the_axis_exactly(self, axis):
        a, b = Sketch.polygon(ASYM_A), Sketch.polygon(ASYM_B)
        grid = _grid()
        legacy = np.asarray(_quiet_loft(a, b, DISTANCE, axis=axis)(grid))
        planed = np.asarray(_quiet_loft(a, b, DISTANCE,
                                        plane=plane_for_axis(axis))(grid))
        assert np.abs(legacy - planed).max() == 0.0

    def test_y_has_no_plane_equivalent_that_keeps_the_profiles_in_order(self):
        """Measured, not asserted from the extrude case.

        There *is* an exact match — normal -y with the two profiles exchanged,
        which measures 0.000 — but that is a different call, not a plane the
        caller can be handed. Every same-order choice is off by at least 2.0.
        """
        a, b = Sketch.polygon(ASYM_A), Sketch.polygon(ASYM_B)
        grid = _grid()
        legacy = np.asarray(_quiet_loft(a, b, DISTANCE, axis="y")(grid))

        worst = min(
            np.abs(legacy - np.asarray(_quiet_loft(
                a, b, DISTANCE,
                plane={"origin": origin, "normal": normal,
                       "reference": reference})(grid))).max()
            for origin in ((0.0, 0.0, 0.0), (0.0, DISTANCE, 0.0))
            for normal in ((0.0, 1.0, 0.0), (0.0, -1.0, 0.0))
            for reference in ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
                              (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        )
        # The measured minimum across all sixteen same-order choices is
        # exactly 2.0, so this is `>=` on purpose rather than a loosened
        # bound: the closest a plane gets, keeping the profiles in order, is
        # still two millimetres of signed distance away.
        assert worst >= 2.0, (
            f"a same-order plane reproduced axis='y' to {worst}; if that is "
            "now true, plane_for_axis should stop refusing it")

        swapped = np.abs(legacy - np.asarray(_quiet_loft(
            b, a, DISTANCE,
            plane={"origin": (0.0, DISTANCE, 0.0), "normal": (0.0, -1.0, 0.0),
                   "reference": (1.0, 0.0, 0.0)})(grid))).max()
        # 1.9e-06 rather than bit-exact, and the difference is arithmetic
        # rather than geometry: this route computes `t = 12 - p_y` in float32
        # where the legacy path uses `p_y` directly. The x and z cases above
        # *are* exactly 0.0 because their origin is the origin and no such
        # subtraction happens. Worth spelling out because the probe that first
        # found this printed "0.0000" to four decimals and I read the rounding
        # as exactness.
        assert swapped < 1e-5, (
            "exchanging the profiles no longer recovers axis='y'; the "
            f"explanation in `loft`'s docstring is out of date (got {swapped})")

    def test_plane_for_axis_still_refuses_y(self):
        with pytest.raises(ValueError, match="no exact sketch-plane equivalent"):
            plane_for_axis("y")

    def test_the_probe_can_tell_planes_apart(self):
        """Otherwise the two exact zeros above prove nothing."""
        a, b = Sketch.polygon(ASYM_A), Sketch.polygon(ASYM_B)
        grid = _grid()
        base = np.asarray(_quiet_loft(a, b, DISTANCE, axis="z")(grid))
        other = np.asarray(_quiet_loft(a, b, DISTANCE,
                                       plane=plane_for_axis("x"))(grid))
        assert np.abs(base - other).max() > 2.0


@pytest.mark.slow
class TestAgainstTheFrustumClosedForm:
    """Blending two *similar* profiles is exactly a frustum, whose volume is
    closed form: `V = L/3 (A_a + sqrt(A_a A_b) + A_b)`, which for squares of
    half-width `ha`, `hb` is `4L/3 (ha^2 + ha hb + hb^2)`.
    """

    SQUARE_FRUSTUM = 4 * DISTANCE / 3 * (4.0 ** 2 + 4.0 * 2.0 + 2.0 ** 2)
    CIRCLE_FRUSTUM = math.pi * DISTANCE / 3 * (4.0 ** 2 + 4.0 * 2.0 + 2.0 ** 2)

    def _ratios(self, profile_a, profile_b, exact):
        field = _quiet_loft(Sketch.polygon(profile_a), Sketch.polygon(profile_b),
                            DISTANCE,
                            plane={"origin": (0, 0, 0), "normal": (0, 0, 1),
                                   "reference": (1, 0, 0)})
        return [_volume(field, n) / exact for n in (64, 96, 128, 160)]

    def test_circles_reach_the_frustum(self):
        ratios = self._ratios(_circle(4.0), _circle(2.0), self.CIRCLE_FRUSTUM)
        assert all(r < 1.0 for r in ratios), f"overshoots: {ratios}"
        assert ratios[-1] > 0.995, f"does not reach the closed form: {ratios}"
        assert ratios[-1] > ratios[0], f"not converging upward: {ratios}"

    def test_squares_fall_short_by_the_corner_chamfer(self):
        """Not a meshing artefact, and the point of `LOFT_CORNER_CHAMFER`.

        Circles reach 0.999 on the same mesh where squares stall near 0.99.
        The difference is the chamfer, measured independently of any mesh in
        `TestTheBlendCutsCorners`.
        """
        ratios = self._ratios(_square(4.0), _square(2.0), self.SQUARE_FRUSTUM)
        assert all(r < 1.0 for r in ratios)
        assert ratios[-1] < 0.995, (
            f"squares now reach the frustum: {ratios}. If the chamfer is gone "
            "the constant and its explanation need re-deriving")

    def test_tilting_the_blend_axis_does_not_change_the_volume(self):
        """A rotated axis is a rigid motion, so the volume must not move.

        This is what exercises the plane path — the world axes could be
        passing through index arithmetic that never touches the frame.
        """
        ratios = []
        for normal in ((0, 0, 1), (0, 1, 4), (1, 0, 4), (1, 1, 6)):
            field = _quiet_loft(Sketch.polygon(_circle(4.0)),
                                Sketch.polygon(_circle(2.0)), DISTANCE,
                                plane={"origin": (0, 0, 0), "normal": normal})
            ratios.append(_volume(field, 128, half=12.0) / self.CIRCLE_FRUSTUM)
        assert max(ratios) - min(ratios) < 0.01, (
            f"volume moves with the blend direction: {ratios}")


class TestTheBlendCutsCorners:
    """The limit no profile comparison can screen for, because it is present
    between identical shapes.

    Measured by bisection along rays — no grid, no meshing — so this is the
    method's own error rather than a sampling artefact.
    """

    def _boundary_at(self, angle_deg, t=0.5):
        a, b = Sketch.polygon(_square(4.0)), Sketch.polygon(_square(2.0))
        direction = np.array([math.cos(math.radians(angle_deg)),
                              math.sin(math.radians(angle_deg))])
        lo, hi = 1e-6, 25.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            point = jnp.asarray([direction * mid], dtype=jnp.float32)
            value = float((1 - t) * a.sdf(point)[0] + t * b.sdf(point)[0])
            lo, hi = (mid, hi) if value < 0 else (lo, mid)
        return (lo + hi) / 2.0

    @pytest.mark.parametrize("angle", [0, 15, 30, 60, 75, 90])
    def test_it_is_exact_away_from_the_corners(self, angle):
        """Half-widths 4 and 2 at t=0.5 interpolate to 3."""
        expected = 3.0 / max(abs(math.cos(math.radians(angle))),
                             abs(math.sin(math.radians(angle))))
        assert self._boundary_at(angle) == pytest.approx(expected, abs=1e-4)

    def test_the_corner_is_chamfered(self):
        """The interpolated square's corner is at 3*sqrt(2); the blend is not."""
        corner = 3.0 * math.sqrt(2.0)
        got = self._boundary_at(45)
        assert got == pytest.approx(4.0, abs=1e-4)
        assert corner - got == pytest.approx(0.2426, abs=1e-3)

    def test_the_recorded_chamfer_cost_is_the_measured_one(self):
        assert LOFT_CORNER_CHAMFER == pytest.approx(0.0138, abs=1e-4)

    def test_identical_profiles_are_never_warned_about(self):
        """Which is exactly why the chamfer is documented and not screened."""
        assert profile_shape_gap(Sketch.polygon(_square(4.0)),
                                 Sketch.polygon(_square(2.0))) == 0.0


class TestTheSimilarityScreen:
    def test_it_is_blind_to_scale_and_position(self):
        """A loft exists to change size; the screen must not fire on that."""
        big = Sketch.polygon(_square(6.0))
        small = Sketch.polygon([(x + 20.0, y - 7.0) for x, y in _square(1.5)])
        assert profile_shape_gap(big, small) < 1e-3

    def test_it_sees_a_pure_rotation(self):
        """The case that sank the isoperimetric metric.

        A square lofted to the same square turned 45 degrees scores 0.000 on
        isoperimetric ratio and is the *worst* case in the calibration at
        -19.6%. Any replacement metric must keep catching it.
        """
        gap = profile_shape_gap(Sketch.polygon(_square(4.0)),
                                Sketch.polygon(_ngon(4, 4.0 * math.sqrt(2.0))))
        assert gap > LOFT_SIMILARITY_FLOOR, (
            f"a pure 45-degree rotation scores {gap:.3f}, at or below the "
            f"{LOFT_SIMILARITY_FLOOR} floor — the screen is blind to the "
            "largest measured error")

    def test_it_reproduces_the_recorded_calibration(self):
        """The table is evidence only if it still describes the code."""
        cases = {
            "circle -> circle": (_circle(4.0), _circle(2.0)),
            "square -> square": (_square(4.0), _square(2.0)),
            "hexagon -> hexagon": (_ngon(6, 4.0), _ngon(6, 2.0)),
            "circle -> hexagon": (_circle(4.0), _ngon(6, 4.0)),
            "circle -> square": (_circle(4.0), _square(4.0)),
            "hexagon -> square": (_ngon(6, 4.0), _square(4.0)),
            "square -> square rotated 45": (_square(4.0),
                                            _ngon(4, 4.0 * math.sqrt(2.0))),
            "circle -> triangle": (_circle(4.0), _ngon(3, 4.0)),
        }
        assert {c for c, _, _ in LOFT_SIMILARITY_CALIBRATION} == set(cases)
        for case, recorded_gap, _error in LOFT_SIMILARITY_CALIBRATION:
            a, b = cases[case]
            measured = profile_shape_gap(Sketch.polygon(a), Sketch.polygon(b))
            assert measured == pytest.approx(recorded_gap, abs=0.005), (
                f"{case}: recorded {recorded_gap}, measured {measured:.3f}")

    def test_the_floor_separates_the_calibration_as_claimed(self):
        """Everything at or under 2.4% error stays quiet; everything at or
        over 7.5% warns. If the floor moves without the table moving, this
        fails rather than silently changing what gets reported."""
        for case, gap, error in LOFT_SIMILARITY_CALIBRATION:
            if abs(error) >= 0.07:
                assert gap > LOFT_SIMILARITY_FLOOR, f"{case} should warn"
            if abs(error) <= 0.025:
                assert gap <= LOFT_SIMILARITY_FLOOR, f"{case} should be quiet"

    def test_a_dissimilar_loft_warns_and_a_similar_one_does_not(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loft(Sketch.polygon(_circle(4.0)), Sketch.polygon(_square(4.0)), DISTANCE)
        assert any("differ in shape" in str(w.message) for w in caught)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loft(Sketch.polygon(_square(4.0)), Sketch.polygon(_square(2.0)), DISTANCE)
        assert not caught


class TestTheNodeCarriesThePlane:
    A = {"kind": "rectangle", "width": 8.0, "height": 8.0}
    B = {"kind": "rectangle", "width": 4.0, "height": 4.0}

    def _doc(self, params):
        from softcad.tree.document import Document
        from softcad.tree.nodes import NODE_TYPES

        doc = Document()
        doc.add(NODE_TYPES["Loft"](params=params))
        return doc

    def test_a_plane_survives_the_json_round_trip(self):
        from softcad.tree.document import Document

        doc = self._doc({"sketch_a": self.A, "sketch_b": self.B,
                         "distance": DISTANCE,
                         "plane": {"origin": [0, 0, 0], "normal": [0, 1, 1],
                                   "reference": [1, 0, 0]}})
        grid = _grid(n=13, lo=-10.0, hi=14.0)
        before = np.asarray(doc.compile()(grid))
        after = np.asarray(Document.from_json(doc.to_json()).compile()(grid))
        assert np.abs(before - after).max() == 0.0
        assert (before < 0).any(), "round-trip compared two empty fields"

    @pytest.mark.parametrize("axis", ["x", "y", "z"])
    def test_a_stored_document_with_no_plane_is_untouched(self, axis):
        doc = self._doc({"sketch_a": self.A, "sketch_b": self.B,
                         "distance": DISTANCE, "axis": axis})
        grid = _grid(n=13, lo=-10.0, hi=14.0)
        direct = _quiet_loft(Sketch.rectangle(8.0, 8.0), Sketch.rectangle(4.0, 4.0),
                             DISTANCE, axis=axis)
        assert np.abs(np.asarray(doc.compile()(grid))
                      - np.asarray(direct(grid))).max() == 0.0

    def test_the_dissimilar_warning_reaches_the_node(self):
        """A limit that reaches no user is not a limit."""
        doc = self._doc({"sketch_a": {"kind": "circle", "radius": 4.0},
                         "sketch_b": self.B, "distance": DISTANCE})
        notes = [m for msgs in doc.node_notes().values() for m in msgs]
        assert any("differ in shape" in m for m in notes)


class TestThePanelOffersWhatTheKernelAccepts:
    def _block(self):
        """`LoftParams`, sliced to the next top-level declaration.

        Structural rather than named: this file's sibling pinned its slice to
        the literal "const LoftParams" and broke when that component became a
        `function`, producing four failures that had nothing to do with the
        thing under test.
        """
        import re
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        source = (root / "frontend" / "src" / "components"
                  / "ParamPanel.tsx").read_text(encoding="utf-8")
        start = source.index("function LoftParams")
        nxt = re.search(r"^(?:function|const|class)\s", source[start + 1:], re.M)
        assert nxt, "no declaration follows LoftParams"
        block = source[start:start + 1 + nxt.start()]
        assert "setParam" in block, "the slice captured no component body"
        return block

    def test_the_blend_direction_is_editable(self):
        block = self._block()
        assert "setParam('axis'" in block, "the loft axis is still not editable"
        assert "setParam('plane'" in block, "no way to set a custom plane"

    def test_the_panel_warns_about_the_method_rather_than_only_the_node(self):
        assert "7.5%" in self._block()
