"""What "not exact at sharp path bends" actually costs.

`sweep_along_path`'s docstring has carried that phrase since M0 with nothing
measuring it. Measured, it is worse and more specific than the phrase implies:
the union of two prisms does not approximate a mitered joint, it **leaves the
outside of every corner empty**.

The reason is one line of algebra. On the plane bisecting a corner,
`P . (d_in + d_out) = 0`, so `t_out = -t_in` — both prisms occupy the *same*
half-plane, the inner side of the bend, and the outer half lies in neither.
The section there is `A / (2 cos(phi/2))`: exactly half a miter's, at every
turn angle.

Quoted in profile radii rather than as a percentage of a part, because the
notch is local to the corner and a percentage mostly describes how much
straight run the test part happened to have.
"""

import math
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from softcad.fields.sweep import (
    BEND_BLEND_RESPONSE,
    BEND_LOSS_IN_RADII,
    BEND_WARN_DEGREES,
    sweep_along_path,
)
from softcad.sketch.profile import Sketch

RADIUS = 3.0
AREA = math.pi * RADIUS * RADIUS
RUN = 20.0


def _bend_path(turn_degrees, run=RUN):
    phi = math.radians(turn_degrees)
    d_in = np.array([1.0, 0.0, 0.0])
    d_out = np.array([math.cos(phi), 0.0, math.sin(phi)])
    return [tuple(-d_in * run), (0.0, 0.0, 0.0), tuple(d_out * run)], d_in, d_out


def _quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return sweep_along_path(*args, **kwargs)


def _section_area(field, origin, normal, samples=801, half=10.0):
    """Area of the solid cut by a plane, by sampling.

    Validated on a straight sweep, where it returns 0.9998 of the profile area
    — see `test_the_probe_reads_a_straight_section_correctly`. Without that
    check none of the numbers below mean anything.
    """
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    e1 = np.array([0.0, 1.0, 0.0])
    e1 = e1 - np.dot(e1, normal) * normal
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    span = np.linspace(-half, half, samples)
    u, v = np.meshgrid(span, span, indexing="ij")
    points = (np.asarray(origin, dtype=float)
              + u[..., None] * e1 + v[..., None] * e2).reshape(-1, 3)
    inside = np.asarray(field(jnp.asarray(points.astype(np.float32)))) < 0
    return float(inside.sum()) * (2 * half / (samples - 1)) ** 2


class TestTheSectionProbe:
    def test_the_probe_reads_a_straight_section_correctly(self):
        field = _quiet(Sketch.circle(RADIUS, segments=128),
                       [(-RUN, 0.0, 0.0), (RUN, 0.0, 0.0)])
        area = _section_area(field, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
        assert area / AREA == pytest.approx(1.0, abs=0.002)

    def test_a_section_taken_on_a_seam_reads_empty(self):
        """Why the bisector measurements below use a bend and not a straight
        path: `union` is `min`, and at a seam both prisms' axial terms are
        exactly zero, so the whole plane reads 0 and `< 0` is false. The
        section of a straight two-segment sweep, taken at its own joint,
        measures 0.0 — the field, not the geometry.
        """
        field = _quiet(Sketch.circle(RADIUS, segments=128),
                       [(-RUN, 0.0, 0.0), (0.0, 0.0, 0.0), (RUN, 0.0, 0.0)])
        assert _section_area(field, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)) == 0.0
        # A hair away from the seam it is the full section again.
        assert _section_area(field, (0.5, 0.0, 0.0),
                             (1.0, 0.0, 0.0)) / AREA == pytest.approx(1.0, abs=0.002)


class TestTheOuterCornerIsEmpty:
    """`A / (2 cos(phi/2))` — half a miter, at every turn angle."""

    @pytest.mark.parametrize("turn", [15.0, 30.0, 45.0, 60.0, 90.0, 120.0])
    def test_the_bisector_section_is_half_the_mitered_one(self, turn):
        path, d_in, d_out = _bend_path(turn)
        field = _quiet(Sketch.circle(RADIUS, segments=128), path)
        measured = _section_area(field, (0.0, 0.0, 0.0), d_in + d_out)

        mitered = AREA / math.cos(math.radians(turn) / 2.0)
        assert measured / mitered == pytest.approx(0.5, abs=0.01), (
            f"turn {turn}: section {measured:.4f} against a mitered "
            f"{mitered:.4f}")

    def test_the_missing_half_is_the_outer_side(self):
        """Not merely 'half the area is missing' — *which* half matters.

        The empty half is the outside of the bend, which is where a channel
        under pressure is thinnest and where a cast part tears.
        """
        turn = 90.0
        path, d_in, d_out = _bend_path(turn)
        field = _quiet(Sketch.circle(RADIUS, segments=128), path)

        normal = (d_in + d_out) / np.linalg.norm(d_in + d_out)
        # The direction to probe lies *in* the bisector plane and in the bend
        # plane — not along the plane's normal, which merely walks back along
        # the path and is solid for a reason that has nothing to do with the
        # corner.
        out_of_plane = np.array([0.0, 1.0, 0.0])
        in_plane = np.cross(normal, out_of_plane)
        # Orient it: the inside of the turn is where the path bends toward.
        if np.dot(in_plane, d_out - d_in) < 0:
            in_plane = -in_plane
        inward, outward = in_plane, -in_plane

        probe = 0.5 * RADIUS
        inner = float(np.asarray(field(jnp.asarray(
            (inward * probe).astype(np.float32)[None, :])))[0])
        outer = float(np.asarray(field(jnp.asarray(
            (outward * probe).astype(np.float32)[None, :])))[0])
        assert inner < 0.0, "the inside of the bend should be solid"
        assert outer > 0.0, "the outside of the bend should be empty"

        # And the whole section sits on the inner side, not merely this point.
        span = np.linspace(-3.0 * RADIUS, 3.0 * RADIUS, 401)
        u, v = np.meshgrid(span, span, indexing="ij")
        points = (u[..., None] * out_of_plane + v[..., None] * inward)
        solid = np.asarray(field(jnp.asarray(
            points.reshape(-1, 3).astype(np.float32)))) < 0
        along_inward = v.reshape(-1)[solid]
        assert solid.any(), "no solid found on the bisector"
        assert along_inward.min() > -0.05, (
            f"the section reaches {along_inward.min():.3f} onto the outer "
            "side; it should stop at the corner")


@pytest.mark.slow
class TestHowMuchIsLost:
    """Volume, in profile radii of channel length."""

    def _lost_radii(self, radius, turn, k=0.0, resolution=140):
        from softcad.mesh.marching_cubes import marching_cubes

        area = math.pi * radius * radius
        run = 7.0 * radius
        path, _, _ = _bend_path(turn, run=run)
        field = _quiet(Sketch.circle(radius, segments=64), path, k=k)
        margin = run + 2 * radius
        mesh = marching_cubes(
            field,
            bounds=((-margin, -2 * radius, -margin), (margin, 2 * radius, margin)),
            resolution=(resolution,) * 3)
        v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        t = v[f]
        volume = float(np.einsum("ij,ij->i", t[:, 0],
                                 np.cross(t[:, 1], t[:, 2])).sum() / 6.0)
        return (area * 2 * run - volume) / area / radius

    def test_the_loss_is_scale_invariant(self):
        """What makes "in radii" a legitimate unit rather than a convenience.

        If the notch were not a fixed multiple of the profile size, the
        recorded table would be a property of one test part.
        """
        for turn in (60.0, 90.0):
            ratios = [self._lost_radii(r, turn) for r in (2.0, 3.0, 5.0)]
            assert max(ratios) - min(ratios) < 0.02, (
                f"turn {turn}: loss/radius varies with size: {ratios}")

    def test_the_recorded_table_still_describes_the_code(self):
        for turn, recorded in BEND_LOSS_IN_RADII:
            measured = self._lost_radii(RADIUS, turn)
            assert measured == pytest.approx(recorded, abs=0.03), (
                f"turn {turn}: recorded {recorded}, measured {measured:.3f}")

    def test_a_sharper_bend_loses_more(self):
        losses = [self._lost_radii(RADIUS, t) for t in (30.0, 60.0, 90.0, 120.0)]
        assert losses == sorted(losses), losses

    def test_blend_fills_the_notch_and_then_overshoots(self):
        """`k` is a real mitigation and not a correction.

        Recorded because "pass k > 0" would otherwise read as a fix: past
        about one profile radius the blend puts *more* material at the corner
        than a mitered joint would have, so it trades a notch for a bulge.
        """
        losses = [self._lost_radii(RADIUS, 90.0, k=ratio * RADIUS)
                  for ratio, _ in BEND_BLEND_RESPONSE]
        assert losses == sorted(losses, reverse=True), (
            f"blend does not monotonically fill the notch: {losses}")
        assert losses[0] > 0.0, "no notch to fill at k=0"
        assert losses[-1] < 0.0, (
            f"the largest blend no longer overshoots: {losses}")


class TestTheWarning:
    PROFILE = Sketch.circle(RADIUS, segments=32)

    def _warnings(self, path, **kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sweep_along_path(self.PROFILE, path, **kwargs)
        return [str(w.message) for w in caught if "sharpest bend" in str(w.message)]

    def test_a_straight_path_is_silent(self):
        assert not self._warnings([(0.0, 0.0, 0.0), (RUN, 0.0, 0.0)])

    def test_a_gentle_bend_is_silent(self):
        """Below the floor the notch is smaller than the meshing error, and a
        warning on every non-straight path is one nobody reads."""
        path, _, _ = _bend_path(30.0)
        assert not self._warnings(path)

    def test_a_sharp_bend_warns_once_and_names_the_angle(self):
        path, _, _ = _bend_path(90.0)
        messages = self._warnings(path)
        assert len(messages) == 1
        assert "90.0 degrees" in messages[0]
        assert "0.465" in messages[0], "the message should carry the measurement"

    def test_a_path_with_several_corners_warns_once_about_the_worst(self):
        """Six corners would otherwise give six near-identical notes."""
        path = [(-20.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 20.0),
                (10.0, 0.0, 26.0), (10.0, 12.0, 26.0)]
        messages = self._warnings(path)
        assert len(messages) == 1
        assert "90.0 degrees" in messages[0]

    def test_the_floor_is_where_the_table_says_it_is(self):
        assert BEND_WARN_DEGREES == 45.0
        below = [loss for turn, loss in BEND_LOSS_IN_RADII
                 if turn < BEND_WARN_DEGREES]
        above = [loss for turn, loss in BEND_LOSS_IN_RADII
                 if turn > BEND_WARN_DEGREES]
        assert max(below) < min(above), (
            "the floor no longer separates the recorded losses")


class TestTheWarningReachesTheNode:
    def test_a_sharp_cornered_sweep_says_so_on_the_node(self):
        from softcad.tree.document import Document
        from softcad.tree.nodes import NODE_TYPES

        doc = Document()
        doc.add(NODE_TYPES["Sweep"](params={
            "sketch": {"kind": "circle", "radius": RADIUS},
            "path": [[-20, 0, 0], [0, 0, 0], [0, 0, 20]],
            "up": [0, 1, 0],
        }))
        notes = [m for msgs in doc.node_notes().values() for m in msgs]
        assert any("sharpest bend" in m for m in notes)

    def test_a_gently_cornered_sweep_does_not(self):
        from softcad.tree.document import Document
        from softcad.tree.nodes import NODE_TYPES

        path, _, _ = _bend_path(30.0)
        doc = Document()
        doc.add(NODE_TYPES["Sweep"](params={
            "sketch": {"kind": "circle", "radius": RADIUS},
            "path": [list(p) for p in path],
            "up": [0, 1, 0],
        }))
        notes = [m for msgs in doc.node_notes().values() for m in msgs]
        assert not any("sharpest bend" in m for m in notes)
