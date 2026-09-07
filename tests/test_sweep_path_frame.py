"""A3, last part: the profile's frame along a swept path.

`sweep_along_path` has no `axis` to replace — a path carries its own
directions. What it never let a caller choose is the profile's **roll** about
the path, and the rule it used instead had a hole in it.

The rule was: rotate the profile by the smallest rotation taking `+z` to the
segment direction. That is discontinuous at `-z`, and not fixably so —
approaching straight-down from different sides gives different rolls, so no
value at the pole is the limit of all of them. The consequence was a downward
channel silently rolled 180 degrees relative to any neighbouring non-vertical
one. It meshed, solved and exported perfectly; a round profile hid it
completely, which is why nothing had noticed.

Two changes, verified separately because they fix different things:

* Segments after the first are **carried** from the previous direction, so
  adjacent segments of one path cannot twist relative to each other.
* `up` fixes the first segment's roll, which is what makes the whole
  construction equivariant under rigid rotation.
"""

import math
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from softcad.fields.ops import union
from softcad.fields.sweep import (
    _align_and_place,
    _extrude_prism,
    sweep_along_path,
)
from softcad.sketch.profile import Sketch

#: An L. Any roll about the path is visible in it; a circle or a square would
#: hide a 180-degree roll entirely, which is exactly how this survived.
L_PROFILE = [(-1.0, -1.0), (5.0, -1.0), (5.0, 1.0),
             (1.0, 1.0), (1.0, 5.0), (-1.0, 5.0)]


def _profile():
    return Sketch.polygon(L_PROFILE)


def _points(lo=-8.0, hi=12.0, n=17):
    axis = np.linspace(lo, hi, n, dtype=np.float32)
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"),
                    axis=-1).reshape(-1, 3).astype(np.float32)


def _rotation(axis, angle):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _quiet(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return sweep_along_path(*args, **kwargs)


def _per_direction_sweep(sketch, path):
    """The rule this module used before: frame derived from each direction.

    Kept as a reference implementation rather than deleted, so the size of the
    behaviour change stays measurable instead of being asserted from memory.
    """
    pts = [jnp.asarray(p, dtype=jnp.float32) for p in path]
    result = None
    for start, end in zip(pts[:-1], pts[1:]):
        vec = end - start
        length = float(jnp.linalg.norm(vec))
        field = _align_and_place(_extrude_prism(sketch, length), vec / length, start)
        result = field if result is None else union(result, field)
    return result


class TestThePoleFlip:
    """The bug. A path a hair off vertical, against one exactly vertical."""

    TILTS = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)

    def _gap(self, tilt, **kwargs):
        grid = jnp.asarray(_points(-7.0, 11.0))
        straight = _quiet(_profile(), [(0.0, 0.0, 10.0), (0.0, 0.0, 0.0)], **kwargs)
        tilted = _quiet(_profile(), [(0.0, 0.0, 10.0), (tilt * 10, 0.0, 0.0)], **kwargs)
        return float(np.abs(np.asarray(straight(grid))
                            - np.asarray(tilted(grid))).max())

    def test_the_per_direction_rule_does_not_converge(self):
        """The defect, pinned against the old implementation.

        A discontinuity is not a large error — it is an error that *does not
        shrink*. This gap holds at 4.000 across four decades of tilt.
        """
        grid = jnp.asarray(_points(-7.0, 11.0))
        straight = _per_direction_sweep(_profile(),
                                        [(0.0, 0.0, 10.0), (0.0, 0.0, 0.0)])
        gaps = []
        for tilt in (1e-2, 1e-4, 1e-6):
            tilted = _per_direction_sweep(
                _profile(), [(0.0, 0.0, 10.0), (tilt * 10, 0.0, 0.0)])
            gaps.append(float(np.abs(np.asarray(straight(grid))
                                     - np.asarray(tilted(grid))).max()))
        assert all(g > 3.9 for g in gaps), gaps
        assert max(gaps) - min(gaps) < 0.02, (
            f"the gap should be flat in the tilt, not shrinking: {gaps}")

    def test_up_makes_it_continuous(self):
        """With the roll pinned, the error is O(tilt) as continuity requires."""
        gaps = [self._gap(t, up=(1.0, 0.0, 0.0)) for t in self.TILTS]
        assert gaps[0] < 0.5, f"a 1e-2 tilt should be a small change: {gaps}"
        for coarse, fine in zip(gaps, gaps[1:]):
            assert fine <= coarse + 1e-6, f"not monotone in the tilt: {gaps}"
        assert gaps[-1] == pytest.approx(0.0, abs=1e-4)

    def test_a_near_vertical_start_without_up_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sweep_along_path(_profile(), [(0.0, 0.0, 10.0), (0.0, 0.0, 0.0)])
        assert any("arbitrary convention" in str(w.message) for w in caught)

    def test_giving_up_silences_it(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sweep_along_path(_profile(), [(0.0, 0.0, 10.0), (0.0, 0.0, 0.0)],
                             up=(1.0, 0.0, 0.0))
        assert not caught

    def test_an_ordinary_path_does_not_warn(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sweep_along_path(_profile(), [(0.0, 0.0, 0.0), (10.0, 2.0, 1.0)])
        assert not caught


class TestRigidRotationEquivariance:
    """Rotating the path and its `up` together must rotate the solid.

    The strongest available check: it constrains every segment's frame at
    once, and it is exact rather than approximate.
    """

    PATH = [(0.0, 0.0, 10.0), (0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (5.0, 4.0, -3.0)]
    UP = (1.0, 0.0, 0.0)

    def _residual(self, rotation, up):
        points = _points()
        grid = jnp.asarray(points)
        base = _quiet(_profile(), self.PATH, up=up)
        turned = _quiet(_profile(),
                        [tuple(rotation @ np.array(p)) for p in self.PATH],
                        up=None if up is None else tuple(rotation @ np.array(up)))
        # S'(p) must equal S(R^-1 p); for a rotation, R^-1 = R^T, so
        # `points @ rotation` is `R^T p` row-wise.
        pulled = np.asarray(base(jnp.asarray((points @ rotation).astype(np.float32))))
        return float(np.abs(np.asarray(turned(grid)) - pulled).max())

    @pytest.mark.parametrize("axis,degrees", [
        ((1, 0, 0), 30), ((0, 1, 0), 90), ((1, 1, 1), 155),
    ])
    def test_it_is_exactly_equivariant_with_up(self, axis, degrees):
        residual = self._residual(_rotation(axis, math.radians(degrees)), self.UP)
        assert residual == pytest.approx(0.0, abs=1e-4), residual

    def test_without_up_it_is_not(self):
        """Which is what `up` buys, and what makes the zeros above meaningful.

        Without it the first frame is tied to world `+z` rather than to the
        path, so rotating the path does not rotate the solid.
        """
        residual = self._residual(_rotation((1, 1, 1), math.radians(155)), None)
        assert residual > 1.0, (
            f"the equivariance check passed without `up` ({residual}); it "
            "cannot then be evidence that `up` does anything")


class TestTheFrameIsCarriedAlongThePath:
    def _diff(self, path):
        grid = jnp.asarray(_points(-10.0, 14.0, 19))
        new = np.asarray(_quiet(_profile(), path)(grid))
        old = np.asarray(_per_direction_sweep(_profile(), path)(grid))
        return float(np.abs(new - old).max())

    @pytest.mark.parametrize("path", [
        [(0, 0, 0), (0, 0, 10), (8, 0, 10)],          # xz
        [(0, 0, 0), (10, 0, 0), (10, 0, 8)],          # xz
        [(0, 0, 0), (0, 10, 0), (0, 10, 8)],          # yz
        [(0, 0, 0), (7, 7, 0), (7, 7, 9)],            # the diagonal x = y
    ])
    def test_paths_in_a_vertical_plane_are_untouched(self, path):
        """Unchanged exactly when the path lies in a plane containing world z.

        Not "planar" — that was the first guess and it is wrong. A horizontal
        path is planar and moves by 4.000. The rule that matters is which
        *great circle* the directions lie on: the old frame was the minimal
        rotation from `+z`, and transport along a great circle **through the
        pole** coincides with the direct rotation from the pole, so the
        holonomy is zero only there. Every existing use in this repo is
        xz-planar, which is why the change costs no stored geometry.
        """
        assert self._diff(path) == pytest.approx(0.0, abs=1e-5)

    @pytest.mark.parametrize("path", [
        [(0, 0, 0), (6, 0, 0), (6, 9, 0)],            # horizontal: planar, moves
        [(0, 0, 0), (6, 0, 0), (6, 9, 0), (0, 9, 0)],
        [(0, 0, 0), (8, 0, 2), (8, 6, 3.5)],          # a tilted, non-vertical plane
        [(0, 0, 0), (9, 1, 2), (12, 8, 3), (6, 11, 9)],
        [(0, 0, 0), (6, 1, 1), (9, 6, 2), (6, 10, 4), (1, 9, 6), (-1, 4, 8)],
    ])
    def test_paths_off_that_great_circle_do_change(self, path):
        """Where transport differs, it differs because of real holonomy.

        Recorded rather than hidden: this *is* a behaviour change for any path
        not in a vertical plane, carrying an orientation-bearing profile. It
        is the twist being removed. The first entry is deliberately a planar
        path, to pin that planarity is not the criterion.
        """
        assert self._diff(path) > 1.0

    def test_the_library_channel_is_bit_for_bit_unchanged(self):
        """The one existing caller. Pinned so the claim stays checkable."""
        from softcad.library.actuators import pneumatic_channel

        grid = jnp.asarray(_points(-20.0, 34.0, 13))
        for path in ([(0, 0, 0), (0, 0, 30), (25, 0, 30)],
                     [(-18, 0, 0), (18, 0, 0)]):
            new = np.asarray(_quiet_channel(pneumatic_channel, path)(grid))
            old = np.asarray(_per_direction_sweep(
                Sketch.circle(2.0, segments=24), path)(grid))
            assert np.abs(new - old).max() == pytest.approx(0.0, abs=1e-6)


def _quiet_channel(builder, path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return builder(path, radius=2.0)


class TestStraightPathInvariants:
    """Cheap checks the construction must not fail, whatever the framing."""

    def test_subdividing_a_straight_path_gives_the_same_solid(self):
        """The *solid* is identical; the field is not, and only inside.

        `union` is `min`, and near the seam between two abutting prisms the
        minimum underestimates how deep a point is inside their union — each
        prism sees its own internal face. Measured: the signs agree
        everywhere, the largest field difference is 0.305, and it is exactly
        0.000 wherever `|sdf| > 0.5`. Asserting field equality here fails for
        a reason that has nothing to do with the framing under test.
        """
        # Offset so the grid misses the seam planes at x = 3 and x = 7.5
        # rather than sampling them. A grid aligned to the geometry it is
        # measuring reports the rounding, not the shape — and here a whole
        # plane of 225 points lands on one seam, where the field reads -0.0
        # for points that are inside. The seam itself has its own test below.
        points = _points(-8.0, 14.0, 15) + np.float32(0.041)
        grid = jnp.asarray(points)
        whole = np.asarray(_quiet(_profile(),
                                  [(0.0, 0.0, 0.0), (12.0, 0.0, 0.0)])(grid))
        split = np.asarray(_quiet(_profile(),
                                  [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0),
                                   (7.5, 0.0, 0.0), (12.0, 0.0, 0.0)])(grid))
        assert (whole < 0).any(), "compared two empty fields"

        assert np.array_equal(whole < 0, split < 0), "the solid changed"

        # The field differs, and exactly where it is allowed to. `union` is
        # `min`, which near a seam returns each prism's distance to its own
        # internal face — so interior depth is under-reported, by up to 0.857
        # here. Three separate claims, because the magnitude alone would not
        # distinguish this from a real geometry change:
        difference = np.abs(whole - split)
        assert difference[whole >= 0].max() == pytest.approx(0.0, abs=1e-6), (
            "exterior distances moved; those are exact and must not")
        assert difference[whole < 0].max() > 0.1, (
            "no interior difference at all, so this test is not exercising "
            "the seam it exists to describe")
        assert bool((split >= whole - 1e-5).all()), (
            "the split field is deeper somewhere than the whole one; `min` "
            "can only under-report depth, so that would be a real change")

    def test_a_seam_reads_as_the_surface_though_it_is_inside(self):
        """The artefact above, pinned as its own property.

        `union` is `min`, and at the joint between two abutting prisms both
        axial terms are exactly zero, so the union reports 0 for a point that
        is interior to the solid. Harmless for meshing — marching cubes places
        a surface there and immediately closes it again — but it is why a
        sign-based comparison across a seam is not a comparison of solids.
        """
        seam = jnp.asarray(np.array([[3.0, 0.0, 0.0]], dtype=np.float32))
        whole = float(np.asarray(_quiet(
            _profile(), [(0.0, 0.0, 0.0), (12.0, 0.0, 0.0)])(seam))[0])
        split = float(np.asarray(_quiet(
            _profile(), [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0),
                         (12.0, 0.0, 0.0)])(seam))[0])
        assert whole < -0.1, "the test point is not inside the solid"
        assert split == pytest.approx(0.0, abs=1e-7)

    @pytest.mark.slow
    def test_a_straight_sweep_has_the_prism_volume(self):
        """Closed form: a straight sweep of a `w x h` rectangle is `w h L`."""
        from softcad.mesh.marching_cubes import marching_cubes

        width, height, length = 4.0, 6.0, 15.0
        field = _quiet(Sketch.rectangle(width, height),
                       [(0.0, 0.0, 0.0), (length, 0.0, 0.0)])
        mesh = marching_cubes(field, bounds=((-2.0, -6.0, -6.0), (17.0, 6.0, 6.0)),
                              resolution=(160, 160, 160))
        v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        t = v[f]
        volume = float(np.einsum("ij,ij->i", t[:, 0],
                                 np.cross(t[:, 1], t[:, 2])).sum() / 6.0)
        assert volume / (width * height * length) == pytest.approx(1.0, abs=0.02)


class TestDegenerateInputIsRefused:
    def test_a_repeated_path_point_is_refused(self):
        """A zero-length segment has no direction, so it would contribute a
        prism with an undefined frame rather than nothing."""
        with pytest.raises(ValueError, match="coincide"):
            sweep_along_path(_profile(), [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                                          (5.0, 0.0, 0.0)])

    def test_a_single_point_is_refused(self):
        with pytest.raises(ValueError, match="at least two points"):
            sweep_along_path(_profile(), [(0.0, 0.0, 0.0)])

    def test_up_parallel_to_the_first_segment_is_refused(self):
        """It fixes no rotation, and normalising the zero projection would put
        NaN into the field — absent geometry rather than an error."""
        with pytest.raises(ValueError, match="parallel to the first path segment"):
            sweep_along_path(_profile(), [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)],
                             up=(1.0, 0.0, 0.0))

    def test_a_hairpin_still_builds(self):
        """A path doubling back exactly has no preferred roll, so the choice
        is arbitrary — but it must be deterministic and must not be NaN."""
        grid = jnp.asarray(_points(-8.0, 12.0, 13))
        field = _quiet(_profile(), [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0),
                                    (0.0, 0.0, 0.0)])
        values = np.asarray(field(grid))
        assert np.all(np.isfinite(values))
        assert (values < 0).any()


class TestTheNodeCarriesUp:
    SKETCH = {"kind": "rectangle", "width": 4.0, "height": 2.0}

    def _doc(self, params):
        from softcad.tree.document import Document
        from softcad.tree.nodes import NODE_TYPES

        doc = Document()
        doc.add(NODE_TYPES["Sweep"](params=params))
        return doc

    def test_up_survives_the_json_round_trip(self):
        from softcad.tree.document import Document

        doc = self._doc({"sketch": self.SKETCH,
                         "path": [[0, 0, 10], [0, 0, 0]], "up": [1, 0, 0]})
        grid = jnp.asarray(_points(-6.0, 11.0, 11))
        before = np.asarray(doc.compile()(grid))
        after = np.asarray(Document.from_json(doc.to_json()).compile()(grid))
        assert np.abs(before - after).max() == 0.0
        assert (before < 0).any(), "round-trip compared two empty fields"

    def test_a_stored_document_without_up_still_builds_and_says_why(self):
        """A limit that reaches no user is not a limit."""
        doc = self._doc({"sketch": self.SKETCH,
                         "path": [[0, 0, 10], [0, 0, 0]]})
        notes = [m for msgs in doc.node_notes().values() for m in msgs]
        assert any("arbitrary convention" in m for m in notes)

    def test_giving_up_clears_the_note(self):
        doc = self._doc({"sketch": self.SKETCH,
                         "path": [[0, 0, 10], [0, 0, 0]], "up": [1, 0, 0]})
        notes = [m for msgs in doc.node_notes().values() for m in msgs]
        assert not any("arbitrary convention" in m for m in notes)
