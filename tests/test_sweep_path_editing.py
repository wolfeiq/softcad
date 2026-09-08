"""A sweep's path and profile are editable from the panel.

`SweepParams` had a corner-blend slider and a profile-roll control. The two
things that actually define a swept solid — the polyline it follows and the
section it carries — could not be touched from the application at all, so a
Sweep placed there was frozen as created unless you hand-edited project JSON.
Recorded as not done in 2.46 and again in 2.58.

Verified against closed forms rather than by checking that controls appeared:

* A straight path of length `L` carrying area `A` encloses `A L`.
* A 90-degree corner loses **0.465 profile radii** of channel length — measured
  in 2.45 by a different probe, driving `sweep_along_path` directly. An edited
  path routed through the *node* reproduces it at 0.473, which is the check
  that the edit reaches the same geometry the kernel was characterised on.
"""

import math
import warnings

import numpy as np
import pytest

from softcad.mesh.marching_cubes import marching_cubes
from softcad.tree.document import Document
from softcad.tree.nodes import NODE_TYPES

RADIUS = 3.0
AREA = math.pi * RADIUS * RADIUS

#: Channel length lost at a 90-degree corner, in profile radii, from 2.45.
CORNER_LOSS_RADII = 0.465


def _document(path, radius=RADIUS):
    doc = Document()
    doc.add(NODE_TYPES["Sweep"](name="S", params={
        "sketch": {"kind": "circle", "radius": radius, "segments": 64},
        "path": path, "blend": 0.0, "up": [0, 1, 0]}))
    return doc


def _volume(field, low, high, n=180):
    mesh = marching_cubes(field, bounds=(low, high), resolution=(n, n, n))
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    t = v[f]
    return float(np.einsum("ij,ij->i", t[:, 0],
                           np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def _straight(length, n=150):
    field = _document([[-length / 2, 0, 0], [length / 2, 0, 0]]).compile()
    half = length / 2 + 10
    return _volume(field, (-half, -8, -8), (half, 8, 8), n=n)


class TestTheEditReachesTheGeometry:
    def test_a_longer_path_gives_a_longer_solid(self):
        """The cheapest statement that the parameter does something."""
        volumes = [_straight(length, n=80) for length in (20.0, 30.0, 40.0)]
        assert volumes == sorted(volumes), volumes

    @pytest.mark.slow
    @pytest.mark.parametrize("length", [20.0, 30.0, 40.0, 60.0])
    def test_a_straight_path_encloses_area_times_length(self, length):
        ratio = _straight(length) / (AREA * length)
        assert ratio == pytest.approx(1.0, abs=0.006)

    @pytest.mark.slow
    def test_the_volume_is_linear_in_path_length(self):
        """Stated as a ratio between two lengths, so a constant offset — a
        mesher adding a fixed skin, say — could not pass it."""
        short, long = _straight(20.0), _straight(60.0)
        assert long / short == pytest.approx(3.0, abs=0.02)

    @pytest.mark.slow
    def test_a_corner_loses_what_2_45_measured(self):
        """The cross-check that matters: 2.45 drove `sweep_along_path`
        directly and measured 0.465 radii lost at a right angle. Reaching the
        same number through an edited path on the *node* is evidence the edit
        lands on the geometry the kernel was characterised on, not merely on
        something that meshes.
        """
        low, high = (-36, -8, -8), (8, 8, 36)
        bent = _volume(_document([[-30, 0, 0], [0, 0, 0], [0, 0, 30]]).compile(),
                       low, high)
        lost_radii = (AREA * 60.0 - bent) / AREA / RADIUS
        assert lost_radii == pytest.approx(CORNER_LOSS_RADII, abs=0.05), lost_radii

    def test_the_profile_is_editable_too(self):
        """Not just the path — the section was equally unreachable."""
        thin = _volume(_document([[-15, 0, 0], [15, 0, 0]], radius=2.0).compile(),
                       (-25, -8, -8), (25, 8, 8), n=80)
        thick = _volume(_document([[-15, 0, 0], [15, 0, 0]], radius=4.0).compile(),
                        (-25, -8, -8), (25, 8, 8), n=80)
        assert thick / thin == pytest.approx(4.0, abs=0.2), (thin, thick)

    def test_the_path_survives_the_json_round_trip(self):
        doc = _document([[0, 0, 0], [10, 0, 0], [10, 12, 0]])
        before = doc.get_node(doc.root_id).params
        after = Document.from_json(doc.to_json()).get_node(doc.root_id).params
        assert after["path"] == before["path"]
        assert after["sketch"] == before["sketch"]


class TestTheKernelStillRefusesWhatItRefused:
    """The editor must not be able to author a path the kernel rejects — and
    the kernel must go on rejecting it if something else does."""

    def test_a_single_point_is_refused(self):
        with pytest.raises(ValueError, match="at least two points"):
            _document([[0, 0, 0]]).compile()

    def test_coincident_points_are_refused(self):
        with pytest.raises(ValueError, match="coincide"):
            _document([[0, 0, 0], [0, 0, 0], [10, 0, 0]]).compile()


class TestThePanel:
    def _source(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        return (root / "frontend" / "src" / "components"
                / "ParamPanel.tsx").read_text(encoding="utf-8")

    def _block(self, name):
        """Sliced to the next top-level declaration — structural, because a
        slice keyed to whichever component follows breaks when that component
        is edited (session 145, and twice since)."""
        import re

        source = self._source()
        start = source.index(f"function {name}")
        nxt = re.search(r"^(?:function|const|class)\s", source[start + 1:], re.M)
        assert nxt, f"no declaration follows {name}"
        block = source[start:start + 1 + nxt.start()]
        assert "return (" in block
        return block

    def test_the_sweep_panel_edits_the_path_and_the_profile(self):
        block = self._block("SweepParams")
        assert "setParam('path'" in block
        assert "setParam('sketch'" in block
        assert "<PathEditor" in block and "<SketchEditor" in block

    def test_a_point_can_be_added_and_removed(self):
        block = self._block("PathEditor")
        assert "Add point" in block
        assert "path.filter" in block

    def test_removal_stops_at_two_points(self):
        """The kernel refuses a one-point path; the editor should not be able
        to author one and then report a compile error."""
        block = self._block("PathEditor")
        assert "path.length <= 2" in block
        assert "disabled" in block

    def test_a_new_point_does_not_duplicate_the_last(self):
        """Appending a copy would make a zero-length segment, which is the
        other thing the kernel refuses."""
        block = self._block("PathEditor")
        assert "delta" in block and "zero" in block

    def test_a_duplicate_is_reported_where_it_is_made(self):
        block = self._block("PathEditor")
        assert "are the same" in block
        assert "undefined frame" in block

    def test_the_default_path_is_one_the_kernel_accepts(self):
        """The panel's fallback becomes real geometry the moment a node is
        placed, so it has to satisfy both guards."""
        import re

        block = self._block("SweepParams")
        match = re.search(r"path as number\[\]\[\]\) \?\?\s*(\[\[.*?\]\])", block,
                          re.S)
        assert match, "no default path in the panel"
        default = eval(match.group(1))          # noqa: S307 — a literal from source
        assert len(default) >= 2
        assert default[0] != default[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _document(default).compile()
