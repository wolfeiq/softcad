"""A revolve's profile is editable, and can be drawn.

`RevolveParams` had three sliders — width, height, offset — and never set the
sketch `kind`. A revolve placed in the application could only ever have a
rectangular section, which for this project is the wrong restriction to have:
bellows, diaphragms, bladders and tubes are all solids of revolution with
*shaped* profiles, and the node's own docstring says so.

The last of the four sweep nodes to get a real profile editor, after loft
(2.58) and sweep-along-path (2.59).

Verified with Pappus's theorem, `V = 2 pi Rbar A`, which holds for any solid
of revolution and so covers every profile kind the panel offers — including a
drawn polygon, whose area and centroid are computed independently by the
shoelace formula rather than taken from the mesh.
"""

import math
import warnings

import numpy as np
import pytest

from softcad.mesh.marching_cubes import marching_cubes
from softcad.tree.document import Document
from softcad.tree.nodes import NODE_TYPES

#: An eight-point section with a fold in it — the shape the panel could not
#: express before, and the reason this capability is worth having here.
BELLOWS = [[6, -6], [12, -6], [12, -2], [8, -2],
           [8, 2], [12, 2], [12, 6], [6, 6]]


def _revolve(sketch):
    doc = Document()
    doc.add(NODE_TYPES["Revolve"](name="R", params={"sketch": sketch, "axis": "z"}))
    return doc


def _volume(sketch, half=22.0, n=200):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        field = _revolve(sketch).compile()
    mesh = marching_cubes(field, bounds=((-half,) * 3, (half,) * 3),
                          resolution=(n, n, n))
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    t = v[f]
    return float(np.einsum("ij,ij->i", t[:, 0],
                           np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def _area_and_centroid_radius(points):
    """Shoelace area and centroid `u`, computed here rather than measured.

    The whole point of the Pappus check is that the expected volume comes
    from the profile independently of anything the mesher did.
    """
    p = np.asarray(points, dtype=float)
    x, y = p[:, 0], p[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = 0.5 * cross.sum()
    centroid_x = ((x + np.roll(x, -1)) * cross).sum() / (6.0 * area)
    return abs(area), centroid_x


class TestTheFixtureItself:
    def test_the_bellows_area_and_centroid_are_what_pappus_will_use(self):
        """If this is wrong every volume below is measuring the fixture."""
        area, radius = _area_and_centroid_radius(BELLOWS)
        assert area == pytest.approx(56.0, abs=1e-9)
        assert radius == pytest.approx(8.7143, abs=1e-3)

    def test_the_bellows_stays_clear_of_the_axis(self):
        """`u` is a radius: anything at u < 0 is discarded, not folded."""
        assert min(point[0] for point in BELLOWS) > 0


@pytest.mark.slow
class TestEveryProfileKindRevolvesToItsPappusVolume:
    def test_a_rectangle(self):
        width, height, offset = 4.0, 6.0, 10.0
        expected = 2 * math.pi * offset * width * height
        measured = _volume({"kind": "rectangle", "width": width,
                            "height": height, "center": [offset, 0]})
        assert measured / expected == pytest.approx(1.0, abs=0.005)

    def test_a_circle_makes_a_torus(self):
        radius, offset = 3.0, 9.0
        expected = 2 * math.pi * offset * math.pi * radius ** 2
        measured = _volume({"kind": "circle", "radius": radius,
                            "center": [offset, 0], "segments": 96})
        assert measured / expected == pytest.approx(1.0, abs=0.005)

    def test_a_drawn_bellows_section(self):
        """The capability. A folded profile has no parametric form, so before
        this it could not be authored from the panel at all."""
        area, radius = _area_and_centroid_radius(BELLOWS)
        expected = 2 * math.pi * radius * area
        measured = _volume({"kind": "polygon", "points": BELLOWS})
        assert measured / expected == pytest.approx(1.0, abs=0.005)


class TestTheParametersDoWhatPappusSays:
    """Cheaper checks of the same law, at a coarse mesh — the *ratios* are
    exact in the continuum even where the absolute volume is not."""

    def test_volume_is_linear_in_the_offset(self):
        near = _volume({"kind": "rectangle", "width": 4.0, "height": 6.0,
                        "center": [6, 0]}, n=110)
        far = _volume({"kind": "rectangle", "width": 4.0, "height": 6.0,
                       "center": [12, 0]}, n=110)
        assert far / near == pytest.approx(2.0, abs=0.03)

    def test_volume_is_linear_in_the_profile_area(self):
        thin = _volume({"kind": "rectangle", "width": 2.0, "height": 6.0,
                        "center": [12, 0]}, n=110)
        thick = _volume({"kind": "rectangle", "width": 4.0, "height": 6.0,
                         "center": [12, 0]}, n=110)
        assert thick / thin == pytest.approx(2.0, abs=0.04)

    def test_the_profile_survives_the_json_round_trip(self):
        doc = _revolve({"kind": "polygon", "points": BELLOWS})
        before = doc.get_node(doc.root_id).params["sketch"]
        after = Document.from_json(doc.to_json()).get_node(
            doc.root_id).params["sketch"]
        assert after == before


class TestTheAxisGuardsStillHold:
    """2.42's guards, which a drawable profile makes far easier to trip."""

    def test_a_profile_entirely_past_the_axis_is_refused(self):
        mirrored = [[-u, v] for u, v in BELLOWS]
        with pytest.raises(ValueError, match="entirely at u <= 0"):
            _revolve({"kind": "polygon", "points": mirrored}).compile()

    def test_a_straddling_profile_warns(self):
        straddling = [[u - 9, v] for u, v in BELLOWS]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _revolve({"kind": "polygon", "points": straddling}).compile()
        assert any("crosses the revolve axis" in str(w.message) for w in caught)


class TestThePanel:
    def _block(self, name):
        import re
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        source = (root / "frontend" / "src" / "components"
                  / "ParamPanel.tsx").read_text(encoding="utf-8")
        start = source.index(f"function {name}")
        nxt = re.search(r"^(?:function|const|class)\s", source[start + 1:], re.M)
        assert nxt, f"no declaration follows {name}"
        block = source[start:start + 1 + nxt.start()]
        assert "return (" in block
        return block

    def test_the_profile_is_editable_at_all(self):
        assert "<SketchEditor" in self._block("RevolveParams")

    def test_the_offset_is_still_there_for_parametric_kinds(self):
        """It is not a position — it is the profile's distance from the axis,
        because the sketch's first coordinate *is* a radius."""
        block = self._block("RevolveParams")
        assert "offset from axis" in block
        assert "positioned" in block

    def test_a_drawn_profile_gets_no_offset_control(self):
        """A polygon carries its own coordinates; an offset slider would be a
        second, conflicting way to say where it is."""
        block = self._block("RevolveParams")
        assert "{!positioned &&" in block
        assert "carries its own coordinates" in block

    def test_switching_kind_keeps_the_profile_clear_of_the_axis(self):
        """A rectangle seeded at the origin straddles u = 0, and everything
        past it is discarded — handing someone that by default is a poor first
        move even though the node warns."""
        block = self._block("RevolveParams")
        assert "seeded" in block and "center: centre" in block

    def test_the_panel_states_what_crossing_the_axis_costs(self):
        block = self._block("RevolveParams")
        assert "discarded" in block
        assert "never negative" in block or "radius" in block
