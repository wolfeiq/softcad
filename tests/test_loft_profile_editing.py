"""A loft's two profiles are editable from the panel.

`LoftParams` had a distance slider, a blend direction, and a note reading
"edit the profiles themselves in the document for now". For anyone not editing
project JSON by hand, a Loft placed in the application was stuck with whatever
it was created with — which is most of what a loft is for.

The sketch editor already existed inside `SketchExtrudeParams`; this extracts
it as `SketchEditor` and gives the loft two.

Verified against the frustum closed form rather than by checking that a
control appeared: a linear blend between two squares of half-width `ha` and
`hb` over distance `L` encloses `4L/3 (ha^2 + ha hb + hb^2)`, so changing the
end profile has a predicted volume and the edit either reaches the geometry or
it does not.
"""

import numpy as np
import pytest

from softcad.mesh.marching_cubes import marching_cubes
from softcad.tree.document import Document
from softcad.tree.nodes import NODE_TYPES

DISTANCE = 12.0
START_HALF = 4.0


def _document(end_half, start_half=START_HALF):
    doc = Document()
    doc.add(NODE_TYPES["Loft"](name="Lf", params={
        "sketch_a": {"kind": "rectangle", "width": 2 * start_half,
                     "height": 2 * start_half},
        "sketch_b": {"kind": "rectangle", "width": 2 * end_half,
                     "height": 2 * end_half},
        "distance": DISTANCE}))
    return doc


def _frustum(start_half, end_half):
    return (4 * DISTANCE / 3
            * (start_half ** 2 + start_half * end_half + end_half ** 2))


def _volume(field, n=140):
    mesh = marching_cubes(field, bounds=((-9, -9, -2), (9, 9, DISTANCE + 2)),
                          resolution=(n, n, n))
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    t = v[f]
    return float(np.einsum("ij,ij->i", t[:, 0],
                           np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


class TestTheEditReachesTheGeometry:
    def test_a_smaller_end_profile_gives_a_smaller_solid(self):
        """The cheapest statement of the capability: the parameter does
        something. Meshed coarsely because only the ordering is claimed."""
        volumes = [_volume(_document(h).compile(), n=64)
                   for h in (4.0, 3.0, 2.0, 1.0)]
        assert volumes == sorted(volumes, reverse=True), volumes

    @pytest.mark.slow
    @pytest.mark.parametrize("end_half,expected_ratio", [
        (4.0, 0.9997), (3.0, 0.9977), (2.0, 0.9902), (1.0, 0.9716),
    ])
    def test_it_tracks_the_frustum_closed_form(self, end_half, expected_ratio):
        """`4L/3 (ha^2 + ha hb + hb^2)`. Each recorded ratio is pinned rather
        than a single tolerance, because they are not equal — the deficit
        grows as the end profile shrinks, which is the corner chamfer measured
        in 2.43 becoming a larger fraction of a smaller section."""
        measured = _volume(_document(end_half).compile())
        ratio = measured / _frustum(START_HALF, end_half)
        assert ratio == pytest.approx(expected_ratio, abs=0.004)

    @pytest.mark.slow
    def test_the_deficit_grows_as_the_end_profile_shrinks(self):
        """Stated as a trend, so a change that made the loft uniformly worse
        would not pass by matching one point."""
        ratios = [_volume(_document(h).compile()) / _frustum(START_HALF, h)
                  for h in (4.0, 3.0, 2.0, 1.0)]
        assert ratios == sorted(ratios, reverse=True), ratios
        assert all(r <= 1.0 for r in ratios), ratios

    def test_both_profiles_survive_the_json_round_trip(self):
        doc = _document(2.0)
        before = doc.get_node(doc.root_id).params
        after = Document.from_json(doc.to_json()).get_node(doc.root_id).params
        assert after["sketch_a"] == before["sketch_a"]
        assert after["sketch_b"] == before["sketch_b"]

    def test_editing_the_start_profile_also_works(self):
        """Both, not just the one that happened to be wired first."""
        wide = _volume(_document(2.0, start_half=6.0).compile(), n=64)
        narrow = _volume(_document(2.0, start_half=3.0).compile(), n=64)
        assert wide > narrow

    @pytest.mark.parametrize("kind,params", [
        ("rectangle", {"width": 8.0, "height": 6.0}),
        ("circle", {"radius": 4.0}),
        ("polygon", {"points": [[-4, -3], [4, -3], [4, 3], [-4, 3]]}),
    ])
    def test_every_kind_the_panel_offers_compiles_as_a_loft_profile(self, kind,
                                                                    params):
        doc = Document()
        doc.add(NODE_TYPES["Loft"](name="Lf", params={
            "sketch_a": {"kind": kind, **params},
            "sketch_b": {"kind": "rectangle", "width": 4.0, "height": 4.0},
            "distance": DISTANCE}))
        field = doc.compile()
        grid = np.stack(np.meshgrid(*[np.linspace(-8, 8, 11)] * 2,
                                    np.linspace(0, DISTANCE, 11),
                                    indexing="ij"), axis=-1).reshape(-1, 3)
        import jax.numpy as jnp

        assert (np.asarray(field(jnp.asarray(grid.astype(np.float32)))) < 0).any()


class TestThePanel:
    def _source(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        return (root / "frontend" / "src" / "components"
                / "ParamPanel.tsx").read_text(encoding="utf-8")

    def _block(self, name):
        """A component's body, sliced to the next top-level declaration.

        Structural rather than named: session 145 pinned a slice to whichever
        component happened to follow and it broke when that component was
        rewritten, producing failures about the wrong thing entirely.
        """
        import re

        source = self._source()
        start = source.index(f"function {name}")
        nxt = re.search(r"^(?:function|const|class)\s", source[start + 1:], re.M)
        assert nxt, f"no declaration follows {name}"
        block = source[start:start + 1 + nxt.start()]
        assert "return (" in block, f"the slice captured no body for {name}"
        return block

    def test_the_loft_panel_edits_both_profiles(self):
        block = self._block("LoftParams")
        assert "setParam('sketch_a'" in block
        assert "setParam('sketch_b'" in block

    def test_the_stale_instruction_is_gone(self):
        """It told the user to go and edit the document by hand.

        Checked in the rendered note rather than the whole file: the phrase
        still appears in `SketchEditor`'s docstring, which quotes the old
        instruction to explain why the component exists. Searching the source
        would fail on the explanation.
        """
        block = self._block("LoftParams")
        assert "profiles themselves in the document" not in block

    def test_the_editor_is_shared_rather_than_duplicated(self):
        """Two copies would drift, and the extrude panel is the one with the
        polygon canvas and the fillet guard already in it."""
        source = self._source()
        assert source.count("function SketchEditor") == 1
        extrude = self._block("SketchExtrudeParams")
        assert "<SketchEditor" in extrude

    def test_the_kinds_offered_are_the_kinds_the_kernel_accepts(self):
        """A cross-boundary check: TypeScript option strings against the
        kernel's own dispatch."""
        import re

        block = self._block("SketchEditor")
        offered = set(re.findall(r'<option value="(\w+)">', block))

        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        nodes = (root / "softcad" / "tree" / "nodes.py").read_text(encoding="utf-8")
        start = nodes.index("def _sketch_from_params")
        dispatch = nodes[start:nodes.index("raise ValueError", start)]
        accepted = set(re.findall(r'kind == "(\w+)"', dispatch))

        assert offered == accepted, (offered, accepted)
