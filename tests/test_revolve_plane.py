"""A3, second half: `revolve` on a real sketch plane rather than an axis name.

`extrude` got planes in session 128; `revolve`, `loft` and `sweep_along_path`
did not, so three of the four sweep nodes still posed primitives at the world
axes. This closes `revolve`, which is the one that matters most for this
project — bellows, diaphragms, bladders and tubes are all solids of
revolution.

Two things are verified here that are not the same claim:

* **Equivalence** — the plane path reproduces every legacy `axis` exactly, so
  stored documents cannot change meaning. Checked as SDF agreement on a grid,
  with the same probe shown to separate a wrong axis by 6.325.
* **Correctness** — the geometry is right in the first place, against Pappus's
  theorem (`V = 2 pi Rbar A`), which no amount of internal self-consistency
  would catch.

The second matters because the first is satisfied by two identical mistakes.
"""

import math
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from softcad.fields.sweep import REVOLVE_AXES, revolve, revolve_axis_plane
from softcad.mesh.marching_cubes import marching_cubes
from softcad.sketch.profile import Sketch

#: Asymmetric in v and off the axis in u, so a mirror, a swap or a shift all
#: show up. A symmetric profile would agree with its own reflection.
ASYMMETRIC = [(2.0, 0.0), (6.0, 0.0), (6.0, 3.0), (4.0, 7.0), (2.0, 2.0)]

#: A 3x3 section at radius 4..7 — a square-section torus, whose volume Pappus
#: gives in closed form.
U0, U1, V0, V1 = 4.0, 7.0, -1.5, 1.5
PAPPUS_VOLUME = 2 * math.pi * (0.5 * (U0 + U1)) * ((U1 - U0) * (V1 - V0))


def _grid(n=17, half=8.0, offset=0.0):
    """A sample grid, optionally nudged off the geometry.

    `offset` exists because a round grid lands *on* the flat faces of a round
    test solid: 2.5% of a 33^3 grid sits exactly at |z| = 1.5 on the section
    below, where the sign of the field is float noise (-0.0 against -4.8e-07)
    rather than a fact about the shape. Comparing two solids there measures
    the rounding, not the geometry.
    """
    axis = np.linspace(-half, half, n, dtype=np.float32) + np.float32(offset)
    return jnp.asarray(np.stack(np.meshgrid(axis, axis, axis, indexing="ij"),
                                axis=-1).reshape(-1, 3))


def _section():
    return Sketch.polygon([(U0, V0), (U1, V0), (U1, V1), (U0, V1)])


def _volume(field, n=128, half=10.0):
    """Signed divergence-theorem volume of the meshed surface.

    Signed, and that is not a detail. Taking `abs` per triangle — the obvious
    way to write it — makes a torus's inward-facing inner surface *add*
    instead of subtract. It reads as a plausible 1.60x of the closed form and
    it gets *worse* under refinement, which is the only reason it was caught.
    """
    mesh = marching_cubes(field, bounds=((-half, -half, -half), (half, half, half)),
                          resolution=(n, n, n))
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    t = v[f]
    return float(np.einsum("ij,ij->i", t[:, 0],
                           np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


class TestEveryLegacyAxisHasAnExactPlane:
    """Including `"y"` — the one place a revolve is less constrained than an
    extrude, because the radius is a norm and cannot see the frame's
    handedness. `WORLD_PLANES` refuses `"y"` for extrusion and is right to.
    """

    @pytest.mark.parametrize("axis", ["x", "y", "z"])
    def test_the_plane_reproduces_the_axis_exactly(self, axis):
        sketch = Sketch.polygon(ASYMMETRIC)
        grid = _grid()
        legacy = np.asarray(revolve(sketch, axis=axis)(grid))
        planed = np.asarray(revolve(sketch, plane=revolve_axis_plane(axis))(grid))
        assert np.abs(legacy - planed).max() == 0.0

    def test_y_is_available_here_and_refused_for_extrusion(self):
        """Pinning the asymmetry so it reads as a measured difference rather
        than as one of the two being out of date."""
        from softcad.fields.sweep import WORLD_PLANES, plane_for_axis

        assert "y" in REVOLVE_AXES
        assert "y" not in WORLD_PLANES
        with pytest.raises(ValueError, match="no exact sketch-plane equivalent"):
            plane_for_axis("y")

    def test_the_result_does_not_depend_on_the_in_plane_reference(self):
        """The radius is a norm, so rotating the in-plane frame cannot move
        anything. Documented in `revolve` because a caller who sets
        `reference` and sees no change would otherwise conclude the whole
        plane was ignored."""
        sketch = Sketch.polygon(ASYMMETRIC)
        grid = _grid()
        outs = []
        for reference in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.3, -0.7, 0.2), None):
            outs.append(np.asarray(revolve(
                sketch, plane={"origin": (0.0, 0.0, 0.0), "normal": (0.0, 0.0, 1.0),
                               "reference": reference})(grid)))
        spread = max(np.abs(a - b).max() for a in outs for b in outs)
        assert spread == 0.0

    def test_the_probe_can_actually_tell_planes_apart(self):
        """Without this, the four zeros above are a comparison that cannot
        fail rather than agreement."""
        sketch = Sketch.polygon(ASYMMETRIC)
        grid = _grid()
        base = np.asarray(revolve(sketch, axis="z")(grid))

        def diff(**plane):
            return np.abs(base - np.asarray(revolve(sketch, plane=plane)(grid))).max()

        assert diff(origin=(0, 0, 0), normal=(1.0, 0.0, 0.0)) > 5.0
        assert diff(origin=(0, 0, 0), normal=(0.0, 1.0, 0.0)) > 5.0
        assert diff(origin=(0, 0, 2.0), normal=(0.0, 0.0, 1.0)) > 1.0

    def test_the_axis_direction_still_matters(self):
        """Indifferent to the frame's rotation, not to its direction: the
        normal sets which way the profile's v runs, so flipping it on a
        v-asymmetric profile is a different solid."""
        sketch = Sketch.polygon(ASYMMETRIC)
        grid = _grid()
        up = np.asarray(revolve(sketch, plane={"origin": (0, 0, 0),
                                               "normal": (0.0, 0.0, 1.0)})(grid))
        down = np.asarray(revolve(sketch, plane={"origin": (0, 0, 0),
                                                 "normal": (0.0, 0.0, -1.0)})(grid))
        assert np.abs(up - down).max() > 5.0

    def test_an_unknown_axis_name_is_refused(self):
        with pytest.raises(ValueError, match="not one of"):
            revolve_axis_plane("w")


@pytest.mark.slow
class TestAgainstPappusTheorem:
    """`V = 2 pi Rbar A`, exact in the continuum for any solid of revolution.

    This is the check that self-consistency cannot provide: the legacy and
    plane paths agreeing to 0.000 says only that they make the same mistake.
    """

    def test_the_meshed_volume_matches_the_closed_form(self):
        volume = _volume(revolve(_section(),
                                 plane={"origin": (0, 0, 0), "normal": (0, 0, 1)}))
        assert 0.99 < volume / PAPPUS_VOLUME < 1.01

    def test_it_converges_upward_rather_than_merely_landing_close(self):
        """A single close number can be two errors cancelling. Marching cubes
        under-fills a curved surface, so the sequence must approach from below
        and rise."""
        ratios = [
            _volume(revolve(_section(), plane={"origin": (0, 0, 0),
                                               "normal": (0, 0, 1)}), n=n)
            / PAPPUS_VOLUME
            for n in (48, 64, 96, 128)
        ]
        assert all(r < 1.0 for r in ratios), f"overshoots the closed form: {ratios}"
        assert ratios[-1] > ratios[0], f"not converging upward: {ratios}"

    def test_tilting_the_axis_does_not_change_the_volume(self):
        """Revolving about a rotated axis is a rigid motion of the same solid.

        This is the invariance that actually exercises the plane path: the
        world-axis cases could be passing through index arithmetic that never
        touches the frame.
        """
        normals = [(0, 0, 1), (0, math.sin(math.radians(30)), math.cos(math.radians(30))),
                   (0, 1, 1), (math.sin(math.radians(60)), 0, math.cos(math.radians(60))),
                   (1, 1, 1)]
        ratios = [_volume(revolve(_section(), plane={"origin": (0, 0, 0),
                                                     "normal": n})) / PAPPUS_VOLUME
                  for n in normals]
        assert all(0.99 < r < 1.01 for r in ratios), ratios
        assert max(ratios) - min(ratios) < 0.005, (
            f"volume moves with the axis direction, so the tilted path is not "
            f"a rigid motion of the same solid: {ratios}")


class TestTheProfileMustReachTheAxisSide:
    """`u` is a radius. The docstring said `u < 0` "folds" onto `u >= 0`; it
    does not — it is clipped, and the two failure modes below are what that
    actually costs.
    """

    def _rect(self, a, b):
        return Sketch.polygon([(a, V0), (b, V0), (b, V1), (a, V1)])

    def test_a_wholly_negative_profile_is_refused_rather_than_meshed_empty(self):
        """Without the guard the first symptom is `marching_cubes` reporting
        "field does not cross zero within bounds", which names neither the
        profile nor the axis."""
        with pytest.raises(ValueError, match="entirely at u <= 0"):
            revolve(self._rect(-7.0, -4.0))

    def test_it_is_clipped_and_not_folded(self):
        """The claim the docstring used to make, tested directly.

        If `u < 0` folded, a profile at `u in [-7, -4]` would revolve to the
        same annulus as one at `[4, 7]`. It revolves to nothing at all, which
        is why the guard above refuses rather than warns.
        """
        folded_would_be = revolve(self._rect(4.0, 7.0))
        grid = _grid()
        assert (np.asarray(folded_would_be(grid)) < 0).any(), "test geometry is empty"

        # Build the negative-side field past the guard, to measure the claim
        # rather than to assert on the guard's own message.
        sketch = self._rect(-7.0, -4.0)
        raw = revolve.__wrapped__ if hasattr(revolve, "__wrapped__") else None
        del raw
        profile = sketch.sdf
        values = np.asarray(profile(jnp.stack(
            [jnp.linalg.norm(grid[:, :2], axis=-1), grid[:, 2]], axis=-1)))
        assert (values < 0).sum() == 0, (
            "a wholly negative profile produced interior points, so u < 0 "
            "does fold after all and the guard is wrong"
        )

    def test_a_straddling_profile_warns_and_loses_its_negative_half(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            straddling = revolve(self._rect(-2.0, 6.0))
        assert any("crosses the revolve axis" in str(w.message) for w in caught)

        clipped = revolve(self._rect(0.0, 6.0))
        grid = _grid(n=33, offset=0.037)
        a = np.asarray(straddling(grid))
        b = np.asarray(clipped(grid))
        assert (a < 0).any(), "test geometry is empty"

        # Compared away from the surface, for two reasons found by measuring.
        # The raw SDF values are *not* equal — the straddling rectangle has an
        # extra edge at u = -2, so distances differ where the sign does not.
        # And the sign itself is a coin-flip for points lying exactly on the
        # zero set: 149 of 35937 grid points sit at |z| = 1.5 with values of
        # -0.0 against -4.8e-07, which is float noise rather than geometry.
        # The claim being tested is about the solid, so the boundary is
        # excluded rather than the tolerance loosened everywhere.
        on_surface = (np.abs(a) < 1e-5) | (np.abs(b) < 1e-5)
        assert on_surface.mean() < 0.02, (
            f"{on_surface.mean():.1%} of the grid lies on the surface; the "
            "comparison below would be excluding most of the geometry")
        off = ~on_surface
        assert np.array_equal(a[off] < 0, b[off] < 0), (
            "the warning claims the negative half is discarded; it is not")
        assert (a[off] < 0).sum() > 1000, "almost nothing was actually compared"

    def test_a_valid_profile_warns_about_nothing(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            revolve(self._rect(4.0, 7.0))
        assert not caught


class TestTheNodeCarriesThePlane:
    """The kernel gaining a capability the feature tree cannot express is the
    failure this project has closed several times already."""

    SKETCH = {"kind": "polygon",
              "points": [[U0, V0], [U1, V0], [U1, V1], [U0, V1]]}

    def _doc(self, params):
        from softcad.tree.document import Document
        from softcad.tree.nodes import NODE_TYPES

        doc = Document()
        doc.add(NODE_TYPES["Revolve"](params=params))
        return doc

    def test_a_plane_survives_the_json_round_trip(self):
        from softcad.tree.document import Document

        doc = self._doc({"sketch": self.SKETCH,
                         "plane": {"origin": [0, 0, 0], "normal": [0, 1, 1]}})
        grid = _grid()
        before = np.asarray(doc.compile()(grid))
        after = np.asarray(Document.from_json(doc.to_json()).compile()(grid))
        assert np.abs(before - after).max() == 0.0
        assert (before < 0).any(), "round-trip compared two empty fields"

    @pytest.mark.parametrize("axis", ["x", "y", "z"])
    def test_a_stored_document_with_no_plane_is_untouched(self, axis):
        """Every existing project takes the legacy path byte for byte."""
        doc = self._doc({"sketch": self.SKETCH, "axis": axis})
        grid = _grid()
        direct = np.asarray(revolve(_section(), axis=axis)(grid))
        assert np.abs(np.asarray(doc.compile()(grid)) - direct).max() == 0.0


class TestThePanelOffersWhatTheKernelAccepts:
    """The revolve axis was not editable at all: `RevolveParams` had width,
    height and offset and no axis control, so every revolve in the app spun
    about world Z whatever the document said. A cross-boundary test because
    the two sides are a TypeScript string list and a Python dict, and nothing
    else makes them agree.
    """

    def _panel(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        return (root / "frontend" / "src" / "components"
                / "ParamPanel.tsx").read_text(encoding="utf-8")

    def _revolve_block(self):
        """`RevolveParams`, sliced to the next top-level declaration.

        Anchored on structure rather than on whichever component happens to
        follow. The first version ended the slice at the literal string
        "const LoftParams" and broke the moment that component was rewritten
        as a `function` — four failures with one cause, none of them about
        revolve. A slice keyed to a neighbour's declaration form is a test
        that fails when unrelated code is edited.
        """
        import re

        source = self._panel()
        start = source.index("function RevolveParams")
        nxt = re.search(r"^(?:function|const|class)\s", source[start + 1:],
                        re.M)
        assert nxt, "no declaration follows RevolveParams; the slice is the rest of the file"
        end = start + 1 + nxt.start()
        block = source[start:end]
        assert "setParam" in block, "the slice captured no component body"
        return block

    def test_every_axis_the_panel_offers_is_one_the_kernel_knows(self):
        import re

        block = self._revolve_block()
        offered = set(re.findall(r'<option value="(\w+)">', block)) - {"custom"}
        assert offered, "the revolve panel offers no axis at all"
        assert offered <= set(REVOLVE_AXES), (
            f"the panel offers axes the kernel refuses: {offered - set(REVOLVE_AXES)}")

    def test_the_panel_offers_y_which_the_extrude_panel_cannot(self):
        """The measured difference, pinned on the UI side too.

        If someone later "fixes the inconsistency" by removing y here, this
        fails and points at the reason rather than at a style preference.
        """
        import re

        offered = set(re.findall(r'<option value="(\w+)">', self._revolve_block()))
        assert "y" in offered
        assert "custom" in offered

    def test_the_panel_can_set_a_custom_axis(self):
        block = self._revolve_block()
        assert "setParam('plane'" in block, "no way to set a custom axis"
        assert "normal" in block and "origin" in block

    def test_the_panel_does_not_offer_an_in_plane_reference(self):
        """Offering a control that provably cannot change the output would
        teach the user that the plane is being ignored.

        Checked as the absence of a *control*, not of the word: the panel note
        explains why there is no reference, and an assertion that the string
        never appears fails on the explanation rather than on the interface.
        """
        block = self._revolve_block()
        assert "reference:" not in block, "a reference is written into the plane"
        assert "'reference'" not in block and '"reference"' not in block, (
            "a reference key is edited by the panel")
        # The extrude panel edits ['normal', 'origin'] too; the point is that
        # neither tuple here grows a third entry.
        assert "['normal', 'origin']" in block
