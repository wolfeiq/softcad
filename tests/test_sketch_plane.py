"""Sketch planes: extruding a profile on an arbitrary plane, not a world axis.

`extrude` took `axis: 'x'|'y'|'z'`, so a profile could only be lifted along a
world axis and never sketched on a face. A plane is an origin, a normal, and
an in-plane reference direction — the reference being what fixes rotation
*within* the plane, without which a profile lands at an arbitrary angle that
changes whenever the normal is nudged.

The interesting result here is that the legacy `axis="y"` extrusion is
left-handed relative to the other two, so it has no exact plane equivalent.
That is measured below rather than argued.
"""

import numpy as np
import pytest

from softcad.fields.sweep import (WORLD_PLANES, extrude, plane_for_axis,
                                  plane_frame)
from softcad.mesh.marching_cubes import marching_cubes
from softcad.sketch.profile import Sketch

# Asymmetric in both u and v on purpose. A rectangle is symmetric about both
# axes, so a v-flip is invisible to it — the first version of this check used
# one and reported agreement between frames that are mirror images.
ASYMMETRIC = [[-8.0, -3.0], [12.0, -3.0], [12.0, 4.0], [2.0, 9.0], [-8.0, 4.0]]


def _samples(n=4000, seed=0):
    return np.random.default_rng(seed).uniform(-25, 25, size=(n, 3)).astype(np.float32)


def _max_diff(field_a, field_b, pts):
    return float(np.abs(np.asarray(field_a(pts)) - np.asarray(field_b(pts))).max())


def test_the_profile_used_here_can_actually_detect_a_mirror():
    """Guard the guard: a symmetric profile cannot see a flip.

    Without this, every equivalence below could pass while comparing a shape
    to its own mirror image.
    """
    loop = np.array(ASYMMETRIC)
    for flipped in (loop * np.array([-1.0, 1.0]), loop * np.array([1.0, -1.0])):
        # a mirrored copy must not be reproducible by any rotation of the
        # original, which for a polygon means the sorted point sets differ
        assert not np.allclose(np.sort(loop, axis=0), np.sort(flipped, axis=0))


@pytest.mark.parametrize("axis", sorted(WORLD_PLANES))
def test_world_planes_reproduce_their_legacy_axis_exactly(axis):
    """A stored document must not change shape when planes are introduced."""
    sketch = Sketch.polygon(ASYMMETRIC)
    pts = _samples()
    legacy = extrude(sketch, 30.0, axis=axis)
    viaplane = extrude(sketch, 30.0, plane=plane_for_axis(axis))
    assert _max_diff(legacy, viaplane, pts) < 1e-5


def test_the_legacy_y_extrusion_is_left_handed_and_has_no_plane_equivalent():
    """`axis="y"` mirrors the profile relative to `x` and `z`.

    The old code takes the two remaining indices in ascending order as (u, v):
    x -> (y, z) with u x v = +x, z -> (x, y) with +z, but y -> (x, z) with
    **-y**. So the in-plane frame wants a -y normal while the extrusion
    direction wants +y, and no right-handed plane satisfies both.

    Left as it is: changing it would silently mirror every stored document
    using `axis="y"`, which meshes, exports and solves perfectly well while
    being the wrong part.
    """
    sketch = Sketch.polygon(ASYMMETRIC)
    pts = _samples()

    assert "y" not in WORLD_PLANES
    with pytest.raises(ValueError, match="no exact sketch-plane equivalent"):
        plane_for_axis("y")

    # centred, so the axial direction cancels and only in-plane handedness
    # shows: -y matches exactly, +y is mirrored
    legacy = extrude(sketch, 30.0, axis="y", center=True)
    minus = extrude(sketch, 30.0, center=True,
                    plane={"normal": (0.0, -1.0, 0.0), "reference": (1.0, 0.0, 0.0)})
    plus = extrude(sketch, 30.0, center=True,
                   plane={"normal": (0.0, 1.0, 0.0), "reference": (1.0, 0.0, 0.0)})
    assert _max_diff(legacy, minus, pts) < 1e-5
    assert _max_diff(legacy, plus, pts) > 1.0

    # and uncentred, the -y frame then extrudes the wrong way, so neither works
    legacy_open = extrude(sketch, 30.0, axis="y")
    minus_open = extrude(sketch, 30.0,
                         plane={"normal": (0.0, -1.0, 0.0), "reference": (1.0, 0.0, 0.0)})
    assert _max_diff(legacy_open, minus_open, pts) > 1.0

    # the other two axes are genuinely right-handed, which is what makes y the
    # odd one out rather than the convention
    for ax, (u, v, n) in (("x", (1, 2, 0)), ("z", (0, 1, 2))):
        basis = np.eye(3)
        assert np.allclose(np.cross(basis[u], basis[v]), basis[n]), ax


@pytest.mark.parametrize("normal,reference", [
    ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),      # control: the world plane
    ((1.0, 0.0, 1.0), (1.0, 0.0, -1.0)),     # 45 deg in xz
    ((0.0, 0.5, 1.0), (1.0, 0.0, 0.0)),      # 30 deg in yz
    ((0.3, -0.7, 0.6), (1.0, 0.2, 0.0)),     # arbitrary
])
def test_extruding_on_a_tilted_plane_preserves_volume(normal, reference):
    """A plane is a rigid rotation, so it can move a solid but not resize it.

    Volume is the invariant that catches a frame which is not orthonormal —
    a reference direction left un-normalised, or a `v` taken as `u x n`
    instead of `n x u`, scales or shears the profile while still producing a
    closed, plausible solid.
    """
    field = extrude(Sketch.rectangle(20, 10), 30.0, center=True,
                    plane={"normal": normal, "reference": reference})
    mesh = marching_cubes(field, resolution=(96, 96, 96))
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(20 * 10 * 30, rel=0.005)


def test_a_plane_frame_is_orthonormal_and_right_handed():
    """The property the volume check is indirectly asserting, stated directly."""
    _, u, v, n = plane_frame(normal=(0.3, -0.7, 0.6), reference=(1.0, 0.2, 0.0))
    u, v, n = np.asarray(u), np.asarray(v), np.asarray(n)
    for vec in (u, v, n):
        assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)
    assert abs(float(np.dot(u, v))) < 1e-5
    assert abs(float(np.dot(u, n))) < 1e-5
    assert abs(float(np.dot(v, n))) < 1e-5
    assert np.allclose(np.cross(u, v), n, atol=1e-5)   # right-handed


def test_a_degenerate_plane_is_refused_rather_than_returning_nan():
    """A reference parallel to the normal fixes no rotation.

    Its projection into the plane is the zero vector; normalising that gives
    NaN, which propagates into the field and produces geometry that is simply
    absent — no crash, no error, nothing on screen.
    """
    with pytest.raises(ValueError, match="parallel to its normal"):
        plane_frame(normal=(0.0, 0.0, 1.0), reference=(0.0, 0.0, 5.0))
    with pytest.raises(ValueError, match="zero vector"):
        plane_frame(normal=(0.0, 0.0, 0.0))

    # and with no reference at all, a deterministic one is chosen, so the same
    # plane round-trips to the same geometry rather than spinning
    a = plane_frame(normal=(0.0, 0.0, 1.0))
    b = plane_frame(normal=(0.0, 0.0, 1.0))
    assert np.allclose(np.asarray(a[1]), np.asarray(b[1]))


def test_a_document_without_a_plane_is_unchanged():
    """Backward compatibility, which is the whole reason `axis` stayed."""
    from softcad.tree import Document
    from softcad.tree.nodes import SketchExtrudeNode

    params = {"sketch": {"kind": "polygon", "points": ASYMMETRIC}, "distance": 30.0}
    doc = Document()
    doc.add(SketchExtrudeNode(params=dict(params)))
    pts = _samples(n=500)

    direct = extrude(Sketch.polygon(ASYMMETRIC), 30.0)      # the legacy path
    assert _max_diff(doc.compile(), direct, pts) < 1e-5

    # and a plane, once given, takes over
    planed = Document()
    planed.add(SketchExtrudeNode(params={**params, "plane": plane_for_axis("x")}))
    assert _max_diff(planed.compile(), extrude(Sketch.polygon(ASYMMETRIC), 30.0, axis="x"), pts) < 1e-5
