"""2D sketch profiles: literal-coordinate polygon loops (outer boundary +
optional holes) in their own (u, v) plane, exposing a signed distance via
`.sdf`. This is what `constraints.py` replaces in M1 with a real 2D
geometric constraint solver — M0 sketches just take coordinates directly.
"""

from __future__ import annotations

import warnings

import numpy as np
import jax.numpy as jnp

#: Smallest enclosed area a polygon sketch may have, in sketch units (mm^2).
#:
#: Not a taste threshold — below it the loop is collinear or coincident to
#: floating point, and the kernel's response to that is an *empty solid*
#: rather than an error. Set well under any real profile: the smallest
#: feature in the library is a 0.3mm hinge web, which at even 1mm long
#: encloses 0.3 mm^2.
MIN_SKETCH_AREA = 1e-6

#: Largest share of an edge one corner's fillet setback may consume.
#:
#: Both ends of an edge get filleted, so each may take up to this fraction
#: before the two overlap. Half would be the exact limit; 0.5 leaves no
#: margin for the tessellation, so the guard trips slightly early rather than
#: letting a loop fold through itself — which still meshes, and encloses the
#: wrong area without looking wrong.
MAX_FILLET_OVERLAP = 0.5


def _polygon_area(loop: np.ndarray) -> float:
    """Unsigned shoelace area. Unsigned because winding does not matter to
    the even-odd fill rule — measured identical for a square and its
    reverse."""
    x, y = loop[:, 0], loop[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2.0


def _segments_cross(p1, p2, p3, p4) -> bool:
    """Proper intersection of open segments p1p2 and p3p4.

    Endpoint touches do not count: consecutive edges of any polygon share a
    vertex, and a loop that merely closes is not self-intersecting.
    """
    def orient(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def _self_intersects(loop: np.ndarray) -> bool:
    n = len(loop)
    for i in range(n):
        a, b = loop[i], loop[(i + 1) % n]
        # skip the edge itself and its two neighbours, which share endpoints
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_cross(a, b, loop[j], loop[(j + 1) % n]):
                return True
    return False


def _fillet_loop(loop: np.ndarray, radius: float, segments: int) -> np.ndarray:
    """Replace each corner with a circular arc tangent to both its edges.

    The arc is tessellated into the loop, so `_loops_sdf` is untouched — the
    radius stays in the node's params, which is what keeps it editable, and
    only the resulting points reach the kernel.

    A corner of interior angle `theta` needs a setback of `r / tan(theta/2)`
    along each edge. That is what limits the radius: two corners sharing a
    short edge will each want more of it than exists, and the failure mode is
    a loop that folds through itself and encloses the wrong area while still
    meshing. `MAX_FILLET_OVERLAP` catches that rather than clamping quietly.
    """
    n = len(loop)
    out: list[np.ndarray] = []
    for i in range(n):
        prev, cur, nxt = loop[(i - 1) % n], loop[i], loop[(i + 1) % n]
        v_in, v_out = cur - prev, nxt - cur
        len_in, len_out = np.linalg.norm(v_in), np.linalg.norm(v_out)
        if len_in < 1e-12 or len_out < 1e-12:
            out.append(cur)
            continue
        u_in, u_out = v_in / len_in, v_out / len_out
        # interior angle between the incoming and outgoing edges
        cos_t = float(np.clip(-np.dot(u_in, u_out), -1.0, 1.0))
        theta = np.arccos(cos_t)
        if theta < 1e-6 or abs(theta - np.pi) < 1e-6:
            out.append(cur)          # straight run or a reversal: nothing to round
            continue
        setback = radius / np.tan(theta / 2.0)
        if setback > MAX_FILLET_OVERLAP * min(len_in, len_out):
            raise ValueError(
                f"fillet radius {radius:g} needs a {setback:.3g}mm setback at "
                f"corner {i}, but its shorter edge is {min(len_in, len_out):.3g}mm. "
                "Two corners sharing that edge would each consume more of it "
                "than exists, folding the loop through itself — which still "
                "meshes, and encloses the wrong area. Reduce the radius or "
                "lengthen the edge."
            )
        start = cur - u_in * setback
        end = cur + u_out * setback
        # centre lies along the interior bisector, at r / sin(theta/2)
        bisector = (u_out - u_in)
        bisector = bisector / np.linalg.norm(bisector)
        centre = cur + bisector * (radius / np.sin(theta / 2.0))
        a0 = np.arctan2(*(start - centre)[::-1])
        a1 = np.arctan2(*(end - centre)[::-1])
        # take the short way round; the arc spans pi - theta
        sweep = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        for t in np.linspace(0.0, 1.0, segments + 1):
            ang = a0 + sweep * t
            out.append(centre + radius * np.array([np.cos(ang), np.sin(ang)]))
    return np.asarray(out, dtype=np.float64)


class Sketch:
    def __init__(self, loops):
        # loops: list of (N, 2) point sequences, each an implicitly-closed
        # polygon loop (last point connects back to the first).
        self.loops = [np.asarray(loop, dtype=np.float32) for loop in loops]

    @classmethod
    def rectangle(cls, width: float, height: float, center=(0.0, 0.0)) -> "Sketch":
        cx, cy = center
        hw, hh = width / 2.0, height / 2.0
        loop = [(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)]
        return cls([loop])

    @classmethod
    def circle(cls, radius: float, center=(0.0, 0.0), segments: int = 64) -> "Sketch":
        cx, cy = center
        angles = np.linspace(0, 2 * np.pi, segments, endpoint=False)
        loop = [(cx + radius * np.cos(a), cy + radius * np.sin(a)) for a in angles]
        return cls([loop])

    @classmethod
    def polygon(cls, points, fillet: float = 0.0, fillet_segments: int = 8) -> "Sketch":
        """An arbitrary closed loop of literal (u, v) coordinates.

        `fillet` rounds every corner to that radius. It is a real design
        parameter rather than a cosmetic one: a sharp internal corner in a
        cast elastomer is a tear initiation site, which is why the feature
        library already radiuses its own chambers. The radius stays in the
        caller's params and only the tessellated result reaches the kernel,
        so the profile remains editable and `_loops_sdf` is unchanged.

        Unlike `rectangle` and `circle`, whose loops this class builds itself,
        this one takes whatever the caller drew — so it is the only entry
        point that can receive a degenerate profile, and the checks below are
        here rather than in `__init__` for that reason.

        Measured on what the kernel does *without* them, extruding 8mm and
        comparing against a 10x10 square's 800 mm^3:

            two points                    2.3 mm^3   0.003x
            one point / collinear          0.0 mm^3   0.000x
            all points identical           0.0 mm^3   0.000x
            self-intersecting bowtie     369.2 mm^3   0.461x

        Nothing raised for any of them. The first three produce an **empty
        solid**, which downstream meshes to nothing and solves to a confident
        zero — a wrong answer wearing a converged answer's clothes, which this
        project has shipped before. The bowtie is worse: the even-odd rule
        cancels the crossed region, so it yields a perfectly plausible solid
        of roughly half the intended area.

        Winding is *not* checked, because it does not matter: clockwise and
        counter-clockwise squares both measured 784.8 mm^3.
        """
        loop = np.asarray(points, dtype=np.float64).reshape(-1, 2) if len(points) else np.empty((0, 2))
        if len(loop) < 3:
            raise ValueError(
                f"a polygon sketch needs at least 3 points, got {len(loop)}. "
                "Fewer than three cannot enclose an area, and the kernel does "
                "not reject it — it returns an empty solid that meshes to "
                "nothing and solves to zero displacement."
            )
        # Order matters. The shoelace formula gives the enclosed area only for
        # a *simple* polygon: a symmetric bowtie's lobes cancel to a signed sum
        # of exactly zero while genuinely enclosing area (measured 0.46x a
        # square's). Testing area first would reject it as degenerate and
        # never reach the warning that actually describes it.
        if not _self_intersects(loop):
            if _polygon_area(loop) < MIN_SKETCH_AREA:
                raise ValueError(
                    f"polygon encloses {_polygon_area(loop):.4g} mm^2, below "
                    f"MIN_SKETCH_AREA ({MIN_SKETCH_AREA}). Collinear or coincident "
                    "points produce an empty solid rather than an error."
                )
        else:
            warnings.warn(
                "polygon sketch is self-intersecting. The even-odd fill rule "
                "cancels the crossed region, so this produces a solid of "
                "smaller area than the outline suggests rather than failing — "
                "a measured bowtie came out at 0.46x its intended area. If "
                "that is deliberate, ignore this; if you drew it by hand, the "
                "loop crosses itself somewhere.",
                RuntimeWarning,
                stacklevel=2,
            )
        if fillet > 0.0:
            loop = _fillet_loop(loop, float(fillet), int(fillet_segments))
        return cls([loop])

    def sdf(self, uv) -> jnp.ndarray:
        """Signed distance to the sketch boundary at 2D points `uv`
        (`..., 2`); negative inside, even-odd rule for holes."""
        return _loops_sdf(jnp.asarray(uv), self.loops)

    def extrude(self, distance: float, taper_angle: float = 0.0, axis: str = "z",
                center: bool = False, plane=None):
        from ..fields.sweep import extrude
        return extrude(self, distance, taper_angle=taper_angle, axis=axis,
                       center=center, plane=plane)

    def revolve(self, axis: str = "z"):
        from ..fields.sweep import revolve
        return revolve(self, axis=axis)


def _loops_sdf(uv, loops):
    total_d = None
    total_inside = None
    for loop in loops:
        loop = jnp.asarray(loop, dtype=jnp.float32)
        a = loop
        b = jnp.roll(loop, -1, axis=0)
        p = uv[..., None, :]  # (..., 1, 2)
        ab = b - a  # (n, 2)
        t = jnp.sum((p - a) * ab, axis=-1) / jnp.sum(ab * ab, axis=-1)
        t = jnp.clip(t, 0.0, 1.0)
        proj = a + t[..., None] * ab
        d = jnp.linalg.norm(p - proj, axis=-1)  # (..., n)
        min_d = jnp.min(d, axis=-1)  # (...)

        # even-odd inside test: cast a ray along +u from the point
        x = uv[..., 0:1]
        y = uv[..., 1:2]
        ay, by = a[:, 1], b[:, 1]
        ax, bx = a[:, 0], b[:, 0]
        crosses_y = (ay > y) != (by > y)
        x_intersect = ax + (y - ay) * (bx - ax) / (by - ay + 1e-20)
        crosses = crosses_y & (x < x_intersect)
        inside = (jnp.sum(crosses.astype(jnp.int32), axis=-1) % 2) == 1

        signed = jnp.where(inside, -min_d, min_d)
        if total_d is None:
            total_d, total_inside = signed, inside
        else:
            new_inside = total_inside ^ inside
            combined_min = jnp.minimum(jnp.abs(total_d), min_d)
            total_d = jnp.where(new_inside, -combined_min, combined_min)
            total_inside = new_inside
    return total_d
