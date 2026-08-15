"""2D sketch profiles: literal-coordinate polygon loops (outer boundary +
optional holes) in their own (u, v) plane, exposing a signed distance via
`.sdf`. This is what `constraints.py` replaces in M1 with a real 2D
geometric constraint solver — M0 sketches just take coordinates directly.
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp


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
    def polygon(cls, points) -> "Sketch":
        return cls([points])

    def sdf(self, uv) -> jnp.ndarray:
        """Signed distance to the sketch boundary at 2D points `uv`
        (`..., 2`); negative inside, even-odd rule for holes."""
        return _loops_sdf(jnp.asarray(uv), self.loops)

    def extrude(self, distance: float, taper_angle: float = 0.0, axis: str = "z", center: bool = False):
        from ..fields.sweep import extrude
        return extrude(self, distance, taper_angle=taper_angle, axis=axis, center=center)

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
