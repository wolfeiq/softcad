"""JAX/XLA-compiled XPBD kernel — the fast path for the Tier-1 solve.

The numpy implementation in `xpbd.py` is the readable reference and is used
to cross-check this one (see `tests/test_sim_jax.py`). It is also far too
slow to be "real-time": the constraint projection runs
`substeps x iterations x colors x 2` times per step, which on a small mesh
is hundreds of thousands of tiny numpy calls per solve, and Python call
overhead — not arithmetic — dominates. Compiling the whole nested loop into
a single XLA program removes that overhead entirely.

Two things make the compile tractable:

- **Padded colors.** Each color group is padded to the longest one and
  stacked, so all colors share one shape and the color loop becomes a
  `lax.fori_loop` over a leading axis instead of unrolled Python. Padding
  slots repeat a real tet (so no degenerate matrices reach the SVD) and are
  masked to zero correction, which keeps the graph small and NaN-free.
- **`lax.fori_loop` for substeps and iterations**, so the traced graph holds
  one constraint block rather than thousands.

The physics is identical to `xpbd.py` — same co-rotational constraints, same
colored Gauss-Seidel ordering, same compliances. This module is purely an
execution-speed change, which is why the cross-check test asserts the two
agree rather than merely that each looks plausible.

**Precision**: this path runs in JAX's default float32, so it agrees with the
float64 reference to ~1e-6 relative rather than exactly, and pinned vertices
sit within ~1e-7 mm of their rest position instead of exactly on it. That is
deliberate: Tier 1's own accuracy budget is ~20% (see `QUALITY_LEVELS`), so
float32's precision is many orders of magnitude below the error that
actually matters, and halving the memory traffic is worth more here. Tier 2
(M4), where the number is meant to be trusted, is not built on this path.
"""

from __future__ import annotations

from functools import partial
from typing import List

import jax
import jax.numpy as jnp
import numpy as np


def build_color_arrays(tets: np.ndarray, color_groups: List[np.ndarray], dm_inv: np.ndarray,
                       alpha_dev: np.ndarray, alpha_vol: np.ndarray):
    """Pad and stack the per-color data into uniform-shaped arrays."""
    max_len = max(len(g) for g in color_groups)
    n_colors = len(color_groups)

    c_tets = np.zeros((n_colors, max_len, 4), dtype=np.int32)
    c_dm_inv = np.zeros((n_colors, max_len, 3, 3), dtype=np.float64)
    c_mask = np.zeros((n_colors, max_len), dtype=np.float64)
    c_alpha_dev = np.ones((n_colors, max_len), dtype=np.float64)
    c_alpha_vol = np.ones((n_colors, max_len), dtype=np.float64)

    for ci, group in enumerate(color_groups):
        n = len(group)
        c_tets[ci, :n] = tets[group]
        c_dm_inv[ci, :n] = dm_inv[group]
        c_mask[ci, :n] = 1.0
        c_alpha_dev[ci, :n] = alpha_dev[group]
        c_alpha_vol[ci, :n] = alpha_vol[group]
        if n < max_len:
            # Repeat a real tet in the padding slots so the SVD and
            # determinant see a well-formed matrix; the mask zeroes their
            # contribution, so duplicating one is harmless.
            c_tets[ci, n:] = tets[group[0]]
            c_dm_inv[ci, n:] = dm_inv[group[0]]
            c_alpha_dev[ci, n:] = alpha_dev[group[0]]
            c_alpha_vol[ci, n:] = alpha_vol[group[0]]

    return (
        jnp.asarray(c_tets),
        jnp.asarray(c_dm_inv),
        jnp.asarray(c_mask),
        jnp.asarray(c_alpha_dev),
        jnp.asarray(c_alpha_vol),
    )


def _polar_rotation(F):
    U, _, Vt = jnp.linalg.svd(F)
    R = U @ Vt
    # A reflection (det < 0) is not a rest pose: treating one as such would
    # tell the solver an inverted element is fine. Flip the column tied to
    # the smallest singular value to get the nearest true rotation.
    sign = jnp.where(jnp.linalg.det(R) < 0, -1.0, 1.0)
    U = U.at[:, :, -1].multiply(sign[:, None])
    return U @ Vt


def _project(pos, lag, tets, dm_inv, mask, alpha, inv_mass, dt, deviatoric):
    p0 = pos[tets[:, 0]]
    ds = jnp.stack([pos[tets[:, 1]] - p0, pos[tets[:, 2]] - p0, pos[tets[:, 3]] - p0], axis=-1)
    F = ds @ dm_inv

    if deviatoric:
        R = _polar_rotation(F)
        diff = F - R
        norm = jnp.sqrt(jnp.maximum(jnp.einsum("nij,nij->n", diff, diff), 1e-24))
        C = norm
        dC_dF = diff / norm[:, None, None]
    else:
        C = jnp.linalg.det(F) - 1.0
        f1, f2, f3 = F[:, :, 0], F[:, :, 1], F[:, :, 2]
        dC_dF = jnp.stack([jnp.cross(f2, f3), jnp.cross(f3, f1), jnp.cross(f1, f2)], axis=-1)

    grads123 = dC_dF @ jnp.transpose(dm_inv, (0, 2, 1))
    g1, g2, g3 = grads123[:, :, 0], grads123[:, :, 1], grads123[:, :, 2]
    g0 = -(g1 + g2 + g3)
    grads = jnp.stack([g0, g1, g2, g3], axis=1)

    w = inv_mass[tets]
    denom = jnp.einsum("nk,nkj,nkj->n", w, grads, grads)
    alpha_tilde = alpha / (dt * dt)
    delta = (-C - alpha_tilde * lag) / (denom + alpha_tilde)
    delta = delta * mask  # padding contributes nothing

    corrections = w[:, :, None] * grads * delta[:, None, None]
    for i in range(4):
        pos = pos.at[tets[:, i]].add(corrections[:, i, :])
    return pos, lag + delta


@partial(jax.jit, static_argnames=("substeps", "iterations", "n_steps"))
def run_steps(
    positions,
    velocities,
    rest,
    accel,
    inv_mass,
    free,
    c_tets,
    c_dm_inv,
    c_mask,
    c_alpha_dev,
    c_alpha_vol,
    dt,
    damping,
    substeps,
    iterations,
    n_steps,
):
    sub_dt = dt / substeps
    n_colors = c_tets.shape[0]

    def solve_constraints(pos):
        def iteration(_, carry):
            p, lag_dev, lag_vol = carry

            def dev_color(c, st):
                pp, ll = st
                pp, lc = _project(
                    pp, ll[c], c_tets[c], c_dm_inv[c], c_mask[c], c_alpha_dev[c], inv_mass, sub_dt, True
                )
                return pp, ll.at[c].set(lc)

            def vol_color(c, st):
                pp, ll = st
                pp, lc = _project(
                    pp, ll[c], c_tets[c], c_dm_inv[c], c_mask[c], c_alpha_vol[c], inv_mass, sub_dt, False
                )
                return pp, ll.at[c].set(lc)

            p, lag_dev = jax.lax.fori_loop(0, n_colors, dev_color, (p, lag_dev))
            p, lag_vol = jax.lax.fori_loop(0, n_colors, vol_color, (p, lag_vol))
            return p, lag_dev, lag_vol

        zeros = jnp.zeros(c_mask.shape)
        pos, _, _ = jax.lax.fori_loop(0, iterations, iteration, (pos, zeros, zeros))
        return pos

    def substep(_, state):
        pos, vel = state
        vel = (vel + accel * sub_dt) * (1.0 - damping) * free[:, None]
        predicted = jnp.where(free[:, None] > 0, pos + vel * sub_dt, rest)
        predicted = solve_constraints(predicted)
        vel = (predicted - pos) / sub_dt
        return predicted, vel

    def step(_, state):
        return jax.lax.fori_loop(0, substeps, substep, state)

    return jax.lax.fori_loop(0, n_steps, step, (positions, velocities))
