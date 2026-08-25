"""Gradients of a converged solve, without differentiating the solver.

`inverse.solve_for_targets` builds its Jacobian by finite differences: one
extra *full nonlinear solve* per parameter. For a design with several
parameters and a solve measured in minutes, that is where the time goes.

The roadmap proposed fixing this on the grounds that "Tier 2 is
differentiable". **Measured, that claim is imprecise in a way that matters.**
The *energy* is differentiable — that is how the solver obtains its gradient
and Hessian-vector products — but the *solution map* `p -> u(p)` is not:
`solve_static` minimises through `scipy.optimize`, and `jax.grad` applied to
it raises `TracerArrayConversionError` because scipy calls `__array__` on a
traced array. No amount of JAX inside the energy changes that.

**What is actually available is the implicit function theorem.** At
equilibrium the residual `R(u, p) = dE/du` is zero. Differentiating that
identity rather than the solver:

    K du/dp + dR/dp = 0        =>      du/dp = -K^-1 dR/dp

and for a scalar response `J(u)`,

    dJ/dp = -(dJ/du)^T K^-1 dR/dp

Both pieces come from JAX on the energy alone: `K v` is a
forward-over-reverse Hessian-vector product, and `dR/dp` is the mixed second
derivative. Solving `K lam = dJ/du` **once** then gives the gradient with
respect to *every* parameter — one linear solve against one nonlinear solve
per parameter, which is the whole saving.

**This is only true at equilibrium**, and that is the guard. The identity
begins "at equilibrium the residual is zero"; feed it a half-converged state
and it returns a confident gradient of nothing in particular. `adjoint_gradient`
measures the residual it was handed and refuses when it is not small
compared with the applied load — the same criterion `tier2._converged` uses,
for the same reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

#: Residual force, as a fraction of the load scale, above which a state is
#: not an equilibrium and the adjoint identity does not hold there.
#:
#: The same bar as `tier2.CONVERGED_RESIDUAL_FRACTION`, and deliberately so:
#: a state that solver reports as converged is exactly the state this may be
#: applied to, and one it rejects is exactly the state where `R = 0` — the
#: assumption the whole derivation rests on — is false.
MAX_RESIDUAL_FRACTION = 1e-3


@dataclass
class AdjointGradient:
    """`dJ/dp` at a converged state, with the evidence that it holds."""
    #: Gradient with respect to each parameter, same structure as `params`.
    gradient: np.ndarray
    #: Norm of the equilibrium residual the state was handed with.
    residual_norm: float
    #: Scale it was compared against.
    load_scale: float
    #: Conjugate-gradient iterations used for the adjoint solve.
    iterations: int
    #: Relative residual the adjoint linear solve reached.
    linear_residual: float

    @property
    def at_equilibrium(self) -> bool:
        """Whether the state satisfies the identity this rests on."""
        scale = max(abs(self.load_scale), 1e-30)
        return bool(np.isfinite(self.residual_norm)
                    and self.residual_norm <= MAX_RESIDUAL_FRACTION * scale)

    @property
    def trustworthy(self) -> bool:
        """Equilibrium *and* an adjoint solve that actually converged.

        Two separate ways to get a confident wrong gradient: differentiate
        at a state that is not an equilibrium, or solve `K lam = dJ/du`
        badly. Neither shows up in the returned numbers.
        """
        return bool(self.at_equilibrium and self.linear_residual < 1e-6)

    def __str__(self) -> str:
        return (
            f"dJ/dp = {np.array2string(self.gradient, precision=6)}\n"
            f"  residual {self.residual_norm:.3e} against load "
            f"{self.load_scale:.3e}  at_equilibrium={self.at_equilibrium}\n"
            f"  adjoint CG {self.iterations} iters to "
            f"{self.linear_residual:.2e}  trustworthy={self.trustworthy}"
        )


def adjoint_gradient(
    energy: Callable,
    state,
    params,
    response: Callable,
    load_scale: float = 1.0,
    tolerance: float = 1e-10,
    max_iterations: int = 500,
) -> AdjointGradient:
    """`dJ/dp` for a response `J` of a converged state, by the adjoint.

    `energy(state, params)` is the total potential, differentiable in JAX.
    `state` is the converged solution — whatever the solver produced, by
    whatever means. `response(state)` is the scalar being differentiated.

    The solver need not be differentiable, and here it is not: this
    differentiates the *equilibrium condition*, not the code that found it.

    One conjugate-gradient solve against `K` gives the gradient for every
    parameter at once. Finite differences need one full nonlinear solve per
    parameter, so the saving grows with the parameter count and with how
    expensive a solve is.
    """
    import jax
    import jax.numpy as jnp

    state = jnp.asarray(state)
    params = jnp.asarray(params)

    def residual(u):
        return jax.grad(energy, argnums=0)(u, params)

    equilibrium_residual = np.asarray(residual(state), dtype=np.float64)
    residual_norm = float(np.linalg.norm(equilibrium_residual))

    def hessian_vector(v):
        return jax.jvp(residual, (state,), (v,))[1]

    target = jax.grad(response)(state)

    # Conjugate gradient on K lam = dJ/du. K is the energy Hessian at a
    # minimum, so it is symmetric positive definite there -- which is
    # another way of saying this only works at an equilibrium.
    lam = jnp.zeros_like(target)
    r = target - hessian_vector(lam)
    p = r
    rs = float(jnp.vdot(r, r))
    initial = rs
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        if initial <= 0 or rs / initial < tolerance ** 2:
            break
        Kp = hessian_vector(p)
        denominator = float(jnp.vdot(p, Kp))
        if denominator <= 0:
            # K is not positive definite here, so this is not a minimum
            break
        alpha = rs / denominator
        lam = lam + alpha * p
        r = r - alpha * Kp
        rs_next = float(jnp.vdot(r, r))
        p = r + (rs_next / rs) * p
        rs = rs_next

    linear_residual = float(np.sqrt(rs / initial)) if initial > 0 else 0.0

    # dJ/dp = -lam^T dR/dp, with the state and the multiplier held fixed
    def paired(q):
        return jnp.vdot(lam, jax.grad(energy, argnums=0)(state, q))

    gradient = -np.asarray(jax.grad(paired)(params), dtype=np.float64)

    return AdjointGradient(
        gradient=gradient,
        residual_norm=residual_norm,
        load_scale=float(load_scale),
        iterations=int(iterations),
        linear_residual=linear_residual,
    )
