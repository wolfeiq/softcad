"""Quadratic (P2) tetrahedra: 10 nodes, and the reason they are needed.

A linear tetrahedron has a *constant* deformation gradient. It therefore
cannot represent bending at all: bending needs strain to vary through the
thickness, and a constant-strain element has to fake it by shearing, which
makes it far stiffer than the material it is standing in for. This is shear
locking, and it is not a small correction here.

Measured on this project: a 1.5 mm chamber wall in a 5-chamber PneuNet
bulged only 1.20x as much as the 4.5 mm base beside it, where plate theory
says deflection goes as `t^-3` and predicts about 27x. A factor of 22. The
consequence is that pneumatic curl -- which *is* thin-wall bending, from
end to end -- does not appear at all, and the two tiers agree with each
other only because they lock in the same way.

Refinement is not a way out. That wall carried about two linear tets through
its thickness at 87k elements; reaching the five or so needed means ~0.3 mm
elements and roughly 3.5 million of them.

A quadratic tet carries the midpoint of each edge as an extra node, so
displacement is quadratic and strain is *linear* within the element. One or
two elements through a wall then bend properly.

**Node ordering.** Corners 0-3 keep the P1 ordering. Edges follow in the
fixed order (0,1), (1,2), (0,2), (0,3), (1,3), (2,3), giving nodes 4-9. The
ordering is defined here rather than taken from a mesher so that shape
functions and connectivity cannot silently disagree — that mismatch produces
a mesh that looks right, integrates to a plausible energy, and is wrong.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .xpbd import DEFAULT_POISSON

#: Edges of a tetrahedron, in the order their midpoint nodes are numbered.
EDGES: Tuple[Tuple[int, int], ...] = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))

#: Four-point Gauss rule on the reference tetrahedron, exact to degree 3.
#:
#: One point is not enough once the element is quadratic: strain varies
#: linearly inside it, the strain energy is at least quadratic, and a
#: single-point rule would integrate that as though it were constant --
#: throwing away exactly the variation the element was added to capture.
_A = 0.5854101966249685
_B = 0.1381966011250105
QUADRATURE_POINTS = np.array(
    [
        [_B, _B, _B],
        [_A, _B, _B],
        [_B, _A, _B],
        [_B, _B, _A],
    ],
    dtype=np.float64,
)
QUADRATURE_WEIGHTS = np.full(4, 0.25, dtype=np.float64)


def build_p2(vertices: np.ndarray, tets: np.ndarray):
    """Add edge-midpoint nodes to a 4-node tet mesh.

    Returns `(nodes, elements, edges)`. `nodes` is the original vertices
    followed by one node per unique edge, `elements` is `(n_tets, 10)`, and
    `edges` is `(n_edges, 2)` sorted vertex pairs such that the midside node
    for `edges[k]` is at index `len(vertices) + k`. Callers need that last
    one to put surface loads on midside nodes.

    Midpoints are shared between the tets that share an edge — keyed on the
    sorted vertex pair — because duplicating them would silently tear the
    mesh along every internal face while still producing a plausible-looking
    solve.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    tets = np.asarray(tets, dtype=np.int64).copy()
    if tets.shape[1] != 4:
        raise ValueError(f"expected 4-node tets, got shape {tets.shape}")

    # Normalise winding first.
    #
    # The background-grid mesher splits each cell into six tets, and half of
    # them come out with the opposite orientation — every P1 consumer here
    # takes `abs()` of the volume and never notices. P2 cannot: the shape
    # functions are written in a fixed barycentric ordering, so an inverted
    # element gets a negative Jacobian and its energy contribution comes out
    # with the wrong sign rather than merely the wrong magnitude. Swapping
    # two corners fixes the winding, and doing it *before* the edges are
    # enumerated keeps the midside numbering consistent with it.
    edges_for_volume = vertices[tets]
    signed = np.einsum(
        "ei,ei->e",
        np.cross(edges_for_volume[:, 1] - edges_for_volume[:, 0],
                 edges_for_volume[:, 2] - edges_for_volume[:, 0]),
        edges_for_volume[:, 3] - edges_for_volume[:, 0],
    ) / 6.0
    inverted = signed < 0.0
    if inverted.any():
        tets[inverted] = tets[inverted][:, [0, 2, 1, 3]]

    # every edge of every tet, as a sorted pair
    pairs = np.concatenate([tets[:, list(edge)] for edge in EDGES], axis=0)
    pairs = np.sort(pairs, axis=1)
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)

    midpoints = vertices[unique].mean(axis=1)
    nodes = np.concatenate([vertices, midpoints], axis=0)

    n_tets = len(tets)
    edge_nodes = (len(vertices) + inverse).reshape(len(EDGES), n_tets).T
    elements = np.concatenate([tets, edge_nodes], axis=1)
    return nodes, elements, unique


def surface_load_vectors(
    vertices: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    n_vertices: int,
    n_nodes: int,
) -> np.ndarray:
    """Consistent nodal area vectors for a P2 surface, `(n_nodes, 3)`.

    On a quadratic triangle under uniform pressure the consistent nodal
    forces are **zero at the corners and one third at each midside node**.
    That is genuinely counterintuitive — the corners carry no load at all —
    but it follows from integrating the shape functions over the face, and
    lumping the load onto corners instead (the obvious thing to write)
    applies pressure through nodes whose basis functions integrate to zero
    over the face. The part still deforms, plausibly, and by the wrong
    amount in the wrong distribution.

    Areas and normals come from the same facets, so `sum(A_i n_i)` over a
    closed surface still cancels and a sealed cavity still feels no net
    force — the property that makes pneumatic loading meaningful.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        return np.zeros((n_nodes, 3), dtype=np.float64)

    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    area_vectors = 0.5 * np.cross(b - a, c - a)          # (n_faces, 3)

    # index of the midside node on each of the face's three edges
    lookup = {(int(i), int(j)): k for k, (i, j) in enumerate(edges)}
    out = np.zeros((n_nodes, 3), dtype=np.float64)
    for u, v in ((0, 1), (1, 2), (0, 2)):
        pairs = np.sort(faces[:, [u, v]], axis=1)
        idx = np.fromiter(
            (lookup[(int(p[0]), int(p[1]))] for p in pairs), dtype=np.int64, count=len(pairs)
        )
        np.add.at(out, n_vertices + idx, area_vectors / 3.0)
    return out


def shape_gradients(points: np.ndarray) -> np.ndarray:
    """dN/d(xi) for all ten shape functions, at each of `points`.

    Returns `(n_points, 10, 3)`.

    In barycentric coordinates `L = (1-x-y-z, x, y, z)` the quadratic tet's
    shape functions are `L_i (2 L_i - 1)` at the corners and `4 L_i L_j` on
    the edges. Differentiating those and applying `dL/dxi` gives the result;
    it is written out rather than autodiffed so the array layout is explicit
    and matches `EDGES` by construction.
    """
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    L = np.stack([1.0 - x - y - z, x, y, z], axis=1)          # (n, 4)

    # dL_a/dxi_k
    dL = np.zeros((4, 3), dtype=np.float64)
    dL[0] = (-1.0, -1.0, -1.0)
    dL[1] = (1.0, 0.0, 0.0)
    dL[2] = (0.0, 1.0, 0.0)
    dL[3] = (0.0, 0.0, 1.0)

    n = len(points)
    grads = np.zeros((n, 10, 3), dtype=np.float64)

    # corners: d/dxi [L_a (2 L_a - 1)] = (4 L_a - 1) dL_a
    for a in range(4):
        grads[:, a, :] = (4.0 * L[:, a] - 1.0)[:, None] * dL[a][None, :]

    # edges: d/dxi [4 L_i L_j] = 4 (L_i dL_j + L_j dL_i)
    for e, (i, j) in enumerate(EDGES):
        grads[:, 4 + e, :] = 4.0 * (
            L[:, i][:, None] * dL[j][None, :] + L[:, j][:, None] * dL[i][None, :]
        )
    return grads


def reference_jacobians(nodes: np.ndarray, elements: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-element, per-quadrature-point `dN/dX` and integration weights.

    `dN/dX` is `(n_elements, n_quad, 10, 3)`; the weights are
    `(n_elements, n_quad)` and already include `det(J)` and the reference
    tetrahedron's volume of 1/6, so integrating a field is a plain weighted
    sum over both axes.

    A negative determinant means the element is inverted in its *rest* state,
    which is a meshing fault rather than a deformation, so it is reported
    rather than silently absorbed by taking an absolute value.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    elements = np.asarray(elements, dtype=np.int64)
    grads = shape_gradients(QUADRATURE_POINTS)                # (q, 10, 3)

    coords = nodes[elements]                                  # (e, 10, 3)
    # J[e,q] = sum_a X_a (x) dN_a/dxi  ->  (e, q, 3, 3)
    jac = np.einsum("eai,qaj->eqij", coords, grads)
    det = np.linalg.det(jac)
    if np.any(det <= 0.0):
        raise ValueError(
            f"{int((det <= 0).sum())} of {det.size} quadrature points have a "
            "non-positive Jacobian: the rest mesh contains inverted or "
            "degenerate elements"
        )

    inv = np.linalg.inv(jac)
    # dN/dX = dN/dxi . J^-1
    dN_dX = np.einsum("qaj,eqji->eqai", grads, inv)
    weights = det * QUADRATURE_WEIGHTS[None, :] / 6.0
    return dN_dX, weights


def element_volumes(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """Volume of each quadratic element, by quadrature rather than by the
    corner-only formula — a P2 element with moved midside nodes has curved
    faces and does not have the volume its corners imply."""
    _, weights = reference_jacobians(nodes, elements)
    return weights.sum(axis=1)


def solve_static_p2(
    mesh,
    bcs,
    model: str = "neo_hookean",
    coeffs=None,
    poisson_override=DEFAULT_POISSON,
    max_iterations: int = 200,
    tolerance: float = 1e-8,
):
    """Static equilibrium on quadratic tetrahedra.

    Deliberately the same energy, the same constitutive laws, the same
    Newton-CG and the same non-dimensionalisation as `tier2.solve_static` —
    only the element order differs. That is what makes the comparison between
    them mean something: any difference in the answer is the element, not the
    formulation.

    Returns the same `Tier2Result` shape, with displacements reported at the
    **corner** nodes so it drops into anything that already consumes a P1
    result. The midside nodes still carry the solve; they are simply not part
    of the original mesh's vertex set.
    """
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    from .boundary import (
        AppliedLoad,
        AppliedPressure,
        FixedSupport,
        Gravity,
        warn_if_cavity_is_unbalanced,
    )
    from .tetmesh import oriented_surface_faces
    from .tier2 import (
        Tier2Result,
        _deviatoric_energy,
        _invariants,
        _converged,
        _stiffness_scale,
        _resolve_coefficients,
        validate_boundary_conditions,
    )
    from .xpbd import MM_TO_M

    validate_boundary_conditions(bcs)
    nodes_mm, elements, edges = build_p2(mesh.vertices, mesh.tets)
    rest = nodes_mm * MM_TO_M
    n_nodes = len(rest)
    n_verts = len(mesh.vertices)

    dN_dX, weights = reference_jacobians(rest, elements)

    # Same near-incompressibility trade as the other tiers: `nu` defaults to
    # the shared cap because the bulk modulus otherwise runs thousands of
    # times the shear modulus and wrecks the conditioning. Pass `None`
    # explicitly to solve at the material's own value and accept the cost.
    nu = (np.clip(np.full(len(mesh.tets), poisson_override), 0.0, 0.4999)
          if poisson_override is not None
          else np.clip(np.asarray(mesh.poisson_ratio), 0.0, 0.4995))
    E = np.asarray(mesh.youngs_modulus, dtype=np.float64)
    mu = E / (2.0 * (1.0 + nu))
    bulk = E / (3.0 * (1.0 - 2.0 * nu))

    # --- boundary conditions, evaluated on the P2 node set ----------------
    fixed = np.zeros(n_nodes, dtype=bool)
    for bc in bcs:
        if isinstance(bc, FixedSupport):
            fixed |= bc.selector.mask(nodes_mm)
    if not fixed.any():
        raise ValueError("no FixedSupport: an unanchored body has no static equilibrium")

    forces = np.zeros_like(rest)
    node_mass = np.zeros(n_nodes)
    element_mass = np.asarray(mesh.density, dtype=np.float64) * weights.sum(axis=1)
    for a in range(10):
        np.add.at(node_mass, elements[:, a], element_mass / 10.0)

    area_vectors = None
    for bc in bcs:
        if isinstance(bc, Gravity):
            direction = np.asarray(bc.direction, dtype=np.float64)
            direction = direction / np.linalg.norm(direction)
            forces += node_mass[:, None] * bc.magnitude * direction
        elif isinstance(bc, AppliedLoad):
            selected = bc.selector.mask(nodes_mm)
            count = int(selected.sum())
            if count:
                forces[selected] += np.asarray(bc.force, dtype=np.float64) / count
        elif isinstance(bc, AppliedPressure):
            if area_vectors is None:
                faces = oriented_surface_faces(mesh.vertices, mesh.tets)
                area_vectors = surface_load_vectors(rest, faces, edges, n_verts, n_nodes)
            selected = bc.mesh_mask(mesh.vertices, mesh.tets, nodes=nodes_mm, edges=edges)
            if selected.any():
                # Catches both a selector that misses part of the wall and a
                # mesh too coarse to keep the wall intact. The second is what
                # a stair-stepped grid does at fewer than ~2 cells through
                # the thinnest wall, and it produced a 10N net shove that
                # looked like a converged inflation.
                warn_if_cavity_is_unbalanced(bc, area_vectors[selected], source="selector or mesh")
                # negative: pressure pushes the solid away from the fluid,
                # while these vectors point out of the solid and so into a
                # cavity. Same sign convention as both other tiers.
                forces[selected] -= area_vectors[selected] * (bc.kilopascals * 1e3)

    # --- energy -----------------------------------------------------------
    if model == "auto":
        model = "neo_hookean"
    coeffs = _resolve_coefficients(model, coeffs, mu)
    stiffness_scale = _stiffness_scale(model, coeffs, mu)

    elements_j = jnp.asarray(elements)
    dN_j = jnp.asarray(dN_dX)                       # (e, q, 10, 3)
    w_j = jnp.asarray(weights)                      # (e, q)
    rest_j = jnp.asarray(rest)
    forces_j = jnp.asarray(forces)
    # per-element properties broadcast over quadrature points
    mu_j = jnp.asarray(mu)[:, None]
    bulk_j = jnp.asarray(bulk)[:, None]
    scale_j = jnp.asarray(stiffness_scale)[:, None]

    free = ~fixed
    free_idx = jnp.asarray(np.flatnonzero(free))

    extent = float(np.linalg.norm(rest.max(axis=0) - rest.min(axis=0)))
    u_scale = max(extent * 1e-2, 1e-9)
    force_scale = float(np.abs(forces).sum())
    energy_scale = max(force_scale * u_scale, 1e-18)

    def strain_energy_of(pos):
        # F[e,q] = sum_a x_a (x) dN_a/dX  -- linear in position within the
        # element, which is the whole point: strain varies, so the element
        # can bend instead of shearing
        F = jnp.einsum("eai,eqaj->eqij", pos[elements_j], dN_j)
        J, J_safe, I1_bar, I2_bar = _invariants(F.reshape(-1, 3, 3))
        shape = F.shape[:2]
        J = J.reshape(shape)
        J_safe = J_safe.reshape(shape)
        psi = _deviatoric_energy(
            model, coeffs, mu_j, scale_j, I1_bar.reshape(shape), I2_bar.reshape(shape),
            F=F.reshape(-1, 3, 3),
        )
        psi = psi + 0.5 * bulk_j * (J_safe - 1.0) ** 2
        psi = psi + jnp.where(J < 1e-6, 1e6 * (1e-6 - J) ** 2, 0.0)
        return jnp.sum(psi * w_j)

    def total_potential(u_free):
        u = jnp.zeros_like(rest_j).at[free_idx].set(u_free.reshape(-1, 3) * u_scale)
        pos = rest_j + u
        work = jnp.sum(forces_j * u)
        return (strain_energy_of(pos) - work) / energy_scale

    value_and_grad = jax.jit(jax.value_and_grad(total_potential))
    grad_only = jax.jit(jax.grad(total_potential))

    @jax.jit
    def hessian_vector(x, p):
        return jax.jvp(grad_only, (x,), (p,))[1]

    def objective(x):
        value, grad = value_and_grad(jnp.asarray(x))
        return float(value), np.asarray(grad, dtype=np.float64)

    def hessp(x, p):
        return np.asarray(hessian_vector(jnp.asarray(x), jnp.asarray(p)), dtype=np.float64)

    result = minimize(
        objective,
        np.zeros(int(free.sum()) * 3),
        jac=True,
        hessp=hessp,
        method="Newton-CG",
        options={"maxiter": max_iterations, "xtol": tolerance},
    )

    displacement = np.zeros_like(rest)
    displacement[free] = result.x.reshape(-1, 3) * u_scale
    displacement_mm = displacement / MM_TO_M

    # Support reactions, same derivation as the linear tier: the minimiser
    # zeroes the energy gradient over the free degrees of freedom, so
    # whatever remains at the fixed ones is the force the fixture supplies.
    # Reported at the corner nodes to match the displacements, but summed
    # over *all* P2 nodes first -- a midside node on a clamped face carries
    # real reaction, and dropping it would under-report the blocked force by
    # roughly the fraction of the face its basis function covers.
    internal = np.asarray(jax.grad(strain_energy_of)(rest_j + jnp.asarray(displacement)),
                          dtype=np.float64)
    reactions_all = np.zeros_like(internal)
    reactions_all[fixed] = internal[fixed] - forces[fixed]

    corner = displacement_mm[:n_verts]
    residual_force = (float(np.linalg.norm(result.jac)) * energy_scale / u_scale
                      if result.jac is not None else float("nan"))
    return Tier2Result(
        positions=mesh.vertices + corner,
        displacement=corner,
        # over every node, midside included: on a bending part the midside
        # nodes are where the extra deflection lives, and reporting only the
        # corners would hide the very thing P2 was added to capture
        max_displacement=float(np.linalg.norm(displacement_mm, axis=1).max()),
        energy=float(result.fun) * energy_scale,
        # in newtons, like Tier 2's: the optimizer works on a
        # non-dimensionalised problem, so the raw jacobian norm is not a force
        # and this field is documented as one. p2 was returning the scaled
        # value, which made P2 and Tier 2 residuals silently incomparable.
        gradient_norm=residual_force,
        iterations=int(result.nit),
        converged=_converged(residual_force, force_scale),
        # resolved above, so "auto" never reaches the result
        model=model,
        coeffs=dict(coeffs),
        # corner slice for shape compatibility; the total is preserved by
        # folding each midside node's share onto the corners of its edge
        reactions=_fold_midside_reactions(reactions_all, edges, n_verts),
    )


def _fold_midside_reactions(reactions, edges, n_vertices):
    """Collapse P2 nodal reactions onto the corner nodes, preserving the sum.

    A P2 result reports displacement at the corners so it drops into anything
    expecting a linear mesh. Reactions have to follow, but truncating to the
    first `n_vertices` rows would silently discard whatever the midside nodes
    carry — and on a clamped face that is most of it, since a quadratic
    triangle's corner basis functions integrate to zero over the face. The
    total would then fail the equilibrium check for a reason that looks like
    a physics error.

    Splitting each midside node's reaction equally between the two corners of
    its edge keeps the total exact and puts the force somewhere defensible.
    """
    out = reactions[:n_vertices].copy()
    midside = reactions[n_vertices:]
    if len(midside):
        np.add.at(out, edges[:, 0], midside * 0.5)
        np.add.at(out, edges[:, 1], midside * 0.5)
    return out
