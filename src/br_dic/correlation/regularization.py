"""Regularisation operators for FE-DIC / DVC.

* ``tikhonov``: penalises the displacement gradient (``int grad u : grad u``);
  simple and robust, but biases homogeneous strains towards zero.
* ``laplacian``: penalises the (interior) FE Laplacian of u, a second-gradient
  smoother that leaves affine fields untouched.
* ``equilibrium_gap``: mechanical regularisation (Réthoré / Tomičević et al.):
  penalises ``||K_int U||^2``, the out-of-balance nodal forces of an isotropic
  linear elastic body at interior nodes; boundary nodes are left to the images.

The weight is set from a *regularisation length* ``l0`` via a plane-wave
normalisation: displacement waves of wavelength ``l0`` are penalised as much as
the image term measures them, shorter ones are damped.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..meshing.elements import ELEMENTS
from ..meshing.mesh import Mesh

VOIGT = {2: [(0, 0), (1, 1), (0, 1)], 3: [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]}


def laplacian_matrix(mesh: Mesh) -> sp.csr_matrix:
    """Scalar FE Laplacian ``int grad N_a . grad N_b`` (n_nodes x n_nodes)."""
    rows, cols, vals = [], [], []
    for name, conn in mesh.cells.items():
        xi, w = ELEMENTS[name].gauss
        dNdx, detJ = mesh.shape_gradients(name, xi)
        Ke = np.einsum("epaj,epbj,ep->eab", dNdx, dNdx, w * np.abs(detJ))
        n = conn.shape[1]
        rows.append(np.repeat(conn, n, axis=1).ravel())
        cols.append(np.tile(conn, (1, n)).ravel())
        vals.append(Ke.ravel())
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(mesh.n_nodes, mesh.n_nodes),
    )


def tikhonov_operator(mesh: Mesh) -> sp.csr_matrix:
    """Vector Laplacian on the component-blocked DOFs."""
    return sp.kron(sp.identity(mesh.ndim), laplacian_matrix(mesh)).tocsr()


def elasticity_matrix(dim: int, E: float = 1.0, nu: float = 0.3, plane_stress: bool = True):
    if dim == 2 and plane_stress:
        return E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    nv = 3 if dim == 2 else 6
    D = np.zeros((nv, nv))
    D[:dim, :dim] = lam
    D[np.arange(dim), np.arange(dim)] += 2 * mu
    D[np.arange(dim, nv), np.arange(dim, nv)] = mu
    return D


def strain_displacement(mesh: Mesh, name: str, xi: np.ndarray):
    """Voigt B matrices (e, p, n_voigt, ndim*n_el_nodes), local DOFs component-blocked."""
    dNdx, detJ = mesh.shape_gradients(name, xi)
    e, p, n, d = dNdx.shape
    B = np.zeros((e, p, len(VOIGT[d]), d * n))
    for r, (i, j) in enumerate(VOIGT[d]):
        if i == j:
            B[:, :, r, i * n : (i + 1) * n] = dNdx[..., i]
        else:
            B[:, :, r, i * n : (i + 1) * n] = dNdx[..., j]
            B[:, :, r, j * n : (j + 1) * n] = dNdx[..., i]
    return B, detJ


def stiffness_matrix(mesh: Mesh, E: float = 1.0, nu: float = 0.3, plane_stress: bool = True):
    """Isotropic linear-elastic stiffness matrix (n_dofs x n_dofs)."""
    D = elasticity_matrix(mesh.ndim, E, nu, plane_stress)
    rows, cols, vals = [], [], []
    for name, conn in mesh.cells.items():
        xi, w = ELEMENTS[name].gauss
        B, detJ = strain_displacement(mesh, name, xi)
        Ke = np.einsum("epia,ij,epjb,ep->eab", B, D, B, w * np.abs(detJ))
        gd = np.hstack([c * mesh.n_nodes + conn for c in range(mesh.ndim)])
        m = gd.shape[1]
        rows.append(np.repeat(gd, m, axis=1).ravel())
        cols.append(np.tile(gd, (1, m)).ravel())
        vals.append(Ke.ravel())
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(mesh.n_dofs, mesh.n_dofs),
    )


def equilibrium_gap_operator(mesh: Mesh, nu: float = 0.3, plane_stress: bool = True):
    """``K_int^T K_int`` with ``K_int`` the stiffness rows of interior-node DOFs."""
    K = stiffness_matrix(mesh, 1.0, nu, plane_stress)
    interior = np.flatnonzero(~mesh.boundary_nodes())
    dofs = np.concatenate([mesh.dofs(c, interior) for c in range(mesh.ndim)])
    Ki = K[dofs]
    return (Ki.T @ Ki).tocsr()


def boundary_laplacian_matrix(mesh: Mesh) -> sp.csr_matrix:
    """Scalar Laplace-Beltrami stiffness of the mesh boundary (n_nodes x n_nodes).

    2D: linear edges along the boundary curve. 3D: boundary faces, quads split
    into triangles (``K_ij = e_i . e_j / 4A``, ``e_i`` the edge opposite node i).
    """
    rows, cols, vals = [], [], []
    facets = [np.asarray(f, dtype=np.int64) for f in mesh.boundary_facets()]
    X = mesh.nodes
    if mesh.ndim == 2:
        F = np.array(facets).reshape(-1, 2)
        length = np.linalg.norm(X[F[:, 1]] - X[F[:, 0]], axis=1)
        Ke = np.array([[1.0, -1.0], [-1.0, 1.0]])[None] / length[:, None, None]
    else:
        tris = []
        for f in facets:
            tris += [f[[0, 1, 2]]] if len(f) == 3 else [f[[0, 1, 2]], f[[0, 2, 3]]]
        F = np.array(tris)
        P = X[F]
        E = np.stack([P[:, 2] - P[:, 1], P[:, 0] - P[:, 2], P[:, 1] - P[:, 0]], axis=1)
        area = 0.5 * np.linalg.norm(np.cross(E[:, 0], E[:, 1]), axis=1)
        Ke = np.einsum("eid,ejd->eij", E, E) / (4 * area[:, None, None])
    n = F.shape[1]
    rows = np.repeat(F, n, axis=1).ravel()
    cols = np.tile(F, (1, n)).ravel()
    vals = Ke.ravel()
    return sp.csr_matrix((vals, (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))


def boundary_operator(mesh: Mesh) -> sp.csr_matrix:
    """``Lb^T Lb`` on boundary DOFs: second-gradient smoothing along the boundary,
    for the nodes that interior-only operators leave unregularised."""
    Lb = sp.kron(sp.identity(mesh.ndim), boundary_laplacian_matrix(mesh)).tocsr()
    return (Lb.T @ Lb).tocsr()


def _with_boundary(mesh: Mesh, L_int: sp.csr_matrix, l0: float | None = None) -> sp.csr_matrix:
    """Add the boundary operator, scaled to match ``L_int`` on a plane wave."""
    Lb = boundary_operator(mesh)
    l0 = l0 or 10 * mesh.element_size()
    a = plane_wave_weight(L_int, Lb, mesh, l0)
    return (L_int + a * Lb).tocsr()


def interior_laplacian_operator(mesh: Mesh) -> sp.csr_matrix:
    """``L_int^T L_int`` with ``L_int`` the vector-Laplacian rows of interior nodes.

    A second-gradient penalty: unlike :func:`tikhonov_operator` it does not
    penalise homogeneous (affine) displacement fields.
    """
    T = tikhonov_operator(mesh)
    interior = np.flatnonzero(~mesh.boundary_nodes())
    dofs = np.concatenate([mesh.dofs(c, interior) for c in range(mesh.ndim)])
    Ti = T[dofs]
    return (Ti.T @ Ti).tocsr()


def regularization_operator(mesh: Mesh, kind: str, nu: float = 0.3, plane_stress: bool = True,
                            l0: float | None = None):
    """``tikhonov`` (first gradient), ``laplacian`` (second gradient) or
    ``equilibrium_gap``. The last two act on interior nodes and are completed by
    a boundary Laplace-Beltrami term (Réthoré-style) so no node is left free."""
    if kind == "tikhonov":
        return tikhonov_operator(mesh)
    if kind == "laplacian":
        return _with_boundary(mesh, interior_laplacian_operator(mesh), l0)
    if kind in ("equilibrium_gap", "eg"):
        return _with_boundary(mesh, equilibrium_gap_operator(mesh, nu, plane_stress), l0)
    raise ValueError(f"unknown regularisation {kind!r}")


def plane_wave_weight(H, L, mesh: Mesh, l0: float) -> float:
    """Weight ``a`` such that ``V^T H V = a V^T L V`` for a plane wave of wavelength ``l0``."""
    k = 2 * np.pi / l0
    x = mesh.nodes
    V = np.concatenate([np.cos(k * x[:, c]) for c in range(mesh.ndim)])
    num = float(V @ (H @ V))
    den = float(V @ (L @ V))
    return num / den if den > 0 else 0.0
