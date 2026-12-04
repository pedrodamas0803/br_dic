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
    """Assemble the scalar FE stiffness (Laplacian) matrix of the mesh.

    Entry ``(a, b)`` is ``int grad N_a . grad N_b dx`` over the domain, with
    ``N_a`` the shape function of node ``a``, integrated by Gauss quadrature
    (one point for simplices, 2^d for quads/hexes).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n_nodes, n_nodes)
        Symmetric positive semi-definite; constants are in its null space.
    """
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
    """Tikhonov (first-gradient) regularisation operator.

    The scalar Laplacian of :func:`laplacian_matrix` applied to each
    displacement component independently, so that
    ``U^T L U = int grad u : grad u dx``. Penalises any non-uniform
    displacement, including homogeneous strain.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n_dofs, n_dofs)
        Block-diagonal on the component-blocked DOF layout.
    """
    return sp.kron(sp.identity(mesh.ndim), laplacian_matrix(mesh)).tocsr()


def elasticity_matrix(dim: int, E: float = 1.0, nu: float = 0.3, plane_stress: bool = True):
    """Isotropic linear-elastic constitutive matrix ``D`` in Voigt notation.

    Relates stresses to strains, ``sigma = D eps``, with the component order
    of :data:`VOIGT` and engineering shear strains (``2 eps_xy``...).

    Parameters
    ----------
    dim : {2, 3}
        Space dimension.
    E : float
        Young's modulus.
    nu : float
        Poisson's ratio.
    plane_stress : bool
        2D only: plane stress (``True``) or plane strain (``False``).
        Ignored in 3D.

    Returns
    -------
    ndarray
        ``(3, 3)`` in 2D, ``(6, 6)`` in 3D.
    """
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
    """Strain-displacement (``B``) matrices of every cell of one element type.

    ``B`` maps the element's nodal displacements to the Voigt strain vector
    (engineering shear, order of :data:`VOIGT`): ``eps = B U_e``.

    Parameters
    ----------
    mesh : Mesh
    name : str
        Element type (a key of ``mesh.cells``).
    xi : ndarray, shape (p, ndim)
        Points in the reference element where ``B`` is evaluated.

    Returns
    -------
    B : ndarray, shape (n_cells, p, n_voigt, ndim * n_el_nodes)
        Local DOFs are component-blocked: all x components of the element's
        nodes, then all y, [then all z].
    detJ : ndarray, shape (n_cells, p)
        Jacobian determinants, for integration.
    """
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
    """Assemble the global stiffness matrix ``K`` of an isotropic linear-elastic body.

    ``K = int B^T D B dx`` (Gauss quadrature), so ``K U`` are the nodal
    forces balancing the displacement ``U`` (with no body forces).

    Parameters
    ----------
    mesh : Mesh
    E, nu : float
        Young's modulus and Poisson's ratio.
    plane_stress : bool
        2D only: plane stress or plane strain.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n_dofs, n_dofs)
        On the global component-blocked DOF layout.
    """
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
    """Equilibrium-gap operator ``K_int^T K_int`` (interior nodes only).

    ``K_int`` holds the rows of the stiffness matrix (``E = 1``) for the DOFs
    of interior nodes, so ``U^T L U = ||K_int U||^2`` is the squared
    out-of-balance force at interior nodes. Displacement fields that satisfy
    elastic equilibrium cost nothing. Boundary nodes carry unknown external
    forces and are not constrained (see :func:`regularization_operator`).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n_dofs, n_dofs)
    """
    K = stiffness_matrix(mesh, 1.0, nu, plane_stress)
    interior = np.flatnonzero(~mesh.boundary_nodes())
    dofs = np.concatenate([mesh.dofs(c, interior) for c in range(mesh.ndim)])
    Ki = K[dofs]
    return (Ki.T @ Ki).tocsr()


def boundary_laplacian_matrix(mesh: Mesh) -> sp.csr_matrix:
    """Scalar Laplacian along the mesh boundary (Laplace-Beltrami stiffness).

    The FE Laplacian of the boundary seen as a curve (2D) or a surface (3D),
    so it only couples boundary nodes to each other.

    * 2D: linear 1D elements along the boundary edges,
      ``K_e = [[1, -1], [-1, 1]] / length``.
    * 3D: linear triangles on the boundary faces (quads split in two),
      ``K_ij = e_i . e_j / 4A`` with ``e_i`` the edge opposite node ``i`` and
      ``A`` the triangle area (the cotangent formula).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n_nodes, n_nodes)
        Zero rows and columns for interior nodes.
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
    """Boundary smoothing operator ``Lb^T Lb``.

    ``Lb`` is :func:`boundary_laplacian_matrix` applied to each displacement
    component, so the penalty is the squared Laplacian (second gradient) of
    ``u`` along the boundary: zero for a uniform translation, small for
    displacements that vary smoothly along the boundary, large for wiggles
    from node to node. It regularises the boundary nodes that
    :func:`interior_laplacian_operator` and :func:`equilibrium_gap_operator`
    leave free.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n_dofs, n_dofs)
    """
    Lb = sp.kron(sp.identity(mesh.ndim), boundary_laplacian_matrix(mesh)).tocsr()
    return (Lb.T @ Lb).tocsr()


def _with_boundary(mesh: Mesh, L_int: sp.csr_matrix, l0: float | None = None) -> sp.csr_matrix:
    """Return ``L_int + a * boundary_operator(mesh)``.

    ``a`` is chosen with :func:`plane_wave_weight` so that both terms give the
    same penalty on a plane wave of wavelength ``l0`` (default: 10 mean
    element edge lengths), so the boundary is smoothed as strongly as the
    interior.
    """
    Lb = boundary_operator(mesh)
    l0 = l0 or 10 * mesh.element_size()
    a = plane_wave_weight(L_int, Lb, mesh, l0)
    return (L_int + a * Lb).tocsr()


def interior_laplacian_operator(mesh: Mesh) -> sp.csr_matrix:
    """Second-gradient smoothing operator ``L_int^T L_int`` (interior nodes only).

    ``L_int`` holds the rows of :func:`tikhonov_operator` (the discrete vector
    Laplacian) for the DOFs of interior nodes, so the penalty is the squared
    Laplacian of ``u`` at interior nodes. Unlike :func:`tikhonov_operator` it
    does not penalise homogeneous (affine) displacement fields, so it does not
    bias uniform strains. Boundary nodes are not constrained (see
    :func:`regularization_operator`).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n_dofs, n_dofs)
    """
    T = tikhonov_operator(mesh)
    interior = np.flatnonzero(~mesh.boundary_nodes())
    dofs = np.concatenate([mesh.dofs(c, interior) for c in range(mesh.ndim)])
    Ti = T[dofs]
    return (Ti.T @ Ti).tocsr()


def regularization_operator(mesh: Mesh, kind: str, nu: float = 0.3, plane_stress: bool = True,
                            l0: float | None = None):
    """Build the regularisation matrix ``L`` used in the penalty ``a U^T L U``.

    Parameters
    ----------
    mesh : Mesh
    kind : {"tikhonov", "laplacian", "equilibrium_gap", "eg"}
        ``"tikhonov"``: first gradient (:func:`tikhonov_operator`).
        ``"laplacian"``: second gradient (:func:`interior_laplacian_operator`).
        ``"equilibrium_gap"`` / ``"eg"``: elastic equilibrium
        (:func:`equilibrium_gap_operator`). The last two only act on interior
        nodes, so a boundary second-gradient term
        (:func:`boundary_operator`, Réthoré-style) is added, so that no node
        is left unregularised.
    nu, plane_stress
        Elastic model of ``"equilibrium_gap"``.
    l0 : float, optional
        Wavelength at which the boundary term is balanced against the
        interior one (see :func:`_with_boundary`). Unused by ``"tikhonov"``.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n_dofs, n_dofs)
        Unscaled; the weight ``a`` is set separately by
        :func:`plane_wave_weight`.

    Raises
    ------
    ValueError
        If ``kind`` is unknown.
    """
    if kind == "tikhonov":
        return tikhonov_operator(mesh)
    if kind == "laplacian":
        return _with_boundary(mesh, interior_laplacian_operator(mesh), l0)
    if kind in ("equilibrium_gap", "eg"):
        return _with_boundary(mesh, equilibrium_gap_operator(mesh, nu, plane_stress), l0)
    raise ValueError(f"unknown regularisation {kind!r}")


def plane_wave_weight(H, L, mesh: Mesh, l0: float) -> float:
    """Weight that makes two quadratic forms equal on a plane wave of wavelength ``l0``.

    The test field ``V`` has component ``c`` equal to ``cos(2 pi x_c / l0)``
    at every node. The returned ``a`` satisfies ``V^T H V = a V^T L V``. With
    ``H`` the image (Gauss-Newton) matrix and ``L`` a regulariser, the penalty
    ``a U^T L U`` then weighs as much as the image term for waves of length
    ``l0``. Shorter waves (which ``L`` penalises more) are damped, and longer
    ones are left mostly to the images.

    Parameters
    ----------
    H, L : sparse matrix, shape (n_dofs, n_dofs)
    mesh : Mesh
        Provides the node coordinates.
    l0 : float
        Wavelength in pixels (of the current pyramid level).

    Returns
    -------
    float
        ``a``, or 0 if ``V^T L V <= 0`` (e.g. ``L`` blind to that wave).
    """
    k = 2 * np.pi / l0
    x = mesh.nodes
    V = np.concatenate([np.cos(k * x[:, c]) for c in range(mesh.ndim)])
    num = float(V @ (H @ V))
    den = float(V @ (L @ V))
    return num / den if den > 0 else 0.0
