"""Derived fields: displacement gradients, strain tensors, residual maps."""

from __future__ import annotations

import numpy as np

from ..meshing.elements import ELEMENTS
from ..meshing.mesh import Mesh


def remove_rigid_body(mesh: Mesh, U: np.ndarray) -> np.ndarray:
    """Displacement with its mean rigid body motion removed.

    The rigid motion ``x -> R (x - c) + c + t`` is taken from the whole mesh:

    * ``t``: displacement of the centroid ``c`` (area/volume-weighted mean
      displacement);
    * ``R``: rotation of the polar decomposition ``F = R S`` of the
      area/volume-averaged deformation gradient ``F = I + grad u``.

    Both are mesh-independent averages over the domain, and the rotation is
    exact, not linearised: large rigid rotations are removed too. A
    homogeneous deformation followed by any rigid motion gives back exactly
    the deformation part, ``(S - I)(x - c)``.

    The result is ``R^T (x + u - c - t) + c - x``: the deformed nodes moved
    back by the inverse rigid motion, so the remaining (deformation)
    displacement is in the axes of the reference configuration. For small
    rotations this equals ``u - u_rigid``.

    Parameters
    ----------
    mesh : Mesh
    U : ndarray, shape (n_dofs,)
        Component-blocked DOF vector.

    Returns
    -------
    ndarray, shape (n_dofs,)
        Component-blocked DOF vector of the displacement without rigid body
        motion.
    """
    X = mesh.nodes
    x = X + mesh.nodal(U)
    w = mesh.volumes()
    w = w / w.sum()
    centres = np.concatenate([X[conn].mean(1) for conn in mesh.cells.values()])
    moved = np.concatenate([x[conn].mean(1) for conn in mesh.cells.values()])
    cX, cx = w @ centres, w @ moved
    F = np.eye(mesh.ndim) + np.einsum("e,eij->ij", w, displacement_gradient(mesh, U))
    A, _, Bt = np.linalg.svd(F)
    D = np.eye(mesh.ndim)
    D[-1, -1] = np.sign(np.linalg.det(A @ Bt)) or 1.0  # a rotation, not a reflection
    R = A @ D @ Bt
    back = (x - cx) @ R + cX  # deformed nodes with the rigid motion undone
    return mesh.dof_vector(back - X)


def displacement_gradient(mesh: Mesh, U: np.ndarray) -> np.ndarray:
    """Displacement gradient ``grad u`` at the centre of every cell.

    Exact (constant per cell) for tri3/tet4; the centre value for quad4/hex8,
    where the gradient varies within the cell.

    Parameters
    ----------
    mesh : Mesh
    U : ndarray, shape (n_dofs,)
        Component-blocked DOF vector.

    Returns
    -------
    ndarray, shape (n_cells, ndim, ndim)
        ``[e, i, j] = du_i/dx_j`` in cell ``e`` (cells in ``mesh.cells``
        order). Dimensionless (pixel / pixel).
    """
    Un = mesh.nodal(U)
    out = []
    for name, conn in mesh.cells.items():
        dNdx, _ = mesh.shape_gradients(name, ELEMENTS[name].centroid[None])
        out.append(np.einsum("eai,eaj->eij", Un[conn], dNdx[:, 0]))
    return np.concatenate(out)


def strain(mesh: Mesh, U: np.ndarray, kind: str = "small") -> np.ndarray:
    """Strain tensor at the centre of every cell.

    With ``G = grad u`` (:func:`displacement_gradient`) and
    ``C = (I + G)^T (I + G)`` the right Cauchy-Green tensor:

    * ``"small"``: linearised strain ``(G + G^T) / 2``; fine for strains and
      rotations of a few percent.
    * ``"green_lagrange"``: ``(C - I) / 2``, exact for large rotations.
    * ``"hencky"``: logarithmic strain ``ln(sqrt(C)) = ln(C) / 2``, additive
      over successive stretches.

    The last two are in the reference configuration (Lagrangian).

    Parameters
    ----------
    mesh : Mesh
    U : ndarray, shape (n_dofs,)
        Component-blocked DOF vector.
    kind : {"small", "green_lagrange", "hencky"}

    Returns
    -------
    ndarray, shape (n_cells, ndim, ndim)
        Symmetric tensors (tensor shear components, not engineering).

    Raises
    ------
    ValueError
        If ``kind`` is unknown.
    """
    G = displacement_gradient(mesh, U)
    Gt = np.swapaxes(G, 1, 2)
    if kind == "small":
        return 0.5 * (G + Gt)
    C = np.eye(mesh.ndim) + G + Gt + Gt @ G  # right Cauchy-Green
    if kind == "green_lagrange":
        return 0.5 * (C - np.eye(mesh.ndim))
    if kind == "hencky":
        lam, vec = np.linalg.eigh(C)
        return np.einsum("eik,ek,ejk->eij", vec, 0.5 * np.log(lam), vec)
    raise ValueError(f"unknown strain kind {kind!r}")


def equivalent_strain(eps: np.ndarray) -> np.ndarray:
    """Von Mises equivalent strain ``sqrt(2/3 dev(e):dev(e))``.

    Parameters
    ----------
    eps : ndarray, shape (..., d, d)
        Strain tensors (e.g. from :func:`strain`).

    Returns
    -------
    ndarray, shape (...)

    Notes
    -----
    A 2D tensor is treated as a 3D tensor with zero out-of-plane components
    (plane strain, ``e_zz = e_xz = e_yz = 0``), so the out-of-plane
    deviatoric part ``-tr(e)/3`` is included. For uniaxial ``e_xx = e`` this
    gives ``2/3 e``, as in 3D with ``e_yy = e_zz = 0``.
    """
    if eps.shape[-1] == 2:
        e3 = np.zeros(eps.shape[:-2] + (3, 3), dtype=np.result_type(eps, float))
        e3[..., :2, :2] = eps
        eps = e3
    dev = eps - np.trace(eps, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) / 3.0
    return np.sqrt(2.0 / 3.0 * np.einsum("...ij,...ij->...", dev, dev))


def principal_strains(eps: np.ndarray) -> np.ndarray:
    """Principal strains: eigenvalues of each symmetric tensor ``(..., d, d)``,
    returned as ``(..., d)`` sorted from largest (most tensile) to smallest.
    Principal directions are not returned."""
    return np.linalg.eigvalsh(eps)[..., ::-1]


def cell_to_node(mesh: Mesh, values: np.ndarray) -> np.ndarray:
    """Transfer per-cell values to the nodes, for smooth plots.

    Each node gets the average of the values of the cells around it,
    weighted by cell area/volume.

    Parameters
    ----------
    mesh : Mesh
    values : ndarray, shape (n_cells, ...)
        One value (scalar, vector or tensor) per cell, in ``mesh.cells``
        order.

    Returns
    -------
    ndarray, shape (n_nodes, ...)
        Zero for nodes that belong to no cell.
    """
    values = np.asarray(values)
    vol = mesh.volumes()
    flat = values.reshape(len(values), -1)
    acc = np.zeros((mesh.n_nodes, flat.shape[1]))
    wsum = np.zeros(mesh.n_nodes)
    start = 0
    for conn in mesh.cells.values():
        sl = slice(start, start + len(conn))
        for a in range(conn.shape[1]):
            np.add.at(acc, conn[:, a], flat[sl] * vol[sl, None])
            np.add.at(wsum, conn[:, a], vol[sl])
        start += len(conn)
    acc /= np.maximum(wsum, 1e-300)[:, None]
    return acc.reshape((mesh.n_nodes,) + values.shape[1:])


def residual_image(coords: np.ndarray, residual: np.ndarray, shape) -> np.ndarray:
    """Rasterise point-wise residuals into an image.

    Each integration point is assigned to its nearest pixel, and each pixel
    holds the (unweighted) mean of its points.

    Parameters
    ----------
    coords : ndarray, shape (n, ndim)
        Point coordinates ``(x, y[, z])`` in pixels.
    residual : ndarray, shape (n,)
        Value at each point.
    shape : tuple of int
        Output image shape, ``(ny, nx)`` or ``(nz, ny, nx)``.

    Returns
    -------
    ndarray, float64
        Image of the given shape; NaN where no point falls (outside the mesh,
        or holes in a sparse sampling). Points outside the image are moved to
        the nearest border pixel.
    """
    idx = np.clip(np.rint(coords[:, ::-1]).astype(np.int64), 0, np.array(shape) - 1)
    flat = np.ravel_multi_index(idx.T, shape)
    n = int(np.prod(shape))
    s = np.bincount(flat, weights=residual, minlength=n)
    c = np.bincount(flat, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / c
    return out.reshape(shape)
