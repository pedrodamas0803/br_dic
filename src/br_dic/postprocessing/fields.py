"""Derived fields: displacement gradients, strain tensors, residual maps."""

from __future__ import annotations

import numpy as np

from ..meshing.elements import ELEMENTS
from ..meshing.mesh import Mesh


def displacement_gradient(mesh: Mesh, U: np.ndarray) -> np.ndarray:
    """``grad u`` at each cell centroid, (n_cells, ndim, ndim), ``[i, j] = du_i/dx_j``."""
    Un = mesh.nodal(U)
    out = []
    for name, conn in mesh.cells.items():
        dNdx, _ = mesh.shape_gradients(name, ELEMENTS[name].centroid[None])
        out.append(np.einsum("eai,eaj->eij", Un[conn], dNdx[:, 0]))
    return np.concatenate(out)


def strain(mesh: Mesh, U: np.ndarray, kind: str = "small") -> np.ndarray:
    """Cell strain tensors (n_cells, ndim, ndim).

    ``kind``: ``small`` (linearised), ``green_lagrange`` or ``hencky`` (logarithmic).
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
    """Von Mises equivalent strain ``sqrt(2/3 dev(e):dev(e))``."""
    d = eps.shape[-1]
    dev = eps - np.trace(eps, axis1=-2, axis2=-1)[..., None, None] * np.eye(d) / 3.0
    return np.sqrt(2.0 / 3.0 * np.einsum("...ij,...ij->...", dev, dev))


def principal_strains(eps: np.ndarray) -> np.ndarray:
    """Eigenvalues, largest first."""
    return np.linalg.eigvalsh(eps)[..., ::-1]


def cell_to_node(mesh: Mesh, values: np.ndarray) -> np.ndarray:
    """Volume-weighted average of cell values onto nodes."""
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
    """Scatter point residuals to the nearest pixel (mean), NaN outside the ROI."""
    idx = np.clip(np.rint(coords[:, ::-1]).astype(np.int64), 0, np.array(shape) - 1)
    flat = np.ravel_multi_index(idx.T, shape)
    n = int(np.prod(shape))
    s = np.bincount(flat, weights=residual, minlength=n)
    c = np.bincount(flat, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / c
    return out.reshape(shape)
