"""Point location in 3D meshes: which cell contains a point, and the shape-function
values there (the inverse of the forward mapping used by
:meth:`Mesh.integration_points`).

Used by projection-based DVC to rasterise the mesh displacement onto the voxel
grid and to evaluate shape functions at arbitrary (deformed) positions.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from .elements import _HEX_SIGNS, ELEMENTS
from .mesh import Mesh


@njit(cache=True)
def _bin_cells(lo, hi, origin, size, nb):
    """CSR list of the cells whose bounding box ``[lo, hi]`` (n_cells, 3) overlaps
    each bin of a regular grid (bins of edge ``size`` from ``origin``, ``nb``
    bins per axis, x fastest). Returns ``(offsets, cell_ids)``."""
    n = lo.shape[0]
    nbins = nb[0] * nb[1] * nb[2]
    rng = np.empty((n, 6), np.int64)
    counts = np.zeros(nbins + 1, np.int64)
    for c in range(n):
        for a in range(3):
            rng[c, a] = max(0, int(np.floor((lo[c, a] - origin[a]) / size)))
            rng[c, 3 + a] = min(nb[a] - 1, int(np.floor((hi[c, a] - origin[a]) / size)))
        for k in range(rng[c, 2], rng[c, 5] + 1):
            for j in range(rng[c, 1], rng[c, 4] + 1):
                for i in range(rng[c, 0], rng[c, 3] + 1):
                    counts[(k * nb[1] + j) * nb[0] + i + 1] += 1
    offsets = np.cumsum(counts)
    fill = offsets[:-1].copy()
    ids = np.empty(offsets[-1], np.int64)
    for c in range(n):
        for k in range(rng[c, 2], rng[c, 5] + 1):
            for j in range(rng[c, 1], rng[c, 4] + 1):
                for i in range(rng[c, 0], rng[c, 3] + 1):
                    b = (k * nb[1] + j) * nb[0] + i
                    ids[fill[b]] = c
                    fill[b] += 1
    return offsets, ids


@njit(inline="always")
def _bin_of(p, origin, size, nb):
    """Bin index of point ``p``, or -1 if outside the bin grid."""
    i = int(np.floor((p[0] - origin[0]) / size))
    j = int(np.floor((p[1] - origin[1]) / size))
    k = int(np.floor((p[2] - origin[2]) / size))
    if i < 0 or j < 0 or k < 0 or i >= nb[0] or j >= nb[1] or k >= nb[2]:
        return -1
    return (k * nb[1] + j) * nb[0] + i


@njit(parallel=True, cache=True)
def _locate_tet(pts, X0, Ainv, origin, size, nb, offsets, ids, eps, cell, xi):
    """Barycentric location in linear tetrahedra: ``xi = Ainv (p - X0)``,
    inside if ``xi >= 0`` and ``sum(xi) <= 1`` (to ``eps``)."""
    for p in prange(pts.shape[0]):
        b = _bin_of(pts[p], origin, size, nb)
        if b < 0:
            continue
        for k in range(offsets[b], offsets[b + 1]):
            c = ids[k]
            d0 = pts[p, 0] - X0[c, 0]
            d1 = pts[p, 1] - X0[c, 1]
            d2 = pts[p, 2] - X0[c, 2]
            a = Ainv[c, 0, 0] * d0 + Ainv[c, 0, 1] * d1 + Ainv[c, 0, 2] * d2
            bb = Ainv[c, 1, 0] * d0 + Ainv[c, 1, 1] * d1 + Ainv[c, 1, 2] * d2
            g = Ainv[c, 2, 0] * d0 + Ainv[c, 2, 1] * d1 + Ainv[c, 2, 2] * d2
            if a >= -eps and bb >= -eps and g >= -eps and a + bb + g <= 1.0 + eps:
                cell[p] = c
                xi[p, 0] = a
                xi[p, 1] = bb
                xi[p, 2] = g
                break


@njit(parallel=True, cache=True)
def _locate_hex(pts, X, lo, hi, signs, origin, size, nb, offsets, ids, eps, cell, xi):
    """Location in trilinear hexahedra by Newton inversion of the isoparametric
    map (from the element centre), after a bounding-box test."""
    for p in prange(pts.shape[0]):
        b = _bin_of(pts[p], origin, size, nb)
        if b < 0:
            continue
        J = np.empty((3, 3))
        r = np.empty(3)
        for k in range(offsets[b], offsets[b + 1]):
            c = ids[k]
            if (pts[p, 0] < lo[c, 0] - eps or pts[p, 0] > hi[c, 0] + eps
                    or pts[p, 1] < lo[c, 1] - eps or pts[p, 1] > hi[c, 1] + eps
                    or pts[p, 2] < lo[c, 2] - eps or pts[p, 2] > hi[c, 2] + eps):
                continue
            x0 = 0.0
            x1 = 0.0
            x2 = 0.0
            for _ in range(20):
                r[:] = -pts[p]
                J[:, :] = 0.0
                for a in range(8):
                    f0 = 1.0 + x0 * signs[a, 0]
                    f1 = 1.0 + x1 * signs[a, 1]
                    f2 = 1.0 + x2 * signs[a, 2]
                    N = f0 * f1 * f2 / 8.0
                    d0 = signs[a, 0] * f1 * f2 / 8.0
                    d1 = signs[a, 1] * f0 * f2 / 8.0
                    d2 = signs[a, 2] * f0 * f1 / 8.0
                    for i in range(3):
                        r[i] += N * X[c, a, i]
                        J[i, 0] += X[c, a, i] * d0
                        J[i, 1] += X[c, a, i] * d1
                        J[i, 2] += X[c, a, i] * d2
                dx = np.linalg.solve(J, r)
                x0 -= dx[0]
                x1 -= dx[1]
                x2 -= dx[2]
                if abs(dx[0]) + abs(dx[1]) + abs(dx[2]) < 1e-12:
                    break
            lim = 1.0 + 2.0 * eps
            if abs(x0) <= lim and abs(x1) <= lim and abs(x2) <= lim:
                cell[p] = c
                xi[p, 0] = x0
                xi[p, 1] = x1
                xi[p, 2] = x2
                break


class CellLocator:
    """Find the cell containing arbitrary points of a 3D mesh (tet4 / hex8, mixed allowed).

    Cells are sorted once into a regular grid of bins (edge ``bin_size``);
    a query then tests only the cells of the point's bin. Queries run in
    parallel with Numba.

    Parameters
    ----------
    mesh : Mesh
        3D mesh in voxel coordinates ``(x, y, z)``.
    bin_size : float, optional
        Bin edge in voxels; default: the mean element edge length.
    eps : float
        Tolerance on the reference coordinates, so points on faces and
        vertices are found (the first matching cell wins).

    Raises
    ------
    ValueError
        If the mesh is not 3D or has cells other than tet4 / hex8.
    """

    def __init__(self, mesh: Mesh, bin_size: float | None = None, eps: float = 1e-9):
        if mesh.ndim != 3:
            raise ValueError("CellLocator needs a 3D mesh")
        bad = set(mesh.cells) - {"tet4", "hex8"}
        if bad:
            raise ValueError(f"unsupported cell types {sorted(bad)} (tet4 / hex8 only)")
        self.mesh = mesh
        self.eps = eps
        self.size = float(bin_size or max(mesh.element_size(), 1.0))
        self.origin = mesh.nodes.min(axis=0) - 1e-6
        span = mesh.nodes.max(axis=0) + 1e-6 - self.origin
        self.nb = np.maximum(1, np.ceil(span / self.size)).astype(np.int64)
        self._types = []
        offset = 0
        for name, conn in mesh.cells.items():
            X = mesh.nodes[conn]  # (n, nn, 3)
            lo, hi = X.min(axis=1), X.max(axis=1)
            off, ids = _bin_cells(lo, hi, self.origin, self.size, self.nb)
            data = {"name": name, "conn": conn, "offset": offset, "bins": (off, ids)}
            if name == "tet4":
                A = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
                data["X0"] = np.ascontiguousarray(X[:, 0])
                data["Ainv"] = np.linalg.inv(A)
            else:
                data["X"] = np.ascontiguousarray(X)
                data["lo"], data["hi"] = lo, hi
            self._types.append(data)
            offset += len(conn)

    def locate(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Locate points.

        Parameters
        ----------
        points : array-like, shape (N, 3)
            Coordinates ``(x, y, z)`` in voxels.

        Returns
        -------
        cell : ndarray of int, shape (N,)
            Global cell index (cells numbered in ``mesh.cells`` order, types
            concatenated), -1 for points outside the mesh.
        xi : ndarray, shape (N, 3)
            Reference coordinates in that cell (undefined where ``cell == -1``).
        """
        pts = np.ascontiguousarray(points, dtype=np.float64)
        cell = np.full(len(pts), -1, np.int64)
        xi = np.zeros((len(pts), 3))
        for t in self._types:
            todo = np.flatnonzero(cell < 0)
            if len(todo) == 0:
                break
            c = np.full(len(todo), -1, np.int64)
            x = np.zeros((len(todo), 3))
            off, ids = t["bins"]
            sub = pts[todo]
            if t["name"] == "tet4":
                _locate_tet(sub, t["X0"], t["Ainv"], self.origin, self.size, self.nb, off, ids,
                            self.eps, c, x)
            else:
                _locate_hex(sub, t["X"], t["lo"], t["hi"], _HEX_SIGNS, self.origin, self.size,
                            self.nb, off, ids, self.eps, c, x)
            hit = c >= 0
            cell[todo[hit]] = c[hit] + t["offset"]
            xi[todo[hit]] = x[hit]
        return cell, xi

    def shape_matrix(self, points) -> tuple[sp.csr_matrix, np.ndarray]:
        """Shape-function matrix at arbitrary points.

        Parameters
        ----------
        points : array-like, shape (N, 3)

        Returns
        -------
        phi : scipy.sparse.csr_matrix, shape (N, n_nodes)
            ``u_c(points) = phi @ U_c``; rows of points outside the mesh are empty.
        inside : ndarray of bool, shape (N,)
            Which points were found in a cell.
        """
        cell, xi = self.locate(points)
        rows, cols, vals = [], [], []
        for t in self._types:
            sel = np.flatnonzero((cell >= t["offset"]) & (cell < t["offset"] + len(t["conn"])))
            if len(sel) == 0:
                continue
            et = ELEMENTS[t["name"]]
            N = et.shape(xi[sel])  # (p, nn)
            nn = et.n_nodes
            rows.append(np.repeat(sel, nn))
            cols.append(t["conn"][cell[sel] - t["offset"]].ravel())
            vals.append(N.ravel())
        n = len(cell)
        if not rows:
            return sp.csr_matrix((n, self.mesh.n_nodes)), cell >= 0
        phi = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, self.mesh.n_nodes),
        )
        return phi, cell >= 0
