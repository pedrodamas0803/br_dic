"""The :class:`Mesh` class: nodes, (possibly mixed) linear cells, and the
integration machinery used by FE-DIC / DVC.

DOF layout is *component-blocked*: ``U = [u_x(nodes), u_y(nodes)[, u_z(nodes)]]``,
so ``U.reshape(ndim, n_nodes).T`` gives nodal displacement vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .elements import ELEMENTS, VTK_TO_ELEMENT


@dataclass
class IntegrationData:
    """Integration points of a mesh for the DIC functional.

    ``phi`` maps nodal values to point values: ``u_c(points) = phi @ U_c``.
    """

    coords: np.ndarray  # (np, ndim) physical coords, (x, y[, z])
    weights: np.ndarray  # (np,) area/volume weights
    phi: sp.csr_matrix  # (np, n_nodes)
    element: np.ndarray  # (np,) global element index (cells concatenated)

    @property
    def n_points(self) -> int:
        return len(self.weights)

    def subset(self, mask: np.ndarray) -> IntegrationData:
        return IntegrationData(
            self.coords[mask], self.weights[mask], self.phi[mask].tocsr(), self.element[mask]
        )


class Mesh:
    """Unstructured mesh of linear elements (tri3, quad4, tet4, hex8; mixed allowed).

    Parameters
    ----------
    nodes : (n_nodes, ndim) array, coordinates in pixels, (x, y[, z]) order.
    cells : dict ``{element name: (n_cells, n_nodes_per_cell) int array}``.
    """

    def __init__(self, nodes, cells: dict[str, np.ndarray]):
        self.nodes = np.ascontiguousarray(nodes, dtype=np.float64)
        if self.nodes.ndim != 2 or self.nodes.shape[1] not in (2, 3):
            raise ValueError("nodes must have shape (n, 2) or (n, 3)")
        self.cells = {}
        for name, conn in cells.items():
            et = ELEMENTS[name]
            conn = np.asarray(conn, dtype=np.int64).reshape(-1, et.n_nodes)
            if et.dim != self.ndim:
                raise ValueError(f"{name} cells in a {self.ndim}D mesh")
            if len(conn):
                self.cells[name] = conn

    # ---------------------------------------------------------------- basics
    @property
    def ndim(self) -> int:
        return self.nodes.shape[1]

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_dofs(self) -> int:
        return self.ndim * self.n_nodes

    @property
    def n_cells(self) -> int:
        return sum(len(c) for c in self.cells.values())

    def __repr__(self) -> str:
        cells = ", ".join(f"{k}: {len(v)}" for k, v in self.cells.items())
        return f"Mesh({self.ndim}D, {self.n_nodes} nodes, {{{cells}}})"

    def copy(self) -> Mesh:
        return Mesh(self.nodes.copy(), {k: v.copy() for k, v in self.cells.items()})

    def transformed(self, scale: float = 1.0, offset=0.0) -> Mesh:
        """New mesh with ``nodes * scale + offset`` (same connectivity)."""
        return Mesh(self.nodes * scale + offset, self.cells)

    def dofs(self, component: int, nodes=None) -> np.ndarray:
        nodes = np.arange(self.n_nodes) if nodes is None else np.asarray(nodes)
        return component * self.n_nodes + nodes

    def nodal(self, U: np.ndarray) -> np.ndarray:
        """Component-blocked DOF vector -> (n_nodes, ndim) array."""
        return np.asarray(U).reshape(self.ndim, self.n_nodes).T

    def dof_vector(self, u_nodal: np.ndarray) -> np.ndarray:
        """(n_nodes, ndim) array -> component-blocked DOF vector."""
        return np.ascontiguousarray(np.asarray(u_nodal).T).ravel()

    def remove_unused_nodes(self) -> Mesh:
        used = np.zeros(self.n_nodes, bool)
        for conn in self.cells.values():
            used[conn.ravel()] = True
        new = -np.ones(self.n_nodes, np.int64)
        new[used] = np.arange(used.sum())
        return Mesh(self.nodes[used], {k: new[v] for k, v in self.cells.items()})

    # -------------------------------------------------------------- geometry
    def element_lengths(self, name: str) -> np.ndarray:
        """Largest node-to-node distance of each cell of type ``name``."""
        X = self.nodes[self.cells[name]]
        d = np.linalg.norm(X[:, :, None, :] - X[:, None, :, :], axis=-1)
        return d.reshape(len(X), -1).max(axis=1)

    def element_size(self) -> float:
        """Mean edge length over the whole mesh."""
        lengths = []
        for name, conn in self.cells.items():
            for a, b in ELEMENTS[name].edges:
                lengths.append(np.linalg.norm(self.nodes[conn[:, a]] - self.nodes[conn[:, b]], axis=1))
        return float(np.concatenate(lengths).mean())

    def shape_gradients(self, name: str, xi: np.ndarray):
        """Physical shape-function gradients at reference points ``xi``.

        Returns ``dNdx`` (n_cells, p, n_nodes_el, ndim) and ``detJ`` (n_cells, p).
        """
        et = ELEMENTS[name]
        X = self.nodes[self.cells[name]]  # (e, n, d)
        dN = et.dshape(xi)  # (p, n, d)
        J = np.einsum("pnk,enj->epjk", dN, X)  # dx_j / dxi_k
        detJ = np.linalg.det(J)
        invJ = np.linalg.inv(J)  # dxi_k / dx_j
        dNdx = np.einsum("pnk,epkj->epnj", dN, invJ)
        return dNdx, detJ

    def volumes(self) -> np.ndarray:
        """Area (2D) or volume (3D) of each cell, cells concatenated in dict order."""
        out = []
        for name in self.cells:
            xi, w = ELEMENTS[name].gauss
            _, detJ = self.shape_gradients(name, xi)
            out.append(np.abs(detJ) @ w)
        return np.concatenate(out)

    def boundary_facets(self) -> np.ndarray:
        """Node indices of facets that belong to a single cell (edges in 2D, faces in 3D).

        Returns an object array if facets of different sizes are mixed.
        """
        facets = []
        for name, conn in self.cells.items():
            for f in ELEMENTS[name].facets:
                facets.append(conn[:, f])
        by_size: dict[int, list] = {}
        for f in facets:
            by_size.setdefault(f.shape[1], []).append(f)
        out = []
        for fl in by_size.values():
            F = np.vstack(fl)
            key = np.sort(F, axis=1)
            _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            out.extend(list(F[counts[inv.ravel()] == 1]))
        return np.array(out, dtype=object) if len(by_size) > 1 else np.array(out)

    def boundary_nodes(self) -> np.ndarray:
        """Boolean mask of nodes on the mesh boundary."""
        mask = np.zeros(self.n_nodes, bool)
        for f in self.boundary_facets():
            mask[np.asarray(f, dtype=np.int64)] = True
        return mask

    # ----------------------------------------------------------- integration
    def integration_points(self, density: float = 1.0) -> IntegrationData:
        """Regularly sub-sample every cell with about ``density`` points per pixel
        length (the pixel-wise integration rule of FE-DIC).

        Points are generated in the reference element and mapped forward, so no
        inverse isoparametric mapping is needed; each cell gets an
        ``n x n (x n)`` sub-grid with ``n = ceil(cell size * density)``.
        """
        coords, weights, rows, cols, vals, elem = [], [], [], [], [], []
        npts = 0
        e_offset = 0
        for name, conn in self.cells.items():
            et = ELEMENTS[name]
            X = self.nodes[conn]
            nsub = np.maximum(1, np.ceil(self.element_lengths(name) * density)).astype(int)
            for n in np.unique(nsub):
                sel = np.flatnonzero(nsub == n)
                xi, wref = et.samples(int(n))
                N = et.shape(xi)  # (p, nn)
                dN = et.dshape(xi)
                Xs = X[sel]
                pts = np.einsum("pn,end->epd", N, Xs)
                J = np.einsum("pnk,enj->epjk", dN, Xs)
                w = wref[None, :] * np.abs(np.linalg.det(J))
                ne, p = len(sel), len(xi)
                idx = npts + np.arange(ne * p).reshape(ne, p)
                rows.append(np.broadcast_to(idx[:, :, None], (ne, p, et.n_nodes)).ravel())
                cols.append(np.broadcast_to(conn[sel][:, None, :], (ne, p, et.n_nodes)).ravel())
                vals.append(np.broadcast_to(N[None], (ne, p, et.n_nodes)).ravel())
                coords.append(pts.reshape(-1, self.ndim))
                weights.append(w.ravel())
                elem.append(np.repeat(e_offset + sel, p))
                npts += ne * p
            e_offset += len(conn)
        phi = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(npts, self.n_nodes),
        )
        return IntegrationData(
            np.concatenate(coords), np.concatenate(weights), phi, np.concatenate(elem)
        )

    # -------------------------------------------------------------------- io
    def to_pyvista(self):
        import pyvista as pv

        pts = np.zeros((self.n_nodes, 3))
        pts[:, : self.ndim] = self.nodes
        cells, types = [], []
        for name, conn in self.cells.items():
            et = ELEMENTS[name]
            cells.append(np.hstack([np.full((len(conn), 1), et.n_nodes), conn]).ravel())
            types.append(np.full(len(conn), et.vtk_id, np.uint8))
        return pv.UnstructuredGrid(np.concatenate(cells), np.concatenate(types), pts)

    @classmethod
    def from_pyvista(cls, grid, ndim: int | None = None) -> Mesh:
        ndim = ndim or (2 if np.allclose(grid.points[:, 2], 0) else 3)
        cells = {}
        for vtk_id, conn in grid.cells_dict.items():
            name = VTK_TO_ELEMENT.get(int(vtk_id))
            if name and ELEMENTS[name].dim == ndim:
                cells[name] = conn
        return cls(np.asarray(grid.points)[:, :ndim], cells).remove_unused_nodes()

    def write(self, path: str | Path) -> None:
        """Write any format pyvista/VTK supports (.vtu, .vtk, ...)."""
        self.to_pyvista().save(str(path))

    @classmethod
    def read(cls, path: str | Path, ndim: int | None = None) -> Mesh:
        """Read a gmsh ``.msh`` file or anything pyvista can read."""
        path = Path(path)
        if path.suffix.lower() == ".msh":
            from .gmsh_mesher import read_msh

            return read_msh(path, ndim)
        import pyvista as pv

        return cls.from_pyvista(pv.read(str(path)), ndim)

    def plot(self, ax=None, image=None, U=None, scale: float = 1.0, **kw):
        """Matplotlib overlay of a 2D mesh (optionally deformed, optionally on an image)."""
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection

        if self.ndim != 2:
            raise ValueError("Mesh.plot is for 2D meshes; use postprocessing.plot_field for 3D")
        ax = ax or plt.gca()
        if image is not None:
            from ..backend import to_numpy

            img = image.numpy() if hasattr(image, "numpy") else to_numpy(image)
            ax.imshow(img, cmap="gray", origin="upper")
        X = self.nodes if U is None else self.nodes + scale * self.nodal(U)
        segs = []
        for name, conn in self.cells.items():
            for a, b in ELEMENTS[name].edges:
                segs.append(np.stack([X[conn[:, a]], X[conn[:, b]]], axis=1))
        kw = {"colors": "tab:orange", "linewidths": 0.6} | kw
        ax.add_collection(LineCollection(np.concatenate(segs), **kw))
        ax.set_aspect("equal")
        if image is None:
            ax.autoscale()
            ax.invert_yaxis()
        return ax
