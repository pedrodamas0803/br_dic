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

from .elements import ELEMENTS, TET_EDGES, TET_FACES, TET_TO_HEXES, VTK_TO_ELEMENT


@dataclass
class IntegrationData:
    """Integration points of a mesh for the DIC functional (see
    :meth:`Mesh.integration_points`).

    Attributes
    ----------
    coords : ndarray, shape (n_points, ndim)
        Point positions in pixels, ``(x, y[, z])``.
    weights : ndarray, shape (n_points,)
        Area (2D) or volume (3D) each point stands for, in pixels; they sum
        to the mesh area/volume.
    phi : scipy.sparse.csr_matrix, shape (n_points, n_nodes)
        Shape-function values: maps nodal values to point values, so one
        displacement component is ``u_c(points) = phi @ U_c``.
    element : ndarray of int, shape (n_points,)
        Index of the cell containing each point, cells numbered in
        ``mesh.cells`` order (types concatenated).
    """

    coords: np.ndarray  # (np, ndim) physical coords, (x, y[, z])
    weights: np.ndarray  # (np,) area/volume weights
    phi: sp.csr_matrix  # (np, n_nodes)
    element: np.ndarray  # (np,) global element index (cells concatenated)

    @property
    def n_points(self) -> int:
        """Number of integration points."""
        return len(self.weights)

    def subset(self, mask: np.ndarray) -> IntegrationData:
        """New :class:`IntegrationData` keeping only the points selected by
        ``mask`` (boolean or index array), e.g. those inside the image."""
        return IntegrationData(
            self.coords[mask], self.weights[mask], self.phi[mask].tocsr(), self.element[mask]
        )


class Mesh:
    """Unstructured mesh of linear elements (tri3, quad4, tet4, hex8; mixed allowed).

    Nodes are in image pixel coordinates (see :mod:`br_dic.image.image`), so
    the mesh overlays the reference image directly.

    Parameters
    ----------
    nodes : array-like, shape (n_nodes, ndim)
        Node coordinates in pixels, ``(x, y[, z])`` order; ``ndim`` is 2 or 3.
    cells : dict
        ``{element name: (n_cells, n_nodes_per_cell) int array}`` of
        zero-based node indices, with gmsh/VTK node ordering. Element types
        must match the dimension (tri3/quad4 in 2D, tet4/hex8 in 3D); empty
        arrays are dropped.

    Attributes
    ----------
    nodes : ndarray, shape (n_nodes, ndim)
        float64 coordinates.
    cells : dict of str to ndarray
        int64 connectivity per element type.

    Raises
    ------
    ValueError
        If ``nodes`` is not ``(n, 2)`` / ``(n, 3)``, or an element type does
        not match the dimension.
    KeyError
        If an element name is unknown.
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
        """Space dimension, 2 or 3."""
        return self.nodes.shape[1]

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self.nodes)

    @property
    def n_dofs(self) -> int:
        """Number of degrees of freedom, ``ndim * n_nodes``."""
        return self.ndim * self.n_nodes

    @property
    def n_cells(self) -> int:
        """Total number of cells, all element types together."""
        return sum(len(c) for c in self.cells.values())

    def __repr__(self) -> str:
        cells = ", ".join(f"{k}: {len(v)}" for k, v in self.cells.items())
        return f"Mesh({self.ndim}D, {self.n_nodes} nodes, {{{cells}}})"

    def copy(self) -> Mesh:
        """Independent copy (nodes and connectivity duplicated)."""
        return Mesh(self.nodes.copy(), {k: v.copy() for k, v in self.cells.items()})

    def transformed(self, scale: float = 1.0, offset=0.0) -> Mesh:
        """New mesh with nodes ``nodes * scale + offset`` (same connectivity).

        ``offset`` is a scalar or an ``(ndim,)`` vector. Used e.g. to map the
        mesh onto a binned image. The connectivity arrays are shared with this
        mesh, not copied.
        """
        return Mesh(self.nodes * scale + offset, self.cells)

    def dofs(self, component: int, nodes=None) -> np.ndarray:
        """Global DOF indices of one displacement component.

        Parameters
        ----------
        component : int
            0 for x, 1 for y, 2 for z.
        nodes : array-like of int, optional
            Node indices; default all nodes.

        Returns
        -------
        ndarray of int
            ``component * n_nodes + nodes`` (component-blocked layout).
        """
        nodes =np.arange(self.n_nodes) if nodes is None else np.asarray(nodes)
        return component * self.n_nodes + nodes

    def nodal(self, U: np.ndarray) -> np.ndarray:
        """Convert a component-blocked DOF vector ``(n_dofs,)`` to nodal
        vectors ``(n_nodes, ndim)``, row ``a`` being the displacement of node
        ``a``. Returns a view when possible (no copy). Inverse of
        :meth:`dof_vector`."""
        return np.asarray(U).reshape(self.ndim, self.n_nodes).T

    def dof_vector(self, u_nodal: np.ndarray) -> np.ndarray:
        """Convert nodal vectors ``(n_nodes, ndim)`` to a component-blocked
        DOF vector ``(n_dofs,)`` = ``[u_x of all nodes, u_y of all nodes[, u_z]]``.
        Inverse of :meth:`nodal`."""
        return np.ascontiguousarray(np.asarray(u_nodal).T).ravel()

    def remove_unused_nodes(self) -> Mesh:
        """New mesh without the nodes that no cell references, with the
        connectivity renumbered accordingly (relative order of the kept nodes
        preserved)."""
        used = np.zeros(self.n_nodes, bool)
        for conn in self.cells.values():
            used[conn.ravel()] = True
        new = -np.ones(self.n_nodes, np.int64)
        new[used] = np.arange(used.sum())
        return Mesh(self.nodes[used], {k: new[v] for k, v in self.cells.items()})

    def tets_to_hexes(self) -> Mesh:
        """New mesh with each tet4 split into 4 hex8 (other cells kept as they are).

        Each hex joins a tet vertex to the midpoints of its 3 edges, the
        centroids of its 3 faces and the tet centroid. Added nodes are shared
        between neighbouring tets, so the mesh stays conforming, and boundary
        nodes lie on the tet faces, so the boundary and the volume are exactly
        those of the tet mesh. Hexes are positively oriented (inverted tets
        are flipped first). The mean hex edge is about a third of the tet edge.

        Returns
        -------
        Mesh
            Original nodes first (same indices), then edge midpoints, face
            centroids and tet centroids. Unchanged copy if there is no tet4.
        """
        if "tet4" not in self.cells:
            return self.copy()
        T = self.cells["tet4"].copy()
        X = self.nodes
        a, b, c, d = (X[T[:, i]] for i in range(4))
        flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
        T[flip] = T[flip][:, [0, 2, 1, 3]]
        nt, nn = len(T), self.n_nodes
        edges = np.sort(T[:, TET_EDGES], axis=2).reshape(-1, 2)
        ue, e_inv = np.unique(edges, axis=0, return_inverse=True)
        faces = np.sort(T[:, TET_FACES], axis=2).reshape(-1, 3)
        uf, f_inv = np.unique(faces, axis=0, return_inverse=True)
        local = np.hstack([  # (nt, 15) global ids of the local nodes of TET_TO_HEXES
            T,
            nn + e_inv.reshape(nt, 6),
            nn + len(ue) + f_inv.reshape(nt, 4),
            (nn + len(ue) + len(uf) + np.arange(nt))[:, None],
        ])
        nodes = np.vstack([X, X[ue].mean(axis=1), X[uf].mean(axis=1), X[T].mean(axis=1)])
        hexes = local[:, TET_TO_HEXES].reshape(-1, 8)
        cells = {k: v for k, v in self.cells.items() if k != "tet4"}
        cells["hex8"] = np.vstack([cells["hex8"], hexes]) if "hex8" in cells else hexes
        return Mesh(nodes, cells)

    # -------------------------------------------------------------- geometry
    def element_lengths(self, name: str) -> np.ndarray:
        """Diameter of each cell of type ``name``: the largest distance between
        two of its nodes (the diagonal for quads/hexes), shape (n_cells,)."""
        X = self.nodes[self.cells[name]]
        d = np.linalg.norm(X[:, :, None, :] - X[:, None, :, :], axis=-1)
        return d.reshape(len(X), -1).max(axis=1)

    def element_size(self) -> float:
        """Mean edge length over all cells, in pixels (edges shared by
        several cells are counted once per cell). A single characteristic
        element size, e.g. for default regularisation lengths."""
        lengths = []
        for name, conn in self.cells.items():
            for a, b in ELEMENTS[name].edges:
                lengths.append(np.linalg.norm(self.nodes[conn[:, a]] - self.nodes[conn[:, b]], axis=1))
        return float(np.concatenate(lengths).mean())

    def shape_gradients(self, name: str, xi: np.ndarray):
        """Shape-function gradients in physical (pixel) coordinates, for every
        cell of one type.

        Uses the isoparametric map: ``J = dx/dxi`` and
        ``dN/dx = dN/dxi . J^-1``.

        Parameters
        ----------
        name : str
            Element type (a key of :attr:`cells`).
        xi : ndarray, shape (p, ndim)
            Points in the reference element.

        Returns
        -------
        dNdx : ndarray, shape (n_cells, p, n_nodes_el, ndim)
            ``[e, p, a, j] = dN_a/dx_j`` in cell ``e`` at point ``p``.
        detJ : ndarray, shape (n_cells, p)
            Jacobian determinants (negative for inverted cells), to turn
            reference weights into physical areas/volumes.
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
        """Area (2D) or volume (3D) of each cell in pixels, shape (n_cells,),
        cells of each type concatenated in :attr:`cells` order (the order
        used by all per-cell arrays, e.g. strains)."""
        out = []
        for name in self.cells:
            xi, w = ELEMENTS[name].gauss
            _, detJ = self.shape_gradients(name, xi)
            out.append(np.abs(detJ) @ w)
        return np.concatenate(out)

    def boundary_facets(self) -> np.ndarray:
        """Facets on the mesh boundary (edges in 2D, faces in 3D).

        A facet is on the boundary if exactly one cell has it (the facets of
        all cells are compared regardless of node order). Holes and cavities
        count as boundary too.

        Returns
        -------
        ndarray
            ``(n_facets, nodes_per_facet)`` int array of node indices,
            oriented as in their cell. If facets of different sizes are mixed
            (triangles and quads in a tet + hex mesh), a 1D object array of
            index arrays instead.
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
        """Boolean mask (n_nodes,) of the nodes on a boundary facet (outer
        boundary, holes and cavities)."""
        mask = np.zeros(self.n_nodes, bool)
        for f in self.boundary_facets():
            mask[np.asarray(f, dtype=np.int64)] = True
        return mask

    # ----------------------------------------------------------- integration
    def integration_points(self, density: float = 1.0) -> IntegrationData:
        """Sample every cell regularly with about ``density`` points per pixel
        length (the pixel-wise integration rule of FE-DIC).

        Points are generated in the reference element and mapped forward, so no
        inverse isoparametric mapping is needed. Each cell gets a regular
        sub-grid (:attr:`ElementType.samples`) with
        ``n = ceil(cell diameter * density)`` points per direction, so
        ``density=1`` gives at least one point per pixel.

        Parameters
        ----------
        density : float
            Points per pixel length.

        Returns
        -------
        IntegrationData
            Point coordinates, weights (summing to the mesh area/volume),
            shape-function matrix and owning cell of every point.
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
        """Convert to a :class:`pyvista.UnstructuredGrid` (no data fields).

        2D meshes get ``z = 0``. To add displacement/strain fields, use
        :func:`br_dic.postprocessing.result_to_pyvista`.
        """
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
        """Build a mesh from a pyvista / VTK unstructured grid.

        Parameters
        ----------
        grid : pyvista.UnstructuredGrid
        ndim : int, optional
            Dimension of the mesh; default 2 if all ``z`` are 0, else 3.

        Returns
        -------
        Mesh
            Only the cells of that dimension and of a supported type are
            kept (e.g. boundary lines or faces are dropped); unused nodes
            are removed.
        """
        ndim =ndim or (2 if np.allclose(grid.points[:, 2], 0) else 3)
        cells = {}
        for vtk_id, conn in grid.cells_dict.items():
            name = VTK_TO_ELEMENT.get(int(vtk_id))
            if name and ELEMENTS[name].dim == ndim:
                cells[name] = conn
        return cls(np.asarray(grid.points)[:, :ndim], cells).remove_unused_nodes()

    def write(self, path: str | Path) -> None:
        """Save the mesh (geometry only) in any format pyvista/VTK can write,
        chosen by the extension (.vtu, .vtk, ...)."""
        self.to_pyvista().save(str(path))

    @classmethod
    def read(cls, path: str | Path, ndim: int | None = None) -> Mesh:
        """Load a mesh from a file.

        Parameters
        ----------
        path : str or Path
            A gmsh ``.msh`` file (read with gmsh), or anything pyvista can
            read (.vtu, .vtk, ...).
        ndim : int, optional
            Dimension of the cells to keep; default: detected (highest
            dimension for .msh, ``z == 0`` test otherwise).
        """
        path = Path(path)
        if path.suffix.lower() == ".msh":
            from .gmsh_mesher import read_msh

            return read_msh(path, ndim)
        import pyvista as pv

        return cls.from_pyvista(pv.read(str(path)), ndim)

    def plot(self, ax=None, image=None, U=None, scale: float = 1.0, **kw):
        """Draw the edges of a 2D mesh with matplotlib, optionally deformed and over an image.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; default the current axes.
        image : array or Image, optional
            Shown in grey underneath, in pixel coordinates, so the mesh lines
            up with it.
        U : ndarray, optional
            DOF vector; if given, nodes are drawn at ``nodes + scale * u``.
        scale : float
            Amplification of the displacement.
        **kw
            Passed to :class:`~matplotlib.collections.LineCollection`
            (default orange lines of width 0.6).

        Returns
        -------
        matplotlib.axes.Axes
            With equal aspect and the y axis pointing down, as in the image.

        Raises
        ------
        ValueError
            For a 3D mesh (use :func:`br_dic.postprocessing.plot_mesh_slices`).
        """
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
            if not ax.yaxis_inverted():  # may already be, by imshow or an earlier call
                ax.invert_yaxis()
        return ax
