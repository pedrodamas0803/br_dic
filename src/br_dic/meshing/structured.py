"""Regular (structured) meshes of a rectangular ROI, built directly with NumPy."""

from __future__ import annotations

import numpy as np

from .elements import HEX_TO_TETS
from .mesh import Mesh


def _fill_fraction(mask: np.ndarray, corners: np.ndarray, h: np.ndarray, samples: int = 4) -> np.ndarray:
    """Approximate fraction of each box covered by ``mask``.

    Each box ``corner + [0, h]`` (coordinates ``(x, y[, z])``) is sampled on
    a regular ``samples^dim`` grid, each sample reads the nearest mask pixel
    (clamped to the image), and the fraction of ``True`` samples is returned,
    shape (n_boxes,).
    """
    dim = corners.shape[1]
    t = (np.arange(samples) + 0.5) / samples
    offs = np.stack(np.meshgrid(*[t] * dim, indexing="ij"), -1).reshape(-1, dim) * h
    pts = corners[:, None, :] + offs[None]  # (n_elements, samples**dim, dim), (x, y[, z])
    shape_xyz = np.array(mask.shape[::-1])
    ijk = np.clip(np.rint(pts).astype(np.int64), 0, shape_xyz - 1)
    return mask[tuple(ijk[..., a] for a in range(dim - 1, -1, -1))].mean(axis=1)


def _signed_distance(mask: np.ndarray, step: int):
    """Signed distance to the mask boundary (positive inside, in pixels) and its
    gradient, as callables of ``(n, dim)`` points ``(x, y[, z])``.

    Computed on the mask subsampled by ``step`` (to bound memory for large
    volumes), lightly smoothed against the staircase, and interpolated
    (trilinear). The image border is not a boundary (edge padding), so a mask
    touching it is not pulled inwards there.
    """
    from scipy import ndimage as ndi

    pad = 2
    m = np.pad(mask[(slice(None, None, step),) * mask.ndim], pad, mode="edge")
    sd = (ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)) * step
    sd = ndi.gaussian_filter(sd, 1.0)
    grads = [g / step for g in np.gradient(sd)]  # per array axis (z, y, x order)

    def at(field, pts):
        idx = pts[:, ::-1].T / step + pad  # (x, y, z) pixels -> array index
        return ndi.map_coordinates(field, idx, order=1, mode="nearest")

    def dist(pts):
        return at(sd, pts)

    def grad(pts):
        return np.stack([at(g, pts) for g in grads[::-1]], axis=1)  # (x, y[, z])

    return dist, grad


def _relative_min_jacobians(mesh: Mesh, h: float) -> np.ndarray:
    """Smallest Jacobian determinant of each cell (at the corners of quads/hexes,
    constant for simplices), divided by its value for an undeformed cell of a
    regular grid of size ``h``; cells in :attr:`Mesh.cells` order."""
    from .elements import _HEX_SIGNS, _QUAD_SIGNS, ELEMENTS

    out = []
    for name, conn in mesh.cells.items():
        et = ELEMENTS[name]
        if name in ("quad4", "hex8"):
            xi, ref = (_QUAD_SIGNS if name == "quad4" else _HEX_SIGNS), (h / 2) ** et.dim
        else:  # tri3 / tet4 from a split square / cube: J = h^dim (half square, Kuhn tet)
            xi, ref = et.centroid[None], h**et.dim
        J = np.einsum("pnk,enj->epjk", et.dshape(xi), mesh.nodes[conn])
        out.append(np.linalg.det(J).min(axis=1) / ref)
    return np.concatenate(out)


def conform_to_mask(mesh: Mesh, mask, roi, h: float, iterations: int = 5,
                    min_jacobian: float = 0.1, smooth: int = 10) -> Mesh:
    """Move the boundary nodes of a mask-restricted structured mesh onto the
    mask's boundary, so the staircase follows the material surface.

    Nodes on the material boundary are projected (Newton steps on a signed
    distance field) onto the surface, by at most one element size; nodes on
    the ROI box faces only slide within their face. The other nodes are then
    smoothed (Laplacian) so the cells behind the surface share the
    deformation. Where a cell is still inverted or flattened (corner Jacobian
    below ``min_jacobian`` times that of the undeformed cell), the moves of
    its surface nodes are halved, repeatedly, and finally cancelled.

    Parameters
    ----------
    mesh : Mesh
        Mesh from :func:`structured_mesh` with ``mask``.
    mask : array of bool
        The same mask, ``[y, x]`` / ``[z, y, x]``.
    roi : array, shape (dim, 2)
        The box the structured mesh spans.
    h : float
        Its grid spacing (mean over the axes).
    iterations : int
        Projection (Newton) iterations.
    min_jacobian : float
        Quality limit, see above.
    smooth : int
        Smoothing iterations (0: only the surface nodes move).

    Returns
    -------
    Mesh
        Same nodes (moved) and connectivity.
    """
    X0 = mesh.nodes
    roi = np.asarray(roi, float)
    eps = 1e-6 * h
    on_lo = np.abs(X0 - roi[:, 0]) < eps  # (n, dim)
    on_hi = np.abs(X0 - roi[:, 1]) < eps
    # nodes of the boundary facets that do not lie in one face of the box
    move = np.zeros(mesh.n_nodes, bool)
    for f in mesh.boundary_facets():
        f = np.asarray(f, np.int64)
        if not (on_lo[f].all(axis=0).any() or on_hi[f].all(axis=0).any()):
            move[f] = True
    idx = np.flatnonzero(move)
    if len(idx) == 0:
        return mesh.copy()

    dist, grad = _signed_distance(np.asarray(mask, bool), step=max(1, int(h // 8)))
    free = ~(on_lo | on_hi)[idx]  # components a node may move along
    x = X0[idx].copy()
    for _ in range(iterations):
        g = grad(x) * free
        g2 = np.maximum((g * g).sum(axis=1), 0.25)  # |grad| ~ 1; guard flat spots
        x -= (dist(x) / g2)[:, None] * g
    d = x - X0[idx]
    n = np.linalg.norm(d, axis=1, keepdims=True)
    d *= np.minimum(1.0, h / np.maximum(n, 1e-12))

    # Laplacian smoothing of the other nodes (box-face ones within their face), so the
    # cells behind the surface share the deformation; a no-op on an undeformed grid
    import scipy.sparse as sp

    from .elements import ELEMENTS

    e = np.vstack([c[:, list(pair)] for k, c in mesh.cells.items() for pair in ELEMENTS[k].edges])
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(mesh.n_nodes,) * 2).tocsr()
    A.data[:] = 1.0  # edges shared by several cells count once
    A = sp.diags(1.0 / np.maximum(A.sum(axis=1).A1, 1)) @ A
    rest = np.flatnonzero(~move)
    rest_free = ~(on_lo | on_hi)[rest]

    def place(scale):
        nodes = X0.copy()
        nodes[idx] += scale[:, None] * d
        for _ in range(smooth):
            nodes[rest] += ((A[rest] @ nodes) - nodes[rest]) * rest_free
        return nodes

    conn = list(mesh.cells.values())
    pos = -np.ones(mesh.n_nodes, np.int64)
    pos[idx] = np.arange(len(idx))
    scale = np.ones(len(idx))
    for attempt in range(16):
        out = Mesh(place(scale), mesh.cells)
        bad = _relative_min_jacobians(out, h) < min_jacobian
        if not bad.any():
            return out
        bad_cells = np.split(bad, np.cumsum([len(c) for c in conn])[:-1])
        p = pos[np.concatenate([c[b].ravel() for c, b in zip(conn, bad_cells)])]
        p = p[p >= 0]
        # halve the moves of the bad cells' surface nodes; after 6 halvings, cancel them
        scale[p] = 0.0 if attempt >= 6 else 0.5 * scale[p]
    return out  # only reached if undeformed cells are below min_jacobian


def structured_mesh(roi, element_size: float, element: str | None = None, mask=None,
                    fill: float = 0.5, conform: bool = False) -> Mesh:
    """Regular mesh of a box, optionally restricted to a mask.

    Parameters
    ----------
    roi : sequence of (lo, hi), or None
        Box ``((xmin, xmax), (ymin, ymax)[, (zmin, zmax)])`` in pixels; the
        nodes span it exactly. ``None`` (with ``mask``) uses the whole image,
        from the first to the last pixel centre.
    element_size : float
        Target element edge length in pixels. The number of elements per
        axis is ``round(length / element_size)`` (at least 1), so the actual
        size is adjusted to fit the box and may differ slightly per axis.
    element : {"quad4", "tri3", "hex8", "tet4"}, optional
        Element type; default ``quad4`` in 2D and ``hex8`` in 3D. ``tri3``
        splits each quad into 2 triangles, ``tet4`` each hex into 6
        tetrahedra.
    mask : array of bool, optional
        Image / volume (``[y, x]`` / ``[z, y, x]``, e.g. from
        :func:`segment`): keep only the elements with at least ``fill`` of their
        area/volume in the mask, then drop unused nodes. A robust alternative
        to the gmsh meshers for complex (e.g. porous) geometries, at the cost
        of a staircase boundary.
    fill : float
        Minimum covered fraction (0-1) for an element to be kept with
        ``mask``, estimated on a 4-per-direction sample grid.
    conform : bool
        With ``mask``: move the boundary nodes onto the mask's boundary
        (:func:`conform_to_mask`), so the mesh follows the material surface
        instead of a staircase while keeping the regular element size.

    Returns
    -------
    Mesh

    Raises
    ------
    ValueError
        If ``mask`` and ``roi`` dimensions differ, no element passes the
        ``fill`` test, or ``element`` does not exist in that dimension.
    """
    if mask is not None:
        mask = np.asarray(mask, bool)
        if roi is None:
            roi = [(0.0, s - 1.0) for s in mask.shape[::-1]]
    roi = np.asarray(roi, float)
    dim = len(roi)
    element = element or ("quad4" if dim == 2 else "hex8")
    n = [max(1, int(round((hi - lo) / element_size))) for lo, hi in roi]
    axes = [np.linspace(lo, hi, k + 1) for (lo, hi), k in zip(roi, n)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, dim)
    shape = tuple(k + 1 for k in n)

    def idx(*ijk):
        return np.ravel_multi_index(ijk, shape)

    c = [a.ravel() for a in np.meshgrid(*[np.arange(k) for k in n], indexing="ij")]
    if mask is not None:
        if mask.ndim != dim:
            raise ValueError(f"mask is {mask.ndim}D but roi is {dim}D")
        h = (roi[:, 1] - roi[:, 0]) / np.array(n)
        corners = nodes[idx(*c)]
        keep = _fill_fraction(mask, corners, h) >= fill
        if not keep.any():
            raise ValueError("no element has enough material: check the mask / lower fill")
        c = [a[keep] for a in c]

    def done(cells):
        m = Mesh(nodes, cells)
        if mask is None:
            return m
        m = m.remove_unused_nodes()
        if conform:
            m = conform_to_mask(m, mask, roi, float(np.mean(h)))
        return m

    if dim == 2:
        i, j = c
        quad = np.stack([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)], 1)
        if element == "quad4":
            return done({"quad4": quad})
        if element == "tri3":
            return done({"tri3": np.vstack([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])})
    else:
        i, j, k = c
        hexa = np.stack(
            [idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
             idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)],
            1,
        )  # fmt: skip
        if element == "hex8":
            return done({"hex8": hexa})
        if element == "tet4":
            return done({"tet4": hexa[:, HEX_TO_TETS].reshape(-1, 4)})
    raise ValueError(f"element {element!r} not available in {dim}D")
