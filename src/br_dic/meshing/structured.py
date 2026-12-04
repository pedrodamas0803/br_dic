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


def structured_mesh(roi, element_size: float, element: str | None = None, mask=None,
                    fill: float = 0.5) -> Mesh:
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
        return m.remove_unused_nodes() if mask is not None else m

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
