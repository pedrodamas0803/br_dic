"""Regular (structured) meshes of a rectangular ROI, built directly with NumPy."""

from __future__ import annotations

import numpy as np

from .elements import HEX_TO_TETS
from .mesh import Mesh


def structured_mesh(roi, element_size: float, element: str | None = None) -> Mesh:
    """Regular mesh of a box.

    Parameters
    ----------
    roi : ``((xmin, xmax), (ymin, ymax)[, (zmin, zmax)])`` in pixels.
    element_size : target element edge length in pixels.
    element : ``quad4`` (2D default), ``tri3``, ``hex8`` (3D default) or ``tet4``.
    """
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
    if dim == 2:
        i, j = c
        quad = np.stack([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)], 1)
        if element == "quad4":
            return Mesh(nodes, {"quad4": quad})
        if element == "tri3":
            return Mesh(nodes, {"tri3": np.vstack([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])})
    else:
        i, j, k = c
        hexa = np.stack(
            [idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
             idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)],
            1,
        )  # fmt: skip
        if element == "hex8":
            return Mesh(nodes, {"hex8": hexa})
        if element == "tet4":
            return Mesh(nodes, {"tet4": hexa[:, HEX_TO_TETS].reshape(-1, 4)})
    raise ValueError(f"element {element!r} not available in {dim}D")
