"""Linear finite-element library: shape functions, quadrature and pixel sampling.

Node orderings follow gmsh (and coincide with VTK for these linear elements).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import permutations

import numpy as np

# ------------------------------------------------------------------ simplices


def _simplex_N(xi):
    """Linear simplex (tri3 / tet4) shape functions at reference points ``xi``
    (p, dim): ``N = [1 - sum(xi), xi_1, ..., xi_dim]``, shape (p, dim + 1)."""
    return np.column_stack([1.0 - xi.sum(axis=1), xi])


def _simplex_dN(dim):
    """Return ``f(xi) -> (p, dim + 1, dim)``, the (constant) reference
    gradients of the linear simplex shape functions, repeated at each point."""
    d =np.vstack([-np.ones(dim), np.eye(dim)])

    def f(xi):
        return np.broadcast_to(d, (len(xi), dim + 1, dim)).copy()

    return f


# ---------------------------------------------------------------- tensor box

_QUAD_SIGNS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
_HEX_SIGNS = np.array(
    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
     [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float
)  # fmt: skip


def _box_N(signs):
    """Return the (bi/tri)linear shape functions of a quad4 / hex8 on
    ``[-1, 1]^dim``: ``f(xi) -> (p, n)`` with
    ``N_a = prod_d (1 + xi_d s_ad) / 2^dim``, ``s_a`` the corner signs of node ``a``."""

    def f(xi):
        return np.prod(1.0 + xi[:, None, :] * signs[None], axis=2) / len(signs)

    return f


def _box_dN(signs):
    """Return the reference gradients of :func:`_box_N`:
    ``f(xi) -> (p, n, dim)`` with ``[p, a, d] = dN_a / dxi_d``."""
    dim = signs.shape[1]

    def f(xi):
        fac = 1.0 + xi[:, None, :] * signs[None]  # (p, n, d)
        out = np.empty_like(fac)
        for d in range(dim):
            others = np.prod(np.delete(fac, d, axis=2), axis=2)
            out[:, :, d] = signs[None, :, d] * others
        return out / len(signs)

    return f


# ----------------------------------------------------------------- sampling


@cache
def _tri_samples(n: int):
    """Regular sampling of the reference triangle for pixel-wise integration.

    The triangle is split into ``n^2`` equal sub-triangles and their centroids
    are returned, each with weight ``0.5 / n^2`` (the weights sum to the
    reference area 1/2). Returns ``(points (n^2, 2), weights (n^2,))``.
    """
    pts = []
    for i in range(n):
        for j in range(n - i):
            pts.append(((i + 1 / 3) / n, (j + 1 / 3) / n))
            if i + j < n - 1:
                pts.append(((i + 2 / 3) / n, (j + 2 / 3) / n))
    pts = np.array(pts)
    return pts, np.full(len(pts), 0.5 / len(pts))


@cache
def _tet_samples(n: int):
    """Regular sampling of the reference tetrahedron for pixel-wise integration.

    Centres of an ``n^3`` cell grid over the unit cube, kept if inside the
    tetrahedron (``x + y + z < 1``); the centroid alone if none is. Equal
    weights summing to the reference volume 1/6. Returns ``(points, weights)``.
    """
    c =(np.arange(n) + 0.5) / n
    g = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
    g = g[g.sum(axis=1) < 1.0]
    if len(g) == 0:
        g = np.full((1, 3), 0.25)
    return g, np.full(len(g), (1 / 6) / len(g))


@cache
def _box_samples(n: int, dim: int):
    """Regular sampling of the reference square/cube ``[-1, 1]^dim``: centres
    of an ``n^dim`` grid of equal cells, with equal weights summing to the
    reference measure ``2^dim``. Returns ``(points, weights)``."""
    c =-1.0 + (2 * np.arange(n) + 1.0) / n
    g = np.stack(np.meshgrid(*([c] * dim), indexing="ij"), -1).reshape(-1, dim)
    return g, np.full(len(g), 2.0**dim / len(g))


def _box_gauss(dim):
    """2-point-per-direction Gauss-Legendre rule on ``[-1, 1]^dim`` (points
    ``±1/sqrt(3)``, unit weights): exact for the (bi/tri)linear stiffness
    integrands. Returns ``(points (2^dim, dim), weights (2^dim,))``."""
    a =1 / np.sqrt(3)
    g = np.stack(np.meshgrid(*([[-a, a]] * dim), indexing="ij"), -1).reshape(-1, dim)
    return g, np.ones(len(g))


# --------------------------------------------------------------- definitions


@dataclass(frozen=True)
class ElementType:
    """Description of one linear finite-element type (see :data:`ELEMENTS`).

    Attributes
    ----------
    name : str
        ``"tri3"``, ``"quad4"``, ``"tet4"`` or ``"hex8"``.
    dim : int
        Space dimension, 2 or 3.
    n_nodes : int
        Nodes per element.
    vtk_id, gmsh_id : int
        Cell type numbers in VTK and gmsh.
    shape : callable
        ``shape(xi)``: shape function values at reference points ``xi``
        (p, dim) -> (p, n_nodes).
    dshape : callable
        ``dshape(xi)``: their gradients with respect to ``xi``
        -> (p, n_nodes, dim).
    samples : callable
        ``samples(n)`` -> ``(points, weights)``: regular sub-sampling of the
        reference element with about ``n`` points per direction, used for the
        pixel-wise DIC integration. Weights sum to the reference element's
        area/volume.
    gauss : (ndarray, ndarray)
        Gauss quadrature ``(points, weights)`` for stiffness-type integrals.
    centroid : ndarray, shape (dim,)
        Reference coordinates of the element centre.
    facets : tuple of tuple of int
        Local node indices of each edge (2D) or face (3D) of the element
        boundary, consistently oriented (counter-clockwise around the element
        in 2D, outward normal in 3D, for a positively oriented element).
    edges : tuple of (int, int)
        Local node indices of each edge, for plotting and size estimates.
    """

    name: str
    dim: int
    n_nodes: int
    vtk_id: int
    gmsh_id: int
    shape: Callable[[np.ndarray], np.ndarray]  # (p, dim) -> (p, n)
    dshape: Callable[[np.ndarray], np.ndarray]  # (p, dim) -> (p, n, dim)
    samples: Callable[[int], tuple[np.ndarray, np.ndarray]]  # n subdiv -> pts, weights
    gauss: tuple[np.ndarray, np.ndarray]
    centroid: np.ndarray
    facets: tuple[tuple[int, ...], ...]
    edges: tuple[tuple[int, int], ...]


ELEMENTS: dict[str, ElementType] = {
    "tri3": ElementType(
        "tri3", 2, 3, 5, 2, _simplex_N, _simplex_dN(2), _tri_samples,
        (np.array([[1 / 3, 1 / 3]]), np.array([0.5])), np.array([1 / 3, 1 / 3]),
        ((0, 1), (1, 2), (2, 0)), ((0, 1), (1, 2), (2, 0)),
    ),
    "quad4": ElementType(
        "quad4", 2, 4, 9, 3, _box_N(_QUAD_SIGNS), _box_dN(_QUAD_SIGNS),
        lambda n: _box_samples(n, 2), _box_gauss(2), np.zeros(2),
        ((0, 1), (1, 2), (2, 3), (3, 0)), ((0, 1), (1, 2), (2, 3), (3, 0)),
    ),
    "tet4": ElementType(
        "tet4", 3, 4, 10, 4, _simplex_N, _simplex_dN(3), _tet_samples,
        (np.array([[0.25, 0.25, 0.25]]), np.array([1 / 6])), np.full(3, 0.25),
        ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)),
        ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    ),
    "hex8": ElementType(
        "hex8", 3, 8, 12, 5, _box_N(_HEX_SIGNS), _box_dN(_HEX_SIGNS),
        lambda n: _box_samples(n, 3), _box_gauss(3), np.zeros(3),
        ((0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)),
        ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)),
    ),
}  # fmt: skip

GMSH_TO_ELEMENT = {e.gmsh_id: name for name, e in ELEMENTS.items()}
VTK_TO_ELEMENT = {e.vtk_id: name for name, e in ELEMENTS.items()}

# Kuhn decomposition of a hex8 (gmsh ordering) into 6 tets sharing the 0-6 diagonal.
_HEX_BITS = {tuple(((s + 1) // 2).astype(int)): i for i, s in enumerate(_HEX_SIGNS)}
HEX_TO_TETS = np.array(
    [
        [_HEX_BITS[(0, 0, 0)]]
        + [
            _HEX_BITS[tuple(int(a in perm[: k + 1]) for a in range(3))]
            for k in range(3)
        ]
        for perm in permutations(range(3))
    ]
)

# Split of a tet4 into 4 hex8 (one per vertex), for :func:`~br_dic.meshing.mesh.tets_to_hexes`.
# Per-tet local nodes: 0-3 the vertices, 4-9 the midpoints of TET_EDGES, 10-13 the
# centroids of TET_FACES, 14 the tet centroid. The hex at vertex a of a positively
# oriented tet (a, b, c, d) (even permutation of 0123) has its xi/eta/zeta axes
# towards b/c/d, so it is positively oriented too.
TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
TET_FACES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))


def _tet_to_hexes():
    e = {frozenset(v): 4 + i for i, v in enumerate(TET_EDGES)}
    f = {frozenset(v): 10 + i for i, v in enumerate(TET_FACES)}
    out = []
    for a, b, c, d in ((0, 1, 2, 3), (1, 0, 3, 2), (2, 0, 1, 3), (3, 0, 2, 1)):
        out.append([a, e[frozenset((a, b))], f[frozenset((a, b, c))], e[frozenset((a, c))],
                    e[frozenset((a, d))], f[frozenset((a, b, d))], 14, f[frozenset((a, c, d))]])
    return np.array(out)


TET_TO_HEXES = _tet_to_hexes()  # (4, 8) indices into the 15 local nodes
