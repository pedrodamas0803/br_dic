"""Unstructured meshing of image-based geometries with gmsh.

2D: marching-squares polygons -> plane surfaces (with holes) -> tri3 or quad4.
3D: marching-cubes triangulation -> discrete surface, classified and
reparametrised by gmsh -> volume(s) -> tet4 (HXT multi-threaded mesher).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import gmsh
import numpy as np

from .contours import contours_2d, nest_polygons, segment, surface_3d
from .elements import ELEMENTS, GMSH_TO_ELEMENT
from .mesh import Mesh


@contextmanager
def gmsh_session(verbose: bool = False, threads: int = 0):
    """Initialise gmsh if needed, finalise on exit if we initialised it."""
    owner = not gmsh.isInitialized()
    if owner:
        gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", int(verbose))
    gmsh.option.setNumber("General.NumThreads", threads)  # 0 = all cores
    try:
        yield gmsh
    finally:
        if owner:
            gmsh.finalize()


def mesh_from_gmsh_model(dim: int) -> Mesh:
    """Extract the current gmsh model's ``dim``-dimensional elements as a :class:`Mesh`."""
    tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = coords.reshape(-1, 3)[:, :dim]
    index = -np.ones(int(tags.max()) + 1, np.int64)
    index[tags.astype(np.int64)] = np.arange(len(tags))
    cells: dict[str, list] = {}
    etypes, _, enodes = gmsh.model.mesh.getElements(dim)
    for t, nodes in zip(etypes, enodes):
        name = GMSH_TO_ELEMENT.get(int(t))
        if name is None:
            raise ValueError(f"unsupported gmsh element type {t} (use first-order elements)")
        cells.setdefault(name, []).append(index[nodes.astype(np.int64)].reshape(-1, ELEMENTS[name].n_nodes))
    return Mesh(coords, {k: np.vstack(v) for k, v in cells.items()}).remove_unused_nodes()


def read_msh(path: str | Path, ndim: int | None = None) -> Mesh:
    with gmsh_session():
        gmsh.open(str(path))
        dim = ndim or gmsh.model.getDimension()
        return mesh_from_gmsh_model(dim)


def _finish(dim, save, gui, optimize=True):
    gmsh.model.mesh.generate(dim)
    if optimize and dim == 3:
        gmsh.model.mesh.optimize("Netgen")
    if save:
        gmsh.write(str(save))
    if gui:
        gmsh.fltk.run()
    return mesh_from_gmsh_model(dim)


# -------------------------------------------------------------------------- 2D


def mesh_polygons_2d(
    regions,
    element_size: float,
    quads: bool = False,
    save: str | Path | None = None,
    gui: bool = False,
    verbose: bool = False,
) -> Mesh:
    """Mesh polygonal regions ``[(outer, [holes...]), ...]`` (as from :func:`nest_polygons`)."""
    with gmsh_session(verbose):
        gmsh.model.add("image2d")
        geo = gmsh.model.geo
        surfaces = []
        for outer, holes in regions:
            loops = []
            for poly in [outer, *holes]:
                pts = [geo.addPoint(x, y, 0.0, element_size) for x, y in poly]
                lines = [geo.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
                loops.append(geo.addCurveLoop(lines))
            surfaces.append(geo.addPlaneSurface(loops))
        geo.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", element_size)
        gmsh.option.setNumber("Mesh.Algorithm", 8 if quads else 6)
        if quads:
            gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
            for s in surfaces:
                gmsh.model.mesh.setRecombine(2, s)
        return _finish(2, save, gui)


def mesh_image_2d(
    image,
    element_size: float,
    level: float | None = None,
    sigma: float = 1.0,
    tolerance: float | None = None,
    quads: bool = False,
    **kw,
) -> Mesh:
    """Image/mask -> marching squares -> gmsh 2D mesh.

    ``image`` is a boolean mask (e.g. from :func:`segment`) or a grey image
    contoured at ``level`` (Otsu if None). ``tolerance`` defaults to
    ``element_size / 8`` for polygon simplification.
    """
    tol = element_size / 8 if tolerance is None else tolerance
    polys = contours_2d(image, level=level, sigma=sigma, tolerance=tol)
    if not polys:
        raise ValueError("no contour found: check the level / segmentation")
    return mesh_polygons_2d(nest_polygons(polys), element_size, quads=quads, **kw)


# -------------------------------------------------------------------------- 3D


def _shells(surfaces):
    """Group gmsh surfaces into closed shells (connected through shared curves)."""
    parent = {s: s for s in surfaces}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    owner = {}
    for s in surfaces:
        for _, c in gmsh.model.getBoundary([(2, s)], combined=False, oriented=False):
            c = abs(c)
            if c in owner:
                parent[find(s)] = find(owner[c])
            else:
                owner[c] = s
    groups: dict[int, list[int]] = {}
    for s in surfaces:
        groups.setdefault(find(s), []).append(s)
    return list(groups.values())


def _bbox(surfs):
    b = np.array([gmsh.model.getBoundingBox(2, s) for s in surfs])
    return np.concatenate([b[:, :3].min(0), b[:, 3:].max(0)])


def clean_surface(verts: np.ndarray, faces: np.ndarray, element_size: float,
                  smooth_iter: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Make a marching-cubes surface gmsh-friendly (VTK filters via pyvista).

    Merges near-duplicate points, Taubin-smooths the voxel staircase, decimates
    to triangles with edges of about ``element_size`` (topology preserved) and
    removes degenerate faces, which otherwise stall gmsh.
    """
    import pyvista as pv

    def tri_only(s):  # drop lines/vertices left by clean(), keep polygons as triangles
        return pv.PolyData(s.points, faces=s.faces).triangulate().clean()

    surf = pv.PolyData(np.asarray(verts, float), np.hstack([np.full((len(faces), 1), 3), faces]))
    surf = tri_only(surf.clean(tolerance=1e-3, absolute=True))
    if smooth_iter:
        surf = tri_only(surf.smooth_taubin(n_iter=smooth_iter, pass_band=0.1))
    edge = element_size
    target = max(surf.area / (np.sqrt(3) / 4 * edge**2), 200)
    reduction = 1.0 - target / surf.n_cells
    if reduction > 0.05:
        surf = surf.decimate_pro(min(reduction, 0.95), preserve_topology=True, splitting=False)
    surf = tri_only(surf.clean(tolerance=1e-3, absolute=True))
    F = surf.regular_faces
    P = surf.points
    area = 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    F = F[area > 1e-6 * edge**2]
    return np.asarray(P, float), F.astype(np.int64)


def _nest_boxes(boxes: list[np.ndarray]) -> dict[int, list[int]]:
    """``{outer shell: [cavity shells]}`` from bounding-box containment parity."""
    order = np.argsort([-np.prod(b[3:] - b[:3]) for b in boxes])
    depth: dict[int, int] = {}
    outers: dict[int, list[int]] = {}
    for i in order:
        containers = [j for j in depth if np.all(boxes[j][:3] <= boxes[i][:3] + 1e-9)
                      and np.all(boxes[i][3:] <= boxes[j][3:] + 1e-9)]
        depth[i] = len(containers)
        if depth[i] % 2 == 0:
            outers[i] = []
        else:
            parents = [j for j in containers if depth[j] == depth[i] - 1 and j in outers]
            if parents:
                outers[parents[0]].append(i)
    return outers


def _mesh_discrete_volume(verts, faces, element_size, save, gui, verbose) -> Mesh:
    """Tetrahedralise the volumes bounded by closed triangulated shells, keeping
    the given surface triangles (no reparametrisation)."""
    import scipy.sparse as sps
    from scipy.sparse.csgraph import connected_components

    faces = np.asarray(faces, np.int64)
    # shells = connected components of the face graph (faces sharing a vertex)
    nf = len(faces)
    inc = sps.csr_matrix((np.ones(3 * nf), (np.repeat(np.arange(nf), 3), faces.ravel())))
    _, label = connected_components(inc @ inc.T, directed=False)
    shells = [faces[label == k] for k in range(label.max() + 1)]
    boxes = [np.concatenate([verts[np.unique(f)].min(0), verts[np.unique(f)].max(0)]) for f in shells]
    with gmsh_session(verbose):
        gmsh.model.add("image3d")
        tags = []
        for f in shells:
            nodes = np.unique(f)
            s = gmsh.model.addDiscreteEntity(2)
            gmsh.model.mesh.addNodes(2, s, nodes + 1, verts[nodes].ravel())
            gmsh.model.mesh.addElementsByType(s, 2, [], (f + 1).ravel())
            tags.append(s)
        geo = gmsh.model.geo
        for o, holes in _nest_boxes(boxes).items():
            geo.addVolume([geo.addSurfaceLoop([tags[k]]) for k in [o, *holes]])
        geo.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", element_size)
        gmsh.option.setNumber("Mesh.Algorithm3D", 10)  # HXT: parallel Delaunay
        return _finish(3, save, gui)


def mesh_surface_3d(
    verts: np.ndarray,
    faces: np.ndarray,
    element_size: float,
    angle: float = 40.0,
    clean: bool = True,
    remesh_surface: bool = False,
    save: str | Path | None = None,
    gui: bool = False,
    verbose: bool = False,
) -> Mesh:
    """Tetrahedral mesh of the volume(s) enclosed by a triangulated surface.

    The surface is cleaned and decimated to ``element_size`` (:func:`clean_surface`)
    and split into patches at sharp edges (``angle`` in degrees). By default that
    surface mesh is kept and only the interior is tetrahedralised, which is
    robust for any closed manifold surface. ``remesh_surface=True`` lets gmsh
    reparametrise and remesh the patches instead (smoother size grading, but it
    can fail on small, smooth, closed shells). Nested shells become cavities.
    """
    if clean:
        verts, faces = clean_surface(verts, faces, element_size)
    if not remesh_surface:
        return _mesh_discrete_volume(verts, faces, element_size, save, gui, verbose)
    with gmsh_session(verbose):
        gmsh.model.add("image3d")
        s = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2, s, np.arange(1, len(verts) + 1), np.asarray(verts, float).ravel())
        gmsh.model.mesh.addElementsByType(s, 2, [], (np.asarray(faces) + 1).ravel())
        gmsh.model.mesh.classifySurfaces(np.deg2rad(angle), True, remesh_surface, np.pi)
        gmsh.model.mesh.createGeometry()

        shells = _shells([t for _, t in gmsh.model.getEntities(2)])
        outers = _nest_boxes([_bbox(sh) for sh in shells])
        geo = gmsh.model.geo
        for o, holes in outers.items():
            loops = [geo.addSurfaceLoop(shells[k]) for k in [o, *holes]]
            geo.addVolume(loops)
        geo.synchronize()

        gmsh.option.setNumber("Mesh.MeshSizeMax", element_size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", element_size / 3)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Algorithm3D", 10)  # HXT: parallel Delaunay
        return _finish(3, save, gui)


def mesh_image_3d(
    volume,
    element_size: float,
    level: float | None = None,
    sigma: float = 1.0,
    step_size: int | None = None,
    angle: float = 40.0,
    **kw,
) -> Mesh:
    """Volume/mask -> marching cubes -> gmsh tetrahedral mesh.

    ``step_size`` (marching-cubes stride) defaults to 1; the surface is then
    decimated to the element size by :func:`clean_surface`.
    """
    step = step_size or 1
    verts, faces = surface_3d(volume, level=level, sigma=sigma, step_size=step)
    return mesh_surface_3d(verts, faces, element_size, angle=angle, **kw)


__all__ = [
    "gmsh_session",
    "mesh_from_gmsh_model",
    "read_msh",
    "mesh_polygons_2d",
    "mesh_image_2d",
    "mesh_surface_3d",
    "mesh_image_3d",
    "segment",
]
