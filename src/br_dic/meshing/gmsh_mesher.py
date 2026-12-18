"""Unstructured meshing of image-based geometries with gmsh.

2D: marching-squares polygons -> plane surfaces (with holes) -> tri3 or quad4.
3D: marching-cubes triangulation -> discrete surface, classified and
reparametrised by gmsh -> volume(s) -> tet4 (HXT multi-threaded mesher),
optionally split into hex8 (4 per tet).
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
    """Context manager giving an initialised gmsh API.

    Initialises gmsh if it is not already, and finalises it on exit only in
    that case, so sessions can be nested and a session opened by the caller
    is left alone.

    Parameters
    ----------
    verbose : bool
        Print gmsh's messages to the terminal.
    threads : int
        Threads gmsh may use; 0 means all cores.

    Yields
    ------
    module
        The :mod:`gmsh` module.
    """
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
    """Convert the current gmsh model's mesh to a :class:`Mesh`.

    Only elements of dimension ``dim`` are kept (e.g. triangles/quads for
    ``dim=2``, dropping boundary lines); node coordinates are truncated to
    ``dim`` components; gmsh node tags are renumbered from 0 and unused nodes
    removed.

    Raises
    ------
    ValueError
        If the model contains higher-order or otherwise unsupported elements.
    """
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
    """Read a gmsh ``.msh`` file as a :class:`Mesh`.

    Parameters
    ----------
    path : str or Path
    ndim : int, optional
        Dimension of the elements to keep; default the model's dimension.
    """
    with gmsh_session():
        gmsh.open(str(path))
        dim = ndim or gmsh.model.getDimension()
        return mesh_from_gmsh_model(dim)


def _finish(dim, save, gui, optimize=True):
    """Generate the mesh of the current gmsh model and return it as a :class:`Mesh`.

    In 3D the tetrahedra are then optimised with Netgen (if ``optimize``).
    ``save``: path to also write the gmsh mesh to. ``gui``: open the gmsh
    window (blocks until it is closed).
    """
    gmsh.model.mesh.generate(dim)
    if optimize and dim == 3:
        gmsh.model.mesh.optimize("Netgen")
    if save:
        gmsh.write(str(save))
    if gui:
        gmsh.fltk.run()
    return mesh_from_gmsh_model(dim)


def _save_or_show(mesh: Mesh, save, gui, verbose=False) -> None:
    """Load ``mesh`` into a new gmsh model (one discrete entity), then write it to
    ``save`` and/or open it in the gmsh window, as :func:`_finish` does for a
    gmsh-generated mesh."""
    if not (save or gui):
        return
    with gmsh_session(verbose):
        gmsh.model.add("mesh")
        e = gmsh.model.addDiscreteEntity(mesh.ndim)
        xyz = np.zeros((mesh.n_nodes, 3))
        xyz[:, : mesh.ndim] = mesh.nodes
        gmsh.model.mesh.addNodes(mesh.ndim, e, np.arange(1, mesh.n_nodes + 1), xyz.ravel())
        for name, conn in mesh.cells.items():
            gmsh.model.mesh.addElementsByType(e, ELEMENTS[name].gmsh_id, [], (conn + 1).ravel())
        if save:
            gmsh.write(str(save))
        if gui:
            gmsh.fltk.run()


# -------------------------------------------------------------------------- 2D


def mesh_polygons_2d(
    regions,
    element_size: float,
    quads: bool = False,
    save: str | Path | None = None,
    gui: bool = False,
    verbose: bool = False,
) -> Mesh:
    """Mesh 2D polygonal regions (with holes) with gmsh.

    Parameters
    ----------
    regions : list of (ndarray, list of ndarray)
        ``[(outer, [holes...]), ...]``, polygons ``(n, 2)`` in ``(x, y)``
        pixels, as returned by :func:`nest_polygons`. Each region becomes one
        plane surface; regions are meshed independently (no shared nodes).
    element_size : float
        Target (and maximum) element edge length in pixels.
    quads : bool
        Produce quad4 elements (triangles recombined by gmsh) instead of tri3.
        A few triangles may remain where recombination fails.
    save : str or Path, optional
        Also write the gmsh mesh to this file (e.g. ``.msh``).
    gui : bool
        Open the gmsh window to inspect the result (blocks until closed).
    verbose : bool
        Print gmsh's messages.

    Returns
    -------
    Mesh
        2D mesh whose boundary follows the polygon vertices.
    """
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
    """Mesh the material region of a 2D image: marching squares, then gmsh.

    The outlines found by :func:`contours_2d` are grouped into regions with
    holes (:func:`nest_polygons`) and meshed by :func:`mesh_polygons_2d`.

    Parameters
    ----------
    image : array or Image
        Boolean mask (e.g. from :func:`segment`) or grey image.
    element_size : float
        Target element edge length in pixels.
    level : float, optional
        Contour level for a grey image; default Otsu's threshold.
    sigma : float
        Gaussian blur (pixels) before contouring, to smooth the outline.
    tolerance : float, optional
        Polygon simplification tolerance in pixels; default
        ``element_size / 8``.
    quads : bool
        quad4 instead of tri3 elements.
    **kw
        Passed to :func:`mesh_polygons_2d` (``save``, ``gui``, ``verbose``).

    Returns
    -------
    Mesh

    Raises
    ------
    ValueError
        If no contour is found.
    """
    tol = element_size / 8 if tolerance is None else tolerance
    polys = contours_2d(image, level=level, sigma=sigma, tolerance=tol)
    if not polys:
        raise ValueError("no contour found: check the level / segmentation")
    return mesh_polygons_2d(nest_polygons(polys), element_size, quads=quads, **kw)


# -------------------------------------------------------------------------- 3D

# tet edge / mean hex edge after Mesh.tets_to_hexes (measured: ~3.1)
_TETS_PER_HEX_SIZE = 3.0


def _shells(surfaces):
    """Group gmsh surface tags into shells: sets of surfaces connected through
    shared boundary curves (union-find). Returns a list of tag lists."""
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
    """Joint bounding box ``[xmin, ymin, zmin, xmax, ymax, zmax]`` of gmsh surfaces."""
    b =np.array([gmsh.model.getBoundingBox(2, s) for s in surfs])
    return np.concatenate([b[:, :3].min(0), b[:, 3:].max(0)])


def drop_duplicate_faces(faces: np.ndarray) -> np.ndarray:
    """Remove triangles that appear more than once (same vertices, any order).

    gmsh's HXT rejects a shell with coincident triangles ("Found two duplicated
    facets"). Decimation can leave them in two ways: a fold, where two layers of
    the surface collapse onto each other (each edge then also has a neighbour on
    both sides, and all copies must go for the surface to stay closed), or a
    spurious copy of a real face (one copy must stay). Each group of copies keeps
    one copy if its edges have at most one other face, none otherwise.

    Parameters
    ----------
    faces : ndarray, shape (m, 3)
        Triangle vertex indices.

    Returns
    -------
    ndarray, shape (k, 3)
        The faces kept, in their original order and orientation (the input
        itself if there is no duplicate).
    """
    faces = np.asarray(faces, np.int64)
    if len(faces) == 0:
        return faces
    key = np.sort(faces, axis=1)
    _, first, inv, counts = np.unique(key, axis=0, return_index=True, return_inverse=True,
                                      return_counts=True)
    inv = inv.ravel()
    if counts.max() == 1:
        return faces
    edges = np.sort(key[:, [[0, 1], [1, 2], [0, 2]]], axis=2).reshape(-1, 2)  # 3 per face
    _, e_inv, e_counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    per_face = e_counts[e_inv.ravel()].reshape(-1, 3)  # faces on each edge of each face
    keep = counts[inv] == 1
    for g in np.flatnonzero(counts > 1):
        f = first[g]
        others = per_face[f] - counts[g]  # faces on the edges besides this group
        keep[f] = others.max() <= 1
    return faces[keep]


def surface_self_intersections(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Pairs of triangles ``(m, 2)`` that intersect without sharing a vertex.

    gmsh's HXT fails on such a surface ("A segment and a facet intersect") and
    can even crash the process. ~1 s for 20k triangles.

    Parameters
    ----------
    verts : ndarray, shape (n, 3)
    faces : ndarray, shape (m, 3)

    Returns
    -------
    ndarray of int64, shape (k, 2)
        Unique face-index pairs ``(i, j)`` with ``i < j``; empty if the
        surface does not intersect itself. Neighbouring triangles (sharing a
        vertex) are not reported.
    """
    import pyvista as pv
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonTransforms import vtkTransform
    from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter

    faces = np.asarray(faces, np.int64)
    s = pv.PolyData(np.asarray(verts, float), np.hstack([np.full((len(faces), 1), 3), faces]))
    c = vtkCollisionDetectionFilter()
    c.SetInputData(0, s)
    c.SetInputData(1, s)
    c.SetTransform(0, vtkTransform())
    c.SetTransform(1, vtkTransform())
    c.SetCollisionModeToAllContacts()
    c.SetBoxTolerance(0.0)
    c.SetCellTolerance(0.0)
    c.SetNumberOfCellsPerNode(2)
    c.Update()
    a = vtk_to_numpy(c.GetContactCells(0)).astype(np.int64)
    b = vtk_to_numpy(c.GetContactCells(1)).astype(np.int64)
    if len(a) == 0:
        return np.empty((0, 2), np.int64)
    fa, fb = faces[a], faces[b]
    share = (fa[:, :, None] == fb[:, None, :]).any(axis=(1, 2))
    return np.unique(np.sort(np.c_[a, b][~share], axis=1), axis=0)


def clean_surface(verts: np.ndarray, faces: np.ndarray, element_size: float,
                  smooth_iter: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Make a marching-cubes surface gmsh-friendly (VTK filters via pyvista).

    Merges near-duplicate points, Taubin-smooths the voxel staircase, decimates
    to triangles with edges of about ``element_size`` (topology preserved) and
    removes degenerate faces, which otherwise stall gmsh.

    Parameters
    ----------
    verts : ndarray, shape (n, 3)
    faces : ndarray, shape (m, 3)
    element_size : float
        Target triangle edge length. Decimation removes at most 95 % of the
        triangles, keeps at least ~200, and is skipped if it would remove
        less than 5 %.
    smooth_iter : int
        Taubin smoothing iterations (0 disables smoothing).

    Returns
    -------
    verts : ndarray, shape (n', 3)
    faces : ndarray, shape (m', 3)
        The cleaned triangle surface. Duplicate faces are also removed
        (:func:`drop_duplicate_faces`); self-intersections are not checked
        here (see :func:`surface_self_intersections`).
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
    F = drop_duplicate_faces(F[area > 1e-6 * edge**2])
    return np.asarray(P, float), F


def _nest_boxes(boxes: list[np.ndarray]) -> dict[int, list[int]]:
    """Decide which closed shells are outer boundaries and which are cavities.

    Shell ``i`` is taken to be inside shell ``j`` when its bounding box
    ``[xmin, ymin, zmin, xmax, ymax, zmax]`` fits in ``j``'s. As in
    :func:`nest_polygons`, an even nesting depth means an outer boundary and
    an odd depth a cavity of its enclosing outer shell. This is a box test,
    so a shell whose box fits in another's without being inside it (e.g. two
    interlocking parts) is misclassified.

    Returns
    -------
    dict
        ``{outer shell index: [cavity shell indices]}``.
    """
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
    the given surface triangles (no reparametrisation).

    The triangles are split into shells (connected components through shared
    vertices), each loaded into gmsh as a discrete surface; shells are nested
    into volumes with cavities (:func:`_nest_boxes`), and the interior is
    filled with HXT. Arguments as in :func:`mesh_surface_3d`.
    """
    import scipy.sparse as sps
    from scipy.sparse.csgraph import connected_components

    faces = drop_duplicate_faces(faces)  # also when the surface was not cleaned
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
    hexes: bool = False,
    save: str | Path | None = None,
    gui: bool = False,
    verbose: bool = False,
) -> Mesh:
    """Tetrahedral (or hexahedral) mesh of the volume(s) enclosed by a triangulated surface.

    The surface is cleaned and decimated to ``element_size`` (:func:`clean_surface`)
    and checked for self-intersections. By default that surface mesh is kept
    and only the interior is tetrahedralised, which is robust for any closed
    manifold surface. ``remesh_surface=True`` lets gmsh split the surface into
    patches at sharp edges (``angle``), reparametrise and remesh them instead
    (smoother size grading, but it can fail on small, smooth, closed shells).
    Nested shells become cavities. With ``hexes=True`` each tetrahedron is
    then split into 4 hexahedra (:meth:`Mesh.tets_to_hexes`): an all-hex8
    mesh with the same boundary, the 3D counterpart of ``quads=True`` in
    :func:`mesh_polygons_2d`.

    Parameters
    ----------
    verts : ndarray, shape (n, 3)
        Vertex positions ``(x, y, z)`` in voxels (e.g. from :func:`surface_3d`).
    faces : ndarray, shape (m, 3)
        Triangles; the surface must be closed.
    element_size : float
        Target (maximum) tetrahedron edge length in voxels.
    angle : float
        Only with ``remesh_surface=True``: dihedral angle in degrees above
        which an edge is treated as a sharp feature (patch boundary).
    clean : bool
        Run :func:`clean_surface` and the self-intersection check first. Set
        to ``False`` only for a surface that is already gmsh-ready.
    remesh_surface : bool
        Let gmsh remesh the surface (see above) instead of keeping it.
    hexes : bool
        Return hex8 instead of tet4 elements. ``element_size`` stays the
        target size of the returned elements: the tetrahedra (and the surface
        decimation) use ``3 * element_size``, since splitting divides the mean
        edge by about 3. The boundary is therefore resolved about 3 times more
        coarsely than with tetrahedra of the same ``element_size``. The hexes
        are valid but not regular (angles from the tetrahedra).
    save, gui, verbose
        As in :func:`mesh_polygons_2d` (with ``hexes``, the hex mesh is saved
        and shown).

    Returns
    -------
    Mesh
        3D mesh of tet4 elements, or hex8 with ``hexes=True``.

    Raises
    ------
    ValueError
        If the cleaned surface intersects itself (features thinner than about
        the surface element size); the message lists where, and alternatives.
    """
    if hexes:
        try:
            tets = mesh_surface_3d(verts, faces, _TETS_PER_HEX_SIZE * element_size, angle=angle,
                                   clean=clean, remesh_surface=remesh_surface, verbose=verbose)
        except ValueError as err:
            raise ValueError(
                f"{err} With hexes=True the tetrahedra and the surface use "
                f"{_TETS_PER_HEX_SIZE:g} * element_size = {_TETS_PER_HEX_SIZE * element_size:g} "
                "voxels (each tet is then split into 4 hexes): try a smaller element_size, "
                "or hexes=False."
            ) from None
        mesh = tets.tets_to_hexes()
        _save_or_show(mesh, save, gui, verbose)
        return mesh
    if clean:
        verts, faces = clean_surface(verts, faces, element_size)
        bad = surface_self_intersections(verts, faces)
        if len(bad):
            c = np.asarray(verts)[faces[bad[:, 0]]].mean(axis=1)
            where = ", ".join(f"({x:.0f}, {y:.0f}, {z:.0f})" for x, y, z in c[:3])
            raise ValueError(
                f"the simplified surface intersects itself at {len(bad)} place(s), e.g. near (x, y, z) "
                f"{where}: features thinner than ~{element_size:g} voxels, the size the surface was "
                "simplified to (thin walls/ligaments, pores at the "
                "border) do not survive simplification. Use a regular mesh restricted to the mask "
                "instead: meshing.structured_mesh(None, element_size, mask=mask), or try a larger "
                "sigma / element_size, or clean the mask (binary opening/closing)."
            )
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
    hexes: bool = False,
    **kw,
) -> Mesh:
    """Mesh the material region of a 3D volume: marching cubes, then gmsh tetrahedra
    (optionally split into hexahedra).

    The boundary surface from :func:`surface_3d` is passed to
    :func:`mesh_surface_3d`. For porous or thin-walled samples, mesh a
    smooth :func:`envelope` of the mask instead of the mask itself, or use
    :func:`structured_mesh` with ``mask=``.

    Parameters
    ----------
    volume : array or Image
        Boolean mask (e.g. from :func:`segment`) or grey volume ``[z, y, x]``.
    element_size : float
        Target element edge length in voxels.
    level : float, optional
        Iso-level for a grey volume; default Otsu's threshold.
    sigma : float
        Gaussian blur (voxels) before marching cubes.
    step_size : int, optional
        Marching-cubes stride in voxels; default 1. The surface is decimated
        to ``element_size`` afterwards anyway, so a larger stride only saves
        time.
    angle : float
        See :func:`mesh_surface_3d` (only used with ``remesh_surface=True``).
    hexes : bool
        hex8 instead of tet4 elements (see :func:`mesh_surface_3d`).
    **kw
        Passed to :func:`mesh_surface_3d` (``clean``, ``remesh_surface``,
        ``save``, ``gui``, ``verbose``).

    Returns
    -------
    Mesh
        3D mesh of tet4 elements, or hex8 with ``hexes=True``.
    """
    step = step_size or 1
    verts, faces = surface_3d(volume, level=level, sigma=sigma, step_size=step)
    return mesh_surface_3d(verts, faces, element_size, angle=angle, hexes=hexes, **kw)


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
