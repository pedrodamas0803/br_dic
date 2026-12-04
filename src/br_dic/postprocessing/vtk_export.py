"""Export to VTK (via pyvista): meshes with displacement/strain fields, images,
and ParaView time series (.pvd)."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import pyvista as pv

from ..backend import to_numpy
from ..meshing.mesh import Mesh
from .fields import cell_to_node, equivalent_strain, remove_rigid_body, strain

_COMP = "xyz"


def result_to_pyvista(
    mesh: Mesh,
    U: np.ndarray | None = None,
    strain_kind: str = "small",
    nodal_strain: bool = True,
    point_data: dict | None = None,
    cell_data: dict | None = None,
) -> pv.UnstructuredGrid:
    """Convert a mesh and its displacement to a pyvista grid with result fields.

    Fields added when ``U`` is given:

    * point data ``D`` (full displacement, 3-vector, ``0`` along z in 2D),
      ``D_mag`` and ``D_x``, ``D_y``[, ``D_z``];
    * point data ``U``, ``U_mag``, ``U_x``, ``U_y``[, ``U_z``]: the same with
      the best-fitting rigid body motion removed (:func:`remove_rigid_body`);
    * cell data ``E_xx``, ``E_xy``, ``E_yy``, ... (upper triangle of the
      strain tensor, tensor shear) and ``E_eq`` (von Mises equivalent), at
      the cell centres;
    * with ``nodal_strain``, the same strain names as point data too,
      averaged from the cells (:func:`cell_to_node`), for smooth colouring.

    Parameters
    ----------
    mesh : Mesh
    U : ndarray, optional
        Component-blocked DOF vector; without it only the geometry (and
        extra data) is exported.
    strain_kind : {"small", "green_lagrange", "hencky"}
        See :func:`strain`.
    nodal_strain : bool
        Also add node-averaged strains as point data.
    point_data, cell_data : dict, optional
        Extra ``{name: array}`` fields, ``(n_nodes, ...)`` and
        ``(n_cells, ...)``; they overwrite fields of the same name.

    Returns
    -------
    pyvista.UnstructuredGrid
    """
    grid = mesh.to_pyvista()
    d = mesh.ndim
    if U is not None:
        for name, V in (("D", U), ("U", remove_rigid_body(mesh, U))):
            u = np.zeros((mesh.n_nodes, 3))
            u[:, :d] = mesh.nodal(V)
            grid.point_data[name] = u
            grid.point_data[f"{name}_mag"] = np.linalg.norm(u, axis=1)
            for c in range(d):
                grid.point_data[f"{name}_{_COMP[c]}"] = u[:, c]
        eps = strain(mesh, U, strain_kind)
        comps = {f"E_{_COMP[i]}{_COMP[j]}": eps[:, i, j] for i in range(d) for j in range(i, d)}
        comps["E_eq"] = equivalent_strain(eps)
        for k, v in comps.items():
            grid.cell_data[k] = v
        if nodal_strain:
            stacked = np.column_stack(list(comps.values()))
            nodal = cell_to_node(mesh, stacked)
            for i, k in enumerate(comps):
                grid.point_data[k] = nodal[:, i]
    for k, v in (point_data or {}).items():
        grid.point_data[k] = np.asarray(v)
    for k, v in (cell_data or {}).items():
        grid.cell_data[k] = np.asarray(v)
    return grid


def write_vtu(path: str | Path, mesh: Mesh, U=None, **kw) -> Path:
    """Write the mesh and its result fields to a VTK ``.vtu`` file (for ParaView).

    The extension is forced to ``.vtu`` and parent folders are created.
    ``U`` and ``**kw`` are passed to :func:`result_to_pyvista`. Returns the
    path written.
    """
    path =Path(path).with_suffix(".vtu")
    path.parent.mkdir(parents=True, exist_ok=True)
    result_to_pyvista(mesh, U, **kw).save(str(path))
    return path


def image_to_pyvista(array, name: str = "intensity", spacing=1.0, origin=0.0) -> pv.ImageData:
    """Convert an image or volume to pyvista image data.

    With the defaults, the point at index ``[z, y, x]`` sits at ``(x, y, z)``,
    the same pixel coordinates as meshes and results, so they overlay.

    Parameters
    ----------
    array : array-like
        ``[y, x]`` or ``[z, y, x]`` (NumPy or CuPy). A 2D image is placed in
        the plane ``z = 0``.
    name : str
        Name of the point-data array holding the grey levels.
    spacing, origin : float or tuple of 3 floats
        Voxel size and position of the first voxel, in ``(x, y, z)`` order.

    Returns
    -------
    pyvista.ImageData
    """
    a = to_numpy(array)
    dims = list(a.shape[::-1]) + [1] * (3 - a.ndim)
    img = pv.ImageData(
        dimensions=dims, spacing=np.broadcast_to(spacing, 3), origin=np.broadcast_to(origin, 3)
    )
    img.point_data[name] = a.ravel(order="C")
    return img


def write_image(path: str | Path, array, name: str = "intensity") -> Path:
    """Write an image or volume to a VTK ``.vti`` file, in pixel coordinates
    so it lines up with meshes exported by :func:`write_vtu` (e.g. a 3D
    residual from :meth:`DICResult.residual_image`).

    The extension is forced to ``.vti`` and parent folders are created.
    Returns the path written.
    """
    path =Path(path).with_suffix(".vti")
    path.parent.mkdir(parents=True, exist_ok=True)
    image_to_pyvista(array, name).save(str(path))
    return path


def write_pvd(path: str | Path, entries: list[tuple[float, str | Path]]) -> Path:
    """Write a ParaView collection (``.pvd``) file, to open a series of files as one
    time-dependent dataset.

    Parameters
    ----------
    path : str or Path
        Output file; the extension is forced to ``.pvd``.
    entries : list of (float, str or Path)
        ``(time, file)`` pairs. Files are referenced by paths relative to the
        ``.pvd`` file, so they must be in its folder or a subfolder
        (``ValueError`` otherwise).

    Returns
    -------
    Path
        The path written.
    """
    path = Path(path).with_suffix(".pvd")
    lines = ['<?xml version="1.0"?>',
             '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
             "  <Collection>"]
    for t, f in entries:
        rel = Path(f).resolve().relative_to(path.parent.resolve()).as_posix()
        lines.append(f'    <DataSet timestep="{t}" group="" part="0" file={quoteattr(rel)}/>')
    lines += ["  </Collection>", "</VTKFile>"]
    path.write_text("\n".join(lines))
    return path


def export_series(folder: str | Path, mesh: Mesh, displacements, times=None, prefix="dic", **kw) -> Path:
    """Export a sequence of displacement fields on one mesh as a ParaView time series.

    Writes ``<prefix>_0000.vtu``, ``<prefix>_0001.vtu``, ... (one per
    displacement, with :func:`write_vtu`) and ``<prefix>.pvd`` referencing
    them, all in ``folder`` (created if needed). Open the ``.pvd`` in ParaView.

    Parameters
    ----------
    folder : str or Path
    mesh : Mesh
    displacements : sequence of ndarray
        DOF vectors, e.g. one per load step.
    times : sequence of float, optional
        Time value of each step; default ``0, 1, 2, ...``.
    prefix : str
        File name prefix.
    **kw
        Passed to :func:`result_to_pyvista` (``strain_kind``, ...).

    Returns
    -------
    Path
        The ``.pvd`` file.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    times = range(len(displacements)) if times is None else times
    entries = []
    for i, (t, U) in enumerate(zip(times, displacements)):
        entries.append((t, write_vtu(folder / f"{prefix}_{i:04d}.vtu", mesh, U, **kw)))
    return write_pvd(folder / f"{prefix}.pvd", entries)
