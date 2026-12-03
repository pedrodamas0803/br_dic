"""Export to VTK (via pyvista): meshes with displacement/strain fields, images,
and ParaView time series (.pvd)."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import pyvista as pv

from ..backend import to_numpy
from ..meshing.mesh import Mesh
from .fields import cell_to_node, equivalent_strain, strain

_COMP = "xyz"


def result_to_pyvista(
    mesh: Mesh,
    U: np.ndarray | None = None,
    strain_kind: str = "small",
    nodal_strain: bool = True,
    point_data: dict | None = None,
    cell_data: dict | None = None,
) -> pv.UnstructuredGrid:
    """Mesh as a VTK grid with ``U`` (3-vector), ``U_mag``, strain components
    ``E_xx, E_yy, E_xy...`` and ``E_eq`` (cell data, and point data if
    ``nodal_strain``)."""
    grid = mesh.to_pyvista()
    d = mesh.ndim
    if U is not None:
        u = np.zeros((mesh.n_nodes, 3))
        u[:, :d] = mesh.nodal(U)
        grid.point_data["U"] = u
        grid.point_data["U_mag"] = np.linalg.norm(u, axis=1)
        for c in range(d):
            grid.point_data[f"U_{_COMP[c]}"] = u[:, c]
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
    path = Path(path).with_suffix(".vtu")
    path.parent.mkdir(parents=True, exist_ok=True)
    result_to_pyvista(mesh, U, **kw).save(str(path))
    return path


def image_to_pyvista(array, name: str = "intensity", spacing=1.0, origin=0.0) -> pv.ImageData:
    """2D/3D array (``[y, x]`` / ``[z, y, x]``) as VTK image data in pixel coordinates."""
    a = to_numpy(array)
    dims = list(a.shape[::-1]) + [1] * (3 - a.ndim)
    img = pv.ImageData(
        dimensions=dims, spacing=np.broadcast_to(spacing, 3), origin=np.broadcast_to(origin, 3)
    )
    img.point_data[name] = a.ravel(order="C")
    return img


def write_image(path: str | Path, array, name: str = "intensity") -> Path:
    path = Path(path).with_suffix(".vti")
    path.parent.mkdir(parents=True, exist_ok=True)
    image_to_pyvista(array, name).save(str(path))
    return path


def write_pvd(path: str | Path, entries: list[tuple[float, str | Path]]) -> Path:
    """ParaView collection file referencing ``(time, file)`` pairs (relative paths)."""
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
    """Write one .vtu per displacement vector and a .pvd to load them in ParaView."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    times = range(len(displacements)) if times is None else times
    entries = []
    for i, (t, U) in enumerate(zip(times, displacements)):
        entries.append((t, write_vtu(folder / f"{prefix}_{i:04d}.vtu", mesh, U, **kw)))
    return write_pvd(folder / f"{prefix}.pvd", entries)
