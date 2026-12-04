"""HDF5 storage of meshes and correlation results (h5py)."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from ..meshing.mesh import Mesh


def save_mesh(group: h5py.Group, mesh: Mesh) -> None:
    """Write a mesh into an open HDF5 group: dataset ``nodes`` and one
    dataset per element type in subgroup ``cells``."""
    group.create_dataset("nodes", data=mesh.nodes)
    cells = group.create_group("cells")
    for name, conn in mesh.cells.items():
        cells.create_dataset(name, data=conn)


def load_mesh(group: h5py.Group) -> Mesh:
    """Read a mesh written by :func:`save_mesh` from an open HDF5 group."""
    return Mesh(group["nodes"][()], {k: v[()] for k, v in group["cells"].items()})


def save_result(path: str | Path, result=None, *, mesh: Mesh | None = None, U=None,
                attrs: dict | None = None, compression: str | None = "gzip") -> Path:
    """Save a :class:`DICResult` (or a bare ``mesh`` + ``U``) to an HDF5 file.

    File layout:

    * ``/mesh/nodes``, ``/mesh/cells/<type>``: the mesh;
    * ``/U``: the DOF vector;
    * ``/history/<key>``: one array per history key, one value per iteration
      (keys taken from the first entry);
    * ``/residual/{coords, values, weights}``: final residual at the
      integration points;
    * root attributes: ``converged``, ``iterations``, ``image_shape``, plus
      ``attrs``.

    Parameters
    ----------
    path : str or Path
        Output file, overwritten if it exists.
    result : DICResult, optional
        The result to save. Without it, only the mesh and ``U`` are written.
    mesh : Mesh, optional
        Overrides ``result.mesh`` (required without ``result``).
    U : ndarray, optional
        Overrides ``result.U`` (required without ``result``).
    attrs : dict, optional
        Extra metadata stored as root attributes (e.g. load step, pixel
        size). Python ``int``/``float``/``str``, NumPy scalars and NumPy
        arrays are stored as-is; anything else (lists, dicts, ``None``...,
        possibly containing NumPy values) is stored as a JSON string.
    compression : str or None
        h5py filter for the residual datasets.

    Returns
    -------
    Path
        ``path``.
    """
    path = Path(path)
    mesh = mesh or result.mesh
    U = U if U is not None else result.U
    with h5py.File(path, "w") as f:
        save_mesh(f.create_group("mesh"), mesh)
        f.create_dataset("U", data=np.asarray(U))
        if result is not None:
            f.attrs["converged"] = bool(result.converged)
            f.attrs["iterations"] = int(result.iterations)
            if result.image_shape is not None:
                f.attrs["image_shape"] = np.asarray(result.image_shape)
            if result.history:
                h = f.create_group("history")
                for k in result.history[0]:
                    h.create_dataset(k, data=np.array([r.get(k, np.nan) for r in result.history]))
            if result.residual is not None:
                r = f.create_group("residual")
                r.create_dataset("coords", data=result.coords, compression=compression)
                r.create_dataset("values", data=result.residual, compression=compression)
                r.create_dataset("weights", data=result.weights, compression=compression)
        for k, v in (attrs or {}).items():
            if isinstance(v, (int, float, str, np.ndarray, np.generic)):
                f.attrs[k] = v
            else:
                f.attrs[k] = json.dumps(v, default=_json_default)
    return path


def _json_default(o):
    """JSON fallback for NumPy values nested in ``attrs`` (scalars, arrays)."""
    if isinstance(o, (np.generic, np.ndarray)):
        return o.tolist()
    raise TypeError(f"attribute value of type {type(o).__name__} is not JSON serialisable")


def load_result(path: str | Path) -> dict:
    """Load a file written by :func:`save_result`.

    Returns
    -------
    dict
        ``"mesh"`` (:class:`Mesh`), ``"U"`` (ndarray), ``"attrs"`` (dict of
        root attributes; JSON strings are not decoded) and, when present,
        ``"history"`` (``{key: array over iterations}``, usable with
        :func:`plot_convergence`) and ``"residual"``
        (``{"coords", "values", "weights"}``).
    """
    out: dict = {}
    with h5py.File(path, "r") as f:
        out["mesh"] = load_mesh(f["mesh"])
        out["U"] = f["U"][()]
        out["attrs"] = dict(f.attrs)
        if "history" in f:
            out["history"] = {k: v[()] for k, v in f["history"].items()}
        if "residual" in f:
            out["residual"] = {k: v[()] for k, v in f["residual"].items()}
    return out
