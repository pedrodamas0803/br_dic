"""HDF5 storage of meshes and correlation results (h5py)."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from ..meshing.mesh import Mesh


def save_mesh(group: h5py.Group, mesh: Mesh) -> None:
    group.create_dataset("nodes", data=mesh.nodes)
    cells = group.create_group("cells")
    for name, conn in mesh.cells.items():
        cells.create_dataset(name, data=conn)


def load_mesh(group: h5py.Group) -> Mesh:
    return Mesh(group["nodes"][()], {k: v[()] for k, v in group["cells"].items()})


def save_result(path: str | Path, result=None, *, mesh: Mesh | None = None, U=None,
                attrs: dict | None = None, compression: str | None = "gzip") -> Path:
    """Save a :class:`DICResult` (or ``mesh`` + ``U``) to HDF5.

    Layout: ``/mesh/{nodes, cells/<type>}``, ``/U``, ``/history/<key>``,
    ``/residual/{coords, values, weights}`` and free-form root attributes.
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
            f.attrs[k] = v if isinstance(v, (int, float, str, np.ndarray)) else json.dumps(v)
    return path


def load_result(path: str | Path) -> dict:
    """Load what :func:`save_result` wrote, as a dict (``mesh``, ``U``, ``history``...)."""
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
