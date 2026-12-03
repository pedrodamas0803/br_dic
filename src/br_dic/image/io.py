"""Reading and writing images and volumes (TIFF stacks, PNG/JPG, HDF5, NumPy, raw)."""

from __future__ import annotations

import glob
from pathlib import Path

import h5py
import imageio.v3 as iio
import numpy as np
import tifffile

_H5 = {".h5", ".hdf5", ".hdf", ".nxs"}
_TIFF = {".tif", ".tiff"}


def _first_h5_dataset(f: h5py.File) -> str:
    found: list[str] = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim >= 2 and not found:
            found.append(name)

    f.visititems(visit)
    if not found:
        raise ValueError(f"no 2D/3D dataset found in {f.filename}")
    return found[0]


def _to_gray(a: np.ndarray) -> np.ndarray:
    if a.ndim == 3 and a.shape[-1] in (3, 4):  # RGB(A) 2D image
        rgb = a[..., :3].astype(np.float64)
        return rgb @ np.array([0.2125, 0.7154, 0.0721])
    return a


def load_image(
    path: str | Path,
    dataset: str | None = None,
    shape: tuple[int, ...] | None = None,
    dtype=None,
    key: slice | tuple | None = None,
) -> np.ndarray:
    """Load a 2D image or a 3D volume as a NumPy array.

    * ``.tif/.tiff``: single images and multi-page stacks (-> 3D).
    * ``.h5/.hdf5/.nxs``: ``dataset`` path inside the file (default: first 2D/3D
      dataset). ``key`` slices the dataset lazily, e.g. ``np.s_[100:300]``.
    * ``.npy``: NumPy array.
    * ``.raw/.vol/.bin``: needs ``shape`` (z, y, x) and ``dtype``.
    * anything else readable by imageio (png, jpg, bmp...). RGB becomes grey.
    """
    path = Path(path)
    ext = path.suffix.lower()
    if ext in _TIFF:
        a = tifffile.imread(path)
    elif ext in _H5:
        with h5py.File(path, "r") as f:
            ds = f[dataset or _first_h5_dataset(f)]
            a = ds[key] if key is not None else ds[()]
        key = None
    elif ext == ".npy":
        a = np.load(path, mmap_mode="r")
    elif ext in (".raw", ".vol", ".bin"):
        if shape is None or dtype is None:
            raise ValueError("raw volumes need shape= and dtype=")
        a = np.fromfile(path, dtype=dtype).reshape(shape)
    else:
        a = iio.imread(path)
    if key is not None:
        a = a[key]
    return np.ascontiguousarray(_to_gray(np.asarray(a)))


def load_stack(pattern: str | list[str]) -> np.ndarray:
    """Build a volume from a sorted list (or glob pattern) of 2D slice files."""
    files = sorted(glob.glob(pattern)) if isinstance(pattern, str) else list(pattern)
    if not files:
        raise FileNotFoundError(f"no file matches {pattern!r}")
    return np.stack([load_image(f) for f in files], axis=0)


def save_image(path: str | Path, data, dataset: str = "image", compression: str | None = "gzip"):
    """Save a 2D/3D array as TIFF, HDF5, NPY or any imageio format."""
    from ..backend import to_numpy

    path = Path(path)
    a = to_numpy(data)
    ext = path.suffix.lower()
    if ext in _TIFF:
        tifffile.imwrite(path, a)
    elif ext in _H5:
        with h5py.File(path, "a") as f:
            if dataset in f:
                del f[dataset]
            f.create_dataset(dataset, data=a, compression=compression)
    elif ext == ".npy":
        np.save(path, a)
    else:
        iio.imwrite(path, a)
