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
    """Path of the first dataset with at least 2 dimensions in an open HDF5
    file (in h5py's visiting order); raises ``ValueError`` if there is none."""
    found: list[str] = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim >= 2 and not found:
            found.append(name)

    f.visititems(visit)
    if not found:
        raise ValueError(f"no 2D/3D dataset found in {f.filename}")
    return found[0]


def _to_gray(a: np.ndarray) -> np.ndarray:
    """Convert an array whose *last* axis holds RGB(A) channels to grey levels
    (luminance weights 0.2125, 0.7154, 0.0721; alpha dropped), e.g. an image
    ``(y, x, 3)`` or a colour stack ``(z, y, x, 4)``. Arrays without 3 or 4
    channels on the last axis are returned unchanged.

    Only call it on data known to be colour (see :func:`load_image`): a grey
    volume 3 or 4 voxels wide would be mistaken for one.
    """
    if a.ndim >= 3 and a.shape[-1] in (3, 4):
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

    The format is chosen from the file extension:

    * ``.tif/.tiff``: single images and multi-page stacks (-> 3D), tifffile.
    * ``.h5/.hdf5/.hdf/.nxs``: one dataset of an HDF5 file.
    * ``.npy``: NumPy array (memory-mapped, so ``key`` reads only a part).
    * ``.raw/.vol/.bin``: headerless binary, needs ``shape`` and ``dtype``.
    * anything else readable by imageio (png, jpg, bmp...).

    Colour images are converted to grey levels: TIFF files whose metadata
    declare colour samples, and images read by imageio with a channel axis.
    HDF5, NPY and raw data are never converted (any shape is a volume).

    Parameters
    ----------
    path : str or Path
        File to read.
    dataset : str, optional
        HDF5 only: path of the dataset inside the file (default: the first
        dataset with 2 or more dimensions).
    shape : tuple of int, optional
        Raw only: array shape, ``(z, y, x)`` or ``(y, x)``.
    dtype : dtype, optional
        Raw only: pixel type, e.g. ``np.uint16`` or ``"<f4"``.
    key : slice or tuple of slices, optional
        Sub-region to keep, e.g. ``np.s_[100:300]`` for slices 100-299 of a
        volume. Read lazily for HDF5 (only that part is loaded) and NPY;
        for other formats the whole file is read, converted to grey if in
        colour, and then cropped (so ``key`` never indexes colour channels).

    Returns
    -------
    ndarray
        C-contiguous array ``[y, x]`` or ``[z, y, x]`` in the file's dtype
        (float64 after a colour conversion).

    Raises
    ------
    ValueError
        For a raw file without ``shape``/``dtype``, or an HDF5 file with no
        2D/3D dataset.
    """
    path = Path(path)
    ext = path.suffix.lower()
    if ext in _TIFF:
        with tifffile.TiffFile(path) as tf:
            series = tf.series[0]
            a = series.asarray()
            if "S" in series.axes:  # colour samples, possibly stored planar ("SYX")
                a = _to_gray(np.moveaxis(a, series.axes.index("S"), -1))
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
    else:  # 2D formats: a trailing axis of 3 or 4 is colour channels
        a = _to_gray(np.asarray(iio.imread(path)))
    if key is not None:
        a = a[key]
    return np.ascontiguousarray(a)


def load_stack(pattern: str | list[str]) -> np.ndarray:
    """Build a volume from a series of 2D slice files.

    Parameters
    ----------
    pattern : str or list of str
        A glob pattern (``"scan/slice_*.tif"``), whose matches are sorted by
        name, or an explicit list of files, used in the given order. Names
        sort as text, so number them with leading zeros.

    Returns
    -------
    ndarray
        Volume ``[z, y, x]``, slice ``k`` being the ``k``-th file (each read
        with :func:`load_image`).

    Raises
    ------
    FileNotFoundError
        If no file matches.
    """
    files = sorted(glob.glob(pattern)) if isinstance(pattern, str) else list(pattern)
    if not files:
        raise FileNotFoundError(f"no file matches {pattern!r}")
    return np.stack([load_image(f) for f in files], axis=0)


def save_image(path: str | Path, data, dataset: str = "image", compression: str | None = "gzip"):
    """Save a 2D image or 3D volume; the format follows the file extension.

    Parameters
    ----------
    path : str or Path
        ``.tif/.tiff`` (tifffile, grey levels, multi-page for 3D), ``.h5/.hdf5/.hdf/.nxs``,
        ``.npy``, or any extension imageio can write (png, jpg...; the data
        must then fit that format, e.g. uint8 for 8-bit PNG).
    data : array-like
        NumPy or CuPy array (copied to the host if needed).
    dataset : str
        HDF5 only: dataset name. The file is opened in append mode, so other
        datasets are kept; an existing dataset of that name is replaced.
    compression : str or None
        HDF5 only: h5py compression filter (``"gzip"``, ``"lzf"``, ``None``).
    """
    from ..backend import to_numpy

    path = Path(path)
    a = to_numpy(data)
    ext = path.suffix.lower()
    if ext in _TIFF:
        tifffile.imwrite(path, a, photometric="minisblack")  # grey: never guess RGB from a last axis of 3
    elif ext in _H5:
        with h5py.File(path, "a") as f:
            if dataset in f:
                del f[dataset]
            f.create_dataset(dataset, data=a, compression=compression)
    elif ext == ".npy":
        np.save(path, a)
    else:
        iio.imwrite(path, a)
