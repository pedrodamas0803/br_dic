"""Numba-parallel (multi-threaded) linear interpolation kernels for the CPU path.

Coordinates are given in ``(x, y[, z])`` order, i.e. reversed with respect to
the array axes, and are clamped to the image domain.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=True, cache=True)
def _bilinear(img, coords, out):
    """Bilinear interpolation of a 2D ``img[y, x]`` at ``coords`` (n, 2) in
    ``(x, y)`` order, written into ``out`` (n,). Parallel over points; points
    outside the image take the value at the nearest border (clamping)."""
    ny, nx = img.shape
    for p in prange(coords.shape[0]):
        x = min(max(coords[p, 0], 0.0), nx - 1.0)
        y = min(max(coords[p, 1], 0.0), ny - 1.0)
        i = min(int(y), ny - 2)
        j = min(int(x), nx - 2)
        fy = y - i
        fx = x - j
        out[p] = (
            (1 - fy) * ((1 - fx) * img[i, j] + fx * img[i, j + 1])
            + fy * ((1 - fx) * img[i + 1, j] + fx * img[i + 1, j + 1])
        )


@njit(parallel=True, fastmath=True, cache=True)
def _trilinear(img, coords, out):
    """Trilinear interpolation of a 3D ``img[z, y, x]`` at ``coords`` (n, 3) in
    ``(x, y, z)`` order, written into ``out`` (n,). Parallel over points; points
    outside the volume take the value at the nearest border (clamping)."""
    nz, ny, nx = img.shape
    for p in prange(coords.shape[0]):
        x = min(max(coords[p, 0], 0.0), nx - 1.0)
        y = min(max(coords[p, 1], 0.0), ny - 1.0)
        z = min(max(coords[p, 2], 0.0), nz - 1.0)
        k = min(int(z), nz - 2)
        i = min(int(y), ny - 2)
        j = min(int(x), nx - 2)
        fz = z - k
        fy = y - i
        fx = x - j
        c00 = (1 - fx) * img[k, i, j] + fx * img[k, i, j + 1]
        c01 = (1 - fx) * img[k, i + 1, j] + fx * img[k, i + 1, j + 1]
        c10 = (1 - fx) * img[k + 1, i, j] + fx * img[k + 1, i, j + 1]
        c11 = (1 - fx) * img[k + 1, i + 1, j] + fx * img[k + 1, i + 1, j + 1]
        out[p] = (1 - fz) * ((1 - fy) * c00 + fy * c01) + fz * ((1 - fy) * c10 + fy * c11)


def interp_linear(img: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Linear interpolation of a 2D/3D image at arbitrary points, multi-threaded.

    Parameters
    ----------
    img : ndarray
        Image ``[y, x]`` or volume ``[z, y, x]`` (NumPy, CPU). Must have at
        least 2 pixels along each axis.
    coords : ndarray, shape (n, ndim)
        Points in ``(x, y[, z])`` pixel coordinates.

    Returns
    -------
    ndarray, shape (n,)
        Interpolated values, same dtype as ``img``. Points outside the image
        are clamped to its border (unlike the spline path of
        :meth:`Image.interp`, which mirrors).

    Raises
    ------
    ValueError
        If ``img`` is not 2D or 3D.

    Notes
    -----
    The first call compiles the kernels (cached on disk afterwards).
    """
    img =np.ascontiguousarray(img)
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    out = np.empty(coords.shape[0], dtype=img.dtype)
    if img.ndim == 2:
        _bilinear(img, coords, out)
    elif img.ndim == 3:
        _trilinear(img, coords, out)
    else:
        raise ValueError("only 2D and 3D images are supported")
    return out
