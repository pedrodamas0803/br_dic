"""The :class:`Image` container: a 2D image or 3D volume living on a compute device,
with sub-pixel interpolation of grey levels and of their gradient.

Coordinate convention (used everywhere in br-dic): point coordinates are
``(x, y)`` / ``(x, y, z)`` in pixel units, with ``x`` along the *last* array axis
and the pixel centre of ``pix[i, j]`` at ``(x, y) = (j, i)``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..backend import NUMBA_AVAILABLE, Backend, get_backend, to_numpy
from .io import load_image


class Image:
    """Grey-level image (2D) or volume (3D).

    Parameters
    ----------
    data : array-like
        Pixel values, indexed ``[y, x]`` or ``[z, y, x]``.
    order : int
        Interpolation order: 1 (linear, Numba-parallel on CPU) or 3 (cubic
        B-spline, the default and recommended for DIC).
    backend : Backend, optional
        Device to store the image on (default: :func:`get_backend`).
    """

    def __init__(self, data, order: int = 3, backend: Backend | None = None, dtype=np.float32):
        self.backend = backend or get_backend()
        if isinstance(data, Image):
            data = data.pix
        self.pix = self.backend.asarray(data, dtype=dtype)
        if self.pix.ndim not in (2, 3):
            raise ValueError(f"expected a 2D or 3D array, got shape {self.pix.shape}")
        if order not in (0, 1, 2, 3, 4, 5):
            raise ValueError("interpolation order must be in 0..5")
        self.order = order
        self._coeffs = None

    # ------------------------------------------------------------------ basics
    @classmethod
    def from_file(cls, path: str | Path, order: int = 3, backend: Backend | None = None, **kw):
        """Load with :func:`br_dic.image.load_image` (tif, png, h5, npy, raw...)."""
        return cls(load_image(path, **kw), order=order, backend=backend)

    @property
    def ndim(self) -> int:
        return self.pix.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.pix.shape)

    @property
    def extent(self) -> np.ndarray:
        """Largest valid coordinate along each of x, y[, z]."""
        return np.array(self.shape[::-1], dtype=float) - 1.0

    def numpy(self) -> np.ndarray:
        return to_numpy(self.pix)

    def copy(self) -> Image:
        return Image(self.pix.copy(), order=self.order, backend=self.backend)

    def with_data(self, data) -> Image:
        """New image with the same settings and different pixels."""
        return Image(data, order=self.order, backend=self.backend)

    def __repr__(self) -> str:
        return f"Image(shape={self.shape}, order={self.order}, device={self.backend.device})"

    # ----------------------------------------------------------- interpolation
    def _coefficients(self):
        """B-spline coefficients, computed once (order > 1)."""
        if self.order <= 1:
            return self.pix
        if self._coeffs is None:
            self._coeffs = self.backend.ndi.spline_filter(
                self.pix, order=self.order, output=self.pix.dtype, mode="mirror"
            )
        return self._coeffs

    def inside(self, coords) -> np.ndarray:
        """Boolean mask of the points (N, ndim) that fall inside the image."""
        c = to_numpy(coords)
        return np.all((c >= 0) & (c <= self.extent), axis=1)

    def interp(self, coords):
        """Grey level at points ``coords`` (N, ndim) in (x, y[, z]) order."""
        xp = self.backend.xp
        coords = xp.asarray(coords, dtype=xp.float64)
        if self.order == 1 and NUMBA_AVAILABLE and not self.backend.is_gpu:
            from ._kernels import interp_linear

            return interp_linear(self.pix, coords)
        idx = xp.ascontiguousarray(coords[:, ::-1].T)
        return self.backend.ndi.map_coordinates(
            self._coefficients(), idx, order=self.order, mode="mirror", prefilter=False
        )

    def gradient_images(self) -> list:
        """Centred-difference gradient images, in (d/dx, d/dy[, d/dz]) order."""
        g = self.backend.xp.gradient(self.pix)
        return list(g[::-1])

    def interp_grad(self, coords):
        """Grey-level gradient at points (N, ndim) -> (N, ndim) in (x, y[, z]) order."""
        xp = self.backend.xp
        coords = xp.asarray(coords, dtype=xp.float64)
        out = xp.empty(coords.shape, dtype=self.pix.dtype)
        for c, gimg in enumerate(self.gradient_images()):
            out[:, c] = Image(gimg, order=self.order, backend=self.backend).interp(coords)
        return out
