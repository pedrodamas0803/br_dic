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
    """Grey-level image (2D) or volume (3D) stored on a compute device, with
    sub-pixel interpolation.

    Parameters
    ----------
    data : array-like or Image
        Pixel values, indexed ``[y, x]`` or ``[z, y, x]``. An :class:`Image`
        is accepted and its pixels are reused.
    order : int
        Spline interpolation order, 0 to 5. In practice 1 (linear,
        Numba-parallel on CPU) or 3 (cubic B-spline, the default and
        recommended for DIC).
    backend : Backend, optional
        Device to store the image on (default: :func:`get_backend`).
    dtype : dtype
        Storage type of the pixels (default float32).

    Attributes
    ----------
    pix : ndarray or cupy.ndarray
        The pixels, on the backend's device.

    Raises
    ------
    ValueError
        If ``data`` is not 2D/3D or ``order`` is outside 0..5.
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
        """Load an image file into a new :class:`Image`.

        Parameters
        ----------
        path : str or Path
            File to read with :func:`br_dic.image.load_image` (tif, png, h5,
            npy, raw...).
        order, backend
            As in the constructor.
        **kw
            Passed to :func:`load_image` (``dataset``, ``shape``, ``dtype``,
            ``key``).
        """
        return cls(load_image(path, **kw), order=order, backend=backend)

    @property
    def ndim(self) -> int:
        """Number of dimensions, 2 or 3."""
        return self.pix.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        """Array shape, ``(ny, nx)`` or ``(nz, ny, nx)``."""
        return tuple(self.pix.shape)

    @property
    def extent(self) -> np.ndarray:
        """Largest valid coordinate along each of x, y[, z], i.e. ``(nx-1, ny-1[, nz-1])``.

        Valid coordinates go from 0 (centre of the first pixel) to
        ``extent`` (centre of the last pixel).
        """
        return np.array(self.shape[::-1], dtype=float) - 1.0

    def numpy(self) -> np.ndarray:
        """Pixels as a NumPy array in host memory (copied from the GPU if needed)."""
        return to_numpy(self.pix)

    def copy(self) -> Image:
        """Independent copy (pixels duplicated, same order and backend)."""
        return Image(self.pix.copy(), order=self.order, backend=self.backend)

    def with_data(self, data) -> Image:
        """New image with the same order and backend and different pixels
        (``data`` is moved to the device and converted to float32)."""
        return Image(data, order=self.order, backend=self.backend)

    def __repr__(self) -> str:
        return f"Image(shape={self.shape}, order={self.order}, device={self.backend.device})"

    # ----------------------------------------------------------- interpolation
    def _coefficients(self):
        """Array that :meth:`interp` reads from.

        For ``order <= 1`` the pixels themselves. For higher orders the
        B-spline coefficients (``spline_filter``, mirror boundary), computed
        on first use and cached, so repeated interpolations are cheap.
        """
        if self.order <= 1:
            return self.pix
        if self._coeffs is None:
            self._coeffs = self.backend.ndi.spline_filter(
                self.pix, order=self.order, output=self.pix.dtype, mode="mirror"
            )
        return self._coeffs

    def inside(self, coords) -> np.ndarray:
        """Test which points fall inside the image.

        Parameters
        ----------
        coords : array-like, shape (N, ndim)
            Points in ``(x, y[, z])`` pixel coordinates (NumPy or CuPy).

        Returns
        -------
        ndarray of bool, shape (N,)
            ``True`` where ``0 <= coord <= extent`` along every axis (between
            the first and last pixel centres, edges included). NumPy array.
        """
        c = to_numpy(coords)
        return np.all((c >= 0) & (c <= self.extent), axis=1)

    def interp(self, coords):
        """Interpolate grey levels at arbitrary (sub-pixel) points.

        Parameters
        ----------
        coords : array-like, shape (N, ndim)
            Points in ``(x, y[, z])`` pixel coordinates.

        Returns
        -------
        ndarray or cupy.ndarray, shape (N,)
            Values on the image's device. Uses the Numba kernel for
            ``order == 1`` on CPU (points outside clamped to the border),
            otherwise ``map_coordinates`` on the spline coefficients (points
            outside mirrored).
        """
        xp = self.backend.xp
        coords = xp.asarray(coords, dtype=xp.float64)
        if self.order == 1 and NUMBA_AVAILABLE and not self.backend.is_gpu:
            from ._kernels import interp_linear

            return interp_linear(self.pix, coords)
        idx = xp.ascontiguousarray(coords[:, ::-1].T)
        return self.backend.ndi.map_coordinates(
            self._coefficients(), idx, order=self.order, mode="mirror", prefilter=False
        )

    def gradient_images(self):
        """Pixel-wise grey-level gradient, one image per direction.

        Computed with centred finite differences (one-sided on the borders,
        :func:`numpy.gradient`), on the device. Yielded one axis at a time
        (rather than returned as a list) so that :meth:`interp_grad` never
        holds more than one extra full-size array at once.

        Yields
        ------
        array
            ``d/dx``, then ``d/dy[, d/dz]`` (coordinate order, reversed from
            the array axes), each with the image's shape.
        """
        xp = self.backend.xp
        for axis in reversed(range(self.pix.ndim)):
            yield xp.gradient(self.pix, axis=axis)

    def interp_grad(self, coords):
        """Interpolate the grey-level gradient at arbitrary points.

        Each finite-difference gradient image (:meth:`gradient_images`) is
        interpolated with the image's ``order``, one axis at a time (so at
        most one extra full-size gradient image and one extra full-size
        spline-coefficient array are alive at once, instead of all ``ndim``
        of each). The spline coefficients of the gradient images are
        recomputed on every call (not cached).

        Parameters
        ----------
        coords : array-like, shape (N, ndim)
            Points in ``(x, y[, z])`` pixel coordinates.

        Returns
        -------
        array, shape (N, ndim)
            Gradient ``(df/dx, df/dy[, df/dz])`` at each point, on the device.
        """
        xp = self.backend.xp
        coords = xp.asarray(coords, dtype=xp.float64)
        out = xp.empty(coords.shape, dtype=self.pix.dtype)
        for c, gimg in enumerate(self.gradient_images()):
            out[:, c] = Image(gimg, order=self.order, backend=self.backend).interp(coords)
        return out
