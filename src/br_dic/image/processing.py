"""Image pre-processing: rescaling, binning, contrast enhancement and denoising.

Every function takes and returns a NumPy or CuPy array (or an :class:`Image`, in
which case an :class:`Image` is returned).  Functions based on ``ndimage``
(zoom, Gaussian, median, binning, percentiles) run on the GPU when the input is
a CuPy array; histogram equalisation and CLAHE use scikit-image on the CPU.
"""

from __future__ import annotations

import numpy as np

from ..backend import array_module, to_numpy
from .image import Image


def _unwrap(img):
    if isinstance(img, Image):
        return img.pix, img.with_data
    return img, lambda a: a


def _ndi(xp):
    if xp is np:
        import scipy.ndimage as ndi
    else:
        import cupyx.scipy.ndimage as ndi
    return ndi


def to_float(img, dtype=np.float32):
    a, wrap = _unwrap(img)
    return wrap(array_module(a).asarray(a, dtype=dtype))


def crop(img, roi):
    """Crop with ``roi = ((xmin, xmax), (ymin, ymax)[, (zmin, zmax)])`` (pixel indices)."""
    a, wrap = _unwrap(img)
    sl = tuple(slice(int(lo), int(hi)) for lo, hi in roi[::-1])
    return wrap(a[sl])


def bin_image(img, factor: int = 2):
    """Block-average by an integer factor (the standard DIC/DVC pyramid step).

    A pixel centre ``x`` in the original image maps to ``(x + 0.5) / factor - 0.5``.
    """
    a, wrap = _unwrap(img)
    if factor == 1:
        return wrap(a)
    xp = array_module(a)
    shp = [s // factor for s in a.shape]
    a = a[tuple(slice(0, s * factor) for s in shp)]
    new = []
    for s in shp:
        new += [s, factor]
    axes = tuple(range(1, 2 * a.ndim, 2))
    return wrap(xp.asarray(a, dtype=np.float32).reshape(new).mean(axis=axes))


def rescale(img, factor: float | tuple[float, ...], order: int = 1, anti_aliasing: bool = True):
    """Resample by ``factor`` (>1 enlarges). Gaussian pre-filter when shrinking."""
    a, wrap = _unwrap(img)
    xp = array_module(a)
    ndi = _ndi(xp)
    a = xp.asarray(a, dtype=np.float32)
    f = np.broadcast_to(np.asarray(factor, float), (a.ndim,))
    if anti_aliasing and np.any(f < 1):
        sigma = np.maximum(0.0, (1.0 / f - 1.0) / 2.0)
        a = ndi.gaussian_filter(a, sigma=tuple(sigma))
    return wrap(ndi.zoom(a, tuple(f), order=order, mode="nearest", grid_mode=True))


def resize(img, shape: tuple[int, ...], order: int = 1, anti_aliasing: bool = True):
    """Resample to a given output shape."""
    a, _ = _unwrap(img)
    return rescale(img, tuple(n / s for n, s in zip(shape, a.shape)), order, anti_aliasing)


def normalize(img, low: float = 0.5, high: float = 99.5, clip: bool = True):
    """Linear contrast stretch: percentiles ``low``/``high`` map to 0/1."""
    a, wrap = _unwrap(img)
    xp = array_module(a)
    a = xp.asarray(a, dtype=np.float32)
    lo, hi = (float(v) for v in xp.percentile(a, [low, high]))
    out = (a - lo) / max(hi - lo, np.finfo(np.float32).eps)
    if clip:
        out = xp.clip(out, 0.0, 1.0)
    return wrap(out)


def gamma(img, g: float):
    """Gamma correction on an image normalised to [0, 1]."""
    a, wrap = _unwrap(normalize(img, 0, 100))
    return wrap(a**g)


def equalize_hist(img, nbins: int = 256):
    """Global histogram equalisation (CPU)."""
    from skimage import exposure

    a, wrap = _unwrap(img)
    xp = array_module(a)
    out = exposure.equalize_hist(to_numpy(a), nbins=nbins).astype(np.float32)
    return wrap(xp.asarray(out))


def clahe(img, kernel_size=None, clip_limit: float = 0.01, nbins: int = 256):
    """Contrast Limited Adaptive Histogram Equalisation (2D and 3D, CPU).

    Good for segmentation/meshing. Do not apply it independently to the reference
    and deformed images before correlating: its local remapping follows the
    material, breaks grey-level conservation and biases the measured strains.
    """
    from skimage import exposure

    a, wrap = _unwrap(normalize(img, 0, 100))
    xp = array_module(a)
    out = exposure.equalize_adapthist(
        to_numpy(a), kernel_size=kernel_size, clip_limit=clip_limit, nbins=nbins
    ).astype(np.float32)
    return wrap(xp.asarray(out))


def gaussian(img, sigma: float):
    a, wrap = _unwrap(img)
    xp = array_module(a)
    return wrap(_ndi(xp).gaussian_filter(xp.asarray(a, dtype=np.float32), sigma))


def median(img, size: int = 3):
    a, wrap = _unwrap(img)
    return wrap(_ndi(array_module(a)).median_filter(a, size=size))


def unsharp_mask(img, sigma: float = 2.0, amount: float = 1.0):
    """Sharpen: ``img + amount * (img - gaussian(img, sigma))``."""
    a, wrap = _unwrap(img)
    a = array_module(a).asarray(a, dtype=np.float32)
    return wrap(a + amount * (a - gaussian(a, sigma)))


def warp_image(img, displacement, order: int = 3, n_iter: int = 20) -> np.ndarray:
    """Synthetic deformed image ``g`` with ``f(x) = g(x + u(x))``.

    ``displacement(points)`` maps (N, ndim) reference points in (x, y[, z]) order
    to displacements (N, ndim). The inverse map is found by fixed-point iteration,
    so ``u`` must be a contraction-friendly (moderately smooth) field.
    """
    import scipy.ndimage as ndi

    a, _ = _unwrap(img)
    a = to_numpy(a).astype(np.float64)
    # pixel-centre coordinates in (x, y[, z]) order, listed in the array's C order
    grids = np.meshgrid(*[np.arange(s, dtype=float) for s in a.shape[::-1]], indexing="ij")
    y = np.stack([g.T.ravel() for g in grids], axis=1)
    x = y.copy()
    for _ in range(n_iter):
        x = y - displacement(x)
    out = ndi.map_coordinates(a, x[:, ::-1].T, order=order, mode="mirror")
    return out.reshape(a.shape).astype(np.float32)


def speckle_pattern(shape, grain: float = 3.0, seed: int | None = 0) -> np.ndarray:
    """Synthetic random speckle in [0, 1] (Gaussian-filtered noise), for tests and demos."""
    import scipy.ndimage as ndi

    rng = np.random.default_rng(seed)
    a = ndi.gaussian_filter(rng.standard_normal(shape), grain)
    return np.asarray(normalize(a, 1, 99), dtype=np.float32)
