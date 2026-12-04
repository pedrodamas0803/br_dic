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
    """Split ``img`` into its pixel array and a function that wraps a result
    the same way: :meth:`Image.with_data` for an :class:`Image`, identity for
    a plain array."""
    if isinstance(img, Image):
        return img.pix, img.with_data
    return img, lambda a: a


def _ndi(xp):
    """The ``ndimage`` module matching array module ``xp`` (SciPy for NumPy,
    cupyx for CuPy)."""
    if xp is np:
        import scipy.ndimage as ndi
    else:
        import cupyx.scipy.ndimage as ndi
    return ndi


def to_float(img, dtype=np.float32):
    """Convert pixel values to a floating-point type (no rescaling: a uint8
    value of 255 becomes 255.0). Stays on the same device."""
    a, wrap = _unwrap(img)
    return wrap(array_module(a).asarray(a, dtype=dtype))


def crop(img, roi):
    """Crop an image to a box.

    Parameters
    ----------
    img : array or Image
    roi : sequence of (lo, hi)
        ``((xmin, xmax), (ymin, ymax)[, (zmin, zmax)])`` in pixel indices, in
        coordinate order (x first). Bounds are truncated to int and ``hi`` is
        excluded, as in Python slicing.

    Returns
    -------
    array or Image
        A view of the input (no copy) for arrays. Pixel coordinates of the
        result start at ``(xmin, ymin[, zmin])`` of the original, so a mesh
        built on the original must be shifted by that amount.
    """
    a, wrap = _unwrap(img)
    sl = tuple(slice(int(lo), int(hi)) for lo, hi in roi[::-1])
    return wrap(a[sl])


def bin_image(img, factor: int = 2):
    """Downsample by averaging blocks of ``factor**ndim`` pixels (the DIC/DVC pyramid step).

    Each output pixel is the mean of a ``factor x factor [x factor]`` block.
    Trailing pixels that do not fill a whole block are dropped.

    Parameters
    ----------
    img : array or Image
    factor : int
        Block size; 1 returns the input unchanged.

    Returns
    -------
    array or Image
        Shape ``s // factor`` per axis, float32, same device. A pixel centre
        ``x`` in the original image maps to ``(x + 0.5) / factor - 0.5``.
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
    """Resample an image by a scale factor.

    Parameters
    ----------
    img : array or Image
    factor : float or tuple of float
        Scale per array axis (``[z,] y, x`` order if a tuple); > 1 enlarges,
        < 1 shrinks.
    order : int
        Spline order of the resampling (0 nearest, 1 linear, 3 cubic).
    anti_aliasing : bool
        When shrinking, blur first with a Gaussian of
        ``sigma = (1/factor - 1) / 2`` along each shrunk axis, to avoid
        aliasing.

    Returns
    -------
    array or Image
        float32, shape ``round(shape * factor)``, same device. Pixel edges
        (not centres) of input and output are aligned (``grid_mode=True``).
    """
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
    """Resample an image to a given shape (array order, ``[z,] y, x``).

    Computes the per-axis factors and calls :func:`rescale`; ``order`` and
    ``anti_aliasing`` have the same meaning.
    """
    a, _ = _unwrap(img)
    return rescale(img, tuple(n / s for n, s in zip(shape, a.shape)), order, anti_aliasing)


def normalize(img, low: float = 0.5, high: float = 99.5, clip: bool = True):
    """Linear contrast stretch to the range [0, 1].

    Parameters
    ----------
    img : array or Image
    low, high : float
        Percentiles (0-100) of the grey levels mapped to 0 and 1. The defaults
        ignore the 0.5 % darkest and brightest pixels (outliers, hot pixels);
        ``0, 100`` gives a plain min-max scaling.
    clip : bool
        Clip values outside [0, 1] (those beyond the percentiles).

    Returns
    -------
    array or Image
        float32, same device.
    """
    a, wrap = _unwrap(img)
    xp = array_module(a)
    a = xp.asarray(a, dtype=np.float32)
    lo, hi = (float(v) for v in xp.percentile(a, [low, high]))
    out = (a - lo) / max(hi - lo, np.finfo(np.float32).eps)
    if clip:
        out = xp.clip(out, 0.0, 1.0)
    return wrap(out)


def gamma(img, g: float):
    """Gamma correction: scale to [0, 1] (min-max), then raise to the power ``g``.

    ``g < 1`` brightens dark regions, ``g > 1`` darkens them. The result is in
    [0, 1], float32.
    """
    a, wrap = _unwrap(normalize(img, 0, 100))
    return wrap(a**g)


def equalize_hist(img, nbins: int = 256):
    """Global histogram equalisation: remap grey levels so their histogram is
    roughly flat over [0, 1] (scikit-image, computed on the CPU, result moved
    back to the input's device, float32).

    ``nbins`` is the number of histogram bins. Like :func:`clahe`, avoid it
    on images that will be correlated, unless the same mapping is applied to
    both.
    """
    from skimage import exposure

    a, wrap = _unwrap(img)
    xp = array_module(a)
    out = exposure.equalize_hist(to_numpy(a), nbins=nbins).astype(np.float32)
    return wrap(xp.asarray(out))


def clahe(img, kernel_size=None, clip_limit: float = 0.01, nbins: int = 256):
    """Contrast Limited Adaptive Histogram Equalisation (2D and 3D, CPU).

    Equalises the histogram locally, tile by tile, so that low-contrast
    regions are enhanced everywhere. The image is min-max scaled to [0, 1]
    first; the result is float32 in [0, 1] on the input's device.

    Good for segmentation/meshing. Do not apply it independently to the reference
    and deformed images before correlating: its local remapping follows the
    material, breaks grey-level conservation and biases the measured strains.

    Parameters
    ----------
    img : array or Image
    kernel_size : int or sequence of int, optional
        Tile size in pixels; default 1/8 of the image size per axis.
    clip_limit : float
        Contrast limit in [0, 1]; higher values give more contrast (and noise).
    nbins : int
        Number of histogram bins.
    """
    from skimage import exposure

    a, wrap = _unwrap(normalize(img, 0, 100))
    xp = array_module(a)
    out = exposure.equalize_adapthist(
        to_numpy(a), kernel_size=kernel_size, clip_limit=clip_limit, nbins=nbins
    ).astype(np.float32)
    return wrap(xp.asarray(out))


def gaussian(img, sigma: float):
    """Gaussian blur with standard deviation ``sigma`` pixels (scalar or one
    per array axis). float32 result, same device."""
    a, wrap = _unwrap(img)
    xp = array_module(a)
    return wrap(_ndi(xp).gaussian_filter(xp.asarray(a, dtype=np.float32), sigma))


def median(img, size: int = 3):
    """Median filter over a ``size``-pixel cube (or square) window: removes
    salt-and-pepper noise while keeping edges. Keeps the input dtype, same
    device."""
    a, wrap = _unwrap(img)
    return wrap(_ndi(array_module(a)).median_filter(a, size=size))


def unsharp_mask(img, sigma: float = 2.0, amount: float = 1.0):
    """Sharpen by unsharp masking: ``img + amount * (img - gaussian(img, sigma))``.

    Adds back the detail removed by a Gaussian blur, which boosts features
    smaller than about ``sigma`` pixels. Not clipped, float32.
    """
    a, wrap = _unwrap(img)
    a = array_module(a).asarray(a, dtype=np.float32)
    return wrap(a + amount * (a - gaussian(a, sigma)))


def warp_image(img, displacement, order: int = 3, n_iter: int = 20) -> np.ndarray:
    """Create a synthetic deformed image ``g`` such that ``f(x) = g(x + u(x))``.

    For tests and demos: the correlation applied to ``(img, result)`` should
    recover ``u``.

    Parameters
    ----------
    img : array or Image
        Reference image ``f`` (2D or 3D).
    displacement : callable
        ``displacement(points)`` maps reference points (N, ndim) in
        ``(x, y[, z])`` order to displacements (N, ndim) in pixels.
    order : int
        Spline order used to read ``f``.
    n_iter : int
        Fixed-point iterations used to invert the mapping.

    Returns
    -------
    ndarray
        ``g``, float32 NumPy array of the same shape (always a plain array,
        even for an :class:`Image` input). Values outside ``f`` are mirrored.

    Notes
    -----
    For each pixel ``y`` of ``g``, the reference point ``x`` with
    ``x + u(x) = y`` is found by iterating ``x <- y - u(x)``, then
    ``g(y) = f(x)``. This converges when ``u`` varies slowly (displacement
    gradient well below 1), which is the case for realistic strains.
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
    """Generate a random speckle pattern, for tests and demos.

    White noise blurred by a Gaussian of standard deviation ``grain`` pixels,
    then contrast-stretched to [0, 1] between its 1st and 99th percentiles.

    Parameters
    ----------
    shape : tuple of int
        Output shape, 2D or 3D.
    grain : float
        Speckle size in pixels (larger = coarser spots).
    seed : int or None
        Random seed; ``None`` gives a different pattern each call.

    Returns
    -------
    ndarray
        float32 NumPy array.
    """
    import scipy.ndimage as ndi

    rng = np.random.default_rng(seed)
    a = ndi.gaussian_filter(rng.standard_normal(shape), grain)
    return np.asarray(normalize(a, 1, 99), dtype=np.float32)
