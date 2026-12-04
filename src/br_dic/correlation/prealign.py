"""Pre-alignment of two images by a rigid translation, set by hand on their middle slices.

>>> al = PreAligner(f, g)          # in a notebook: sliders + overlay of the 3 mid-slices
>>> res = correlate(f, g, mesh, warm_start=al)

Convention (same as the correlation): ``translation`` is the displacement ``u``,
i.e. the material at ``x`` in ``ref`` is at ``x + translation`` in ``deformed``.
Coordinates are ``(x, y[, z])`` pixels, ``x`` along the last array axis.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi

from ..backend import to_numpy

_AXES = "xyz"


def _array(a) -> np.ndarray:
    """Pixels of an :class:`Image` or array, as a float32 NumPy array."""
    return to_numpy(a.pix if hasattr(a, "pix") else a).astype(np.float32)


@dataclass
class PreAlignment:
    """A rigid translation, usable as ``warm_start`` of :func:`correlate`.

    Calling it on points returns the same displacement for every point, so it
    works wherever a displacement function ``u(points)`` is expected.

    Attributes
    ----------
    translation : ndarray, shape (ndim,)
        ``(t_x, t_y[, t_z])`` in pixels; material at ``x`` in the reference
        image is at ``x + translation`` in the deformed one. Flattened to a
        float vector on construction.
    """

    translation: np.ndarray

    def __post_init__(self):
        self.translation = np.asarray(self.translation, float).ravel()

    def scaled(self, factor: float) -> PreAlignment:
        """Return the translation expressed in another pixel size.

        Multiplies the translation by ``factor``: use ``1 / b`` to go to images
        binned by ``b``, and ``b`` to come back to full resolution.
        """
        return PreAlignment(self.translation * factor)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Displacement at ``points`` (n, ndim): an (n, ndim) array with the
        translation on every row."""
        return np.broadcast_to(self.translation, np.shape(points)).copy()

    def __repr__(self) -> str:
        t = ", ".join(f"{a}={v:+.2f}" for a, v in zip(_AXES, self.translation))
        return f"PreAlignment({t} px)"


def phase_translation(f: np.ndarray, g: np.ndarray, upsample: int = 10) -> np.ndarray:
    """Estimate the translation ``t`` with ``f(x) = g(x + t)`` by phase correlation.

    Both images are mean-subtracted and tapered with a Tukey window first: the
    FFT treats them as periodic, and without the taper the jump at the borders
    dominates and pulls the estimate towards zero.

    Parameters
    ----------
    f, g : ndarray
        Reference and deformed images, same shape (2D or 3D, array order).
    upsample : int
        Sub-pixel precision: the peak is refined to ``1/upsample`` pixel
        (:func:`skimage.registration.phase_cross_correlation`).

    Returns
    -------
    ndarray, shape (ndim,)
        ``(t_x, t_y[, t_z])`` in pixels (reversed from array order). Only
        reliable for shifts well below half the image size, since the
        correlation is periodic.
    """
    from scipy.signal.windows import tukey
    from skimage.registration import phase_cross_correlation

    w = np.ones(f.shape, np.float32)
    for ax, n in enumerate(f.shape):
        s = [1] * f.ndim
        s[ax] = n
        w = w * tukey(n, 0.5).astype(np.float32).reshape(s)
    shift, _, _ = phase_cross_correlation((f - f.mean()) * w, (g - g.mean()) * w, upsample_factor=upsample)
    return -np.asarray(shift, float)[::-1]


def auto_translation(ref, deformed, binning: int = 1, upsample: int = 10) -> np.ndarray:
    """Estimate the rigid translation between two whole images by FFT phase correlation.

    Parameters
    ----------
    ref, deformed : ndarray or Image
        Reference and deformed images, same shape (2D or 3D).
    binning : int
        If > 1, both images are block-averaged by this factor first (much
        faster on large volumes, at the cost of precision); the result is
        still returned in full-resolution pixels.
    upsample : int
        Sub-pixel precision factor, in (binned) pixels.

    Returns
    -------
    ndarray, shape (ndim,)
        ``(t_x, t_y[, t_z])`` in pixels: material at ``x`` in ``ref`` is at
        ``x + t`` in ``deformed``.
    """
    from ..image.processing import bin_image

    f, g = _array(ref), _array(deformed)
    if binning > 1:
        f, g = bin_image(f, binning), bin_image(g, binning)
    return phase_translation(f, g, upsample) * binning


def slice_pair(ref, deformed, translation, axis: int = 0, index: int | None = None):
    """Extract matching 2D sections of ``ref`` and of the translated ``deformed``.

    The ``ref`` section is the plane ``index`` normal to array ``axis``. The
    ``deformed`` section is that same plane sampled at ``x + translation``
    (bilinear/trilinear interpolation), so if the translation is right the two
    sections show the same material.

    Parameters
    ----------
    ref, deformed : ndarray or Image
        Images of the same shape, 2D or 3D.
    translation : array-like, shape (ndim,)
        ``(t_x, t_y[, t_z])`` in pixels.
    axis : int
        Array axis normal to the section (0 = z, 1 = y, 2 = x for a
        ``[z, y, x]`` volume).
    index : int, optional
        Position of the section along ``axis``; default: the middle.

    Returns
    -------
    fs, gs : ndarray
        Two 2D float32 arrays of the same shape. ``gs`` is NaN where the
        shifted plane leaves ``deformed``.

    Notes
    -----
    For a 2D image the whole image is returned and ``axis`` / ``index`` are
    ignored.
    """
    f, g = _array(ref), _array(deformed)
    t = np.asarray(translation, float)[::-1]  # array order (z, y, x)
    if f.ndim == 2:
        grid = np.mgrid[: f.shape[0], : f.shape[1]].astype(np.float32)
        coords = grid + t[:, None, None]
        return f, ndi.map_coordinates(g, coords, order=1, mode="constant", cval=np.nan)
    index = f.shape[axis] // 2 if index is None else int(index)
    fs = np.take(f, index, axis=axis)
    other = [a for a in range(3) if a != axis]
    ii, jj = np.mgrid[: f.shape[other[0]], : f.shape[other[1]]].astype(np.float32)
    coords = np.empty((3, *ii.shape), np.float32)
    coords[axis] = index + t[axis]
    coords[other[0]] = ii + t[other[0]]
    coords[other[1]] = jj + t[other[1]]
    return fs, ndi.map_coordinates(g, coords, order=1, mode="constant", cval=np.nan)


def _panels(f: np.ndarray):
    """Layout of the comparison panels for an image of ``f.ndim`` dimensions.

    Returns a list of ``(axis, title, xlabel, ylabel)``: one panel with
    ``axis=None`` for a 2D image, three orthogonal sections (normal to z, y
    and x) for a volume.
    """
    if f.ndim == 2:
        return [(None, "image", "x", "y")]
    return [(0, "z", "x", "y"), (1, "y", "x", "z"), (2, "x", "y", "z")]


def render_alignment(ref, deformed, translation, mode: str = "overlay", indices=None,
                     limits=None, figsize=None, dpi: int = 80):
    """Draw ``ref`` and the translated ``deformed`` together, to judge an alignment visually.

    Shows the whole image in 2D, or three orthogonal sections in 3D (see
    :func:`slice_pair`). Each image is first scaled to 0-1 with ``limits``.

    Parameters
    ----------
    ref, deformed : ndarray or Image
        Images of the same shape, 2D or 3D.
    translation : array-like, shape (ndim,)
        ``(t_x, t_y[, t_z])`` in pixels.
    mode : {"overlay", "difference", "checkerboard"}
        ``"overlay"``: ref in magenta, deformed in green, so matching
        structures look grey and misaligned ones coloured; dim grey where the
        shifted plane leaves the deformed image. ``"difference"``:
        ``ref - deformed`` on a blue-red scale (white = match).
        ``"checkerboard"``: alternating tiles of each image (edges should
        continue across tiles).
    indices : sequence of int, optional
        Section index per array axis ``(z, y, x)`` (3D only); default: the
        middle of each axis.
    limits : ((lo_f, hi_f), (lo_g, hi_g)), optional
        Grey levels of each image mapped to 0 and 1; default: the 1st and
        99th percentiles.
    figsize : tuple, optional
        Figure size in inches; default ~4.6 in per panel.
    dpi : int
        Figure resolution.

    Returns
    -------
    matplotlib.figure.Figure
        A detached figure (not managed by pyplot): display it, or save it
        with ``fig.savefig``.

    Raises
    ------
    ValueError
        If ``mode`` is unknown.
    """
    from matplotlib.figure import Figure

    f, g = _array(ref), _array(deformed)
    if limits is None:
        limits = _limits(f), _limits(g)
    (lf, hf), (lg, hg) = limits
    panels = _panels(f)
    fig = Figure(figsize=figsize or (4.6 * len(panels), 4.6), dpi=dpi, constrained_layout=True)
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    for ax, (axis, name, xl, yl) in zip(axes, panels):
        idx = None if axis is None else (f.shape[axis] // 2 if indices is None else indices[axis])
        fs, gs = slice_pair(f, g, translation, axis or 0, idx)
        a = np.clip((fs - lf) / (hf - lf + 1e-12), 0, 1)
        b = np.clip((gs - lg) / (hg - lg + 1e-12), 0, 1)
        if mode == "overlay":
            rgb = np.stack([a, np.nan_to_num(b), a], -1)
            rgb[~np.isfinite(b)] = 0.35 * a[~np.isfinite(b), None]  # no deformed data: dim grey
            ax.imshow(rgb, origin="upper", interpolation="nearest")
        elif mode == "difference":
            ax.imshow(a - b, cmap="RdBu_r", vmin=-1, vmax=1, origin="upper", interpolation="nearest")
        elif mode == "checkerboard":
            n = max(min(a.shape) // 8, 4)
            ii, jj = np.indices(a.shape)
            ax.imshow(np.where(((ii // n + jj // n) % 2) == 0, a, b), cmap="gray", vmin=0, vmax=1,
                      origin="upper", interpolation="nearest")
        else:
            raise ValueError(f"mode must be overlay, difference or checkerboard, not {mode!r}")
        if axis is not None:
            ax.set_title(f"{name} = {idx}")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.tick_params(labelsize=7)
    t = ", ".join(f"{a} {v:+.2f}" for a, v in zip(_AXES, np.asarray(translation, float)))
    fig.suptitle(f"translation: {t} px   ({mode})", fontsize=10)
    return fig


def _limits(a: np.ndarray) -> tuple[float, float]:
    """Display range of ``a``: its 1st and 99th percentiles, estimated on a
    subsample of at most ~200k values (NaNs ignored)."""
    s = a.ravel()[:: max(a.size // 200_000, 1)]
    lo, hi = np.nanpercentile(s, [1, 99])
    return float(lo), float(hi)


class PreAligner:
    """Widget to find a rigid translation by hand in a Jupyter notebook (needs ``ipywidgets``).

    Shows the middle sections of ``ref`` with ``deformed`` sampled at
    ``x + translation`` (see :func:`render_alignment`), with sliders for the
    translation (and, in 3D, for the section positions, to check elsewhere),
    buttons for the FFT estimate and a reset, and the RMS mismatch of the
    shown sections. Put it last in a cell, or call :meth:`show`. Then pass it
    as ``correlate(..., warm_start=aligner)``, or read
    ``aligner.translation`` / ``aligner.result``.

    Parameters
    ----------
    ref, deformed : ndarray or Image
        Images of the same shape, 2D or 3D.
    translation : array-like, shape (ndim,), optional
        Starting value ``(t_x, t_y[, t_z])`` in pixels; default zero.
    auto : bool
        Start from the FFT estimate (:func:`auto_translation`) instead of
        ``translation``.
    max_shift : float or array-like, optional
        Slider range ``[-max_shift, max_shift]`` in pixels, scalar or per axis
        ``(x, y[, z])``; default a quarter of the image size. Widened if the
        starting value does not fit.
    step : float
        Slider step in pixels.
    mode : {"overlay", "difference", "checkerboard"}
        Initial display mode.
    binning_auto : int
        Binning used by the FFT estimate (``auto`` and the "Auto" button).

    Attributes
    ----------
    widget : ipywidgets.VBox
        The whole interface, to embed in another layout.

    Raises
    ------
    ValueError
        If the images differ in shape or are not 2D/3D.
    """

    def __init__(self, ref, deformed, translation=None, auto: bool = False, max_shift=None,
                 step: float = 0.5, mode: str = "overlay", binning_auto: int = 1):
        self.f, self.g = _array(ref), _array(deformed)
        if self.f.shape != self.g.shape:
            raise ValueError("ref and deformed must have the same shape")
        if self.f.ndim not in (2, 3):
            raise ValueError("2D or 3D images only")
        self.ndim = self.f.ndim
        self._limits = (_limits(self.f), _limits(self.g))
        self._binning_auto = binning_auto
        if auto:
            translation = auto_translation(self.f, self.g, binning_auto)
        t0 = np.zeros(self.ndim) if translation is None else np.asarray(translation, float)
        size = np.array(self.f.shape[::-1], float)  # (x, y, z)
        max_shift = np.broadcast_to(size / 4 if max_shift is None else max_shift, (self.ndim,))
        max_shift = np.maximum(max_shift, np.abs(t0) + step)
        self._build(t0, max_shift, step, mode)

    # ------------------------------------------------------------------ widgets
    def _build(self, t0, max_shift, step, mode):
        """Create the sliders, buttons and image widget, wire their callbacks,
        and draw the first view."""
        import ipywidgets as w

        lay = w.Layout(width="420px")
        self._sliders = [
            w.FloatSlider(value=float(v), min=-float(m), max=float(m), step=step, description=f"u_{a}",
                          continuous_update=False, readout_format=".2f", layout=lay)
            for a, v, m in zip(_AXES, t0, max_shift)
        ]
        self._index = []
        if self.ndim == 3:
            self._index = [
                w.IntSlider(value=n // 2, min=0, max=n - 1, description=f"{a} slice",
                            continuous_update=False, layout=lay)
                for a, n in zip("zyx", self.f.shape)
            ]
        self._mode = w.ToggleButtons(options=["overlay", "difference", "checkerboard"], value=mode)
        auto_b = w.Button(description="Auto (FFT)", tooltip="phase correlation of the whole images")
        reset_b = w.Button(description="Reset")
        auto_b.on_click(lambda _: self._set(auto_translation(self.f, self.g, self._binning_auto)))
        reset_b.on_click(lambda _: self._set(np.zeros(self.ndim)))
        self._image = w.Image(format="png")
        self._label = w.HTML()
        for c in [*self._sliders, *self._index, self._mode]:
            c.observe(lambda _: self._update(), names="value")
        controls = w.VBox([
            w.HTML("<b>translation</b> (material at x in ref is at x + u in deformed)"),
            *self._sliders,
            w.HBox([auto_b, reset_b]),
            *([w.HTML("<b>slices</b>"), *self._index] if self._index else []),
            self._mode,
            self._label,
        ])
        self.widget = w.VBox([controls, self._image])
        self._update()

    def _set(self, t):
        """Move the translation sliders to ``t`` (widening their range if
        needed) and redraw once."""
        t =np.asarray(t, float)
        for s, v in zip(self._sliders, t):
            s.max = max(s.max, abs(v) + s.step)
            s.min = -s.max
        # set values without one redraw per slider
        self._hold = True
        for s, v in zip(self._sliders, t):
            s.value = float(v)
        self._hold = False
        self._update()

    def _update(self):
        """Re-render the figure and the mismatch label from the current
        widget values (skipped while :meth:`_set` is moving the sliders)."""
        if getattr(self, "_hold", False):
            return
        indices = [s.value for s in self._index] if self._index else None
        fig = render_alignment(self.f, self.g, self.translation, self._mode.value, indices,
                               self._limits)
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        self._image.value = buf.getvalue()
        rms = self.mismatch()
        self._label.value = f"mid-slice RMS mismatch: <b>{rms:.4f}</b> (lower is better)"

    # ------------------------------------------------------------------ API
    @property
    def translation(self) -> np.ndarray:
        """Current translation ``(t_x, t_y[, t_z])`` in pixels, read from the
        sliders. Assigning to it moves the sliders and redraws."""
        return np.array([s.value for s in self._sliders], float)

    @translation.setter
    def translation(self, t):
        self._set(t)

    @property
    def result(self) -> PreAlignment:
        """Snapshot of the current translation as a :class:`PreAlignment`
        (does not follow later slider changes)."""
        return PreAlignment(self.translation)

    def mismatch(self) -> float:
        """RMS difference between ``ref`` and the shifted ``deformed`` on the shown sections.

        Both images are scaled to 0-1 with the display limits first; points
        where the shifted plane leaves ``deformed`` are ignored. Lower is
        better; NaN if no point overlaps.
        """
        (lf, hf), (lg, hg) = self._limits
        indices = [s.value for s in self._index] if self._index else [None] * 3
        err = []
        for axis, *_ in _panels(self.f):
            fs, gs = slice_pair(self.f, self.g, self.translation, axis or 0,
                                None if axis is None else indices[axis])
            d = (fs - lf) / (hf - lf + 1e-12) - (gs - lg) / (hg - lg + 1e-12)
            err.append(d[np.isfinite(d)])
        e = np.concatenate(err)
        return float(np.sqrt(np.mean(e**2))) if e.size else float("nan")

    def show(self):
        """Display the widget in the current notebook cell output."""
        from IPython.display import display

        display(self.widget)

    def _ipython_display_(self):
        """Let Jupyter show the widget when the object ends a cell."""
        self.show()

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Displacement at ``points`` (n, ndim) for the current translation,
        so the aligner itself can be passed as ``warm_start``."""
        return self.result(points)

    def __repr__(self) -> str:
        return f"PreAligner({self.result!r})"
