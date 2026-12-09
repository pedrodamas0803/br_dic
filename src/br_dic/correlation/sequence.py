"""Streaming correlation over a time-ordered sequence of images.

Every frame is correlated against a fixed reference (frame 0, or the most
recent re-reference frame if ``residual_threshold`` triggers one), using the
previous step's result as ``warm_start`` for the next. At most one reference
and one deformed frame are held in memory at a time -- frames are streamed in
one at a time from disk and dropped as soon as their :class:`DICResult` has
been produced, so the memory footprint does not grow with the sequence
length.

>>> steps = correlate_sequence(sorted(glob.glob("frame_*.npy")), mesh, scales=3)
>>> for step in steps:
...     save_result(f"out/step_{step.index:04d}.h5", step.result,
...                  attrs={"reference_index": step.reference_index})
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from ..image.io import load_image
from ..image.processing import bin_image
from ..image.processing import normalize as _normalize
from ..meshing.mesh import Mesh
from .dic import DIC, DICOptions, DICResult


@dataclass
class SequenceStep:
    """One step of :func:`correlate_sequence`.

    Attributes
    ----------
    index : int
        Position of the deformed frame in the input sequence (1-based: frame
        0 is the initial reference and is never itself a step).
    path : Path
        Path the deformed frame was loaded from.
    result : DICResult
        Correlation of this frame against the frame at ``reference_index``.
    reference_index : int
        Index of the reference frame this step was correlated against (0
        unless re-referencing has occurred).
    """

    index: int
    path: Path
    result: DICResult
    reference_index: int


def _load_frame(path: str | Path, bin_factor: int, normalize: bool) -> np.ndarray:
    a = load_image(path).astype(np.float32, copy=False)
    if bin_factor > 1:
        a = bin_image(a, factor=bin_factor)
    if normalize:
        a = _normalize(a)
    return a


def correlate_sequence(
    paths: Sequence[str | Path],
    mesh: Mesh,
    options: DICOptions | None = None,
    *,
    bin_factor: int = 1,
    normalize: bool = True,
    residual_threshold: float | None = None,
    monitor=None,
    **kw,
) -> Iterator[SequenceStep]:
    """Correlate a time-ordered image sequence against a fixed reference.

    Frame 0 is the reference; every later frame is correlated against it
    (not against its predecessor), with the previous step's result passed as
    ``warm_start`` so the solver starts close to the answer without any
    error accumulating between steps -- unlike frame-to-frame (incremental)
    correlation, each step is an independent, exact measurement.

    Only ever holds a reference frame and the current deformed frame in
    memory: frames are loaded one at a time through :func:`load_image`
    (memory-mapped for ``.npy``) and discarded once their result has been
    yielded.

    Parameters
    ----------
    paths : sequence of str or Path
        Frames in time order; ``paths[0]`` is the initial reference.
    mesh : Mesh
        Mesh in the (binned) reference image's pixel coordinates, built once
        and reused for every pair.
    options : DICOptions, optional
    bin_factor : int
        Box-binning factor (see :func:`bin_image`) applied identically to
        every frame as it is loaded, before normalization or correlation.
        This is a property of the mesh/problem setup and must stay fixed for
        the whole sequence -- it is applied once per frame, never
        recomputed from a frame's own content. Independent of
        ``DICOptions.scales``, which is the *within-pair* multiscale pyramid.
    normalize : bool
        If True (default), apply :func:`br_dic.image.processing.normalize`
        (percentile contrast stretch to ``[0, 1]``) to each frame
        independently, right after binning. Unlike a whole-volume mean/std
        rescale, this is robust to a mesh/ROI covering only a small part of
        the volume (the usual DVC case): percentiles ignore how much of the
        volume is background, where a plain mean/std can be dominated by it
        and crush the ROI's contrast into a numerically poor range. This is
        unrelated to :class:`DICOptions`'s ``brightness_correction``, which
        independently renormalises each pair's images pointwise at every
        Gauss-Newton iteration.
    residual_threshold : float, optional
        If given, a frame whose :meth:`DICResult.residual_rms` exceeds this
        value becomes the new reference for subsequent frames (and the
        ``warm_start`` chain resets), to recover from decorrelation at large
        cumulative deformation. Off by default: for sequences with small to
        moderate total strain, plain fixed-reference correlation is simpler
        and never needs it.
    monitor : ConvergenceMonitor, optional
        Passed as ``callback=`` to every frame's :meth:`DIC.run`, the *same*
        instance each time, so its ``history`` and live plot span the whole
        sequence rather than being reset per frame (:meth:`DIC.run` already
        calls ``monitor.finalize()`` once a frame's solve ends). Mutually
        exclusive with passing ``callback`` directly through ``options`` or
        ``**kw``.
    **kw
        Any :class:`DICOptions` field, merged onto ``options`` (or onto the
        defaults if ``options`` is not given) the same way :class:`DIC` does.

    Yields
    ------
    SequenceStep
        One per frame after the first, in order. Persist ``step.result``
        immediately (e.g. with
        :func:`br_dic.postprocessing.io.save_result`) rather than collecting
        steps in a list, to keep the whole run's memory bounded.
    """
    if len(paths) < 2:
        raise ValueError("need at least a reference and one deformed frame")
    if bin_factor < 1:
        raise ValueError(f"bin_factor must be >= 1, got {bin_factor}")

    opts = replace(options) if options is not None else DICOptions()  # copy: never edit the caller's
    for k, v in kw.items():
        if not hasattr(opts, k):
            raise TypeError(f"unknown option {k!r}")
        setattr(opts, k, v)
    if monitor is not None:
        if opts.callback is not None:
            raise ValueError("give callback or monitor, not both")
        opts.callback = monitor

    ref_index = 0
    ref = _load_frame(paths[0], bin_factor, normalize)

    warm_start = None
    for i in range(1, len(paths)):
        path = Path(paths[i])
        deformed = _load_frame(path, bin_factor, normalize)

        result = DIC(ref, deformed, mesh, opts).run(warm_start=warm_start)
        yield SequenceStep(index=i, path=path, result=result, reference_index=ref_index)

        warm_start = result
        if residual_threshold is not None and result.residual_rms() > residual_threshold:
            ref_index = i
            ref = deformed  # already loaded/binned/normalized: no need to reload
            warm_start = None
        del deformed
