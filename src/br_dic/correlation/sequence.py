"""Streaming correlation over a time-ordered sequence of images.

Every frame is correlated against a fixed reference (frame 0, or the most
recent re-reference frame if ``residual_threshold`` triggers one), using the
previous step's result as ``warm_start`` for the next. On a re-reference the
mesh is moved with the material (its nodes displaced to where they are in the
new reference frame), and every step also reports the total displacement since
frame 0 on the original mesh (:attr:`SequenceStep.U_total`). At most one reference
and one deformed frame are held in memory at a time -- frames are streamed in
one at a time from disk and dropped as soon as their :class:`DICResult` has
been produced, so the memory footprint does not grow with the sequence
length.

Two things keep the per-frame cost down:

* the reference-only part of the setup (integration points, reference
  gradients, the constant Gauss-Newton matrix and its factorisation, see
  :class:`ReferenceSetup`) is built once per reference and reused by every
  frame correlated against it (``reuse_setup``);
* frames that start from the previous step's result run only the finest
  ``warm_scales`` pyramid levels: the coarse levels exist to capture large
  motions, which the warm start already accounts for. The first frame, and
  the first frame after a re-reference, still run all ``scales``;
* the FFT rigid initial guess (``init_translation``) is only computed for the
  first frame. Later frames start from the previous result, or from zero
  right after a re-reference (the mesh then already follows the material).

>>> steps = correlate_sequence(sorted(glob.glob("frame_*.npy")), mesh, scales=3)
>>> for step in steps:
...     save_result(f"out/step_{step.index:04d}.h5", step.result,
...                  attrs={"reference_index": step.reference_index})
...     save_result(f"out/total_{step.index:04d}.h5", mesh=mesh, U=step.U_total)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from ..image.io import load_image
from ..image.processing import bin_image
from ..image.processing import normalize as _normalize
from ..meshing.mesh import Mesh
from .dic import DIC, DICOptions, DICResult, ReferenceSetup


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
        Correlation of this frame against the frame at ``reference_index``,
        on the mesh as it sits in that reference frame (``result.mesh``: the
        input mesh before any re-reference, then the mesh moved with the
        material). ``result.U`` is the displacement from the reference frame,
        and the residual is in that frame's pixel coordinates.
    reference_index : int
        Index of the reference frame this step was correlated against (0
        unless re-referencing has occurred).
    U_total : ndarray, shape (n_dofs,)
        Total displacement since frame 0 at the nodes of the *input* mesh
        (component-blocked, like ``result.U``). The same as ``result.U``
        until the first re-reference; afterwards, the reference frame's total
        displacement plus ``result.U``. Use it with the input mesh for strains
        relative to frame 0 (e.g. ``strain(mesh, step.U_total, "hencky")``).
    """

    index: int
    path: Path
    result: DICResult
    reference_index: int
    U_total: np.ndarray


def _load_frame(path: str | Path, bin_factor: int, normalize: bool) -> np.ndarray:
    a = load_image(path).astype(np.float32, copy=False)
    if bin_factor > 1:
        a = bin_image(a, factor=bin_factor)
    if normalize:
        a = _normalize(a)
    return a


def _inverted_cells(mesh0: Mesh, mesh1: Mesh) -> int:
    """Number of cells whose Jacobian changes sign at some Gauss point
    between ``mesh0`` and ``mesh1`` (same connectivity): elements turned
    inside out by the displacement that maps one onto the other."""
    from ..meshing.elements import ELEMENTS

    n = 0
    for name in mesh0.cells:
        xi, _ = ELEMENTS[name].gauss
        _, d0 = mesh0.shape_gradients(name, xi)
        _, d1 = mesh1.shape_gradients(name, xi)
        n += int(np.count_nonzero(np.any(np.sign(d0) != np.sign(d1), axis=1)))
    return n


def correlate_sequence(
    paths: Sequence[str | Path],
    mesh: Mesh,
    options: DICOptions | None = None,
    *,
    bin_factor: int = 1,
    normalize: bool = True,
    residual_threshold: float | None = None,
    warm_scales: int | None = 1,
    reuse_setup: bool = True,
    monitor=None,
    **kw,
) -> Iterator[SequenceStep]:
    """Correlate a time-ordered image sequence against a fixed reference.

    Frame 0 is the reference; every later frame is correlated against it
    (not against its predecessor), with the previous step's result passed as
    ``warm_start`` so the solver starts close to the answer without any
    error accumulating between steps -- unlike frame-to-frame (incremental)
    correlation, each step is an independent, exact measurement.

    With ``residual_threshold``, a frame that correlates badly becomes the new
    reference. The mesh is then moved with the material: node ``a`` is placed
    at ``X_a + u_total(X_a)``, where it sits in the new reference frame, with
    the same connectivity. The following frames are correlated on that mesh,
    and since its nodes are material points, their total displacement since
    frame 0 is simply the reference's total plus the new increment, node by
    node (:attr:`SequenceStep.U_total`). Displacements are only composed at
    the nodes: inside the elements the composed field is the FE interpolation
    of the nodal sums.

    Only ever holds a reference frame and the current deformed frame in
    memory: frames are loaded one at a time through :func:`load_image`
    (memory-mapped for ``.npy``) and discarded once their result has been
    yielded.

    Parameters
    ----------
    paths : sequence of str or Path
        Frames in time order; ``paths[0]`` is the initial reference.
    mesh : Mesh
        Mesh in the (binned) pixel coordinates of frame 0, built once. It is
        never modified: a moved copy is made on each re-reference.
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
        value becomes the new reference for subsequent frames, to recover from
        decorrelation at large cumulative deformation: the mesh is moved to
        the frame's deformed configuration, and the next frame starts from zero
        displacement (no FFT guess) with all ``scales``. A warning is issued
        if the move turns elements inside out (e.g. across an opening crack);
        the correlation goes on, but those elements are unreliable. Off by
        default: for sequences with small to moderate total strain, plain
        fixed-reference correlation is simpler and never needs it.
    warm_scales : int or None
        Number of pyramid levels (finest first) for frames that start from the
        previous step's result; capped at ``scales``. Default 1: full
        resolution only. The first frame, and the first one after a
        re-reference, have no previous result to start from and run all
        ``scales``. ``None``
        runs all ``scales`` on every frame. Raise it if the motion between
        consecutive frames is larger than the speckle / texture size.
    reuse_setup : bool
        If True (default), build the reference-only data (see
        :class:`ReferenceSetup`) once per reference and reuse it for every
        frame correlated against it, instead of rebuilding it per frame.
        Costs the memory of the kept levels: all ``scales`` levels during
        the first frame after each (re)reference, then only the
        ``warm_scales`` finest. The results are identical either way.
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
        ``init_translation`` only applies to the first frame.

    Yields
    ------
    SequenceStep
        One per frame after the first, in order. Persist ``step.result``
        (and ``step.U_total`` if re-referencing is on) immediately (e.g. with
        :func:`br_dic.postprocessing.io.save_result`) rather than collecting
        steps in a list, to keep the whole run's memory bounded.
    """
    if len(paths) < 2:
        raise ValueError("need at least a reference and one deformed frame")
    if bin_factor < 1:
        raise ValueError(f"bin_factor must be >= 1, got {bin_factor}")
    if warm_scales is not None and warm_scales < 1:
        raise ValueError(f"warm_scales must be >= 1 or None, got {warm_scales}")

    opts = replace(options) if options is not None else DICOptions()  # copy: never edit the caller's
    for k, v in kw.items():
        if not hasattr(opts, k):
            raise TypeError(f"unknown option {k!r}")
        setattr(opts, k, v)
    if monitor is not None:
        if opts.callback is not None:
            raise ValueError("give callback or monitor, not both")
        opts.callback = monitor

    # first frame: as given. First frame after a re-reference: all scales, but no
    # FFT guess (the moved mesh already follows the material). Warm-started
    # frames: fewer pyramid levels (init_translation is ignored with a warm start).
    n_warm = opts.scales if warm_scales is None else min(int(warm_scales), int(opts.scales))
    opts_warm = replace(opts, scales=n_warm)
    opts_reref = replace(opts, init_translation=False)

    ref_index = 0
    ref = _load_frame(paths[0], bin_factor, normalize)
    ref_mesh = mesh  # the mesh where it sits in the reference frame
    U_ref = np.zeros(mesh.n_dofs)  # total displacement of the reference frame since frame 0
    setup = ReferenceSetup(ref, ref_mesh, opts) if reuse_setup else None

    warm_start = None
    for i in range(1, len(paths)):
        path = Path(paths[i])
        deformed = _load_frame(path, bin_factor, normalize)

        if warm_start is not None:
            o = opts_warm
        else:
            o = opts if ref_index == 0 else opts_reref
        result = DIC(ref, deformed, ref_mesh, o).run(warm_start=warm_start, setup=setup)
        if warm_start is None and setup is not None:
            setup.prune(n_warm)  # coarse levels are only needed by the first frame of a reference
        U_total = U_ref + result.U  # ref_mesh nodes are material points: compose node by node
        yield SequenceStep(index=i, path=path, result=result, reference_index=ref_index, U_total=U_total)

        warm_start = result
        if residual_threshold is not None and result.residual_rms() > residual_threshold:
            ref_index = i
            ref = deformed  # already loaded/binned/normalized: no need to reload
            U_ref = U_total
            new_mesh = Mesh(mesh.nodes + mesh.nodal(U_total), mesh.cells)
            n_inv = _inverted_cells(mesh, new_mesh)
            if n_inv:
                warnings.warn(
                    f"re-reference at frame {i}: {n_inv} of {mesh.n_cells} elements are inverted "
                    "in the deformed configuration; results on them are unreliable",
                    RuntimeWarning, stacklevel=2,
                )
            ref_mesh = new_mesh
            warm_start = None
            if reuse_setup:
                setup = None  # free the old reference's data before building the new one
                setup = ReferenceSetup(ref, ref_mesh, opts_reref)
        del deformed
