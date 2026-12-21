"""Global (finite-element) digital image / volume correlation.

Minimises, over the nodal displacements ``U``,

    sum_p w_p [ f(x_p) - g(x_p + u(x_p)) ]^2  +  a  U^T L U

with a modified Gauss-Newton scheme (Hessian built once from the gradient of
the reference image ``f``), optionally on a coarse-to-fine pyramid, as in
UFreckles / pyxel. The same code handles 2D DIC and 3D DVC.

Hardware: point-wise work (interpolation of ``g``, sparse products with the
``(n_points x n_nodes)`` interpolation matrix) runs on the GPU through CuPy when
available, else on the CPU (Numba-parallel for linear interpolation). The FE
system is factorised once on the CPU (MKL PARDISO when installed).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp

from ..backend import Backend, get_backend, to_numpy
from ..image.image import Image
from ..image.processing import bin_image
from ..meshing.mesh import IntegrationData, Mesh
from .regularization import plane_wave_weight, regularization_operator
from .solvers import SparseSolver


@dataclass
class DICOptions:
    """Settings of :class:`DIC` (also accepted as keyword arguments by
    :func:`correlate` and :class:`DIC`).

    Attributes
    ----------
    max_iter : int
        Maximum number of Gauss-Newton iterations *per pyramid level*.
    tol : float
        Convergence threshold on ``|dU| / |U|``, the norm of the update over
        the norm of the current DOF vector. A level also stops when the
        largest update component falls below ``1e-5`` pixel (of that level).
    stable_iters : int
        Require ``tol`` (or the ``1e-5`` px criterion) to hold for this many
        *consecutive* iterations before declaring convergence, instead of
        stopping at the first iteration that meets it. Guards against a
        single noisy iteration (e.g. a small oscillation under
        regularisation) triggering a premature stop. 1 (default) keeps the
        original one-shot behaviour.
    regularization : {None, "tikhonov", "laplacian", "equilibrium_gap"}
        Penalty added to the image term on the finest level (see
        :mod:`br_dic.correlation.regularization`). ``"eg"`` is accepted as an
        alias of ``"equilibrium_gap"``. ``None`` gives plain FE-DIC.
    reg_length : float, optional
        Regularisation length ``l0`` in full-resolution pixels: displacement
        waves shorter than ``l0`` are damped, longer ones are left to the
        images. Required when ``regularization`` is set.
    nu : float
        Poisson's ratio of the isotropic elastic model used by
        ``"equilibrium_gap"``.
    plane_stress : bool
        2D only, ``"equilibrium_gap"`` only: plane-stress (``True``) or
        plane-strain (``False``) elasticity.
    scales : int
        Number of pyramid levels; 1 disables the multiscale scheme. Level
        ``s`` uses both images binned by ``2**s``; the solve goes from the
        coarsest level to full resolution, each level starting from the
        previous one's result.
    coarse_reg_length : float, optional
        Regularisation length (in full-resolution pixels) used on the coarse
        levels only (``s > 0``), to stabilise them. Defaults to
        ``max(reg_length, 8 * mean element edge length)``. The coarse levels
        are always regularised: with ``regularization`` if set, else with
        Tikhonov. The finest level uses ``regularization``/``reg_length`` only.
    interp_order : int
        Spline order of the grey-level interpolation: 1 (linear) or 3 (cubic
        B-spline, recommended for sub-pixel accuracy). See :class:`Image`.
    density : float
        Integration points per pixel length along each element side: each
        element is sampled on a sub-grid of ``ceil(diameter * density)`` points
        per direction. 1 is about one point per pixel.
    brightness_correction : bool
        Normalise both images to zero mean and unit standard deviation over
        the integration points (ZNSSD-like). Makes the result insensitive to
        affine grey-level changes (brightness / contrast) between the images.
    init_translation : bool
        Without a warm start, initialise the displacement with the rigid
        translation of the mesh bounding box found by FFT phase correlation
        (:func:`fft_translation`). Ignored when a warm start is given.
        Default ``True``; set ``False`` to start from zero displacement.
    solver : {"auto", "pardiso", "splu", "cg"}
        Linear solver for the (constant) system matrix, see
        :class:`SparseSolver`.
    device : {None, "auto", "cpu", "gpu"}
        Where point-wise work runs; ``None`` uses :func:`get_backend`'s default.
    verbose : bool
        Print setup information and a per-iteration convergence table (the
        columns are the :attr:`DICResult.history` entries).
    callback : callable, optional
        ``callback(info: dict)`` called after every Gauss-Newton iteration with
        that iteration's history entry (``scale``, ``iter``, ``residual_rms``,
        ...) plus ``"U"``, the current DOF vector in full-resolution pixels.
        Returning ``True`` stops the current level (the next, finer level
        still runs). If the callback also has a ``finalize()`` method, it is
        called once after the last level. :class:`ConvergenceMonitor` is a
        ready-made live plot.
    """

    max_iter: int = 50
    tol: float = 1e-3
    stable_iters: int = 1
    regularization: str | None = None
    reg_length: float | None = None
    nu: float = 0.3
    plane_stress: bool = True
    scales: int = 1
    coarse_reg_length: float | None = None
    interp_order: int = 3
    density: float = 1.0
    brightness_correction: bool = True
    init_translation: bool = True
    solver: str = "auto"
    device: str | None = None
    verbose: bool = True
    callback: Callable[[dict], bool | None] | None = None


@dataclass
class DICResult:
    """Output of :meth:`DIC.run` / :func:`correlate`.

    Attributes
    ----------
    mesh : Mesh
        The mesh the displacements are defined on (full-resolution pixels).
    U : ndarray, shape (n_dofs,)
        Nodal displacements in pixels, component-blocked
        (``[u_x(all nodes), u_y(all nodes)[, u_z(all nodes)]]``); see
        :attr:`displacement` for the ``(n_nodes, ndim)`` view.
    converged : bool
        Whether the *finest* level met the convergence criterion (rather than
        hitting ``max_iter`` or being stopped by the callback).
    iterations : int
        Number of Gauss-Newton iterations of the *finest* level only;
        ``len(history)`` is the total over all levels.
    history : list of dict
        One entry per iteration, all levels in order (see below).
    coords : ndarray, shape (n_points, ndim)
        Integration points of the finest level, in reference-image pixel
        coordinates ``(x, y[, z])``. Points outside the reference image are
        not included.
    residual : ndarray, shape (n_points,)
        Final grey-level residual ``f(x) - g(x + u(x))`` at ``coords``
        (normalised grey levels if ``brightness_correction``).
    weights : ndarray, shape (n_points,)
        Integration weights (area / volume in pixels) of ``coords``.
    image_shape : tuple of int
        Shape of the reference image, used to rebuild residual maps.

    Notes
    -----
    Keys of each ``history`` entry:

    * ``scale``, ``iter`` : pyramid level (0 = full resolution), iteration number;
    * ``residual_rms`` : weighted RMS of ``f - g(x + u)`` (normalised grey levels)
      at the start of the iteration;
    * ``residual_rel`` : ``residual_rms`` over its value at the first iteration
      of the scale;
    * ``cost``, ``reg_cost`` : total functional and its regularisation part,
      divided by the sum of the weights (so ``cost = residual_rms**2 + reg_cost``);
    * ``grad_rel`` : norm of the functional's gradient (Gauss-Newton right-hand
      side) over its value at the first iteration of the scale;
    * ``dU_rel``, ``dU_max`` : relative norm of the update and its largest nodal
      component in full-resolution pixels;
    * ``n_out`` : integration points mapped outside the deformed image;
    * ``time`` : wall time of the iteration in seconds.
    """

    mesh: Mesh
    U: np.ndarray
    converged: bool
    iterations: int
    history: list[dict] = field(default_factory=list)
    coords: np.ndarray | None = None  # integration points (reference config)
    residual: np.ndarray | None = None  # f - g(x+u) at those points (normalised grey levels)
    weights: np.ndarray | None = None
    image_shape: tuple[int, ...] | None = None

    @property
    def displacement(self) -> np.ndarray:
        """Nodal displacements as an ``(n_nodes, ndim)`` array, in pixels, with
        columns ``(u_x, u_y[, u_z])``. A view of :attr:`U`, not a copy."""
        return self.mesh.nodal(self.U)

    def residual_rms(self) -> float:
        """Weighted RMS of the final residual, ``sqrt(sum w r^2 / sum w)``.

        A global measure of the correlation quality: ideally close to the
        image noise level (in normalised grey levels when
        ``brightness_correction`` was on).
        """
        w = self.weights
        return float(np.sqrt(np.sum(w * self.residual**2) / np.sum(w)))

    def residual_image(self) -> np.ndarray:
        """Final residual as an image of shape :attr:`image_shape`.

        Each pixel holds the mean residual of the integration points nearest
        to it; pixels with no point (outside the mesh) are NaN. Useful to spot
        where the correlation failed (cracks, out-of-plane motion, lighting
        artefacts...). See :func:`br_dic.postprocessing.residual_image`.
        """
        from ..postprocessing.fields import residual_image

        return residual_image(self.coords, self.residual, self.image_shape)


def fft_translation(f: np.ndarray, g: np.ndarray, mesh: Mesh, upsample: int = 10) -> np.ndarray:
    """Estimate a rigid translation of the region covered by the mesh.

    Both images are cropped to the mesh bounding box (clipped to the image)
    and compared by FFT phase correlation (:func:`phase_translation`).

    Parameters
    ----------
    f, g : ndarray
        Reference and deformed images, same shape, ``[y, x]`` or ``[z, y, x]``.
    mesh : Mesh
        Defines the region of interest.
    upsample : int
        Sub-pixel precision factor: the result is resolved to ``1/upsample``
        pixel.

    Returns
    -------
    ndarray, shape (ndim,)
        Translation ``(t_x, t_y[, t_z])`` in pixels, with the displacement
        convention of the correlation: material at ``x`` in ``f`` is at
        ``x + t`` in ``g``.
    """
    from .prealign import phase_translation

    lo = np.maximum(np.floor(mesh.nodes.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(mesh.nodes.max(0)).astype(int) + 1, np.array(f.shape[::-1]))
    sl = tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1]))
    return phase_translation(f[sl], g[sl], upsample)


def initial_displacement(warm_start, mesh: Mesh) -> np.ndarray:
    """Build the initial DOF vector ``U`` from any supported kind of guess.

    Parameters
    ----------
    warm_start
        One of:

        * a :class:`DICResult` on the same mesh (same nodes), e.g. the
          previous load step; its ``U`` is copied;
        * a callable ``u(points)`` mapping ``(n, ndim)`` reference coordinates
          to ``(n, ndim)`` displacements, evaluated at the mesh nodes; this
          includes :class:`PreAlignment`, :class:`PreAligner`, or a function
          that interpolates a result obtained on another mesh;
        * a translation, shape ``(ndim,)``, applied to every node;
        * nodal displacements, shape ``(n_nodes, ndim)``;
        * a component-blocked DOF vector, shape ``(n_dofs,)``.

        Array shapes are tested in the order listed, so if one shape fits two
        interpretations (only possible for a one-node mesh) the translation
        wins.
    mesh : Mesh
        The mesh the correlation will run on.

    Returns
    -------
    ndarray, shape (n_dofs,)
        A new float array (never a view of the input).

    Raises
    ------
    ValueError
        If a :class:`DICResult` is on a different mesh, if a callable returns
        the wrong shape, or if an array matches none of the shapes above.
    """
    if isinstance(warm_start, DICResult):
        if warm_start.mesh.n_nodes != mesh.n_nodes or not np.allclose(warm_start.mesh.nodes, mesh.nodes):
            raise ValueError("warm_start result is on another mesh: pass result.U on this mesh, "
                             "or a function u(points)")
        return np.asarray(warm_start.U, float).copy()
    if callable(warm_start):
        u = np.asarray(warm_start(mesh.nodes), float)
        if u.shape != (mesh.n_nodes, mesh.ndim):
            raise ValueError(f"warm_start(points) returned {u.shape}, expected {(mesh.n_nodes, mesh.ndim)}")
        return mesh.dof_vector(u)
    a = np.asarray(warm_start, float)
    if a.shape == (mesh.ndim,):
        return mesh.dof_vector(np.broadcast_to(a, (mesh.n_nodes, mesh.ndim)))
    if a.shape == (mesh.n_nodes, mesh.ndim):
        return mesh.dof_vector(a)
    if a.shape == (mesh.n_dofs,):
        return a.copy()
    raise ValueError(f"warm_start of shape {a.shape} matches neither a translation ({mesh.ndim},), "
                     f"nodal displacements {(mesh.n_nodes, mesh.ndim)} nor a DOF vector ({mesh.n_dofs},)")


# DICOptions fields that change the reference-only data of a level: a ReferenceSetup
# can only be reused by a correlation whose options agree with it on all of them.
SETUP_FIELDS = ("density", "interp_order", "brightness_correction", "regularization", "reg_length",
                "coarse_reg_length", "nu", "plane_stress", "solver", "device")


@dataclass
class ReferenceLevel:
    """Data of one pyramid level that depends only on the reference image and
    the mesh, built by :class:`ReferenceSetup` and used by :meth:`DIC._iterate`.

    Attributes
    ----------
    scale, fac : int
        Level index and its binning factor ``2**scale``.
    mesh : Mesh
        The mesh in this level's pixel coordinates.
    integ : IntegrationData
        Integration points inside the reference image (``coords``, ``phi``,
        ``weights``).
    n_dropped : int
        Integration points dropped because they fall outside the reference.
    reg_kind : str or None
        Regularisation used on this level.
    l0 : float or None
        Its length, in full-resolution pixels.
    L, a_reg
        Regularisation operator (or ``None``) and its weight.
    solver : SparseSolver
        Factorisation of ``H + a_reg L``.
    coords_d, phi_d, phiT_d, wgrad_d, fp_d, w_d
        Device copies of the integration coordinates, ``phi`` and its
        transpose, ``w grad f``, the (normalised) reference grey levels and
        the weights.
    wsum : float
        Sum of the weights.
    setup_time : float
        Seconds it took to build the level.
    """

    scale: int
    fac: int
    mesh: Mesh
    integ: IntegrationData
    n_dropped: int
    reg_kind: str | None
    l0: float | None
    L: sp.spmatrix | None
    a_reg: float
    solver: SparseSolver
    coords_d: object
    phi_d: object
    phiT_d: object
    wgrad_d: object
    fp_d: object
    w_d: object
    wsum: float
    setup_time: float


class ReferenceSetup:
    """Reference-only data of every pyramid level, kept to correlate several
    deformed images against one reference without rebuilding it.

    In a correlation most of the setup does not depend on the deformed image:
    the integration points and the interpolation matrix ``phi`` (mesh only),
    the reference grey levels and gradients, the constant Gauss-Newton matrix
    ``H + a L`` and its factorisation (reference and mesh). This object builds
    them once per level, on first use, and :meth:`DIC.run` reuses them when
    given ``setup=``:

    >>> setup = ReferenceSetup(f, mesh, scales=2, regularization="laplacian", reg_length=40)
    >>> for g in frames:
    ...     res = DIC(f, g, mesh, setup.opts).run(setup=setup)

    A level holds the interpolation matrix and the factorisation of the full
    problem at that resolution, so keeping every level costs memory: drop the
    coarse ones with :meth:`prune` once they are no longer needed.

    Parameters
    ----------
    ref : ndarray or Image
        Reference image ``[y, x]`` or volume ``[z, y, x]``. Kept by reference
        (not copied when already float32): do not modify it while the setup is
        in use.
    mesh : Mesh
        Mesh in the reference image's pixel coordinates.
    options : DICOptions, optional
        Settings; only :data:`SETUP_FIELDS` matter here. Copied.
    **kw
        Individual :class:`DICOptions` fields, overriding ``options``.

    Attributes
    ----------
    opts : DICOptions
        The options the levels are built with.
    levels : dict of int to ReferenceLevel
        The levels built so far, by scale.
    """

    def __init__(self, ref, mesh: Mesh, options: DICOptions | None = None, **kw):
        self.opts = replace(options) if options is not None else DICOptions()
        for k, v in kw.items():
            if not hasattr(self.opts, k):
                raise TypeError(f"unknown option {k!r}")
            setattr(self.opts, k, v)
        if self.opts.regularization and not self.opts.reg_length:
            raise ValueError("reg_length is required with regularization")
        self.backend: Backend = get_backend(self.opts.device)
        self.f = to_numpy(ref.pix if isinstance(ref, Image) else ref).astype(np.float32, copy=False)
        if self.f.ndim != mesh.ndim:
            raise ValueError(f"{self.f.ndim}D image with a {mesh.ndim}D mesh")
        self.mesh = mesh
        self.levels: dict[int, ReferenceLevel] = {}

    def check(self, f: np.ndarray, mesh: Mesh, opts: DICOptions) -> None:
        """Raise ``ValueError`` unless a correlation of reference ``f`` on
        ``mesh`` with ``opts`` can reuse this setup: same image shape, same
        mesh nodes and the same :data:`SETUP_FIELDS` options. The grey levels
        of ``f`` are not compared: passing another reference of the same shape
        silently gives wrong results."""
        if f.shape != self.f.shape:
            raise ValueError(f"setup built for an image of shape {self.f.shape}, not {f.shape}")
        if mesh is not self.mesh and (
            mesh.n_nodes != self.mesh.n_nodes or not np.array_equal(mesh.nodes, self.mesh.nodes)
        ):
            raise ValueError("setup built for another mesh")
        diff = [k for k in SETUP_FIELDS if getattr(opts, k) != getattr(self.opts, k)]
        if diff:
            raise ValueError(f"setup built with other values of {', '.join(diff)}")

    def level(self, s: int) -> ReferenceLevel:
        """The data of level ``s``, built now if not held yet."""
        if s not in self.levels:
            self.levels[s] = self._build(s)
        return self.levels[s]

    def prune(self, n_scales: int) -> None:
        """Drop the levels ``s >= n_scales`` to free their memory (they are
        rebuilt if requested again)."""
        for s in [s for s in self.levels if s >= n_scales]:
            del self.levels[s]

    def _build(self, s: int) -> ReferenceLevel:
        """Build level ``s``: bin the reference, place the integration points,
        and assemble and factorise the constant system matrix."""
        o, bk = self.opts, self.backend
        t0 = time.perf_counter()
        fac = 2**s
        mesh = self.mesh.transformed(1.0 / fac, 0.5 / fac - 0.5)
        if s == 0:
            kind, l0 = o.regularization, o.reg_length
        else:  # coarse levels are always regularised, see DICOptions.coarse_reg_length
            kind = o.regularization or "tikhonov"
            l0 = o.coarse_reg_length or max(o.reg_length or 0.0, 8 * self.mesh.element_size())
        F = Image(bin_image(self.f, fac), order=o.interp_order, backend=bk)

        integ: IntegrationData = mesh.integration_points(o.density)
        inside = F.inside(integ.coords)
        n_dropped = int(np.count_nonzero(~inside))
        if n_dropped:
            integ = integ.subset(inside)
        w = integ.weights
        phi = integ.phi
        coords_d = bk.asarray(integ.coords, np.float64)

        fp = to_numpy(F.interp(coords_d)).astype(np.float64)
        grad = to_numpy(F.interp_grad(coords_d)).astype(np.float64)
        del F  # the reference spline is not needed by the iterations
        if o.brightness_correction:
            fm = np.average(fp, weights=w)
            fs = np.sqrt(np.average((fp - fm) ** 2, weights=w))
            fp = (fp - fm) / fs
            grad /= fs

        # Hessian (constant): H_cd = phi^T diag(w g_c g_d) phi
        d = mesh.ndim
        blocks = [[None] * d for _ in range(d)]
        for a in range(d):
            for b in range(a, d):
                Hab = (phi.T @ sp.diags(w * grad[:, a] * grad[:, b]) @ phi).tocsr()
                blocks[a][b] = Hab
                blocks[b][a] = Hab.T if a != b else Hab
        H = sp.bmat(blocks, format="csr")

        L, a_reg = None, 0.0
        l0_s = l0 / fac if l0 else None
        if kind:
            L = regularization_operator(mesh, kind, o.nu, o.plane_stress, l0_s)
            a_reg = plane_wave_weight(H, L, mesh, l0_s)
        A = H + a_reg * L if L is not None else H
        if L is None:  # guard nodes not seen by any pixel
            A = A + sp.identity(A.shape[0]) * 1e-8 * A.diagonal().max()
        solver = SparseSolver(A, o.solver)

        return ReferenceLevel(
            scale=s,
            fac=fac,
            mesh=mesh,
            integ=integ,
            n_dropped=n_dropped,
            reg_kind=kind,
            l0=l0,
            L=L,
            a_reg=a_reg,
            solver=solver,
            coords_d=coords_d,
            phi_d=bk.sparse_matrix(phi),
            phiT_d=bk.sparse_matrix(phi.T),
            wgrad_d=bk.asarray(w[:, None] * grad, np.float64),
            fp_d=bk.asarray(fp),
            w_d=bk.asarray(w),
            wsum=float(w.sum()),
            setup_time=time.perf_counter() - t0,
        )


class DIC:
    """Global finite-element DIC (2D) / DVC (3D) solver.

    Finds the nodal displacements ``U`` such that the deformed image, read at
    the displaced points, matches the reference image:
    ``f(x) ≈ g(x + u(x))`` with ``u(x) = sum_a N_a(x) U_a`` over the mesh
    shape functions. Use :meth:`run` to solve; :func:`correlate` does both
    steps in one call.

    Parameters
    ----------
    ref, deformed : ndarray or Image
        Reference image ``f`` and deformed image ``g``, 2D ``[y, x]`` or 3D
        ``[z, y, x]``, same shape. Converted to float32 NumPy arrays (the
        :class:`Image` interpolation order is not kept: ``interp_order`` is
        used instead). An array already in float32 (e.g. a lazily memory-mapped
        ``.npy`` from :func:`br_dic.image.load_image`) is kept as-is rather than
        copied, so it stays disk-backed until something actually reads it
        (:meth:`run` touches the whole array once per pyramid level, through
        :func:`br_dic.image.processing.bin_image`).
    mesh : Mesh
        Mesh in the reference image's pixel coordinates ``(x, y[, z])``, with
        the same dimension as the images.
    options : DICOptions, optional
        Solver settings; defaults to ``DICOptions()``. Copied, so the object
        passed in is never modified.
    **kw
        Individual :class:`DICOptions` fields, overriding ``options`` (in the
        copy, stored as ``self.opts``).

    Raises
    ------
    ValueError
        If the images differ in shape, do not match the mesh dimension, or if
        ``regularization`` is set without ``reg_length``.
    TypeError
        If a keyword is not a :class:`DICOptions` field.
    """

    def __init__(self, ref, deformed, mesh: Mesh, options: DICOptions | None = None, **kw):
        self.opts = replace(options) if options is not None else DICOptions()  # copy: never edit the caller's
        for k, v in kw.items():
            if not hasattr(self.opts, k):
                raise TypeError(f"unknown option {k!r}")
            setattr(self.opts, k, v)
        self.backend: Backend = get_backend(self.opts.device)
        # copy=False: an array already in float32 (e.g. a memory-mapped .npy) is kept
        # as-is instead of being pulled fully into RAM here, see the class docstring.
        self.f = to_numpy(ref.pix if isinstance(ref, Image) else ref).astype(np.float32, copy=False)
        self.g = to_numpy(deformed.pix if isinstance(deformed, Image) else deformed).astype(np.float32, copy=False)
        if self.f.shape != self.g.shape:
            raise ValueError("reference and deformed images must have the same shape")
        if self.f.ndim != mesh.ndim:
            raise ValueError(f"{self.f.ndim}D images with a {mesh.ndim}D mesh")
        if self.opts.regularization and not self.opts.reg_length:
            raise ValueError("reg_length is required with regularization")
        if int(self.opts.scales) < 1:
            raise ValueError(f"scales must be >= 1 (1 = no multiscale), got {self.opts.scales}")
        if int(self.opts.stable_iters) < 1:
            raise ValueError(f"stable_iters must be >= 1, got {self.opts.stable_iters}")
        self.mesh = mesh

    def _log(self, msg):
        """Print ``msg`` (flushed immediately) if ``verbose`` is on."""
        if self.opts.verbose:
            print(msg, flush=True)

    # ------------------------------------------------------------------ driver
    def run(self, U0: np.ndarray | None = None, warm_start=None,
            setup: ReferenceSetup | None = None) -> DICResult:
        """Run the correlation over all pyramid levels and return the result.

        For each level ``s`` from ``scales - 1`` down to 0, the reference-only
        data of the level (see :class:`ReferenceSetup`) is built, or taken from
        ``setup``, the deformed image is binned by ``2**s``, and
        :meth:`_iterate` runs the Gauss-Newton iterations from the current
        displacement (scaled to that level). The finest level gives the
        returned result.

        Parameters
        ----------
        U0 : ndarray, optional
            Initial DOF vector (older spelling of ``warm_start``; any shape
            accepted by :func:`initial_displacement` works).
        warm_start : optional
            Initial guess, see :func:`initial_displacement`. Without one, the
            guess is the FFT translation (``init_translation``, the default),
            or zero if ``init_translation=False``.
        setup : ReferenceSetup, optional
            Reference-only data (integration points, Hessian, factorisation,
            ...) of the same reference image and mesh, kept from an earlier
            call and reused instead of being rebuilt: pass the same object to
            correlate several deformed images against one reference. Levels it
            does not hold yet are built and added to it. Without it, each level
            is built for this call only and freed once solved.

        Returns
        -------
        DICResult

        Raises
        ------
        ValueError
            If both ``U0`` and ``warm_start`` are given, or if ``setup`` was
            built for another image shape, mesh or setup-related options (see
            :meth:`ReferenceSetup.check`).
        """
        o = self.opts
        mesh = self.mesh
        if U0 is not None and warm_start is not None:
            raise ValueError("give U0 or warm_start, not both")
        if U0 is not None:
            warm_start = np.asarray(U0, float)
        if warm_start is not None:
            U = initial_displacement(warm_start, mesh)
            u = mesh.nodal(U)
            self._log(f"warm start: mean displacement {np.round(u.mean(0), 3)} px"
                      + (" (init_translation ignored)" if o.init_translation else ""))
        else:
            U = np.zeros(mesh.n_dofs)
            if o.init_translation:
                t = fft_translation(self.f, self.g, mesh)
                self._log(f"FFT initial translation: {np.round(t, 3)}")
                U = mesh.dof_vector(np.broadcast_to(t, (mesh.n_nodes, mesh.ndim)))
        own_setup = setup is None
        if own_setup:
            setup = ReferenceSetup(self.f, mesh, o)
        else:
            setup.check(self.f, mesh, o)
        history = []
        for s in reversed(range(o.scales)):
            fac = 2**s
            reused = s in setup.levels
            lvl = setup.level(s)
            g = bin_image(self.g, fac)
            self._log(f"--- scale {s} (binning {fac}, image {g.shape}, reg {lvl.reg_kind} l0={lvl.l0})")
            if lvl.n_dropped:
                self._log(f"  {lvl.n_dropped} integration points outside the image dropped")
            self._log(
                f"  {lvl.integ.n_points} integration points, {lvl.mesh.n_dofs} dofs, "
                + ("setup reused" if reused else f"setup {lvl.setup_time:.2f}s")
                + f" on {self.backend.device} / {lvl.solver.method}"
            )
            Us, hist, conv, extra = self._iterate(lvl, g, U / fac)
            if own_setup:
                del setup.levels[s]  # free this level's data before the next, finer one
            U = Us * fac
            history += hist
        finalize = getattr(o.callback, "finalize", None)
        if callable(finalize):
            finalize()
        return DICResult(
            mesh=mesh,
            U=U,
            converged=conv,
            iterations=len(hist),
            history=history,
            coords=extra["coords"],
            residual=extra["residual"],
            weights=extra["weights"],
            image_shape=self.f.shape,
        )

    # -------------------------------------------------------------- one scale
    def _iterate(self, lvl: ReferenceLevel, g, U):
        """Modified Gauss-Newton iterations on one pyramid level.

        Everything that depends only on the reference image and the mesh
        (integration points, reference grey levels and gradients, the constant
        matrix ``H + a L`` and its factorisation) comes from ``lvl``. Only the
        deformed image is prepared here.

        Each iteration: residual ``r = f(x) - g(x + u(x))``, right-hand side
        ``b = Phi^T (w r grad f) - a L U``, update ``dU = (H + a L)^-1 b``.
        Stops when ``|dU| / |U| < tol`` or ``max |dU| < 1e-5`` px hold for
        ``stable_iters`` consecutive iterations, the callback returns
        ``True``, or after ``max_iter`` iterations.

        Parameters
        ----------
        lvl : ReferenceLevel
            Reference-only data of this level.
        g : ndarray
            Deformed image of this level (binned by ``lvl.fac``).
        U : ndarray
            Initial DOF vector in this level's pixels.

        Returns
        -------
        U : ndarray
            Final DOF vector in this level's pixels.
        history : list of dict
            One entry per iteration (see :class:`DICResult`).
        converged : bool
            Whether the ``tol`` / ``1e-5`` px criterion was met.
        extra : dict
            ``coords``, ``residual`` and ``weights`` of the integration points
            after the last update.
        """
        o, bk = self.opts, self.backend
        xp = bk.xp
        t0 = time.perf_counter()
        scale, fac = lvl.scale, lvl.fac
        G = Image(g, order=o.interp_order, backend=bk)

        d = lvl.mesh.ndim
        w = lvl.integ.weights
        L, a_reg, solver = lvl.L, lvl.a_reg, lvl.solver
        coords_d, phi_d, phiT_d = lvl.coords_d, lvl.phi_d, lvl.phiT_d
        wgrad_d, fp_d, w_d, wsum = lvl.wgrad_d, lvl.fp_d, lvl.w_d, lvl.wsum
        extent_d = bk.asarray(G.extent, np.float64)

        def residual(U):
            """Residual ``f(x) - g(x + u(x))`` at the integration points (on the
            device), and the number of displaced points outside ``g`` (those
            are still evaluated, with extrapolated boundary values: mirrored
            for splines, clamped for the Numba linear kernel)."""
            x = coords_d + phi_d @ bk.asarray(U.reshape(d, -1).T)  # (np, d)
            n_out = int((~xp.all((x >= 0) & (x <= extent_d), axis=1)).sum())
            gp = G.interp(x).astype(xp.float64)
            if o.brightness_correction:
                gm = (w_d * gp).sum() / wsum
                gs = xp.sqrt((w_d * (gp - gm) ** 2).sum() / wsum)
                gp = (gp - gm) / gs
            return fp_d - gp, n_out

        self._log(
            "   it   residual     r/r0       cost   reg.cost  |grad|/g0   |dU|/|U|  max|dU|px    out  time(s)"
        )
        history, converged = [], False
        rms0 = g0 = None
        stable = 0
        for it in range(1, o.max_iter + 1):
            t_it = time.perf_counter()
            r, n_out = residual(U)
            b = to_numpy(phiT_d @ (wgrad_d * r[:, None])).T.ravel()
            reg_cost = 0.0
            if L is not None:
                LU = L @ U
                b -= a_reg * LU
                reg_cost = float(a_reg * (U @ LU)) / wsum
            dU = solver.solve(b)
            U = U + dU

            rms = float(xp.sqrt((w_d * r**2).sum() / wsum))
            gnorm = float(np.linalg.norm(b))
            rms0 = rms0 or max(rms, 1e-300)
            g0 = g0 or max(gnorm, 1e-300)
            err = float(np.linalg.norm(dU) / max(np.linalg.norm(U), 1e-12))
            dU_max = float(np.abs(dU).max())
            info = {
                "scale": scale,
                "iter": it,
                "residual_rms": rms,
                "residual_rel": rms / rms0,
                "cost": rms**2 + reg_cost,
                "reg_cost": reg_cost,
                "grad_rel": gnorm / g0,
                "dU_rel": err,
                "dU_max": dU_max * fac,
                "n_out": n_out,
                "time": time.perf_counter() - t_it,
            }
            history.append(info)
            self._log(
                f"  {it:3d}  {rms:.3e}  {info['residual_rel']:7.4f}  {info['cost']:.3e}  {reg_cost:.3e}"
                f"  {info['grad_rel']:.3e}  {err:.3e}  {info['dU_max']:.3e}  {n_out:5d}  {info['time']:7.3f}"
            )
            stop = False
            if o.callback is not None:
                stop = bool(o.callback({**info, "U": U * fac}))
            stable = stable + 1 if (err < o.tol or dU_max < 1e-5) else 0
            if stable >= o.stable_iters:
                converged = True
                break
            if stop:
                self._log("  stopped by callback")
                break
        r, n_out = residual(U)
        r = to_numpy(r)
        rms_end = float(np.sqrt(np.sum(w * r**2) / wsum))
        self._log(
            f"  scale {scale} done: {len(history)} iterations in {time.perf_counter() - t0:.2f}s, "
            f"converged={converged}, final residual {rms_end:.4e}"
            + (f" ({rms_end / rms0:.1%} of initial)" if rms0 else "")
            + (f", {n_out} points outside the image" if n_out else "")
        )
        return U, history, converged, {"coords": lvl.integ.coords, "residual": r, "weights": w}


def correlate(ref, deformed, mesh: Mesh, U0=None, warm_start=None, **options) -> DICResult:
    """Correlate two images on a mesh in one call.

    Equivalent to ``DIC(ref, deformed, mesh, DICOptions(**options)).run(U0, warm_start)``.

    >>> res = correlate(f, g, mesh, scales=3, regularization="tikhonov", reg_length=40)

    Parameters
    ----------
    ref, deformed : ndarray or Image
        Reference and deformed images (2D or 3D, same shape).
    mesh : Mesh
        Mesh in the reference image's pixel coordinates.
    U0 : ndarray, optional
        Initial DOF vector (older spelling of ``warm_start``).
    warm_start : optional
        Initial guess: a :class:`PreAligner` / :class:`PreAlignment`, a
        translation, nodal displacements, a previous :class:`DICResult` on the
        same mesh, or a function ``u(points)`` (see
        :func:`initial_displacement`).
    **options
        Any :class:`DICOptions` field.

    Returns
    -------
    DICResult
    """
    return DIC(ref, deformed, mesh, DICOptions(**options)).run(U0, warm_start=warm_start)
