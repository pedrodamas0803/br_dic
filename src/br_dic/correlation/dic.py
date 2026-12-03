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
from dataclasses import dataclass, field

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
    """Settings of :class:`DIC`.

    regularization : None, ``"tikhonov"``, ``"laplacian"`` or ``"equilibrium_gap"``.
    reg_length : regularisation length ``l0`` in pixels (required if regularized).
    scales : number of pyramid levels (1 = no multiscale); each level bins by 2.
    coarse_reg_length : regularisation length (fine-scale pixels) applied on the
        coarse levels only, to stabilise them; defaults to
        ``max(reg_length, 8 * element size)``. Tikhonov unless ``regularization``
        is set. The finest level uses ``regularization``/``reg_length`` only.
    interp_order : 1 (linear) or 3 (cubic spline, recommended).
    density : integration points per pixel length.
    brightness_correction : zero-mean / unit-std normalisation of both images over
        the ROI (ZNSSD-like; robust to affine grey-level changes).
    init_translation : rigid-translation initial guess by FFT cross-correlation.
    verbose : print a per-iteration convergence table (see :class:`DICResult.history`).
    callback : ``callback(info: dict)`` called after every Gauss-Newton iteration,
        with the history entry (``scale``, ``iter``, ``residual_rms``, ...) plus
        ``U``, the current displacements in full-resolution pixels. Return ``True``
        to stop iterating at the current scale. :class:`ConvergenceMonitor` is a
        ready-made live plot.
    """

    max_iter: int = 50
    tol: float = 1e-3
    regularization: str | None = None
    reg_length: float | None = None
    nu: float = 0.3
    plane_stress: bool = True
    scales: int = 1
    coarse_reg_length: float | None = None
    interp_order: int = 3
    density: float = 1.0
    brightness_correction: bool = True
    init_translation: bool = False
    solver: str = "auto"
    device: str | None = None
    verbose: bool = True
    callback: Callable[[dict], bool | None] | None = None


@dataclass
class DICResult:
    """Correlation result.

    ``history`` holds one dict per Gauss-Newton iteration, all scales together:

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
        """Nodal displacements, (n_nodes, ndim)."""
        return self.mesh.nodal(self.U)

    def residual_rms(self) -> float:
        w = self.weights
        return float(np.sqrt(np.sum(w * self.residual**2) / np.sum(w)))

    def residual_image(self) -> np.ndarray:
        from ..postprocessing.fields import residual_image

        return residual_image(self.coords, self.residual, self.image_shape)


def fft_translation(f: np.ndarray, g: np.ndarray, mesh: Mesh, upsample: int = 10) -> np.ndarray:
    """Rigid translation (x, y[, z]) of the mesh bounding box, by phase correlation."""
    from skimage.registration import phase_cross_correlation

    lo = np.maximum(np.floor(mesh.nodes.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(mesh.nodes.max(0)).astype(int) + 1, np.array(f.shape[::-1]))
    sl = tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1]))
    shift, _, _ = phase_cross_correlation(f[sl], g[sl], upsample_factor=upsample)
    return -np.asarray(shift)[::-1]


class DIC:
    """FE-DIC (2D) / FE-DVC (3D) solver.

    Parameters
    ----------
    ref, deformed : arrays or :class:`Image` (2D or 3D, same shape).
    mesh : :class:`Mesh` in the reference image's pixel coordinates.
    options : :class:`DICOptions` (keyword arguments are accepted as overrides).
    """

    def __init__(self, ref, deformed, mesh: Mesh, options: DICOptions | None = None, **kw):
        self.opts = options or DICOptions()
        for k, v in kw.items():
            if not hasattr(self.opts, k):
                raise TypeError(f"unknown option {k!r}")
            setattr(self.opts, k, v)
        self.backend: Backend = get_backend(self.opts.device)
        self.f = to_numpy(ref.pix if isinstance(ref, Image) else ref).astype(np.float32)
        self.g = to_numpy(deformed.pix if isinstance(deformed, Image) else deformed).astype(np.float32)
        if self.f.shape != self.g.shape:
            raise ValueError("reference and deformed images must have the same shape")
        if self.f.ndim != mesh.ndim:
            raise ValueError(f"{self.f.ndim}D images with a {mesh.ndim}D mesh")
        if self.opts.regularization and not self.opts.reg_length:
            raise ValueError("reg_length is required with regularization")
        self.mesh = mesh

    def _log(self, msg):
        if self.opts.verbose:
            print(msg, flush=True)

    # ------------------------------------------------------------------ driver
    def run(self, U0: np.ndarray | None = None) -> DICResult:
        o = self.opts
        mesh = self.mesh
        if U0 is not None:
            U = np.asarray(U0, float).copy()
        else:
            U = np.zeros(mesh.n_dofs)
            if o.init_translation:
                t = fft_translation(self.f, self.g, mesh)
                self._log(f"FFT initial translation: {np.round(t, 3)}")
                U = mesh.dof_vector(np.broadcast_to(t, (mesh.n_nodes, mesh.ndim)))
        history = []
        for s in reversed(range(o.scales)):
            fac = 2**s
            f = bin_image(self.f, fac)
            g = bin_image(self.g, fac)
            mesh_s = mesh.transformed(1.0 / fac, 0.5 / fac - 0.5)
            if s == 0:
                kind, l0 = o.regularization, o.reg_length
            else:
                kind = o.regularization or "tikhonov"
                l0 = o.coarse_reg_length or max(o.reg_length or 0.0, 8 * mesh.element_size())
            self._log(f"--- scale {s} (binning {fac}, image {f.shape}, reg {kind} l0={l0})")
            Us, hist, conv, extra = self._solve_scale(
                f, g, mesh_s, U / fac, kind, l0 / fac if l0 else None, s, fac
            )
            U = Us * fac
            history += hist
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
    def _solve_scale(self, f, g, mesh: Mesh, U, reg_kind, l0, scale=0, fac=1):
        o, bk = self.opts, self.backend
        xp = bk.xp
        t0 = time.perf_counter()
        F = Image(f, order=o.interp_order, backend=bk)
        G = Image(g, order=o.interp_order, backend=bk)

        integ: IntegrationData = mesh.integration_points(o.density)
        inside = F.inside(integ.coords)
        if not inside.all():
            self._log(f"  {np.count_nonzero(~inside)} integration points outside the image dropped")
            integ = integ.subset(inside)
        w = integ.weights
        phi = integ.phi
        coords_d = bk.asarray(integ.coords, np.float64)

        fp = to_numpy(F.interp(coords_d)).astype(np.float64)
        grad = to_numpy(F.interp_grad(coords_d)).astype(np.float64)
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
        if reg_kind:
            L = regularization_operator(mesh, reg_kind, o.nu, o.plane_stress, l0)
            a_reg = plane_wave_weight(H, L, mesh, l0)
        A = H + a_reg * L if L is not None else H
        if L is None:  # guard nodes not seen by any pixel
            A = A + sp.identity(A.shape[0]) * 1e-8 * A.diagonal().max()
        solver = SparseSolver(A, o.solver)
        self._log(
            f"  {integ.n_points} integration points, {mesh.n_dofs} dofs, "
            f"setup {time.perf_counter() - t0:.2f}s on {bk.device} / {solver.method}"
        )

        phi_d = bk.sparse_matrix(phi)
        phiT_d = bk.sparse_matrix(phi.T)
        wgrad_d = bk.asarray(w[:, None] * grad, np.float64)
        fp_d = bk.asarray(fp)
        w_d = bk.asarray(w)
        wsum = float(w.sum())
        extent_d = bk.asarray(G.extent, np.float64)

        def residual(U):
            """Residual at the integration points and number of points outside g."""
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
            if err < o.tol or dU_max < 1e-5:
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
        return U, history, converged, {"coords": integ.coords, "residual": r, "weights": w}


def correlate(ref, deformed, mesh: Mesh, U0=None, **options) -> DICResult:
    """One-call FE-DIC / DVC: ``correlate(f, g, mesh, scales=3, regularization=...)``."""
    return DIC(ref, deformed, mesh, DICOptions(**options)).run(U0)
