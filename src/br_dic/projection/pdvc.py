"""Projection-based DVC (P-DVC): measure a 3D displacement field from a few
radiographs of the deformed sample and a full scan of the reference.

Model. The reference volume ``f`` (reconstructed from a full scan) is
transported by the finite-element displacement ``u(X) = sum_i U_i phi_i(X)``
(defined on the reference mesh): the deformed volume is ``g_U(y) = f(x*(y))``
with ``x* + u(x*) = y``. Its projections, with an optional affine grey-level
correction per angle, must match the measured radiographs ``p``::

    min_{U, alpha, beta}  sum_{angle a} | p_a - (1 + alpha_a) P_a[g_U] - beta_a |^2  +  w U^T L U

Solver. Modified Gauss-Newton as in :mod:`br_dic.correlation.dic`: the
sensitivity of the projections to ``U_i`` in direction ``c`` is
``-P[d_c f(x*) phi_i(x*)]``, built once per scale (optionally refreshed every
few iterations) as one sparse product with ASTRA's projection matrix, so its
cost does not grow with the number of DOFs.

References: Leclerc, Roux & Hild, Exp. Mech. 55 (2015) 275-287 (P-DVC);
Jailin, Buljac, Bouterf, Hild & Roux, Meas. Sci. Technol. 30 (2019) (4D).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp

from ..backend import to_numpy
from ..correlation.dic import initial_displacement
from ..correlation.regularization import plane_wave_weight, regularization_operator
from ..correlation.solvers import SparseSolver
from ..image import Image
from ..image.processing import bin_image
from ..meshing.locate import CellLocator
from ..meshing.mesh import Mesh
from .geometry import bin_projections
from .projector import ParallelProjector


# --------------------------------------------------------------------- warping
class VolumeWarp:
    """Transport a volume by a mesh displacement field, on the voxel grid.

    Built once per mesh and volume shape: locates every voxel centre in the
    mesh (shape-function matrix of the voxels inside) and, for the voxels
    outside, the nearest voxel inside (the displacement is extended to the
    whole grid by nearest-neighbour, so material that leaves the reference
    mesh is still transported).

    Parameters
    ----------
    mesh : Mesh
        3D mesh (tet4 / hex8) in the volume's voxel coordinates.
    shape : tuple of int
        Volume shape ``(nz, ny, nx)``.
    """

    def __init__(self, mesh: Mesh, shape):
        self.mesh = mesh
        self.shape = tuple(shape)
        self.locator = CellLocator(mesh)
        nz, ny, nx = self.shape
        z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        self.grid = np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(np.float64)
        phi, inside = self.locator.shape_matrix(self.grid)
        if not inside.any():
            raise ValueError("no voxel centre lies inside the mesh")
        self.inside = inside
        self.vox_in = np.flatnonzero(inside)
        self.phi_in = phi[self.vox_in].tocsr()
        pos = np.full(len(inside), -1, np.int64)
        pos[self.vox_in] = np.arange(len(self.vox_in))
        idx = ndi.distance_transform_edt(~inside.reshape(self.shape), return_distances=False,
                                         return_indices=True)
        self.nearest = pos[np.ravel_multi_index(tuple(idx), self.shape).ravel()]

    def shape_matrix(self, points) -> sp.csr_matrix:
        """Shape functions of the *extended* displacement at arbitrary points.

        Inside the mesh, the element shape functions; outside, those of the
        nearest voxel inside (the nearest-neighbour extension used by
        :meth:`displacement_grid`), so that the sensitivities see every
        voxel the model moves. Shape ``(n_points, n_nodes)``.
        """
        pts = np.asarray(points, float)
        phi, inside = self.locator.shape_matrix(pts)
        out = np.flatnonzero(~inside)
        if len(out) == 0:
            return phi
        ijk = np.rint(pts[out][:, ::-1]).astype(np.int64)
        ijk = np.clip(ijk, 0, np.array(self.shape) - 1)
        rows = self.phi_in[self.nearest[np.ravel_multi_index(tuple(ijk.T), self.shape)]]
        fill = sp.csr_matrix((np.ones(len(out)), (out, np.arange(len(out)))), shape=(len(pts), len(out)))
        return (phi + fill @ rows).tocsr()

    def displacement_grid(self, U) -> np.ndarray:
        """Displacement at every voxel centre (reference positions), ``(3, nz, ny, nx)``."""
        u = self.phi_in @ np.asarray(U, float).reshape(3, -1).T  # (n_in, 3)
        return u[self.nearest].T.reshape((3,) + self.shape).astype(np.float32)

    def inverse_map(self, U, n_iter: int = 6) -> np.ndarray:
        """Reference position ``x*`` of every voxel centre ``y`` of the deformed volume.

        Solves ``x* + u(x*) = y`` by the fixed point ``x <- y - u(x)``, with
        ``u`` read by trilinear interpolation of :meth:`displacement_grid`.

        Returns
        -------
        ndarray, shape (n_voxels, 3)
            ``(x, y, z)`` coordinates, voxels in C order of ``vol[z, y, x]``.
        """
        ug = self.displacement_grid(U)
        x = self.grid - ug.reshape(3, -1).T
        for _ in range(max(0, n_iter - 1)):
            idx = x[:, ::-1].T
            u = np.column_stack([ndi.map_coordinates(ug[c], idx, order=1, mode="nearest") for c in range(3)])
            x = self.grid - u
        return x


def deformed_volume(reference, mesh: Mesh, U, order: int = 3, n_iter: int = 6) -> np.ndarray:
    """The reference volume transported by the displacement ``U``: ``g(y) = f(x*(y))``.

    This is the 3D image of the deformed state that P-DVC retrieves from
    the radiographs.

    Parameters
    ----------
    reference : ndarray, shape (nz, ny, nx)
    mesh : Mesh
        Mesh in the reference volume's voxel coordinates.
    U : ndarray, shape (n_dofs,)
    order : int
        Spline order used to read the reference.
    n_iter : int
        Fixed-point iterations of :meth:`VolumeWarp.inverse_map`.
    """
    f = np.asarray(reference, np.float32)
    w = VolumeWarp(mesh, f.shape)
    x = w.inverse_map(U, n_iter)
    return to_numpy(Image(f, order=order).interp(x)).reshape(f.shape).astype(np.float32)


def projection_translation(reference, projections, projector: ParallelProjector, upsample: int = 10,
                           return_shifts: bool = False):
    """Estimate a rigid translation of the sample from its radiographs (FFT phase correlation).

    A translation ``t`` of the volume shifts radiograph ``a`` rigidly by
    ``(t_x cos(theta_a) + t_y sin(theta_a)) / det_spacing`` columns and
    ``t_z`` rows. Each measured radiograph is phase-correlated with the
    projection of the reference, and ``t`` is the least-squares solution of
    those ``2 n_angles`` equations.

    Parameters
    ----------
    reference : ndarray, shape (nz, ny, nx)
    projections : ndarray, shape (n_angles, nz, n_det)
    projector : ParallelProjector
    upsample : int
        Sub-pixel precision of each 2D phase correlation (``1/upsample`` pixel).
    return_shifts : bool
        Also return the measured ``(column, row)`` shift of every radiograph
        and the one predicted by ``t`` (to judge consistency).

    Returns
    -------
    t : ndarray, shape (3,)
        ``(t_x, t_y, t_z)`` in voxels: material at ``x`` in the reference is at
        ``x + t`` in the deformed state.
    measured, predicted : ndarray, shape (n_angles, 2)
        Only with ``return_shifts``.

    Notes
    -----
    ``t_x`` and ``t_y`` need at least two non-parallel views; with views
    that are all parallel (modulo 180 degrees) the component along the rays
    is unobservable and set to zero (minimum-norm solution).
    """
    from ..correlation.prealign import phase_translation

    g = projector.geometry
    m0 = projector.forward(np.asarray(reference, np.float32))
    p = np.asarray(projections, np.float32)
    shifts = np.array([phase_translation(m0[a], p[a], upsample) for a in range(g.n_angles)])  # (col, row)
    c, s = np.cos(g.angles), np.sin(g.angles)
    A = np.zeros((2 * g.n_angles, 3))
    A[0::2, 0], A[0::2, 1] = c / g.det_spacing, s / g.det_spacing
    A[1::2, 2] = 1.0
    t = np.linalg.lstsq(A, shifts.ravel(), rcond=1e-6)[0]
    if return_shifts:
        return t, shifts, (A @ t).reshape(-1, 2)
    return t


# --------------------------------------------------------------------- options
@dataclass
class PDVCOptions:
    """Settings of :func:`correlate_projections`.

    Attributes
    ----------
    max_iter, tol, stable_iters
        As in :class:`~br_dic.correlation.DICOptions` (per scale).
    regularization : {None, "tikhonov", "laplacian", "equilibrium_gap"}
        Penalty on the finest scale. With few angles P-DVC is ill-posed and
        some regularisation (or a coarse mesh) is usually required.
    reg_length : float, optional
        Regularisation length in voxels (required with ``regularization``).
    nu : float
        Poisson's ratio of ``"equilibrium_gap"``.
    scales : int
        Pyramid levels: volume and radiographs binned by ``2**s``.
    coarse_reg_length : float, optional
        Regularisation length of the coarse levels; default
        ``max(reg_length, 8 * element size)``.
    interp_order : int
        Spline order used to read the reference volume and its gradient.
    grey_level_correction : bool
        Also solve for an affine grey-level change per angle,
        ``(1 + alpha_a) P_a[g] + beta_a`` (beam intensity drift, flat-field
        and offset errors).
    sensitivity_update : int
        0: build the sensitivities (and factorise the system) once per scale,
        at the current displacement. ``k > 0``: also rebuild them every ``k``
        iterations (needed for large motions).
    warp_iters : int
        Fixed-point iterations to invert the displacement field.
    init_translation : bool
        Without a warm start, initialise the displacement with the rigid
        translation found by FFT phase correlation of the radiographs
        (:func:`projection_translation`). ``False`` starts from zero.
    solver : {"auto", "pardiso", "splu", "cg"}
    verbose : bool
    callback : callable, optional
        ``callback(info)`` after every iteration, as in
        :class:`~br_dic.correlation.DICOptions` (works with
        :class:`~br_dic.correlation.ConvergenceMonitor`).
    """

    max_iter: int = 30
    tol: float = 1e-3
    stable_iters: int = 1
    regularization: str | None = None
    reg_length: float | None = None
    nu: float = 0.3
    scales: int = 1
    coarse_reg_length: float | None = None
    interp_order: int = 3
    grey_level_correction: bool = True
    sensitivity_update: int = 0
    warp_iters: int = 6
    init_translation: bool = True
    solver: str = "auto"
    verbose: bool = True
    callback: Callable[[dict], bool | None] | None = None


@dataclass
class PDVCResult:
    """Output of :func:`correlate_projections`.

    Attributes
    ----------
    mesh : Mesh
    U : ndarray, shape (n_dofs,)
        Nodal displacements in voxels, component-blocked.
    converged : bool
        Whether the finest scale converged.
    iterations : int
        Iterations of the finest scale (``len(history)`` for all of them).
    history : list of dict
        One entry per iteration (same keys as :class:`~br_dic.correlation.DICResult`;
        ``n_out`` counts voxels whose reference position fell outside the volume).
    residual : ndarray, shape (n_angles, nz, n_det)
        Final projection residual ``p - model`` (finest scale).
    alpha, beta : ndarray, shape (n_angles,)
        Grey-level corrections per angle (zeros if disabled).
    """

    mesh: Mesh
    U: np.ndarray
    converged: bool
    iterations: int
    history: list[dict] = field(default_factory=list)
    residual: np.ndarray | None = None
    alpha: np.ndarray | None = None
    beta: np.ndarray | None = None

    @property
    def displacement(self) -> np.ndarray:
        """Nodal displacements ``(n_nodes, 3)`` in voxels."""
        return self.mesh.nodal(self.U)

    def residual_rms(self) -> float:
        """RMS of the final projection residual."""
        return float(np.sqrt(np.mean(self.residual**2)))


# ---------------------------------------------------------------------- solver
class PDVC:
    """Projection-based DVC solver (see the module docstring).

    Parameters
    ----------
    reference : ndarray, shape (nz, ny, nx)
        Reference volume, reconstructed in the projector's convention
        (e.g. :meth:`ParallelProjector.fbp` of the full reference scan).
    projections : ndarray, shape (n_angles, nz, n_det)
        Radiographs of the deformed state (line integrals, ``-log`` of the
        flat-field corrected transmission) at ``projector.geometry.angles``.
    projector : ParallelProjector
        Projector of the full-resolution volume.
    mesh : Mesh
        3D mesh (tet4 / hex8) in the reference volume's voxel coordinates.
    options : PDVCOptions, optional
    **kw
        :class:`PDVCOptions` fields.
    """

    def __init__(self, reference, projections, projector: ParallelProjector, mesh: Mesh,
                 options: PDVCOptions | None = None, **kw):
        self.opts = replace(options) if options is not None else PDVCOptions()
        for k, v in kw.items():
            if not hasattr(self.opts, k):
                raise TypeError(f"unknown option {k!r}")
            setattr(self.opts, k, v)
        self.f = np.asarray(reference, np.float32)
        self.p = np.asarray(projections, np.float32)
        if self.f.shape != projector.volume_shape:
            raise ValueError(f"reference shape {self.f.shape} != projector volume {projector.volume_shape}")
        if self.p.shape != projector.proj_shape:
            raise ValueError(f"projections shape {self.p.shape} != projector {projector.proj_shape}")
        if mesh.ndim != 3:
            raise ValueError("P-DVC needs a 3D mesh")
        if self.opts.regularization and not self.opts.reg_length:
            raise ValueError("reg_length is required with regularization")
        self.projector = projector
        self.mesh = mesh

    def _log(self, msg):
        if self.opts.verbose:
            print(msg, flush=True)

    def run(self, warm_start=None) -> PDVCResult:
        """Solve over all scales, coarse to fine.

        Parameters
        ----------
        warm_start : optional
            Initial displacement: a translation ``(3,)``, nodal ``(n_nodes, 3)``
            or a DOF vector (see :func:`~br_dic.correlation.initial_displacement`).
            Without one, the FFT translation of :func:`projection_translation`
            (``init_translation``, the default), or zero. P-DVC has a small
            capture range (about the size of the texture features at the
            coarsest scale), so a rigid-body estimate matters when the sample moves.
        """
        o = self.opts
        mesh = self.mesh
        if warm_start is not None:
            U = initial_displacement(warm_start, mesh)
            self._log(f"warm start: mean displacement {np.round(mesh.nodal(U).mean(0), 3)} vx")
        elif o.init_translation:
            t, meas, pred = projection_translation(self.f, self.p, self.projector, return_shifts=True)
            self._log(f"FFT initial translation: {np.round(t, 3)} vx "
                      f"(max misfit of the per-radiograph shifts: {np.abs(meas - pred).max():.2f} px)")
            U = mesh.dof_vector(np.broadcast_to(t, (mesh.n_nodes, 3)))
        else:
            U = np.zeros(mesh.n_dofs)
        na = self.projector.geometry.n_angles
        alpha, beta = np.zeros(na), np.zeros(na)
        history = []
        for s in reversed(range(o.scales)):
            fac = 2**s
            f = bin_image(self.f, fac) * fac if fac > 1 else self.f  # attenuation per coarse voxel
            p = bin_projections(self.p, fac)
            P = self.projector.binned(fac)
            mesh_s = mesh.transformed(1.0 / fac, 0.5 / fac - 0.5)
            if s == 0:
                kind, l0 = o.regularization, o.reg_length
            else:
                kind = o.regularization or "tikhonov"
                l0 = o.coarse_reg_length or max(o.reg_length or 0.0, 8 * mesh.element_size())
            self._log(f"--- scale {s} (binning {fac}, volume {f.shape}, {na} angles, reg {kind} l0={l0})")
            Us, alpha, beta, hist, conv, r = self._solve_scale(
                f, p, P, mesh_s, U / fac, alpha, beta, kind, l0 / fac if l0 else None, s, fac
            )
            U = Us * fac
            history += hist
        finalize = getattr(o.callback, "finalize", None)
        if callable(finalize):
            finalize()
        return PDVCResult(mesh, U, conv, len(hist), history, r, alpha, beta)

    # ------------------------------------------------------------------ pieces
    def _sensitivity(self, F: Image, P: ParallelProjector, warp: VolumeWarp, x_star) -> sp.csr_matrix:
        """``S = P[grad f(x*) phi(x*)]``, shape ``(n_meas, 3 n_nodes)``,
        measurements in the C order of ``proj[angle, row, column]``."""
        nz, ny, nx = P.volume_shape
        na, nd = P.geometry.n_angles, P.geometry.n_det
        nn = warp.mesh.n_nodes
        phi = warp.shape_matrix(x_star)
        vox = np.flatnonzero(phi.getnnz(axis=1))
        phi = phi[vox].tocoo()
        grad = to_numpy(F.interp_grad(x_star[vox])).astype(np.float64)  # (n, 3)
        z, yx = vox[phi.row] // (ny * nx), vox[phi.row] % (ny * nx)
        rows = np.tile(yx, 3)
        cols = np.concatenate([(c * nz + z) * nn + phi.col for c in range(3)])
        vals = np.concatenate([phi.data * grad[phi.row, c] for c in range(3)])
        R = sp.csr_matrix((vals, (rows, cols)), shape=(ny * nx, 3 * nz * nn))
        T = (P.W @ R).tocoo()  # rows: a * nd + d ; cols: (c * nz + z) * nn + node
        a, d = T.row // nd, T.row % nd
        cz, node = T.col // nn, T.col % nn
        c, z = cz // nz, cz % nz
        meas = (a * nz + z) * nd + d
        return sp.csr_matrix((T.data, (meas, c * nn + node)), shape=(na * nz * nd, 3 * nn))

    def _system(self, S, m, na, L, a_reg):
        """Jacobian ``G = [-S, M, E]`` (displacement, alpha, beta columns),
        ``H = G^T G`` and the factorised ``H + a L``."""
        o = self.opts
        n_meas = S.shape[0]
        blocks = [-S]
        if o.grey_level_correction:
            per = n_meas // na
            ang = np.repeat(np.arange(na), per)
            r = np.arange(n_meas)
            blocks += [sp.csr_matrix((m.ravel(), (r, ang)), shape=(n_meas, na)),
                       sp.csr_matrix((np.ones(n_meas), (r, ang)), shape=(n_meas, na))]
        G = sp.hstack(blocks, format="csr")
        H = (G.T @ G).tocsr()
        n_extra = G.shape[1] - S.shape[1]
        if L is not None:
            Lfull = sp.block_diag([L, sp.csr_matrix((n_extra, n_extra))], format="csr") if n_extra else L
            A = H + a_reg * Lfull
        else:
            Lfull = None
            A = H + sp.identity(H.shape[0]) * 1e-8 * H.diagonal().max()
        return G, H, Lfull, SparseSolver(A, o.solver)

    def _solve_scale(self, f, p, P: ParallelProjector, mesh: Mesh, U, alpha, beta, reg_kind, l0,
                     scale=0, fac=1):
        o = self.opts
        t0 = time.perf_counter()
        na = P.geometry.n_angles
        nd_u = mesh.n_dofs
        F = Image(f, order=o.interp_order)
        warp = VolumeWarp(mesh, f.shape)
        extent = np.array(f.shape[::-1], float) - 1

        def model(U):
            x = warp.inverse_map(U, o.warp_iters)
            g = to_numpy(F.interp(x)).reshape(f.shape)
            n_out = int((~np.all((x >= 0) & (x <= extent), axis=1)).sum())
            return P.forward(g), x, n_out

        m, x_star, n_out = model(U)
        S = self._sensitivity(F, P, warp, x_star)
        L, a_reg = None, 0.0
        if reg_kind:
            L = regularization_operator(mesh, reg_kind, o.nu, False, l0)
            a_reg = plane_wave_weight((S.T @ S).tocsr(), L, mesh, l0)
        G, H, Lfull, solver = self._system(S, m, na, L, a_reg)
        self._log(f"  {len(warp.vox_in)} voxels in the mesh, {S.nnz} sensitivity entries, "
                  f"{mesh.n_dofs} dofs (+{G.shape[1] - nd_u} grey-level), "
                  f"setup {time.perf_counter() - t0:.2f}s / {solver.method}")
        self._log("   it   residual     r/r0       cost   reg.cost  |grad|/g0   |dU|/|U|  max|dU|vx"
                  "    out  time(s)")

        q = np.concatenate([U, alpha, beta]) if o.grey_level_correction else U.copy()
        history, converged, stable = [], False, 0
        rms0 = g0 = None
        ga = (slice(None), None, None)
        for it in range(1, o.max_iter + 1):
            t_it = time.perf_counter()
            if it > 1:
                m, x_star, n_out = model(q[:nd_u])
                if o.sensitivity_update and (it - 1) % o.sensitivity_update == 0:
                    S = self._sensitivity(F, P, warp, x_star)
                    G, H, Lfull, solver = self._system(S, m, na, L, a_reg)
            if o.grey_level_correction:
                al, be = q[nd_u:nd_u + na], q[nd_u + na:]
                r = p - ((1 + al)[ga] * m + be[ga])
            else:
                r = p - m
            b = G.T @ r.ravel()
            reg_cost = 0.0
            if Lfull is not None:
                LU = Lfull @ q
                b -= a_reg * LU
                reg_cost = float(a_reg * (q @ LU)) / r.size
            dq = solver.solve(b)
            q = q + dq
            dU = dq[:nd_u]
            rms = float(np.sqrt(np.mean(r**2)))
            gnorm = float(np.linalg.norm(b))
            rms0 = rms0 or max(rms, 1e-300)
            g0 = g0 or max(gnorm, 1e-300)
            err = float(np.linalg.norm(dU) / max(np.linalg.norm(q[:nd_u]), 1e-12))
            dU_max = float(np.abs(dU).max())
            info = {"scale": scale, "iter": it, "residual_rms": rms, "residual_rel": rms / rms0,
                    "cost": rms**2 + reg_cost, "reg_cost": reg_cost, "grad_rel": gnorm / g0,
                    "dU_rel": err, "dU_max": dU_max * fac, "n_out": n_out,
                    "time": time.perf_counter() - t_it}
            history.append(info)
            self._log(f"  {it:3d}  {rms:.3e}  {info['residual_rel']:7.4f}  {info['cost']:.3e}  {reg_cost:.3e}"
                      f"  {info['grad_rel']:.3e}  {err:.3e}  {info['dU_max']:.3e}  {n_out:5d}"
                      f"  {info['time']:7.3f}")
            stop = bool(o.callback({**info, "U": q[:nd_u] * fac})) if o.callback is not None else False
            stable = stable + 1 if (err < o.tol or dU_max < 1e-5) else 0
            if stable >= o.stable_iters:
                converged = True
                break
            if stop:
                self._log("  stopped by callback")
                break
        m, _, _ = model(q[:nd_u])
        if o.grey_level_correction:
            al, be = q[nd_u:nd_u + na].copy(), q[nd_u + na:].copy()
        else:
            al, be = np.zeros(na), np.zeros(na)
        r = p - ((1 + al)[ga] * m + be[ga])
        self._log(f"  scale {scale} done: {len(history)} iterations in {time.perf_counter() - t0:.2f}s, "
                  f"converged={converged}, final residual {np.sqrt(np.mean(r**2)):.4e}")
        return q[:nd_u], al, be, history, converged, r


def correlate_projections(reference, projections, projector: ParallelProjector, mesh: Mesh,
                          warm_start=None, **options) -> PDVCResult:
    """Projection-based DVC in one call: ``PDVC(...).run(warm_start)``.

    See :class:`PDVC` for the arguments and :class:`PDVCOptions` for the
    keyword options.
    """
    return PDVC(reference, projections, projector, mesh, **options).run(warm_start)
