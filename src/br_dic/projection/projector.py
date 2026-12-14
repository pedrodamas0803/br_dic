"""Parallel-beam projector built on the ASTRA Toolbox.

In parallel beam with the rotation axis along ``z``, every detector row sees one
slice, so the 3D projector is the same 2D projector applied slice by slice.
ASTRA builds that 2D projector (CPU kernels ``linear``/Joseph, ``strip``,
``line``) and exports it as a sparse matrix ``W`` of shape
``(n_angles * n_det, ny * nx)``. Then:

* forward projection is ``W @ slices`` (one sparse product for the whole volume);
* back-projection is ``W.T @ ...``, the exact adjoint;
* the P-DVC sensitivities are sparse products too (no projection per DOF).

No GPU is needed.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .geometry import ParallelGeometry


def _astra():
    try:
        import astra
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "br_dic.projection needs the ASTRA Toolbox: uv sync --extra projection"
        ) from e
    return astra


def astra_matrix(geometry: ParallelGeometry, ny: int, nx: int, kernel: str = "linear") -> sp.csr_matrix:
    """2D parallel-beam projection matrix from ASTRA, in br-dic's convention.

    Parameters
    ----------
    geometry : ParallelGeometry
        Resolved geometry (see :meth:`ParallelGeometry.resolved`).
    ny, nx : int
        Slice shape.
    kernel : {"linear", "strip", "line"}
        ASTRA CPU projector: ``linear`` (Joseph, linear interpolation along
        the ray, the default), ``strip`` (area of the voxel/strip
        intersection) or ``line`` (length of the ray in the voxel).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n_angles * n_det, ny * nx)
        Row ``a * n_det + j`` is detector column ``j`` at angle ``a``; column
        ``y * nx + x`` is voxel ``[y, x]`` of the slice.

    Notes
    -----
    ASTRA's 2D volume has its ``y`` axis pointing to row 0
    (``y_astra = (ny - 1) / 2 - iy``, ``x_astra = ix - (nx - 1) / 2``) and, in
    ``parallel_vec``, ``d`` is the detector centre and ``u`` the step from one
    column to the next. The vectors below are chosen so that the matrix
    follows :mod:`br_dic.projection.geometry`. ``tests/test_projection.py``
    checks this with single-voxel projections.
    """
    astra = _astra()
    g = geometry
    ax = g.axis[0] - (nx - 1) / 2
    ay = (ny - 1) / 2 - g.axis[1]
    th = g.angles
    vec = np.zeros((len(th), 6))
    ux, uy = g.det_spacing * np.cos(th), -g.det_spacing * np.sin(th)
    vec[:, 0], vec[:, 1] = np.sin(th), np.cos(th)  # ray direction, perpendicular to u
    shift = g.axis_column - (g.n_det - 1) / 2
    vec[:, 2], vec[:, 3] = ax - shift * ux, ay - shift * uy  # detector centre
    vec[:, 4], vec[:, 5] = ux, uy
    vg = astra.create_vol_geom(ny, nx)
    pg = astra.create_proj_geom("parallel_vec", g.n_det, vec)
    pid = astra.create_projector(kernel, pg, vg)
    mid = astra.projector.matrix(pid)
    try:
        W = astra.matrix.get(mid).astype(np.float64).tocsr()
    finally:
        astra.matrix.delete(mid)
        astra.projector.delete(pid)
    return W


class ParallelProjector:
    """Parallel-beam forward/back projector of a volume ``vol[z, y, x]``.

    Projections are arrays ``proj[angle, row, column]`` with ``row = z``.

    Parameters
    ----------
    geometry : ParallelGeometry
    volume_shape : tuple of int
        ``(nz, ny, nx)``.
    kernel : str
        ASTRA CPU kernel, see :func:`astra_matrix`.

    Attributes
    ----------
    W : scipy.sparse.csr_matrix
        Slice projection matrix ``(n_angles * n_det, ny * nx)``.
    geometry : ParallelGeometry
        The resolved geometry.
    """

    def __init__(self, geometry: ParallelGeometry, volume_shape, kernel: str = "linear"):
        self.volume_shape = tuple(int(s) for s in volume_shape)
        if len(self.volume_shape) != 3:
            raise ValueError(f"volume_shape must be (nz, ny, nx), got {volume_shape}")
        self.geometry = geometry.resolved(self.volume_shape)
        self.kernel = kernel
        nz, ny, nx = self.volume_shape
        self.W = astra_matrix(self.geometry, ny, nx, kernel)
        self.WT = self.W.T.tocsr()

    @property
    def proj_shape(self) -> tuple[int, int, int]:
        """``(n_angles, nz, n_det)``."""
        return (self.geometry.n_angles, self.volume_shape[0], self.geometry.n_det)

    def binned(self, factor: int) -> ParallelProjector:
        """Projector of the volume and detector binned by ``factor``
        (see :meth:`ParallelGeometry.binned`)."""
        if factor == 1:
            return self
        shape = tuple(s // factor for s in self.volume_shape)
        return ParallelProjector(self.geometry.binned(factor, self.volume_shape), shape, self.kernel)

    def __repr__(self) -> str:
        return (f"ParallelProjector(volume={self.volume_shape}, angles={self.geometry.n_angles}, "
                f"n_det={self.geometry.n_det}, kernel={self.kernel!r})")

    # ---------------------------------------------------------------- operators
    def forward(self, vol) -> np.ndarray:
        """Project a volume ``(nz, ny, nx)`` -> ``(n_angles, nz, n_det)``."""
        vol = np.asarray(vol)
        if vol.shape != self.volume_shape:
            raise ValueError(f"volume shape {vol.shape} != {self.volume_shape}")
        nz = vol.shape[0]
        s = self.W @ vol.reshape(nz, -1).T.astype(np.float64)  # (A * D, nz)
        na, nd = self.geometry.n_angles, self.geometry.n_det
        return s.reshape(na, nd, nz).transpose(0, 2, 1)

    def back(self, proj) -> np.ndarray:
        """Back-project (exact adjoint of :meth:`forward`) ``(n_angles, nz, n_det)`` -> volume."""
        proj = np.asarray(proj, dtype=np.float64)
        if proj.shape != self.proj_shape:
            raise ValueError(f"projection shape {proj.shape} != {self.proj_shape}")
        na, nz, nd = proj.shape
        v = self.WT @ proj.transpose(0, 2, 1).reshape(na * nd, nz)  # (ny * nx, nz)
        return v.T.reshape(self.volume_shape)

    # ------------------------------------------------------------ reconstruction
    def fbp(self, proj, filter: str = "ram-lak") -> np.ndarray:
        """Filtered back-projection, for reconstructing the reference volume.

        Use it (or :meth:`sirt`) on the full reference scan, with the same
        geometry as the deformed radiographs, so the reference volume and the
        projector share one convention.

        Parameters
        ----------
        proj : ndarray, shape (n_angles, nz, n_det)
            Line integrals (``-log`` of the flat-field corrected transmission).
            The angles should cover 180 or 360 degrees evenly.
        filter : {"ram-lak", "shepp-logan", "hann"}

        Returns
        -------
        ndarray, shape (nz, ny, nx), float32
            Attenuation per voxel.
        """
        proj = np.asarray(proj, dtype=np.float64)
        nd = proj.shape[2]
        npad = int(2 ** np.ceil(np.log2(2 * nd)))
        ds = self.geometry.det_spacing
        # ramp sampled in the spatial domain (Kak & Slaney), which gets the DC term right
        n = np.concatenate([np.arange(npad // 2 + 1), np.arange(-npad // 2 + 1, 0)])
        hs = np.zeros(npad)
        hs[0] = 1 / (4 * ds**2)
        odd = n % 2 == 1
        hs[odd] = -1 / (np.pi * n[odd] * ds) ** 2
        h = ds * np.fft.rfft(hs).real
        w = np.fft.rfftfreq(npad) * 2  # 0..1 of Nyquist
        if filter == "shepp-logan":
            h = h * np.sinc(w / 2)
        elif filter == "hann":
            h = h * 0.5 * (1 + np.cos(np.pi * w))
        elif filter != "ram-lak":
            raise ValueError(f"unknown filter {filter!r}")
        q = np.fft.irfft(np.fft.rfft(proj, n=npad, axis=2) * h, n=npad, axis=2)[:, :, :nd]
        return (np.pi / self.geometry.n_angles * ds * self.back(q)).astype(np.float32)

    def sirt(self, proj, n_iter: int = 100, x0=None, nonneg: bool = True) -> np.ndarray:
        """SIRT reconstruction (better than FBP with few or uneven angles).

        ``x <- x + C W^T R (p - W x)``, with ``R`` and ``C`` the inverse row
        and column sums of ``W``.
        """
        proj = np.asarray(proj, dtype=np.float64)
        R = self.forward(np.ones(self.volume_shape))
        R = np.where(R > 1e-8, 1.0 / np.maximum(R, 1e-8), 0.0)
        C = self.back(np.ones(self.proj_shape))
        C = np.where(C > 1e-8, 1.0 / np.maximum(C, 1e-8), 0.0)
        x = np.zeros(self.volume_shape) if x0 is None else np.array(x0, dtype=np.float64)
        for _ in range(n_iter):
            x += C * self.back(R * (proj - self.forward(x)))
            if nonneg:
                np.maximum(x, 0, out=x)
        return x.astype(np.float32)
