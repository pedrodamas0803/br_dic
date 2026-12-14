"""Parallel-beam acquisition geometry, in voxel units.

Convention (used by :class:`~br_dic.projection.ParallelProjector`):

* the volume is indexed ``vol[z, y, x]`` and points are ``(x, y, z)`` voxel
  coordinates, as everywhere in br-dic;
* the sample rotates about an axis parallel to ``z`` through ``(ax, ay)``;
* a radiograph is indexed ``[row, column]``; detector row ``r`` sees slice
  ``z = r`` (rows and slices have the same pitch, no axis tilt);
* at angle ``theta`` the point ``(x, y)`` is projected onto the detector
  column ``axis_column + s / det_spacing`` with
  ``s = (x - ax) cos(theta) + (y - ay) sin(theta)``;
* values are line integrals with lengths in voxels.

If the projections of your instrument use a different handedness, flip the
angles' sign or the detector columns once when loading them. The safest check
is to reconstruct the reference with :meth:`ParallelProjector.fbp` and look
at the reprojection residual.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class ParallelGeometry:
    """Parallel-beam geometry with a rotation axis parallel to the volume ``z`` axis.

    Parameters
    ----------
    angles : array-like
        Projection angles in radians.
    n_det : int
        Number of detector columns.
    det_spacing : float
        Detector column pitch in voxels (1 when the reconstruction voxel
        equals the effective detector pixel, the usual case).
    axis : (float, float), optional
        Rotation axis position ``(ax, ay)`` in voxel coordinates; ``None``
        is the centre of the volume's ``x-y`` plane.
    axis_column : float, optional
        Detector column (fractional, pixel centres at integers) onto which
        the rotation axis projects, i.e. the centre of rotation; ``None`` is
        the detector centre ``(n_det - 1) / 2``.
    """

    angles: np.ndarray
    n_det: int
    det_spacing: float = 1.0
    axis: tuple[float, float] | None = None
    axis_column: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "angles", np.atleast_1d(np.asarray(self.angles, dtype=float)))

    @property
    def n_angles(self) -> int:
        """Number of projection angles."""
        return len(self.angles)

    def resolved(self, volume_shape) -> ParallelGeometry:
        """Copy with ``axis`` and ``axis_column`` filled in for a volume of shape ``(nz, ny, nx)``."""
        nz, ny, nx = volume_shape
        axis = self.axis if self.axis is not None else ((nx - 1) / 2, (ny - 1) / 2)
        col = self.axis_column if self.axis_column is not None else (self.n_det - 1) / 2
        return replace(self, axis=(float(axis[0]), float(axis[1])), axis_column=float(col))

    def binned(self, factor: int, volume_shape) -> ParallelGeometry:
        """Geometry of the volume and detector both binned by ``factor``.

        Matches :func:`br_dic.image.bin_image` (trailing voxels dropped, a
        coordinate ``x`` maps to ``(x + 0.5) / factor - 0.5``) and
        :func:`bin_projections`. The detector pitch in (binned) voxels is
        unchanged.
        """
        g = self.resolved(volume_shape)
        if factor == 1:
            return g
        ax, ay = g.axis
        return replace(
            g,
            n_det=g.n_det // factor,
            axis=((ax + 0.5) / factor - 0.5, (ay + 0.5) / factor - 0.5),
            axis_column=(g.axis_column + 0.5) / factor - 0.5,
        )

    def detector_column(self, points, volume_shape) -> np.ndarray:
        """Fractional detector column of each point at each angle.

        Parameters
        ----------
        points : array-like, shape (N, 2 or 3)
            ``(x, y[, z])`` voxel coordinates.
        volume_shape : tuple
            ``(nz, ny, nx)``, used to resolve the default axis.

        Returns
        -------
        ndarray, shape (n_angles, N)
        """
        g = self.resolved(volume_shape)
        p = np.atleast_2d(np.asarray(points, float))
        dx, dy = p[:, 0] - g.axis[0], p[:, 1] - g.axis[1]
        c, s = np.cos(g.angles)[:, None], np.sin(g.angles)[:, None]
        return g.axis_column + (dx[None] * c + dy[None] * s) / g.det_spacing


def bin_projections(proj, factor: int) -> np.ndarray:
    """Bin radiographs ``proj[angle, row, column]`` by ``factor`` along rows and columns.

    Blocks of ``factor x factor`` detector pixels are averaged (trailing rows
    and columns that do not fill a block are dropped), the same way
    :func:`br_dic.image.bin_image` bins the volume. Values are kept as they
    are: line integrals are physical quantities, so the binned volume is
    multiplied by ``factor`` instead (attenuation per coarse voxel).
    """
    p = np.asarray(proj, dtype=np.float32)
    if factor == 1:
        return p
    na, nr, nc = p.shape
    r, c = nr // factor, nc // factor
    p = p[:, : r * factor, : c * factor]
    return p.reshape(na, r, factor, c, factor).mean(axis=(2, 4))
