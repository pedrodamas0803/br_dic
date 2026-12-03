"""Interactive / off-screen visualisation with pyvista (VTK) and quick 2D matplotlib maps."""

from __future__ import annotations

import numpy as np
import pyvista as pv

from ..meshing.mesh import Mesh
from .vtk_export import image_to_pyvista, result_to_pyvista


def plot_field(
    mesh: Mesh,
    U: np.ndarray,
    field: str = "U_mag",
    deform_scale: float = 0.0,
    image=None,
    cmap: str = "turbo",
    show_edges: bool = True,
    screenshot: str | None = None,
    off_screen: bool | None = None,
    plotter: pv.Plotter | None = None,
    **kw,
):
    """Plot a displacement/strain field (``U_x``, ``U_mag``, ``E_xx``, ``E_eq``...).

    2D results are shown in image orientation (y pointing down), optionally on
    top of ``image``. 3D results show the outer surface; use ParaView on the
    exported .vtu for clipping/slicing.
    """
    grid = result_to_pyvista(mesh, U)
    if deform_scale:
        grid = grid.warp_by_vector("U", factor=deform_scale)
    off_screen = bool(screenshot) if off_screen is None else off_screen
    p = plotter or pv.Plotter(off_screen=off_screen)
    if image is not None:
        a = image.numpy() if hasattr(image, "numpy") else np.asarray(image)
        p.add_mesh(image_to_pyvista(a), cmap="gray", show_scalar_bar=False)
    p.add_mesh(grid, scalars=field, cmap=cmap, show_edges=show_edges, **kw)
    if mesh.ndim == 2:
        p.view_xy(negative=True)  # look along +z ...
        p.camera.up = (0.0, -1.0, 0.0)  # ... with y down: x right, like the image
        p.reset_camera()
    if plotter is None:
        p.show(screenshot=screenshot)
    return p


CONVERGENCE_LABELS = {
    "residual_rms": "residual RMS",
    "residual_rel": "residual / initial",
    "cost": "cost",
    "reg_cost": "regularisation cost",
    "grad_rel": "|gradient| / initial",
    "dU_rel": "|dU| / |U|",
    "dU_max": "max |dU| (px)",
    "n_out": "points outside image",
    "time": "iteration time (s)",
}


def plot_convergence(history, metrics=("residual_rms", "grad_rel", "dU_rel"), axes=None, tol=None):
    """Convergence curves of a correlation, one panel per metric.

    ``history`` is a :class:`DICResult`, its ``history`` list, or the ``history``
    dict of :func:`load_result`. Iterations of all scales are drawn end to end,
    with a dashed line where the pyramid level changes. ``tol`` draws the
    convergence threshold on the ``dU_rel`` panel.
    """
    import matplotlib.pyplot as plt

    history = getattr(history, "history", history)
    if isinstance(history, dict):  # columns, as load_result gives them
        n = len(next(iter(history.values())))
        history = [{k: v[i] for k, v in history.items()} for i in range(n)]
    if axes is None:
        _, axes = plt.subplots(len(metrics), 1, sharex=True, figsize=(6, 2.2 * len(metrics)), squeeze=False)
        axes = axes[:, 0]
    axes = np.atleast_1d(axes)
    k = np.arange(1, len(history) + 1)
    scales = np.array([h.get("scale", 0) for h in history])
    breaks = k[1:][np.diff(scales) != 0] - 0.5
    for ax, m in zip(axes, metrics):
        y = np.array([h.get(m, np.nan) for h in history], float)
        for s in np.unique(scales):
            sel = scales == s
            ax.plot(k[sel], y[sel], "o-", ms=3, label=f"scale {s}")
        for x in breaks:
            ax.axvline(x, color="0.6", ls="--", lw=0.8)
        if m == "dU_rel" and tol:
            ax.axhline(tol, color="tab:red", ls=":", lw=1, label="tol")
        if m not in ("n_out", "time") and np.all(y[np.isfinite(y)] > 0):
            ax.set_yscale("log")
        ax.set_ylabel(CONVERGENCE_LABELS.get(m, m))
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize="small", loc="upper right")
    axes[-1].set_xlabel("Gauss-Newton iteration (all scales)")
    return axes


def plot_residual(result, ax=None, cmap="RdBu_r", vmax: float | None = None):
    """Matplotlib map of the 2D correlation residual."""
    import matplotlib.pyplot as plt

    r = result.residual_image()
    if r.ndim != 2:
        raise ValueError("plot_residual is for 2D results (export 3D with write_image)")
    ax = ax or plt.gca()
    vmax = vmax or float(np.nanpercentile(np.abs(r), 99))
    im = ax.imshow(r, cmap=cmap, vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax, label="residual (normalised grey levels)")
    ax.set_title(f"residual, rms = {result.residual_rms():.3g}")
    return ax
