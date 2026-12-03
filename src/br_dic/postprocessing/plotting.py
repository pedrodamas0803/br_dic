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
