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
    """Plot a displacement or strain field on the mesh with pyvista.

    2D results are shown in image orientation (y pointing down), optionally on
    top of ``image``. 3D results show the outer surface; use
    :func:`plot_mesh_slices` or ParaView on the exported .vtu for
    clipping/slicing.

    Parameters
    ----------
    mesh : Mesh
    U : ndarray, shape (n_dofs,)
        Component-blocked DOF vector.
    field : str
        Name of a field built by :func:`result_to_pyvista`: ``D_x``, ``D_y``,
        ``D_z``, ``D_mag`` (full displacement), ``U_x``, ``U_y``, ``U_z``,
        ``U_mag`` (rigid body motion removed), ``E_xx``, ``E_yy``, ``E_xy``,
        ... (small strains, averaged to the nodes), ``E_eq``.
    deform_scale : float
        If non-zero, draw the mesh displaced by ``deform_scale * D`` (the full
        displacement).
    image : array or Image, optional
        Grey image drawn underneath (meant for 2D; a 3D volume would be shown
        as an opaque block hiding the mesh).
    cmap : str
        Colormap of the field.
    show_edges : bool
        Draw element edges.
    screenshot : str, optional
        Save the rendered view to this image file (only without ``plotter``).
    off_screen : bool, optional
        Render without opening a window; default ``True`` when a
        ``screenshot`` is requested, else ``False``.
    plotter : pyvista.Plotter, optional
        Existing plotter to draw into (see below).
    **kw
        Passed to ``Plotter.add_mesh`` for the field (e.g. ``clim``,
        ``scalar_bar_args``).

    Returns
    -------
    pyvista.Plotter or None
        Without ``plotter`` the scene is shown (in a notebook: in the cell
        output, see ``pyvista.set_jupyter_backend``) and closed, and ``None``
        is returned. With ``plotter`` the field is added to it and it is
        returned unshown, for the caller to add more and call ``show()``.
    """
    grid = result_to_pyvista(mesh, U)
    if deform_scale:
        grid = grid.warp_by_vector("D", factor=deform_scale)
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
        return None
    return p


def plot_mesh_slices(
    mesh: Mesh,
    image,
    origin=None,
    style: str = "wireframe",
    U: np.ndarray | None = None,
    field: str | None = None,
    deform_scale: float = 0.0,
    cmap: str = "turbo",
    clim=None,
    color: str = "orange",
    line_width: float = 1.0,
    opacity: float = 1.0,
    screenshot: str | None = None,
    off_screen: bool | None = None,
    plotter: pv.Plotter | None = None,
    **kw,
):
    """Show a 3D mesh over three orthogonal slices of a volume, to check that they match.

    Parameters
    ----------
    mesh : Mesh
        3D mesh, in the voxel coordinates of ``image``.
    image : array or Image
        Volume ``[z, y, x]``, drawn as three grey orthogonal slices.
    origin : tuple of float, optional
        ``(x, y, z)`` where the slices cross; default the volume centre.
    style : {"wireframe", "slices"}
        ``"wireframe"``: all element edges in 3D. ``"slices"``: the mesh cut
        by the same three planes, i.e. the element cross-sections lying on each
        image slice (clearer for large meshes).
    U : ndarray, optional
        DOF vector; needed for ``field`` and ``deform_scale``.
    field : str, optional
        With ``style="slices"``, colour the cuts by this result field
        (``U_mag``, ``U_z``, ``E_zz``, ``E_eq``... see
        :func:`result_to_pyvista`). Ignored with ``"wireframe"``.
    deform_scale : float
        If non-zero (and ``U`` given), warp the mesh by ``deform_scale * u``.
    cmap, clim
        Colormap and colour range of ``field``.
    color : str
        Colour of the mesh lines.
    line_width : float
        Width of the mesh lines.
    opacity : float
        Opacity of the mesh / coloured cuts over the image.
    screenshot, off_screen, plotter
        As in :func:`plot_field`.
    **kw
        Passed to the mesh's ``add_mesh`` (e.g. ``scalar_bar_args``).

    Returns
    -------
    pyvista.Plotter or None
        Shown and closed without ``plotter`` (returns ``None``); with
        ``plotter`` the actors are added to it and it is returned unshown,
        like :func:`plot_field`.

    Raises
    ------
    ValueError
        For a 2D mesh or image, an unknown ``style``, or ``field`` without
        ``U``.
    """
    if mesh.ndim != 3:
        raise ValueError("plot_mesh_slices is for 3D meshes; use Mesh.plot(image=...) in 2D")
    if style not in ("wireframe", "slices"):
        raise ValueError(f"style must be 'wireframe' or 'slices', not {style!r}")
    if field is not None and U is None:
        raise ValueError("field needs U")
    a = image.numpy() if hasattr(image, "numpy") else np.asarray(image)
    if a.ndim != 3:
        raise ValueError("image must be a 3D volume [z, y, x]")
    img = image_to_pyvista(a.astype(np.float32))
    origin = tuple(img.center if origin is None else origin)
    grid = mesh.to_pyvista() if U is None else result_to_pyvista(mesh, U)
    if deform_scale and U is not None:
        grid = grid.warp_by_vector("D", factor=deform_scale)

    x0, y0, z0 = origin
    off_screen = bool(screenshot) if off_screen is None else off_screen
    p = plotter or pv.Plotter(off_screen=off_screen)
    p.add_mesh(img.slice_orthogonal(x=x0, y=y0, z=z0), cmap="gray", show_scalar_bar=False)
    if style == "wireframe":
        actor = p.add_mesh(grid.extract_all_edges(), color=color, line_width=line_width, opacity=opacity,
                           **kw)
    else:
        cut = grid.slice_orthogonal(x=x0, y=y0, z=z0)
        if field is None:
            actor = p.add_mesh(cut, style="wireframe", color=color, line_width=line_width,
                               opacity=opacity, **kw)
        else:
            actor = p.add_mesh(cut, scalars=field, cmap=cmap, clim=clim, opacity=opacity,
                               show_edges=True, edge_color=color, line_width=line_width, **kw)
    # mesh lines/cuts lying on the image slices: draw them in front instead of z-fighting
    actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2, -2)
    actor.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-2, -2)
    p.show_axes()
    if plotter is None:
        p.show(screenshot=screenshot)
        return None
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
    """Plot the convergence curves of a correlation, one panel per metric.

    Iterations of all scales are drawn end to end, one colour per pyramid
    level, with a dashed line where the level changes. Panels use a log scale
    when all values are positive (except ``n_out`` and ``time``).

    Parameters
    ----------
    history : DICResult, list of dict, or dict of arrays
        A :class:`DICResult` (or anything with a ``history`` attribute, such
        as a :class:`ConvergenceMonitor`), its ``history`` list, or the
        ``history`` dict of :func:`load_result`.
    metrics : sequence of str
        History keys to plot (see :class:`DICResult`); labels come from
        :data:`CONVERGENCE_LABELS`.
    axes : sequence of matplotlib Axes, optional
        One axis per metric to draw into; default: a new pyplot figure.
    tol : float, optional
        Draws the convergence threshold on the ``dU_rel`` panel.

    Returns
    -------
    ndarray of Axes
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


def plot_residual(result, ax=None, cmap="RdBu_r", vmax: float | None = None, origin=None):
    """Show the final residual map of a correlation with matplotlib.

    Zones of high residual show where the displacement model does not explain
    the images (cracks, out-of-plane motion, reflections, poor convergence).
    A 2D result is drawn as one map; a 3D result as three orthogonal slices
    through ``origin``: the ``xy`` plane (``z = z0``), the ``xz`` plane
    (``y = y0``) and the ``yz`` plane (``x = x0``), in voxel coordinates, with
    dashed lines marking where the other two slices cut each one.

    Parameters
    ----------
    result : DICResult
        Uses :meth:`DICResult.residual_image` and :meth:`DICResult.residual_rms`.
    ax : matplotlib Axes, or sequence of 3 Axes in 3D, optional
        Where to draw. Default: the current axes in 2D, a new figure with
        three panels in 3D.
    cmap : str
        Diverging colormap, centred on 0.
    vmax : float, optional
        Colour range ``[-vmax, vmax]``; default the 99th percentile of
        ``|residual|`` (over the whole image or volume, so the three slices
        share one scale).
    origin : tuple of float, optional
        3D only: ``(x, y, z)`` where the slices cross, in voxels (rounded to
        the nearest voxel). Default: the centre of the region covered by the
        integration points.

    Returns
    -------
    matplotlib.axes.Axes, or ndarray of 3 Axes in 3D
        With a colour bar and the residual RMS in the title.
    """
    import matplotlib.pyplot as plt

    r = result.residual_image()
    vmax = vmax or float(np.nanpercentile(np.abs(r), 99))
    kw = dict(cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
    label = "residual (normalised grey levels)"
    title = f"residual, rms = {result.residual_rms():.3g}"
    if r.ndim == 2:
        ax = ax or plt.gca()
        im = ax.imshow(r, **kw)
        plt.colorbar(im, ax=ax, label=label)
        ax.set_title(title)
        return ax
    if r.ndim != 3:
        raise ValueError(f"residual image must be 2D or 3D, got shape {r.shape}")

    nz, ny, nx = r.shape
    if origin is None:
        c = result.coords
        origin = (c.min(0) + c.max(0)) / 2
    x0, y0, z0 = (int(np.clip(np.rint(v), 0, n - 1)) for v, n in zip(origin, (nx, ny, nz)))
    if ax is None:
        fig, ax = plt.subplots(1, 3, figsize=(13, 4.5), gridspec_kw={"width_ratios": [nx, nx, ny]},
                               layout="constrained")
    else:
        fig = np.asarray(ax).ravel()[0].figure
    ax = np.asarray(ax).ravel()
    if len(ax) != 3:
        raise ValueError(f"a 3D residual needs 3 axes, got {len(ax)}")
    # (image, horizontal axis, vertical axis, lines (vertical at, horizontal at), title)
    panels = [
        (r[z0], "x", "y", (x0, y0), f"xy plane, z = {z0}"),
        (r[:, y0], "x", "z", (x0, z0), f"xz plane, y = {y0}"),
        (r[:, :, x0], "y", "z", (y0, z0), f"yz plane, x = {x0}"),
    ]
    for a, (img, h, v, (lv, lh), t) in zip(ax, panels):
        im = a.imshow(img, **kw)
        a.axvline(lv, color="0.3", ls="--", lw=0.7)
        a.axhline(lh, color="0.3", ls="--", lw=0.7)
        a.set_xlabel(h)
        a.set_ylabel(v)
        a.set_title(t, fontsize="medium")
    fig.colorbar(im, ax=list(ax), label=label, shrink=0.8)
    fig.suptitle(title)
    return ax
