"""Live convergence feedback for :class:`DIC` (pass as ``callback=``)."""

from __future__ import annotations


def in_notebook() -> bool:
    """Detect whether the code runs inside a Jupyter kernel.

    Returns ``True`` for Jupyter Notebook, JupyterLab and VS Code notebooks
    (any IPython kernel app), ``False`` in a plain Python process, a terminal
    IPython shell, or when IPython is not installed.
    """
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    ip = get_ipython()
    return ip is not None and "IPKernelApp" in ip.config


class ConvergenceMonitor:
    """Live convergence plot of a correlation, to pass as ``callback=``.

    Each call (one per Gauss-Newton iteration) records the iteration's
    history entry and periodically redraws one panel per metric with
    :func:`plot_convergence`.

    >>> mon = ConvergenceMonitor()
    >>> res = correlate(f, g, mesh, scales=3, callback=mon)
    >>> mon.figure.savefig("convergence.png")

    Parameters
    ----------
    metrics : sequence of str
        History keys to plot, one panel each (see :class:`DICResult` for the
        available keys).
    every : int
        Redraw every ``every`` iterations (a redraw costs ~10-50 ms). The
        iterations left over at the end are drawn by :meth:`finalize`, which
        :class:`DIC` calls after the last level.
    stop_if : callable, optional
        ``stop_if(info) -> bool``; returning ``True`` ends the current pyramid
        level early, e.g. ``lambda i: i["n_out"] > 1000``. ``info`` includes
        ``"U"``.
    tol : float, optional
        Drawn as a horizontal line on the ``dU_rel`` panel; pass the same
        value as the correlation's ``tol`` to see the convergence threshold.
    notebook : bool, optional
        Draw into the cell output instead of a matplotlib window. Default:
        detected with :func:`in_notebook`.

    Attributes
    ----------
    history : list of dict
        Every entry received, without the ``"U"`` vector.
    figure : matplotlib.figure.Figure or None
        The figure, created at the first redraw.

    Notes
    -----
    In a notebook the figure is redrawn in place in the output of the running
    cell, whatever the matplotlib backend. Elsewhere it needs an interactive
    backend to show updates while it runs; otherwise the figure is still filled
    and can be saved or shown afterwards. If the window is closed during the
    run, a new one is opened at the next redraw.
    """

    def __init__(self, metrics=("residual_rms", "grad_rel", "dU_rel"), every: int = 1, stop_if=None,
                 tol: float | None = None, notebook: bool | None = None):
        self.metrics = tuple(metrics)
        self.every = max(int(every), 1)
        self.stop_if = stop_if
        self.tol = tol
        self.notebook = in_notebook() if notebook is None else bool(notebook)
        self.history: list[dict] = []
        self.figure = None
        self._axes = None
        self._handle = None  # IPython display handle (notebook mode)
        self._n_drawn = 0  # history entries shown by the last redraw

    def __call__(self, info: dict):
        """Record one iteration's ``info``, redraw if due, and return the
        ``stop_if`` decision (``None`` without ``stop_if``)."""
        self.history.append({k: v for k, v in info.items() if k != "U"})
        if len(self.history) % self.every == 0:
            self.draw()
        return bool(self.stop_if(info)) if self.stop_if else None

    def finalize(self):
        """Redraw if some entries are not shown yet (with ``every > 1``).

        Called by :class:`DIC` once the solve is over; call it yourself if
        you feed the monitor from another callback.
        """
        if len(self.history) > self._n_drawn:
            self.draw()

    def _new_figure(self):
        """Create the figure and one axis per metric (a detached
        :class:`~matplotlib.figure.Figure` in notebook mode, a pyplot window
        with interactive mode on otherwise)."""
        figsize = (6, 2.2 * len(self.metrics))
        if self.notebook:
            # not registered with pyplot, so the inline backend does not show it a second time
            from matplotlib.figure import Figure

            fig = Figure(figsize=figsize)
            axes = fig.subplots(len(self.metrics), 1, sharex=True, squeeze=False)
        else:
            import matplotlib.pyplot as plt

            if plt.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
                plt.ion()
            fig, axes = plt.subplots(len(self.metrics), 1, sharex=True, figsize=figsize, squeeze=False)
        self.figure, self._axes = fig, axes[:, 0]
        fig.suptitle("br-dic convergence")

    def draw(self):
        """Redraw all panels from :attr:`history` now.

        Creates the figure on first use (or again if its window was closed),
        then either refreshes the image in the notebook output or flushes the
        GUI event loop so the window updates during the solve.
        """
        from ..postprocessing.plotting import plot_convergence

        if self.figure is None:
            self._new_figure()
        elif not self.notebook:
            import matplotlib.pyplot as plt

            if not plt.fignum_exists(self.figure.number):  # window was closed
                self._new_figure()
        for ax in self._axes:
            ax.clear()
        plot_convergence(self.history, self.metrics, self._axes, tol=self.tol)
        self._n_drawn = len(self.history)
        self.figure.tight_layout()
        if self.notebook:
            self._show_in_notebook()
        else:
            canvas = self.figure.canvas
            canvas.draw_idle()
            canvas.flush_events()

    def _show_in_notebook(self):
        """Render the figure to PNG and show it in the cell output, replacing
        the previous image (same display handle) rather than appending."""
        import io

        from IPython.display import Image, display

        buf = io.BytesIO()
        self.figure.savefig(buf, format="png", dpi=80)
        img = Image(data=buf.getvalue(), format="png")
        if self._handle is None:
            self._handle = display(img, display_id=True)
        else:
            self._handle.update(img)
