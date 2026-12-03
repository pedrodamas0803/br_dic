"""Live convergence feedback for :class:`DIC` (pass as ``callback=``)."""

from __future__ import annotations


class ConvergenceMonitor:
    """Matplotlib window updated during the solve with the convergence curves.

    >>> mon = ConvergenceMonitor()
    >>> res = correlate(f, g, mesh, scales=3, callback=mon)
    >>> mon.figure.savefig("convergence.png")

    metrics : history keys to plot, one panel each (see :class:`DICResult`).
    every : redraw every ``every`` iterations (drawing costs ~10-50 ms).
    stop_if : optional ``stop_if(info) -> bool`` to end the current scale early,
        e.g. ``lambda i: i["n_out"] > 1000``.

    Needs an interactive matplotlib backend to show updates while it runs (in
    Jupyter: ``%matplotlib widget``); otherwise the figure is still filled and can
    be saved or shown afterwards. ``history`` keeps every entry received.
    """

    def __init__(self, metrics=("residual_rms", "grad_rel", "dU_rel"), every: int = 1, stop_if=None,
                 tol: float | None = None):
        self.metrics = tuple(metrics)
        self.every = max(int(every), 1)
        self.stop_if = stop_if
        self.tol = tol
        self.history: list[dict] = []
        self.figure = None
        self._axes = None

    def __call__(self, info: dict):
        self.history.append({k: v for k, v in info.items() if k != "U"})
        if len(self.history) % self.every == 0:
            self.draw()
        return bool(self.stop_if(info)) if self.stop_if else None

    def draw(self):
        import matplotlib.pyplot as plt

        from ..postprocessing.plotting import plot_convergence

        if self.figure is None or not plt.fignum_exists(self.figure.number):
            if plt.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template"):
                plt.ion()
            self.figure, axes = plt.subplots(
                len(self.metrics), 1, sharex=True, figsize=(6, 2.2 * len(self.metrics)), squeeze=False
            )
            self._axes = axes[:, 0]
            self.figure.suptitle("br-dic convergence")
        for ax in self._axes:
            ax.clear()
        plot_convergence(self.history, self.metrics, self._axes, tol=self.tol)
        self.figure.tight_layout()
        canvas = self.figure.canvas
        canvas.draw_idle()
        canvas.flush_events()
