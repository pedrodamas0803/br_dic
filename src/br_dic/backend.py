"""Compute backend selection (CPU / GPU) and hardware-acceleration probes.

All heavy array work (image interpolation, sparse products over millions of
integration points) is written against an *array module* ``xp`` that is either
:mod:`numpy` or :mod:`cupy`.  Small sparse linear systems (the FE system, whose
size is the number of DOFs) are always factorised on the CPU, with Intel MKL
PARDISO when available.

The default device is taken from the ``BRDIC_DEVICE`` environment variable
(``auto``, ``cpu`` or ``gpu``); ``auto`` picks the GPU when CuPy finds a CUDA
device.
"""

from __future__ import annotations

import importlib.util
import os
from functools import cache

import numpy as np
import scipy.ndimage
import scipy.sparse

NUMBA_AVAILABLE = importlib.util.find_spec("numba") is not None
PARDISO_AVAILABLE = importlib.util.find_spec("pypardiso") is not None


@cache
def gpu_available() -> bool:
    """Check whether GPU computation is possible on this machine.

    Returns
    -------
    bool
        ``True`` only if CuPy is importable *and* the CUDA runtime reports at
        least one device. Any failure (CuPy missing, no driver, no device,
        broken install) gives ``False`` instead of raising.

    Notes
    -----
    The answer is cached for the lifetime of the process, so plugging in a
    device or installing CuPy afterwards requires a restart.
    """
    if importlib.util.find_spec("cupy") is None:
        return False
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # no driver / no device / broken install
        return False


class Backend:
    """The array, ndimage and sparse modules to use for one compute device.

    Code that must run on both CPU and GPU is written against the attributes
    of a backend (``bk.xp.sum(...)``, ``bk.ndi.map_coordinates(...)``) instead
    of importing NumPy/SciPy directly.

    Parameters
    ----------
    device : {"auto", "cpu", "gpu"}
        Case-insensitive. ``"auto"`` selects ``"gpu"`` when
        :func:`gpu_available` is true, else ``"cpu"``.

    Attributes
    ----------
    device : str
        The resolved device, ``"cpu"`` or ``"gpu"`` (never ``"auto"``).
    xp : module
        :mod:`numpy` or :mod:`cupy`.
    ndi : module
        :mod:`scipy.ndimage` or :mod:`cupyx.scipy.ndimage`.
    sparse : module
        :mod:`scipy.sparse` or :mod:`cupyx.scipy.sparse`.

    Raises
    ------
    ValueError
        If ``device`` is not one of the accepted names.
    RuntimeError
        If ``"gpu"`` is requested explicitly but CuPy/CUDA is unusable.
    """

    def __init__(self, device: str = "auto"):
        device = device.lower()
        if device == "auto":
            device = "gpu" if gpu_available() else "cpu"
        if device not in ("cpu", "gpu"):
            raise ValueError(f"unknown device {device!r} (expected auto, cpu or gpu)")
        if device == "gpu" and not gpu_available():
            raise RuntimeError("GPU requested but CuPy/CUDA is not available")
        self.device = device
        if device == "gpu":
            import cupy
            import cupyx.scipy.ndimage
            import cupyx.scipy.sparse

            self.xp = cupy
            self.ndi = cupyx.scipy.ndimage
            self.sparse = cupyx.scipy.sparse
        else:
            self.xp = np
            self.ndi = scipy.ndimage
            self.sparse = scipy.sparse

    @property
    def is_gpu(self) -> bool:
        """``True`` if this backend computes on the GPU (CuPy)."""
        return self.device == "gpu"

    def asarray(self, a, dtype=None):
        """Convert ``a`` to an array on this device (``xp.asarray``).

        On the GPU this copies host data to device memory; on the CPU it
        avoids a copy when ``a`` is already a NumPy array of the right dtype.
        """
        return self.xp.asarray(a, dtype=dtype)

    def sparse_matrix(self, m):
        """Convert a sparse matrix to CSR format on this device.

        Parameters
        ----------
        m : scipy.sparse matrix or array-like
            Any input accepted by :class:`scipy.sparse.csr_matrix`.

        Returns
        -------
        scipy.sparse.csr_matrix or cupyx.scipy.sparse.csr_matrix
            A SciPy CSR matrix on the CPU, or a copy in GPU memory.
        """
        m = scipy.sparse.csr_matrix(m)
        if self.is_gpu:
            return self.sparse.csr_matrix(m)
        return m

    def __repr__(self) -> str:
        return f"Backend(device={self.device!r})"


@cache
def get_backend(device: str | None = None) -> Backend:
    """Return the shared :class:`Backend` for a device.

    Parameters
    ----------
    device : {"auto", "cpu", "gpu"}, optional
        If ``None`` (or empty), the ``BRDIC_DEVICE`` environment variable is
        used, falling back to ``"auto"``.

    Returns
    -------
    Backend
        One instance per distinct ``device`` argument, reused on later calls.

    Notes
    -----
    Because the result is cached, ``BRDIC_DEVICE`` is read only the first
    time ``get_backend()`` is called without a device; changing it later in
    the same process has no effect.
    """
    return Backend(device or os.environ.get("BRDIC_DEVICE", "auto"))


def to_numpy(a) -> np.ndarray:
    """Return ``a`` as a NumPy array in host (CPU) memory.

    CuPy arrays (anything with a ``.get()`` method) are copied from the GPU;
    NumPy arrays are returned as-is (no copy); other array-likes go through
    :func:`numpy.asarray`.
    """
    if hasattr(a, "get"):
        return a.get()
    return np.asarray(a)


def array_module(a):
    """Return the array module that owns ``a``: :mod:`cupy` for a CuPy array,
    :mod:`numpy` for anything else.

    Lets a function process its input with the same library it came from
    (``xp = array_module(a); xp.mean(a)``) without knowing the device.
    """
    if type(a).__module__.startswith("cupy"):
        import cupy

        return cupy
    return np


def info() -> dict:
    """Report which hardware accelerations are usable on this machine.

    Returns
    -------
    dict
        Human-readable labels mapped to: GPU availability, whether Numba
        (parallel CPU interpolation) and pypardiso (MKL sparse solver) are
        installed, the default device :func:`get_backend` resolves to, and the
        number of CPU threads.
    """
    d = {
        "gpu (cupy + CUDA)": gpu_available(),
        "numba (parallel CPU kernels)": NUMBA_AVAILABLE,
        "pypardiso (MKL sparse solver)": PARDISO_AVAILABLE,
        "default device": get_backend().device,
        "cpu threads": os.cpu_count(),
    }
    return d


def main() -> None:  # console script: br-dic-info
    """Entry point of the ``br-dic-info`` command: print :func:`info` as a table."""
    for k, v in info().items():
        print(f"{k:32s} {v}")
