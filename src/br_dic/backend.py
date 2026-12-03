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
    """True when CuPy is installed *and* a CUDA device is usable."""
    if importlib.util.find_spec("cupy") is None:
        return False
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # no driver / no device / broken install
        return False


class Backend:
    """Bundle of array module, ndimage module and sparse module for one device."""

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
        return self.device == "gpu"

    def asarray(self, a, dtype=None):
        return self.xp.asarray(a, dtype=dtype)

    def sparse_matrix(self, m):
        """Move a SciPy sparse matrix to this device, as CSR."""
        m = scipy.sparse.csr_matrix(m)
        if self.is_gpu:
            return self.sparse.csr_matrix(m)
        return m

    def __repr__(self) -> str:
        return f"Backend(device={self.device!r})"


@cache
def get_backend(device: str | None = None) -> Backend:
    """Return a cached :class:`Backend` (``device`` defaults to ``$BRDIC_DEVICE`` or auto)."""
    return Backend(device or os.environ.get("BRDIC_DEVICE", "auto"))


def to_numpy(a) -> np.ndarray:
    """Bring a NumPy/CuPy array (or anything array-like) to host memory."""
    if hasattr(a, "get"):
        return a.get()
    return np.asarray(a)


def array_module(a):
    """``cupy`` if *a* is a CuPy array, else ``numpy``."""
    if type(a).__module__.startswith("cupy"):
        import cupy

        return cupy
    return np


def info() -> dict:
    """Report which accelerations are usable on this machine."""
    d = {
        "gpu (cupy + CUDA)": gpu_available(),
        "numba (parallel CPU kernels)": NUMBA_AVAILABLE,
        "pypardiso (MKL sparse solver)": PARDISO_AVAILABLE,
        "default device": get_backend().device,
        "cpu threads": os.cpu_count(),
    }
    return d


def main() -> None:  # console script: br-dic-info
    for k, v in info().items():
        print(f"{k:32s} {v}")
