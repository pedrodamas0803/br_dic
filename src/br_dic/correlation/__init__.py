"""Finite-element DIC (2D) and DVC (3D)."""

from .dic import DIC, DICOptions, DICResult, correlate, fft_translation
from .monitor import ConvergenceMonitor
from .regularization import (
    equilibrium_gap_operator,
    laplacian_matrix,
    plane_wave_weight,
    regularization_operator,
    stiffness_matrix,
    tikhonov_operator,
)
from .solvers import SparseSolver

__all__ = [
    "ConvergenceMonitor",
    "DIC",
    "DICOptions",
    "DICResult",
    "SparseSolver",
    "correlate",
    "equilibrium_gap_operator",
    "fft_translation",
    "laplacian_matrix",
    "plane_wave_weight",
    "regularization_operator",
    "stiffness_matrix",
    "tikhonov_operator",
]
