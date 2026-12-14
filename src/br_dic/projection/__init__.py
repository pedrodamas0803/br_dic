"""Projection-based DVC (P-DVC) from parallel-beam radiographs.

Needs the ASTRA Toolbox (``uv sync --extra projection``); everything runs on
the CPU (ASTRA's 2D projection matrix, applied slice by slice).
"""

from .geometry import ParallelGeometry, bin_projections
from .pdvc import (
    PDVC,
    PDVCOptions,
    PDVCResult,
    VolumeWarp,
    correlate_projections,
    deformed_volume,
    projection_translation,
)
from .projector import ParallelProjector, astra_matrix

__all__ = [
    "PDVC",
    "PDVCOptions",
    "PDVCResult",
    "ParallelGeometry",
    "ParallelProjector",
    "VolumeWarp",
    "astra_matrix",
    "bin_projections",
    "correlate_projections",
    "deformed_volume",
    "projection_translation",
]
