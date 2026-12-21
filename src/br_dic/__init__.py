"""br-dic: finite-element digital image correlation (FE-DIC, 2D) and digital
volume correlation (DVC, 3D).

Submodules
----------
image           I/O, interpolation, rescaling and contrast enhancement
meshing         marching squares / cubes + gmsh, structured meshes, Mesh class
correlation     global FE-DIC / DVC solver (multiscale, regularised, GPU-capable)
postprocessing  strains, residuals, VTK/ParaView export, HDF5 results
"""

from . import correlation, image, meshing, postprocessing
from .backend import get_backend, gpu_available, info
from .correlation import (
    DIC,
    ConvergenceMonitor,
    DICOptions,
    DICResult,
    PreAligner,
    ReferenceSetup,
    SequenceStep,
    correlate,
    correlate_sequence,
)
from .image import Image
from .meshing import Mesh

__version__ = "0.1.0"

__all__ = [
    "ConvergenceMonitor",
    "DIC",
    "DICOptions",
    "DICResult",
    "PreAligner",
    "Image",
    "Mesh",
    "ReferenceSetup",
    "SequenceStep",
    "correlate",
    "correlate_sequence",
    "correlation",
    "get_backend",
    "gpu_available",
    "image",
    "info",
    "meshing",
    "postprocessing",
]
