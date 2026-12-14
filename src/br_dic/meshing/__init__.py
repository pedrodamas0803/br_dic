"""Meshing: element library, Mesh class, image segmentation, marching squares/cubes
and gmsh-based unstructured meshing."""

from .contours import contours_2d, envelope, nest_polygons, polygon_area, segment, surface_3d
from .elements import ELEMENTS, ElementType
from .gmsh_mesher import (
    gmsh_session,
    mesh_image_2d,
    mesh_image_3d,
    mesh_polygons_2d,
    mesh_surface_3d,
    read_msh,
)
from .locate import CellLocator
from .mesh import IntegrationData, Mesh
from .structured import structured_mesh

__all__ = [
    "CellLocator",
    "ELEMENTS",
    "ElementType",
    "IntegrationData",
    "Mesh",
    "contours_2d",
    "envelope",
    "gmsh_session",
    "mesh_image_2d",
    "mesh_image_3d",
    "mesh_polygons_2d",
    "mesh_surface_3d",
    "nest_polygons",
    "polygon_area",
    "read_msh",
    "segment",
    "structured_mesh",
    "surface_3d",
]
