"""Post-processing: strain fields, residual maps, VTK/ParaView export, HDF5 results."""

from .fields import (
    cell_to_node,
    displacement_gradient,
    equivalent_strain,
    principal_strains,
    remove_rigid_body,
    residual_image,
    strain,
)
from .io import load_result, save_result
from .plotting import plot_convergence, plot_field, plot_mesh_slices, plot_residual
from .vtk_export import (
    export_series,
    image_to_pyvista,
    result_to_pyvista,
    write_image,
    write_pvd,
    write_vtu,
)

__all__ = [
    "cell_to_node",
    "displacement_gradient",
    "equivalent_strain",
    "export_series",
    "image_to_pyvista",
    "load_result",
    "plot_convergence",
    "plot_field",
    "plot_mesh_slices",
    "plot_residual",
    "principal_strains",
    "remove_rigid_body",
    "residual_image",
    "result_to_pyvista",
    "save_result",
    "strain",
    "write_image",
    "write_pvd",
    "write_vtu",
]
