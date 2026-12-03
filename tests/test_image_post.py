import numpy as np
import pyvista as pv

from br_dic.image import (
    Image,
    bin_image,
    clahe,
    load_image,
    normalize,
    rescale,
    save_image,
    speckle_pattern,
)
from br_dic.meshing import structured_mesh
from br_dic.postprocessing import (
    export_series,
    load_result,
    save_result,
    strain,
    write_image,
    write_vtu,
)


def test_processing_shapes():
    a = speckle_pattern((64, 48))
    assert bin_image(a, 2).shape == (32, 24)
    assert rescale(a, 0.5).shape == (32, 24)
    assert rescale(a, 2).shape == (128, 96)
    n = normalize(a * 10 + 3)
    assert n.min() >= 0 and n.max() <= 1
    assert clahe(a).shape == a.shape
    v = speckle_pattern((16, 20, 24))
    assert bin_image(v, 2).shape == (8, 10, 12)
    assert clahe(v, kernel_size=8).shape == v.shape
    img = Image(a)
    assert isinstance(rescale(img, 0.5), Image)


def test_io_roundtrip(tmp_path):
    v = speckle_pattern((8, 16, 12))
    for ext in ("tif", "h5", "npy"):
        p = tmp_path / f"vol.{ext}"
        save_image(p, v)
        assert np.allclose(load_image(p), v)


def test_strain_of_affine_field():
    m = structured_mesh(((0, 50), (0, 40)), 10, "tri3")
    B = np.array([[0.01, 0.004], [0.002, -0.02]])
    U = m.dof_vector(m.nodes @ B.T)
    eps = strain(m, U)
    assert np.allclose(eps, 0.5 * (B + B.T))


def test_vtk_and_h5_export(tmp_path):
    m = structured_mesh(((0, 30), (0, 30), (0, 30)), 10, "tet4")
    U = m.dof_vector(m.nodes * 0.01)
    grid = pv.read(write_vtu(tmp_path / "r.vtu", m, U))
    assert np.allclose(grid.cell_data["E_xx"], 0.01)
    assert np.allclose(grid.point_data["U"], m.nodes * 0.01)
    pvd = export_series(tmp_path / "series", m, [U * 0, U], times=[0.0, 1.0])
    assert pvd.exists() and "dic_0001.vtu" in pvd.read_text()
    write_image(tmp_path / "vol", speckle_pattern((6, 7, 8)))
    save_result(tmp_path / "r.h5", mesh=m, U=U)
    back = load_result(tmp_path / "r.h5")
    assert np.allclose(back["U"], U) and back["mesh"].n_cells == m.n_cells
