import numpy as np
import pytest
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


def test_narrow_volume_is_not_taken_for_colour(tmp_path):
    v = speckle_pattern((5, 6, 3))  # [z, y, x], only 3 voxels wide
    for ext in ("tif", "h5", "npy"):
        p = tmp_path / f"narrow.{ext}"
        save_image(p, v)
        assert load_image(p).shape == v.shape


def test_colour_images_become_grey(tmp_path):
    import tifffile

    rgb = (np.random.default_rng(0).random((10, 12, 3)) * 255).astype(np.uint8)
    grey = rgb @ np.array([0.2125, 0.7154, 0.0721])
    save_image(tmp_path / "c.png", rgb)
    tifffile.imwrite(tmp_path / "c.tif", rgb, photometric="rgb")
    tifffile.imwrite(tmp_path / "p.tif", np.moveaxis(rgb, -1, 0), photometric="rgb", planarconfig="separate")
    for name in ("c.png", "c.tif", "p.tif"):
        assert np.allclose(load_image(tmp_path / name), grey), name
    assert load_image(tmp_path / "c.tif", key=np.s_[2:5]).shape == (3, 12)


def test_equivalent_strain_2d_is_plane_strain():
    from br_dic.postprocessing import equivalent_strain

    e = 0.01
    assert np.isclose(equivalent_strain(np.array([[e, 0], [0, 0]])), 2 / 3 * e)
    eps3 = np.diag([e, 0.0, 0.0])
    assert np.isclose(equivalent_strain(eps3), 2 / 3 * e)
    shear = np.array([[0, e], [e, 0]])  # pure shear: 2/sqrt(3) * e
    assert np.isclose(equivalent_strain(shear), 2 / np.sqrt(3) * e)


def test_save_result_numpy_attrs(tmp_path):
    m = structured_mesh(((0, 20), (0, 20)), 10)
    attrs = {"step": np.int64(3), "px": np.float32(0.5), "ok": np.bool_(True), "list": [np.int64(1), 2]}
    back = load_result(save_result(tmp_path / "a.h5", mesh=m, U=np.zeros(m.n_dofs), attrs=attrs))["attrs"]
    assert back["step"] == 3 and np.isclose(back["px"], 0.5) and back["ok"]
    assert back["list"] == "[1, 2]"


def test_strain_of_affine_field():
    m = structured_mesh(((0, 50), (0, 40)), 10, "tri3")
    B = np.array([[0.01, 0.004], [0.002, -0.02]])
    U = m.dof_vector(m.nodes @ B.T)
    eps = strain(m, U)
    assert np.allclose(eps, 0.5 * (B + B.T))


@pytest.mark.parametrize("ndim", [2, 3])
def test_remove_rigid_body(ndim):
    from scipy.spatial.transform import Rotation

    from br_dic.postprocessing import remove_rigid_body

    box = ((0, 50), (0, 40), (0, 30))[:ndim]
    m = structured_mesh(box, 10, "tri3" if ndim == 2 else "tet4")
    X = m.nodes
    c = X.mean(0)
    B = 0.01 * np.diag(np.arange(1, ndim + 1))  # stretch, no rotation
    u_def = (X - c) @ B.T
    R = Rotation.from_rotvec([0, 0, 0.3] if ndim == 2 else [0.2, -0.3, 0.4]).as_matrix()[:ndim, :ndim]
    t = np.arange(ndim) * 3.0 + 5.0
    D = (X - c + u_def) @ R.T + c + t - X  # deform, then large rigid motion
    U = remove_rigid_body(m, m.dof_vector(D))
    assert np.allclose(m.nodal(U), u_def, atol=1e-9)
    assert np.allclose(remove_rigid_body(m, m.dof_vector(np.tile(t, (m.n_nodes, 1)))), 0, atol=1e-9)


def test_vtk_and_h5_export(tmp_path):
    m = structured_mesh(((0, 30), (0, 30), (0, 30)), 10, "tet4")
    U = m.dof_vector(m.nodes * 0.01)
    grid = pv.read(write_vtu(tmp_path / "r.vtu", m, U))
    assert np.allclose(grid.cell_data["E_xx"], 0.01)
    assert np.allclose(grid.point_data["D"], m.nodes * 0.01)
    c = m.nodes.mean(0)  # uniform stretch about the centre: nothing rigid to remove
    assert np.allclose(grid.point_data["U"], (m.nodes - c) * 0.01, atol=1e-9)
    pvd = export_series(tmp_path / "series", m, [U * 0, U], times=[0.0, 1.0])
    assert pvd.exists() and "dic_0001.vtu" in pvd.read_text()
    write_image(tmp_path / "vol", speckle_pattern((6, 7, 8)))
    save_result(tmp_path / "r.h5", mesh=m, U=U)
    back = load_result(tmp_path / "r.h5")
    assert np.allclose(back["U"], U) and back["mesh"].n_cells == m.n_cells


def test_plot_mesh_slices(tmp_path):
    from br_dic.postprocessing import plot_mesh_slices

    vol = np.random.default_rng(0).random((24, 20, 16)).astype(np.float32)  # [z, y, x]
    m = structured_mesh(((2, 13), (2, 17), (2, 21)), 4)
    U = np.concatenate([np.zeros(m.n_nodes), np.zeros(m.n_nodes), 0.01 * m.nodes[:, 2]])
    for kw in ({}, {"style": "slices"}, {"style": "slices", "U": U, "field": "U_z", "origin": (8, 10, 12)}):
        png = tmp_path / f"slices_{len(kw)}.png"
        assert plot_mesh_slices(m, vol, screenshot=str(png), **kw) is None
        assert png.stat().st_size > 1000
    p = plot_mesh_slices(m, vol, plotter=pv.Plotter(off_screen=True))
    assert isinstance(p, pv.Plotter)
    p.close()


@pytest.mark.parametrize("shape", [(20, 30), (12, 20, 16)])
def test_plot_residual_2d_and_3d(shape):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from br_dic.correlation import DICResult
    from br_dic.postprocessing import plot_residual

    ndim = len(shape)
    rng = np.random.default_rng(0)
    m = structured_mesh(tuple((2, n - 3) for n in shape[::-1]), 4)
    grid = np.stack(np.meshgrid(*[np.arange(2, n - 2) for n in shape[::-1]], indexing="ij"), -1)
    coords = grid.reshape(-1, ndim).astype(float)
    res = DICResult(m, np.zeros(m.n_dofs), True, 1, coords=coords,
                    residual=rng.normal(size=len(coords)), weights=np.ones(len(coords)), image_shape=shape)
    ax = plot_residual(res)
    if ndim == 2:
        assert ax.images[0].get_array().shape == shape
    else:
        nz, ny, nx = shape
        assert [a.images[0].get_array().shape for a in ax] == [(ny, nx), (nz, nx), (nz, ny)]
        assert ax[0].get_title() == f"xy plane, z = {int(np.rint((2 + nz - 3) / 2))}"
        ax = plot_residual(res, origin=(3, 4, 5))
        assert [a.get_title() for a in ax] == ["xy plane, z = 5", "xz plane, y = 4", "yz plane, x = 3"]
        with pytest.raises(ValueError, match="3 axes"):
            plot_residual(res, ax=plt.subplots(1, 2)[1])
    plt.close("all")
