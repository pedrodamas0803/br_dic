import numpy as np
import pytest

from br_dic.meshing import (
    ELEMENTS,
    Mesh,
    contours_2d,
    mesh_image_2d,
    mesh_image_3d,
    nest_polygons,
    structured_mesh,
)


@pytest.mark.parametrize("name", list(ELEMENTS))
def test_partition_of_unity_and_sampling(name):
    et = ELEMENTS[name]
    for n in (1, 3, 7):
        xi, w = et.samples(n)
        assert np.allclose(et.shape(xi).sum(axis=1), 1.0)
        assert np.allclose(et.dshape(xi).sum(axis=1), 0.0)
    ref_measure = {"tri3": 0.5, "quad4": 4.0, "tet4": 1 / 6, "hex8": 8.0}[name]
    assert np.isclose(w.sum(), ref_measure)
    assert np.isclose(et.gauss[1].sum(), ref_measure)


@pytest.mark.parametrize("element", ["quad4", "tri3"])
def test_structured_2d(element):
    m = structured_mesh(((10, 110), (20, 70)), 10, element)
    assert np.isclose(m.volumes().sum(), 100 * 50)
    integ = m.integration_points()
    assert np.isclose(integ.weights.sum(), 100 * 50)
    assert np.allclose(integ.phi.sum(axis=1), 1.0)
    # phi reproduces a linear field exactly
    f = 2 * m.nodes[:, 0] - 3 * m.nodes[:, 1]
    assert np.allclose(integ.phi @ f, 2 * integ.coords[:, 0] - 3 * integ.coords[:, 1])
    assert m.boundary_nodes().sum() == 2 * (10 + 5)


@pytest.mark.parametrize("element", ["hex8", "tet4"])
def test_structured_3d(element):
    m = structured_mesh(((0, 20), (0, 30), (0, 10)), 5, element)
    assert np.isclose(m.volumes().sum(), 6000)
    assert np.isclose(m.integration_points().weights.sum(), 6000)


def _ring(shape=(200, 240), r_out=80, r_in=30):
    y, x = np.mgrid[: shape[0], : shape[1]]
    r = np.hypot(x - 120, y - 100)
    return (r < r_out) & (r > r_in)


def test_contours_nesting():
    polys = contours_2d(_ring(), tolerance=0.5)
    regions = nest_polygons(polys)
    assert len(regions) == 1 and len(regions[0][1]) == 1


@pytest.mark.parametrize("quads", [False, True])
def test_mesh_image_2d(quads):
    m = mesh_image_2d(_ring(), element_size=8, quads=quads)
    assert isinstance(m, Mesh) and m.ndim == 2
    area = m.volumes().sum()
    assert abs(area - np.pi * (80**2 - 30**2)) / area < 0.02
    if quads:
        assert "quad4" in m.cells


def test_border_touching_contour_is_closed():
    mask = np.zeros((50, 60), bool)
    mask[:, 20:] = True  # touches three image borders
    m = mesh_image_2d(mask, element_size=5, sigma=0)
    assert abs(m.volumes().sum() - 49 * 40) / (49 * 40) < 0.05


def test_mesh_image_3d_with_cavity():
    z, y, x = np.mgrid[:48, :48, :48]
    r = np.sqrt((x - 24.0) ** 2 + (y - 24) ** 2 + (z - 24) ** 2)
    mask = (r < 20) & (r > 8)
    m = mesh_image_3d(mask, element_size=4, sigma=0.5)
    assert "tet4" in m.cells
    vol = m.volumes().sum()
    exact = 4 / 3 * np.pi * (20**3 - 8**3)
    assert abs(vol - exact) / exact < 0.05
