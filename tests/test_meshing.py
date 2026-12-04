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


def test_segment_hole_size_keeps_border_background():
    from br_dic.meshing import segment

    img = np.zeros((40, 50), np.float32)
    img[:, 5:] = 1.0  # material, with a 5-px-wide strip of background on the left border
    img[20:23, 30:33] = 0.0  # enclosed 9-px pore
    mask = segment(img, threshold=0.5, hole_size=500)
    assert mask[21, 31]  # pore filled
    assert not mask[:, :5].any()  # border background (200 px < hole_size) left alone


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


def test_mesh_image_3d_touching_border():
    """Material through the volume, with a pore cut by the border: the surface used to be
    clipped onto the border plane, overlapping triangles there (HXT error or gmsh crash)."""
    N = 64
    z, y, x = np.mgrid[:N, :N, :N]
    pore = np.sqrt((x - 40) ** 2 + (y - 32) ** 2 + (z - 4) ** 2) < 5
    mask = (np.hypot(x - N / 2, y - N / 2) < 0.4 * N) & ~pore
    m = mesh_image_3d(mask, element_size=6, sigma=1.0)
    assert m.nodes.min() >= 0 and np.all(m.nodes.max(0) <= N - 1)
    assert 0.9 < m.volumes().sum() / mask.sum() < 1.0


@pytest.mark.parametrize("element", ["hex8", "tet4", "quad4"])
def test_structured_mesh_with_mask(element):
    from scipy import ndimage as ndi

    dim = 2 if element == "quad4" else 3
    rng = np.random.default_rng(0)
    mask = ndi.gaussian_filter(rng.standard_normal((48,) * dim), 3) < 0.02  # porous
    m = structured_mesh(None, 4, element=element, mask=mask)
    assert m.ndim == dim and element in m.cells
    assert m.n_nodes == len(np.unique(np.concatenate([c.ravel() for c in m.cells.values()])))
    assert abs(m.volumes().sum() / mask.sum() - 1) < 0.1
    full = structured_mesh(((0, 47),) * dim, 4, element=element)
    assert sum(len(c) for c in m.cells.values()) < sum(len(c) for c in full.cells.values())


def test_self_intersecting_surface_is_reported():
    """Porous mask: the simplified surface intersects itself; a clear error, not a gmsh crash."""
    import pyvista as pv
    from scipy import ndimage as ndi

    from br_dic.meshing.gmsh_mesher import surface_self_intersections

    s = pv.Icosphere(radius=10.0, nsub=2)
    assert len(surface_self_intersections(s.points, s.regular_faces)) == 0
    t = s.translate((5.0, 0, 0))  # two overlapping spheres
    P = np.vstack([s.points, t.points])
    F = np.vstack([s.regular_faces, t.regular_faces + s.n_points])
    assert len(surface_self_intersections(P, F)) > 0

    rng = np.random.default_rng(0)
    mask = ndi.gaussian_filter(rng.standard_normal((64, 64, 64)), 3) < 0.02
    with pytest.raises(ValueError, match="intersects itself"):
        mesh_image_3d(mask, element_size=6, sigma=1.0)


def test_duplicated_facets_are_dropped():
    """A back-to-back pair of coincident triangles (as decimation can leave) made HXT fail."""
    import pyvista as pv

    from br_dic.meshing import mesh_surface_3d
    from br_dic.meshing.gmsh_mesher import drop_duplicate_faces

    s = pv.Icosphere(radius=10.0, nsub=2)
    P, F = np.asarray(s.points), s.regular_faces
    assert len(drop_duplicate_faces(F)) == len(F)

    # spurious copies of a real face: one copy stays, the sphere stays closed
    G = np.vstack([F, F[[5]][:, ::-1], F[[9]], F[[9]]])
    out = drop_duplicate_faces(G)
    assert len(out) == len(F)
    assert {tuple(sorted(f)) for f in out} == {tuple(sorted(f)) for f in F}
    m = mesh_surface_3d(P, G, element_size=3, clean=False)
    exact = 4 / 3 * np.pi * 10**3
    assert "tet4" in m.cells and abs(m.volumes().sum() - exact) / exact < 0.1

    # fold: the sphere and its mirror image across the plane of face 0 share that
    # face; both copies must go, leaving one closed surface around both bodies
    a, b, c = P[F[0]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n)
    P2 = P - 2 * ((P - a) @ n)[:, None] * n
    idx = np.arange(len(P)) + len(P)
    idx[F[0]] = F[0]  # face-0 vertices are on the mirror plane: shared
    F2 = idx[F][:, ::-1]  # mirroring flips the orientation
    G = np.vstack([F, F2])
    out = drop_duplicate_faces(G)
    assert len(out) == len(G) - 2
    m = mesh_surface_3d(np.vstack([P, P2]), out, element_size=3, clean=False)
    assert abs(m.volumes().sum() - 2 * s.volume) / (2 * s.volume) < 0.05


@pytest.mark.parametrize("method", ["slice_hull", "smooth"])
def test_envelope_of_porous_core_meshes(method):
    """A rough, porous core through the volume: the raw mask cannot be meshed with gmsh,
    its envelope (pores inside, eroded) can."""
    from scipy import ndimage as ndi

    from br_dic.meshing import envelope

    N = 64
    rng = np.random.default_rng(0)
    z, y, x = np.mgrid[:N, :N, :N]
    rough = ndi.gaussian_filter(rng.standard_normal((N,) * 3), 2) * 8
    core = np.hypot(x - N / 2, y - N / 2) + rough < 0.4 * N
    pores = ndi.gaussian_filter(rng.standard_normal((N,) * 3), 2.5) > 0.03
    mask = core & ~pores
    env = envelope(mask, method=method, sigma=4, erode=2)
    assert env.sum() > mask.sum()  # pores are inside
    assert not (env & ~ndi.binary_fill_holes(ndi.binary_dilation(core, iterations=3))).any()
    m = mesh_image_3d(env, element_size=6, sigma=2.0)
    assert "tet4" in m.cells
    assert abs(m.volumes().sum() / env.sum() - 1) < 0.1
