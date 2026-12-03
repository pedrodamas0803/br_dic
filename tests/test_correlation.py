import numpy as np
import pytest

from br_dic import DIC, Image, correlate
from br_dic.image import speckle_pattern, warp_image
from br_dic.meshing import mesh_image_2d, structured_mesh


def affine(t, B):
    t = np.asarray(t, float)
    B = np.asarray(B, float)
    return lambda x: t + x @ B.T


@pytest.fixture(scope="module")
def pair2d():
    f = speckle_pattern((256, 256), grain=2.0, seed=1)
    u = affine([1.3, -0.7], [[0.01, 0.002], [-0.003, -0.005]])
    return f, warp_image(f, u), u


@pytest.mark.parametrize("element", ["quad4", "tri3"])
def test_dic2d_affine(pair2d, element):
    f, g, u = pair2d
    m = structured_mesh(((40, 216), (40, 216)), 16, element)
    res = DIC(f, g, m, verbose=False).run()
    err = res.displacement - u(m.nodes)
    assert res.converged
    assert np.abs(err).max() < 0.02


def test_dic2d_multiscale_large_shift():
    f = speckle_pattern((256, 256), grain=3.0, seed=2)
    u = affine([7.6, -5.2], np.zeros((2, 2)))
    g = warp_image(f, u)
    m = structured_mesh(((50, 200), (50, 200)), 20)
    res = correlate(f, g, m, scales=3, verbose=False)
    assert np.abs(res.displacement - u(m.nodes)).max() < 0.02


def test_fft_init_and_linear_interp():
    f = speckle_pattern((200, 200), grain=2.0, seed=3)
    u = affine([12.0, 9.0], np.zeros((2, 2)))
    g = warp_image(f, u)
    m = structured_mesh(((60, 140), (60, 140)), 20)
    res = correlate(f, g, m, init_translation=True, interp_order=1, verbose=False)
    assert np.abs(res.displacement - u(m.nodes)).max() < 0.05


@pytest.mark.parametrize(
    "reg, tol",
    [("laplacian", 0.03), ("equilibrium_gap", 0.03), ("tikhonov", 0.15)],  # tikhonov biases strain
)
def test_regularized_unstructured(pair2d, reg, tol):
    f, g, u = pair2d
    y, x = np.mgrid[:256, :256]
    mask = np.hypot(x - 128, y - 128) < 90
    m = mesh_image_2d(mask, element_size=10)
    res = correlate(f, g, m, regularization=reg, reg_length=40, verbose=False)
    assert np.abs(res.displacement - u(m.nodes)).max() < tol
    assert np.isfinite(res.residual_image()).sum() > 0


def test_dvc3d_affine():
    f = speckle_pattern((48, 52, 56), grain=1.5, seed=4)
    u = affine([0.8, -0.4, 0.3], 0.01 * np.eye(3))
    g = warp_image(f, u)
    m = structured_mesh(((10, 46), (10, 42), (10, 38)), 9, "hex8")
    res = correlate(f, g, m, verbose=False)
    assert np.abs(res.displacement - u(m.nodes)).max() < 0.03


def test_image_interp_matches():
    a = speckle_pattern((64, 80), seed=5)
    pts = np.array([[10.0, 20.0], [33.25, 40.5]])
    for order in (1, 3):
        v = Image(a, order=order).interp(pts)
        assert np.isclose(v[0], a[20, 10], atol=1e-5)
