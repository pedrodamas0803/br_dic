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


def test_convergence_feedback(pair2d, capsys):
    import matplotlib

    matplotlib.use("Agg")
    from br_dic import ConvergenceMonitor
    from br_dic.postprocessing import plot_convergence

    f, g, u = pair2d
    m = structured_mesh(((40, 216), (40, 216)), 16)
    seen = []
    mon = ConvergenceMonitor(metrics=("residual_rms", "cost", "n_out"))

    def cb(info):
        seen.append(info)
        mon(info)

    res = correlate(f, g, m, scales=2, regularization="laplacian", reg_length=40, callback=cb)
    out = capsys.readouterr().out
    assert "residual" in out and "final residual" in out
    assert len(seen) == len(res.history) and {h["scale"] for h in res.history} == {0, 1}
    h = res.history
    for k in ("residual_rel", "cost", "reg_cost", "grad_rel", "dU_max", "n_out", "time"):
        assert k in h[0]
    assert seen[-1]["U"].shape == res.U.shape
    fine = [x for x in h if x["scale"] == 0]
    assert fine[-1]["residual_rms"] < h[0]["residual_rms"]
    assert np.isclose(fine[0]["cost"], fine[0]["residual_rms"] ** 2 + fine[0]["reg_cost"])
    assert mon.figure is not None and len(mon.history) == len(h)
    plot_convergence(res)

    # callback can stop a scale early
    res2 = correlate(f, g, m, max_iter=50, tol=0, verbose=False, callback=lambda i: i["iter"] >= 2)
    assert res2.iterations == 2 and not res2.converged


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
