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


def test_options_object_is_not_modified(pair2d):
    from br_dic import DICOptions

    f, g, _ = pair2d
    m = structured_mesh(((40, 216), (40, 216)), 16)
    opts = DICOptions(verbose=False)
    dic = DIC(f, g, m, opts, max_iter=3)
    assert dic.opts.max_iter == 3 and opts.max_iter == DICOptions().max_iter


def test_monitor_draws_last_iterations(pair2d):
    import matplotlib

    matplotlib.use("Agg")
    from br_dic import ConvergenceMonitor

    f, g, _ = pair2d
    m = structured_mesh(((40, 216), (40, 216)), 16)
    mon = ConvergenceMonitor(every=1000, notebook=False)
    res = correlate(f, g, m, verbose=False, callback=mon)
    assert len(res.history) < 1000  # so only finalize() can have drawn
    assert mon.figure is not None and mon._n_drawn == len(res.history)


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


def test_prealign_and_warm_start():
    from br_dic import image as im
    from br_dic.correlation import (
        PreAlignment,
        auto_translation,
        initial_displacement,
        slice_pair,
    )

    N = 48
    f = im.speckle_pattern((N, N, N), grain=2.0, seed=3).astype(np.float32)
    t = np.array([7.0, -4.0, 9.0])  # (x, y, z): large, rigid

    def u(p):
        return np.broadcast_to(t, p.shape) + 0.005 * (p - N / 2)

    g = im.warp_image(f, u, order=3)

    # slices of g sampled at x + t match f's
    fs, gs = slice_pair(f, g, t, axis=0)
    ok = np.isfinite(gs)
    assert np.corrcoef(fs[ok], gs[ok])[0, 1] > 0.95
    fs0, gs0 = slice_pair(f, g, np.zeros(3), axis=0)
    assert np.corrcoef(fs0.ravel(), np.nan_to_num(gs0).ravel())[0, 1] < 0.3
    assert np.allclose(auto_translation(f, g), t, atol=0.5)

    m = structured_mesh(((12, 36), (12, 36), (12, 36)), 6, element="hex8")
    for ws in (t, PreAlignment(t), np.tile(t, (m.n_nodes, 1)), lambda p: np.tile(t, (len(p), 1))):
        assert np.allclose(m.nodal(initial_displacement(ws, m)), t)
    with pytest.raises(ValueError):
        initial_displacement(np.zeros(5), m)

    kw = {"scales": 1, "max_iter": 30, "regularization": "tikhonov", "reg_length": 20, "verbose": False}
    cold = correlate(f, g, m, **kw)
    warm = correlate(f, g, m, warm_start=PreAlignment(t + 0.6), **kw)
    err = lambda r: np.abs(r.displacement - u(m.nodes)).max()  # noqa: E731
    assert err(warm) < 0.05 < err(cold)
    again = correlate(f, g, m, warm_start=warm, **kw)  # previous result on the same mesh
    assert again.iterations <= 3 and err(again) < 0.05
    with pytest.raises(ValueError):
        correlate(f, g, m, U0=warm.U, warm_start=warm, **kw)


def test_prealigner_widget():
    pytest.importorskip("ipywidgets")
    from br_dic import image as im
    from br_dic.correlation import PreAligner

    f = im.speckle_pattern((32, 40, 36), grain=2.0, seed=4).astype(np.float32)
    g = im.warp_image(f, lambda p: np.broadcast_to([3.0, -2.0, 1.5], p.shape), order=3)
    al = PreAligner(f, g)
    assert np.allclose(al.translation, 0) and al._image.value[:4] == b"\x89PNG"
    bad = al.mismatch()
    al.translation = (3.0, -2.0, 1.5)
    assert al.mismatch() < 0.5 * bad
    assert np.allclose(al.result.translation, [3.0, -2.0, 1.5])
    for mode in ("difference", "checkerboard"):
        al._mode.value = mode
    al2 = PreAligner(f, g, auto=True)
    assert np.allclose(al2.translation, [3.0, -2.0, 1.5], atol=0.5)
    PreAligner(f[0], g[0])  # 2D
