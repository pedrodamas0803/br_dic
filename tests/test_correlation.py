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


def test_stable_iters_requires_consecutive_convergence(pair2d):
    f, g, u = pair2d
    m = structured_mesh(((40, 216), (40, 216)), 16)

    seen = []

    def cb(info):
        seen.append(info)

    res1 = correlate(f, g, m, stable_iters=1, verbose=False, callback=cb)
    seen.clear()
    res5 = correlate(f, g, m, stable_iters=5, verbose=False, callback=cb)

    assert res5.iterations >= res1.iterations  # at least as many GN iterations needed
    assert res5.converged and res1.converged
    assert np.abs(res5.displacement - u(m.nodes)).max() < 0.1

    from br_dic import DICOptions

    with pytest.raises(ValueError):
        DIC(f, g, m, DICOptions(stable_iters=0, verbose=False))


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


def _save_sequence(tmp_path, f, translations):
    paths = []
    for i, t in enumerate(translations):
        frame = warp_image(f, affine(t, np.zeros((2, 2))))
        p = tmp_path / f"frame_{i:03d}.npy"
        np.save(p, frame.astype(np.float32))
        paths.append(p)
    return paths


def test_correlate_sequence_fixed_reference(tmp_path):
    from br_dic import correlate_sequence

    f = speckle_pattern((128, 128), grain=2.0, seed=10)
    m = structured_mesh(((20, 108), (20, 108)), 16)
    translations = [[0.0, 0.0], [1.0, 0.4], [2.3, 1.1], [3.6, 2.0]]
    paths = _save_sequence(tmp_path, f, translations)

    steps = list(correlate_sequence(paths, m, verbose=False))
    assert [s.index for s in steps] == [1, 2, 3]
    assert all(s.reference_index == 0 for s in steps)  # always against frame 0
    for s, t in zip(steps, translations[1:]):
        assert np.abs(s.result.displacement - np.array(t)).max() < 0.1


def test_correlate_sequence_warm_start_chains(tmp_path):
    from br_dic import correlate_sequence

    f = speckle_pattern((128, 128), grain=2.0, seed=14)
    m = structured_mesh(((20, 108), (20, 108)), 16)
    translations = [[0.0, 0.0], [5.0, -3.0], [5.3, -2.8], [5.6, -2.6]]
    paths = _save_sequence(tmp_path, f, translations)

    steps = list(correlate_sequence(paths, m, scales=2, max_iter=50, verbose=False))
    # frame 1's own correlation (large jump, no warm start) needs more GN
    # iterations, over all levels, than frames 2 and 3, which start from the
    # previous U (and run only the finest level, warm_scales=1).
    n_iter = [len(s.result.history) for s in steps]
    assert n_iter[1] <= n_iter[0]
    assert n_iter[2] <= n_iter[0]


def test_correlate_sequence_bin_factor(tmp_path):
    from br_dic import correlate_sequence

    f = speckle_pattern((320, 320), grain=4.0, seed=13)
    bin_factor = 2
    m = structured_mesh(((20, 140), (20, 140)), 20)  # sized for the binned (160, 160) frames
    translations = [[0.0, 0.0], [4.0, -2.0], [8.0, -4.0]]  # full-resolution pixels
    paths = _save_sequence(tmp_path, f, translations)

    steps = list(correlate_sequence(paths, m, bin_factor=bin_factor, verbose=False))
    for s, t in zip(steps, translations[1:]):
        expected = np.array(t) / bin_factor
        assert np.abs(s.result.displacement - expected).max() < 0.1


def test_correlate_sequence_normalize_handles_photometric_drift(tmp_path):
    from br_dic import correlate_sequence

    f = speckle_pattern((160, 160), grain=3.0, seed=11)
    m = structured_mesh(((20, 140), (20, 140)), 20)
    translations = [[0.0, 0.0], [2.0, -1.0], [4.0, -2.0]]
    gains = [1.0, 0.7, 1.4]  # simulated illumination drift
    offsets = [0.0, 10.0, -5.0]

    paths = []
    for i, (t, gain, off) in enumerate(zip(translations, gains, offsets)):
        frame = warp_image(f, affine(t, np.zeros((2, 2))))
        p = tmp_path / f"frame_{i:03d}.npy"
        np.save(p, (gain * frame + off).astype(np.float32))
        paths.append(p)

    steps = list(correlate_sequence(paths, m, normalize=True, verbose=False))
    for s, t in zip(steps, translations[1:]):
        assert np.abs(s.result.displacement - np.array(t)).max() < 0.1


def test_correlate_sequence_residual_threshold_rereferences(tmp_path):
    from br_dic import correlate_sequence

    f = speckle_pattern((160, 160), grain=3.0, seed=12)
    m = structured_mesh(((20, 140), (20, 140)), 20)
    translations = [[0.0, 0.0], [1.0, 0.5], [2.0, 1.0]]
    paths = _save_sequence(tmp_path, f, translations)

    # a near-zero threshold forces a re-reference after every step
    steps = list(correlate_sequence(paths, m, residual_threshold=1e-6, verbose=False))
    assert [s.reference_index for s in steps] == [0, 1]
    assert all(s.result.converged for s in steps)


def test_correlate_sequence_monitor(tmp_path):
    from br_dic import ConvergenceMonitor, correlate_sequence

    f = speckle_pattern((128, 128), grain=2.0, seed=15)
    m = structured_mesh(((20, 108), (20, 108)), 16)
    translations = [[0.0, 0.0], [1.0, 0.4], [2.3, 1.1]]
    paths = _save_sequence(tmp_path, f, translations)

    mon = ConvergenceMonitor(metrics=("residual_rms",), notebook=False)
    steps = list(correlate_sequence(paths, m, scales=2, monitor=mon, verbose=False))

    # the same monitor instance accumulated history across every frame
    assert len(mon.history) == sum(len(s.result.history) for s in steps)
    assert mon.figure is not None

    with pytest.raises(ValueError):
        list(correlate_sequence(paths, m, monitor=mon, callback=mon))


def test_correlate_sequence_rejects_short_sequence_and_bad_bin_factor():
    from br_dic import correlate_sequence

    m = structured_mesh(((0, 10), (0, 10)), 5)
    with pytest.raises(ValueError):
        list(correlate_sequence(["only_one.npy"], m))
    with pytest.raises(ValueError):
        list(correlate_sequence(["a.npy", "b.npy"], m, bin_factor=0))


def test_reference_setup_reuse_matches_fresh_setup(pair2d):
    from br_dic import DICOptions, ReferenceSetup

    f, g, u = pair2d
    g2 = warp_image(f, affine([0.6, 1.1], np.zeros((2, 2))))
    m = structured_mesh(((40, 216), (40, 216)), 16)
    opts = DICOptions(scales=2, regularization="laplacian", reg_length=40, verbose=False)

    setup = ReferenceSetup(f, m, opts)
    for gi in (g, g2):  # the second frame reuses levels built for the first
        fresh = DIC(f, gi, m, opts).run()
        reused = DIC(f, gi, m, opts).run(setup=setup)
        assert np.allclose(reused.U, fresh.U, rtol=0, atol=1e-10)
        assert len(reused.history) == len(fresh.history)
    assert set(setup.levels) == {0, 1}
    setup.prune(1)
    assert set(setup.levels) == {0}

    # a warm-started single-level run reuses level 0 without rebuilding it
    lvl0 = setup.levels[0]
    DIC(f, g2, m, opts, scales=1).run(warm_start=fresh, setup=setup)
    assert setup.levels[0] is lvl0


def test_reference_setup_rejects_mismatch(pair2d):
    from br_dic import DICOptions, ReferenceSetup

    f, g, _ = pair2d
    m = structured_mesh(((40, 216), (40, 216)), 16)
    setup = ReferenceSetup(f, m, verbose=False)
    with pytest.raises(ValueError, match="density"):
        DIC(f, g, m, DICOptions(density=2.0, verbose=False)).run(setup=setup)
    with pytest.raises(ValueError, match="mesh"):
        DIC(f, g, structured_mesh(((40, 216), (40, 216)), 20), verbose=False).run(setup=setup)
    with pytest.raises(ValueError, match="shape"):
        DIC(f[:200], g[:200], m, verbose=False).run(setup=setup)
    # options that do not touch the setup (max_iter, tol, scales...) are allowed
    DIC(f, g, m, verbose=False, max_iter=5, tol=1e-2).run(setup=setup)


def test_correlate_sequence_warm_scales(tmp_path):
    from br_dic import correlate_sequence

    f = speckle_pattern((128, 128), grain=2.0, seed=16)
    m = structured_mesh(((20, 108), (20, 108)), 16)
    translations = [[0.0, 0.0], [4.0, -2.5], [4.4, -2.2], [4.9, -1.8]]
    paths = _save_sequence(tmp_path, f, translations)

    steps = list(correlate_sequence(paths, m, scales=3, verbose=False))  # warm_scales=1 by default
    assert {h["scale"] for h in steps[0].result.history} == {0, 1, 2}  # cold start: full pyramid
    for s in steps[1:]:
        assert {h["scale"] for h in s.result.history} == {0}  # warm start: finest level only
    for s, t in zip(steps, translations[1:]):
        assert np.abs(s.result.displacement - np.array(t)).max() < 0.1

    steps_all = list(correlate_sequence(paths, m, scales=3, warm_scales=None, verbose=False))
    assert all({h["scale"] for h in s.result.history} == {0, 1, 2} for s in steps_all)

    with pytest.raises(ValueError):
        list(correlate_sequence(paths, m, warm_scales=0))


@pytest.mark.parametrize("residual_threshold", [None, 1e-6])  # 1e-6: re-reference every step
def test_correlate_sequence_reuse_setup_is_exact(tmp_path, residual_threshold):
    from br_dic import correlate_sequence

    f = speckle_pattern((128, 128), grain=2.0, seed=17)
    m = structured_mesh(((20, 108), (20, 108)), 16)
    translations = [[0.0, 0.0], [1.0, 0.4], [2.3, 1.1], [3.6, 2.0]]
    paths = _save_sequence(tmp_path, f, translations)
    kw = dict(scales=2, regularization="laplacian", reg_length=40, verbose=False,
              residual_threshold=residual_threshold)

    a = list(correlate_sequence(paths, m, reuse_setup=True, **kw))
    b = list(correlate_sequence(paths, m, reuse_setup=False, **kw))
    for sa, sb in zip(a, b):
        assert sa.reference_index == sb.reference_index
        assert np.allclose(sa.result.U, sb.result.U, rtol=0, atol=1e-10)


def test_correlate_sequence_rereference_moves_mesh_and_composes(tmp_path):
    from br_dic import correlate_sequence

    f = speckle_pattern((192, 192), grain=3.0, seed=18)
    m = structured_mesh(((50, 140), (50, 140)), 15)
    # cumulative stretch + translation: the moved mesh must follow the material
    B = np.array([[0.02, 0.0], [0.0, -0.015]])
    ts = [[0.0, 0.0], [2.0, 1.0], [4.5, 2.2], [7.0, 3.1]]
    paths = []
    for k, t in enumerate(ts):
        frame = warp_image(f, affine(t, k * B))
        p = tmp_path / f"frame_{k:03d}.npy"
        np.save(p, frame.astype(np.float32))
        paths.append(p)

    def u_true(k, X):
        return np.asarray(ts[k]) + X @ (k * B).T

    # near-zero threshold: re-reference after every step
    steps = list(correlate_sequence(paths, m, residual_threshold=1e-6, verbose=False))
    assert [s.reference_index for s in steps] == [0, 1, 2]
    assert steps[0].result.mesh is m  # nothing moved before the first re-reference
    assert np.array_equal(steps[0].U_total, steps[0].result.U)
    for k, s in enumerate(steps, start=1):
        # result.mesh sits where the material is in the reference frame
        ref_k = s.reference_index
        assert np.allclose(s.result.mesh.nodes, m.nodes + u_true(ref_k, m.nodes), atol=0.1)
        # total displacement since frame 0, on the input mesh
        assert np.abs(m.nodal(s.U_total) - u_true(k, m.nodes)).max() < 0.1
        assert s.result.converged
    assert np.array_equal(m.nodes, structured_mesh(((50, 140), (50, 140)), 15).nodes)  # input untouched


def test_correlate_sequence_fft_only_on_first_frame(tmp_path, monkeypatch):
    from br_dic import correlate_sequence
    from br_dic.correlation import dic as dic_module

    calls = []
    real = dic_module.fft_translation
    monkeypatch.setattr(dic_module, "fft_translation", lambda *a, **k: calls.append(1) or real(*a, **k))

    f = speckle_pattern((160, 160), grain=3.0, seed=19)
    m = structured_mesh(((20, 140), (20, 140)), 20)
    paths = _save_sequence(tmp_path, f, [[0.0, 0.0], [1.0, 0.5], [2.0, 1.0], [3.0, 1.5]])

    steps = list(correlate_sequence(paths, m, residual_threshold=1e-6, verbose=False))
    assert [s.reference_index for s in steps] == [0, 1, 2]  # two re-references, still one FFT
    assert len(calls) == 1
    calls.clear()
    list(correlate_sequence(paths, m, init_translation=False, residual_threshold=1e-6, verbose=False))
    assert calls == []


def test_inverted_cells_detection():
    from br_dic.correlation.sequence import _inverted_cells
    from br_dic.meshing import Mesh

    for element in ("quad4", "tri3"):
        m = structured_mesh(((0, 40), (0, 40)), 10, element)
        assert _inverted_cells(m, m) == 0
        mirrored = Mesh(m.nodes * [-1.0, 1.0], m.cells)  # every element turned inside out
        assert _inverted_cells(m, mirrored) == m.n_cells
