"""Projection-based DVC: point location, ASTRA projector conventions, reconstruction
and a synthetic P-DVC recovery."""

import numpy as np
import pytest

from br_dic import image as im
from br_dic import meshing
from br_dic.meshing import CellLocator

astra = pytest.importorskip("astra")

from br_dic.projection import (  # noqa: E402
    ParallelGeometry,
    ParallelProjector,
    bin_projections,
    correlate_projections,
    deformed_volume,
    projection_translation,
)


@pytest.mark.parametrize("element", ["tet4", "hex8"])
def test_locator_matches_forward_map(element):
    rng = np.random.default_rng(0)
    mesh = meshing.structured_mesh([(2, 30), (3, 25), (1, 20)], 6, element=element)
    mesh.nodes = mesh.nodes + rng.normal(0, 0.4, mesh.nodes.shape)  # distorted cells
    ig = mesh.integration_points(1.0)
    phi, inside = CellLocator(mesh).shape_matrix(ig.coords)
    U = rng.normal(size=mesh.n_nodes)
    assert inside.all()
    np.testing.assert_allclose(phi @ U, ig.phi @ U, atol=1e-10)
    cell, _ = CellLocator(mesh).locate(np.array([[100.0, 0, 0], [0.0, 0, 0]]))
    assert (cell == -1).all()


@pytest.mark.parametrize("kernel", ["linear", "strip"])
@pytest.mark.parametrize("axis,col", [(None, None), ((10.3, 8.1), 14.7)])
def test_projector_convention(kernel, axis, col):
    """A small blob lands on the detector column predicted by ParallelGeometry,
    in the detector row of its slice only. (A blob rather than a single voxel:
    near 45 degrees the Joseph kernel's rays are more than a voxel apart, so a
    lone voxel snaps to the nearest ray.)"""
    shape = (3, 24, 28)
    geom = ParallelGeometry(np.deg2rad([0, 30, 90, 137, 250]), 44, axis=axis, axis_column=col)
    P = ParallelProjector(geom, shape, kernel=kernel)
    yy, xx = np.mgrid[: shape[1], : shape[2]]
    for x, y, z in [(17.3, 6.6, 1), (6.2, 15.5, 2)]:
        v = np.zeros(shape)
        v[z] = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.2**2))
        p = P.forward(v)
        assert np.abs(np.delete(p, z, axis=1)).max() == 0
        centroid = (p[:, z] * np.arange(44)).sum(1) / p[:, z].sum(1)
        np.testing.assert_allclose(centroid, geom.detector_column([[x, y]], shape)[:, 0], atol=0.02)


def test_backprojection_is_adjoint():
    P = ParallelProjector(ParallelGeometry(np.linspace(0, 3, 7), 30), (4, 16, 18))
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=P.volume_shape), rng.normal(size=P.proj_shape)
    assert np.isclose((P.forward(a) * b).sum(), (a * P.back(b)).sum(), rtol=1e-6)


def test_fbp_and_sirt_reconstruct_a_disc():
    geom = ParallelGeometry(np.linspace(0, np.pi, 180, endpoint=False), 96)
    P = ParallelProjector(geom, (1, 64, 64))
    yy, xx = np.mgrid[:64, :64]
    r2 = (xx - 31.5) ** 2 + (yy - 31.5) ** 2
    v = (r2 < 20**2).astype(float)[None]
    core = r2 < 15**2
    assert abs(P.fbp(P.forward(v))[0][core].mean() - 1) < 2e-3
    assert abs(P.sirt(P.forward(v), 200)[0][core].mean() - 1) < 2e-2


def test_binned_projector_matches_binned_projections():
    """Projecting the binned volume (x factor) with the binned projector equals
    binning the full-resolution projections."""
    shape = (16, 40, 44)
    geom = ParallelGeometry(np.deg2rad([0, 40, 100]), 60, axis=(20.7, 18.2), axis_column=31.3)
    P = ParallelProjector(geom, shape)
    v = im.gaussian(im.speckle_pattern(shape, grain=4, seed=2), 2.0)
    p2 = bin_projections(P.forward(v), 2)
    q2 = P.binned(2).forward(im.bin_image(v, 2) * 2)
    assert np.abs(p2 - q2).max() < 0.03 * np.abs(p2).max()


def test_pdvc_recovers_affine_field_from_four_radiographs():
    N = 40
    z, y, x = np.mgrid[:N, :N, :N]
    c = (N - 1) / 2
    r = np.sqrt((x - c) ** 2 + (y - c) ** 2)
    mask = r < 15
    f = np.where(mask, 0.2 + im.speckle_pattern((N,) * 3, grain=2.0, seed=3), 0).astype(np.float32)

    def u_true(p):
        q = p - c
        return np.column_stack([0.01 * q[:, 0] - 0.01 * q[:, 1] + 0.4,
                                0.01 * q[:, 1] + 0.01 * q[:, 0] - 0.3,
                                -0.01 * q[:, 2] + 0.2])  # fmt: skip

    g = im.warp_image(f, u_true)
    P = ParallelProjector(ParallelGeometry(np.deg2rad([0, 45, 90, 135]), 56), f.shape)
    p = P.forward(g)
    p[1] = 1.05 * p[1] + 0.02  # grey-level drift on one radiograph
    lo, hi = c - 15, c + 15
    mesh = meshing.structured_mesh([(lo, hi), (lo, hi), (3, N - 4)], 8, mask=mask, fill=0.3)
    res = correlate_projections(f, p, P, mesh, scales=2, regularization="equilibrium_gap",
                                reg_length=16, verbose=False)
    err = res.displacement - u_true(mesh.nodes)
    assert np.sqrt((err**2).mean()) < 0.05
    assert abs(res.alpha[1] - 0.05) < 5e-3
    gd = deformed_volume(f, mesh, res.U)
    assert np.abs(gd - g)[mask].mean() < 0.1 * np.abs(f - g)[mask].mean()


def test_fft_init_from_two_orthogonal_sums():
    """Radiographs = plain sums along y and x. The FFT init recovers a large
    translation, and P-DVC then converges where a zero start does not."""
    N = 40
    z, y, x = np.mgrid[:N, :N, :N]
    c = (N - 1) / 2
    mask = np.sqrt((x - c) ** 2 + (y - c) ** 2) < 12
    f = np.where(mask, 0.2 + im.speckle_pattern((N,) * 3, grain=2.0, seed=3), 0).astype(np.float32)
    t = np.array([8.3, -7.6, 5.2])
    g = im.warp_image(f, lambda p: np.broadcast_to(t, p.shape))
    p = np.stack([g.sum(axis=1), g.sum(axis=2)])
    P = ParallelProjector(ParallelGeometry([0.0, np.pi / 2], N), f.shape)
    assert np.abs(P.forward(g) - p).max() < 1e-4 * p.max()  # the sums are the 0 / 90 degree views
    t_hat, meas, pred = projection_translation(f, p, P, return_shifts=True)
    assert np.abs(t_hat - t).max() < 0.15
    assert np.abs(meas - pred).max() < 0.15

    lo, hi = c - 12, c + 12
    mesh = meshing.structured_mesh([(lo, hi), (lo, hi), (6, N - 7)], 8, mask=mask, fill=0.3)
    kw = dict(scales=2, regularization="equilibrium_gap", reg_length=24, grey_level_correction=False,
              verbose=False, max_iter=20)
    res = correlate_projections(f, p, P, mesh, **kw)
    assert np.abs(res.displacement - t).max() < 0.1  # (part of the sample leaves the 40^3 volume)
    res0 = correlate_projections(f, p, P, mesh, init_translation=False, **kw)
    assert np.abs(res0.displacement - t).max() > 1.0  # outside the capture range without the init


def test_pdvc_large_translation_needs_sensitivity_update():
    """A 3-voxel rigid motion: refreshed sensitivities converge, including
    material outside the mesh (moved by the extended displacement)."""
    N = 40
    z, y, x = np.mgrid[:N, :N, :N]
    c = (N - 1) / 2
    mask = np.sqrt((x - c) ** 2 + (y - c) ** 2) < 15
    f = np.where(mask, 0.2 + im.speckle_pattern((N,) * 3, grain=2.0, seed=3), 0).astype(np.float32)
    t = np.array([2.5, -1.5, 1.0])
    g = im.warp_image(f, lambda p: np.broadcast_to(t, p.shape))
    P = ParallelProjector(ParallelGeometry(np.deg2rad([0, 45, 90, 135]), 56), f.shape)
    lo, hi = c - 15, c + 15
    mesh = meshing.structured_mesh([(lo, hi), (lo, hi), (3, N - 4)], 8, mask=mask, fill=0.3)
    res = correlate_projections(f, P.forward(g), P, mesh, sensitivity_update=1, max_iter=15,
                                regularization="equilibrium_gap", reg_length=16, verbose=False)
    assert res.converged
    assert np.abs(res.displacement - t).max() < 0.02
