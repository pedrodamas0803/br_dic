"""Projection-based DVC (P-DVC) with parallel-beam radiographs, on synthetic data.

full reference scan (180 angles) -> FBP reference volume -> mesh
few noisy radiographs of the deformed sample -> P-DVC (displacement + grey-level drift)
-> deformed 3D volume, displacement field -> VTK

Run:  uv sync --extra projection
      uv run python examples/pdvc3d_parallel.py

With real data, ``proj`` arrays are ``-log((I - dark) / (flat - dark))``,
indexed ``[angle, row, column]``, and the reference must be reconstructed with
the same ParallelGeometry (axis, centre of rotation) as the deformed radiographs.
"""

from pathlib import Path

import numpy as np

from br_dic import image as im
from br_dic import meshing
from br_dic import postprocessing as post
from br_dic.projection import ParallelGeometry, ParallelProjector, correlate_projections, deformed_volume

out = Path(__file__).parent / "output"
out.mkdir(exist_ok=True)
rng = np.random.default_rng(0)

# --- synthetic sample: textured cylinder (attenuation per voxel) --------------------
N, n_det = 64, 96
z, y, x = np.mgrid[:N, :N, :N]
c = (N - 1) / 2
solid = np.sqrt((x - c) ** 2 + (y - c) ** 2) < 24
f_true = np.where(solid, 0.01 + 0.02 * im.speckle_pattern((N,) * 3, grain=2.5, seed=1), 0).astype(np.float32)


def u_true(p):  # compression along z, lateral expansion, small twist, rigid shift
    q = p - c
    return np.column_stack([0.004 * q[:, 0] - 0.008 * q[:, 1] + 0.6,
                            0.004 * q[:, 1] + 0.008 * q[:, 0] - 0.4,
                            -0.01 * q[:, 2] + 0.3])  # fmt: skip


g_true = im.warp_image(f_true, u_true)

# --- reference: full scan + FBP ------------------------------------------------------
full = ParallelGeometry(np.linspace(0, np.pi, 180, endpoint=False), n_det)
P_full = ParallelProjector(full, (N, N, N))
p_ref = P_full.forward(f_true)
p_ref += rng.normal(0, 0.005 * p_ref.max(), p_ref.shape)
# NB: no smoothing filter (e.g. Hann) here: a blurred reference cannot reproduce
# the sharp radiographs, and that mismatch biases the measured displacements.
# SIRT (or FBP with the plain Ram-Lak filter) keeps the reference sharp.
f = P_full.sirt(p_ref, n_iter=100)
print("reference reconstructed:", f.shape)

# --- deformed state: only a few radiographs ----------------------------------------
few = ParallelGeometry(np.deg2rad([0, 60, 120]), n_det)
P = ParallelProjector(few, (N, N, N))
p_def = P.forward(g_true)
p_def = 1.03 * p_def + 0.01  # beam intensity drift
p_def += rng.normal(0, 0.005 * p_def.max(), p_def.shape)
print(P)

# --- mesh of the reference ---------------------------------------------------------
mask = meshing.segment(f, sigma=1.5, min_size=1000)
mesh = meshing.structured_mesh(None, 10, mask=mask, fill=0.3)
print(mesh)

# --- P-DVC -------------------------------------------------------------------------
res = correlate_projections(f, p_def, P, mesh, scales=2,
                            regularization="equilibrium_gap", reg_length=24)  # fmt: skip
err = res.displacement - u_true(mesh.nodes)
print(f"displacement error: rms {np.sqrt((err**2).mean()):.3f} vox, max {np.abs(err).max():.3f} vox")
print("grey-level drift per angle: alpha", res.alpha.round(3), "beta", res.beta.round(4))

# --- the retrieved 3D image of the deformed state ----------------------------------
g = deformed_volume(f, mesh, res.U)
post.write_vtu(out / "pdvc3d.vtu", mesh, res.U, strain_kind="green_lagrange")
post.write_image(out / "pdvc3d_reference.vti", f)
post.write_image(out / "pdvc3d_deformed.vti", g, "deformed")
np.save(out / "pdvc3d_residual_projections.npy", res.residual)
print("written to", out)
