"""3D FE-DVC, full pipeline on a synthetic textured sphere with an internal pore.

volume -> binning + contrast stretch -> segmentation -> marching cubes -> gmsh (tets, HXT)
-> multiscale DVC (GPU if available) -> strains -> VTK / HDF5

Run:  uv run python examples/dvc3d_porous_sphere.py
Set BRDIC_DEVICE=gpu to force the CuPy backend (needs CUDA).
"""

from pathlib import Path

import numpy as np

from br_dic import image as im
from br_dic import meshing
from br_dic import postprocessing as post
from br_dic.backend import get_backend
from br_dic.correlation import ConvergenceMonitor, correlate

out = Path(__file__).parent / "output"
out.mkdir(exist_ok=True)

# --- synthetic volumes (a 2x finer acquisition that we bin) ------------------------
N = 128
z, y, x = np.mgrid[:N, :N, :N]
r = np.sqrt((x - N / 2) ** 2 + (y - N / 2) ** 2 + (z - N / 2) ** 2)
pore = np.sqrt((x - 0.6 * N) ** 2 + (y - N / 2) ** 2 + (z - N / 2) ** 2) < 10
solid = (r < 0.42 * N) & ~pore
f = np.where(solid, 0.3 + 0.7 * im.speckle_pattern((N,) * 3, grain=2.5, seed=1), 0.0)


def u_true(p):  # uniaxial compression along z + small rotation about z
    c = p - N / 2
    return np.column_stack([0.003 * c[:, 0] - 0.01 * c[:, 1],
                            0.003 * c[:, 1] + 0.01 * c[:, 0],
                            -0.01 * c[:, 2] + 0.5])  # fmt: skip


g = im.warp_image(f, u_true, order=3)

# --- image module: binning (2x) and global contrast stretch ------------------------
# NB: do not CLAHE f and g independently: local remapping breaks grey-level
# conservation between the two volumes and biases the measured strain.
fb = im.normalize(im.bin_image(f, 2))
gb = im.normalize(im.bin_image(g, 2))
print("binned volume:", fb.shape)

# --- meshing module: marching cubes + gmsh tetrahedra ------------------------------
mask = meshing.segment(fb, sigma=1.5, min_size=1000, hole_size=200)  # keep the real pore only
mesh = meshing.mesh_image_3d(mask, element_size=6, sigma=1.0, save=out / "sphere.msh")
print(mesh)

# --- correlation module ------------------------------------------------------------
print("backend:", get_backend())
# verbose=True (default) prints a convergence table; the monitor plots it live.
monitor = ConvergenceMonitor(metrics=("residual_rms", "grad_rel", "dU_rel", "n_out"), tol=1e-3)
res = correlate(
    fb, gb, mesh,
    scales=2, regularization="equilibrium_gap", reg_length=20,
    callback=monitor,
)  # fmt: skip
monitor.figure.savefig(out / "dvc3d_convergence.png", dpi=90)


def u_true_binned(p):  # same field expressed in binned voxels
    return u_true((p + 0.5) * 2 - 0.5) / 2


err = res.displacement - u_true_binned(mesh.nodes)
print(f"max |error| = {np.abs(err).max():.4f} vox, residual rms = {res.residual_rms():.4f}")

# --- post-processing module --------------------------------------------------------
post.write_vtu(out / "dvc3d.vtu", mesh, res.U, strain_kind="green_lagrange")
post.write_image(out / "dvc3d_reference.vti", fb)
post.write_image(out / "dvc3d_residual.vti", np.nan_to_num(res.residual_image()), "residual")
post.save_result(out / "dvc3d.h5", res)
print("written to", out)
