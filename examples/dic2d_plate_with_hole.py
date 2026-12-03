"""2D FE-DIC, full pipeline on a synthetic speckled plate with a hole.

image (contrast + rescale) -> segmentation -> marching squares -> gmsh
-> multiscale regularised FE-DIC -> strains -> VTK / HDF5 / screenshot

Run:  uv run python examples/dic2d_plate_with_hole.py
Then open examples/output/dic2d.vtu in ParaView.
"""

from pathlib import Path

import numpy as np

from br_dic import image as im
from br_dic import meshing
from br_dic import postprocessing as post
from br_dic.correlation import ConvergenceMonitor, correlate

out = Path(__file__).parent / "output"
out.mkdir(exist_ok=True)

# --- synthetic images: speckled plate with a hole on a dark background -------------
H, W = 400, 300
y, x = np.mgrid[:H, :W]
plate = (np.abs(x - W / 2) < 110) & (np.hypot(x - W / 2, y - H / 2) > 45)
f = np.where(plate, 0.2 + 0.6 * im.speckle_pattern((H, W), grain=2.0, seed=0), 0.05)
f = f.astype(np.float32) * 0.5 + 0.1  # poor contrast, to show the enhancement step


def u_true(p):  # vertical tension + transverse contraction + a smooth perturbation
    xc, yc = p[:, 0] - W / 2, p[:, 1] - H / 2
    return np.column_stack([-0.003 * xc + 0.3, 0.01 * yc + 0.5 * np.sin(np.pi * xc / 220) - 0.8])


g = im.warp_image(f, u_true)
g = 0.9 * g + 0.03  # grey-level change, handled by the brightness correction

# --- image module: contrast enhancement and (optional) rescaling --------------------
f_n = im.normalize(f)
g_n = im.normalize(g)
print("contrast stretch:", f.min(), f.max(), "->", f_n.min(), f_n.max())

# --- meshing module: segment, marching squares, gmsh -------------------------------
mask = meshing.segment(f_n, sigma=2.0, min_size=500, hole_size=500)  # fill speckle holes
mask = mask & (np.abs(x - W / 2) < 105)  # stay a few pixels inside the edges
mask[:15] = mask[-15:] = False  # material near top/bottom leaves the field of view
mesh = meshing.mesh_image_2d(mask, element_size=12, sigma=1.0, save=out / "plate.msh")
print(mesh)

# --- correlation module: multiscale, equilibrium-gap regularised FE-DIC -----------
# verbose=True (default) prints a convergence table; the monitor plots it live.
monitor = ConvergenceMonitor(metrics=("residual_rms", "grad_rel", "dU_rel"), tol=1e-3)
res = correlate(
    f_n, g_n, mesh,
    scales=3, regularization="equilibrium_gap", reg_length=30, interp_order=3,
    callback=monitor,
)  # fmt: skip
monitor.figure.savefig(out / "dic2d_convergence.png", dpi=90)
err = res.displacement - u_true(mesh.nodes)
print(f"max |error| = {np.abs(err).max():.4f} px, residual rms = {res.residual_rms():.4f}")

# --- post-processing module: VTK, HDF5, images ------------------------------------
post.write_vtu(out / "dic2d.vtu", mesh, res.U, point_data={"error": np.c_[err, 0 * err[:, 0]]})
post.write_image(out / "dic2d_reference.vti", f_n)
post.write_image(out / "dic2d_residual.vti", np.nan_to_num(res.residual_image()), "residual")
post.save_result(out / "dic2d.h5", res, attrs={"example": "plate with hole"})
post.plot_field(mesh, res.U, field="E_yy", image=f_n, screenshot=str(out / "dic2d_Eyy.png"))
print("written to", out)
