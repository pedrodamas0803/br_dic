"""Off-screen pyvista views of a saved 3D DVC result (clipped volumes).

Run after dvc3d_porous_sphere.py:  uv run python examples/show_results_3d.py
"""

from pathlib import Path

import numpy as np
import pyvista as pv

out = Path(__file__).parent / "output"
grid = pv.read(str(out / "dvc3d.vtu"))
ref = pv.read(str(out / "dvc3d_reference.vti"))
resid = pv.read(str(out / "dvc3d_residual.vti"))

# imposed field (binned voxels), see dvc3d_porous_sphere.py
N = 128
p = (grid.points + 0.5) * 2 - 0.5 - N / 2
u_true = np.column_stack([0.003 * p[:, 0] - 0.01 * p[:, 1],
                          0.003 * p[:, 1] + 0.01 * p[:, 0],
                          -0.01 * p[:, 2] + 0.5]) / 2  # fmt: skip
grid.point_data["error"] = np.linalg.norm(grid.point_data["D"] - u_true, axis=1)

clip = grid.clip(normal="y", origin=grid.center, invert=False)
sbar = {"vertical": False, "position_x": 0.2, "width": 0.6}
p = pv.Plotter(shape=(2, 2), off_screen=True, window_size=(1400, 1200))
views = [
    ("D_mag", "retrieved |u| [vox]", "turbo", None),
    ("E_zz", "E_zz Green-Lagrange (imposed ~ -0.01)", "coolwarm", (-0.02, 0.0)),
    ("error", "|error| vs imposed [vox]", "magma", (0.0, 0.1)),
]
for k, (field, title, cmap, clim) in enumerate(views):
    p.subplot(k // 2, k % 2)
    p.add_mesh(clip, scalars=field, cmap=cmap, clim=clim, show_edges=True, edge_color="gray",
               scalar_bar_args={"title": title, **sbar})
    p.add_mesh(grid.extract_feature_edges(), color="black", line_width=1)
    p.view_isometric()
p.subplot(1, 1)
sl = ref.slice(normal="y", origin=ref.center)
rs = resid.slice(normal="y", origin=resid.center)
rs.point_data["abs_res"] = np.abs(rs.point_data["residual"])
rs = rs.threshold(1e-6, scalars="abs_res")  # hide the zeros outside the ROI
p.add_mesh(sl, cmap="gray", show_scalar_bar=False)
p.add_mesh(rs, scalars="residual", cmap="RdBu_r", clim=(-0.3, 0.3),
           scalar_bar_args={"title": "residual (mid y-slice)", **sbar})
p.view_xz()
p.screenshot(str(out / "dvc3d_results.png"))
e = grid.point_data["error"]
print(f"nodes {grid.n_points}, error median {np.median(e):.4f}, 95% {np.percentile(e, 95):.4f}, "
      f"max {e.max():.4f} vox; E_zz cell mean {grid.cell_data['E_zz'].mean():.5f}")
print("saved", out / "dvc3d_results.png")
