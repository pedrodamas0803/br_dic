"""Figure of a saved 2D result: mesh, retrieved displacements, error, strain, residual.

Run after dic2d_plate_with_hole.py:  uv run python examples/show_results_2d.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.tri import Triangulation

from br_dic.postprocessing import load_result, residual_image, strain

out = Path(__file__).parent / "output"
r = load_result(out / "dic2d.h5")
mesh, U = r["mesh"], r["U"]
u = mesh.nodal(U)
vti = pv.read(str(out / "dic2d_reference.vti"))
ref = vti.point_data["intensity"].reshape(vti.dimensions[1], vti.dimensions[0])
err = pv.read(str(out / "dic2d.vtu")).point_data["error"][:, :2]

tri = Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.cells["tri3"])
eps = strain(mesh, U)
res = residual_image(r["residual"]["coords"], r["residual"]["values"], ref.shape)

fig, axes = plt.subplots(2, 3, figsize=(15, 11), constrained_layout=True)
panels = [
    ("reference image + mesh", None),
    ("retrieved $u_x$ [px]", u[:, 0]),
    ("retrieved $u_y$ [px]", u[:, 1]),
    ("|error| vs. imposed field [px]", np.linalg.norm(err, axis=1)),
    (r"$\varepsilon_{yy}$ (imposed 0.01)", eps[:, 1, 1]),
    ("correlation residual", None),
]
for ax, (title, field) in zip(axes.ravel(), panels):
    ax.imshow(ref, cmap="gray")
    if title.startswith("reference"):
        ax.triplot(tri, lw=0.4, color="tab:orange")
    elif title.startswith("correlation"):
        v = np.nanpercentile(np.abs(res), 99)
        im = ax.imshow(res, cmap="RdBu_r", vmin=-v, vmax=v)
        fig.colorbar(im, ax=ax, shrink=0.8)
    elif field is not None and len(field) == len(eps):
        im = ax.tripcolor(tri, facecolors=field, cmap="turbo", vmin=0.0, vmax=0.02)
        fig.colorbar(im, ax=ax, shrink=0.8)
    else:
        kw = {"vmin": 0, "vmax": np.percentile(field, 98)} if title.startswith("|error") else {}
        im = ax.tripcolor(tri, field, cmap="turbo", shading="gouraud", **kw)
        fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    ax.set_axis_off()
e = np.linalg.norm(err, axis=1)
fig.suptitle(
    f"FE-DIC plate with hole: {mesh.n_nodes} nodes, error median {np.median(e):.3f} px, "
    f"95th pct {np.percentile(e, 95):.3f} px, max {e.max():.2f} px"
)
fig.savefig(out / "dic2d_results.png", dpi=90)
print("saved", out / "dic2d_results.png")
