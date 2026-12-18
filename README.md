# br-dic

Finite-element **digital image correlation (FE-DIC, 2D)** and **digital volume
correlation (DVC, 3D)** in Python: image-based meshing with gmsh, global
regularised correlation and VTK post-processing. Design inspired by UFreckles
(Réthoré) and pyxel (Passieux): pixel-wise integration, a modified Gauss-Newton
solver with a constant Hessian, coarse-to-fine pyramids and mechanical
(equilibrium-gap) regularisation.

## Setup (uv)

```bash
uv sync                   # core: numpy/scipy/scikit-image/gmsh/vtk/pyvista/numba/h5py
uv sync --extra mkl       # + Intel MKL PARDISO sparse solver (multi-threaded)
uv sync --extra gpu       # + CuPy (CUDA 12) for GPU interpolation / sparse products
uv sync --extra jupyter   # + Jupyter Notebook/Lab, ipympl, interactive pyvista (trame)
uv sync --extra projection # + ASTRA Toolbox, for projection-based DVC (CPU, no GPU needed)
uv run jupyter lab        # or: uv run jupyter notebook
uv run br-dic-info        # which accelerations are active
uv run pytest             # test-suite
```

## Package layout

| submodule | contents |
|---|---|
| `br_dic.image` | `Image` (device-resident, cubic B-spline / Numba-linear interpolation), I/O (TIFF stacks, PNG, **HDF5**, NPY, raw), `rescale`, `resize`, `bin_image`, `crop`, `normalize`, `gamma`, `equalize_hist`, `clahe`, `gaussian`, `median`, `unsharp_mask`, `speckle_pattern`, `warp_image` |
| `br_dic.meshing` | `Mesh` (tri3/quad4/tet4/hex8, mixed), `segment`, `contours_2d` (marching squares) + `nest_polygons`, `surface_3d` (marching cubes), `mesh_image_2d` / `mesh_image_3d` (gmsh; `quads=True` / `hexes=True` for quad4 / hex8), `structured_mesh`, `CellLocator` (point location in tet4/hex8 meshes) |
| `br_dic.correlation` | `DIC`/`correlate`, `DICOptions`, regularisations `tikhonov`, `laplacian`, `equilibrium_gap`, `SparseSolver` |
| `br_dic.postprocessing` | strains (small / Green-Lagrange / Hencky), equivalent & principal strains, residual maps, `.vtu`/`.vti`/`.pvd` export, HDF5 results, pyvista & matplotlib plots |
| `br_dic.projection` | projection-based DVC from parallel-beam radiographs: `ParallelGeometry`, `ParallelProjector` (ASTRA, with `fbp`/`sirt`), `correlate_projections`/`PDVC`, `deformed_volume` |

Coordinates are pixels in `(x, y[, z])` order, `x` along the last array axis.
Displacement vectors are component-blocked: `U = [ux(nodes), uy(nodes), (uz)]`;
use `mesh.nodal(U)` for an `(n_nodes, ndim)` array.

## Minimal example

```python
from br_dic import image as im, meshing, postprocessing as post
from br_dic.correlation import correlate

f = im.normalize(im.load_image("ref.tif"))         # 2D image or 3D stack
g = im.normalize(im.load_image("def.tif"))
mask = meshing.segment(f, sigma=2, hole_size=500)   # material mask
mesh = meshing.mesh_image_2d(mask, element_size=12)  # mesh_image_3d for volumes

res = correlate(f, g, mesh, scales=3,
                regularization="equilibrium_gap", reg_length=30)
post.write_vtu("result.vtu", mesh, res.U)            # open in ParaView
post.save_result("result.h5", res)
```

### Convergence feedback

With `verbose=True` (default) every Gauss-Newton iteration prints a line
(values illustrative):

```
   it   residual     r/r0       cost   reg.cost  |grad|/g0   |dU|/|U|  max|dU|px    out  time(s)
    1  6.912e-01   1.0000  4.778e-01  0.000e+00  1.000e+00  1.000e+00  2.311e+00      0    0.041
```

residual RMS (normalised grey levels) and its ratio to the scale's first
iteration, total / regularisation cost, relative gradient norm, update size,
points mapped outside the image and iteration time. The same values are in
`res.history` (also saved to HDF5). For a live plot or custom logic, pass a
callback; returning `True` stops the current scale:

```python
from br_dic import ConvergenceMonitor
mon = ConvergenceMonitor(metrics=("residual_rms", "grad_rel", "dU_rel"))
res = correlate(f, g, mesh, scales=3, callback=mon)    # window updates live
post.plot_convergence(res)                             # or afterwards
```

### Jupyter notebooks

With the `jupyter` extra (`pip install "br-dic[jupyter]"`) everything works in a
notebook (JupyterLab, VS Code): `ConvergenceMonitor` redraws in the running
cell's output, the matplotlib plots (`Mesh.plot`, `plot_convergence`,
`plot_residual`, three orthogonal slices for volumes) show inline (or zoomable with `%matplotlib widget`), and
`plot_field` shows an interactive 3D view. For volumes, `plot_mesh_slices(mesh,
volume)` draws the mesh over three orthogonal slices (`style="slices"` for the
element cross-sections on each slice, `U=res.U, field="E_zz"` to colour them). Choose how pyvista renders with
`pv.set_jupyter_backend("trame")` (interactive, needs the kernel), `"html"`
(interactive, kept in the saved notebook) or `"static"` (PNG).

### Pre-alignment and warm start

For large rigid offsets between the images, set an initial translation by hand
on the middle slices (notebook widget: sliders, overlay / difference /
checkerboard views, an FFT "auto" button) and start the correlation from it:

```python
from br_dic import PreAligner
al = PreAligner(f, g)                     # last line of a cell: shows the widget
res = correlate(f, g, mesh, warm_start=al, scales=2, ...)
```

`warm_start` also takes a translation `(dx, dy[, dz])`, nodal displacements,
a previous `DICResult` on the same mesh, or a function `u(points)`.

See `examples/` for complete 2D and 3D pipelines (`dic2d_plate_with_hole.py`,
`dvc3d_porous_sphere.py`), the same 2D pipeline as a notebook
(`dic2d_plate_with_hole.ipynb`), and `show_results_*.py` for the result figures.

## Projection-based DVC (parallel beam)

Measures a 3D displacement field from a **full scan of the reference** and only
**a few radiographs of each deformed state**, then gives back the deformed 3D
volume. The reference volume `f`, transported by the FE displacement, is
projected and compared with the radiographs:
`min sum_a |p_a - (1 + alpha_a) P_a[f(x*(y))] - beta_a|^2 + w U^T L U`, with
`x* + u(x*) = y` and an affine grey-level drift `(alpha_a, beta_a)` per angle.

```python
from br_dic.projection import ParallelGeometry, ParallelProjector, correlate_projections, deformed_volume

full = ParallelProjector(ParallelGeometry(angles_ref, n_det, axis_column=cor), volume_shape)
f = full.sirt(p_ref)                     # or full.fbp(p_ref): sharp reference, same geometry
P = ParallelProjector(ParallelGeometry(angles_def, n_det, axis_column=cor), volume_shape)
res = correlate_projections(f, p_def, P, mesh, scales=2,
                            regularization="equilibrium_gap", reg_length=24)
g = deformed_volume(f, mesh, res.U)      # 3D image of the deformed state
```

* Projections are line integrals (`-log` of flat/dark-corrected transmission),
  indexed `[angle, row, column]`; detector row `r` sees slice `z = r`.
* Geometry: rotation axis parallel to `z` through `axis=(ax, ay)` (default: the
  volume centre), projected on detector column `axis_column` (the centre of
  rotation). Column of a point: `axis_column + ((x-ax) cos t + (y-ay) sin t) / det_spacing`.
  No axis tilt: correct it in the radiographs first.
* ASTRA builds the 2D projection matrix once (CPU `linear`/`strip`/`line`
  kernels). Projection, the exact adjoint and the sensitivities are sparse products.
* Rigid-body start (`init_translation=True`, the default): each radiograph is
  phase-correlated with the projection of the reference. A volume translation
  `t` shifts view `a` by `(tx cos + ty sin)/det_spacing` columns and `tz` rows,
  and `t` is fitted by least squares (`projection_translation`; at least two
  non-parallel views give all three components).
* The sensitivities `P[grad f . phi]` are built once per scale. For motions
  larger than the texture size that remain after the rigid start, pass
  `sensitivity_update=k` (rebuild every `k` iterations) and/or a `warm_start`.
* Reconstruct the reference **without a smoothing filter**. A blurred reference
  cannot reproduce sharp radiographs, and the mismatch biases the displacements.
* Few angles make the problem ill-posed. Use a coarse mesh and/or regularisation.
  The final residual should reach the radiograph noise level.

See `examples/pdvc3d_parallel.py`. With 3 noisy radiographs it recovers a
compression + twist field to 0.03 voxel RMS.

## Algorithm

For nodal displacements `U`, minimise
`sum_p w_p [f(x_p) - g(x_p + u(x_p))]^2 + a U^T L U`.

* Integration points: every element is sub-sampled in its reference frame at
  roughly one point per pixel; `phi` (sparse, points x nodes) interpolates `U`.
* Modified Gauss-Newton: `H = (grad f . phi)^T W (grad f . phi)` is assembled and
  factorised **once**; each iteration only interpolates `g` and does sparse
  products.
* Brightness/contrast correction: zero-mean, unit-std normalisation over the ROI.
* Multiscale: 2x-binned pyramid. Coarse levels are always regularised
  (`coarse_reg_length`) to stabilise them.
* Regularisation weight from the length `l0` by plane-wave normalisation;
  `laplacian` and `equilibrium_gap` act on interior nodes and are completed by
  a Laplace-Beltrami term along the boundary.
* `init_translation=True` (the default) gives a rigid FFT phase-correlation
  initial guess; pass `init_translation=False` to start from zero.

## Hardware acceleration

* **GPU (CuPy)**: images, B-spline coefficients, interpolation and every
  point-wise sparse product stay on the device (`BRDIC_DEVICE=gpu|cpu|auto`).
* **CPU**: Numba-parallel linear interpolation (`interp_order=1`), MKL PARDISO
  for the FE system, multi-threaded gmsh (HXT tetrahedral mesher).
* The FE system (size = number of DOFs) is always solved on the CPU.

## Limitations / next steps

* Linear elements only (no tri6/tet10 yet); small-strain regularisation.
* Integration in 3D builds a points x nodes sparse matrix: for very large volumes
  (> ~1e8 voxels in the ROI) bin the volume or lower `density`.
* The hole/edge of a segmented ROI should sit slightly inside the speckled
  material: pixels from the background degrade nearby nodes.
