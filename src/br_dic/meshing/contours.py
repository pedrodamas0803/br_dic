"""Segmentation and boundary extraction: marching squares (2D) and marching cubes (3D)."""

from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
from skimage import filters, measure

from ..backend import to_numpy


def segment(
    image,
    threshold: float | None = None,
    sigma: float = 0.0,
    invert: bool = False,
    fill_holes: bool = False,
    min_size: int = 0,
    hole_size: int = 0,
    keep_largest: bool = False,
) -> np.ndarray:
    """Threshold an image into a binary mask of the material.

    Steps, in order: optional Gaussian blur, threshold, hole filling, removal
    of small components.

    Parameters
    ----------
    image : array or Image
        2D image or 3D volume.
    threshold : float, optional
        Grey level separating the phases; default Otsu's threshold of the
        (blurred) image.
    sigma : float
        Gaussian blur (pixels) applied before thresholding, to reduce noise
        and speckle; 0 disables it.
    invert : bool
        Select the dark phase (``<= threshold``) instead of the bright one
        (``> threshold``).
    fill_holes : bool
        Fill every enclosed cavity, whatever its size.
    hole_size : int
        If ``fill_holes`` is off: fill only enclosed background regions
        smaller than this many pixels (e.g. dark speckles inside the
        material). Background regions touching the image border are outside
        the sample, not holes, and are never filled.
    min_size : int
        Drop material components smaller than this many pixels.
    keep_largest : bool
        Keep only the largest material component (``min_size`` is then
        irrelevant).

    Returns
    -------
    ndarray of bool
        Same shape as ``image``.
    """
    img = to_numpy(image.pix if hasattr(image, "pix") else image).astype(np.float32)
    if sigma > 0:
        img = ndi.gaussian_filter(img, sigma)
    t = filters.threshold_otsu(img) if threshold is None else threshold
    mask = img <= t if invert else img > t
    if fill_holes:
        mask = ndi.binary_fill_holes(mask)
    elif hole_size:
        lab, n = ndi.label(~mask)
        if n:
            sizes = np.bincount(lab.ravel())
            small = sizes < hole_size
            small[0] = False
            for ax in range(lab.ndim):  # regions open to the border are not holes
                small[np.take(lab, 0, axis=ax)] = False
                small[np.take(lab, -1, axis=ax)] = False
            mask = mask | small[lab]
    if min_size or keep_largest:
        lab, n = ndi.label(mask)
        if n:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            keep = sizes >= max(min_size, 1)
            if keep_largest:
                keep = np.zeros_like(keep)
                keep[np.argmax(sizes)] = True
            mask = keep[lab]
    return mask


def envelope(
    mask,
    method: str = "slice_hull",
    axis: int = 0,
    sigma: float = 4.0,
    erode: int = 2,
    keep_largest: bool = True,
) -> np.ndarray:
    """Smooth outer envelope of a material mask, to mesh the whole sample.

    Pores and surface roughness end up inside the envelope, where they are
    correlated as texture, and the envelope has no thin features, so it meshes
    reliably with :func:`mesh_image_3d`.

    Parameters
    ----------
    mask : array of bool
        2D or 3D material mask (e.g. from :func:`segment`).
    method : {"slice_hull", "smooth"}
        ``"slice_hull"``: convex hull of the mask in each slice along
        ``axis`` (for samples convex in cross-section, such as cores and
        cylinders; in 2D, the convex hull of the whole mask).
        ``"smooth"``: morphological closing of radius ``ceil(sigma)`` (seals
        pores open to the surface up to ~``2 sigma`` wide), holes filled (in
        3D also slice by slice along ``axis``, for pores cut by the volume
        border), then Gaussian-blurred with ``sigma`` and re-thresholded at
        0.5 (any shape; larger ``sigma`` rounds off more).
    axis : int
        Array axis along which slices are taken (0 = z for a ``[z, y, x]``
        volume). 3D only.
    sigma : float
        Smoothing scale in pixels for ``"smooth"``; unused by
        ``"slice_hull"``.
    erode : int
        Erosion steps (1 pixel each) applied at the end, to keep the mesh off
        the material surface (the volume border does not erode).
    keep_largest : bool
        Use only the largest connected component of ``mask``.

    Returns
    -------
    ndarray of bool
        The envelope, same shape as ``mask``, without holes.

    Raises
    ------
    ValueError
        If ``method`` is unknown, or the envelope is empty (e.g. eroded away).
    """
    from skimage.morphology import convex_hull_image

    m = np.asarray(to_numpy(mask), bool)
    if keep_largest:
        lab, n = ndi.label(m)
        if n > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            m = lab == np.argmax(sizes)
    if method == "slice_hull":
        if m.ndim == 2:
            out = convex_hull_image(m) if m.any() else m.copy()
        else:
            out = np.zeros_like(m)
            src, dst = np.moveaxis(m, axis, 0), np.moveaxis(out, axis, 0)  # dst is a view of out
            for i, s in enumerate(src):
                if s.any():
                    dst[i] = convex_hull_image(s)
    elif method == "smooth":
        # close open pores (fill_holes only fills enclosed ones); pad so the border does not erode
        r = max(int(np.ceil(sigma)), 1)
        st = ndi.iterate_structure(ndi.generate_binary_structure(m.ndim, 1), r)
        out = ndi.binary_closing(np.pad(m, r, mode="edge"), st)[(slice(r, -r),) * m.ndim]
        out = ndi.binary_fill_holes(out)
        if m.ndim == 3:  # pores cut by the volume border are open in 3D but closed per slice
            src = np.moveaxis(out, axis, 0)
            out = np.moveaxis(np.stack([ndi.binary_fill_holes(s) for s in src]), 0, axis)
        if sigma > 0:
            out = ndi.gaussian_filter(out.astype(np.float32), sigma) > 0.5
    else:
        raise ValueError(f"unknown method {method!r}: use 'slice_hull' or 'smooth'")
    out = ndi.binary_fill_holes(out)
    if erode:
        out = ndi.binary_erosion(out, iterations=int(erode), border_value=1)
    if not out.any():
        raise ValueError("empty envelope: check the mask / reduce erode")
    return out


def _prepare(field, level, sigma, close_border: bool = False):
    """Prepare an image or mask for marching squares / cubes.

    Converts to float32 and picks the iso-level (0.5 for a boolean mask,
    Otsu for a grey image, unless ``level`` is given). With ``close_border``
    the outermost pixel layer is set to "outside" first. Then blurs with
    ``sigma`` and pads one pixel of "outside" on every side, so that contours
    touching the image border come out closed.

    Returns ``(padded array, level)``; padded coordinates are shifted by +1.
    """
    a =to_numpy(field.pix if hasattr(field, "pix") else field)
    if a.dtype == bool:
        a = a.astype(np.float32)
        level = 0.5 if level is None else level
    else:
        a = a.astype(np.float32)
        level = float(filters.threshold_otsu(a)) if level is None else level
    if close_border:  # outermost layer counts as outside, before the blur so it closes smoothly
        out = min(float(a.min()), level)
        for ax in range(a.ndim):
            idx: list[slice | int] = [slice(None)] * a.ndim
            for i in (0, -1):
                idx[ax] = i
                a[tuple(idx)] = out
    if sigma > 0:
        a = ndi.gaussian_filter(a, sigma)
    lo = min(float(a.min()), level) - 1.0
    # pad with "outside" so contours touching the image border get closed
    return np.pad(a, 1, mode="constant", constant_values=lo), level


def contours_2d(field, level: float | None = None, sigma: float = 0.0, tolerance: float = 0.5,
                min_length: int = 8) -> list[np.ndarray]:
    """Extract the closed outlines of a 2D mask or image by marching squares.

    Parameters
    ----------
    field : array or Image
        Boolean mask (contoured at 0.5) or grey image (contoured at
        ``level``).
    level : float, optional
        Iso-value for a grey image; default Otsu's threshold. Ignored for a
        boolean mask.
    sigma : float
        Gaussian blur (pixels) before contouring, for smoother outlines.
    tolerance : float
        Douglas-Peucker simplification tolerance in pixels (0 keeps every
        marching-squares vertex).
    min_length : int
        Polygons with fewer than ``min_length // 2`` vertices after
        simplification are dropped (as are those with fewer than 3 vertices
        or an area of 1 pixel or less).

    Returns
    -------
    list of ndarray
        Polygons ``(n, 2)`` in ``(x, y)`` pixel coordinates, the first vertex
        not repeated at the end, clipped to the image. Contours touching the
        image border are closed along it.
    """
    a, level = _prepare(field, level, sigma)
    shape = np.array(a.shape) - 2
    polys = []
    for c in measure.find_contours(a, level):
        c = np.clip(c - 1.0, 0.0, shape - 1.0)
        if tolerance > 0:
            c = measure.approximate_polygon(c, tolerance)
        if np.allclose(c[0], c[-1]):
            c = c[:-1]
        if len(c) >= 3 and len(c) >= min_length // 2 and abs(polygon_area(c)) > 1.0:
            polys.append(c[:, ::-1].copy())
    return polys


def polygon_area(p: np.ndarray) -> float:
    """Signed area of a polygon ``(n, 2)`` by the shoelace formula.

    Positive for counter-clockwise vertices in a y-up frame, which is
    clockwise as displayed in image coordinates (y down). The polygon is
    closed implicitly (last vertex joined to the first).
    """
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def nest_polygons(polys: list[np.ndarray]) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Group closed, non-intersecting polygons into ``(outer, [holes])`` regions.

    A polygon contained in an even number of others is an outer boundary; one
    contained in an odd number is a hole of the innermost enclosing outer.
    So a material island inside a hole becomes a separate region.
    Containment is tested with the first vertex of each polygon.

    Parameters
    ----------
    polys : list of ndarray
        Polygons ``(n, 2)``, e.g. from :func:`contours_2d`.

    Returns
    -------
    list of (ndarray, list of ndarray)
        One ``(outer, holes)`` pair per region, ready for
        :func:`mesh_polygons_2d`.
    """
    n = len(polys)
    inside = np.zeros((n, n), bool)  # inside[i, j]: polygon i lies inside polygon j
    for j in range(n):
        for i in range(n):
            if i != j:
                inside[i, j] = measure.points_in_poly(polys[i][:1], polys[j])[0]
    depth = inside.sum(axis=1)
    regions: dict[int, tuple[np.ndarray, list]] = {}
    for i in np.argsort(depth):
        if depth[i] % 2 == 0:
            regions[i] = (polys[i], [])
        else:
            parents = [j for j in np.flatnonzero(inside[i]) if depth[j] == depth[i] - 1]
            if parents:
                regions[parents[0]][1].append(polys[i])
    return list(regions.values())


def surface_3d(field, level: float | None = None, sigma: float = 0.0, step_size: int = 1):
    """Extract the boundary surface of a 3D mask or volume by marching cubes.

    Parameters
    ----------
    field : array or Image
        Boolean mask (surface at 0.5) or grey volume (surface at ``level``),
        ``[z, y, x]``.
    level : float, optional
        Iso-value for a grey volume; default Otsu's threshold.
    sigma : float
        Gaussian blur (voxels) before extraction, for a smoother surface.
    step_size : int
        Marching-cubes stride in voxels; > 1 gives a coarser surface with
        fewer triangles.

    Returns
    -------
    verts : ndarray, shape (n, 3)
        Vertex positions in ``(x, y, z)`` voxel coordinates.
    faces : ndarray of int64, shape (m, 3)
        Vertex indices of each triangle.

    Notes
    -----
    Material touching the volume border is closed about half a voxel inside it:
    the outermost voxel layer counts as outside. (Closing it outside and clipping
    back onto the border flattened walls into the border plane, leaving
    overlapping triangles that gmsh rejects or crashes on.)
    """
    a, level = _prepare(field, level, sigma, close_border=True)
    verts, faces, _, _ = measure.marching_cubes(
        a, level=level, step_size=step_size, allow_degenerate=False
    )
    verts = np.clip(verts - 1.0, 0.0, np.array(a.shape) - 3.0)
    return np.ascontiguousarray(verts[:, ::-1]), faces.astype(np.int64)
