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
    """Binary mask of the material (Otsu threshold by default).

    ``invert`` selects the dark phase, ``fill_holes`` removes all internal
    cavities, ``hole_size`` only those smaller than that many pixels (e.g. dark
    speckles), ``min_size`` drops connected components smaller than that and
    ``keep_largest`` keeps only the largest component.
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


def _prepare(field, level, sigma):
    a = to_numpy(field.pix if hasattr(field, "pix") else field)
    if a.dtype == bool:
        a = a.astype(np.float32)
        level = 0.5 if level is None else level
    else:
        a = a.astype(np.float32)
        level = float(filters.threshold_otsu(a)) if level is None else level
    if sigma > 0:
        a = ndi.gaussian_filter(a, sigma)
    lo = min(float(a.min()), level) - 1.0
    # pad with "outside" so contours touching the image border get closed
    return np.pad(a, 1, mode="constant", constant_values=lo), level


def contours_2d(field, level: float | None = None, sigma: float = 0.0, tolerance: float = 0.5,
                min_length: int = 8) -> list[np.ndarray]:
    """Closed iso-contours of a 2D mask/image by marching squares.

    Returns a list of polygons ``(n, 2)`` in (x, y) pixel coordinates (not
    repeating the first vertex), simplified with a Douglas-Peucker ``tolerance``.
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
    """Signed shoelace area."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def nest_polygons(polys: list[np.ndarray]) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Group closed, non-intersecting polygons into ``(outer, [holes])`` regions.

    A polygon contained in an even number of others is an outer boundary; one
    contained in an odd number is a hole of the innermost enclosing outer.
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
    """Triangulated iso-surface of a 3D mask/volume by marching cubes.

    Returns ``verts`` (n, 3) in (x, y, z) voxel coordinates and ``faces`` (m, 3).
    ``step_size > 1`` gives a coarser surface (faster gmsh classification).
    """
    a, level = _prepare(field, level, sigma)
    verts, faces, _, _ = measure.marching_cubes(
        a, level=level, step_size=step_size, allow_degenerate=False
    )
    verts = np.clip(verts - 1.0, 0.0, np.array(a.shape) - 3.0)
    return np.ascontiguousarray(verts[:, ::-1]), faces.astype(np.int64)
