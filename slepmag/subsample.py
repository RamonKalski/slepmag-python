"""
subsample.py

Equal-area random subsampling of satellite data.

The sphere is split into near-equal-area triangles by repeatedly dividing an
icosahedron. A point is kept with probability
npts / (number of points in its triangle), so dense areas are thinned and
each triangle keeps about npts points on average.

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import numpy as np
from scipy.spatial import cKDTree

from .regions import _xyz


def icosphere(npoints):
    """Builds the vertices and triangles of a subdivided icosahedron.

    Divides until there are at least npoints vertices (same rule as
    the original subsampling). nsph = 1000 gives 2562 vertices and 5120 triangles.
    """
    t = (1 + np.sqrt(5)) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
                  [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    v /= np.linalg.norm(v, axis=1)[:, None]
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                  [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    nv, ne, nf = 12, 30, 20
    depth = 0
    while nv < npoints:
        depth += 1
        nv, ne, nf = nv + ne, 2 * ne + 3 * nf, 4 * nf
    verts = list(v)
    for _ in range(depth):
        cache = {}
        newf = []

        def mid(a, b):
            """Returns the vertex halfway between a and b (made only once)."""
            key = (min(a, b), max(a, b))
            if key not in cache:
                p = verts[a] + verts[b]
                verts.append(p / np.linalg.norm(p))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            newf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = np.array(newf)
    return np.array(verts), f


def cell_of_points(lon, lat, verts, faces):
    """Returns the index of the triangle that holds each point."""
    p = np.column_stack(_xyz(lon, lat))
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cent = a + b + c
    cent /= np.linalg.norm(cent, axis=1)[:, None]
    # make every triangle counter-clockwise seen from outside
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), cent) < 0
    b2 = np.where(flip[:, None], c, b)
    c2 = np.where(flip[:, None], b, c)
    n1, n2, n3 = np.cross(a, b2), np.cross(b2, c2), np.cross(c2, a)
    tree = cKDTree(cent)
    _, near = tree.query(p, k=8)
    cell = np.full(len(p), -1)
    for k in range(near.shape[1]):
        todo = cell < 0
        if not todo.any():
            break
        j = near[todo, k]
        q = p[todo]
        ok = (np.einsum("ij,ij->i", q, n1[j]) >= -1e-12) \
            & (np.einsum("ij,ij->i", q, n2[j]) >= -1e-12) \
            & (np.einsum("ij,ij->i", q, n3[j]) >= -1e-12)
        idx = np.where(todo)[0][ok]
        cell[idx] = j[ok]
    # fall back to the nearest triangle for any rounding misses
    miss = cell < 0
    cell[miss] = near[miss, 0]
    return cell


def eq_area_subsample(lon, lat, nsph, npts, rng=None, cells=None):
    """Picks a random equal-area subsample. Returns a boolean array (True = keep).

    lon, lat  point coordinates [degrees]
    nsph      fineness of the triangle mesh (see icosphere)
    npts      target number of points kept per triangle
    rng       numpy random Generator (for repeatable runs)
    cells     precomputed cell index per point (saves time over many runs)
    """
    rng = np.random.default_rng() if rng is None else rng
    if cells is None:
        verts, faces = icosphere(nsph)
        cells = cell_of_points(lon, lat, verts, faces)
    count = np.bincount(cells)[cells]
    return rng.random(len(cells)) <= npts / count
