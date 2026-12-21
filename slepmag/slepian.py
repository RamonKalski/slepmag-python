"""
slepian.py

Slepian functions for a region.

Functions:
    scalar_slepian    classical scalar Slepian functions (tapers)
    vector_slepian    altitude-aware gradient-vector Slepian functions:
                      potentials whose field at satellite altitude is best
                      concentrated inside the region

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import os

import numpy as np
from scipy.linalg import eigh

from .harmonics import n_coef


def _solve_blocks(blocks, n, keep):
    """Finds the top eigenpairs of a block-diagonal kernel, merged and sorted."""
    vals, vecs, cols = [], [], []
    for idx, K in blocks:
        nb = idx.size
        k = min(keep, nb)
        if nb <= 400 or k > nb // 2:
            w, v = eigh(K)
            w, v = w[nb - k:], v[:, nb - k:]
        else:
            w, v = eigh(K, subset_by_index=[nb - k, nb - 1], driver="evr")
        vals.append(w)
        vecs.append(v)
        cols.append(idx)
    allv = np.concatenate(vals)
    order = np.argsort(-allv)[:keep]
    G = np.zeros((n, order.size))
    # place each chosen eigenvector into the full coefficient vector
    starts = np.cumsum([0] + [w.size for w in vals])
    for out_col, j in enumerate(order):
        b = np.searchsorted(starts, j, side="right") - 1
        G[cols[b], out_col] = vecs[b][:, j - starts[b]]
    return G, allv[order]


def scalar_slepian(region, lmax, jmax=None):
    """Computes scalar Slepian functions (unit-normalized, ADDMON), best first.

    Returns G [ncoef, J] and the concentration values V [J].
    """
    from .regions import frame_kernel_blocks
    n = n_coef(lmax)
    jmax = n if jmax is None else min(jmax, n)
    blocks = frame_kernel_blocks(region, lmax, "scalar")
    G, V = _solve_blocks(blocks, n, jmax)
    return region.coef_to_geo(G), V


def vector_slepian(region, lmax, rnew, rold, jmax=None, cache_dir=None):
    """Computes altitude-aware gradient-vector Slepian functions, best first.

    region    Box or Cap
    lmax      maximum degree
    rnew      radius where the data are (average satellite radius) [km]
    rold      planet radius, where the potential coefficients live [km]
    jmax      how many functions to keep (default: all)
    cache_dir folder to save and reuse results (None = no saving)

    Returns H [ncoef, J] (unit potential coefficients, ADDMON) and V [J].
    """
    from .regions import frame_kernel_blocks
    n = n_coef(lmax)
    jmax = n if jmax is None else min(jmax, n)
    fname = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        # the shape is in the name, so changing a region's corners never reuses old functions
        fname = os.path.join(cache_dir, "vecslep-{}-{}-L{}-r{:g}-{:g}.npz".format(
            region.name, region.shape_id, lmax, rnew, rold))
        if os.path.exists(fname):
            data = np.load(fname)
            if data["H"].shape[1] >= jmax:
                print("Loaded", fname)
                return data["H"][:, :jmax], data["V"][:jmax]
    print("Building Slepian kernel (L={}) ...".format(lmax))
    blocks = frame_kernel_blocks(region, lmax, "vector", rnew=rnew, rold=rold)
    print("Solving eigenproblem ...")
    G, V = _solve_blocks(blocks, n, jmax)
    del blocks
    H = region.coef_to_geo(G)
    if fname:
        np.savez(fname, H=H, V=V)
        print("Saved", fname)
    return H, V
