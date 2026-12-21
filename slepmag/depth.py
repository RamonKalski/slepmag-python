"""
depth.py

Finds the source depth from a local spectrum.

Functions:
    chisq_grid           chi-square over a grid of source radius and patch size
    min_chisq_per_depth  smallest chi-square at each depth
    fit_source_depth     best depth and patch size by a simplex search
    chisq_sigma          spread of the reduced chi-square expected from chance
    depth_ranges         depths that fit within chi-square 1, 1 + sigma, ...

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import numpy as np
from scipy.optimize import minimize

from .spectrum import coupling_matrix, wieczorek_spectrum, best_amplitude, reduced_chisq


def _misfit(rs, th, spec, sig, lrng, ltap, rplanet, M):
    """Returns the reduced chi-square of the patch model with its best amplitude."""
    ls = np.arange(min(lrng), max(lrng) + 1)
    w = wieczorek_spectrum(rs, th, rplanet, len(spec) - 1, ltap, M)
    A = best_amplitude(w[ls], spec[ls], sig[ls])
    return reduced_chisq(A * w, spec, sig, lrng), A, A * w


def chisq_grid(spec, sig, rsource, patch_deg, lrng, ltap, rplanet, verbose=True):
    """Computes the reduced chi-square for every (source radius, patch size) pair.

    Returns an array [len(rsource), len(patch_deg)].
    """
    M = coupling_matrix(ltap, len(spec) - 1)
    csq = np.full((len(rsource), len(patch_deg)), np.nan)
    for i, rs in enumerate(rsource):
        if verbose and (i % 50 == 0 or i == len(rsource) - 1):
            print("  depth {} of {}".format(i + 1, len(rsource)))
        for j, th in enumerate(patch_deg):
            csq[i, j] = _misfit(rs, th, spec, sig, lrng, ltap, rplanet, M)[0]
    return csq


def min_chisq_per_depth(csq):
    """Returns the smallest chi-square over patch size, for each source radius."""
    return np.nanmin(csq, axis=1)


def fit_source_depth(spec, sig, lrng, ltap, rplanet,
                     patch_bounds=(0.01, 5.0), depth_bounds=(0.0, 300.0)):
    """Finds the best-fitting source depth, patch size and amplitude.

    The amplitude is solved exactly for each trial point. The search over
    depth and patch size starts from the best point of a coarse grid and runs
    until it converges.

    Returns a dict with depth, rsource, patch_deg, amplitude, chisq, fit
    (the fitted spectrum), converged and at_bound (which bounds the result touches).
    """
    M = coupling_matrix(ltap, len(spec) - 1)

    # coarse grid for the starting point, inside the bounds
    depths = np.linspace(depth_bounds[0], depth_bounds[1], 61)
    patches = np.unique(np.clip([0.1, 0.5, 1.0, 1.5, 2.0], *patch_bounds))
    best = (np.inf, None)
    for d in depths:
        for th in patches:
            c = _misfit(rplanet - d, th, spec, sig, lrng, ltap, rplanet, M)[0]
            if c < best[0]:
                best = (c, [rplanet - d, th])

    bounds = [(rplanet - depth_bounds[1], rplanet - depth_bounds[0]), patch_bounds]
    res = minimize(lambda x: _misfit(x[0], x[1], spec, sig, lrng, ltap, rplanet, M)[0],
                   x0=best[1], method="Nelder-Mead", bounds=bounds,
                   options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 4000})
    rs, th = res.x
    chisq, A, fit = _misfit(rs, th, spec, sig, lrng, ltap, rplanet, M)
    depth = rplanet - rs
    at_bound = []
    if np.isclose(depth, depth_bounds[0], atol=1e-3) or np.isclose(depth, depth_bounds[1], atol=1e-3):
        at_bound.append("depth")
    if np.isclose(th, patch_bounds[0], atol=1e-4) or np.isclose(th, patch_bounds[1], atol=1e-4):
        at_bound.append("patch size")
    return {"depth": depth, "rsource": rs, "patch_deg": th, "amplitude": A,
            "chisq": chisq, "fit": fit, "converged": bool(res.success), "at_bound": at_bound}


def chisq_sigma(lrng, nparam=3):
    """Returns the spread of the reduced chi-square expected from chance.

    This is the standard deviation sqrt(2/nu), with
    nu = (number of degrees in lrng) - nparam.
    """
    nu = max(lrng) - min(lrng) + 1 - nparam
    return float(np.sqrt(2.0 / nu))


def depth_ranges(min_per_depth, depths, lrng, nsig=(0, 1, 2)):
    """Finds the shallowest and deepest depth whose lowest chi-square is at most 1 + k*sigma.

    min_per_depth  lowest chi-square at each depth (min_chisq_per_depth)
    depths         the matching depths [km]
    Returns {k: (shallowest, deepest)}, or {k: None} when no depth qualifies.
    The ends are linearly interpolated between grid depths. When the grid
    ends inside a range, that end is the grid edge.
    """
    order = np.argsort(depths)
    d = np.asarray(depths, dtype=float)[order]
    c = np.asarray(min_per_depth, dtype=float)[order]
    sigma = chisq_sigma(lrng)
    out = {}
    for k in nsig:
        level = 1.0 + k * sigma
        ok = np.flatnonzero(c <= level)
        if ok.size == 0:
            out[k] = None
            continue
        lo, hi = ok[0], ok[-1]
        top = d[lo] if lo == 0 else np.interp(level, [c[lo], c[lo - 1]], [d[lo], d[lo - 1]])
        bot = d[hi] if hi == d.size - 1 else np.interp(level, [c[hi], c[hi + 1]], [d[hi], d[hi + 1]])
        out[k] = (float(top), float(bot))
    return out
