"""
inversion.py

Regional inversion of vector satellite data with Slepian functions.

Functions:
    slepian_design    field of each Slepian function at the data points
    irls_solve        least squares with iterative reweighting
    local_int_field   inversion of vector data for one J

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import numpy as np

from .harmonics import design_rows, addmon, lmax_of


def slepian_design(H, theta, phi, rad, rplanet, chunk=None):
    """Computes the field of every Slepian function (columns of H) at the data points.

    Returns F with shape [3*npoints, J]: radial rows first, then
    colatitudinal, then longitudinal.
    """
    lmax = lmax_of(H)
    idx = addmon(lmax)
    n = len(theta)
    F = np.empty((3, n, H.shape[1]))
    chunk = chunk or max(1, int(1e7 // ((lmax + 1) ** 2)))
    for i0 in range(0, n, chunk):
        sl = slice(i0, min(n, i0 + chunk))
        A = design_rows(theta[sl], phi[sl], rad[sl], rplanet, lmax, idx)
        for k in range(3):
            F[k, sl] = A[k] @ H
    return F.reshape(3 * n, H.shape[1])


def irls_solve(F, d, niter=10):
    """Fits d by F with least squares and iteratively reweighted residuals.

    An ordinary least squares start, then niter passes where each datum is weighted by
    1/|residual| (residuals below 1e-4 times the median |datum| are raised to
    that value). This approximates a least absolute deviation fit, which
    reduces the pull of outliers.
    """
    if F.shape[0] < F.shape[1]:
        raise ValueError("Too few data ({} values) for {} Slepian functions.".format(*F.shape))
    s = np.linalg.solve(F.T @ F, F.T @ d)
    thresh = 1e-4 * np.median(np.abs(d))
    for _ in range(niter):
        r = np.abs(d - F @ s)
        r[r < thresh] = thresh
        w = 1.0 / r
        Fw = F * w[:, None]
        s = np.linalg.solve(F.T @ Fw, Fw.T @ d)
    return s


def local_int_field(data, rad, theta, phi, H, J, rplanet, niter=10, F=None):
    """Builds an internal-field model from vector data using the best J Slepian functions.

    data     [Br, Btheta, Bphi] stacked into one vector (or a list of three)
    rad      radius of each data point [km]
    theta    colatitude [radians]
    phi      longitude [radians]
    H        Slepian functions from vector_slepian (at least J columns)
    J        number of Slepian functions to use
    rplanet  planet radius [km]
    F        optional precomputed slepian_design for these points

    Returns unit-normalized potential coefficients (ADDMON) at rplanet.
    """
    if isinstance(data, (list, tuple)):
        data = np.concatenate([np.ravel(x) for x in data])
    if F is None:
        F = slepian_design(H[:, :J], theta, phi, rad, rplanet)
    s = irls_solve(F[:, :J], data, niter)
    return H[:, :J] @ s
