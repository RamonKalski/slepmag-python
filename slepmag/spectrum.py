"""
spectrum.py

Local power spectra and the magnetization source model.

Functions:
    local_spectrum      multitaper local spectrum of the field
    coupling_matrix     multitaper coupling matrix
    wieczorek_spectrum  spectrum of a layer of randomly magnetized patches at a depth
    best_amplitude      weighted best-fit scale factor
    reduced_chisq       reduced chi-square misfit
    choose_ltap         smallest taper bandwidth with one well-concentrated taper

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

from functools import lru_cache

import numpy as np
import pyshtools as pysh

from .harmonics import GLQGrid, degree_sums, lmax_of, legendre_4pi
from .slepian import scalar_slepian


def local_spectrum(coef, ltap, region, rplanet, ntap=None):
    """Makes a multitaper estimate of the field spectrum inside a region.

    coef     unit-normalized potential coefficients (ADDMON) at rplanet
    ltap     taper bandwidth
    region   Box or Cap
    rplanet  planet radius [km]
    ntap     number of tapers (default: all (ltap+1)^2)

    Returns spec, sig, tapered, V:
    spec     eigenvalue-weighted multitaper spectrum, degrees 0..Lmax.
             Scaled like the Lowes spectrum of the field: (l+1) times the
             summed squared Schmidt coefficients, divided by rplanet^2.
    sig      eigenvalue-weighted standard deviation over the single-taper spectra
    tapered  single-taper spectra [ntap, Lmax+1]
    V        taper concentration values
    """
    lmax = lmax_of(coef)
    G, V = scalar_slepian(region, ltap)
    nall = (ltap + 1) ** 2
    ntap = nall if ntap is None else min(ntap, nall)
    G, V = G[:, :ntap], V[:ntap]

    grid = GLQGrid(lmax + ltap)
    # the potential at rplanet: sum of unit coefficients times unit harmonics
    field = grid.synth(coef, unit=True)

    ls = np.arange(lmax + 1)
    fact = 4 * np.pi * region.area_fraction()
    tapered = np.zeros((ntap, lmax + 1))
    for a in range(ntap):
        taper = grid.synth(np.pad(G[:, a], (0, (lmax + ltap + 1) ** 2 - G.shape[0])),
                           unit=True)
        prod = grid.analyze(taper * field, lmax, unit=False)    # 4pi coefficients
        tapered[a] = fact * degree_sums(prod ** 2, lmax) / (2 * ls + 1)
    weights = V / V.sum()
    spec = weights @ tapered
    # convert to the field (Lowes-type) spectrum
    conv = (ls + 1) * (2 * ls + 1) ** 2 / rplanet ** 2
    spec = spec * conv
    tapered = tapered * conv[None, :]
    w = np.abs(V)
    mean = (w @ tapered) / w.sum()
    sig = np.sqrt((w @ (tapered - mean) ** 2) / w.sum())
    return spec, sig, tapered, V


def coupling_matrix(ltap, lmax):
    """Builds the multitaper coupling matrix M [lmax+1, lmax+1] (exact).

    For a per-coefficient spectrum s, the expected local spectrum is M @ s.
    """
    M = np.zeros((lmax + 1, lmax + 1))
    p = np.arange(ltap + 1)
    for l in range(lmax + 1):
        for lp in range(max(0, l - ltap), min(lmax, l + ltap) + 1):
            w3j, jmin, jmax = pysh.utils.Wigner3j(l, lp, 0, 0, 0)
            vals = np.zeros(ltap + 1)
            for k, j in enumerate(range(jmin, jmax + 1)):
                if j <= ltap:
                    vals[j] = w3j[k]
            M[l, lp] = np.sum((2 * p + 1) * vals ** 2)
    M = M * (2 * np.arange(lmax + 1) + 1)[None, :] / (ltap + 1) ** 2
    return M


def _schmidt01(lmax, x):
    """Computes Schmidt semi-normalized Legendre P_l0 and P_l1 (no Condon-Shortley phase)."""
    P, _ = legendre_4pi(lmax, x)
    scale = 1.0 / np.sqrt(2 * np.arange(lmax + 1) + 1.0)
    return P[:, 0] * scale[:, None], P[:, 1] * scale[:, None]


@lru_cache(maxsize=4096)
def _patch_shape(patch_deg, lmax):
    """Computes the part of the spectrum that depends only on the patch size (cached)."""
    th = np.radians(patch_deg)
    x0 = np.cos(th)
    ls = np.arange(1, lmax + 1)
    # integrals from x0 to 1 of P_l0*P_10 and P_l1*P_11 (Schmidt), exact by
    # Gauss-Legendre quadrature (the integrands are polynomials)
    xg, wg = np.polynomial.legendre.leggauss(lmax // 2 + 4)
    x = 0.5 * (1 - x0) * xg + 0.5 * (1 + x0)
    w = 0.5 * (1 - x0) * wg
    p0, p1 = _schmidt01(lmax, x)
    int0 = (p0[1:] * x[None, :]) @ w                       # P_10 = x
    int1 = (p1[1:] * np.sqrt(1 - x * x)[None, :]) @ w      # P_11 = sin(theta)
    q0, q1 = _schmidt01(lmax, np.array([x0]))
    pval0 = q0[1:, 0] * np.sin(th) ** 2 / (ls + 2)
    pval1 = q1[1:, 0] * np.sin(th) * np.cos(th) / (ls + 2)
    return 0.5 * (int1 + pval1) ** 2 + (int0 - pval0) ** 2


def wieczorek_spectrum(rsource, patch_deg, rplanet, lmax, ltap=0, M=None, mag=1.0):
    """Computes the spectrum of a layer of randomly magnetized circular patches.

    rsource    radius of the magnetized layer [km]
    patch_deg  angular radius of the magnetized patches [degrees]
    rplanet  planet radius [km]
    lmax     maximum degree
    ltap     taper bandwidth; if > 0 the spectrum is localized with M
    M        coupling matrix from coupling_matrix(ltap, lmax)

    Returns the spectrum for degrees 0..lmax (degree 0 is zero).
    """
    ls = np.arange(1, lmax + 1)
    shape = _patch_shape(float(patch_deg), int(lmax))
    mu0 = 4 * np.pi * 1e7          # overall constant; only scales the amplitude A
    S = mu0 ** 2 * mag * (ls + 1) * (ls + 2) ** 2 / 12.0 * (1.0 / rplanet) ** 2 \
        * (rsource / rplanet) ** (2 * ls + 2) * shape
    S = np.concatenate([[0.0], S])
    if ltap > 0:
        lt = np.arange(lmax + 1)
        if M is None:
            M = coupling_matrix(ltap, lmax)
        s_pd = S / (lt + 1) / (2 * lt + 1)
        S = (M.T @ s_pd) * (lt + 1) * (2 * lt + 1)
    return S


def best_amplitude(model, obs, sig):
    """Returns the scale factor A that best fits A*model to obs, weighted by 1/sig."""
    f = np.asarray(model) / sig
    g = np.asarray(obs) / sig
    return float(f @ g / (f @ f))


def reduced_chisq(model, obs, sig, lrng, nparam=3):
    """Returns the reduced chi-square over the degree range lrng (inclusive)."""
    ls = np.arange(min(lrng), max(lrng) + 1)
    r = (model[ls] - obs[ls]) / sig[ls]
    return float(np.sum(r ** 2) / (ls.size - nparam))


def choose_ltap(region, min_conc=0.5, ltap_max=30):
    """Finds the smallest taper bandwidth with one well-concentrated taper.

    The best taper must have more than min_conc of its energy inside the
    region. Returns (ltap, concentration of the best taper).
    """
    for ltap in range(1, ltap_max + 1):
        V = scalar_slepian(region, ltap)[1]
        if V[0] > min_conc:
            return ltap, float(V[0])
    raise ValueError("No bandwidth up to {} gives a taper above {}.".format(ltap_max, min_conc))
