"""
harmonics.py

Spherical harmonic helpers.

Conventions:
    Real harmonics cos(m*lon) and sin(m*lon), no Condon-Shortley phase.
    "unit" normalization: integral of Y^2 over the sphere is 1.
    "4pi" normalization: integral of Y^2 over the sphere is 4*pi.
        A unit coefficient equals a 4pi coefficient times sqrt(4*pi).
    ADDMON ordering of a coefficient vector: degree by degree, and inside
        each degree m=0, then (m=1 cos, m=1 sin), (m=2 cos, m=2 sin), ...
    Potential coefficients are given at the planet radius rplanet. The
        potential at radius r is V = sum c_lm (rplanet/r)^(l+1) Y_lm.

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import numpy as np
import pyshtools as pysh


def n_coef(lmax):
    """Returns the number of coefficients up to and including degree lmax."""
    return (lmax + 1) ** 2


def lmax_of(coef):
    """Returns the maximum degree of a coefficient vector (or of the rows of a matrix)."""
    n = np.shape(coef)[0]
    lmax = int(round(np.sqrt(n))) - 1
    if (lmax + 1) ** 2 != n:
        raise ValueError("Coefficient length is not a square number.")
    return lmax


def addmon(lmax):
    """Returns the degree, order and cos/sin flag (0 cos, 1 sin) for each ADDMON entry."""
    ls, ms, cs = [], [], []
    for l in range(lmax + 1):
        ls.append(l)
        ms.append(0)
        cs.append(0)
        for m in range(1, l + 1):
            ls += [l, l]
            ms += [m, m]
            cs += [0, 1]
    return np.array(ls), np.array(ms), np.array(cs)


def coef_to_cilm(coef, unit=True):
    """Turns an ADDMON vector into a pyshtools cilm array (4pi normalized)."""
    lmax = lmax_of(coef)
    l, m, c = addmon(lmax)
    cilm = np.zeros((2, lmax + 1, lmax + 1))
    cilm[c, l, m] = coef
    if unit:
        cilm /= np.sqrt(4 * np.pi)
    return cilm


def cilm_to_coef(cilm, lmax=None, unit=True):
    """Turns a pyshtools cilm array (4pi normalized) into an ADDMON vector."""
    if lmax is None:
        lmax = cilm.shape[1] - 1
    l, m, c = addmon(lmax)
    coef = cilm[c, l, m].copy()
    if unit:
        coef *= np.sqrt(4 * np.pi)
    return coef


def degree_sums(values, lmax):
    """Sums an ADDMON-ordered vector over each degree."""
    l, _, _ = addmon(lmax)
    return np.bincount(l, weights=values, minlength=lmax + 1)


# ---------------------------------------------------------------------------
# Legendre functions at arbitrary points
# ---------------------------------------------------------------------------

def legendre_4pi(lmax, x):
    """Computes 4pi-normalized associated Legendre functions and their theta derivatives.

    x is cos(colatitude), any shape (flattened). Returns P and dP, both with
    shape [l, m, k], where dP is the derivative with respect to colatitude.
    No Condon-Shortley phase.
    """
    x = np.asarray(x, dtype=float).ravel()
    s = np.sqrt(np.maximum(0.0, 1.0 - x * x))
    P = np.zeros((lmax + 1, lmax + 2, x.size))
    P[0, 0] = 1.0
    for m in range(1, lmax + 1):
        f = np.sqrt(3.0) if m == 1 else np.sqrt((2.0 * m + 1) / (2.0 * m))
        P[m, m] = f * s * P[m - 1, m - 1]
    for m in range(0, lmax):
        P[m + 1, m] = np.sqrt(2.0 * m + 3) * x * P[m, m]
        for l in range(m + 2, lmax + 1):
            a = np.sqrt((2.0 * l - 1) * (2.0 * l + 1) / ((l - m) * (l + m)))
            b = np.sqrt((2.0 * l + 1) * (l + m - 1) * (l - m - 1)
                        / ((l - m) * (l + m) * (2.0 * l - 3)))
            P[l, m] = a * x * P[l - 1, m] - b * P[l - 2, m]

    # derivative with respect to colatitude, from neighboring orders
    dP = np.zeros((lmax + 1, lmax + 1, x.size))
    for l in range(1, lmax + 1):
        # m = 0
        dP[l, 0] = -np.sqrt(l * (l + 1) / 2.0) * P[l, 1]
        for m in range(1, l + 1):
            down = np.sqrt((l + m) * (l - m + 1.0)) * P[l, m - 1]
            if m == 1:
                down *= np.sqrt(2.0)
            up = np.sqrt((l - m) * (l + m + 1.0)) * P[l, m + 1]
            dP[l, m] = 0.5 * (down - up)
    return P[:, :lmax + 1], dP


def gradient_at_points(coef, theta, phi, rad, rplanet):
    """Computes the gradient of the potential at points.

    coef     unit-normalized potential coefficients (ADDMON), vector or
             matrix with one model per column
    theta    colatitude [radians]
    phi      longitude [radians]
    rad      radius of each point [km]
    rplanet  reference radius of the coefficients [km]

    Returns array [3, npoints] or [3, npoints, nmodels] with the radial,
    colatitudinal and longitudinal components.
    """
    coef = np.asarray(coef, dtype=float)
    single = coef.ndim == 1
    if single:
        coef = coef[:, None]
    lmax = lmax_of(coef)
    theta = np.atleast_1d(theta).astype(float)
    phi = np.atleast_1d(phi).astype(float)
    rad = np.atleast_1d(rad).astype(float)
    out = np.zeros((3, theta.size, coef.shape[1]))
    chunk = max(1, int(1e7 // ((lmax + 1) ** 2)))
    l, m, c = addmon(lmax)
    for i0 in range(0, theta.size, chunk):
        sl = slice(i0, i0 + chunk)
        A = design_rows(theta[sl], phi[sl], rad[sl], rplanet, lmax, (l, m, c))
        for k in range(3):
            out[k, sl] = A[k] @ coef
    return out[..., 0] if single else out


def design_rows(theta, phi, rad, rplanet, lmax, idx=None):
    """Builds the matrix mapping unit potential coefficients to the 3 field components.

    Returns array [3, npoints, ncoef] (radial, colatitudinal, longitudinal).
    """
    if idx is None:
        idx = addmon(lmax)
    l, m, c = idx
    # keep points a hair off the poles, where the longitudinal part is 0/0
    theta = np.clip(theta, 1e-9, np.pi - 1e-9)
    P, dP = legendre_4pi(lmax, np.cos(theta))
    norm = 1.0 / np.sqrt(4 * np.pi)
    trig = np.where(c[:, None] == 0, np.cos(np.outer(m, phi)), np.sin(np.outer(m, phi)))
    dtrig = np.where(c[:, None] == 0, -m[:, None] * np.sin(np.outer(m, phi)),
                     m[:, None] * np.cos(np.outer(m, phi)))
    ratio = rplanet / rad                                   # [k]
    rfac = ratio[None, :] ** (l[:, None] + 2) / rplanet     # [ncoef, k]
    Plm = P[l, m]                                           # [ncoef, k]
    dPlm = dP[l, m]
    sinth = np.sin(theta)
    A = np.empty((3, theta.size, l.size))
    A[0] = (-(l[:, None] + 1) * rfac * Plm * trig * norm).T
    A[1] = (rfac * dPlm * trig * norm).T
    A[2] = (rfac * Plm * dtrig * norm / sinth[None, :]).T
    return A


def field_on_grid(coef, lon, lat, radius, rplanet, components=(1, 2, 3)):
    """Computes the gradient of the potential on a regular grid.

    coef        unit-normalized potential coefficients (ADDMON) at rplanet
    lon, lat    1-D grid vectors [degrees]
    radius      evaluation radius [km]
    components  1 radial, 2 colatitudinal, 3 longitudinal

    Returns a dict {component: array [len(lat), len(lon)]}, same sign
    and scaling as gradient_at_points.
    """
    lmax = lmax_of(coef)
    l, m, c = addmon(lmax)
    theta = np.clip(np.radians(90.0 - np.asarray(lat, dtype=float)), 1e-9, np.pi - 1e-9)
    phi = np.radians(np.asarray(lon, dtype=float))
    P, dP = legendre_4pi(lmax, np.cos(theta))
    rf = (rplanet / radius) ** (np.arange(lmax + 1) + 2) / rplanet / np.sqrt(4 * np.pi)
    # sum over degree for each order: cos and sin parts at every latitude
    a = np.zeros((lmax + 1, 2, theta.size))     # radial weights
    b = np.zeros((lmax + 1, 2, theta.size))     # theta derivative
    g = np.zeros((lmax + 1, 2, theta.size))     # plain Legendre (for longitude)
    for k in range(l.size):
        w = coef[k] * rf[l[k]]
        a[m[k], c[k]] += -(l[k] + 1) * w * P[l[k], m[k]]
        b[m[k], c[k]] += w * dP[l[k], m[k]]
        g[m[k], c[k]] += w * P[l[k], m[k]]
    ms = np.arange(lmax + 1)
    cosm = np.cos(np.outer(ms, phi))
    sinm = np.sin(np.outer(ms, phi))
    out = {}
    if 1 in components:
        out[1] = a[:, 0].T @ cosm + a[:, 1].T @ sinm
    if 2 in components:
        out[2] = b[:, 0].T @ cosm + b[:, 1].T @ sinm
    if 3 in components:
        sinth = np.sin(theta)[:, None]
        out[3] = ((g[:, 0].T * ms) @ (-sinm) + (g[:, 1].T * ms) @ cosm) / sinth
    return out


# ---------------------------------------------------------------------------
# Global grids (Gauss-Legendre quadrature, via pyshtools)
# ---------------------------------------------------------------------------

class GLQGrid:
    """Gauss-Legendre grid that represents fields up to degree lgrid exactly."""

    def __init__(self, lgrid):
        self.lgrid = lgrid
        self.zero, self.w = pysh.expand.SHGLQ(lgrid)
        lat, lon = pysh.expand.GLQGridCoord(lgrid, extend=False)
        self.lat = lat
        self.lon = lon

    def synth(self, coef, unit=True):
        """Turns ADDMON coefficients into grid values [lat, lon]."""
        cilm = coef_to_cilm(coef, unit=unit)
        return pysh.expand.MakeGridGLQ(cilm, self.zero, lmax=self.lgrid,
                                       norm=1, csphase=1, extend=False)

    def analyze(self, grid, lmax, unit=True):
        """Turns grid values [lat, lon] into ADDMON coefficients up to lmax."""
        cilm = pysh.expand.SHExpandGLQ(grid, self.w, self.zero, norm=1,
                                       csphase=1, lmax_calc=lmax)
        return cilm_to_coef(cilm, lmax, unit=unit)
