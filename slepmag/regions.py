"""
regions.py

Study regions: a longitude/latitude box or a spherical cap.

Both shapes are handled the same way. Each region is described in its own
"frame", where it is a latitude band times a longitude interval centered on
longitude 0:
    Box: the frame is the box shifted so its center longitude is 0.
    Cap: the frame puts the cap center at the north pole (full circle in
        longitude, latitude from 90 - radius to 90).
Kernels and Slepian functions are computed in the frame, where they split
into smaller independent blocks, and then moved to geographic coordinates.

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import numpy as np
import pyshtools as pysh

from .harmonics import addmon, legendre_4pi


class Box:
    """Longitude/latitude box, edges in degrees (lon_w to lon_e going east)."""

    def __init__(self, lon_w, lon_e, lat_s, lat_n, name=None):
        self.lon_w = float(lon_w)
        self.lon_e = float(lon_e)
        self.lat_s = float(lat_s)
        self.lat_n = float(lat_n)
        if not -90 <= self.lat_s < self.lat_n <= 90:
            raise ValueError("Box latitudes must satisfy -90 <= south < north <= 90.")
        width = (self.lon_e - self.lon_w) % 360.0
        self.width = 360.0 if width == 0 else width
        self.center_lon = (self.lon_w + self.width / 2.0) % 360.0
        self.shape_id = "box_{:g}_{:g}_{:g}_{:g}".format(lon_w, lon_e, lat_s, lat_n)
        self.name = name or self.shape_id
        # frame description
        self.half_width = np.radians(self.width / 2.0)
        self.frame_lat = (self.lat_s, self.lat_n)

    def area_fraction(self):
        """Returns the area of the region divided by the area of the sphere."""
        return (np.radians(self.width) * (np.sin(np.radians(self.lat_n))
                - np.sin(np.radians(self.lat_s)))) / (4 * np.pi)

    def contains(self, lon, lat, extend=0.0):
        """Returns True for points inside the box (optionally widened by extend degrees)."""
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        dlon = (lon - (self.lon_w - extend)) % 360.0
        return (dlon <= self.width + 2 * extend) & (lat >= self.lat_s - extend) \
            & (lat <= self.lat_n + extend)

    def outline(self, n=100):
        """Returns a closed outline [lon, lat] for plotting, n points per edge."""
        lon = self.lon_w + np.linspace(0, self.width, n)
        lat = np.linspace(self.lat_s, self.lat_n, n)
        west, east = np.full(n, self.lon_w), np.full(n, self.lon_w + self.width)
        pts = np.concatenate([
            np.column_stack([lon, np.full(n, self.lat_s)]),
            np.column_stack([east, lat]),
            np.column_stack([lon[::-1], np.full(n, self.lat_n)]),
            np.column_stack([west, lat[::-1]]),
        ])
        pts[:, 0] %= 360.0
        return pts

    def coef_to_geo(self, coef):
        """Moves coefficients (columns) from the frame to geography."""
        return shift_longitude(coef, self.center_lon)


class Cap:
    """Spherical cap: radius, center longitude and center latitude [degrees]."""

    def __init__(self, radius, center_lon, center_lat, name=None):
        self.radius = float(radius)
        self.center_lon = float(center_lon) % 360.0
        self.center_lat = float(center_lat)
        if not 0 < self.radius < 180:
            raise ValueError("Cap radius must be between 0 and 180 degrees.")
        if not -90 <= self.center_lat <= 90:
            raise ValueError("Cap center latitude must be between -90 and 90 degrees.")
        self.shape_id = "cap_{:g}_{:g}_{:g}".format(radius, center_lon, center_lat)
        self.name = name or self.shape_id
        self.half_width = np.pi
        self.frame_lat = (90.0 - self.radius, 90.0)

    def area_fraction(self):
        """Returns the area of the cap divided by the area of the sphere."""
        return (1 - np.cos(np.radians(self.radius))) / 2.0

    def contains(self, lon, lat, extend=0.0):
        """Returns True for points inside the cap (optionally widened by extend degrees)."""
        return angular_distance(lon, lat, self.center_lon, self.center_lat) \
            <= self.radius + extend

    def outline(self, n=181):
        """Returns a closed outline [lon, lat] for plotting, with n points."""
        az = np.linspace(0, 2 * np.pi, n)
        lat_f = np.full(n, 90.0 - self.radius)
        return np.column_stack(self.to_geo(np.degrees(az), lat_f))

    def to_geo(self, lon_f, lat_f):
        """Turns frame positions (cap center at the pole) into geographic lon/lat [degrees]."""
        x, y, z = _xyz(lon_f, lat_f)
        b = np.radians(90.0 - self.center_lat)
        a = np.radians(self.center_lon)
        # tilt the pole down to the cap center colatitude, then turn east
        x1 = x * np.cos(b) + z * np.sin(b)
        z1 = -x * np.sin(b) + z * np.cos(b)
        x2 = x1 * np.cos(a) - y * np.sin(a)
        y2 = x1 * np.sin(a) + y * np.cos(a)
        return _lonlat(x2, y2, z1)

    def coef_to_geo(self, coef):
        """Rotates coefficients (columns) from the pole frame to the cap center."""
        return rotate_coef(coef, self.center_lon, self.center_lat)


def make_region(spec):
    """Builds a region from a settings entry.

    spec is either {"box": [lon_w, lon_e, lat_s, lat_n]} or
    {"cap": [radius, center_lon, center_lat]}, with an optional "name".
    """
    name = spec.get("name")
    if "box" in spec:
        return Box(*spec["box"], name=name)
    if "cap" in spec:
        return Cap(*spec["cap"], name=name)
    raise ValueError("Region needs a 'box' or a 'cap' entry.")


# ---------------------------------------------------------------------------
# Kernels in the region frame
# ---------------------------------------------------------------------------

def _lon_integrals(half_width, m, n):
    """Computes integrals over longitude -h..h of products of cos/sin and derivatives.

    Returns (cc, ss, dcc, dss): cos*cos, sin*sin and the same for the
    longitude derivatives. cos*sin integrals are zero on a symmetric interval.
    """
    h = half_width

    def S(k):
        """Integral of cos(k*lon) over -h..h."""
        k = np.asarray(k, dtype=float)
        out = np.full(k.shape, 2 * h)
        nz = k != 0
        out[nz] = 2 * np.sin(k[nz] * h) / k[nz]
        return out

    a = S(m - n)
    b = S(m + n)
    cc = 0.5 * (a + b)
    ss = 0.5 * (a - b)
    dcc = m * n * ss
    dss = m * n * cc
    return cc, ss, dcc, dss


def frame_kernel_blocks(region, lmax, kind="scalar", rnew=None, rold=None, nlat=None):
    """Builds the localization kernel in the region frame, split into independent blocks.

    kind "scalar": K_ij = integral over the region of Y_i Y_j (unit normalized).
    kind "vector": K_ij = integral over the region of grad V_i . grad V_j at
                   radius rnew, for potentials with unit coefficients at rold.

    Returns a list of (index_array, matrix) pairs. index_array holds ADDMON
    positions. For a box there are two blocks (cos-type and sin-type); for a
    cap there is one block per order and type.
    """
    l, m, c = addmon(lmax)
    nlat = nlat or (2 * lmax + 20)
    lat_s, lat_n = region.frame_lat
    xa, xb = np.sin(np.radians(lat_s)), np.sin(np.radians(lat_n))
    xg, wg = np.polynomial.legendre.leggauss(nlat)
    x = 0.5 * (xb - xa) * xg + 0.5 * (xb + xa)
    w = 0.5 * (xb - xa) * wg
    P, dP = legendre_4pi(lmax, x)
    s2 = 1.0 - x * x
    norm = 1.0 / (4 * np.pi)                 # unit normalization squared
    ls = np.arange(lmax + 1)

    if kind == "vector":
        up = (rold / rnew) ** (ls + 2) / rold   # field factor per degree
        R = (ls + 1)[:, None, None] * P      # radial part
    full_circle = np.isclose(region.half_width, np.pi)

    # latitude matrices for each pair of orders, built lazily
    def lat_parts(mi, mj):
        """Latitude integrals for one pair of orders."""
        Li = ls[mi:]
        Lj = ls[mj:]
        Pi, Pj = P[mi:, mi], P[mj:, mj]
        q0 = (Pi * w) @ Pj.T
        if kind == "scalar":
            return Li, Lj, q0, None, None
        q1 = (R[mi:, mi] * w) @ R[mj:, mj].T + (dP[mi:, mi] * w) @ dP[mj:, mj].T
        q2 = (Pi * (w / s2)) @ Pj.T
        return Li, Lj, q0, q1, q2

    blocks = []
    types = [0, 1]
    for ctype in types:
        if full_circle:
            orders = [[mm] for mm in range(lmax + 1) if not (ctype == 1 and mm == 0)]
        else:
            orders = [[mm for mm in range(lmax + 1) if not (ctype == 1 and mm == 0)]]
        for group in orders:
            idx = np.concatenate([np.where((m == mm) & (c == ctype))[0] for mm in group])
            # ADDMON positions are sorted by degree; keep order-major inside block
            K = np.zeros((idx.size, idx.size))
            offs = {}
            pos = 0
            for mm in group:
                offs[mm] = pos
                pos += lmax + 1 - mm
            for a_i, mi in enumerate(group):
                for mj in group[a_i:]:
                    cc, ss, dcc, dss = _lon_integrals(region.half_width,
                                                      np.array(mi), np.array(mj))
                    lon0 = cc if ctype == 0 else ss
                    lon1 = dcc if ctype == 0 else dss
                    if abs(lon0) < 1e-15 and abs(lon1) < 1e-15:
                        continue
                    Li, Lj, q0, q1, q2 = lat_parts(mi, mj)
                    if kind == "scalar":
                        blk = norm * lon0 * q0
                    else:
                        blk = norm * (lon0 * q1 + lon1 * q2)
                        blk = up[Li][:, None] * blk * up[Lj][None, :]
                    i0, j0 = offs[mi], offs[mj]
                    K[i0:i0 + blk.shape[0], j0:j0 + blk.shape[1]] = blk
                    if mi != mj:
                        K[j0:j0 + blk.shape[1], i0:i0 + blk.shape[0]] = blk.T
            # idx built order-major (all degrees of m=group[0], then next m)
            blocks.append((idx, K))
    return blocks


# ---------------------------------------------------------------------------
# Moving coefficients from the frame to geography
# ---------------------------------------------------------------------------

def shift_longitude(coef, dlon):
    """Returns coefficients of f(lon - dlon) given coefficients of f(lon) (ADDMON)."""
    coef = np.asarray(coef, dtype=float)
    single = coef.ndim == 1
    C = coef[:, None] if single else coef.copy()
    lmax = int(round(np.sqrt(C.shape[0]))) - 1
    l, m, c = addmon(lmax)
    out = C.copy()
    ic = np.where((c == 0) & (m > 0))[0]
    isn = ic + 1                       # sin entry follows its cos entry
    phase = np.radians(dlon) * m[ic]
    a, b = C[ic], C[isn]
    out[ic] = a * np.cos(phase)[:, None] - b * np.sin(phase)[:, None]
    out[isn] = a * np.sin(phase)[:, None] + b * np.cos(phase)[:, None]
    return out[:, 0] if single else out


def rotate_coef(coef, center_lon, center_lat):
    """Rotates coefficients so the north pole moves to (center_lon, center_lat)."""
    from .harmonics import coef_to_cilm, cilm_to_coef
    coef = np.asarray(coef, dtype=float)
    single = coef.ndim == 1
    C = coef[:, None] if single else coef
    lmax = int(round(np.sqrt(C.shape[0]))) - 1
    dj = pysh.rotate.djpi2(lmax)
    # Euler angles (z-y-z), angles that move the pole to the cap center
    angles = np.radians([0.0, -(90.0 - center_lat), -center_lon])
    out = np.empty_like(C)
    for k in range(C.shape[1]):
        cilm = coef_to_cilm(C[:, k], unit=True)
        rot = pysh.rotate.SHRotateRealCoef(cilm, angles, dj)
        out[:, k] = cilm_to_coef(rot, lmax, unit=True)
    return out[:, 0] if single else out


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------

def _xyz(lon, lat):
    """Turns lon, lat [degrees] into x, y, z on the unit sphere."""
    lon = np.radians(np.asarray(lon, dtype=float))
    lat = np.radians(np.asarray(lat, dtype=float))
    return np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)


def _lonlat(x, y, z):
    """Turns x, y, z on the unit sphere into lon, lat [degrees]."""
    lon = np.degrees(np.arctan2(y, x)) % 360.0
    lat = np.degrees(np.arcsin(np.clip(z, -1, 1)))
    return lon, lat


def angular_distance(lon1, lat1, lon2, lat2):
    """Returns the great-circle distance in degrees."""
    x1, y1, z1 = _xyz(lon1, lat1)
    x2, y2, z2 = _xyz(lon2, lat2)
    d = np.clip(x1 * x2 + y1 * y2 + z1 * z2, -1, 1)
    return np.degrees(np.arccos(d))
