"""
settings.py

Shared settings for all steps. Fill in the values for your study.

Each step script also has a short settings block at its top for the
choices that belong to that step only.

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import os

# folders (relative to this file unless you give full paths)
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(ROOT, "data", "data.mat")   # .mat, .csv, .txt or .npy
RESULTS_DIR = os.path.join(ROOT, "results")          # models and chi-square maps
PARTS_DIR = os.path.join(RESULTS_DIR, "parts")       # output of step 1 runs
CACHE_DIR = os.path.join(ROOT, "cache")              # saved Slepian functions
FIG_DIR = os.path.join(ROOT, "figures")              # figures from step 5

# planet radius [km], e.g. 2440 (Mercury), 3389.5 (Mars), 1737.4 (Moon), 6371.2 (Earth)
RPLANET = None

# data layout: one row per measurement. For a .mat file, DATA_VARIABLE is the
# name of the matrix. Column numbers count from 1.
DATA_VARIABLE = "data"
DATA_COLUMNS = {
    "lon": 1,       # longitude [deg]
    "lat": 2,       # latitude [deg]
    "alt": 3,       # altitude above RPLANET [km]
    "Br": 4,        # radial field [nT]
    "Bt": 5,        # colatitudinal (southward) field [nT]
    "Bp": 6,        # longitudinal (eastward) field [nT]
}

# regions. Use {"name": ..., "box": [lon_west, lon_east, lat_south, lat_north]}
# or {"name": ..., "cap": [radius, center_lon, center_lat]} (all in degrees).
# the spectrum region should sit inside the inversion region, away from its edges.
INVERSION_REGION = None
SPECTRUM_REGION = None

# maximum spherical-harmonic degree of the models
LMAX = None

# spectrum and depth analysis
LTAP = 6                   # taper bandwidth (smallest with one taper above 50%, see choose_ltap)
# degrees used in the depth fit, e.g. (26, 128). Start above the low degrees the
# regional model cannot recover (see the cookbook) and end at most LMAX - LTAP.
LRNG = None


def check():
    """Stops with a short message if a study setting is still empty."""
    missing = [name for name in ("RPLANET", "INVERSION_REGION", "SPECTRUM_REGION", "LMAX", "LRNG")
               if globals()[name] is None]
    if missing:
        raise SystemExit("Set these in settings.py first: " + ", ".join(missing))
    lo, hi = LRNG
    if not 0 <= lo < hi <= LMAX:
        raise SystemExit("LRNG must be two degrees with 0 <= low < high <= LMAX.")
    if hi > LMAX - LTAP:
        print("Note: LRNG goes above LMAX - LTAP, where the tapers blur the spectrum's edge.")


def lrng():
    """Returns the degree range for the depth fit."""
    return tuple(LRNG)
