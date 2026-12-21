"""
run_synthetic_pipeline.py

Runs all five steps on synthetic data, at a low degree so it is quick.

A random field model is made from a magnetized layer at a known depth,
evaluated at random spacecraft positions, and saved as a .csv data file.
The steps then run from that file into a work folder. At the end the
recovered model is compared with the true one inside the region.

Usage:
    python tests/run_synthetic_pipeline.py

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import settings as S                                     # noqa: E402
import step1_find_best_j as s1                           # noqa: E402
import step2_collect_parts as s2                         # noqa: E402
import step3_chisq_map as s3                             # noqa: E402
import step4_source_depth as s4                          # noqa: E402
import step5_figures as s5                               # noqa: E402
from slepmag.harmonics import gradient_at_points, n_coef   # noqa: E402
from slepmag.regions import make_region                  # noqa: E402
from slepmag.spectrum import wieczorek_spectrum          # noqa: E402
from slepmag.data import choose_j                       # noqa: E402


# ---------------------------------------------------------------------------
# Settings for the example study
# ---------------------------------------------------------------------------

RPLANET = 3389.5           # planet radius [km] (Mars-sized)
INVERSION_REGION = {"name": "example_inversion", "box": [140, 220, -60, -30]}
SPECTRUM_REGION = {"name": "example_spectrum", "box": [150, 210, -55, -35]}
LMAX = 40
LRNG = (10, 34)            # degrees used in the depth fit
NPOINTS = 60000            # random data points
AREA = (90, 270, -85, -5)  # where the points are: lon west, lon east, lat south, lat north
ALT = (30, 130)            # altitude range of the points [km]
NOISE = 0.0                # random noise added to each field component [nT]
NRUNS = 2                  # step 1 runs
NPTS = 30                  # step 1 points kept per triangle
SF = np.round(np.arange(0.5, 6.01, 0.5), 2)   # step 1 scale factors
TRUE_DEPTH = 40.0          # depth of the magnetized layer [km]
TRUE_PATCH = 0.5           # radius of the magnetized patches [deg]
FIELD_SIZE = 20.0          # typical radial field at 100 km altitude [nT]
SEED = 3


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(workdir=None, title_tag=" (synthetic data)", cache_dir=None, reuse=False):
    """Runs the example. reuse=True keeps the data and step 1-2 results already in workdir."""
    rng = np.random.default_rng(SEED)
    work = workdir or tempfile.mkdtemp(prefix="slepmag_test_")
    os.makedirs(work, exist_ok=True)
    print("Working folder:", work)

    S.RPLANET = RPLANET
    S.INVERSION_REGION = INVERSION_REGION
    S.SPECTRUM_REGION = SPECTRUM_REGION
    S.LMAX = LMAX
    S.LRNG = LRNG
    S.DATA_FILE = os.path.join(work, "synthetic_data.csv")
    S.RESULTS_DIR = os.path.join(work, "results")
    S.PARTS_DIR = os.path.join(S.RESULTS_DIR, "parts")
    S.CACHE_DIR = cache_dir or os.path.join(work, "cache")
    S.FIG_DIR = os.path.join(work, "figures")

    models_file = os.path.join(S.RESULTS_DIR, "models.npz")
    true_file = os.path.join(work, "true_coef.npy")
    if reuse and os.path.exists(models_file) and os.path.exists(true_file):
        print("Reusing the data and step 1-2 results in", work)
        true = np.load(true_file)
        lon, lat, alt = np.loadtxt(S.DATA_FILE, delimiter=",", usecols=(0, 1, 2), unpack=True)
    else:
        # true model: random coefficients with the spectrum of the magnetized layer
        l = np.arange(LMAX + 1)
        S_l = wieczorek_spectrum(RPLANET - TRUE_DEPTH, TRUE_PATCH, RPLANET, LMAX)
        sd = np.sqrt(S_l / ((l + 1) * (2 * l + 1) ** 2))
        true = rng.standard_normal(n_coef(LMAX)) * sd[np.repeat(l, 2 * l + 1)]

        # random points and the field there, saved in the default column order
        lon = rng.uniform(AREA[0], AREA[1], NPOINTS)
        lat = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(AREA[2])),
                                               np.sin(np.radians(AREA[3])), NPOINTS)))
        alt = rng.uniform(*ALT, NPOINTS)
        B = gradient_at_points(true, np.radians(90 - lat), np.radians(lon), alt + RPLANET, RPLANET)
        scale = FIELD_SIZE / np.std(B[0][np.abs(alt - 100) < 10])
        true *= scale
        B *= scale
        B = B + NOISE * rng.standard_normal(B.shape)
        np.savetxt(S.DATA_FILE, np.column_stack([lon, lat, alt, B[0], B[1], B[2]]),
                   delimiter=",", fmt="%.6f", header="lon,lat,alt,Br,Bt,Bp")

        # steps 1 and 2
        s1.PART_NAME = "part1"
        s1.NRUNS = NRUNS
        s1.NPTS = NPTS
        s1.SF = SF
        s1.SEED = SEED
        s1.main()
        s2.PART_NAMES = ["part1"]
        s2.SAVE_NAME = "models"
        s2.main()
        np.save(true_file, true)

    # steps 3 to 5
    m = np.load(models_file)
    s3.MODELS_FILE = models_file
    s3.J_CHOICE = None
    s3.DEPTHS = np.arange(0.0, 100.0 + 1e-9, 1.0)
    s3.PATCH_DEG = np.round(np.arange(0.05, 2.0, 0.05), 2)
    s3.main()
    s4.MODELS_FILE = models_file
    s4.J_CHOICES = [None]
    s4.main()
    s5.MODELS_FILE = models_file
    s5.MODEL_J = None
    # map the chosen model next to the one with the lowest misfit (or the
    # largest J, if those are the same model)
    best = choose_j(m)
    lowest = choose_j(m, rule="min")
    s5.OTHER_J = lowest if lowest != best else int(m["J"][-1])
    s5.FIGURES = ["data", "select_j", "spectrum"]
    s5.TITLE_TAG = title_tag
    s5.main()

    # compare the lowest-misfit model with the truth inside the region
    J = choose_j(m, rule="min")
    est = m["meancoefs"][:, list(m["J"]).index(J)]
    inside = make_region(INVERSION_REGION).contains(lon, lat)
    th, ph, r = np.radians(90 - lat[inside]), np.radians(lon[inside]), alt[inside] + RPLANET
    Bt = gradient_at_points(true, th, ph, r, RPLANET)
    Be = gradient_at_points(est, th, ph, r, RPLANET)
    err = np.linalg.norm(Bt - Be) / np.linalg.norm(Bt)
    print("Recovered field inside the region: {:.2%} relative error".format(err))
    if NOISE == 0:
        print("Test passed" if err < 0.01 else "Test failed: error too large")
    return work


if __name__ == "__main__":
    main()
