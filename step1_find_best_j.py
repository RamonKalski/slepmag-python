"""
step1_find_best_j.py

Step 1: builds models for many J and scores them on held-out data.

Each run takes a random equal-area subsample of the data inside the
inversion region, builds a model for every J, and measures the misfit to
the data that were left out. Results are saved as one "part" file. Run this
several times (with different PART_NAME) to spread the work, then merge the
parts with step 2.

Usage:
    python step1_find_best_j.py

Saved variables in results/parts/PART_NAME.npz (units in brackets):
    sf        scale factors used to set J [-], [nJ]
    J         number of Slepian functions in each model, [nJ]
    errB      misfit to left-out data, all three components [nT], [nruns, nJ]
    errBr     same, radial component only [nT], [nruns, nJ]
    errBt     same, colatitudinal component only [nT], [nruns, nJ]
    errBp     same, longitudinal component only [nT], [nruns, nJ]
    coef_sum  sum over the runs of the model coefficients (unit-normalized
              potential, ADDMON, at RPLANET) [nT km], [ncoef, nJ]
    nruns     number of runs in this part
    npts      target points kept per mesh triangle
    rsat      mean spacecraft radius over the region [km]
    lmax      maximum spherical-harmonic degree (LMAX)
nJ = number of J values tried, nruns = number of runs, ncoef = (LMAX+1)^2.

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import os
import time

import numpy as np

import settings as S
from slepmag.data import load_data
from slepmag.regions import make_region
from slepmag.slepian import vector_slepian
from slepmag.subsample import icosphere, cell_of_points, eq_area_subsample
from slepmag.inversion import slepian_design, irls_solve
from slepmag.harmonics import gradient_at_points, n_coef


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

PART_NAME = "part1"
NRUNS = 5                  # random subsamples in this part
NPTS = 86                  # target points kept per mesh triangle
NSPH = 1000                # mesh fineness (1000 gives 5120 triangles)
EXTEND = 30.0              # extra margin [deg] used when counting points per triangle
SF = np.round(np.arange(0.5, 4.5 + 1e-9, 0.05), 2)   # J = SF x area fraction x (LMAX+1)^2
NITER = 10                 # reweighting passes (0 = plain least squares)
SEED = None                # set a number for repeatable runs (a different one for each part)


def rms(x, axis=0):
    """Returns the root mean square along an axis."""
    return np.sqrt(np.mean(x ** 2, axis=axis))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    S.check()
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    region = make_region(S.INVERSION_REGION)
    d = load_data(S.DATA_FILE, S.DATA_COLUMNS, S.RPLANET, S.DATA_VARIABLE)

    # cut to the region plus a margin, then mark points inside the region
    cut = region.contains(d["lon"], d["lat"], extend=EXTEND)
    d = {k: v[cut] for k, v in d.items()}
    inside = region.contains(d["lon"], d["lat"])
    theta = np.radians(90.0 - d["lat"])
    phi = np.radians(d["lon"])
    rsat = round(float(np.mean(d["rad"][inside])))
    print("Points in region: {}, mean satellite radius {} km".format(inside.sum(), rsat))

    # number of Slepian functions for each SF value
    ncoef = n_coef(S.LMAX)
    Js = np.clip(np.round(SF * region.area_fraction() * ncoef), 1, ncoef).astype(int)
    if len(np.unique(Js)) < len(Js):
        raise SystemExit("Some SF values give the same J; use fewer or more widely spaced SF values.")

    H, _ = vector_slepian(region, S.LMAX, rsat, S.RPLANET, jmax=Js.max(),
                          cache_dir=S.CACHE_DIR)

    verts, faces = icosphere(NSPH)
    cells = cell_of_points(d["lon"], d["lat"], verts, faces)

    shape = (NRUNS, len(Js))
    errBr, errBt, errBp, errB = (np.zeros(shape) for _ in range(4))
    coef_sum = np.zeros((ncoef, len(Js)))

    for run in range(NRUNS):
        pick = eq_area_subsample(d["lon"], d["lat"], NSPH, NPTS, rng, cells)
        inv = pick & inside
        test = ~pick & inside
        print("Run {} of {}: {} % of the data used for the inversion".format(
            run + 1, NRUNS, round(100 * inv.sum() / inside.sum())))

        F = slepian_design(H, theta[inv], phi[inv], d["rad"][inv], S.RPLANET)
        data = np.concatenate([d["Br"][inv], d["Bt"][inv], d["Bp"][inv]])
        coefs = np.zeros((ncoef, len(Js)))
        for i, J in enumerate(Js):
            s = irls_solve(F[:, :J], data, NITER)
            coefs[:, i] = H[:, :J] @ s
        del F

        # misfit to the left-out data
        pred = gradient_at_points(coefs, theta[test], phi[test], d["rad"][test], S.RPLANET)
        errBr[run] = rms(d["Br"][test][:, None] - pred[0])
        errBt[run] = rms(d["Bt"][test][:, None] - pred[1])
        errBp[run] = rms(d["Bp"][test][:, None] - pred[2])
        errB[run] = np.sqrt((errBr[run] ** 2 + errBt[run] ** 2 + errBp[run] ** 2) / 3)

        coef_sum += coefs
        print("  best J this run: {} (rmse {:.3f} nT)".format(Js[np.argmin(errB[run])],
                                                             errB[run].min()))

    os.makedirs(S.PARTS_DIR, exist_ok=True)
    out = os.path.join(S.PARTS_DIR, PART_NAME + ".npz")
    np.savez(out, sf=SF, J=Js, errB=errB, errBr=errBr, errBt=errBt, errBp=errBp,
             coef_sum=coef_sum, nruns=NRUNS, npts=NPTS, rsat=rsat, lmax=S.LMAX)
    print("Saved {} ({:.0f} min)".format(out, (time.time() - t0) / 60))


if __name__ == "__main__":
    main()
