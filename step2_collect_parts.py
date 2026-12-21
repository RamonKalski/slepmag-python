"""
step2_collect_parts.py

Step 2: merges the step 1 part files into one result.

The mean model for each J is the sum of all models divided by the total
number of runs, so parts with different numbers of runs are weighted
correctly.

Usage:
    python step2_collect_parts.py

Saved variables in results/SAVE_NAME.npz (units in brackets):
    sf         scale factors used to set J [-], [nJ]
    J          number of Slepian functions in each model, [nJ]
    meancoefs  mean model for each J (unit-normalized potential coefficients,
               ADDMON, at RPLANET) [nT km], [ncoef, nJ]
    errB       misfit to left-out data, all three components [nT], [nruns, nJ]
    errBr      same, radial component only [nT], [nruns, nJ]
    errBt      same, colatitudinal component only [nT], [nruns, nJ]
    errBp      same, longitudinal component only [nT], [nruns, nJ]
    nruns      total number of runs over all parts
    rsat       mean spacecraft radius over the region [km]
    lmax       maximum spherical-harmonic degree (LMAX)
nJ = number of J values tried, nruns = number of runs, ncoef = (LMAX+1)^2.

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import os

import numpy as np

import settings as S


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

PART_NAMES = ["part1"]     # files in settings.PARTS_DIR
SAVE_NAME = "models"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parts = [np.load(os.path.join(S.PARTS_DIR, n + ".npz")) for n in PART_NAMES]
    first = parts[0]
    for name, p in zip(PART_NAMES[1:], parts[1:]):
        if not np.array_equal(p["J"], first["J"]):
            raise SystemExit("Part {} was run with different J values.".format(name))
        if int(p["lmax"]) != int(first["lmax"]) or float(p["rsat"]) != float(first["rsat"]):
            raise SystemExit("Part {} was run with a different LMAX or data set.".format(name))
    total_runs = sum(int(p["nruns"]) for p in parts)
    out = {
        "sf": first["sf"],
        "J": first["J"],
        "meancoefs": sum(p["coef_sum"] for p in parts) / total_runs,
        "nruns": total_runs,
        "rsat": first["rsat"],
        "lmax": first["lmax"],
    }
    for key in ("errB", "errBr", "errBt", "errBp"):
        out[key] = np.concatenate([p[key] for p in parts])
    os.makedirs(S.RESULTS_DIR, exist_ok=True)
    path = os.path.join(S.RESULTS_DIR, SAVE_NAME + ".npz")
    np.savez(path, **out)
    best = int(np.argmin(out["errB"].mean(axis=0)))
    print("Merged {} runs. Lowest mean rmse at J = {} (sf = {:.2f}).".format(
        total_runs, out["J"][best], out["sf"][best]))
    print("Saved", path)


if __name__ == "__main__":
    main()
