"""
step3_chisq_map.py

Step 3: makes the local spectrum and chi-square map for one model.

Takes the mean model for the chosen J, computes its multitaper spectrum in
the spectrum region, and compares it with the model of a layer of randomly
magnetized patches over a grid of source depths and patch sizes.

Usage:
    python step3_chisq_map.py

Saved variables in results/ChiSq-<models>-J<J>.npz (units in brackets):
    csq            reduced chi-square for each source radius and patch size [-],
                   [n depths, n patch sizes]
    rsource        source radius = RPLANET - depth, deepest first [km]
    patch_deg      patch radius [deg]
    MTspec         local multitaper spectrum, degrees 0 to LMAX [nT^2]
    sig            spread of the single-taper spectra, degrees 0 to LMAX [nT^2]
    coef           the model used (unit-normalized potential coefficients,
                   ADDMON, at RPLANET) [nT km]
    J              number of Slepian functions in the model
    Ltap           taper bandwidth (LTAP)
    lrng           degrees used in the fit
    min_per_depth  lowest chi-square at each source radius [-]
    rplanet        planet radius [km]

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import os

import numpy as np

import settings as S
from slepmag.data import load_models, pick_model, choose_j
from slepmag.regions import make_region
from slepmag.spectrum import local_spectrum
from slepmag.depth import chisq_grid, min_chisq_per_depth, depth_ranges, chisq_sigma


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODELS_FILE = os.path.join(S.RESULTS_DIR, "models.npz")
J_CHOICE = None                                  # which J (None = transition of the misfit curve)
DEPTHS = np.arange(0.0, 100.0 + 1e-9, 0.5)       # source depths [km]
PATCH_DEG = np.round(np.arange(0.05, 2.09 + 1e-9, 0.02), 2)   # patch radii [deg]
NTAP = None                                      # tapers (None = all)
SAVE_NAME = None                                 # None = name built from the settings


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    S.check()
    models = load_models(MODELS_FILE)
    k, J = pick_model(models, choose_j(models, J_CHOICE))
    coef = models["meancoefs"][:, k]
    region = make_region(S.SPECTRUM_REGION)

    spec, sig, _, V = local_spectrum(coef, S.LTAP, region, S.RPLANET, NTAP)
    if V[0] <= 0.5:
        print("Note: the best taper has only {:.0%} of its energy in the spectrum region."
              " Use a larger LTAP or region (see choose_ltap).".format(V[0]))
    rsource = S.RPLANET - DEPTHS[::-1]
    print("Chi-square map for J = {} ({} depths x {} patch sizes)".format(
        J, len(rsource), len(PATCH_DEG)))
    csq = chisq_grid(spec, sig, rsource, PATCH_DEG, S.lrng(), S.LTAP, S.RPLANET)

    i, j = np.unravel_index(np.nanargmin(csq), csq.shape)
    print("Lowest chi-square {:.4f} at depth {:.1f} km, patch size {:.2f} deg".format(
        csq[i, j], S.RPLANET - rsource[i], PATCH_DEG[j]))
    if j == 0 or j == len(PATCH_DEG) - 1:
        print("Note: the best patch size is at the edge of the grid.")
    if i == 0 or i == len(rsource) - 1:
        print("Note: the best depth is at the edge of the grid.")

    lowest = min_chisq_per_depth(csq)
    print("Depth ranges (sigma = {:.3f}):".format(chisq_sigma(S.lrng())))
    for k, rng in depth_ranges(lowest, S.RPLANET - rsource, S.lrng()).items():
        label = "chi-square <= 1" if k == 0 else "chi-square <= 1 + {} sigma".format(k)
        print("  {:26s} {}".format(label + ":", "none" if rng is None else
                                    "{:.1f} to {:.1f} km".format(*rng)))

    base = os.path.splitext(os.path.basename(MODELS_FILE))[0]
    name = SAVE_NAME or "ChiSq-{}-J{}".format(base, J)
    path = os.path.join(S.RESULTS_DIR, name + ".npz")
    os.makedirs(S.RESULTS_DIR, exist_ok=True)
    np.savez(path, csq=csq, rsource=rsource, patch_deg=PATCH_DEG, MTspec=spec, sig=sig,
             coef=coef, J=J, Ltap=S.LTAP, lrng=np.arange(S.lrng()[0], S.lrng()[1] + 1),
             min_per_depth=lowest, rplanet=S.RPLANET)
    print("Saved", path)


if __name__ == "__main__":
    main()
