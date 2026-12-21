"""
step4_source_depth.py

Step 4: finds the best-fitting source depth for the mean models.

Fits the model of a layer of randomly magnetized patches to the local
spectrum of each chosen model and prints the depth, patch size and reduced
chi-square.

Usage:
    python step4_source_depth.py

Printed for each J (nothing is saved):
    depth       best-fitting source depth below the surface [km]
    patch size  best-fitting radius of the magnetized patches [deg]
    chi-square  reduced chi-square of the fit [-]

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import os

import settings as S
from slepmag.data import load_models, pick_model, choose_j
from slepmag.regions import make_region
from slepmag.spectrum import local_spectrum
from slepmag.depth import fit_source_depth


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODELS_FILE = os.path.join(S.RESULTS_DIR, "models.npz")
J_CHOICES = [None]         # one fit per J (None = transition of the misfit curve)
NTAP = None                # tapers (None = all)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    S.check()
    models = load_models(MODELS_FILE)
    region = make_region(S.SPECTRUM_REGION)
    for J_choice in J_CHOICES:
        k, J = pick_model(models, choose_j(models, J_choice))
        spec, sig, _, _ = local_spectrum(models["meancoefs"][:, k], S.LTAP, region,
                                         S.RPLANET, NTAP)
        fit = fit_source_depth(spec, sig, S.lrng(), S.LTAP, S.RPLANET)
        print("J = {}: depth {:.2f} km, patch size {:.3f} deg, chi-square {:.4f}".format(
            J, fit["depth"], fit["patch_deg"], fit["chisq"]))
        for name in fit["at_bound"]:
            print("  The {} is at a search bound, so it is a limit, not a value.".format(name))
        if not fit["converged"]:
            print("  The search did not converge.")


if __name__ == "__main__":
    main()
