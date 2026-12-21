"""
make_cookbook_figures.py

Makes every figure used in the cookbook (written to cookbook/figures).

All figures use the example study in tests/run_synthetic_pipeline.py
(planet radius, regions), run here at degree 134 with measurement noise.
The full run takes about half an hour; the Slepian functions are saved in
cookbook/cache and reused.

Usage:
    python cookbook/make_cookbook_figures.py

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import glob
import os
import sys
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))

import settings as S                                       # noqa: E402
import step5_figures as s5                                 # noqa: E402
import run_synthetic_pipeline as example                   # noqa: E402
from slepmag.data import load_models, pick_model, choose_j # noqa: E402
from slepmag.regions import make_region                    # noqa: E402
from slepmag.slepian import vector_slepian, scalar_slepian # noqa: E402
from slepmag.harmonics import n_coef                       # noqa: E402
from slepmag.spectrum import wieczorek_spectrum, local_spectrum   # noqa: E402
from slepmag.depth import fit_source_depth, chisq_grid     # noqa: E402


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

OUT_DIR = os.path.join(HERE, "figures")
CACHE_DIR = os.path.join(HERE, "cache")
WORK_DIR = os.path.join(HERE, "_worked_example")
LMAX = 134                    # degree of the worked example and depth figures
LRNG = (26, 128)              # degrees used in the depth fits
REUSE = True                  # keep an earlier worked-example run (steps 1-2) if present;
                              # set False after changing NOISE, WORKED or the example settings
NOISE = 2.0                   # noise added to the worked example data [nT]
WORKED = {"NPOINTS": 60000, "AREA": (120, 240, -70, -20), "NRUNS": 2, "NPTS": 60,
          "SF": np.round(np.arange(0.5, 2.51, 0.25), 2)}
TRUE_DEPTH = example.TRUE_DEPTH   # source layer depth [km]
TRUE_PATCH = example.TRUE_PATCH   # patch radius [deg]
NTRIALS = 20                      # random fields in the recovery test
CAP_REGION = {"name": "example_cap", "cap": [14, 180, -45]}   # radius, lon, lat [deg]
DEPTHS = np.arange(0.0, 100.0 + 1e-9, 0.5)
PATCHES = np.round(np.arange(0.05, 2.0, 0.05), 2)


def use_example_settings():
    """Puts the example study into settings and step 5."""
    S.RPLANET = example.RPLANET
    S.INVERSION_REGION = example.INVERSION_REGION
    S.SPECTRUM_REGION = example.SPECTRUM_REGION
    S.LMAX = LMAX
    S.LRNG = LRNG
    S.CACHE_DIR = CACHE_DIR
    S.FIG_DIR = OUT_DIR
    s5.TITLE_TAG = ""
    s5.OTHER_J = None


def worked_example():
    """Runs the whole workflow at degree 134 with noisy data; copies its figures."""
    example.LMAX = LMAX
    example.LRNG = LRNG
    example.NOISE = NOISE
    for key, value in WORKED.items():
        setattr(example, key, value)
    if not REUSE:
        shutil.rmtree(WORK_DIR, ignore_errors=True)
    # old figures and chi-square files would be copied or reused by mistake
    shutil.rmtree(os.path.join(WORK_DIR, "figures"), ignore_errors=True)
    for f in glob.glob(os.path.join(WORK_DIR, "results", "ChiSq-*.npz")):
        os.remove(f)
    example.main(workdir=WORK_DIR, cache_dir=CACHE_DIR, reuse=REUSE)
    names = {"data_coverage": "worked_data", "models-select": "worked_select",
             "models-spectrum": "worked_spectrum"}
    for f in os.listdir(os.path.join(WORK_DIR, "figures")):
        for key, new in names.items():
            if f.startswith(key) and f.endswith(".pdf"):
                shutil.copy(os.path.join(WORK_DIR, "figures", f), os.path.join(OUT_DIR, new + ".pdf"))
    return load_models(os.path.join(WORK_DIR, "results", "models.npz"))


def random_layer_field(seed):
    """Makes random coefficients with the spectrum of the source layer."""
    l = np.arange(LMAX + 1)
    S_l = wieczorek_spectrum(S.RPLANET - TRUE_DEPTH, TRUE_PATCH, S.RPLANET, LMAX)
    sd = np.sqrt(S_l / ((l + 1) * (2 * l + 1) ** 2))
    return np.random.default_rng(seed).standard_normal(n_coef(LMAX)) * sd[np.repeat(l, 2 * l + 1)]


def chisq_for(coef, region):
    """Computes the chi-square map (as a step 3 file would hold it) for one model and region."""
    spec, sig, _, _ = local_spectrum(coef, S.LTAP, region, S.RPLANET)
    rsource = S.RPLANET - DEPTHS[::-1]
    csq = chisq_grid(spec, sig, rsource, PATCHES, S.lrng(), S.LTAP, S.RPLANET, verbose=False)
    return {"csq": csq, "rsource": rsource, "patch_deg": PATCHES}


def fig_slepian(rsat):
    """Plots concentration values and example Slepian functions."""
    import matplotlib.pyplot as plt
    region = make_region(S.INVERSION_REGION)
    H, V = vector_slepian(region, LMAX, rsat, S.RPLANET, jmax=2500, cache_dir=CACHE_DIR)
    j0 = region.area_fraction() * n_coef(LMAX)
    rel = V / V[0]
    jround = int(np.argmax(rel < 1e-15)) + 1 if (rel < 1e-15).any() else None

    fig = plt.figure(figsize=(7.2, 5.6))
    ax = fig.add_axes([0.09, 0.6, 0.86, 0.34])
    ax.semilogy(np.arange(1, len(V) + 1), rel, color=s5.BLUE, lw=2)
    ax.axvline(j0, color=s5.INK2, lw=0.8, ls=":")
    ax.text(j0, 1e-9, "  area fraction x (L+1)$^2$ = {:.0f}".format(j0), color=s5.INK2, fontsize=8)
    ax.axhline(1e-16, color=s5.INK2, lw=0.8, ls="--")
    ax.text(10, 3e-16, "round-off level", color=s5.INK2, fontsize=8, va="bottom")
    ax.set_xlabel("Slepian function number, J")
    ax.set_ylabel("concentration / best")
    ax.set_title("Concentration of the altitude-aware Slepian functions (L = {})".format(LMAX),
                 fontsize=9, loc="left")
    frame = s5.map_frame()
    picks = [1, int(round(j0 / 2)), int(round(j0)), int(round(2 * j0))]
    axs = [fig.add_axes([0.01 + 0.25 * i, 0.03, 0.24, 0.45]) for i in range(4)]
    for a, j in zip(axs, picks):
        s5.field_map(a, H[:, j - 1], "function {}".format(j), rsat, frame=frame)
    s5.save(fig, "slepian_functions")
    return j0, jround


def fig_cap(models):
    """Plots a cap used as the spectrum region: tapers, and the spectrum and chi-square map."""
    import matplotlib.pyplot as plt
    cap = make_region(CAP_REGION)
    k, J = pick_model(models, choose_j(models))
    coef = models["meancoefs"][:, k]
    G, V = scalar_slepian(cap, S.LTAP)

    # model with the cap, and the first three tapers
    old = S.SPECTRUM_REGION
    S.SPECTRUM_REGION = CAP_REGION
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3))
    frame = s5.map_frame()
    s5.field_map(axs[0], coef, "model, J = {}".format(J), S.RPLANET, frame=frame)
    cap_frame = ((cap.center_lon, cap.center_lat), 50.0)
    for i in range(3):
        s5.field_map(axs[i + 1], G[:, i], "taper {} (concentration {:.2f})".format(i + 1, V[i]),
                     S.RPLANET, frame=cap_frame, outlines=False)
        axs[i + 1].plot(*s5.project(*cap.outline().T, cap_frame[0]), color=s5.INK, lw=1.2)
    for a in axs:
        a.title.set_fontsize(8)
    fig.tight_layout()
    s5.save(fig, "cap_tapers")

    c = chisq_for(coef, cap)
    s5.plot_spectrum(coef, c, "Local spectrum in the cap, J = {}".format(J), "cap_spectrum")
    i, j = np.unravel_index(np.nanargmin(c["csq"]), c["csq"].shape)
    S.SPECTRUM_REGION = old
    spec, sig, _, _ = local_spectrum(coef, S.LTAP, cap, S.RPLANET)
    fit = fit_source_depth(spec, sig, S.lrng(), S.LTAP, S.RPLANET)
    return J, V, S.RPLANET - c["rsource"][i], c["patch_deg"][j], fit


def fig_fit_range(models):
    """Plots the share of the true local power that the models recover, by degree."""
    import matplotlib.pyplot as plt
    true = np.load(os.path.join(WORK_DIR, "true_coef.npy"))
    region = make_region(S.SPECTRUM_REGION)
    st, _, _, _ = local_spectrum(true, S.LTAP, region, S.RPLANET)
    lowest = choose_j(models, rule="min")
    picks = [j for j in models["J"] if j <= lowest][-4:]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.axvspan(LRNG[0], LRNG[1], color="#f2f2f2", lw=0)
    ax.text(LRNG[0] + 1, 0.02, " degrees used in the fit", fontsize=7, color=s5.INK2,
            transform=ax.get_xaxis_transform())
    shades = ["#cce3fd", "#7fb5f2", "#3c86e2", "#0e3d7e"]
    ls = np.arange(len(st))
    for j, col in zip(picks, shades[-len(picks):]):
        k, J = pick_model(models, j)
        sp, _, _, _ = local_spectrum(models["meancoefs"][:, k], S.LTAP, region, S.RPLANET)
        ax.plot(ls, sp / st, color=col, lw=2, label="J = {}".format(J))
    ax.axhline(1, color=s5.INK, lw=0.8)
    ax.set_xlim(0, LMAX)
    ax.set_ylim(0, 1.4)
    ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=4)
    ax.set_xlabel("spherical-harmonic degree")
    ax.set_ylabel("model / true power")
    ax.set_title("Local power of the models relative to the true field", fontsize=9, loc="left")
    fig.tight_layout()
    s5.save(fig, "fit_range")


def fig_depth_example():
    """Plots the spectrum and chi-square map of one random field with a known depth."""
    coef = random_layer_field(0)
    c = chisq_for(coef, make_region(S.SPECTRUM_REGION))
    s5.plot_spectrum(coef, c, "Random field from a layer at {:.0f} km".format(TRUE_DEPTH),
                     "depth_example")
    i, j = np.unravel_index(np.nanargmin(c["csq"]), c["csq"].shape)
    return S.RPLANET - c["rsource"][i], c["patch_deg"][j]


def fig_depth_recovery():
    """Plots depth estimates from many random fields with a known source depth."""
    import matplotlib.pyplot as plt
    region = make_region(S.SPECTRUM_REGION)
    est = []
    for seed in range(NTRIALS):
        spec, sig, _, _ = local_spectrum(random_layer_field(seed), S.LTAP, region, S.RPLANET)
        est.append(fit_source_depth(spec, sig, S.lrng(), S.LTAP, S.RPLANET)["depth"])
    est = np.array(est)
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    ax.axhspan(est.mean() - est.std(), est.mean() + est.std(), color="#e4e4e4", lw=0)
    ax.axhline(TRUE_DEPTH, color=s5.INK, lw=1)
    ax.text(NTRIALS + 1.2, TRUE_DEPTH, "true {:.0f} km".format(TRUE_DEPTH), va="center",
            fontsize=8, color=s5.INK)
    ax.plot(np.arange(1, NTRIALS + 1), est, "o", ms=6, mfc=s5.BLUE, mec="white", mew=1)
    ax.set_xlim(0, NTRIALS + 5)
    ax.invert_yaxis()
    ax.set_xlabel("random field number")
    ax.set_ylabel("estimated depth [km]")
    ax.set_title("Depth estimates from {} random fields (L = {}); gray band: mean $\\pm$ 1 sd"
                 .format(NTRIALS, LMAX), fontsize=9, loc="left")
    fig.tight_layout()
    s5.save(fig, "depth_recovery")
    return est


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    models = worked_example()
    use_example_settings()
    rsat = float(models["rsat"])
    j0, jround = fig_slepian(rsat)
    print("J0 = {:.0f}; concentration below 1e-15 from J = {}".format(j0, jround))
    d, th = fig_depth_example()
    print("Depth example: lowest chi-square at {:.1f} km, patch size {:.2f} deg".format(d, th))
    est = fig_depth_recovery()
    print("Depth recovery: mean {:.1f} km, sd {:.1f} km, range {:.1f} to {:.1f} km".format(
        est.mean(), est.std(), est.min(), est.max()))
    fig_fit_range(models)
    J, V, cd, cth, fit = fig_cap(models)
    print("Cap: J = {}, best taper concentrations {}, grid minimum {:.1f} km at {:.2f} deg, "
          "fit {:.1f} km at {:.3f} deg".format(J, np.round(V[:4], 3), cd, cth,
                                                fit["depth"], fit["patch_deg"]))
    for f in os.listdir(OUT_DIR):
        if f.endswith(".png"):
            os.remove(os.path.join(OUT_DIR, f))


if __name__ == "__main__":
    main()
