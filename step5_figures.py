"""
step5_figures.py

Step 5: makes figures (PNG and PDF in settings.FIG_DIR).

Pick the figures to make in FIGURES:
    "data"      spacecraft altitude and radial field of the data near the region
    "select_j"  misfit to left-out data against J, with maps of the models
    "spectrum"  local spectrum with the fitted source model, and the chi-square map

Usage:
    python step5_figures.py

Saved figures (PNG and PDF):
    data_coverage               spacecraft altitude [km] and radial field Br [nT]
    <models>-select-J<J>        misfit [nT] against J, and maps of Br at the surface [nT]
    <models>-spectrum-J<J>      local spectrum [nT^2], chi-square map, lowest chi-square per depth

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm     # noqa: E402
from scipy.interpolate import RegularGridInterpolator              # noqa: E402

import settings as S                                               # noqa: E402
from slepmag.data import load_data, load_models, pick_model, choose_j   # noqa: E402
from slepmag.regions import make_region, Box, Cap, angular_distance     # noqa: E402
from slepmag.harmonics import field_on_grid                        # noqa: E402
from slepmag.spectrum import local_spectrum, coupling_matrix, \
    wieczorek_spectrum, best_amplitude                             # noqa: E402
from slepmag.depth import fit_source_depth, min_chisq_per_depth, chisq_sigma    # noqa: E402


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

FIGURES = ["select_j", "spectrum"]
MODELS_FILE = os.path.join(S.RESULTS_DIR, "models.npz")
CHISQ_FILE = None              # None = the step 3 file for MODELS_FILE and MODEL_J
MODEL_J = None                 # model to map and analyze (None = transition of the misfit curve)
OTHER_J = None                 # second model for comparison maps (None = map one model)
EXTRA_DEPTHS = [10, 30]        # fixed-depth source models drawn on the spectrum [km] (up to 3)
MARKERS = []                   # extra circles to draw: (radius, center lon, center lat) [deg]
MAP_CENTER = None              # (lon, lat) of the map center; None = region center
MAP_RADIUS = None              # map reach from the center [deg]; None = fit the region
ROUNDOFF_SF = None             # shade J above this SF (see the cookbook); None = no shading
DATA_SKIP = 10                 # plot every n-th data point
TITLE_TAG = ""                 # added to every title, e.g. " (synthetic data)"

# colors (validated categorical slots; text stays in ink colors)
INK = "#191919"
INK2 = "#666666"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
FIELD_CMAP = LinearSegmentedColormap.from_list(
    "field", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#8f1d1e"])
SEQ_CMAP = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------------------
# Map projection (Lambert azimuthal equal-area around the map center)
# ---------------------------------------------------------------------------

def map_frame():
    """Returns the map center and reach, from the settings or from the inversion region."""
    region = make_region(S.INVERSION_REGION)
    if MAP_CENTER is not None:
        center = MAP_CENTER
    elif isinstance(region, Box):
        center = (region.center_lon, (region.lat_s + region.lat_n) / 2)
    else:
        center = (region.center_lon, region.center_lat)
    if MAP_RADIUS is not None:
        reach = MAP_RADIUS
    else:
        pts = region.outline()
        reach = angular_distance(pts[:, 0], pts[:, 1], *center).max() * 1.25
    return center, min(reach, 90.0)


def project(lon, lat, center):
    """Turns lon, lat into x, y in the map plane."""
    l0, p0 = np.radians(center)
    lon, lat = np.radians(lon), np.radians(lat)
    with np.errstate(divide="ignore", invalid="ignore"):   # the antipode has no position
        k = np.sqrt(2 / (1 + np.sin(p0) * np.sin(lat)
                         + np.cos(p0) * np.cos(lat) * np.cos(lon - l0)))
        return (k * np.cos(lat) * np.sin(lon - l0),
                k * (np.cos(p0) * np.sin(lat) - np.sin(p0) * np.cos(lat) * np.cos(lon - l0)))


def unproject(x, y, center):
    """Turns x, y in the map plane back into lon, lat."""
    l0, p0 = np.radians(center)
    rho = np.maximum(np.hypot(x, y), 1e-12)
    c = 2 * np.arcsin(np.clip(rho / 2, -1, 1))
    lat = np.arcsin(np.cos(c) * np.sin(p0) + y * np.sin(c) * np.cos(p0) / rho)
    lon = l0 + np.arctan2(x * np.sin(c), rho * np.cos(p0) * np.cos(c) - y * np.sin(p0) * np.sin(c))
    return np.degrees(lon) % 360.0, np.degrees(lat)


def map_axes(ax, center, reach, outlines=True):
    """Draws the graticule, region outlines and marker circles."""
    lo = np.linspace(0, 360, 361)
    for lat in range(-75, 90, 15):
        x, y = project(lo, np.full_like(lo, lat), center)
        ax.plot(np.where(np.hypot(x, y) < 1.9, x, np.nan), y, color="#d0d0d0", lw=0.4, zorder=1)
    la = np.linspace(-90, 90, 181)
    for lon in range(0, 360, 30):
        x, y = project(np.full_like(la, lon), la, center)
        ax.plot(np.where(np.hypot(x, y) < 1.9, x, np.nan), y, color="#d0d0d0", lw=0.4, zorder=1)
    if outlines:
        for spec, style in ((S.INVERSION_REGION, "-"), (S.SPECTRUM_REGION, (0, (4, 2)))):
            ax.plot(*project(*make_region(spec).outline().T, center), color=INK, lw=1.1,
                    ls=style, zorder=3)
        for circle in MARKERS:
            ax.plot(*project(*Cap(*circle).outline().T, center), color=INK2, lw=1, ls="--", zorder=3)
    r = 2 * np.sin(np.radians(reach) / 2)
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_aspect("equal")
    ax.axis("off")


def field_map(ax, coef, title, radius, vmax=None, frame=None, outlines=True,
              npix=300, res=0.1):
    """Draws the radial field at the given radius, drawn on a regular grid in the map plane."""
    center, reach = frame or map_frame()
    lon = np.arange(0, 360 + res / 2, res)
    lat = np.arange(-90, 90 + res / 2, res)
    z = field_on_grid(coef, lon, lat, radius, S.RPLANET, (1,))[1]
    r = 2 * np.sin(np.radians(reach) / 2)
    X, Y = np.meshgrid(np.linspace(-r, r, npix), np.linspace(-r, r, npix))
    plon, plat = unproject(X.ravel(), Y.ravel(), center)
    img = RegularGridInterpolator((lat, lon), z)(np.column_stack([plat, plon])).reshape(X.shape)
    vmax = vmax or np.percentile(np.abs(img), 99.5)
    m = ax.imshow(img, origin="lower", extent=(-r, r, -r, r), cmap=FIELD_CMAP,
                  vmin=-vmax, vmax=vmax, interpolation="bilinear", zorder=0)
    map_axes(ax, center, reach, outlines)
    ax.set_title(title, fontsize=9, color=INK)
    return m


def save(fig, name):
    """Saves a figure as PNG and PDF in settings.FIG_DIR."""
    os.makedirs(S.FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(S.FIG_DIR, "{}.{}".format(name, ext)), dpi=200,
                    bbox_inches="tight")
    print("Saved", os.path.join(S.FIG_DIR, name + ".png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_data():
    """Maps spacecraft altitude and radial field of the data near the region."""
    d = load_data(S.DATA_FILE, S.DATA_COLUMNS, S.RPLANET, S.DATA_VARIABLE)
    s = slice(None, None, DATA_SKIP)
    center, reach = map_frame()
    near = angular_distance(d["lon"][s], d["lat"][s], *center) <= reach
    x, y = project(d["lon"][s][near], d["lat"][s][near], center)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
    m = axs[0].scatter(x, y, c=d["alt"][s][near], s=1, cmap=SEQ_CMAP, rasterized=True)
    map_axes(axs[0], center, reach)
    axs[0].set_title("Spacecraft altitude" + TITLE_TAG, fontsize=9)
    fig.colorbar(m, ax=axs[0], shrink=0.7, label="altitude [km]")
    br = d["Br"][s][near]
    v = np.percentile(np.abs(br), 99)
    m = axs[1].scatter(x, y, c=br, s=1, cmap=FIELD_CMAP, vmin=-v, vmax=v, rasterized=True)
    map_axes(axs[1], center, reach)
    axs[1].set_title("Radial field, $B_r$" + TITLE_TAG, fontsize=9)
    fig.colorbar(m, ax=axs[1], shrink=0.7, label="$B_r$ [nT]")
    save(fig, "data_coverage")


def fig_select_j(models, base):
    """Plots the misfit to left-out data against J, with maps of the models."""
    k, J = pick_model(models, choose_j(models, MODEL_J))
    err = np.atleast_2d(models["errB"])
    fig = plt.figure(figsize=(7.2, 6.4))
    ax = fig.add_axes([0.08, 0.58, 0.88, 0.36])
    for row in err:
        ax.plot(models["J"], row, color="#c8c8c8", lw=0.6)
    ax.plot(models["J"], err.mean(axis=0), color=BLUE, lw=2)
    ax.set_yscale("log")
    other = pick_model(models, OTHER_J)[1] if OTHER_J else None
    if other == J:
        print("OTHER_J is the same model as MODEL_J; mapping one model.")
        other = None
    marks = [J] + ([other] if other else [])
    for jj in marks:
        ax.axvline(jj, color=INK2, lw=0.8, ls=":")
        ax.text(jj, 1.0, " J = {}".format(jj), transform=ax.get_xaxis_transform(),
                color=INK2, va="top", fontsize=8)
    if ROUNDOFF_SF:
        jr = ROUNDOFF_SF * make_region(S.INVERSION_REGION).area_fraction() * (S.LMAX + 1) ** 2
        if models["J"].max() > jr:
            ax.axvspan(jr, models["J"].max(), color="#f2f2f2", lw=0, zorder=0)
            ax.text(jr, 0.88, " Slepian functions\n at round-off level",
                    transform=ax.get_xaxis_transform(), va="top", fontsize=7, color=INK2)
    ax.set_xlabel("number of Slepian functions, J")
    ax.set_ylabel("misfit to left-out data [nT]")
    ax.set_title("Misfit to left-out data for each J: {} runs (gray) and their mean (blue)".format(
        len(err)) + TITLE_TAG, fontsize=9, loc="left")

    mc = models["meancoefs"]
    if other:
        k2, J2 = pick_model(models, other)
        panels = [(mc[:, k], "J = {}".format(J)), (mc[:, k2], "J = {}".format(J2)),
                  (mc[:, k] - mc[:, k2], "J = {} minus J = {}".format(J, J2))]
    else:
        panels = [(mc[:, k], "J = {}".format(J))]
    frame = map_frame()
    vmax = None
    n = len(panels)
    for i, (coef, title) in enumerate(panels):
        a = fig.add_axes([0.31 * i + (0.31 if n == 1 else 0.0), 0.04, 0.3, 0.44])
        m = field_map(a, coef, title, S.RPLANET, vmax, frame)
        vmax = vmax or m.get_clim()[1]
    cax = fig.add_axes([0.94, 0.1, 0.012, 0.3])
    fig.colorbar(m, cax=cax, label="$B_r$ at the surface [nT]")
    save(fig, "{}-select-J{}".format(base, J))


def plot_spectrum(coef, c, title, name):
    """Plots the local spectrum with fitted source models, and the chi-square map c (step 3 file)."""
    lrng = S.lrng()
    region = make_region(S.SPECTRUM_REGION)
    spec, sig, _, _ = local_spectrum(coef, S.LTAP, region, S.RPLANET)
    fit = fit_source_depth(spec, sig, lrng, S.LTAP, S.RPLANET)
    lr = np.arange(lrng[0], lrng[1] + 1)
    ls = np.arange(len(spec))
    M = coupling_matrix(S.LTAP, len(spec) - 1)

    fig, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 3.0),
                                       gridspec_kw={"width_ratios": [1.4, 1.1, 0.55]})
    ax.fill_between(ls, spec - sig, spec + sig, color="#e4e4e4", lw=0,
                    label="spread of single tapers")
    ax.plot(ls, spec, color=INK, lw=1.2, label="local spectrum")
    ax.plot(lr, fit["fit"][lr], color=BLUE, lw=2, label="best fit, {:.1f} km".format(fit["depth"]))
    if len(EXTRA_DEPTHS) > 3:
        print("Only the first 3 EXTRA_DEPTHS are drawn.")
    for depth, col, dash in zip(EXTRA_DEPTHS, (ORANGE, AQUA, INK2), ("--", ":", "-.")):
        i = int(np.argmin(np.abs(c["rsource"] - (S.RPLANET - depth))))
        th = float(c["patch_deg"][np.nanargmin(c["csq"][i])])
        w = wieczorek_spectrum(S.RPLANET - depth, th, S.RPLANET, len(spec) - 1, S.LTAP, M)
        w *= best_amplitude(w[lr], spec[lr], sig[lr])
        ax.plot(lr, w[lr], color=col, lw=2, ls=dash, label="source at {} km".format(depth))
    ax.set_xlim(0, len(spec) - 1)
    ax.set_xlabel("spherical-harmonic degree")
    ax.set_ylabel("power [nT$^2$]")
    ax.set_title(title + TITLE_TAG, fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper left")

    depth = S.RPLANET - c["rsource"]
    patch_km = c["patch_deg"] * np.pi / 180 * S.RPLANET
    m = ax2.pcolormesh(patch_km, depth, c["csq"], cmap=SEQ_CMAP, shading="auto",
                       norm=LogNorm(vmin=np.nanmin(c["csq"]),
                                    vmax=np.nanpercentile(c["csq"], 90)), rasterized=True)
    i, j = np.unravel_index(np.nanargmin(c["csq"]), c["csq"].shape)
    # solid contour: chi-square 1; dashed: 1 + 1, 2, 3 standard deviations
    sigma = chisq_sigma(lrng)
    for k, dash in ((0, "-"), (1, "--"), (2, "--"), (3, "--")):
        level = 1 + k * sigma
        if np.nanmin(c["csq"]) < level < np.nanmax(c["csq"]):
            ax2.contour(patch_km, depth, c["csq"], levels=[level], colors=INK,
                        linewidths=1.0 if k == 0 else 0.6, linestyles=dash)
    ax2.plot(patch_km[j], depth[i], "o", ms=8, mfc="white", mec=INK, mew=1.5, clip_on=False)
    ax2.set_ylim(depth.max(), depth.min())
    ax2.set_xlabel("patch radius [km]")
    ax2.set_ylabel("source depth [km]")
    ax2.set_title("Reduced chi-square" + TITLE_TAG, fontsize=9, loc="left")
    fig.colorbar(m, ax=ax2, shrink=0.9)

    ax3.plot(min_chisq_per_depth(c["csq"]), depth, color=BLUE, lw=2)
    ax3.axvline(1, color=INK, lw=1.0)
    ax3.axvline(1 + sigma, color=INK, lw=0.6, ls="--")
    ax3.axhline(depth[i], color=INK2, lw=0.8, ls=":")
    ax3.text(np.nanmin(c["csq"]), depth[i], " {:.1f} km".format(depth[i]), va="bottom",
             fontsize=8, color=INK2)
    ax3.set_ylim(depth.max(), depth.min())
    ax3.locator_params(axis="x", nbins=3)
    ax3.set_xlabel("lowest chi-square")
    ax3.set_yticklabels([])
    ax3.set_title("Per depth", fontsize=9, loc="left")
    fig.tight_layout()
    save(fig, name)


def fig_spectrum(models, base):
    """Plots the local spectrum and chi-square map of the chosen model."""
    k, J = pick_model(models, choose_j(models, MODEL_J))
    path = CHISQ_FILE or os.path.join(S.RESULTS_DIR, "ChiSq-{}-J{}.npz".format(base, J))
    plot_spectrum(models["meancoefs"][:, k], np.load(path),
                  "Local spectrum, J = {}".format(J), "{}-spectrum-J{}".format(base, J))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    S.check()
    base = os.path.splitext(os.path.basename(MODELS_FILE))[0]
    if "data" in FIGURES:
        fig_data()
    if "select_j" in FIGURES or "spectrum" in FIGURES:
        models = load_models(MODELS_FILE)
        if "select_j" in FIGURES:
            fig_select_j(models, base)
        if "spectrum" in FIGURES:
            fig_spectrum(models, base)


if __name__ == "__main__":
    main()
