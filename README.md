# slepmag-python

> **This is a Python version of existing MATLAB code.** It converts the MATLAB
> package [MercuryNorthCalorisMag v0.9.9](https://doi.org/10.5281/zenodo.14521522)
> (A. M. Plattner, 2025), which is built on the MATLAB
> [Slepian toolbox](https://github.com/Slepian/Slepian)
> ([v1.2.0](https://doi.org/10.5281/zenodo.598177)). The MATLAB code was used in
> [Kalski et al. (2025)](https://doi.org/10.1029/2024GL114444) to find the depth of
> magnetized crust north of the Caloris Basin on Mercury. This version uses the
> same method, does not need MATLAB, and works for any planet or moon and any region.

`slepmag` builds regional models of a planet's crustal magnetic field from
spacecraft measurements, and estimates how deep the magnetized rocks are.
From measurements of the three magnetic field components over a region, it

1. builds regional field models with Slepian functions that are concentrated
   in the region at spacecraft altitude,
2. chooses the number of functions, J, from the misfit to data left out of the fit,
3. measures the local power spectrum of the model using several tapers (multitaper), and
4. finds the depth and size of randomly magnetized patches whose spectrum fits best,
   with the range of depths that fit within the uncertainty.

**Start with the [cookbook](cookbook/cookbook.pdf).** It explains each step with
code you can copy, a full worked example on synthetic data, and how to choose
each setting.

## Install

You need Python 3.9 or newer.

```
git clone https://github.com/RamonKalski/slepmag-python.git
cd slepmag-python
pip install -r requirements.txt
```

This installs numpy, scipy, pyshtools, matplotlib and h5py (h5py is only needed
for MATLAB v7.3 `.mat` files). On Windows, GitHub Desktop's
**File > Clone repository** also works for the first step.

To check the install, run the quick test (about a minute):

```
python tests/run_synthetic_pipeline.py
```

It runs all five steps on synthetic data and ends with `Test passed`.

## Set up a study

Fill in `settings.py`. For example:

```python
RPLANET = 3389.5                       # planet radius [km]
INVERSION_REGION = {"name": "my_region", "box": [140, 220, -60, -30]}
SPECTRUM_REGION = {"name": "my_spectrum", "box": [150, 210, -55, -35]}
LMAX = 134                             # maximum spherical-harmonic degree
LTAP = 6                               # taper bandwidth
LRNG = (26, 128)                       # degrees used in the depth fit
```

A region is either a longitude-latitude box `[lon_west, lon_east, lat_south, lat_north]`
or a spherical cap `{"cap": [radius, center_lon, center_lat]}`, in degrees.
The cookbook explains how to choose `LMAX` (from the track spacing), `LTAP`
(at least one taper with more than half its energy in the region) and `LRNG`
(above the high-pass filter length and the degrees a regional model cannot
recover).

Put the data in `data/` (`.mat`, `.csv`, `.txt` or `.npy`), one row per
measurement, and set `DATA_FILE` and `DATA_COLUMNS` (default columns: lon,
lat, altitude, Br, Btheta, Bphi). Remove the main field and outside fields
first; the cookbook lists the usual steps.

## Steps

Each step has its own short settings block at the top of the file. Run them
from this folder, for example `python step3_chisq_map.py`.

| Step | File | What it does |
|---|---|---|
| 1 | `step1_find_best_j.py` | Random equal-area subsamples, a model for every J, misfit to left-out data |
| 2 | `step2_collect_parts.py` | Merges step 1 runs; mean model for each J |
| 3 | `step3_chisq_map.py` | Local spectrum, chi-square map over source depth and patch size, depth ranges |
| 4 | `step4_source_depth.py` | Best-fitting depth by a simplex search |
| 5 | `step5_figures.py` | Figures (PNG and PDF) |

## MATLAB and Python names

| MATLAB (MercuryNorthCalorisMag / Slepian) | Python |
|---|---|
| `findBestJ.m` | `step1_find_best_j.py` |
| `collectParts.m` | `step2_collect_parts.py` |
| `calcChisqWiecz.m` | `step3_chisq_map.py`, `slepmag/depth.py` (`chisq_grid`) |
| `singleChiSqDepthWiecz.m` | `slepmag/depth.py` (`min_chisq_per_depth`) |
| `singleSourceDepth.m` | `step4_source_depth.py` |
| `write2GMT.m` and the GMT scripts | `step5_figures.py` (matplotlib) |
| `calcLocalSpecNewNC.m`, Slepian toolbox `localspectrum.m` | `slepmag/spectrum.py` (`local_spectrum`) |
| Slepian toolbox Slepian functions | `slepmag/slepian.py`, `slepmag/regions.py` |

## Layout

```
settings.py                  study settings
step1_find_best_j.py ... step5_figures.py
slepmag/
  harmonics.py   coefficient order, Legendre functions, field at points and on grids
  regions.py     box and cap regions, localization kernels, rotations
  slepian.py     scalar tapers and altitude-aware vector Slepian functions
  inversion.py   field of the Slepian functions at the data, reweighted least squares
  subsample.py   icosahedral mesh and equal-area subsampling
  spectrum.py    local spectrum, coupling matrix, magnetized-patch spectrum, taper choice
  depth.py       chi-square grid, depth fit, depth ranges
  data.py        loading data and saved models, choosing J
data/            put your data here
tests/run_synthetic_pipeline.py
cookbook/        cookbook.pdf, its LaTeX source, figures, and the script that makes them
```

## How to cite

If you use this code, please cite the MATLAB software it was converted from,
and the paper it was used in. GitHub's **Cite this repository** button
(from `CITATION.cff`) gives these in APA and BibTeX.

- Plattner, A. M. (2025). MercuryNorthCalorisMag: v0.9.9 [Software]. Zenodo.
  https://doi.org/10.5281/zenodo.14521522
- Plattner, A. M. (2023). Slepian: v1.2.0 [Software]. Zenodo.
  https://doi.org/10.5281/zenodo.598177
- Kalski, R., Plattner, A. M., Johnson, C. L., & Crane, K. T. (2025). Crustal
  magnetization source depths north of the Caloris Basin, Mercury.
  *Geophysical Research Letters*, 52, e2024GL114444.
  https://doi.org/10.1029/2024GL114444

The method papers are listed in the cookbook.

## License

GPL-3.0, the same license as the MATLAB code it was converted from. See `LICENSE`.
