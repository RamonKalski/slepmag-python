"""
data.py

Loads data and saved models, and picks the number of Slepian functions J.

Data from load_data (one value per measurement, units in brackets):
    lon   longitude, 0 to 360 [deg]
    lat   latitude [deg]
    alt   altitude above the planet radius [km]
    rad   radius from the planet's center, alt + rplanet [km]
    Br    radial field [nT]
    Bt    colatitudinal (southward) field [nT]
    Bp    longitudinal (eastward) field [nT]

Ramon Kalski, 2026. GPL-3.0 License (see LICENSE).
"""

import os

import numpy as np
import scipy.io as sio


def load_table(path, variable="data"):
    """Reads a data matrix from a .mat, .npy, .csv or .txt file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mat":
        try:
            found = sio.loadmat(path, variable_names=[variable])
        except NotImplementedError:
            import h5py   # MATLAB v7.3 files are HDF5
            with h5py.File(path, "r") as f:
                if variable not in f:
                    raise KeyError("No variable '{}' in {}. It has: {}".format(
                        variable, path, ", ".join(f.keys())))
                return np.array(f[variable]).T
        if variable not in found:
            names = [k for k in sio.whosmat(path)]
            raise KeyError("No variable '{}' in {}. It has: {}".format(
                variable, path, ", ".join(n[0] for n in names)))
        return found[variable]
    if ext == ".npy":
        return np.load(path)
    delimiter = "," if ext == ".csv" else None
    try:
        return np.loadtxt(path, delimiter=delimiter, comments="#")
    except ValueError:
        # probably a header line without '#': skip it
        return np.loadtxt(path, delimiter=delimiter, comments="#", skiprows=1)


def load_data(path, columns, rplanet, variable="data"):
    """Loads satellite magnetic data as a dict of 1-D arrays.

    path      data file (see load_table)
    columns   dict of column numbers counting from 1, e.g. {"lon": 1, "lat": 2, ...}
    rplanet   planet radius [km]; rad = alt + rplanet
    """
    M = load_table(path, variable)
    out = {key: np.asarray(M[:, col - 1], dtype=float) for key, col in columns.items()}
    good = np.all([np.isfinite(v) for v in out.values()], axis=0)
    if not good.all():
        print("Skipping {} rows with missing values".format(int((~good).sum())))
        out = {k: v[good] for k, v in out.items()}
    out["lon"] = out["lon"] % 360.0
    out["rad"] = out["alt"] + rplanet
    return out


def load_models(path):
    """Loads the models from step 2 (.npz): sf, J, errB, errBr, errBt, errBp, meancoefs, rsat."""
    d = np.load(path)
    return {k: d[k] for k in d.files}


def pick_model(models, J):
    """Returns the column of the model whose J is closest to the request, and that J."""
    k = int(np.argmin(np.abs(models["J"] - J)))
    return k, int(models["J"][k])


def transition_j(models):
    """Finds the J where the mean misfit curve turns from steep to gentle.

    This is the point of the curve farthest below the straight line joining
    its first and last points, after both axes are scaled to 0..1. Use it as
    a starting point and check it against the plotted curve.
    """
    J = np.asarray(models["J"], dtype=float)
    err = np.atleast_2d(models["errB"]).mean(axis=0)
    if J.size < 3:
        return int(J[np.argmin(err)])
    x = (J - J.min()) / (J.max() - J.min())
    y = (err - err.min()) / (err.max() - err.min() or 1.0)
    # height of the straight line from the first to the last point, minus the curve
    line = y[0] + (y[-1] - y[0]) * (x - x[0]) / (x[-1] - x[0])
    return int(J[np.argmax(line - y)])


def choose_j(models, J=None, rule="transition"):
    """Returns the requested J, or one chosen from the misfit curve if J is None.

    rule "transition": where the misfit curve turns from steep to gentle
    rule "min": lowest mean misfit
    """
    if J is not None:
        return J
    if rule == "min":
        return int(models["J"][np.argmin(np.atleast_2d(models["errB"]).mean(axis=0))])
    if rule == "transition":
        return transition_j(models)
    raise ValueError('rule must be "transition" or "min".')
