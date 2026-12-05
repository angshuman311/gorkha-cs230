"""Kriging helpers used by G-DIF."""

from pathlib import Path

import numpy as np
import yaml
from pykrige import core, variogram_models

import world  # noqa: E402
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROCESSED = ROOT / CFG["paths"]["processed"]
KRIG = CFG["kriging"]
MODEL = KRIG["variogram_model"]
N_LAGS = 6                    # default number of lag bins of pykrige


def variogram(d: np.ndarray, params) -> np.ndarray:
    """The exponential variogram of pykrige. `params` = (partial sill, range, nugget)."""
    return variogram_models.exponential_variogram_model(list(params), d)


def prior_variogram(area) -> np.ndarray:
    """Prior parameters (partial sill, range, nugget) from the 500 shaking_damage validation maps."""
    mm = world.method("fixed_plans").get("map_model")              # the file names of the method file
    file = ROOT / mm["prior_file"]
    if file.exists():
        return np.load(file)
    resid = np.load(ROOT / mm["prior_maps_file"]).astype("float64") - area.forecast[np.newaxis, :]
    dist, gamma = [], []
    for idx in area.index.values():
        i, j = np.triu_indices(len(idx), k=1)
        dist.append(cdist(area.xy_km[idx], area.xy_km[idx])[i, j])
        r = resid[:, idx]
        gamma.append(0.5 * ((r[:, i] - r[:, j]) ** 2).mean(axis=0))        # mean over the maps
    dist, gamma = np.concatenate(dist), np.concatenate(gamma)
    # Lag bins as in pykrige (core._initialize_variogram_model): equal width from the minimum to the maximum distance.
    edges = np.linspace(dist.min(), dist.max(), N_LAGS + 1)
    edges[-1] += 0.001
    lags, semivariance = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (dist >= lo) & (dist < hi)
        if inside.any():
            lags.append(dist[inside].mean())
            semivariance.append(gamma[inside].mean())
    params = core._calculate_variogram_model(np.array(lags), np.array(semivariance), MODEL,
                                             variogram_models.exponential_variogram_model, False)
    np.save(file, np.asarray(params))
    np.save(PROCESSED / "kriging_prior_experimental.npy", np.array([lags, semivariance]))
    return np.asarray(params)


def ok_variance(xy_data: np.ndarray, xy_target: np.ndarray, params) -> np.ndarray:
    """Ordinary kriging variance at the targets for data at `xy_data`. Same equations as pykrige."""
    n = len(xy_data)
    a = np.zeros((n + 1, n + 1))
    a[:n, :n] = -variogram(cdist(xy_data, xy_data), params)
    np.fill_diagonal(a, 0.0)
    a[n, :], a[:, n], a[n, n] = 1.0, 1.0, 0.0
    d = cdist(xy_target, xy_data)
    b = np.ones((len(xy_target), n + 1))
    b[:, :n] = -variogram(d, params)
    b[:, :n][d <= 1e-10] = 0.0
    x = np.linalg.solve(a, b.T).T
    return np.maximum(-(x * b).sum(axis=1), 0.0)



