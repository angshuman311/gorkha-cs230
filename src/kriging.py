"""Kriging helpers used by G-DIF."""

from pathlib import Path

import numpy as np
import yaml
from pykrige import core, variogram_models

import world  # noqa: E402
from pykrige.ok import OrdinaryKriging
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
    """Prior parameters (partial sill, range, nugget) from the 500 shaking_damage validation maps.

    The residual is y - f. The experimental variogram pools all ward pairs of the same district
    over all maps, with the lag bins of pykrige. The fit is the fit function of pykrige.
    """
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
    """Ordinary kriging variance at the targets for data at `xy_data`. Same equations as pykrige.

    The variance does not depend on the data values. The planners use this function to look
    one survey ahead.
    """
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


class KrigingEstimator:
    """Estimator for one district. `predict` gives the mean and the standard deviation of each ward."""

    def __init__(self, xy_km: np.ndarray, forecast: np.ndarray, n: np.ndarray, prior: np.ndarray):
        self.xy, self.f, self.n = xy_km, forecast, n
        self.prior = np.asarray(prior, dtype="float64")
        self.params = self.prior.copy()             # current variogram (partial sill, range, nugget)
        self.trend = (0.0, 1.0)

    def predict(self, surveyed: np.ndarray, y_surveyed: np.ndarray) -> tuple:
        k = len(surveyed)
        # Trend t = a + b f. Before 5 surveyed wards: a = 0, b = 1. Then least squares with the weight n.
        a, b = 0.0, 1.0
        if k >= KRIG["trend_refit_min_wards"]:
            w = np.sqrt(self.n[surveyed])
            design = np.column_stack([np.ones(k), self.f[surveyed]]) * w[:, np.newaxis]
            a, b = np.linalg.lstsq(design, y_surveyed * w, rcond=None)[0]
        self.trend = (float(a), float(b))
        trend = a + b * self.f
        if k == 0:
            self.params = self.prior.copy()
            var = np.full(len(self.f), self.params[0] + self.params[2])
            return np.clip(trend, 0.0, 1.0), np.sqrt(var)

        resid = y_surveyed - trend[surveyed]
        xs, ys = self.xy[surveyed, 0], self.xy[surveyed, 1]
        if k == 1:
            # pykrige needs two data points. With one point, ordinary kriging gives the residual of
            # that point at each ward. The variance comes from the same equations.
            self.params = self.prior.copy()
            mean = np.clip(trend + resid[0], 0.0, 1.0)
            std = np.sqrt(ok_variance(self.xy[surveyed], self.xy, self.params))
            mean[surveyed], std[surveyed] = y_surveyed, 0.0
            return mean, std
        ok = None
        if k >= KRIG["variogram_refit_min_wards"]:
            # Fit the variogram again on the residuals of the surveyed wards.
            try:
                ok = OrdinaryKriging(xs, ys, resid, variogram_model=MODEL, nlags=N_LAGS)
                self.params = np.asarray(ok.variogram_model_parameters, dtype="float64")
            except Exception:
                ok = None                   # for example, residuals with zero variance: keep the prior
        if ok is None:
            psill, rng, nugget = self.prior if k < KRIG["variogram_refit_min_wards"] else self.params
            self.params = np.array([psill, rng, nugget], dtype="float64")
            ok = OrdinaryKriging(xs, ys, resid, variogram_model=MODEL,
                                 variogram_parameters=[psill + nugget, rng, nugget])
        z, ss = ok.execute("points", self.xy[:, 0], self.xy[:, 1])
        mean = np.clip(trend + np.asarray(z), 0.0, 1.0)
        std = np.sqrt(np.maximum(np.asarray(ss), 0.0))
        mean[surveyed], std[surveyed] = y_surveyed, 0.0
        return mean, std

    def total_variance_after(self, surveyed: np.ndarray, candidate: int, open_wards: np.ndarray) -> float:
        """Building-weighted total kriging variance of the wards in `open_wards` if `candidate` is surveyed.

        The current variogram applies (the variogram before the visit).
        """
        data = np.append(surveyed, candidate).astype(int)
        var = ok_variance(self.xy[data], self.xy[open_wards], self.params)
        return float((self.n[open_wards] * var).sum())
