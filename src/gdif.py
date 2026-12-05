"""G-DIF baseline (Loos et al., 2020): geospatial regression with kriged residuals."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pykrige.ok import OrdinaryKriging
from scipy.stats import norm, rankdata

import world  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = world.config()                  # the legacy view of the world file (src/world.py), in the shape of config.yaml
PROCESSED = ROOT / CFG["paths"]["processed"]
# The values of the G-DIF map: the block map_model of the method file methods/fixed_plans.yaml (src/world.py).
G = world.method("fixed_plans").get("map_model")


def nscore(v: np.ndarray) -> np.ndarray:
    """Normal score transformation: the values get the quantiles of a standard normal distribution."""
    return norm.ppf((rankdata(v) - 0.5) / len(v))


class GDIF:
    """G-DIF estimator for the full map. `predict` gives the mean and the standard deviation of each ward."""

    def __init__(self, area, prior: np.ndarray):
        f = pd.read_parquet(world.active().file("area.inputs_file"))
        self.xy, self.forecast, self.n = area.xy_km, area.forecast, area.n
        self.cover = f["dpm_cover"].to_numpy() > G["cover_min"]

        def column(name: str) -> np.ndarray:
            """The normal score of one input. The Damage Proxy Map has values only inside its cover: its score uses
            the wards inside the cover, and each other ward gets 0."""
            if name == "dpm":
                v = np.zeros(len(f))
                v[self.cover] = nscore(f.loc[self.cover, name].to_numpy())
                return v
            return nscore(f[name].to_numpy())

        self.inputs = {True: np.column_stack([column(c) for c in G["inputs_inside"]]),      # inside the map
                       False: np.column_stack([column(c) for c in G["inputs_outside"]])}    # outside the map
        self.prior = np.asarray(prior, dtype="float64")
        self.params = self.prior.copy()

    def _trend(self, surveyed: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Trend of each ward: a regression for each of the two areas, or the forecast if the area has few surveys."""
        trend = self.forecast.copy()
        for inside in (True, False):
            area = self.cover == inside
            s = surveyed[area[surveyed]]
            x_all = self.inputs[inside]
            keep = list(range(x_all.shape[1]))
            if len(s) < G["min_surveys_for_trend"]:
                continue
            ys = y[np.isin(surveyed, s)]
            while len(keep) > 1:                       # remove the input with the largest variance inflation factor above 5
                x = x_all[np.ix_(s, keep)]
                corr = np.corrcoef(x, rowvar=False)
                if not np.all(np.isfinite(corr)):
                    vif = np.where(x.std(axis=0) < 1e-9, np.inf, 1.0)
                else:
                    vif = np.diag(np.linalg.pinv(corr))
                if vif.max() <= G["max_vif"]:
                    break
                keep.pop(int(vif.argmax()))
            design = np.column_stack([np.ones(len(s)), x_all[np.ix_(s, keep)]])
            beta = np.linalg.lstsq(design, ys, rcond=None)[0]
            trend[area] = np.column_stack([np.ones(area.sum()), x_all[np.ix_(np.nonzero(area)[0], keep)]]) @ beta
        return trend

    def predict(self, surveyed: np.ndarray, y_surveyed: np.ndarray) -> tuple:
        k = len(surveyed)
        if k == 0:
            self.params = self.prior.copy()
            return np.clip(self.forecast, 0.0, 1.0), np.full(len(self.n), np.sqrt(self.params[0] + self.params[2]))
        trend = self._trend(surveyed, y_surveyed)
        resid = y_surveyed - trend[surveyed]
        if k == 1:
            from kriging import ok_variance
            mean = np.clip(trend + resid[0], 0.0, 1.0)
            std = np.sqrt(ok_variance(self.xy[surveyed], self.xy, self.params))
        else:
            xs, ys = self.xy[surveyed, 0], self.xy[surveyed, 1]
            ok = None
            if k >= G["min_surveys_for_variogram"]:
                try:
                    ok = OrdinaryKriging(xs, ys, resid, variogram_model="exponential", nlags=G["variogram_lags"])
                    self.params = np.asarray(ok.variogram_model_parameters, dtype="float64")
                except Exception:
                    ok = None
            if ok is None:
                p, r, nug = self.params
                ok = OrdinaryKriging(xs, ys, resid, variogram_model="exponential", variogram_parameters=[p + nug, r, nug])
            if k > G["max_neighbours"]:
                z, ss = ok.execute("points", self.xy[:, 0], self.xy[:, 1], backend="loop", n_closest_points=G["max_neighbours"])
            else:
                z, ss = ok.execute("points", self.xy[:, 0], self.xy[:, 1])
            mean = np.clip(trend + np.asarray(z), 0.0, 1.0)
            std = np.sqrt(np.maximum(np.asarray(ss), 0.0))
        mean[surveyed], std[surveyed] = y_surveyed, 0.0
        return mean, std
