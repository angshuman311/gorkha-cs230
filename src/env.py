"""Study area: wards, houses, inputs and travel times."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import world  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = world.config()                  # the legacy view of the world file (src/world.py), in the shape of config.yaml
PROCESSED = ROOT / CFG["paths"]["processed"]
BUDGET = float(CFG["campaign"]["budget_hours"])
DISTRICTS = CFG["study_area"]["districts"]


class StudyArea:
    """Static data of all wards: features, building counts, travel times, and the wards of each district."""

    def __init__(self):
        import geopandas as gpd
        spec = world.active()                                  # the file names and the column names of the area
        uid = spec.get("area.unit_id")
        wards = gpd.read_file(spec.file("area.units_file"))
        f = pd.read_parquet(spec.file("area.inputs_file"))
        if list(f[uid]) != list(wards[uid]):
            raise SystemExit(f"STOP: {spec.file('area.inputs_file').name} and {spec.file('area.units_file').name} do not have the same unit sequence")
        self.wards = wards
        self.ward_id = wards[uid].to_numpy()
        self.n = wards[spec.get("area.houses")].to_numpy().astype("float64")
        cols = [c for prefix in spec.get("area.input_prefixes") for c in f.columns if c.startswith(prefix)]
        self.x = f[cols].to_numpy().astype("float32")          # ward vector x: non-image and image features
        self.forecast = f["forecast_f"].to_numpy()
        self.xy_km = f[list(spec.get("area.point_columns"))].to_numpy() / 1000.0
        # Budget hours of the route with the lowest cost between two ward points (travel time x risk factor).
        self.travel = np.load(PROCESSED / "travel_hours.npy").astype("float64")
        # Survey time of each ward, from its number of buildings and its area: the two rates of the world (block
        # survey), rounded to float32 as the stored file survey_hours.npy (the world loader compares the two, check 11).
        self.survey = world.survey_hours(spec).astype("float32").astype("float64")
        self.index = {d: np.nonzero((wards[spec.get("area.region")] == d).to_numpy())[0] for d in DISTRICTS}
        self.max_wards = max(len(v) for v in self.index.values())
        self.hq = self._hq_wards()

    def _hq_wards(self) -> dict:
        """Row number of the ward that contains the headquarters town of each district.

        The towns are the rows of the place table with the role reference and point = unit (world.reference_units)."""
        import geopandas as gpd
        spec = world.active()
        hq = world.reference_units(spec)
        pts = gpd.GeoDataFrame({"district": hq["region"].tolist()}, crs=4326,
                               geometry=gpd.points_from_xy(hq["lon"].to_numpy(), hq["lat"].to_numpy()))
        units = self.wards[[spec.get("area.region"), "geometry"]].rename(columns={spec.get("area.region"): "district"})
        j = gpd.sjoin(pts.to_crs(self.wards.crs), units, predicate="within", how="left")
        if j["index_right"].isna().any() or (j["district_left"] != j["district_right"]).any():
            raise SystemExit("STOP: a headquarters point is not in a ward of its district")
        return dict(zip(j["district_left"], j["index_right"].astype(int)))

    def reachable_starts(self, district: str) -> np.ndarray:
        """Wards of the district that a team can reach from the headquarters ward (not the headquarters ward)."""
        idx = self.index[district]
        ok = np.isfinite(self.travel[self.hq[district], idx]) & (idx != self.hq[district])
        return idx[ok]

    def labels(self) -> np.ndarray:
        """Real damage fraction y of each ward. For test campaigns only (README Section 0, rule 6)."""
        lab = pd.read_parquet(world.active().file("maps.truth")).set_index(world.active().get("area.unit_id"))["y"]
        return lab.reindex(self.ward_id).to_numpy()


class Campaign:
    """A batch of B campaigns. Ward arrays have the shape (B, N) with padding for small districts."""

    def __init__(self, area: StudyArea, districts: list, starts: np.ndarray, y_all: np.ndarray):
        """`starts`: ward row number of the start of each campaign. `y_all`: (B, all wards) damage maps."""
        b, n = len(districts), max(len(area.index[d]) for d in districts)
        self.area, self.b, self.n_max = area, b, n
        self.ward = np.zeros((b, n), dtype="int64")              # row number in the study area
        self.valid = np.zeros((b, n), dtype=bool)
        self.travel = np.full((b, n, n), np.inf)
        self.y = np.zeros((b, n))
        self.weight = np.zeros((b, n))                           # building count n of each ward
        self.survey = np.zeros((b, n))                           # survey hours of each ward
        self.current = np.zeros(b, dtype="int64")                # position in the district arrays
        for i, d in enumerate(districts):
            idx = area.index[d]
            k = len(idx)
            self.ward[i, :k], self.valid[i, :k] = idx, True
            self.travel[i, :k, :k] = area.travel[np.ix_(idx, idx)]
            self.y[i, :k] = y_all[i, idx]
            self.weight[i, :k] = area.n[idx]
            self.survey[i, :k] = area.survey[idx]
            self.current[i] = int(np.nonzero(idx == starts[i])[0][0])
        self.surveyed = np.zeros((b, n), dtype=bool)
        self.remaining = np.full(b, BUDGET)
        self.done = np.zeros(b, dtype=bool)
        self.ret = np.zeros(b)                                    # return (campaign reward)
        self.e0 = None
        self.e_last = None
        self.travel_hours = np.zeros(b)
        self.history = [[] for _ in range(b)]                     # (hours used, E after the step, ward row number)

    def feasible(self) -> np.ndarray:
        """Action mask: not visited, reachable, and travel + survey is in the remaining budget."""
        t = self.travel[np.arange(self.b), self.current]          # (B, N) from the current ward
        ok = self.valid & ~self.surveyed & np.isfinite(t) & (t + self.survey <= self.remaining[:, np.newaxis] + 1e-9)
        return ok & ~self.done[:, np.newaxis]

    def travel_from_current(self) -> np.ndarray:
        return self.travel[np.arange(self.b), self.current]

    def error(self, mean: np.ndarray) -> np.ndarray:
        """Map error E: building-weighted mean absolute error. A surveyed ward has zero error."""
        open_wards = self.valid & ~self.surveyed
        return (self.weight * np.abs(self.y - mean) * open_wards).sum(axis=1) / self.weight.sum(axis=1)

    def observe(self, mean: np.ndarray) -> np.ndarray:
        """Give the estimated map for the current surveyed set. Call this before each step and at the end."""
        self.e_last = self.error(mean)
        if self.e0 is None:
            self.e0 = self.e_last.copy()
            for i in range(self.b):
                self.history[i].append((0.0, float(self.e0[i]), -1))
        else:
            for i in np.nonzero(self._moved)[0]:
                hours, _, ward = self.history[i][-1]
                self.history[i][-1] = (hours, float(self.e_last[i]), ward)
        return self.e_last

    def step(self, action: np.ndarray) -> np.ndarray:
        """Travel to the chosen ward and survey it. A campaign without a feasible action ends.

        `action` has the position of the chosen ward for each campaign. The value is not used for
        a campaign that has no feasible action. Returns the reward of the step.
        """
        ok = self.feasible()
        active = ok.any(axis=1)
        rows = np.nonzero(active)[0]
        if not ok[rows, action[rows]].all():
            raise ValueError("an action is not feasible")
        reward = np.zeros(self.b)
        hop = self.travel[rows, self.current[rows], action[rows]]
        dt = hop + self.survey[rows, action[rows]]
        reward[rows] = -self.e_last[rows] * dt / (self.e0[rows] * BUDGET)
        self.remaining[rows] -= dt
        self.travel_hours[rows] += hop
        self.surveyed[rows, action[rows]] = True
        self.current[rows] = action[rows]
        for i in rows:
            self.history[i].append((BUDGET - float(self.remaining[i]), np.nan, int(self.ward[i, action[i]])))
        self._moved = active
        # A campaign ends when no action is feasible. The error of the last map then applies to the
        # remaining hours. The caller must call `observe` and then `close` for the final reward.
        self.ret += reward
        return reward

    def finished(self) -> np.ndarray:
        """True for a campaign that has no feasible action."""
        return ~self.feasible().any(axis=1)

    def close(self) -> np.ndarray:
        """Add the final term of the return for each campaign that ended in this call. Call after `observe`."""
        ended = self.finished() & ~self.done
        final = np.zeros(self.b)
        final[ended] = -self.e_last[ended] * self.remaining[ended] / (self.e0[ended] * BUDGET)
        self.ret += final
        self.done |= ended
        return final

    # ----- results -----

    def curve(self, grid: np.ndarray) -> np.ndarray:
        """Map error E at each hour of `grid` for each campaign (step function)."""
        out = np.zeros((self.b, len(grid)))
        for i in range(self.b):
            hours = np.array([h for h, _, _ in self.history[i]])
            err = np.array([e for _, e, _ in self.history[i]])
            out[i] = err[np.searchsorted(hours, grid, side="right") - 1]
        return out

    def routes(self) -> list:
        """Ward row numbers in the sequence of the visits, for each campaign."""
        return [[w for _, _, w in h[1:]] for h in self.history]
