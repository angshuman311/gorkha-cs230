"""Simple survey plans used as baselines."""

import numpy as np

from env import BUDGET, Campaign
from kriging import KrigingEstimator

PLANNERS = ["Kriging + Random", "Kriging + Min total variance", "Kriging + Max variance", "Kriging + Nearby clusters"]


def pick(rng, candidates: np.ndarray, score: np.ndarray) -> int:
    """The candidate with the lowest score. A tie is broken at random with the seeded generator."""
    best = score.min()
    tied = candidates[np.isclose(score, best, rtol=1e-9, atol=1e-12)]
    return int(tied[0]) if len(tied) == 1 else int(rng.choice(tied))


def next_ward(name: str, rng, feasible: np.ndarray, surveyed: np.ndarray, std: np.ndarray, travel: np.ndarray,
              est: KrigingEstimator) -> int:
    """Position (in the district arrays) of the next ward for the campaign `name`."""
    cand = np.nonzero(feasible)[0]
    if name == "Kriging + Random":
        return int(rng.choice(cand))
    if name == "Kriging + Max variance":
        return pick(rng, cand, -std[cand] ** 2)
    if name == "Kriging + Nearby clusters":
        return pick(rng, cand, travel[cand])
    if name == "Kriging + Min total variance":
        done = np.nonzero(surveyed)[0]
        open_all = ~surveyed
        totals = np.zeros(len(cand))
        for k, c in enumerate(cand):
            open_wards = open_all.copy()
            open_wards[c] = False
            totals[k] = est.total_variance_after(done, c, np.nonzero(open_wards)[0])
        return pick(rng, cand, totals)
    raise ValueError(name)


def run_kriging_campaign(area, district: str, start: int, y_all: np.ndarray, name: str, prior: np.ndarray,
                         seed: int) -> dict:
    """One campaign of one team in one district. `y_all` is the damage map of all wards (real or shaking_damage)."""
    idx = area.index[district]
    env = Campaign(area, [district], np.array([start]), y_all[np.newaxis, :])
    est = KrigingEstimator(area.xy_km[idx], area.forecast[idx], area.n[idx], prior)
    rng = np.random.default_rng(seed)
    snapshots = []                                   # (hours used, mean, std, surveyed) for the calibration
    y = env.y[0, :len(idx)]

    def estimate():
        surveyed = env.surveyed[0, :len(idx)]
        done = np.nonzero(surveyed)[0]
        mean, std = est.predict(done, y[done])
        snapshots.append((BUDGET - float(env.remaining[0]), mean.copy(), std.copy(), surveyed.copy()))
        full = np.zeros((1, env.n_max))
        full[0, :len(idx)] = mean
        env.observe(full)
        return surveyed, std

    surveyed, std = estimate()
    while True:
        env.close()
        if env.done[0]:
            break
        action = next_ward(name, rng, env.feasible()[0, :len(idx)], surveyed, std,
                           env.travel_from_current()[0, :len(idx)], est)
        env.step(np.array([action]))
        surveyed, std = estimate()
    return {"campaign": name, "district": district, "start": int(start), "reward": float(env.ret[0]),
            "e0": float(env.e0[0]), "history": env.history[0], "wards_surveyed": int(env.surveyed[0].sum()),
            "travel_hours": float(env.travel_hours[0]), "route": env.routes()[0], "snapshots": snapshots}
