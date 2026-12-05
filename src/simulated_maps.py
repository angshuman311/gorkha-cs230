"""Simulated damage maps with random effects of the ward inputs."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit, logit
from scipy.stats import norm

from shaking_damage import gaussian_field, generator_inputs

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROCESSED = ROOT / CFG["paths"]["processed"]
SYN = CFG["shaking_damage"]
S2 = CFG["simulated_maps"]
CLASSES = CFG["survey"]["classes"]
_IN = None


def inputs() -> dict:
    global _IN
    if _IN is None:
        _IN = generator_inputs()
        f = pd.read_parquet(PROCESSED / "features.parquet")
        groups = pd.read_csv(PROCESSED / "input_groups.csv")
        _IN["groups"] = {g: f[list(t["column"])].to_numpy(dtype="float64") for g, t in groups.groupby("group", sort=False)
                         if g not in S2["groups_without_effect"]}
    return _IN


def chunk(task: tuple) -> np.ndarray:
    seed, k, count = task
    d = inputs()
    rng = np.random.default_rng([seed, k])
    y = np.zeros((count, len(d["pga"])), dtype="float32")
    for i in range(count):
        s_std, s_len = rng.uniform(*SYN["shaking_std"]), rng.uniform(*SYN["shaking_length_km"])
        pga = np.exp(np.log(d["pga"]) + gaussian_field(rng, d["dist_km"], s_std, s_len))
        theta = d["theta"] * np.exp(rng.normal(0.0, SYN["fragility_std"], size=len(CLASSES)))
        p = norm.cdf((np.log(pga)[:, np.newaxis] - np.log(theta)[np.newaxis]) / d["beta"][np.newaxis])
        z = logit(np.clip((d["mix"] * p).sum(axis=1), *SYN["mean_clip"])) + rng.normal(0.0, SYN["event_bias_std"])
        # Random effect of each input group: a random direction in the group, with a random strength.
        for values in d["groups"].values():
            if rng.random() < S2["effect_probability"]:
                proj = values @ rng.standard_normal(values.shape[1])
                z = z + rng.normal(0.0, S2["effect_std"]) * (proj - proj.mean()) / (proj.std() + 1e-12)
        r_std, r_len = rng.uniform(*SYN["residual_std"]), rng.uniform(*SYN["residual_length_km"])
        y[i] = expit(z + gaussian_field(rng, d["dist_km"], r_std, r_len))
    return y


def main() -> None:
    from joblib import Parallel, delayed
    t0 = time.time()
    for name, seed, total in (("val", SYN["seed_val"], SYN["n_val"]), ("train", SYN["seed_train"], SYN["n_train"])):
        tasks = [(seed, k, min(250, total - k * 250)) for k in range(int(np.ceil(total / 250)))]
        maps = np.concatenate(Parallel(n_jobs=10)(delayed(chunk)(t) for t in tasks))
        np.save(PROCESSED / f"simulated_maps_{name}.npy", maps)
        print(f"{name}: {maps.shape}, mean {maps.mean():.3f}, std {maps.std():.3f}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
