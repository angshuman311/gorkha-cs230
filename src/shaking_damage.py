"""Simulated damage maps from ShakeMap shaking and fragility curves."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import cholesky
from scipy.spatial.distance import cdist
from scipy.special import expit, logit

from features import fragility_params, load_wards, md_table

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROCESSED = ROOT / CFG["paths"]["processed"]
RESULTS = ROOT / CFG["paths"]["results"]
FIGURES = ROOT / CFG["paths"]["figures"]
CLASSES = CFG["survey"]["classes"]
SYN = CFG["shaking_damage"]


def generator_inputs() -> dict:
    """Ward PGA (g), ward-level class mix, fragility parameters, and distances between ward points (km)."""
    wards = load_wards()
    f = pd.read_parquet(PROCESSED / "features.parquet")
    if list(f["ward_id"]) != list(wards["ward_id"]):
        raise SystemExit("STOP: features.parquet and wards.gpkg do not have the same ward sequence")
    frag = fragility_params()
    xy = f[["point_x", "point_y"]].to_numpy() / 1000.0
    return {"pga": f["pga"].to_numpy(), "mix": wards[[f"mix_{k}" for k in CLASSES]].to_numpy(),
            "theta": frag.loc[CLASSES, "theta"].to_numpy(), "beta": frag.loc[CLASSES, "beta"].to_numpy(),
            "dist_km": cdist(xy, xy)}


def gaussian_field(rng, dist_km: np.ndarray, std: float, length_km: float) -> np.ndarray:
    """One draw of a zero-mean Gaussian process with an exponential kernel over the ward points."""
    cov = std ** 2 * np.exp(-dist_km / length_km)
    cov[np.diag_indices_from(cov)] += 1e-8
    return cholesky(cov, lower=True, check_finite=False) @ rng.standard_normal(len(cov))






