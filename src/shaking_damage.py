"""Simulated damage maps from ShakeMap shaking and fragility curves."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import cholesky
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from scipy.stats import norm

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


def generate(n_maps: int, seed: int, inputs: dict) -> tuple:
    """`n_maps` shaking_damage maps (damage fraction of each ward) and the parameters of each map."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n_maps, len(inputs["pga"])), dtype="float32")
    rows = []
    for i in range(n_maps):
        # 1. Shaking perturbation.
        s_std, s_len = rng.uniform(*SYN["shaking_std"]), rng.uniform(*SYN["shaking_length_km"])
        pga = np.exp(np.log(inputs["pga"]) + gaussian_field(rng, inputs["dist_km"], s_std, s_len))
        # 2. Fragility perturbation. beta does not change.
        d = rng.normal(0.0, SYN["fragility_std"], size=len(CLASSES))
        theta = inputs["theta"] * np.exp(d)
        # 3. Ward mean damage with the ward-level class mix.
        p = norm.cdf((np.log(pga)[:, np.newaxis] - np.log(theta)[np.newaxis]) / inputs["beta"][np.newaxis])
        mu = (inputs["mix"] * p).sum(axis=1)
        # 4. Event bias and spatial residual on the logit scale.
        bias = rng.normal(0.0, SYN["event_bias_std"])
        r_std, r_len = rng.uniform(*SYN["residual_std"]), rng.uniform(*SYN["residual_length_km"])
        z = logit(np.clip(mu, *SYN["mean_clip"])) + bias + gaussian_field(rng, inputs["dist_km"], r_std, r_len)
        # 5. Damage fraction.
        y[i] = expit(z)
        rows.append({"shaking_std": s_std, "shaking_length_km": s_len, "bias": bias, "residual_std": r_std,
                     "residual_length_km": r_len, **{f"d_{k}": v for k, v in zip(CLASSES, d)}})
    return y, pd.DataFrame(rows)


def milestone_5() -> None:
    import geopandas as gpd  # noqa: F401  (load_wards returns a GeoDataFrame)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = [PROCESSED / f"shaking_damage_{k}.npy" for k in ("train", "val")]
    if all(f.exists() for f in files) and "--again" not in sys.argv:
        # The maps are on disk. Make only the report. Use `--again` to generate them again.
        train, val = np.load(files[0]), np.load(files[1])
        train_p = pd.read_parquet(PROCESSED / "shaking_damage_train_params.parquet")
    else:
        inputs = generator_inputs()
        t0 = time.time()
        val, val_p = generate(SYN["n_val"], SYN["seed_val"], inputs)
        train, train_p = generate(SYN["n_train"], SYN["seed_train"], inputs)
        np.save(files[0], train)
        np.save(files[1], val)
        train_p.to_parquet(PROCESSED / "shaking_damage_train_params.parquet", index=False)
        val_p.to_parquet(PROCESSED / "shaking_damage_val_params.parquet", index=False)
        print(f"generated {len(train)} + {len(val)} maps in {(time.time() - t0) / 60:.1f} min", flush=True)
    if train.shape[0] != SYN["n_train"] or val.shape[0] != SYN["n_val"]:
        raise SystemExit("STOP: the shaking_damage map files do not have the specified number of maps")

    # Acceptance check. This is the only place in the training side that reads the real labels,
    # and only for a histogram. Nothing is fitted to them.
    wards = load_wards()
    real = pd.read_parquet(PROCESSED / "labels_test.parquet").set_index("ward_id")["y"].reindex(wards["ward_id"]).to_numpy()
    FIGURES.mkdir(parents=True, exist_ok=True)
    bins = np.linspace(0, 1, 26)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(train.ravel(), bins=bins, density=True, alpha=0.6, color="#4c72b0", label=f"shaking_damage y ({len(train):,} training maps)")
    ax.hist(real, bins=bins, density=True, histtype="step", color="black", linewidth=1.6, label=f"real y ({len(real)} wards)")
    ax.set_xlabel("y: share of buildings with damage grade 4 or 5 in a ward")
    ax.set_ylabel("density")
    ax.set_title("Synthetic damage fractions and real damage fractions (visual check only)")
    ax.legend()
    fig.savefig(FIGURES / "m05_histograms.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    for k, ax in enumerate(axes):
        wards.assign(y=train[k]).plot(column="y", ax=ax, cmap="magma_r", vmin=0, vmax=1, linewidth=0.05, edgecolor="grey",
                                      legend=(k == 2), legend_kwds={"label": "shaking_damage y", "shrink": 0.6})
        q = train_p.iloc[k]
        ax.set_title(f"training map {k}: mean y {train[k].mean():.2f}, bias {q['bias']:+.2f}\nresidual std "
                     f"{q['residual_std']:.2f}, length {q['residual_length_km']:.0f} km", fontsize=10)
        ax.set_axis_off()
    fig.savefig(FIGURES / "m05_example_maps.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    n = wards["n"].to_numpy()
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    stats = pd.DataFrame({
        "shaking_damage y (all training maps)": [train.mean(), train.std(), *np.quantile(train, q)],
        "real y (945 wards)": [real.mean(), real.std(), *np.quantile(real, q)],
    }, index=["mean", "std", "5%", "25%", "50%", "75%", "95%"]).round(3)
    map_mean = (train * n).sum(axis=1) / n.sum()
    lines = [
        "# Milestone 5: shaking_damage damage maps",
        "",
        f"- Training maps: {train.shape[0]:,} (seed {SYN['seed_train']}). Validation maps: {val.shape[0]} "
        f"(seed {SYN['seed_val']}). Each map has {train.shape[1]} wards.",
        "- Files: `data/processed/shaking_damage_train.npy`, `data/processed/shaking_damage_val.npy`, and the parameters of "
        "each map in `shaking_damage_train_params.parquet` and `shaking_damage_val_params.parquet`.",
        "- The generator uses no damage label. The real labels are only in the histogram below.",
        "",
        "## Acceptance check (visual only)",
        "",
        "- Histograms: `figures/m05_histograms.png`.",
        "- Three example maps: `figures/m05_example_maps.png`.",
        "",
        md_table(stats),
        "",
        f"Building-weighted mean y of a training map: 5% quantile {np.quantile(map_mean, 0.05):.3f}, median "
        f"{np.median(map_mean):.3f}, 95% quantile {np.quantile(map_mean, 0.95):.3f}. "
        f"The real building-weighted mean y is {(real * n).sum() / n.sum():.3f}.",
        "",
        "Result of the visual check: the shaking_damage maps contain the full range of y. The shaking_damage distribution has "
        "more wards near 0 and near 1 than the real distribution, and its median is higher. "
        "Nothing is fitted to the real labels. The numbers of the generator are the fixed numbers of README Section 5.",
    ]
    (RESULTS / "m05_synthetic.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    milestone_5()
