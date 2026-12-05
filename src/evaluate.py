"""Shared evaluation helpers."""

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from env import BUDGET, DISTRICTS, StudyArea
from features import md_table

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROCESSED = ROOT / CFG["paths"]["processed"]
RESULTS = ROOT / CFG["paths"]["results"]
FIGURES = ROOT / CFG["paths"]["figures"]
EV = CFG["evaluation"]
GRID = np.arange(0.0, BUDGET + 1.0)                 # hours 0 to 100
GORKHA = "GORKHA"
KRIGING = ["Kriging + Random", "Kriging + Min total variance", "Kriging + Max variance", "Kriging + Nearby clusters"]
CAMPAIGNS = [GORKHA] + KRIGING
_AREA = None


def get_area() -> StudyArea:
    global _AREA
    if _AREA is None:
        _AREA = StudyArea()
    return _AREA


def test_runs(area: StudyArea) -> list:
    """The 55 test runs: for each district, the headquarters ward and 4 reachable wards (fixed seed)."""
    rng = np.random.default_rng(CFG["seed"])
    runs = []
    for d in DISTRICTS:
        others = area.reachable_starts(d)
        extra = rng.choice(others, size=min(EV["starts_per_district"] - 1, len(others)), replace=False)
        for s in [area.hq[d]] + sorted(int(v) for v in extra):
            runs.append((d, int(s)))
    return runs


# ---------------------------------------------------------------------------
# Kriging campaigns
# ---------------------------------------------------------------------------

def _one_kriging_run(task: tuple) -> dict:
    from kriging import prior_variogram
    from planners import run_kriging_campaign
    name, run, district, start, y_all, map_id, keep_detail = task
    area = get_area()
    seed = np.random.SeedSequence([CFG["seed"], KRIGING.index(name), run, 0 if map_id is None else map_id + 1])
    out = run_kriging_campaign(area, district, start, y_all, name, prior_variogram(area), seed)
    out.update(run=run, map=map_id)
    if not keep_detail:
        out.pop("snapshots"), out.pop("route")
    return out


def kriging_campaigns(area: StudyArea, y_maps: list, keep_detail: bool) -> list:
    """Run the four kriging campaigns for each test run on each map of `y_maps` ((map id, y) pairs)."""
    from joblib import Parallel, delayed
    from kriging import prior_variogram
    prior_variogram(area)                                   # compute the prior one time, before the workers start
    runs = test_runs(area)
    tasks = [(name, k, d, s, y, map_id, keep_detail) for map_id, y in y_maps for name in KRIGING
             for k, (d, s) in enumerate(runs)]
    return Parallel(n_jobs=12, batch_size=4)(delayed(_one_kriging_run)(t) for t in tasks)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def curve_of(history: list) -> np.ndarray:
    """Map error E at each hour of GRID (step function of the history of one run)."""
    hours = np.array([h for h, _, _ in history])
    err = np.array([e for _, e, _ in history])
    return err[np.searchsorted(hours, GRID, side="right") - 1]


def hours_to(history: list, target: float) -> float:
    """Hours until the map error is at or below `target`. `inf` if the run does not get there."""
    for hours, err, _ in history:
        if err <= target + 1e-12:
            return hours
    return np.inf


def calibration(snapshots: list, y: np.ndarray) -> dict:
    """Counts for one run: unsurveyed wards with the true y in mean +/- 1.96 std, at the calibration hours.

    `snapshots` has (hours used, mean, std, surveyed) for each step of the run. The map in effect
    at an hour is the map after the last survey that was complete at that hour.
    """
    hours = np.array([s[0] for s in snapshots])
    out = {}
    for h in EV["calibration_hours"]:
        _, mean, std, surveyed = snapshots[np.searchsorted(hours, h, side="right") - 1]
        open_wards = ~surveyed
        inside = np.abs(y - mean)[open_wards] <= EV["calibration_z"] * std[open_wards]
        out[h] = (int(inside.sum()), int(open_wards.sum()))
    return out


def calibration_table(results: list, area: StudyArea, y_all: np.ndarray) -> pd.DataFrame:
    """Share of unsurveyed wards in the 95% interval for each campaign, all runs together."""
    rows = {}
    for name in CAMPAIGNS:
        counts = {h: [0, 0] for h in EV["calibration_hours"]}
        for r in results:
            if r["campaign"] != name:
                continue
            for h, (inside, total) in calibration(r["snapshots"], y_all[area.index[r["district"]]]).items():
                counts[h][0] += inside
                counts[h][1] += total
        if any(v[1] for v in counts.values()):
            rows[name] = {f"{h} h": f"{100 * v[0] / max(v[1], 1):.1f}%" for h, v in counts.items()}
    return pd.DataFrame(rows).T


def summary_table(results: list) -> pd.DataFrame:
    """One row for each campaign: mean results over the runs."""
    t = pd.DataFrame([{"campaign": r["campaign"], "run": r["run"], "reward": r["reward"], "e0": r["e0"],
                       "e100": r["history"][-1][1], "wards": r["wards_surveyed"], "travel": r["travel_hours"]}
                      for r in results])
    g = t.groupby("campaign", sort=False)
    out = pd.DataFrame({
        "runs": g.size(),
        "reward (mean)": g["reward"].mean().round(4),
        "reward (std of runs)": g["reward"].std().round(4),
        "E at 0 h": g["e0"].mean().round(4),
        "E at 100 h": g["e100"].mean().round(4),
        "wards surveyed": g["wards"].mean().round(1),
        "hours of travel": g["travel"].mean().round(1),
    })
    return out.reindex([c for c in CAMPAIGNS if c in out.index])


def plot_curves(results: list, file: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {GORKHA: "#d62728", KRIGING[0]: "#7f7f7f", KRIGING[1]: "#1f77b4", KRIGING[2]: "#2ca02c", KRIGING[3]: "#ff7f0e"}
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in CAMPAIGNS:
        curves = np.array([curve_of(r["history"]) for r in results if r["campaign"] == name])
        if len(curves):
            ax.plot(GRID, curves.mean(axis=0), color=colors[name], linewidth=2.4 if name == GORKHA else 1.6,
                    label=f"{name} ({len(curves)} runs)")
    ax.set_xlabel("team-hours")
    ax.set_ylabel("map error E (building-weighted mean absolute error)")
    ax.set_title(title)
    ax.set_xlim(0, BUDGET)
    ax.grid(alpha=0.3)
    ax.legend()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def milestone_7() -> None:
    from kriging import prior_variogram
    area = get_area()
    y_real = area.labels()
    t0 = time.time()
    results = kriging_campaigns(area, [(None, y_real)], keep_detail=True)
    with open(RESULTS / "runs_kriging_real.pkl", "wb") as f:
        pickle.dump(results, f)
    minutes = (time.time() - t0) / 60

    runs = test_runs(area)
    table = summary_table(results)
    plot_curves(results, FIGURES / "m07_kriging_curves.png",
                "Kriging campaigns on real labels: map error against team-hours (mean of the runs)")
    at = [0, 10, 25, 50, 75, 100]
    curve_rows = {name: np.array([curve_of(r["history"]) for r in results if r["campaign"] == name]).mean(axis=0)[at].round(4)
                  for name in KRIGING}
    curve_table = pd.DataFrame(curve_rows, index=[f"E at {h} h" for h in at]).T
    starts = pd.DataFrame([{"district": d, "start ward": area.wards.at[s, "osm_name"],
                            "headquarters": "yes" if s == area.hq[d] else ""} for d, s in runs])
    starts = starts.groupby("district", sort=False)["start ward"].agg(", ".join).to_frame()
    psill, rng_, nugget = prior_variogram(area)
    lines = [
        "# Milestone 7: campaign environment, kriging, kriging campaigns 2 to 5",
        "",
        f"- Test runs: {len(runs)} for each campaign (5 start wards for each district, fewer if the headquarters ward has a path to fewer than 4 wards). The first start ward of each "
        "district is the headquarters ward. The other 4 are wards that a team can reach from the headquarters ward, "
        f"chosen with the seed {CFG['seed']}.",
        f"- Budget {BUDGET:.0f} team-hours. The survey time of a ward comes from its buildings and its area. The travel "
        "cost is the travel time times the risk factor of the route. Real labels "
        "(a campaign sees a label only when its team visits the ward).",
        f"- Prior variogram (exponential, fitted with pykrige to the residuals y - f of the 500 shaking_damage validation maps, "
        f"ward pairs of the same district, 6 lag bins): partial sill {psill:.4f}, range {rng_:.1f} km, nugget {nugget:.4f}.",
        "- With one surveyed ward, pykrige cannot make its lag bins. The code then solves the same ordinary kriging "
        "equations directly.",
        f"- Run time: {minutes:.1f} min.",
        "",
        "## Rewards (mean of the runs; higher is better)",
        "",
        md_table(table),
        "",
        "## Map error E against team-hours (mean of the runs)",
        "",
        md_table(curve_table),
        "",
        "Figure: `figures/m07_kriging_curves.png`. Results of each run: `results/runs_kriging_real.pkl`.",
        "",
        "## Start wards",
        "",
        md_table(starts),
    ]
    (RESULTS / "m07_kriging.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# GORKHA campaign (TNP and learned router)
# ---------------------------------------------------------------------------

def gorkha_campaigns(area: StudyArea, y_maps: list, keep_detail: bool) -> list:
    """Run the GORKHA campaign for each test run on each map of `y_maps` ((map id, y) pairs)."""
    import torch
    import router
    import tnp
    model, policy = tnp.load_model(), router.load_policy()
    runs = test_runs(area)
    districts, starts = [d for d, _ in runs], np.array([s for _, s in runs])
    results = []
    for map_id, y in y_maps:
        with torch.no_grad():
            env, _, snaps = router.rollout(policy, model, area, districts, starts, np.tile(y, (len(runs), 1)),
                                           greedy=True, record=keep_detail)
        for i, (d, s) in enumerate(runs):
            k = len(area.index[d])
            r = {"campaign": GORKHA, "district": d, "start": s, "run": i, "map": map_id, "reward": float(env.ret[i]),
                 "e0": float(env.e0[i]), "history": env.history[i], "wards_surveyed": int(env.surveyed[i].sum()),
                 "travel_hours": float(env.travel_hours[i])}
            if keep_detail:
                r["route"] = env.routes()[i]
                # One snapshot for each step of this run. A later snapshot of a finished run is the same map.
                seen, own = set(), []
                for hours, mean, std, surveyed in snaps:
                    key = int(surveyed[i].sum())
                    if key not in seen:
                        seen.add(key)
                        own.append((float(hours[i]), mean[i, :k].copy(), std[i, :k].copy(), surveyed[i, :k].copy()))
                r["snapshots"] = own
            results.append(r)
    return results


def milestone_8() -> None:
    """Acceptance check of the TNP: shaking_damage validation NLL, and calibration on real labels at 0 and 50 hours."""
    import torch
    import tnp
    area = get_area()
    y_real = area.labels()
    model = tnp.load_model()
    ck = torch.load(tnp.CHECKPOINT, map_location="cpu")
    log = pd.read_csv(RESULTS / "m08_tnp_training.csv")
    with open(RESULTS / "runs_kriging_real.pkl", "rb") as f:
        random_runs = [r for r in pickle.load(f) if r["campaign"] == KRIGING[0]]

    # The surveyed set at 50 hours is the set of the Kriging + Random campaign of the same district and
    # start. A random choice does not depend on the estimator. This is not a new campaign.
    rows = []
    for h in (0, 50):
        tnp_in = kr_in = total = 0
        tnp_err, kr_err, surveyed_n = [], [], []
        for r in random_runs:
            idx = area.index[r["district"]]
            y = y_real[idx]
            hours = np.array([s[0] for s in r["snapshots"]])
            _, k_mean, k_std, surveyed = r["snapshots"][np.searchsorted(hours, h, side="right") - 1]
            mean, std = tnp.predict(model, area.x[idx][np.newaxis], (y * surveyed)[np.newaxis].astype("float32"),
                                    surveyed[np.newaxis], np.ones((1, len(idx)), dtype=bool))
            mean, std, open_wards = mean[0], std[0], ~surveyed
            tnp_in += int((np.abs(y - mean)[open_wards] <= EV["calibration_z"] * std[open_wards]).sum())
            kr_in += int((np.abs(y - k_mean)[open_wards] <= EV["calibration_z"] * k_std[open_wards]).sum())
            total += int(open_wards.sum())
            w = area.n[idx]
            tnp_err.append((w * np.abs(y - mean) * open_wards).sum() / w.sum())
            kr_err.append((w * np.abs(y - k_mean) * open_wards).sum() / w.sum())
            surveyed_n.append(int(surveyed.sum()))
        rows.append({"hours": h, "surveyed wards (mean)": round(float(np.mean(surveyed_n)), 1),
                     "TNP: y in the 95% interval": f"{100 * tnp_in / total:.1f}%",
                     "kriging: y in the 95% interval": f"{100 * kr_in / total:.1f}%",
                     "TNP: map error E": round(float(np.mean(tnp_err)), 4),
                     "kriging: map error E": round(float(np.mean(kr_err)), 4)})
    table = pd.DataFrame(rows).set_index("hours")
    lines = [
        "# Milestone 8: TNP",
        "",
        f"- Model: TNP-D, {sum(p.numel() for p in model.parameters()):,} parameters, ward vector x with {ck['x_dim']} "
        f"dimensions, {CFG['tnp']['layers']} layers, d = {CFG['tnp']['d_model']}.",
        f"- Training: {CFG['tnp']['steps']:,} steps, {CFG['tnp']['batch_tasks']} tasks for each step, only shaking_damage training maps.",
        f"- **Synthetic validation NLL: {ck['val_nll']:.4f}** (best checkpoint, step {ck['step']:,}; building-weighted "
        f"Gaussian NLL on the unsurveyed wards; {len(log)} evaluations, one each 500 steps on 5,500 fixed tasks).",
        f"- Validation NLL at the first evaluation: {log['val_nll'].iloc[0]:.4f}. At the last evaluation: {log['val_nll'].iloc[-1]:.4f}.",
        "",
        "## Calibration on real labels (all runs)",
        "",
        "The surveyed set at 50 hours is the set of the Kriging + Random campaign of the same district and start ward. "
        "The kriging columns are the kriging maps of those runs, for reference.",
        "",
        md_table(table),
        "",
        "A calibrated estimator has 95% of the wards in the 95% interval.",
    ]
    (RESULTS / "m08_tnp.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def reward_matrix(results: list, name: str) -> np.ndarray:
    """Reward of each (map, run) for one campaign, in a fixed sequence."""
    rows = sorted((r for r in results if r["campaign"] == name), key=lambda r: (-1 if r["map"] is None else r["map"], r["run"]))
    return np.array([r["reward"] for r in rows])


def milestone_9() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    area = get_area()
    y_real = area.labels()

    with open(RESULTS / "runs_kriging_real.pkl", "rb") as f:
        results = pickle.load(f)
    results = gorkha_campaigns(area, [(None, y_real)], keep_detail=True) + results
    with open(RESULTS / "runs_real.pkl", "wb") as f:
        pickle.dump(results, f)
    table = summary_table(results)

    # Hours to the error that Kriging + Random has at 100 hours, for the same district and start ward.
    target = {r["run"]: r["history"][-1][1] for r in results if r["campaign"] == KRIGING[0]}
    hours_rows = {}
    for name in CAMPAIGNS:
        h = np.array([hours_to(r["history"], target[r["run"]]) for r in results if r["campaign"] == name])
        reached = np.isfinite(h)
        hours_rows[name] = {"runs that get to the target": f"{int(reached.sum())} of {len(h)}",
                            "median hours": f"{np.median(h):.1f}" if np.median(h) <= BUDGET else "> 100",
                            "mean hours of the runs that get there": round(float(h[reached].mean()), 1) if reached.any() else "-"}
    hours_table = pd.DataFrame(hours_rows).T

    # Significance: Wilcoxon signed-rank test on the reward of the paired runs.
    g = reward_matrix(results, GORKHA)
    tests = {}
    for name in KRIGING:
        k = reward_matrix(results, name)
        stat, p = stats.wilcoxon(g, k)
        tests[name] = {"mean reward GORKHA": round(float(g.mean()), 4), "mean reward kriging": round(float(k.mean()), 4),
                       "mean difference": round(float((g - k).mean()), 4), "runs where GORKHA is better": f"{int((g > k).sum())} of {len(g)}",
                       "Wilcoxon statistic": round(float(stat), 1), "p-value (two sides)": f"{p:.2e}"}
    test_table = pd.DataFrame(tests).T
    cal_table = calibration_table(results, area, y_real)

    # The same five campaigns on shaking_damage validation maps.
    val_maps = np.load(PROCESSED / "shaking_damage_val.npy")[:EV["sim_to_real_maps"]].astype("float64")
    y_maps = [(m, val_maps[m]) for m in range(len(val_maps))]
    t0 = time.time()
    shaking_damage = gorkha_campaigns(area, y_maps, keep_detail=False) + kriging_campaigns(area, y_maps, keep_detail=False)
    with open(RESULTS / "runs_synthetic.pkl", "wb") as f:
        pickle.dump(shaking_damage, f)
    sim_minutes = (time.time() - t0) / 60
    sim = {}
    for name in CAMPAIGNS:
        real, syn = reward_matrix(results, name), reward_matrix(shaking_damage, name)
        sim[name] = {"reward on real labels (all runs)": round(float(real.mean()), 4),
                     f"reward on shaking_damage maps ({len(y_maps)} maps x the same runs)": round(float(syn.mean()), 4),
                     "difference (real - shaking_damage)": round(float(real.mean() - syn.mean()), 4),
                     "E at 100 h, real": round(float(np.mean([r["history"][-1][1] for r in results if r["campaign"] == name])), 4),
                     "E at 100 h, shaking_damage": round(float(np.mean([r["history"][-1][1] for r in shaking_damage if r["campaign"] == name])), 4)}
    sim_table = pd.DataFrame(sim).T

    # Training return curve of the router.
    log = pd.read_csv(RESULTS / "m09_router_training.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(log["epoch"], log["train_return"], color="#7f7f7f", label="training return (sampled actions)")
    ax.plot(log["epoch"], log["val_return"], color="#d62728", label="validation return (greedy actions)")
    ax.plot(log["epoch"], log["baseline_val_return"], color="#1f77b4", linestyle="--", label="baseline policy, validation return")
    ax.set_xlabel("epoch (50 batches of 64 episodes)")
    ax.set_ylabel("return (campaign reward)")
    ax.set_title("Router training on shaking_damage maps")
    ax.grid(alpha=0.3)
    ax.legend()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "m09_router_training.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    plot_curves(results, FIGURES / "m09_curves.png", "Real labels: map error against team-hours (mean of the runs)")

    at = [0, 10, 25, 50, 75, 100]
    curve_table = pd.DataFrame({name: np.array([curve_of(r["history"]) for r in results if r["campaign"] == name])
                                .mean(axis=0)[at].round(4) for name in CAMPAIGNS}, index=[f"E at {h} h" for h in at]).T
    best_kriging = max(KRIGING, key=lambda n: reward_matrix(results, n).mean())
    h1 = all(g.mean() > reward_matrix(results, n).mean() for n in KRIGING)
    e100 = {n: float(np.mean([r["history"][-1][1] for r in results if r["campaign"] == n])) for n in CAMPAIGNS}
    h2 = all(e100[GORKHA] < e100[n] for n in KRIGING)
    best = log.loc[log["val_return"].idxmax()]
    lines = [
        "# Milestone 9: learned router and the GORKHA campaign",
        "",
        "## Router training (shaking_damage maps only)",
        "",
        f"- {len(log)} epochs of {CFG['router']['batches_per_epoch']} batches with {CFG['router']['batch_episodes']} episodes. "
        f"REINFORCE with a greedy rollout baseline. The baseline policy changed {int(log['baseline_replaced'].sum())} times.",
        f"- Validation return (greedy, {CFG['router']['baseline_episodes']} episodes on shaking_damage validation maps): "
        f"{log['val_return'].iloc[0]:.4f} after epoch 1, best {best['val_return']:.4f} at epoch {int(best['epoch'])} (this checkpoint is in use).",
        "- Figure: `figures/m09_router_training.png`. Log: `results/m09_router_training.csv`.",
        "",
        "## Results on real labels (the same runs for each campaign)",
        "",
        md_table(table),
        "",
        "Map error E against team-hours (mean of the runs). Figure: `figures/m09_curves.png`.",
        "",
        md_table(curve_table),
        "",
        "The kriging campaigns compute E with the kriging map. GORKHA computes E with the TNP map.",
        "",
        "## Hypotheses",
        "",
        f"- **H1 (campaign reward higher than all four kriging campaigns): {'yes' if h1 else 'NO'}.** GORKHA has "
        f"{g.mean():.4f}. The best kriging campaign is {best_kriging} with {reward_matrix(results, best_kriging).mean():.4f}.",
        f"- **H2 (map error at 100 hours lower than kriging): {'yes' if h2 else 'NO'}.** GORKHA has {e100[GORKHA]:.4f}. "
        f"The kriging campaigns have {', '.join(f'{e100[n]:.4f}' for n in KRIGING)}.",
        "",
        "## Significance (Wilcoxon signed-rank test on the reward, paired runs)",
        "",
        md_table(test_table),
        "",
        "## Hours to the target error",
        "",
        "The target of a run is the error that Kriging + Random has at 100 hours for the same district and start ward.",
        "",
        md_table(hours_table),
        "",
        "## Calibration along each campaign (unsurveyed wards with the true y in mean +/- 1.96 std)",
        "",
        md_table(cal_table),
        "",
        "## Comparison of real labels and shaking_damage maps",
        "",
        f"The same five campaigns on the first {len(y_maps)} shaking_damage validation maps, with the same runs "
        f"(run time {sim_minutes:.0f} min).",
        "",
        md_table(sim_table),
    ]
    (RESULTS / "m09_gorkha.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "m7":
        milestone_7()
    elif step == "m9":
        milestone_9()
    else:
        raise SystemExit("usage: python src/evaluate.py m7|m9")
