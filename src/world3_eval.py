"""Evaluate the planner against pure greedy on validation or test campaigns.

    python src/world3_eval.py --set validation --policy PATH
    python src/world3_eval.py --set test --policy PATH --out results/test/run1
    python src/world3_eval.py --set test --policy PATH --rule tunedpure --out results/test/tuned
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
ROOT = SRC.parent
OUT = ROOT / "results" / "world3"
TERMS = ("integral", "d130", "d260", "unsafe")
TERM_TEXT = {"integral": "mean map error over the campaign", "d130": "error at hour 130", "d260": "error at hour 260",
             "unsafe": "unsafe houses in wards with no survey"}
BOOT_SEED = 20261204
BOOT_DRAWS = 10000


# ----------------------------------------------------------------------------------------------------------------------
# Statistics (no world is needed)


def t_quantile(df: int, p: float = 0.975) -> float:
    """The quantile p of the Student t distribution with df degrees of freedom. Numeric, with no scipy."""
    import numpy as np
    if df < 1:
        return float("nan")
    c = math.exp(math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0)) / math.sqrt(df * math.pi)

    def cdf(x: float) -> float:
        # Substitution t = tan(u) makes the range finite and the integrand smooth, also for df = 1.
        u = np.linspace(0.0, math.atan(x), 20001)
        f = c * (1.0 + np.tan(u) ** 2 / df) ** (-(df + 1) / 2.0) / np.cos(u) ** 2
        return 0.5 + float(np.sum((f[1:] + f[:-1]) * np.diff(u)) / 2.0)

    lo, hi = 0.0, 1.0
    while cdf(hi) < p:
        hi *= 2.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2.0


def paired(rule, planner) -> dict:
    """The paired comparison of two arms on the same campaigns. `rule` and `planner` hold one score for each
    campaign, in the same order. A lower score is better, so a difference below 0 is a gain of the planner."""
    import numpy as np
    r, p = np.asarray(rule, dtype="float64"), np.asarray(planner, dtype="float64")
    assert r.shape == p.shape and r.ndim == 1 and len(r) >= 1
    n = len(r)
    d = p - r
    mean_r, mean_p, mean_d = float(r.mean()), float(p.mean()), float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    t = t_quantile(n - 1) if n > 1 else float("nan")
    half = t * se if n > 1 else float("nan")
    pct = 100.0 / mean_r
    out = {"campaigns": n, "mean_rule": mean_r, "mean_planner": mean_p, "mean_difference": mean_d,
           "sd_difference": sd, "t_975": t, "interval_difference": [mean_d - half, mean_d + half],
           "percent": pct * mean_d, "interval_percent": [pct * (mean_d - half), pct * (mean_d + half)],
           "planner_wins": int((d < 0).sum()), "ties": int((d == 0).sum()), "rule_wins": int((d > 0).sum())}
    if n > 1:
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n, size=(BOOT_DRAWS, n))
        ratio = 100.0 * (p[idx].mean(axis=1) - r[idx].mean(axis=1)) / r[idx].mean(axis=1)
        out["bootstrap_percent"] = [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))]
    else:
        out["bootstrap_percent"] = [float("nan"), float("nan")]
    return out


def check_args(args) -> None:
    """The guard of the command line. It stops on a test run that the plan does not permit."""
    if args.set not in ("validation", "test"):
        raise SystemExit(f"STOP. the campaign set is validation or test, not {args.set!r}")
    if args.rule == "tunedpure":
        absent = [tuned_pure_path(k).as_posix() for k in args.teams if not tuned_pure_path(k).exists()]
        if absent:
            raise SystemExit(f"STOP. --rule tunedpure needs the files {absent}. Run src/world3_tune_pure.py tune first")
    if bool(args.policy) == bool(args.untrained):
        raise SystemExit("STOP. give --policy FILE or --untrained, and not both")
    if args.set == "test":
        if args.untrained or not args.policy:
            raise SystemExit("STOP. the test set runs one time, with the policy file best.pt. --untrained is not permitted")
        if args.theta_absent == "start":
            raise SystemExit("STOP. the test set needs the files of tuned constants. --theta-absent start is not permitted")
        if args.campaigns is not None and args.campaigns != 30:
            raise SystemExit("STOP. the test set has 30 campaigns. --campaigns is not permitted")
        if sorted(args.teams) != [5, 11]:
            raise SystemExit("STOP. the test set runs with 11 teams and with 5 teams")
        if args.rule == "tunedpure" and (not args.out or Path(args.out).resolve() == (OUT / "test").resolve()):
            raise SystemExit("STOP. a test run with --rule tunedpure needs its own --out folder, for example "
                             "results/world3/test/tuned")
        if result_files(args)[0].exists():
            raise SystemExit(f"STOP. {result_files(args)[0]} exists. The test command runs one time")


def tuned_pure_path(teams: int) -> Path:
    """The file of the tuned pure greedy rule (world3_tune_pure.tuned_file, with no import of the world)."""
    return OUT / f"tuned_pure_K{int(teams)}.json"


def result_files(args) -> tuple:
    if args.set == "test":
        folder, name = OUT / "test", "eval_test"
    else:
        tag = args.tag or ("untrained" if args.untrained else Path(args.policy).stem)
        tag = tag + "_tunedpure" if args.rule == "tunedpure" and not args.tag else tag
        folder, name = OUT / "eval", f"validation_{tag}"
    folder = Path(args.out) if args.out else folder
    return folder / f"{name}.json", folder / f"{name}.md"


def parse(argv) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Planner against the rule (pure greedy by default), paired, third world")
    ap.add_argument("--set", default="validation")
    ap.add_argument("--policy", default="")
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--campaigns", type=int, default=None)
    ap.add_argument("--teams", default="11,5")
    ap.add_argument("--rule-s", action="store_true")
    ap.add_argument("--rule", default="pure", choices=("pure", "tuned", "tunedpure"))
    ap.add_argument("--theta-absent", default=None, choices=("stop", "start"))
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    args.teams = [int(k) for k in str(args.teams).split(",") if k]
    return args


# ----------------------------------------------------------------------------------------------------------------------
# Campaigns


def deep_imports() -> dict:
    """Import each module that the evaluation uses. The import test of the gate calls it (gate line G6)."""
    import world3_sim as SIM
    import world3_data as D3
    import world3_heli as H3
    import world3_loop as L3
    import world3_planner as WP
    import world3_rule as R3
    import world3_score as SC
    import world3_setup as W3
    return {"SIM": SIM, "D3": D3, "H3": H3, "L3": L3, "WP": WP, "R3": R3, "SC": SC, "W3": W3}


def campaign_pairs(M: dict, P, name: str, count: int) -> list:
    """The pairs (map, road state) of a campaign set."""
    method = M["W3"].load_method()
    if name == "validation":
        v = method["validation"]
        count = int(v["val_campaigns"]) if count is None else int(count)
        if not 1 <= count <= int(v["val_campaigns"]):
            raise SystemExit(f"STOP. the validation set has 1 to {v['val_campaigns']} campaigns, not {count}")
        pairs = [(int(m), int(k)) for m, k in P.val_pairs(count)]
        assert pairs[0][0] == int(v["val_first_map"]) and all(int(v["val_road_states"][0]) <= k <= int(v["val_road_states"][1])
                                                              for _, k in pairs)
        return pairs
    t = method["test"]
    pairs = [(int(m), int(k)) for m, k in P.test_pairs(int(t["campaigns"]))]
    assert pairs[0] == (int(t["first_map"]), 0) and len(pairs) == int(t["campaigns"])
    return pairs


def make_batch(M: dict, world, name: str, pairs: list, teams: int) -> tuple:
    """The campaigns `pairs` of a set with their Info. Returns (env, info)."""
    import numpy as np
    SIM, D3, W3 = M["SIM"], M["D3"], M["W3"]
    kind = "test" if name == "test" else "train"
    env = SIM.make_env(world, pairs, teams=int(teams), kind=kind)       # guard_pairs runs inside
    maps = [m for m, _ in pairs]
    y = np.asarray(W3.val_maps(world.area)[maps], dtype="float64")
    if name == "validation":
        info = D3.info_for(world.area, pairs, y)
    else:
        first_map = int(W3.load_method()["test"]["first_map"])
        first_row = int(W3.load_method()["test"]["first_unsafe_row"])
        rows = [first_row + (m - first_map) for m in maps]
        info = D3.make_info(world.area, y, rows, [D3.phone_seed(m) for m in maps], [D3.sample_seed(m) for m in maps],
                            kind="test")
    return env, info


LEG_KEYS = ("k", "ward", "x", "hour", "end", "board", "land", "a_pt", "b_pt", "aborted", "dropped", "stop_hour", "why")


def curve_with_trace(SC, wobj, env, info, store):
    """SC.curve, and the estimates (mean, std) of each survey end that the curve reads.

    The function records the results of SC.estimate during the curve call. So the trace costs no new pass of the
    map model, and it holds exactly the estimates of the score. Returns (curve, list of (rows, mean, std))."""
    import numpy as np
    rec = []
    orig = SC.estimate

    def recorder(world_, info_, known, rows=None, store=None):
        res = orig(world_, info_, known, rows, store)
        r = np.arange(len(known)) if rows is None else np.asarray(rows, dtype="int64").reshape(-1)
        rec.append((r.copy(), np.asarray(res[0], dtype="float64").copy(), np.asarray(res[1], dtype="float64").copy()))
        return res

    SC.estimate = recorder
    try:
        c = SC.curve(wobj, env, info, store)
    finally:
        SC.estimate = orig
    assert len(rec) == c["em"].shape[1], "the trace does not have one estimate for each survey end"
    return c, rec


def trace_of(world, env, info, c, rec, i: int) -> dict:
    """The arrays of campaign i of a batch, for any curve after the run.

    Survey ends. t (n + 2) the hours 0, each distinct survey end, 280. em, emv and charge (n + 1) the score sums
    at each of those hours. mae and mae_n (n + 1) the house-weighted and the plain mean absolute error of the
    map mean. surveyed (n + 1) the count of surveyed wards. mean and std (n + 1, N) float16, the map estimate.
    Wards. y, y_obs, s_true, s_obs, v, sample, done_at (N). Legs. one row for each booked leg (LEG_KEYS).
    Roads. truth and report (S,) packed bits of the blocked sections."""
    import numpy as np
    n_i = int(c["n"][i])
    N = env.y.shape[1]
    mean = np.full((n_i + 1, N), np.nan)
    std = np.full((n_i + 1, N), np.nan)
    for j, (rows, m, s) in enumerate(rec[:n_i + 1]):
        hit = np.nonzero(rows == i)[0]
        assert len(hit) == 1, "campaign i has no estimate at one of its survey ends"
        mean[j], std[j] = m[hit[0]], s[hit[0]]
    y = np.asarray(env.y[i], dtype="float64")
    houses = np.asarray(world.area.n, dtype="float64")
    done = np.asarray(env.done_at[i], dtype="float64")
    t = c["t"][i, :n_i + 2].copy()
    legs = []
    for leg in env.decided[i]:
        stop = leg.stop
        legs.append([int(leg.k), int(leg.ward), int(leg.x), float(leg.hour), float(leg.end), float(leg.board),
                     float(leg.land), int(leg.a_pt), int(leg.b_pt), int(bool(leg.aborted)), int(bool(leg.dropped)),
                     float(stop[0]) if stop else np.nan, int(leg.why)])
    return {"t": t, "em": c["em"][i, :n_i + 1].copy(), "emv": c["emv"][i, :n_i + 1].copy(),
            "charge": c["charge"][i, :n_i + 1].copy(),
            "mae": (np.abs(mean - y) * houses).sum(axis=1) / houses.sum(),
            "mae_n": np.abs(mean - y).mean(axis=1),
            "surveyed": np.array([(done <= h + 1e-9).sum() for h in t[:n_i + 1]], dtype="int64"),
            "mean": mean.astype("float16"), "std": std.astype("float16"),
            "y": y, "y_obs": np.asarray(info.y_obs[i], dtype="float64"),
            "s_true": np.asarray(info.s_true[i], dtype="float64"), "s_obs": np.asarray(info.s_obs[i], dtype="float64"),
            "v": np.asarray(info.v, dtype="float64").reshape(-1, N)[min(i, np.asarray(info.v).reshape(-1, N).shape[0] - 1)],
            "sample": np.asarray(info.sample, dtype="int64").reshape(-1, N)[min(i, np.asarray(info.sample).reshape(-1, N).shape[0] - 1)],
            "done_at": done,
            "survey_hours": np.asarray(env.survey, dtype="float64").reshape(-1, N)[min(i, np.asarray(env.survey).reshape(-1, N).shape[0] - 1)],
            "legs": np.array(legs, dtype="float64").reshape(-1, len(LEG_KEYS)),
            "truth": np.packbits(np.asarray(env._truth[i], dtype=bool)),
            "report": np.packbits(np.asarray(env.road_report[i], dtype=bool))}


def save_traces(path: Path, world, traces: list) -> None:
    """One compressed file for one arm. Keys c<index>_<name>, plus the arrays that all campaigns share."""
    import numpy as np
    import world3_setup as W3
    data = {"houses": np.asarray(world.area.n, dtype="float64"),
            "deadlines": np.asarray(list(W3.DEADLINES), dtype="float64"), "clock": np.float64(W3.CLOCK),
            "leg_keys": np.array(LEG_KEYS), "campaign_keys": np.array([[r["map"], r["road_state"], r["teams"]] for r, _ in traces])}
    for idx, (_, tr) in enumerate(traces):
        for key, val in tr.items():
            data[f"c{idx}_{key}"] = val
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def run_arm(M: dict, world, wobj, policy, name: str, pairs: list, teams: int, batch: int, log=print, label: str = "",
            traces: list = None) -> list:
    """One arm on the campaigns `pairs`. Returns one record for each campaign.

    With a list `traces`, the function appends (record, trace) for each campaign (function trace_of)."""
    import numpy as np
    L3, SC, H3 = M["L3"], M["SC"], M["H3"]
    rows = []
    for a in range(0, len(pairs), batch):
        chunk = pairs[a:a + batch]
        t0 = time.perf_counter()
        env, info = make_batch(M, world, name, chunk, teams)
        out = L3.run(wobj, env, policy, info, greedy=True)
        if traces is None:
            c = SC.curve(wobj, env, info, out["store"])
        else:
            c, rec = curve_with_trace(SC, wobj, env, info, out["store"])
        sc = SC.score(wobj, env, info, curve_=c)
        faults = H3.audit(env.fleet, env.queue, env.T, budget=50.0)
        for i, (m, k) in enumerate(chunk):
            rep = env.report_of(i)
            fin = np.isfinite(env.done_at[i]) & (env.done_at[i] <= env.T + 1e-9)
            rows.append({"map": int(m), "road_state": int(k), "teams": int(teams),
                         "S": float(sc["S"][i]), **{key: float(sc[key][i]) for key in TERMS},
                         "decisions": int(out["decisions"][i]), "surveys": int(fin.sum()),
                         "flights": int(out["flights"][i]),
                         "flight_hours": float(env.heli.hh_start[i] - env.heli.hh_left[i]),
                         "missed_blocks": int(rep.get("missed", 0)), "cancelled_flights": int(rep.get("cancels", 0)),
                         "teams_ended": int(rep.get("teams_ended", 0)),
                         "last_survey_end": float(env.done_at[i][fin].max()) if fin.any() else 0.0,
                         "causes": {key: int(v[i]) for key, v in out["causes"].items() if int(v[i])},
                         "audit_faults": len(faults)})
            if traces is not None:
                traces.append((rows[-1], trace_of(wobj, env, info, c, rec, i)))
        log(f"  {label} {teams} teams. campaigns {a + 1} to {a + len(chunk)} of {len(pairs)}. "
            f"{time.perf_counter() - t0:.1f} s, audit faults {len(faults)}", flush=True)
        del env, info, out, c
    return rows


def mean_of(rows: list, key: str) -> float:
    return float(sum(r[key] for r in rows) / len(rows))


def compare(rule_rows: list, planner_rows: list) -> dict:
    """The paired values of two arms. The rows must hold the same campaigns in the same order."""
    assert [(r["map"], r["road_state"], r["teams"]) for r in rule_rows] == \
           [(r["map"], r["road_state"], r["teams"]) for r in planner_rows], "the two arms do not hold the same campaigns"
    out = paired([r["S"] for r in rule_rows], [r["S"] for r in planner_rows])
    out["terms"] = {key: {"rule": mean_of(rule_rows, key), "planner": mean_of(planner_rows, key)} for key in TERMS}
    for key in ("surveys", "flights", "flight_hours", "missed_blocks"):
        out[key] = {"rule": mean_of(rule_rows, key), "planner": mean_of(planner_rows, key)}
    return out


def text_of(record: dict) -> str:
    """The markdown text of a result."""
    rule_name = {"tuned": "tuned rule", "tunedpure": "tuned pure greedy rule"}.get(record.get("rule"), "pure greedy rule")
    L = [f"# Third world. Planner against the {rule_name}, {record['set']} set", ""]
    L.append(f"Written by `src/world3_eval.py` on {record['written_utc']} UTC, host `{record['host']}`, device `{record['device']}`.")
    L.append("")
    L.append(f"Planner. {record['planner']}. Campaigns for each team count. {record['campaigns']}. A lower score is better. "
             "A difference below 0 is a gain of the planner.")
    L.append("")
    for key, c in record["comparison"].items():
        lo, hi = c["interval_percent"]
        blo, bhi = c["bootstrap_percent"]
        L.append(f"## {key}")
        L.append("")
        L.append(f"- Mean score. {rule_name.capitalize()} {c['mean_rule']:.1f}. Planner {c['mean_planner']:.1f}."
                 + (f" Rule S {record['rule_s_mean'][key]:.1f}." if record.get("rule_s_mean", {}).get(key) is not None else ""))
        L.append(f"- Difference. {c['percent']:+.3f} percent of the rule mean. Paired 95 percent interval {lo:+.3f} to {hi:+.3f} "
                 f"percent (Student t, {c['campaigns']} campaigns). Bootstrap of the ratio of the means {blo:+.3f} to {bhi:+.3f} percent.")
        L.append(f"- Campaigns that the planner wins. {c['planner_wins']} of {c['campaigns']}. Ties {c['ties']}. "
                 f"The rule wins {c['rule_wins']}.")
        for term in TERMS:
            t = c["terms"][term]
            L.append(f"- Term {term} ({TERM_TEXT[term]}). Rule {t['rule']:.1f}. Planner {t['planner']:.1f}.")
        L.append(f"- Surveys for each campaign. Rule {c['surveys']['rule']:.1f}. Planner {c['surveys']['planner']:.1f}. "
                 f"Flight hours. Rule {c['flight_hours']['rule']:.1f}. Planner {c['flight_hours']['planner']:.1f}.")
        L.append("")
    L.append(f"Audit faults of the helicopter queue in all campaigns. {record['audit_faults']}.")
    L.append("")
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------------------------------
# Selftest


def selftest() -> int:
    """The statistics against hand values, and the guard of the test set. No world is loaded."""
    import numpy as np
    res = []

    def check(name, ok, text=""):
        res.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {text}", flush=True)

    known = {1: 12.7062047, 2: 4.3026527, 5: 2.5705818, 29: 2.0452296, 35: 2.0301079, 59: 2.0009954}
    gaps = {df: abs(t_quantile(df) - v) for df, v in known.items()}
    check("E1 the t quantile equals the table values for 1, 2, 5, 29, 35 and 59 degrees of freedom",
          max(gaps.values()) < 1e-4, f"largest gap {max(gaps.values()):.1e}")
    r, p = [100.0, 200.0, 300.0, 400.0], [90.0, 210.0, 280.0, 380.0]
    c = paired(r, p)
    d = np.array([-10.0, 10.0, -20.0, -20.0])
    half = 3.1824463 * d.std(ddof=1) / 2.0
    check("E2 the paired values equal a hand computation (4 campaigns)",
          abs(c["mean_difference"] + 10.0) < 1e-12 and abs(c["percent"] + 4.0) < 1e-12
          and abs(c["interval_difference"][0] - (-10.0 - half)) < 1e-3 and abs(c["interval_difference"][1] - (-10.0 + half)) < 1e-3
          and abs(c["interval_percent"][0] - 100.0 * (-10.0 - half) / 250.0) < 1e-3
          and (c["planner_wins"], c["ties"], c["rule_wins"]) == (3, 0, 1),
          f"difference {c['mean_difference']:.3f}, interval {c['interval_difference'][0]:.3f} to {c['interval_difference'][1]:.3f}")
    same = paired(r, r)
    check("E3 equal arms give the difference 0, an interval of 0 and only ties",
          same["mean_difference"] == 0.0 and same["interval_percent"] == [0.0, 0.0] and same["ties"] == 4
          and same["bootstrap_percent"] == [0.0, 0.0])
    rng = np.random.default_rng(1)
    hit = 0
    for _ in range(400):
        x = rng.normal(1000.0, 100.0, 30)
        y = x + rng.normal(-5.0, 20.0, 30)
        lo, hi = paired(x, y)["interval_difference"]
        hit += lo <= -5.0 <= hi
    check("E4 the 95 percent interval holds the true difference in 91 to 99 percent of 400 simulated sets", 364 <= hit <= 396,
          f"{hit} of 400")
    b = paired(np.linspace(900, 1100, 30), np.linspace(900, 1100, 30) * 0.98)
    check("E5 a planner that is 2 percent lower in each campaign gives -2 percent in both intervals",
          abs(b["percent"] + 2.0) < 1e-9 and all(abs(v + 2.0) < 1e-9 for v in b["bootstrap_percent"])
          and b["interval_percent"][0] < -2.0 < b["interval_percent"][1] and b["planner_wins"] == 30)
    one = paired([5.0], [4.0])
    check("E6 one campaign gives the difference and no interval",
          one["mean_difference"] == -1.0 and math.isnan(one["interval_difference"][0]))

    def stops(argv):
        try:
            check_args(parse(argv))
        except SystemExit as e:
            return str(e).startswith("STOP")
        return False

    check("E7 the test set stops with the untrained planner", stops(["--set", "test", "--untrained"]))
    check("E7 the test set stops with no policy file", stops(["--set", "test"]))
    check("E7 the test set stops with the start constants of the rule",
          stops(["--set", "test", "--policy", "x.pt", "--theta-absent", "start"]))
    check("E7 the test set stops with another count of campaigns", stops(["--set", "test", "--policy", "x.pt", "--campaigns", "2"]))
    check("E7 the test set stops with one team count", stops(["--set", "test", "--policy", "x.pt", "--teams", "11"]))
    check("E7 another set name stops", stops(["--set", "tune", "--untrained"]))
    check("E7 a policy file and --untrained together stop", stops(["--set", "validation", "--policy", "x.pt", "--untrained"]))
    check("E7 a validation run with the untrained planner passes the guard", not stops(["--set", "validation", "--untrained"]))
    try:
        compare([{"map": 300, "road_state": 90, "teams": 11, "S": 1.0}], [{"map": 301, "road_state": 91, "teams": 11, "S": 1.0}])
        ok = False
    except AssertionError:
        ok = True
    check("E8 two arms with other campaigns stop the comparison", ok)
    src = Path(__file__).read_text(encoding="utf-8")
    check("E9 this file sets the test campaign set only after the guard, in one place", src.count("CAMPAIGN_SET" + '["name"] = ') == 1)
    print(f"{sum(res)} of {len(res)} checks pass")
    print("RESULT ALL PASS" if all(res) else "RESULT FAIL")
    return 0 if all(res) else 1


# ----------------------------------------------------------------------------------------------------------------------
# Main


def main(argv=None) -> int:
    args = parse(sys.argv[1:] if argv is None else argv)
    if args.selftest:
        return selftest()
    check_args(args)
    import world3_setup as W3
    W3.thread_env(["x", "--threads", str(args.threads)])
    import world3_sim as SIM                                  # the first import of the world. It runs the prelude
    P, multi, world = SIM.start(threads=args.threads)
    import numpy as np
    M = deep_imports()
    R3, WP = M["R3"], M["WP"]
    W3.check_process(world)
    if args.set == "test":
        P.CAMPAIGN_SET["name"] = "test"                       # the one place that opens the test campaigns
    pairs = campaign_pairs(M, P, args.set, args.campaigns)
    pw = WP.make_world(world, "tuned" if args.rule == "tuned" else None, if_absent=args.theta_absent)
    knobs = {}
    if args.rule == "tunedpure":                              # the rule arm only. The planner world stays pure
        import world3_tune_pure as TPR
        knobs = {k: TPR.load_knobs(k, OUT) for k in args.teams}
    if args.untrained:
        policy, planner_text, policy_info = WP.make_policy(pw), "the untrained planner (zero corrections)", {}
    else:
        path = Path(args.policy)
        policy, ck = WP.load(path, pw)
        policy_info = {"file": path.as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "update": ck.get("update")}
        planner_text = f"`{path.as_posix()}` (update {ck.get('update')}), greedy"
    with_s = args.rule_s or args.set == "test"
    json_file, md_file = result_files(args)
    print(f"world3_eval. set {args.set}, {len(pairs)} campaigns, teams {args.teams}, device {world.device}, "
          f"planner {planner_text}, rule arm: the "
          f"{ {'tuned': 'tuned rule', 'tunedpure': 'tuned pure greedy rule'}.get(args.rule, 'pure greedy rule')}", flush=True)
    t0 = time.time()
    arms, comparison, rule_s_mean = {}, {}, {}
    trace_files = {}

    def traced(arm: str, teams: int, wobj, pol, label: str) -> list:
        tr = []
        rows = run_arm(M, world, wobj, pol, args.set, pairs, teams, args.batch, label=label, traces=tr)
        path = json_file.with_name(f"{json_file.stem}_trace_{arm}_{teams}.npz")
        save_traces(path, world, tr)
        trace_files[f"{arm} {teams}"] = path.as_posix()
        return rows

    for teams in args.teams:
        if args.rule == "tunedpure":
            rule, rule_pol = TPR.make_rule(knobs[teams], world)
        else:
            rule, rule_pol = R3.RuleWorld(pw.thetas[teams], like=world), WP.rule_policy(pw, teams)
        arms[("rule", teams)] = traced("rule", teams, rule, rule_pol, "rule   ")
        arms[("planner", teams)] = traced("planner", teams, pw, policy, "planner")
        if with_s:
            rule0 = R3.RuleWorld(None, like=world)
            assert rule0.is_rule_s()
            arms[("rule_s", teams)] = traced("rule_s", teams, rule0, R3.make_policy(rule0), "rule S ")
        key = f"{teams} teams"
        comparison[key] = compare(arms[("rule", teams)], arms[("planner", teams)])
        rule_s_mean[key] = mean_of(arms[("rule_s", teams)], "S") if with_s else None
        c = comparison[key]
        print(f"{key}. rule {c['mean_rule']:.1f}, planner {c['mean_planner']:.1f}, difference {c['percent']:+.3f} percent "
              f"({c['interval_percent'][0]:+.3f} to {c['interval_percent'][1]:+.3f}), planner wins {c['planner_wins']} of "
              f"{c['campaigns']}", flush=True)
    if len(args.teams) > 1:
        both_r = [r for teams in args.teams for r in arms[("rule", teams)]]
        both_p = [r for teams in args.teams for r in arms[("planner", teams)]]
        comparison["both team counts"] = compare(both_r, both_p)
        rule_s_mean["both team counts"] = (mean_of([r for teams in args.teams for r in arms[("rule_s", teams)]], "S")
                                           if with_s else None)
    faults = int(sum(r["audit_faults"] for rows in arms.values() for r in rows))
    import datetime
    import world3_gate
    record = {"set": args.set, "campaigns": len(pairs), "pairs": pairs, "teams": args.teams, "planner": planner_text,
              "policy": policy_info, "untrained": bool(args.untrained),
              "rule": args.rule, "thetas": {str(k): v for k, v in pw.thetas.items()},
              "tuned_files": ({str(k): R3.theta_file(k).exists() for k in pw.thetas} if args.rule == "tuned" else None),
              "rule_name": {"tuned": "tuned rule", "tunedpure": "tuned pure greedy rule"}.get(args.rule, "pure greedy rule"),
              "rule_knobs": ({str(k): v for k, v in knobs.items()} if knobs else None),
              "rule_knob_files": ({str(k): tuned_pure_path(k).as_posix() for k in knobs} if knobs else None),
              "comparison": comparison, "rule_s_mean": rule_s_mean, "audit_faults": faults,
              "trace_files": trace_files,
              "arms": {f"{name} {teams}": rows for (name, teams), rows in arms.items()},
              "host": platform.node(), "device": str(world.device), "threads": args.threads, "batch": args.batch,
              "code_digest": world3_gate.code_digest(), "seconds": time.time() - t0,
              "written_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
              "loaded_v2_world_modules": [n for n in world3_gate.BANNED if n in sys.modules]}
    json_file.parent.mkdir(parents=True, exist_ok=True)
    json_file.write_text(json.dumps(record, indent=1), encoding="utf-8")
    md_file.write_text(text_of(record), encoding="utf-8")
    print(f"written {json_file} and {md_file}. {record['seconds']:.0f} s")
    bad = faults or record["loaded_v2_world_modules"]
    print("RESULT DONE" if not bad else f"RESULT FAULT. audit faults {faults}, modules {record['loaded_v2_world_modules']}")
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
