"""Coordinate search helpers for the greedy rule."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
ARGV = list(sys.argv)                                      # world3_setup removes the command line


def _early(name: str, default: str) -> str:
    for i, word in enumerate(ARGV):
        if word == name and i + 1 < len(ARGV):
            return ARGV[i + 1]
        if word.startswith(name + "="):
            return word.partition("=")[2]
    return default


if _early("--device", os.environ.get("W3_TUNE_DEVICE", "cpu")) == "gpu":
    os.environ["GORKHA_W3_GPU"] = "1"
    os.environ["W3_TUNE_DEVICE"] = "gpu"                   # a worker process reads it

import world3_setup as W3  # noqa: E402

W3.thread_env(ARGV, default=2)                             # before the first import of numpy

import numpy as np  # noqa: E402

GRID = {"u": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0], "d": [0.0, 0.5, 1.0, 1.5, 2.0], "t": [0.0, 1.0],
        "p": [0.0, 0.5, 1.0, 2.0], "q": [0.0, 0.5, 1.0], "level": [0.0, 1.0], "stay_bias": [0.25, 0.5, 0.75, 1.0, 1.5],
        "fsave": [None, 0.0, 1.0, 2.0, 5.0, 8.0], "crisk": [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]}
ORDER = ("u", "d", "t", "p", "q", "level", "stay_bias", "fsave", "crisk")
NAMES = ("t", "d", "u", "p", "q", "level", "stay_bias", "fsave", "crisk")
TERMS = ("integral", "d130", "d260", "unsafe")
WIN_SHARE = 7.0 / 12.0                                     # 21 of 36 campaigns
WIDE = {"u": [4.0, 5.0], "d": [3.0], "t": [0.5], "p": [3.0], "q": [2.0],
        "stay_bias": [0.0, 2.0], "fsave": [0.5, 12.0, 1000.0], "crisk": [0.25, 16.0]}
MIDDLE = ("u", "d", "p", "stay_bias")                   # constants with a candidate between two grid values
PAIRS = (("u", "d"), ("u", "p"), ("fsave", "crisk"))
PRICES = (0.5, 1.0, 2.0)
RANDOM_COUNT, RANDOM_SEED = 6, 20261125
_W: dict = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt(v) -> str:
    return "none" if v is None else f"{float(v):g}"


def key_of(theta: dict, variant: dict = None) -> str:
    """The text key of a set of constants, with the values of a code variant."""
    words = [f"{name}={fmt(theta[name])}" for name in NAMES]
    words += [f"{name}={float(v):g}" for name, v in sorted((variant or {}).items())]
    return " ".join(words)


def val_pairs(count: int = 36) -> list:
    """The tuning campaigns. The maps 300 to 335 with the road states 90 to 95 (orders fix 5)."""
    P = W3.planner()
    pairs = [(int(m), int(k)) for m, k in P.val_pairs(int(count))]
    lo, hi = (int(v) for v in W3.load_method()["tuned_rule"]["tuning_maps"])
    if any(not lo <= m <= hi for m, _ in pairs):
        raise SystemExit(f"STOP. the tuning reads only the maps {lo} to {hi}")
    P.guard_pairs(pairs, "train")
    return pairs


def make_rule(theta: dict, world, variant: dict = None):
    """The rule object for the constants `theta`. `variant` selects a code variant of the red team pass.

    variant {"cprice": c} adds c hours to each flight for each flight hour of its job, in the quote that the
    rule reads. The permitted options and the booked hours do not change."""
    import heli
    import world3_rule as R3
    if not variant:
        return R3.RuleWorld(theta, like=world)
    if "cls" not in _W:
        class RedWorld(R3.RuleWorld):
            variant = {}

            def rule_quote(self, env, Q: dict) -> dict:
                out = super().rule_quote(env, Q)
                c = float(self.variant.get("cprice", 0.0))
                if c <= 0.0:
                    return out
                out = dict(out)
                w = np.array(out["W"], dtype="float64")
                w[:, 1] = w[:, 1] + c * np.asarray(Q["hh"], dtype="float64")[:, 1]
                out["W"] = w
                fs = self.new["fsave"]
                ms = np.asarray(env.min_saving, dtype="float64") if fs is None else np.full(len(w), float(fs))
                out["best_flight"], out["std"] = heli.standard_transport(out, ms, float(env.fleet.tol))
                return out
        _W["cls"] = RedWorld
    bad = sorted(set(variant) - {"cprice"})
    if bad:
        raise SystemExit(f"STOP. the code variants of the red team pass are cprice, not {bad}")
    rule = _W["cls"](theta, like=world)
    rule.variant = {key: float(v) for key, v in variant.items()}
    return rule


def evaluate(world, teams: int, theta: dict, pairs: list, wards=None, variant: dict = None) -> dict:
    """Run the campaigns `pairs` as one batch with the rule `theta` and score them.

    Returns S and the four score terms (B,), plus decisions, flights, surveys, missed blocks, flown hours (B,)
    and the seconds of each part."""
    import world3_sim as SIM
    import world3_data as D3
    import world3_loop as L3
    import world3_rule as R3
    import world3_score as SC
    t0 = time.perf_counter()
    rule = make_rule(theta, world, variant)
    policy = R3.make_policy(rule)
    env = SIM.make_env(rule, pairs, teams=int(teams))
    info = D3.info_for(rule.area, pairs, env.y, wards)
    t1 = time.perf_counter()
    out = L3.run(rule, env, policy, info, greedy=True)
    t2 = time.perf_counter()
    c = SC.curve(rule, env, info, out["store"])
    res = SC.score(rule, env, info, out["store"], curve_=c)
    t3 = time.perf_counter()
    return {"S": np.asarray(res["S"], dtype="float64"), **{t: np.asarray(res[t], dtype="float64") for t in TERMS},
            "decisions": np.asarray(out["decisions"]), "flights": np.asarray(out["flights"]),
            "surveys": (env.done_at <= env.T + 1e-9).sum(axis=1), "missed": env.count["missed"].copy(),
            "cancels": env.count["cancels"].copy(), "flown": np.asarray(env.queue.spent(), dtype="float64"),
            "wait_ends": int(out["causes"]["end of a wait"].sum()), "seconds": t3 - t0, "setup_seconds": t1 - t0,
            "loop_seconds": t2 - t1, "score_seconds": t3 - t2,
            "timing": {key: float(v) for key, v in out["timing"].items()}, "steps": int(out["steps"])}


# ----------------------------------------------------------------------------------------------------------------------
# Worker processes


def _init(threads: int, count: int) -> None:
    import world3_sim as SIM
    import world3_data as D3
    _, _, world = SIM.start(threads=int(threads))
    W3.check_process(world)
    _W.update(world=world, wards=D3.load_wards(world.area), pairs=val_pairs(count))


def _eval(teams: int, theta: dict, variant) -> dict:
    res = evaluate(_W["world"], teams, theta, _W["pairs"], _W["wards"], variant)
    return {key: (v.tolist() if isinstance(v, np.ndarray) else v) for key, v in res.items()}


class Runner:
    """The evaluations of one team count. A file of json lines keeps each result. submit() starts an evaluation
    in a worker process. scores() waits for it and returns the scores (B,)."""

    def __init__(self, teams: int, workers: int, threads: int, out_dir: Path, count: int = 36, suffix: str = ""):
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        self.teams, self.count = int(teams), int(count)
        self.maps = [m for m, _ in val_pairs(count)]
        self.path = Path(out_dir) / f"tune_evals_K{teams}{suffix}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows, self.fut, self.runs, self.hits, self.t0 = {}, {}, 0, 0, time.perf_counter()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue                               # a partial last line of a stopped run
                if row.get("teams") == self.teams and row.get("maps") == self.maps:
                    self.rows[row["key"]] = row
        self.pool = ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn"), initializer=_init,
                                        initargs=(int(threads), int(count)))

    def submit(self, theta: dict, variant: dict = None) -> None:
        key = key_of(theta, variant)
        if key not in self.rows and key not in self.fut:
            self.fut[key] = (self.pool.submit(_eval, self.teams, dict(theta), dict(variant) if variant else None),
                             dict(theta), dict(variant) if variant else None)

    def row(self, theta: dict, variant: dict = None) -> dict:
        key = key_of(theta, variant)
        if key in self.rows and key not in self.fut:
            self.hits += 1
        if key not in self.rows:
            self.submit(theta, variant)
            f, th, var = self.fut.pop(key)
            res = f.result()
            row = {"key": key, "teams": self.teams, "maps": self.maps, "theta": th, "variant": var,
                   "mean_S": float(np.mean(res["S"])), **{"mean_" + t: float(np.mean(res[t])) for t in TERMS},
                   "S": res["S"], "decisions": int(np.sum(res["decisions"])), "flights": float(np.mean(res["flights"])),
                   "surveys": float(np.mean(res["surveys"])), "missed": int(np.sum(res["missed"])),
                   "cancels": int(np.sum(res["cancels"])), "flown": float(np.mean(res["flown"])),
                   "wait_ends": int(res["wait_ends"]), "seconds": float(res["seconds"]),
                   "loop_seconds": float(res["loop_seconds"]), "timing": res["timing"]}
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            self.rows[key] = row
            self.runs += 1
            log(f"teams {self.teams}, evaluation {self.runs}, {key}, mean S {row['mean_S']:.0f}, {row['seconds']:.0f} s, "
                f"clock {time.perf_counter() - self.t0:.0f} s")
        return self.rows[key]

    def scores(self, theta: dict, variant: dict = None) -> np.ndarray:
        return np.asarray(self.row(theta, variant)["S"], dtype="float64")

    def drop(self) -> None:
        """Cancel each evaluation that did not start."""
        for key in list(self.fut):
            if self.fut[key][0].cancel():
                del self.fut[key]

    def close(self) -> None:
        self.drop()
        for key in list(self.fut):                         # an evaluation that runs. Its result goes to the file
            _, th, var = self.fut[key]
            try:
                self.row(th, var)
            except Exception as err:                       # noqa: BLE001  the close must end
                log(f"an evaluation failed at the close. {err}")
        self.pool.shutdown(wait=True, cancel_futures=True)


def need_of(count: int) -> int:
    return max(1, math.ceil(WIN_SHARE * int(count) - 1e-9))


def accepts(s_new: np.ndarray, s_cur: np.ndarray) -> tuple:
    """The accept rule. Returns (accepted, count of campaigns with a lower score)."""
    lower = int((s_new < s_cur).sum())
    return bool(s_new.mean() < s_cur.mean() and lower >= need_of(len(s_cur))), lower


def write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def rule_s() -> dict:
    return {"t": 0.0, "d": 0.0, "u": 0.0, "p": 0.0, "q": 0.0, "level": 0.0, "stay_bias": 0.75, "fsave": None, "crisk": 0.0}


def start_value() -> dict:
    return {"t": 1.0, "d": 1.0, "u": 1.0, "p": 1.0, "q": 0.0, "level": 0.0, "stay_bias": 0.75, "fsave": None, "crisk": 0.0}


def summary_of(row: dict) -> dict:
    return {key: row[key] for key in ("mean_S", "mean_integral", "mean_d130", "mean_d260", "mean_unsafe", "flights",
                                      "surveys", "missed", "cancels", "flown", "wait_ends")}


def tune(teams: int, workers: int, threads: int, out_dir: Path, passes: int = 2, count: int = 36,
         grid: dict = None, save: bool = True, look: int = 2) -> dict:
    """The coordinate search for one team count. Writes tune_search_K<teams>.json and the tuned file."""
    import world3_rule as R3
    grid = dict(GRID if grid is None else grid)
    suffix = "" if count == 36 else f"_part{count}"
    run = Runner(teams, workers, threads, out_dir, count, suffix)
    need = need_of(count)
    try:
        theta_s, theta_0 = rule_s(), start_value()
        assert set(theta_0) == set(R3.ALL_KEYS) == set(NAMES)
        for th in (theta_s, theta_0):
            run.submit(th)
        for x in grid[ORDER[0]]:
            run.submit({**theta_0, ORDER[0]: x})
        s_rule, s_start = run.scores(theta_s), run.scores(theta_0)
        theta, s_cur, began = dict(theta_0), s_start, "start value"
        if s_rule.mean() < s_start.mean():
            theta, s_cur, began = dict(theta_s), s_rule, "rule S"
        log(f"teams {teams}. mean S of rule S {s_rule.mean():.0f}, of the start value {s_start.mean():.0f}. "
            f"The search begins at {began}")
        history = []
        for p in range(int(passes)):
            changed = False
            for i, name in enumerate(ORDER):
                # The values of this constant, and of the next constants with the present values (they run ahead
                # in the free worker processes, and they are right if this constant does not change).
                for nxt in ORDER[i:i + 1 + int(look)]:
                    for x in list(grid[nxt]) + ([] if theta[nxt] in grid[nxt] else [theta[nxt]]):
                        run.submit({**theta, nxt: x})
                values = list(grid[name])
                if theta[name] not in values:
                    values.append(theta[name])
                res = {i: (s_cur if x == theta[name] else run.scores({**theta, name: x})) for i, x in enumerate(values)}
                here = values.index(theta[name])
                best = min(range(len(values)), key=lambda i: (res[i].mean(), i != here))
                ok, lower = accepts(res[best], s_cur) if best != here else (False, 0)
                history.append({"pass": p + 1, "constant": name, "present": theta[name], "best": values[best],
                                "means": {fmt(x): float(res[i].mean()) for i, x in enumerate(values)},
                                "lower_in": lower, "needed": need, "accepted": ok})
                log(f"pass {p + 1}, constant {name}, present {fmt(theta[name])}, best {fmt(values[best])} (mean "
                    f"{res[best].mean():.0f} against {s_cur.mean():.0f}, lower in {lower} of {count}), "
                    + ("accepted" if ok else "no change"))
                if ok:
                    theta, s_cur, changed = {**theta, name: values[best]}, res[best], True
                    run.drop()                              # the runs ahead used the old value
            if not changed:
                break
        assert s_cur.mean() <= s_rule.mean() + 1e-9, "the tuned rule is worse than rule S on the tuning set"
        result = {"world": "world3", "teams": int(teams), "theta": theta, "mean_S": float(s_cur.mean()),
                  "S": s_cur.tolist(), "summary": summary_of(run.row(theta)), "began_from": began,
                  "start_mean_S": float(s_start.mean()), "summary_start": summary_of(run.row(theta_0)),
                  "rule_S_mean_S": float(s_rule.mean()), "summary_rule_S": summary_of(run.row(theta_s)),
                  "maps": run.maps, "campaigns": count, "grid": {k: [fmt(x) for x in v] for k, v in grid.items()},
                  "order": list(ORDER), "passes": int(passes), "needed_lower": need,
                  "accept_rule": f"lower mean score and a lower score in {need} or more of the {count} campaigns",
                  "evaluations_run": run.runs, "evaluations_read": run.hits,
                  "seconds": time.perf_counter() - run.t0, "history": history}
        write_json(Path(out_dir) / f"tune_search_K{teams}{suffix}.json", result)
        if save and count == 36:
            path = R3.save_theta(teams, theta, folder=out_dir, mean_S=float(s_cur.mean()), source="coordinate search",
                                 tuning_maps=[run.maps[0], run.maps[-1]], rule_S_mean_S=float(s_rule.mean()))
            log(f"teams {teams}. wrote {path}")
        log(f"teams {teams}. tuned constants {key_of(theta)}, mean S {s_cur.mean():.0f} (start value "
            f"{s_start.mean():.0f}, rule S {s_rule.mean():.0f}), {run.runs} evaluations run, "
            f"{time.perf_counter() - run.t0:.0f} s")
        return result
    finally:
        run.close()


def _step(values: list, x, move: int):
    """The grid neighbor of the value x. None if there is none."""
    if x not in values:
        return None
    i = values.index(x) + move
    return values[i] if 0 <= i < len(values) else None


def candidates(theta: dict, grid: dict, round_number: int) -> list:
    """The candidates of one round of the red team pass. A list of (kind, constants, code variant)."""
    out = []
    for name, values in WIDE.items():
        for x in values:
            out.append(("wide", {**theta, name: x}, None))
        cur = theta[name]
        if name in MIDDLE and cur is not None and cur in grid[name]:    # the middle between the value and each grid neighbor
            for move in (-1, 1):
                nb = _step(grid[name], cur, move)
                if nb is not None:
                    out.append(("wide", {**theta, name: 0.5 * (float(cur) + float(nb))}, None))
    for a, b in PAIRS:
        for ma in (-1, 1):
            for mb in (-1, 1):
                xa, xb = _step(grid[a], theta[a], ma), _step(grid[b], theta[b], mb)
                if xa is not None and xb is not None:
                    out.append(("pair", {**theta, a: xa, b: xb}, None))
    rng = np.random.default_rng([RANDOM_SEED, int(round_number)])
    for _ in range(RANDOM_COUNT):
        th = dict(theta)
        for name in ORDER:
            if rng.random() < 0.4:
                nb = _step(grid[name], theta[name], int(rng.choice((-1, 1))))
                if nb is not None:
                    th[name] = nb
        out.append(("random", th, None))
    for c in PRICES:
        out.append(("price", dict(theta), {"cprice": float(c)}))
    seen, uniq = {key_of(theta)}, []
    for kind, th, var in out:
        key = key_of(th, var)
        if key not in seen:
            seen.add(key)
            uniq.append((kind, th, var))
    return uniq


def redteam(teams: int, workers: int, threads: int, out_dir: Path, rounds: int = 2, count: int = 36,
            save: bool = True) -> dict:
    """The red team pass for one team count. It starts from the tuned file of this team count."""
    import world3_rule as R3
    theta0 = R3.load_theta(teams, folder=out_dir)
    run = Runner(teams, workers, threads, out_dir, count, "" if count == 36 else f"_part{count}")
    need = need_of(count)
    try:
        theta, s_cur = dict(theta0), run.scores(theta0)
        s_first = s_cur.copy()
        record, code_winners = [], []
        for r in range(int(rounds)):
            cands = candidates(theta, GRID, r)
            for _, th, var in cands:
                run.submit(th, var)
            rows = []
            for kind, th, var in cands:
                s = run.scores(th, var)
                ok, lower = accepts(s, s_cur)
                rows.append({"kind": kind, "key": key_of(th, var), "theta": th, "variant": var, "mean_S": float(s.mean()),
                             "diff": float(s.mean() - s_cur.mean()), "percent": float(100.0 * (s.mean() / s_cur.mean() - 1.0)),
                             "lower_in": lower, "accepted": ok})
            rows.sort(key=lambda z: z["mean_S"])
            win = [z for z in rows if z["accepted"]]
            best_const = next((z for z in win if z["variant"] is None), None)
            code_winners += [dict(z, round=r + 1, against=key_of(theta)) for z in win if z["variant"] is not None]
            record.append({"round": r + 1, "present": key_of(theta), "present_mean_S": float(s_cur.mean()),
                           "candidates": len(rows), "accepted": len(win), "rows": rows,
                           "winner": None if best_const is None else best_const["key"]})
            log(f"teams {teams}. red team round {r + 1}. {len(rows)} candidates, {len(win)} pass the accept rule "
                f"(lower mean and lower in {need} of {count}). Best candidate {rows[0]['key']} with the mean "
                f"{rows[0]['mean_S']:.0f} against {s_cur.mean():.0f}")
            if best_const is None:
                break
            theta, s_cur = dict(best_const["theta"]), run.scores(best_const["theta"])
            log(f"teams {teams}. the red team winner replaces the constants. {key_of(theta)}, mean S {s_cur.mean():.0f}")
        changed = key_of(theta) != key_of(theta0)
        result = {"world": "world3", "teams": int(teams), "start": theta0, "start_mean_S": float(s_first.mean()),
                  "theta": theta, "mean_S": float(s_cur.mean()), "S": s_cur.tolist(), "changed": changed,
                  "summary": summary_of(run.row(theta)), "code_winners": code_winners, "needed_lower": need,
                  "campaigns": count, "rounds": record, "evaluations_run": run.runs,
                  "seconds": time.perf_counter() - run.t0,
                  "note": "A candidate is the best of many on the same 36 campaigns, so its gain on these campaigns "
                          "is an optimistic value. The test campaigns are new for the rule."}
        write_json(Path(out_dir) / f"redteam_K{teams}.json", result)
        if save and count == 36 and changed:
            path = R3.save_theta(teams, theta, folder=out_dir, mean_S=float(s_cur.mean()), source="red team pass",
                                 before_red_team=theta0, before_red_team_mean_S=float(s_first.mean()),
                                 tuning_maps=[run.maps[0], run.maps[-1]])
            log(f"teams {teams}. wrote {path}")
        log(f"teams {teams}. red team pass done. constants {'changed' if changed else 'not changed'}, mean S "
            f"{s_first.mean():.0f} to {s_cur.mean():.0f}, {len(code_winners)} code variant(s) pass the accept rule, "
            f"{run.runs} evaluations run, {time.perf_counter() - run.t0:.0f} s")
        return result
    finally:
        run.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Tuning of the rule of the third world on 36 campaigns, and the red team pass")
    ap.add_argument("command", choices=("tune", "redteam", "one"))
    ap.add_argument("--teams", type=int, default=11)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--campaigns", type=int, default=36)
    ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
    ap.add_argument("--out", default=None, help="output folder (default results/world3)")
    args = ap.parse_args(ARGV[1:])
    out_dir = W3.OUT if args.out is None else (W3.ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out))
    if args.command == "one":
        _init(args.threads, args.campaigns)
        res = evaluate(_W["world"], args.teams, start_value(), _W["pairs"], _W["wards"])
        log(f"teams {args.teams}. {args.campaigns} campaigns with the start value on {_W['world'].device}. mean S "
            f"{res['S'].mean():.0f}, {res['seconds']:.1f} s (setup {res['setup_seconds']:.1f}, loop "
            f"{res['loop_seconds']:.1f}, score {res['score_seconds']:.1f}), {res['steps']} steps, "
            f"{int(res['decisions'].sum())} decisions, parts {res['timing']}")
        return
    if args.command == "tune":
        tune(args.teams, args.workers, args.threads, out_dir, passes=args.passes, count=args.campaigns)
    else:
        redteam(args.teams, args.workers, args.threads, out_dir, rounds=args.rounds, count=args.campaigns)


if __name__ == "__main__":
    main()
