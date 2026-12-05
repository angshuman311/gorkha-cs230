"""Tune the greedy rule by coordinate search on the validation campaigns.

    python src/world3_tune_pure.py tune --teams 11
    python src/world3_tune_pure.py tune --teams 5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import world3_tune as T  # noqa: E402  it reads --device and --threads before the first import of numpy

ARGV = T.ARGV
W3 = T.W3

import numpy as np  # noqa: E402

KNOBS = ("t", "d", "u", "stay_bias", "fsave", "crisk")
PURE_KNOBS = {"t": 1.0, "d": 1.0, "u": 1.0, "stay_bias": 0.0, "fsave": 0.0, "crisk": 0.0}
GRID = {"t": [0.5, 0.75, 1.0, 1.25, 1.5], "d": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0], "u": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
        "stay_bias": [-0.25, 0.0, 0.25, 0.5, 1.0], "fsave": [0.0, 0.5, 1.0, 2.0, 4.0],
        "crisk": [0.0, 1.0, 2.0, 4.0, 8.0]}
TINY_GRID = {"t": [1.0], "d": [1.0], "u": [0.0, 1.0], "stay_bias": [0.0, 0.5], "fsave": [0.0], "crisk": [0.0]}
ORDER = ("u", "d", "t", "stay_bias", "fsave", "crisk")
WORLD_TAG = "world3 tuned pure"
LABEL = "tuned pure greedy rule"
EPS = 1e-9
_C: dict = {}
log = T.log


# ----------------------------------------------------------------------------------------------------------------------
# Knobs and files (no world is loaded)


def check_knobs(knobs: dict = None) -> dict:
    """A full dictionary of knobs. A missing knob gets its PURE value. Any other key stops."""
    knobs = dict(knobs or {})
    bad = sorted(set(knobs) - set(KNOBS))
    if bad:
        raise SystemExit(f"STOP. {bad} are not knobs of the {LABEL}. The knobs are {list(KNOBS)}")
    out = {key: float(knobs.get(key, PURE_KNOBS[key])) for key in KNOBS}
    if not all(np.isfinite(v) for v in out.values()):
        raise SystemExit(f"STOP. each knob of the {LABEL} must be a finite number")
    if out["fsave"] < 0.0 or out["crisk"] < 0.0:
        raise SystemExit("STOP. the knobs fsave and crisk must be 0 or more")
    return out


def is_pure_knobs(knobs: dict) -> bool:
    return check_knobs(knobs) == PURE_KNOBS


def tuned_file(teams: int, folder=None) -> Path:
    """The file of the tuned knobs for one team count."""
    return (W3.OUT if folder is None else Path(folder)) / f"tuned_pure_K{int(teams)}.json"


def save_knobs(teams: int, knobs: dict, folder=None, **extra) -> Path:
    path = tuned_file(teams, folder)
    T.write_json(path, {"world": WORLD_TAG, "rule": LABEL, "teams": int(teams), "knobs": check_knobs(knobs), **extra})
    return path


SOURCE = "coordinate search from PURE"


def tuning_maps() -> list:
    """The first and last map of the validation campaigns, from the method file."""
    return [int(v) for v in W3.load_method()["tuned_rule"]["tuning_maps"]]


def load_knobs(teams: int, folder=None) -> dict:
    """The knobs of a file of save_knobs. It stops if the file is absent, is not a file of this rule,
    or does not come from the search from PURE on the validation maps."""
    path = tuned_file(teams, folder)
    if not path.exists():
        raise SystemExit(f"STOP. {path} is absent. Run src/world3_tune_pure.py tune --teams {teams} first")
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("world") != WORLD_TAG or int(d.get("teams", -1)) != int(teams):
        raise SystemExit(f"STOP. {path} is not a file of the {LABEL} for {teams} teams")
    if d.get("source") != SOURCE or [int(v) for v in d.get("tuning_maps", [])] != tuning_maps():
        raise SystemExit(f"STOP. {path} does not come from the search from PURE on maps {tuning_maps()}")
    return check_knobs(d["knobs"])


def key_of(knobs: dict) -> str:
    return " ".join(f"{name}={knobs[name]:g}" for name in KNOBS)


# ----------------------------------------------------------------------------------------------------------------------
# The rule


def classes() -> tuple:
    """(TunedPureWorld, TunedPureRule). The classes are made at the first call, because world3_rule starts the world."""
    if "cls" in _C:
        return _C["cls"]
    import world3_rule as R3

    class TunedPureWorld(R3.RuleWorld):
        """A RuleWorld with the constants PURE. The knobs fsave and crisk change only the quote that the rule reads."""

        def __init__(self, knobs: dict = None, like=None, **kw):
            super().__init__(dict(R3.PURE), like=like, **kw)
            self.knobs = check_knobs(knobs)

        def rule_quote(self, env, Q: dict) -> dict:
            new = {"fsave": self.knobs["fsave"], "crisk": self.knobs["crisk"]}
            return R3.rule_quote(Q, new, env.min_saving, float(env.fleet.tol))

    class TunedPureRule:
        """The flat argmax of the tuned value per hour over each permitted (ward, transport).

        With the knobs at PURE the value, the hours, the permitted pairs and the tie order are those of
        world3_rule.flat_choice."""

        transport = "learned"

        def __init__(self, knobs: dict = None):
            self.knobs = check_knobs(knobs)

        def rates(self, world, full: dict) -> np.ndarray:
            kn = self.knobs
            pp = full["pure"]
            Qw, Qr = full.get("Q_world", full["Q"]), full["Q"]
            ok = np.asarray(Qw["ok"], dtype=bool)
            b, X, n = ok.shape
            W = np.asarray(Qr["W"], dtype="float64")                 # the hours of the rule (crisk on the ground)
            c = W + np.asarray(world.area.survey, dtype="float64")[None, None]
            if kn["fsave"] > 0.0 and X > 1:
                ground_ok = ok[:, :1]
                early = W[:, 1:] <= W[:, :1] - kn["fsave"] + EPS
                ok = ok.copy()
                ok[:, 1:] &= ~ground_ok | early
            ex = lambda z: np.asarray(z, dtype="float64")[:, None, :] if np.ndim(z) == 2 else np.asarray(z, dtype="float64")
            col = lambda z: np.asarray(z, dtype="float64").reshape(-1, 1, 1) if np.size(z) > 1 else float(np.asarray(z))
            with np.errstate(invalid="ignore"):
                p = R3.pure_value(c, ex(pp["drop"]), ex(pp["chg"]), ex(pp["uns"]), ex(pp["v"]), ex(pp["v_m"]),
                                  col(pp["a"]), col(pp["b"]))
                val = kn["t"] * p["mean"] + kn["d"] * p["d130"] + kn["d"] * p["d260"] + kn["u"] * p["unsafe"]
                rate = np.where(ok, val / (c - pp["now"][:, None, None]), -np.inf)
            cur = np.asarray(pp.get("cur", np.full(b, -1)), dtype="int64").reshape(-1)
            if kn["stay_bias"] != 0.0:
                here = (np.asarray(world.area.muni_idx)[None] == cur[:, None]) & (cur[:, None] >= 0)    # (B, N)
                lift = here[:, None, :] & np.isfinite(rate) & (rate > 0.0)
                rate = np.where(lift, rate * math.exp(kn["stay_bias"]), rate)
            return rate

        def act(self, world, obs: dict, full: dict, greedy: bool = True) -> dict:
            import torch
            if "pure" not in full:
                raise SystemExit(f"STOP. the {LABEL} needs a world object with the constants PURE")
            rate = self.rates(world, full)
            cur = np.asarray(full["pure"].get("cur", np.full(rate.shape[0], -1)), dtype="int64").reshape(-1)
            ward, x = R3.tie_choice(rate, world.area.muni_idx, cur, full["Q"]["std"])
            dev = world.device
            return {"ward": torch.as_tensor(ward, device=dev), "transport": torch.as_tensor(x, device=dev), "rate": rate}

        def eval(self):
            return self

        def to(self, *_args, **_kw):
            return self

    _C["cls"] = (TunedPureWorld, TunedPureRule)
    return _C["cls"]


def make_rule(knobs: dict, like) -> tuple:
    """The world object and the policy of the tuned pure greedy rule. Returns (world, policy)."""
    TW, TR = classes()
    knobs = check_knobs(knobs)
    return TW(knobs, like=like), TR(knobs)


def evaluate(world, teams: int, knobs: dict, pairs: list, wards=None) -> dict:
    """Run the campaigns `pairs` as one batch with the tuned pure greedy rule and score them (as world3_tune.evaluate)."""
    import world3_sim as SIM
    import world3_data as D3
    import world3_loop as L3
    import world3_score as SC
    t0 = time.perf_counter()
    rule, policy = make_rule(knobs, world)
    env = SIM.make_env(rule, pairs, teams=int(teams))
    info = D3.info_for(rule.area, pairs, env.y, wards)
    out = L3.run(rule, env, policy, info, greedy=True)
    res = SC.score(rule, env, info, out["store"], curve_=SC.curve(rule, env, info, out["store"]))
    return {"S": np.asarray(res["S"], dtype="float64"),
            **{t: np.asarray(res[t], dtype="float64") for t in T.TERMS},
            "decisions": np.asarray(out["decisions"]), "flights": np.asarray(out["flights"]),
            "surveys": (env.done_at <= env.T + 1e-9).sum(axis=1), "flown": np.asarray(env.queue.spent(), dtype="float64"),
            "missed": env.count["missed"].copy(), "seconds": time.perf_counter() - t0,
            "done_at": env.done_at.copy()}


# ----------------------------------------------------------------------------------------------------------------------
# Search


def _eval(teams: int, knobs: dict) -> dict:
    res = evaluate(T._W["world"], teams, knobs, T._W["pairs"], T._W["wards"])
    return {key: (v.tolist() if isinstance(v, np.ndarray) else v) for key, v in res.items() if key != "done_at"}


class Runner:
    """The evaluations of one team count, in worker processes (world3_tune._init loads the world in each worker).
    A file of json lines keeps each result, so a stopped run continues."""

    def __init__(self, teams: int, workers: int, threads: int, out_dir: Path, count: int, suffix: str):
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        self.teams, self.count = int(teams), int(count)
        self.maps = [m for m, _ in T.val_pairs(count)]
        self.path = Path(out_dir) / f"tune_pure_evals_K{teams}{suffix}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows, self.fut, self.runs, self.t0 = {}, {}, 0, time.perf_counter()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue                                   # a partial last line of a stopped run
                if row.get("teams") == self.teams and row.get("maps") == self.maps:
                    self.rows[row["key"]] = row
        self.pool = ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn"), initializer=T._init,
                                        initargs=(int(threads), int(count)))

    def submit(self, knobs: dict) -> None:
        key = key_of(knobs)
        if key not in self.rows and key not in self.fut:
            self.fut[key] = (self.pool.submit(_eval, self.teams, dict(knobs)), dict(knobs))

    def scores(self, knobs: dict) -> np.ndarray:
        key = key_of(knobs)
        if key not in self.rows:
            self.submit(knobs)
            f, kn = self.fut.pop(key)
            res = f.result()
            row = {"key": key, "teams": self.teams, "maps": self.maps, "knobs": kn, "mean_S": float(np.mean(res["S"])),
                   **{"mean_" + t: float(np.mean(res[t])) for t in T.TERMS}, "S": res["S"],
                   "decisions": int(np.sum(res["decisions"])), "flights": float(np.mean(res["flights"])),
                   "surveys": float(np.mean(res["surveys"])), "flown": float(np.mean(res["flown"])),
                   "missed": int(np.sum(res["missed"])), "seconds": float(res["seconds"])}
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            self.rows[key] = row
            self.runs += 1
            log(f"teams {self.teams}, evaluation {self.runs}, {key}, mean S {row['mean_S']:.1f}, {row['seconds']:.0f} s, "
                f"clock {time.perf_counter() - self.t0:.0f} s")
        return np.asarray(self.rows[key]["S"], dtype="float64")

    def drop(self) -> None:
        for key in list(self.fut):
            if self.fut[key][0].cancel():
                del self.fut[key]

    def close(self) -> None:
        self.drop()
        for key in list(self.fut):                             # an evaluation that runs. Its result goes to the file
            try:
                self.scores(self.fut[key][1])
            except Exception as err:                           # noqa: BLE001  the close must end
                log(f"an evaluation failed at the close. {err}")
        self.pool.shutdown(wait=True, cancel_futures=True)


def tune(teams: int, workers: int, threads: int, out_dir: Path, passes: int = 2, count: int = 36,
         grid: dict = None, look: int = 1) -> dict:
    """The coordinate search for one team count. It starts at PURE. Writes the search record, and the tuned file
    after a search on all 36 campaigns."""
    grid = {key: [float(x) for x in v] for key, v in (GRID if grid is None else grid).items()}
    for name in ORDER:
        if PURE_KNOBS[name] not in grid[name]:
            raise SystemExit(f"STOP. the grid of {name} must hold its PURE value {PURE_KNOBS[name]:g}")
    suffix = "" if count == 36 else f"_part{count}"
    run = Runner(teams, workers, threads, out_dir, count, suffix)
    need = T.need_of(count)
    try:
        knobs = dict(PURE_KNOBS)
        for x in grid[ORDER[0]]:
            run.submit({**knobs, ORDER[0]: x})
        s_pure = run.scores(knobs)
        s_cur = s_pure
        history = []
        for p in range(int(passes)):
            changed = False
            for i, name in enumerate(ORDER):
                for nxt in ORDER[i:i + 1 + int(look)]:          # the next knob runs ahead in a free worker
                    for x in grid[nxt]:
                        run.submit({**knobs, nxt: x})
                values = list(grid[name])
                if knobs[name] not in values:
                    values.append(knobs[name])
                res = {j: (s_cur if x == knobs[name] else run.scores({**knobs, name: x})) for j, x in enumerate(values)}
                here = values.index(knobs[name])
                # The lowest mean among the values that pass the accept rule. A value with a lower mean that
                # fails the rule does not block a value that passes it.
                passing = [j for j in range(len(values)) if j != here and T.accepts(res[j], s_cur)[0]]
                if passing:
                    best = min(passing, key=lambda j: res[j].mean())
                else:
                    best = min(range(len(values)), key=lambda j: (res[j].mean(), j != here))
                ok, lower = T.accepts(res[best], s_cur) if best != here else (False, 0)
                history.append({"pass": p + 1, "knob": name, "present": knobs[name], "best": values[best],
                                "means": {f"{x:g}": float(res[j].mean()) for j, x in enumerate(values)},
                                "lower_in": lower, "needed": need, "accepted": ok})
                log(f"pass {p + 1}, knob {name}, present {knobs[name]:g}, best {values[best]:g} (mean "
                    f"{res[best].mean():.1f} against {s_cur.mean():.1f}, lower in {lower} of {count}), "
                    + ("accepted" if ok else "no change"))
                if ok:
                    knobs, s_cur, changed = {**knobs, name: values[best]}, res[best], True
                    run.drop()                                  # the runs ahead used the old value
            if not changed:
                break
        assert s_cur.mean() <= s_pure.mean() + 1e-9, "the tuned rule is worse than the pure rule on the tuning set"
        result = {"world": WORLD_TAG, "rule": LABEL, "teams": int(teams), "knobs": knobs, "mean_S": float(s_cur.mean()),
                  "S": s_cur.tolist(), "pure_mean_S": float(s_pure.mean()), "pure_S": s_pure.tolist(),
                  "maps": run.maps, "campaigns": count, "grid": grid, "order": list(ORDER), "passes": int(passes),
                  "needed_lower": need, "began_from": "PURE",
                  "accept_rule": f"lower mean score and a lower score in {need} or more of the {count} campaigns",
                  "evaluations_run": run.runs, "seconds": time.perf_counter() - run.t0, "history": history}
        T.write_json(Path(out_dir) / f"tune_pure_search_K{teams}{suffix}.json", result)
        if count == 36:
            path = save_knobs(teams, knobs, folder=out_dir, mean_S=float(s_cur.mean()), pure_mean_S=float(s_pure.mean()),
                              source=SOURCE, tuning_maps=[run.maps[0], run.maps[-1]])
            log(f"teams {teams}. wrote {path}")
        log(f"teams {teams}. knobs {key_of(knobs)}, mean S {s_cur.mean():.1f} (pure rule {s_pure.mean():.1f}), "
            f"{run.runs} evaluations run, {time.perf_counter() - run.t0:.0f} s")
        return result
    finally:
        run.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Coordinate search of the {LABEL} on the validation campaigns")
    ap.add_argument("command", choices=("tune",))
    ap.add_argument("--teams", type=int, default=11)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--campaigns", type=int, default=36)
    ap.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
    ap.add_argument("--tiny", action="store_true", help="tiny grids (smoke run only)")
    ap.add_argument("--out", default=None, help="output folder (default results/world3)")
    args = ap.parse_args(ARGV[1:])
    out_dir = W3.OUT if args.out is None else (W3.ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out))
    if args.tiny and Path(out_dir).resolve() == Path(W3.OUT).resolve():
        raise SystemExit("STOP. a run with --tiny must write to another folder (--out)")
    tune(args.teams, args.workers, args.threads, out_dir, passes=args.passes, count=args.campaigns,
         grid=TINY_GRID if args.tiny else None)


if __name__ == "__main__":
    main()
