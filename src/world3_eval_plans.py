"""Play the random, nearest-ward and maximum-uncertainty plans on the test campaigns.

    python src/world3_eval_plans.py --plans random,nearby,maxvar --out results/plans/test
    python src/world3_eval_plans.py --plans random,nearby,maxvar --real --out results/plans/real
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
ROOT = SRC.parent

ap = argparse.ArgumentParser()
ap.add_argument("--plans", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--real", action="store_true")
ap.add_argument("--teams", default="11,5")
ap.add_argument("--campaigns", type=int, default=30)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--batch", type=int, default=12)
ap.add_argument("--seed", type=int, default=20261203)
ap.add_argument("--check", default="", help="an earlier plans JSON whose S values this run must reproduce")
ARGS = ap.parse_args()
PLANS = [p for p in ARGS.plans.split(",") if p]
assert set(PLANS) <= {"random", "nearby", "maxvar", "pure"}, PLANS
TEAMS = [int(k) for k in ARGS.teams.split(",") if k]
OUTD = Path(ARGS.out)
for bad in ("test", "test_real", "test_real_slide"):
    assert OUTD.resolve() != (ROOT / "results" / "world3" / bad).resolve(), "write the plans into their own folder"
OUTD.mkdir(parents=True, exist_ok=True)

if ARGS.real:
    import world3_eval_real  # noqa: E402,F401   installs the real map in E.make_batch
import world3_eval as E  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import world3_setup as W3  # noqa: E402

W3.thread_env(["x", "--threads", str(ARGS.threads)])
import world3_sim as SIM  # noqa: E402

P, multi, world = SIM.start(threads=ARGS.threads)
M = E.deep_imports()
R3, WP = M["R3"], M["WP"]
W3.check_process(world)
P.CAMPAIGN_SET["name"] = "test"
PAIRS = E.campaign_pairs(M, P, "test", ARGS.campaigns)
PW = WP.make_world(world, None)


class SigmaWorld(R3.RuleWorld):
    """The pure rule world, which also keeps the TNP standard deviation of each ward in full["sigma"]."""

    def _observe(self, env, mean, std, rev, units_rev):
        obs, full = super()._observe(env, mean, std, rev, units_rev)
        full["sigma"] = std.detach().cpu().numpy().astype("float64")
        return obs, full


class Plan:
    """A milestone survey plan as a policy for world3_loop.run."""

    transport = "learned"

    def __init__(self, name: str, seed: int):
        self.name = name
        self.rng = np.random.default_rng(seed)

    def act(self, world_, obs, full, greedy=True):
        Q = full.get("Q_world", full["Q"])
        ok = np.asarray(Q["ok"], dtype=bool)                                   # (B, X, N)
        arrive = np.where(ok, np.asarray(Q["W"], dtype="float64"), np.inf)      # (B, X, N)
        b, _, n = ok.shape
        r = np.arange(b)
        std_x = np.asarray(full["Q"]["std"]).astype("int64")                    # (B, N)
        std_ok = np.take_along_axis(ok, std_x[:, None, :], axis=1)[:, 0]
        x_of = np.where(std_ok, std_x, arrive.argmin(axis=1))                   # (B, N) transport for each ward
        when = np.take_along_axis(arrive, x_of[:, None, :], axis=1)[:, 0]       # (B, N) arrival with that transport
        feas = ok.any(axis=1)
        if self.name == "random":
            ward = np.array([self.rng.choice(np.nonzero(f)[0]) if f.any() else 0 for f in feas], dtype="int64")
        elif self.name == "nearby":
            ward = np.where(feas, when, np.inf).argmin(axis=1)
        elif self.name == "maxvar":
            ward = np.where(feas, full["sigma"], -np.inf).argmax(axis=1)
        else:
            raise ValueError(self.name)
        x = x_of[r, ward]
        dev = world_.device
        return {"ward": torch.as_tensor(ward, device=dev), "transport": torch.as_tensor(x, device=dev), "rate": None}

    def eval(self):
        return self

    def to(self, *_a, **_k):
        return self


def main() -> int:
    t0 = time.time()
    record = {"set": "test", "real": ARGS.real, "campaigns": len(PAIRS), "pairs": PAIRS, "teams": TEAMS,
              "seed": ARGS.seed, "arms": {}, "mean_S": {}}
    for plan in PLANS:
        for k, teams in enumerate(TEAMS):
            wobj = SigmaWorld(PW.thetas[teams], like=world)
            assert wobj.pure, "the plans run in the world of the pure greedy rule"
            pol = R3.PureRule() if plan == "pure" else Plan(plan, ARGS.seed + 1000 * k)
            tr = []
            rows = E.run_arm(M, world, wobj, pol, "test", PAIRS, teams, ARGS.batch, label=f"{plan:7s}", traces=tr)
            E.save_traces(OUTD / f"trace_{plan}_{teams}.npz", world, tr)
            if ARGS.check:
                old = json.load(open(ARGS.check))["arms"][f"{plan} {teams}"]
                diff = float(np.max(np.abs(np.array([r["S"] for r in rows]) - np.array([r["S"] for r in old]))))
                record[f"check {plan} {teams}"] = diff
                print(f"CHECK {plan} {teams} teams: largest difference from {ARGS.check} {diff:.6f}", flush=True)
            record["arms"][f"{plan} {teams}"] = rows
            record["mean_S"][f"{plan} {teams}"] = E.mean_of(rows, "S")
            print(f"{plan}, {teams} teams. mean S {E.mean_of(rows, 'S'):.1f}", flush=True)
    if "pure" in PLANS:
        ref = json.load(open(ROOT / "results" / "world3" / ("test_real_slide" if ARGS.real else "test") / "run1"
                             / "eval_test.json"))["arms"]
        for teams in TEAMS:
            got = [r["S"] for r in record["arms"][f"pure {teams}"]]
            want = [r["S"] for r in ref[f"rule {teams}"]][:len(got)]
            diff = float(np.max(np.abs(np.array(got) - np.array(want))))
            record[f"check pure {teams}"] = diff
            print(f"CHECK pure {teams} teams: largest difference from the recorded arm {diff:.6f}", flush=True)
    record["seconds"] = time.time() - t0
    name = OUTD / f"plans_{'_'.join(PLANS)}.json"
    name.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"written {name}. {record['seconds']:.0f} s\nRESULT DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
