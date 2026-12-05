"""Train the planner with PPO.

    python src/world3_train.py --tag run1 --seed 1 --updates 450 --roll-port 0
See pods/ for training with rollout workers on several pods.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
ARGV = list(sys.argv)                                      # world3_setup removes the command line at the start


def _early(name: str, default: str) -> str:
    for i, word in enumerate(ARGV):
        if word == name and i + 1 < len(ARGV):
            return ARGV[i + 1]
        if word.startswith(name + "="):
            return word.partition("=")[2]
    return default


DEVICE_WANT = _early("--device", "auto")
if DEVICE_WANT not in ("auto", "cpu", "gpu"):
    raise SystemExit(f"STOP. --device is auto, cpu or gpu, not {DEVICE_WANT!r}")
if DEVICE_WANT == "auto":
    DEVICE_WANT = "cpu" if os.name == "nt" else "gpu"      # no heavy job on the laptop GPU
IS_CHILD = "ROLL_TAG" in os.environ                        # a rollout process of src/world2_roll.py
if "world3_setup" not in sys.modules or not sys.modules["world3_setup"]._STATE["prelude"]:
    if DEVICE_WANT == "gpu":                               # the device setting comes before the first import
        os.environ["GORKHA_W3_GPU"] = "1"
        if IS_CHILD and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
            os.environ.pop("CUDA_VISIBLE_DEVICES")         # world2_roll hides the GPU from its processes
    else:
        os.environ.pop("GORKHA_W3_GPU", None)
        os.environ.pop("GORKHA_W2_GPU", None)

import world3_setup as W3                                  # noqa: E402

W3.thread_env(ARGV, default=1 if IS_CHILD else 4)

import world3_sim as SIM                                   # noqa: E402  it starts the third world in the process

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402
import torch                                               # noqa: E402
import torch.nn as nn                                      # noqa: E402
import torch.nn.functional as F                            # noqa: E402

import world3_data as D3                                   # noqa: E402
import world3_loop as L3                                   # noqa: E402
import world3_planner as WP                                # noqa: E402
import world3_rule as R3                                   # noqa: E402
import world3_score as SC                                  # noqa: E402

P = SIM.P
multi = SIM.multi
PL = P.PL
METHOD = W3.load_method()
TR, VA, CA = METHOD["training"], METHOD["validation"], METHOD["campaign"]
OUT = W3.OUT / "train"
WORLD = "world3"
EPS = 1e-9
CRITIC_SCALE = 1.0e6                # scale of the four global inputs of the critic, in equivalent houses
# Start value of the share of the critic (see CriticW3.forward). The returns of the first updates of the build test
CRITIC_BASE = 0.2
HALF_KEYS = ("wdyn", "qfeat", "w2")                        # stored with 16 bits
TERMS = ("integral", "d130", "d260", "unsafe")
COUNT_KEYS = ("surveys", "flights", "missed", "cancels", "spent_hours", "teams_ended", "decisions", "wait_ends")
# The keys of a share message. A test proves that no other key exists (rule T5).
SHARE_KEYS = ("kind", "world", "update", "index", "teams", "siblings", "map", "road", "unsafe", "phone_seed",
              "sample_seed", "accuracy_seed", "draw", "a", "b", "k", "hours", "seed")
VAL_SHARE_KEYS = ("kind", "world", "update", "index", "teams", "siblings", "map", "road", "with_ref", "hours", "seed")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Campaign run with realised rewards
# ---------------------------------------------------------------------------

def _col(z, nb: int) -> np.ndarray:
    """A weight as a column (B, 1). `z` is one number or one number for each campaign."""
    return np.broadcast_to(np.asarray(z, dtype="float64").reshape(-1), (nb,)).reshape(nb, 1).copy()


def counts_of(env, out: dict) -> dict:
    """Counts of each campaign of a finished batch, as lists."""
    rows = [env.report_of(i) for i in range(env.b)]
    res = {key: [float(r.get(key, 0.0)) for r in rows] for key in COUNT_KEYS if key not in ("decisions", "wait_ends")}
    res["decisions"] = [float(v) for v in out["decisions"]]
    res["wait_ends"] = [float(v) for v in out["causes"][L3.WAIT_END]]
    return res


@torch.no_grad()
def rollout(world, env, policy, info, greedy: bool, keep: bool = False, weights=(W3.A, W3.B, W3.K_UNSAFE)) -> dict:
    """Run the campaigns of `env` to the end with the policy, through world3_loop.run. Then compute the score
    and the reward of each decision.

    world    A world3_planner.PlannerWorld, or a world3_rule.RuleWorld with the policy of the rule.
    info     The world3_data.Info of the campaigns. The score and the critic read the truth from it. The loop
             and the policy read only its view. The true map of the campaign object (env.y) is not read.
    keep     Store each decision for the training (key store). The stored reward of a decision is the reward
             of the survey that it booked, divided by return_scale.
    Keys of the result. env, score (the dictionary of world3_score.score), S, S0, reward (B, N), loop (the
    result of world3_loop.run without the store of estimates), decisions, seconds_rewards, reward_decisions
    (one array for each campaign). With keep, store and y."""
    a, b, k = weights
    if hasattr(world, "set_weights"):
        world.set_weights(a, b, k)
    dev, nb, T = world.device, env.b, float(env.T)
    area = world.area
    f32 = torch.float32
    extra = []
    if keep:
        t = lambda z: torch.as_tensor(np.ascontiguousarray(z), dtype=f32, device=dev)
        y_t = t(info.y)                                    # the simulated truth, for the critic only
        cu_t = t(float(area.unknown_cost) * SC.ward_units(area, env.iso_w, nb))
        fv_t, fm_t = t(1.0 + info.v), t(1.0 + info.v_m[area.muni_idx])
        u_t = t(_col(k, nb) * area.n * info.s_true * (1.0 + info.v))
        a_t, b_t = t(_col(a, nb)), t(_col(b, nb))
        d1, d2 = W3.DEADLINES[0], W3.DEADLINES[1]

    def hook(state: dict) -> None:
        """The inputs of the critic from the simulated truth, for the campaigns that decide in this step.
        For each ward with no ended survey, the value of its part of the score at the present hour."""
        r_go = np.nonzero(state["go"])[0]
        il = torch.as_tensor(r_go, device=dev)
        now = np.asarray(state["now"], dtype="float64")
        mean, std = state["mean"], state["std"]
        est = (mean + world.shift * std).clamp(0.0, 1.0)
        ew = world.n_score * (multi.F0 * (y_t - est).clamp_min(0.0) + (est - y_t).clamp_min(0.0))
        open_ = torch.as_tensor(env.done_at > now[:, None] + EPS, device=dev)
        unc = torch.as_tensor(~np.isfinite(env.done_at), device=dev)
        rem = t(np.clip(T - now, 0.0, None) / T).unsqueeze(-1)
        dl = a_t * t(now <= d1 + EPS).unsqueeze(-1) + b_t * t(now <= d2 + EPS).unsqueeze(-1)
        val = open_ * ((ew + cu_t) * rem + dl * (ew * fv_t + cu_t * fm_t) + u_t)
        tot, tun = val.sum(-1), (val * unc).sum(-1)
        tglob = torch.stack([tot, tun, tot * rem[:, 0], tun * rem[:, 0]], -1) / CRITIC_SCALE
        terr = (torch.log1p(val / world.sc["critic_unit_error"]) / world.sc["log_critic_unit_error"])[il].half()
        extra.append({"terr": terr, "tglob": tglob[il]})

    out = L3.run(world, env, policy, info, greedy=greedy, keep=keep, hook=hook if keep else None)
    t0 = time.perf_counter()
    truth = {"done_at": env.done_at, "y": info.y, "iso_w": env.iso_w}       # the score reads the truth of the Info
    c = SC.curve(world, truth, info, out["store"])
    rw = SC.rewards_of(world, truth, info, out["store"], a, b, k, curve_=c)
    r_dec = L3.decision_rewards(out, rw["reward"])
    for i in range(nb):
        if len(r_dec[i]):
            r_dec[i][-1] += rw["extra"][i]
    res = {"env": env, "score": rw["score"], "S": rw["S"], "S0": rw["S0"], "reward": rw["reward"],
           "decisions": out["decisions"], "timing": out["timing"], "reward_decisions": r_dec,
           "curve_counts": {key: int(c[key]) for key in ("fresh", "stored", "passes")}}
    if keep:
        records = out.pop("records")
        assert len(records) == len(extra), "the hook and the records of the loop have another count of steps"
        st = {key: torch.cat([rec[key] for rec in records]) for key in records[0]}
        st["terr"] = torch.cat([e["terr"] for e in extra])
        st["tglob"] = torch.cat([e["tglob"] for e in extra])
        st["logp_old"] = st.pop("logp")
        st["w2"] = st["w2"].half()
        row = st["row"].cpu().numpy()
        flat = np.zeros(len(row))
        for i in range(nb):
            idx = np.nonzero(row == i)[0]                  # the decisions of campaign i in the order of the campaign
            assert len(idx) == len(r_dec[i]), "the stored decisions of a campaign are not the decisions of the loop"
            flat[idx] = r_dec[i]
        st["reward"] = torch.as_tensor(flat / float(PL["return_scale"]), dtype=f32, device=dev)
        res["store"], res["y"] = st, y_t
    out["store"] = None                                    # the estimates of the loop are not needed after the rewards
    res["loop"] = out
    res["seconds_rewards"] = time.perf_counter() - t0
    return res


def take(store: dict, y: torch.Tensor, i) -> dict:
    """A batch of stored decisions, with the inputs of the critic."""
    bt = {key: v[i] for key, v in store.items()}
    for key in HALF_KEYS:
        bt[key] = bt[key].float()
    bt["tward"] = torch.stack([y[bt["row"]], bt["terr"].float()], -1)
    return bt


# ---------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------

class CriticEncoderW3(P.Encoder):
    """The encoder of study 1 with the new inputs of the planner, 2 more ward inputs and 4 more global inputs."""

    def __init__(self, layers: int):
        super().__init__(layers, extra_ward=WP.FWX + 2, extra_global=WP.FGX + 4)


class CriticW3(nn.Module):
    """Value of a state. The expected sum of the rewards of the present and the later decisions, divided by
    return_scale. A network of its own. It reads the inputs of the policy and the simulated truth. For each ward
    the true damage and the value of its part of the score if no survey of it ends. For the campaign the sum of
    these values over the wards with no ended survey and over the wards with no claim. The policy does not read
    these inputs. The critic reads no true road state and no report accuracy."""

    def __init__(self):
        super().__init__()
        d = PL["d_model"]
        ng = P.FG + WP.FGX + 4
        self.enc = CriticEncoderW3(PL["critic_layers"])
        self.head = nn.Sequential(nn.Linear(2 * d + ng, d), nn.ReLU(), nn.Linear(d, 1))
        self.base = nn.Parameter(torch.tensor(float(CRITIC_BASE)))
        self.base_time = nn.Parameter(torch.zeros(2))

    def forward(self, world, bt: dict) -> torch.Tensor:
        gf = torch.cat([bt["gfeat"], bt["g2"], bt["tglob"]], -1)
        wd = torch.cat([bt["wdyn"], bt["w2"], bt["tward"]], -1)
        _, hm, ht, hh, hg = self.enc(world, wd, bt["mfeat"], bt["tfeat"], bt["tmuni"], bt["hfeat"], gf)
        z = torch.cat([hg, torch.cat([hm, ht, hh], 1).mean(1), gf], -1)
        # Start value. A share of the value of the wards with no claim. The share is a learned function of the time.
        u = bt["gfeat"][:, 0]
        share = self.base + self.base_time[0] * u + self.base_time[1] * u * u
        return share * bt["tglob"][:, 1] * (CRITIC_SCALE / float(PL["return_scale"])) + self.head(z).squeeze(-1)


# ---------------------------------------------------------------------------
# PPO (cut copies of src/world2_train.py)
# ---------------------------------------------------------------------------

def schedule(update: int, updates: int, sv: dict) -> tuple:
    """Learning rate and entropy bonus of one update (updates count from 1).

    A linear warm-up over the first sv["warmup"] updates, then a cosine decay from sv["lr"] to sv["lr_end"]
    over the full count of updates. The entropy bonus goes in a line from sv["entropy"] to sv["entropy_end"]."""
    f = min(max(float(update) / max(int(updates), 1), 0.0), 1.0)
    lr = sv["lr_end"] + 0.5 * (sv["lr"] - sv["lr_end"]) * (1.0 + math.cos(math.pi * f))
    warm = int(sv["warmup"])
    if warm > 0 and update <= warm:
        lr = lr * float(update) / float(warm)
    return lr, sv["entropy"] + (sv["entropy_end"] - sv["entropy"]) * f


def schedule_at(update: int, segments: list, sv: dict) -> tuple:
    """Learning rate and entropy bonus of one update of a run with segments (option --extend).

    Segment 1 is the schedule of schedule() over its updates. A later segment has the same warm-up length and the
    same decay form over its own updates. Its warm-up starts from the end value sv["lr_end"] of the last segment
    (not from 0) and goes in a line to the cosine value. The entropy bonus goes again in a line from
    sv["entropy"] to sv["entropy_end"] over the updates of the segment."""
    seg = next((s for s in segments if s["start"] < update <= s["end"]), segments[-1])
    if int(seg["start"]) == 0:
        return schedule(update, int(seg["end"]), sv)
    u, n = update - int(seg["start"]), max(int(seg["end"]) - int(seg["start"]), 1)
    f = min(max(float(u) / n, 0.0), 1.0)
    lr = sv["lr_end"] + 0.5 * (sv["lr"] - sv["lr_end"]) * (1.0 + math.cos(math.pi * f))
    warm = int(sv["warmup"])
    if warm > 0 and u <= warm:
        lr = sv["lr_end"] + (lr - sv["lr_end"]) * float(u) / float(warm)
    return lr, sv["entropy"] + (sv["entropy_end"] - sv["entropy"]) * f


def schedule_values(args) -> dict:
    """The schedule values of the command, with the start values of the method files."""
    sv = {"lr": float(TR["learning_rate"]) if args.lr is None else float(args.lr),
          "lr_end": float(TR["learning_rate_end"]) if args.lr_end is None else float(args.lr_end),
          "warmup": int(TR["warmup_updates"]) if args.warmup is None else int(args.warmup),
          "entropy": float(PL["entropy"]) if args.entropy is None else float(args.entropy),
          "entropy_end": float(PL["entropy_end"]) if args.entropy_end is None else float(args.entropy_end)}
    bad = {key: v for key, v in sv.items() if not math.isfinite(v) or v < 0.0 or (key == "lr" and v == 0.0)}
    if bad:
        raise SystemExit(f"STOP. a schedule value of the command is not valid. {bad}")
    return sv


def advantages(store: dict, value: np.ndarray, b: int, team_hours: float, inst) -> dict:
    """GAE over the decision stream of each campaign (all teams in decision order, discount 1). Then the
    advantages of each instance are centred on the mean over its sibling campaigns inside each time bucket, and
    each bucket is scaled by its standard deviation over the batch.

    inst   The instance number of each stored decision (the index of its share)."""
    lam = float(PL["gae_lambda"])
    row, step = store["row"].cpu().numpy(), store["step"].cpu().numpy()
    reward, hour = store["reward"].cpu().numpy().astype("float64"), store["hour"].cpu().numpy()
    s_max = int(step.max()) + 1
    Rw, V, Lv = np.zeros((s_max, b)), np.zeros((s_max, b)), np.zeros((s_max, b), dtype=bool)
    assert not Lv[step, row].any() and len(np.unique(step.astype("int64") * b + row)) == len(row), \
        "two stored decisions have the same step and campaign"
    Rw[step, row], V[step, row], Lv[step, row] = reward, value, True
    A, G = np.zeros((s_max, b)), np.zeros((s_max, b))
    last, nxt, togo = np.zeros(b), np.zeros(b), np.zeros(b)
    for s in range(s_max - 1, -1, -1):
        delta = Rw[s] + nxt - V[s]
        last = np.where(Lv[s], delta + lam * last, last)
        togo = np.where(Lv[s], Rw[s] + togo, togo)
        nxt = np.where(Lv[s], V[s], nxt)
        A[s], G[s] = last, togo
    adv, mc = A[step, row], G[step, row]
    bucket = np.minimum((hour // float(PL["bucket_hours"])).astype("int64"),
                        int(math.ceil(team_hours / float(PL["bucket_hours"]))) - 1)
    inst = np.asarray(inst, dtype="int64")
    assert inst.shape == row.shape and inst.min() >= 0, "the instance number must have one value for each decision"
    cell = inst * (bucket.max() + 1) + bucket
    sums, counts = np.bincount(cell, weights=adv), np.bincount(cell)
    centred = adv - (sums / np.maximum(counts, 1))[cell]
    scaled, spread = centred.copy(), {}
    for key in np.unique(bucket):
        m = bucket == key
        sd = centred[m].std()
        scaled[m] = centred[m] / (sd + 1e-8)
        spread[int(key)] = float(sd)
    return {"adv": scaled, "raw": adv, "lam_return": adv + value, "mc": mc, "bucket": bucket, "spread": spread}


def explained(target: np.ndarray, pred: np.ndarray, bucket: np.ndarray = None) -> float:
    """Explained variance of the critic. With `bucket`, the share of the variance inside the time buckets."""
    if bucket is None:
        return float(1.0 - np.var(target - pred) / max(np.var(target), 1e-12))
    res = tot = 0.0
    for key in np.unique(bucket):
        m = bucket == key
        res += float(((target[m] - pred[m]) ** 2).sum())
        tot += float(((target[m] - target[m].mean()) ** 2).sum())
    return float(1.0 - res / max(tot, 1e-12))


def ppo_update(world, policy, critic, opt_p, opt_c, store: dict, y, adv: dict, ent_coef: float) -> dict:
    """PPO with a clipped objective for the policy and a Huber loss on the returns for the critic."""
    dev = world.device
    a_all = torch.as_tensor(adv["adv"], dtype=torch.float32, device=dev)
    ret = torch.as_tensor(adv["mc" if PL["critic_target"] == "monte_carlo" else "lam_return"], dtype=torch.float32, device=dev)
    nd, mb, clip = len(a_all), int(PL["minibatch"]), float(PL["clip"])
    params_p = [p for p in policy.parameters() if p.requires_grad]
    policy_on = True
    info = {"kl": 0.0, "epochs": 0, "drift": float("nan"), "critic_loss": 0.0, "ent": [0.0] * 4, "clip_share": 0.0}
    for epoch in range(int(PL["epochs"])):
        perm = torch.randperm(nd, device=dev)
        kls, c_loss, ents, clips = [], [], [], []
        for c0 in range(0, nd, mb):
            i = perm[c0:c0 + mb]
            bt = take(store, y, i)
            if policy_on:
                logp, ent, parts = policy.evaluate(world, bt)
                h_s, h_m, h_w, h_x, both, multi_x = parts[:6]
                diff = logp - bt["logp_old"]
                if epoch == 0 and c0 == 0:
                    info["drift"] = float(diff.detach().abs().max())
                ratio = diff.exp()
                loss = -torch.min(ratio * a_all[i], ratio.clamp(1.0 - clip, 1.0 + clip) * a_all[i]).mean() - ent_coef * ent.mean()
                opt_p.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params_p, float(PL["grad_clip"]))
                opt_p.step()
                kl = float(-diff.detach().mean())
                kls.append(kl)
                moved = ~bt["stay"]
                ents.append([float(h_s.detach().sum() / both.sum().clamp_min(1)), float(h_m.detach().sum() / moved.sum().clamp_min(1)),
                             float(h_w.detach().mean()), float(h_x.detach().sum() / multi_x.sum().clamp_min(1))])
                clips.append(float(((ratio.detach() - 1.0).abs() > clip).float().mean()))
                if kl > 2.0 * float(PL["kl_stop"]):
                    policy_on = False
            v = critic(world, bt)
            lc = F.huber_loss(v, ret[i])
            opt_c.zero_grad(set_to_none=True)
            lc.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), float(PL["grad_clip"]))
            opt_c.step()
            c_loss.append(float(lc.detach()))
        if kls:
            info["kl"], info["epochs"] = float(np.mean(kls)), epoch + 1
            info["ent"], info["clip_share"] = list(np.mean(ents, axis=0)), float(np.mean(clips))
            if info["kl"] > float(PL["kl_stop"]):
                policy_on = False
        info["critic_loss"] = float(np.mean(c_loss))
    return info


# ---------------------------------------------------------------------------
# Shares
# ---------------------------------------------------------------------------

def train_states() -> tuple:
    """The first and the last training road state. It stops if the range is not inside the training split."""
    lo, hi = (int(v) for v in TR["train_road_states"])
    train_ids, val_ids = multi.train_val_states()
    if not set(range(lo, hi + 1)) <= set(int(k) for k in train_ids):
        raise SystemExit(f"STOP. the road states {lo} to {hi} are not all training states of the world file")
    v0, v1 = (int(v) for v in VA["val_road_states"])
    if not set(range(v0, v1 + 1)) <= set(int(k) for k in val_ids) or set(range(lo, hi + 1)) & set(int(k) for k in val_ids):
        raise SystemExit(f"STOP. the validation road states of the world file do not agree with {v0} to {v1}")
    return lo, hi


def team_plan(instances: int, five_share: float) -> list:
    """The team count of each instance of one update. The first instances have 11 teams, the last have 5."""
    n5 = int(round(int(instances) * float(five_share)))
    if not 0 <= n5 <= instances:
        raise SystemExit("STOP. --five-team-share must be in 0 to 1")
    return [11] * (int(instances) - n5) + [5] * n5


def draw_shares(rng, update: int, instances: int, siblings: int, run_seed: int, n_maps: int, five_share: float) -> list:
    """The shares of one training update, from the generator of the learner. One share is one instance.

    Each instance has a = b = 1 and k = 1, a training map, a training road state, an unsafe row, a phone seed,
    a sample seed, an accuracy seed and a report draw (1 or more). The siblings of an instance share all of
    them. The action seed of the share is [run seed, update, share]. The message has no report accuracy
    (rule T5). The rollout process draws it inside world3_roads from the accuracy seed and does not keep it."""
    instances, siblings = int(instances), int(siblings)
    teams = team_plan(instances, five_share)
    lo, hi = train_states()
    u0, u1 = (int(v) for v in TR["unsafe_rows"])
    if u1 >= D3.UNSAFE_TEST_FIRST or u1 >= 500:
        raise SystemExit("STOP. the unsafe rows of the training are the rows 0 to 499")
    big = 2 ** 31 - 1
    i_map = rng.integers(0, int(n_maps), size=instances)
    i_road = rng.integers(lo, hi + 1, size=instances)
    i_uns = rng.integers(u0, u1 + 1, size=instances)
    phone, sample, acc = (rng.integers(0, big, size=instances) for _ in range(3))
    draw = rng.integers(1, big, size=instances)
    return [{"kind": "train", "world": WORLD, "update": int(update), "index": i, "teams": int(teams[i]),
             "siblings": siblings, "map": int(i_map[i]), "road": int(i_road[i]), "unsafe": int(i_uns[i]),
             "phone_seed": int(phone[i]), "sample_seed": int(sample[i]), "accuracy_seed": int(acc[i]),
             "draw": int(draw[i]), "a": float(W3.A), "b": float(W3.B), "k": float(W3.K_UNSAFE),
             "hours": float(CA["helicopter_hours"]), "seed": [int(run_seed), int(update), i]} for i in range(instances)]


def val_shares(pairs: list, teams: int, run_seed: int, update: int, with_ref: bool) -> list:
    """The shares of the validation campaigns of one team count. One campaign for each share. with_ref also
    runs the tuned rule on the campaign, in the same process."""
    return [{"kind": "val", "world": WORLD, "update": int(update), "index": i, "teams": int(teams), "siblings": 1,
             "map": int(m), "road": int(k), "with_ref": bool(with_ref), "hours": float(CA["helicopter_hours"]),
             "seed": [int(run_seed), 1000000 + int(update), 1000 * int(teams) + i]} for i, (m, k) in enumerate(pairs)]


def val_pairs(count: int = None) -> list:
    """The validation campaigns. The maps 300 to 335 with the road states 90 to 95."""
    count = int(VA["val_campaigns"]) if count is None else int(count)
    if int(PL["val_first_map"]) != int(VA["val_first_map"]):
        raise SystemExit("STOP. val_first_map of methods/planner_w3.yaml is not that of methods/planner_v6.yaml")
    pairs = [(int(m), int(k)) for m, k in P.val_pairs(count)]
    P.guard_pairs(pairs, "train")
    return pairs


def seed_all(seed) -> None:
    """Set the random streams of this process from the seed list of a share."""
    ss = np.random.SeedSequence([int(v) for v in seed])
    a, b = (int(v) for v in ss.generate_state(2, dtype=np.uint32))
    torch.manual_seed(a)
    np.random.seed(b)


class ShareRunner:
    """The runner of a rollout process (src/world2_roll.py). One object for each process. It holds the world,
    the map model and the policy. Each part of a campaign runs in this process. The map model, the inputs, the
    value of the tuned rule, the believed roads, the policy, the score and the rewards.

    `base` is a world object of world3_sim.start() (tests and the learner with --roll-port 0). None starts it."""

    def __init__(self, setup: dict, base=None):
        if setup.get("world") != WORLD:
            raise SystemExit(f"STOP. the setup of the learner has the world {setup.get('world')!r}, not {WORLD!r}")
        if base is None:
            torch.set_num_threads(1)
            base = SIM.start(threads=1)[2]
        self.base = base
        self.check = W3.check_process(base)
        thetas = {int(key): dict(v) for key, v in setup["thetas"].items()}
        self.world = WP.PlannerWorld(thetas, like=base)
        self.policy = WP.make_policy(self.world)
        self.wards = D3.load_wards(self.world.area)
        self.noise_y = False                               # tests. The campaign object then gets a map of noise

    def load(self, blob: bytes) -> None:
        self.policy.load_state_dict(torch.load(io.BytesIO(blob), map_location=self.world.device, weights_only=True), strict=True)
        self.policy.eval()

    def run(self, share: dict) -> tuple:
        if share.get("world") != WORLD:
            raise SystemExit(f"STOP. a share of the world {share.get('world')} came to a process of the world {WORLD}")
        if share["kind"] == "train":
            return self.train(share)
        if share["kind"] == "val":
            return self.validation(share)
        raise SystemExit(f"STOP. the kind of a share is train or val, not {share['kind']!r}")

    def campaign_y(self, y: np.ndarray, seed) -> np.ndarray:
        """The map that the campaign object gets. The true map, or noise in the leak test. The loop, the planner
        and the score of this module do not read it."""
        if not self.noise_y:
            return y
        return np.random.default_rng([987654321] + [int(v) for v in seed]).uniform(0.0, 1.0, size=y.shape)

    def train(self, share: dict) -> tuple:
        t0, c0 = time.perf_counter(), time.process_time()
        w, n = self.world, int(share["siblings"])
        if not 0 <= int(share["unsafe"]) < D3.UNSAFE_TEST_FIRST:
            raise SystemExit("STOP. a training share has an unsafe row from 900 up")
        y1 = w.load_maps("train")[int(share["map"])].astype("float64")
        y = np.tile(y1[None], (n, 1))
        info = D3.make_info(w.area, y, [int(share["unsafe"])] * n, [[int(share["phone_seed"])]] * n,
                            [[int(share["sample_seed"])]] * n, self.wards, kind="train")
        env = SIM.campaign(w, [int(share["road"])] * n, self.campaign_y(y, share["seed"]),
                           pool=np.full(n, float(share["hours"])), teams=int(share["teams"]), kind="train",
                           accuracy_seed=[int(share["accuracy_seed"])], draw=int(share["draw"]))
        t1 = time.perf_counter()
        seed_all(share["seed"])
        out = rollout(w, env, self.policy, info, greedy=False, keep=True,
                      weights=(float(share["a"]), float(share["b"]), float(share["k"])))
        store = {key: v.cpu().numpy() for key, v in out["store"].items()}
        store["y"] = out["y"].cpu().numpy()
        fall = out["S0"] - out["S"]
        causes = out["loop"]["causes"]
        summary = {"teams": int(share["teams"]), "S": out["S"].tolist(), "S0": out["S0"].tolist(),
                   "decisions": int(len(store["row"])),
                   "reward_sum": float(sum(float(r.sum()) for r in out["reward_decisions"])), "fall_sum": float(fall.sum()),
                   "negative_rewards": int(sum(int((r < 0).sum()) for r in out["reward_decisions"])),
                   "counts": counts_of(env, out["loop"]), "causes": {key: int(v.sum()) for key, v in causes.items()},
                   "timing": {key: float(v) for key, v in out["timing"].items()},
                   "world_timing": {key: float(v) for key, v in env.timing.items()},
                   "curve": out["curve_counts"], "seconds_setup": t1 - t0, "seconds_rewards": float(out["seconds_rewards"]),
                   "device": str(w.device), "wall_seconds": time.perf_counter() - t0,
                   "cpu_seconds": time.process_time() - c0}     # processor seconds of this process, for the timing record
        return store, summary

    def validation(self, share: dict) -> tuple:
        """One validation campaign with the greedy policy. With with_ref, also the tuned rule on the same
        campaign with the code of the tuning (world3_rule.RuleWorld and the untrained policy of study 1)."""
        w, teams = self.world, int(share["teams"])
        pairs = [(int(share["map"]), int(share["road"]))]
        P.guard_pairs(pairs, "train")
        summary = {"teams": teams, "device": str(w.device)}
        c0 = time.process_time()

        def one(world, policy) -> dict:
            env = SIM.make_env(world, pairs, teams=teams, pool=np.full(1, float(share["hours"])))
            info = D3.info_for(world.area, pairs, env.y, self.wards)
            res = rollout(world, env, policy, info, greedy=True)
            sc = res["score"]
            return {**{key: float(np.asarray(sc[key])[0]) for key in ("S",) + TERMS},
                    "counts": counts_of(env, res["loop"])}

        seed_all(share["seed"])
        summary.update(one(w, self.policy))
        if share.get("with_ref"):
            rule = R3.RuleWorld(w.thetas[teams], like=self.base)
            summary["ref"] = one(rule, WP.rule_policy(w, teams))
        summary["cpu_seconds"] = time.process_time() - c0
        return {"S": np.asarray([summary["S"]], dtype="float64")}, summary


def join_stores(parts: list, siblings: int, device) -> tuple:
    """Join the stores of the shares of one update in the order of the shares.

    Returns (store, y, inst). store has torch tensors on `device`. The campaign row of a decision of share i is
    i x siblings + its row in the share. y (campaigns, N) has the rows in that order. inst is the instance
    number of each decision (the index of its share), a numpy array."""
    keys = [key for key in parts[0] if key != "y"]
    for i, p in enumerate(parts):
        if [key for key in p if key != "y"] != keys:
            raise SystemExit(f"STOP. the store of share {i} has other keys than the store of share 0")
        if len(p["y"]) != siblings or (len(p["row"]) and int(p["row"].max()) >= siblings):
            raise SystemExit(f"STOP. the store of share {i} does not have {siblings} campaigns")
    counts = [len(p["row"]) for p in parts]
    store = {}
    for key in keys:
        if key == "row":
            z = np.concatenate([p["row"] + i * int(siblings) for i, p in enumerate(parts)])
        else:
            z = np.concatenate([p[key] for p in parts])
        store[key] = torch.as_tensor(z, device=device)
        for p in parts:
            del p[key]                                     # the memory holds one copy
    inst = np.concatenate([np.full(n, i, dtype="int64") for i, n in enumerate(counts)])
    y = torch.as_tensor(np.concatenate([p["y"] for p in parts]), device=device)
    return store, y, inst


def weights_blob(policy) -> bytes:
    """The weights of the policy as bytes, for the rollout processes."""
    buf = io.BytesIO()
    torch.save({key: v.detach().cpu() for key, v in policy.state_dict().items()}, buf)
    return buf.getvalue()


class InlineServer:
    """The share server for --roll-port 0. It runs each share inside the process of the learner, with the same
    runner code as a rollout process. For tests and small runs."""

    def __init__(self, setup: dict, base, log=log):
        self.setup, self.base, self.log = setup, base, log
        self.runner, self.have = None, None

    def start(self) -> "InlineServer":
        return self

    def count(self) -> int:
        return 1

    def run(self, shares: list, version, weights: bytes, tick=None) -> dict:
        t0 = time.time()
        if self.runner is None:
            self.runner = ShareRunner(self.setup, base=self.base)
        if version != self.have:
            self.runner.load(weights)
            self.have = version
        stores, summaries, seconds = [], [], []
        for share in shares:
            t1 = time.perf_counter()
            store, summary = self.runner.run(share)
            seconds.append(time.perf_counter() - t1)
            stores.append(store)
            summaries.append(dict(summary, host="inline", pid=os.getpid(), tag="inline", pack_seconds=0.0, rss_mb=0.0))
        return {"stores": stores, "summaries": summaries, "seconds": seconds, "by": [0] * len(shares),
                "hosts": {"inline": len(shares)}, "wall": time.time() - t0, "unpack_seconds": 0.0, "bytes": 0,
                "stats": {"given": len(shares), "again_late": 0, "again_lost": 0, "dropped": 0, "failed": 0}}

    def close(self) -> None:
        pass


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def best_row(val_log: list):
    """The validation row of best.pt (plan section 8). The lowest mean score with 11 teams among the rows that
    are not worse than the tuned rule with 5 teams. If none exists, the lowest mean of the two team counts.
    A run with one team count takes the lowest score."""
    if not val_log:
        return None
    if "score_K5" not in val_log[0] or "score" not in val_log[0]:
        key = "score" if "score" in val_log[0] else "score_K5"
        return min(val_log, key=lambda r: r[key])
    ok = [r for r in val_log if r["score_K5"] <= r["score_rule_K5"] * (1.0 + 1e-9)]
    if ok:
        return min(ok, key=lambda r: r["score"])
    return min(val_log, key=lambda r: 0.5 * (r["score"] + r["score_K5"]))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Training of the planner of the third world")
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--instances", type=int, default=int(TR["instances"]))
    ap.add_argument("--siblings", type=int, default=int(TR["siblings"]))
    ap.add_argument("--five-team-share", type=float, default=float(TR["five_team_share"]))
    ap.add_argument("--updates", type=int, default=int(TR["updates"]))
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument("--extend", type=int, default=0,
                    help="add this count of updates to the run of --tag as a new segment (a new warm-up and decay). "
                         "Give the other options of the first command. After a stop, continue with the command without --extend")
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None, help="top of the learning rate, after the warm-up")
    ap.add_argument("--lr-end", type=float, default=None, help="end of the learning rate")
    ap.add_argument("--warmup", type=int, default=None, help="updates of the linear warm-up")
    ap.add_argument("--entropy", type=float, default=None, help="start of the entropy bonus")
    ap.add_argument("--entropy-end", type=float, default=None, help="end of the entropy bonus")
    ap.add_argument("--validate-every", type=int, default=int(TR["validate_every"]))
    ap.add_argument("--val-campaigns", type=int, default=int(VA["val_campaigns"]))
    ap.add_argument("--no-validation", action="store_true")
    ap.add_argument("--early-stop", type=int, default=0,
                    help="stop after this count of validations in a row with no new best 11 team score. 0 is off")
    ap.add_argument("--roll-port", type=int, default=5555, help="port of the share server. 0 runs the shares in this process")
    ap.add_argument("--roll-local", type=int, default=None, help="rollout processes on this pod. Default, its processors")
    ap.add_argument("--roll-device", default="gpu", choices=("cpu", "gpu"))
    ap.add_argument("--roll-key", default="/root/roll_w3.key")
    ap.add_argument("--roll-min-wait", type=float, default=240.0)
    ap.add_argument("--rule", default="pure", choices=("pure", "tuned"),
                    help="base of the planner. pure (default) is the pure greedy rule. tuned reads the old tuned files")
    ap.add_argument("--if-absent", default=None, choices=("stop", "start"))
    ap.add_argument("--theta-folder", default=None)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    return ap


def settings_of(args, world, sv: dict) -> dict:
    """The settings that a state file fixes. A continued run must have the same values."""
    return {"world": WORLD, "seed": args.seed, "instances": args.instances, "siblings": args.siblings,
            "updates": args.updates, "five_team_share": args.five_team_share, "validate_every": args.validate_every,
            "val_campaigns": args.val_campaigns, "no_validation": bool(args.no_validation),
            "early_stop": int(args.early_stop), "schedule": dict(sv),
            "thetas": {str(key): world.thetas[key] for key in sorted(world.thetas)},
            "helicopter_hours": float(CA["helicopter_hours"]), "method": WP.METHOD_NAME, "base_method": P.METHOD,
            "training": {key: PL[key] for key in ("gae_lambda", "bucket_hours", "clip", "epochs", "minibatch",
                                                    "grad_clip", "kl_stop", "return_scale",
                                                    "critic_lr_factor", "critic_target")},
            "critic_base": float(CRITIC_BASE)}


def train(args, base=None) -> dict:
    """Train the planner with shares. This process is the learner. It opens the share server, starts the local
    rollout processes and makes the PPO update. Rollout pods can join and leave at any update.
    `base` is the world object of world3_sim.start() (None starts the process).
    Returns a dictionary with the folder of the run, the state and the flag done."""
    import world2_roll as RL                                # the share server. It reads no world
    out_dir = (OUT if args.out is None else Path(args.out)) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    extend = int(args.extend)
    if extend < 0:
        raise SystemExit("STOP. --extend must be 0 or more")
    if extend == 0 and (out_dir / "DONE.json").exists():
        log(f"run {args.tag}. DONE.json exists. Nothing to do")
        return {"out": out_dir, "done": True, "st": None}
    lock = out_dir / "RUNNING.pid"
    if lock.exists() and os.name == "posix":
        try:
            other = int(lock.read_text().strip())
            if other != os.getpid():
                os.kill(other, 0)
                raise SystemExit(f"STOP. run {args.tag} is active in process {other}. A second process with this "
                                 f"tag is not permitted")
        except (ValueError, ProcessLookupError):
            pass
    lock.write_text(str(os.getpid()))
    if base is None:
        base = SIM.start(threads=args.threads)[2]
    W3.check_process(base)
    if args.rule == "pure":
        thetas = R3.pure_thetas()
        log("the base of the planner is the pure greedy rule (world3_rule.PURE)")
    else:
        thetas = R3.load_thetas(folder=None if args.theta_folder is None else Path(args.theta_folder),
                                if_absent=args.if_absent, log=log)
    w = WP.PlannerWorld(thetas, like=base)
    dev = w.device
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    policy, critic = WP.make_policy(w), CriticW3().to(dev)
    sv = schedule_values(args)
    opt_p = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad], lr=sv["lr"])
    opt_c = torch.optim.Adam(critic.parameters(), lr=sv["lr"])
    settings = settings_of(args, w, sv)
    state_file = out_dir / "state.pt"
    st = {"update": 0, "elapsed": 0.0, "train_log": [], "val_log": [], "best_update": -1, "ref": {},
          "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if state_file.exists():
        ck = torch.load(state_file, map_location="cpu", weights_only=False)
        if ck.get("method_name") != WP.METHOD_NAME:
            raise SystemExit(f"STOP. {state_file} is not a state file of {WP.METHOD_NAME}")
        same = lambda d: json.dumps(d, sort_keys=True, default=str)
        if same(ck["settings"]) != same(settings):
            diff = sorted(key for key in set(settings) | set(ck["settings"])
                          if same(ck["settings"].get(key)) != same(settings.get(key)))
            raise SystemExit(f"STOP. the state file of run {args.tag} has other settings than this command. Keys {diff}")
        policy.load_state_dict(ck["policy"])
        critic.load_state_dict(ck["critic"])
        opt_p.load_state_dict(ck["opt_p"])
        opt_c.load_state_dict(ck["opt_c"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        if ck.get("cuda_rng") is not None and str(dev) != "cpu":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        st = ck["st"]
        log(f"run {args.tag}. continue after update {st['update']} ({st['elapsed'] / 60:.1f} minutes of the run are done)")
    elif extend > 0:
        raise SystemExit(f"STOP. --extend needs the state file {state_file}. Start the run first without --extend")
    st.setdefault("segments", [{"start": 0, "end": int(args.updates)}])
    if extend > 0:
        last = st["segments"][-1]
        if st["update"] < int(last["end"]):
            log(f"run {args.tag}. segment {len(st['segments'])} stops at update {st['update']} of {last['end']}")
            last["end"] = int(st["update"])
        st["segments"].append({"start": int(st["update"]), "end": int(st["update"]) + extend,
                               "added_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        done_file = out_dir / "DONE.json"
        if done_file.exists():
            done_file.replace(out_dir / f"DONE_u{int(st['update']):04d}.json")
        log(f"run {args.tag}. new segment {len(st['segments'])}. updates {st['update'] + 1} to {st['update'] + extend}. "
            f"The warm-up starts from the end learning rate. After a stop, the command without --extend continues it")
    segments = st["segments"]
    seg_start = int(segments[-1]["start"])
    instances, siblings = int(args.instances), int(args.siblings)
    b = instances * siblings
    U, every = int(segments[-1]["end"]), int(args.validate_every)
    pairs = val_pairs(args.val_campaigns)
    n_maps = len(w.load_maps("train"))
    teams_val = sorted(set(team_plan(instances, args.five_team_share)), reverse=True)
    setup = {"runner": "world3_train:ShareRunner", "world": WORLD, "code": RL.code_digest(),
             "argv": ["world3_train.py", "--device", str(args.roll_device), "--threads", "1"],
             "thetas": {str(key): dict(v) for key, v in w.thetas.items()}}
    inline = int(args.roll_port) == 0
    if inline:
        server, local, n_local = InlineServer(setup, base, log=log), None, 0
    else:
        key_file = Path(args.roll_key)
        server = RL.Server(args.roll_port, RL.read_key(key_file, create=True), setup,
                           min_wait=float(args.roll_min_wait), log=log).start()
        n_local = RL.processors() if args.roll_local is None else int(args.roll_local)
        local = RL.Local(n_local, f"127.0.0.1:{args.roll_port}", key_file, tag="local", out_dir=out_dir / "roll_logs", log=log)
    counts = WP.count_parameters(policy)
    n_seg = max(U - seg_start, 1)
    lr_show = [schedule_at(seg_start + u, segments, sv)[0] for u in (1, min(max(sv["warmup"], 1), n_seg), max(n_seg // 2, 1), n_seg)]
    log(f"run {args.tag}. world {WORLD}, seed {args.seed}, {U} updates, {b} campaigns for each update ({instances} "
        f"instances x {siblings} siblings, {team_plan(instances, args.five_team_share).count(5)} instances with 5 teams), "
        f"device {dev}, " + ("shares inside this process" if inline else f"{n_local} local rollout processes on "
        f"{args.roll_device}, share server on port {args.roll_port}") + f", policy {counts['total']:,} parameters, critic "
        f"{sum(p.numel() for p in critic.parameters()):,} parameters, code {setup['code'][:12]}")
    log(f"run {args.tag}. learning rate of segment {len(segments)}. first update {lr_show[0]:.3g}, end of the warm-up {lr_show[1]:.3g}, middle "
        f"{lr_show[2]:.3g}, last update {lr_show[3]:.3g}. entropy bonus {sv['entropy']:g} to {sv['entropy_end']:g}")
    limit = float("inf") if args.hours is None else float(args.hours) * 3600.0
    t_proc, base_elapsed = time.time(), float(st["elapsed"])

    def save_state() -> None:
        st["elapsed"] = base_elapsed + time.time() - t_proc
        save_atomic({"policy": policy.state_dict(), "critic": critic.state_dict(), "opt_p": opt_p.state_dict(),
                     "opt_c": opt_c.state_dict(), "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state() if str(dev) != "cpu" else None, "st": st,
                     "settings": settings, "method_name": WP.METHOD_NAME}, state_file)

    def tick() -> None:
        """Start a lost local rollout process again. Stop the run if no rollout process can work."""
        if local is None:
            return
        local.ensure()
        if local.fatal is not None and server.count() == 0:
            raise SystemExit(f"STOP. no rollout process is left. {local.fatal}. The state file keeps the last "
                             f"complete update. Start the same command again")

    def model_sum() -> float:
        """The sum of the absolute weights of the map model. The map model is frozen, so the value must be
        equal after each update."""
        return float(sum(p.detach().double().abs().sum() for p in w.model.parameters()))

    model_sum0 = model_sum()
    ids = {id(p) for p in w.model.parameters()}
    if any(id(p) in ids for opt in (opt_p, opt_c) for group in opt.param_groups for p in group["params"]):
        raise SystemExit("STOP. an optimizer holds a weight of the map model. The map model is frozen")
    blob_of = {"version": None, "blob": None}

    def blob_now() -> bytes:
        if blob_of["version"] != st["update"]:
            blob_of["version"], blob_of["blob"] = st["update"], weights_blob(policy)
        return blob_of["blob"]

    def mean_counts(summaries: list) -> dict:
        return {key: float(np.mean(np.concatenate([np.asarray(s["counts"][key]).reshape(-1) for s in summaries])))
                for key in summaries[0]["counts"]}

    def do_validation(update: int) -> None:
        t0 = time.time()
        blob = blob_now()
        row = {"update": update, "wall_s": base_elapsed + time.time() - t_proc}
        for teams in teams_val:
            key = str(teams)
            first = key not in st["ref"]
            res = server.run(val_shares(pairs, teams, args.seed, update, with_ref=first), st["update"], blob, tick=tick)
            sm = res["summaries"]
            if first:
                st["ref"][key] = {name: [x["ref"][name] for x in sm] for name in ("S",) + TERMS}
                st["ref"][key]["surveys"] = float(np.mean([x["ref"]["counts"]["surveys"][0] for x in sm]))
                log(f"  {args.rule} rule on {len(pairs)} validation campaigns with {teams} teams. mean S "
                    f"{np.mean(st['ref'][key]['S']):,.0f}")
            s, r = np.array([x["S"] for x in sm]), np.asarray(st["ref"][key]["S"])
            pr = P.paired(s, r)
            cs = mean_counts(sm)
            val = {"score": float(s.mean()), "score_rule": float(r.mean()), "diff_rule": float(pr["diff"]),
                   "percent_rule": float(pr["percent"]), "wins_rule": int(pr["wins"]), "p_rule": float(pr["p"]),
                   "largest_diff_rule": float(np.abs(s - r).max()),
                   **{name: float(np.mean([x[name] for x in sm])) for name in TERMS},
                   **{name + "_rule": float(np.mean(st["ref"][key][name])) for name in TERMS},
                   **{f"count_{name}": v for name, v in cs.items()}, "seconds_shares": float(res["wall"]),
                   "cpu_seconds_shares": float(sum(x["cpu_seconds"] for x in sm))}
            row.update({(name if teams == 11 else f"{name}_K{teams}"): v for name, v in val.items()})
        WP.save(out_dir / f"u{update:04d}.pt", policy, w, update=update, validation=row, tag=args.tag,
                critic=critic.state_dict())
        st["val_log"].append(row)
        best = best_row(st["val_log"])
        if best["update"] != st["best_update"]:
            st["best_update"] = int(best["update"])
            shutil.copyfile(out_dir / f"u{int(best['update']):04d}.pt", out_dir / "best.pt")
        for old in st["val_log"]:
            old["best"] = bool(old["update"] == st["best_update"])
        row["seconds"] = time.time() - t0
        pd.DataFrame(st["val_log"]).to_csv(out_dir / "validation.csv", index=False)
        main = "" if 11 in teams_val else "_K5"
        five = (f", 5 teams {row['score_K5']:,.0f} against {row['score_rule_K5']:,.0f} ({row['percent_rule_K5']:+.2f} percent)"
                if 11 in teams_val and 5 in teams_val else "")
        log(f"  validation at update {update}. S {row['score' + main]:,.0f}, {args.rule} rule {row['score_rule' + main]:,.0f}, "
            f"difference {row['diff_rule' + main]:+,.0f} ({row['percent_rule' + main]:+.2f} percent), wins "
            f"{row['wins_rule' + main]} of {len(pairs)}, largest difference of one campaign "
            f"{row['largest_diff_rule' + main]:.3g}{five}{'  (best)' if row['best'] else ''}  ({row['seconds']:.0f} s)")

    def no_gain() -> int:
        """Count of the last validations in a row with no new lowest score of the main team count."""
        key = "score" if 11 in teams_val else "score_K5"
        scores = [r[key] for r in st["val_log"] if r["update"] >= seg_start]   # the validations of this segment
        at = int(np.argmin(scores)) if scores else 0
        return len(scores) - 1 - at

    try:
        if extend > 0:
            save_state()                                    # the state file records the new segment at once
        if st["update"] == 0 and not st["val_log"] and not args.no_validation:
            do_validation(0)
            save_state()
        stopped_early = False
        while (st["update"] < U and base_elapsed + time.time() - t_proc < limit
               and (args.max_updates is None or st["update"] < args.max_updates)):
            if args.early_stop > 0 and not args.no_validation and no_gain() >= int(args.early_stop):
                stopped_early = True
                break
            t_up, c_up = time.time(), time.process_time()
            update = st["update"] + 1
            lr, ent_coef = schedule_at(update, segments, sv)
            for opt, factor in ((opt_p, 1.0), (opt_c, float(PL["critic_lr_factor"]))):
                for group in opt.param_groups:
                    group["lr"] = lr * factor
            if str(dev) != "cpu":
                torch.cuda.reset_peak_memory_stats()
            shares = draw_shares(rng, update, instances, siblings, args.seed, n_maps, args.five_team_share)
            res = server.run(shares, st["update"], blob_now(), tick=tick)
            sm = res["summaries"]
            t0 = time.time()
            store, y, inst = join_stores(res["stores"], siblings, dev)
            res["stores"] = None
            t_join = time.time() - t0
            nd = len(store["reward"])
            t0 = time.time()
            with torch.no_grad():
                value = torch.cat([critic(w, take(store, y, slice(c0, c0 + 2048))) for c0 in range(0, nd, 2048)]).cpu().numpy().astype("float64")
            adv = advantages(store, value, b, W3.CLOCK, inst)
            # Log value. The share of the start input of the critic that fits the returns of this update best.
            x_fit = store["tglob"][:, 1].cpu().numpy().astype("float64") * (CRITIC_SCALE / float(PL["return_scale"]))
            base_fit = float((adv["mc"] * x_fit).sum() / max(float((x_fit * x_fit).sum()), 1e-12))
            t_adv = time.time() - t0
            t0 = time.time()
            info = ppo_update(w, policy, critic, opt_p, opt_c, store, y, adv, ent_coef)
            t_ppo = time.time() - t0
            if model_sum() != model_sum0:
                raise SystemExit(f"STOP. the weights of the map model changed in update {update}. The map model is "
                                 f"frozen. The state file keeps the last good update")
            seconds = time.time() - t_up
            S = np.concatenate([np.asarray(x["S"]) for x in sm])
            S0 = np.concatenate([np.asarray(x["S0"]) for x in sm])
            by_teams = {k: float(np.mean(np.concatenate([np.asarray(x["S"]) for x in sm if x["teams"] == k])))
                        for k in sorted({x["teams"] for x in sm}, reverse=True)}
            cs = mean_counts(sm)
            parts = {key: float(sum(x["timing"][key] for x in sm)) for key in sm[0]["timing"]}
            wparts = {key: float(sum(x["world_timing"][key] for x in sm)) for key in sm[0]["world_timing"]}
            causes = {key: int(sum(x["causes"][key] for x in sm)) for key in sm[0]["causes"]}
            fall, rsum = float(sum(x["fall_sum"] for x in sm)), float(sum(x["reward_sum"] for x in sm))
            cpu_s = float(sum(res["seconds"]))
            sec_by = {k: float(np.mean([s for s, x in zip(res["seconds"], sm) if x["teams"] == k])) for k in by_teams}
            cpu_by = {k: float(np.mean([x["cpu_seconds"] for x in sm if x["teams"] == k])) for k in by_teams}
            cpu_learner = time.process_time() - c_up        # processor seconds of the learner process in this update
            roll_digest = hashlib.sha256(json.dumps(
                [[x["S"], x["S0"], x["decisions"], x["reward_sum"], x["fall_sum"]] for x in sm]).encode("ascii")).hexdigest()[:16]
            rss = [float(x.get("rss_mb", 0.0)) for x in sm]
            row = {"update": update, "rollout_digest": roll_digest, "teams": "/".join(str(k) for k in by_teams),
                   "wall_s": base_elapsed + time.time() - t_proc, "seconds": seconds, "seconds_rollout": res["wall"],
                   "seconds_unpack": res["unpack_seconds"], "seconds_join": t_join, "seconds_value": t_adv,
                   "seconds_ppo": t_ppo, "share_seconds_sum": cpu_s, "share_seconds_median": float(np.median(res["seconds"])),
                   **{f"share_seconds_K{k}": v for k, v in sec_by.items()},
                   **{f"share_cpu_seconds_K{k}": v for k, v in cpu_by.items()},
                   "share_cpu_seconds_sum": float(sum(x["cpu_seconds"] for x in sm)), "learner_cpu_seconds": cpu_learner,
                   **{f"decisions_K{k}": int(sum(x["decisions"] for x in sm if x["teams"] == k)) for k in by_teams},
                   "setup_seconds_sum": float(sum(x["seconds_setup"] for x in sm)),
                   "reward_seconds_sum": float(sum(x["seconds_rewards"] for x in sm)),
                   "pack_seconds_sum": float(sum(x["pack_seconds"] for x in sm)), "store_mb": res["bytes"] / 2 ** 20,
                   "rollout_processes": server.count(), "hosts": json.dumps(res["hosts"]),
                   "rollout_devices": json.dumps(sorted({x["device"] for x in sm})),
                   "shares_again_late": res["stats"]["again_late"], "shares_again_lost": res["stats"]["again_lost"],
                   "campaigns": b, "campaigns_per_hour": b * 3600.0 / seconds,
                   "gpu_gb": float(torch.cuda.max_memory_allocated() / 2 ** 30) if str(dev) != "cpu" else 0.0,
                   "rollout_rss_mb_max": max(rss),
                   "rollout_parts": json.dumps({key: round(v, 1) for key, v in parts.items()}),
                   "world_parts": json.dumps({key: round(v, 1) for key, v in wparts.items()}),
                   "decisions": nd, "score_sampled": float(S.mean()), "score_sampled_sd": float(S.std()),
                   **{f"score_sampled_K{k}": v for k, v in by_teams.items()}, "score_no_survey": float(S0.mean()),
                   "reward_sum_error": abs(rsum - fall) / abs(fall),
                   "negative_rewards": int(sum(x["negative_rewards"] for x in sm)),
                   **{"cause_" + key.replace(" ", "_"): v for key, v in causes.items()},
                   **{f"prior_{key}": float(v.detach()) for key, v in policy.prior.items()},
                   **{f"norm_{key}": float(torch.sqrt(v.weight.detach().pow(2).sum() + v.bias.detach().pow(2).sum()))
                      for key, v in policy.last_layers().items()},
                   "ev_bucket": explained(adv["mc"], value, adv["bucket"]), "ev_all": explained(adv["mc"], value),
                   "critic_base": float(critic.base.detach()), "critic_loss": info["critic_loss"],
                   "critic_base_fit": base_fit, "entropy_stay": info["ent"][0], "entropy_move": info["ent"][1], "entropy_pointer": info["ent"][2],
                   "entropy_transport": info["ent"][3], "kl": info["kl"], "ppo_epochs": info["epochs"],
                   "clip_share": info["clip_share"], "logp_drift": info["drift"],
                   **{f"count_{key}": v for key, v in cs.items()},
                   "adv_sd_raw": float(np.std(adv["raw"]) * float(PL["return_scale"])),
                   "learning_rate": lr, "entropy_bonus": ent_coef, "segment": len(segments),
                   "policy_sum": float(sum(p.detach().double().abs().sum() for p in policy.parameters())),
                   "map_model_sum": model_sum0}
            st["train_log"].append(row)
            st["update"] = update
            pd.DataFrame(st["train_log"]).to_csv(out_dir / "train_log.csv", index=False)
            log(f"update {update:3d}. sampled S " + ", ".join(f"{k} teams {v:,.0f}" for k, v in by_teams.items())
                + f", {nd} decisions, critic EV {row['ev_bucket']:.2f} in buckets, KL {row['kl']:.4f} in "
                f"{row['ppo_epochs']} epochs, learning rate {lr:.3g}, {seconds:.0f} s (campaigns {res['wall']:.0f} s on "
                f"{row['rollout_processes']} processes {res['hosts']}, unpack {res['unpack_seconds']:.1f} s, join "
                f"{t_join:.1f} s, values {t_adv:.1f} s, PPO {t_ppo:.0f} s), stores {row['store_mb']:.0f} MB, GPU "
                f"{row['gpu_gb']:.1f} GB")
            log(f"  processor seconds of the shares {cpu_s:.0f} (" + ", ".join(f"{k} teams {v:.1f} s" for k, v in sec_by.items())
                + " for each share; processor seconds " + ", ".join(f"{k} teams {v:.1f}" for k, v in cpu_by.items())
                + "). Loop parts. " + ", ".join(f"{key} {v:.1f}" for key, v in parts.items() if key != "belief_calls")
                + f", rewards {row['reward_seconds_sum']:.1f}, setup {row['setup_seconds_sum']:.1f}, pack "
                f"{row['pack_seconds_sum']:.1f}. Reward sum error {row['reward_sum_error']:.2e}. Decisions after a missed "
                f"block {causes.get(L3.MISSED_BLOCK, 0)}, after a wait {causes.get(L3.WAIT_END, 0)}. Shares given again. "
                f"late {row['shares_again_late']}, lost {row['shares_again_lost']}")
            if not all(math.isfinite(row[key]) for key in ("score_sampled", "kl", "critic_loss", "entropy_move", "entropy_pointer")):
                raise SystemExit(f"STOP. a value of update {update} is not finite. The state file keeps the last good update")
            del store, res, adv, y
            if str(dev) != "cpu":
                torch.cuda.empty_cache()
            if update % every == 0 and not args.no_validation:
                do_validation(update)
            save_state()
        if st["update"] < U and not stopped_early:
            why = "the limit --max-updates" if args.max_updates is not None and st["update"] >= args.max_updates else "the time limit --hours"
            log(f"run {args.tag}. stop after {st['update']} of {U} updates ({why}). The run is not complete. "
                f"The same command without --extend continues it")
            return {"out": out_dir, "done": False, "st": st}
        if stopped_early:
            log(f"run {args.tag}. early stop after update {st['update']}. {int(args.early_stop)} validations in a row "
                f"gave no new best score")
        if not args.no_validation and (not st["val_log"] or st["val_log"][-1]["update"] != st["update"]):
            do_validation(st["update"])
        save_state()
        best = best_row(st["val_log"]) or {}
        done = {"tag": args.tag, "world": WORLD, "seed": args.seed, "updates": st["update"], "updates_planned": U, "segments": segments,
                "early_stop": bool(stopped_early), "campaigns_per_update": b,
                "wall_hours": float(base_elapsed + time.time() - t_proc) / 3600.0, "started_utc": st["started_utc"],
                "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "mean_seconds_per_update": float(np.mean([r["seconds"] for r in st["train_log"]])) if st["train_log"] else None,
                "best_update": best.get("update"), "best_validation_score": best.get("score"),
                "validation_score_tuned_rule": best.get("score_rule"), "best_validation_row": best, "settings": settings,
                "note": "A negative difference means that the trained planner has a lower (better) score than the tuned rule."}
        (out_dir / "DONE.json").write_text(json.dumps(done, indent=1, default=str), encoding="utf-8")
        log(f"run {args.tag}. complete after {st['update']} updates. Best validation score {done['best_validation_score']} "
            f"at update {done['best_update']}. DONE.json written")
        return {"out": out_dir, "done": True, "st": st}
    finally:
        server.close()
        if local is not None:
            local.stop()
        try:
            if lock.exists() and lock.read_text().strip() == str(os.getpid()):
                lock.unlink()
        except OSError:
            pass


def main() -> None:
    args = parser().parse_args(ARGV[1:])
    log(f"world3_train. device option {args.device}, torch threads {args.threads}, processors of the machine {os.cpu_count()}")
    train(args)


if __name__ == "__main__":
    main()
