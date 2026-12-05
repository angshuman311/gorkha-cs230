"""Pointer-attention building blocks."""

import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy import stats

import tnp
from env import BUDGET, Campaign, StudyArea

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROCESSED = ROOT / CFG["paths"]["processed"]
RESULTS = ROOT / CFG["paths"]["results"]
R = CFG["router"]
CHECKPOINT = PROCESSED / "router.pt"
STATE = PROCESSED / "router_training_state_v4.pt"
DEVICE = tnp.DEVICE
UNREACHABLE_HOURS = BUDGET        # input value for a ward without a path (the action mask removes the ward)


class Policy(nn.Module):
    """Attention encoder over the wards and a pointer decoder (Kool et al.)."""

    def __init__(self, x_dim: int):
        super().__init__()
        d = R["d_model"]
        # Input of each ward: x, TNP mean, TNP std, surveyed flag, log(n), travel cost from the team (budget
        # hours / 10), and the survey time of the ward (hours / 10).
        self.embed = nn.Linear(x_dim + 6, d)
        layer = nn.TransformerEncoderLayer(d, R["heads"], R["feed_forward"], dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, R["layers"], enable_nested_tensor=False)
        # Decoder context: mean of the ward embeddings, embedding of the current ward, remaining hours / 100.
        self.context = nn.Linear(2 * d + 1, d)
        self.glimpse = nn.MultiheadAttention(d, R["heads"], batch_first=True)
        self.query = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)

    def forward(self, ward_input, valid, current, remaining, feasible) -> torch.Tensor:
        """Log-probability of each ward as the next ward. Shape (B, N). An infeasible ward has -inf."""
        d = R["d_model"]
        h = self.encoder(self.embed(ward_input), src_key_padding_mask=~valid)
        mean = (h * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        here = h[torch.arange(len(h), device=h.device), current]
        ctx = self.context(torch.cat([mean, here, remaining.unsqueeze(-1) / BUDGET], dim=-1)).unsqueeze(1)
        glimpse, _ = self.glimpse(ctx, h, h, key_padding_mask=~feasible, need_weights=False)
        logit = (self.query(glimpse) @ self.key(h).transpose(1, 2)).squeeze(1) / math.sqrt(d)
        logit = R["logit_clip"] * torch.tanh(logit)
        return torch.log_softmax(logit.masked_fill(~feasible, float("-inf")), dim=-1)


def ward_inputs(env: Campaign, x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    """The input of each ward for the current step (computed again at each step)."""
    travel = np.where(np.isfinite(env.travel_from_current()), env.travel_from_current(), UNREACHABLE_HOURS)
    extra = np.stack([mean, std, env.surveyed.astype("float64"), np.log(np.maximum(env.weight, 1.0)),
                      travel / R["travel_scale_hours"], env.survey / R["travel_scale_hours"]], axis=-1)
    extra[~env.valid] = 0.0
    return torch.as_tensor(np.concatenate([x, extra], axis=-1), dtype=torch.float32, device=DEVICE)


def rollout(policy: Policy, model: tnp.TNP, area: StudyArea, districts: list, starts: np.ndarray,
            y_all: np.ndarray, greedy: bool, record: bool = False) -> tuple:
    """Run a batch of campaigns with the TNP map and the policy.

    Returns the environment and the sum of the log-probabilities of the chosen wards of each
    campaign. With `record`, the third value has the TNP map of each step for the calibration.
    """
    env = Campaign(area, districts, starts, y_all)
    x = np.zeros((env.b, env.n_max, area.x.shape[1]), dtype="float32")
    x[env.valid] = area.x[env.ward[env.valid]]
    log_prob = torch.zeros(env.b, device=DEVICE)
    entropy = torch.zeros(env.b, device=DEVICE)
    snapshots = []

    def estimate():
        mean, std = tnp.predict(model, x, env.y * env.surveyed, env.surveyed, env.valid)
        if record:
            snapshots.append((BUDGET - env.remaining.copy(), mean.copy(), std.copy(), env.surveyed.copy()))
        env.observe(mean)
        return mean, std

    mean, std = estimate()
    while True:
        env.close()
        if env.done.all():
            break
        feasible = env.feasible()
        active = feasible.any(axis=1)
        mask = torch.as_tensor(feasible, device=DEVICE)
        mask[~torch.as_tensor(active, device=DEVICE), 0] = True          # a finished campaign needs one open entry
        logp = policy(ward_inputs(env, x, mean, std), torch.as_tensor(env.valid, device=DEVICE),
                      torch.as_tensor(env.current, device=DEVICE),
                      torch.as_tensor(env.remaining, dtype=torch.float32, device=DEVICE), mask)
        action = logp.argmax(dim=-1) if greedy else torch.distributions.Categorical(logits=logp).sample()
        chosen = logp.gather(1, action.unsqueeze(1)).squeeze(1)
        live = torch.as_tensor(active, dtype=torch.float32, device=DEVICE)
        log_prob = log_prob + chosen * live
        if not greedy:
            prob = logp.exp()
            entropy = entropy - (prob * logp.masked_fill(~mask, 0.0)).sum(dim=-1) * live
        env.step(action.cpu().numpy())
        mean, std = estimate()
    env.entropy = entropy
    return env, log_prob, snapshots


def sample_episodes(rng, area: StudyArea, n_maps: int, count: int) -> tuple:
    """Episodes: map, district (uniform), and start ward (headquarters ward with probability 0.5)."""
    names = list(area.index)
    map_idx = rng.integers(0, n_maps, size=count)
    districts = [names[k] for k in rng.integers(0, len(names), size=count)]
    starts = np.zeros(count, dtype="int64")
    for i, d in enumerate(districts):
        others = area.reachable_starts(d)
        use_hq = rng.random() < R["hq_start_probability"] or len(others) == 0
        starts[i] = area.hq[d] if use_hq else rng.choice(others)
    return map_idx, districts, starts


@torch.no_grad()
def greedy_returns(policy, model, area, maps, episodes) -> np.ndarray:
    map_idx, districts, starts = episodes
    policy.eval()
    env, _, _ = rollout(policy, model, area, districts, starts, maps[map_idx], greedy=True)
    policy.train()
    return env.ret.copy()


def train() -> None:
    torch.manual_seed(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"])
    area = StudyArea()
    model = tnp.load_model()
    maps = np.load(PROCESSED / "shaking_damage_train.npy")
    val_maps = np.load(PROCESSED / "shaking_damage_val.npy")
    val_episodes = sample_episodes(np.random.default_rng(CFG["shaking_damage"]["seed_val"]), area, len(val_maps),
                                   R["baseline_episodes"])

    policy = Policy(area.x.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(policy.parameters(), lr=R["learning_rate"])
    # Standard methods against a plateau (DEVIATIONS.md, C2). The learning rate goes down by a factor
    # when the validation return has no gain for some epochs. The training stops when the learning
    # rate is at its minimum and there is still no gain.
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=R["lr_factor"], patience=R["lr_patience"],
                                                       min_lr=R["lr_min"])
    stale = 0
    baseline = copy.deepcopy(policy)
    log, best, first_epoch = [], -float("inf"), 1
    if STATE.exists():                                   # continue a stopped run
        s = torch.load(STATE, map_location=DEVICE, weights_only=False)
        policy.load_state_dict(s["policy"]); baseline.load_state_dict(s["baseline"]); opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"]); stale = s["stale"]
        rng.bit_generator.state = s["rng"]
        torch.set_rng_state(s["torch_rng"]); torch.cuda.set_rng_state_all(s["cuda_rng"])
        log, best, first_epoch = s["log"], s["best"], s["epoch"] + 1
        print(f"continue at epoch {first_epoch}", flush=True)
    baseline_val = greedy_returns(baseline, model, area, val_maps, val_episodes)
    print(f"policy: {sum(p.numel() for p in policy.parameters()):,} parameters; device {DEVICE}", flush=True)

    t0 = time.time()
    for epoch in range(first_epoch, R["epochs"] + 1):
        returns, advantages = [], []
        for _ in range(R["batches_per_epoch"]):
            map_idx, districts, starts = sample_episodes(rng, area, len(maps), R["batch_episodes"])
            y = maps[map_idx]
            env, log_prob, _ = rollout(policy, model, area, districts, starts, y, greedy=False)
            with torch.no_grad():
                base_env, _, _ = rollout(baseline, model, area, districts, starts, y, greedy=True)
            advantage = torch.as_tensor(env.ret - base_env.ret, dtype=torch.float32, device=DEVICE)
            # REINFORCE with the greedy rollout baseline, plus an entropy bonus that keeps the search open.
            loss = -(advantage * log_prob).mean() - R["entropy_bonus"] * env.entropy.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), R["grad_clip"])
            opt.step()
            returns.append(env.ret.mean())
            advantages.append(float(advantage.mean()))

        # Replace the baseline when the policy is better on the validation episodes (paired t-test, one side).
        val = greedy_returns(policy, model, area, val_maps, val_episodes)
        t_stat, p_two = stats.ttest_rel(val, baseline_val)
        p_value = p_two / 2 if t_stat > 0 else 1.0
        replaced = bool(val.mean() > baseline_val.mean() and p_value < R["baseline_p_value"])
        if replaced:
            baseline.load_state_dict(policy.state_dict())
            baseline_val = val
        saved = val.mean() > best + 1e-4
        sched.step(float(val.mean()))
        stale = 0 if saved else stale + 1
        if saved:
            best = float(val.mean())
            torch.save({"state": policy.state_dict(), "x_dim": area.x.shape[1], "epoch": epoch, "val_return": best}, CHECKPOINT)
        log.append({"epoch": epoch, "train_return": float(np.mean(returns)), "advantage": float(np.mean(advantages)),
                    "val_return": float(val.mean()), "baseline_val_return": float(baseline_val.mean()),
                    "p_value": float(p_value), "baseline_replaced": replaced, "lr": opt.param_groups[0]["lr"],
                    "minutes": (time.time() - t0) / 60})
        print(f"epoch {epoch:3d}  train return {np.mean(returns):.4f}  validation return (greedy) {val.mean():.4f}"
              f"  baseline {baseline_val.mean():.4f}  p {p_value:.3f}{'  baseline replaced' if replaced else ''}"
              f"{'  (best, saved)' if saved else ''}  lr {opt.param_groups[0]['lr']:.1e}  {(time.time() - t0) / 60:.1f} min",
              flush=True)
        torch.save({"policy": policy.state_dict(), "baseline": baseline.state_dict(), "opt": opt.state_dict(),
                    "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(), "log": log, "best": best, "epoch": epoch,
                    "sched": sched.state_dict(), "stale": stale}, STATE)
        import pandas as pd
        pd.DataFrame(log).to_csv(RESULTS / "m09_router_training.csv", index=False)
        if stale >= R["stop_patience"] and opt.param_groups[0]["lr"] <= R["lr_min"] * 1.01:
            print(f"stop: no gain of the validation return in {stale} epochs at the minimum learning rate", flush=True)
            break
    print(f"best validation return {best:.4f}", flush=True)


def load_policy() -> Policy:
    ck = torch.load(CHECKPOINT, map_location=DEVICE)
    policy = Policy(ck["x_dim"]).to(DEVICE)
    policy.load_state_dict(ck["state"])
    policy.eval()
    return policy


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train()
    else:
        raise SystemExit("usage: python src/router.py train")
