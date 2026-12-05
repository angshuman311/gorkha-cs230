"""Map model (TNP) with a sample-size input, and its training.

    python src/world3_tnp_noise.py train
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import tnp
import tnp_full
from tnp import DEVICE, T, Layer, weighted_nll
from tnp_full import CFG, M, PROCESSED, ROOT

CHECKPOINT = PROCESSED / "tnp_full_v3n.pt"
OUT = ROOT / "results" / "world3" / "tnp_noise"
V2 = tnp_full.VERSIONS["v2"]          # the recipe of the present model: small-context share, maximum steps

EXACT_SHARE = 0.20                    # share of the surveys that are exact (the model also serves exact surveys)
M_LOW, M_HIGH = 5, 320                # range of the sample size, log-uniform
COMMON_M_SHARE = 0.5                  # share of the tasks in which all surveyed wards have one common sample size
PREC_UNSURVEYED = 1.0                 # value of the input channel for a ward without a survey


# ----- survey model -----

def precision(m: np.ndarray, n: np.ndarray, surveyed: np.ndarray) -> np.ndarray:
    """The input channel `prec` (see the module text). m = 0 means an exact survey. m, n, surveyed: (..., N)."""
    m = np.asarray(m, dtype="float64")
    n = np.broadcast_to(np.asarray(n, dtype="float64"), m.shape)
    exact = (m <= 0) | (m >= n)
    safe = np.where(exact, 1.0, m)
    prec = np.sqrt(np.clip((n - safe) / np.maximum(n - 1.0, 1.0), 0.0, 1.0) / safe)
    prec = np.where(exact, 0.0, prec)
    return np.where(surveyed, prec, PREC_UNSURVEYED).astype("float32")


def observe(rng, y: np.ndarray, n: np.ndarray, m: np.ndarray) -> np.ndarray:
    """The surveyed share of each ward for the sample sizes m (0 = exact). y, m: (B, N). n: (N,).

    The ward has n houses and round(y * n) damaged houses. The survey inspects m houses without replacement.
    k of them are damaged (hypergeometric). The surveyed share is k / m. An exact survey returns y."""
    n = np.broadcast_to(np.round(n).astype("int64"), y.shape)
    m = np.minimum(np.asarray(m, dtype="int64"), n)
    exact = (m <= 0) | (m >= n)
    good = np.clip(np.round(y.astype("float64") * n).astype("int64"), 0, n)
    draw = np.where(exact, 1, m)
    k = rng.hypergeometric(good, n - good, draw)
    return np.where(exact, y, k / draw).astype("float32")


def draw_sizes(rng, shape: tuple) -> np.ndarray:
    """Random sample sizes (B, N) for training. 0 = exact.

    A ward is exact with the probability EXACT_SHARE. The other wards get a log-uniform size from M_LOW to M_HIGH.
    With the probability COMMON_M_SHARE, all wards of a task get the size of the first draw of that task
    (a campaign with one fixed sample size)."""
    b, n = shape
    size = np.exp(rng.uniform(math.log(M_LOW), math.log(M_HIGH), size=shape)).round().astype("int64")
    size[rng.random(shape) < EXACT_SHARE] = 0
    common = rng.random(b) < COMMON_M_SHARE
    size[common] = size[common, :1]
    return size


def draw_surveys(rng, y: np.ndarray, n: np.ndarray, masks: np.ndarray) -> tuple:
    """Training surveys of a batch of tasks: (surveyed shares, prec, target), each (B, N).

    target marks the wards of the loss: each ward that is not surveyed exactly."""
    m = draw_sizes(rng, y.shape)
    y_obs = observe(rng, y, n, m)
    prec = precision(m, n, masks)
    target = ~masks | (prec > 0.0)
    return y_obs, prec, target


# ----- model -----

class TNPNoise(nn.Module):
    """The TNP-D of src/tnp.py with the input channel `prec`. One token for each ward."""

    def __init__(self, x_dim: int):
        super().__init__()
        d = T["d_model"]
        self.embed = nn.Linear(x_dim + 3, d)
        self.layers = nn.ModuleList([Layer(d, T["heads"], T["feed_forward"], T["dropout"]) for _ in range(T["layers"])])
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 2))

    def forward(self, x, y, surveyed, valid, prec) -> tuple:
        """x: (B, N, x_dim). y: (B, N) surveyed shares, used only where `surveyed`. prec: (B, N).
        Returns the mean and the std of the TRUE share of each ward, each (B, N)."""
        flag = surveyed.float()
        token = torch.cat([x, (y * flag).unsqueeze(-1), flag.unsqueeze(-1), prec.unsqueeze(-1)], dim=-1)
        h = self.embed(token)
        keys = surveyed & valid          # TNP-D mask: each token attends to the surveyed tokens only
        for layer in self.layers:
            h = layer(h, keys)
        out = self.head(h)
        return torch.sigmoid(out[..., 0]), F.softplus(out[..., 1]) + T["sigma_min"]


def _t(a, kind=None):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=kind, device=DEVICE)


def batch(area, y: np.ndarray, y_obs: np.ndarray, masks: np.ndarray, prec: np.ndarray, target: np.ndarray) -> dict:
    b = len(y)
    return {"x": _t(np.broadcast_to(area.x, (b,) + area.x.shape)), "y": _t(y), "y_obs": _t(y_obs),
            "weight": _t(np.broadcast_to(area.n.astype("float32"), y.shape)), "surveyed": _t(masks),
            "valid": _t(np.ones_like(masks)), "prec": _t(prec), "target": _t(target)}


@torch.no_grad()
def validate(model, area, maps, fixed) -> float:
    """Mean validation NLL of the true share for one fixed set of surveys."""
    model.eval()
    total = 0.0
    for s in range(0, len(maps), 32):
        e = slice(s, min(s + 32, len(maps)))
        d = batch(area, maps[e], fixed["y_obs"][e], fixed["masks"][e], fixed["prec"][e], fixed["target"][e])
        mean, std = model(d["x"], d["y_obs"], d["surveyed"], d["valid"], d["prec"])
        total += weighted_nll(mean, std, d["y"], d["weight"], d["target"]).sum().item()
    model.train()
    return total / len(maps)


def validation_sets(area, val_maps) -> dict:
    """The two fixed validation sets of version 2 (same masks), each with fixed sample sizes and fixed draws."""
    out = {}
    for k, (name, masks) in enumerate(tnp_full.validation_sets(area, val_maps, "v2").items()):
        rng = np.random.default_rng(CFG["synthetic"]["seed_val"] + 100 + k)
        y_obs, prec, target = draw_surveys(rng, val_maps, area.n, masks)
        out[name] = {"masks": masks, "y_obs": y_obs, "prec": prec, "target": target}
    return out


def train(max_steps: int = None, checkpoint: Path = CHECKPOINT, log_name: str = "training.csv") -> None:
    from env import StudyArea
    max_steps = max_steps or V2["max_steps"]
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"])
    area = StudyArea()
    maps = np.load(PROCESSED / "synthetic2_train.npy")
    val_maps = np.load(PROCESSED / "synthetic2_val.npy")
    val_sets = validation_sets(area, val_maps)
    model = TNPNoise(area.x.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["tnp"]["learning_rate"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3, min_lr=1e-5)
    print(f"TNP v3n: {sum(p.numel() for p in model.parameters()):,} parameters, small-context share "
          f"{V2['small_share']}, small-context maximum {V2['small_max']}, maximum {max_steps} steps, batch "
          f"{M['tnp_batch']}, checkpoint {checkpoint.name}, train maps {maps.shape}, validation maps "
          f"{val_maps.shape}, device {DEVICE}", flush=True)
    log, best, stale, t0, running = [], float("inf"), 0, time.time(), []
    for step in range(1, max_steps + 1):
        idx = rng.integers(0, len(maps), size=M["tnp_batch"])
        masks = tnp_full.random_masks(rng, M["tnp_batch"], len(area.n), V2["small_share"], V2["small_max"])
        y = maps[idx]
        y_obs, prec, target = draw_surveys(rng, y, area.n, masks)
        d = batch(area, y, y_obs, masks, prec, target)
        mean, std = model(d["x"], d["y_obs"], d["surveyed"], d["valid"], d["prec"])
        loss = weighted_nll(mean, std, d["y"], d["weight"], d["target"]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append(loss.item())
        if step % 500 == 0 or step == max_steps:
            vals = {name: validate(model, area, val_maps, fixed) for name, fixed in val_sets.items()}
            val = float(np.mean(list(vals.values())))        # as version 2: the mean of the two validation NLLs
            sched.step(val)
            mark = ""
            if val < best - 1e-4:
                best, stale, mark = val, 0, " (best, saved)"
                torch.save({"state": model.state_dict(), "x_dim": area.x.shape[1], "step": step, "val_nll": val,
                            "model": "TNPNoise", "prec_unsurveyed": PREC_UNSURVEYED, "exact_share": EXACT_SHARE,
                            "m_range": [M_LOW, M_HIGH], "common_m_share": COMMON_M_SHARE,
                            **{f"{name}_set": value for name, value in vals.items()}}, checkpoint)
            else:
                stale += 1
            minutes = (time.time() - t0) / 60
            log.append({"step": step, "train_nll": float(np.mean(running)), **vals, "lr": opt.param_groups[0]["lr"],
                        "val_mean": val, "minutes": minutes})
            text = "  ".join(f"{name.replace('_', ' ')} {value:8.4f}" for name, value in vals.items())
            print(f"step {step:6d}  train NLL {np.mean(running):8.4f}  {text}  mean {val:8.4f}{mark}  "
                  f"lr {opt.param_groups[0]['lr']:.1e}  {minutes:5.1f} min", flush=True)
            running = []
            pd.DataFrame(log).to_csv(OUT / log_name, index=False)
            if stale >= M["tnp_stop_patience"]:
                print(f"stop: no gain of the validation NLL in {stale} evaluations", flush=True)
                break
    print(f"best validation NLL {best:.4f}, {(time.time() - t0) / 60:.1f} minutes", flush=True)


# ----- use -----

def load_model(path=None) -> TNPNoise:
    """The map model with the sample size input. `path` is None (tnp_full_v3n.pt) or a file path."""
    ck = torch.load(Path(path) if path else CHECKPOINT, map_location=DEVICE)
    model = TNPNoise(ck["x_dim"]).to(DEVICE)
    model.load_state_dict(ck["state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class NoiseBelief:
    """The estimate of the map from sample surveys. The call shape is that of world.belief plus the sample sizes.

    belief(y_obs, known, m) -> (mean, std), each (B, N), torch tensors on the device of y_obs.
      y_obs  (B, N) float: the surveyed share of each known ward (k / m). The other values are not read.
      known  (B, N) bool:  the wards with a survey.
      m      (B, N) int:   the sample size of each known ward. 0 (or m >= n) means an exact survey.
    A ward with an exact survey gets mean = y_obs and std = 0, as today. A ward with a sample survey gets the
    estimate of the model for its TRUE share, which differs from y_obs."""

    def __init__(self, x, n, model: TNPNoise = None):
        self.model = model or load_model()
        self.x = torch.as_tensor(x, dtype=torch.float32, device=DEVICE)
        self.n = torch.as_tensor(np.asarray(n), dtype=torch.float32, device=DEVICE)

    def prec(self, known: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        m = m.to(self.n.dtype)
        n = self.n.expand_as(m)
        exact = (m <= 0) | (m >= n)
        safe = torch.where(exact, torch.ones_like(m), m)
        prec = torch.sqrt(((n - safe) / (n - 1.0).clamp_min(1.0)).clamp(0.0, 1.0) / safe)
        prec = torch.where(exact, torch.zeros_like(prec), prec)
        return torch.where(known, prec, torch.full_like(prec, PREC_UNSURVEYED))

    @torch.no_grad()
    def belief(self, y_obs: torch.Tensor, known: torch.Tensor, m: torch.Tensor) -> tuple:
        y_obs, known, m = y_obs.to(DEVICE), known.to(DEVICE), m.to(DEVICE)
        prec = self.prec(known, m)
        mean, std = self.model(self.x.unsqueeze(0).expand(len(y_obs), -1, -1), y_obs.float(), known,
                               torch.ones_like(known), prec)
        exact = known & (prec <= 0.0)
        return torch.where(exact, y_obs.float(), mean), torch.where(exact, torch.zeros_like(std), std)

    __call__ = belief


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "train":
        train()
    elif step == "smoke":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 300, PROCESSED / "tnp_full_v3n_smoke.pt", "smoke.csv")
    else:
        raise SystemExit("usage: python src/world3_tnp_noise.py train|smoke [steps]")
