"""Transformer neural process (TNP-D) layers and loss."""

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
PROCESSED = ROOT / CFG["paths"]["processed"]
RESULTS = ROOT / CFG["paths"]["results"]
T = CFG["tnp"]
CHECKPOINT = PROCESSED / "tnp.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VALIDATE_EACH = 500           # steps between two evaluations on the shaking_damage validation maps


class ContextAttention(nn.Module):
    """Multi-head attention where each token attends only to the permitted key tokens.

    A token row without a permitted key (a district with no surveyed ward) gets a zero output.
    """

    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        b, n, d = h.shape
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        score = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.heads)
        allowed = keys[:, None, None, :]                                   # (B, 1, 1, N): the key tokens
        attn = torch.softmax(score.masked_fill(~allowed, float("-inf")), dim=-1)
        attn = self.dropout(torch.nan_to_num(attn, nan=0.0))
        return self.out((attn @ v).transpose(1, 2).reshape(b, n, d))


class Layer(nn.Module):
    """Transformer layer (attention and feed-forward network, each with a residual connection and a layer norm)."""

    def __init__(self, d_model: int, heads: int, feed_forward: int, dropout: float):
        super().__init__()
        self.attention = ContextAttention(d_model, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, feed_forward), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(feed_forward, d_model))
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        h = self.norm1(h + self.dropout(self.attention(h, keys)))
        return self.norm2(h + self.dropout(self.ff(h)))


class TNP(nn.Module):
    """TNP-D over the wards of one district. One token for each ward."""

    def __init__(self, x_dim: int):
        super().__init__()
        d = T["d_model"]
        self.embed = nn.Linear(x_dim + 2, d)
        self.layers = nn.ModuleList([Layer(d, T["heads"], T["feed_forward"], T["dropout"]) for _ in range(T["layers"])])
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 2))

    def forward(self, x: torch.Tensor, y: torch.Tensor, surveyed: torch.Tensor, valid: torch.Tensor) -> tuple:
        """x: (B, N, x_dim). y: (B, N), used only where `surveyed`. Returns mean and std, each (B, N)."""
        flag = surveyed.float()
        token = torch.cat([x, (y * flag).unsqueeze(-1), flag.unsqueeze(-1)], dim=-1)   # [y, 1] or [0, 0]
        h = self.embed(token)
        keys = surveyed & valid          # TNP-D mask: each token attends to the surveyed (context) tokens only
        for layer in self.layers:
            h = layer(h, keys)
        out = self.head(h)
        return torch.sigmoid(out[..., 0]), F.softplus(out[..., 1]) + T["sigma_min"]


def weighted_nll(mean, std, y, weight, target) -> torch.Tensor:
    """Gaussian negative log-likelihood on the unsurveyed wards, each ward weighted by n. One value for each task."""
    nll = 0.5 * math.log(2 * math.pi) + torch.log(std) + 0.5 * ((y - mean) / std) ** 2
    w = weight * target.float()
    return (nll * w).sum(dim=1) / w.sum(dim=1).clamp_min(1e-9)


def make_batch(area, maps: np.ndarray, map_idx, districts, contexts) -> dict:
    """Padded tensors for tasks. `contexts[i]` has the positions of the surveyed wards of task i in its district."""
    b, n = len(districts), max(len(area.index[d]) for d in districts)
    x = np.zeros((b, n, area.x.shape[1]), dtype="float32")
    y = np.zeros((b, n), dtype="float32")
    weight = np.zeros((b, n), dtype="float32")
    valid = np.zeros((b, n), dtype=bool)
    surveyed = np.zeros((b, n), dtype=bool)
    for i, d in enumerate(districts):
        idx = area.index[d]
        k = len(idx)
        x[i, :k], y[i, :k], weight[i, :k], valid[i, :k] = area.x[idx], maps[map_idx[i], idx], area.n[idx], True
        surveyed[i, contexts[i]] = True
    return {key: torch.from_numpy(v).to(DEVICE) for key, v in
            {"x": x, "y": y, "weight": weight, "valid": valid, "surveyed": surveyed}.items()}


def sample_tasks(rng, area, n_maps: int, count: int) -> tuple:
    """Tasks: one map, one district (uniform), and a random surveyed set of 0 to 50% of the wards."""
    names = list(area.index)
    map_idx = rng.integers(0, n_maps, size=count)
    districts = [names[k] for k in rng.integers(0, len(names), size=count)]
    contexts = []
    for d in districts:
        k = len(area.index[d])
        m = rng.integers(0, int(T["max_context_share"] * k) + 1)
        contexts.append(rng.choice(k, size=m, replace=False))
    return map_idx, districts, contexts


def validation_tasks(area, n_maps: int) -> list:
    """A fixed set of validation tasks: each validation map with each district, one surveyed set each."""
    rng = np.random.default_rng(CFG["shaking_damage"]["seed_val"])
    names = list(area.index)
    tasks = []
    for m in range(n_maps):
        for d in names:
            k = len(area.index[d])
            size = rng.integers(0, int(T["max_context_share"] * k) + 1)
            tasks.append((m, d, rng.choice(k, size=size, replace=False)))
    return tasks


@torch.no_grad()
def validation_nll(model, area, maps: np.ndarray, tasks: list) -> float:
    model.eval()
    total = 0.0
    for s in range(0, len(tasks), 256):
        part = tasks[s:s + 256]
        batch = make_batch(area, maps, [t[0] for t in part], [t[1] for t in part], [t[2] for t in part])
        mean, std = model(batch["x"], batch["y"], batch["surveyed"], batch["valid"])
        target = batch["valid"] & ~batch["surveyed"]
        total += weighted_nll(mean, std, batch["y"], batch["weight"], target).sum().item()
    model.train()
    return total / len(tasks)


def train() -> None:
    from env import StudyArea
    torch.manual_seed(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"])
    area = StudyArea()
    maps = np.load(PROCESSED / "shaking_damage_train.npy")
    val_maps = np.load(PROCESSED / "shaking_damage_val.npy")
    tasks = validation_tasks(area, len(val_maps))
    model = TNP(area.x.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=T["learning_rate"])
    print(f"TNP: {sum(p.numel() for p in model.parameters()):,} parameters; x has {area.x.shape[1]} dimensions; "
          f"device {DEVICE}; {len(tasks)} validation tasks", flush=True)

    log, best, t0, running = [], float("inf"), time.time(), []
    for step in range(1, T["steps"] + 1):
        batch = make_batch(area, maps, *sample_tasks(rng, area, len(maps), T["batch_tasks"]))
        mean, std = model(batch["x"], batch["y"], batch["surveyed"], batch["valid"])
        loss = weighted_nll(mean, std, batch["y"], batch["weight"], batch["valid"] & ~batch["surveyed"]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running.append(loss.item())
        if step % VALIDATE_EACH == 0 or step == T["steps"]:
            val = validation_nll(model, area, val_maps, tasks)
            mark = ""
            if val < best:
                best, mark = val, " (best, saved)"
                torch.save({"state": model.state_dict(), "x_dim": area.x.shape[1], "step": step, "val_nll": val}, CHECKPOINT)
            log.append({"step": step, "train_nll": float(np.mean(running)), "val_nll": val})
            print(f"step {step:6d}  train NLL {np.mean(running):8.4f}  validation NLL {val:8.4f}{mark}  "
                  f"{(time.time() - t0) / 60:5.1f} min", flush=True)
            running = []
    import pandas as pd
    pd.DataFrame(log).to_csv(RESULTS / "m08_tnp_training.csv", index=False)
    print(f"best validation NLL {best:.4f}", flush=True)


def load_model() -> TNP:
    ck = torch.load(CHECKPOINT, map_location=DEVICE)
    model = TNP(ck["x_dim"]).to(DEVICE)
    model.load_state_dict(ck["state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def predict(model: TNP, x: np.ndarray, y: np.ndarray, surveyed: np.ndarray, valid: np.ndarray) -> tuple:
    """Mean and std of each ward for a batch of districts (numpy arrays). A surveyed ward keeps its y."""
    as_t = lambda a, kind: torch.as_tensor(a, dtype=kind, device=DEVICE)
    mean, std = model(as_t(x, torch.float32), as_t(y, torch.float32), as_t(surveyed, torch.bool), as_t(valid, torch.bool))
    mean, std = mean.cpu().numpy().astype("float64"), std.cpu().numpy().astype("float64")
    mean[surveyed], std[surveyed] = y[surveyed], 0.0
    return mean, std


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "train":
        train()
    elif step == "check":
        from evaluate import milestone_8
        milestone_8()
    else:
        raise SystemExit("usage: python src/tnp.py train|check")
