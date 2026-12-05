"""TNP over all 945 wards and its training loop."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import tnp
from tnp import DEVICE, TNP, weighted_nll

import world  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = world.config()                  # the legacy view of the world file (src/world.py), in the shape of config.yaml
PROCESSED = ROOT / CFG["paths"]["processed"]
RESULTS = ROOT / CFG["paths"]["results"]
M = CFG["multi_team"]
# The files of each version. `load_model()` without an argument loads `multi_team.tnp_checkpoint`.
VERSIONS = {
    "v1": {"checkpoint": "tnp_full.pt", "log": "multi_tnp_training.csv", "small_share": 0.0, "small_max": 0,
           "max_steps": M["tnp_max_steps"]},
    "v2": {"checkpoint": "tnp_exact.pt", "log": "multi_tnp_v2_training.csv",
           "small_share": M.get("tnp_small_context_share", 0.35), "small_max": M.get("tnp_small_context_max", 12),
           "max_steps": M.get("tnp_v2_max_steps", M["tnp_max_steps"])},
}
CHECKPOINT = ROOT / world.method("planner_inputs").get("map_model.checkpoint")     # the map model of the method file


def batch(area, maps: np.ndarray, map_idx, masks: np.ndarray) -> dict:
    b = len(map_idx)
    x = np.broadcast_to(area.x, (b,) + area.x.shape)
    out = {"x": x, "y": maps[map_idx], "weight": np.broadcast_to(area.n.astype("float32"), (b, len(area.n))),
           "surveyed": masks, "valid": np.ones_like(masks)}
    return {k: torch.as_tensor(np.ascontiguousarray(v), device=DEVICE) for k, v in out.items()}


def random_masks(rng, count: int, n: int, small_share: float = 0.0, small_max: int = 0) -> np.ndarray:
    """Surveyed wards: a random number from 0 to the maximum share, chosen uniformly.

    With the probability `small_share`, the number is uniform from 0 to `small_max` instead (version 2).
    With the defaults, the draws are the same as in version 1.
    """
    masks = np.zeros((count, n), dtype=bool)
    for i in range(count):
        size = rng.integers(0, int(M["tnp_max_context_share"] * n) + 1)
        if small_share > 0.0 and rng.random() < small_share:
            size = rng.integers(0, small_max + 1)
        masks[i, rng.choice(n, size=size, replace=False)] = True
    return masks


def small_masks(rng, count: int, n: int, small_max: int) -> np.ndarray:
    """Surveyed wards: a random number from 0 to `small_max`, chosen uniformly (the second validation set)."""
    masks = np.zeros((count, n), dtype=bool)
    for i in range(count):
        masks[i, rng.choice(n, size=rng.integers(0, small_max + 1), replace=False)] = True
    return masks


@torch.no_grad()
def validate(model, area, maps, masks) -> float:
    model.eval()
    total = 0.0
    for s in range(0, len(maps), 32):
        d = batch(area, maps, np.arange(s, min(s + 32, len(maps))), masks[s:s + 32])
        mean, std = model(d["x"], d["y"], d["surveyed"], d["valid"])
        total += weighted_nll(mean, std, d["y"], d["weight"], ~d["surveyed"]).sum().item()
    model.train()
    return total / len(maps)


def validation_sets(area, val_maps, version: str) -> dict:
    """The fixed validation masks of a version. Version 1 has one set. Version 2 adds a small-context set."""
    v = VERSIONS[version]
    sets = {"val_nll": random_masks(np.random.default_rng(CFG["shaking_damage"]["seed_val"]), len(val_maps), len(area.n))}
    if v["small_share"] > 0.0:
        sets["val_nll_small"] = small_masks(np.random.default_rng(CFG["shaking_damage"]["seed_val"] + 1), len(val_maps),
                                            len(area.n), v["small_max"])
    return sets


def train(version: str = "v1") -> None:
    from env import StudyArea
    v = VERSIONS[version]
    checkpoint, log_file = PROCESSED / v["checkpoint"], RESULTS / v["log"]
    torch.manual_seed(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"])
    area = StudyArea()
    maps = np.load(PROCESSED / "maps_train.npy")
    val_maps = np.load(PROCESSED / "maps_val.npy")
    val_sets = validation_sets(area, val_maps, version)
    model = TNP(area.x.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["tnp"]["learning_rate"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3, min_lr=1e-5)
    print(f"TNP {version}: small-context share {v['small_share']}, small-context maximum {v['small_max']}, "
          f"maximum {v['max_steps']} steps, checkpoint {checkpoint.name}, validation sets {list(val_sets)}, "
          f"device {DEVICE}", flush=True)
    log, best, stale, t0, running = [], float("inf"), 0, time.time(), []
    for step in range(1, v["max_steps"] + 1):
        idx = rng.integers(0, len(maps), size=M["tnp_batch"])
        d = batch(area, maps, idx, random_masks(rng, M["tnp_batch"], len(area.n), v["small_share"], v["small_max"]))
        mean, std = model(d["x"], d["y"], d["surveyed"], d["valid"])
        loss = weighted_nll(mean, std, d["y"], d["weight"], ~d["surveyed"]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append(loss.item())
        if step % 500 == 0:
            vals = {name: validate(model, area, val_maps, masks) for name, masks in val_sets.items()}
            val = float(np.mean(list(vals.values())))        # version 2: the mean of the two validation NLLs
            sched.step(val)
            mark = ""
            if val < best - 1e-4:
                best, stale, mark = val, 0, " (best, saved)"
                torch.save({"state": model.state_dict(), "x_dim": area.x.shape[1], "step": step, "val_nll": val,
                            **{f"{name}_set": value for name, value in vals.items()}}, checkpoint)
            else:
                stale += 1
            row = {"step": step, "train_nll": float(np.mean(running)), **vals, "lr": opt.param_groups[0]["lr"]}
            if len(vals) > 1:
                row["val_mean"] = val
            log.append(row)
            text = "  ".join(f"{name.replace('_', ' ')} {value:8.4f}" for name, value in vals.items())
            print(f"step {step:6d}  train NLL {np.mean(running):8.4f}  {text}  mean {val:8.4f}{mark}  "
                  f"lr {opt.param_groups[0]['lr']:.1e}  {(time.time() - t0) / 60:5.1f} min", flush=True)
            running = []
            pd.DataFrame(log).to_csv(log_file, index=False)
            if stale >= M["tnp_stop_patience"]:
                print(f"stop: no gain of the validation NLL in {stale} evaluations", flush=True)
                break
    print(f"best validation NLL {best:.4f}", flush=True)


def load_model(version=None) -> TNP:
    """The map model. `version` is None (the checkpoint of `multi_team.tnp_checkpoint`), "v1", "v2", or a file path."""
    if version is None:
        path = CHECKPOINT
    elif version in VERSIONS:
        path = PROCESSED / VERSIONS[version]["checkpoint"]
    else:
        path = Path(version)
    ck = torch.load(path, map_location=DEVICE)
    model = TNP(ck["x_dim"]).to(DEVICE)
    model.load_state_dict(ck["state"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


if __name__ == "__main__":
    train(sys.argv[1] if len(sys.argv) > 1 else "v1")
