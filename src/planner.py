"""Planner base classes, campaign sets and the map model wrapper."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _device_from_argv() -> str:
    """The device of the run. The laptop GPU is reserved: on Windows the default is the CPU, and CUDA is hidden."""
    want = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv[:-1] else ("cpu" if os.name == "nt" else "auto")
    if want == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"       # Windows removes an empty variable, so "-1" hides the GPU
    return want


def _overrides_from_argv() -> None:
    """Put each `--config-override key=value` of the command line into the environment variable GORKHA_MULTI_OVERRIDES
    before the import of src/multi.py. That module applies the variable to the block `multi_team` of the configuration."""
    items = [sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--config-override"]
    items += [a.split("=", 1)[1] for a in sys.argv if a.startswith("--config-override=")]
    if items:
        old = os.environ.get("GORKHA_MULTI_OVERRIDES", "")
        os.environ["GORKHA_MULTI_OVERRIDES"] = ",".join(([old] if old else []) + items)


_WANT = _device_from_argv()
_overrides_from_argv()
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")       # less lost GPU memory when tensor sizes change

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy import stats
from scipy.stats import norm

for _p in (SRC, SRC / "premeasure"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import heli
import multi
import par_rollout
import tnp
import tnp_full
import world

# Settings: the method file methods/planner_network.yaml (src/world.py, world.method), with the old flat key names
# (for example pool_range for training.helicopter_hours_range). One run can replace a value with --set key=value.
METHOD = "planner_network"
PL = world.method(METHOD).flat()
# The number of worker processes for the world steps of a training update (src/par_rollout.py). The value 1 (the
# default) keeps the serial path. The value is not part of the method file, so that the method hash does not change.
PL.setdefault("rollout_workers", 1)

NEG, BIG = -1e9, 1e6
# Numbers of inputs (plan of step 7, section 2.4): ward (dynamic), municipality, team, global, pointer. Then the three
# new groups: a helicopter token (H), the flight options of a pair (municipality, helicopter) (Q), and the options of
# the selected ward for each transport (F).
FW, FM, FT, FG, FP = 24, 35, 9, 13, 7
FH, FQ, FX = 8, 8, 7
# The columns that are new in version 6. Their input weights start at zero (plan, section 3.1).
NEW_W, NEW_M, NEW_T, NEW_G, NEW_P = (20, 21, 22, 23), tuple(range(27, 35)), (7, 8), (12,), (5, 6)
N_STATIC = world.active().n_inputs + 4         # static inputs of a ward: the map inputs, survey hours, houses, score weight, house share
SIZE_KEYS = ("d_model", "layers", "heads", "feed_forward", "ward_dim", "static_dim", "flight_dim")   # the sizes that a checkpoint fixes
PRIOR_KEYS = {"value": "value_weight", "trip": "trip_weight", "rival": "rival_weight", "committed": "committed_weight",
              "stay": "stay_weight", "stay_bias": "stay_bias", "pointer": "pointer_weight", "std": "std_weight"}
# The values of learned_parts.transport (the arms of section 2.6), then the evaluation switches E0, E1 and E2.
TRANSPORT_MODES = ("learned", "flight_or_ground", "standard", "E0", "E1", "E2")
LEARNED_TRANSPORT = ("learned", "flight_or_ground")           # the modes with a term of part 4 in the log-probability
ARMS = {"Full": "learned", "V1": "flight_or_ground", "V0": "standard"}
# The run folders and the run files follow the paths that the step 8 scripts read (results/world_build/step8/common8.py:
# results/planner/<tag>/ and data/processed/planner_<tag>_best.pt). Version 5 used the same paths with other tags. A
# state file or a checkpoint of another method gives a stop (train, load_checkpoint).
OUT = multi.RESULTS / "planner"
RUN_PREFIX = "planner"
OVERRIDES = {}                                  # values of multi_team that the command line replaced (--config-override)
# Change C8.1 of step 8 (plan_step8_training.md, section 6): the campaign set of this process. Only the command
# `evaluate --set test` sets the value "test". Only then can a function read a test road state (test_XXX.npy) or a
# map of the selection set (test_pairs). Each other command (train, tune, check, evaluate --set validation) stops at
# a test road state and at each map of 336 or more.
CAMPAIGN_SET = {"name": "validation"}
TEST_CAMPAIGNS = 30                             # section 3: the test campaigns i = 0 to 29 (map 336 + i, test road state i)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S") + "  " + msg, flush=True)


def apply_overrides() -> None:
    """Replace values of the block `multi_team` of the loaded configuration (for example unseen_mode=isolation).

    The values come from the environment variable GORKHA_MULTI_OVERRIDES (format key=value,key=value). The option
    --config-override of the command line adds to that variable before the import of src/multi.py, which applies
    it to multi.M. This function applies the same values again, so that the override also works with a version
    of src/multi.py that does not read the variable. It runs at the import of this module, before the study area
    is built (multi.get_area() reads the block one time). config.yaml does not change."""
    for item in [p for p in os.environ.get("GORKHA_MULTI_OVERRIDES", "").split(",") if p.strip()]:
        if "=" not in item:
            raise SystemExit(f"STOP: the override {item!r} does not have the form key=value")
        key, value = item.split("=", 1)
        key, value = key.strip(), yaml.safe_load(value)
        if key in ("under_factor", "report_factors", "policy"):
            raise SystemExit(f"STOP: multi_team.{key} is fixed at the import of src/multi.py; an override is not possible here")
        multi.M[key] = value
        OVERRIDES[key] = value
        world.set_old_value(key, value)                # the same value in the active world (no change if multi.py set it)
        if key == "budget_hours":
            multi.T = float(value)
        if key == "tnp_checkpoint":
            tnp_full.CHECKPOINT = multi.PROCESSED / str(value)


apply_overrides()


def world_settings() -> dict:
    """The effective values of `multi_team` that fix the world and the score (all keys but the old policy block
    and the training settings of the map model), plus the helicopter block."""
    keep = {k: v for k, v in multi.M.items() if k != "policy" and (not k.startswith("tnp_") or k == "tnp_checkpoint")}
    keep["budget_hours"] = float(multi.T)
    return {"multi_team": keep, "helicopter": dict(multi.H), "overrides": dict(OVERRIDES)}


def signature() -> dict:
    """The settings that fix the start structure S. A stored S result is valid only with the same values."""
    return {k: PL[k] for k in list(PRIOR_KEYS.values()) + ["house_scale", "depth_set", "trip_with_survey", "diagnostic_hq_start",
                                                        "min_saving_hours"]}


def reference_file() -> Path:
    """The file with the stored scores of the reference arms S and L. One file for each set of world settings, so
    that a result with another form of the charge for unseen houses does not replace the default one."""
    import hashlib
    text = json.dumps(world_settings(), sort_keys=True, default=str)
    return OUT / f"reference_{hashlib.md5(text.encode('utf-8')).hexdigest()[:8]}.json"


def same_scale(a, b) -> bool:
    """Equal input scales: the same type and value. The centre of the coordinates is compared as an array."""
    if isinstance(a, (np.ndarray, list, tuple)) or isinstance(b, (np.ndarray, list, tuple)):
        return a is not None and b is not None and np.array_equal(np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64"))
    return type(a) is type(b) and a == b


def method_record(world_) -> dict:
    """The keys that a new checkpoint stores for its method (change C10): the resolved input scales, the method file,
    its name and its hash, and the hash of the world file of the run (world.active().hash)."""
    sc = {k: ([float(v) for v in world_.sc[k]] if k == "xy_centre_km" else world_.sc[k]) for k in world_.sc}
    return {"input_scales": sc, "method": world_.method.raw, "method_name": world_.method.raw.get("name"),
            "method_hash": world_.method.hash, "world_hash": str(getattr(world.active(), "hash", ""))}


def make_checkpoint(policy, critic, world_, arm: str, seed: int, **extra) -> dict:
    """The content of a checkpoint of version 6 (change C10): the two networks, the planner settings, the arm, the
    transport mode, the seed, the world settings and the method record (input scales, method name and hash, world
    hash). `extra` adds keys (update, validation, tag)."""
    return {"policy": policy.state_dict(), "critic": critic.state_dict(), "planner": dict(PL), "arm": arm,
            "transport": policy.transport, "seed": seed, "world_settings": world_settings(), **method_record(world_), **extra}


def load_checkpoint(path, world_, critic: bool = False):
    """The policy (and with `critic` also the critic) of a checkpoint of version 6. The function also sets the input
    scales of `world_` from the checkpoint (World.use_checkpoint_scales). Each load is strict. A checkpoint of version 5,
    or with no method name, gives a stop: no network of version 6 starts from an old-world planner (J1; plan of step 7,
    section 3.2)."""
    ck = torch.load(path, map_location=world_.device, weights_only=False)
    name = (ck.get("method") or {}).get("name") if isinstance(ck.get("method"), dict) else None
    if name != METHOD:
        raise SystemExit(f"STOP: {Path(path).name} has no method record of {METHOD} (method name: {name or 'none'}); the "
                         f"network of {METHOD} loads only a checkpoint of {METHOD} (J1, plan of step 7, section 3.2)")
    here = str(getattr(world.active(), "hash", ""))
    if ck.get("world_hash") not in (None, here):
        log(f"{Path(path).name}: the checkpoint trained in the world {str(ck.get('world_hash'))[:12]}; the present world is {here[:12]}")
    if ck.get("method_hash") not in (None, world_.method.hash):
        log(f"{Path(path).name}: the method file of the checkpoint has the hash {str(ck.get('method_hash'))[:12]}; the present "
            f"method file has {world_.method.hash[:12]} (the checkpoint keeps its own network sizes and input scales)")
    PL.update({k: v for k, v in (ck.get("planner") or {}).items() if k in SIZE_KEYS})
    policy = Policy(transport=ck.get("transport")).to(world_.device)
    policy.load_state_dict(ck["policy"])
    world_.use_checkpoint_scales(ck, Path(path).name)
    if not critic:
        return policy
    net = Critic().to(world_.device)
    net.load_state_dict(ck["critic"])
    return policy, net


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def planner_min_saving() -> float:
    """The flight threshold of H-S1 for a planner campaign: standard_behaviours.min_saving_hours of the method file
    (open point O3 of the step 7 plan). Step 6 tunes the value."""
    return float(PL["min_saving_hours"])


class PlannerCampaign(multi.MultiCampaign):
    """A batch of campaigns with an explicit transport in each decision (version 6).

    All teams start at Kathmandu (DEVIATIONS.md, E15). `pool` gives the helicopter hours of each campaign (default: the
    world value, D8). `teams` limits the number of active teams (smoke test only). `fleet` replaces the fleet of the world
    (a test with another number of aircraft). `road_ids` and `flight_cache` let the campaigns use one static table of
    H-S5 for each road state (step 5, finding 9). The parent class does the clock, the claims through `done_at`, the
    helicopter world of step 5 and the score. The planner gives the transport index of each decision, and the method
    `step(action, transport)` of the parent books it. The attribute `_hold` is a guard of the selection only."""

    def __init__(self, area, cost: np.ndarray, y: np.ndarray, pool=None, teams: int = None, fleet=None, road_ids=None,
                 flight_cache=None):
        self._hold = True                                  # the parent selects the first team only after `teams` is set
        sets = area.world.get("teams.start_sets")
        starts = np.tile(area.start_rows[area.world.get("teams.main_start")], (len(y), 1))      # the main start set
        if PL.get("diagnostic_hq_start"):                  # diagnostic only: one team at each headquarters, as the arm L
            starts = np.tile(area.start_rows[sets[1]["label"]], (len(y), 1))                      # the second start set
        hh = None if pool is None else np.asarray(pool, dtype="float64").copy()
        super().__init__(area, cost, y, starts, helicopter_hours=hh, min_saving=planner_min_saving(), road_ids=road_ids,
                         flight_cache=flight_cache, fleet=fleet)
        self.pool_start = self.heli.hh_start.copy()
        if teams is not None:
            self.active[:, teams:] = False
        self._hold = False
        self._select()

    def _select(self) -> None:
        if not self._hold:
            super()._select()


# ---------------------------------------------------------------------------
# The permitted transports of part 4 (plan of step 7, section 2.6)
# ---------------------------------------------------------------------------

def hs2_pick(W, ok, hh, cols, tol: float) -> np.ndarray:
    """The column of `cols` that H-S2 selects (plan of step 5, section 4.6), or 0 if no column of `cols` is ok.

    The arrays W, ok and hh have the transport on the last axis. `cols` is in the order of the tie rule: the earliest
    arrival within `tol`, then the fewest helicopter hours, then the first column of `cols`."""
    W, ok, hh = np.asarray(W, dtype="float64"), np.asarray(ok, dtype=bool), np.asarray(hh, dtype="float64")
    cols = np.asarray(cols, dtype="int64")
    if len(cols) == 0:
        return np.zeros(W.shape[:-1], dtype="int64")
    Wc = np.where(ok[..., cols], W[..., cols], np.inf)
    m = Wc.min(axis=-1)
    has = np.isfinite(m)
    cand = np.isfinite(Wc) & (Wc <= m[..., None] + tol)
    hc = np.where(cand, hh[..., cols], np.inf)
    cand2 = cand & (hc <= hc.min(axis=-1)[..., None] + 1e-9)
    return np.where(has, cols[cand2.argmax(axis=-1)], 0)


def transport_mask(mode: str, ok, W, hh, std, bf, tol: float) -> np.ndarray:
    """The permitted transports of part 4 as a pure function of the quote of the selected ward (section 2.6).

    `ok`, `W` and `hh` have the shape (..., 1 + 2H). `std` and `bf` (Q["std"] and Q["best_flight"]) have the shape (...).
    The result is a subset of `ok`:
      learned (arm Full): each ok transport;
      flight_or_ground (arm V1): the ground trip and the H-S2 flight;
      standard (arm V0) and E0: the standard transport only;
      E1: the ground trip, each join, and of the new jobs only the one that H-S2 selects among the new jobs;
      E2: the ground trip, and for each helicopter only the one of {new job, join} that H-S2 selects between the two."""
    ok = np.asarray(ok, dtype=bool)
    X = ok.shape[-1]
    H = (X - 1) // 2
    x = np.arange(X)
    std = np.asarray(std, dtype="int64")[..., None]
    bf = np.asarray(bf, dtype="int64")[..., None]
    if mode == "learned":
        keep = np.ones(ok.shape, dtype=bool)
    elif mode in ("standard", "E0"):
        keep = x == std
    elif mode == "flight_or_ground":
        keep = (x == 0) | ((x == bf) & (bf > 0))
    elif mode == "E1":
        best_new = hs2_pick(W, ok, hh, list(range(1, 1 + H)), tol)[..., None]
        keep = (x == 0) | (x > H) | ((x == best_new) & (best_new > 0))
    elif mode == "E2":
        keep = np.broadcast_to(x == 0, ok.shape)
        for h in range(H):
            pick = hs2_pick(W, ok, hh, [1 + H + h, 1 + h], tol)[..., None]           # a join before a new job (H-S2 order)
            keep = keep | ((x == pick) & (pick > 0))
    else:
        raise ValueError(f"unknown transport mode {mode!r}")
    return ok & keep


# ---------------------------------------------------------------------------
# World: static data, the map model, and the inputs of the policy
# ---------------------------------------------------------------------------

class World:
    """The fixed objects of a run: the study area, the map model and the static tensors on the device."""

    def __init__(self):
        self.device = multi.DEVICE
        dev, f32 = self.device, torch.float32
        area = multi.get_area()
        self.area, self.model = area, tnp_full.load_model()
        self.n, self.m = len(area.n), int(area.muni_idx.max()) + 1
        sizes = np.bincount(area.muni_idx, minlength=self.m)
        pad, pmask = np.zeros((self.m, sizes.max()), dtype="int64"), np.zeros((self.m, sizes.max()), dtype=bool)
        for j in range(self.m):
            idx = np.nonzero(area.muni_idx == j)[0]
            pad[j, : len(idx)], pmask[j, : len(idx)] = idx, True
        t = lambda a, kind=f32: torch.as_tensor(np.ascontiguousarray(a), dtype=kind, device=dev)
        self.pad, self.pmask, self.muni_idx = t(pad, torch.long), t(pmask, torch.bool), t(area.muni_idx, torch.long)
        self.x, self.survey, self.n_score = t(area.x), t(area.survey), t(area.n_score)
        self.unseen_w, self.houses = t(area.unseen_w), t(area.n)
        self.unknown = float(area.unknown_cost)
        self.shift = float(multi.shift_of(multi.F0))
        self.fac = float((multi.F0 + 1.0) * norm.pdf(self.shift))             # expected misjudged share for one unit of std
        self.sizes = sizes
        # The scales of the inputs: the block input_scales of methods/planner_network.yaml, with the `from_world` values of the
        # present world. A loaded checkpoint can replace them (load_checkpoint).
        self.method = world.method(METHOD)
        self.zero_shot = False
        self.set_scales(self.method.scales(self.world_values()))
        # The report sets of the world (report.sets: a name and a list of groups): today chumanubri and dharche.
        self.far_sets = {name: mask.copy() for name, mask in area.report_sets.items()}
        self.far = np.zeros(self.n, dtype=bool)                                                   # the wards of each report set
        for mask in self.far_sets.values():
            self.far = self.far | mask
        self.depth = [int(k) for k in PL["depth_set"]]
        self._cost = {}
        self.maps = {}
        self.flight_cache = {}                     # the static tables of H-S5 of each road state (step 5, finding 9)

    # ----- scales of the inputs -----

    def world_values(self) -> dict:
        """The `from_world` values of the block input_scales for the present world: the budget hours of a team, the
        number of teams (the start rows of the main start set), the number of units, the centre of the unit points and
        the number of groups (the scale charge_units, open point O7 of the step 7 plan)."""
        area = self.area
        return {"team_hours": float(multi.T), "teams": len(area.start_rows[area.world.get("teams.main_start")]),
                "units": self.n, "xy_centre_km": area.xy_km.mean(axis=0), "groups": float(self.m)}

    def set_scales(self, sc: dict) -> None:
        """Use the input scales `sc` (a resolved block input_scales) and compute the static inputs with them."""
        dev, f32, area = self.device, torch.float32, self.area
        t = lambda a, kind=f32: torch.as_tensor(np.ascontiguousarray(a), dtype=kind, device=dev)
        sc = dict(sc)
        sc["xy_centre_km"] = np.asarray(sc["xy_centre_km"], dtype="float64")
        self.sc = sc
        xy = np.array(area.point_xy_km, dtype="float64")                       # each point of a cost table (world.attach)
        xy = (xy - sc["xy_centre_km"]) / sc["xy_km"]
        self.xy = t(xy)                                                        # (P, 2): the units, then the own points of the places
        self.static = torch.cat([self.x, torch.stack([self.survey / sc["survey_hours"], torch.log(self.houses) / sc["log_houses"],
                                                      torch.log1p(self.n_score) / sc["log_score_weight"], self.unseen_w], -1)], -1)
        if self.static.shape[1] != N_STATIC:
            raise SystemExit(f"STOP: a ward has {self.static.shape[1]} static inputs; the planner expects {N_STATIC} "
                             f"({N_STATIC - 4} map inputs plus 4)")
        n_muni = area.in_muni.T @ area.n
        centre = (area.in_muni.T @ (xy[: self.n] * area.n[:, None])) / n_muni[:, None]
        self.muni_static = t(np.column_stack([np.log(n_muni) / sc["group_log_houses"], self.sizes / sc["group_units"], centre]))   # (M, 4)

    def use_checkpoint_scales(self, ck: dict, name: str) -> None:
        """Set the input scales from a checkpoint (key input_scales) and print each difference to the scales of the
        method file with the present world. A difference gives the label "zero-shot" (self.zero_shot). Each checkpoint
        of version 6 stores its scales."""
        present = self.method.scales(self.world_values())
        stored = ck.get("input_scales")
        if stored is None:
            raise SystemExit(f"STOP: {name} stores no input scales")
        sc = dict(stored)
        diff = {k: (sc.get(k), present.get(k)) for k in sorted(set(sc) | set(present)) if not same_scale(sc.get(k), present.get(k))}
        for k, (a, b) in diff.items():
            log(f"{name}: input scale {k}: {a} in the checkpoint, {b} in the method file with the present world")
        self.zero_shot = bool(diff)
        if diff:
            log(f"{name}: the run uses the scales of the checkpoint: zero-shot")
        self.set_scales(sc)

    # ----- data -----

    def costs(self, ids, kind: str = "train") -> np.ndarray:
        """Cost tables of road states with a cache: the kind "train" (files train_XXX.npy, the training and the
        validation states) or "test" (files test_XXX.npy). The kind "test" stops outside `evaluate --set test`
        (change C8.1)."""
        if kind not in ("train", "test"):
            raise SystemExit(f"STOP: the kind of a road state is train or test, not {kind!r}")
        if kind == "test" and CAMPAIGN_SET["name"] != "test":
            raise SystemExit("STOP: a test road state outside 'evaluate --set test' (change C8.1 of step 8)")
        key = (lambda k: k) if kind == "train" else (lambda k: ("test", k))
        for k in set(int(i) for i in ids):
            if key(k) not in self._cost:
                self._cost[key(k)] = multi.load_costs(kind, [k])[0]
        return np.stack([self._cost[key(int(i))] for i in ids])

    def campaign(self, ids, y: np.ndarray, pool=None, teams: int = None, fleet=None, cls=None, kind: str = "train") -> PlannerCampaign:
        """A batch of planner campaigns on the road states `ids` of the kind `kind` (train: files train_XXX.npy; test:
        files test_XXX.npy, only in `evaluate --set test`) and the damage maps `y`. The campaigns use the cache of the
        static tables of H-S5 of this object (the key of a test state is "test_<id>"). A campaign with another fleet
        (`fleet`) builds its own tables. `cls` replaces the class PlannerCampaign (a test with an order mask)."""
        ids = [int(i) for i in ids]
        cls = PlannerCampaign if cls is None else cls
        own = fleet is None
        rids = ids if kind == "train" else [f"test_{i}" for i in ids]
        return cls(self.area, self.costs(ids, kind), y, pool=pool, teams=teams, fleet=fleet, road_ids=rids if own else None,
                   flight_cache=self.flight_cache if own else None)

    def load_maps(self, kind: str) -> np.ndarray:
        if kind not in self.maps:
            self.maps[kind] = np.load(self.area.world.file({"train": "maps.train", "val": "maps.validation"}[kind]))
        return self.maps[kind]

    # ----- map model and errors -----

    @torch.no_grad()
    def belief_reference(self, y: torch.Tensor, rev: torch.Tensor) -> tuple:
        """Estimate of the map model for the maps `y` (B, N) with the surveyed wards `rev` (B, N), with the forward
        pass of src/tnp.py. As tnp.predict."""
        mean, std = self.model(self.x.unsqueeze(0).expand(len(y), -1, -1), y, rev, torch.ones_like(rev))
        return torch.where(rev, y, mean), torch.where(rev, torch.zeros_like(std), std)

    @torch.no_grad()
    def belief(self, y: torch.Tensor, rev: torch.Tensor) -> tuple:
        """The same estimate as belief_reference() with less work: the same weights and the same mathematics.

        In the TNP-D each ward attends to the surveyed wards only. The forward pass of src/tnp.py computes the
        attention to all 945 wards and then masks the wards without a survey. This function gathers the surveyed
        wards first, so the attention table has (number of surveyed wards) columns in place of 945. The command
        `check` compares the two results (they agree to the rounding of float32)."""
        model, b, n = self.model, rev.shape[0], rev.shape[1]
        flag = rev.float()
        h = model.embed(torch.cat([self.x.unsqueeze(0).expand(b, -1, -1), (y * flag).unsqueeze(-1), flag.unsqueeze(-1)], -1))
        count = rev.sum(1)
        m = int(count.max())
        m = min(n, 64 * ((m + 63) // 64))                 # table widths in steps of 64: the GPU memory blocks are used again
        if m > 0:
            order = torch.argsort(rev.int(), dim=1, descending=True, stable=True)[:, :m]          # the surveyed wards of each map first
            valid = (torch.arange(m, device=rev.device)[None] < count[:, None])[:, None, None, :]  # (B, 1, 1, m)
        for layer in model.layers:
            att = layer.attention
            d = h.shape[-1]
            heads, hd = att.heads, d // att.heads
            if m > 0:
                qkv = att.qkv(h).view(b, n, 3, heads, hd)
                q = qkv[:, :, 0].permute(0, 2, 1, 3)                                              # (B, heads, N, hd)
                kv = qkv[:, :, 1:].gather(1, order[:, :, None, None, None].expand(-1, -1, 2, heads, hd))
                k, v = kv[:, :, 0].permute(0, 2, 1, 3), kv[:, :, 1].permute(0, 2, 1, 3)            # (B, heads, m, hd)
                score = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
                attn = torch.nan_to_num(torch.softmax(score.masked_fill(~valid, float("-inf")), dim=-1), nan=0.0)
                a = att.out((attn @ v).transpose(1, 2).reshape(b, n, d))
            else:
                a = att.out.bias.expand(b, n, d)                                                  # no surveyed ward: the attention gives zero
            h = layer.norm1(h + a)
            h = layer.norm2(h + layer.ff(h))
        out = model.head(h)
        mean, std = torch.sigmoid(out[..., 0]), F.softplus(out[..., 1]) + tnp.T["sigma_min"]
        return torch.where(rev, y, mean), torch.where(rev, torch.zeros_like(std), std)

    # The charge for unseen houses comes from the functions of src/multi.py only (unseen_units, ward_charge and the
    # weights MultiCampaign.iso_w). A change of the form of the charge in config.yaml then changes the reward, the
    # value in the priors and the inputs of the planner with no change of this module.

    def units(self, env, open_np: np.ndarray) -> torch.Tensor:
        """Charge units of each municipality for the open wards `open_np` (B, N), numpy bool. Shape (B, M), float64.
        The charge in equivalent houses is `area.unknown_cost` times the sum over the municipalities."""
        u = multi.unseen_units(self.area, open_np, getattr(env, "iso_w", None))
        return torch.as_tensor(u, dtype=torch.float64, device=self.device)

    def charge(self, env, unclaimed_np: np.ndarray) -> torch.Tensor:
        """Charge units that a complete survey of each unclaimed ward removes now. Shape (B, N)."""
        c = multi.ward_charge(self.area, unclaimed_np, getattr(env, "iso_w", None))
        return torch.as_tensor(c, dtype=torch.float32, device=self.device)

    def isolation(self, env) -> torch.Tensor:
        """Weight of each municipality in the charge (B, M). It is 1 when the form of the charge has no weights."""
        w = getattr(env, "iso_w", None)
        if w is None:
            return torch.ones(env.b, self.m, device=self.device)
        return torch.as_tensor(w, dtype=torch.float32, device=self.device)

    def true_error(self, y, mean, std, rev, units_rev) -> tuple:
        """Realised error in the score form against the simulated truth: for each ward (B, N), and the total with the
        charge for the unseen houses (B,), float64. A ward with a complete survey has no error. `units_rev` (B, M)
        are the charge units for the wards without a complete survey."""
        est = (mean + self.shift * std).clamp(0.0, 1.0)
        ew = self.n_score * (multi.F0 * (y - est).clamp_min(0.0) + (est - y).clamp_min(0.0)) * ~rev
        return ew, ew.double().sum(-1) + self.unknown * units_rev.sum(-1)

    # ----- inputs of the policy -----

    def observe(self, env, mean, std, rev, units_rev) -> tuple:
        """Inputs of the policy for the deciding team of each campaign (plan of step 7, section 2.4). Returns (obs, full).

        The function reads the quote Q = env.options() of step 5 and its mask okm = Q["ok"] (the world and the order
        mask, S5-3). Each formula reads only the masked arrays trc, hh0 and wt0 (the rule of finite inputs). `obs` has
        the tensors that the networks read and the masks. `full` has the ward tables for the pointer and the flight head.
        Nothing in `obs` comes from the simulated truth: `mean` equals the label only for a ward with a complete survey.
        `units_rev` (B, M) are the charge units of each municipality for the wards without a complete survey.

        The two road-belief columns of each ward (E31; plan, "Corrections for E31") read the optional campaign arrays
        `belief_spread` (B, N) in hours and `no_path_chance` (B, N). With known roads (study 1) the campaign has neither:
        the spread is 0 and the chance is the flag "no ground path from the team" (Q["ground"] infinite)."""
        dev, f32, area, n, T, sc = self.device, torch.float32, self.area, self.n, env.T, self.sc
        rows, b, H = env.rows, env.b, env.H
        Q = env.options()
        avail_np = env.heli.avail()                                            # valid after options() (step 5, finding 7)
        now_np = env.now
        cap = sc["trip_cap_hours"]
        okm_np = Q["ok"]                                                       # (B, 1 + 2H, N)
        with np.errstate(invalid="ignore"):
            tr = Q["W"] - now_np[:, None, None]
        trc_np = np.where(okm_np, np.minimum(tr, cap), cap)
        hh0_np = np.where(okm_np, Q["hh"], 0.0)
        wt0_np = np.where(okm_np, Q["wait"], 0.0)
        ground_np = Q["ground"]
        spread_np = getattr(env, "belief_spread", None)
        chance_np = getattr(env, "no_path_chance", None)
        spread_np = np.zeros((b, n)) if spread_np is None else np.asarray(spread_np, dtype="float64")
        chance_np = (~np.isfinite(ground_np)).astype("float64") if chance_np is None else np.asarray(chance_np, dtype="float64")
        exists_f = np.isfinite(Q["W"][:, 1:]).any(axis=1) if H else np.zeros((b, n), dtype=bool)
        left = T - env.clock[rows, env.team]
        unclaimed = ~np.isfinite(env.done_at)
        tmuni_np = np.where(env.pos < n, area.muni_idx[np.minimum(env.pos, n - 1)], -1)
        until = np.clip(env.clock - env.now[:, None], 0.0, sc["team_free_cap_hours"])
        done_in = np.clip(np.where(unclaimed, 0.0, env.done_at - env.now[:, None]), 0.0, sc["survey_done_cap_hours"])
        tj = env.team_job
        jd = np.take_along_axis(env.heli.job_D, np.maximum(tj, 0).astype("int64"), axis=1)
        on_job = (tj >= 0) & (jd > env.now[:, None])                           # T9: a booked job that did not depart
        t = lambda a, kind=f32: torch.as_tensor(np.ascontiguousarray(a), dtype=kind, device=dev)
        okm, trc, hh0, wt0 = t(okm_np, torch.bool), t(trc_np), t(hh0_np), t(wt0_np)
        std_x, bf_x = t(Q["std"], torch.long), t(Q["best_flight"], torch.long)
        gx = lambda z, idx: z.gather(1, idx.unsqueeze(1)).squeeze(1)          # a (B, 1 + 2H, N) array at the transport idx (B, N)
        feas = okm.any(1)                                                      # the possible wards (A13 rule 3)
        rg = okm[:, 0]
        rf = okm[:, 1:].any(1) if H else torch.zeros_like(rg)
        surv = self.survey[None]
        trc_std, trc_bf = gx(trc, std_x), gx(trc, bf_x)
        has_bf = bf_x > 0
        big = torch.full((), BIG, device=dev)
        inf = torch.full((), float("inf"), device=dev)
        trS = torch.where(feas, trc_std + surv, big)                           # hours until the survey is complete (standard transport)
        early = torch.where(okm, trc + surv[:, None], big).min(1).values       # the earliest completion over the ok transports
        ground_t = t(np.minimum(ground_np, cap))
        unc = t(unclaimed, torch.bool)
        other = t(np.minimum(env.others_ready(), cap))
        claimed = ~unc & ~rev
        # Value of a survey of each ward in equivalent houses: the charge that it removes plus its own term.
        own = self.fac * self.n_score * std * unc
        chg = self.unknown * self.charge(env, unclaimed)                       # charge that a survey of the ward removes, in houses
        units_unc = self.units(env, unclaimed)                                 # charge units if each claimed ward counts as seen
        iso = self.isolation(env)                                              # weight of each municipality in the charge
        val = chg + own
        vS = val / trS * feas                                                  # value per hour with the standard transport
        spread, chance = t(spread_np), t(chance_np)
        # Municipality level: gather the wards of each municipality, (B, M, Mmax).
        pad, pm = self.pad, self.pmask[None]
        G = lambda z: z[..., pad]
        padb = self.pad[None].expand(b, -1, -1)
        with_survey = bool(PL["trip_with_survey"])
        fa, fo = G(feas) & pm, G(unc) & pm
        gval, gsurv = G(val), self.survey[pad][None].expand(b, -1, -1)
        V = (gval * fa).sum(-1)
        trip_S = torch.where(fa, G(trS if with_survey else torch.where(feas, trc_std, big)), big).min(-1).values
        has_S = fa.any(-1)
        # The H-S2 flight: for each municipality the ward with the lowest completion by that flight (G_M of section 2.4),
        # the lower ward index at a tie.
        fflag = has_bf & gx(okm, bf_x)
        has_f = (G(fflag) & pm).any(-1)
        f_key = torch.where(fflag, trc_bf + (surv if with_survey else 0.0), big)
        trip_f, arg_f = torch.where(pm, G(f_key), inf).min(-1)
        ward_M = padb.gather(2, arg_f.unsqueeze(-1)).squeeze(-1)               # (B, M)
        o_m = torch.where(fo, G(other) + (gsurv if with_survey else 0.0), big).min(-1).values.clamp(max=sc["group_rival_cap_hours"])
        L_V = torch.log1p(V / sc["house_scale"])
        off = sc["log_hours_offset"]
        L_S, L_f, L_o = torch.log(trip_S + off) * has_S, torch.log(trip_f + off) * has_f, torch.log(o_m + off)
        riv_S, riv_f = (L_S - L_o).clamp_min(0.0) * has_S, (L_f - L_o).clamp_min(0.0) * has_f
        tm, team, act = t(tmuni_np, torch.long), t(env.team, torch.long), t(env.active, torch.bool)
        waits = t(env.waits, torch.bool)
        r = torch.arange(b, device=dev)
        deciding = torch.arange(env.K, device=dev)[None] == team[:, None]
        committed = torch.zeros(b, self.m, device=dev).scatter_add_(1, tm.clamp_min(0), (act & ~deciding & (tm >= 0)).float())
        # Value per hour of each municipality, as in the greedy loop of the measurements: the best over the depths k of
        # (sum of the k wards with the most value per survey hour) / (trip + their survey hours). The trip is the trip
        # of the standard transport (no survey hours).
        key = torch.where(fa, gval / gsurv, torch.full_like(gval, -1.0))
        order = key.argsort(-1, descending=True)
        cv, ch = (gval * fa).gather(-1, order).cumsum(-1), (gsurv * fa).gather(-1, order).cumsum(-1)
        count = fa.sum(-1)
        entry = torch.where(fa, G(trc_std), big).min(-1).values
        mval = torch.zeros(b, self.m, device=dev)
        for k in self.depth:
            at = (count.clamp(max=k) - 1).clamp_min(0).unsqueeze(-1)
            v_k = cv.gather(-1, at).squeeze(-1) / (entry + ch.gather(-1, at).squeeze(-1))
            mval = torch.maximum(mval, torch.where(count > 0, v_k, torch.zeros_like(v_k)))
        # Stay or move.
        cur = tm[r, team]
        cur0, in_muni = cur.clamp_min(0), cur >= 0
        stay_avail = has_S[r, cur0] & in_muni
        stay_v = (G(vS) * fa)[r, cur0].max(-1).values
        alt = torch.where((torch.arange(self.m, device=dev)[None] == cur[:, None]), torch.zeros_like(mval), mval)
        alt_v = alt.max(-1).values
        mmask = has_S.clone()
        mmask[r, cur0] = mmask[r, cur0] & ~stay_avail                          # "stay" replaces a move to the present municipality
        move_avail = mmask.any(-1)
        stay_comp = (torch.log(stay_v.clamp_min(1e-6)) - torch.log(alt_v.clamp_min(1e-6))).clamp(-sc["stay_comp_cap"], sc["stay_comp_cap"])
        # Ward inputs (dynamic part, group W).
        lt = lambda z: torch.log(z + off) / sc["log_hours"]
        lv = lambda z: torch.log1p(z / sc["value_houses"]) / sc["log_value"]
        wcap = lambda z: z.clamp(0.0, sc["flight_wait_cap_hours"]) / sc["flight_wait_hours"]
        in_cur = self.muni_idx[None] == cur[:, None]
        hh_bf, wt_bf, wt_std = gx(hh0, bf_x), gx(wt0, bf_x), gx(wt0, std_x)
        w22 = spread.clamp(0.0, sc["belief_spread_cap_hours"]) / sc["belief_spread_hours"]
        wdyn = torch.stack([mean, std, rev.float(), claimed.float(), unc.float(), mean * rev, lt(ground_t), t(exists_f),
                            lt(trc_bf) * has_bf, hh_bf / sc["flight_hours"], rg.float(), rf.float(), lt(other), lv(val),
                            lv(own), torch.log1p(vS / sc["rate"]) / sc["log_rate"],
                            t(done_in) / sc["survey_done"] * claimed, in_cur.float(), lv(chg),
                            torch.log1p(iso[:, self.muni_idx]) / sc["log_isolation_weight"], (std_x > 0).float(), wcap(wt_bf),
                            w22, chance], -1)
        # Municipality inputs (group M). The first 6 columns are the parts of the prior. Then the 4 static columns, then
        # the 8 new columns 27 to 34.
        gw = self.houses[pad][None] * fo
        wsum = gw.sum(-1).clamp_min(1.0)
        is_cur = (torch.arange(self.m, device=dev)[None] == cur[:, None]).float()
        gu = self.unseen_w[pad][None] * pm
        g0 = G(rg) & pm
        has_g0 = g0.any(-1)
        trip_0 = torch.where(g0, G(trc[:, 0] + surv), big).min(-1).values
        _, arg_S = torch.where(fa, G(trS), inf).min(-1)
        ward_S = padb.gather(2, arg_S.unsqueeze(-1)).squeeze(-1)                # the ward of m with the lowest trS
        hw = self.houses[pad][None] * pm
        zero = torch.zeros(b, self.m, device=dev)
        mfeat = torch.stack([L_V, L_S, L_f, riv_S, riv_f, committed, has_S.float(), has_f.float(),
                             hh_bf.gather(1, ward_M) / sc["flight_hours"] * has_f,
                             lt(o_m.clamp(max=sc["group_rival_input_cap_hours"])),
                             fo.sum(-1) / sc["group_open_units"], (G(claimed) & pm).sum(-1) / sc["group_claimed_units"], (G(rev) * gu).sum(-1),
                             (G(unc) * gu).sum(-1), (G(mean) * gw).sum(-1) / wsum, (G(std) * gw).sum(-1) / wsum,
                             (gsurv * fo).sum(-1) / sc["group_survey_hours"],
                             torch.log1p((G(own) * pm).sum(-1) / sc["group_own_houses"]) / sc["log_group_own"],
                             torch.log1p(mval / sc["group_rate"]) / sc["log_group_rate"], is_cur,
                             units_rev.float(), units_unc.float(), torch.log1p(iso) / sc["log_isolation_weight"]], -1)
        new_m = torch.stack([lt(trip_0) * has_g0, wcap(wt_bf.gather(1, ward_M)) * has_f, zero, zero, zero, zero,
                             w22.gather(1, ward_S) * has_S, (hw * G(chance)).sum(-1) / hw.sum(-1)], -1)
        mfeat = torch.cat([mfeat, self.muni_static[None].expand(b, -1, -1), new_m], -1)
        # Team inputs (group T) and global inputs (group G).
        pos = t(env.pos, torch.long)
        clock = t(env.clock)
        tfeat = torch.cat([self.xy[pos], torch.stack([(T - clock) / sc["team_hours"], t(until) / sc["team_free"], act.float(),
                                                      deciding.float(), (pos >= n).float(), waits.float(), t(on_job)], -1)], -1)
        now = t(now_np)
        units_left = units_rev.sum(-1).float()
        loss = self.fac * (self.n_score * std * ~rev).sum(-1) + self.unknown * units_left
        gfeat = torch.stack([now / sc["team_hours"], t(avail_np) / sc["helicopter_hours"], units_left / sc["charge_units"],
                             rev.sum(-1) / sc["units"], claimed.sum(-1) / sc["claimed_units"], (act & ~waits).sum(-1) / sc["teams"],
                             t(left) / sc["team_hours"], loss / sc["remaining_error"], stay_avail.float(), move_avail.float(),
                             stay_comp / sc["stay_comp"], torch.log1p(alt_v / sc["best_other_rate"]) / sc["log_best_other_rate"],
                             (act & waits).sum(-1) / sc["teams"]], -1)
        # The helicopter tokens (group H), (B, H, 8).
        fl, st = env.fleet, env.heli
        if H:
            hp = st.h_pos.astype("int64")
            lj_ok = (st.lj_id >= 0) & (st.lj_S >= now_np[:, None] - 1e-9)
            per = env.persons[rows, env.team]
            hcols = np.stack([np.clip(st.h_free - now_np[:, None], 0.0, sc["heli_free_cap_hours"]) / sc["heli_free_hours"],
                              st.h_fuel / fl.tank[None],
                              np.minimum(fl.to_fuel[np.arange(H)[None], hp] / (fl.tank - fl.reserve)[None], 5.0),
                              np.where(lj_ok, (fl.seats[None] - st.lj_persons) / fl.seats[None], 0.0),
                              np.where(lj_ok, np.clip(st.lj_S - now_np[:, None], 0.0, sc["boarding_cap_hours"]) / sc["boarding_hours"], 0.0),
                              ((now_np[:, None] >= fl.start_hour[None] - 1e-9) & (fl.seats[None] >= per[:, None])).astype("float64")], -1)
            hfeat = torch.cat([self.xy[t(fl.pt[hp], torch.long)], t(hcols)], -1)
        else:
            hfeat = torch.zeros(b, 0, FH, device=dev)
        # The flight options of each pair (municipality, helicopter) (group Q), (B, M, H, 8): the new job h, then the join h.
        if H:
            okf = okm[:, 1:]                                                   # (B, 2H, N)
            mn, arg = torch.where(pm[:, None], G(torch.where(okf, trc[:, 1:] + surv[:, None], big)), inf).min(-1)    # (B, 2H, M)
            hasq = (G(okf) & pm[:, None]).any(-1)
            ward_q = self.pad[None, None].expand(b, 2 * H, -1, -1).gather(3, arg.unsqueeze(-1)).squeeze(-1)    # G_x of each m
            qx = torch.stack([lt(mn) * hasq, wcap(wt0[:, 1:].gather(2, ward_q)) * hasq,
                              hh0[:, 1:].gather(2, ward_q) / sc["flight_hours"] * hasq, hasq.float()], -1)      # (B, 2H, M, 4)
            qfeat = torch.cat([qx[:, :H], qx[:, H:]], -1).permute(0, 2, 1, 3).contiguous()
        else:
            qfeat = torch.zeros(b, self.m, 0, FQ, device=dev)
        obs = {"wdyn": wdyn.half().float(), "mfeat": mfeat, "mmask": mmask, "tfeat": tfeat, "tmuni": tm, "team": team,
               "gfeat": gfeat, "hfeat": hfeat, "qfeat": qfeat.half().float(), "stay_avail": stay_avail, "move_avail": move_avail,
               "stay_comp": stay_comp, "cur": cur0}
        full = {"Q": Q, "feas": feas, "trS": trS, "vS": vS, "val": val, "early": early, "wt_std": wt_std, "std_x": std_x,
                "bf_x": bf_x, "okm": okm, "trc": trc, "hh0": hh0, "wt0": wt0, "via": t(Q["via"], torch.bool), "unc": unc,
                "units_unc": units_unc, "tol": float(env.fleet.tol), "wdyn_raw": wdyn, "qfeat_raw": qfeat}
        return obs, full

    def pointer_inputs(self, full: dict, m_sel, stay) -> tuple:
        """Inputs of the ward pointer for the chosen municipality: the wards (B, Mmax), their mask (the possible wards),
        the part of the prior (log of the value per hour with the standard transport), and 7 inputs for each ward."""
        wards = self.pad[m_sel]
        g = lambda z: z.gather(1, wards)
        feas = g(full["feas"])
        mask = feas & self.pmask[m_sel]
        sc = self.sc
        lt = lambda z: torch.log(z + sc["log_hours_offset"]) / sc["log_hours"]
        vS, val = g(full["vS"]), g(full["val"])
        f = feas.float()
        pfeat = torch.stack([lt(g(full["trS"]).clamp(max=sc["trip_cap_hours"])) * f,
                             torch.log1p(vS / sc["pointer_rate"]) / sc["log_pointer_rate"],
                             torch.log1p(val / sc["pointer_value"]) / sc["log_pointer_value"],
                             (g(full["std_x"]) > 0).float(), stay.float().unsqueeze(-1) * torch.ones_like(vS),
                             lt(g(full["early"])) * f,
                             g(full["wt_std"]).clamp(0.0, sc["flight_wait_cap_hours"]) / sc["flight_wait_hours"]], -1)
        return wards, mask, torch.log(vS.clamp_min(1e-6)), pfeat

    def flight_inputs(self, full: dict, ward: torch.Tensor, mode: str) -> tuple:
        """Inputs of the flight head for the selected ward `ward` (B,) (group F: 7 columns for each transport) and the
        permitted transports of the arm or the evaluation switch `mode` (section 2.6). Shapes (B, 1 + 2H, 7) and
        (B, 1 + 2H). The mask is a subset of Q["ok"] at the ward."""
        sc, Q, okm = self.sc, full["Q"], full["okm"]
        b, X = okm.shape[0], okm.shape[1]
        H = (X - 1) // 2
        g3 = lambda z: z.gather(2, ward.view(b, 1, 1).expand(-1, z.shape[1], 1)).squeeze(-1)
        okj, trcj, hhj, wtj = g3(okm), g3(full["trc"]), g3(full["hh0"]), g3(full["wt0"])
        f = okj.float()
        svj = self.survey[ward].unsqueeze(1)
        xs = torch.arange(X, device=ward.device)[None]
        stdj, bfj = full["std_x"].gather(1, ward[:, None]), full["bf_x"].gather(1, ward[:, None])
        save = (trcj[:, :1] - trcj).clamp(-sc["saving_cap_hours"], sc["saving_cap_hours"]) / sc["saving_hours"] * f
        save[:, 0] = 0.0
        via = torch.zeros_like(f)
        if H:
            via[:, 1:1 + H] = g3(full["via"]).float() * f[:, 1:1 + H]
        fx = torch.stack([torch.log(trcj + svj + sc["log_hours_offset"]) / sc["log_hours"] * f,
                          wtj.clamp(0.0, sc["flight_wait_cap_hours"]) / sc["flight_wait_hours"],
                          hhj / sc["flight_hours"], save, (xs == stdj).float(), ((xs == bfj) & (xs > 0)).float(), via], -1)
        j = ward.cpu().numpy()
        r = np.arange(b)
        tm = transport_mask(mode, Q["ok"][r, :, j], Q["W"][r, :, j], Q["hh"][r, :, j], Q["std"][r, j], Q["best_flight"][r, j],
                            full["tol"])
        return fx, torch.as_tensor(tm, device=ward.device)


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

def zero_linear(n_in: int, n_out: int) -> nn.Linear:
    """A linear layer that starts at zero: the learned correction is zero before the training."""
    layer = nn.Linear(n_in, n_out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def zero_inputs(layer: nn.Linear, cols) -> None:
    """Set the input weights of the columns `cols` of a linear layer to zero (the start rule of section 3.1: a new
    column that a layer reads together with old inputs starts with a weight of zero)."""
    with torch.no_grad():
        layer.weight[:, list(cols)] = 0.0


class Encoder(nn.Module):
    """Ward encoder, a pool for each municipality, and a transformer over the municipality tokens, the team tokens, one
    token for each helicopter and 1 global token (plan of step 7, section 2.3). With no helicopter the sequence has no
    helicopter token. The size of the network does not depend on the number of helicopters, teams or municipalities."""

    def __init__(self, layers: int, extra_ward: int = 0, extra_global: int = 0):
        super().__init__()
        d, dw, ds = PL["d_model"], PL["ward_dim"], PL["static_dim"]
        self.static = nn.Linear(N_STATIC, ds)
        self.ward = nn.Sequential(nn.Linear(ds + FW + extra_ward, dw), nn.ReLU(), nn.Linear(dw, dw), nn.ReLU())
        self.muni = nn.Sequential(nn.Linear(2 * dw + FM, d), nn.ReLU(), nn.Linear(d, d))
        self.team = nn.Sequential(nn.Linear(FT, d), nn.ReLU(), nn.Linear(d, d))
        self.team_muni = nn.Linear(d, d)
        self.not_at_unit = nn.Parameter(torch.zeros(d))          # the token part of a team that is not at a unit (an own point of a place)
        # The helicopter token reads only the group H, so it keeps the default random start (section 3.1).
        self.heli = nn.Sequential(nn.Linear(FH, d), nn.ReLU(), nn.Linear(d, d))
        self.glob = nn.Sequential(nn.Linear(FG + extra_global, d), nn.ReLU(), nn.Linear(d, d))
        self.kind = nn.Parameter(0.02 * torch.randn(4, d))       # municipality, team, helicopter, global
        layer = nn.TransformerEncoderLayer(d, PL["heads"], PL["feed_forward"], dropout=0.0, batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        zero_inputs(self.ward[0], [ds + c for c in NEW_W])
        zero_inputs(self.muni[0], [2 * dw + c for c in NEW_M])
        zero_inputs(self.team[0], NEW_T)
        zero_inputs(self.glob[0], NEW_G)

    def forward(self, world: World, wdyn, mfeat, tfeat, tmuni, hfeat, gfeat) -> tuple:
        """Returns the ward embeddings (B, N, dw) and the tokens of the municipalities (B, M, d), the teams (B, K, d),
        the helicopters (B, H, d) and the global token (B, d)."""
        b, m, d = len(wdyn), world.m, PL["d_model"]
        ew = self.ward(torch.cat([self.static(world.static).unsqueeze(0).expand(b, -1, -1), wdyn], -1))      # (B, N, dw)
        g = ew[:, world.pad]                                                                                # (B, M, Mmax, dw)
        mk = world.pmask[None, :, :, None]
        pooled = torch.cat([(g * mk).sum(2) / world.pmask.sum(1)[None, :, None], g.masked_fill(~mk, NEG).max(2).values], -1)
        tok_m = self.muni(torch.cat([pooled, mfeat], -1))
        at = tok_m.gather(1, tmuni.clamp_min(0).unsqueeze(-1).expand(-1, -1, d))
        at = torch.where((tmuni >= 0).unsqueeze(-1), at, self.not_at_unit.expand_as(at))
        tok_t = self.team(tfeat) + self.team_muni(at)
        tok_h = self.heli(hfeat)
        tok_g = self.glob(gfeat).unsqueeze(1)
        k, nh = tfeat.shape[1], hfeat.shape[1]
        h = self.norm(self.trunk(torch.cat([tok_m + self.kind[0], tok_t + self.kind[1], tok_h + self.kind[2], tok_g + self.kind[3]], 1)))
        return ew, h[:, :m], h[:, m:m + k], h[:, m + k:m + k + nh], h[:, -1]


class Policy(nn.Module):
    """The planner. Each logit is `sharpness x prior + correction`. The corrections start at zero.

    `transport` is the mode of part 4: learned (arm Full), flight_or_ground (V1), standard (V0), or an evaluation switch
    E0, E1, E2 (section 2.6). The default is the key learned_parts.transport of the method file."""

    def __init__(self, transport: str = None):
        super().__init__()
        d, dw, fd = PL["d_model"], PL["ward_dim"], PL["flight_dim"]
        self.transport = PL["transport"] if transport is None else transport
        if self.transport not in TRANSPORT_MODES:
            raise SystemExit(f"STOP: the transport mode {self.transport!r} is not one of {TRANSPORT_MODES}")
        self.enc = Encoder(PL["layers"])
        self.flight_sum = nn.Sequential(nn.Linear(2 * d + FQ, fd), nn.ReLU())              # one pair (municipality, helicopter)
        self.move, self.move_out = nn.Sequential(nn.Linear(3 * d + 2 * fd, d), nn.ReLU()), zero_linear(d, 1)
        self.stay, self.stay_out = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU()), zero_linear(d, 1)
        self.point, self.point_out = nn.Sequential(nn.Linear(dw + 2 * d + FP, d), nn.ReLU()), zero_linear(d, 1)
        self.g_mlp, self.g_out = nn.Sequential(nn.Linear(dw + 2 * d + FX, fd), nn.ReLU()), zero_linear(fd, 1)
        self.h_mlp, self.h_out = nn.Sequential(nn.Linear(dw + 3 * d + 2 * FX, fd), nn.ReLU()), zero_linear(fd, 2)
        self.prior = nn.ParameterDict({k: nn.Parameter(torch.tensor(float(PL[v]))) for k, v in PRIOR_KEYS.items()})
        self.register_buffer("sharp", torch.tensor([float(PL["move_sharpness"]), float(PL["stay_sharpness"]),
                                                    float(PL["pointer_sharpness"]), float(PL["transport_sharpness"])]))
        # The start rule of section 3.1 for the new inputs of the heads.
        zero_inputs(self.flight_sum[0], range(2 * d, 2 * d + FQ))                          # the group Q
        zero_inputs(self.move[0], range(3 * d, 3 * d + 2 * fd))                            # f_mean and f_max
        zero_inputs(self.point[0], [dw + 2 * d + c for c in NEW_P])
        zero_inputs(self.g_mlp[0], range(dw + 2 * d, dw + 2 * d + FX))                     # the group F
        zero_inputs(self.h_mlp[0], range(dw + 2 * d, dw + 3 * d + 2 * FX))                 # the helicopter token and the group F

    def last_layers(self) -> dict:
        return {"move": self.move_out, "stay": self.stay_out, "pointer": self.point_out, "ground": self.g_out, "heli": self.h_out}

    def heads(self, world: World, obs: dict) -> tuple:
        """The tokens and the logits of parts 1 and 2: (ew, hm, q, hh, lm (B, M), ls (B,))."""
        ew, hm, ht, hh, hg = self.enc(world, obs["wdyn"], obs["mfeat"], obs["tfeat"], obs["tmuni"], obs["hfeat"], obs["gfeat"])
        r = torch.arange(len(hg), device=hg.device)
        q = ht[r, obs["team"]]
        b, m, nh, fd = hm.shape[0], hm.shape[1], hh.shape[1], PL["flight_dim"]
        ctx = torch.cat([q, hg], -1).unsqueeze(1).expand(-1, m, -1)
        if nh:
            f = self.flight_sum(torch.cat([hm.unsqueeze(2).expand(-1, -1, nh, -1), hh.unsqueeze(1).expand(-1, m, -1, -1),
                                           obs["qfeat"]], -1))                               # (B, M, H, fd)
            av = obs["hfeat"][..., 7] > 0.5                                                    # H8: the helicopter is available
            avm = av[:, None, :, None]
            f_mean = (f * avm).sum(2) / av.sum(1).clamp_min(1)[:, None, None]
            f_max = torch.where(av.any(1)[:, None, None], f.masked_fill(~avm, NEG).max(2).values, torch.zeros_like(f_mean))
        else:
            f_mean = f_max = torch.zeros(b, m, fd, device=hm.device)
        mf, p = obs["mfeat"], self.prior
        base = p["value"] * mf[..., 0] - p["trip"] * mf[..., 1] - p["rival"] * mf[..., 3] - p["committed"] * mf[..., 5]
        lm = (self.sharp[0] * base + self.move_out(self.move(torch.cat([hm, ctx, f_mean, f_max], -1))).squeeze(-1)).masked_fill(~obs["mmask"], NEG)
        ls = self.sharp[1] * (p["stay"] * obs["stay_comp"] + p["stay_bias"])
        ls = ls + self.stay_out(self.stay(torch.cat([q, hm[r, obs["cur"]], hg], -1))).squeeze(-1)
        return ew, hm, q, hh, lm, ls

    def pointer(self, ew, hm, q, wards, mask, pcomp, pfeat, m_sel) -> torch.Tensor:
        r = torch.arange(len(q), device=q.device)
        k = wards.shape[1]
        z = torch.cat([ew.gather(1, wards.unsqueeze(-1).expand(-1, -1, ew.shape[-1])), hm[r, m_sel].unsqueeze(1).expand(-1, k, -1),
                       q.unsqueeze(1).expand(-1, k, -1), pfeat], -1)
        lp = self.sharp[2] * self.prior["pointer"] * pcomp + self.point_out(self.point(z)).squeeze(-1)
        return lp.masked_fill(~mask, NEG)

    def flight(self, ew, hm, q, hh, ward, m_sel, fx, tmask) -> tuple:
        """Part 4 (section 2.7): the logits (B, 1 + 2H) in the index order of step 5 [ground, new 0 .. new H-1,
        join 0 .. join H-1], masked by `tmask`, and the corrections (B, 1 + 2H) before the prior and the mask. One
        part `h_mlp` serves each helicopter (the one flight head of the rule book)."""
        r = torch.arange(len(q), device=q.device)
        nh = hh.shape[1]
        base = torch.cat([ew[r, ward], hm[r, m_sel], q], -1)
        corr = self.g_out(self.g_mlp(torch.cat([base, fx[:, 0]], -1)))                         # (B, 1)
        if nh:
            hin = torch.cat([base.unsqueeze(1).expand(-1, nh, -1), hh, fx[:, 1:1 + nh], fx[:, 1 + nh:]], -1)
            c = self.h_out(self.h_mlp(hin))                                                     # (B, H, 2): new job h, join h
            corr = torch.cat([corr, c[..., 0], c[..., 1]], 1)
        lx = self.sharp[3] * self.prior["std"] * fx[..., 4] + corr                               # fx column 4 (F5): the standard transport
        return lx.masked_fill(~tmask, NEG), corr

    @torch.no_grad()
    def act(self, world: World, obs: dict, full: dict, greedy: bool) -> dict:
        """Choose top down: stay or move, then the municipality, then the ward, then the transport. The log-probability
        of the decision is the sum of the parts in use. Part 4 has no term in the arm V0 and in the switches E0 to E2."""
        ew, hm, q, hh, lm, ls = self.heads(world, obs)
        b, dev = len(ls), ls.device
        both = obs["stay_avail"] & obs["move_avail"]
        stay = (ls >= 0) if greedy else (torch.rand(b, device=dev) < torch.sigmoid(ls))
        stay = torch.where(both, stay, obs["stay_avail"])
        logpm = torch.log_softmax(lm, -1)
        mv = logpm.argmax(-1) if greedy else torch.multinomial(logpm.exp(), 1).squeeze(-1)
        m_sel = torch.where(stay, obs["cur"], mv)
        wards, mask, pcomp, pfeat = world.pointer_inputs(full, m_sel, stay)
        lp = self.pointer(ew, hm, q, wards, mask, pcomp, pfeat, m_sel)
        logpw = torch.log_softmax(lp, -1)
        slot = logpw.argmax(-1) if greedy else torch.multinomial(logpw.exp(), 1).squeeze(-1)
        ward = wards.gather(1, slot.unsqueeze(1)).squeeze(1)
        fx, tmask = world.flight_inputs(full, ward, self.transport)
        lx, corr = self.flight(ew, hm, q, hh, ward, m_sel, fx, tmask)
        logpx = torch.log_softmax(lx, -1)
        x = logpx.argmax(-1) if greedy else torch.multinomial(logpx.exp(), 1).squeeze(-1)
        zero = torch.zeros_like(ls)
        lp_x = logpx.gather(1, x.unsqueeze(1)).squeeze(1) if self.transport in LEARNED_TRANSPORT else zero
        logp = (torch.where(both, torch.where(stay, F.logsigmoid(ls), F.logsigmoid(-ls)), zero)
                + torch.where(stay, zero, logpm.gather(1, mv.unsqueeze(1)).squeeze(1)) + logpw.gather(1, slot.unsqueeze(1)).squeeze(1) + lp_x)
        # The entropy of part 4 over the permitted transports (the tune of C8 reads it). It is 0 for one permitted transport.
        h_x = -torch.where(tmask, logpx.exp() * logpx, torch.zeros_like(logpx)).sum(-1)
        return {"stay": stay, "m_sel": m_sel, "slot": slot, "ward": ward, "transport": x, "pmask": mask, "pcomp": pcomp,
                "pfeat": pfeat, "tmask": tmask, "fx": fx, "logp": logp, "both": both,
                "p_move": logpm.max(-1).values.exp(), "p_point": logpw.max(-1).values.exp(), "p_stay": torch.sigmoid(ls),
                "p_transport": logpx.max(-1).values.exp(), "h_x": h_x, "lm": lm, "ls": ls, "lp": lp, "lx": lx, "corr_x": corr}

    def evaluate(self, world: World, bt: dict) -> tuple:
        """Log-probability and entropy of stored decisions under the present parameters. The last item of the result
        has the entropy of each part and two masks: `both` (stay or move was a choice) and `multi` (two or more
        permitted transports)."""
        ew, hm, q, hh, lm, ls = self.heads(world, bt)
        both, stay, zero = bt["stay_avail"] & bt["move_avail"], bt["stay"], torch.zeros_like(ls)
        lp_s = torch.where(both, torch.where(stay, F.logsigmoid(ls), F.logsigmoid(-ls)), zero)
        ps = torch.sigmoid(ls)
        h_s = -(ps * F.logsigmoid(ls) + (1.0 - ps) * F.logsigmoid(-ls)) * both
        logpm = torch.log_softmax(lm, -1)
        lp_m = torch.where(stay, zero, logpm.gather(1, bt["m_sel"].unsqueeze(1)).squeeze(1))
        h_m = -(logpm.exp() * logpm).sum(-1) * ~stay
        wards = world.pad[bt["m_sel"]]
        logpw = torch.log_softmax(self.pointer(ew, hm, q, wards, bt["pmask"], bt["pcomp"], bt["pfeat"], bt["m_sel"]), -1)
        lp_w = logpw.gather(1, bt["slot"].unsqueeze(1)).squeeze(1)
        h_w = -(logpw.exp() * logpw).sum(-1)
        lx, _ = self.flight(ew, hm, q, hh, bt["ward"], bt["m_sel"], bt["fx"], bt["tmask"])
        logpx = torch.log_softmax(lx, -1)
        multi_x = bt["tmask"].sum(-1) >= 2
        if self.transport in LEARNED_TRANSPORT:
            lp_x = logpx.gather(1, bt["transport"].unsqueeze(1)).squeeze(1)
            h_x = -torch.where(bt["tmask"], logpx.exp() * logpx, torch.zeros_like(logpx)).sum(-1)
        else:
            lp_x, h_x = zero, zero
        return lp_s + lp_m + lp_w + lp_x, h_s + h_m + h_w + h_x, (h_s, h_m, h_w, h_x, both, multi_x)


class Critic(nn.Module):
    """Value of a state: the expected sum of the rewards of the present and the later decisions, divided by
    `return_scale`. A separate network (no shared trunk with the policy). It reads the same tokens and columns as the
    policy, and also the simulated truth: for each ward the true damage and the true error of the present estimate, and
    the true total error. The policy does not read these inputs, and no test uses the critic."""

    def __init__(self):
        super().__init__()
        d = PL["d_model"]
        self.enc = Encoder(PL["critic_layers"], extra_ward=2, extra_global=4)
        self.head = nn.Sequential(nn.Linear(2 * d + FG + 4, d), nn.ReLU(), nn.Linear(d, 1))
        zero_inputs(self.head[0], [2 * d + c for c in NEW_G])
        self.base = nn.Parameter(torch.tensor(float(PL["critic_base"])))
        self.base_time = nn.Parameter(torch.zeros(2))

    def forward(self, world: World, bt: dict) -> torch.Tensor:
        gf = torch.cat([bt["gfeat"], bt["tglob"]], -1)
        _, hm, ht, hh, hg = self.enc(world, torch.cat([bt["wdyn"], bt["tward"]], -1), bt["mfeat"], bt["tfeat"], bt["tmuni"],
                                     bt["hfeat"], gf)
        z = torch.cat([hg, torch.cat([hm, ht, hh], 1).mean(1), gf], -1)
        # Start value: a share of (true error of the unclaimed wards x share of the campaign that remains). The share
        # is `base` at hour 0 and a learned quadratic function of the campaign time (it starts as a constant).
        u = bt["gfeat"][:, 0]
        share = self.base + self.base_time[0] * u + self.base_time[1] * u * u
        return share * bt["tglob"][:, 3] * (world.sc["critic_start"] / float(PL["return_scale"])) + self.head(z).squeeze(-1)


# ---------------------------------------------------------------------------
# Campaign run with realised rewards
# ---------------------------------------------------------------------------

OBS_KEYS = ("wdyn", "mfeat", "mmask", "tfeat", "tmuni", "team", "gfeat", "hfeat", "qfeat", "stay_avail", "move_avail", "stay_comp", "cur")
ACT_KEYS = ("stay", "m_sel", "slot", "pmask", "pcomp", "pfeat", "transport", "tmask", "fx", "logp")


@torch.no_grad()
def rollout(world: World, env: PlannerCampaign, policy: Policy, greedy: bool, keep: bool = False, exact: bool = False,
            hook=None) -> dict:
    """Run the campaigns of `env` to the end with one map-model pass after each survey.

    Realised reward of a survey: when its label arrives, the true error falls by D. The reward is D times the share
    of the campaign that remains at that hour. The labels arrive in completion order. The rewards of a campaign
    sum to (error at hour 0) minus (time mean of the error), which is the score with the opposite sign plus a constant.
    `keep`: store each decision for the training. `exact`: also call the parent's observe(), so that env.score()
    is the score of MultiCampaign (validation and tests). `hook(env, obs, full, act, (mean, std, rev, units_rev))`
    runs after each decision of the policy and before the step of the world (tests only). If the hook returns an array
    (B,) of transport indices, the world books these transports in place of the transports of the policy (the signal
    test of C9). Such a run must not keep its decisions (`keep`), because the stored log-probability is that of the
    policy."""
    dev, b, n, T = world.device, env.b, world.n, env.T
    y = torch.as_tensor(env.y, dtype=torch.float32, device=dev)
    mean, std = torch.zeros(b, n, device=dev), torch.zeros(b, n, device=dev)
    rev_np = np.zeros((b, n), dtype=bool)
    err_prev, e0 = torch.zeros(b, dtype=torch.float64, device=dev), None
    gain = np.zeros((b, n))                               # reward of the survey of each ward, in equivalent houses
    store, steps, timing, std_steps = [], [], {}, []
    diag ={k: [] for k in ("stay", "both", "p_move0", "p_point0", "p_move", "p_point", "p_stay", "p_transport")}
    not_std, multi_x = 0, 0                               # decisions with a transport that is not Q["std"]; with 2 or more permitted transports
    h_x_sum, forced = 0.0, 0                              # the sum of the part 4 entropy over those decisions; transports of the hook
    count_dec = np.zeros(b, dtype="int64")

    def tick(part, t0):
        timing[part] = timing.get(part, 0.0) + time.perf_counter() - t0

    def to_np(z):
        return z.cpu().numpy().astype("float64")

    step = 0
    while env.live.any():
        t0 = time.perf_counter()
        live_np = env.live.copy()
        seen = (env.done_at <= env.now[:, None] + 1e-9) & live_np[:, None]
        fresh = seen & ~rev_np
        rev_np = rev_np | seen
        need = live_np & (fresh.any(axis=1) | (step == 0))
        rev = torch.as_tensor(rev_np, device=dev)
        if need.any():
            idx = torch.as_tensor(np.nonzero(need)[0], device=dev)
            mean[idx], std[idx] = world.belief(y[idx], rev[idx])
        units_rev = world.units(env, ~rev_np)
        ew, err = world.true_error(y, mean, std, rev, units_rev)
        if e0 is None:
            e0 = err.clone()
        else:
            share = (to_np(err_prev - err) * np.clip(T - env.now, 0.0, None) / T) / np.maximum(fresh.sum(axis=1), 1)
            rr, cc = np.nonzero(fresh)
            gain[rr, cc] += share[rr]
        live = torch.as_tensor(live_np, device=dev)
        err_prev = torch.where(live, err, err_prev)
        tick("map model", t0)
        if exact:
            t0 = time.perf_counter()
            env.observe(to_np(mean), to_np(std))
            tick("observe", t0)
        t0 = time.perf_counter()
        obs, full = world.observe(env, mean, std, rev, units_rev)
        tick("inputs", t0)
        t0 = time.perf_counter()
        act = policy.act(world, obs, full, greedy)
        ward, transport = act["ward"].cpu().numpy(), act["transport"].cpu().numpy()
        r_live = np.nonzero(live_np)[0]
        Q = full["Q"]
        if not Q["ok"][r_live, transport[r_live], ward[r_live]].all():
            raise RuntimeError("the policy chose a ward and a transport that the world does not permit")
        tick("policy", t0)
        if hook is not None:
            new = hook(env, obs, full, act, (mean, std, rev, units_rev))
            if new is not None:
                if keep:
                    raise RuntimeError("a hook that changes the transport cannot run with keep=True")
                new = np.asarray(new, dtype="int64")
                if not Q["ok"][r_live, new[r_live], ward[r_live]].all():
                    raise RuntimeError("the hook chose a transport that the world does not permit")
                forced += int((new[r_live] != transport[r_live]).sum())
                transport = new.copy()
        t0 = time.perf_counter()
        il = torch.as_tensor(r_live, device=dev)
        if keep:
            unc = full["unc"]
            e_unc = (ew * unc).double().sum(-1) + world.unknown * full["units_unc"].sum(-1)
            rem = torch.as_tensor(np.clip(T - env.now, 0.0, None) / T, dtype=torch.float64, device=dev)
            tglob = (torch.stack([err, e_unc, err * rem, e_unc * rem], -1) / world.sc["critic_error"]).float()
            rec = {k: obs[k][il] for k in OBS_KEYS}
            rec.update({k: act[k][il] for k in ACT_KEYS})
            rec["wdyn"] = rec["wdyn"].half()
            rec["qfeat"] = rec["qfeat"].half()
            rec.update({"terr": (torch.log1p(ew / world.sc["critic_unit_error"]) / world.sc["log_critic_unit_error"])[il].half(),
                        "tglob": tglob[il], "row": il, "ward": act["ward"][il],
                        "step": torch.full((len(il),), step, dtype=torch.long, device=dev),
                        "hour": torch.as_tensor(env.now[r_live], dtype=torch.float32, device=dev)})
            store.append(rec)
        hour0 = torch.as_tensor(env.now[r_live] <= 1e-9, device=dev)
        moved = ~act["stay"][il]
        diag["stay"].append(act["stay"][il].float().sum().item())
        diag["both"].append(act["both"][il].float().sum().item())
        diag["p_move0"].append(act["p_move"][il][hour0 & moved])
        diag["p_point0"].append(act["p_point"][il][hour0])
        diag["p_move"].append(act["p_move"][il][moved])
        diag["p_point"].append(act["p_point"][il])
        diag["p_stay"].append(torch.where(act["stay"], act["p_stay"], 1.0 - act["p_stay"])[il][act["both"][il]])
        multi_live = act["tmask"][il].sum(-1) >= 2
        diag["p_transport"].append(act["p_transport"][il][multi_live])
        multi_x += int(multi_live.sum())
        h_x_sum += float(act["h_x"][il][multi_live].sum())
        not_std += int((transport[r_live] != Q["std"][r_live, ward[r_live]]).sum())
        count_dec += live_np
        steps.append((ward.copy(), transport.copy(), live_np))
        std_steps.append(np.where(live_np, np.asarray(Q["std"])[np.arange(b), ward], -1))      # Q["std"] of the selected ward (test T8.5)
        tick("store", t0)
        t0 = time.perf_counter()
        env.step(ward, transport)
        tick("step", t0)
        step += 1
    t0 = time.perf_counter()
    pend = np.isfinite(env.done_at) & ~rev_np
    order = np.argsort(np.where(pend, env.done_at, np.inf), axis=1)
    n_pend, tail = pend.sum(axis=1), np.zeros(b)
    for j in range(int(n_pend.max()) if b else 0):
        rows_j = np.nonzero(n_pend > j)[0]
        w_j = order[rows_j, j]
        rev_np[rows_j, w_j] = True
        rev = torch.as_tensor(rev_np, device=dev)
        idx = torch.as_tensor(rows_j, device=dev)
        mean[idx], std[idx] = world.belief(y[idx], rev[idx])
        _, err = world.true_error(y, mean, std, rev, world.units(env, ~rev_np))
        part = to_np(err_prev - err)[rows_j] * np.clip(T - env.done_at[rows_j, w_j], 0.0, None) / T
        gain[rows_j, w_j] += part
        tail[rows_j] += part
        err_prev[idx] = err[idx]
    tick("map model", t0)
    if exact:
        env.observe(to_np(mean), to_np(std))
        multi.final_observe(env, lambda e: (to_np(mean), to_np(std)))
    e0_np = to_np(e0)
    cat = lambda z: torch.cat(z).cpu().numpy() if len(z) else np.zeros(0)
    out = {"env": env, "gain": gain, "e0": e0_np, "tail": tail, "score": e0_np - gain.sum(axis=1), "steps": steps,
           "std_steps": std_steps, "timing": timing,
           "decisions": count_dec, "stay_share": float(np.sum(diag["stay"]) / max(count_dec.sum(), 1)),
           "p_move0": float(cat(diag["p_move0"]).mean()) if len(cat(diag["p_move0"])) else float("nan"),
           "p_point0": float(cat(diag["p_point0"]).mean()), "p_move": float(cat(diag["p_move"]).mean()),
           "p_point": float(cat(diag["p_point"]).mean()),
           "p_stay": float(cat(diag["p_stay"]).mean()) if len(cat(diag["p_stay"])) else float("nan"),
           "p_transport": float(cat(diag["p_transport"]).mean()) if len(cat(diag["p_transport"])) else float("nan"),
           "not_standard": not_std, "multi_transport": multi_x, "entropy_transport_sum": h_x_sum,
           "entropy_transport": h_x_sum / multi_x if multi_x else 0.0, "forced": forced}
    if keep:
        st = {k: torch.cat([rec[k] for rec in store]) for k in store[0]}
        st["reward"] = torch.as_tensor(gain[st["row"].cpu().numpy(), st["ward"].cpu().numpy()] / float(PL["return_scale"]),
                                       dtype=torch.float32, device=dev)
        out["store"], out["y"] = st, y
    return out


def take(store: dict, y: torch.Tensor, i) -> dict:
    """A batch of stored decisions, with the inputs of the critic."""
    bt = {k: v[i] for k, v in store.items()}
    bt["wdyn"] = bt["wdyn"].float()
    bt["qfeat"] = bt["qfeat"].float()
    bt["tward"] = torch.stack([y[bt["row"]], bt["terr"].float()], -1)
    return bt


# The counts of the helicopter world of step 5 for each campaign (heli.report, the A02 report keys of section 6 of the
# step 5 plan). summary_of() copies each key. The A02 identities: requests = offered + refused, offered = served + declined.
REPORT_KEYS = ("jobs", "rides", "joins", "shared_jobs", "fuel_stops", "hh_start", "hh_used", "hh_with_team", "hh_empty", "hh_to_fuel",
               "blocked_idle_hours", "requests", "requests_offered", "requests_served", "requests_shared", "requests_refused",
               "requests_refused_no_aircraft", "requests_refused_fuel", "requests_refused_budget", "requests_refused_slow",
               "requests_declined")


def summary_of(world: World, env, parts: bool = False) -> dict:
    """Counts of each campaign of a finished batch: the surveys, the report sets, the A02 report keys of the helicopter
    world (REPORT_KEYS), the waits and the holds. With `parts`: also the parts of the score from MultiCampaign.report()
    (the env must have its observe() calls)."""
    done = np.isfinite(env.done_at)
    out = {"surveys": done.sum(axis=1), "flights": env.heli.ride_n.astype("int64"), "pool_left": env.pool.copy(),
           "far_surveys": done[:, world.far].sum(axis=1),
           # Municipalities with no survey at the end of the campaign (no ward with a complete or a started survey).
           "municipalities_without_survey": (done.astype("float64") @ world.area.in_muni == 0).sum(axis=1)}
    reps = [heli.report(env.fleet, env.heli, i, env.T) for i in range(env.b)]
    for key in REPORT_KEYS:
        out[key] = np.array([r[key] for r in reps], dtype="float64")
    out["budget_refused"] = (env.heli.req_budget > 0).astype("float64")       # 1 if the budget refused one request or more
    out["waits"] = env.wait_count.sum(axis=1).astype("float64")
    out["wait_hours"] = env.wait_hours.sum(axis=1)
    out["teams_ended_waiting"] = env.ended_waiting.sum(axis=1).astype("float64")
    out["holds"] = env.hold_count.astype("float64")
    for name, mask in world.far_sets.items():
        first = np.where(done[:, mask], env.done_at[:, mask], np.inf).min(axis=1)
        out[f"surveys_{name}"] = done[:, mask].sum(axis=1)
        out[f"first_hour_{name}"] = np.where(np.isfinite(first), first, np.nan)       # hour at which the first survey there is complete
    if parts:
        reports = [env.report(i) for i in range(env.b)]
        for key in [k for k in reports[0] if k.startswith("score_")]:
            out[key] = np.array([r[key] for r in reports])
        out["score_unseen"] = env.score() - env.score(weights="map")                  # the charge for unseen houses, in equivalent houses
    return out


# ---------------------------------------------------------------------------
# Validation campaigns and reference arms
# ---------------------------------------------------------------------------

def val_pairs(count: int = None) -> list:
    """The fixed paired validation campaigns: simulated validation maps 300 to 335 with the road states 90 to 95, in
    the pairing of premeasure/e6_paired_power.py. The maps 336 to 395 (selection) and 400 to 499 (confirmation)
    are reserved. This function does not give them."""
    count = int(PL["val_campaigns"]) if count is None else count
    roads = multi.train_val_states()[1]                       # road_damage.split.validation of the world
    pairs = [(int(PL["val_first_map"]) + i, int(roads[i % len(roads)])) for i in range(count)]
    if max(m for m, _ in pairs) >= int(PL["selection_maps"][0]):
        raise SystemExit("STOP: a validation campaign would use a reserved map (selection or confirmation set)")
    return pairs


def test_maps() -> tuple:
    """The first and the last map of the test campaigns: 336 and 365 (the first 30 maps of the selection set)."""
    first = int(PL["selection_maps"][0])
    return first, first + TEST_CAMPAIGNS - 1


def test_pairs(count: int = None) -> list:
    """Change C8.1 of step 8: the 30 test campaigns of study 1 (plan_step8_training.md, section 3): map 336 + i of the
    validation maps with the test road state i (test_XXX.npy), i = 0 to 29. Only `evaluate --set test` calls this
    function. It stops in each other process, and it stops if a map is outside 336 to 365. `count` (tests only) gives
    the first `count` campaigns."""
    if CAMPAIGN_SET["name"] != "test":
        raise SystemExit("STOP: test_pairs() outside 'evaluate --set test' (change C8.1 of step 8)")
    count = TEST_CAMPAIGNS if count is None else int(count)
    if not 1 <= count <= TEST_CAMPAIGNS:
        raise SystemExit(f"STOP: the number of test campaigns is 1 to {TEST_CAMPAIGNS}, not {count}")
    states = set(multi.test_states())                           # road_damage.split.test of the world (kind test)
    lo, hi = test_maps()
    pairs = [(lo + i, i) for i in range(count)]
    if any(k not in states for _, k in pairs):
        raise SystemExit("STOP: a test campaign needs a test road state that is not in road_damage.split.test")
    if any(not lo <= m <= hi for m, _ in pairs):
        raise SystemExit(f"STOP: a test campaign would use a map outside {lo} to {hi}")
    return pairs


def guard_pairs(pairs: list, kind: str) -> None:
    """Change C8.1 of step 8: the guard of each campaign of run_policy() and run_lazy(). Road states of the kind "train"
    (training, validation, tuning, check) permit only maps below 336. Road states of the kind "test" permit only the
    maps 336 to 365, and only in `evaluate --set test`."""
    maps = [int(m) for m, _ in pairs]
    if kind == "test":
        lo, hi = test_maps()
        if CAMPAIGN_SET["name"] != "test":
            raise SystemExit("STOP: a test campaign outside 'evaluate --set test' (change C8.1 of step 8)")
        if any(not lo <= m <= hi for m in maps):
            raise SystemExit(f"STOP: a test campaign with a map outside {lo} to {hi}")
    elif kind == "train":
        if maps and max(maps) >= int(PL["selection_maps"][0]):
            raise SystemExit(f"STOP: a campaign with the map {max(maps)} of the selection or the confirmation set outside "
                             "'evaluate --set test' (change C8.1 of step 8)")
    else:
        raise SystemExit(f"STOP: the kind of a road state is train or test, not {kind!r}")


def access_masks(env) -> tuple:
    """The access of each ward in the true road state of each campaign of `env` (plan of step 8, section 13 and the
    corrections for E31, item 3). Returns (flight_only, no_access), each (B, N) bool. A ward has no ground path if no
    reference place has a finite entry to it in the cost table of the campaign (the test of A11, the rule of
    MultiCampaign.no_access_wards). "flight_only": no ground path, and a landing row reaches the ward on the ground.
    "no_access": no ground path, and no landing row reaches it. The count of no_access equals no_access_wards()."""
    fl = env.fleet
    ref = fl.ref_pts if fl.ref_pts is not None else getattr(env.area, "places", None)
    flight_only, no_access = np.zeros((env.b, env.n_w), dtype=bool), np.zeros((env.b, env.n_w), dtype=bool)
    for i in range(env.b):
        r = np.unique(env.starts[i]) if ref is None or len(ref) == 0 else np.asarray(ref, dtype="int64")
        ground_cut = ~np.isfinite(env.cost[i][r, : env.n_w]).any(axis=0)
        fly = np.isfinite(env.tab["tail"][i]).any(axis=(0, 1)) if (fl.H and fl.L) else np.zeros(env.n_w, dtype=bool)
        flight_only[i], no_access[i] = ground_cut & fly, ground_cut & ~fly
        if int(no_access[i].sum()) != env.no_access_wards(i):
            raise RuntimeError("access_masks() and MultiCampaign.no_access_wards() differ")
    return flight_only, no_access


def sequences_of(world: World, env, out: dict) -> list:
    """The record of each campaign of a finished batch for the files of `evaluate` (change C8.2): done_at (N,), the
    observe hours (the hours of env.history), the transport index of each decision and Q["std"] of the selected ward
    (-1 after the end of the campaign), and the access masks of access_masks()."""
    tr = np.stack([s[1] for s in out["steps"]], axis=1) if out["steps"] else np.zeros((env.b, 0), dtype="int64")
    live = np.stack([s[2] for s in out["steps"]], axis=1) if out["steps"] else np.zeros((env.b, 0), dtype=bool)
    std = np.stack(out["std_steps"], axis=1) if out["std_steps"] else np.zeros((env.b, 0), dtype="int64")
    flight_only, no_access = access_masks(env)
    recs = []
    for i in range(env.b):
        recs.append({"done_at": env.done_at[i].astype("float64"), "obs_hours": np.array([h[0] for h in env.history[i]], dtype="float64"),
                     "transport": tr[i][live[i]].astype("int64"), "std_transport": std[i][live[i]].astype("int64"),
                     "flight_only": flight_only[i], "no_access": no_access[i]})
    return recs


def run_policy(world: World, policy: Policy, pairs: list, greedy: bool = True, teams: int = None, batch: int = 36,
               kind: str = "train", sequences: list = None) -> dict:
    """Campaigns of the planner on (map, road state) pairs with the helicopter hours of the world (D8, open point O12
    of the step 7 plan). The score is MultiCampaign.score(). `kind`: the kind of the road states (train: the
    validation maps 300 to 335 with the states 90 to 95; test: only in `evaluate --set test`, guard_pairs). A list
    `sequences` gets the record of each campaign (sequences_of)."""
    guard_pairs(pairs, kind)
    maps = world.load_maps("val")
    parts = []
    for s0 in range(0, len(pairs), batch):
        part = pairs[s0:s0 + batch]
        env = world.campaign([k for _, k in part], maps[[m for m, _ in part]].astype("float64"), teams=teams, kind=kind)
        out = rollout(world, env, policy, greedy=greedy, exact=True)
        if sequences is not None:
            sequences += sequences_of(world, env, out)
        # The batch values (the entropy sum of part 4 and its decision count) are spread equally over the rows, so that
        # the sum over the rows of all batches is the sum over all decisions.
        parts.append({"score": env.score(), "score_rewards": out["score"], **summary_of(world, env, parts=True),
                      "stay_share": np.full(env.b, out["stay_share"]), "p_move0": np.full(env.b, out["p_move0"]),
                      "p_point0": np.full(env.b, out["p_point0"]), "p_move": np.full(env.b, out["p_move"]),
                      "p_point": np.full(env.b, out["p_point"]), "p_stay": np.full(env.b, out["p_stay"]),
                      "entropy_transport_sum": np.full(env.b, out["entropy_transport_sum"] / env.b),
                      "multi_transport": np.full(env.b, out["multi_transport"] / env.b),
                      "not_standard": np.full(env.b, out["not_standard"] / env.b), "decisions": out["decisions"].astype("float64")})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def run_lazy(world: World, pairs: list, teams: int = None, batch: int = 12, kind: str = "train") -> dict:
    """Reference arm L: the lazy rule of premeasure/e6_paired_power.py (each team surveys its nearest open ward, one
    team at each headquarters). It is a reference only. `kind` as in run_policy()."""
    guard_pairs(pairs, kind)
    from e6_paired_power import run_lazy as lazy
    cfg = {"multi": multi, "area": world.area, "model": world.model, "passes": 0, "min_saving": planner_min_saving()}
    maps = world.load_maps("val")
    parts = []
    for s0 in range(0, len(pairs), batch):
        part = pairs[s0:s0 + batch]
        with torch.no_grad():
            env = lazy(cfg, world.costs([k for _, k in part], kind), maps[[m for m, _ in part]].astype("float64"), teams)
        parts.append({"score": env.score(), **summary_of(world, env, parts=True)})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def paired(a: np.ndarray, ref: np.ndarray) -> dict:
    """Paired comparison of two arms on the same campaigns (a lower score is better)."""
    d = np.asarray(a) - np.asarray(ref)
    p = float(stats.wilcoxon(a, ref).pvalue) if len(d) > 1 and np.any(d != 0) else float("nan")
    return {"diff": float(d.mean()), "percent": float(100.0 * d.mean() / np.mean(ref)), "wins": int((d < 0).sum()), "n": int(len(d)),
            "p": p, "sd": float(d.std(ddof=1)) if len(d) > 1 else float("nan")}


def load_reference() -> dict:
    """Stored scores of the reference arms for the present world settings. An S result is valid only for the
    present start values of the priors."""
    path = reference_file()
    ref = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if "S" in ref and ref["S"]["signature"] != signature():
        del ref["S"]
    return ref


def save_reference(key: str, res: dict, pairs: list) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = reference_file()
    ref = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    ref["world_settings"] = world_settings()
    ref[key] = {"pairs": [list(p) for p in pairs], "signature": signature() if key == "S" else None,
                "score": [float(v) for v in res["score"]], "surveys": [int(v) for v in res["surveys"]],
                "far_surveys": [int(v) for v in res["far_surveys"]], "flights": [int(v) for v in res["flights"]]}
    path.write_text(json.dumps(ref, indent=1, default=str), encoding="utf-8")


def reference_scores(world: World, pairs: list, teams: int = None) -> tuple:
    """Scores of S and L on the validation campaigns. The stored values are in use when they fit the present settings."""
    ref = load_reference() if teams is None and multi.T == float(multi.M["budget_hours"]) else {}
    want = [list(p) for p in pairs]
    out = {}
    for key in ("S", "L"):
        got = ref.get(key)
        if got and got["pairs"] == want:
            out[key] = np.array(got["score"])
            continue
        log(f"reference arm {key}: no stored result for these settings, run it now")
        res = run_policy(world, Policy().to(world.device), pairs, teams=teams) if key == "S" else run_lazy(world, pairs, teams)
        out[key] = res["score"]
    return out["S"], out["L"]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_updates() -> int:
    """The length of a run in updates (training.updates of the method file; open point O5 of the step 7 plan). Version 6
    knows only the schedule over updates (training.schedule_by: updates)."""
    if PL.get("schedule_by") != "updates":
        raise SystemExit(f"STOP: training.schedule_by is {PL.get('schedule_by')!r}; version 6 needs 'updates' (open point O5)")
    u = int(PL["updates"])
    if u < 1:
        raise SystemExit(f"STOP: training.updates is {u}; it must be 1 or more")
    return u


def schedule(frac: float) -> tuple:
    """Learning rate (cosine) and entropy bonus (linear) for the share `frac` of the run. The training loop gives
    frac = update / training.updates, so the last update of a run has the value of schedule(1.0) (open point O5)."""
    f = min(max(frac, 0.0), 1.0)
    lr = PL["learning_rate_end"] + 0.5 * (PL["learning_rate"] - PL["learning_rate_end"]) * (1.0 + math.cos(math.pi * f))
    return lr, PL["entropy"] + (PL["entropy_end"] - PL["entropy"]) * f


def advantages(store: dict, value: np.ndarray, b: int, instances: int, team_hours: float) -> dict:
    """GAE over the decision stream of each campaign (all teams in decision order, discount 1). Then the advantages
    of each instance are centred on the mean over its sibling campaigns inside each time bucket, and each bucket is
    scaled by its standard deviation over the batch. `team_hours`: the budget hours of a team of the campaigns."""
    lam = float(PL["gae_lambda"])
    row, step = store["row"].cpu().numpy(), store["step"].cpu().numpy()
    reward, hour = store["reward"].cpu().numpy().astype("float64"), store["hour"].cpu().numpy()
    s_max = int(step.max()) + 1
    R, V, L = np.zeros((s_max, b)), np.zeros((s_max, b)), np.zeros((s_max, b), dtype=bool)
    R[step, row], V[step, row], L[step, row] = reward, value, True
    A, G = np.zeros((s_max, b)), np.zeros((s_max, b))
    last, nxt, togo = np.zeros(b), np.zeros(b), np.zeros(b)
    for s in range(s_max - 1, -1, -1):
        delta = R[s] + nxt - V[s]
        last = np.where(L[s], delta + lam * last, last)
        togo = np.where(L[s], R[s] + togo, togo)
        nxt = np.where(L[s], V[s], nxt)
        A[s], G[s] = last, togo
    adv, mc = A[step, row], G[step, row]
    bucket = np.minimum((hour // float(PL["bucket_hours"])).astype("int64"), int(math.ceil(team_hours / float(PL["bucket_hours"]))) - 1)
    inst = row % instances
    cell = inst * (bucket.max() + 1) + bucket
    sums, counts = np.bincount(cell, weights=adv), np.bincount(cell)
    centred = adv - (sums / np.maximum(counts, 1))[cell]
    scaled, spread = centred.copy(), {}
    for k in np.unique(bucket):
        m = bucket == k
        sd = centred[m].std()
        scaled[m] = centred[m] / (sd + 1e-8)
        spread[int(k)] = float(sd)
    return {"adv": scaled, "raw": adv, "lam_return": adv + value, "mc": mc, "bucket": bucket, "spread": spread}


def explained(target: np.ndarray, pred: np.ndarray, bucket: np.ndarray = None) -> float:
    """Explained variance of the critic. With `bucket`: the share of the variance of the return inside the time
    buckets that the critic explains (1 - squared error / squared deviation of the return from its bucket mean)."""
    if bucket is None:
        return float(1.0 - np.var(target - pred) / max(np.var(target), 1e-12))
    res = tot = 0.0
    for k in np.unique(bucket):
        m = bucket == k
        res += float(((target[m] - pred[m]) ** 2).sum())
        tot += float(((target[m] - target[m].mean()) ** 2).sum())
    return float(1.0 - res / max(tot, 1e-12))


def ppo_update(world: World, policy: Policy, critic: Critic, opt_p, opt_c, store: dict, y, adv: dict, ent_coef: float) -> dict:
    """PPO with a clipped objective for the policy and a Huber loss on the returns for the critic."""
    dev = world.device
    a_all = torch.as_tensor(adv["adv"], dtype=torch.float32, device=dev)
    # Target of the critic: the Monte Carlo return (the sum of the rewards from this decision to the end of the
    # campaign). A lambda-return target leans on the critic's own values and corrects a wrong level slowly.
    ret = torch.as_tensor(adv["mc" if PL["critic_target"] == "monte_carlo" else "lam_return"], dtype=torch.float32, device=dev)
    nd, mb, clip = len(a_all), int(PL["minibatch"]), float(PL["clip"])
    params_p = [p for p in policy.parameters() if p.requires_grad]
    policy_on, info = True, {"kl": 0.0, "epochs": 0, "drift": float("nan"), "critic_loss": 0.0, "ent": [0.0, 0.0, 0.0, 0.0], "clip_share": 0.0}
    for epoch in range(int(PL["epochs"])):
        perm = torch.randperm(nd, device=dev)
        kls, c_loss, ents, clips, weights = [], [], [], [], []
        for c0 in range(0, nd, mb):
            i = perm[c0:c0 + mb]
            bt = take(store, y, i)
            if policy_on:
                logp, ent, (h_s, h_m, h_w, h_x, both, multi_x) = policy.evaluate(world, bt)
                diff = logp - bt["logp"]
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


def sample_instances(world: World, rng, instances: int, siblings: int, teams: int = None, workers=None) -> PlannerCampaign:
    """Training instances: a simulated training map, a training road state (0 to 89) and the helicopter hours of the
    campaign (training.helicopter_hours_range, D8 / 2 to 2 x D8). Each instance runs as `siblings` campaigns. Row i and
    row i + instances are siblings."""
    maps = world.load_maps("train")
    train_ids = multi.train_val_states()[0]                   # road_damage.split.training of the world
    i_map, i_road = rng.integers(0, len(maps), size=instances), int(train_ids[0]) + rng.integers(0, len(train_ids), size=instances)
    pool = rng.uniform(float(PL["pool_range"][0]), float(PL["pool_range"][1]), size=instances)
    if workers is not None:                                   # the parallel rollout: the same draws, the campaigns on the workers
        return par_rollout.ParEnv(workers, world.area.fleet, np.tile(i_road, siblings), maps[np.tile(i_map, siblings)].astype("float64"),
                                  np.tile(pool, siblings), teams=teams)
    return world.campaign(np.tile(i_road, siblings), maps[np.tile(i_map, siblings)].astype("float64"), pool=np.tile(pool, siblings),
                          teams=teams)


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def validate(world: World, policy: Policy, pairs: list, ref_s, ref_l, teams: int = None) -> dict:
    res = run_policy(world, policy, pairs, greedy=True, teams=teams)
    s, l = paired(res["score"], ref_s), paired(res["score"], ref_l)
    return {"score": float(res["score"].mean()), "score_S": float(np.mean(ref_s)), "score_L": float(np.mean(ref_l)),
            "diff_S": s["diff"], "percent_S": s["percent"], "wins_S": s["wins"], "p_S": s["p"],
            "diff_L": l["diff"], "percent_L": l["percent"], "wins_L": l["wins"], "p_L": l["p"],
            "surveys": float(res["surveys"].mean()), "flights": float(res["flights"].mean()), "pool_left": float(res["pool_left"].mean()),
            "far_surveys": float(res["far_surveys"].mean()), "stay_share": float(res["stay_share"].mean()),
            **{k: float(res[k].mean()) for k in REPORT_KEYS + ("budget_refused", "waits", "holds")},
            "entropy_transport": float(res["entropy_transport_sum"].sum() / max(res["multi_transport"].sum(), 1e-9)),
            **behaviour(res, list(world.far_sets))}


def behaviour(res: dict, names: list = None) -> dict:
    """Behaviour columns of a set of campaigns: the report sets, the municipalities with no survey, the score parts.

    `names`: the names of the report sets (World.far_sets). Without `names`: each key of `res` that starts with
    "surveys_" gives one name, in the sequence of `res`."""
    out = {}
    names = names if names is not None else [k[len("surveys_"):] for k in res if k.startswith("surveys_")]
    for name in names:
        count, first = res[f"surveys_{name}"], res[f"first_hour_{name}"]
        out[f"surveys_{name}"] = float(count.mean())                                        # surveys there for each campaign (mean)
        out[f"campaigns_with_{name}"] = int((count > 0).sum())                              # campaigns with one or more surveys there
        out[f"first_hour_{name}"] = float(np.nanmean(first)) if np.isfinite(first).any() else float("nan")   # mean over those campaigns
    out["municipalities_without_survey"] = float(res["municipalities_without_survey"].mean())
    for key in sorted(k for k in res if k.startswith("score_") and k != "score_rewards"):
        out[key] = float(res[key].mean())
    return out


def rules_of(train_log: list, val_log: list, arm: str) -> dict:
    """The pre-registered kill rules and the pass rule of a 2-hour seed run (DEVIATIONS.md, "Planner, version 5")."""
    df = pd.DataFrame(train_log)
    out = {}
    u1, u2 = int(PL["rule_norm_update"]), int(PL["rule_ev_update"])
    if arm in ARMS and len(df):
        at = df[df["update"] <= u1].tail(1)
        names = ("move", "stay", "pointer") + (("ground", "heli") if arm != "V0" else ())
        norms = {k: float(at[f"norm_{k}"].iloc[0]) for k in names}
        out["rule1_last_layer_norms"] = {"at_update": int(at["update"].iloc[0]), "norms": norms, "limit": float(PL["rule_norm_min"]),
                                         "met": bool(min(norms.values()) > float(PL["rule_norm_min"])) and int(at["update"].iloc[0]) == min(u1, int(df["update"].max()))}
    else:
        out["rule1_last_layer_norms"] = {"met": None, "note": "not applicable: the corrections do not train in this arm"}
    win = df[(df["update"] > u2 - 10) & (df["update"] <= u2)] if len(df) else df
    ev = float(win["ev_bucket"].mean()) if len(win) else float("nan")
    out["rule2_critic_explained_variance"] = {"updates": [u2 - 9, u2], "updates_in_log": int(len(win)), "mean": ev, "limit": float(PL["rule_ev_min"]),
                                              "met": bool(len(win) == 10 and ev > float(PL["rule_ev_min"]))}
    best = min(val_log, key=lambda v: v["score"]) if val_log else None
    out["rule3_margin_against_S"] = {"best_update": None if best is None else int(best["update"]),
                                     "percent": None if best is None else float(-best["percent_S"]), "limit": float(PL["rule_margin_percent"]),
                                     "met": bool(best is not None and -best["percent_S"] >= float(PL["rule_margin_percent"]))}
    failed = sum(1 for v in out.values() if v["met"] is False)
    out["rules_failed"], out["seed_failed"] = failed, bool(failed >= 2)
    return out


def train(args) -> None:
    tag = args.tag
    out_dir = OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"run {tag}: effective settings of the world and the score: {json.dumps(world_settings(), default=str)}")
    if (out_dir / "DONE.json").exists():
        log(f"run {tag}: DONE.json exists, nothing to do")
        return
    # One process for each tag: a second process with the same tag would write the same files.
    lock = out_dir / "RUNNING.pid"
    if lock.exists() and os.name == "posix":
        try:
            other = int(lock.read_text().strip())
            if other != os.getpid():
                os.kill(other, 0)                          # signal 0: a test that the process exists
                raise SystemExit(f"STOP: run {tag} is active in process {other}; a second process with this tag is not permitted")
        except (ValueError, ProcessLookupError):
            pass                                           # the file is from a process that ended
    lock.write_text(str(os.getpid()))
    import atexit
    atexit.register(lambda: lock.unlink() if lock.exists() and lock.read_text().strip() == str(os.getpid()) else None)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    world = World()
    dev = world.device
    policy, critic = Policy(transport=ARMS.get(args.arm)).to(dev), Critic().to(dev)
    if args.arm == "S-scalars":                        # only the scalars of the priors train
        for name, p in policy.named_parameters():
            p.requires_grad_(name.startswith("prior."))
    elif args.arm not in ARMS:
        raise SystemExit("STOP: the arm of a training run is Full, V1, V0 or S-scalars")
    opt_p = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad], lr=PL["learning_rate"])
    opt_c = torch.optim.Adam(critic.parameters(), lr=PL["learning_rate"])
    state_file = multi.PROCESSED / f"{RUN_PREFIX}_{tag}_state.pt"
    st = {"update": 0, "elapsed": 0.0, "train_log": [], "val_log": [], "best": float("inf"), "best_update": 0,
          "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "world_settings": world_settings()}
    if state_file.exists():
        ck = torch.load(state_file, map_location="cpu", weights_only=False)
        if ck.get("method_name") != METHOD:
            raise SystemExit(f"STOP: the state file {state_file.name} has no method record of {METHOD} (method name: "
                             f"{ck.get('method_name') or 'none'}). Use another tag, or move the file.")
        if json.dumps(ck["st"].get("world_settings"), sort_keys=True, default=str) != json.dumps(world_settings(), sort_keys=True, default=str):
            raise SystemExit(f"STOP: the state file of run {tag} has other settings of the world and the score than this command")
        if ck.get("arm", args.arm) != args.arm or ck.get("seed", args.seed) != args.seed:
            raise SystemExit(f"STOP: the state file of run {tag} is from arm {ck.get('arm')} and seed {ck.get('seed')}")
        policy.load_state_dict(ck["policy"]); critic.load_state_dict(ck["critic"])
        world.use_checkpoint_scales(ck, state_file.name)
        opt_p.load_state_dict(ck["opt_p"]); opt_c.load_state_dict(ck["opt_c"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        if ck.get("cuda_rng") is not None and dev != "cpu":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        st = ck["st"]
        log(f"run {tag}: continue after update {st['update']} ({st['elapsed'] / 60:.1f} minutes of the run are done)")
    instances, siblings = int(args.instances or PL["instances"]), int(PL["siblings"])
    b = instances * siblings
    pairs = val_pairs(args.val_campaigns)
    ref_s, ref_l = reference_scores(world, pairs, teams=args.teams)
    n_par = sum(p.numel() for p in policy.parameters())
    U = run_updates()
    log(f"run {tag}: arm {args.arm}, seed {args.seed}, {U} updates (time limit {args.hours} hours), {b} campaigns per update "
        f"({instances} instances x {siblings} siblings), "
        f"device {dev}; policy {n_par:,} parameters, critic {sum(p.numel() for p in critic.parameters()):,}; "
        f"validation: S {np.mean(ref_s):,.0f}, L {np.mean(ref_l):,.0f} on {len(pairs)} campaigns")
    # The run length is training.updates (open point O5). The option --hours is only a stop of the wall time: a run
    # that reaches it keeps its state file and writes no DONE.json. It does not change the schedule.
    limit = float("inf") if args.hours is None else float(args.hours) * 3600.0
    t_proc, base_elapsed = time.time(), float(st["elapsed"])
    every = int(args.validate_every or PL["validate_every"])
    n_workers = int(args.rollout_workers or PL["rollout_workers"])
    workers = par_rollout.WorkerPool(n_workers, world, summary_of) if n_workers > 1 else None
    if workers is not None:
        import atexit as _ax
        _ax.register(workers.close)
    log(f"run {tag}: {n_workers} rollout worker process(es) for the world steps")
    dump = os.environ.get("GORKHA_PARTEST_DUMP")

    def save_state() -> None:
        st["elapsed"] = base_elapsed + time.time() - t_proc
        save_atomic({"policy": policy.state_dict(), "critic": critic.state_dict(), "opt_p": opt_p.state_dict(), "opt_c": opt_c.state_dict(),
                     "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state() if dev != "cpu" else None, "arm": args.arm, "seed": args.seed, "st": st,
                     **method_record(world)}, state_file)

    def checkpoint(update: int, val: dict) -> None:
        ck = make_checkpoint(policy, critic, world, args.arm, args.seed, update=update, validation=val, tag=tag)
        save_atomic(ck, multi.PROCESSED / f"{RUN_PREFIX}_{tag}_u{update:04d}.pt")
        if val["score"] < st["best"]:
            st["best"], st["best_update"] = val["score"], update
            save_atomic(ck, multi.PROCESSED / f"{RUN_PREFIX}_{tag}_best.pt")

    def do_validation(update: int) -> None:
        t0 = time.time()
        val = {"update": update, "wall_s": base_elapsed + time.time() - t_proc, **validate(world, policy, pairs, ref_s, ref_l, args.teams)}
        checkpoint(update, val)
        val["best"] = bool(st["best_update"] == update)
        st["val_log"].append(val)
        pd.DataFrame(st["val_log"]).to_csv(out_dir / "validation.csv", index=False)
        log(f"  validation at update {update}: {val['score']:,.0f}; against S {val['diff_S']:+,.0f} ({val['percent_S']:+.2f}%), wins {val['wins_S']}/{len(pairs)}, "
            f"p {val['p_S']:.3g}; against L {val['diff_L']:+,.0f} ({val['percent_L']:+.2f}%), wins {val['wins_L']}/{len(pairs)}; surveys {val['surveys']:.0f}, "
            f"flights {val['flights']:.1f}, campaigns with a survey in the report sets: "
            f"{', '.join(name + ' ' + str(val['campaigns_with_' + name]) for name in world.far_sets)}, "
            f"municipalities with no survey {val['municipalities_without_survey']:.1f}{'  (best)' if val['best'] else ''}  ({time.time() - t0:.0f} s)")

    while (st["update"] < U and base_elapsed + time.time() - t_proc < limit
           and (args.max_updates is None or st["update"] < args.max_updates)):
        t_up = time.time()
        update = st["update"] + 1
        lr, ent_coef = schedule(update / U)
        for opt, factor in ((opt_p, 1.0), (opt_c, float(PL["critic_lr_factor"]))):
            for group in opt.param_groups:
                group["lr"] = lr * factor
        env = sample_instances(world, rng, instances, siblings, teams=args.teams, workers=workers)
        t0 = time.time()
        out = rollout(world, env, policy, greedy=False, keep=True)
        t_roll = time.time() - t0
        store, y = out["store"], out["y"]
        nd = len(store["reward"])
        with torch.no_grad():
            value = torch.cat([critic(world, take(store, y, slice(c0, c0 + 2048))) for c0 in range(0, nd, 2048)]).cpu().numpy().astype("float64")
        adv = advantages(store, value, b, instances, env.T)
        t0 = time.time()
        info = ppo_update(world, policy, critic, opt_p, opt_c, store, y, adv, ent_coef)
        t_ppo = time.time() - t0
        counts = env.summary() if workers is not None else summary_of(world, env)
        scale = float(PL["return_scale"])
        if dump:
            Path(dump).mkdir(parents=True, exist_ok=True)
            np.savez(Path(dump) / f"u{update:04d}.npz", ward=np.stack([s_[0] for s_ in out["steps"]]),
                     transport=np.stack([s_[1] for s_ in out["steps"]]), live=np.stack([s_[2] for s_ in out["steps"]]),
                     score=out["score"], gain=out["gain"], e0=out["e0"], done_at=env.done_at, value=value,
                     **{f"count_{k_}": np.asarray(v_) for k_, v_ in counts.items()})
            (Path(dump) / f"u{update:04d}_ppo.json").write_text(json.dumps({"info": info, "timing": out["timing"],
                                                                     "seconds_rollout": t_roll, "seconds_ppo": t_ppo}, default=float))
        if workers is not None and args.profile:
            log(f"  parallel world step (s): {env.timing}")
        row = {"update": update, "wall_s": base_elapsed + time.time() - t_proc, "seconds": time.time() - t_up, "seconds_rollout": t_roll,
               "seconds_ppo": t_ppo, "decisions": nd, "score_sampled": float(out["score"].mean()), "score_sampled_sd": float(out["score"].std()),
               "error_hour0": float(out["e0"].mean()),
               **{f"prior_{k}": float(v.detach()) for k, v in policy.prior.items()},
               **{f"norm_{k}": float(torch.sqrt(v.weight.detach().pow(2).sum() + v.bias.detach().pow(2).sum())) for k, v in policy.last_layers().items()},
               "ev_bucket": explained(adv["mc"], value, adv["bucket"]), "ev_all": explained(adv["mc"], value),
               **{f"ev_bucket{k}": explained(adv["mc"][adv["bucket"] == k], value[adv["bucket"] == k], adv["bucket"][adv["bucket"] == k])
                  for k in np.unique(adv["bucket"])},
               **{f"return_sd_bucket{k}": float(np.std(adv["mc"][adv["bucket"] == k]) * scale) for k in np.unique(adv["bucket"])},
               "ev_lambda": explained(adv["lam_return"], value), "critic_base": float(critic.base.detach()),
               "critic_base_time1": float(critic.base_time[0].detach()), "critic_base_time2": float(critic.base_time[1].detach()),
               "critic_loss": info["critic_loss"],
               "entropy_stay": info["ent"][0], "entropy_move": info["ent"][1], "entropy_pointer": info["ent"][2],
               "entropy_transport": info["ent"][3],
               "kl": info["kl"], "ppo_epochs": info["epochs"], "clip_share": info["clip_share"], "logp_drift": info["drift"],
               "stay_share": out["stay_share"], "p_move_hour0": out["p_move0"], "flights": float(counts["flights"].mean()),
               "pool_start": float(env.pool_start.mean()), "pool_left": float(counts["pool_left"].mean()),
               "surveys": float(counts["surveys"].mean()), "far_surveys": float(counts["far_surveys"].mean()),
               **{f"surveys_{name}": float(counts[f"surveys_{name}"].mean()) for name in world.far_sets},
               "municipalities_without_survey": float(counts["municipalities_without_survey"].mean()),
               # The counts of the helicopter world of step 5 (means over the campaigns of the update), and the share of
               # the campaigns in which the budget refused one request or more (P9, risk 2).
               **{k: float(counts[k].mean()) for k in ("jobs", "rides", "joins", "hh_used", "requests", "requests_served",
                                                       "requests_refused_budget", "waits", "holds")},
               "share_budget_refused": float(counts["budget_refused"].mean()),
               "entropy_transport_sampled": out["entropy_transport"], "multi_transport_decisions": out["multi_transport"],
               "adv_sd_raw": float(np.std(adv["raw"]) * scale), **{f"adv_sd_bucket{k}": v * scale for k, v in adv["spread"].items()},
               "learning_rate": lr, "entropy_bonus": ent_coef}
        st["train_log"].append(row)
        st["update"] = update
        pd.DataFrame(st["train_log"]).to_csv(out_dir / "train_log.csv", index=False)
        log(f"update {update:3d}: sampled score {row['score_sampled']:,.0f}, critic EV {row['ev_bucket']:.2f} (in buckets) {row['ev_all']:.2f} (all), "
            f"entropy stay/move/pointer {row['entropy_stay']:.2f}/{row['entropy_move']:.2f}/{row['entropy_pointer']:.2f}, KL {row['kl']:.4f} in {row['ppo_epochs']} epochs, "
            f"entropy of part 4 {row['entropy_transport']:.3f}, norms {row['norm_move']:.1e}/{row['norm_stay']:.1e}/{row['norm_pointer']:.1e}/"
            f"{row['norm_ground']:.1e}/{row['norm_heli']:.1e}, stay {row['stay_share']:.2f}, flights {row['flights']:.1f}, joins {row['joins']:.2f}, "
            f"budget refusals in {100 * row['share_budget_refused']:.0f}% of the campaigns, surveys {row['surveys']:.0f}, learning rate {lr:.2e}, "
            f"{row['seconds']:.0f} s (campaigns {t_roll:.0f} s, PPO {t_ppo:.0f} s)")
        if not all(math.isfinite(row[k]) for k in ("score_sampled", "kl", "critic_loss", "entropy_move", "entropy_pointer")):
            raise SystemExit(f"STOP: a value of update {update} is not finite; the state file keeps the last good update")
        if args.profile:
            log("  time of the campaign parts (s): " + ", ".join(f"{k} {v:.1f}" for k, v in out["timing"].items()))
        del store, out, adv
        if dev != "cpu":
            torch.cuda.empty_cache()                       # other runs share the GPU
        if update % every == 0 and not args.no_validation:
            do_validation(update)
        save_state()
    if st["update"] < U:
        why = "the limit --max-updates" if args.max_updates is not None and st["update"] >= args.max_updates else "the time limit --hours"
        log(f"run {tag}: stop after {st['update']} of {U} updates ({why}); the run is not complete, no DONE.json")
        return
    if not args.no_validation and (not st["val_log"] or st["val_log"][-1]["update"] != st["update"]):
        do_validation(st["update"])
    best = min(st["val_log"], key=lambda v: v["score"]) if st["val_log"] else {}
    done = {"tag": tag, "arm": args.arm, "transport": policy.transport, "seed": args.seed, "updates": st["update"],
            "updates_planned": U, "schedule_by": "updates", "time_limit_hours": args.hours,
            "wall_hours": float(base_elapsed + time.time() - t_proc) / 3600.0,
            "campaigns_per_update": b, "started_utc": st["started_utc"], "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mean_seconds_per_update": float(np.mean([r["seconds"] for r in st["train_log"]])) if st["train_log"] else None,
            "best_validation_score": best.get("score"), "best_update": best.get("update"),
            "validation_score_S": float(np.mean(ref_s)), "validation_score_L": float(np.mean(ref_l)),
            "margin_against_S": {"houses": best.get("diff_S"), "percent": best.get("percent_S"), "wins": best.get("wins_S"), "wilcoxon_p": best.get("p_S")},
            "margin_against_L": {"houses": best.get("diff_L"), "percent": best.get("percent_L"), "wins": best.get("wins_L"), "wilcoxon_p": best.get("p_L")},
            "final_prior_scalars": {k: float(v.detach()) for k, v in policy.prior.items()},
            "best_validation_row": best, "world_settings": world_settings(), "planner_settings": dict(PL),
            "rules": rules_of(st["train_log"], st["val_log"], args.arm), "best_checkpoint": f"data/processed/{RUN_PREFIX}_{tag}_best.pt",
            "note": "A negative margin means that the trained planner has a lower (better) score."}
    save_state()
    (out_dir / "DONE.json").write_text(json.dumps(done, indent=1, default=str), encoding="utf-8")
    log(f"run {tag}: complete after {st['update']} updates; best validation score {done['best_validation_score']}; DONE.json written")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def replay_plain(world: World, cost, y, steps: list, teams: int = None, pool=None, estimates: list = None,
                 standard: bool = False) -> tuple:
    """Replay recorded decisions (ward, transport, live) through the plain MultiCampaign of the fixed plans (change C6).

    `pool`: the helicopter hours of each campaign (default: the world value, D8). `standard`: book each ward with
    step(ward, None), the standard transport of step 5, in place of the recorded transport (test P6, items 3 to 5).
    `estimates`: the (mean, std) of each observe() call of the planner run, in the order of the calls (test P6). Then the
    score of the replay uses the same map estimates, and a difference of the score is a difference of the world path.
    Without `estimates` the replay uses multi.estimate (CHECK 2). Returns the scores, the campaign object and the number
    of decisions whose recorded transport is not the standard transport of step 5."""
    area = world.area
    hh = None if pool is None else np.asarray(pool, dtype="float64").copy()
    env = multi.MultiCampaign(area, cost, y, multi.main_starts(area, len(y)), helicopter_hours=hh, min_saving=planner_min_saving())
    if teams is not None:
        env.active[:, teams:] = False
        env._select()
    if estimates is None:
        predict = lambda e: multi.estimate(world.model, area, e)
    else:
        it = iter(estimates)
        predict = lambda e: next(it)
    mean, std = predict(env)
    env.observe(mean, std)
    other = 0
    for ward, transport, live in steps:
        if not (env.live == live).all():
            raise RuntimeError("replay: the live campaigns do not agree with the record")
        Q = env.options()
        r = env.rows[env.live]
        other += int((np.asarray(transport)[r] != Q["std"][r, np.asarray(ward)[r]]).sum())
        env.step(ward, None if standard else transport)
        mean, std = predict(env)
        env.observe(mean, std)
    multi.final_observe(env, predict)
    return env.score(), env, other


def record_estimates(env) -> list:
    """Record the (mean, std) of each observe() call of the campaign object `env` (a copy of each array), for
    replay_plain(estimates=...). The function replaces env.observe with a wrapper and returns the list."""
    rec, orig = [], env.observe

    def observe(mean, std, until=None):
        rec.append((np.array(mean, copy=True), np.array(std, copy=True)))
        return orig(mean, std, until)

    env.observe = observe
    return rec


def check(args) -> None:
    """Smoke test of version 6. (0) The fast forward pass of the map model. (1) The rewards of a greedy S campaign sum
    to error(0) minus the score. (2) The decisions of the greedy S, replayed through the plain MultiCampaign, give the
    same score, and each transport is the standard transport. (3) For each arm (Full, V1, V0) the stored
    log-probabilities of sampled campaigns agree with a second evaluation. (4) For each arm, two tiny training updates
    run, and the run continues from its state file; in V0 the norms of g_out and h_out stay 0. (5) A run with
    training.updates = 4 writes DONE.json after 4 updates, and update 4 has the learning rate of schedule(1.0)."""
    world = World()
    dev = world.device
    pairs = val_pairs(args.campaigns)
    maps = world.load_maps("val")
    ids, y = [k for _, k in pairs], maps[[m for m, _ in pairs]].astype("float64")
    cost = world.costs(ids)
    torch.manual_seed(0)
    policy = Policy().to(dev)
    log(f"check on {len(pairs)} campaigns, teams {args.teams or multi.K}, budget {multi.T:g} h, device {dev}; "
        f"policy {sum(p.numel() for p in policy.parameters()):,} parameters (transport {policy.transport}); {world.m} municipalities, "
        f"{world.n} wards, largest municipality {world.pad.shape[1]} wards, wards of the report sets {int(world.far.sum())}")
    # CHECK 0: the fast forward pass of the map model against the forward pass of src/tnp.py.
    rng = np.random.default_rng(0)
    worst = 0.0
    for size in (0, 1, 3, 40, 200, 450):
        mask = np.zeros((len(pairs), world.n), dtype=bool)
        for i in range(len(pairs)):
            if size + i > 0:
                mask[i, rng.choice(world.n, size=size + i, replace=False)] = True
        if size == 1:
            mask[0] = False                                 # a batch with one map that has no surveyed ward
        yt, mt = torch.as_tensor(y, dtype=torch.float32, device=dev), torch.as_tensor(mask, device=dev)
        (m1, s1), (m2, s2) = world.belief(yt, mt), world.belief_reference(yt, mt)
        worst = max(worst, float((m1 - m2).abs().max()), float((s1 - s2).abs().max()))
    ok0 = worst < 1e-4
    log(f"CHECK 0 (fast forward pass of the map model against src/tnp.py): {'passed' if ok0 else 'FAILED'}, "
        f"largest difference of a mean or a std {worst:.2e} (limit 1e-4)")
    env = world.campaign(ids, y, teams=args.teams)
    t0 = time.time()
    out = rollout(world, env, policy, greedy=True, exact=True)
    score = env.score()
    target = out["e0"] - score
    total, no_tail = out["gain"].sum(axis=1), out["gain"].sum(axis=1) - out["tail"]
    rel = np.abs(total - target) / np.abs(target)
    log(f"greedy S: {time.time() - t0:.1f} s, {out['decisions'].mean():.0f} decisions per campaign, stay share {out['stay_share']:.2f}, "
        f"decisions with a transport that is not the standard transport {out['not_standard']}")
    for i in range(len(pairs)):
        log(f"  campaign {i} (map {pairs[i][0]}, road state {pairs[i][1]}): score {score[i]:,.1f}, error at hour 0 {out['e0'][i]:,.1f}, "
            f"sum of rewards {total[i]:,.1f}, error(0) - score {target[i]:,.1f}, difference {100 * rel[i]:.4f}% "
            f"(without the last surveys in progress {100 * abs(no_tail[i] - target[i]) / abs(target[i]):.5f}%)")
    # count them. The two sums are equal without those last labels (see version 5).
    exact = np.abs(no_tail - target) / np.abs(target)
    ok1 = bool((exact < 1e-4).all()) and (bool((rel < 0.005).all()) or not args.full)
    log(f"CHECK 1 (reward sum): {'passed' if ok1 else 'FAILED'}; largest difference of the full sum {100 * rel.max():.4f}% "
        f"(limit 0.5% at full size), without the last surveys in progress {100 * exact.max():.6f}% (limit 0.01%)")
    plain, _, other = replay_plain(world, cost, y, out["steps"], teams=args.teams)
    gap = np.abs(plain - score) / np.abs(score)
    ok2 = bool((gap < 1e-4).all()) and other == 0 and out["not_standard"] == 0
    log(f"CHECK 2 (replay through the plain MultiCampaign): {'passed' if ok2 else 'FAILED'}, scores {np.round(plain, 1).tolist()} against "
        f"{np.round(score, 1).tolist()}, largest relative difference {gap.max():.2e}; decisions with a transport that is not the "
        f"standard transport: {other} of {int(out['decisions'].sum())} (must be 0 for the greedy S)")
    ok3 = True
    for arm, mode in ARMS.items():
        torch.manual_seed(1)
        pol = Policy(transport=mode).to(dev)
        env = world.campaign(ids, y, teams=args.teams)
        out = rollout(world, env, pol, greedy=False, keep=True)
        st, yy = out["store"], out["y"]
        with torch.no_grad():
            logp, ent, parts = pol.evaluate(world, take(st, yy, slice(0, len(st["reward"]))))
            value = Critic().to(dev)(world, take(st, yy, slice(0, len(st["reward"]))))
        drift = float((logp - st["logp"]).abs().max())
        h_x, multi_x = parts[3], parts[5]
        ok = drift < 1e-3 and bool(torch.isfinite(ent).all()) and bool(torch.isfinite(value).all())
        ok3 = ok3 and ok
        log(f"CHECK 3, arm {arm} (stored log-probability against a second evaluation): {'passed' if ok else 'FAILED'}, largest difference "
            f"{drift:.2e}; sampled score {out['score'].mean():,.0f} against greedy {score.mean():,.0f}; mean entropy {float(ent.mean()):.2f}; "
            f"entropy of part 4 {float(h_x[multi_x].mean()) if bool(multi_x.any()) else 0.0:.3f} nats over {int(multi_x.sum())} decisions "
            f"with 2 or more permitted transports; transports that are not the standard transport {out['not_standard']}")
    ok4 = ok5 = True
    if not args.no_train:
        # CHECK 4 for each arm: two updates, a stop, and one more update after a restart from the state file. In V0 the
        # last layers of part 4 (g_out, h_out) get no gradient, so their norms stay exactly 0.
        for arm in ARMS:
            tag = f"check_tmp_{arm}"
            for f in list(multi.PROCESSED.glob(f"{RUN_PREFIX}_{tag}_*")) + list((OUT / tag).glob("*")):
                f.unlink()
            targs = argparse.Namespace(tag=tag, seed=1, hours=1.0, arm=arm, instances=args.instances, teams=args.teams, max_updates=2,
                                       validate_every=2, no_validation=False, val_campaigns=args.campaigns, profile=True)
            train(targs)
            targs.max_updates = 3
            train(targs)                                    # the second call continues from the state file
            df = pd.read_csv(OUT / tag / "train_log.csv")
            norms = {k: float(df["norm_" + k].iloc[-1]) for k in policy.last_layers()}
            ok = (len(df) == 3 and list(df["update"]) == [1, 2, 3] and not (OUT / tag / "DONE.json").exists()
                  and bool(np.isfinite(df[["score_sampled", "kl", "ev_bucket", "norm_move"]].to_numpy()).all()) and norms["move"] > 0)
            if arm == "V0":
                ok = ok and norms["ground"] == 0.0 and norms["heli"] == 0.0
            elif arm == "Full":
                ok = ok and norms["ground"] > 0.0 and norms["heli"] > 0.0
            # V1: g_out and h_out get a gradient only at a decision with the ground trip and the H-S2 flight both
            # permitted. The tiny campaigns can have few such decisions, so the check prints the two norms only.
            ok4 = ok4 and ok
            log(f"CHECK 4, arm {arm} (training updates and restart): {'passed' if ok else 'FAILED'}; rows in the log {len(df)}, last layer "
                f"norms after 3 updates " + " / ".join(f"{k} {v:.2e}" for k, v in norms.items())
                + ("  (V0: ground and heli must stay exactly 0)" if arm == "V0" else ""))
            for f in list(multi.PROCESSED.glob(f"{RUN_PREFIX}_{tag}_*")):
                f.unlink()
        # CHECK 5: the schedule over updates. A run with training.updates = 4 ends with DONE.json after 4 updates, and the
        # learning rate of update 4 is the value of schedule(1.0).
        tag = "check_tmp_updates"
        for f in list(multi.PROCESSED.glob(f"{RUN_PREFIX}_{tag}_*")) + list((OUT / tag).glob("*")):
            f.unlink()
        old = PL["updates"]
        PL["updates"] = 4
        try:
            targs = argparse.Namespace(tag=tag, seed=2, hours=None, arm="Full", instances=args.instances, teams=args.teams, max_updates=None,
                                       validate_every=2, no_validation=False, val_campaigns=args.campaigns, profile=False)
            train(targs)
            df = pd.read_csv(OUT / tag / "train_log.csv")
            done = json.loads((OUT / tag / "DONE.json").read_text(encoding="utf-8")) if (OUT / tag / "DONE.json").exists() else {}
            want = [schedule(u / 4)[0] for u in range(1, 5)]
            ok5 = (len(df) == 4 and done.get("updates") == 4 and done.get("updates_planned") == 4
                   and np.allclose(df["learning_rate"].to_numpy(), want, rtol=0, atol=1e-15) and abs(float(df["learning_rate"].iloc[-1]) - schedule(1.0)[0]) <= 1e-15
                   and len(done.get("rules", {}).get("rule1_last_layer_norms", {}).get("norms", {})) == 5)
            log(f"CHECK 5 (schedule over training.updates = 4): {'passed' if ok5 else 'FAILED'}; rows {len(df)}, DONE.json updates "
                f"{done.get('updates')}, learning rates {[f'{v:.3e}' for v in df['learning_rate']]}, schedule(1.0) {schedule(1.0)[0]:.3e}; "
                f"norms in rule 1 of DONE.json: {sorted(done.get('rules', {}).get('rule1_last_layer_norms', {}).get('norms', {}))}")
        finally:
            PL["updates"] = old
            for f in list(multi.PROCESSED.glob(f"{RUN_PREFIX}_{tag}_*")):
                f.unlink()
    if not (ok0 and ok1 and ok2 and ok3 and ok4 and ok5):
        raise SystemExit("CHECK FAILED")
    log("CHECK PASSED")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def describe(name: str, res: dict, ref: dict = None) -> str:
    text = (f"{name}: score {res['score'].mean():,.0f} (map error only {res['score_map'].mean():,.0f}), surveys {res['surveys'].mean():.0f}, "
            f"flights {res['flights'].mean():.1f}, pool left {res['pool_left'].mean():.1f} h, far north-west surveys {res['far_surveys'].mean():.2f}")
    for key, scores in (ref or {}).items():
        c = paired(res["score"], scores)
        text += f"; against {key} {c['diff']:+,.0f} ({c['percent']:+.2f}%), wins {c['wins']}/{c['n']}, paired std {c['sd']:,.0f}, Wilcoxon p {c['p']:.3g}"
    return text


def evaluate(args) -> None:
    """The command evaluate (change C8.2 of step 8). `--set validation` (default): the validation campaigns of
    val_pairs(). `--set test`: the 30 test campaigns of test_pairs() (maps 336 to 365, test road states 0 to 29), the
    only use of the test maps. `--transport E0|E1|E2`: the evaluation switch of section 2.6 of the step 7 plan, for a
    checkpoint or for S. `--tag LABEL`: the output files results/planner/eval_<LABEL>.csv (one row for each campaign:
    map, road, the main score, its parts, the A02 report keys, the J4 columns and the access counts of section 13),
    eval_<LABEL>.npz (map, road, done_at, obs_hours, transport, std_transport, flight_only, no_access, muni_index and
    the masks of the report sets) and eval_<LABEL>.json (the record of the run, with the world hash). The stored
    references of S and L change only with the full validation set, no switch and no GORKHA_WORLD_SET."""
    cset = getattr(args, "campaign_set", None) or "validation"
    if cset == "test":
        CAMPAIGN_SET["name"] = "test"
    log(f"evaluate: campaign set {cset}; effective settings of the world and the score: {json.dumps(world_settings(), default=str)}")
    world = World()
    if cset == "test":
        pairs, kind = test_pairs(args.campaigns), "test"
    else:
        pairs, kind = val_pairs(args.campaigns), "train"
    OUT.mkdir(parents=True, exist_ok=True)
    ref = {} if cset == "test" else {k: np.array(v["score"]) for k, v in load_reference().items()
                                     if k in ("S", "L") and v["pairs"] == [list(p) for p in pairs]}
    seqs = []
    t0 = time.time()
    if args.arm == "L":
        res, name = run_lazy(world, pairs, args.teams, kind=kind), "L"
        ref.pop("L", None)
        seqs = None
    elif args.arm == "S":
        policy = Policy().to(world.device)
        if args.transport:                                 # the evaluation switch E0, E1 or E2 (section 2.6); E0 on S is a test
            policy.transport = args.transport
        res, name = run_policy(world, policy, pairs, greedy=not args.sampled, teams=args.teams, kind=kind, sequences=seqs), "S"
        name += f" {args.transport}" if args.transport else ""
        if not args.sampled and not args.transport:
            ref.pop("S", None)
    else:
        policy = load_checkpoint(args.arm, world)
        if args.transport:                                 # the evaluation switch E0, E1 or E2 (section 2.6)
            policy.transport = args.transport
        res, name = run_policy(world, policy, pairs, greedy=not args.sampled, teams=args.teams, kind=kind, sequences=seqs), Path(args.arm).stem
        name += (" (zero-shot)" if world.zero_shot else "") + (f" {args.transport}" if args.transport else "")
    log(describe(name + (" (sampled decisions)" if args.sampled else "") + (" [test campaigns]" if cset == "test" else ""), res, ref)
        + f"  ({time.time() - t0:.0f} s)")
    log("behaviour: " + json.dumps(behaviour(res, list(world.far_sets))))
    full_reference = (cset == "validation" and len(pairs) == int(PL["val_campaigns"]) and not args.transport
                      and not os.environ.get("GORKHA_WORLD_SET"))
    if args.arm in ("L", "S") and not args.sampled and args.teams is None and not args.no_save and full_reference:
        save_reference(args.arm, res, pairs)
    if args.no_save:
        return
    if args.tag:
        label = args.tag
    else:
        label = (name.replace(" (zero-shot)", "_zero_shot").replace(" ", "_") + ("_sampled" if args.sampled else "")
                 + ("" if not OVERRIDES else "_" + reference_file().stem.split("_")[-1]) + ("_test" if cset == "test" else ""))
    table = {"map": [m for m, _ in pairs], "road": [k for _, k in pairs], **{k: v for k, v in res.items()}}
    arrays = {"map": np.array([m for m, _ in pairs], dtype="int64"), "road": np.array([k for _, k in pairs], dtype="int64")}
    if seqs is not None:
        if len(seqs) != len(pairs):
            raise RuntimeError("evaluate: the number of campaign records differs from the number of campaigns")
        pad = lambda key, fill, dtype: np.array([np.concatenate([r[key], np.full(max(len(x[key]) for x in seqs) - len(r[key]), fill)])
                                                for r in seqs], dtype=dtype)
        done = np.stack([r["done_at"] for r in seqs])
        flight_only, no_access = np.stack([r["flight_only"] for r in seqs]), np.stack([r["no_access"] for r in seqs])
        muni = np.asarray(world.area.muni_idx, dtype="int64")
        onehot = np.zeros((len(muni), int(muni.max()) + 1))
        onehot[np.arange(len(muni)), muni] = 1.0
        surveyed = done <= float(multi.T) + 1e-9
        # J4 (section 9, table 5) and section 13: the counts of each campaign. A survey counts at hour h if its done_at is h
        # or less (the rule of make_study1.j4_and_access).
        table.update({"municipalities_with_survey_h50": ((done <= 50.0).astype(float) @ onehot > 0).sum(axis=1),
                      "municipalities_without_survey_h200": ((done <= 200.0).astype(float) @ onehot == 0).sum(axis=1),
                      "wards_flight_only": flight_only.sum(axis=1), "wards_flight_only_surveyed": (flight_only & surveyed).sum(axis=1),
                      "wards_no_access": no_access.sum(axis=1), "wards_no_access_surveyed": (no_access & surveyed).sum(axis=1)})
        for set_name, mask in world.far_sets.items():
            cut = (flight_only | no_access)[:, mask]
            table[f"{set_name}_wards_cut"] = cut.sum(axis=1)
            table[f"{set_name}_cut"] = cut.all(axis=1)                    # each ward of the report set has no ground path
        arrays.update({"done_at": done, "obs_hours": pad("obs_hours", np.nan, "float64"),
                       "transport": pad("transport", -1, "int64"), "std_transport": pad("std_transport", -1, "int64"),
                       "flight_only": flight_only, "no_access": no_access, "muni_index": muni,
                       **{f"set_{k}": np.asarray(v, dtype=bool) for k, v in world.far_sets.items()}})
    pd.DataFrame(table).to_csv(OUT / f"eval_{label}.csv", index=False)
    np.savez_compressed(OUT / f"eval_{label}.npz", **arrays)
    ck_md5 = None
    if args.arm not in ("L", "S") and Path(args.arm).exists():
        import hashlib
        ck_md5 = hashlib.md5(Path(args.arm).read_bytes()).hexdigest()
    (OUT / f"eval_{label}.json").write_text(json.dumps({
        "arm": args.arm, "checkpoint_md5": ck_md5, "campaign_set": cset, "transport_switch": args.transport, "tag": args.tag,
        "world_hash": str(getattr(world_module_active(), "hash", "")), "gorkha_world_set": os.environ.get("GORKHA_WORLD_SET", ""),
        "world_settings": world_settings(), "campaigns": len(pairs), "pairs": [list(p) for p in pairs],
        "score": float(res["score"].mean()), **behaviour(res, list(world.far_sets)),
        **({"zero_shot": True} if world.zero_shot else {})}, indent=1, default=str), encoding="utf-8")
    log(f"evaluate: wrote {OUT / f'eval_{label}.csv'}, .npz and .json")


def world_module_active():
    """The world of this process (src/world.py, world.active()). The local name `world` of evaluate() is a World."""
    return world.active()


TUNE_PERCENT_MAX = 5.0
TUNE_ENTROPY_MIN = 0.05         # condition 2: the part 4 entropy over the decisions with 2 or more permitted transports
TUNE_MORE = (1.0, 0.5)          # the values of the second round if no value of the grid passes


def tune_value(world: World, pairs: list, value: float, teams: int = None) -> dict:
    """One value of transport_sharpness (change C8): the greedy S and the sampled S of the arm Full at update 0 on
    `pairs`, with the same seed for each value (common random numbers). Returns the row of the tune table."""
    PL["transport_sharpness"] = float(value)
    torch.manual_seed(2015)
    greedy = run_policy(world, Policy("learned").to(world.device), pairs, greedy=True, teams=teams)
    torch.manual_seed(2015)
    sampled = run_policy(world, Policy("learned").to(world.device), pairs, greedy=False, teams=teams)
    c = paired(sampled["score"], greedy["score"])
    n_multi = float(sampled["multi_transport"].sum())
    entropy = float(sampled["entropy_transport_sum"].sum() / n_multi) if n_multi > 0 else 0.0
    return {"transport_sharpness": float(value), "greedy": float(greedy["score"].mean()), "sampled": float(sampled["score"].mean()),
            "percent": c["percent"], "entropy_transport": entropy, "decisions": float(sampled["decisions"].sum()),
            "multi_transport_decisions": n_multi, "not_standard_sampled": float(sampled["not_standard"].sum()),
            "joins_sampled": float(sampled["joins"].mean()), "rides_sampled": float(sampled["rides"].mean()),
            "condition_1": bool(abs(c["percent"]) <= TUNE_PERCENT_MAX), "condition_2": bool(entropy >= TUNE_ENTROPY_MIN)}


def tune_select(rows: list) -> tuple:
    """The rule of section 2.2 of the step 7 plan over the rows of tune_value(). Returns (value or None, note). The
    lowest value that meets the two conditions wins (more exploration). None means: run the second round."""
    both = [r["transport_sharpness"] for r in rows if r["condition_1"] and r["condition_2"]]
    if both:
        return min(both), "the lowest value that meets the two conditions"
    return None, "no value meets the two conditions"


def tune(args) -> None:
    """The tune of transport_sharpness (change C8; plan of step 7, section 2.2) on the validation campaigns, with S at
    update 0 and the arm Full. A value passes if (1) the sampled S is within 5% of the greedy S (the rule of E19) and
    (2) the entropy of part 4 is 0.05 nats or more (the mean over the decisions with 2 or more permitted transports).
    The lowest value that passes wins. If no value of the grid passes, the values 1 and 0.5 run one time and the same
    rule applies. If still no value passes, the lowest value that meets condition 1 wins, and the sheet records its
    entropy. The greedy S does not depend on the value (the argmax of a positive multiple of the flag): the table
    prints it for each value as a record only."""
    world = World()
    pairs = val_pairs(args.campaigns)
    grid = [float(v) for v in args.grid]
    old = PL["transport_sharpness"]
    rows = []

    def run(values):
        for v in values:
            t0 = time.time()
            r = tune_value(world, pairs, v, args.teams)
            rows.append(r)
            log(f"transport_sharpness {v:g}: greedy S {r['greedy']:,.1f} (record only), sampled S {r['sampled']:,.1f} "
                f"({r['percent']:+.2f}% against greedy; condition 1 {'met' if r['condition_1'] else 'NOT met'}), entropy of part 4 "
                f"{r['entropy_transport']:.4f} nats over {r['multi_transport_decisions']:.0f} of {r['decisions']:.0f} decisions "
                f"(condition 2 {'met' if r['condition_2'] else 'NOT met'}); sampled transports that are not Q['std'] "
                f"{r['not_standard_sampled']:.0f}, joins {r['joins_sampled']:.2f} for each campaign ({time.time() - t0:.0f} s)")

    try:
        run(grid)
        value, note = tune_select(rows)
        if value is None:
            log("no value of the grid meets the two conditions: one more round with the values 1 and 0.5")
            run([v for v in TUNE_MORE if v not in grid])
            value, note = tune_select(rows)
        if value is None:
            c1 = [r["transport_sharpness"] for r in rows if r["condition_1"]]
            if c1:
                value, note = min(c1), "no value meets the two conditions: the lowest value that meets condition 1 (its entropy is in the table)"
            else:
                best = min(rows, key=lambda r: abs(r["percent"]))
                value, note = best["transport_sharpness"], "NO value meets condition 1: the value with the sampled S nearest to the greedy S"
    finally:
        PL["transport_sharpness"] = old
    greedy_same = len({round(r["greedy"], 6) for r in rows}) == 1
    out = {"rule": "plan of step 7, section 2.2", "campaigns": len(pairs), "grid": grid, "rows": rows, "selected": value, "note": note,
           "greedy_equal_for_each_value": greedy_same, "method_value_before": old, "world_settings": world_settings()}
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"tune_{args.name}.csv", index=False)
    (OUT / f"tune_{args.name}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    log(f"selected transport_sharpness {value:g} ({note}); the greedy S is equal for each value: {greedy_same}; "
        f"table: {OUT / f'tune_{args.name}.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Learned survey planner of GORKHA, version 6")
    ap.add_argument("command", choices=["check", "evaluate", "tune", "train"])
    ap.add_argument("--device", default=_WANT, help="cpu, cuda or auto (Windows: cpu)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="replace a value of the planner settings for this run; evaluate: also --set validation (default) or "
                         "--set test (the 30 test campaigns, change C8.2 of step 8)")
    ap.add_argument("--config-override", action="append", default=[], metavar="KEY=VALUE",
                    help="replace a value of multi_team in the loaded configuration (for example unseen_mode=isolation); config.yaml does not change")
    ap.add_argument("--arm", default="Full", help="train: Full, V1, V0 or S-scalars; evaluate: L, S or a checkpoint")
    ap.add_argument("--transport", default=None, choices=["E0", "E1", "E2"], help="evaluate: the switch of the permitted transports")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hours", type=float, default=None, help="train: a stop of the wall time only (no DONE.json); the run "
                    "length is training.updates of the method file")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--instances", type=int, default=None)
    ap.add_argument("--teams", type=int, default=None, help="smoke test only: number of active teams")
    ap.add_argument("--budget", type=float, default=None, help="smoke test only: budget hours of a campaign")
    ap.add_argument("--campaigns", type=int, default=None, help="number of validation campaigns (default 36; check: 4)")
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument("--validate-every", type=int, default=None)
    ap.add_argument("--no-validation", action="store_true")
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--rollout-workers", type=int, default=None, help="train: worker processes for the world steps of an "
                    "update (default: the planner setting rollout_workers, 1 = the serial path)")
    ap.add_argument("--full", action="store_true", help="check: full size (11 teams, 200 hours), no tiny training")
    ap.add_argument("--grid", nargs="*", default=["2", "4", "8"], help="tune: the values of transport_sharpness (section 2.2)")
    ap.add_argument("--name", default="transport_sharpness")
    args = ap.parse_args()
    args.campaign_set = None
    for item in args.set:
        if "=" not in item:                                # change C8.2: --set validation | --set test (evaluate only)
            if item not in ("validation", "test"):
                raise SystemExit(f"STOP: --set {item}: give KEY=VALUE, or the campaign set validation or test")
            if args.command != "evaluate":
                raise SystemExit(f"STOP: --set {item} is an option of the command evaluate only")
            if args.campaign_set not in (None, item):
                raise SystemExit("STOP: give one campaign set (--set validation or --set test)")
            args.campaign_set = item
            continue
        key, value = item.split("=", 1)
        if key not in PL:
            raise SystemExit(f"STOP: {key} is not a planner setting")
        PL[key] = yaml.safe_load(value)
        if key in world.method(METHOD).raw["input_scales"]:                # house_scale: a scale of the inputs
            world.set_method_value(METHOD, f"input_scales.{key}", float(PL[key]))
    if multi.DEVICE == "cpu":
        torch.set_num_threads(max(2, min(8, (os.cpu_count() or 4) // 2)))
    else:
        # The timing test of C9 measured 1 thread for each process, and 2 threads gave no gain. The variable
        # GORKHA_TORCH_THREADS changes the value. Three parallel runs then use 3 threads of the CPU quota.
        torch.set_num_threads(max(1, int(os.environ.get("GORKHA_TORCH_THREADS", "1"))))
    if args.command == "check":
        if args.full:
            args.campaigns, args.no_train = args.campaigns or 4, True
        else:
            args.teams, args.budget = args.teams or 3, args.budget or 30.0
            args.campaigns, args.instances = args.campaigns or 4, args.instances or 2
            PL["minibatch"] = 64
    if args.budget is not None:                            # smoke test only: a short campaign
        world.set_value("clock.budget_hours", float(args.budget))
        multi.T = float(args.budget)
    if args.command == "check":
        check(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "tune":
        tune(args)
    else:
        if not args.tag:
            raise SystemExit("STOP: a training run needs --tag")
        args.val_campaigns = args.campaigns
        train(args)


if __name__ == "__main__":
    main()
