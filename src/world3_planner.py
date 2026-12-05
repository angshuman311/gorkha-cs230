"""The learned planner: encoder, heads and policy."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import world3_setup as W3
import world3_rule as R3

P = R3.P
PL = P.PL
R2 = R3.R2

METHOD_NAME = W3.METHOD_NAME                     # planner_w3
POLICY_CLASS = "PolicyW3"
FWX, FGX = 10, 7                                 # counts of the new ward inputs and the new global inputs
OBS_KEYS_W3 = P.OBS_KEYS + ("w2", "g2", "bias", "mbase", "sbase", "pure")
ACT_KEYS_W3 = P.ACT_KEYS + ("ward",)
GROUND, FLIGHT = 0, 1                            # the two transports of the decision
SCALE_KEYS = ("report_age_hours", "unsafe_logit", "unsafe_logit_cap", "clock_hours", "weight", "teams",
              "unsafe_ratio_cap", "ground_cap_hours")
EPS = 1e-9


def scales() -> dict:
    """The scales of the new inputs (methods/planner_w3.yaml, input_scales)."""
    raw = W3.load_method()["input_scales"]
    gone = [key for key in SCALE_KEYS if key not in raw]
    if gone:
        raise SystemExit(f"STOP. methods/planner_w3.yaml has no input scale {gone}")
    return {key: float(v) for key, v in raw.items()}


# ----------------------------------------------------------------------------------------------------------------------
# World object


class PlannerWorld(R3.RuleWorld):
    """world3_rule.RuleWorld with the constants of the tuned rule for each team count and with the new inputs.

    thetas   {team count: constants of the tuned rule with stay_bias, fsave and crisk}. observe() selects the
             constants of the team count of the campaign.
    like     An object of world3_model.World. The new object shares its map model, its area and each cache."""

    def __init__(self, thetas: dict, like=None, a: float = W3.A, b: float = W3.B, k: float = W3.K_UNSAFE):
        thetas = {int(key): R3.complete_theta(value) for key, value in thetas.items()}
        if not thetas:
            raise SystemExit("STOP. PlannerWorld needs the constants of the tuned rule for one team count or more")
        for th in thetas.values():
            R3.split_theta(th)                             # it stops on a wrong key
        first = next(iter(thetas.values()))
        super().__init__(first, like=like, a=a, b=b, k=k)
        self.thetas = thetas
        self.teams_now = None
        self.s2 = scales()

    def team_count(self, env) -> int:
        """The count of teams of the campaigns of `env`. A campaign object has 11 team rows for each team count.

        The attribute env.team_count gives the count. For a campaign with no such attribute, a team counts if
        it is active or if its clock is above 0. The function then keeps the count in the attribute
        env.team_count, because a team with no feasible ward ends and is not active after that."""
        n = getattr(env, "team_count", None)
        if n is None:
            started = np.asarray(env.active, dtype=bool) | (np.asarray(env.clock) > 0.0)
            counts = started.sum(axis=1)
            n = counts[0]
            if not (counts == n).all():
                raise SystemExit("STOP. the campaigns of one batch must have one team count")
            env.team_count = int(n)
        n = np.unique(np.asarray(n))
        if len(n) != 1:
            raise SystemExit("STOP. the campaigns of one batch must have one team count")
        return int(n[0])

    def use_teams(self, teams: int) -> None:
        """Select the constants of the tuned rule for this team count."""
        teams = int(teams)
        if teams == self.teams_now:
            return
        if teams not in self.thetas:
            raise SystemExit(f"STOP. the planner has no constants of the tuned rule for {teams} teams")
        self.set_theta(self.thetas[teams])
        if "stay_bias" not in self.thetas[teams]:
            self.stay_bias = R3.STAY_BIAS_S
        self.teams_now = teams

    def set_weights(self, a, b, k) -> None:
        """Set the score weights a, b and k. Each value is one number, or one number for each campaign."""
        def one(z):
            z = np.asarray(z, dtype="float64")
            return float(z) if z.ndim == 0 else z.reshape(-1, 1)
        self.a, self.b, self.k = one(a), one(b), one(k)

    # ----- the new inputs -----

    def _log_hours(self, z) -> np.ndarray:
        """The log scale of study 1 for hours, with the limit ground_cap_hours. No way gives the limit."""
        cap = self.s2["ground_cap_hours"]
        z = np.asarray(z, dtype="float64")
        z = np.clip(np.where(np.isfinite(z), z, cap), 0.0, cap)
        return np.log(z + self.sc["log_hours_offset"]) / self.sc["log_hours"]

    def extra_inputs(self, env, view: dict, Q: dict = None) -> dict:
        """The new inputs as numpy arrays. Keys w2 (B, N, 10) and g2 (B, 7).

        The function reads the view, the clock of the campaign and the believed ground hours of the quote of
        the campaign. It does not read env.y, a hidden array of the Info object, or the true road state."""
        s, area, b = self.s2, self.area, env.b
        Q = env.options() if Q is None else Q
        n_houses = np.asarray(area.n, dtype="float64")
        known = np.asarray(view["known"], dtype=bool)
        has = np.asarray(view["has_report"], dtype=bool)
        hour = np.asarray(view["mark"], dtype="float64").reshape(-1, 1)
        now = np.where(np.isfinite(env.now), env.now, env.T).astype("float64")
        ones = np.ones((b, self.n))
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(has, view["r"], 0.0)
            age = np.where(has, hour - view["arrival"], 0.0) / s["report_age_hours"]
            s_known = np.asarray(view["s_known"], dtype="float64")
            s_seen = np.where(known, view["s"], 0.0)
            lg = lambda z: np.log(z / (1.0 - z))
            diff = lg(np.clip(view["s"], R2.S_MIN, R2.S_MAX)) - lg(np.clip(s_known, R2.S_MIN, R2.S_MAX))[None]
            diff = np.where(known, np.clip(diff / s["unsafe_logit"], -s["unsafe_logit_cap"], s["unsafe_logit_cap"]), 0.0)
            ground = np.asarray(Q["ground_hours"] if "ground_hours" in Q else Q["ground"], dtype="float64")
            way = np.isfinite(ground)
            live = np.asarray(env.live, dtype=bool)[:, None]
            w2 = np.stack([has.astype("float64"), r, age, ones * view["p"], ones * s_known, s_seen, diff,
                           ones * view["v"], self._log_hours(ground) * live, (~way & live).astype("float64")], axis=-1)
            left = [np.maximum(d - now, 0.0) / s["clock_hours"] for d in W3.DEADLINES]
            num = (n_houses[None] * s_seen).sum(axis=1)
            den = (n_houses[None] * s_known[None] * known).sum(axis=1)
            ratio = np.clip(np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 1.0), 0.0, s["unsafe_ratio_cap"])
            wa = np.broadcast_to(np.asarray(self.a, dtype="float64").reshape(-1), (b,)) / s["weight"]
            wk = np.broadcast_to(np.asarray(self.k, dtype="float64").reshape(-1), (b,)) / s["weight"]
            g2 = np.stack(left + [wa, wk, np.full(b, self.team_count(env) / s["teams"]), ratio], axis=-1)
        out = {"w2": np.nan_to_num(w2), "g2": np.nan_to_num(g2)}
        assert out["w2"].shape == (b, self.n, FWX) and out["g2"].shape == (b, FGX)
        return out

    def observe(self, env, mean, std, rev, units_rev) -> tuple:
        """The inputs of RuleWorld.observe with the constants of the team count of the campaign, plus the new
        inputs w2 and g2 and the stay bias of the tuned rule (bias)."""
        self.use_teams(self.team_count(env))
        obs, full = super().observe(env, mean, std, rev, units_rev)
        view = self.view
        assert view is not None, "PlannerWorld.observe needs the view of this hour (set_view)"
        assert (np.asarray(view["known"], dtype=bool) == rev.cpu().numpy()).all(), "the view is not that of `rev`"
        x = self.extra_inputs(env, view, full["Q_world"])
        t = lambda z: torch.as_tensor(np.ascontiguousarray(z), dtype=torch.float32, device=self.device)
        obs["w2"], obs["g2"] = t(x["w2"]), t(x["g2"])
        obs["bias"] = torch.full((env.b,), self.stay_bias, dtype=torch.float32, device=self.device)
        if not self.pure:                                  # the base of the tuned rule. The heads do not read these
            obs["mbase"] = torch.zeros(env.b, self.m, dtype=torch.float32, device=self.device)
            obs["sbase"] = torch.zeros(env.b, dtype=torch.float32, device=self.device)
            obs["pure"] = torch.zeros(env.b, dtype=torch.float32, device=self.device)
        return obs, full


# ----------------------------------------------------------------------------------------------------------------------
# Networks


class EncoderW3(P.Encoder):
    """The encoder of study 1 with the new ward inputs and the new global inputs behind the old columns.
    Each new input starts with a weight of zero, so the tokens of an untrained encoder do not depend on it."""

    def __init__(self, layers: int):
        super().__init__(layers, extra_ward=FWX, extra_global=FGX)
        ds = PL["static_dim"]
        P.zero_inputs(self.ward[0], range(ds + P.FW, ds + P.FW + FWX))
        P.zero_inputs(self.glob[0], range(P.FG, P.FG + FGX))


class PolicyW3(P.Policy):
    """The planner of the third world. The four parts of study 1: stay or move, municipality, ward, transport.
    Each logit is sharpness x value of the tuned rule + correction. Each correction starts at zero.

    The stay bias of the tuned rule is the input obs["bias"]. The parameter prior["stay_bias"] is a learned
    shift of that bias. It starts at 0. The transport part is "learned": each permitted transport of the
    selected ward is a choice (ground, or one flight)."""

    def __init__(self, transport: str = "learned"):
        super().__init__(transport)
        self.enc = EncoderW3(PL["layers"])
        with torch.no_grad():
            self.prior["stay_bias"].fill_(0.0)

    def heads(self, world, obs: dict) -> tuple:
        """The tokens and the logits of parts 1 and 2, as Policy.heads of study 1, with the new inputs."""
        wdyn = torch.cat([obs["wdyn"], obs["w2"]], -1)
        gfeat = torch.cat([obs["gfeat"], obs["g2"]], -1)
        ew, hm, ht, hh, hg = self.enc(world, wdyn, obs["mfeat"], obs["tfeat"], obs["tmuni"], obs["hfeat"], gfeat)
        r = torch.arange(len(hg), device=hg.device)
        q = ht[r, obs["team"]]
        b, m, nh, fd = hm.shape[0], hm.shape[1], hh.shape[1], PL["flight_dim"]
        ctx = torch.cat([q, hg], -1).unsqueeze(1).expand(-1, m, -1)
        if nh:
            f = self.flight_sum(torch.cat([hm.unsqueeze(2).expand(-1, -1, nh, -1), hh.unsqueeze(1).expand(-1, m, -1, -1),
                                           obs["qfeat"]], -1))
            av = obs["hfeat"][..., 7] > 0.5
            avm = av[:, None, :, None]
            f_mean = (f * avm).sum(2) / av.sum(1).clamp_min(1)[:, None, None]
            f_max = torch.where(av.any(1)[:, None, None], f.masked_fill(~avm, P.NEG).max(2).values, torch.zeros_like(f_mean))
        else:
            f_mean = f_max = torch.zeros(b, m, fd, device=hm.device)
        mf, p = obs["mfeat"], self.prior
        base = p["value"] * mf[..., 0] - p["trip"] * mf[..., 1] - p["rival"] * mf[..., 3] - p["committed"] * mf[..., 5]
        s_in = p["stay"] * obs["stay_comp"]
        if "pure" in obs:
            # The pure greedy rule (world3_rule.pure_parts). mbase is the log of the best value per hour of the
            # wards of each municipality, sbase the log ratio of the best value per hour here and elsewhere. The
            # priors value and stay start at 1 and stay_bias at 0, so zero corrections give the pure rule.
            pure = obs["pure"] > 0.5
            base = torch.where(pure[:, None], p["value"] * obs["mbase"], base)
            s_in = torch.where(pure, p["stay"] * obs["sbase"], s_in)
        lm = (self.sharp[0] * base + self.move_out(self.move(torch.cat([hm, ctx, f_mean, f_max], -1))).squeeze(-1)).masked_fill(~obs["mmask"], P.NEG)
        ls = self.sharp[1] * (s_in + p["stay_bias"] + obs["bias"])
        ls = ls + self.stay_out(self.stay(torch.cat([q, hm[r, obs["cur"]], hg], -1))).squeeze(-1)
        return ew, hm, q, hh, lm, ls


def count_parameters(policy) -> dict:
    """The count of parameters of the policy. total, encoder and heads."""
    total = sum(p.numel() for p in policy.parameters())
    enc = sum(p.numel() for p in policy.enc.parameters())
    return {"total": total, "encoder": enc, "heads": total - enc, "new": FWX * PL["ward_dim"] + FGX * PL["d_model"]}


# ----------------------------------------------------------------------------------------------------------------------
# Factory, campaign run, save and load


def make_world(like, thetas: dict = None, if_absent: str = None, a: float = W3.A, b: float = W3.B,
               k: float = W3.K_UNSAFE) -> PlannerWorld:
    """A PlannerWorld that shares the map model of `like`.

    thetas=None (the default) gives the pure greedy rule for each team count (world3_rule.PURE). No file is read.
    thetas="tuned" reads the json files of the tuned rule (not used).
    A dictionary {team count: constants} is used as it is."""
    if thetas is None:
        thetas = R3.pure_thetas()
    elif isinstance(thetas, str):
        if thetas != "tuned":
            raise SystemExit(f"STOP. thetas is None, 'tuned' or a dictionary, not {thetas!r}")
        thetas = R3.load_thetas(if_absent=if_absent)
    return PlannerWorld(thetas, like=like, a=a, b=b, k=k)


def make_policy(world, transport: str = "learned") -> PolicyW3:
    """The untrained policy on the device of the world."""
    policy = PolicyW3(transport).to(world.device)
    policy.eval()
    return policy


def rule_policy(world, teams: int):
    """The policy of the tuned rule for one team count. It is the Policy() of study 1 with the stay bias of the
    constants of `world` for that team count. The tuned rule is this policy on a RuleWorld with those constants.
    For the pure greedy rule (constants PURE) it is world3_rule.PureRule, the flat argmax of the value per hour."""
    th = world.thetas[int(teams)]
    if R3.is_pure(th):
        return R3.PureRule()
    return R3.make_policy(world, float(th.get("stay_bias", R3.STAY_BIAS_S)))


def run(world, env, policy, info, greedy: bool = True, **kwargs) -> dict:
    """Run the campaigns of `env` with the policy through world3_loop.run. Returns the result of the loop."""
    import world3_loop as L3
    return L3.run(world, env, policy, info, greedy=greedy, **kwargs)


def batch_of(obs: dict, act: dict, rows=None) -> dict:
    """The stored form of one decision for PolicyW3.evaluate. Keys OBS_KEYS_W3 and ACT_KEYS_W3.
    `rows` selects campaign rows (a tensor of indices)."""
    bt = {key: obs[key] for key in OBS_KEYS_W3}
    bt.update({key: act[key] for key in ACT_KEYS_W3})
    return bt if rows is None else {key: v[rows] for key, v in bt.items()}


def sizes() -> dict:
    """The input counts that a policy file fixes."""
    return {"FW": P.FW, "FM": P.FM, "FT": P.FT, "FG": P.FG, "FWX": FWX, "FGX": FGX}


def save(path, policy, world, **extra) -> None:
    """Write the policy with its settings to a file in one step. `extra` adds keys (update, validation)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sc = {key: ([float(v) for v in world.sc[key]] if key == "xy_centre_km" else world.sc[key]) for key in world.sc}
    data = {"policy": policy.state_dict(), "method_name": METHOD_NAME, "method": W3.load_method(),
            "policy_class": POLICY_CLASS, "base_method": P.METHOD, "planner": dict(PL), "transport": policy.transport,
            "sizes": sizes(), "thetas": world.thetas, "input_scales": sc, "input_scales_w3": dict(world.s2),
            "world_name": W3.WORLD_NAME, **extra}
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(data, tmp)
    os.replace(tmp, path)


def world_of(path, like) -> PlannerWorld:
    """The world object with the constants of the tuned rule of a file of save(). `like` is a world of start()."""
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    return PlannerWorld({int(key): dict(v) for key, v in ck["thetas"].items()}, like=like)


def same_thetas(x: dict, y: dict) -> bool:
    """True if two dictionaries {team count: constants} give the same rule."""
    def full(d):
        out = {}
        for key, th in d.items():
            value, new, bias = R3.split_theta(th)
            out[int(key)] = {**value, **new, "stay_bias": R3.STAY_BIAS_S if bias is None else bias,
                             "pure": R3.is_pure(th)}
        return out
    return full(x) == full(y)


def load(path, world, check_thetas: bool = True) -> tuple:
    """The policy of a file of save(). The load is strict. Returns (policy, content of the file).

    It stops if the file is not a file of this method, or if an input count, a network size or an input scale
    differs. It also stops if the constants of the tuned rule of the file differ from those of `world`,
    because the learned corrections are valid only on the tuned rule of the training."""
    path = Path(path)
    ck = torch.load(path, map_location=world.device, weights_only=False)
    if not isinstance(ck, dict) or ck.get("method_name") != METHOD_NAME or ck.get("policy_class") != POLICY_CLASS:
        name = (ck.get("method_name"), ck.get("policy_class")) if isinstance(ck, dict) else None
        raise SystemExit(f"STOP. {path.name} is not a policy of {METHOD_NAME} ({name})")
    if ck.get("sizes") != sizes():
        raise SystemExit(f"STOP. {path.name} has the input counts {ck.get('sizes')}. The code has {sizes()}")
    diff = {key: (ck["planner"].get(key), PL[key]) for key in P.SIZE_KEYS if ck["planner"].get(key) != PL[key]}
    if diff:
        raise SystemExit(f"STOP. {path.name} has other network sizes than methods/{P.METHOD}.yaml. {diff}")
    if ck.get("input_scales_w3") != dict(world.s2):
        raise SystemExit(f"STOP. {path.name} has other scales of the new inputs than methods/planner_w3.yaml")
    old = {key: v for key, v in ck["input_scales"].items() if key != "xy_centre_km"}
    now = {key: v for key, v in world.sc.items() if key != "xy_centre_km"}
    if old != now:
        bad = sorted(key for key in set(old) | set(now) if old.get(key) != now.get(key))
        raise SystemExit(f"STOP. {path.name} has other input scales than the world object. Keys {bad}")
    if check_thetas and not same_thetas(ck.get("thetas") or {}, world.thetas):
        raise SystemExit(f"STOP. {path.name} has other constants of the tuned rule than the world object. "
                         f"File {ck.get('thetas')}. World {world.thetas}. Use world_of() to make the world from the file")
    policy = PolicyW3(ck.get("transport") or "learned").to(world.device)
    policy.load_state_dict(ck["policy"], strict=True)
    policy.eval()
    return policy, ck
