"""Pure greedy and tuned greedy rules."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

import world3_setup as W3
import world3_model as M3

P = M3.P

import torch.nn.functional as F  # noqa: E402

import heli  # noqa: E402
import tnp  # noqa: E402
import world2_rule as R2  # noqa: E402

THETA_KEYS = R2.THETA_KEYS                          # t, d, u, p, q, level
NEW_KEYS = ("fsave", "crisk")
NEW_ZERO = {"fsave": None, "crisk": 0.0}            # the old behavior
THETA_ZERO = dict(R2.THETA_ZERO)                    # rule S
THETA_START = dict(R2.THETA_START)                  # start value of the tuning
STAY_BIAS_S = R2.STAY_BIAS_S
ALL_KEYS = THETA_KEYS + NEW_KEYS + ("stay_bias",)
START = {**THETA_START, **NEW_ZERO, "stay_bias": STAY_BIAS_S}      # start of the tuning, with each key
WORLD_TAG = "world3"                                # the key world of a file of tuned constants
EPS = 1e-9
OLD_FIELDS = ("handed_at", "office_quote", "office_trip", "way_hours", "office_detour", "target_quote", "label",
              "carrier", "carried")

# residual after the sample, the exact hours of the value per hour, and the base of the planner (mbase, sbase).
PURE = {"t": 1.0, "d": 1.0, "u": 1.0, "p": 0.0, "q": 0.0, "level": 0.0, "fsave": 0.0, "crisk": 0.0,
        "stay_bias": 0.0, "pure": 1.0}
TINY = 1e-30                                        # floor of a value per hour before a log


def is_pure(theta: dict = None) -> bool:
    """True if the dictionary of constants is that of the pure greedy rule (key pure = 1)."""
    return bool(theta) and float(theta.get("pure", 0.0)) == 1.0


def pure_thetas(teams=None) -> dict:
    """The constants of the pure greedy rule for each team count. No file is read."""
    teams = W3.TEAM_COUNTS if teams is None else teams
    return {int(k): dict(PURE) for k in teams}


def complete_theta(theta: dict = None) -> dict:
    """A dictionary of constants with each missing key of a pure dictionary filled from PURE.

    A pure dictionary (pure = 1) gets each key of PURE, so a partial pure dictionary (for example {"pure": 1})
    never gets the old hand-picked values (stay bias 0.75, campaign flight saving). Each other dictionary is
    returned as a copy with no change."""
    theta = dict(theta or {})
    return {**PURE, **theta} if is_pure(theta) else theta


def split_theta(theta: dict = None) -> tuple:
    """Split a dictionary of constants. Returns (value constants, new constants, stay bias or None).

    The value constants are the six keys of the rule value. A missing key gets 0. The new constants are fsave
    and crisk. A missing key gets the old behavior. The key pure (0 or 1) is checked here and read by
    is_pure(). With pure = 1 each other constant must have its value in PURE, and each missing key gets its
    value in PURE (complete_theta). Any other key stops, also a hand-in or mode constant."""
    value, new, bias = dict(THETA_ZERO), dict(NEW_ZERO), None
    if theta and "pure" in theta:
        if float(theta["pure"]) not in (0.0, 1.0):
            raise SystemExit("STOP. the constant pure is 0 or 1")
        if is_pure(theta):
            bad = [key for key in theta if key != "pure" and theta[key] != PURE.get(key)]
            if bad:
                raise SystemExit(f"STOP. the pure greedy rule has no tuned constant. Keys {bad} differ from PURE")
            theta = complete_theta(theta)
    for key, v in (theta or {}).items():
        if key == "pure":
            continue
        if key == "stay_bias":
            bias = float(v)
        elif key in THETA_KEYS:
            value[key] = float(v)
        elif key == "fsave":
            new[key] = None if v is None else float(v)
        elif key == "crisk":
            new[key] = float(v)
        else:
            raise SystemExit(f"STOP. {key!r} is not a constant of the tuned rule of the third world. "
                             f"The constants are {list(ALL_KEYS)}")
    if new["crisk"] < 0.0 or not np.isfinite(new["crisk"]):
        raise SystemExit("STOP. the constant crisk must be 0 or more")
    if new["fsave"] is not None and not np.isfinite(new["fsave"]):
        raise SystemExit("STOP. the constant fsave must be a finite number of hours, or None")
    return value, new, bias


def check_campaign(env) -> None:
    """Stop if `env` is not a campaign of the third world (orders fix 9).

    A campaign with a hand-in state, an office method or a car field belongs to the second world. The
    reused functions of world2_rule test hasattr(env, "handed_at") and hasattr(env, "way_hours"). With this
    check they never take that branch."""
    bad = [name for name in OLD_FIELDS if hasattr(env, name)]
    if bad:
        raise SystemExit(f"STOP. the campaign has the attributes {bad} of the second world. "
                         "The third world has no hand-in, no office and no car")


def rule_quote(Q: dict, new: dict, min_saving, tol: float) -> dict:
    """The quote that the rule reads. A pure function of the quote of the campaign.

    Q            The quote of env.options().
    new          The constants fsave and crisk.
    min_saving   (B,) the flight threshold of the campaign. It is used if fsave is None.
    tol          The tie tolerance of the fleet (fleet.tol).
    With the old behavior (fsave None, crisk 0) the function returns Q itself. If not, it returns a copy with
    new arrays W, ground, std and best_flight, and the keys rule_fsave and rule_added. The key ok is that of Q."""
    fsave, crisk = new["fsave"], float(new["crisk"])
    if fsave is None and crisk == 0.0:
        return Q
    out = dict(Q)
    b = Q["W"].shape[0]
    if crisk > 0.0:
        if "risk" not in Q:
            raise SystemExit("STOP. the constant crisk needs the key risk in the quote of the campaign")
        risk = np.asarray(Q["risk"], dtype="float64")
        ground = np.asarray(Q["ground"], dtype="float64")
        add = np.where(np.isfinite(ground) & np.isfinite(risk), crisk * np.maximum(risk, 0.0), 0.0)
        out["W"] = Q["W"].copy()
        out["W"][:, 0] = Q["W"][:, 0] + add
        out["ground"] = ground + add
        out["rule_added"] = add
    ms = np.asarray(min_saving, dtype="float64") if fsave is None else np.full(b, float(fsave))
    out["best_flight"], out["std"] = heli.standard_transport(out, ms, tol)
    out["rule_fsave"] = ms.copy()
    return out


class RuleWorld(M3.World):
    """world3_model.World with the tuned rule of the third world.

    RuleWorld(theta) loads the map model. RuleWorld(theta, like=world) shares the model, the area and each
    cache of `world` (an object of world3_model.World). theta may hold the six value constants, fsave, crisk
    and stay_bias. The loop calls set_view before each observe."""

    def __init__(self, theta: dict = None, like=None, a: float = W3.A, b: float = W3.B, k: float = W3.K_UNSAFE):
        value, new, bias = split_theta(theta)
        super().__init__(value, like=like, a=a, b=b, k=k)
        self.new = new
        self.stay_bias = STAY_BIAS_S if bias is None else bias
        self.pure = is_pure(theta)
        self.raw_quote = None                               # the quote of the campaign of the last observe

    def set_theta(self, theta: dict) -> None:
        value, new, bias = split_theta(theta)
        super().set_theta(value)
        self.new = new
        self.pure = is_pure(theta)
        if bias is not None:
            self.stay_bias = bias

    def constants(self) -> dict:
        """Each constant of the rule of this object, with the stay bias (and pure = 1 for the pure rule)."""
        out = {**self.theta, **self.new, "stay_bias": self.stay_bias}
        return {**out, "pure": 1.0} if self.pure else out

    # ----- the pure greedy rule -----

    def residual_std(self, std: torch.Tensor) -> torch.Tensor:
        """A closed form of the model std of each ward after a sample survey of it, (B, N). See sample_gain().
        The rule does not use it (the diagnostic P1d of world3_test_pure showed a bias). The rule uses
        residual_of(), the map model itself. The brute force test P1c uses this form for its toy belief."""
        gain = sample_gain(self)["gain_t"]
        inv = 1.0 / std.clamp_min(1e-12) ** 2 + gain
        r = torch.where(torch.isinf(gain), torch.zeros_like(std), 1.0 / torch.sqrt(inv))
        return torch.where(std > 0.0, torch.minimum(r, std), torch.zeros_like(std))

    def _observe(self, env, mean, std, rev, units_rev) -> tuple:
        """The body of observe(). For the pure rule, the own term reads the expected DROP of the ward error
        (std minus the residual std after the sample, rule P4), and the function adds the base of the pure
        greedy rule (pure_parts). For each other rule it is world2_rule.World2._observe."""
        if not self.pure:
            return super()._observe(env, mean, std, rev, units_rev)
        unc = torch.as_tensor(~np.isfinite(env.done_at), device=std.device)
        r = residual_of(self, env, mean, std)
        drop = torch.where(unc, (std - r).clamp_min(0.0), std)
        obs, full = super()._observe(env, mean, drop, rev, units_rev)
        pure_parts(self, env, obs, full, std, r)
        return obs, full

    def old_quote(self) -> bool:
        """True if the rule reads the quote of the campaign with no change (fsave None and crisk 0)."""
        return self.new["fsave"] is None and self.new["crisk"] == 0.0

    def rule_quote(self, env, Q: dict) -> dict:
        """The quote of the rule for the campaign `env` (see the function rule_quote)."""
        return rule_quote(Q, self.new, env.min_saving, float(env.fleet.tol))

    def observe(self, env, mean, std, rev, units_rev) -> tuple:
        """The inputs of the policy with the value of the tuned rule. Returns (obs, full).

        full["Q"] is the quote of the rule. full["Q_world"] is the quote of the campaign. Both have the same
        permitted options. `rev` must be the known wards of the view of set_view."""
        check_campaign(env)
        Q = env.options()
        self.raw_quote = Q
        Q2 = self.rule_quote(env, Q)
        if Q2 is Q:
            obs, full = self._observe(env, mean, std, rev, units_rev)
        else:
            env._opt = Q2
            try:
                if env.options() is not Q2:
                    raise SystemExit("STOP. the campaign does not keep its quote in the attribute _opt. "
                                     "The constants fsave and crisk need this cache")
                obs, full = self._observe(env, mean, std, rev, units_rev)
            finally:
                env._opt = Q
        assert self._hand_now is None and self._slot_now is None, "a branch of the second world ran"
        full["Q_world"] = Q
        return obs, full


    def office(self, env, ctx: dict):
        raise SystemExit("STOP. the third world has no office decision (rule S6)")

    def mode(self, env, ctx: dict):
        raise SystemExit("STOP. the third world has no mode decision (rule T3)")


# ----------------------------------------------------------------------------------------------------------------------
# The pure greedy rule


@torch.no_grad()
def solo_std(world, y) -> np.ndarray:
    """The model std of each ward i when ward i is the only surveyed ward and its sample share is y[i]. (N,).

    The map model attends only to the surveyed wards. With one surveyed ward, the output at that ward depends only
    on its own token. So the function runs each ward as a sequence of one token, with the same layers as
    world3_model.World.belief(). The test compares it with belief() on single wards."""
    model = world.model
    n = world.n
    y = torch.as_tensor(np.asarray(y, dtype="float32"), device=world.device).reshape(n, 1, 1)
    one = torch.ones_like(y)
    token = torch.cat([world.x.unsqueeze(1), y, one, world.prec_known.reshape(n, 1, 1)], -1)
    h = model.embed(token)                                                   # (N, 1, d)
    for layer in model.layers:
        att = layer.attention
        d = h.shape[-1]
        v = att.qkv(h).view(n, 1, 3, att.heads, d // att.heads)[:, :, 2].reshape(n, 1, d)
        h = layer.norm1(h + att.out(v))                                      # the softmax over one key is 1
        h = layer.norm2(h + layer.ff(h))
    out = model.head(h)[:, 0]
    std = F.softplus(out[..., 1]) + tnp.T["sigma_min"]
    return torch.where(world.exact_ward, torch.zeros_like(std), std).cpu().numpy().astype("float64")


@torch.no_grad()
def after_std(world, y_in, known, mean) -> torch.Tensor:
    """The model std of each ward i after a sample survey of ward i, in the present state. (B, N) tensor.

    y_in (B, N) is the input of the map model (sample shares of the surveyed wards, 0 elsewhere), known (B, N) the
    surveyed wards and mean (B, N) the present estimate. The function runs two streams through the layers of the
    map model. Stream A is the present pass (world3_model.World.belief). In stream B each ward is a surveyed ward
    with the sample share = its present mean. A query of stream B attends to the surveyed wards of stream A and to
    its own key. So the output at ward i is the model with the surveyed wards plus ward i, with one simplification:
    the tokens of the other surveyed wards do not see ward i. The test (P1d) compares it with the exact pass.
    The value on a surveyed ward is not used."""
    model = world.model
    y, known, prec = world._tokens(y_in, known)
    mean = torch.as_tensor(mean, device=world.device).to(torch.float32)
    b, n = known.shape
    x = world.x.unsqueeze(0).expand(b, -1, -1)
    flag = known.to(torch.float32)
    h_a = model.embed(torch.cat([x, y.unsqueeze(-1), flag.unsqueeze(-1), prec.unsqueeze(-1)], -1))
    y_b = torch.where(known, y, mean.clamp(0.0, 1.0))
    h_b = model.embed(torch.cat([x, y_b.unsqueeze(-1), torch.ones_like(flag).unsqueeze(-1),
                                 world.prec_known.expand_as(y).unsqueeze(-1)], -1))
    count = known.sum(1)
    m = int(count.max()) if b else 0
    m = min(n, M3.CPU_STEP * ((m + M3.CPU_STEP - 1) // M3.CPU_STEP))
    if m > 0:
        order = torch.argsort(known.int(), dim=1, descending=True, stable=True)[:, :m]
        valid = (torch.arange(m, device=known.device)[None] < count[:, None])[:, None, None, :]
    for layer in model.layers:
        att = layer.attention
        d = h_a.shape[-1]
        heads, hd = att.heads, d // att.heads
        qkv_b = att.qkv(h_b).view(b, n, 3, heads, hd)
        q_b = qkv_b[:, :, 0].permute(0, 2, 1, 3)                                         # (B, heads, N, hd)
        k_b, v_b = qkv_b[:, :, 1].permute(0, 2, 1, 3), qkv_b[:, :, 2].permute(0, 2, 1, 3)
        s_self = (q_b * k_b).sum(-1, keepdim=True) / math.sqrt(hd)                      # (B, heads, N, 1)
        if m > 0:
            qkv_a = att.qkv(h_a).view(b, n, 3, heads, hd)
            q_a = qkv_a[:, :, 0].permute(0, 2, 1, 3)
            kv = qkv_a[:, :, 1:].gather(1, order[:, :, None, None, None].expand(-1, -1, 2, heads, hd))
            k_a, v_a = kv[:, :, 0].permute(0, 2, 1, 3), kv[:, :, 1].permute(0, 2, 1, 3)  # (B, heads, m, hd)
            s_a = ((q_a @ k_a.transpose(-1, -2)) / math.sqrt(hd)).masked_fill(~valid, float("-inf"))
            a_a = att.out((torch.nan_to_num(torch.softmax(s_a, dim=-1), nan=0.0) @ v_a).transpose(1, 2).reshape(b, n, d))
            s_bs = ((q_b @ k_a.transpose(-1, -2)) / math.sqrt(hd)).masked_fill(~valid, float("-inf"))
            w = torch.softmax(torch.cat([s_bs, s_self], -1), dim=-1)
            mix = w[..., :m] @ v_a + w[..., m:] * v_b
        else:
            a_a = att.out.bias.expand(b, n, d)
            mix = v_b
        a_b = att.out(mix.transpose(1, 2).reshape(b, n, d))
        h_a = layer.norm1(h_a + a_a)
        h_a = layer.norm2(h_a + layer.ff(h_a))
        h_b = layer.norm1(h_b + a_b)
        h_b = layer.norm2(h_b + layer.ff(h_b))
    std = F.softplus(model.head(h_b)[..., 1]) + tnp.T["sigma_min"]
    return torch.where(world.exact_ward[None].expand_as(std), torch.zeros_like(std), std)


def residual_of(world, env, mean, std) -> torch.Tensor:
    """The residual std of each ward after its survey, (B, N), never above the present std. The campaign object
    keeps the last result of each row with its set of surveyed wards, so the model runs only for a row whose set
    changed (a decision after a missed block keeps the set)."""
    view = world.view
    known = np.asarray(view["known"], dtype=bool)
    y_in = np.where(known, np.nan_to_num(np.asarray(view["y"], dtype="float64")), 0.0)
    old_k, old_r = getattr(env, "_pure_known", None), getattr(env, "_pure_r", None)
    if old_k is None or old_k.shape != known.shape:
        need = np.ones(env.b, dtype=bool)
        old_r = torch.zeros_like(std)
    else:
        need = (old_k != known).any(axis=1)
    if need.any():
        rows = np.nonzero(need)[0]
        idx = torch.as_tensor(rows, device=std.device)
        r_new = after_std(world, torch.as_tensor(y_in[rows], dtype=torch.float32, device=world.device),
                          torch.as_tensor(known[rows], device=world.device), mean[idx])
        old_r = old_r.clone()
        old_r[idx] = r_new.to(old_r.dtype)
        env._pure_known, env._pure_r = known.copy(), old_r
    r = env._pure_r
    return torch.where(std > 0.0, torch.minimum(r, std), torch.zeros_like(std))


_GAIN = {}


def sample_gain(world) -> dict:
    """The information that a sample survey adds to the estimate of each ward, from the map model itself.

    std0 (N,)  The model std at hour 0 (no surveyed ward).
    r0 (N,)    The model std of ward i when only ward i is surveyed, with the sample share = its hour 0 mean.
    gain (N,)  1 / r0^2 - 1 / std0^2 (0 if r0 >= std0, infinite for an exact survey).
    The residual std after a survey of ward i, with the present std s_i, is 1 / sqrt(1 / s_i^2 + gain_i)
    (a normal update with the fixed precision of the sample). The cache key is the map model object."""
    key = id(world.model)
    if key not in _GAIN:
        mean0, std0 = world.belief_np(np.zeros((1, world.n)), np.zeros((1, world.n), dtype=bool))
        mean0, std0 = mean0[0], std0[0]
        r0 = solo_std(world, mean0)
        with np.errstate(divide="ignore"):
            gain = np.where(r0 <= 0.0, np.inf, np.where(r0 < std0, 1.0 / np.maximum(r0, 1e-12) ** 2 - 1.0 / std0 ** 2, 0.0))
        _GAIN[key] = {"std0": std0, "mean0": mean0, "r0": r0, "gain": gain,
                      "gain_t": torch.as_tensor(gain, dtype=torch.float32, device=world.device)}
    return _GAIN[key]


def pure_value(c, drop, chg, uns, v, v_m, a, b, clock: float = W3.CLOCK) -> dict:
    """The expected drop of the score S from a survey that ends at hour c. Numpy, any shapes that broadcast.

    drop   The expected drop of the ward error, fac w (std - residual std), in houses.
    chg    The charge that the survey removes, c_u units, in houses.
    uns    k n s_hat (1 + v), the unsafe houses that the survey clears (rule P5).
    v, v_m The low income share of the ward and of its municipality.
    a, b   The weights of the deadline terms.
    Returns the dictionary of the parts mean, d130, d260, unsafe and the sum total."""
    c = np.asarray(c, dtype="float64")
    rem = (clock - c) / clock
    in1 = (c <= W3.DEADLINES[0] + EPS).astype("float64")
    in2 = (c <= W3.DEADLINES[1] + EPS).astype("float64")
    ev = drop * (1.0 + v) + chg * (1.0 + v_m)
    out = {"mean": (drop + chg) * rem, "d130": a * in1 * ev, "d260": b * in2 * ev,
           "unsafe": uns * (c <= clock + EPS)}
    out["total"] = out["mean"] + out["d130"] + out["d260"] + out["unsafe"]
    return out


def pure_parts(world, env, obs: dict, full: dict, std, r) -> None:
    """Add the parts and the base of the pure greedy rule to obs and full (in place).

    full["pure"]  The parts of pure_value for each ward (drop, chg, uns, v, v_m, a, b), the decision hour now
                  (B,), and rate (B, N): the value per hour with the standard transport of the rule quote, which is
                  the transport that ends the survey first (fsave 0). rate is 0 for a ward with no permitted option.
    full["vS"]    rate as a tensor. The ward step of the policy (planner.Policy.pointer) reads log(vS).
    obs["mbase"]  (B, M) log of the best rate of the wards of each municipality (0 with no permitted ward).
    obs["sbase"]  (B,) log(best rate in the present municipality) - log(best rate in another municipality).
    obs["pure"]   (B,) 1.
    The hours are exact: c - now, with c = arrival + survey hours (no cap)."""
    area, view = world.area, world.view
    unc = ~np.isfinite(env.done_at)
    std_np, r_np = std.cpu().numpy().astype("float64"), r.cpu().numpy().astype("float64")
    drop = world.fac * np.asarray(area.n_score, dtype="float64") * np.maximum(std_np - r_np, 0.0) * unc
    chg = float(area.unknown_cost) * R2.multi.ward_charge(area, unc, getattr(env, "iso_w", None))
    s_hat = np.clip(np.maximum(np.asarray(view["s_known"], dtype="float64"), R2.S_MIN), R2.S_MIN, R2.S_MAX)
    v = np.asarray(view["v"], dtype="float64")
    v_m = np.asarray(view["v_m"], dtype="float64")[..., area.muni_idx]
    k = np.asarray(world.k, dtype="float64")
    uns = k * np.asarray(area.n, dtype="float64") * s_hat * (1.0 + v) * unc
    a, b = np.asarray(world.a, dtype="float64"), np.asarray(world.b, dtype="float64")
    Q = full["Q"]
    now = np.where(np.isfinite(env.now), env.now, env.T).astype("float64")
    std_x = np.asarray(Q["std"]).astype("int64")
    w_std = np.take_along_axis(np.asarray(Q["W"], dtype="float64"), std_x[:, None, :], axis=1)[:, 0]
    feas = np.asarray(Q["ok"], dtype=bool).any(axis=1)
    c = np.where(feas, w_std + np.asarray(area.survey, dtype="float64")[None], env.T)
    hours = np.where(feas, c - now[:, None], 1.0)
    val = pure_value(c, drop, chg, uns, v, v_m, a, b, clock=float(env.T))["total"]
    rate = np.where(feas, val / hours, 0.0)
    full["pure"] = {"drop": drop, "chg": chg, "uns": uns, "v": v, "v_m": v_m, "a": a, "b": b, "now": now,
                    "rate": rate, "c_std": c, "feas": feas, "residual": r_np}
    dev = world.device
    t = lambda z: torch.as_tensor(np.ascontiguousarray(z), dtype=torch.float32, device=dev)
    full["vS"] = t(rate)
    pad, pm = world.pad.cpu().numpy(), world.pmask.cpu().numpy()
    best = np.where(pm[None] & feas[:, pad], rate[:, pad], 0.0).max(axis=-1)                   # (B, M)
    has = (pm[None] & feas[:, pad]).any(axis=-1)
    mbase = np.where(has, np.log(np.maximum(best, TINY)), 0.0)
    cur = obs["tmuni"].cpu().numpy()[np.arange(env.b), obs["team"].cpu().numpy()]
    cur0 = np.maximum(cur, 0)
    stay_v = np.where(cur >= 0, best[np.arange(env.b), cur0], 0.0)
    other = best.copy()
    other[np.arange(env.b), cur0] = np.where(cur >= 0, 0.0, other[np.arange(env.b), cur0])
    alt_v = other.max(axis=-1)
    sbase = np.log(np.maximum(stay_v, TINY)) - np.log(np.maximum(alt_v, TINY))
    obs["mbase"], obs["sbase"] = t(mbase), t(sbase)
    obs["pure"] = torch.ones(env.b, dtype=torch.float32, device=dev)
    full["pure"].update({"best": best, "stay_v": stay_v, "alt_v": alt_v, "cur": cur.astype("int64")})


def flat_choice(world, full: dict) -> tuple:
    """The flat argmax of the pure greedy rule over each permitted (ward, transport) of the quote of the campaign.

    For each pair the survey ends at c = arrival + survey hours, and the value per hour is
    pure_value(c) / (c - now). An exact tie (float64) is broken in the order of the hierarchy of the planner
    (planner.Policy.act): first a ward of the present municipality of the team (stay wins a tie), then the
    lowest municipality index, then the lowest ward index (the slots of world.pad are in ward order). For the
    chosen ward, the standard transport of the rule quote wins a tie of transports, then the lowest transport.
    Returns (ward (B,), transport (B,), rate (B, X, N) with -inf where not permitted)."""
    pp = full["pure"]
    Q = full.get("Q_world", full["Q"])
    ok = np.asarray(Q["ok"], dtype=bool)
    b, X, n = ok.shape
    c = np.asarray(Q["W"], dtype="float64") + np.asarray(world.area.survey, dtype="float64")[None, None]
    ex = lambda z: np.asarray(z, dtype="float64")[:, None, :] if np.ndim(z) == 2 else np.asarray(z, dtype="float64")
    col = lambda z: np.asarray(z, dtype="float64").reshape(-1, 1, 1) if np.size(z) > 1 else float(np.asarray(z))
    with np.errstate(invalid="ignore"):
        val = pure_value(c, ex(pp["drop"]), ex(pp["chg"]), ex(pp["uns"]), ex(pp["v"]), ex(pp["v_m"]),
                         col(pp["a"]), col(pp["b"]))["total"]
        rate = np.where(ok, val / (c - pp["now"][:, None, None]), -np.inf)
    cur = np.asarray(pp.get("cur", np.full(b, -1)), dtype="int64").reshape(-1)
    ward, x = tie_choice(rate, world.area.muni_idx, cur, full["Q"]["std"])
    return ward, x, rate


def tie_choice(rate, muni_idx, cur, std) -> tuple:
    """The argmax of a rate array (B, X, N) with the tie order of the hierarchy of the planner.

    rate     (B, X, N) the value per hour, -inf where not permitted.
    muni_idx (N,) the municipality of each ward.
    cur      (B,) the present municipality of the deciding team, -1 if the team is in no municipality.
    std      (B, N) the standard transport of each ward (the rule quote).
    Among the wards at the largest rate, a ward of the present municipality comes first, then the lowest
    municipality index, then the lowest ward index. For the chosen ward, the standard transport comes first if
    it is at the largest rate, then the lowest transport. A row with no permitted pair gets ward 0, transport 0.
    Returns (ward (B,), transport (B,)), int64."""
    rate = np.asarray(rate, dtype="float64")
    b, _, n = rate.shape
    r = np.arange(b)
    w_rate = rate.max(axis=1)                                                   # (B, N) best rate of each ward
    top = w_rate.max(axis=1)                                                    # (B,)
    cand = np.isfinite(w_rate) & (w_rate == top[:, None])
    muni = np.asarray(muni_idx, dtype="int64")
    cur = np.asarray(cur, dtype="int64").reshape(-1)
    group = np.where(muni[None] == cur[:, None], -1, muni[None])               # the present municipality first
    key = (group + 1) * n + np.arange(n)[None]                                  # then municipality, then ward index
    ward = np.where(cand, key, np.iinfo("int64").max).argmin(axis=1)
    ward = np.where(np.isfinite(top), ward, 0)
    cx = rate[r, :, ward]                                                       # (B, X)
    std_x = np.asarray(std).astype("int64")[r, ward]
    on_std = np.isfinite(cx[r, std_x]) & (cx[r, std_x] == cx.max(axis=1))
    x = np.where(on_std, std_x, cx.argmax(axis=1))
    x = np.where(np.isfinite(top), x, 0)
    return ward.astype("int64"), x.astype("int64")


class PureRule:
    """The pure greedy rule as a policy for world3_loop.run. It needs a RuleWorld (or PlannerWorld) with the
    constants PURE. act() takes the flat argmax of the value per hour over each permitted (ward, transport).
    It has no network and no hand-picked number."""

    transport = "learned"

    def act(self, world, obs: dict, full: dict, greedy: bool = True) -> dict:
        if "pure" not in full:
            raise SystemExit("STOP. the pure greedy rule needs a world object with the constants PURE")
        ward, x, rate = flat_choice(world, full)
        dev = world.device
        return {"ward": torch.as_tensor(ward, device=dev), "transport": torch.as_tensor(x, device=dev),
                "rate": rate}

    def eval(self):
        return self

    def to(self, *_args, **_kw):
        return self


def make_policy(world, stay_bias: float = None):
    """The policy of the rule of `world`. For the pure greedy rule (world.pure) it is PureRule().

    For each other rule it is the untrained Policy() of study 1 on the device of the world, with the stay bias of
    the rule. None gives the stay bias of the world object. The transport part is "learned", so each permitted
    transport is a choice, and the untrained policy takes the standard transport of the quote of the rule."""
    if getattr(world, "pure", False) and stay_bias is None:
        return PureRule()
    policy = P.Policy("learned").to(world.device)
    policy.eval()
    bias = getattr(world, "stay_bias", STAY_BIAS_S) if stay_bias is None else stay_bias
    with torch.no_grad():
        policy.prior["stay_bias"].fill_(float(bias))
    return policy


# ----------------------------------------------------------------------------------------------------------------------
# Files of tuned constants


def theta_file(teams: int, folder: Path = None) -> Path:
    """The file of the tuned constants for one team count."""
    folder = W3.ROOT / W3.load_method()["tuned_rule"]["folder"] if folder is None else Path(folder)
    return folder / f"tuned_theta_K{int(teams)}.json"


def save_theta(teams: int, theta: dict, folder: Path = None, **extra) -> Path:
    """Write the constants of the tuned rule for one team count. theta holds each key of ALL_KEYS.

    The file has the keys world ("world3"), teams, theta (the value constants, fsave and crisk) and stay_bias."""
    value, new, bias = split_theta(theta)
    if bias is None:
        raise SystemExit("STOP. a file of tuned constants needs the stay bias")
    path = theta_file(teams, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"world": WORLD_TAG, "teams": int(teams), "theta": {**value, **new}, "stay_bias": bias, **extra}
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


def load_theta(teams: int, folder: Path = None) -> dict:
    """The constants of a file of save_theta, as one dictionary with each key of ALL_KEYS."""
    path = theta_file(teams, folder)
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("world") != WORLD_TAG or int(d.get("teams", -1)) != int(teams):
        raise SystemExit(f"STOP. {path} is not a tuning of the third world for {teams} teams")
    value, new, _ = split_theta(d["theta"])
    return {**value, **new, "stay_bias": float(d["stay_bias"])}


def load_thetas(teams=None, folder: Path = None, if_absent: str = None, log=print) -> dict:
    """The constants of the tuned rule for each team count. Returns {team count: dictionary}.

    if_absent "stop" stops if a file is absent. "start" then uses the start value of the tuning (tests and
    smoke runs only). The default is the key tuned_rule.if_absent of methods/planner_w3.yaml."""
    m = W3.load_method()["tuned_rule"]
    teams = [int(k) for k in (m["teams"] if teams is None else teams)]
    if_absent = m["if_absent"] if if_absent is None else if_absent
    if if_absent not in ("stop", "start"):
        raise SystemExit(f"STOP. if_absent is 'stop' or 'start', not {if_absent!r}")
    out = {}
    for k in teams:
        path = theta_file(k, folder)
        if path.exists():
            out[k] = load_theta(k, folder)
        elif if_absent == "start":
            out[k] = dict(START)
            log(f"{path} is absent. The rule uses the start value of the tuning for {k} teams")
        else:
            raise SystemExit(f"STOP. {path} is absent. Tune the rule of the third world for {k} teams first")
    return out
