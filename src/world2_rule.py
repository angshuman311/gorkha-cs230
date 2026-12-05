"""Greedy rule helpers."""

import numpy as np
import torch

import multi
import world2_setup as W2

P = W2.planner()

THETA_KEYS = ("t", "d", "u", "p", "q", "level")
THETA_ZERO = {"t": 0.0, "d": 0.0, "u": 0.0, "p": 0.0, "q": 0.0, "level": 0.0}        # rule S
THETA_START = {"t": 1.0, "d": 1.0, "u": 1.0, "p": 1.0, "q": 0.0, "level": 0.0}       # start value of the tuning
STAY_BIAS_S = float(P.PL["stay_bias"])        # the stay bias of rule S (methods/planner_v6.yaml)
TAU = 0.108 * 20000.0                         # prior weight of the level correction, in unsafe houses
S_MIN, S_MAX = 0.01, 0.99                     # range of the unsafe share (rules, section 9)
HANDIN_KEYS = ("hn", "hdead", "hmark", "hdet", "hway")
HANDIN_ZERO = {"hn": 1.0, "hdead": 0.0, "hmark": 0.0, "hdet": 0.0, "hway": 0.0}       # the plain protocol of rule S
HANDIN_START = {"hn": 3.0, "hdead": 1.0, "hmark": 0.0, "hdet": 0.0, "hway": 0.0}      # start value of the tuning
# The mode rule of the surprise world (final plan, part 4). Two constants in hours.
#     cfoot   Added hours for a mode that ends away from a car (the worth of a car at the place of the team).
#             with a car are K (own car), F (finish on foot, the car stays parked) and N (new car after a wait).
#             The slots of a team with no car are W (walk) and C (walk to a car road, wait, drive). The mark
#             "on foot" is 1 for F and W.
#     crisk   Added hours for each unit of block chance on the sections that the route drives and that no team saw.
MODE_KEYS = ("cfoot", "crisk")
MODE_ZERO = {"cfoot": 0.0, "crisk": 0.0}                                                # the lowest expected hours
MODE_START = {"cfoot": 2.0, "crisk": 0.0}                                               # start value of the tuning
EPS = 1e-9


def clean_mode(theta: dict = None) -> dict:
    """A complete dictionary of the two constants of the mode rule. A missing key gets the value 0."""
    out = dict(MODE_ZERO)
    for key in MODE_KEYS:
        if theta and key in theta:
            out[key] = float(theta[key])
    if out["cfoot"] < 0.0 or out["crisk"] < 0.0:
        raise SystemExit("STOP. the constants cfoot and crisk must be 0 or more")
    return out


def pick_mode(cost, ok, car) -> np.ndarray:
    """The mode slot with the lowest cost among the permitted slots. The slot axis is axis 1 (3 slots).

    cost and ok have the shape (B, 3) or (B, 3, N). car (B,) is true if the slots are those of a team with a car
    (K, F, N. Before rule R75 the names were K, XW, XC). Then equal costs give K, then N, then F. False gives the
    slots of a team with no car (W, C), and equal costs give C, then W. Two costs are equal if they differ by 1e-9 or less. A row with no permitted
    slot gives slot 0. Returns int64 of the shape (B,) or (B, N)."""
    ok = np.asarray(ok, dtype=bool)
    cost = np.where(ok, np.asarray(cost, dtype="float64"), np.inf)
    low = cost.min(axis=1)
    cand = ok & (cost <= np.expand_dims(low, 1) + EPS)
    car = np.asarray(car, dtype=bool).reshape((-1,) + (1,) * (cost.ndim - 2))
    in_car = np.where(cand[:, 0], 0, np.where(cand[:, 2], 2, 1))
    on_foot = np.where(cand[:, 1], 1, 0)
    return np.where(cand.any(axis=1), np.where(car, in_car, on_foot), 0).astype("int64")


def mode_choice(modec: dict, hours, ok, foot, risk, car) -> np.ndarray:
    """The mode rule of the tuned rule. cost = expected hours + cfoot x [the mode ends away from a car] + crisk x (sum of
    the block chance of the sections that the route drives and that no team saw). The rule takes the permitted
    slot with the lowest cost (pick_mode). With both constants at 0 it is the lowest expected hours."""
    c = clean_mode(modec)
    with np.errstate(invalid="ignore"):
        cost = (np.asarray(hours, dtype="float64") + c["cfoot"] * np.asarray(foot, dtype="float64")
                + c["crisk"] * np.asarray(risk, dtype="float64"))
    return pick_mode(cost, ok, car)


def clean_theta(theta: dict = None) -> dict:
    """A complete dictionary of the six constants of the rule value. Missing keys get the value 0."""
    out = dict(THETA_ZERO)
    for key, value in (theta or {}).items():
        if key == "stay_bias" or key in HANDIN_KEYS or key in MODE_KEYS:
            continue                           # the stay bias belongs to the policy. clean_hand reads the hand-in keys
        if key not in out:
            raise SystemExit(f"STOP. {key!r} is not a constant of the tuned rule")
        out[key] = float(value)
    return out


def clean_hand(theta: dict = None) -> dict:
    """A complete dictionary of the five constants of the hand-in decision. A missing key gets the value of the
    plain protocol (a hand-in after each ward, no guard, no detour weight)."""
    out = dict(HANDIN_ZERO)
    for key in HANDIN_KEYS:
        if theta and key in theta:
            out[key] = float(theta[key])
    if out["hn"] < 1.0 or out["hdet"] < 0.0 or out["hway"] < 0.0:
        raise SystemExit("STOP. the constant hn must be 1 or more, and hdet and hway must be 0 or more")
    return out


def handin_choice(hand: dict, now, carry, arrival, after, deadlines=W2.DEADLINES, mark_hours: float = W2.MARK,
                  clock: float = W2.CLOCK, way=None, late=None) -> dict:
    """The hand-in decision of the tuned rule for the deciding team of each campaign. Arrays of shape (B,).

    now      The hour of the decision.
    carry    The count of results that the team carries.
    arrival  The hour of a hand-in if the team goes to the nearest office now.
    after    The hour of a hand-in if the team takes its next ward first and then goes to the nearest office of
             that ward. Infinite if that trip has no ground path.
    way      Optional. The hours that the trip through the nearest office adds to the ground trip to the next ward.
    late     Optional bool array. True if the result of the next ward cannot arrive at an office by the last hour.
    Returns a dictionary of bool arrays. count (the team carries hn results or more), dead (deadline guard),
    mark (mark guard), way (office on the way), late and go (the team goes to the office now). go needs one
    carried result or more."""
    h = clean_hand(hand)
    now, carry = np.asarray(now, dtype="float64"), np.asarray(carry)
    arrival, after = np.asarray(arrival, dtype="float64"), np.asarray(after, dtype="float64")
    count = carry >= h["hn"] - EPS
    dead = np.zeros(count.shape, dtype=bool)
    if h["hdead"] > 0.5:
        for d in deadlines:
            dead |= (arrival <= d + EPS) & (after > d + EPS)
    mark = np.zeros(count.shape, dtype=bool)
    if h["hmark"] > 0.5:
        with np.errstate(invalid="ignore"):
            m = mark_hours * (np.floor((now + EPS) / mark_hours) + 1.0)
            mark = (m < clock - EPS) & (arrival <= m + EPS) & (after > m + EPS)
    on_way = np.zeros(count.shape, dtype=bool)
    if h["hway"] > 0.0 and way is not None:
        way = np.asarray(way, dtype="float64")
        on_way = np.isfinite(way) & (way <= h["hway"] + EPS)
    late = np.zeros(count.shape, dtype=bool) if late is None else np.asarray(late, dtype=bool)
    return {"count": count, "dead": dead, "mark": mark, "way": on_way, "late": late,
            "go": (carry >= 1) & (count | dead | mark | on_way | late)}


def office_detour(env, transport=None, slot=None) -> np.ndarray:
    """The ground hours from each ward to its nearest office, shape (B, N). The cost table of a campaign is fixed,
    so the campaign keeps the array. A copy of one campaign for the search reads the row of its origin.

    Full world (src/world2_full.py). The cost table of that campaign is a mixed table, so this function does not
    read it. The campaign gives the hours with the car bit that the deciding team has on arrival at each ward.
    `transport` (B,) is the transport of the trip to the ward. None gives the standard transport of each ward.
    Surprise world. `slot` (B, N) is the mode slot of the ground trip to each ward. It gives the label of the
    team on arrival. None gives the mode with the lowest expected hours."""
    full = getattr(env, "office_detour", None)
    if full is not None:
        return full(transport) if slot is None else full(transport, slot)
    d = getattr(env, "_hi_detour", None)
    if d is not None and d.shape[0] == env.b:
        return d
    if d is not None and d.shape[0] == 1:
        d = np.broadcast_to(d, (env.b, d.shape[1]))
    else:
        d = np.stack([np.asarray(env.cost[i][: env.n_w][:, env.office_of]).min(axis=1) for i in range(env.b)])
    env._hi_detour = d
    return d


def rule_terms(theta: dict, c, mean, std, unc, known, w, n, v, v_ward_m, s_known, s_seen, has_report, r, p, mark,
               fac: float, shift: float, chg=None, a: float = W2.A, b: float = W2.B, k: float = W2.K_UNSAFE,
               T: float = W2.T_PHONE, lam: float = W2.LAMBDA, clock: float = W2.CLOCK, f0: float = 2.0,
               c_hand=None) -> dict:
    """The terms of the tuned rule value as numpy arrays. The function reads no hidden data.

    Arrays of shape (B, N). c is the end hour of a survey with the standard transport (finite, 280 for a ward that
    is not feasible). mean and std are the estimate of the map model. unc marks a ward with no claim. known marks a
    ward that is known at the mark. s_seen is the surveyed unsafe share on known wards. has_report and r are the
    phone reports of the view. chg is the charge that a survey removes, in houses (optional).
    Arrays of shape (N,). w is the score weight, n the houses, v the low income share, v_ward_m the low income
    share of the municipality of the ward, s_known the known unsafe estimate, p the phone share.
    mark has the shape (B,). fac is the factor of rule S on std. shift is 0.4307.
    c_hand (B, N), optional, is the earliest hand-in hour of a ward. With it, lam reads c_hand in place of c.

    Returns a dictionary with lam_w, lam_m, e, own, ph, sil, own2, rho, s_hat, uns, total and std2 (and G if chg is
    given). total = lam_w own2 + theta_u uns. std2 = total / (fac w) is the std that gives the parent this value."""
    th = clean_theta(theta)
    c = np.asarray(c, dtype="float64")
    mean, std = np.asarray(mean, dtype="float64"), np.asarray(std, dtype="float64")
    unc, known, has = np.asarray(unc, dtype=bool), np.asarray(known, dtype=bool), np.asarray(has_report, dtype=bool)
    mark = np.asarray(mark, dtype="float64").reshape(-1, 1)
    assert np.isfinite(c).all() and (c >= -1e-9).all() and (c <= clock + 1e-9).all(), "c must be in 0 to 280 hours"
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    c = np.clip(c, 0.0, clock)
    if c_hand is not None:
        c = np.clip(np.asarray(c_hand, dtype="float64"), c, clock)        # the hand-in is never before the survey end
    # 1. Deadlines and the low income factor.
    time_part = ((clock - c) / clock) ** th["t"]
    deadline = a * (c <= W2.DEADLINES[0] + 1e-9) + b * (c <= W2.DEADLINES[1] + 1e-9)
    lam_w = time_part + th["d"] * (1.0 + v) * deadline
    lam_m = time_part + th["d"] * (1.0 + v_ward_m) * deadline
    # 2. Own term of rule S, and the two phone terms.
    e = np.clip(mean + shift * std, 0.0, 1.0)
    own = fac * w * std * unc
    y_hat = np.clip((np.where(has, r, 0.0) - lam) / (1.0 - lam), 0.0, 1.0)
    ph = w * (f0 * np.maximum(y_hat - e, 0.0) + np.maximum(e - y_hat, 0.0)) * has
    q = np.exp(-p * mean * (mark - W2.QUAKE_HOUR) / T)
    sil = w * mean * (1.0 - q) * ~has
    own2 = own + (th["p"] * ph + th["q"] * sil) * unc
    # 3. Unsafe term, with the level correction from the surveyed wards if the switch is on.
    if th["level"] > 0.5:
        seen = np.where(known, s_seen, 0.0)
        rho = ((n * seen).sum(axis=1) + TAU) / ((n * s_known * known).sum(axis=1) + TAU)
    else:
        rho = np.ones(len(c))
    s_hat = np.clip(rho[:, None] * np.maximum(s_known, S_MIN), S_MIN, S_MAX)
    uns = k * n * s_hat * (1.0 + v) * unc
    total = lam_w * own2 + th["u"] * uns
    out = {"lam_w": lam_w, "lam_m": lam_m, "e": e, "own": own, "ph": ph, "sil": sil, "own2": own2, "rho": rho,
           "s_hat": s_hat, "uns": uns, "total": total, "std2": total / (fac * w)}
    if chg is not None:
        out["G"] = total + lam_m * np.asarray(chg, dtype="float64")
    for name in ("lam_w", "lam_m", "own2", "uns", "std2"):
        assert np.isfinite(out[name]).all(), f"the term {name} of the tuned rule is not finite"
    return out


class World2(P.World):
    """P.World with the tuned rule value. With each constant at 0 its decisions are those of rule S.

    World2(theta) loads the map model. World2(theta, like=world) makes a second object that shares the model, the
    area and each cache of `world`. The search uses such a second object for its rollouts, so that the view of the
    main campaign stays in the first object. The campaign loop calls set_view before each observe."""

    def __init__(self, theta: dict = None, like=None, a: float = W2.A, b: float = W2.B, k: float = W2.K_UNSAFE):
        if like is None:
            super().__init__()
        else:
            self.__dict__.update(like.__dict__)            # shared model, area, static tensors and caches
        self.theta = clean_theta(theta)
        self.hand = clean_hand(theta)
        self.modec = clean_mode(theta)
        self.a, self.b, self.k = float(a), float(b), float(k)
        self.view, self.view_mark = None, None
        self.force_terms = False                           # a test sets this to use the term path with theta = 0
        self.keep_terms = False                            # a test sets this to keep the terms of the last decision
        self.last_terms = None
        self.last_choice = None                            # the last hand-in decision (tests)
        self._lam_m = None
        self._slot_now = None                              # surprise world. The mode slot of the rule for each ward
        self._hand_now = None                              # option --inputs2. (hand-in hour of each ward, late) of the last observe

    def set_theta(self, theta: dict) -> None:
        self.theta = clean_theta(theta)
        self.hand = clean_hand(theta)
        self.modec = clean_mode(theta)

    def mode(self, env, ctx: dict) -> np.ndarray:
        """The mode rule of the tuned rule for world2_loop.run (surprise world). Returns the mode slot (B,) of the
        deciding team for its target. ctx["tq"] is the quote of the campaign for the target (target_quote).
        It has the expected hours, the permitted slots, the slots that end on foot and the block chance sums.
        For a flight the slots are W and C from the landing point. The rule reads no hidden value."""
        tq = ctx["tq"]
        return mode_choice(self.modec, tq["hours"], tq["ok"], tq["foot"], tq["risk"], tq["car"])

    def mode_is_lowest(self) -> bool:
        return self.modec["cfoot"] == 0.0 and self.modec["crisk"] == 0.0

    def rule_quote(self, env, Q: dict) -> dict:
        """Surprise world. The quote that the rule value reads. The campaign quotes the ground trip to each ward
        with the mode of the lowest expected hours. The rule value must read the hours of the mode that the mode
        rule selects for that ward. This function returns a copy of Q with those hours in the ground row of W and
        in ground. The permitted options, the flights and the standard transport do not change. With both mode
        constants at 0, or for a campaign of another world, it returns Q."""
        self._slot_now = None
        if "mode_hours" not in Q or self.mode_is_lowest():
            return Q
        slot = mode_choice(self.modec, Q["mode_hours"], Q["mode_ok"], Q["mode_foot"], Q["mode_risk"], Q["label"] == 1)
        hours = np.take_along_axis(np.asarray(Q["mode_hours"], dtype="float64"), slot[:, None, :], axis=1)[:, 0]
        okg = Q["ok"][:, 0] & np.isfinite(hours)
        out = dict(Q)
        out["W"] = Q["W"].copy()
        out["W"][:, 0] = np.where(okg, Q["now"][:, None] + hours, Q["W"][:, 0])
        out["ground"] = np.where(okg, hours, Q["ground"])
        out["rule_slot"] = slot
        self._slot_now = slot
        return out

    def office(self, env, ctx: dict) -> np.ndarray:
        """The office rule of the tuned rule for world2_loop.run. True sends the deciding team to the nearest office.

        The next ward is the ward of the policy with its transport. With hn = 1 and no guard this is the plain
        protocol of rule S (world2_handin.each_ward)."""
        rows = np.arange(env.b)
        ward = np.asarray(ctx["ward"]).astype("int64")
        Q = ctx["full"]["Q"]
        tr = np.clip(np.asarray(ctx["transport"]).astype("int64"), 0, Q["W"].shape[1] - 1)
        after = Q["W"][rows, tr, ward] + self.area.survey[ward] + office_detour(env, tr, Q.get("rule_slot"))[rows, ward]
        after = np.where(np.isfinite(after), after, np.inf)
        # Office on the way. The hours that the office adds to the ground trip from the place of the team to the ward.
        place = env.pos[rows, env.team]
        with np.errstate(invalid="ignore"):
            if hasattr(env, "way_hours"):                  # the full world. The hours follow the car bit of the team
                way = env.way_hours(np.asarray(ctx["office"]), ward)
            else:
                way = (np.asarray(ctx["hours"]) + env.cost[rows, np.asarray(ctx["office"]), ward]
                       - env.cost[rows, place, ward])
        way = np.where(np.isfinite(way), way, np.inf)
        # The result of the next ward cannot count. Not for rule S, which has the plain protocol.
        late = np.isfinite(after) & (after > env.T + EPS) & (not self.is_rule_s())
        # Surprise world. The loop gives the arrival of the mode slot with the lowest expected hours. The mode
        # rule can take a slower slot (cfoot, crisk). The deadline guard and the mark guard must read the
        # arrival of the slot that the mode rule takes for the office trip (final plan, part 4).
        arrival = np.asarray(ctx["arrival"], dtype="float64")
        if "hours_m" in ctx and not self.mode_is_lowest():
            tqo = env.target_quote(ward, tr, np.ones(env.b, dtype=bool))
            s = mode_choice(self.modec, tqo["hours"], tqo["ok"], tqo["foot"], tqo["risk"], tqo["car"])
            arrival = np.where(tqo["ok"][rows, s], tqo["arrival"][rows, s], arrival)
        choice = handin_choice(self.hand, env.now, ctx["carry"], arrival, after, clock=env.T, way=way, late=late)
        self.last_choice = dict(choice, after=after, way_hours=way, arrival_rule=arrival)
        return choice["go"]

    def set_view(self, view, mark=None) -> None:
        """Store the view of the last mark (world2_data.Info.view) for the next call of observe."""
        self.view, self.view_mark = view, mark

    def is_rule_s(self) -> bool:
        return all(self.theta[key] == 0.0 for key in THETA_KEYS)

    def charge(self, env, unclaimed_np: np.ndarray) -> torch.Tensor:
        """The charge units of the parent, times lam(c, v_m) of the ward while observe runs."""
        c = super().charge(env, unclaimed_np)
        return c if self._lam_m is None else c * self._lam_m

    def observe(self, env, mean, std, rev, units_rev) -> tuple:
        """The inputs of the policy with the tuned value in place of the value of rule S. Returns (obs, full).

        Surprise world. While the inputs are made, the campaign gives the quote of rule_quote(), so each part of
        the rule value reads the hours of the mode that the mode rule selects for each ward. full["Q"] is that
        quote. The campaign keeps its own quote for the booking."""
        Q = env.options()
        Q2 = self.rule_quote(env, Q)
        if Q2 is Q:
            return self._observe(env, mean, std, rev, units_rev)
        env._opt = Q2
        try:
            return self._observe(env, mean, std, rev, units_rev)
        finally:
            env._opt = Q

    def _observe(self, env, mean, std, rev, units_rev) -> tuple:
        """The body of observe().

        `rev` must be the known wards of the view. The function reads the quote of env.options(), which the parent
        reads too (cached in src/multi.py, lines 351 to 362). It does not read env.y."""
        has_hand = hasattr(env, "handed_at")
        hdet = self.hand["hdet"] if has_hand else 0.0
        self._hand_now = None
        if self.is_rule_s() and not self.force_terms and hdet == 0.0:
            self._lam_m = None
            return super().observe(env, mean, std, rev, units_rev)
        view, area = self.view, self.area
        assert view is not None, "World2.observe needs the view of the last mark (set_view)"
        known = np.asarray(view["known"], dtype=bool)
        assert known.shape == (env.b, self.n) and (known == rev.cpu().numpy()).all(), "the view is not that of `rev`"
        Q = env.options()
        std_x = np.asarray(Q["std"]).astype("int64")
        w_std = np.take_along_axis(Q["W"], std_x[:, None, :], axis=1)[:, 0]              # (B, N) arrival hour
        feas = Q["ok"].any(axis=1) & np.isfinite(w_std)
        c = np.where(feas, np.clip(np.where(feas, w_std, 0.0) + area.survey[None], 0.0, env.T), env.T)
        unc = ~np.isfinite(env.done_at)
        chg = float(area.unknown_cost) * multi.ward_charge(area, unc, getattr(env, "iso_w", None))
        det = fin = c_hand = late = None
        if has_hand:
            det = office_detour(env, None, self._slot_now)
            fin = np.isfinite(det)                          # a ward with a ground path to an office
            det = np.where(fin, det, 0.0)
            if not self.is_rule_s():
                # The score reads the hand-in hour. The earliest hand-in hour of a ward is c plus the office trip.
                c_hand = np.where(fin, np.minimum(c + det, env.T), c)
                late = fin & feas & (c + det > env.T + EPS)
            # Option --inputs2 of the planner. The hand-in hour of each ward with no limit at the last hour.
            # No line of the rule reads this value.
            self._hand_now = (np.where(fin & feas, c + det, np.inf), late)
        terms = rule_terms(self.theta, c, mean.cpu().numpy(), std.cpu().numpy(), unc, known, area.n_score, area.n,
                           view["v"], view["v_m"][area.muni_idx], view["s_known"], view["s"], view["has_report"],
                           view["r"], view["p"], view["mark"], self.fac, self.shift, chg=chg, a=self.a, b=self.b,
                           k=self.k, clock=env.T, f0=multi.F0, c_hand=c_hand)
        if late is not None and late.any():
            # The result of such a ward cannot arrive at an office by the last hour. The ward has no value.
            keep = np.where(late & env.live[:, None], 0.0, 1.0)
            terms["late"], terms["std2"], terms["lam_m"] = late, terms["std2"] * keep, terms["lam_m"] * keep
        if hdet > 0.0:
            # The hours of a ward get a part of the trip from the ward to its nearest office. The part grows with
            # the load of the team, so that the last ward of a load is near an office.
            load = np.minimum(1.0, (env.carry_mask().sum(axis=1) + 1.0) / self.hand["hn"])
            hours = np.maximum(c - env.now[:, None], 1e-6)
            f = hours / (hours + hdet * load[:, None] * det)
            f = np.where(env.live[:, None] & fin & np.isfinite(f), f, 1.0)
            terms["factor"], terms["std2"], terms["lam_m"] = f, terms["std2"] * f, terms["lam_m"] * f
        std2 = torch.as_tensor(terms["std2"], dtype=std.dtype, device=std.device)
        std2 = torch.where(torch.as_tensor(unc, device=std.device), std2, std)
        lam_m = torch.as_tensor(terms["lam_m"], dtype=torch.float32, device=self.device)
        assert torch.isfinite(std2).all() and torch.isfinite(lam_m).all()
        if self.keep_terms:
            terms["c"], terms["feas"], terms["chg"] = c, feas, chg
            self.last_terms = terms
        self._lam_m = lam_m
        try:
            return super().observe(env, mean, std2, rev, units_rev)
        finally:
            self._lam_m = None


def make_policy(world, stay_bias: float = None):
    """The untrained Policy() of study 1 on the device of the world. `stay_bias` replaces the stay bias of rule S."""
    policy = P.Policy().to(world.device)
    policy.eval()
    set_stay_bias(policy, STAY_BIAS_S if stay_bias is None else stay_bias)
    return policy


def set_stay_bias(policy, stay_bias: float) -> None:
    """Set the stay bias of the policy (the constant p["stay_bias"] of src/planner.py, line 897)."""
    with torch.no_grad():
        policy.prior["stay_bias"].fill_(float(stay_bias))
