"""The score S, its four terms, and the reward of each survey."""

import numpy as np
import torch

import world3_setup as W3
from world2_score import ward_error, ward_units          # both read the area only. No world, no hand-in branch

EPS = 1e-9
CLOCK = W3.CLOCK
D1, D2 = W3.DEADLINES[0], W3.DEADLINES[1]


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers


def _np64(z) -> np.ndarray:
    return z.detach().cpu().numpy().astype("float64") if torch.is_tensor(z) else np.asarray(z, dtype="float64")


def _col(z, nb: int) -> np.ndarray:
    """A weight as an array (B,). `z` is one number or one number for each campaign."""
    return np.broadcast_to(np.asarray(z, dtype="float64").reshape(-1), (nb,)).copy()


def arrays_of(env) -> dict:
    """The arrays that the score reads from a campaign object, or from a dictionary with the same keys.

    The keys are done_at (B, N), y (B, N) and iso_w (B, municipalities). The third world has no hand-in.
    A campaign with the array handed_at is a campaign of the second world, and the function stops."""
    get = (lambda key: env.get(key)) if isinstance(env, dict) else (lambda key: getattr(env, key, None))
    if get("handed_at") is not None:
        raise SystemExit("STOP. world3_score got a campaign with the array handed_at. The third world has no hand-in")
    done_at, y = get("done_at"), get("y")
    if done_at is None or y is None:
        raise SystemExit("STOP. world3_score needs the arrays done_at and y of the campaign")
    done_at, y = np.asarray(done_at, dtype="float64"), np.asarray(y, dtype="float64")
    if done_at.shape != y.shape or y.ndim != 2:
        raise SystemExit(f"STOP. done_at has the shape {done_at.shape} and y has the shape {y.shape}")
    if np.isnan(done_at).any() or (done_at <= EPS).any():
        raise SystemExit("STOP. a survey end hour is not a number or is not after hour 0")
    return {"done_at": done_at, "y": y, "iso_w": get("iso_w")}


def no_survey(env) -> dict:
    """The arrays of the same campaigns with no survey (for S0 and for tests)."""
    arr = arrays_of(env)
    return {"done_at": np.full(arr["y"].shape, np.inf), "y": arr["y"], "iso_w": arr["iso_w"]}


def end_hours(done_at, t_end: float = CLOCK) -> list:
    """The distinct survey end hours of each campaign up to `t_end`, in rising order. A list of B arrays.

    Two end hours that differ by 1e-9 or less are one hour (the later value)."""
    out = []
    for row in np.asarray(done_at, dtype="float64"):
        h = np.sort(row[np.isfinite(row) & (row <= t_end + EPS)])
        if len(h):
            last = np.append(np.diff(h) > EPS, True)          # the last value of each group of equal hours
            h = h[last]
        out.append(h)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# The store of the estimates that the planner got


class Store:
    """The map estimates that the campaign loop got from the map model, for the reuse in the score (orders fix 1).

    The loop calls add() with each estimate that it computes. An entry holds the hour, the set of the surveyed
    wards of that pass, and (mean, std) as float32. The score asks with the set of the wards whose survey ended
    at or before a survey end hour. It gets an entry only if the two sets are equal. So an estimate from another
    state of the campaign is never used. The store holds no truth."""

    def __init__(self, b: int):
        self.b = int(b)
        self.rows = [dict() for _ in range(self.b)]           # for each campaign: count of surveyed wards -> entry

    def add(self, hours, known, mean, std, rows=None) -> None:
        """Add the estimates of one pass. `rows` are the campaign rows of the pass (the default is each campaign).

        hours (R,) or one number. known (R, N) bool. mean and std (R, N), arrays or tensors."""
        known = known.detach().cpu().numpy() if torch.is_tensor(known) else np.asarray(known)
        known = known.astype(bool)
        rows = np.arange(self.b) if rows is None else np.asarray(rows, dtype="int64").reshape(-1)
        hours = np.broadcast_to(np.asarray(hours, dtype="float64").reshape(-1), (len(rows),))
        m32 = _np64(mean).astype("float32")
        s32 = _np64(std).astype("float32")
        assert known.shape == m32.shape == s32.shape and len(known) == len(rows), "the pass and the rows do not fit"
        for j, i in enumerate(rows):
            if not (np.isfinite(m32[j]).all() and np.isfinite(s32[j]).all()):
                continue
            key = int(known[j].sum())
            if key not in self.rows[int(i)]:                  # the first estimate of a state stays
                self.rows[int(i)][key] = (float(hours[j]), np.packbits(known[j]), m32[j].copy(), s32[j].copy())

    def get(self, i: int, known):
        """(mean, std) of campaign i for the set `known` (N,) of surveyed wards, or None."""
        item = self.rows[int(i)].get(int(np.count_nonzero(known)))
        if item is None or not np.array_equal(item[1], np.packbits(np.asarray(known, dtype=bool))):
            return None
        return item[2], item[3]

    def __len__(self) -> int:
        return sum(len(r) for r in self.rows)


# ----------------------------------------------------------------------------------------------------------------------
# Estimates and ward errors


def estimate(world, info, known, rows=None, store: Store = None) -> tuple:
    """The estimate (mean, std) of the map model for the surveyed wards `known`, as float64 arrays (R, N).

    `rows` are the campaign rows of `known` (the default is each campaign). The model gets the sample share
    info.y_obs on the surveyed wards and 0 on the other wards. The truth is not an input (rule P4).
    Returns (mean, std, fresh). fresh (R,) is true for a row with a new pass of the map model."""
    known = np.asarray(known, dtype=bool)
    rows = np.arange(len(known)) if rows is None else np.asarray(rows, dtype="int64").reshape(-1)
    assert len(rows) == len(known)
    mean, std = np.zeros(known.shape), np.zeros(known.shape)
    need = np.ones(len(rows), dtype=bool)
    if store is not None:
        for j, i in enumerate(rows):
            item = store.get(int(i), known[j])
            if item is not None:
                mean[j], std[j], need[j] = item[0], item[1], False
    if need.any():
        y_obs = np.where(known[need], np.asarray(info.y_obs, dtype="float64")[rows[need]], 0.0)
        dev = world.device
        with torch.no_grad():
            m1, s1 = world.belief(torch.as_tensor(y_obs, dtype=torch.float32, device=dev),
                                  torch.as_tensor(known[need], device=dev))
        mean[need], std[need] = _np64(m1), _np64(s1)
    return mean, std, need


def errors_at(world, env, info, hour, store: Store = None) -> dict:
    """The ward errors at one hour (one number, or one number for each campaign). Arrays of shape (B, N).

    known is done_at <= hour. err is the error of EACH ward in equivalent houses, also of a surveyed ward."""
    arr = arrays_of(env)
    hour = _col(hour, len(arr["y"]))
    known = arr["done_at"] <= hour[:, None] + EPS
    mean, std, fresh = estimate(world, info, known, None, store)
    return {"known": known, "mean": mean, "std": std, "fresh": fresh,
            "err": ward_error(world.area, arr["y"], mean, std)}


def curve(world, env, info, store: Store = None, t_end: float = CLOCK) -> dict:
    """The map error of each campaign at each of its survey end hours. This is the base of the score and of
    the rewards.

    Let n_i be the count of distinct survey end hours of campaign i and R the largest n_i. Keys of the result.
        n        (B,)       n_i
        t        (B, R + 2) t[:, 0] = 0, then the end hours, then t_end. Each place after n_i + 1 holds t_end too
        em       (B, R + 1) sum over all wards of err_i at t_j. A place after n_i repeats the last value
        emv      (B, R + 1) the same sum with the factor (1 + v_i)
        charge   (B, R + 1) c_u times the units of the wards with no survey at t_j
        fresh    count of the estimates from a new pass of the map model
        stored   count of the estimates from the store
        passes   count of the calls of the map model
    One call of the map model serves stretch j of each campaign that needs a new estimate."""
    area = world.area
    arr = arrays_of(env)
    done_at, y = arr["done_at"], arr["y"]
    nb = len(y)
    ends = end_hours(done_at, t_end)
    n = np.array([len(h) for h in ends], dtype="int64")
    r = int(n.max()) if nb else 0
    t = np.full((nb, r + 2), float(t_end))
    t[:, 0] = 0.0
    for i, h in enumerate(ends):
        t[i, 1:1 + len(h)] = h
    fv = 1.0 + np.asarray(info.v, dtype="float64")
    cu_units = float(area.unknown_cost) * ward_units(area, arr["iso_w"], nb)
    em, emv, charge = np.zeros((nb, r + 1)), np.zeros((nb, r + 1)), np.zeros((nb, r + 1))
    count = {"fresh": 0, "stored": 0, "passes": 0}
    for j in range(r + 1):
        rows = np.nonzero(n >= j)[0]
        known = done_at[rows] <= t[rows, j][:, None] + EPS
        mean, std, fresh = estimate(world, info, known, rows, store)
        count["fresh"] += int(fresh.sum())
        count["stored"] += int((~fresh).sum())
        count["passes"] += int(fresh.any())
        err = ward_error(area, y[rows], mean, std)
        em[rows, j], emv[rows, j] = err.sum(axis=1), (err * fv).sum(axis=1)
        charge[rows, j] = (cu_units[rows] * ~known).sum(axis=1)
        rest = np.nonzero(n < j)[0]                           # a campaign with no more survey end keeps its last value
        em[rest, j], emv[rest, j], charge[rest, j] = em[rest, j - 1], emv[rest, j - 1], charge[rest, j - 1]
    return {"n": n, "t": t, "em": em, "emv": emv, "charge": charge, "t_end": float(t_end), **count}


# ----------------------------------------------------------------------------------------------------------------------
# The score


def score(world, env, info, store: Store = None, a: float = W3.A, b: float = W3.B, k: float = W3.K_UNSAFE,
          curve_: dict = None) -> dict:
    """The score of each campaign and its four terms, each of shape (B,). S = integral + d130 + d260 + unsafe.

    integral   The exact mean of E over the 280 hours (rule P3). The sum over the stretches between two survey
               ends of E at the start of the stretch times the hours of the stretch, divided by 280.
    d130       a E_v(130). The estimate is that of the last survey end at or before hour 130.
    d260       b E_v(260), in the same form.
    unsafe     k times the unsafe houses (with the low income factor) of the wards with no survey by hour 280.
    `env` is a campaign object or a dictionary with done_at, y and iso_w. `info` gives y_obs, s_true, v and v_m.
    `store` is the store of the campaign loop. a, b and k are numbers, or one number for each campaign.
    `curve_` is a result of curve() for the same campaigns. With it the function runs no map model pass.
    More keys. E_v_130, E_v_260, open_at_end (wards with no survey by hour 280), ends (count of distinct survey
    end hours), E_start and E_end (E at hour 0 and after the last survey end)."""
    area = world.area
    arr = arrays_of(env)
    done_at = arr["done_at"]
    nb = len(done_at)
    c = curve(world, env, info, store) if curve_ is None else curve_
    assert abs(c["t_end"] - CLOCK) < EPS and c["em"].shape[0] == nb, "the curve is not that of these campaigns"
    a_, b_, k_ = _col(a, nb), _col(b, nb), _col(k, nb)
    t = c["t"]
    r1 = c["em"].shape[1]
    e = c["em"] + c["charge"]
    out = {"integral": (e * (t[:, 1:] - t[:, :-1])).sum(axis=1) / CLOCK}
    fv = 1.0 + np.asarray(info.v, dtype="float64")
    fm = 1.0 + np.asarray(info.v_m, dtype="float64")[area.muni_idx]
    cu_units = float(area.unknown_cost) * ward_units(area, arr["iso_w"], nb)
    rows = np.arange(nb)
    for name, hour, weight in (("d130", D1, a_), ("d260", D2, b_)):
        j = (t[:, :r1] <= hour + EPS).sum(axis=1) - 1         # the last survey end at or before the deadline
        raw = c["emv"][rows, j] + (cu_units * fm * (done_at > hour + EPS)).sum(axis=1)
        out["E_v_" + name[1:]] = raw
        out[name] = weight * raw
    open_end = done_at > CLOCK + EPS
    out["unsafe"] = k_ * (area.n * np.asarray(info.s_true, dtype="float64") * fv * open_end).sum(axis=1)
    out["open_at_end"] = open_end.sum(axis=1)
    out["ends"] = c["n"].copy()
    out["E_start"], out["E_end"] = e[:, 0].copy(), e[:, -1].copy()
    out["S"] = out["integral"] + out["d130"] + out["d260"] + out["unsafe"]
    return out


# ----------------------------------------------------------------------------------------------------------------------
# The reward of each survey


def rewards_of(world, env, info, store: Store = None, a: float = W3.A, b: float = W3.B, k: float = W3.K_UNSAFE,
               curve_: dict = None) -> dict:
    """The reward of the survey of each ward of a finished batch of campaigns, in equivalent houses.

    The reward of a survey is the fall of the score that the survey causes. Let t be its end hour.
        mean term      The fall of the summed ward error at t, times (280 - t) / 280. The fall is the difference
                       of the two estimates before and after t, which the score already has. Plus the charge
                       of the ward, c_u units_i (280 - t) / 280.
        deadline terms If t <= 130, a times the fall of the summed ward error with the factor (1 + v), plus
                       a c_u units_i (1 + v_m). The same with b for t <= 260.
        unsafe term    k n_i s_i (1 + v_i).
    The falls are taken in the order of the survey ends. Surveys that end at the same hour share the fall of
    the ward errors of that hour in equal parts. The charge part and the unsafe part are direct.
    A fall of the ward errors can be below 0 (a sample can move the estimate away from the truth).
    Returns reward (B, N), 0 for a ward with no survey by hour 280. parts, a dictionary with the reward of each
    score term (integral, d130, d260, unsafe), each (B, N). extra (B,), the part of the fall that no survey holds.
    It is 0 in this world, because each change of the map belongs to a survey end. S0 (B,), the score with no
    survey. S (B,), the score of the campaign. score, the dictionary of score(). curve, the result of curve().
    For each campaign, reward.sum() + extra = S0 - S."""
    area = world.area
    arr = arrays_of(env)
    done_at = arr["done_at"]
    nb, nw = done_at.shape
    c = curve(world, env, info, store) if curve_ is None else curve_
    res = score(world, env, info, store, a, b, k, curve_=c)
    a_, b_, k_ = _col(a, nb), _col(b, nb), _col(k, nb)
    fv = 1.0 + np.asarray(info.v, dtype="float64")
    fm = 1.0 + np.asarray(info.v_m, dtype="float64")[area.muni_idx]
    cu_units = float(area.unknown_cost) * ward_units(area, arr["iso_w"], nb)
    u = k_[:, None] * area.n * np.asarray(info.s_true, dtype="float64") * fv
    t, em, emv, n = c["t"], c["em"], c["emv"], c["n"]
    # The score with no survey. E and E_v stay at their values of hour 0 to the end.
    s0 = (em[:, 0] + cu_units.sum(axis=1)
          + (a_ + b_) * (emv[:, 0] + (cu_units * fm).sum(axis=1)) + u.sum(axis=1))
    parts = {key: np.zeros((nb, nw)) for key in ("integral", "d130", "d260", "unsafe")}
    for j in range(1, em.shape[1]):
        rows = np.nonzero(n >= j)[0]
        tj = t[rows, j]
        fresh = (done_at[rows] <= tj[:, None] + EPS) & (done_at[rows] > t[rows, j - 1][:, None] + EPS)
        cnt = fresh.sum(axis=1)
        assert (cnt >= 1).all(), "a survey end hour has no survey"
        rem = (CLOCK - tj) / CLOCK
        fall, fall_v = em[rows, j - 1] - em[rows, j], emv[rows, j - 1] - emv[rows, j]
        in1, in2 = (tj <= D1 + EPS).astype("float64"), (tj <= D2 + EPS).astype("float64")
        parts["integral"][rows] += fresh * ((fall * rem / cnt)[:, None] + cu_units[rows] * rem[:, None])
        parts["d130"][rows] += fresh * (a_[rows] * in1)[:, None] * ((fall_v / cnt)[:, None] + cu_units[rows] * fm)
        parts["d260"][rows] += fresh * (b_[rows] * in2)[:, None] * ((fall_v / cnt)[:, None] + cu_units[rows] * fm)
        parts["unsafe"][rows] += fresh * u[rows]
    reward = parts["integral"] + parts["d130"] + parts["d260"] + parts["unsafe"]
    return {"reward": reward, "parts": parts, "extra": np.zeros(nb), "S0": s0, "S": res["S"], "score": res,
            "curve": c}
