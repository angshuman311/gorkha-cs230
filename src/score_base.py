"""The campaign score S and its four terms."""

import numpy as np
import torch

import multi
import setup_base as SB

EPS = 1e-9


def arrays_of(env, handin=None) -> dict:
    """The arrays that the score reads from a campaign object, or from a dictionary with the same keys."""
    get = (lambda k: env.get(k)) if isinstance(env, dict) else (lambda k: getattr(env, k, None))
    out = {k: get(k) for k in ("done_at", "y", "iso_w")}
    handed = get("handed_at")
    on = (handed is not None) if handin is None else bool(handin)
    if on and handed is None:
        raise SystemExit("STOP. handin is on and the campaign has no array handed_at")
    out["leave"], out["handin"] = (handed if on else out["done_at"]), on
    return out


def ward_units(area, iso_w, b: int) -> np.ndarray:
    """Charge units of each ward while it is open, shape (B, N). The sum of a campaign is 110 at hour 0."""
    if area.unseen_mode not in ("houses", "isolation_power"):
        raise SystemExit(f"STOP. the score needs a linear charge, the form is {area.unseen_mode!r}")
    return np.broadcast_to(multi.ward_charge(area, np.ones((b, len(area.n))), iso_w), (b, len(area.n)))


def ward_error(area, y, mean, std) -> np.ndarray:
    """The error of each ward in equivalent houses, w_i (2 (y - e)+ + (e - y)+), for the estimate (mean, std)."""
    e = np.clip(mean + multi.shift_of(multi.F0) * std, 0.0, 1.0)
    return area.n_score * (multi.F0 * np.maximum(y - e, 0.0) + np.maximum(e - y, 0.0))


def _np64(z) -> np.ndarray:
    return z.detach().cpu().numpy().astype("float64") if torch.is_tensor(z) else np.asarray(z, dtype="float64")


def belief_at(world, y, done_at, hour: float, beliefs: dict = None) -> tuple:
    """The estimate (mean, std) of the map model on the wards with done_at <= hour, as float64 arrays (B, N)."""
    b = len(y)
    known = done_at <= hour + EPS
    mean, std, need = np.zeros_like(y), np.zeros_like(y), np.ones(b, dtype=bool)
    item = None
    if beliefs is not None:
        for key in beliefs:
            if abs(float(key) - float(hour)) < 1e-6:
                item = beliefs[key]
    if item is not None:
        m0, s0 = _np64(item[0]), _np64(item[1])
        valid = np.ones(b, dtype=bool) if len(item) < 3 else np.asarray(item[2], dtype=bool)
        valid = valid & np.isfinite(m0).all(axis=1) & np.isfinite(s0).all(axis=1)
        mean[valid], std[valid] = m0[valid], s0[valid]
        need = ~valid
    if need.any():
        dev = world.device
        with torch.no_grad():
            m1, s1 = world.belief(torch.as_tensor(y[need], dtype=torch.float32, device=dev),
                                  torch.as_tensor(known[need], device=dev))
        mean[need], std[need] = _np64(m1), _np64(s1)
    return np.where(known, y, mean), np.where(known, 0.0, std)


def state_at(world, env, info, hour: float, beliefs: dict = None, handin=None) -> dict:
    """E, E_v and U_v (with k = 1) at one hour, each of shape (B,). The estimate is that of the wards with
    done_at <= hour, so `hour` must be an update mark."""
    area = world.area
    arr = arrays_of(env, handin)
    done_at, y = np.asarray(arr["leave"], dtype="float64"), np.asarray(arr["y"], dtype="float64")
    b = len(y)
    units = ward_units(area, arr["iso_w"], b)
    mean, std = belief_at(world, y, done_at, hour, beliefs)
    err = ward_error(area, y, mean, std)
    open_w = done_at > hour + EPS
    cu = float(area.unknown_cost)
    fv, fm = 1.0 + info.v, 1.0 + info.v_m[area.muni_idx]
    return {"E": (err * open_w).sum(axis=1) + cu * (units * open_w).sum(axis=1),
            "E_v": (err * fv * open_w).sum(axis=1) + cu * (units * fm * open_w).sum(axis=1),
            "U_v": (area.n * info.s_true * fv * open_w).sum(axis=1),
            "open": open_w.sum(axis=1)}


def integral(world, env, beliefs: dict = None, t0: float = 0.0, t1: float = SB.CLOCK, marks="default",
             handin=None) -> np.ndarray:
    """The integral of E from t0 to t1 in house hours, shape (B,). It is an exact sum."""
    area = world.area
    arr = arrays_of(env, handin)
    done_at, y = np.asarray(arr["leave"], dtype="float64"), np.asarray(arr["y"], dtype="float64")
    b = len(y)
    if isinstance(marks, str):
        marks = np.arange(0.0, SB.CLOCK, SB.MARK)
    elif marks is None:
        assert b == 1, "a new estimate at each survey end needs a batch of one campaign"
        ends = done_at[0][np.isfinite(done_at[0]) & (done_at[0] < t1)]
        marks, beliefs = np.unique(np.concatenate([[0.0], ends])), None
    marks = np.asarray(marks, dtype="float64")
    assert marks[0] <= t0 + EPS, "the first mark must be at or before t0"
    cu_units = float(area.unknown_cost) * ward_units(area, arr["iso_w"], b)
    total = np.zeros(b)
    for j, m in enumerate(marks):
        lo, hi = max(float(m), t0), min(float(marks[j + 1]) if j + 1 < len(marks) else np.inf, t1)
        if hi <= lo:
            continue
        mean, std = belief_at(world, y, done_at, float(m), beliefs)
        err = ward_error(area, y, mean, std)
        # Hours of the window [lo, hi) in which each ward is open. A known ward has err = 0 and 0 hours.
        hours = np.clip(np.minimum(done_at, hi) - lo, 0.0, hi - lo)
        total += ((err + cu_units) * hours).sum(axis=1)
    return total


def score(world, env, info, beliefs: dict = None, t0: float = 0.0, t1: float = SB.CLOCK,
          a: float = SB.A, b: float = SB.B, k: float = SB.K_UNSAFE, marks="default", handin=None) -> dict:
    """The score of each campaign and its four terms, each of shape (B,). S = integral + d130 + d260 + unsafe."""
    arr = arrays_of(env, handin)
    n_b = len(arr["y"])
    out = {"integral": integral(world, env, beliefs, t0, t1, marks, handin) / SB.CLOCK}
    cache = beliefs if not (marks is None) else None
    for name, hour, weight in (("d130", SB.DEADLINES[0], a), ("d260", SB.DEADLINES[1], b)):
        if t0 < hour <= t1 + EPS:
            raw = state_at(world, env, info, hour, cache, handin)["E_v"]
        else:
            raw = np.zeros(n_b)
        out["E_v_" + name[1:]] = raw
        out[name] = weight * raw
    if abs(t1 - SB.CLOCK) < EPS:
        end = state_at(world, env, info, SB.CLOCK, {SB.CLOCK: (np.zeros_like(arr["y"]), np.zeros_like(arr["y"]))},
                       handin)
        out["unsafe"] = k * end["U_v"]
        out["open_at_end"] = end["open"]
    else:
        out["unsafe"] = np.zeros(n_b)
    out["S"] = out["integral"] + out["d130"] + out["d260"] + out["unsafe"]
    return out


def expected_leave(env):
    """The hour at which each ward leaves the open set if no team makes a new survey, shape (B, N), or None."""
    if isinstance(env, dict) or not all(hasattr(env, x) for x in ("handed_at", "carrier", "clock", "pos", "office_of")):
        return None
    handed, done = np.asarray(env.handed_at, dtype="float64"), np.asarray(env.done_at, dtype="float64")
    rows = np.arange(len(handed))
    if hasattr(env, "team_office_hours"):                  # the full world. The hours follow the car bit of each team
        to_office = env.team_office_hours()                                                                    # (B, K)
    else:
        to_office = env.cost[rows[:, None, None], env.pos[:, :, None], env.office_of[None, None, :]].min(axis=2)
    free = env.clock + to_office
    team = np.clip(env.carrier, 0, env.clock.shape[1] - 1).astype("int64")
    carried = (env.carrier >= 0) & np.isfinite(done) & ~np.isfinite(handed)
    with np.errstate(invalid="ignore"):
        hour = np.maximum(np.take_along_axis(free, team, axis=1), np.where(carried, done, 0.0))
    hour = np.where(np.isfinite(hour) & (hour <= env.T + EPS), hour, np.inf)
    return np.where(carried, hour, handed)


def partial(world, env, info, beliefs: dict = None, t0: float = 0.0, h: float = SB.CLOCK,
            a: float = SB.A, b: float = SB.B, k: float = SB.K_UNSAFE, handin=None) -> dict:
    """The objective J of a rollout of the search from the hour t0 to the mark h, shape (B,)."""
    assert abs(h / SB.MARK - round(h / SB.MARK)) < 1e-9, "h must be an update mark"
    out = score(world, env, info, beliefs, t0, h, a, b, k, handin=handin)
    later = None if abs(h - SB.CLOCK) < EPS or not arrays_of(env, handin)["handin"] else expected_leave(env)
    if abs(h - SB.CLOCK) < EPS:
        out["terminal"] = out["unsafe"].copy()
    elif later is not None:
        # Hand-in rule. A result that a team carries at hour h leaves the open set at its expected hand-in hour.
        area = world.area
        arr = arrays_of(env, handin)
        leave, y = np.asarray(arr["leave"], dtype="float64"), np.asarray(arr["y"], dtype="float64")
        mean, std = belief_at(world, y, leave, h, beliefs)
        err = ward_error(area, y, mean, std)
        cu_units = float(area.unknown_cost) * ward_units(area, arr["iso_w"], len(y))
        fv, fm = 1.0 + info.v, 1.0 + info.v_m[area.muni_idx]
        hours = np.clip(np.minimum(later, SB.CLOCK) - h, 0.0, SB.CLOCK - h)
        e_v = err * fv + cu_units * fm
        d1, d2 = SB.DEADLINES[0], SB.DEADLINES[1]
        out["terminal"] = (((err + cu_units) * hours).sum(axis=1) / SB.CLOCK
                           + (a * (e_v * (later > d1 + EPS)).sum(axis=1) if h < d1 else 0.0)
                           + (b * (e_v * (later > d2 + EPS)).sum(axis=1) if h < d2 else 0.0)
                           + k * (area.n * info.s_true * fv * (later > SB.CLOCK + EPS)).sum(axis=1))
    else:
        st = state_at(world, env, info, h, beliefs, handin)
        out["terminal"] = (st["E"] * (SB.CLOCK - h) / SB.CLOCK + (a * st["E_v"] if h < SB.DEADLINES[0] else 0.0)
                           + (b * st["E_v"] if h < SB.DEADLINES[1] else 0.0) + k * st["U_v"])
    out["J"] = out["integral"] + out["d130"] + out["d260"] + out["terminal"]
    return out
