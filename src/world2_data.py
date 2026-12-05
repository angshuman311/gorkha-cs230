"""Ward data, unsafe maps, campaign sets and phone reports."""

from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd

import world2_setup as W2

ROOT = Path(__file__).resolve().parents[1]
EDA = ROOT / "results" / "world_build" / "eda_wards" / "ward_eda.parquet"
UNSAFE_DIR = ROOT / "results" / "world_build" / "unsafe_generator"
UNSAFE_MAPS = UNSAFE_DIR / "unsafe_maps.npy"
UNSAFE_KNOWN = UNSAFE_DIR / "unsafe_known.npy"
FEATURES = ROOT / "data" / "processed" / "features.parquet"
UNSAFE_OFFSET = 500                 # unsafe row = validation map index + 500
UNSAFE_VALIDATION = (800, 899)      # the validation rows of unsafe_maps.npy

Wards = namedtuple("Wards", "p v v_m s_known")


def load_wards(area) -> Wards:
    """The known ward data in the order of area.ward_id. Returns (p, v, v_m, s_known).

    p (N,) is the phone share. v (N,) is the low income share. v_m (municipalities,) is the mean of v in each
    municipality, weighted by the households. s_known (N,) is the known estimate of the unsafe share.
    The function reads only four columns of ward_eda.parquet. It does not read the damage or the 2016 unsafe columns."""
    d = pd.read_parquet(EDA, columns=["ward_id", "phone", "low_income", "households"]).set_index("ward_id")
    assert d.index.is_unique
    d = d.reindex(area.ward_id)
    assert not d.isna().any().any(), "ward_eda.parquet does not have each ward of the area"
    p = d["phone"].to_numpy("float64")
    v = d["low_income"].to_numpy("float64")
    hh = d["households"].to_numpy("float64")
    assert ((p >= 0) & (p <= 1)).all() and ((v >= 0) & (v <= 1)).all() and (hh > 0).all()
    m = int(area.muni_idx.max()) + 1
    v_m = np.bincount(area.muni_idx, v * hh, minlength=m) / np.bincount(area.muni_idx, hh, minlength=m)
    # The unsafe arrays have the ward order of features.parquet. That order must be the order of the area.
    order = pd.read_parquet(FEATURES, columns=["ward_id"])["ward_id"].to_numpy()
    assert len(order) == len(area.ward_id) and (order == np.asarray(area.ward_id)).all(), \
        "the ward order of data/processed/features.parquet is not the order of area.ward_id"
    s_known = np.load(UNSAFE_KNOWN).astype("float64")
    assert s_known.shape == (len(area.ward_id),) and np.isfinite(s_known).all()
    return Wards(p, v, v_m, s_known)


def unsafe_truth(rows) -> np.ndarray:
    """Rows of unsafe_maps.npy as float64, shape (len(rows), N). The file is read with a memory map."""
    maps = np.load(UNSAFE_MAPS, mmap_mode="r")
    rows = [int(r) for r in rows]
    assert all(0 <= r < maps.shape[0] for r in rows)
    return np.stack([np.asarray(maps[r], dtype="float64") for r in rows])


def unsafe_row(map_index: int) -> int:
    """The unsafe row of the campaign on a validation map. It stops if the row is not a validation row."""
    row = int(map_index) + UNSAFE_OFFSET
    assert UNSAFE_VALIDATION[0] <= row <= UNSAFE_VALIDATION[1], f"unsafe row {row} is not a validation row"
    return row


def phone_seed(map_index: int) -> list:
    """The seed of the phone reports of the campaign on a validation map."""
    return [W2.PHONE_SEED, int(map_index)]


def campaign_set(name: str) -> dict:
    """The campaigns of a set. "pretest" gives the maps 300 to 311. "tune" gives the maps 312 to 323.

    Both sets use the road states 90 to 95 two times. Returns a dictionary with the keys pairs (map, road state),
    maps, roads, unsafe_rows and seeds."""
    P = W2.planner()
    if name == "pretest":
        pairs = P.val_pairs(12)
    elif name == "tune":
        pairs = P.val_pairs(24)[12:]
    else:
        raise SystemExit(f"STOP. the campaign set is pretest or tune, not {name!r}")
    pairs = [(int(m), int(k)) for m, k in pairs]
    maps = [m for m, _ in pairs]
    return {"name": name, "pairs": pairs, "maps": maps, "roads": [k for _, k in pairs],
            "unsafe_rows": [unsafe_row(m) for m in maps], "seeds": [phone_seed(m) for m in maps]}


# ----- phone reports (docs/world_v2_rules.md, section 10) -----

def draw_reports(y, p, seed, T: float = W2.T_PHONE, lam: float = W2.LAMBDA) -> tuple:
    """The phone reports of one campaign. Returns (arrival, r), each of shape (N,).

    The wait of a ward from the earthquake at hour -210 is exponential with the mean T / (p y).
    The report is available at the hour max(0, -210 + wait). arrival is infinite if the wait ends after hour 280
    or if p y = 0. The report is r = min(1, y + L (1 - y)), and L is exponential with the mean lam.
    One generator for each campaign draws all values one time. The count of draws does not depend on y.
    r has a value for each ward. Info.view shows it only for a ward with a report."""
    y, p = np.asarray(y, dtype="float64"), np.asarray(p, dtype="float64")
    assert y.ndim == 1 and y.shape == p.shape
    rng = np.random.default_rng(seed)
    unit = rng.exponential(1.0, size=y.shape)
    over = rng.exponential(lam, size=y.shape)
    rate = p * y
    with np.errstate(divide="ignore"):
        wait = np.where(rate > 0, unit * T / np.where(rate > 0, rate, 1.0), np.inf)
    hour = W2.QUAKE_HOUR + wait
    arrival = np.where(hour <= W2.CLOCK, np.maximum(hour, 0.0), np.inf)
    r = np.minimum(1.0, y + over * (1.0 - y))
    return arrival, r


def future_reports(y_r, p, mark: float, rng, view: dict = None, T: float = W2.T_PHONE, lam: float = W2.LAMBDA) -> tuple:
    """Sampled phone reports for the rollouts of the search. Returns (arrival, r), each of shape (R, N).

    y_r (R, N) are sampled damage maps. For a ward with no report at the mark, the remaining wait is exponential
    with the mean T / (p y_r). This is exact for an exponential wait. `view` is the view of one campaign at the mark
    (arrays of shape (N,)). A report that the planner has stays. A ward that is known at the mark sends no report.
    The function reads no hidden data."""
    y_r, p = np.asarray(y_r, dtype="float64"), np.asarray(p, dtype="float64")
    assert y_r.ndim == 2 and p.shape == (y_r.shape[1],)
    unit = rng.exponential(1.0, size=y_r.shape)
    over = rng.exponential(lam, size=y_r.shape)
    rate = p[None] * y_r
    wait = np.where(rate > 0, unit * T / np.where(rate > 0, rate, 1.0), np.inf)
    hour = float(mark) + wait
    arrival = np.where(hour <= W2.CLOCK, hour, np.inf)
    r = np.minimum(1.0, y_r + over * (1.0 - y_r))
    if view is not None:
        has = np.asarray(view["has_report"], dtype=bool)
        known = np.asarray(view["known"], dtype=bool)
        assert has.shape == p.shape and known.shape == p.shape
        arrival = np.where(has[None], np.asarray(view["arrival"])[None], arrival)
        r = np.where(has[None], np.asarray(view["r"])[None], r)
        arrival = np.where(known[None], np.inf, arrival)
    return arrival, r


# ----- the data of a batch of campaigns -----

class Info:
    """The ward data of a batch of B campaigns.

    Known arrays are p, v, s_known (N,) and v_m (municipalities,). Hidden arrays are y, s_true, arrival and r (B, N).
    A planner must call view() and must not read a hidden array."""

    def __init__(self, wards: Wards, y, s_true, arrival, r):
        self.p, self.v, self.v_m, self.s_known = wards.p, wards.v, wards.v_m, wards.s_known
        self.wards = wards
        self.y = np.asarray(y, dtype="float64")
        self.s_true = np.asarray(s_true, dtype="float64")
        self.arrival = np.asarray(arrival, dtype="float64")
        self.r = np.asarray(r, dtype="float64")
        assert self.y.ndim == 2
        assert self.s_true.shape == self.y.shape == self.arrival.shape == self.r.shape
        assert self.p.shape == (self.y.shape[1],)
        self.b = len(self.y)

    def view(self, mark, done_at, handed_at=None) -> dict:
        """The data that the planner has at the mark `mark` (one number, or one number for each campaign).

        With handed_at=None (no hand-in rule) known is done_at <= mark. A ward in progress and a ward that ended
        after the mark are not known. With the hand-in rule, give handed_at (B, N). known is then handed_at <= mark,
        and a result that a team still carries is not known.
        y and s have a value only on known wards (NaN on the others).
        has_report is true for a ward with arrival <= mark that is not known. r and arrival have a value only there.
        A phone report of a ward can thus arrive until the result of the ward is known."""
        done_at = np.asarray(done_at, dtype="float64")
        assert done_at.shape == self.y.shape
        mark = np.broadcast_to(np.asarray(mark, dtype="float64"), (self.b,))
        if handed_at is None:
            known = done_at <= mark[:, None] + 1e-9
        else:
            handed_at = np.asarray(handed_at, dtype="float64")
            assert handed_at.shape == self.y.shape and (handed_at >= done_at - 1e-9).all(), \
                "a hand-in must not come before the end of the survey"
            known = handed_at <= mark[:, None] + 1e-9
        has = (self.arrival <= mark[:, None] + 1e-9) & ~known
        return {"mark": mark.copy(), "known": known,
                "y": np.where(known, self.y, np.nan), "s": np.where(known, self.s_true, np.nan),
                "has_report": has, "r": np.where(has, self.r, np.nan), "arrival": np.where(has, self.arrival, np.nan),
                "p": self.p, "v": self.v, "v_m": self.v_m, "s_known": self.s_known}

    def rows(self, idx) -> "Info":
        """The Info of the campaigns `idx` (copies of the hidden arrays)."""
        idx = np.asarray(idx, dtype="int64")
        return Info(self.wards, self.y[idx].copy(), self.s_true[idx].copy(), self.arrival[idx].copy(), self.r[idx].copy())


def view_row(view: dict, i: int) -> dict:
    """The view of campaign i, with arrays of shape (N,)."""
    per_row = ("mark", "known", "y", "s", "has_report", "r", "arrival")
    return {k: (v[i] if k in per_row else v) for k, v in view.items()}


def info_for(area, pairs, y, wards: Wards = None) -> Info:
    """The Info of the campaigns `pairs` (validation map, road state) with the damage maps y (B, N).

    The unsafe row is the map index + 500. The phone seed is [20261121, map index]."""
    wards = load_wards(area) if wards is None else wards
    maps = [int(m) for m, _ in pairs]
    y = np.asarray(y, dtype="float64")
    assert y.shape == (len(maps), len(wards.p))
    s_true = unsafe_truth([unsafe_row(m) for m in maps])
    rep = [draw_reports(y[i], wards.p, phone_seed(m)) for i, m in enumerate(maps)]
    return Info(wards, y, s_true, np.stack([a for a, _ in rep]), np.stack([r for _, r in rep]))
