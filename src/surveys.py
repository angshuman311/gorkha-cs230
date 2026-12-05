"""Sample surveys and ward data for a batch of campaigns."""
from __future__ import annotations

import numpy as np

import settings as ST
import ward_data as WD

Wards = WD.Wards
load_wards = WD.load_wards
unsafe_truth = WD.unsafe_truth
draw_reports = WD.draw_reports
future_reports = WD.future_reports
view_row = WD.view_row

UNSAFE_OFFSET = WD.UNSAFE_OFFSET            # unsafe row = validation map index + 500
UNSAFE_TEST_FIRST = 900                     # the unsafe rows from 900 up are test rows
EPS = 1e-9
# The hidden arrays of an Info object. A planner input must hold none of them (leak tests).
HIDDEN = ("y", "s_true", "arrival", "r", "y_obs", "s_obs")


# ----------------------------------------------------------------------------------------------------------------------
# Seeds


def sample_seed(map_index: int) -> list:
    """The seed of the survey samples of the campaign on a validation map."""
    return [ST.SAMPLE_SEED, int(map_index)]


def phone_seed(map_index: int) -> list:
    """The seed of the phone reports of the campaign on a validation map. The value of the """
    return [ST.PHONE_SEED, int(map_index)]


def _seed_list(seed) -> list:
    """A seed as a list of integers. One integer becomes a list with one item."""
    return [int(x) for x in np.atleast_1d(np.asarray(seed)).tolist()]


# ----------------------------------------------------------------------------------------------------------------------
# The sample of a survey


def sample_share(rng, share, houses, m) -> np.ndarray:
    """The share of a sample of each ward. `share`, `houses` and `m` have the shape (N,). Returns float64
    (N,)."""
    share = np.asarray(share, dtype="float64")
    n = np.broadcast_to(np.round(np.asarray(houses, dtype="float64")).astype("int64"), share.shape)
    m = np.minimum(np.broadcast_to(np.asarray(m, dtype="int64"), share.shape), n)
    assert ((share >= 0.0) & (share <= 1.0)).all(), "a share must be in 0 to 1"
    exact = (m <= 0) | (m >= n)
    good = np.clip(np.round(share * n).astype("int64"), 0, n)
    draw = np.where(exact, 1, m)
    k = rng.hypergeometric(good, n - good, draw)
    return np.where(exact, share, k / draw)


def draw_samples(y, s_true, houses, seed, sample=None) -> tuple:
    """The survey samples of one campaign. Returns (y_obs, s_obs, m), each of the shape (N,)."""
    y, s_true = np.asarray(y, dtype="float64"), np.asarray(s_true, dtype="float64")
    assert y.ndim == 1 and y.shape == s_true.shape
    m = ST.sample_size(houses) if sample is None else np.asarray(sample, dtype="int64")
    assert m.shape == y.shape
    seed = _seed_list(seed)
    y_obs = sample_share(np.random.default_rng(seed + [0]), y, houses, m)
    s_obs = sample_share(np.random.default_rng(seed + [1]), s_true, houses, m)
    return y_obs, s_obs, m


# ----------------------------------------------------------------------------------------------------------------------
# The data of a batch of campaigns


class Info(WD.Info):
    """The ward data of a batch of B campaigns of the"""

    def __init__(self, wards: Wards, y, s_true, arrival, r, y_obs, s_obs, sample):
        super().__init__(wards, y, s_true, arrival, r)
        self.y_obs = np.asarray(y_obs, dtype="float64")
        self.s_obs = np.asarray(s_obs, dtype="float64")
        self.sample = np.asarray(sample, dtype="int64")
        assert self.y_obs.shape == self.y.shape == self.s_obs.shape
        assert self.sample.shape == (self.y.shape[1],) and (self.sample >= 1).all()
        assert np.isfinite(self.y_obs).all() and np.isfinite(self.s_obs).all()

    def known(self, now, done_at) -> np.ndarray:
        """The wards with an ended survey at the hour `now` (one number, or one number for each campaign)."""
        done_at = np.asarray(done_at, dtype="float64")
        assert done_at.shape == self.y.shape
        now = np.broadcast_to(np.asarray(now, dtype="float64"), (self.b,))
        return done_at <= now[:, None] + EPS

    def view(self, now, done_at, handed_at=None) -> dict:
        """The data that the planner has at the hour `now` (one number, or one number for each campaign)."""
        if handed_at is not None:
            raise SystemExit("STOP. the campaign world has no hand-in (rule S6). Info.view takes no handed_at")
        known = self.known(now, done_at)
        now = np.broadcast_to(np.asarray(now, dtype="float64"), (self.b,))
        has = (self.arrival <= now[:, None] + EPS) & ~known
        return {"mark": now.copy(), "known": known,
                "y": np.where(known, self.y_obs, np.nan), "s": np.where(known, self.s_obs, np.nan),
                "has_report": has, "r": np.where(has, self.r, np.nan), "arrival": np.where(has, self.arrival, np.nan),
                "p": self.p, "v": self.v, "v_m": self.v_m, "s_known": self.s_known, "sample": self.sample}

    def model_input(self, now, done_at) -> tuple:
        """The input of the map model at the hour `now`. Returns (y_obs, known), each (B, N).

        y_obs is 0 on each ward that is not known. The result holds no hidden value."""
        known = self.known(now, done_at)
        return np.where(known, self.y_obs, 0.0), known

    def rows(self, idx) -> "Info":
        """The Info of the campaigns `idx` (copies of the hidden arrays)."""
        idx = np.asarray(idx, dtype="int64")
        return Info(self.wards, self.y[idx].copy(), self.s_true[idx].copy(), self.arrival[idx].copy(),
                    self.r[idx].copy(), self.y_obs[idx].copy(), self.s_obs[idx].copy(), self.sample)


def make_info(area, y, unsafe_rows, phone_seeds, sample_seeds, wards: Wards = None, kind: str = "train") -> Info:
    """The Info of B campaigns with the damage maps y (B, N)."""
    wards = load_wards(area) if wards is None else wards
    y = np.asarray(y, dtype="float64")
    rows = [int(r) for r in unsafe_rows]
    assert y.shape == (len(rows), len(wards.p)) and len(phone_seeds) == len(rows) == len(sample_seeds)
    if kind not in ("train", "test"):
        raise SystemExit(f"STOP. the kind of a campaign set is train or test, not {kind!r}")
    if kind != "test" and any(r >= UNSAFE_TEST_FIRST for r in rows):
        raise SystemExit("STOP. an unsafe row from 900 up is a test row. Only the test command reads it")
    houses = np.asarray(area.n, dtype="float64")
    sample = np.asarray(getattr(area, "sample", ST.sample_size(houses)), dtype="int64")
    s_true = unsafe_truth(rows)
    rep = [draw_reports(y[i], wards.p, _seed_list(phone_seeds[i])) for i in range(len(rows))]
    smp = [draw_samples(y[i], s_true[i], houses, sample_seeds[i], sample) for i in range(len(rows))]
    return Info(wards, y, s_true, np.stack([a for a, _ in rep]), np.stack([r for _, r in rep]),
                np.stack([a for a, _, _ in smp]), np.stack([s for _, s, _ in smp]), sample)


def info_for(area, pairs, y, wards: Wards = None) -> Info:
    """The Info of the campaigns `pairs` (validation map, road state) with the damage maps y (B, N)."""
    maps = [int(m) for m, _ in pairs]
    return make_info(area, y, [WD.unsafe_row(m) for m in maps], [phone_seed(m) for m in maps],
                     [sample_seed(m) for m in maps], wards, kind="train")
