"""Sample surveys and ward data for a batch of campaigns."""
from __future__ import annotations

import numpy as np

import world3_setup as W3
import world2_data as D2

Wards = D2.Wards
load_wards = D2.load_wards
unsafe_truth = D2.unsafe_truth
draw_reports = D2.draw_reports
future_reports = D2.future_reports
view_row = D2.view_row

UNSAFE_OFFSET = D2.UNSAFE_OFFSET            # unsafe row = validation map index + 500
UNSAFE_TEST_FIRST = 900                     # the unsafe rows from 900 up are test rows
EPS = 1e-9
# The hidden arrays of an Info object. A planner input must hold none of them (leak tests).
HIDDEN = ("y", "s_true", "arrival", "r", "y_obs", "s_obs")


# ----------------------------------------------------------------------------------------------------------------------
# Seeds


def sample_seed(map_index: int) -> list:
    """The seed of the survey samples of the campaign on a validation map."""
    return [W3.SAMPLE_SEED, int(map_index)]


def phone_seed(map_index: int) -> list:
    """The seed of the phone reports of the campaign on a validation map. The value of the second world."""
    return [W3.PHONE_SEED, int(map_index)]


def _seed_list(seed) -> list:
    """A seed as a list of integers. One integer becomes a list with one item."""
    return [int(x) for x in np.atleast_1d(np.asarray(seed)).tolist()]


# ----------------------------------------------------------------------------------------------------------------------
# The sample of a survey


def sample_share(rng, share, houses, m) -> np.ndarray:
    """The share of a sample of each ward. `share`, `houses` and `m` have the shape (N,). Returns float64 (N,).

    The ward has n houses, and round(share x n) of them have the property. The survey inspects m of the n
    houses without replacement, and k of them have the property (hypergeometric). The result is k / m.
    A ward with m >= n has an exact survey, and the result is `share`. A ward with m <= 0 is exact too.
    This is the draw of world3_tnp_noise.observe, with a float64 result (the test compares the two)."""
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
    """The survey samples of one campaign. Returns (y_obs, s_obs, m), each of the shape (N,).

    y and s_true are the true damage share and the true unsafe share of each ward. `houses` is the house count.
    `sample` is the sample size of each ward. None gives m = min(20, houses) (rule S2, orders fix 8).
    The damage sample uses the generator with the seed [*seed, 0]. The unsafe sample uses [*seed, 1].
    A change of y thus does not change the unsafe sample."""
    y, s_true = np.asarray(y, dtype="float64"), np.asarray(s_true, dtype="float64")
    assert y.ndim == 1 and y.shape == s_true.shape
    m = W3.sample_size(houses) if sample is None else np.asarray(sample, dtype="int64")
    assert m.shape == y.shape
    seed = _seed_list(seed)
    y_obs = sample_share(np.random.default_rng(seed + [0]), y, houses, m)
    s_obs = sample_share(np.random.default_rng(seed + [1]), s_true, houses, m)
    return y_obs, s_obs, m


# ----------------------------------------------------------------------------------------------------------------------
# The data of a batch of campaigns


class Info(D2.Info):
    """The ward data of a batch of B campaigns of the third world.

    Known arrays are p, v, s_known, sample (N,) and v_m (municipalities,).
    Hidden arrays are y, s_true, arrival, r, y_obs and s_obs (B, N). The names are in HIDDEN.
    A planner must call view() and must not read a hidden array. The score reads y and s_true."""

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
        """The data that the planner has at the hour `now` (one number, or one number for each campaign).

        known is done_at <= now. A ward in progress and a ward with no claim are not known (rule S6).
        y and s are the sample shares y_obs and s_obs of each known ward, and NaN on each other ward.
        They are estimates of the ward shares, not the true shares (rule S5).
        has_report is true for a ward with arrival <= now that is not known. r and arrival have a value only
        there. The planner thus has the phone report of a ward until the survey of the ward ends (rule U3).
        sample is the sample size of each ward (N,). The other keys are the keys of the second world.
        The third world has no hand-in. A call with handed_at stops."""
        if handed_at is not None:
            raise SystemExit("STOP. the third world has no hand-in (rule S6). Info.view takes no handed_at")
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
    """The Info of B campaigns with the damage maps y (B, N).

    unsafe_rows (B,) are rows of unsafe_maps.npy. phone_seeds and sample_seeds hold one seed for each campaign.
    The sample size is area.sample if the area has it (world3_setup), and min(20, houses) if not.
    An unsafe row from 900 up is a test row. The function stops on such a row unless kind is "test"."""
    wards = load_wards(area) if wards is None else wards
    y = np.asarray(y, dtype="float64")
    rows = [int(r) for r in unsafe_rows]
    assert y.shape == (len(rows), len(wards.p)) and len(phone_seeds) == len(rows) == len(sample_seeds)
    if kind not in ("train", "test"):
        raise SystemExit(f"STOP. the kind of a campaign set is train or test, not {kind!r}")
    if kind != "test" and any(r >= UNSAFE_TEST_FIRST for r in rows):
        raise SystemExit("STOP. an unsafe row from 900 up is a test row. Only the test command reads it")
    houses = np.asarray(area.n, dtype="float64")
    sample = np.asarray(getattr(area, "sample", W3.sample_size(houses)), dtype="int64")
    s_true = unsafe_truth(rows)
    rep = [draw_reports(y[i], wards.p, _seed_list(phone_seeds[i])) for i in range(len(rows))]
    smp = [draw_samples(y[i], s_true[i], houses, sample_seeds[i], sample) for i in range(len(rows))]
    return Info(wards, y, s_true, np.stack([a for a, _ in rep]), np.stack([r for _, r in rep]),
                np.stack([a for a, _, _ in smp]), np.stack([s for _, s, _ in smp]), sample)


def info_for(area, pairs, y, wards: Wards = None) -> Info:
    """The Info of the campaigns `pairs` (validation map, road state) with the damage maps y (B, N).

    The unsafe row is the map index + 500 (a validation row). The phone seed is [20261121, map index].
    The sample seed is [20261125, map index]."""
    maps = [int(m) for m, _ in pairs]
    return make_info(area, y, [D2.unsafe_row(m) for m in maps], [phone_seed(m) for m in maps],
                     [sample_seed(m) for m in maps], wards, kind="train")
