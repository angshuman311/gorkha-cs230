"""Multi-team campaign helpers and the house-weighted error."""

import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from scipy.stats import norm

import heli  # noqa: E402
import world  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = world.config()                  # the legacy view of the world file (src/world.py), in the shape of config.yaml
PROCESSED = ROOT / CFG["paths"]["processed"]
RESULTS = ROOT / CFG["paths"]["results"]
M = CFG["multi_team"]
# One run can replace values of `multi_team` and config.yaml does not change: the environment variable
# GORKHA_MULTI_OVERRIDES holds `key=value,key=value` (each value in YAML form, no comma in a value).
if os.environ.get("GORKHA_MULTI_OVERRIDES", "").strip():
    _ITEMS = [item for item in os.environ["GORKHA_MULTI_OVERRIDES"].split(",") if item.strip()]
    if any("=" not in item for item in _ITEMS):
        raise SystemExit(f"STOP: GORKHA_MULTI_OVERRIDES is {os.environ['GORKHA_MULTI_OVERRIDES']!r}; the form is key=value,key=value")
    _OVERRIDES = {key.strip(): yaml.safe_load(value) for key, value in (item.split("=", 1) for item in _ITEMS)}
    # Each old key with a place in the world file or in a method file changes the active world (world.OLD_KEY_MAP).
    # Then M is read again from the legacy view. A key with no new place changes M only.
    for _key, _value in _OVERRIDES.items():
        world.set_old_value(_key, _value)
    CFG = world.config()
    M = CFG["multi_team"]
    M.update(_OVERRIDES)
    print(f"GORKHA_MULTI_OVERRIDES: multi_team uses {_OVERRIDES}", file=sys.stderr, flush=True)
P = M["policy"]
K, T = M["teams"], float(M["budget_hours"])
FACTORS = [float(f) for f in M["report_factors"]]
F0 = float(M["under_factor"])
H = CFG["helicopter"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = PROCESSED / "multi_policy_v2.pt"
STATE = PROCESSED / "multi_policy_state_v2.pt"
_AREA = None
RECORD = None          # a list here records (hour, mean, std, wards without a survey) of each map of a single campaign


def shift_of(factor: float) -> float:
    """Number of standard deviations to add to the mean: the best estimate when "too low" costs `factor` times more."""
    return float(norm.ppf(factor / (factor + 1.0)))


def house_error(y, mean, std, n, open_wards, factor: float):
    """Score in houses: factor x missed destroyed houses + claimed destroyed houses that do not exist."""
    est = np.clip(mean + shift_of(factor) * std, 0.0, 1.0)
    return (n * (factor * np.maximum(y - est, 0.0) + np.maximum(est - y, 0.0)) * open_wards).sum(axis=-1)


def get_area():
    global _AREA
    if _AREA is None:
        from env import StudyArea
        _AREA = StudyArea()
        # The place table of the world (src/world.py, attach): the reference places (area.places), the landing places,
        # the point of each row of a cost table, the start rows of the teams, the access sets and the report sets.
        world.attach(_AREA)
        # "houses": each house counts the same. "communities": each municipality counts the same, and its error is
        # a share of its houses. "mixed": the two parts with the share of the configuration. Each sum is the
        # total number of houses.
        n, muni = _AREA.n, _AREA.wards[_AREA.world.get("area.group_id")].to_numpy()
        n_muni = pd.Series(n).groupby(muni).transform("sum").to_numpy()
        comm = n * n.sum() / (len(np.unique(muni)) * n_muni)
        a = float(M["community_share"])
        _AREA.muni = muni
        _AREA.muni_idx = np.unique(muni, return_inverse=True)[1]
        # houses for each hour, times the share of its houses that no team has seen (no complete survey in the
        # ward). A fully unseen municipality costs the full amount; the charge falls with every surveyed ward.
        _AREA.unknown_cost = float(M["unknown_share"]) * n.sum() / len(np.unique(muni))
        _AREA.unseen_w = n / n_muni                     # share of its municipality's houses, for each ward
        _AREA.in_muni = np.eye(_AREA.muni_idx.max() + 1)[_AREA.muni_idx]          # (N, municipalities)
        # seen `unseen_seen_share` of its houses, with a linear fade. "isolation": "equal" times a weight for the
        # ground cost from the nearest start place (isolation_weights, one set for each road state).
        # municipality, its access hours to the power `isolation_exponent` (isolation_power_weights). The exponent 0
        # gives "houses".
        _AREA.unseen_mode = str(M.get("unseen_mode", "houses"))
        if _AREA.unseen_mode not in ("houses", "equal", "isolation", "isolation_power"):
            raise SystemExit(f"STOP: multi_team.unseen_mode is {_AREA.unseen_mode!r}; valid: houses, equal, isolation, isolation_power")
        _AREA.unseen_seen_share = float(M.get("unseen_seen_share", 0.2))
        _AREA.isolation_exponent = float(M.get("isolation_exponent", 1.0))
        _AREA.isolation_floor_hours = float(M.get("isolation_floor_hours", 1.0))
        _AREA.weights = {"mixed": (1.0 - a) * n + a * comm, "houses": n, "communities": comm}
        _AREA.n_score = _AREA.weights["mixed"]
        _AREA.no_path_access_hours = _AREA.world.get("score.no_ground_path_access_hours")
        # the place table, with the load check of A01 rule 12. `area.landing` stays the sorted cost rows of the
        # landing places (world.attach), because old scripts read it.
        rows = _AREA.world.get("aircraft.rows")
        rules = {_AREA.world.aircraft_rule(r) for r in rows}
        _AREA.fleet = None
        if "old" not in rules:
            _AREA.fleet = heli.fleet_from_area(_AREA)
            _AREA.load_check = _AREA.fleet.load_check()
            return _AREA
        # A world of the old flight rule (the reference world of step 1): the area keeps the two old arrays for the
        # tests of step 1, and MultiCampaign stops ("use the frozen code of step 0").
        if len(rows) != 1:
            raise SystemExit("STOP: the old flight rule supports exactly one aircraft")
        air = rows[0]
        xy = _AREA.point_xy_km[_AREA.landing]
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        base = d[:, _AREA.base_slot[0]]                                  # the landing place of the helicopter base
        _AREA.air_team = air["team_fixed_hours"] + air["risk_factor"] * d / air["speed_kmh"]      # budget hours that a flight costs the team
        _AREA.air_pool = (base[:, None] + d + base[None, :]) / air["speed_kmh"]   # flight hours from the pool: base, pick-up, landing, base
        np.fill_diagonal(_AREA.air_team, np.inf)
    return _AREA


def train_val_states() -> tuple:
    """The training and the validation road states of road_damage.split (both of the kind train)."""
    spec = get_area().world
    (k1, train_ids), (k2, val_ids) = world.split_states(spec, "training"), world.split_states(spec, "validation")
    if k1 != "train" or k2 != "train":
        raise SystemExit("STOP: the old campaign code reads the training and the validation states from the tables of the kind train")
    return train_ids, val_ids


def test_states() -> list:
    """The test road states of road_damage.split (the kind test)."""
    kind, ids = world.split_states(get_area().world, "test")
    if kind != "test":
        raise SystemExit("STOP: the old campaign code reads the test states from the tables of the kind test")
    return [int(k) for k in ids]


def main_starts(area, b: int) -> np.ndarray:
    """(b, K) start rows of the main start set of the world (teams.main_start): today all teams at Kathmandu."""
    return np.tile(area.start_rows[area.world.get("teams.main_start")], (b, 1))


def load_costs(kind: str, ids) -> np.ndarray:
    """Cost tables of road states, with the documented disruptions of 2015 (DEVIATIONS.md, E12).

    The files come from road_damage.folder and road_damage.file_pattern of the world. Each access set of the world
    (area.access_sets: a mask of the points of a cost table and a minimum of ground hours) applies to each table."""
    area = get_area()
    folder = area.world.file("road_damage.folder")
    if (folder / "points.parquet").exists():
        # column unit of points.parquet (a landing row inside an access set is inside it), as float64.
        import cost_tables
        cost = cost_tables.load_costs(folder, kind, ids, area.world.raw["access_rules"], dtype="float64",
                                      file_pattern=area.world.get("road_damage.file_pattern"))
        if cost.shape[1] != area.n_points:
            raise SystemExit(f"STOP: a cost table has {cost.shape[1]} points, area.n_points is {area.n_points}")
        return cost
    cost = np.stack([np.load(world.table_path(area.world, kind, k)) for k in ids]).astype("float64")
    for j, (inside, low) in enumerate(area.access_sets):
        if len(inside) != cost.shape[1]:
            raise SystemExit(f"STOP: access set {j} has {len(inside)} points, a cost table has {cost.shape[1]}")
        if not inside.any():
            raise SystemExit(f"STOP: access set {j} has no unit")
        cost[:, np.ix_(inside, ~inside)[0], np.ix_(inside, ~inside)[1]] = np.maximum(cost[:, inside][:, :, ~inside], low)
        cost[:, np.ix_(~inside, inside)[0], np.ix_(~inside, inside)[1]] = np.maximum(cost[:, ~inside][:, :, inside], low)
    return cost


def isolation_weights(area, cost: np.ndarray) -> np.ndarray:
    """Weight of each municipality in the "isolation" form, for each road state of `cost` (B, N + 1, N + 1).

    The weight is the lowest ground cost from any of the reference places (area.places) to any ward of the municipality, divided by
    the median over the municipalities, cut to the range 0.5 to 4, then scaled so that the mean over the
    municipalities is 1. Shape (B, municipalities)."""
    n_w = len(area.n)
    h_ward = cost[:, area.places, :n_w].min(axis=1)                                                     # (B, N)
    h = np.where(area.in_muni.astype(bool)[np.newaxis], h_ward[:, :, np.newaxis], np.inf).min(axis=1)  # (B, M)
    w = np.clip(h / np.median(h, axis=1, keepdims=True), 0.5, 4.0)
    return w / w.mean(axis=1, keepdims=True)


def isolation_power_weights(area, cost: np.ndarray) -> np.ndarray:
    """Weight of each municipality in the "isolation_power" form, for each road state of `cost` (B, N + 1, N + 1).

    The access hours of a ward are the lowest ground cost from any of the reference places (area.places) to the ward. The access
    hours of a municipality are the mean over its wards, weighted by the houses of the wards. A ward with no ground
    path gets the access hours `area.no_path_access_hours` (S5-1), if the world has the key. The weight is
    max(access hours, `isolation_floor_hours`) to the power `isolation_exponent`, divided by the mean of that value
    over the municipalities. The mean weight is 1. The exponent 0 gives the weight 1. Shape (B, municipalities)."""
    h_ward = cost[:, area.places, : len(area.n)].min(axis=1)                                # (B, N)
    # score.no_ground_path_access_hours. The test uses isfinite, so no term subtracts two infinite values.
    low = getattr(area, "no_path_access_hours", None)
    if low is not None:
        h_ward = np.where(np.isfinite(h_ward), h_ward, float(low))
    h = (h_ward * area.unseen_w) @ area.in_muni                                              # (B, M), unseen_w is the house share of a ward
    w = np.maximum(h, area.isolation_floor_hours) ** area.isolation_exponent
    if not np.isfinite(w).all():
        raise ValueError("isolation_power: a ward has no ground path from a start place in this cost table")
    return w / w.mean(axis=1, keepdims=True)


def unseen_units(area, open_wards: np.ndarray, iso_w: np.ndarray = None) -> np.ndarray:
    """Charge units of each municipality for the open wards `open_wards` (..., N). Shape (..., municipalities).

    The charge in equivalent houses per hour is `area.unknown_cost` times the sum over the municipalities. The sum
    is 110 at hour 0 in every form. `iso_w` (..., municipalities) is the weight of each municipality; the
    "isolation" and "isolation_power" forms need it."""
    unseen = (open_wards * area.unseen_w) @ area.in_muni                       # unseen share of the houses of each municipality
    if area.unseen_mode == "houses":
        return unseen
    if area.unseen_mode == "isolation_power":                                  # the "houses" form times the weight
        if iso_w is None:
            raise ValueError("the isolation_power form of the charge needs the weights of the municipalities (iso_w)")
        return unseen * iso_w
    units = np.maximum(0.0, 1.0 - (1.0 - unseen) / area.unseen_seen_share)
    if area.unseen_mode == "isolation":
        if iso_w is None:
            raise ValueError("the isolation form of the charge needs the weights of the municipalities (iso_w)")
        units = units * iso_w
    return units


def ward_charge(area, open_wards: np.ndarray, iso_w: np.ndarray = None) -> np.ndarray:
    """Charge units that a complete survey of each open ward removes now. Shape (..., N), zero for a closed ward."""
    if area.unseen_mode == "houses":
        return area.unseen_w * open_wards
    if area.unseen_mode == "isolation_power":                                  # the house share of the ward times the weight
        if iso_w is None:
            raise ValueError("the isolation_power form of the charge needs the weights of the municipalities (iso_w)")
        return area.unseen_w * open_wards * (iso_w @ area.in_muni.T)
    unseen = ((open_wards * area.unseen_w) @ area.in_muni) @ area.in_muni.T    # unseen share of the municipality of each ward
    before = np.maximum(0.0, 1.0 - (1.0 - unseen) / area.unseen_seen_share)
    after = np.maximum(0.0, 1.0 - (1.0 - unseen + area.unseen_w) / area.unseen_seen_share)
    fall = (before - after) * open_wards
    if area.unseen_mode == "isolation":
        if iso_w is None:
            raise ValueError("the isolation form of the charge needs the weights of the municipalities (iso_w)")
        fall = fall * (iso_w @ area.in_muni.T)
    return fall


class MultiCampaign:
    """A batch of B campaigns. Each has K teams on the full map, and the helicopter world of build step 5.

    A row above N - 1 of the cost table is an own point of a place (a team start, a landing row). The helicopter world
    (src/heli.py) gives each ward 1 + 2H transports: index 0 is the ground trip, 1 + h a new job with helicopter h, and
    1 + H + h a join of the last booked job of helicopter h (A02 rule 3). `options()` gives the quote of each option,
    `step(action, transport)` books it, and `_select()` applies the end rule and the wait of A13 rule 5.

    Source: results/world_build/plan_step5_helicopter_world.md, sections 2.2, 3.4, 4, 5 and 6, with the corrections
    S5-1 to S5-14, and the hold of DEVIATIONS.md E31 J8."""

    def __init__(self, area, cost: np.ndarray, y: np.ndarray, starts: np.ndarray, helicopter_hours=None, min_saving=None,
                 road_ids=None, flight_cache=None, persons=None, fleet=None, max_hours_to_boarding=None):
        self.b, self.n_w = len(y), y.shape[1]
        # The team count and the budget hours of a team are values of the campaign object: the columns of `starts`,
        # and the module value T (clock.budget_hours of the world after the overrides) at this moment.
        self.K, self.T = starts.shape[1], float(T)
        self.n, self.survey, self.cost, self.y = area.n_score, area.survey, cost, y
        self.alt = {k: area.weights[k] for k in ("houses", "communities")}     # the two pure scores, for the report
        self.area, self.in_muni = area, area.in_muni                             # (N, municipalities)
        self.unknown_cost, self.unseen_w = area.unknown_cost, area.unseen_w
        weights_of = {"isolation": isolation_weights, "isolation_power": isolation_power_weights}.get(area.unseen_mode)
        self.iso_w = None if weights_of is None else weights_of(area, cost)                          # (B, municipalities)
        self.area_alt = {k: np.zeros(self.b) for k in list(self.alt) + ["map", "unseen_municipalities", "unseen_units"]}
        self.e_prev_alt = None
        # The helicopter world (step 5). A world of the old flight rule has no fleet: its campaigns need the frozen code.
        fleet = getattr(area, "fleet", None) if fleet is None else fleet
        if fleet is None:
            raise SystemExit("STOP: old flight rule: use the frozen code of step 0")
        self.fleet, self.H = fleet, fleet.H
        self.landing = fleet.pt                                                    # cost-table point of each landing row
        if helicopter_hours is None:
            helicopter_hours = float(area.world.get("aircraft.helicopter_hours"))
        if min_saving is None:
            if fleet.H:
                raise SystemExit("STOP: MultiCampaign needs min_saving (the flight threshold of H-S1 of the method) in a "
                                 "world with aircraft (step 5, S5-6)")
            min_saving = 0.0
        self.min_saving = np.broadcast_to(np.asarray(min_saving, dtype="float64"), (self.b,)).copy()
        # The booking limit of S5-7 (result C1 of step 4): a new job exists only if its boarding starts at most this many
        lim = np.inf if max_hours_to_boarding is None else max_hours_to_boarding
        self.limit = np.broadcast_to(np.asarray(lim, dtype="float64"), (self.b,)).copy()
        self.limit[np.isnan(self.limit)] = np.inf
        self.tab = heli.tables_for(fleet, cost, self.n_w, road_ids, flight_cache)            # the static table of H-S5
        self.persons = (np.full((self.b, self.K), fleet.persons, dtype="int16") if persons is None
                        else np.broadcast_to(np.asarray(persons, dtype="int16"), (self.b, self.K)).copy())
        # The team list of a job has seats // (the smallest persons of a team) columns, so that each join that
        # options() gives can be booked (review of step 5, RV3).
        seats_max = int(fleet.seats.max()) if fleet.H else 1
        self.heli = heli.HeliState(fleet, self.b, helicopter_hours,
                                   C=max(1, seats_max // max(1, int(self.persons.min()))))
        self.cut = heli.cut_points(fleet, cost)
        self.starts = starts.copy()                                # (B, K) the start point of each team
        self.pos = starts.copy()                                   # (B, K) ward index, or a place point
        self.clock = np.zeros((self.b, self.K))
        self.active = np.ones((self.b, self.K), dtype=bool)
        self.waits = np.zeros((self.b, self.K), dtype=bool)        # the state "waits" of A13 rule 5
        self.wake_at = np.full((self.b, self.K), np.inf)           # hour of the next event for a team that waits
        self.wait_from = np.full((self.b, self.K), np.nan)         # start hour of the present wait
        self.wait_hours = np.zeros((self.b, self.K))               # hours of the waits that ended with a decision
        self.wait_count = np.zeros((self.b, self.K), dtype="int32")
        self.wait_end_hours = np.zeros((self.b, self.K))           # hours of a wait that ended with the end of the team
        self.ended_waiting = np.zeros((self.b, self.K), dtype=bool)
        self.team_job = np.full((self.b, self.K), -1, dtype="int32")
        self.hold = np.zeros((self.b, self.K))
        self.hold_count = np.zeros(self.b, dtype="int32")          # the holds that started
        self.last_hour = np.zeros(self.b)
        self.done_at = np.full((self.b, self.n_w), np.inf)         # hour when the survey of a ward is complete
        self.rows = np.arange(self.b)
        self.t_prev = np.zeros(self.b)
        self.e_prev = None
        self.area_under = {f: np.zeros(self.b) for f in FACTORS}   # integral of the error over time, for each factor
        self.e_prev_f = None
        self.history = [[] for _ in range(self.b)]                 # (hour, error with the main factor, wards with a complete survey)
        self.routes = [[[] for _ in range(self.K)] for _ in range(self.b)]
        self._opt = None
        self._selected = False
        self._select()

    # ----- the order mask (S5-3) and the quote of each option (section 4) -----

    def order_mask(self):
        """The mask of the orders of the coordinator: (B, N) or (B, 1 + 2H, N), or None. Study 1 has no order, thus
        None. Step 12 fills it. `options()` applies it before the standard transport, so `feasible()`, `_select()`,
        the standard transport and the planner read one mask (S5-3)."""
        return None

    def options(self) -> dict:
        """The quote of each option for each ward, for the team that decides (the dictionary Q of section 4.1). The
        result is cached until the next `_select()`."""
        if self._opt is None:
            k = self.team
            self.heli.hh_hold[:] = self.hold.sum(axis=1) - self.hold[self.rows, k]
            self._opt = heli.options_batch(self.fleet, self.tab, self.heli, self.cost, self.now, self.pos[self.rows, k],
                                           self.persons[self.rows, k], self.survey, self.T, ~np.isfinite(self.done_at),
                                           self.live, self.min_saving, extra_mask=self.order_mask(), cut=self.cut,
                                           limit=self.limit)
        return self._opt

    def trip(self) -> tuple:
        """The old result (section 4.7): hours of the standard transport from now, flight used, the pick-up row and
        the landing row of the selected flight (for a join the rows of the booked job), and its added helicopter hours.
        Each has the shape (B, N)."""
        Q, H = self.options(), self.H
        std = Q["std"].astype("int64")
        r = self.rows[:, None]
        j = np.arange(self.n_w)[None]
        with np.errstate(invalid="ignore"):
            hours = Q["W"][r, std, j] - self.now[:, None]
        use = std > 0
        a = np.zeros((self.b, self.n_w), dtype="int64")
        b = np.zeros((self.b, self.n_w), dtype="int64")
        for h in range(H):
            m = std == 1 + h
            a = np.where(m, Q["a"][:, h], a)
            b = np.where(m, Q["b"][:, h], b)
            m = std == 1 + H + h
            a = np.where(m, np.maximum(self.heli.lj_a[:, h], 0)[:, None], a)
            b = np.where(m, np.maximum(self.heli.lj_b[:, h], 0)[:, None], b)
        return hours, use, a, b, Q["hh"][r, std, j]

    def travel(self) -> np.ndarray:
        """Hours from the deciding team to the arrival at each ward with the standard transport. Shape (B, N)."""
        return self.trip()[0]

    def feasible(self) -> np.ndarray:
        """A ward is possible if one option exists, the ward is open and the trip plus the survey fit (A13 rule 3)."""
        return self.options()["ok"].any(axis=1) & self.live[:, np.newaxis]

    def revealed(self) -> np.ndarray:
        return self.done_at <= self.now[:, np.newaxis] + 1e-9

    def _others_mask(self) -> np.ndarray:
        """(B, K, 1): true for the team that decides, a team that ended and a team that waits (not active here)."""
        me = np.arange(self.K)[np.newaxis] == self.team[:, np.newaxis]
        return (me | ~self.active | self.waits)[:, :, np.newaxis]

    def others(self) -> np.ndarray:
        """Lowest travel cost from any other team to each ward (for the policy input). A team that waits does not count."""
        c = self.cost[self.rows[:, np.newaxis], self.pos, : self.n_w]            # (B, K, N)
        return np.where(self._others_mask(), np.inf, c).min(axis=1)

    def others_ready(self) -> np.ndarray:
        """Earliest hours from now at which another team can arrive at each ward: the time until that team is free,
        plus its ground trip from the ward where it goes. Shape (B, N). Infinite if no other team is active."""
        c = self.cost[self.rows[:, np.newaxis], self.pos, : self.n_w]            # (B, K, N)
        c = c + np.maximum(self.clock - self.now[:, np.newaxis], 0.0)[:, :, np.newaxis]
        return np.where(self._others_mask(), np.inf, c).min(axis=1)

    # ----- the next team, the wait and the end (section 5.3, A13 rule 5) -----

    def _next_start(self, now: np.ndarray) -> np.ndarray:
        """The next start hour of an aircraft after `now` and below the team hours T, or infinite (rule 3 of 5.3)."""
        sh = self.fleet.start_hour
        later = (sh[np.newaxis] > now[:, np.newaxis] + 1e-9) & (sh[np.newaxis] < self.T)
        return np.where(later, sh[np.newaxis], np.inf).min(axis=1, initial=np.inf)

    def _fits_later(self, rr: np.ndarray) -> np.ndarray:
        """Part 1 of A13 rule 5 for the team that decides in the campaigns `rr`: an open ward fits with the fastest
        option that the fixed rules permit (the ground trip, or a flight with zero wait), now or later.

        The flight part uses only the aircraft with a start hour below T and the seats for the team (rule 1 of 5.3). A
        pair (pick-up row a, ward j) of an aircraft type counts only if the amount of the budget pays its leg and its
        hold, `leg_b[t, a, j]` (rule 2, tested for each pair, review of step 5). The empty leg is 0 or more, so the
        test is a lower bound. An infinite ground trip never fits (rule 4)."""
        fl, n_w = self.fleet, self.n_w
        k, now = self.team[rr], self.now[rr]
        p = self.pos[rr, k]
        trip = self.cost[rr, p, :n_w].copy()                                                 # (n, N)
        if fl.H and fl.L:
            per = self.persons[rr, k]
            avail = self.heli.hh_left[rr] - (self.hold[rr].sum(axis=1) - self.hold[rr, k])
            to_a = self.cost[rr[:, None], p[:, None], fl.pt[None]]                            # (n, L)
            for t in range(fl.T):
                hs = np.nonzero(fl.type_of == t)[0]
                ok = ((fl.start_hour[hs][None] < self.T) & (fl.seats[hs][None] >= per[:, None])).any(axis=1)
                if ok.any():
                    pay = self.tab["leg_b"][rr, t] <= avail[:, None, None] + 1e-9                # (n, L, N)
                    flight = np.where(pay, to_a[:, :, None] + self.tab["tail"][rr, t], np.inf).min(axis=1)
                    if "leg_b2" in self.tab:                                                 # S5-8: the second landing row
                        pay2 = self.tab["leg_b2"][rr, t] <= avail[:, None, None] + 1e-9
                        flight = np.minimum(flight, np.where(pay2, to_a[:, :, None] + self.tab["tail2"][rr, t], np.inf).min(axis=1))
                    trip = np.where(ok[:, None], np.minimum(trip, flight), trip)
        open_w = ~np.isfinite(self.done_at[rr])
        return (open_w & (trip + self.survey[None] <= (self.T - now)[:, None] + 1e-9)).any(axis=1)

    def wake(self, rows, hour) -> None:
        """An event in the campaigns `rows` at `hour`: each team that waits decides again at that hour (A13 rule 5)."""
        rows = np.asarray(rows, dtype="int64")
        if len(rows) == 0:
            return
        hour = np.broadcast_to(np.asarray(hour, dtype="float64"), rows.shape)
        w = self.waits[rows] & self.active[rows]
        self.wake_at[rows] = np.where(w, np.minimum(self.wake_at[rows], hour[:, None]), self.wake_at[rows])

    def _end(self, rows, teams, hour) -> None:
        """The teams end. A team in the state "waits" adds the hours of its wait to `wait_end_hours`. A team with a
        hold keeps it: the hold ends only with a flight out or at the end of the campaign (plan of step 5,
        "Corrections for E31", item 1). Thus the end of a team is no event for the teams that wait."""
        rows, teams = np.asarray(rows, dtype="int64"), np.asarray(teams, dtype="int64")
        if len(rows) == 0:
            return
        hour = np.broadcast_to(np.asarray(hour, dtype="float64"), rows.shape)
        wf = self.wait_from[rows, teams]
        m = np.isfinite(wf)
        self.wait_end_hours[rows[m], teams[m]] += np.maximum(np.minimum(self.T, hour[m]) - wf[m], 0.0)
        self.ended_waiting[rows[m], teams[m]] = True
        self.wait_from[rows, teams] = np.nan
        self.active[rows, teams] = False
        self.waits[rows, teams] = False
        self.wake_at[rows, teams] = np.inf

    def _select(self) -> None:
        """The next team of each campaign, with the wait and the end of A13 rule 5 (plan, section 5.3).

        The team with the lowest key decides: its clock, or for a team that waits the hour of its next event. A team
        with no possible ward waits if an open ward fits later (`_fits_later`), and ends if not. When a campaign has no
        team that can decide and no pending event, each team that waits ends."""
        while True:
            key = np.where(self.active, np.where(self.waits, self.wake_at, self.clock), np.inf)
            self.team = key.argmin(axis=1)
            tmin = key[self.rows, self.team]
            dead = ~np.isfinite(tmin) & self.active.any(axis=1)
            for i in np.nonzero(dead)[0]:
                kk = np.nonzero(self.active[i])[0]
                end = max(float(self.last_hour[i]), float(np.nanmax(self.wait_from[i, kk], initial=0.0)))
                self._end(np.full(len(kk), i), kk, end)
            self.live = np.isfinite(tmin)
            w = self.live & self.waits[self.rows, self.team]
            rw, kw = self.rows[w], self.team[w]
            self.clock[rw, kw] = tmin[w]
            self.waits[rw, kw] = False
            self.wake_at[rw, kw] = np.inf
            self.now = np.where(self.live, tmin, self.T)
            self._opt = None
            feas = self.options()["ok"].any(axis=1)
            stuck = self.live & ~feas.any(axis=1)
            if not stuck.any():
                self._selected = True
                return
            rr = self.rows[stuck]
            fits = self._fits_later(rr)
            r_end, r_wait = rr[~fits], rr[fits]
            self._end(r_end, self.team[r_end], self.now[r_end])
            k = self.team[r_wait]
            new = ~np.isfinite(self.wait_from[r_wait, k])
            self.wait_from[r_wait[new], k[new]] = self.clock[r_wait[new], k[new]]
            self.wait_count[r_wait[new], k[new]] += 1
            self.waits[r_wait, k] = True
            self.wake_at[r_wait, k] = self._next_start(self.now[r_wait])

    # ----- one decision (section 5.1) -----

    def step(self, action: np.ndarray, transport: np.ndarray = None) -> None:
        """The deciding team of each live campaign goes to the ward `action` with the transport `transport` (B,)
        (the index of section 4.1), or with the standard transport of H-S1 and H-S2 if `transport` is None. It stops
        with ValueError if the option is not `ok`. Rows that are not live do not change."""
        Q, fl, H = self.options(), self.fleet, self.H
        r = self.rows[self.live]
        if len(r) == 0:
            return
        k = self.team[r]
        j = np.asarray(action)[r].astype("int64")
        x = Q["std"][r, j].astype("int64") if transport is None else np.asarray(transport)[r].astype("int64")
        if ((x < 0) | (x > 2 * H)).any() or not Q["ok"][r, x, j].all():
            raise ValueError("a decision asks for an option that does not exist, a closed ward, or a trip that does not fit")
        now, pos, per = self.now[r], self.pos[r, k], self.persons[r, k]
        W, new_hold = Q["W"][r, x, j], Q["hold"][r, x, j]
        heli.count_requests(fl, self.tab, self.heli, Q, r, j, x)                              # section 6 (C7)
        job = np.full(len(r), -1, dtype="int64")
        for h in range(H):
            m = x == 1 + h
            if m.any():
                rr, jj = r[m], j[m]
                a, b = Q["a"][rr, h, jj].astype("int64"), Q["b"][rr, h, jj].astype("int64")
                out = heli.book_new(fl, self.heli, rr, h, a, b, Q["via"][rr, h, jj], Q["k"][rr, h, jj], now[m], k[m], jj,
                                    pos[m], self.cost[rr, pos[m], fl.pt[a]], self.cost[rr, fl.pt[b], jj], W[m], per[m],
                                    quote_hh=Q["hh"][rr, 1 + h, jj], hold=new_hold[m], row2=Q["row2"][rr, h, jj])
                job[m] = out["job"]
            m = x == 1 + H + h
            if m.any():
                rr, jj = r[m], j[m]
                la, lb = self.heli.lj_a[rr, h].astype("int64"), self.heli.lj_b[rr, h].astype("int64")
                out = heli.book_join(fl, self.heli, rr, h, now[m], k[m], jj, pos[m], self.cost[rr, pos[m], fl.pt[la]],
                                     self.cost[rr, fl.pt[lb], jj], W[m], per[m], hold=new_hold[m])
                job[m] = out["job"]
        # ground path keeps the hold of the team. A hold that falls is an event for the teams that wait.
        old = self.hold[r, k].copy()
        self.hold[r, k] = np.where(x > 0, new_hold, np.where(self.cut[r, j], old, 0.0))
        self.hold_count[r] += ((x > 0) & (new_hold > 0)).astype("int32")
        fell = self.hold[r, k] < old - 1e-12
        # The team.
        self.clock[r, k] = W + self.survey[j]
        self.done_at[r, j] = self.clock[r, k]
        self.pos[r, k] = j
        self.team_job[r, k] = job
        wf = self.wait_from[r, k]
        m = np.isfinite(wf)
        self.wait_hours[r[m], k[m]] += now[m] - wf[m]
        self.wait_from[r, k] = np.nan
        for i, kk, aa in zip(r, k, j):
            self.routes[i][kk].append(int(aa))
        self.last_hour[r] = now
        # Events: a booked new job (and a hold that falls) wakes each team that waits (A13 rule 5).
        ev = (x >= 1) & (x <= H) | fell
        self.wake(r[ev], now[ev])
        self._select()

    # ----- copies, the old properties, the score and the report -----

    def copies(self, y: np.ndarray) -> "MultiCampaign":
        """Copies of this campaign (one campaign) in its present state, one for each damage map in `y`."""
        import copy
        b = len(y)
        new = copy.copy(self)
        new.b, new.y, new.rows = b, y.copy(), np.arange(b)
        new.cost = np.broadcast_to(self.cost[0], (b,) + self.cost.shape[1:])
        new.tab = {key: np.broadcast_to(v[0], (b,) + v.shape[1:]) for key, v in self.tab.items()}
        new.cut = np.broadcast_to(self.cut[0], (b,) + self.cut.shape[1:])
        new.iso_w = None if self.iso_w is None else np.broadcast_to(self.iso_w[0], (b,) + self.iso_w.shape[1:])
        new.heli = self.heli.take(np.zeros(b, dtype="int64"))
        for name in ("starts", "pos", "clock", "active", "done_at", "t_prev", "persons", "waits", "wake_at", "wait_from",
                     "wait_hours", "wait_count", "wait_end_hours", "ended_waiting", "team_job", "hold", "hold_count",
                     "last_hour", "min_saving", "limit"):
            setattr(new, name, np.repeat(getattr(self, name)[:1], b, axis=0).copy())
        new.area_under = {f: np.zeros(b) for f in FACTORS}
        new.e_prev_f, new.e_prev_alt = None, None
        new.area_alt = {k: np.zeros(b) for k in self.area_alt}
        new.history = [[] for _ in range(b)]
        new.routes = [[[] for _ in range(self.K)] for _ in range(b)]
        new._opt = None
        new._select()
        return new

    @property
    def pool(self) -> np.ndarray:
        """The helicopter hours left of each campaign (B,), a copy. Write with the setter (finding 10)."""
        return self.heli.hh_left.copy()

    @pool.setter
    def pool(self, value) -> None:
        """Set the helicopter hours of each campaign before the first job. It stops with RuntimeError after a booked
        job, it sets `hh_start` and `hh_left`, it clears the cache and it runs the selection again."""
        if (self.heli.job_n > 0).any():
            raise RuntimeError("the helicopter hours of a campaign change only before its first job")
        v = np.broadcast_to(np.asarray(value, dtype="float64"), (self.b,))
        self.heli.hh_start[:] = v
        self.heli.hh_left[:] = v
        self._opt = None
        if self._selected:
            self._select()

    def flights_of(self, i: int) -> list:
        """The old list of campaign i from the ride table: (hour of the request, team, point of the pick-up row,
        point of the landing row, ward, added helicopter hours)."""
        st, pt = self.heli, self.fleet.pt
        out = []
        for r in range(int(st.ride_n[i])):
            jb = int(st.ride_job[i, r])
            out.append((float(st.ride_t[i, r]), int(st.ride_team[i, r]), int(pt[st.job_a[i, jb]]),
                        int(pt[st.job_b[i, jb]]), int(st.ride_ward[i, r]), float(st.ride_hh[i, r])))
        return out

    @property
    def flights(self) -> list:
        """The old list of each campaign (see `flights_of`). Old scripts read it."""
        return [self.flights_of(i) for i in range(self.b)]

    def observe(self, mean: np.ndarray, std: np.ndarray, until: np.ndarray = None) -> np.ndarray:
        """Give the map for the wards with a complete survey at `self.now`. Returns the reward of the last interval."""
        t = self.now if until is None else until
        open_wards = ~(self.done_at <= t[:, np.newaxis] + 1e-9)
        e_f = {f: house_error(self.y, mean, std, self.n, open_wards, f) for f in FACTORS}
        e_alt = {k: house_error(self.y, mean, std, w, open_wards, F0) for k, w in self.alt.items()}
        unseen = (open_wards * self.unseen_w).sum(axis=1)       # sum over municipalities of the unseen share of houses (110 at hour 0)
        units = unseen_units(self.area, open_wards, self.iso_w).sum(axis=-1)   # charge units of the form in use (110 at hour 0)
        e_alt["map"], e_alt["unseen_municipalities"], e_alt["unseen_units"] = e_f[F0].copy(), unseen.astype("float64"), units
        e_f = {f: e + self.unknown_cost * units for f, e in e_f.items()}
        if RECORD is not None and self.b == 1:
            RECORD.append((float(t[0]), np.array(mean[0], dtype="float64"), np.array(std[0], dtype="float64"), open_wards[0].copy()))
        reward = np.zeros(self.b)
        if self.e_prev_f is not None:
            dt = t - self.t_prev
            for f in FACTORS:
                self.area_under[f] += self.e_prev_f[f] * dt
            for k in self.area_alt:
                self.area_alt[k] += self.e_prev_alt[k] * dt
            reward = -self.e_prev_f[F0] * dt / (self.n.sum() * self.T)
        for i in range(self.b):
            self.history[i].append((float(t[i]), float(e_f[F0][i]), int((~open_wards[i]).sum())))
        self.e_prev_f, self.e_prev_alt, self.t_prev = e_f, e_alt, t.copy()
        return reward

    def score(self, factor: float = F0, weights: str = "mixed") -> np.ndarray:
        """Mean over the campaign of the map error plus the cost of the unseen houses, in equivalent houses (lower is
        better). Other `weights`: "map" (map error only), "houses", "communities" (the pure map errors),
        "unseen_municipalities" (time mean of the sum over municipalities of the unseen share of houses; 110 = all unseen),
        "unseen_units" (time mean of the charge units of the form in use, `multi_team.unseen_mode`; 110 = all unseen)."""
        return (self.area_under[factor] if weights == "mixed" else self.area_alt[weights]) / self.T

    def no_access_wards(self, i: int) -> int:
        """The wards of campaign i with no option at all: no ground path from the reference places (the test of A11) and
        no landing row that reaches the ward on the ground (S5-14 item 2). The reference places are `fleet.ref_pts`,
        else `area.places`, else the start points of the teams."""
        fl = self.fleet
        ref = fl.ref_pts if fl.ref_pts is not None else getattr(self.area, "places", None)
        ref = np.unique(self.starts[i]) if ref is None or len(ref) == 0 else np.asarray(ref, dtype="int64")
        ground = ~np.isfinite(self.cost[i][ref, : self.n_w]).any(axis=0)
        fly = np.isfinite(self.tab["tail"][i]).any(axis=(0, 1)) if (fl.H and fl.L) else np.zeros(self.n_w, dtype=bool)
        return int((ground & ~fly).sum())

    def report(self, i: int) -> dict:
        out = {"flights": self.flights_of(i), "pool_left": float(self.heli.hh_left[i]),
               "score": {f: float(self.score(f)[i]) for f in FACTORS},
               **{f"score_{k}": float(self.score(weights=k)[i]) for k in self.area_alt}}
        out.update(heli.report(self.fleet, self.heli, i, self.T))
        out.update({"teams_that_waited": int((self.wait_count[i] > 0).sum()), "waits": int(self.wait_count[i].sum()),
                    "wait_hours": float(self.wait_hours[i].sum()), "teams_ended_waiting": int(self.ended_waiting[i].sum()),
                    "wait_end_hours": float(self.wait_end_hours[i].sum()), "holds": int(self.hold_count[i]),
                    "no_access_wards": self.no_access_wards(i)})
        # end. A hold of 2 x the air hours to the fuel place does not always pay the real flight out.
        ended = ~self.active[i]
        out.update({"teams_ended_in_piece": int((ended & self.cut[i, self.pos[i]]).sum()),
                    "hold_hours_at_end": float(self.hold[i].sum())})
        return out


# ---------------------------------------------------------------------------
# GORKHA: placement policy and routing policy
# ---------------------------------------------------------------------------

class Router(nn.Module):
    """Attention encoder over the wards and a pointer decoder (Kool et al.), with a value head."""

    def __init__(self, x_dim: int, n_places: int = None):
        super().__init__()
        n_places = len(get_area().places) if n_places is None else int(n_places)     # the reference places of the world
        d = P["d_model"]
        # Ward input: x, estimate (mean, std), survey complete, team on the way, log(n), cost from the deciding
        # team, survey time, lowest cost from another team.
        self.embed = nn.Linear(x_dim + 8, d)
        layer = nn.TransformerEncoderLayer(d, P["heads"], P["feed_forward"], dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, P["layers"], enable_nested_tensor=False)
        self.kathmandu = nn.Parameter(torch.zeros(d))          # the vector of a team that is not at a unit (old name of an old method)
        self.context = nn.Linear(2 * d + 3, d)
        self.glimpse = nn.MultiheadAttention(d, P["heads"], batch_first=True)
        self.query, self.key = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.value = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        # Placement: one score for each reference place of the world (area.places).
        self.place = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 1))
        self.place_bias = nn.Parameter(torch.zeros(n_places))

    def forward(self, ward, pos, scalars, feasible) -> tuple:
        """Log-probability of each ward as the next ward of the deciding team, and the state value."""
        d = P["d_model"]
        h = self.encoder(self.embed(ward))
        n = h.shape[1]
        here = torch.where((pos < n).unsqueeze(-1), h[torch.arange(len(h), device=h.device), pos.clamp(max=n - 1)],
                           self.kathmandu.expand(len(h), -1))
        ctx = self.context(torch.cat([h.mean(dim=1), here, scalars], dim=-1))
        glimpse, _ = self.glimpse(ctx.unsqueeze(1), h, h, key_padding_mask=~feasible, need_weights=False)
        logit = (self.query(glimpse) @ self.key(h).transpose(1, 2)).squeeze(1) / math.sqrt(d)
        logit = 10.0 * torch.tanh(logit)
        return torch.log_softmax(logit.masked_fill(~feasible, float("-inf")), dim=-1), self.value(ctx).squeeze(-1)

    def place_logits(self, feats: torch.Tensor) -> torch.Tensor:
        return self.place(feats).squeeze(-1) + self.place_bias


def place_features(area, cost: np.ndarray, prior: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Features of each reference place (area.places) for each campaign: (B, places, 4)."""
    c = cost[:, area.places, : len(area.n)]                                     # (B, 12, N)
    houses = prior * area.n_score[np.newaxis]                                   # expected destroyed houses, with the score weights
    near = (houses[:, np.newaxis] / (1.0 + c)).sum(axis=2) / houses.sum(axis=1)[:, np.newaxis]
    within = ((c <= 6.0) * houses[:, np.newaxis]).sum(axis=2) / houses.sum(axis=1)[:, np.newaxis]
    return np.stack([near * 5.0, within, np.median(c, axis=2) / 10.0, counts / K], axis=-1).astype("float32")


def place_teams(policy, area, cost, prior, greedy: bool) -> tuple:
    """Place the K teams one after the other. Returns the start places (B, K) and the sum of the log-probabilities."""
    b = len(cost)
    counts = np.zeros((b, len(area.places)))
    starts = np.zeros((b, K), dtype="int64")
    logp = torch.zeros(b, device=DEVICE)
    for k in range(K):
        logits = policy.place_logits(torch.as_tensor(place_features(area, cost, prior, counts), device=DEVICE))
        dist = torch.distributions.Categorical(logits=logits)
        choice = logits.argmax(dim=-1) if greedy else dist.sample()
        logp = logp + dist.log_prob(choice)
        c = choice.cpu().numpy()
        counts[np.arange(b), c] += 1
        starts[:, k] = area.places[c]
    return starts, logp


def ward_inputs(env: MultiCampaign, area, mean, std) -> np.ndarray:
    rev = env.revealed()
    way = np.isfinite(env.done_at) & ~rev
    extra = np.stack([mean, std, rev, way, np.broadcast_to(np.log(area.n) / 8.0, mean.shape), np.minimum(env.travel(), 60.0) / 10.0,
                      np.broadcast_to(area.survey / 10.0, mean.shape), np.minimum(env.others(), 60.0) / 10.0], axis=-1)
    return np.concatenate([np.broadcast_to(area.x, (env.b,) + area.x.shape), extra], axis=-1).astype("float32")


def estimate(tnp_model, area, env: MultiCampaign) -> tuple:
    import tnp
    rev = env.revealed()
    x = np.broadcast_to(area.x, (env.b,) + area.x.shape)
    return tnp.predict(tnp_model, x, env.y * rev, rev, np.ones_like(rev))


def final_observe(env: MultiCampaign, predict) -> None:
    """After the last decision: the surveys in progress become complete, then the map holds until hour env.T."""
    last = np.where(np.isfinite(env.done_at), env.done_at, 0.0).max(axis=1)
    env.now = np.maximum(last, env.t_prev)
    mean, std = predict(env)
    env.observe(mean, std, until=env.now)
    env.observe(mean, std, until=np.full(env.b, env.T))


def run(env: MultiCampaign, policy, predict, area, greedy: bool, keep: bool = False, teacher: bool = False, hook=None) -> tuple:
    """Run campaigns to the end. `predict(env)` gives the map. With `teacher`, each team goes to the nearest ward.

    `hook(env)` is called before each decision. It can train the estimators and the policy again
    (learning during the campaign) and can return a new policy.
    """
    store = []
    mean, std = predict(env)
    env.observe(mean, std)
    while env.live.any():
        if hook is not None:
            changed = hook(env)
            if changed is not None:
                policy = changed
                mean, std = predict(env)
        ward = ward_inputs(env, area, mean, std)
        feas = env.feasible()
        feas_t = torch.as_tensor(feas, device=DEVICE)
        feas_t[~torch.as_tensor(env.live, device=DEVICE), 0] = True
        pos = env.pos[env.rows, env.team]
        scalars = np.stack([(env.T - env.clock[env.rows, env.team]) / env.T, env.now / env.T, env.active.sum(axis=1) / env.K],
                           axis=-1).astype("float32")
        if teacher:
            action = np.where(feas, env.travel(), np.inf).argmin(axis=1)
        else:
            with torch.no_grad():
                logp, _ = policy(torch.as_tensor(ward, device=DEVICE), torch.as_tensor(pos, device=DEVICE),
                                 torch.as_tensor(scalars, device=DEVICE), feas_t)
            action = (logp.argmax(dim=-1) if greedy else torch.distributions.Categorical(logits=logp).sample()).cpu().numpy()
        live = env.live.copy()
        if keep:
            store.append({"ward": ward[live].astype("float16"), "pos": pos[live], "scalars": scalars[live], "feas": feas[live],
                          "action": action[live], "env": env.rows[live]})
        env.step(action)
        mean, std = predict(env)
        reward = env.observe(mean, std)
        if keep:
            store[-1]["reward"] = reward[store[-1]["env"]]
    before = env.area_under[F0].copy()
    final_observe(env, predict)
    tail = -(env.area_under[F0] - before) / (area.n.sum() * env.T)
    return store, tail


def rollout(policy, tnp_model, area, cost, y, greedy: bool, keep: bool = False, teacher: bool = False) -> tuple:
    """Run a batch of GORKHA campaigns from hour 0 with the transformer as the estimator (no learning in the campaign)."""
    predict = lambda e: estimate(tnp_model, area, e)
    with torch.no_grad():
        prior_env = MultiCampaign(area, cost, y, main_starts(area, len(y)))
        prior, _ = predict(prior_env)
        starts, place_logp = place_teams(policy, area, cost, prior, greedy)
    env = MultiCampaign(area, cost, y, starts)
    store, tail = run(env, policy, predict, area, greedy, keep, teacher)
    return env, store, tail, (starts, place_logp)


def update_policy(policy, opt, store: list, tail: np.ndarray, rng, imitate: bool = False, stay_near: float = 0.0) -> None:
    """One gradient step of the routing policy from the stored decisions of a batch of campaigns."""
    togo = tail.copy()
    for st in reversed(store):
        togo[st["env"]] += st["reward"]
        st["togo"] = togo[st["env"]].copy()
    flat = {k: np.concatenate([st[k] for st in store]) for k in ("ward", "pos", "scalars", "feas", "action", "togo")}
    order = rng.permutation(len(flat["action"]))
    for c0 in range(0, len(order), P["replay_batch"]):
        i = order[c0:c0 + P["replay_batch"]]
        logp, value = policy(torch.as_tensor(flat["ward"][i].astype("float32"), device=DEVICE),
                             torch.as_tensor(flat["pos"][i], device=DEVICE), torch.as_tensor(flat["scalars"][i], device=DEVICE),
                             torch.as_tensor(flat["feas"][i], device=DEVICE))
        g = torch.as_tensor(flat["togo"][i], dtype=torch.float32, device=DEVICE) * P["return_scale"]
        chosen = logp.gather(1, torch.as_tensor(flat["action"][i], device=DEVICE).unsqueeze(1)).squeeze(1)
        entropy = -(logp.exp() * logp.masked_fill(~torch.isfinite(logp), 0.0)).sum(dim=-1)
        if imitate:                                   # copy the teacher: cross-entropy on its choice
            loss = (-chosen + 0.5 * (g - value) ** 2).sum() / len(order)
        else:
            adv = (g - value).detach()
            if len(adv) > 1:                          # one sample has no standard deviation
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            loss = (-(adv * chosen) + 0.5 * (g - value) ** 2 - P["entropy_bonus"] * entropy).sum() / len(order)
            if stay_near > 0:                         # penalty: stay near the rule "nearest ward" (column of the travel cost)
                travel = torch.as_tensor(flat["ward"][i][:, :, -3].astype("float32"), device=DEVICE)
                feas_t = torch.as_tensor(flat["feas"][i], device=DEVICE)
                near = travel.masked_fill(~feas_t, float("inf")).argmin(dim=1)
                loss = loss - stay_near * logp.gather(1, near.unsqueeze(1)).squeeze(1).sum() / len(order)
        loss.backward()


def train() -> None:
    import tnp_full
    torch.manual_seed(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"])
    area = get_area()
    tnp_model = tnp_full.load_model()
    maps = np.load(world.active().file("maps.train")).astype("float64")
    val_maps = np.load(world.active().file("maps.validation")).astype("float64")
    train_ids, val_ids = train_val_states()
    val_cost = load_costs("train", val_ids)
    val_y = val_maps[: len(val_ids)]
    policy = Router(area.x.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(policy.parameters(), lr=P["learning_rate"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=P["lr_patience"], min_lr=P["lr_min"])
    log, best, stale, first, place_base = [], -float("inf"), 0, 1, None
    if STATE.exists():
        s = torch.load(STATE, map_location=DEVICE, weights_only=False)
        policy.load_state_dict(s["policy"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        rng.bit_generator.state = s["rng"]
        log, best, stale, first, place_base = s["log"], s["best"], s["stale"], s["epoch"] + 1, s["place_base"]
        print(f"continue at epoch {first}", flush=True)
    print(f"policy: {sum(p.numel() for p in policy.parameters()):,} parameters; device {DEVICE}", flush=True)
    t0 = time.time()
    for epoch in range(first, P["max_epochs"] + 1):
        policy.train()
        scores = []
        for _ in range(P["updates_per_epoch"]):
            ids = rng.choice(train_ids, size=P["batch_campaigns"])
            cost, y = load_costs("train", ids), maps[rng.integers(0, len(maps), size=P["batch_campaigns"])]
            imitate = epoch <= P["imitation_epochs"]
            env, store, tail, (starts, _) = rollout(policy, tnp_model, area, cost, y, greedy=False, keep=True, teacher=imitate)
            ret = -env.score() / area.n.sum()                                   # return of each campaign (higher is better)
            opt.zero_grad(set_to_none=True)
            update_policy(policy, opt, store, tail, rng, imitate)
            # Placement: REINFORCE with a moving mean of the return as the baseline.
            place_base = float(ret.mean()) if place_base is None else 0.9 * place_base + 0.1 * float(ret.mean())
            prior_env = MultiCampaign(area, cost, y, main_starts(area, len(y)))
            prior, _ = estimate(tnp_model, area, prior_env)
            counts = np.zeros((len(y), len(area.places)))
            place_logp = torch.zeros(len(y), device=DEVICE)
            lookup = {int(p): j for j, p in enumerate(area.places)}
            for k in range(K):
                logits = policy.place_logits(torch.as_tensor(place_features(area, cost, prior, counts), device=DEVICE))
                c = np.array([lookup[int(v)] for v in starts[:, k]])
                place_logp = place_logp + torch.distributions.Categorical(logits=logits).log_prob(torch.as_tensor(c, device=DEVICE))
                counts[np.arange(len(y)), c] += 1
            adv_p = torch.as_tensor((ret - place_base) * P["return_scale"], dtype=torch.float32, device=DEVICE)
            (-(adv_p * place_logp).mean()).backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            scores.append(float(env.score().mean()))
        policy.eval()
        with torch.no_grad():
            venv, _, _, (vstarts, _) = rollout(policy, tnp_model, area, val_cost, val_y, greedy=True)
        val = float(venv.score().mean())
        sched.step(-val)
        saved = -val > best + 1e-3
        stale = 0 if saved else stale + 1
        if saved:
            best = -val
            torch.save({"state": policy.state_dict(), "x_dim": area.x.shape[1], "epoch": epoch, "val_score": val}, CHECKPOINT)
        place_count = np.bincount(np.searchsorted(np.sort(area.places), vstarts.ravel()), minlength=len(area.places))
        log.append({"epoch": epoch, "train_score": float(np.mean(scores)), "val_score": val, "lr": opt.param_groups[0]["lr"],
                    "val_wards_surveyed": float(np.isfinite(venv.done_at).sum(axis=1).mean()), "minutes": (time.time() - t0) / 60})
        print(f"epoch {epoch:3d}  train score {np.mean(scores):8.0f}  validation score (greedy) {val:8.0f}"
              f"{'  (best, saved)' if saved else ''}  wards {log[-1]['val_wards_surveyed']:.0f}  lr {opt.param_groups[0]['lr']:.1e}"
              f"  {(time.time() - t0) / 60:.1f} min", flush=True)
        torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                    "log": log, "best": best, "stale": stale, "epoch": epoch, "place_base": place_base}, STATE)
        pd.DataFrame(log).to_csv(RESULTS / "multi_policy_training.csv", index=False)
        if stale >= P["stop_patience"] and opt.param_groups[0]["lr"] <= P["lr_min"] * 1.01:
            print(f"stop: no gain of the validation score in {stale} epochs at the minimum learning rate", flush=True)
            break
    print(f"best validation score {-best:.0f}", flush=True)


def finetune() -> None:
    """Second try for the reinforcement learning: start from the best router, small steps, stay near the copied rule."""
    import tnp_full
    F = P["finetune"]
    torch.manual_seed(CFG["seed"] + 1)
    rng = np.random.default_rng(CFG["seed"] + 1)
    area = get_area()
    tnp_model = tnp_full.load_model()
    maps = np.load(world.active().file("maps.train")).astype("float64")
    val_maps = np.load(world.active().file("maps.validation")).astype("float64")
    train_ids, val_ids = train_val_states()
    val_cost, val_y = load_costs("train", val_ids), val_maps[: len(val_ids)]
    policy = load_policy()
    opt = torch.optim.Adam(policy.parameters(), lr=F["learning_rate"])
    with torch.no_grad():
        venv, _, _, _ = rollout(policy, tnp_model, area, val_cost, val_y, greedy=True)
    best = float(venv.score().mean())
    print(f"start: validation score {best:.0f}", flush=True)
    log, t0 = [], time.time()
    for epoch in range(1, F["epochs"] + 1):
        policy.train()
        scores = []
        for _ in range(P["updates_per_epoch"]):
            ids = rng.choice(train_ids, size=P["batch_campaigns"])
            cost, y = load_costs("train", ids), maps[rng.integers(0, len(maps), size=P["batch_campaigns"])]
            env, store, tail, _ = rollout(policy, tnp_model, area, cost, y, greedy=False, keep=True)
            opt.zero_grad(set_to_none=True)
            update_policy(policy, opt, store, tail, rng, stay_near=F["stay_near"])
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
            scores.append(float(env.score().mean()))
        policy.eval()
        with torch.no_grad():
            venv, _, _, _ = rollout(policy, tnp_model, area, val_cost, val_y, greedy=True)
        val = float(venv.score().mean())
        saved = val < best - 1e-3
        if saved:
            best = val
            torch.save({"state": policy.state_dict(), "x_dim": area.x.shape[1], "epoch": f"finetune {epoch}", "val_score": val}, CHECKPOINT)
        log.append({"epoch": epoch, "train_score": float(np.mean(scores)), "val_score": val, "saved": saved, "minutes": (time.time() - t0) / 60})
        print(f"finetune epoch {epoch:2d}  train score {np.mean(scores):8.0f}  validation score (greedy) {val:8.0f}"
              f"{'  (best, saved)' if saved else ''}  {(time.time() - t0) / 60:.1f} min", flush=True)
        pd.DataFrame(log).to_csv(RESULTS / "multi_policy_finetune.csv", index=False)
    print(f"best validation score {best:.0f}", flush=True)


def load_policy() -> Router:
    ck = torch.load(CHECKPOINT, map_location=DEVICE)
    policy = Router(ck["x_dim"]).to(DEVICE)
    policy.load_state_dict(ck["state"])
    return policy.eval()


# ---------------------------------------------------------------------------
# Kriging teams on the full map
# ---------------------------------------------------------------------------

KRIGING = ["Kriging + Random", "Kriging + Min total variance", "Kriging + Max variance", "Kriging + Nearby clusters"]
STARTS = [s["label"] for s in world.active().get("teams.start_sets")]     # "all at Kathmandu", "one at each headquarters"


def fixed_plan_min_saving(rule: str) -> float:
    """The flight threshold of H-S1 of a fixed plan: standard_behaviours.min_saving_hours of methods/fixed_plans.yaml
    (step 5, S5-10; E30c C5)."""
    return float(world.method("fixed_plans").get("standard_behaviours.min_saving_hours")[rule])


def fixed_plan_limit(rule: str):
    """The booking limit of a fixed plan (S5-7, result C1 of step 4): standard_behaviours.max_hours_to_boarding of
    methods/fixed_plans.yaml, or None (no limit) if the method file has no such key or the value is null."""
    block = world.method("fixed_plans").get("standard_behaviours")
    value = (block.get("max_hours_to_boarding") or {}).get(rule)
    return None if value is None else float(value)


def kriging_campaign(task: tuple, fleet=None, starts=None, helicopter_hours=None, keep_env: bool = False,
                     max_hours_to_boarding="method") -> dict:
    """One kriging campaign: one rule, one fixed start, one road state, one damage map.

    The plan rules call feasible(), travel() and step(): each trip uses the standard transport of H-S1 and H-S2 with
    the threshold of the plan. The keyword arguments are for the tests of step 5 (T14): another fleet, other start rows
    (another number of teams), other helicopter hours, and the campaign object in the result (key "env").
    `max_hours_to_boarding` is the booking limit of S5-7: "method" (the value of the method file), None (no limit) or
    a number."""
    from gdif import GDIF
    from kriging import prior_variogram, variogram
    from scipy.spatial.distance import cdist
    rule, start, kind, scen, y, seed = task
    area = get_area()
    n_w = len(area.n)
    cost = load_costs(kind, [scen])
    starts = (area.start_rows[start] if starts is None else np.asarray(starts, dtype="int64"))[np.newaxis].copy()
    limit = fixed_plan_limit(rule) if max_hours_to_boarding == "method" else max_hours_to_boarding
    env = MultiCampaign(area, cost, y[np.newaxis], starts, helicopter_hours=helicopter_hours,
                        min_saving=fixed_plan_min_saving(rule), fleet=fleet, max_hours_to_boarding=limit)
    est = GDIF(area, prior_variogram(area))
    rng = np.random.default_rng(seed)
    dist = cdist(area.xy_km, area.xy_km)

    def predict(e):
        rev = np.nonzero(e.revealed()[0])[0]
        mean, std = est.predict(rev, y[rev])
        return mean[np.newaxis], std[np.newaxis]

    mean, std = predict(env)
    env.observe(mean, std)
    while env.live.any():
        cand = np.nonzero(env.feasible()[0])[0]
        if rule == KRIGING[0]:
            a = int(rng.choice(cand))
        elif rule == KRIGING[2]:
            v = std[0, cand] ** 2
            a = int(rng.choice(cand[np.isclose(v, v.max())]))
        elif rule == KRIGING[3]:
            c = env.travel()[0, cand]
            a = int(rng.choice(cand[np.isclose(c, c.min())]))
        else:
            # Total building-weighted kriging variance if a candidate is surveyed, with the current variogram.
            # C(p, q | S) = g(p, q) - b_p A^-1 b_q with g = -variogram; the variance of ward j after a survey of
            # ward c is C(j, j) - C(j, c)^2 / C(c, c). The wards with a team on the way count as surveyed.
            data = np.nonzero(np.isfinite(env.done_at[0]))[0]
            g = -variogram(dist, est.params)
            np.fill_diagonal(g, 0.0)
            if len(data):
                m = len(data)
                a_mat = np.zeros((m + 1, m + 1))
                a_mat[:m, :m] = g[np.ix_(data, data)]
                a_mat[m, :m] = a_mat[:m, m] = 1.0
                b = np.ones((n_w, m + 1))
                b[:, :m] = g[:, data]
                cond = g - b @ np.linalg.solve(a_mat, b.T)
            else:
                cond = g + (est.params[0] + est.params[2])           # no data: the prior variance on the diagonal
            open_w = ~np.isfinite(env.done_at[0])
            var = np.maximum(np.diag(cond), 1e-12)
            total = (area.n[open_w] * var[open_w]).sum() - (area.n[open_w, np.newaxis] * cond[np.ix_(open_w, cand)] ** 2).sum(axis=0) / var[cand]
            a = int(rng.choice(cand[np.isclose(total, total.min())]))
        env.step(np.array([a]))
        mean, std = predict(env)
        env.observe(mean, std)
    final_observe(env, predict)
    out = {"method": rule, "start": start, "scenario": scen, **env.report(0),
           "history": env.history[0], "wards": int(np.isfinite(env.done_at).sum()), "routes": env.routes[0],
           "starts": starts[0].tolist()}
    if keep_env:
        out["env"] = env
    return out


_CHOL = None


def sample_maps(area, mean, std, revealed, y, rng, count: int) -> np.ndarray:
    """Possible damage maps for the present state of knowledge: the estimate plus spatially correlated noise."""
    global _CHOL
    if _CHOL is None:
        from scipy.spatial.distance import cdist
        d = cdist(area.xy_km, area.xy_km)
        _CHOL = np.linalg.cholesky(np.exp(-d / CFG["campaign_learning"]["sample_length_km"]) + 1e-6 * np.eye(len(d)))
    eps = (_CHOL @ rng.standard_normal((len(mean), count))).T
    maps = np.clip(mean[np.newaxis] + std[np.newaxis] * eps, 0.0, 1.0)
    maps[:, revealed] = y[revealed]
    return maps


def gorkha_campaign(policy0, tnp_model, area, cost: np.ndarray, y: np.ndarray, seed: int) -> dict:
    """One GORKHA campaign with learning during the campaign (estimators and router)."""
    import copy
    import tnp
    from adapt import CampaignLearner
    from kriging import prior_variogram
    L = CFG["campaign_learning"]
    rng = np.random.default_rng(seed)
    learner = CampaignLearner(area, tnp_model, prior_variogram(area), F0, seed)
    box = {"policy": copy.deepcopy(policy0), "next_router": float(L["router_update_hours"]), "router_updates": 0}
    box["opt"] = torch.optim.Adam(box["policy"].parameters(), lr=L["router_lr"])

    def predict(env):
        rev = env.revealed()
        if learner.choice == "TNP":
            x = np.broadcast_to(area.x, (env.b,) + area.x.shape)
            return tnp.predict(learner.tnp, x, env.y * rev, rev, np.ones_like(rev))
        out = [learner.nk.predict(np.nonzero(r)[0], yy[r]) for r, yy in zip(rev, env.y)]
        return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])

    def hook(env):
        if env.b != 1 or not env.live[0]:
            return None
        hour, surveyed = float(env.now[0]), np.nonzero(env.revealed()[0])[0]
        changed = learner.maybe_update(hour, surveyed, y)
        if hour + 1e-9 >= box["next_router"] and len(surveyed) >= L["min_surveys"]:
            while box["next_router"] <= hour + 1e-9:
                box["next_router"] += float(L["router_update_hours"])
            mean, std = predict(env)
            maps = sample_maps(area, mean[0], std[0], env.revealed()[0], y, rng, L["router_samples"])
            box["policy"].train()
            store, tail = run(env.copies(maps), box["policy"], predict, area, greedy=False, keep=True)
            if store:
                box["opt"].zero_grad(set_to_none=True)
                update_policy(box["policy"], box["opt"], store, tail, rng)
                torch.nn.utils.clip_grad_norm_(box["policy"].parameters(), 1.0)
                box["opt"].step()
                box["router_updates"] += 1
            box["policy"].eval()
            changed = True
        return box["policy"] if changed else None

    with torch.no_grad():
        prior_env = MultiCampaign(area, cost, y[np.newaxis], main_starts(area, 1))
        prior, _ = predict(prior_env)
        starts, _ = place_teams(box["policy"], area, cost, prior, greedy=True)
    env = MultiCampaign(area, cost, y[np.newaxis], starts)
    box["policy"].eval()
    run(env, box["policy"], predict, area, greedy=True, hook=hook)
    return {"method": "GORKHA", "start": "learned placement", **env.report(0),
            "history": env.history[0], "wards": int(np.isfinite(env.done_at).sum()), "routes": env.routes[0],
            "starts": starts[0].tolist(), "learning": learner.log, "router_updates": box["router_updates"],
            "input_weights": learner.nk.input_weights()}


def test() -> None:
    """GORKHA on the real damage, for each test road state. The kriging campaigns come from `kriging_test`."""
    import tnp_full
    area = get_area()
    y = area.labels()
    scen = test_states()
    policy, tnp_model = load_policy(), tnp_full.load_model()
    results, t0 = [], time.time()
    # GORKHA without learning during the campaign (for the comparison of the two versions).
    cost = load_costs("test", scen)
    for s0 in range(0, len(scen), 6):
        ids = scen[s0:s0 + 6]
        with torch.no_grad():
            env, _, _, (starts, _) = rollout(policy, tnp_model, area, cost[ids], np.tile(y, (len(ids), 1)), greedy=True)
        for i, k in enumerate(ids):
            results.append({"method": "GORKHA without learning in the campaign", "start": "learned placement", "scenario": k,
                            **env.report(i), "history": env.history[i],
                            "wards": int(np.isfinite(env.done_at[i]).sum()), "routes": env.routes[i], "starts": starts[i].tolist()})
    print(f"GORKHA without learning: mean score {np.mean([r['score'][F0] for r in results]):.0f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for k in scen:
        r = gorkha_campaign(policy, tnp_model, area, cost[k:k + 1], y, CFG["seed"] + k)
        r["scenario"] = k
        results.append(r)
        print(f"road state {k:2d}: score {r['score'][F0]:.0f}, wards {r['wards']}, estimator choices "
              f"{[u['choice'][:3] for u in r['learning']]}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        with open(RESULTS / "multi_runs_gorkha_real.pkl", "wb") as f:
            pickle.dump(results, f)
    with open(RESULTS / "multi_runs_kriging_real.pkl", "rb") as f:
        results += pickle.load(f)
    with open(RESULTS / "multi_runs_real.pkl", "wb") as f:
        pickle.dump(results, f)
    print(f"{len(results)} campaigns saved", flush=True)


def kriging_test() -> None:
    """The kriging campaigns on the real damage, for each test road state. They do not need the policy."""
    from joblib import Parallel, delayed
    from kriging import prior_variogram
    area = get_area()
    y = area.labels()
    prior_variogram(area)
    scen = test_states()
    tasks = [(rule, start, "test", k, y, np.random.SeedSequence([CFG["seed"], r, s, k]))
             for r, rule in enumerate(KRIGING) for s, start in enumerate(STARTS) for k in scen]
    results = Parallel(n_jobs=8)(delayed(kriging_campaign)(t) for t in tasks)
    with open(RESULTS / "multi_runs_kriging_real.pkl", "wb") as f:
        pickle.dump(results, f)
    print(f"{len(results)} kriging campaigns saved", flush=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "train":
        train()
    elif step == "test":
        test()
    elif step == "kriging":
        kriging_test()
    elif step == "finetune":
        finetune()
    else:
        raise SystemExit("usage: python src/multi.py train|test")
