"""Helicopter rules: landing sites, flight hours and bookings."""

from __future__ import annotations

import numpy as np

EPS = 1e-9
INF = np.inf
_MISSING = object()

# Keys of the old flight rule. After step 5 the loader stops for a world file with these keys (plan, section 2).
OLD_RULE_KEYS = ("team_fixed_hours", "risk_factor")
NEW_RULE_KEYS = ("tank_hours", "reserve_hours", "seats", "ground_hours")


# ---------------------------------------------------------------------------------------------------------------
# C1. The adapter of the world file, the fleet and the load check
# ---------------------------------------------------------------------------------------------------------------

def _get(world, path: str, default=_MISSING):
    """Read the key `path` ("a.b.c") of a world file.

    `world` is a plain dictionary (the yaml of a world file) or, after step 1, an object with the method `get("a.b")`.
    The function returns `default` if the key is absent, and stops if the key is absent and has no default."""
    if isinstance(world, dict):
        node = world
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                if default is _MISSING:
                    raise SystemExit(f"STOP: the world file has no key {path}")
                return default
            node = node[part]
        return node
    try:
        value = world.get(path)
    except KeyError:
        value = None
    if value is None:
        if default is _MISSING:
            raise SystemExit(f"STOP: the world file has no key {path}")
        return default
    return value


def world_values(world) -> dict:
    """The adapter: the values of the helicopter world, from a world file (appendix A of the step 1 plan).

    This is the one function that reads the key names. Step 1 gives `area.world` (a `WorldSpec` object with `get()`).
    The same function then reads that object, because `_get()` accepts the two forms.
    The key `aircraft.rows` is necessary (review finding 5). A world with no aircraft has an explicit empty list."""
    rows = list(_get(world, "aircraft.rows"))
    out_rows = []
    for i, row in enumerate(rows):
        row = dict(row)
        if any(key in row for key in OLD_RULE_KEYS):
            raise SystemExit("STOP: old flight rule: use the frozen code of step 0")
        for key in ("name", "start_place", "speed_kmh") + NEW_RULE_KEYS:
            if key not in row:
                raise SystemExit(f"STOP: aircraft row {i} has no key {key}")
        out_rows.append({"name": str(row["name"]), "start_place": str(row["start_place"]),
                         "speed_kmh": float(row["speed_kmh"]), "start_hour": float(row.get("start_hour", 0.0)),
                         "tank_hours": float(row["tank_hours"]), "reserve_hours": float(row["reserve_hours"]),
                         "seats": int(row["seats"]), "ground_hours": float(row["ground_hours"])})
    values = {
        "rows": out_rows,
        "helicopter_hours": float(_get(world, "aircraft.helicopter_hours")),
        "refuel_hours": float(_get(world, "aircraft.refuel_hours")) if out_rows else 0.0,
        "persons": int(_get(world, "teams.persons")) if out_rows else int(_get(world, "teams.persons", 1)),
        "faster_flights_only": bool(_get(world, "standard_behaviours.faster_flights_only", False)),
        "equal_hours_tolerance": float(_get(world, "standard_behaviours.equal_hours_tolerance", 0.01)),
        "shared_flights": bool(_get(world, "standard_behaviours.shared_flights", True)),
        "use_rows_outside_main_world": bool(_get(world, "places.use_rows_outside_main_world", False)),
        "second_landing_row": bool(_get(world, "standard_behaviours.second_landing_row", False)),     # S5-8
        "hold_at_booking": bool(_get(world, "standard_behaviours.hold_at_booking", False)),           # nepal_2015: true
    }
    return values


class Fleet:
    """The static arrays of one world (plan, section 3.1). Build it with `Fleet.from_arrays()` or `fleet_from_area()`."""

    def __init__(self):
        raise TypeError("use Fleet.from_arrays() or fleet_from_area()")

    @classmethod
    def from_arrays(cls, xy_km, pt, is_fuel, speed, tank, reserve, ground, start_hour, seats, start_row,
                    refuel_hours: float, persons: int, tol: float = 0.01, faster_only: bool = False,
                    shared: bool = True, place_id=None, names=None, hold_out: bool = True, ref_pts=None,
                    second_row: bool = False, hold_at_booking: bool = False) -> "Fleet":
        """Build the fleet from plain arrays. `xy_km` (L, 2) is the air point of each landing row in km, `pt` (L,) its
        cost-table point. The aircraft arrays have the shape (H,). `start_row` is the landing row of each start place.
        `ref_pts` are the cost-table points of the reference places (area.places) for the test of A11 in
        `cut_points()`. With `ref_pts` None, the test uses the point of the first fuel place (toy worlds).
        `second_row` is the switch of the second landing row (S5-8). `hold_at_booking` is the switch "the budget test of
        a flight in pays the hold of J8 too" (off: E31d E4)."""
        self = object.__new__(cls)
        xy = np.asarray(xy_km, dtype="float64").reshape(-1, 2)
        self.L = L = len(xy)
        self.pt = np.asarray(pt, dtype="int64").reshape(L)
        self.is_fuel = np.asarray(is_fuel, dtype=bool).reshape(L)
        self.fuel_rows = np.nonzero(self.is_fuel)[0].astype("int64")
        self.F = len(self.fuel_rows)
        self.speed = np.asarray(speed, dtype="float64").reshape(-1)
        self.H = H = len(self.speed)
        f64 = lambda v: np.asarray(v, dtype="float64").reshape(H)
        self.tank, self.reserve, self.ground, self.start_hour = f64(tank), f64(reserve), f64(ground), f64(start_hour)
        self.seats = np.asarray(seats, dtype="int64").reshape(H)
        self.start_row = np.asarray(start_row, dtype="int64").reshape(H)
        self.refuel_hours = float(refuel_hours)
        self.refuel = np.where(self.is_fuel, self.refuel_hours, 0.0)
        self.persons = int(persons)
        self.tol = float(tol)
        self.faster_only = bool(faster_only)
        self.shared = bool(shared)
        self.hold_out = bool(hold_out)
        self.second_row = bool(second_row)
        self.hold_at_booking = bool(hold_at_booking)
        self.ref_pts = None if ref_pts is None else np.asarray(ref_pts, dtype="int64").reshape(-1)
        self.place_id = list(place_id) if place_id is not None else [f"row{i}" for i in range(L)]
        self.names = list(names) if names is not None else [f"aircraft{h}" for h in range(H)]
        if H and ((self.start_row < 0) | (self.start_row >= L)).any():
            bad = [self.names[h] for h in np.nonzero((self.start_row < 0) | (self.start_row >= L))[0]]
            raise SystemExit(f"STOP: the aircraft {bad} do not start at a landing row")
        self.xy_km = xy
        self.km = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        self.air = self.km[None] / self.speed[:, None, None] if H else np.zeros((0, L, L))
        if H:
            idx = np.arange(L)
            self.air[:, idx, idx] = 0.0
        if self.F and H:
            self.to_fuel = self.air[:, :, self.fuel_rows].min(axis=2)
        else:
            self.to_fuel = np.full((H, L), INF)
        self.stop = np.where(self.is_fuel[None], np.maximum(self.ground[:, None], self.refuel_hours),
                             self.ground[:, None]) if H else np.zeros((0, L))
        pairs = {}
        self.type_of = np.zeros(H, dtype="int64")
        rep = []
        for h in range(H):
            key = (float(self.speed[h]), float(self.ground[h]))
            if key not in pairs:
                pairs[key] = len(rep)
                rep.append(h)
            self.type_of[h] = pairs[key]
        self.rep = np.asarray(rep, dtype="int64")
        self.T = len(self.rep)
        self.C = max(1, int(self.seats.max()) // max(1, self.persons)) if H else 1
        self.hold_of = (2.0 * self.to_fuel) if (H and self.F) else np.zeros((H, L))
        return self

    def load_check(self, verbose: bool = True) -> dict:
        """A01 rule 12, with the checks of findings 6, 7 and 27 of the plan review.

        It returns the dictionary {"pairs": [(h, a, b), ...], "zero_distance": [(a, b), ...], "few_seats": [h, ...]}.
        "pairs" are the pairs that a full tank cannot serve, "zero_distance" are the pairs of different landing rows
        at one position (no job exists between them), "few_seats" are the aircraft with fewer seats than one team.
        It stops if H > 0 and F = 0, or if no aircraft has the seats for one team. The builder already stops if an
        aircraft does not start at a landing row."""
        H, L = self.H, self.L
        if H and self.F == 0:
            raise SystemExit("STOP: the world has aircraft and no fuel place")
        out = {"pairs": [], "zero_distance": [], "few_seats": []}
        off = ~np.eye(L, dtype=bool)
        for h in range(H):
            need = self.to_fuel[h][:, None] + self.air[h] + self.to_fuel[h][None, :]
            bad = (need > self.tank[h] - self.reserve[h] + EPS) & off
            out["pairs"] += [(h, int(a), int(b)) for a, b in zip(*np.nonzero(bad))]
        za, zb = np.nonzero(np.triu(self.km <= 0.0, k=1))
        out["zero_distance"] = [(int(a), int(b)) for a, b in zip(za, zb)]
        out["few_seats"] = [int(h) for h in np.nonzero(self.seats < self.persons)[0]]
        if H and len(out["few_seats"]) == H:
            raise SystemExit(f"STOP: no aircraft has the seats for one team of {self.persons} persons")
        if verbose:
            print(f"load check: {H} aircraft, {L} landing rows, {self.F} fuel rows, {self.T} aircraft types")
            print(f"load check: {len(out['pairs'])} pairs that a full tank cannot serve: {out['pairs'][:20]}")
            print(f"load check: {len(out['zero_distance'])} pairs of landing rows at one position: {out['zero_distance']}")
            print(f"load check: aircraft with fewer seats than one team: {out['few_seats']}")
        return out


def fleet_from_places(values: dict, place, ref_pts=None) -> Fleet:
    """Build the fleet from the values of `world_values()` and the place table (appendix B of the step 1 plan).

    `place` is a DataFrame or a dictionary of columns with `place_id`, `cost_row`, `x_km`, `y_km`, `is_landing`,
    `is_fuel` and `in_main_world`. A row is a landing row if `is_landing` is true and `in_main_world` is true, or if
    the switch M3 (`places.use_rows_outside_main_world`) is on. The landing rows keep the sequence of the place table.
    `ref_pts` are the cost-table points of the reference places (see `Fleet.from_arrays`)."""
    col = lambda name: np.asarray(place[name])
    keep = col("is_landing").astype(bool)
    if not values["use_rows_outside_main_world"]:
        keep &= col("in_main_world").astype(bool)
    idx = np.nonzero(keep)[0]
    ids = [str(v) for v in col("place_id")[idx]]
    rows = values["rows"]
    start_row = []
    for row in rows:
        start_row.append(ids.index(row["start_place"]) if row["start_place"] in ids else -1)
    arr = lambda key: [row[key] for row in rows]
    return Fleet.from_arrays(
        xy_km=np.c_[col("x_km")[idx].astype("float64"), col("y_km")[idx].astype("float64")],
        pt=col("cost_row")[idx], is_fuel=col("is_fuel")[idx].astype(bool),
        speed=arr("speed_kmh"), tank=arr("tank_hours"), reserve=arr("reserve_hours"), ground=arr("ground_hours"),
        start_hour=arr("start_hour"), seats=arr("seats"), start_row=start_row,
        refuel_hours=values["refuel_hours"], persons=values["persons"], tol=values["equal_hours_tolerance"],
        faster_only=values["faster_flights_only"], shared=values["shared_flights"], place_id=ids,
        names=arr("name"), ref_pts=ref_pts, second_row=values.get("second_landing_row", False),
        hold_at_booking=values.get("hold_at_booking", False))


def fleet_from_area(area) -> Fleet:
    """Build the fleet of a loaded area: `area.world` (the world file), `area.place` (the place table) and
    `area.places` (the cost-table points of the reference places, for the test of A11 of E31 J8).

    A landing row of `area.landing` with no landing row in the place table (the 56 rows of E31 J3, which come from
    points.parquet of the table folder, src/world.py `points_file_arrays`) is a landing row of the fleet too: no fuel,
    in the main world, its air point at `area.point_xy_km`, its name from `area.point_ids`. These rows follow the rows
    of the place table in the sequence of their cost-table points, as in the engine of step 4 (results/world_build/
    step4/inputs.py, `real_world`)."""
    values = world_values(area.world)
    place = area.place
    landing = getattr(area, "landing", None)
    if landing is not None and len(landing):
        col = lambda name: np.asarray(place[name])
        known = set(col("cost_row")[col("is_landing").astype(bool)].astype("int64").tolist())
        extra = sorted({int(r) for r in np.asarray(landing, dtype="int64").tolist()} - known)
        if extra:
            ids = getattr(area, "point_ids", None)
            xy = np.asarray(area.point_xy_km, dtype="float64")
            cols = {name: list(col(name)) for name in ("place_id", "cost_row", "x_km", "y_km", "is_landing", "is_fuel",
                                                       "in_main_world")}
            for r in extra:
                cols["place_id"].append(str(ids[r]) if ids is not None else f"point{r}")
                cols["cost_row"].append(r)
                cols["x_km"].append(float(xy[r, 0]))
                cols["y_km"].append(float(xy[r, 1]))
                cols["is_landing"].append(True)
                cols["is_fuel"].append(False)
                cols["in_main_world"].append(True)
            place = cols
    return fleet_from_places(values, place, getattr(area, "places", None))


# ---------------------------------------------------------------------------------------------------------------
# C2. The static table of H-S5 for one road state (plan, section 3.2)
# ---------------------------------------------------------------------------------------------------------------

def flight_table(fleet: Fleet, cost_one: np.ndarray, n_wards: int) -> dict:
    """The static table of H-S5 for one road state `cost_one` (P, P) and each aircraft type.

    For the pick-up row a and the ward j, the landing row `fly_b` is the row with the shortest flight leg among the
    rows within the tolerance of the lowest sum "flight leg + stop at the landing row + ground trip" (stage 1 of the
    two-stage tie rule, E30c C6). A landing row equal to a, or at the same position as a, is no job. A ward that no
    landing row reaches by ground gets an infinite `tail`, `leg` and `need`. Each array has the shape (T, L, N).
    `hold` is the hold of E31 J8 for a ward with no ground path from the reference places (0 for each other ward), with
    the aircraft type of the flight, and `leg_b` is the amount of the budget test of the leg: `leg` (E31d E4), or
    `leg` + `hold` with the switch `fleet.hold_at_booking`.
    With `fleet.second_row` (S5-8) the table also has the second landing row (keys of TABLE_KEYS2, see the module
    text), and `need_lo` and `leg_lo` are the minimum over the two rows."""
    T, L, N = fleet.T, fleet.L, int(n_wards)
    two = bool(getattr(fleet, "second_row", False))
    if two:
        fly_b2 = np.zeros((T, L, N), dtype="int16")
        tail2 = np.full((T, L, N), INF)
        leg2 = np.full((T, L, N), INF)
        need2 = np.full((T, L, N), INF)
        hold2 = np.zeros((T, L, N))
    fly_b = np.zeros((T, L, N), dtype="int16")
    tail = np.full((T, L, N), INF)
    leg = np.full((T, L, N), INF)
    need = np.full((T, L, N), INF)
    hold = np.zeros((T, L, N))
    cut = cut_points(fleet, np.asarray(cost_one))[:N]
    cb = np.asarray(cost_one, dtype="float64")[fleet.pt][:, :N]                      # (L, N) ground hours b -> j
    j_i = np.arange(N)
    for t in range(T):
        h = int(fleet.rep[t])
        air, stop, to_fuel = fleet.air[h], fleet.stop[h], fleet.to_fuel[h]
        for a in range(L):
            via = air[a][:, None] + stop[:, None] + cb                               # (L, N)
            via[fleet.km[a] <= 0.0] = INF                                            # b = a, or b at the position of a
            m = via.min(axis=0)
            near = via <= m[None] + fleet.tol
            b = np.where(near, air[a][:, None], INF).argmin(axis=0)
            reach = np.isfinite(m)
            b = np.where(reach, b, 0)
            fly_b[t, a] = b
            lg = air[a, b]
            tail[t, a] = np.where(reach, stop[a] + lg + stop[b] + cb[b, j_i], INF)
            leg[t, a] = np.where(reach, lg, INF)
            need[t, a] = np.where(reach, lg + to_fuel[b], INF)
            hold[t, a] = np.where(reach & cut, fleet.hold_of[h, b], 0.0)
            if two:
                # S5-8: among the other rows with a finite trip, the smallest budget amount leg_b of the leg. Then the
                # earliest arrival, then the lowest row.
                hb = fleet.hold_at_booking
                lb_all = air[a][:, None] + np.where(cut[None, :] & hb, fleet.hold_of[h][:, None], 0.0)   # (L, N)
                cand = np.isfinite(via) & reach[None]
                cand[b, j_i] = False
                wt = np.where(cand, np.broadcast_to(lb_all, via.shape), INF)
                m2 = wt.min(axis=0)
                reach2 = np.isfinite(m2)
                b2 = np.where(wt <= m2[None] + 1e-9, via, INF).argmin(axis=0)
                b2 = np.where(reach2, b2, 0)
                fly_b2[t, a] = b2
                lg2 = air[a, b2]
                tail2[t, a] = np.where(reach2, stop[a] + lg2 + stop[b2] + cb[b2, j_i], INF)
                leg2[t, a] = np.where(reach2, lg2, INF)
                need2[t, a] = np.where(reach2, lg2 + to_fuel[b2], INF)
                hold2[t, a] = np.where(reach2 & cut, fleet.hold_of[h, b2], 0.0)
    hb = bool(getattr(fleet, "hold_at_booking", False))
    leg_b = leg + hold if hb else leg.copy()
    lo_n, lo_l = need, leg_b
    out = {}
    if two:
        leg_b2 = leg2 + hold2 if hb else leg2.copy()
        out = {"fly_b2": fly_b2, "tail2": tail2, "tail32_2": tail2.astype("float32"), "leg2": leg2, "need2": need2,
               "hold2": hold2, "leg_b2": leg_b2}
        lo_n, lo_l = np.minimum(need, need2), np.minimum(leg_b, leg_b2)
    fin_n, fin_l = np.isfinite(need), np.isfinite(leg_b)
    out.update({"fly_b": fly_b, "tail": tail, "tail32": tail.astype("float32"), "leg": leg, "need": need,
                "hold": hold, "leg_b": leg_b,
                "need_hi": np.where(fin_n, need, -INF).max(axis=2, initial=-INF),
                "need_lo": np.where(np.isfinite(lo_n), lo_n, INF).min(axis=2, initial=INF),
                "leg_hi": np.where(fin_l, leg_b, -INF).max(axis=2, initial=-INF),
                "leg_lo": np.where(np.isfinite(lo_l), lo_l, INF).min(axis=2, initial=INF)})
    return out


TABLE_KEYS = ("fly_b", "tail", "tail32", "leg", "need", "hold", "leg_b", "need_hi", "need_lo", "leg_hi", "leg_lo")
# The keys of the second landing row (S5-8). A table has them only with `fleet.second_row`.
TABLE_KEYS2 = ("fly_b2", "tail2", "tail32_2", "leg2", "need2", "hold2", "leg_b2")


def empty_tables(fleet: Fleet, n_wards: int) -> dict:
    """The batch tables of an empty batch (B = 0), with the dtypes of `flight_table()` (review finding 4)."""
    T, L, N = fleet.T, fleet.L, int(n_wards)
    dt = {"fly_b": "int16", "tail32": "float32", "fly_b2": "int16", "tail32_2": "float32"}
    keys = TABLE_KEYS + (TABLE_KEYS2 if getattr(fleet, "second_row", False) else ())
    return {key: np.zeros((0, T, L) if key.endswith(("_hi", "_lo")) else (0, T, L, N), dtype=dt.get(key, "float64"))
            for key in keys}


def stack_tables(tables: list) -> dict:
    """Stack the tables of B campaigns. Each array gets a first axis of size B. The list must have one table or more.
    For an empty batch use `empty_tables()` (`tables_for()` does this)."""
    keys = [key for key in TABLE_KEYS + TABLE_KEYS2 if key in tables[0]]
    return {key: np.stack([tab[key] for tab in tables]) for key in keys}


def tables_for(fleet: Fleet, cost: np.ndarray, n_wards: int, road_ids=None, cache: dict | None = None) -> dict:
    """The batch tables for the cost tables `cost` (B, P, P). With `road_ids` (B,) the function builds one table for
    each new road state and keeps it in `cache` (a dictionary that the caller owns). With no `road_ids` it builds one
    table for each campaign. An empty batch (B = 0) gives tables with a first axis of size 0."""
    if len(cost) == 0:
        return empty_tables(fleet, n_wards)
    if road_ids is None:
        return stack_tables([flight_table(fleet, cost[i], n_wards) for i in range(len(cost))])
    cache = {} if cache is None else cache
    tabs = []
    for i, rid in enumerate(road_ids):
        if rid not in cache:
            cache[rid] = flight_table(fleet, cost[i], n_wards)
        tabs.append(cache[rid])
    return stack_tables(tabs)


def reference_points(fleet: Fleet) -> np.ndarray:
    """The cost-table points of the test of A11: `fleet.ref_pts` (the reference places), or the point of the first fuel
    place if the fleet has no reference places (toy worlds)."""
    if fleet.ref_pts is not None and len(fleet.ref_pts):
        return fleet.ref_pts
    return fleet.pt[fleet.fuel_rows[:1]]


def cut_points(fleet: Fleet, cost: np.ndarray) -> np.ndarray:
    """E31 J8: true for each point that no reference place reaches on the ground (the test of A11), shape (..., P)
    for `cost` (..., P, P).

    A team at such a point is in a piece with no ground path, and only a flight takes it out. The result is false
    everywhere if the world has no aircraft, no fuel place, or the switch `hold_out` is off."""
    cost = np.asarray(cost)
    if not (fleet.hold_out and fleet.H and fleet.F):
        return np.zeros(cost.shape[:-1], dtype=bool)
    ref = reference_points(fleet)
    return ~np.isfinite(np.take(cost, ref, axis=-2)).any(axis=-2)


# ---------------------------------------------------------------------------------------------------------------
# C3. The batch state, the quote of each option, the search and the standard transport
# ---------------------------------------------------------------------------------------------------------------

# (name, group, dtype, fill, extra axis). Groups: "h" (B, H), "b" (B,), "j" (B, J), "r" (B, Rc).
_FIELDS = [
    ("h_pos", "h", "int16", None, None), ("h_free", "h", "float64", None, None), ("h_fuel", "h", "float64", None, None),
    ("h_air", "h", "float64", 0.0, None), ("h_air_kind", "h", "float64", 0.0, 3),
    ("lj_id", "h", "int32", -1, None), ("lj_a", "h", "int16", -1, None), ("lj_b", "h", "int16", -1, None),
    ("lj_S", "h", "float64", 0.0, None), ("lj_D", "h", "float64", 0.0, None), ("lj_Z", "h", "float64", 0.0, None),
    ("lj_E", "h", "float64", 0.0, None), ("lj_persons", "h", "int16", 0, None),
    ("hh_start", "b", "float64", None, None), ("hh_left", "b", "float64", None, None),
    ("hh_hold", "b", "float64", 0.0, None), ("job_n", "b", "int32", 0, None), ("ride_n", "b", "int32", 0, None),
    ("req_ideal", "b", "int32", 0, None), ("req_offered", "b", "int32", 0, None), ("req_served", "b", "int32", 0, None),
    ("req_shared", "b", "int32", 0, None), ("req_no_aircraft", "b", "int32", 0, None),
    ("req_fuel", "b", "int32", 0, None), ("req_budget", "b", "int32", 0, None), ("req_slow", "b", "int32", 0, None),
    ("req_limit", "b", "int32", 0, None),                                            # S5-7: refused by the booking limit
    ("job_h", "j", "int16", -1, None), ("job_q", "j", "int16", -1, None), ("job_k", "j", "int16", -1, None),
    ("job_a", "j", "int16", -1, None), ("job_b", "j", "int16", -1, None),
    ("job_t", "j", "float64", 0.0, None), ("job_s", "j", "float64", 0.0, None), ("job_A", "j", "float64", 0.0, None),
    ("job_S", "j", "float64", 0.0, None), ("job_D", "j", "float64", 0.0, None), ("job_Z", "j", "float64", 0.0, None),
    ("job_E", "j", "float64", 0.0, None), ("job_air", "j", "float64", 0.0, 3),
    ("job_fuel0", "j", "float64", 0.0, None), ("job_fuel1", "j", "float64", 0.0, None),
    ("job_fuel_end", "j", "float64", 0.0, None), ("job_persons", "j", "int16", 0, None),
    ("job_nteam", "j", "int16", 0, None), ("job_team", "j", "int16", -1, "C"),
    ("job_row2", "j", "int8", 0, None),                                              # S5-8: 1 if the job used the second row
    ("ride_team", "r", "int32", -1, None), ("ride_job", "r", "int32", -1, None), ("ride_ward", "r", "int32", -1, None),
    ("ride_from", "r", "int32", -1, None), ("ride_kind", "r", "int8", 0, None),
    ("ride_t", "r", "float64", 0.0, None), ("ride_R", "r", "float64", 0.0, None), ("ride_S", "r", "float64", 0.0, None),
    ("ride_E", "r", "float64", 0.0, None), ("ride_W", "r", "float64", 0.0, None),
    ("ride_quote", "r", "float64", 0.0, None), ("ride_in", "r", "float64", 0.0, None),
    ("ride_out", "r", "float64", 0.0, None), ("ride_hh", "r", "float64", 0.0, None),
]
STATE_FIELDS = tuple(name for name, *_ in _FIELDS)
_FIELD = {name: (group, dtype, fill, extra) for name, group, dtype, fill, extra in _FIELDS}


class HeliState:
    """The batch state of the helicopters, of the budget, of the booked jobs and of the rides (plan, section 3.3).

    `STATE_FIELDS` is the one list of the arrays. `__init__`, `grow()` and `take()` use it, and `MultiCampaign.copies()`
    of change C5 must use it too."""

    def __init__(self, fleet: Fleet, B: int, hh_start, J: int = 32, Rc: int = 64, C: int = None):
        """`C` is the column count of the team list of a job. The default is `fleet.C` (the seats over the persons of
        the world). MultiCampaign gives the seats over the smallest persons of its teams."""
        self.B, self.H, self.C = int(B), fleet.H, (fleet.C if C is None else max(1, int(C)))
        self.J, self.Rc = int(J), int(Rc)
        start = {"h_pos": fleet.start_row, "h_free": fleet.start_hour, "h_fuel": fleet.tank}
        hh = np.broadcast_to(np.asarray(hh_start, dtype="float64"), (self.B,)).copy()
        for name, (group, dtype, fill, extra) in _FIELD.items():
            shape = self._shape(group, extra)
            if name in start:
                arr = np.broadcast_to(start[name].astype(dtype), shape).copy()
            elif name in ("hh_start", "hh_left"):
                arr = hh.copy()
            else:
                arr = np.full(shape, fill, dtype=dtype)
            setattr(self, name, arr)

    def _shape(self, group, extra, size=None):
        base = {"h": (self.B, self.H), "b": (self.B,), "j": (self.B, self.J if size is None else size),
                "r": (self.B, self.Rc if size is None else size)}[group]
        if extra is None:
            return base
        return base + ((self.C if extra == "C" else extra),)

    def grow(self, group: str, need: int):
        """Double the job table ("j") or the ride table ("r") until it has `need` columns."""
        size = self.J if group == "j" else self.Rc
        if need <= size:
            return
        new = size
        while new < need:
            new *= 2
        for name, (g, dtype, fill, extra) in _FIELD.items():
            if g != group:
                continue
            old = getattr(self, name)
            arr = np.full(self._shape(g, extra, new), fill, dtype=dtype)
            arr[:, :size] = old
            setattr(self, name, arr)
        if group == "j":
            self.J = new
        else:
            self.Rc = new

    def take(self, idx) -> "HeliState":
        """A new state with the campaigns `idx` (an index array). Each array is a copy."""
        out = object.__new__(HeliState)
        idx = np.asarray(idx)
        out.B, out.H, out.C, out.J, out.Rc = len(idx), self.H, self.C, self.J, self.Rc
        for name in STATE_FIELDS:
            setattr(out, name, getattr(self, name)[idx].copy())
        return out

    def avail(self, rows=slice(None)) -> np.ndarray:
        """The amount for the budget test (A01 rule 11): the helicopter hours left minus the open holds. MultiCampaign
        sets `hh_hold` before each quote to the holds of E31 J8 of the teams other than the team that decides."""
        return self.hh_left[rows] - self.hh_hold[rows]


def reserved_hours(fleet: Fleet, state: HeliState, now) -> np.ndarray:
    """The helicopter hours of the booked legs that did not depart at hour `now` (B,), from the job table.

    The leg to a fuel place departs at `job_s`. The empty leg departs at `job_s`, or after the refuel. The leg with
    the teams departs at `job_D`."""
    now = np.broadcast_to(np.asarray(now, dtype="float64"), (state.B,))[:, None]
    used = np.arange(state.J)[None] < state.job_n[:, None]
    k = np.maximum(state.job_k, 0).astype("int64")
    via = state.job_k >= 0
    dep_empty = state.job_s + np.where(via, state.job_air[..., 2] + fleet.refuel[k], 0.0)
    part = (state.job_air[..., 2] * (state.job_s > now) + state.job_air[..., 1] * (dep_empty > now)
            + state.job_air[..., 0] * (state.job_D > now))
    return (part * used).sum(axis=1)


def columns(fleet: Fleet, state: HeliState, rows, now, to_a, persons=None, live=None, limit=None) -> dict:
    """The values for each helicopter and each pick-up row (plan, section 4.2), for the team that decides.

    `rows` (n,) are campaigns of `state`, `now` (n,) is the hour of the decision, `to_a` (n, L) are the ground hours
    from the team to each landing row, `persons` (n,) the persons of the team. The arrays of the result have the shape
    (n, H, L) if no shape is given. A helicopter that did not start, that has too few seats, or a campaign that is not
    live, gets the slack -inf, thus no new job. `limit` (n,) is the booking limit of S5-7 (None or inf: no limit). A
    pick-up row whose boarding starts more than `limit` hours after `now` gets the budget -inf (`bud_d`, `bud_v`), thus
    no new job. `bud_d0` and `bud_v0` are the budgets with no limit (for the request counters)."""
    rows = np.asarray(rows)
    n, H, L = len(rows), fleet.H, fleet.L
    now = np.asarray(now, dtype="float64").reshape(n)
    to_a = np.asarray(to_a, dtype="float64").reshape(n, L)
    persons = np.full(n, fleet.persons) if persons is None else np.asarray(persons).reshape(n)
    live = np.ones(n, dtype=bool) if live is None else np.asarray(live, dtype=bool).reshape(n)
    hidx = np.arange(H)
    q = state.h_pos[rows].astype("int64")                                            # (n, H)
    u = state.h_fuel[rows]
    s = np.maximum(state.h_free[rows], now[:, None])
    started = now[:, None] >= fleet.start_hour[None] - EPS
    seat = persons[:, None] <= fleet.seats[None]
    ok_h = started & seat & live[:, None]
    ok_ha = ok_h[..., None] & np.isfinite(to_a)[:, None, :]                         # (n, H, L)
    res = fleet.reserve[None, :, None]
    tank = fleet.tank[None, :, None]
    e = fleet.air[hidx[None, :], q]                                                  # (n, H, L) empty leg q -> a
    usable = (u - fleet.reserve[None])[..., None]
    reach = e <= usable + EPS
    u_a = np.where(fleet.is_fuel[None, None], tank, u[..., None] - e)
    slack_d = np.where(reach & ok_ha, u_a - res + EPS, -INF)
    if fleet.F and H:
        fr = fleet.fuel_rows
        aqk = fleet.air[hidx[None, :, None], q[..., None], fr[None, None, :]]        # (n, H, F)
        okk = aqk <= usable + EPS
        akl = fleet.air[:, fr, :]                                                    # (H, F, L)
        add = np.where(okk[..., None], aqk[..., None] + akl[None], INF)               # (n, H, F, L)
        ki = add.argmin(axis=2)
        e_v = add.min(axis=2)
        k = np.where(np.isfinite(e_v), fr[ki], -1)
        air_qk = np.take_along_axis(aqk, ki, axis=2)
        air_ka = akl[hidx[None, :, None], ki, np.arange(L)[None, None, :]]
    else:
        e_v = np.full((n, H, L), INF)
        k = np.full((n, H, L), -1, dtype="int64")
        air_qk = np.full((n, H, L), INF)
        air_ka = np.full((n, H, L), INF)
    fin_v = np.isfinite(e_v)
    # At a pick-up row with fuel the tank is full again (A01 rule 8). The plan formula has no case for this.
    u_av = np.where(fleet.is_fuel[None, None], tank, tank - air_ka)
    slack_v = np.where(fin_v & ok_ha, u_av - res + EPS, -INF)
    A_d = s[..., None] + e
    A_v = np.where(fin_v, s[..., None] + air_qk + fleet.refuel[np.maximum(k, 0)] + air_ka, INF)
    R = now[:, None] + to_a                                                          # (n, L)
    S_d = np.maximum(A_d, R[:, None])
    S_v = np.maximum(A_v, R[:, None])
    avail = state.avail(rows)
    bud_d = avail[:, None, None] + EPS - e
    bud_v = np.where(fin_v, avail[:, None, None] + EPS - e_v, -INF)
    bud_d0, bud_v0 = bud_d, bud_v
    if limit is not None:
        lim = np.broadcast_to(np.asarray(limit, dtype="float64"), (n,))[:, None, None]
        if np.isfinite(lim).any():
            with np.errstate(invalid="ignore"):
                bud_d = np.where(S_d - now[:, None, None] <= lim + EPS, bud_d, -INF)
                bud_v = np.where(S_v - now[:, None, None] <= lim + EPS, bud_v, -INF)
    return {"rows": rows, "now": now, "to_a": to_a, "persons": persons, "live": live, "q": q, "u": u, "s": s,
            "started": started, "seat": seat, "e": e, "e_v": e_v, "k": k, "air_qk": air_qk, "air_ka": air_ka,
            "slack_d": slack_d, "slack_v": slack_v, "A_d": A_d, "A_v": A_v, "R": R, "S_d": S_d, "S_v": S_v,
            "bud_d": bud_d, "bud_v": bud_v, "avail": avail, "bud_d0": bud_d0, "bud_v0": bud_v0}


def search(fleet: Fleet, tabs: dict, cols: dict, tie_form: str = "auto", few_ties_share: float = 0.05) -> dict:
    """The search of the pick-up row of each new job (H-S5, plan, sections 4.3 and 4.4).

    `tabs` has the batch tables of the campaigns of `cols` (first axis n). The loop over the pick-up rows compares the
    arrivals in float32. The fuel and budget tests use the float64 tables, so the classification of a pair is exact.
    The tie rule (stage 2 of the two-stage rule): of the rows within the tolerance of the best arrival, take the row
    with the fewest helicopter hours, then the lowest row number. `tie_form` is "auto", "few" (gather the tied pairs)
    or "many" (a second loop over the tied wards). The two forms give the same rows.

    With the second landing row (S5-8, the keys of TABLE_KEYS2 in `tabs`) the candidate of a pick-up row is its first
    landing row if that row passes the fuel and budget tests, else its second landing row if that row passes them.

    It returns `a` (n, H, N) int64, `found` (n, H, N) bool, `row2` (n, H, N) bool (the selected pick-up row uses its
    second landing row), and the counts of the passes and of the ties."""
    n, H, L = len(cols["rows"]), fleet.H, fleet.L
    N = tabs["tail"].shape[-1]
    two = "need2" in tabs
    a_out = np.zeros((n, H, N), dtype="int64")
    found = np.zeros((n, H, N), dtype=bool)
    row2 = np.zeros((n, H, N), dtype=bool)
    count = {"plain": 0, "skip": 0, "general": 0, "ties": 0, "pairs": n * H * N, "form": []}
    tol32 = np.float32(fleet.tol)
    best = np.empty((n, N), "float32")
    second = np.empty((n, N), "float32")
    cand = np.empty((n, N), "float32")
    mask = np.empty((n, N), bool)
    arg = np.empty((n, N), "int64")
    use2 = np.zeros((n, N), bool)
    # The active rows of each helicopter: a live campaign, a helicopter that started and has the seats. The other rows
    # have the slack -inf, thus no candidate. The two pass tests of section 4.3 use the active rows only (finding 3).
    act_all = cols["live"][:, None] & cols["started"] & cols["seat"]                  # (n, H)
    for h in range(H):
        t = int(fleet.type_of[h])
        need, leg, tail32 = tabs["need"][:, t], tabs["leg"][:, t], tabs["tail32"][:, t]      # (n, L, N)
        legb = tabs["leg_b"][:, t]                                                   # the budget test pays the hold (J8)
        if two:
            need2, leg2, tail32_2, legb2 = tabs["need2"][:, t], tabs["leg2"][:, t], tabs["tail32_2"][:, t], tabs["leg_b2"][:, t]
        sd, sv, bd, bv = cols["slack_d"][:, h], cols["slack_v"][:, h], cols["bud_d"][:, h], cols["bud_v"][:, h]
        Sd32, Sv32 = cols["S_d"][:, h].astype("float32"), cols["S_v"][:, h].astype("float32")
        e, e_v = cols["e"][:, h], cols["e_v"][:, h]
        act = act_all[:, h]
        plain = (sd >= tabs["need_hi"][:, t]) & (bd >= tabs["leg_hi"][:, t])           # (n, L)
        none = ((np.maximum(sd, sv) < tabs["need_lo"][:, t]) | (np.maximum(bd, bv) < tabs["leg_lo"][:, t]))
        plain_all = (plain | ~act[:, None]).all(axis=0)                                 # (L,)
        none_all = (none | ~act[:, None]).all(axis=0)

        def one_row(nd, lg, lb, tl, sel_d, sel_v, bud_dd, bud_vv, Sd, Sv, ee, eev):
            direct = nd <= sel_d
            valid = np.where(direct, lb <= bud_dd, (nd <= sel_v) & (lb <= bud_vv))
            c = np.where(direct, Sd, Sv) + tl
            hh = np.where(direct, ee, eev) + lg
            return c, valid, hh

        def candidate(a, sel=slice(None)):
            """Arrival (float32), validity, helicopter hours and the flag "second row" of the pick-up row a for the
            wards `sel`."""
            args = (sd[:, a, None], sv[:, a, None], bd[:, a, None], bv[:, a, None], Sd32[:, a, None], Sv32[:, a, None],
                    e[:, a, None], e_v[:, a, None])
            c, valid, hh = one_row(need[:, a, sel], leg[:, a, sel], legb[:, a, sel], tail32[:, a, sel], *args)
            u2 = np.zeros(valid.shape, dtype=bool)
            if two:
                c2, valid2, hh2 = one_row(need2[:, a, sel], leg2[:, a, sel], legb2[:, a, sel], tail32_2[:, a, sel], *args)
                u2 = ~valid & valid2
                c = np.where(u2, c2, c)
                hh = np.where(u2, hh2, hh)
                valid = valid | valid2
            c[~valid] = np.inf
            return c, valid, hh, u2

        best.fill(np.inf)
        second.fill(np.inf)
        arg.fill(0)
        use2.fill(False)
        for a in range(L):
            if none_all[a]:
                count["skip"] += 1
                continue
            if plain_all[a]:
                count["plain"] += 1
                np.add(Sd32[:, a, None], tail32[:, a], out=cand)
                cand[~act] = np.inf                                                  # a row that is not active
                u2 = None
            else:
                count["general"] += 1
                c, _, _, u2 = candidate(a)
                cand[:] = c
            np.less(cand, best, out=mask)
            np.minimum(second, np.where(mask, best, cand), out=second)
            np.copyto(best, cand, where=mask)
            arg[mask] = a
            if two:
                use2[mask] = False if u2 is None else u2[mask]
        rr, jj = np.nonzero((second <= best + tol32) & np.isfinite(best))
        count["ties"] += len(rr)
        n_act = int(act.sum())                                                       # the live pairs (finding 3)
        form = tie_form if tie_form != "auto" else ("few" if len(rr) < few_ties_share * n_act * N else "many")
        count["form"].append(form)
        if len(rr) and form == "few":
            args = (sd[rr], sv[rr], bd[rr], bv[rr], Sd32[rr], Sv32[rr], e[rr], e_v[rr])
            tot, valid, hh = one_row(need[rr, :, jj], leg[rr, :, jj], legb[rr, :, jj], tail32[rr, :, jj], *args)  # (m, L)
            if two:
                tot2, valid2, hh2 = one_row(need2[rr, :, jj], leg2[rr, :, jj], legb2[rr, :, jj], tail32_2[rr, :, jj], *args)
                u2m = ~valid & valid2
                tot, hh, valid = np.where(u2m, tot2, tot), np.where(u2m, hh2, hh), valid | valid2
            inside = valid & (tot <= best[rr, jj][:, None] + tol32)
            sel = np.where(inside, hh, np.inf).argmin(axis=1)
            arg[rr, jj] = sel
            if two:
                use2[rr, jj] = u2m[np.arange(len(rr)), sel]
        elif len(rr) and form == "many":
            wards = np.unique(jj)
            lim = best[:, wards] + tol32
            bh = np.full((n, len(wards)), np.inf)
            ba = arg[:, wards].copy()
            bu = use2[:, wards].copy()
            for a in range(L):
                if none_all[a]:
                    continue
                c, valid, hh, u2 = candidate(a, wards)
                upd = valid & (c <= lim) & (hh < bh)
                np.copyto(bh, hh, where=upd)
                ba[upd] = a
                bu[upd] = u2[upd]
            arg[:, wards] = ba
            use2[:, wards] = bu
        a_out[:, h] = arg
        found[:, h] = np.isfinite(best)
        row2[:, h] = use2 & found[:, h]
    return {"a": a_out, "found": found, "row2": row2, "count": count}


def job_hours(fleet: Fleet, state: HeliState, rows, h, a, b, via, k, now, to_a_sel, cost_b_j) -> dict:
    """The hours, the fuel and the helicopter hours of one new job, in float64 (A01 rule 9).

    `options_batch()` and `book_new()` call this one function, and A15 will call it for its deadline test. Each
    argument is an array, and the arrays broadcast to one shape. `via` is true for a job through the fuel row `k`.
    The result: R (team at a), s (start of the job), A, S, D, Z, E, W, wait, the three parts of the air hours
    (leg with the teams, empty leg to the pick-up row, leg to the fuel row), hh, and the fuel before the job, at a,
    at the landing and after a refuel at the landing row."""
    rows, h, a, b, via, k, now, to_a_sel, cost_b_j = np.broadcast_arrays(
        np.asarray(rows), np.asarray(h), np.asarray(a), np.asarray(b), np.asarray(via, dtype=bool), np.asarray(k),
        np.asarray(now, dtype="float64"), np.asarray(to_a_sel, dtype="float64"), np.asarray(cost_b_j, dtype="float64"))
    with np.errstate(invalid="ignore"):                                             # inf - inf for an option that does not exist
        return _job_hours(fleet, state, rows, h.astype("int64"), a.astype("int64"), b.astype("int64"), via, k, now,
                          to_a_sel, cost_b_j)


def _job_hours(fleet, state, rows, h, a, b, via, k, now, to_a_sel, cost_b_j) -> dict:
    q = state.h_pos[rows, h].astype("int64")
    u = state.h_fuel[rows, h]
    s = np.maximum(state.h_free[rows, h], now)
    kk = np.where(via, k, 0).astype("int64")
    air = fleet.air
    e_fuel = np.where(via, air[h, q, kk], 0.0)
    e_empty = np.where(via, air[h, kk, a], air[h, q, a])
    A = s + e_fuel + np.where(via, fleet.refuel[kk], 0.0) + e_empty
    R = now + to_a_sel
    S = np.maximum(A, R)
    D = S + fleet.stop[h, a]
    leg = air[h, a, b]
    Z = D + leg
    E = Z + fleet.stop[h, b]
    W = E + cost_b_j
    tank = fleet.tank[h]
    fuel_a = np.where(fleet.is_fuel[a], tank, np.where(via, tank - e_empty, u - e_empty))
    fuel1 = fuel_a - leg
    fuel_end = np.where(fleet.is_fuel[b], tank, fuel1)
    return {"R": R, "s": s, "A": A, "S": S, "D": D, "Z": Z, "E": E, "W": W, "wait": S - R, "q": q,
            "leg": leg, "e_empty": e_empty, "e_fuel": e_fuel, "hh": e_fuel + e_empty + leg,
            "fuel0": u, "fuel_a": fuel_a, "fuel1": fuel1, "fuel_end": fuel_end}


def join_options(fleet: Fleet, state: HeliState, cost: np.ndarray, rows, now, team_pos, persons, n_wards: int) -> dict:
    """The join of the last booked job of each helicopter (A02 rules 3, 8 and 9; plan, section 4.5).

    It returns `exists` (n, H), `R` (n, H), `W` (n, H, N) (infinite where the join does not exist) and `wait` (n, H).
    With the switch `standard_behaviours.shared_flights` false (S5-4), no join exists."""
    rows = np.asarray(rows)
    n, H, N = len(rows), fleet.H, int(n_wards)
    now = np.asarray(now, dtype="float64").reshape(n)
    lja = np.maximum(state.lj_a[rows], 0).astype("int64")
    ljb = np.maximum(state.lj_b[rows], 0).astype("int64")
    R = now[:, None] + cost[rows[:, None], np.asarray(team_pos)[:, None], fleet.pt[lja]] if H else np.zeros((n, 0))
    exists = ((state.lj_id[rows] >= 0) & (R <= state.lj_S[rows] + EPS)
              & (state.lj_persons[rows] + np.asarray(persons)[:, None] <= fleet.seats[None]))
    exists &= fleet.shared
    W = state.lj_E[rows][..., None] + cost[rows[:, None, None], fleet.pt[ljb][..., None], np.arange(N)[None, None]]
    W = np.where(exists[..., None], W, INF)
    return {"exists": exists, "R": R, "W": W, "wait": np.where(exists, state.lj_S[rows] - R, 0.0)}


def standard_transport(Q: dict, min_saving, tol: float) -> tuple:
    """H-S2, then H-S1 (plan, section 4.6). It returns (best_flight, std), each (B, N) int8.

    H-S2: of the flight options that are `ok`, the options within `tol` of the earliest arrival, then the fewest
    helicopter hours, then the lowest helicopter number, with a join before a new job of the same helicopter.
    H-S1: fly if the flight saves `min_saving` hours or more against the ground trip, or if the ground trip is not
    `ok` (open point 3 of the plan)."""
    W, ok, hh = Q["W"], Q["ok"], Q["hh"]
    B, X, N = W.shape
    H = (X - 1) // 2
    best_flight = np.zeros((B, N), dtype="int8")
    if H == 0:
        return best_flight, best_flight.copy()
    order = [c for h in range(H) for c in (1 + H + h, 1 + h)]
    Wf = np.where(ok[:, order], W[:, order], INF)                                    # (B, 2H, N) in the order of H-S2
    m = Wf.min(axis=1)
    has = np.isfinite(m)
    cand = np.isfinite(Wf) & (Wf <= m[:, None] + tol)
    hf = np.where(cand, hh[:, order], INF)
    cand2 = cand & (hf <= hf.min(axis=1)[:, None] + EPS)
    first = cand2.argmax(axis=1)
    best_flight = np.where(has, np.asarray(order)[first], 0).astype("int8")
    min_saving = np.broadcast_to(np.asarray(min_saving, dtype="float64"), (B,))
    with np.errstate(invalid="ignore"):                                              # inf - inf where no flight exists
        gain = Q["now"][:, None] + Q["ground"] - m
        fly = has & ((gain >= min_saving[:, None] - EPS) | ~ok[:, 0])
    std = np.where(fly, best_flight, 0).astype("int8")
    return best_flight, std


def options_batch(fleet: Fleet, tabs: dict, state: HeliState, cost: np.ndarray, now, team_pos, persons, survey,
                  T_hours, open_mask, live=None, min_saving=0.0, extra_mask=None, tie_form: str = "auto",
                  cut=None, limit=None) -> dict:
    """The quote of each option for each ward, for one batch with no campaign object (plan, section 4).

    `cost` (B, P, P) are the ground hours of each campaign, `tabs` the batch tables (B, T, L, N), `now`, `team_pos`
    and `persons` (B,) describe the team that decides. `survey` (N,) or (B, N) are the survey hours, `T_hours` the
    hours of a team, `open_mask` (B, N) the open wards, `live` (B,) the live campaigns. `extra_mask` is the order mask
    of S5-3 ((B, N) or (B, 1 + 2H, N)), `None` in study 1. `cut` (B, P) are the points with no ground path from the
    reference places (`cut_points()`): a join into such a ward must leave the hold of J8 in the budget. With `cut` None,
    the function computes it from `cost`. The result is the dictionary Q of section 4.1, with two more keys: `hold`
    (B, 1 + 2H, N), the hold that the team takes with each option (0 for the ground trip, J8), and `join_exists` (B, H),
    the join before the hold test, the mask and the fit (for the request counters of section 6). `limit` (B,) is the
    booking limit of S5-7 (None: no limit). The key `row2` (B, H, N) marks a new job with the second landing row (S5-8)."""
    B, H = state.B, fleet.H
    N = tabs["tail"].shape[-1]
    rows = np.arange(B)
    now = np.asarray(now, dtype="float64").reshape(B)
    team_pos = np.asarray(team_pos, dtype="int64").reshape(B)
    persons = np.asarray(persons).reshape(B)
    live = np.ones(B, dtype=bool) if live is None else np.asarray(live, dtype=bool).reshape(B)
    ground = cost[rows, team_pos, :N]
    to_a = cost[rows[:, None], team_pos[:, None], fleet.pt[None]]                    # (B, L)
    X = 1 + 2 * H
    W = np.full((B, X, N), INF)
    hh = np.zeros((B, X, N))
    hold = np.zeros((B, X, N))
    join_exists = np.zeros((B, H), dtype=bool)
    cut = cut_points(fleet, cost) if cut is None else np.asarray(cut, dtype=bool)
    cut_w = cut[:, :N]                                                               # (B, N)
    wait = np.zeros((B, X, N))
    W[:, 0] = now[:, None] + ground
    a_new = np.zeros((B, H, N), dtype="int16")
    b_new = np.zeros((B, H, N), dtype="int16")
    via_new = np.zeros((B, H, N), dtype=bool)
    k_new = np.full((B, H, N), -1, dtype="int16")
    cols = columns(fleet, state, rows, now, to_a, persons, live, limit)
    found = search(fleet, tabs, cols, tie_form=tie_form)
    two = "need2" in tabs
    j_i = np.arange(N)[None]
    for h in range(H):
        t = int(fleet.type_of[h])
        a = found["a"][:, h]                                                        # (B, N)
        r2 = found["row2"][:, h]
        b = tabs["fly_b"][rows[:, None], t, a, j_i].astype("int64")
        nd = tabs["need"][rows[:, None], t, a, j_i]
        hd = tabs["hold"][rows[:, None], t, a, j_i]
        if two:                                                                      # S5-8: the second landing row
            b = np.where(r2, tabs["fly_b2"][rows[:, None], t, a, j_i].astype("int64"), b)
            nd = np.where(r2, tabs["need2"][rows[:, None], t, a, j_i], nd)
            hd = np.where(r2, tabs["hold2"][rows[:, None], t, a, j_i], hd)
        direct = nd <= cols["slack_d"][rows[:, None], h, a]
        k = cols["k"][rows[:, None], h, a]
        jh = job_hours(fleet, state, rows[:, None], h, a, b, ~direct, k, now[:, None],
                       to_a[rows[:, None], a], cost[rows[:, None], fleet.pt[b], j_i])
        f = found["found"][:, h]
        W[:, 1 + h] = np.where(f, jh["W"], INF)
        hh[:, 1 + h] = np.where(f, jh["hh"], 0.0)
        hold[:, 1 + h] = np.where(f, hd, 0.0)
        wait[:, 1 + h] = np.where(f, jh["wait"], 0.0)
        a_new[:, h], b_new[:, h] = a, b
        via_new[:, h] = f & ~direct
        k_new[:, h] = np.where(f & ~direct, k, -1)
    if H:
        jo = join_options(fleet, state, cost, rows, now, team_pos, persons, N)
        jo_ok = jo["exists"] & live[:, None]
        join_exists = jo_ok.copy()
        # the aircraft of that job (helicopter h for the join of column 1 + H + h).
        ljb = np.maximum(state.lj_b[rows], 0).astype("int64")                           # (B, H)
        hof = fleet.hold_of[np.arange(H)[None], ljb]                                     # (B, H)
        hj = np.where(cut_w[:, None, :], hof[..., None], 0.0)                            # (B, H, N)
        if fleet.hold_at_booking:
            jo_ok = jo_ok[..., None] & (hj <= state.avail(rows)[:, None, None] + EPS)
        else:
            jo_ok = np.broadcast_to(jo_ok[..., None], hj.shape)
        W[:, 1 + H:] = np.where(jo_ok, jo["W"], INF)
        hold[:, 1 + H:] = hj
        wait[:, 1 + H:] = np.where(jo_ok & np.isfinite(jo["W"]), jo["wait"][..., None], 0.0)
    if fleet.faster_only and H:
        slower = ~(W[:, 1:] < (now[:, None] + ground)[:, None] - EPS)               # A02 rule 5, open point 10
        W[:, 1:][slower] = INF
    exists = np.isfinite(W)
    hh[~exists] = 0.0                                                                # S5-11
    wait[~exists] = 0.0
    hold[~exists] = 0.0
    survey = np.broadcast_to(np.asarray(survey, dtype="float64"), (B, N))
    T_hours = np.broadcast_to(np.asarray(T_hours, dtype="float64"), (B,))
    ok = (exists & np.asarray(open_mask, dtype=bool)[:, None] & live[:, None, None]
          & (W + survey[:, None] <= T_hours[:, None, None] + EPS))
    if extra_mask is not None:
        em = np.asarray(extra_mask, dtype=bool)
        ok &= em[:, None] if em.ndim == 2 else em
    Q = {"now": now, "ground": ground, "W": W, "ok": ok, "hh": hh, "wait": wait, "a": a_new, "b": b_new,
         "via": via_new, "k": k_new, "cols": cols, "count": found["count"], "to_a": to_a, "team_pos": team_pos,
         "persons": persons, "hold": hold, "join_exists": join_exists, "cut": cut_w, "row2": found["row2"],
         "limit": limit}
    Q["best_flight"], Q["std"] = standard_transport(Q, min_saving, fleet.tol)
    return Q


# ---------------------------------------------------------------------------------------------------------------
# C4. The bookings and the audit (plan, sections 5.1 and 7)
# ---------------------------------------------------------------------------------------------------------------

def _append_ride(state: HeliState, rows, kind, team, job, ward, team_from, now, R, S, E, W, to_a_sel, cost_b_j, hh):
    state.grow("r", int(state.ride_n[rows].max()) + 1)
    i = state.ride_n[rows].astype("int64")
    state.ride_team[rows, i], state.ride_job[rows, i], state.ride_ward[rows, i] = team, job, ward
    state.ride_from[rows, i], state.ride_kind[rows, i] = team_from, kind
    state.ride_t[rows, i], state.ride_R[rows, i], state.ride_S[rows, i] = now, R, S
    state.ride_E[rows, i], state.ride_W[rows, i], state.ride_quote[rows, i] = E, W, W - now
    state.ride_in[rows, i], state.ride_out[rows, i], state.ride_hh[rows, i] = to_a_sel, cost_b_j, hh
    state.ride_n[rows] += 1


def direct_fuel_test(fleet: Fleet, h, q, u, a, b) -> np.ndarray:
    """True where the direct job q -> a -> b passes the fuel test of section 4.2: the helicopter reaches a with the
    reserve, and the fuel at a pays the leg a -> b and the leg from b to a fuel place. At a fuel row the tank is full
    again. The operations are the same as in `columns()` and `flight_table()`, thus the result is the same."""
    e = fleet.air[h, q, a]
    reach = e <= (u - fleet.reserve[h]) + EPS
    u_a = np.where(fleet.is_fuel[a], fleet.tank[h], u - e)
    need = fleet.air[h, a, b] + fleet.to_fuel[h, b]
    return reach & (need <= u_a - fleet.reserve[h] + EPS)


def book_new(fleet: Fleet, state: HeliState, rows, h, a, b, via, k, now, team, ward, team_from, to_a_sel, cost_b_j,
             quote_W, persons, quote_hh=None, hold=0.0, row2=False) -> dict:
    """Book a new job for the campaigns `rows` (each one at most once), plan, section 5.1, item 4.

    It stops with `RuntimeError` if the arrival differs from the quote by more than 1e-9 hours, if `quote_hh` is given
    and the helicopter hours differ from it by more than 1e-9, if the booking is before the start hour of the aircraft,
    if the persons are more than the seats, if the budget does not pay the job, or if the fuel test fails. The fuel
    test (review findings 1 and 2): a direct job must pass `direct_fuel_test()`, a job through a fuel place must fail
    it (H-S3), and the helicopter must reach the fuel row k with the reserve. `hold` is the hold of E31 J8 that the
    team takes with the job: the budget must pay the job and the hold. `row2` marks a job with the second landing row
    of S5-8 (a report value only). It returns the result of `job_hours()` with the key `job` (the index of the new
    job)."""
    rows = np.asarray(rows, dtype="int64")
    if len(rows) == 0:
        return {"job": np.zeros(0, dtype="int64")}
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError("book_new: a campaign has two bookings in one call")
    h, a, b = np.asarray(h, "int64"), np.asarray(a, "int64"), np.asarray(b, "int64")
    via, k = np.asarray(via, dtype=bool), np.asarray(k, "int64")
    persons = np.broadcast_to(np.asarray(persons), rows.shape)
    jh = job_hours(fleet, state, rows, h, a, b, via, k, now, to_a_sel, cost_b_j)
    if (np.abs(jh["W"] - np.asarray(quote_W)) > 1e-9).any() or not np.isfinite(jh["W"]).all():
        raise RuntimeError("book_new: the price differs from the quote")
    if quote_hh is not None and (np.abs(jh["hh"] - np.asarray(quote_hh)) > 1e-9).any():
        raise RuntimeError("book_new: the helicopter hours differ from the quote")
    hb = np.broadcast_to(h, rows.shape)
    if (np.broadcast_to(np.asarray(now, dtype="float64"), rows.shape) < fleet.start_hour[hb] - EPS).any():
        raise RuntimeError("book_new: the booking is before the start hour of the aircraft")
    if (persons > fleet.seats[h]).any():
        raise RuntimeError("book_new: more persons than seats")
    pay = jh["hh"] + (np.asarray(hold, dtype="float64") if fleet.hold_at_booking else 0.0)
    if (pay > state.avail(rows) + EPS).any():
        raise RuntimeError("book_new: the budget does not pay the job" + (" and its hold" if fleet.hold_at_booking else ""))
    direct_ok = direct_fuel_test(fleet, h, jh["q"], jh["fuel0"], a, b)
    if (~via & ~direct_ok).any():
        raise RuntimeError("book_new: the fuel test of the direct job fails")
    if (via & direct_ok).any():
        raise RuntimeError("book_new: a job through a fuel place, but the direct job passes the fuel test (H-S3)")
    kk = np.where(via, k, 0)
    if (via & (~fleet.is_fuel[kk] | (jh["e_fuel"] > (jh["fuel0"] - fleet.reserve[h]) + EPS))).any():
        raise RuntimeError("book_new: the helicopter cannot reach the fuel row, or the row has no fuel")
    if (jh["fuel1"] < fleet.reserve[h] + fleet.to_fuel[h, b] - EPS).any():
        raise RuntimeError("book_new: the fuel test fails")
    jh = _store_new(fleet, state, rows, h, a, b, via, k, now, team, ward, team_from, to_a_sel, cost_b_j, persons, jh)
    state.job_row2[rows, jh["job"]] = np.broadcast_to(np.asarray(row2, dtype=bool), rows.shape).astype("int8")
    return jh


def _store_new(fleet: Fleet, state: HeliState, rows, h, a, b, via, k, now, team, ward, team_from, to_a_sel, cost_b_j,
               persons, jh) -> dict:
    """Write a new job and its ride into the state, with no check. Only `book_new()` calls it, and the tests of
    `audit()` call it to write a wrong job."""
    state.grow("j", int(state.job_n[rows].max()) + 1)
    j = state.job_n[rows].astype("int64")
    state.job_h[rows, j], state.job_q[rows, j], state.job_k[rows, j] = h, jh["q"], np.where(via, k, -1)
    state.job_a[rows, j], state.job_b[rows, j] = a, b
    state.job_t[rows, j], state.job_s[rows, j] = now, jh["s"]
    for key in ("A", "S", "D", "Z", "E"):
        getattr(state, "job_" + key)[rows, j] = jh[key]
    state.job_air[rows, j, 0], state.job_air[rows, j, 1], state.job_air[rows, j, 2] = jh["leg"], jh["e_empty"], jh["e_fuel"]
    state.job_fuel0[rows, j], state.job_fuel1[rows, j], state.job_fuel_end[rows, j] = jh["fuel0"], jh["fuel1"], jh["fuel_end"]
    state.job_persons[rows, j], state.job_nteam[rows, j] = persons, 1
    state.job_team[rows, j, 0] = team
    state.job_n[rows] += 1
    state.h_pos[rows, h], state.h_free[rows, h], state.h_fuel[rows, h] = b, jh["E"], jh["fuel_end"]
    state.h_air[rows, h] += jh["hh"]
    state.h_air_kind[rows, h, 0] += jh["leg"]
    state.h_air_kind[rows, h, 1] += jh["e_empty"]
    state.h_air_kind[rows, h, 2] += jh["e_fuel"]
    state.lj_id[rows, h], state.lj_a[rows, h], state.lj_b[rows, h] = j, a, b
    state.lj_S[rows, h], state.lj_D[rows, h], state.lj_Z[rows, h], state.lj_E[rows, h] = jh["S"], jh["D"], jh["Z"], jh["E"]
    state.lj_persons[rows, h] = persons
    state.hh_left[rows] -= jh["hh"]
    _append_ride(state, rows, 1, team, j, ward, team_from, now, jh["R"], jh["S"], jh["E"], jh["W"], to_a_sel,
                 cost_b_j, jh["hh"])
    jh["job"] = j
    return jh


def book_join(fleet: Fleet, state: HeliState, rows, h, now, team, ward, team_from, to_a_sel, cost_b_j, quote_W,
              persons, hold=0.0) -> dict:
    """Book a seat in the last booked job of helicopter h (plan, section 5.1, item 5). No helicopter array and no
    budget change. It stops with `RuntimeError` if the join does not exist, if the arrival differs from the quote, or
    if the budget does not pay the hold of E31 J8 that the team takes with the join."""
    rows = np.asarray(rows, dtype="int64")
    if len(rows) == 0:
        return {"job": np.zeros(0, dtype="int64")}
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError("book_join: a campaign has two bookings in one call")
    h = np.broadcast_to(np.asarray(h, "int64"), rows.shape)
    persons = np.broadcast_to(np.asarray(persons), rows.shape)
    now = np.broadcast_to(np.asarray(now, dtype="float64"), rows.shape)
    j = state.lj_id[rows, h].astype("int64")
    R = now + np.asarray(to_a_sel, dtype="float64")
    W = state.lj_E[rows, h] + np.asarray(cost_b_j, dtype="float64")
    if not fleet.shared or (j < 0).any():
        raise RuntimeError("book_join: no booked job to join")
    if (R > state.lj_S[rows, h] + EPS).any():
        raise RuntimeError("book_join: the team is not at the pick-up row at the start of the boarding")
    if (state.lj_persons[rows, h] + persons > fleet.seats[h]).any():
        raise RuntimeError("book_join: more persons than seats")
    if (np.abs(W - np.asarray(quote_W)) > 1e-9).any():
        raise RuntimeError("book_join: the price differs from the quote")
    if fleet.hold_at_booking and (np.asarray(hold, dtype="float64") > state.avail(rows) + EPS).any():
        raise RuntimeError("book_join: the budget does not pay the hold")
    slot = state.job_nteam[rows, j].astype("int64")
    if (slot >= state.C).any():
        raise RuntimeError("book_join: the team list of the job is full")
    state.job_team[rows, j, slot] = team
    state.job_nteam[rows, j] += 1
    state.job_persons[rows, j] += persons
    state.lj_persons[rows, h] += persons
    _append_ride(state, rows, 2, team, j, ward, team_from, now, R, state.lj_S[rows, h], state.lj_E[rows, h], W,
                 to_a_sel, cost_b_j, 0.0)
    return {"job": j, "R": R, "S": state.lj_S[rows, h].copy(), "E": state.lj_E[rows, h].copy(), "W": W}


def audit(fleet: Fleet, state: HeliState, T, persons=None, start=None) -> list:
    """The checks T6 to T9 of the plan (section 7) on the job table and the ride table. It returns a list of failures.

    `T` is the hours of a team (scalar or (B,)). `persons` (B, K) are the persons of each team, the world value if
    `None`. The checks: the jobs of one helicopter do not overlap and follow rule 9 (T6), the fuel (T7), the air hours
    (T8), and the seats and the joins (T9). A job ends before the hours of its teams end, and no booking is before the
    start hour of its aircraft. T7 also checks the empty leg to each pick-up row and the rule H-S3 of a job through a
    fuel place (review findings 1 and 2). `start` is a dictionary with
    the arrays `h_pos`, `h_free` and `h_fuel` (B, H) of the state before the first job. If it is `None`, each
    helicopter starts at its start row and its start hour with a full tank."""
    fail = []
    T = np.broadcast_to(np.asarray(T, dtype="float64"), (state.B,))
    tol = 1e-9
    for i in range(state.B):
        nj, nr = int(state.job_n[i]), int(state.ride_n[i])
        if start is None:
            prev_E, prev_b, prev_fuel = fleet.start_hour.copy(), fleet.start_row.copy(), fleet.tank.copy()
        else:
            prev_E = np.asarray(start["h_free"], dtype="float64")[i].copy()
            prev_b = np.asarray(start["h_pos"]).astype("int64")[i].copy()
            prev_fuel = np.asarray(start["h_fuel"], dtype="float64")[i].copy()
        prev_t = -INF
        for j in range(nj):
            h, q, k = int(state.job_h[i, j]), int(state.job_q[i, j]), int(state.job_k[i, j])
            a, b = int(state.job_a[i, j]), int(state.job_b[i, j])
            s, A, S, D, Z, E = (float(getattr(state, "job_" + x)[i, j]) for x in ("s", "A", "S", "D", "Z", "E"))
            t = float(state.job_t[i, j])
            f0, f1, fe = float(state.job_fuel0[i, j]), float(state.job_fuel1[i, j]), float(state.job_fuel_end[i, j])
            tag = f"campaign {i} job {j}"
            air = fleet.air[h]
            # T6
            if t < prev_t - tol:
                fail.append(f"T10 {tag}: the hour of the booking decreases")
            prev_t = t
            if s < prev_E[h] - tol or s < t - tol:
                fail.append(f"T6 {tag}: start {s} before the free hour {prev_E[h]} or the booking {t}")
            if t < fleet.start_hour[h] - tol:
                fail.append(f"T6 {tag}: booking at hour {t} before the start hour {fleet.start_hour[h]} of the aircraft")
            if q != prev_b[h]:
                fail.append(f"T6 {tag}: starts at row {q}, the helicopter is at row {prev_b[h]}")
            if not (s <= A + tol and A <= S + tol and S <= D + tol and D < Z and Z <= E + tol):
                fail.append(f"T6 {tag}: hours not in sequence {s, A, S, D, Z, E}")
            if not fleet.km[a, b] > 0.0:
                fail.append(f"T6 {tag}: the two rows have the distance 0")
            if abs(D - S - fleet.stop[h, a]) > tol or abs(Z - D - air[a, b]) > tol or abs(E - Z - fleet.stop[h, b]) > tol:
                fail.append(f"T6 {tag}: the hours do not follow rule 9")
            if E > T[i] + tol:
                fail.append(f"T6 {tag}: the job ends after the hours of the team")
            # T7
            if abs(f0 - prev_fuel[h]) > tol:
                fail.append(f"T7 {tag}: fuel before the job {f0} is not the fuel after the job before {prev_fuel[h]}")
            if f1 < fleet.reserve[h] + fleet.to_fuel[h, b] - tol:
                fail.append(f"T7 {tag}: the fuel at the landing does not pay the leg to a fuel place")
            if k >= 0:
                if f0 - air[q, k] < fleet.reserve[h] - tol:
                    fail.append(f"T7 {tag}: the helicopter cannot reach the fuel row")
                if not fleet.is_fuel[k]:
                    fail.append(f"T7 {tag}: row {k} is not a fuel row")
            elif f0 - air[q, a] < fleet.reserve[h] - tol:
                # A fuel row as the pick-up row is no exception: the empty leg uses the fuel before the job (finding 1).
                fail.append(f"T7 {tag}: the helicopter cannot reach the pick-up row")
            if k >= 0:
                # H-S3: a job through a fuel place exists only if the direct job fails the fuel test. The margin tol
                # keeps a direct job that fails at the limit of the test out of this check.
                u_a = fleet.tank[h] if fleet.is_fuel[a] else f0 - air[q, a]
                if (f0 - air[q, a] >= fleet.reserve[h] + tol
                        and u_a - air[a, b] >= fleet.reserve[h] + fleet.to_fuel[h, b] + tol):
                    fail.append(f"T7 {tag}: a job through a fuel place, but the direct job passes the fuel test (H-S3)")
            if max(f0, f1, fe) > fleet.tank[h] + tol:
                fail.append(f"T7 {tag}: a fuel value is above the tank")
            if abs(fe - (fleet.tank[h] if fleet.is_fuel[b] else f1)) > tol:
                fail.append(f"T7 {tag}: the fuel after the landing row is wrong")
            # T9
            teams = state.job_team[i, j][state.job_team[i, j] >= 0]
            per = (np.full(len(teams), fleet.persons) if persons is None else np.asarray(persons)[i, teams])
            if int(state.job_persons[i, j]) > fleet.seats[h]:
                fail.append(f"T9 {tag}: more persons than seats")
            if int(state.job_persons[i, j]) != int(per.sum()) or int(state.job_nteam[i, j]) != len(teams):
                fail.append(f"T9 {tag}: the persons or the teams do not agree with the team list")
            prev_E[h], prev_b[h], prev_fuel[h] = E, b, fe
        # T8
        used = float(state.hh_start[i] - state.hh_left[i])
        sums = [float(state.job_air[i, :nj].sum()), used, float(state.h_air[i].sum()), float(state.h_air_kind[i].sum())]
        if max(sums) - min(sums) > 1e-9:
            fail.append(f"T8 campaign {i}: the sums of the air hours differ {sums}")
        if state.hh_left[i] < -tol:
            fail.append(f"T8 campaign {i}: the helicopter hours left are below 0")
        # T9, the rides
        for r in range(nr):
            jb = int(state.ride_job[i, r])
            if not 0 <= jb < nj or int(state.ride_team[i, r]) not in state.job_team[i, jb].tolist():
                fail.append(f"T9 campaign {i} ride {r}: the team is not in the team list of its job")
            if state.ride_kind[i, r] == 2 and (state.ride_hh[i, r] != 0.0 or state.ride_R[i, r] > state.ride_S[i, r] + tol):
                fail.append(f"T9 campaign {i} ride {r}: a join with helicopter hours or a late team")
        rides_of = np.bincount(state.ride_job[i, :nr], minlength=nj)[:nj] if nr else np.zeros(nj, dtype=int)
        if (rides_of != state.job_nteam[i, :nj]).any():
            fail.append(f"T9 campaign {i}: the rides of a job differ from its team count")
    return fail


# ---------------------------------------------------------------------------------------------------------------
# C7. The request counters and the report of each method (plan, section 6)
# ---------------------------------------------------------------------------------------------------------------

def ideal_arrival(fleet: Fleet, tabs: dict, rows, to_a, ward, now) -> np.ndarray:
    """The ideal flight of section 6: `now` + the lowest sum over the aircraft types and the pick-up rows of the ground
    trip to the pick-up row and the `tail` of the static table. Zero wait, no fuel stop. Shape (n,). Infinite if no
    aircraft exists or no pick-up row reaches the ward."""
    rows = np.asarray(rows)
    ward = np.asarray(ward)
    n = len(rows)
    if not fleet.H or not fleet.L:
        return np.full(n, INF)
    # One gather of the n needed columns. tabs["tail"][rows] first would copy (n, T, L, N); with 123 landing rows
    # that copy is above 32 MB and took most of the world step (probe of the review of step 7). Same values.
    tail = tabs["tail"][rows, :, :, ward]                                            # (n, T, L)
    best = (np.asarray(to_a)[:, None, :] + tail).min(axis=(1, 2))
    return np.asarray(now, dtype="float64") + best


def count_requests(fleet: Fleet, tabs: dict, state: HeliState, Q: dict, rows, ward, x) -> dict:
    """Add one decision of each campaign `rows` (team of Q, ward `ward`, transport `x`) to the request counters.

    A decision is a request if the world has an aircraft and the ideal flight arrives before the ground trip. A request
    is offered if one flight option of the ward is `ok`, served if the team takes a flight, and shared if the flight is
    a join. A request that is not offered gets one reason, in this order: `no_aircraft` (no aircraft started that has
    the seats for the persons of the team), `slow`
    (a new job is valid, or a join exists, and the mask, the hold or the hours of the team remove it), `limit` (a pair
    passes the fuel and budget tests, and the booking limit of S5-7 removes each such pair), `budget` (a
    pair passes a fuel test, and no pair passes the budget test), `fuel` (no helicopter passes a fuel test). Thus
    requests = offered + refused and offered = served + declined. The tests use the first and the second landing row
    (S5-8). It returns the boolean arrays of the decision."""
    rows, ward, x = (np.asarray(v).astype("int64") for v in (rows, ward, x))
    n, H = len(rows), fleet.H
    out = {key: np.zeros(n, dtype=bool) for key in ("request", "offered", "served", "shared", "no_aircraft", "slow",
                                                    "limit", "budget", "fuel")}
    if n == 0 or H == 0:
        return out
    now = Q["now"][rows]
    ideal = ideal_arrival(fleet, tabs, rows, Q["to_a"][rows], ward, now)
    with np.errstate(invalid="ignore"):
        req = ideal < now + Q["ground"][rows, ward] - EPS
    offered = Q["ok"][rows, 1:, ward].any(axis=1)
    cols = Q["cols"]
    started = (cols["started"] & cols["seat"])[rows].any(axis=1)                    # a team with too many persons: no_aircraft
    fuel_any = np.zeros(n, dtype=bool)
    valid = Q["join_exists"][rows].any(axis=1)
    valid0 = valid.copy()                                                            # with no booking limit (S5-7)
    rows_tab = [("need", "leg_b")] + ([("need2", "leg_b2")] if "need2" in tabs else [])   # S5-8: the two landing rows
    for h in range(H):
        t = int(fleet.type_of[h])
        for k_need, k_leg in rows_tab:
            need = tabs[k_need][rows, t, :, ward]                                    # (n, L), one gather (see ideal_arrival)
            legb = tabs[k_leg][rows, t, :, ward]
            fd = need <= cols["slack_d"][rows, h]
            fv = ~fd & (need <= cols["slack_v"][rows, h])
            fuel_any |= (fd | fv).any(axis=1)
            valid |= ((fd & (legb <= cols["bud_d"][rows, h])) | (fv & (legb <= cols["bud_v"][rows, h]))).any(axis=1)
            valid0 |= ((fd & (legb <= cols["bud_d0"][rows, h])) | (fv & (legb <= cols["bud_v0"][rows, h]))).any(axis=1)
    refused = req & ~offered
    out["request"], out["offered"] = req, req & offered
    out["served"], out["shared"] = req & (x > 0), req & (x > H)
    out["no_aircraft"] = refused & ~started
    out["slow"] = refused & started & valid
    out["limit"] = refused & started & ~valid & valid0
    out["budget"] = refused & started & ~valid0 & fuel_any
    out["fuel"] = refused & started & ~valid0 & ~fuel_any
    for key, field in (("request", "req_ideal"), ("offered", "req_offered"), ("served", "req_served"),
                       ("shared", "req_shared"), ("no_aircraft", "req_no_aircraft"), ("fuel", "req_fuel"),
                       ("budget", "req_budget"), ("slow", "req_slow"), ("limit", "req_limit")):
        np.add.at(getattr(state, field), rows, out[key].astype("int32"))
    return out


def _ground_spans(fleet: Fleet, state: HeliState, i: int, h: int, T: float) -> list:
    """The spans (row, start, end) in which helicopter h of campaign i is on the ground, cut to [start hour, T]."""
    spans = []
    pos, free = int(fleet.start_row[h]), float(fleet.start_hour[h])
    for j in range(int(state.job_n[i])):
        if int(state.job_h[i, j]) != h:
            continue
        s, A, D, Z, E = (float(getattr(state, "job_" + key)[i, j]) for key in ("s", "A", "D", "Z", "E"))
        a, b, k = int(state.job_a[i, j]), int(state.job_b[i, j]), int(state.job_k[i, j])
        spans.append((pos, free, s))                                                 # idle at the row of the job before
        if k >= 0:
            t_k = s + fleet.air[h, pos, k]
            spans.append((k, t_k, t_k + fleet.refuel[k]))                            # the stop only for fuel
        spans.append((a, A, D))                                                      # at the pick-up row
        spans.append((b, Z, E))                                                      # at the landing row
        pos, free = b, E
    spans.append((pos, free, max(free, T)))
    return [(r, max(lo, float(fleet.start_hour[h])), min(hi, T)) for r, lo, hi in spans]


def report(fleet: Fleet, state: HeliState, i: int, T: float) -> dict:
    """The report of section 6 for campaign i: jobs, rides, joins, fuel stops, helicopter hours, waits at the pick-up
    row, blocked hours and the request counters."""
    nj, nr, H = int(state.job_n[i]), int(state.ride_n[i]), fleet.H
    kind = state.ride_kind[i, :nr]
    air = state.job_air[i, :nj]
    jh = state.job_h[i, :nj].astype("int64")
    per_h = lambda v: [float(v[jh == h].sum()) for h in range(H)]
    wait = state.ride_S[i, :nr] - state.ride_R[i, :nr]
    blocked = state.job_S[i, :nj] - state.job_A[i, :nj]
    closed = state.job_S[i, :nj] - state.job_s[i, :nj]
    away = []
    for h in range(H):
        away.append(float(sum(max(0.0, hi - lo) for r, lo, hi in _ground_spans(fleet, state, i, h, float(T))
                              if not fleet.is_fuel[r])))
    req = {key: int(getattr(state, "req_" + key)[i]) for key in ("ideal", "offered", "served", "shared", "no_aircraft",
                                                                  "fuel", "budget", "slow", "limit")}
    refused = req["ideal"] - req["offered"]
    return {
        "jobs": nj, "rides": nr, "joins": int((kind == 2).sum()),
        "shared_jobs": int((state.job_nteam[i, :nj] >= 2).sum()),
        "shared_at_hour_0": int(((kind == 2) & (state.ride_t[i, :nr] <= 1e-9)).sum()),
        "fuel_stops": int((state.job_k[i, :nj] >= 0).sum()),
        "hh_start": float(state.hh_start[i]), "hh_left": float(state.hh_left[i]),
        "hh_used": float(state.hh_start[i] - state.hh_left[i]),
        "hh_with_team": float(air[:, 0].sum()), "hh_empty": float(air[:, 1].sum()), "hh_to_fuel": float(air[:, 2].sum()),
        "hh_with_team_each": per_h(air[:, 0]), "hh_empty_each": per_h(air[:, 1]), "hh_to_fuel_each": per_h(air[:, 2]),
        "wait_at_pick_up_mean": float(wait.mean()) if nr else 0.0,
        "wait_at_pick_up_max": float(wait.max()) if nr else 0.0,
        "blocked_idle_hours": float(blocked.sum()), "blocked_idle_hours_each": per_h(blocked),
        "closed_before_boarding_hours": float(closed.sum()), "closed_before_boarding_hours_each": per_h(closed),
        "hours_away_from_fuel_each": away,
        "last_leg_to_fuel_hours": float(sum(fleet.to_fuel[h, int(state.h_pos[i, h])] for h in range(H))),
        "requests": req["ideal"], "requests_offered": req["offered"], "requests_served": req["served"],
        "requests_shared": req["shared"], "requests_refused": refused,
        "requests_refused_no_aircraft": req["no_aircraft"], "requests_refused_fuel": req["fuel"],
        "requests_refused_budget": req["budget"], "requests_refused_slow": req["slow"],
        "requests_refused_limit": req["limit"], "jobs_second_landing_row": int(state.job_row2[i, :nj].sum()),
        "requests_declined": req["offered"] - req["served"],
        "share_of_requests_served": (req["served"] / req["ideal"]) if req["ideal"] else float("nan"),
    }


# ---------------------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------------------

def believed_hours(draws: np.ndarray, no_path_hours: float = 50.0) -> np.ndarray:
    """The believed ground hours of the static table of H-S5 (E31 J8) from the draws of the road model (D, ..., P).

    The value is the mean of the hours over the draws with a ground path, plus the chance of no ground path times
    `no_path_hours` (50 h, the value of E30c C1). A pair with no ground path in each draw stays infinite. In study 1 the
    teams know the road state, so the one draw is the true table and the result equals it. Step 10 gives the draws of
    the belief."""
    d = np.asarray(draws, dtype="float64")
    fin = np.isfinite(d)
    n_fin = fin.sum(axis=0)
    p_none = 1.0 - n_fin / d.shape[0]
    mean = np.where(fin, d, 0.0).sum(axis=0) / np.maximum(n_fin, 1)
    return np.where(n_fin > 0, mean + p_none * float(no_path_hours), INF)
