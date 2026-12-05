"""The campaign class."""
from __future__ import annotations

import world3_setup as W3

multi, _AREA = W3.start_area()       # noqa: E402
P = W3.planner()                     # noqa: E402

import heapq                         # noqa: E402
import time                          # noqa: E402

import numpy as np                   # noqa: E402

import heli                          # noqa: E402
import world3_belief as B3           # noqa: E402
import world3_heli as H3             # noqa: E402
import world3_roads as R3            # noqa: E402

EPS = 1e-9
GROUND, FLIGHT = H3.GROUND, H3.FLIGHT
E_FREE, E_BLOCK = 0, 2                                   # cause of a decision in the quote (Q["event"])
WHY_START, WHY_SURVEY, WHY_BLOCK, WHY_WAIT = 0, 1, 2, 3
WHY_NAMES = ("start", "survey end", "missed block", "end of a wait")
_OBS, _STOP = 0, 2                                       # kinds of a hidden event
_TEAM_KEYS = ("clock", "pos", "place", "team_job", "fly_from", "fly_to", "ticket")
COUNT_KEYS = ("missed", "observed", "changes", "ground_trips", "flights", "cancels", "after_landing", "moved",
              "dropped", "wait_ends", "decisions")

_ROUTER: dict = {}
_ISO: dict = {}


def start(threads: int = 8, cls=None):
    """Start one process of the third world. Returns (P, multi, world), as world3_setup.start()."""
    return W3.start(threads=threads, cls=cls)


def router() -> B3.Router3:
    """The fixed arrays of the believed roads. One object for each process. It is checked against the roads."""
    if "r" not in _ROUTER:
        rt = B3.router()
        rt.check_roads(R3.load())
        _ROUTER["r"] = rt
    return _ROUTER["r"]


def nodamage_table(area) -> np.ndarray:
    """The ground hours with no damage, (P, P) float64 (plan choice A12, data job D5).

    The source is nodamage_car.npy of the table folder. On a machine with no such file, the rows of the
    reference places come from a belief with no block, cast to float32 as in the file. Each other row is then
    infinite. The remoteness weight reads only the rows of the reference places."""
    if "t" not in _ISO:
        path = W3.TABLE_FOLDER / W3.NODAMAGE_FILE
        if path.exists():
            _ISO["t"], _ISO["source"] = np.load(path).astype("float64"), "file"
        else:
            rt = router()
            places = np.asarray(area.places, dtype="int64")
            tab = np.full((rt.P, rt.P), np.inf)
            tab[places] = B3.Belief3(rt, np.zeros(rt.S, dtype=bool)).rows(places).astype("float32")
            _ISO["t"], _ISO["source"] = tab, "belief with no block"
    return _ISO["t"]


def iso_weights(area, b: int, table=None):
    """The remoteness weight of each municipality, (B, municipalities), from the table with no damage.

    A copy of world2_sim.iso_weights (orders fix 2). `table` replaces the table (tests). None if the score form
    has no weight."""
    fn = {"isolation": multi.isolation_weights, "isolation_power": multi.isolation_power_weights}.get(area.unseen_mode)
    if fn is None:
        return None
    if table is not None:
        w = fn(area, np.asarray(table, dtype="float64")[None])
    else:
        if "w" not in _ISO:
            _ISO["w"] = fn(area, nodamage_table(area)[None])
        w = _ISO["w"]
    return np.repeat(w, int(b), axis=0)


class _Leg:
    """One booked leg of one team, with the old values of its entries.

    x is the transport (0 ground, 1 flight). hour is the hour of the booking, end the booked survey end.
    A flight leg has the ticket of its booking, the pick-up point a_pt, the landing point b_pt, the arrival R
    of the team at the pick-up row, the boarding hour and the landing hour. parts holds the routes of the leg
    as (route, start hour, part number). Part 0 is the ground leg from the place of the team. Part 1 is the leg
    after a landing. stop is None, or (hour, key place, section, part) of the block that ended the leg."""

    __slots__ = ("i", "k", "ward", "x", "hour", "end", "end0", "old", "ticket", "a_pt", "b_pt", "R", "board", "land",
                 "parts", "aborted", "dropped", "stop", "why", "place0", "bits0")

    def __init__(self, i: int, k: int, ward: int):
        self.i, self.k, self.ward = int(i), int(k), int(ward)
        self.x, self.hour, self.end, self.end0, self.old = 0, 0.0, 0.0, 0.0, {}
        self.ticket, self.a_pt, self.b_pt = -1, -1, -1
        self.R, self.board, self.land = np.nan, np.nan, np.nan
        self.parts, self.aborted, self.dropped, self.stop = [], False, False, None
        self.why, self.place0, self.bits0 = 0, -1, None


class Campaign(P.PlannerCampaign):
    """A batch of campaigns of the third world. See the module text.

    Arguments. truth and report are bool arrays (B, S), true for a blocked section. pool gives the flight hours
    of each campaign (default, the world value of 50 hours). teams is the team count. min_saving replaces the
    flight threshold of the standard transport. trace keeps the believed bits of each booking (tests).

    Public arrays. place (B, K), fly_from and fly_to (B, K) the boarding hour and the landing hour of the booked
    flight of a team (nan if none), ticket (B, K) the ticket of that booking (-1 if none), road_report (B, S),
    q (S,) the block chance before the event, belief (list of B Belief3 objects), queue (world3_heli.Queue),
    count (dictionary of counters for each campaign), decided (the legs of each campaign), end_hour (B, K)."""

    def __init__(self, area, truth, report, y, pool=None, teams=None, fleet=None, min_saving=None, trace: bool = False):
        b = len(y)
        rt = self.router = router()
        truth, report = np.array(truth, dtype=bool), np.array(report, dtype=bool)
        if truth.shape != (b, rt.S) or report.shape != (b, rt.S):
            raise ValueError(f"the truth and the report need the shape ({b}, {rt.S})")
        fl = getattr(area, "fleet", None) if fleet is None else fleet
        if fl is None or not fl.L:
            raise SystemExit("STOP. the third world needs a fleet with landing rows")
        if int(fl.pt.min()) < len(area.n):
            raise SystemExit("STOP. a landing row is at a ward point. Row P of the cost table cannot hold two hours")
        self._truth, self.road_report, self.q = truth, report, rt.q
        self.belief = [B3.Belief3(rt, report[i]) for i in range(b)]
        self.trace = bool(trace)
        self.row_p = rt.P
        self._events = [[] for _ in range(b)]
        self._seq = 0
        self._made = False
        self.count = {key: np.zeros(b, dtype="int64") for key in COUNT_KEYS}
        self.decided = [[] for _ in range(b)]
        self.timing = {"rows": 0.0, "tables": 0.0, "quote": 0.0, "events": 0.0, "outcome": 0.0, "refresh": 0}
        # The cost table. The landing rows hold the believed hours. Row P is the row of the team that decides.
        cost = np.full((b, rt.P + 1, rt.P), np.inf)
        cost[:, rt.P] = 0.0
        t0 = time.perf_counter()
        for i in range(b):
            cost[i, fl.pt] = self.belief[i].rows(fl.pt)
        self.timing["rows"] += time.perf_counter() - t0
        self._tab_ver = [bel.version for bel in self.belief]
        # The parent computes a remoteness weight from the rows of the reference places. Those rows are not
        # part of this table, so they hold 1 hour during the constructor. iso_w gets the right value below.
        places = np.asarray(area.places, dtype="int64")
        places = places[~np.isin(places, fl.pt)]               # a landing row keeps its believed hours
        cost[:, places] = 1.0
        t0 = time.perf_counter()
        with np.errstate(all="ignore"):
            super().__init__(area, cost, y, pool=pool, teams=teams, fleet=fleet, road_ids=None, flight_cache=None)
        self.timing["tables"] += time.perf_counter() - t0
        if self.cost.shape[1:] != (rt.P + 1, rt.P) or self.n_w >= rt.P:
            raise SystemExit("STOP. the points of the belief arrays are not the points of the area")
        self.cost[:, places] = np.inf
        self.iso_w = iso_weights(area, b)
        if min_saving is not None:
            self.min_saving = np.broadcast_to(np.asarray(min_saving, dtype="float64"), (b,)).copy()
            self._opt = None

    # ----- state -----

    def _setup(self) -> None:
        """The arrays that need the arrays of the parent. The first selection calls it."""
        if self._made:
            return
        self.place = self.pos.astype("int64").copy()
        self.fly_from = np.full((self.b, self.K), np.nan)
        self.fly_to = np.full((self.b, self.K), np.nan)
        self.ticket = np.full((self.b, self.K), -1, dtype="int64")
        self.end_hour = np.full((self.b, self.K), np.nan)
        self._cause = np.zeros((self.b, self.K), dtype="int8")
        self._why = np.zeros((self.b, self.K), dtype="int8")
        self._ticket_leg = [{} for _ in range(self.b)]
        self.queue = H3.Queue(self.fleet, self.heli)           # it runs the load check of the fleet (rule H7)
        self._landing = set(int(p) for p in self.fleet.pt)
        self.team_count = int(self.active[0].sum()) if self.b else 0     # 11 or 5 (rule C2)
        self._made = True

    def in_flight(self, hour=None) -> np.ndarray:
        """True for each team between the boarding hour and the landing hour of its booked flight, (B, K).
        `hour` is one number or one number for each campaign. The default is the decision hour."""
        self._setup()
        hour = self.now if hour is None else np.broadcast_to(np.asarray(hour, dtype="float64"), (self.b,))
        with np.errstate(invalid="ignore"):
            return (self.fly_from <= hour[:, None] + EPS) & (hour[:, None] < self.fly_to - EPS)

    def why(self) -> np.ndarray:
        """The cause of the present decision of each campaign, (B,). See WHY_NAMES."""
        self._setup()
        return self._why[self.rows, self.team].copy()

    def belief_stats(self) -> np.ndarray:
        """(B, 3). Share of the sections that a team saw, count of the seen sections that differed from the
        report, and the share of the seen sections that differed from the report."""
        out = np.zeros((self.b, 3))
        for i, bel in enumerate(self.belief):
            seen = int(bel.observed.sum())
            diff = int((bel.observed & (bel.bits != self.road_report[i])).sum())
            out[i] = (seen / len(bel.bits), diff, diff / max(seen, 1))
        return out

    def _refresh(self, i: int) -> None:
        """Write the landing rows of campaign i again and make its flight table again, after a belief change."""
        t0 = time.perf_counter()
        fl, bel = self.fleet, self.belief[i]
        self.cost[i, fl.pt] = bel.rows(fl.pt)
        t1 = time.perf_counter()
        tab = heli.flight_table(fl, self.cost[i], self.n_w)
        for key, value in tab.items():
            self.tab[key][i] = value
        self._tab_ver[i] = bel.version
        self.timing["rows"] += t1 - t0
        self.timing["tables"] += time.perf_counter() - t1
        self.timing["refresh"] += 1

    def _forget(self, i: int, place: int) -> None:
        """Drop the search tree of a place that no team uses (memory). A landing point keeps its tree."""
        place = int(place)
        if place in self._landing or (self.place[i] == place).any():
            return
        trees = getattr(self.belief[i], "_tree", None)
        if isinstance(trees, dict):
            trees.pop(place, None)

    # ----- the quote -----

    def options(self) -> dict:
        """The quote of each option for the team that decides. Cached until the next selection or belief change.

        Row P of the cost table holds the believed hours of the deciding team to each point. The ward columns
        give the ground trip. The columns of the landing points give the leg to each pick-up row."""
        if self._opt is None:
            self._setup()
            t0 = time.perf_counter()
            b, n, npt = self.b, self.n_w, self.row_p
            k = self.team
            gh = np.full((b, n), np.inf)
            risk, cnt = np.zeros((b, n)), np.zeros((b, n), dtype="int32")
            place = self.place[self.rows, k].copy()
            for i in range(b):
                bel = self.belief[i]
                if bel.version != self._tab_ver[i]:
                    self._refresh(i)
                if self.live[i]:
                    row = bel.row(int(place[i]))
                    self.cost[i, npt] = row
                    rk, ct = bel.risk(int(place[i]))
                    gh[i], risk[i], cnt[i] = row[:n], rk[:n], ct[:n]
            t1 = time.perf_counter()
            self.heli.hh_hold[:] = 0.0
            Q = heli.options_batch(self.fleet, self.tab, self.heli, self.cost, self.now, np.full(b, npt, dtype="int64"),
                                   self.persons[self.rows, k], self.survey, self.T, ~np.isfinite(self.done_at),
                                   self.live, self.min_saving, extra_mask=self.order_mask(), cut=self.cut,
                                   limit=self.limit)
            if Q["ok"][:, 2:].any():
                raise RuntimeError("the quote permits a join. The third world has no shared flight (rule H2)")
            Q["team_pos"] = self.pos[self.rows, k].copy()
            Q["place"] = place
            Q["event"] = self._cause[self.rows, k].copy()
            Q["ground_hours"] = gh
            Q["ground_ok"] = Q["ok"][:, GROUND].copy()
            Q["risk"], Q["risk_count"] = risk, cnt
            self._opt = Q
            self.timing["quote"] += time.perf_counter() - t1
        return self._opt

    # ----- readers of the parent, with the hours of the belief (orders fix 3) -----

    def _team_hours(self) -> np.ndarray:
        """(B, K, N) believed hours from the place of each active team to each ward. A team on a leg has the
        place of its booked arrival."""
        self._setup()
        n = self.n_w
        out = np.full((self.b, self.K, n), np.inf)
        for i in range(self.b):
            kk = np.nonzero(self.active[i])[0]
            if len(kk):
                out[i, kk] = self.belief[i].rows(self.place[i, kk])[:, :n]
        return out

    def others(self) -> np.ndarray:
        """Lowest believed hours from any other team to each ward, (B, N). A team that waits does not count."""
        return np.where(self._others_mask(), np.inf, self._team_hours()).min(axis=1)

    def others_ready(self) -> np.ndarray:
        """Earliest hours from now at which another team can arrive at each ward, (B, N)."""
        c = self._team_hours() + np.maximum(self.clock - self.now[:, np.newaxis], 0.0)[:, :, np.newaxis]
        return np.where(self._others_mask(), np.inf, c).min(axis=1)

    def _fits_later(self, rr: np.ndarray) -> np.ndarray:
        """The parent reads the cost table at the place of the team. Row P holds the hours of the team."""
        self.options()
        k = self.team[rr]
        true = self.pos[rr, k].copy()
        self.pos[rr, k] = self.row_p
        try:
            return super()._fits_later(rr)
        finally:
            self.pos[rr, k] = true

    def no_access_wards(self, i: int) -> int:
        """The wards of campaign i with no believed ground way from the start and no flight with a walk."""
        ground = ~np.isfinite(self.belief[i].row(int(self.starts[i, 0]))[: self.n_w])
        fly = np.isfinite(self.tab["tail"][i]).any(axis=(0, 1))
        return int((ground & ~fly).sum())

    # ----- hidden events -----

    def _push(self, i: int, hour: float, kind: int, team: int, data) -> None:
        self._seq += 1
        heapq.heappush(self._events[i], [float(hour), self._seq, kind, int(team), data])

    def _key(self, i: int) -> float:
        return float(np.where(self.active[i], np.where(self.waits[i], self.wake_at[i], self.clock[i]), np.inf).min())

    def _due(self) -> bool:
        return any(ev and ev[0][0] <= self._key(i) + EPS for i, ev in enumerate(self._events))

    def _apply_events(self) -> None:
        """Apply each hidden event with an hour at or before the lowest key of its campaign, in the order of the
        hours. An event can change the key (a team that stops gets its true hour), so the key is read again."""
        t0 = time.perf_counter()
        for i, ev in enumerate(self._events):
            while ev and ev[0][0] <= self._key(i) + EPS:
                hour, _, kind, team, data = heapq.heappop(ev)
                self._apply(i, hour, kind, team, data)
        self.timing["events"] += time.perf_counter() - t0

    def _apply(self, i: int, hour: float, kind: int, team: int, data) -> None:
        leg = data[0]
        if leg.aborted:
            return                                             # the leg ended at an earlier stop
        if kind == _OBS:
            sec = int(data[2])
            bel = self.belief[i]
            if not bel.observed[sec]:
                self.count["observed"][i] += 1
                self._opt = None
            if bel.observe(sec, bool(self._truth[i, sec])):
                self.count["changes"][i] += 1
                self._opt = None
        else:
            _, part, code, place, sec = data
            self._stop(i, leg, hour, code, int(place), int(part), int(sec))

    def _outcome(self, leg: _Leg) -> None:
        """The true outcome of a booked leg. It makes the hidden events of the leg.

        A team sees each section of its route at the hour at which it reaches the near end node (observation).
        If the section is blocked, the team stops at that end node (a missed block). The leg ends at its first
        stop. Each section of the route is believed open at the booking, so an open section changes nothing."""
        t_start = time.perf_counter()
        i, k = leg.i, leg.k
        truth = self._truth[i]
        npt, kp = self.router.P, self.router.KP
        for route, t0, part in leg.parts:
            kinds, secs, frms, ts = route["kind"], route["sec"], route["frm"], route["t0"]
            for s in range(len(kinds)):
                if int(kinds[s]) != B3.SECTION:
                    continue
                sec, here, frm = int(secs[s]), float(t0) + float(ts[s]), int(frms[s])
                if not npt <= frm < kp:
                    raise RuntimeError("a step over a section does not start at an end node")
                self._push(i, here, _OBS, k, (leg, part, sec))
                if truth[sec]:
                    self._push(i, here, _STOP, k, (leg, part, E_BLOCK, frm, sec))
                    self.timing["outcome"] += time.perf_counter() - t_start
                    return
        self.timing["outcome"] += time.perf_counter() - t_start

    def _new_leg(self, i: int, k: int, ward: int) -> _Leg:
        leg = _Leg(i, k, ward)
        leg.old = {name: getattr(self, name)[i, k].copy() for name in _TEAM_KEYS}
        leg.hour = float(self.now[i])
        leg.why = int(self._why[i, k])
        leg.place0 = int(self.place[i, k])
        if self.trace:
            leg.bits0 = self.belief[i].bits.copy()
        return leg

    def undo(self, leg: _Leg, hour: float, after_flight: bool = False) -> None:
        """Take back the booking of a leg that ended at a stop. Only the entries of the team of the leg change.

        The claim of the ward ends. The clock and the place of the team get their old values (the caller then
        sets the true hour and place). Nothing in the helicopter state changes here. After a flight that the
        team made, its job and its flight hours stay. Then each team that waits gets an event at `hour`."""
        i, k, j = leg.i, leg.k, leg.ward
        self.done_at[i, j] = np.inf
        if not self.routes[i][k] or self.routes[i][k][-1] != j:
            raise RuntimeError("the last ward of a team is not the ward of its booked leg")
        self.routes[i][k].pop()
        keep = ("team_job", "fly_from", "fly_to", "ticket") if after_flight else ()
        for name in _TEAM_KEYS:
            if name not in keep:
                getattr(self, name)[i, k] = leg.old[name]
        if not after_flight and leg.x > 0:
            self.team_job[i, k] = -1                           # the team misses its flight
            self.fly_from[i, k] = self.fly_to[i, k] = np.nan
            self.ticket[i, k] = -1
        leg.aborted = True
        self._opt = None
        self.wake(np.array([i]), np.array([hour]))

    def shift(self, leg: _Leg, W: float, S: float, E: float, job: int) -> None:
        """Move a booked flight leg to the new hours of its job after a cancel of an earlier booking (rule H6).

        W is the new arrival at the ward, S the new boarding hour, E the new landing hour. The survey end and
        the clock of the team follow. The hidden events of the leg after the landing move with the landing."""
        i, k = leg.i, leg.k
        d = float(E) - float(leg.land)
        self.clock[i, k] = float(W) + float(self.survey[leg.ward])
        self.done_at[i, leg.ward] = self.clock[i, k]
        self.fly_from[i, k], self.fly_to[i, k] = float(S), float(E)
        self.team_job[i, k] = int(job)
        leg.end, leg.board, leg.land = float(self.clock[i, k]), float(S), float(E)
        leg.parts = [(r, t0 if part == 0 else float(E), part) for r, t0, part in leg.parts]
        if d != 0.0:
            ev = self._events[i]
            for item in ev:
                if item[4][0] is leg and item[4][1] == 1:
                    item[0] += d
            heapq.heapify(ev)
        self.count["moved"][i] += 1
        self._opt = None

    def _drop(self, i: int, rec: dict, hour: float) -> None:
        """A later booking that the budget no longer pays after a cancel (orders fix 4). The team goes on to
        its pick-up row and decides there. With the real air table this case does not occur."""
        leg = self._ticket_leg[i].get(int(rec["ticket"]))
        if leg is None or leg.aborted:
            return
        leg.dropped = True
        ev = self._events[i]
        ev[:] = [item for item in ev if not (item[4][0] is leg and item[4][1] == 1)]
        heapq.heapify(ev)
        self._push(i, max(float(leg.R), float(hour)), _STOP, leg.k, (leg, 0, E_BLOCK, int(leg.a_pt), -1))
        self.count["dropped"][i] += 1

    def _stop(self, i: int, leg: _Leg, hour: float, code: int, place: int, part: int, sec: int) -> None:
        """A team stops on its leg at the key place `place` at the true hour `hour`. It decides there at once.

        Part 0 of a flight leg is the leg to the pick-up row. A stop there cancels the booking (rule H6).
        Part 1 is the leg after the landing. A stop there leaves the job and the flight hours as they are."""
        k, npt = leg.k, self.router.P
        if not self.active[i, k]:
            raise RuntimeError("a team that ended stops on a leg")
        after = part == 1
        self.undo(leg, hour, after)
        leg.stop = (float(hour), int(place), int(sec), int(part))
        self.clock[i, k] = hour
        self.place[i, k] = place
        self.pos[i, k] = place if place < npt else self.router.end_point[place - npt]
        self._forget(i, leg.ward)
        if sec >= 0:
            self.count["missed"][i] += 1
        if after:
            self.count["after_landing"][i] += 1
        elif leg.x > 0 and self.queue.job_of(i, leg.ticket) >= 0:
            res = self.queue.cancel(i, leg.ticket, float(hour))
            self.count["cancels"][i] += 1
            for m in res["moved"]:
                other = self._ticket_leg[i][int(m["ticket"])]
                self.shift(other, m["W"], m["S"], m["E"], m["job"])
            for d in res["dropped"]:
                self._drop(i, d, hour)
        self._cause[i, k] = code
        self._why[i, k] = WHY_BLOCK
        if hour >= self.T - EPS:
            self._end(np.array([i]), np.array([k]), hour)

    def finish(self) -> None:
        """Apply each open event of each campaign that has no team that decides."""
        for i in np.nonzero(~self.live)[0]:
            ev = self._events[i]
            while ev:
                hour, _, kind, team, data = heapq.heappop(ev)
                if kind == _OBS:
                    self._apply(i, hour, kind, team, data)

    def _open_events(self) -> np.ndarray:
        """The count of hidden events that are not applied, for each campaign (tests). Hidden."""
        return np.array([len(ev) for ev in self._events])

    # ----- the next team (copy of MultiCampaign._select with the hidden events) -----

    def _select(self) -> None:
        if self._hold:
            return
        self._setup()
        self._select_round()

    def _select_round(self) -> None:
        """The loop of MultiCampaign._select. At the top of each round it applies the hidden events that are due.
        A team that stops gets its true hour in clock, so the key selects it."""
        while True:
            self._apply_events()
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
            self._why[rw, kw] = WHY_WAIT
            self.now = np.where(self.live, tmin, self.T)
            self._opt = None
            feas = self.options()["ok"].any(axis=1)
            stuck = self.live & ~feas.any(axis=1)
            if not stuck.any():
                if self._due():
                    continue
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

    def _end(self, rows, teams, hour) -> None:
        """The end of teams, as in study 1. A team does not return to Kathmandu (rule C3). No office trip."""
        rows, teams = np.asarray(rows, dtype="int64"), np.asarray(teams, dtype="int64")
        if len(rows) == 0:
            return
        hour = np.broadcast_to(np.asarray(hour, dtype="float64"), rows.shape)
        multi.MultiCampaign._end(self, rows, teams, hour)
        self._setup()
        self.end_hour[rows, teams] = hour

    # ----- one decision -----

    @staticmethod
    def _quoted(route, hours: float, text: str) -> None:
        """Stop if a route does not have the quoted hours."""
        if route is None or abs(float(route["hours"]) - float(hours)) > 1e-6:
            got = "no route" if route is None else f"{float(route['hours']):.6f} h"
            raise RuntimeError(f"the route of {text} does not have the quoted hours ({got}, quote {float(hours):.6f} h)")

    def step(self, action: np.ndarray, transport: np.ndarray = None) -> None:
        """The deciding team of each live campaign goes to the ward `action` with the transport `transport` (B,).
        0 is the ground trip and 1 is a flight. None gives the standard transport of the quote.

        The world books the trip with the believed hours. Then it computes the true outcome of the leg and keeps
        it hidden. It stops with ValueError if the option is not permitted."""
        Q, fl = self.options(), self.fleet
        r = self.rows[self.live]
        if len(r) == 0:
            return
        k = self.team[r]
        act = np.asarray(action).astype("int64")
        j = act[r]
        if transport is None:
            x_all = Q["std"][self.rows, np.clip(act, 0, self.n_w - 1)].astype("int64")
        else:
            x_all = np.asarray(transport).astype("int64")
        x = x_all[r]
        ok = (x >= GROUND) & (x <= FLIGHT) & (j >= 0) & (j < self.n_w)
        ok[ok] &= Q["ok"][r[ok], x[ok], j[ok]]
        if not ok.all():
            raise ValueError("a decision asks for an option that does not exist, a closed ward, or a trip that does not fit")
        now, pos0, place0 = self.now[r].copy(), self.pos[r, k].copy(), self.place[r, k].copy()
        W = Q["W"][r, x, j].copy()
        fly = x == FLIGHT
        # The routes of each leg under the belief of this hour. No state changes before each route exists.
        legs = []
        for n, i in enumerate(r):
            i, kk, jj = int(i), int(k[n]), int(j[n])
            bel = self.belief[i]
            leg = self._new_leg(i, kk, jj)
            leg.x = int(x[n])
            if not fly[n]:
                route = bel.route(int(place0[n]), jj)
                self._quoted(route, Q["ground"][i, jj], "a ground trip")
                leg.parts = [(route, float(now[n]), 0)]
            else:
                a, b = int(Q["a"][i, 0, jj]), int(Q["b"][i, 0, jj])
                leg.a_pt, leg.b_pt = int(fl.pt[a]), int(fl.pt[b])
                r1 = bel.route(int(place0[n]), leg.a_pt)
                r2 = bel.route(leg.b_pt, jj)
                self._quoted(r1, Q["to_a"][i, a], "a leg to a pick-up row")
                self._quoted(r2, self.cost[i, leg.b_pt, jj], "a leg after a landing")
                leg.parts = [(r1, float(now[n]), 0), (r2, np.nan, 1)]
            legs.append(leg)
        heli.count_requests(fl, self.tab, self.heli, Q, r, j, x)
        job = np.full(len(r), -1, dtype="int64")
        if fly.any():
            rf = r[fly]
            out = self.queue.book_quote(Q, self.cost, rf, j[fly], k[fly], team_from=pos0[fly])
            job[fly] = out["job"]
            for m, n in enumerate(np.nonzero(fly)[0]):
                leg = legs[n]
                leg.ticket = int(out["ticket"][m])
                leg.R, leg.board, leg.land = float(out["R"][m]), float(out["S"][m]), float(out["E"][m])
                leg.parts[1] = (leg.parts[1][0], leg.land, 1)
                if abs(float(out["W"][m]) - leg.land - float(leg.parts[1][0]["hours"])) > 1e-6:
                    raise RuntimeError("the arrival of a flight is not the landing plus the leg after the landing")
        # The team.
        self.clock[r, k] = W + self.survey[j]
        self.done_at[r, j] = self.clock[r, k]
        self.pos[r, k] = j
        self.place[r, k] = j
        self.team_job[r, k] = job
        wf = self.wait_from[r, k]
        m = np.isfinite(wf)
        self.wait_hours[r[m], k[m]] += now[m] - wf[m]
        self.wait_from[r, k] = np.nan
        self.last_hour[r] = now
        for n, i in enumerate(r):
            i, kk, jj, leg = int(i), int(k[n]), int(j[n]), legs[n]
            self.routes[i][kk].append(jj)
            leg.end = leg.end0 = float(self.clock[i, kk])
            if self._why[i, kk] == WHY_WAIT:
                self.count["wait_ends"][i] += 1
            self._cause[i, kk] = E_FREE
            self._why[i, kk] = WHY_SURVEY
            if fly[n]:
                self.fly_from[i, kk], self.fly_to[i, kk] = leg.board, leg.land
                self.ticket[i, kk] = leg.ticket
                self._ticket_leg[i][leg.ticket] = leg
            else:
                self.fly_from[i, kk] = self.fly_to[i, kk] = np.nan
                self.ticket[i, kk] = -1
            self._outcome(leg)
            self.decided[i].append(leg)
            self._forget(i, int(place0[n]))
        np.add.at(self.count["ground_trips"], r, ~fly)
        np.add.at(self.count["flights"], r, fly)
        np.add.at(self.count["decisions"], r, 1)
        self.wake(r[fly], now[fly])                            # a booked job is an event for each team that waits
        self._select()

    def copies(self, y: np.ndarray):
        raise SystemExit("STOP. copies() is not built in the third world. The third world has no search")

    def report_of(self, i: int) -> dict:
        """The counters of campaign i. Events, trips and the values of the booking queue."""
        out = {key: int(v[i]) for key, v in self.count.items()}
        out.update(H3.summary(self.queue, i))
        out["surveys"] = int((self.done_at[i] <= self.T + EPS).sum())
        out["teams"] = int(self.team_count)
        out["teams_ended"] = int(np.isfinite(self.end_hour[i]).sum())
        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def _per_campaign(value, b: int) -> list:
    if np.ndim(value) == 0:
        return [value] * b
    if len(value) != b:
        raise ValueError(f"{len(value)} values for {b} campaigns")
    return list(value)


def _seed_lists(seed, b: int, default: list) -> list:
    """One seed list for each campaign. None gives `default`. One number, or one flat list of numbers, is one
    seed for all campaigns (the sibling campaigns of one instance share each seed). A list of lists has one
    seed for each campaign."""
    if seed is None:
        return default
    if np.ndim(seed) == 0:
        return [[int(seed)]] * b
    if all(np.ndim(v) == 0 for v in seed):
        return [[int(v) for v in seed]] * b
    if len(seed) != b:
        raise ValueError(f"{len(seed)} seeds for {b} campaigns")
    return [[int(v) for v in s] for s in seed]


def campaign_bits(ids, kind: str = "train", accuracy_seed=None, draw=0) -> tuple:
    """The true bits and the reported bits of the campaigns on the road states `ids`. Returns two arrays (B, S).

    The accuracy of each report is drawn inside world3_roads from `accuracy_seed` (rule T5). This function does
    not return it and does not keep it."""
    ids = [int(i) for i in ids]
    b = len(ids)
    roads = R3.load()
    seeds = _seed_lists(accuracy_seed, b, [[k, n] for n, k in enumerate(ids)])
    draws = _per_campaign(draw, b)
    pairs = [roads.campaign_bits(kind, k, s, int(d)) for k, s, d in zip(ids, seeds, draws)]
    return np.stack([t for t, _ in pairs]), np.stack([r for _, r in pairs])


def campaign(world, ids, y: np.ndarray, pool=None, teams: int = None, kind: str = "train", accuracy_seed=None,
             draw=0, min_saving=None, trace: bool = False) -> Campaign:
    """A batch of campaigns of the third world on the true road states `ids` of the kind `kind` and the damage
    maps `y`.

    accuracy_seed   The seed of the accuracy draw of the report. One number or one flat list (one seed for all
                    campaigns), or a list with one seed list for each campaign. None gives [road state, index].
    draw            The number of the report draw. One number, or one number for each campaign.
    The campaign object gets the truth and the report only. A training rollout calls this function."""
    if kind not in ("train", "test"):
        raise SystemExit(f"STOP. the kind of a road state is train or test, not {kind!r}")
    if kind == "test" and P.CAMPAIGN_SET["name"] != "test":
        raise SystemExit("STOP. a test road state outside the test command")
    truth, report = campaign_bits(ids, kind, accuracy_seed, draw)
    area = getattr(world, "area", world)
    return Campaign(area, truth, report, y, pool=pool, teams=teams, min_saving=min_saving, trace=trace)


def make_env(world, pairs, teams: int = 11, kind: str = "train", accuracy_seed=None, draw=0, pool=None,
             min_saving=None, trace: bool = False) -> Campaign:
    """A batch of campaigns of 280 hours for the pairs (validation map, road state) and the team count `teams`.

    The default accuracy seed of a campaign is [map, road state] and the default report draw is 0."""
    assert multi.T == W3.CLOCK
    pairs = [(int(m), int(k)) for m, k in pairs]
    P.guard_pairs(pairs, kind)
    area = getattr(world, "area", world)
    y = W3.val_maps(area)[[m for m, _ in pairs]].astype("float64")
    seeds = _seed_lists(accuracy_seed, len(pairs), [[m, k] for m, k in pairs])
    env = campaign(world, [k for _, k in pairs], y, pool=pool, teams=int(teams), kind=kind, accuracy_seed=seeds,
                   draw=draw, min_saving=min_saving, trace=trace)
    assert env.T == W3.CLOCK
    return env
