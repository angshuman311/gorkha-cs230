"""The helicopter, its booking queue and the cancel rule."""
from __future__ import annotations

import numpy as np

import heli
import world3_setup as W3

EPS = heli.EPS
GROUND, FLIGHT, JOIN = 0, 1, 2          # transport index of a decision
START_PLACE = "kathmandu_airport"       # rule H7. The helicopter starts at Kathmandu airport
TRIANGLE_TOL = 1e-9                     # hours

# The values of the state that a cancel puts back. The request counters (req_*) stay as they are.
_KEEP = tuple(name for name in heli.STATE_FIELDS
              if heli._FIELD[name][0] in ("h", "b") and not name.startswith("req_"))
_JOB_FIELDS = tuple(name for name in heli.STATE_FIELDS if heli._FIELD[name][0] == "j")
_RIDE_FIELDS = tuple(name for name in heli.STATE_FIELDS if heli._FIELD[name][0] == "r")


# ----------------------------------------------------------------------------------------------------------------------
# The load check


def triangle_excess(fleet) -> float:
    """The largest value of air[a, c] - (air[a, b] + air[b, c]) over each aircraft and each three landing rows.
    A value at or below 0 means that the air table obeys the triangle inequality."""
    worst = -np.inf
    for h in range(fleet.H):
        air = fleet.air[h]
        for b in range(fleet.L):
            worst = max(worst, float((air - (air[:, b][:, None] + air[b][None, :])).max()))
    return worst


def check_fleet(fleet, helicopter_hours: float = W3.HELICOPTER_HOURS) -> dict:
    """Stop if `fleet` is not the fleet of the third world. Returns the checked values.

    The checks. One helicopter (H1). No shared flight (H2). No hold of flight hours, faster flights only, the
    start at Kathmandu airport at hour 0, and 0.5 hours on the ground at each landing row (H7). The tank pays
    the full budget, so no job needs a fuel stop (H7). The air table obeys the triangle inequality (orders
    fix 4). With the triangle inequality a cancel never makes a later team land later, and the budget always
    pays the later jobs."""
    bad = []
    if fleet.H != W3.HELICOPTERS:
        raise SystemExit(f"STOP. world3_heli.check_fleet: the fleet has {fleet.H} helicopters, the third world has "
                         f"{W3.HELICOPTERS}")
    if fleet.L < 2:
        bad.append(f"{fleet.L} landing rows")
    if fleet.shared:
        bad.append("shared flights are on")
    if fleet.hold_out:
        bad.append("fleet.hold_out is true")
    if fleet.hold_at_booking:
        bad.append("fleet.hold_at_booking is true")
    if not fleet.faster_only:
        bad.append("faster_flights_only is off")
    if not np.allclose(fleet.stop, W3.LANDING_HOURS, atol=1e-12):
        bad.append(f"the hours on the ground at a landing row are {np.unique(fleet.stop)}, not {W3.LANDING_HOURS}")
    if float(fleet.start_hour[0]) != 0.0:
        bad.append(f"start hour {fleet.start_hour[0]}")
    start = str(fleet.place_id[int(fleet.start_row[0])])
    if start != START_PLACE:
        bad.append(f"the helicopter starts at {start}, not at {START_PLACE}")
    longest = float(fleet.air.max()) if fleet.L else 0.0
    usable = float(fleet.tank[0] - fleet.reserve[0])
    if usable < float(helicopter_hours) + 3.0 * longest:
        bad.append(f"the tank ({usable} hours) does not pay the budget of {helicopter_hours} hours. A job can need "
                   "a fuel stop")
    excess = triangle_excess(fleet)
    if excess > TRIANGLE_TOL:
        bad.append(f"the air table breaks the triangle inequality by {excess:.3e} hours")
    if bad:
        raise SystemExit("STOP. world3_heli.check_fleet: " + "; ".join(bad))
    return {"helicopters": int(fleet.H), "landing_rows": int(fleet.L), "start_place": start,
            "landing_hours": float(fleet.stop.max()), "longest_air_leg_hours": longest, "tank_less_reserve": usable,
            "helicopter_hours": float(helicopter_hours), "triangle_excess_hours": excess}


def quote_faults(fleet, Q: dict) -> list:
    """Faults of a quote Q of heli.options_batch against the rules of the third world. An empty list is a pass.

    No join is permitted (H2). No job goes through a fuel row and no option holds flight hours (H7). A flight
    is offered only if it is faster than the ground way (H7). A ward with no ground way has no ground option."""
    out = []
    ok, W = np.asarray(Q["ok"]), np.asarray(Q["W"])
    if ok.shape[1] != 3:
        out.append(f"the quote has {ok.shape[1]} transports, not 3")
        return out
    if ok[:, JOIN].any() or np.isfinite(W[:, JOIN]).any() or np.asarray(Q["join_exists"]).any():
        out.append("a join exists")
    if np.asarray(Q["via"]).any():
        out.append("a job goes through a fuel row")
    if np.asarray(Q["hold"]).any():
        out.append("an option holds flight hours")
    ground = np.asarray(Q["now"])[:, None] + np.asarray(Q["ground"])
    fin = np.isfinite(W[:, FLIGHT])
    with np.errstate(invalid="ignore"):
        if (fin & ~(W[:, FLIGHT] < ground - EPS)).any():
            out.append("a flight that is not faster than the ground way is offered")
    if (ok[:, GROUND] & ~np.isfinite(ground)).any():
        out.append("a ward with no ground way has a ground option")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# The booking queue


class Queue:
    """The booking queue of the one helicopter, for each campaign of a batch (rules H4 and H6).

    The object works on `state`, the heli.HeliState of the campaign object, and changes it in place. The job
    table of the state is the queue: job j of a campaign is row j of the queue, and ride j is the ride of job j.
    Lists of the object, one entry for each campaign.
        tickets[i]    The ticket of each job of the table, in the queue order. A ticket is the stable name of a
                      booking. A job keeps its ticket when a cancel moves it.
        args[i]       The booking values of each job (team, ward, rows, arrival hour of the team, walk hours).
        ferries[i]    The empty legs that the helicopter flew for a cancelled job, in the order of the cancels.
        cancels[i]    One record for each cancel.
    Arrays (B,). n_cancel (cancels by a block), n_dropped (later jobs that the budget no longer paid), and
    empty_hours (flight hours of the ferry legs)."""

    def __init__(self, fleet, state, check: bool = True):
        if check:
            check_fleet(fleet, float(np.max(state.hh_start)) if state.B else W3.HELICOPTER_HOURS)
        if fleet.H != 1:
            raise SystemExit(f"STOP. world3_heli.Queue: the fleet has {fleet.H} helicopters. The queue is for one")
        if (state.job_n > 0).any() or (state.ride_n > 0).any():
            raise RuntimeError("world3_heli.Queue: the state already has a booked job. Make the queue before the first booking")
        self.fleet, self.state = fleet, state
        b = int(state.B)
        self.tickets = [[] for _ in range(b)]
        self.args = [[] for _ in range(b)]
        self._snaps = [[] for _ in range(b)]
        self.ferries = [[] for _ in range(b)]
        self.cancels = [[] for _ in range(b)]
        self.next_ticket = np.zeros(b, dtype="int64")
        self.n_cancel = np.zeros(b, dtype="int32")
        self.n_dropped = np.zeros(b, dtype="int32")
        self.empty_hours = np.zeros(b)

    # ----- copies -----

    def take(self, idx, state) -> "Queue":
        """A new queue with the campaigns `idx`, for the state `state` (the result of HeliState.take(idx))."""
        idx = [int(i) for i in np.asarray(idx).reshape(-1)]
        if int(state.B) != len(idx):
            raise RuntimeError("world3_heli.Queue.take: the state does not have one row for each campaign of idx")
        new = object.__new__(Queue)
        new.fleet, new.state = self.fleet, state
        new.tickets = [list(self.tickets[i]) for i in idx]
        new.args = [[dict(a) for a in self.args[i]] for i in idx]
        new._snaps = [list(self._snaps[i]) for i in idx]                  # a kept value never changes
        new.ferries = [[dict(f) for f in self.ferries[i]] for i in idx]
        new.cancels = [[dict(c) for c in self.cancels[i]] for i in idx]
        for name in ("next_ticket", "n_cancel", "n_dropped", "empty_hours"):
            setattr(new, name, getattr(self, name)[idx].copy())
        return new

    # ----- readers -----

    def job_of(self, row: int, ticket: int) -> int:
        """The present job index of a ticket in the campaign `row`. -1 if the booking is not in the queue."""
        t = self.tickets[int(row)]
        return t.index(int(ticket)) if int(ticket) in t else -1

    def hours(self, row: int, job: int) -> dict:
        """The hours of job `job` of the campaign `row`. R is the arrival of the team at the pick-up row, s the
        start of the job, A the arrival of the helicopter at the pick-up row, S the start of the boarding, E the
        end of the landing stop, and W the arrival of the team at its ward."""
        st, i, j = self.state, int(row), int(job)
        if not 0 <= j < int(st.job_n[i]):
            raise RuntimeError(f"world3_heli.Queue.hours: the campaign {i} has no job {j}")
        out = {key: float(getattr(st, "job_" + key)[i, j]) for key in ("s", "A", "S", "D", "Z", "E")}
        out.update({"R": float(st.ride_R[i, j]), "W": float(st.ride_W[i, j]), "a": int(st.job_a[i, j]),
                    "b": int(st.job_b[i, j]), "q": int(st.job_q[i, j]), "hh": float(st.job_air[i, j].sum())})
        return out

    def open_ticket(self, row: int, team: int, now: float) -> int:
        """The ticket of the last booking of `team` whose boarding did not start before `now`. -1 if none."""
        st, i = self.state, int(row)
        for j in range(len(self.tickets[i]) - 1, -1, -1):
            if int(self.args[i][j]["team"]) == int(team):
                return int(self.tickets[i][j]) if float(st.job_S[i, j]) >= float(now) - EPS else -1
        return -1

    def spent(self) -> np.ndarray:
        """The flight hours that each campaign spent (B,). The jobs and the ferry legs."""
        return self.state.hh_start - self.state.hh_left

    # ----- bookings -----

    def _snap(self, i: int) -> dict:
        return {name: getattr(self.state, name)[i].copy() for name in _KEEP}

    def book_new(self, rows, a, b, now, team, ward, team_from, to_a_sel, cost_b_j, quote_W, persons=None,
                 quote_hh=None, row2=False, _tickets=None, _arrival=None) -> dict:
        """Book a flight for the campaigns `rows` (each one at most one time). The job goes to the end of the queue.

        The arguments are those of heli.book_new with no helicopter index, no fuel row and no hold. `a` is the
        pick-up row, `b` the landing row, `to_a_sel` the ground hours of the team to the pick-up row from `now`,
        `cost_b_j` the ground hours from the landing row to the ward, and `quote_W` the quoted arrival hour.
        heli.book_new stops with RuntimeError if the hours differ from the quote or the budget does not pay.
        Returns the result of heli.book_new with the key `ticket`."""
        fl, st = self.fleet, self.state
        rows = np.asarray(rows, dtype="int64").reshape(-1)
        n = len(rows)
        if n == 0:
            return {"job": np.zeros(0, dtype="int64"), "ticket": np.zeros(0, dtype="int64")}
        f64 = lambda v: np.broadcast_to(np.asarray(v, dtype="float64"), (n,)).copy()
        i64 = lambda v: np.broadcast_to(np.asarray(v, dtype="int64"), (n,)).copy()
        a, b, team, ward, team_from = i64(a), i64(b), i64(team), i64(ward), i64(team_from)
        now, to_a_sel, cost_b_j = f64(now), f64(to_a_sel), f64(cost_b_j)
        persons = i64(fl.persons if persons is None else persons)
        row2 = np.broadcast_to(np.asarray(row2, dtype=bool), (n,)).copy()
        if (st.ride_n[rows] != st.job_n[rows]).any():
            raise RuntimeError("world3_heli.Queue: a campaign has a ride with no own job (a join)")
        snaps = [self._snap(int(i)) for i in rows]
        out = heli.book_new(fl, st, rows, 0, a, b, False, -1, now, team, ward, team_from, to_a_sel, cost_b_j, quote_W,
                            persons, quote_hh=quote_hh, hold=0.0, row2=row2)
        tickets = np.zeros(n, dtype="int64")
        for m, i in enumerate(rows.tolist()):
            if _tickets is None:
                tickets[m] = self.next_ticket[i]
                self.next_ticket[i] += 1
            else:
                tickets[m] = int(_tickets[m])
            if int(out["job"][m]) != len(self.tickets[i]):
                raise RuntimeError("world3_heli.Queue: the job table and the queue have another length")
            self.tickets[i].append(int(tickets[m]))
            self.args[i].append({"ticket": int(tickets[m]), "team": int(team[m]), "ward": int(ward[m]),
                                 "team_from": int(team_from[m]), "a": int(a[m]), "b": int(b[m]),
                                 "R": float(out["R"][m]) if _arrival is None else float(_arrival[m]),
                                 "out": float(cost_b_j[m]), "persons": int(persons[m]), "row2": bool(row2[m])})
            self._snaps[i].append(snaps[m])
        out["ticket"] = tickets
        return out

    def book_quote(self, Q: dict, cost: np.ndarray, rows, ward, team, team_from=None, persons=None) -> dict:
        """Book the flight of the quote Q (heli.options_batch) to the ward `ward` for the campaigns `rows`.

        `cost` is the table of ground hours that gave the quote, (B, rows, P). `team_from` is the place of the
        team for the ride record. The default is Q["team_pos"]. It stops with ValueError if the quote has no
        permitted flight to the ward."""
        fl = self.fleet
        rows = np.asarray(rows, dtype="int64").reshape(-1)
        ward = np.asarray(ward, dtype="int64").reshape(-1)
        if len(rows) == 0:
            return self.book_new(rows, [], [], [], [], [], [], [], [], [])
        if not np.asarray(Q["ok"])[rows, FLIGHT, ward].all():
            raise ValueError("world3_heli.Queue.book_quote: the quote has no permitted flight to the ward")
        if np.asarray(Q["via"])[rows, 0, ward].any():
            raise RuntimeError("world3_heli.Queue.book_quote: the quote goes through a fuel row")
        a = np.asarray(Q["a"])[rows, 0, ward].astype("int64")
        b = np.asarray(Q["b"])[rows, 0, ward].astype("int64")
        team_from = np.asarray(Q["team_pos"])[rows] if team_from is None else team_from
        per = np.asarray(Q["persons"])[rows] if persons is None else persons
        return self.book_new(rows, a, b, np.asarray(Q["now"])[rows], team, ward, team_from,
                             np.asarray(Q["to_a"])[rows, a], np.asarray(cost)[rows, fl.pt[b], ward],
                             np.asarray(Q["W"])[rows, FLIGHT, ward], per,
                             quote_hh=np.asarray(Q["hh"])[rows, FLIGHT, ward], row2=np.asarray(Q["row2"])[rows, 0, ward])

    # ----- the cancel of rule H6 -----

    def _restore(self, i: int, c: int) -> None:
        """Put back the state of the campaign i from the moment before job c. The jobs c and later leave."""
        st = self.state
        snap = self._snaps[i][c]
        if int(snap["job_n"]) != c:
            raise RuntimeError("world3_heli.Queue: a kept state does not belong to its job")
        for name in _KEEP:
            getattr(st, name)[i] = snap[name]
        for name in _JOB_FIELDS:
            getattr(st, name)[i, c:] = heli._FIELD[name][2]
        nr = int(st.ride_n[i])
        for name in _RIDE_FIELDS:
            getattr(st, name)[i, nr:] = heli._FIELD[name][2]
        del self.tickets[i][c:], self.args[i][c:], self._snaps[i][c:]

    def cancel(self, row: int, ticket: int, now: float) -> dict:
        """Cancel the booking `ticket` of the campaign `row` at the hour `now` (rule H6). See the module text.

        `now` is the hour at which the team meets the block. It is not before the hour of the last booking of
        the campaign, and not after the start of the boarding of the job. If not, the call stops with
        RuntimeError and changes nothing.
        Returns a dictionary.
            case      "not_started" (the helicopter did not leave for the pick-up row), "on_leg" or "at_pick_up".
            flown     Flight hours of the empty leg that the budget pays. 0 for "not_started".
            refund    Flight hours that the budget gets back.
            moved     One record for each later job that stays. ticket, team, ward, job (new index), and the
                      hours S, E and W with the old values old_S, old_E and old_W. shift is W - old_W.
            dropped   One record for each later job that the budget no longer pays. That job is cancelled too."""
        fl, st = self.fleet, self.state
        i, now = int(row), float(now)
        c = self.job_of(i, ticket)
        if c < 0:
            raise RuntimeError(f"world3_heli.Queue.cancel: the campaign {i} has no booking with the ticket {ticket}")
        nj = int(st.job_n[i])
        old = self.hours(i, c)
        if now > old["S"] + EPS:
            raise RuntimeError("world3_heli.Queue.cancel: the boarding of the job started before the cancel hour")
        if now < float(st.job_t[i, :nj].max()) - EPS:
            raise RuntimeError("world3_heli.Queue.cancel: the cancel hour is before the hour of the last booking")
        gone = self.args[i][c]
        later = [(self.args[i][j], self.hours(i, j)) for j in range(c + 1, nj)]
        left_before = float(st.hh_left[i])
        started = now > old["s"] + EPS
        case = "not_started" if not started else ("on_leg" if now < old["A"] - EPS else "at_pick_up")
        self._restore(i, c)
        flown = 0.0
        if started:
            q, a = old["q"], old["a"]
            flown = float(fl.air[0, q, a])
            fuel = float(st.h_fuel[i, 0])
            st.h_pos[i, 0] = a
            st.h_free[i, 0] = max(old["A"], now)
            st.h_fuel[i, 0] = float(fl.tank[0]) if fl.is_fuel[a] else fuel - flown
            st.hh_left[i] -= flown
            st.h_air[i, 0] += flown
            st.h_air_kind[i, 0, 1] += flown
            self.ferries[i].append({"at_job": c, "ticket": int(ticket), "team": gone["team"], "q": int(q), "a": int(a),
                                    "s": old["s"], "A": old["A"], "hours": flown, "hour": now})
            self.empty_hours[i] += flown
        moved, dropped = [], []
        r1 = np.array([i], dtype="int64")
        for ar, was in later:
            to_a = ar["R"] - now                        # the old arrival of the team. Negative if the team waits there
            jh = heli.job_hours(fl, st, r1, 0, ar["a"], ar["b"], False, -1, now, to_a, ar["out"])
            if float(jh["hh"][0]) > float(st.avail(r1)[0]) + EPS:
                dropped.append({"ticket": ar["ticket"], "team": ar["team"], "ward": ar["ward"], "a": ar["a"],
                                "b": ar["b"], "old_S": was["S"], "old_E": was["E"], "old_W": was["W"],
                                "hh": float(jh["hh"][0]), "left": float(st.hh_left[i])})
                self.n_dropped[i] += 1
                continue
            out = self.book_new(r1, [ar["a"]], [ar["b"]], now, [ar["team"]], [ar["ward"]], [ar["team_from"]], to_a,
                                ar["out"], jh["W"], [ar["persons"]], quote_hh=jh["hh"], row2=[ar["row2"]],
                                _tickets=[ar["ticket"]], _arrival=[ar["R"]])
            moved.append({"ticket": ar["ticket"], "team": ar["team"], "ward": ar["ward"], "job": int(out["job"][0]),
                          "S": float(out["S"][0]), "E": float(out["E"][0]), "W": float(out["W"][0]),
                          "old_S": was["S"], "old_E": was["E"], "old_W": was["W"],
                          "shift": float(out["W"][0]) - was["W"]})
        self.n_cancel[i] += 1
        res = {"row": i, "ticket": int(ticket), "team": gone["team"], "ward": gone["ward"], "job": c, "case": case,
               "hour": now, "flown": flown, "refund": float(st.hh_left[i]) - left_before, "left": float(st.hh_left[i]),
               "pick_up": old["a"], "moved": moved, "dropped": dropped}
        self.cancels[i].append({k: v for k, v in res.items() if k not in ("moved", "dropped")}
                               | {"moved": len(moved), "dropped": len(dropped)})
        return res


# ----------------------------------------------------------------------------------------------------------------------
# The audit


def _stock_faults(fleet, queue: Queue, T) -> list:
    """The failures of heli.audit, without the lines that a ferry leg must cause (see the module text)."""
    out = []
    for line in heli.audit(fleet, queue.state, T):
        words = line.split()
        i = int(words[2].rstrip(":"))
        at = {f["at_job"] for f in queue.ferries[i]}
        if at:
            if line.startswith("T8") and "the sums of the air hours differ" in line:
                continue
            j = int(words[4].rstrip(":")) if len(words) > 4 and words[3] == "job" else -1
            if j in at and (": starts at row" in line or "fuel before the job" in line):
                continue
        out.append("heli.audit " + line)
    return out


def audit(fleet, queue: Queue, T=W3.CLOCK, budget=None) -> list:
    """The checks of the queue and of the job table of each campaign. Returns a list of failures.

    It runs heli.audit and adds the checks of the third world.
        H1   One helicopter. The spent hours are the jobs plus the ferry legs, and they are not above the budget.
        H2   One team and one ride for each job. No join.
        H4   Each job starts at or after the end of the job before, at the place where the helicopter is.
        H5   The boarding starts at the later of the arrival of the helicopter and the arrival of the team.
        H7   No fuel row in a job, no hold, 0.5 hours on the ground at each landing, start at Kathmandu airport.
    `budget` is the budget of each campaign at hour 0, if the caller wants that check."""
    st, tol = queue.state, 1e-9
    fail = _stock_faults(fleet, queue, T)
    T = np.broadcast_to(np.asarray(T, dtype="float64"), (st.B,))
    air = fleet.air[0]
    if str(fleet.place_id[int(fleet.start_row[0])]) != START_PLACE:
        fail.append(f"H7 the helicopter starts at {fleet.place_id[int(fleet.start_row[0])]}")
    for i in range(st.B):
        tag = f"campaign {i}"
        nj, nr = int(st.job_n[i]), int(st.ride_n[i])
        if not (len(queue.tickets[i]) == len(queue.args[i]) == len(queue._snaps[i]) == nj == nr):
            fail.append(f"H4 {tag}: the queue, the job table and the ride table have different lengths")
            continue
        if len(set(queue.tickets[i])) != nj:
            fail.append(f"H4 {tag}: a ticket is in the queue two times")
        if budget is not None and abs(float(st.hh_start[i]) - float(np.broadcast_to(budget, (st.B,))[i])) > tol:
            fail.append(f"H1 {tag}: the budget at hour 0 is {st.hh_start[i]}")
        if float(st.hh_hold[i]) != 0.0:
            fail.append(f"H7 {tag}: flight hours are held")
        pos, free, spent = int(fleet.start_row[0]), float(fleet.start_hour[0]), 0.0
        ferries = list(queue.ferries[i])
        if any(f["at_job"] > nj for f in ferries) or any(x["at_job"] > y["at_job"] for x, y in zip(ferries, ferries[1:])):
            fail.append(f"H6 {tag}: a ferry leg is not in the order of the queue")
        for j in range(nj + 1):
            for f in [f for f in ferries if f["at_job"] == j]:
                if f["q"] != pos:
                    fail.append(f"H6 {tag} ferry before job {j}: starts at row {f['q']}, the helicopter is at row {pos}")
                if f["s"] < free - tol or abs(f["A"] - f["s"] - air[f["q"], f["a"]]) > tol or abs(f["hours"] - air[f["q"], f["a"]]) > tol:
                    fail.append(f"H6 {tag} ferry before job {j}: the hours do not follow the empty leg")
                pos, free, spent = f["a"], max(f["A"], f["hour"]), spent + f["hours"]
            if j == nj:
                break
            jt = f"{tag} job {j}"
            ar = queue.args[i][j]
            h, q, k, a, b = (int(getattr(st, "job_" + x)[i, j]) for x in ("h", "q", "k", "a", "b"))
            s, A, S, D, Z, E = (float(getattr(st, "job_" + x)[i, j]) for x in ("s", "A", "S", "D", "Z", "E"))
            R, W = float(st.ride_R[i, j]), float(st.ride_W[i, j])
            if h != 0:
                fail.append(f"H1 {jt}: helicopter {h}")
            if k != -1 or float(st.job_air[i, j, 2]) != 0.0:
                fail.append(f"H7 {jt}: the job goes through a fuel row")
            if int(st.job_nteam[i, j]) != 1 or int(st.ride_job[i, j]) != j or int(st.ride_kind[i, j]) != 1:
                fail.append(f"H2 {jt}: the job does not have one team with one own ride")
            if not (int(st.job_team[i, j, 0]) == int(st.ride_team[i, j]) == ar["team"] and int(st.ride_ward[i, j]) == ar["ward"]
                    and a == ar["a"] and b == ar["b"]):
                fail.append(f"H4 {jt}: the job differs from the booking values of the queue")
            if q != pos:
                fail.append(f"H4 {jt}: starts at row {q}, the helicopter is at row {pos}")
            if s < free - tol:
                fail.append(f"H4 {jt}: starts at hour {s}, the helicopter is free at hour {free}")
            if abs(A - s - air[q, a]) > tol:
                fail.append(f"H4 {jt}: the arrival at the pick-up row is not the start plus the empty leg")
            if abs(R - ar["R"]) > tol:
                fail.append(f"H6 {jt}: the arrival hour of the team changed from {ar['R']} to {R}")
            if abs(S - max(A, R)) > tol:
                fail.append(f"H5 {jt}: the boarding starts at {S}, the helicopter arrives at {A} and the team at {R}")
            if abs(D - S - W3.LANDING_HOURS) > tol or abs(E - Z - W3.LANDING_HOURS) > tol or abs(Z - D - air[a, b]) > tol:
                fail.append(f"H7 {jt}: the hours on the ground or the hours of the leg are wrong")
            if abs(W - E - ar["out"]) > tol:
                fail.append(f"H4 {jt}: the arrival at the ward is not the landing plus the ground hours")
            if E > T[i] + tol:
                fail.append(f"H4 {jt}: the job ends after hour {T[i]}")
            if abs(float(st.job_air[i, j, 0]) - air[a, b]) > tol or abs(float(st.job_air[i, j, 1]) - air[q, a]) > tol:
                fail.append(f"H1 {jt}: the flight hours of the job are wrong")
            pos, free, spent = b, E, spent + air[q, a] + air[a, b]
        used = float(st.hh_start[i] - st.hh_left[i])
        if abs(used - spent) > tol or abs(float(st.h_air[i].sum()) - spent) > tol or abs(float(st.h_air_kind[i].sum()) - spent) > tol:
            fail.append(f"H1 {tag}: the spent hours {used} are not the jobs plus the ferry legs {spent}")
        if abs(float(queue.empty_hours[i]) - sum(f["hours"] for f in ferries)) > tol:
            fail.append(f"H6 {tag}: the count of the ferry hours is wrong")
        if float(st.hh_left[i]) < -tol:
            fail.append(f"H1 {tag}: the flight hours left are below 0")
        if int(st.h_pos[i, 0]) != pos or abs(float(st.h_free[i, 0]) - free) > tol:
            fail.append(f"H4 {tag}: the place or the free hour of the helicopter is not the end of the queue")
    return fail


def summary(queue: Queue, row: int) -> dict:
    """Counts of one campaign for a report."""
    st, i = queue.state, int(row)
    return {"jobs": int(st.job_n[i]), "cancels": int(queue.n_cancel[i]), "dropped": int(queue.n_dropped[i]),
            "ferry_legs": len(queue.ferries[i]), "ferry_hours": float(queue.empty_hours[i]),
            "spent_hours": float(st.hh_start[i] - st.hh_left[i]), "hours_left": float(st.hh_left[i])}
