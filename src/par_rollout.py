"""Batched world steps for planner rollouts."""
import multiprocessing as mp
import os
import time
import traceback

import numpy as np

import multi

# The keys of the quote Q that src/planner.py reads (World.observe, World.flight_inputs, transport_mask, rollout).
Q_KEYS = ("ok", "W", "hh", "wait", "ground", "std", "best_flight", "via")
STATE_KEYS = ("live", "done_at", "now", "clock", "team", "pos", "active", "waits", "team_job")
HELI_KEYS = ("job_D", "h_pos", "lj_id", "lj_S", "lj_persons", "h_free", "h_fuel")


def _snapshot(env) -> dict:
    """The state of a block after a step, in the order of the serial path: options(), then heli.avail()."""
    Q = env.options()
    out = {k: getattr(env, k).copy() for k in STATE_KEYS}
    out["Q"] = {k: Q[k] for k in Q_KEYS}
    heli = {k: getattr(env.heli, k) for k in HELI_KEYS}
    heli["avail"] = env.heli.avail()
    out["heli"] = heli
    out["others_ready"] = env.others_ready()
    return out


def _static(env) -> dict:
    return {"T": env.T, "K": env.K, "H": env.H, "persons": env.persons.copy(), "pool_start": env.pool_start.copy(),
            "belief_spread": getattr(env, "belief_spread", None), "no_path_chance": getattr(env, "no_path_chance", None)}


def _worker(conn, world, summary_of) -> None:
    env = None
    try:                                               # one BLAS thread for each worker, also if the environment has no limit
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    try:
        while True:
            cmd, arg = conn.recv()
            try:
                if cmd == "new":
                    ids, y, pool, teams = arg
                    env = world.campaign(ids, y, pool=pool, teams=teams)
                    conn.send(("ok", (_static(env), _snapshot(env))))
                elif cmd == "step":
                    ward, transport = arg
                    t0 = time.perf_counter()
                    env.step(ward, transport)
                    snap = _snapshot(env)
                    snap["work_s"] = time.perf_counter() - t0          # the time of the world step in the worker
                    conn.send(("ok", snap))
                elif cmd == "summary":
                    conn.send(("ok", summary_of(world, env)))
                elif cmd == "close":
                    break
                else:
                    raise ValueError(f"unknown command {cmd}")
            except Exception:
                conn.send(("error", traceback.format_exc()))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        os._exit(0)                                    # no atexit handler of the main process runs in a worker


class WorkerPool:
    """N worker processes (fork). Create it after World(); it stays for the full run."""

    def __init__(self, n: int, world, summary_of):
        ctx = mp.get_context("fork")
        self.n, self.conns, self.procs, self.world = int(n), [], [], world
        for _ in range(self.n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, world, summary_of), daemon=True)
            p.start()
            b.close()
            self.conns.append(a)
            self.procs.append(p)

    def call(self, msgs: list) -> list:
        """Send one message to each worker, then wait for each answer."""
        for i, (c, m) in enumerate(zip(self.conns, msgs)):
            try:
                c.send(m)
            except (EOFError, ConnectionResetError, BrokenPipeError, OSError) as e:
                self._stopped(i, e)
        out = []
        for i, c in enumerate(self.conns):
            try:
                status, value = c.recv()
            except (EOFError, ConnectionResetError, OSError) as e:
                self._stopped(i, e)
            if status != "ok":
                raise RuntimeError("a rollout worker stopped with an error:\n" + value)
            out.append(value)
        return out

    def _stopped(self, i: int, e: Exception) -> None:
        p = self.procs[i]
        p.join(1)
        raise RuntimeError(f"rollout worker {i} (pid {p.pid}) stopped, exit code {p.exitcode} ({type(e).__name__}). "
                           "A possible cause is the out-of-memory killer.") from e

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=10)


class _Heli:
    """The arrays of the helicopter state that World.observe() reads."""

    def __init__(self, parts: list):
        J = max(p["job_D"].shape[1] for p in parts)    # the job table of a block grows with its own campaigns only
        pad = lambda a: a if a.shape[1] == J else np.concatenate([a, np.full((len(a), J - a.shape[1]), np.inf)], axis=1)
        self.job_D = np.concatenate([pad(p["job_D"]) for p in parts])
        for k in HELI_KEYS[1:] + ("avail",):
            setattr(self, "_avail" if k == "avail" else k, np.concatenate([p[k] for p in parts]))

    def avail(self, rows=slice(None)) -> np.ndarray:
        return self._avail[rows]


class ParEnv:
    """The batch of campaigns of one update on the workers of `pool`, in the row order of the serial path."""

    def __init__(self, pool: WorkerPool, fleet, ids, y: np.ndarray, hours, teams=None):
        self.pool, self.b, self.y = pool, len(y), y
        self.blocks = [blk for blk in np.array_split(np.arange(self.b), pool.n) if len(blk)]
        if len(self.blocks) != pool.n:
            raise SystemExit(f"STOP: {pool.n} rollout workers need {pool.n} campaigns or more (the batch has {self.b})")
        ids, hours = np.asarray(ids), np.asarray(hours)
        res = pool.call([("new", (ids[blk], y[blk], hours[blk], teams)) for blk in self.blocks])
        st = [r[0] for r in res]
        self.T, self.K, self.H = st[0]["T"], st[0]["K"], st[0]["H"]
        self.rows = np.arange(self.b)
        self.persons = np.concatenate([s["persons"] for s in st])
        self.pool_start = np.concatenate([s["pool_start"] for s in st])
        # iso_w of the full batch in the main process, with the same function and the same cost tables as
        # MultiCampaign.__init__ in the serial path (World.campaign gives it world.costs(ids, "train")).
        world, area = pool.world, pool.world.area
        weights_of = {"isolation": multi.isolation_weights, "isolation_power": multi.isolation_power_weights}.get(area.unseen_mode)
        self.iso_w = None if weights_of is None else weights_of(area, world.costs([int(i) for i in ids], "train"))
        for k in ("belief_spread", "no_path_chance"):
            if any(s[k] is not None for s in st):
                raise SystemExit(f"STOP: the parallel rollout has no support for the campaign array {k}")
        self.fleet = fleet                             # the fleet of the world (World.campaign gives no other fleet)
        self._set([r[1] for r in res])
        self.timing = {"wall": 0.0, "slowest_worker": 0.0, "steps": 0}

    def _set(self, snaps: list) -> None:
        for k in STATE_KEYS:
            setattr(self, k, np.concatenate([s[k] for s in snaps]))
        self._Q = {k: np.concatenate([s["Q"][k] for s in snaps]) for k in Q_KEYS}
        self.heli = _Heli([s["heli"] for s in snaps])
        self._others = np.concatenate([s["others_ready"] for s in snaps])

    def options(self) -> dict:
        return self._Q

    def others_ready(self) -> np.ndarray:
        return self._others

    def step(self, action: np.ndarray, transport: np.ndarray = None) -> None:
        action = np.asarray(action)
        tr = None if transport is None else np.asarray(transport)
        t0 = time.perf_counter()
        snaps = self.pool.call([("step", (action[blk], None if tr is None else tr[blk])) for blk in self.blocks])
        self._set(snaps)
        self.timing["wall"] += time.perf_counter() - t0
        self.timing["slowest_worker"] += max(s["work_s"] for s in snaps)
        self.timing["steps"] += 1

    def summary(self) -> dict:
        """summary_of() of each block, concatenated (each value is an array with one entry for each campaign)."""
        parts = self.pool.call([("summary", None)] * len(self.blocks))
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
