"""Rollout server and worker for training on several pods."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import math
import os
import pickle
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import zlib
from collections import deque
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener, answer_challenge, deliver_challenge
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
MIN_WAIT = 120.0                    # seconds. A share is never given a second time before this time
FACTOR = 4.0                        # a share is late after this factor x the median share seconds
MAX_FAILS = 3                       # errors of one share before the update stops
MAX_LOST = 5                        # times that one share can end its rollout process before the update stops
STALL = 1800.0                      # seconds with no result of a share before the update stops
MAX_STARTS = 50                     # starts of one local rollout process
IDLE = 0.5                          # seconds between two questions of a rollout process with no share


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Small tools
# ---------------------------------------------------------------------------

def pack(obj, level: int = 1) -> bytes:
    """An object as compressed bytes (pickle protocol 5, zlib)."""
    return zlib.compress(pickle.dumps(obj, protocol=5), level)


def unpack(blob: bytes):
    return pickle.loads(zlib.decompress(blob))


def read_key(path, create: bool = False) -> bytes:
    """The key of the server from a file. With create, a missing file gets a new random key (mode 600)."""
    path = Path(path)
    if not path.exists():
        if not create:
            raise SystemExit(f"STOP. the key file {path} is absent. Copy it from the learner pod")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(os.urandom(32).hex())
    key = path.read_text().strip().encode("ascii")
    if len(key) < 16:
        raise SystemExit(f"STOP. the key file {path} is too short")
    return key


def processors() -> int:
    """The count of processors that this pod can use. The lower value of the processor set of the process and
    of the quota of the container (a GPU pod with 26 visible processors can have a quota of 5)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(math.floor(float(quota) / float(period) + 1e-9))))
    except (OSError, ValueError):
        pass
    return max(1, int(n))


def peak_memory_mb() -> float:
    """The largest memory of this process to now, in MB (Linux). 0 where the system has no such value."""
    try:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except (ImportError, OSError, ValueError):
        return 0.0


def join_numpy(parts: list) -> dict:
    """Join the stores of the shares in the order of the list. Each store is a dictionary of numpy arrays with
    one row for each decision. The result has each key of the first store, and the key share (the index of the
    share of each row). The count of rows of a store is the length of its first array."""
    keys = list(parts[0])
    for i, p in enumerate(parts):
        if list(p) != keys:
            raise SystemExit(f"STOP. the store of share {i} has other keys than the store of share 0")
    out = {key: np.concatenate([p[key] for p in parts], axis=0) for key in keys}
    out["share"] = np.concatenate([np.full(len(p[keys[0]]), i, dtype="int32") for i, p in enumerate(parts)])
    return out


def code_digest() -> str:
    """A sha256 of the code and the settings that a rollout uses. Each file src/*.py (not the test files and not
    the scratch files world2_tmp_*), methods/*.yaml and worlds/*.yaml, with the line ends of Linux.
    The learner sends it in the setup. A rollout pod with other code gets no share (exit code 5), because its
    campaigns would not be those of the learner."""
    root = SRC.parent
    files = [p for p in sorted(SRC.glob("*.py")) if "_test_" not in p.name and not p.name.startswith("world2_tmp_")]
    files += sorted((root / "methods").glob("*.yaml")) + sorted((root / "worlds").glob("*.yaml"))
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def digest(store: dict) -> str:
    """A sha256 of a dictionary of numpy arrays (keys in sorted order, with shape and type)."""
    h = hashlib.sha256()
    for key in sorted(store):
        z = np.ascontiguousarray(store[key])
        h.update(f"{key}|{z.dtype.str}|{z.shape}|".encode("ascii"))
        h.update(z.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Server (learner pod)
# ---------------------------------------------------------------------------

class _Job:
    def __init__(self, number: int, shares: list, version):
        self.id, self.shares, self.version = int(number), list(shares), version
        self.pending = deque(range(len(shares)))
        self.out = {}                              # index -> {client: hour of the last hand-out to that client}
        self.results = {}                          # index -> (bytes, summary, seconds, client)
        self.fails = {}                            # index -> count of errors
        self.lost = {}                             # index -> count of rollout processes that ended with this share
        self.error = None
        self.last = time.time()                    # the hour of the last result of a share (or of the start)
        self.stats = {"given": 0, "again_late": 0, "again_lost": 0, "dropped": 0, "failed": 0}
        self.seconds = []


class Server:
    """The share server of the learner.

    port      The port on `host` (127.0.0.1). A rollout pod reaches it through an ssh tunnel.
    key       Bytes of read_key. A process with another key gets no connection.
    setup     The dictionary that each rollout process gets at its start (the runner and its settings).
    min_wait, factor   The rule for a late share (see the top of the file).
    stall     Seconds with no result of a share before an update stops with a message."""

    def __init__(self, port: int, key: bytes, setup: dict = None, host: str = "127.0.0.1",
                 min_wait: float = MIN_WAIT, factor: float = FACTOR, log=log, stall: float = STALL):
        self.address, self.key = (host, int(port)), key
        self.setup = dict(setup or {})
        self.min_wait, self.factor, self.log = float(min_wait), float(factor), log
        self.stall = float(stall)
        self.cond = threading.Condition()
        self.job, self.jobs = None, 0
        self.blob, self.blob_version = None, None
        self.clients, self.next_client = {}, 0
        self.durations = deque(maxlen=512)
        self.stopping = False
        self.listener, self.thread = None, None
        self.refused = 0

    # ----- connections -----

    def start(self) -> "Server":
        # The listener has no key. The key exchange runs in the thread of each connection (_serve), so a
        # client that opens the port and then sends nothing cannot block the thread that accepts connections.
        self.listener = Listener(self.address, backlog=256)
        self.thread = threading.Thread(target=self._accept, daemon=True)
        self.thread.start()
        self.log(f"share server on {self.address[0]} port {self.address[1]}")
        return self

    def _accept(self) -> None:
        while not self.stopping:
            try:
                conn = self.listener.accept()
            except (OSError, EOFError):
                if self.stopping:
                    return
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn) -> None:
        try:                                               # the key exchange of multiprocessing.connection
            deliver_challenge(conn, self.key)
            answer_challenge(conn, self.key)
        except (AuthenticationError, EOFError, OSError, ConnectionError, ValueError):
            self.refused += int(not self.stopping)
            try:
                conn.close()
            except OSError:
                pass
            return
        with self.cond:
            cid = self.next_client
            self.next_client += 1
            self.clients[cid] = {"host": "?", "pid": -1, "tag": "", "done": 0, "since": time.time()}
        try:
            while True:
                conn.send(self._handle(cid, conn.recv()))
        except (EOFError, OSError, ConnectionError, pickle.UnpicklingError):
            pass
        finally:
            self._drop(cid)
            try:
                conn.close()
            except OSError:
                pass

    def _drop(self, cid: int) -> None:
        """A closed connection. Its shares go back to the front of the queue at once."""
        with self.cond:
            info = self.clients.pop(cid, None)
            job = self.job
            back = []
            if job is not None:
                for i, holders in job.out.items():
                    if cid in holders:
                        del holders[cid]
                        if i not in job.results and i not in job.pending and not holders:
                            job.pending.appendleft(i)
                            job.stats["again_lost"] += 1
                            back.append(i)
                            # A share that ends each process that takes it must stop the update. A process that
                            # the system stops sends no error text, so the count of MAX_FAILS does not see it.
                            job.lost[i] = job.lost.get(i, 0) + 1
                            if job.lost[i] >= MAX_LOST and job.error is None:
                                job.error = (f"share {i} ended its rollout process {MAX_LOST} times (a process that "
                                             f"the system stopped, or a crash). Read the log of a rollout process")
            if back and info is not None:
                self.log(f"  a rollout process is lost (host {info['host']}, process {info['pid']}). "
                         f"Its shares {back} go to the queue again")
            self.cond.notify_all()

    def _late(self, job: _Job) -> None:
        """Give each late share to the queue again. Call it with the lock."""
        if not job.out:
            return
        base = job.seconds if len(job.seconds) >= 3 else list(self.durations)
        limit = max(self.min_wait, self.factor * float(np.median(base))) if base else self.min_wait
        now = time.time()
        for i, holders in job.out.items():
            if holders and i not in job.results and i not in job.pending and now - max(holders.values()) > limit:
                job.pending.append(i)
                job.stats["again_late"] += 1
                self.log(f"  share {i} is out for more than {limit:.0f} s. It goes to the queue again")

    def _handle(self, cid: int, msg):
        kind = msg[0]
        if kind == "hello":
            with self.cond:
                self.clients[cid].update(msg[1])
            return ("setup", self.setup)
        if kind == "get":
            with self.cond:
                if self.stopping:
                    return ("stop",)
                job = self.job
                if job is None or job.error is not None:
                    return ("idle", IDLE)
                self._late(job)
                while job.pending:
                    i = job.pending.popleft()
                    if i in job.results:
                        continue
                    job.out.setdefault(i, {})[cid] = time.time()
                    job.stats["given"] += 1
                    return ("share", job.id, job.version, i, job.shares[i])
                return ("idle", IDLE)
        if kind == "weights":
            with self.cond:
                return ("weights", self.blob_version, self.blob)
        if kind == "put":
            _, number, i, blob, summary, seconds = msg
            with self.cond:
                job = self.job
                if job is None or job.id != number:
                    return ("ok", False)                   # a result of an older update
                job.out.get(i, {}).pop(cid, None)
                if i in job.results:
                    job.stats["dropped"] += 1
                    return ("ok", False)
                job.results[i] = (blob, summary, float(seconds), cid)
                job.last = time.time()
                job.seconds.append(float(seconds))
                self.durations.append(float(seconds))
                if cid in self.clients:
                    self.clients[cid]["done"] += 1
                self.cond.notify_all()
                return ("ok", True)
        if kind == "fail":
            _, number, i, text = msg
            with self.cond:
                job = self.job
                if job is not None and job.id == number and i not in job.results:
                    job.out.get(i, {}).pop(cid, None)
                    job.fails[i] = job.fails.get(i, 0) + 1
                    job.stats["failed"] += 1
                    self.log(f"  share {i} failed in a rollout process ({job.fails[i]} of {MAX_FAILS}). {text.strip().splitlines()[-1]}")
                    if job.fails[i] >= MAX_FAILS:
                        job.error = f"share {i} failed {MAX_FAILS} times. Last error.\n{text}"
                    elif i not in job.pending:
                        job.pending.append(i)
                    self.cond.notify_all()
            return ("ok", False)
        return ("ok", False)

    # ----- the learner side -----

    def count(self) -> int:
        with self.cond:
            return len(self.clients)

    def hosts(self) -> dict:
        """The count of connected rollout processes for each host name."""
        with self.cond:
            out = {}
            for info in self.clients.values():
                out[info["host"]] = out.get(info["host"], 0) + 1
            return out

    def wait_clients(self, n: int, seconds: float, tag: str = None) -> int:
        """Wait until `n` rollout processes are connected (with the tag `tag`, if given). Returns the count."""
        end = time.time() + float(seconds)
        while True:
            with self.cond:
                have = sum(1 for c in self.clients.values() if c["pid"] >= 0 and (tag is None or c["tag"] == tag))
            if have >= n or time.time() > end:
                return have
            time.sleep(0.2)

    def run(self, shares: list, version, weights: bytes, tick=None, poll: float = 0.5, unpacked: bool = True) -> dict:
        """Run the shares of one update on the rollout processes. Returns when each share has a result.

        version   A value that changes when the policy weights change. A rollout process loads `weights` when its
                  version differs.
        tick      Optional function with no argument. The server calls it about each `poll` seconds (the learner
                  uses it to start a lost local process again).
        Returns stores (the list of the stores in the order of the shares), summaries, seconds (rollout seconds of
        each share), by (client number of each share), wall, bytes (compressed bytes of all stores) and stats."""
        t0 = time.time()
        with self.cond:
            if self.stopping:
                raise SystemExit("STOP. the share server is closed")
            if self.blob is not None and version == self.blob_version and weights != self.blob:
                raise SystemExit("STOP. new policy weights came with the old version. A rollout process loads the "
                                 "weights only when the version changes")
            self.blob, self.blob_version = weights, version
            self.jobs += 1
            job = _Job(self.jobs, shares, version)
            self.job = job
        n = len(job.shares)
        while True:
            with self.cond:
                if job.error is not None:
                    self.job = None
                    raise SystemExit(f"STOP. the update cannot end. {job.error}")
                if len(job.results) >= n:
                    break
                if time.time() - job.last > self.stall:
                    out = sorted(i for i, holders in job.out.items() if holders and i not in job.results)
                    self.job = None
                    raise SystemExit(f"STOP. the update cannot end. No share returned for {self.stall:.0f} s. "
                                     f"{len(job.results)} of {n} shares are complete, {len(self.clients)} rollout "
                                     f"processes are connected, the shares {out[:12]} are out. The state file "
                                     f"keeps the last complete update")
                self._late(job)
                self.cond.wait(timeout=poll)
            if tick is not None:
                tick()
        with self.cond:
            self.job = None
            res = [job.results[i] for i in range(n)]
            hosts = {}
            for _, _, _, cid in res:
                name = self.clients.get(cid, {}).get("host", "gone")
                hosts[name] = hosts.get(name, 0) + 1
        size = sum(len(r[0]) for r in res)
        t1 = time.time()
        stores = [unpack(r[0]) for r in res] if unpacked else [r[0] for r in res]
        return {"stores": stores, "summaries": [r[1] for r in res], "seconds": [r[2] for r in res],
                "by": [r[3] for r in res], "hosts": hosts, "wall": t1 - t0, "unpack_seconds": time.time() - t1,
                "bytes": size, "stats": dict(job.stats)}

    def close(self, seconds: float = 3.0) -> None:
        """Tell each rollout process to stop, then close the port."""
        with self.cond:
            self.stopping = True
            self.cond.notify_all()
        end = time.time() + float(seconds)
        while self.count() and time.time() < end:
            time.sleep(0.1)
        try:                                               # wake the thread that waits for a connection
            socket.create_connection(self.address, timeout=1.0).close()
        except OSError:
            pass
        if self.thread is not None:
            self.thread.join(timeout=5.0)
        try:
            self.listener.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Local rollout processes of the learner pod
# ---------------------------------------------------------------------------

def child_env(tag: str) -> dict:
    """The environment of a rollout process. One thread for each numeric library and no GPU."""
    env = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env.pop("GORKHA_W2_GPU", None)
    env["ROLL_TAG"] = str(tag)
    return env


def child_command(address: str, key_file, tag: str, retry: float) -> list:
    return [sys.executable, str(Path(__file__).resolve()), "--connect", address, "--key", str(key_file), "--child",
            "--tag", str(tag), "--retry", str(retry)]


class Local:
    """The rollout processes that one machine starts. ensure() starts a process again if it ended with an error."""

    def __init__(self, n: int, address: str, key_file, tag: str = "local", retry: float = 600.0, restart: bool = True,
                 out_dir=None, log=log):
        self.n, self.address, self.key_file, self.tag = int(n), address, key_file, tag
        self.retry, self.restart, self.log = float(retry), bool(restart), log
        self.out_dir = None if out_dir is None else Path(out_dir)
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.procs = [None] * self.n
        self.starts = [0] * self.n
        self.done = [False] * self.n
        self.fatal = None                                  # set if a process ended for a cause that a new start cannot repair
        for i in range(self.n):
            self._start(i)

    def _start(self, i: int) -> None:
        out = subprocess.DEVNULL
        if self.out_dir is not None:
            out = open(self.out_dir / f"roll_{self.tag}_{i:02d}.log", "a")
        self.procs[i] = subprocess.Popen(child_command(self.address, self.key_file, self.tag, self.retry),
                                         env=child_env(self.tag), stdout=out, stderr=subprocess.STDOUT,
                                         cwd=str(SRC.parent))
        self.starts[i] += 1

    def ensure(self) -> int:
        """Start each ended process again (not a process that the server told to stop). Returns the count."""
        again = 0
        for i, p in enumerate(self.procs):
            code = p.poll()
            if code is None or self.done[i]:
                continue
            if code in (0, 4, 5) or not self.restart or self.starts[i] > MAX_STARTS:     # 4 wrong key, 5 other code
                self.done[i] = True
                if code in (4, 5):
                    self.fatal = "the key file changed" if code == 4 else "the code of this pod changed after the start of the server"
                elif code != 0 and self.restart:
                    self.fatal = f"local rollout process {i} ended {self.starts[i]} times, last with the code {code}"
                continue
            self.log(f"  local rollout process {i} ended with the code {code}. It starts again")
            self._start(i)
            again += 1
        return again

    def pids(self) -> list:
        return [p.pid for p in self.procs if p.poll() is None]

    def alive(self) -> int:
        return sum(1 for p in self.procs if p.poll() is None)

    def stop(self, seconds: float = 5.0) -> None:
        end = time.time() + float(seconds)
        for p in self.procs:
            while p.poll() is None and time.time() < end:
                time.sleep(0.05)
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                p.kill()


# ---------------------------------------------------------------------------
# Rollout process
# ---------------------------------------------------------------------------

def make_runner(setup: dict):
    """The runner object of setup["runner"] ("module:name")."""
    spec = setup.get("runner")
    if not spec or ":" not in spec:
        raise SystemExit(f"STOP. the setup of the server has no runner (got {spec!r})")
    module, name = spec.split(":", 1)
    if setup.get("argv"):
        sys.argv = [str(v) for v in setup["argv"]]         # the command line that the module of the runner reads
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    return getattr(importlib.import_module(module), name)(setup)


def parse_address(text: str) -> tuple:
    host, _, port = text.rpartition(":")
    return (host or "127.0.0.1", int(port))


def work(address: tuple, key: bytes, tag: str = "", retry: float = 600.0, log=log) -> int:
    """One rollout process. It runs shares until the server tells it to stop. Returns the exit code.

    A lost connection is opened again for `retry` seconds (the learner can start again from its state file).
    Exit codes. 0 the server said stop. 3 no server. 4 wrong key. 5 the code of this pod is not the code of
    the learner. 6 the runner of this process does not fit the learner (other setup, or the code files changed
    after the process loaded them). The parent starts a new process after the code 6."""
    runner, have, last_ok = None, None, time.time()
    mine, made_from = None, None                           # sha256 of the loaded code, setup of the runner
    info = {"host": socket.gethostname(), "pid": os.getpid(), "tag": tag, "processors": processors()}
    while True:
        try:
            conn = Client(address, authkey=key)
        except AuthenticationError:
            log("the server refused the key")
            return 4
        except (OSError, EOFError):
            if time.time() - last_ok > retry:
                log(f"no connection to {address[0]} port {address[1]} for {retry:.0f} s. The process ends")
                return 3
            time.sleep(2.0)
            continue
        try:
            conn.send(("hello", info))
            setup = conn.recv()[1]
            # The code check. Before the runner exists, the code is that of the files. After that, it is the
            # code that this process loaded (the files can change later, and the process keeps its old code).
            here = code_digest() if runner is None else mine
            if setup.get("code") and setup["code"] != here:
                log(f"STOP. the code of this {'pod' if runner is None else 'process'} is not the code of the learner "
                    f"(sha256 {here[:12]} here, {setup['code'][:12]} on the learner). Copy src, methods and worlds "
                    f"from the learner pod")
                conn.close()
                return 5 if runner is None else 6
            if runner is not None and setup != made_from:
                log("STOP. the learner has another setup than the runner of this process (constants of the tuned "
                    "rule, world or runner). The process ends, and its parent starts a new one")
                conn.close()
                return 6
            if runner is None:
                t0 = time.time()
                runner = make_runner(setup)
                if code_digest() != here:
                    log("STOP. the code files changed while this process loaded them. The process ends, and its "
                        "parent starts a new one")
                    conn.close()
                    return 6
                mine, made_from = here, setup
                log(f"rollout process {info['pid']} on {info['host']} is ready ({time.time() - t0:.1f} s)")
            have = None
            while True:
                last_ok = time.time()
                conn.send(("get",))
                msg = conn.recv()
                if msg[0] == "stop":
                    conn.close()
                    return 0
                if msg[0] == "idle":
                    time.sleep(float(msg[1]))
                    continue
                _, job, version, index, share = msg
                if version != have:
                    conn.send(("weights", version))
                    _, v, blob = conn.recv()
                    if v != version:
                        continue                           # the server has a newer update. Ask again
                    runner.load(blob)
                    have = version
                t0 = time.perf_counter()
                try:
                    store, summary = runner.run(share)
                except BaseException as err:               # noqa: BLE001  the server must get the error text
                    # Also SystemExit. The world code stops with raise SystemExit("STOP. ..."), which is not an
                    # Exception. Without this the process would end with no error text for the server.
                    conn.send(("fail", job, index, traceback.format_exc()))
                    conn.recv()
                    if isinstance(err, KeyboardInterrupt):
                        raise
                    continue
                seconds = time.perf_counter() - t0
                t1 = time.perf_counter()
                blob = pack(store)
                summary = dict(summary, host=info["host"], pid=info["pid"], tag=tag,
                               pack_seconds=time.perf_counter() - t1, rss_mb=peak_memory_mb())
                conn.send(("put", job, index, blob, summary, seconds))
                conn.recv()
        except (EOFError, OSError, ConnectionError):
            time.sleep(1.0)
            continue


class StubRunner:
    """A runner with no world, for the tests of the share logic. The store of a share follows from the seed of
    the share and from the number w of the weights. share["stub"] can hold
        die     a list of tags. A process with such a tag ends at once (a lost pod).
        sleep   {tag: seconds}. A process with such a tag sleeps first (a slow pod).
        work    seconds that each process sleeps.
        error   True makes the rollout fail with an error.
        exit    True makes the rollout stop with SystemExit (a STOP of the world code).
        hang    True makes the rollout sleep for 3600 s (a share that never returns).
        mb      megabytes of one more array that does not compress (the size of a real store)."""

    def __init__(self, setup: dict):
        self.w = 0.0
        self.tag = os.environ.get("ROLL_TAG", "")

    def load(self, blob: bytes) -> None:
        self.w = float(unpack(blob)["w"])

    def run(self, share: dict) -> tuple:
        stub = share.get("stub", {})
        if self.tag in stub.get("die", ()):
            os._exit(7)
        if stub.get("error"):
            raise RuntimeError("the stub rollout fails on request")
        if stub.get("exit"):
            raise SystemExit("STOP. the stub rollout stops on request")
        if stub.get("hang"):
            time.sleep(3600.0)
        time.sleep(float(stub.get("sleep", {}).get(self.tag, stub.get("work", 0.0))))
        return stub_store(share, self.w)


def stub_store(share: dict, w: float) -> tuple:
    """The store and the summary of a stub share. The same function gives the reference of a test."""
    rng = np.random.default_rng(share["seed"])
    n = int(rng.integers(20, 60))
    store = {"x": (rng.normal(size=(n, 8)) + float(w)).astype("float32"),
             "row": rng.integers(0, int(share.get("siblings", 2)), size=n).astype("int64"),
             "h": rng.normal(size=(n, 16)).astype("float16")}
    mb = float(share.get("stub", {}).get("mb", 0.0))
    if mb > 0.0:
        store["big"] = rng.integers(0, 255, size=(int(mb * 2 ** 20 / 4096), 4096), dtype="uint8")
    return store, {"n": n}


# ---------------------------------------------------------------------------
# Command line. The rollout processes of a pod
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Rollout processes of the second world for a learner pod")
    ap.add_argument("--connect", required=True, help="host:port of the share server (through the ssh tunnel)")
    ap.add_argument("--key", required=True, help="the key file of the learner")
    ap.add_argument("--procs", type=int, default=None, help="count of rollout processes. Default, the processors of the pod")
    ap.add_argument("--tag", default="pod")
    ap.add_argument("--retry", type=float, default=600.0, help="seconds that a process waits for a lost server")
    ap.add_argument("--no-restart", action="store_true", help="do not start an ended process again")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--child", action="store_true", help="one rollout process (used by this file)")
    ap.add_argument("--code", action="store_true", help="print the sha256 of the code of this pod and stop")
    if argv is None and "--code" in sys.argv:
        print(code_digest())
        return 0
    args = ap.parse_args(argv)
    address = parse_address(args.connect)
    if args.child:
        os.environ["ROLL_TAG"] = args.tag
        return work(address, read_key(args.key), tag=args.tag, retry=args.retry)
    read_key(args.key)
    n = processors() if args.procs is None else int(args.procs)
    log(f"{n} rollout processes for the server {address[0]} port {address[1]} (tag {args.tag}, "
        f"{processors()} processors on this pod)")
    local = Local(n, args.connect, args.key, tag=args.tag, retry=args.retry, restart=not args.no_restart,
                  out_dir=args.log_dir)

    def stop(*_):
        for p in local.procs:
            if p.poll() is None:
                p.terminate()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while local.alive():
        time.sleep(2.0)
        local.ensure()
    codes = [p.poll() for p in local.procs]
    log(f"each rollout process ended. Exit codes {codes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
