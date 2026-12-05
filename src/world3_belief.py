"""Travel hours under a believed road state, roads and trails."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import world2_belief as WB2         # noqa: E402  the graph class and the pruning functions. It loads no world
import world3_setup as W3           # noqa: E402  constants only. The import starts no world

FILE = W3.BELIEF_FILE.name          # belief_w3.npz
META = "belief_w3.json"
BIG = WB2.BIG                       # hours of an edge that is off
TINY = WB2.TINY                     # lowest hours of an edge of a graph
EPS_DIRECT = WB2.EPS_DIRECT         # a route with no end node wins only if it is lower by more than this
CHUNK = 12                          # source nodes of one build task

HOP, SECTION = 0, 1                 # kinds of a route step
KIND_NAMES = ("hop", "section")

_G: dict = {}
_ROUTER: dict = {}


def default_folder() -> Path:
    """Folder of the fixed arrays. The variable GORKHA_W3_BELIEF replaces the default."""
    text = os.environ.get("GORKHA_W3_BELIEF", "").strip()
    return Path(text) if text else W3.BELIEF_FOLDER


# =====================================================================================================
# Build of the fixed arrays
# =====================================================================================================

def _chunk(args: tuple) -> tuple:
    """Hours from each node of src to the read nodes, on the network with each section removed."""
    first, src = args
    t0 = time.process_time()
    d = dijkstra(_G["g"], directed=True, indices=src)[:, _G["read"]]
    return first, d, time.process_time() - t0


def build(folder=None, jobs: int = 12) -> dict:
    """Build the fixed arrays from base.npz of study 1 and world3_roads. Returns the record of belief_w3.json.

    With jobs above 1 the function uses forked processes. A machine with no fork (Windows) runs one process."""
    import multiprocessing as mp
    import world2_cartables as CT2
    import world3_roads as R3
    t_all = time.perf_counter()
    folder = Path(folder) if folder else default_folder()
    folder.mkdir(parents=True, exist_ok=True)
    roads = R3.load()
    keys = CT2.key_places(roads)
    P, key_node, key_acc = keys["n_points"], keys["key_node"], keys["key_access"]
    E, S, KP = len(roads.end_node), roads.count, len(key_node)
    # The full network with the base hours `hi` and each section removed (kind "cc0").
    n, a, b, h = CT2.edge_lists("cc0", roads.base, roads.edge)
    kn, kinv = np.unique(key_node, return_inverse=True)
    jobs = int(jobs) if hasattr(os, "fork") else 1
    print(f"points {P}, sections {S} ({int(roads.is_road.sum())} road, {int((~roads.is_road).sum())} trail), "
          f"end nodes {E}, key places {KP}, distinct key nodes {len(kn)}, network nodes {n}, jobs {jobs}", flush=True)
    _G.clear()
    _G.update(g=WB2._csr(n, a, b, h), read=kn)
    tasks = [(i, kn[i:i + CHUNK]) for i in range(0, len(kn), CHUNK)]
    raw = np.empty((len(kn), len(kn)))
    cpu = 0.0
    t0 = time.perf_counter()

    def take(done, item):
        nonlocal cpu
        first, d, sec = item
        raw[first:first + len(d)] = d
        cpu += sec
        if done % 40 == 0:
            print(f"task {done} of {len(tasks)}, wall {time.perf_counter() - t0:.0f} s", flush=True)

    if jobs > 1:
        with mp.get_context("fork").Pool(jobs) as pool:
            for done, item in enumerate(pool.imap_unordered(_chunk, tasks)):
                take(done, item)
    else:
        for done, task in enumerate(tasks):
            take(done, _chunk(task))
    sec_table = time.perf_counter() - t0
    print(f"table wall {sec_table:.1f} s, processor seconds {cpu:.1f}", flush=True)
    T0 = raw[np.ix_(kinv, kinv)] + key_acc[:, None] + key_acc[None, :]
    np.fill_diagonal(T0, 0.0)

    # Pruning. The skeleton between the end nodes, the gateways of each point, the first end nodes of each point.
    t0 = time.perf_counter()
    EE, EP, PE = T0[P:, P:], T0[P:, :P], T0[:P, P:]
    off = ~np.eye(E, dtype=bool)
    near = float(EE[off].min())
    kc = WB2._skeleton(EE)
    g_i, g_h = WB2._padded(WB2._gates_to(EE, EP), EP)
    keep_s = WB2._gates_from(PE, EE)
    sec_prune = time.perf_counter() - t0
    x, y = np.nonzero(kc)
    print(f"pruning {sec_prune:.1f} s. skeleton edges {int(kc.sum())}, gateways of a point {g_i.shape[1]} at most, "
          f"first end nodes of a point {keep_s.sum(axis=1).mean():.1f} (mean), points at an end node "
          f"{int((PE <= 0).sum())}, closest end nodes {near:.2e} h", flush=True)
    out = {"P": np.int64(P), "T0": T0,
           "sec_a": roads.end_a.astype("int32"), "sec_b": roads.end_b.astype("int32"),
           "sec_hours": roads.hours, "sec_edge": roads.edge, "is_road": roads.is_road,
           "end_node": roads.end_node, "q": roads.block_chance(), "key_node": key_node, "key_acc": key_acc,
           "k_x": x.astype("int32"), "k_y": y.astype("int32"), "k_h": EE[x, y],
           "g_i": g_i, "g_h": g_h,
           "start": np.where(keep_s, np.maximum(PE, TINY), BIG)}
    tmp = folder / (FILE + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **out)
    os.replace(tmp, folder / FILE)
    fin = np.isfinite(T0)
    meta = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": jobs, "world_file": Path(roads.world_file).name,
            "travel_rule": "base hours hi on roads and trails, no blocked section (rules T2, T3)",
            "base_param_hash": str(roads.base["param_hash"]),
            "points": P, "sections": S, "road_sections": int(roads.is_road.sum()),
            "trail_sections": int((~roads.is_road).sum()), "end_nodes": E, "key_places": KP,
            "distinct_key_nodes": int(len(kn)), "network_nodes": int(n),
            "table_wall_seconds": round(sec_table, 1), "processor_seconds": round(cpu, 1),
            "pruning_seconds": round(sec_prune, 1), "skeleton_edges": int(kc.sum()),
            "gateways_most": int(g_i.shape[1]), "first_end_nodes_mean": float(keep_s.sum(axis=1).mean()),
            "first_end_nodes_most": int(keep_s.sum(axis=1).max()),
            "points_at_end_node": int((PE <= 0).sum()), "closest_end_nodes_h": near,
            "infinite_T0": int((~fin).sum()), "largest_finite_T0_h": float(T0[fin].max()),
            "shapes": {k: list(np.shape(v)) for k, v in out.items()},
            "file_bytes": int((folder / FILE).stat().st_size), "arrays_sha256": array_hash(folder),
            "total_wall_seconds": round(time.perf_counter() - t_all, 1)}
    (folder / META).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1), flush=True)
    print("BUILD END", flush=True)
    return meta


def array_hash(folder=None) -> str:
    """One sha256 number for the arrays of belief_w3.npz, to compare two machines."""
    import hashlib
    h = hashlib.sha256()
    with np.load((Path(folder) if folder else default_folder()) / FILE, allow_pickle=False) as z:
        for k in sorted(z.files):
            h.update(k.encode())
            h.update(np.ascontiguousarray(z[k]).tobytes())
    return h.hexdigest()


# =====================================================================================================
# Router3. Fixed arrays and the graph form, shared by all campaigns of a process
# =====================================================================================================

class Router3:
    """The fixed arrays of belief_w3.npz and the form of the graph.

    Fields. P points, E end nodes, S sections, KP = P + E key places.
    T0 (KP, KP) float64. sec_a, sec_b (S,) end node index 0 to E - 1 of each section. sec_hours (S, 2),
    column 0 is the direction a to b. is_road (S,) bool. q (S,) block chance before the event.
    end_sections, a list with the sections at each end node. end_point (E,), the point with the lowest hours
    from each end node with each section removed.
    Section direction d below S goes from a to b. Direction S + s goes from b to a. sa, sb, sd (2S,) hold the
    start end node, the far end node and the hours of each direction.
    Graph nodes. 0 to E - 1 the end nodes. E + d the node of section direction d. N0 + x the start node of the
    key place x.
    """

    def __init__(self, folder=None):
        folder = Path(folder) if folder else default_folder()
        path = folder / FILE
        if not path.exists():
            raise SystemExit(f"STOP: {path} is absent. Run python src/world3_belief.py build")
        with np.load(path, allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        self.folder = folder
        self.P = P = int(a["P"])
        self.T0 = a["T0"]
        self.KP = KP = len(self.T0)
        self.E = E = KP - P
        self.sec_a, self.sec_b = a["sec_a"].astype("int64"), a["sec_b"].astype("int64")
        self.sec_hours, self.sec_edge, self.is_road = a["sec_hours"], a["sec_edge"], a["is_road"].astype(bool)
        self.S = S = len(self.sec_a)
        if (self.sec_a == self.sec_b).any():
            raise SystemExit("STOP: a section starts and ends at one node")
        self.q = a["q"].astype("float64")
        self.end_node, self.key_node, self.key_acc = a["end_node"], a["key_node"], a["key_acc"]
        self.g_i, self.g_h = a["g_i"].astype("int64"), a["g_h"]
        self.start = a["start"]
        if self.start.shape != (P, E) or self.g_i.shape[0] != P:
            raise SystemExit("STOP: the fixed arrays of the believed roads have a wrong shape")
        # The gateways as one flat list, for the fast lowest value of each point. A point with no gateway
        # keeps one entry with inf hours.
        fin = np.isfinite(self.g_h)
        fin[:, 0] |= ~fin.any(axis=1)
        self.gf_e, self.gf_h = self.g_i[fin], self.g_h[fin]
        self.gf_first = np.concatenate([[0], np.cumsum(fin.sum(axis=1))[:-1]]).astype("int64")
        self.end_sections = [np.nonzero((self.sec_a == e) | (self.sec_b == e))[0] for e in range(E)]
        self.end_point = np.argmin(self.T0[P:, :P], axis=1)
        self.sa = sa = np.concatenate([self.sec_a, self.sec_b])
        self.sb = sb = np.concatenate([self.sec_b, self.sec_a])
        self.sd = np.maximum(np.concatenate([self.sec_hours[:, 0], self.sec_hours[:, 1]]), TINY)
        self.q2 = np.concatenate([self.q, self.q])
        x, y, h = a["k_x"].astype("int64"), a["k_y"].astype("int64"), a["k_h"]
        self.skeleton = (x, y, h)
        self.N0 = N0 = E + 2 * S                    # first start node
        self.V = V = N0 + KP                        # count of the graph nodes
        d2, e1 = np.arange(2 * S), np.arange(E)
        sp, se = np.nonzero(self.start < BIG / 2)   # the first end nodes of each point
        self.graph = WB2._Graph(V, [
            ("hop", x, y, h), ("drive", sa, E + d2, None), ("out", E + d2, sb, np.full(2 * S, TINY)),
            ("start", N0 + sp, se, self.start[sp, se]), ("at", N0 + P + e1, e1, np.full(E, TINY))])

    def check_roads(self, roads) -> None:
        """Stop if the sections of a Roads3 object are not the sections of the fixed arrays."""
        if not (np.array_equal(roads.edge, self.sec_edge) and np.array_equal(roads.end_node, self.end_node)):
            raise SystemExit("STOP: belief_w3.npz belongs to other sections. Run python src/world3_belief.py build")

    def place_of_end(self, e: int) -> int:
        """The key place of the end node e."""
        return self.P + int(e)


def router(folder=None) -> Router3:
    """The Router3 object of this process. A second call with the same folder returns the same object."""
    key = str(Path(folder) if folder else default_folder())
    if key not in _ROUTER:
        _ROUTER[key] = Router3(folder)
    return _ROUTER[key]


# =====================================================================================================
# Belief3. The believed road state of one campaign
# =====================================================================================================

class Belief3:
    """The believed state of each section of one campaign, and the travel hours under it.

    Fields. bits (S,) bool, true if the section is believed blocked. observed (S,) bool. version rises when a
    believed bit changes. seen rises when a section is observed for the first time.
    The object gets the report bits only. It never gets the report accuracy.
    A result of row, rows or risk is a cached array. Do not write to it.

    Cache. Each searched place keeps its search tree. A new block removes only the trees that use the
    blocked section. The other trees stay valid, because a removed edge outside a tree changes no hours.
    A section that changes from blocked to open removes each tree.
    """

    def __init__(self, router: Router3, report_bits):
        r = self.router = router
        bits = np.array(report_bits, dtype=bool)
        if bits.shape != (r.S,):
            raise ValueError(f"the road report needs {r.S} bits")
        self.bits = bits
        self.observed = np.zeros(r.S, dtype=bool)
        self.version, self.seen = 0, 0
        g = r.graph
        data = g.base.copy()
        data[g.slot["drive"]] = np.where(np.concatenate([bits, bits]), BIG, r.sd)
        self._m = g.matrix(data)
        self.data = self._m.data
        self._tree: dict = {}

    def copy(self) -> "Belief3":
        """A new object with the same believed state, the same observed sections and the same counters."""
        b = Belief3(self.router, self.bits)
        b.observed = self.observed.copy()
        b.version, b.seen = self.version, self.seen
        return b

    # ---- changes of the believed state ----

    def set_section(self, s: int, blocked: bool) -> bool:
        """Set the believed state of section s. It is not an observation. Returns True if the bit changed."""
        s, blocked = int(s), bool(blocked)
        if bool(self.bits[s]) == blocked:
            return False
        r, g = self.router, self.router.graph
        self.bits[s] = blocked
        dirs = (s, r.S + s)
        for d in dirs:
            self.data[g.slot["drive"][d]] = BIG if blocked else r.sd[d]
        if blocked:
            # A tree uses direction d if the far end of d has the node of d as its predecessor.
            stale = [p for p, t in self._tree.items()
                     if any(t["pred"][r.sb[d]] == r.E + d for d in dirs)]
            for p in stale:
                del self._tree[p]
        else:
            self._tree.clear()
        self.version += 1
        return True

    def observe(self, s: int, truth: bool) -> bool:
        """A team sees the true state of section s. Returns True if the believed bit changed."""
        s = int(s)
        if not self.observed[s]:
            self.observed[s] = True
            self.seen += 1
        return self.set_section(s, truth)

    # ---- hours ----

    def _search(self, places) -> None:
        """Search from each place of the list that has no tree. One call of the Dijkstra function."""
        r = self.router
        todo = []
        for p in places:
            p = int(p)
            if not 0 <= p < r.KP:
                raise ValueError(f"{p} is not a key place")
            if p not in self._tree and p not in todo:
                todo.append(p)
        if not todo:
            return
        src = r.N0 + np.asarray(todo, dtype="int64")
        d, pred = dijkstra(self._m, directed=True, indices=src, return_predecessors=True)
        d = np.where(d >= BIG / 2, np.inf, d)
        for i, p in enumerate(todo):
            # The lowest hours of each point through its gateways.
            join = np.minimum.reduceat(d[i, r.gf_e] + r.gf_h, r.gf_first)
            direct = r.T0[p, :r.P]
            use = direct < join - EPS_DIRECT                        # the way with no end node
            row = np.where(use, direct, join)
            if p < r.P:                                             # the place itself
                row[p] = 0.0
            row.setflags(write=False)
            self._tree[p] = {"place": p, "d": d[i].copy(), "pred": pred[i].copy(), "hours": row, "gate": None,
                             "risk": None}

    def tree(self, place: int) -> dict:
        """The search tree of a place. Keys place, d (V,), pred (V,), hours (P,), gate.

        The key gate is None until gates() fills it."""
        place = int(place)
        if place not in self._tree:
            self._search([place])
        return self._tree[place]

    def gates(self, place: int) -> np.ndarray:
        """The end node of the last part of the way from the place to each point (P,).

        -1 is a way with no end node. -2 is no way. route() and risk() need this array. row() does not."""
        t = self.tree(place)
        if t["gate"] is None:
            r = self.router
            cols = np.arange(r.P)
            via = t["d"][:r.E][r.g_i] + r.g_h                       # (P, g) hours through each gateway
            k = via.argmin(axis=1)
            use = r.T0[t["place"], :r.P] < via[cols, k] - EPS_DIRECT
            gate = np.where(use, -1, r.g_i[cols, k])
            gate[~np.isfinite(t["hours"])] = -2
            if t["place"] < r.P:
                gate[t["place"]] = -1
            t["gate"] = gate
        return t["gate"]

    def row(self, place: int) -> np.ndarray:
        """Believed hours from a key place to each point (P,). inf for a point with no believed way."""
        return self.tree(place)["hours"]

    def rows(self, places) -> np.ndarray:
        """Believed hours from each key place of the list to each point (m, P). A new array."""
        places = [int(p) for p in places]
        self._search(places)
        return np.stack([self._tree[p]["hours"] for p in places]) if places else np.zeros((0, self.router.P))

    def no_way(self, place: int) -> np.ndarray:
        """True for each point with no believed ground way from the place (P,)."""
        return ~np.isfinite(self.row(place))

    def risk(self, place: int) -> tuple:
        """(risk, count), each (P,). The sum of the block chance and the count of the sections on the believed
        route to each point that no team saw. A point with no way has 0."""
        t = self.tree(place)
        old = t["risk"]
        if old is not None and old[0] == self.seen:
            return old[1], old[2]
        r = self.router
        root = r.N0 + int(place)
        un = ~np.concatenate([self.observed, self.observed])
        s = np.zeros((2, r.V))
        s[0, r.E:r.N0] = np.where(un, r.q2, 0.0)
        s[1, r.E:r.N0] = un
        p = np.where(t["pred"] < 0, root, t["pred"]).astype("int64")
        p[~np.isfinite(t["d"])] = root                              # a node with no way adds nothing
        while not (p == root).all():
            s = s + s[:, p]
            p = p[p]
        g = self.gates(place)
        ok = g >= 0
        risk = np.zeros(r.P)
        count = np.zeros(r.P, dtype="int32")
        risk[ok] = s[0, g[ok]]
        count[ok] = np.rint(s[1, g[ok]]).astype("int32")
        risk.setflags(write=False)
        count.setflags(write=False)
        t["risk"] = (self.seen, risk, count)
        return risk, count

    # ---- routes ----

    def route(self, place: int, target: int):
        """The ordered steps of the believed fastest way from a key place to the point `target`.

        Returns None if the point has no believed way. Else a dict with these keys.
            start (key place), target (point), hours (believed hours of the full way), version.
            kind (n,) int8. 0 hop (a part with no section), 1 section.
            frm, node (n,) int32. The key place at the start and at the end of each step. For a section step
                            frm is the near end node and node is the far end node.
            sec (n,) int32 the section of a section step, else -1. dir (n,) int8, 0 for a to b.
            t0, t (n,) float64. Believed hours from the start at the start and at the end of each step.
        Each section of a route is believed open. A team reaches the section of step i at the hour t0[i],
        at the key place frm[i]. The last step ends at the target at the hour `hours`.
        A route from a point to itself has no step.
        """
        r = self.router
        P, E, S = r.P, r.E, r.S
        place, target = int(place), int(target)
        if not 0 <= target < P:
            raise ValueError(f"{target} is not a point")
        t = self.tree(place)
        gate = int(self.gates(place)[target])
        hours = float(t["hours"][target])
        if gate == -2:
            return None
        d, pred = t["d"], t["pred"]
        root = r.N0 + place
        steps = []                                  # (kind, frm, node, sec, dir, t0, t)
        here, now = place, 0.0

        def add(kind, node, at, sec=-1, way=0):
            nonlocal here, now
            at = max(float(at), now)
            steps.append((kind, here, int(node), int(sec), int(way), now, at))
            here, now = int(node), at

        if gate == -1:
            if place != target:
                add(HOP, target, hours)
        else:
            chain = [gate]
            while chain[-1] != root:
                chain.append(int(pred[chain[-1]]))
                if chain[-1] < 0 or len(chain) > 2 * r.V:
                    raise SystemExit("STOP: a route has no start")
            chain.reverse()
            for p, x in zip(chain[:-1], chain[1:]):
                if x >= E:                                          # the node of a section direction
                    continue
                if p == root:                                       # from the place to a first end node
                    if place != P + x:
                        add(HOP, P + x, d[x])
                elif p >= E:                                        # the far end of a section
                    dd = p - E
                    add(SECTION, P + x, d[x], dd % S, dd // S)
                else:                                               # between two end nodes, no section
                    add(HOP, P + x, d[x])
            add(HOP, target, hours)
        cols = list(zip(*steps)) if steps else [(), (), (), (), (), (), ()]
        return {"start": place, "target": target, "hours": hours, "version": self.version,
                "kind": np.array(cols[0], dtype="int8"), "frm": np.array(cols[1], dtype="int32"),
                "node": np.array(cols[2], dtype="int32"), "sec": np.array(cols[3], dtype="int32"),
                "dir": np.array(cols[4], dtype="int8"), "t0": np.array(cols[5], dtype="float64"),
                "t": np.array(cols[6], dtype="float64")}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "hash"])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--folder", default="")
    args = ap.parse_args(argv)
    if args.command == "hash":
        print("arrays sha256", array_hash(args.folder or None))
        return 0
    build(folder=args.folder or None, jobs=args.jobs)
    return 0


if __name__ == "__main__":
    import world3_belief as _self         # the forked processes then read the globals of the module by its name
    raise SystemExit(_self.main())
