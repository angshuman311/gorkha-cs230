"""Travel hours under a believed road state."""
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

FILE = "travel_tables_base.npz"
META = "travel_tables_base.json"
BIG = 1e15                          # hours of an edge that is off
TINY = 1e-12                        # lowest hours of an edge of a graph
TOL = 1e-12                         # tolerance of the pruning, relative and absolute
EPS_DIRECT = 1e-9                   # a route with no end node wins only if it is lower by more than this
QUOTED_WAIT = 7.5                   # expected hours of a wait for a car (range 5 to 10)
CHUNK = 12                          # source nodes of one build task

CAR_MODES = ("K", "XW", "XC")       # rows from the car place of a team
FOOT_MODES = ("W", "C")             # rows from the key place of a team on foot
# True if the team ends the leg away from a car. After K, XC and C the car is at a road point of the target.
ENDS_ON_FOOT = {"K": False, "XW": True, "XC": False, "W": True, "C": False}

HOP, WALK_STEP, DRIVE, CROSS, WAIT = 0, 1, 2, 3, 4
KIND_NAMES = ("hop", "walk", "drive", "cross", "wait")

_G: dict = {}


def default_folder() -> Path:
    """Folder of the fixed arrays. The variable GORKHA_BELIEF replaces the default."""
    text = os.environ.get("GORKHA_BELIEF", "").strip()
    return Path(text) if text else ROOT / "data" / "processed" / "travel_tables_base"


# =====================================================================================================
# Build of the fixed arrays
# =====================================================================================================

def _csr(n: int, a: np.ndarray, b: np.ndarray, h: np.ndarray) -> csr_matrix:
    """Sparse matrix with the lowest hours of each pair of nodes. No edge has 0 hours."""
    order = np.lexsort((h, b, a))
    a, b, h = a[order], b[order], h[order]
    first = np.ones(len(a), dtype=bool)
    first[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    return csr_matrix((np.maximum(h[first], TINY), (a[first], b[first])), shape=(n, n))


def _network(roads) -> dict:
    """The arrays of the full network. kv marks the vehicle edges outside the sections (the car graph)."""
    from scipy.sparse.csgraph import connected_components
    bs = roads.base
    n, half = int(bs["n"]), int(bs["half"])
    u, v = np.asarray(bs["u"], dtype="int64"), np.asarray(bs["v"], dtype="int64")
    hi, w = np.asarray(bs["hi"], dtype="float64"), np.asarray(bs["w"], dtype="float64")
    veh = np.asarray(bs["vehicle"], dtype=bool)
    keep = np.ones(len(u), dtype=bool)
    keep[roads.edge] = False
    keep[roads.edge + half] = False
    if not veh[roads.edge].all() or not veh[roads.edge + half].all():
        raise SystemExit("STOP: a section is not a vehicle edge")
    road = np.zeros(n, dtype=bool)
    road[u[veh]] = True
    road[v[veh]] = True
    rn = np.nonzero(road)[0]
    node = np.asarray(bs["point_node"], dtype="int64")
    acc = np.asarray(bs["point_access_hours"], dtype="float64")
    # Main piece. The car roads with no damage that join the node of the start point.
    start = int(bs["team_start"])
    if not road[node[start]]:
        raise SystemExit("STOP: the node of the start point has no vehicle edge")
    _, lab = connected_components(csr_matrix((np.ones(int(veh.sum())), (u[veh], v[veh])), shape=(n, n)),
                                  directed=False)
    main = lab == lab[node[start]]
    key_node = np.concatenate([node, roads.end_node])
    key_acc = np.concatenate([acc, np.zeros(len(roads.end_node))])
    kv = keep & veh
    return {"n": n, "u": u, "v": v, "hi": hi, "w": w, "keep": keep, "kv": kv, "rn": rn,
            "rn_main": np.nonzero(main[rn])[0], "key_node": key_node, "key_acc": key_acc, "P": int(len(node)),
            "start": start, "pieces": int(np.unique(lab[rn]).size), "main_road_nodes": int(main[rn].sum()),
            "slow_edges": int((hi[kv] > w[kv] + 1e-12).sum())}


def _rp_chunk(src: np.ndarray) -> tuple:
    """Road points A and M of each node of src. Returns the nodes (2, m), the walk in and the walk out (2, m)."""
    rn, mm = _G["rn"], _G["rn_main"]
    out = dijkstra(_G["walk"], directed=True, indices=src)[:, rn]       # node of src to each road node
    inn = dijkstra(_G["walk_t"], directed=True, indices=src)[:, rn]     # each road node to the node of src
    tot = out + inn
    k = np.stack([tot.argmin(axis=1), mm[tot[:, mm].argmin(axis=1)]])   # a tie goes to the lowest node number
    rows = np.arange(len(src))[None, :]
    return src, rn[k], inn[rows, k], out[rows, k]


def _chunk(args: tuple) -> tuple:
    """Hours from each node of src to the read nodes of the kind, in the graph of the kind."""
    kind, first, src = args
    g, nodes, n = _G[kind], _G["read_" + kind], _G["n"]
    t0 = time.process_time()
    if kind != "fw":
        d = dijkstra(g, directed=True, indices=src)[:, nodes]
        return kind, first, d, None, time.process_time() - t0
    d, pred = dijkstra(g, directed=True, indices=src, return_predecessors=True)
    hours = d[:, nodes + n]
    walk = np.empty_like(hours)
    ident = np.arange(2 * n, dtype="int64")
    for r in range(len(src)):
        # f gives for each node of the car layer the node of the walk layer where the wait starts.
        f = ident.copy()
        up = pred[r, n:].astype("int64")
        f[n:] = np.where(up >= 0, up, ident[n:])
        while True:
            f2 = f[f]
            if np.array_equal(f2, f):
                break
            f = f2
        a = f[nodes + n]
        walk[r] = np.where(a < n, d[r, np.where(a < n, a, 0)], np.inf)
    return kind, first, hours, walk, time.process_time() - t0


def _skeleton(d: np.ndarray) -> np.ndarray:
    """Edges (x, y) between end nodes that no end node z with two positive legs replaces."""
    n = len(d)
    keep = np.isfinite(d) & ~np.eye(n, dtype=bool)
    dp = np.where(d > 0, d, np.inf)
    lim = d * (1 + TOL) + TOL
    for z in range(n):
        keep &= ~(dp[:, z, None] + dp[None, z, :] <= lim)
    return keep


def _gates_to(d_ee: np.ndarray, d_ep: np.ndarray) -> np.ndarray:
    """keep[e, j]. End node e is a gateway of the point j if no other end node is on the way e to j."""
    keep = np.isfinite(d_ep)
    dp = np.where(d_ee > 0, d_ee, np.inf)
    lim = d_ep * (1 + TOL) + TOL
    for z in range(len(d_ee)):
        keep &= ~(dp[:, z, None] + d_ep[None, z, :] <= lim)
    return keep


def _gates_from(d_pe: np.ndarray, d_ee: np.ndarray) -> np.ndarray:
    """keep[x, e]. End node e is a first end node of the place x if no other end node is on the way x to e."""
    keep = np.isfinite(d_pe)
    dpe = np.where(d_pe > 0, d_pe, np.inf)
    dee = np.where(d_ee > 0, d_ee, np.inf)
    lim = d_pe * (1 + TOL) + TOL
    for y in range(len(d_ee)):
        keep &= ~(dpe[:, y, None] + dee[None, y, :] <= lim)
    return keep


def _padded(keep: np.ndarray, hours: np.ndarray) -> tuple:
    """Padded lists (P, g) of the gateways of each point. keep and hours have the form (E, P)."""
    g = int(keep.sum(axis=0).max(initial=1))
    idx = np.zeros((keep.shape[1], g), dtype="int32")
    hrs = np.full((keep.shape[1], g), np.inf)
    for j in range(keep.shape[1]):
        e = np.nonzero(keep[:, j])[0]
        idx[j, :len(e)] = e
        hrs[j, :len(e)] = hours[e, j]
    return idx, hrs


def build(folder=None, jobs: int = 12) -> dict:
    """Build the fixed arrays from base.npz of study 1 and road_base. Returns the record of travel_tables_base.json."""
    import multiprocessing as mp
    import road_base as R
    t_all = time.perf_counter()
    folder = Path(folder) if folder else default_folder()
    folder.mkdir(parents=True, exist_ok=True)
    roads = R.load()
    net = _network(roads)
    n, P = net["n"], net["P"]
    u, v, hi, w, kv, rn = (net[k] for k in ("u", "v", "hi", "w", "kv", "rn"))
    key_node, key_acc = net["key_node"], net["key_acc"]
    KP, E, S = len(key_node), len(roads.end_node), roads.count
    kn, kinv = np.unique(key_node, return_inverse=True)
    print(f"points {P}, sections {S}, end nodes {E}, key places {KP}, distinct key nodes {len(kn)}, jobs {jobs}, "
          f"road nodes {len(rn)}, road pieces with no damage {net['pieces']}, road nodes of the main piece "
          f"{net['main_road_nodes']}, vehicle edges outside the sections with drive hours above walk hours "
          f"{net['slow_edges']}", flush=True)
    walk_g = _csr(n, u, v, w)
    _G.clear()
    _G.update(n=n, rn=rn, rn_main=net["rn_main"], walk=walk_g, walk_t=csr_matrix(walk_g.T))

    # ---- road points A and M of each point ----
    t0 = time.perf_counter()
    pn, pinv = np.unique(key_node[:P], return_inverse=True)
    rp_n = np.empty((2, len(pn)), dtype="int64")
    rp_i, rp_o = np.empty((2, len(pn))), np.empty((2, len(pn)))
    with mp.get_context("fork").Pool(int(jobs)) as pool:
        for src, nd, inn, out in pool.imap_unordered(_rp_chunk, [pn[i:i + CHUNK] for i in range(0, len(pn), CHUNK)]):
            at = np.searchsorted(pn, src)
            rp_n[:, at], rp_i[:, at], rp_o[:, at] = nd, inn, out
    rp_node = rp_n[:, pinv]
    rp_in = rp_i[:, pinv] + key_acc[None, :P]
    rp_out = rp_o[:, pinv] + key_acc[None, :P]
    if not (np.isfinite(rp_in).all() and np.isfinite(rp_out).all()):
        raise SystemExit("STOP: a point has no walk to a road point")
    sec_rp = time.perf_counter() - t0
    st = net["start"]
    differ = int((rp_node[0] != rp_node[1]).sum())
    both = rp_in + rp_out
    print(f"road points {sec_rp:.1f} s. points with A different from M {differ}. walk out plus in, mean A "
          f"{both[0].mean():.3f} h, mean M {both[1].mean():.3f} h, largest A {both[0].max():.2f} h, largest M "
          f"{both[1].max():.2f} h. start point {st}, walk to A {rp_out[0, st]:.3f} h, A equal to M "
          f"{bool(rp_node[0, st] == rp_node[1, st])}", flush=True)

    # ---- tables ----
    car_node = np.concatenate([rp_node[0], rp_node[1], roads.end_node])
    CP = len(car_node)
    cn, cinv = np.unique(car_node, return_inverse=True)
    alln = np.unique(np.concatenate([kn, cn]))
    _G.update(drv=_csr(n, u[kv], v[kv], hi[kv]),
              fw=_csr(2 * n, np.concatenate([u, u[kv] + n, rn]), np.concatenate([v, v[kv] + n, rn + n]),
                      np.concatenate([w, hi[kv], np.full(len(rn), TINY)])),
              read_walk=alln, read_drv=cn, read_fw=cn)
    tasks = [(kind, i, src[i:i + CHUNK]) for kind, src in (("fw", kn), ("drv", cn), ("walk", kn))
             for i in range(0, len(src), CHUNK)]
    raw = {"drv": np.empty((len(cn), len(cn))), "walk": np.empty((len(kn), len(alln))),
           "fw": np.empty((len(kn), len(cn))), "fww": np.empty((len(kn), len(cn)))}
    cpu = {"drv": 0.0, "walk": 0.0, "fw": 0.0}
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(int(jobs)) as pool:
        for done, (kind, first, d, walk, sec) in enumerate(pool.imap_unordered(_chunk, tasks)):
            raw[kind][first:first + len(d)] = d
            if walk is not None:
                raw["fww"][first:first + len(d)] = walk
            cpu[kind] += sec
            if done % 60 == 0:
                print(f"task {done} of {len(tasks)}, wall {time.perf_counter() - t0:.0f} s", flush=True)
    sec_tables = time.perf_counter() - t0
    print(f"tables wall {sec_tables:.1f} s, processor seconds {({k: round(x, 1) for k, x in cpu.items()})}", flush=True)
    k_all, c_all = np.searchsorted(alln, kn)[kinv], np.searchsorted(alln, cn)[cinv]
    rw = raw["walk"][kinv]
    WALK = rw[:, k_all] + key_acc[:, None] + key_acc[None, :]
    np.fill_diagonal(WALK, 0.0)
    if not np.isfinite(WALK).all():
        raise SystemExit("STOP: the walk table has an infinite entry")
    WBK = rw[:, c_all] + key_acc[:, None]                           # key place to car place, on foot
    drv = raw["drv"][cinv]                                          # rows are the car places
    ce = cinv[2 * P:]                                               # column of each end node
    DRVE = np.ascontiguousarray(drv[:, ce])
    kin2 = np.stack([drv[:, cinv[k * P:(k + 1) * P]] + rp_in[k][None, :] for k in (0, 1)])
    KIN_k = kin2.argmin(axis=0).astype("int8")                      # a tie goes to road point A
    KIN = kin2.min(axis=0)
    fw, fww = raw["fw"][kinv], raw["fww"][kinv]
    fw2 = np.stack([fw[:, cinv[k * P:(k + 1) * P]] + rp_in[k][None, :] for k in (0, 1)])
    FW_k = fw2.argmin(axis=0).astype("int8")
    FW0 = np.concatenate([fw2.min(axis=0), fw[:, ce]], axis=1) + key_acc[:, None]
    fww_p = np.where(FW_k == 0, fww[:, cinv[:P]], fww[:, cinv[P:2 * P]])
    FWW0 = np.concatenate([fww_p, fww[:, ce]], axis=1) + key_acc[:, None]
    if not np.isfinite(FW0).all():
        raise SystemExit("STOP: the table FW0 has an infinite entry")

    t0 = time.perf_counter()
    CE, WE = DRVE[2 * P:], WALK[P:, P:]
    off = ~np.eye(E, dtype=bool)
    near = {"car": float(CE[off].min()), "walk": float(WE[off].min())}
    kc, kw = _skeleton(CE), _skeleton(WE)
    gc_i, gc_h = _padded(_gates_to(CE, KIN[2 * P:]), KIN[2 * P:])
    gw_i, gw_h = _padded(_gates_to(WE, WALK[P:, :P]), WALK[P:, :P])
    keep_c = _gates_from(DRVE[:2 * P], CE)
    keep_w = _gates_from(WALK[:P, P:], WE)
    # Direct edges of mode C from each key place x to an end node e (walk to a road node, wait, drive to e with
    # no section). The edge stays if no other end node is on the drive part of a path with equal hours.
    # The edge goes away if the wait place is the end node e itself. The wait edge of layer F gives that route.
    fpe = FW0[:, P:]
    keep_f = np.isfinite(fpe) & (fpe < WALK[:, P:] - 1e-9)
    lim = fpe * (1 + TOL) + TOL
    cep = np.where(CE > 0, CE, np.inf)
    for y in range(E):
        keep_f &= ~(fpe[:, y, None] + cep[None, y, :] <= lim)
    zero_c = int((DRVE[:2 * P] <= 0).sum())
    zero_w = int((WALK[:P, P:] <= 0).sum())
    sec_prune = time.perf_counter() - t0
    print(f"pruning {sec_prune:.1f} s. car skeleton edges {int(kc.sum())}, walk skeleton edges {int(kw.sum())}, "
          f"gateways of a point car {gc_i.shape[1]} walk {gw_i.shape[1]} at most, first end nodes "
          f"car {keep_c.sum(axis=1).mean():.1f} walk {keep_w.sum(axis=1).mean():.1f} direct {keep_f.sum(axis=1).mean():.1f} "
          f"(means). road points at an end node {zero_c}, points at an end node walk {zero_w}. "
          f"closest end nodes car {near['car']:.2e} h walk {near['walk']:.2e} h", flush=True)
    xc, yc = np.nonzero(kc)
    xw, yw = np.nonzero(kw)
    out = {"P": np.int64(P), "WALK": WALK, "FW0": FW0, "FWW0": FWW0.astype("float32"), "FW_k": FW_k,
           "DRVE": DRVE, "KIN": KIN, "KIN_k": KIN_k, "WB": WBK.astype("float32"),
           "rp_node": rp_node, "rp_in": rp_in, "rp_out": rp_out, "car_node": car_node,
           "sec_a": roads.end_a.astype("int32"), "sec_b": roads.end_b.astype("int32"),
           "sec_drive": roads.drive, "sec_walk": roads.walk, "sec_edge": roads.edge, "end_node": roads.end_node,
           "q": roads.block_chance(), "key_node": key_node, "key_acc": key_acc,
           "kc_x": xc.astype("int32"), "kc_y": yc.astype("int32"), "kc_h": CE[xc, yc],
           "kw_x": xw.astype("int32"), "kw_y": yw.astype("int32"), "kw_h": WE[xw, yw],
           "gc_i": gc_i, "gc_h": gc_h, "gw_i": gw_i, "gw_h": gw_h,
           "start_car": np.where(keep_c, np.maximum(DRVE[:2 * P], TINY), BIG),
           "start_walk": np.where(keep_w, np.maximum(WALK[:P, P:], TINY), BIG),
           "start_direct": np.where(keep_f, np.maximum(fpe, TINY), BIG)}
    tmp = folder / (FILE + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **out)
    os.replace(tmp, folder / FILE)
    meta = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": int(jobs), "car_rule": "car roads only (R75)",
            "points": P, "sections": S, "end_nodes": E, "key_places": KP, "car_places": CP,
            "distinct_key_nodes": int(len(kn)), "distinct_car_nodes": int(len(cn)),
            "road_nodes": int(len(rn)), "road_pieces_no_damage": net["pieces"],
            "main_piece_road_nodes": net["main_road_nodes"],
            "points_A_differs_from_M": differ,
            "walk_out_plus_in_mean_A_h": float(both[0].mean()), "walk_out_plus_in_mean_M_h": float(both[1].mean()),
            "walk_out_plus_in_largest_A_h": float(both[0].max()), "walk_out_plus_in_largest_M_h": float(both[1].max()),
            "start_point": st, "start_walk_to_A_h": float(rp_out[0, st]),
            "start_A_equals_M": bool(rp_node[0, st] == rp_node[1, st]),
            "points_with_finite_KIN_from_start": int(np.isfinite(KIN[st]).sum()),
            "KIN_entries_with_M": int((KIN_k == 1).sum()), "FW_entries_with_M": int((FW_k == 1).sum()),
            "road_point_seconds": round(sec_rp, 1), "table_wall_seconds": round(sec_tables, 1),
            "processor_seconds": {k: round(x, 1) for k, x in cpu.items()}, "pruning_seconds": round(sec_prune, 1),
            "car_skeleton_edges": int(kc.sum()), "walk_skeleton_edges": int(kw.sum()),
            "gateways_car_most": int(gc_i.shape[1]), "gateways_walk_most": int(gw_i.shape[1]),
            "first_end_nodes_mean": {"car": float(keep_c.sum(axis=1).mean()), "walk": float(keep_w.sum(axis=1).mean()),
                                     "direct": float(keep_f.sum(axis=1).mean())},
            "slow_edges": net["slow_edges"],
            "road_points_at_end_node": zero_c, "points_at_end_node_walk": zero_w,
            "closest_end_nodes_car_h": near["car"], "closest_end_nodes_walk_h": near["walk"],
            "infinite_DRVE": int((~np.isfinite(DRVE)).sum()), "infinite_KIN": int((~np.isfinite(KIN)).sum()),
            "infinite_FW0": int((~np.isfinite(FW0)).sum()),
            "shapes": {k: list(np.shape(x)) for k, x in out.items()},
            "file_bytes": int((folder / FILE).stat().st_size),
            "total_wall_seconds": round(time.perf_counter() - t_all, 1)}
    (folder / META).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1), flush=True)
    print("BUILD END", flush=True)
    return meta


# =====================================================================================================
# Router. Fixed arrays and graph forms, shared by all campaigns of a process
# =====================================================================================================

class _Graph:
    """The fixed form of one sparse graph. Each listed edge has a slot in the data array."""

    def __init__(self, n: int, parts: list):
        rows = np.concatenate([np.asarray(r, dtype="int64") for _, r, _, _ in parts])
        cols = np.concatenate([np.asarray(c, dtype="int64") for _, _, c, _ in parts])
        key = rows * n + cols
        order = np.argsort(key, kind="stable")
        if len(key) > 1 and (np.diff(key[order]) == 0).any():
            raise SystemExit("STOP: two edges of a graph share one matrix entry")
        self.n = int(n)
        self.indices = cols[order].astype("int32")
        self.indptr = np.zeros(n + 1, dtype="int32")
        self.indptr[1:] = np.cumsum(np.bincount(rows, minlength=n))
        pos = np.empty(len(key), dtype="int64")
        pos[order] = np.arange(len(key))
        self.slot, self.base, first = {}, np.full(len(key), BIG), 0
        for name, r, _, h in parts:
            self.slot[name] = pos[first:first + len(r)]
            if h is not None:
                self.base[self.slot[name]] = np.maximum(np.asarray(h, dtype="float64"), TINY)
            first += len(r)

    def matrix(self, data: np.ndarray) -> csr_matrix:
        """A matrix that reads the data array of the caller. A later write to that array changes the graph."""
        m = csr_matrix((data, self.indices, self.indptr), shape=(self.n, self.n), copy=False)
        if not np.shares_memory(m.data, data):
            raise SystemExit("STOP: the sparse matrix made a copy of the data array")
        return m


class Router:
    """The fixed arrays of travel_tables_base.npz and the graph forms.

    Fields. P points, E end nodes, S sections, KP = P + E key places, CP = 2P + E car places.
    WALK, FW0 (KP, KP) float64, FWW0 float32, FW_k (KP, P). DRVE (CP, E), KIN (CP, P), KIN_k (CP, P),
    WB (KP, CP) float32. rp_node, rp_in, rp_out (2, P). car_node (CP,).
    sec_a, sec_b (S,) end node index 0 to E - 1 of each section. sec_drive, sec_walk (S, 2), column 0 is the
    direction a to b. q (S,) block chance. end_sections, a list with the sections at each end node.
    end_point (E,) the point with the lowest walk hours from each end node.
    """

    def __init__(self, folder=None):
        folder = Path(folder) if folder else default_folder()
        path = folder / FILE
        if not path.exists():
            raise SystemExit(f"STOP: {path} is absent. Run python src/travel_base.py build")
        with np.load(path, allow_pickle=False) as z:
            if "DRVE" not in z.files:
                raise SystemExit(f"STOP: {path} holds the tables of the old car rule. "
                                 "Run python src/travel_base.py build")
            a = {k: z[k] for k in z.files}
        self.folder = folder
        self.P = P = int(a["P"])
        self.WALK, self.FW0, self.FWW0, self.FW_k = a["WALK"], a["FW0"], a["FWW0"], a["FW_k"]
        self.DRVE, self.KIN, self.KIN_k, self.WB = a["DRVE"], a["KIN"], a["KIN_k"], a["WB"]
        self.rp_node, self.rp_in, self.rp_out = a["rp_node"], a["rp_in"], a["rp_out"]
        self.car_node = a["car_node"]
        self.KP = KP = len(self.WALK)
        self.E = E = KP - P
        self.CP = 2 * P + E
        if self.DRVE.shape != (self.CP, E) or self.KIN.shape != (self.CP, P) or self.WB.shape != (KP, self.CP):
            raise SystemExit("STOP: the tables of the car places have a wrong shape")
        self.sec_a, self.sec_b = a["sec_a"].astype("int64"), a["sec_b"].astype("int64")
        self.sec_drive, self.sec_walk = a["sec_drive"], a["sec_walk"]
        self.S = S = len(self.sec_a)
        if (self.sec_a == self.sec_b).any():
            raise SystemExit("STOP: a section starts and ends at one node")
        self.q = a["q"].astype("float64")
        self.end_node, self.key_node, self.key_acc = a["end_node"], a["key_node"], a["key_acc"]
        self.gc_i, self.gc_h = a["gc_i"].astype("int64"), a["gc_h"]
        self.gw_i, self.gw_h = a["gw_i"].astype("int64"), a["gw_h"]
        self.start_car, self.start_walk, self.start_direct = a["start_car"], a["start_walk"], a["start_direct"]
        self.end_sections = [np.nonzero((self.sec_a == e) | (self.sec_b == e))[0] for e in range(E)]
        self.end_point = np.argmin(self.WALK[P:, :P], axis=1)
        # Each section direction. Direction d below S goes from a to b. Direction S + s goes from b to a.
        self.sa = sa = np.concatenate([self.sec_a, self.sec_b])
        self.sb = sb = np.concatenate([self.sec_b, self.sec_a])
        self.sd = np.maximum(np.concatenate([self.sec_drive[:, 0], self.sec_drive[:, 1]]), TINY)
        self.sw = np.maximum(np.concatenate([self.sec_walk[:, 0], self.sec_walk[:, 1]]), TINY)
        xc, yc, hc = a["kc_x"].astype("int64"), a["kc_y"].astype("int64"), a["kc_h"]
        xw, yw, hw = a["kw_x"].astype("int64"), a["kw_y"].astype("int64"), a["kw_h"]
        self.car_edges, self.walk_edges = (xc, yc, hc), (xw, yw, hw)    # skeleton edges between the end nodes
        # Node numbers of the main graph.
        self.LF, self.L0, self.L1, self.L2 = 0, E, 2 * E, 3 * E
        self.D0, self.D2, self.X = 4 * E, 4 * E + 2 * S, 4 * E + 4 * S
        self.V = V = 4 * E + 6 * S
        d2, e1 = np.arange(2 * S), np.arange(E)
        tiny = np.full(2 * S, TINY)
        self.main = _Graph(V + 1, [
            ("car0", self.L0 + xc, self.L0 + yc, hc), ("car2", self.L2 + xc, self.L2 + yc, hc),
            ("walkF", self.LF + xw, self.LF + yw, hw), ("walk1", self.L1 + xw, self.L1 + yw, hw),
            ("drive0", self.L0 + sa, self.D0 + d2, None), ("out0", self.D0 + d2, self.L0 + sb, tiny),
            ("drive2", self.L2 + sa, self.D2 + d2, None), ("out2", self.D2 + d2, self.L2 + sb, tiny),
            ("cross", self.L0 + sa, self.X + d2, None), ("x1", self.X + d2, self.L1 + sb, tiny),
            ("xwait", self.X + d2, self.L2 + sb, None), ("wait", self.LF + e1, self.L0 + e1, None),
            ("v0", np.full(E, V), self.L0 + e1, None), ("vf", np.full(E, V), self.LF + e1, None)])
        # Car layer alone, for a K row. Nodes are the end nodes, the drive nodes and the start node.
        self.V1 = V1 = E + 2 * S
        self.small = _Graph(V1 + 1, [("car", xc, yc, hc), ("drive", sa, E + d2, None), ("out", E + d2, sb, tiny),
                                     ("v", np.full(E, V1), e1, None)])
        # The car layer with each edge reversed, for the hours to the nearest office.
        self.back = _Graph(V1 + 1, [("car", yc, xc, hc), ("out", sb, E + d2, tiny), ("drive", E + d2, sa, None),
                                    ("v", np.full(E, V1), e1, None)])

    def start_row(self, table: np.ndarray, place: int) -> np.ndarray:
        """The hours of the start edges of a place. A place after the rows of the table is an end node.

        start_car has 2P rows and the place is a car place. start_walk has P rows and the place is a key place.
        An end node has one start edge, to itself.
        """
        rows = len(table)
        if place < rows:
            return table[place]
        row = np.full(self.E, BIG)
        row[place - rows] = TINY
        return row

    def car_key(self, car: int) -> int:
        """The key place of a car place. -1 for a road point, which is not a key place."""
        return self.P + int(car) - 2 * self.P if car >= 2 * self.P else -1

    def car_of_end(self, place: int) -> int:
        """The car place of a key place that is an end node. -1 for a point."""
        return 2 * self.P + int(place) - self.P if place >= self.P else -1


# =====================================================================================================
# Belief. The believed road state of one campaign
# =====================================================================================================

class Belief:
    """The believed state of each section of one campaign, and the travel hours under it.

    Fields. bits (S,) bool, true if the section is believed blocked. observed (S,) bool. version rises when a
    believed bit changes. seen rises when a section is observed for the first time.
    A result of car_rows, foot_rows, k_row or to_office is a cached array. Do not write to it.
    """

    def __init__(self, router: Router, report_bits, quoted_wait: float = QUOTED_WAIT):
        r = self.router = router
        bits = np.array(report_bits, dtype=bool)
        if bits.shape != (r.S,):
            raise ValueError(f"the road report needs {r.S} bits")
        self.bits = bits
        self.observed = np.zeros(r.S, dtype=bool)
        self.wait = float(quoted_wait)
        self.version, self.seen = 0, 0
        g = r.main
        data = g.base.copy()
        data[g.slot["xwait"]] = max(self.wait, TINY)
        data[g.slot["wait"]] = max(self.wait, TINY)
        blk = np.concatenate([bits, bits])
        data[g.slot["drive0"]] = np.where(blk, BIG, r.sd)
        data[g.slot["drive2"]] = np.where(blk, BIG, r.sd)
        data[g.slot["cross"]] = np.where(blk, r.sw, BIG)
        self._m = g.matrix(data)
        self.data = self._m.data
        self._reset()

    def _reset(self) -> None:
        self._car, self._foot, self._k, self._off = {}, {}, {}, {}
        self._small = self._back = None
        self._cache_version = self.version

    def _fresh(self) -> None:
        if self._cache_version != self.version:
            self._reset()

    def copy(self) -> "Belief":
        """A new object with the same believed state, the same observed sections and the same counters."""
        b = Belief(self.router, self.bits, self.wait)
        b.observed = self.observed.copy()
        b.version, b.seen = self.version, self.seen
        b._reset()
        return b

    # ---- changes of the believed state ----

    def set_section(self, s: int, blocked: bool) -> bool:
        """Set the believed state of section s. It is not an observation. Returns True if the bit changed."""
        s, blocked = int(s), bool(blocked)
        if bool(self.bits[s]) == blocked:
            return False
        r, g = self.router, self.router.main
        self.bits[s] = blocked
        for d in (s, r.S + s):
            self.data[g.slot["drive0"][d]] = BIG if blocked else r.sd[d]
            self.data[g.slot["drive2"][d]] = BIG if blocked else r.sd[d]
            self.data[g.slot["cross"][d]] = r.sw[d] if blocked else BIG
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

    def _run(self, v0: np.ndarray, vf: np.ndarray) -> tuple:
        r, g = self.router, self.router.main
        self.data[g.slot["v0"]] = v0
        self.data[g.slot["vf"]] = vf
        d, pred = dijkstra(self._m, directed=True, indices=r.V, return_predecessors=True)
        return np.where(d >= BIG / 2, np.inf, d), pred

    @staticmethod
    def _join(d: np.ndarray, base: int, gi: np.ndarray, gh: np.ndarray) -> tuple:
        """Lowest hours to each point through its gateways in one layer, and the graph node of that gateway."""
        t = d[base + gi] + gh
        k = t.argmin(axis=1)
        rows = np.arange(len(k))
        return t[rows, k], base + gi[rows, k]

    @staticmethod
    def _pick(direct, join, gate) -> tuple:
        """The route with no end node wins only if it is lower than the join by more than EPS_DIRECT."""
        use = direct < join - EPS_DIRECT
        hours = np.where(use, direct, join)
        gate = np.where(use, -1, gate)
        gate[~np.isfinite(hours)] = -2
        return hours, gate

    def car_rows(self, car: int) -> dict:
        """Expected hours from a car place to each point. The walk of the team to its car is not inside.

        Returns K, XW, XC (P,) float64 with inf for no route, hours (3, P), risk (3, P) the sum of the block
        chance of the unobserved sections that the route drives, count (3, P) their count, and tree for route().
        """
        self._fresh()
        car = int(car)
        r = self.router
        if not 0 <= car < r.CP:
            raise ValueError(f"{car} is not a car place")
        hit = self._car.get(car)
        if hit is None:
            d, pred = self._run(r.start_row(r.start_car, car), BIG)
            hk, gk = self._pick(r.KIN[car], *self._join(d, r.L0, r.gc_i, r.gc_h))
            hxw, gxw = self._join(d, r.L1, r.gw_i, r.gw_h)
            hxc, gxc = self._join(d, r.L2, r.gc_i, r.gc_h)
            gxw[~np.isfinite(hxw)] = -2
            gxc[~np.isfinite(hxc)] = -2
            hours = np.stack([hk, hxw, hxc])
            hours.setflags(write=False)
            tree = {"label": "car", "place": car, "car": car, "d": d, "pred": pred, "wait": self.wait,
                    "gate": {"K": gk, "XW": gxw, "XC": gxc}, "hours": {"K": hours[0], "XW": hours[1], "XC": hours[2]},
                    "version": self.version}
            hit = self._car[car] = {"K": hours[0], "XW": hours[1], "XC": hours[2], "hours": hours, "tree": tree}
        risk, count = self._risk(hit["tree"], CAR_MODES)
        return dict(hit, risk=risk, count=count)

    def foot_rows(self, place: int) -> dict:
        """Expected hours from the key place of a team on foot to each point.

        Returns W, C (P,) float64, hours (2, P), risk (2, P), count (2, P) and tree. C holds the quoted wait.
        C is walk to the road node that gives the lowest hours, wait, drive on car roads, park, walk in.
        """
        self._fresh()
        place = int(place)
        hit = self._foot.get(place)
        if hit is None:
            r = self.router
            d, pred = self._run(r.start_direct[place] + self.wait, r.start_row(r.start_walk, place))
            walk = r.WALK[place, :r.P]
            _, gw = self._pick(walk, *self._join(d, r.LF, r.gw_i, r.gw_h))
            hc, gc = self._pick(r.FW0[place, :r.P] + self.wait, *self._join(d, r.L0, r.gc_i, r.gc_h))
            hours = np.stack([walk, hc])
            hours.setflags(write=False)
            tree = {"label": "foot", "place": place, "d": d, "pred": pred, "wait": self.wait,
                    "gate": {"W": gw, "C": gc}, "hours": {"W": hours[0], "C": hours[1]}, "version": self.version}
            hit = self._foot[place] = {"W": hours[0], "C": hours[1], "hours": hours, "tree": tree}
        risk, count = self._risk(hit["tree"], FOOT_MODES)
        return dict(hit, risk=risk, count=count)

    def _risk(self, tree: dict, modes: tuple) -> tuple:
        """Sum of the block chance and count of the unobserved sections that each route drives."""
        old = tree.get("risk")
        if old is not None and old[0] == self.seen:
            return old[1], old[2]
        r = self.router
        n = r.V + 1
        un = ~np.concatenate([self.observed, self.observed])
        s = np.zeros((2, n))
        s[0, r.D0:r.D0 + 2 * r.S] = s[0, r.D2:r.D2 + 2 * r.S] = np.where(un, np.concatenate([r.q, r.q]), 0.0)
        s[1, r.D0:r.D0 + 2 * r.S] = s[1, r.D2:r.D2 + 2 * r.S] = un
        p = np.where(tree["pred"] < 0, r.V, tree["pred"]).astype("int64")
        while True:
            s = s + s[:, p]
            p = p[p]
            if (p == r.V).all():
                break
        risk = np.zeros((len(modes), r.P))
        count = np.zeros((len(modes), r.P), dtype="int32")
        for i, m in enumerate(modes):
            g = tree["gate"][m]
            ok = g >= 0
            risk[i, ok] = s[0, g[ok]]
            count[i, ok] = np.rint(s[1, g[ok]]).astype("int32")
        risk.setflags(write=False)
        count.setflags(write=False)
        tree["risk"] = (self.seen, risk, count)
        return risk, count

    def _blocked2(self) -> np.ndarray:
        return np.concatenate([self.bits, self.bits])

    def k_row(self, car: int) -> np.ndarray:
        """K hours from a car place to each point (P,). It equals car_rows(car)["K"] within 1e-9 h."""
        self._fresh()
        car = int(car)
        hit = self._k.get(car)
        if hit is None:
            r, g = self.router, self.router.small
            if not 0 <= car < r.CP:
                raise ValueError(f"{car} is not a car place")
            if self._small is None:
                data = g.base.copy()
                data[g.slot["drive"]] = np.where(self._blocked2(), BIG, r.sd)
                self._small = g.matrix(data)
            self._small.data[g.slot["v"]] = r.start_row(r.start_car, car)
            d = dijkstra(self._small, directed=True, indices=r.V1)
            d = np.where(d >= BIG / 2, np.inf, d)
            hit, _ = self._pick(r.KIN[car], *self._join(d, 0, r.gc_i, r.gc_h))
            hit.setflags(write=False)
            self._k[car] = hit
        return hit

    def w_row(self, place: int) -> np.ndarray:
        """Walk hours from a key place to each point (P,). No road state changes it."""
        return self.router.WALK[int(place), :self.router.P]

    def to_office_modes(self, office_points) -> dict:
        """Expected hours from each point to its nearest office, for each mode.

        Returns K, W, C (P,) and office_K, office_W, office_C (P,), the point index of that office.
        K is for a team at the point with its car at road point A or M of the point (walk to the car, drive,
        park, walk in, the lower of the two road points). K is 0 at an office. W and C are for a team on foot.
        """
        self._fresh()
        off = np.asarray(office_points, dtype="int64")
        key = off.tobytes()
        hit = self._off.get(key)
        if hit is None:
            r, g = self.router, self.router.back
            P = r.P
            if self._back is None:
                data = g.base.copy()
                data[g.slot["drive"]] = np.where(self._blocked2(), BIG, r.sd)
                self._back = g.matrix(data)
            last = r.KIN[2 * P:][:, off]                            # from each end node to each office, no section
            init = last.min(axis=1)
            self._back.data[g.slot["v"]] = np.where(np.isfinite(init), np.maximum(init, TINY), BIG)
            d, pred = dijkstra(self._back, directed=True, indices=r.V1, return_predecessors=True)
            d = np.where(d >= BIG / 2, np.inf, d)[:r.E]
            # The office at the end of the way from each end node. Follow the tree back to the first edge.
            p = np.where(pred < 0, r.V1, pred).astype("int64")
            first = np.arange(r.V1 + 1)
            while True:
                up = p[first]
                move = up != r.V1
                if not move.any():
                    break
                first = np.where(move, up, first)
            end_office = off[last.argmin(axis=1)][np.minimum(first[:r.E], r.E - 1)]

            def best(direct: np.ndarray, to_end: np.ndarray) -> tuple:
                via = to_end + d[None, :]
                e = via.argmin(axis=1)
                hv, hd = via[np.arange(len(via)), e], direct.min(axis=1)
                use = hd <= hv
                return np.where(use, hd, hv), np.where(use, off[direct.argmin(axis=1)], end_office[e])

            hk2, ok2 = best(r.KIN[:2 * P][:, off], r.DRVE[:2 * P])  # from each road point, in the car
            hk2 = hk2.reshape(2, P) + r.rp_out                      # the walk of the team to its car
            pick = hk2.argmin(axis=0)                               # a tie goes to road point A
            cols = np.arange(P)
            hk, ok = hk2[pick, cols], ok2.reshape(2, P)[pick, cols]
            hk[off], ok[off] = 0.0, off
            hc, oc = best(r.FW0[:P][:, off], r.FW0[:P, P:])
            walk = r.WALK[:P][:, off]
            hit = {"K": hk, "W": walk.min(axis=1), "C": hc + self.wait, "office_K": ok,
                   "office_W": off[walk.argmin(axis=1)], "office_C": oc}
            for x in hit.values():
                x.setflags(write=False)
            self._off[key] = hit
        return hit

    def to_office(self, office_points) -> tuple:
        """(hours from each point with the car at its road point, hours from each point on foot) to the nearest office.

        The first array is mode K. The second array is the lower value of mode W and mode C.
        """
        m = self.to_office_modes(office_points)
        return m["K"], np.minimum(m["W"], m["C"])

    # ---- routes ----

    def route(self, tree: dict, mode: str, target: int, back=None, car: int = -1):
        """The ordered steps of the route of one mode from the place of the tree to the point `target`.

        tree comes from car_rows (modes K, XW, XC, start at the car place) or foot_rows (modes W, C, start at
        the key place of the team).
        back    Only for a tree of car_rows. (key place of the team, walk hours to the car). The route then
                starts with one walk step from that key place to the car, and each hour moves by these hours.
                With no back, the route starts at the car.
        car     The car place of the team at the start, -1 for no car. A tree of car_rows knows its car place.
                For a tree of foot_rows, this is the parked car, which stays where it is (W) or is given up
                when the new car arrives (C).
        Returns None if the mode has no route. Else a dict with these keys.
            mode, start (key place, -1 for a road point), target (point), hours (expected hours, with back).
            kind (n,) int8. 0 hop (drive on car roads, no section), 1 walk, 2 drive a section, 3 cross a
                            section on foot, 4 wait for a car.
            frm, node (n,) int32. The key place at the start and at the end of each step. -1 is a road place
                            that is not a key place (a road point, or the wait place of a direct edge of mode C).
            sec (n,) int32 the section of a drive or cross step, else -1. dir (n,) int8, 0 for a to b.
            car (n,) bool. True if the team is at its car at the end of the step.
            park (n,) int32. The car place of the car of the team at the end of each step. -1 no car. -2 the
                            car is with the team at a road place that is not a car place (after a wait of C).
            t (n,) float64. Expected hours from the start at the end of each step. A wait step has the quoted wait.
        A K, XC or C route ends with a hop to a road point of the target (node -1) and a walk step to the target.
        A drive part never has an end node inside a hop on a path of equal hours.
        """
        if tree["version"] != self.version:
            raise ValueError("the tree belongs to an older believed state")
        r = self.router
        P, E, S, V = r.P, r.E, r.S, r.V
        target = int(target)
        wait = tree["wait"]
        gate = int(tree["gate"][mode][target])
        hours = float(tree["hours"][mode][target])
        if gate == -2:
            return None
        d, pred = tree["d"], tree["pred"]
        foot_start = tree["label"] == "foot"
        steps = []                                  # (kind, frm, node, sec, dir, car, t, park)
        shift = 0.0
        if foot_start:
            place = here = int(tree["place"])
            park = int(car)
            at_end = place >= P                     # the start is an end node
        else:
            c0 = int(tree["car"])
            if car >= 0 and int(car) != c0:
                raise ValueError(f"the tree starts at car place {c0}, not at {int(car)}")
            park = c0
            place = here = r.car_key(c0)
            at_end = c0 >= 2 * P
            if back is not None:
                shift = float(back[1])
                steps.append((WALK_STEP, int(back[0]), here, -1, 0, True, shift, park))
        start = steps[0][1] if steps else here

        def add(kind, node, with_car, t, sec=-1, way=0, pk=None):
            nonlocal here, park
            if pk is not None:
                park = int(pk)
            if steps:
                t = max(t + shift, steps[-1][6])
            else:
                t = t + shift
            steps.append((kind, here, node, sec, way, with_car, t, park))
            here = node

        def walk_in(k, total):
            """Hop to road point k of the target, park, walk in."""
            add(HOP, -1, True, total - float(r.rp_in[k, target]), pk=int(k) * P + target)
            add(WALK_STEP, target, False, total)

        def direct_c(to, total):
            """Walk to a road node, wait there. The new car arrives and the old car is given up."""
            ww = min(float(r.FWW0[place, to]), float(r.FW0[place, to]))
            add(WALK_STEP, -1, False, ww)
            add(WAIT, -1, True, ww + wait, pk=-2)
            if to >= P:
                add(HOP, to, True, total, pk=2 * P + to - P)

        if gate == -1:
            if mode == "C":
                direct_c(target, hours - float(r.rp_in[r.FW_k[place, target], target]))
                walk_in(r.FW_k[place, target], hours)
            elif mode == "K":
                walk_in(r.KIN_k[c0, target], hours)
            else:
                add(WALK_STEP, target, False, hours)
        else:
            chain = [gate]
            while chain[-1] != V:
                chain.append(int(pred[chain[-1]]))
                if chain[-1] < 0 or len(chain) > 4 * V:
                    raise SystemExit("STOP: a route has no start")
            chain.reverse()
            for p, x in zip(chain[:-1], chain[1:]):
                t = float(d[x])
                if p == V:
                    if x < r.L0:                                    # start on foot, walk to a first end node
                        if not at_end:
                            add(WALK_STEP, P + x, False, t)
                    elif foot_start:                                # direct edge of mode C
                        direct_c(P + x - r.L0, t)
                    elif not at_end:                                # start at the car, drive to a first end node
                        add(HOP, P + x - r.L0, True, t, pk=2 * P + x - r.L0)
                elif x >= r.D0:                                     # the step is written at the far end
                    continue
                elif p >= r.X:                                      # far end of a crossing. The car stays
                    dd = p - r.X
                    if x < r.L2:
                        add(CROSS, P + x - r.L1, False, t, dd % S, dd // S)
                    else:
                        add(CROSS, P + x - r.L2, False, float(d[p]), dd % S, dd // S)
                        add(WAIT, P + x - r.L2, True, t, pk=2 * P + x - r.L2)
                elif p >= r.D0:                                     # far end of a section that the team drives
                    dd = (p - r.D0) % (2 * S)
                    e = (x - r.L0) % E
                    add(DRIVE, P + e, True, t, dd % S, dd // S, pk=2 * P + e)
                elif p < r.L0 and x >= r.L0:                        # wait at an end node
                    add(WAIT, P + x - r.L0, True, t, pk=2 * P + x - r.L0)
                elif x < r.L0 or r.L1 <= x < r.L2:                  # walk between two end nodes
                    add(WALK_STEP, P + x % E, False, t)
                else:                                               # drive between two end nodes, no section
                    add(HOP, P + x % E, True, t, pk=2 * P + x % E)
            if r.L0 <= gate < r.L1 or gate >= r.L2:                 # the last part is a drive
                walk_in(r.KIN_k[2 * P + (gate - r.L0) % E, target], hours)
            else:
                add(WALK_STEP, target, False, hours)
        cols = list(zip(*steps))
        return {"mode": mode, "start": start, "target": target, "hours": hours + shift,
                "kind": np.array(cols[0], dtype="int8"), "frm": np.array(cols[1], dtype="int32"),
                "node": np.array(cols[2], dtype="int32"), "sec": np.array(cols[3], dtype="int32"),
                "dir": np.array(cols[4], dtype="int8"), "car": np.array(cols[5], dtype=bool),
                "t": np.array(cols[6], dtype="float64"), "park": np.array(cols[7], dtype="int32")}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "hash"])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--folder", default="")
    args = ap.parse_args(argv)
    if args.command == "hash":                      # one number for the arrays of the file, to compare two pods
        import hashlib
        h = hashlib.sha256()
        with np.load((Path(args.folder) if args.folder else default_folder()) / FILE, allow_pickle=False) as z:
            for k in sorted(z.files):
                h.update(k.encode())
                h.update(np.ascontiguousarray(z[k]).tobytes())
        print("arrays sha256", h.hexdigest())
        return 0
    build(folder=args.folder or None, jobs=args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
