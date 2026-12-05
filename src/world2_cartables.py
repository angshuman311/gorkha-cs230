"""Fixed travel tables between key places."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import world2_roads as R            # noqa: E402

WAIT_HOURS = 10.0                   # wait for a car at a road (rules section 6, decision E5)
FIXED_FILE = "fixed_w2.npz"
WALK_FILE = "walk_points.npy"
NODAMAGE_FILE = "nodamage_car.npy"
META_FILE = "fixed_w2.json"
KINDS = ("cc0", "nn0", "nc0", "walk", "nodamage")
CHUNK = 48                          # source nodes of one task

_CACHE: dict = {}


def road_nodes(base: dict) -> np.ndarray:
    """True for each node with a vehicle edge in the full network. A team can get a car there."""
    road = np.zeros(int(base["n"]), dtype=bool)
    road[np.asarray(base["u"])[np.asarray(base["vehicle"], dtype=bool)]] = True     # each edge has its reverse row
    return road


def key_places(roads) -> dict:
    """The nodes and the access hours of the key places. The points come first, then the end nodes."""
    b = roads.base
    node = np.asarray(b["point_node"], dtype="int64")
    access = np.asarray(b["point_access_hours"], dtype="float64")
    key_node = np.concatenate([node, roads.end_node])
    key_access = np.concatenate([access, np.zeros(len(roads.end_node))])
    return {"n_points": int(len(node)), "key_node": key_node, "key_access": key_access,
            "key_road": road_nodes(b)[key_node]}


def edge_lists(kind: str, base: dict, sec_edge: np.ndarray) -> tuple:
    """The nodes, the start node, the end node and the hours of each edge of the graph of one table kind."""
    n, half = int(base["n"]), int(base["half"])
    u, v = np.asarray(base["u"], dtype="int64"), np.asarray(base["v"], dtype="int64")
    hi, w = np.asarray(base["hi"], dtype="float64"), np.asarray(base["w"], dtype="float64")
    keep = np.ones(len(u), dtype=bool)
    if kind in ("cc0", "nn0", "nc0"):
        keep[sec_edge] = False
        keep[sec_edge + half] = False
    if kind in ("cc0", "nodamage"):
        return n, u[keep], v[keep], hi[keep]
    if kind in ("nn0", "walk"):
        return n, u[keep], v[keep], w[keep]
    if kind != "nc0":
        raise ValueError(f"no table kind {kind}")
    # Two layers. Node x is the place x with no car. Node n + x is the place x with a car.
    r = np.nonzero(road_nodes(base))[0]
    return (2 * n, np.concatenate([u[keep], u[keep] + n, r]), np.concatenate([v[keep], v[keep] + n, r + n]),
            np.concatenate([w[keep], hi[keep], np.full(len(r), WAIT_HOURS)]))


def _task(kind: str, folder: str, sec_edge: np.ndarray, src: np.ndarray, tgt: np.ndarray) -> tuple:
    """Hours from each node of src to each node of tgt in the graph of the kind. One process keeps one graph."""
    import igraph
    import cost_tables as CT
    t0 = time.process_time()
    if _CACHE.get("folder") != folder:
        _CACHE.clear()
        _CACHE.update(folder=folder, base=CT.load_base(folder))
    if _CACHE.get("kind") != kind:
        n, a, b, h = edge_lists(kind, _CACHE["base"], sec_edge)
        _CACHE.update(kind=kind, g=igraph.Graph(n=n, edges=np.column_stack([a, b]).tolist(), directed=True),
                      w=h.tolist(), shift=n // 2 if kind == "nc0" else 0)
    tgt = np.asarray(tgt, dtype="int64") + _CACHE["shift"]
    d = np.array(_CACHE["g"].distances(source=np.asarray(src).tolist(), target=tgt.tolist(), weights=_CACHE["w"],
                                       mode="out"), dtype="float64")
    return d, time.process_time() - t0


def node_hours(par, kind: str, folder, sec_edge: np.ndarray, nodes: np.ndarray) -> tuple:
    """Hours between the distinct nodes of `nodes` for one kind. Returns (table, wall seconds, processor seconds)."""
    from joblib import delayed
    t0 = time.perf_counter()
    parts = [nodes[i:i + CHUNK] for i in range(0, len(nodes), CHUNK)]
    res = par(delayed(_task)(kind, str(folder), sec_edge, p, nodes) for p in parts)
    return np.concatenate([d for d, _ in res]), time.perf_counter() - t0, float(sum(s for _, s in res))


def expand(d: np.ndarray, inv: np.ndarray, access: np.ndarray, diagonal) -> np.ndarray:
    """The table of the places from the table of their distinct nodes. Each end adds its access hours."""
    t = d[np.ix_(inv, inv)] + access[:, None] + access[None, :]
    if diagonal is None:
        np.fill_diagonal(t, 0.0)
    else:
        t[np.arange(len(t)), np.arange(len(t))] = diagonal
    return t


def build(jobs: int = 4, world_file=None, out=None) -> dict:
    """Build each file of step A2 in the table folder of the world file. Returns the record of fixed_w2.json."""
    from joblib import Parallel
    t_all = time.perf_counter()
    roads = R.load(world_file)
    out = Path(out) if out else roads.folder
    out.mkdir(parents=True, exist_ok=True)
    keys = key_places(roads)
    P, key_node, key_access = keys["n_points"], keys["key_node"], keys["key_access"]
    k_nodes, k_inv = np.unique(key_node, return_inverse=True)
    p_nodes, p_inv = np.unique(key_node[:P], return_inverse=True)
    print(f"points {P}, sections {roads.count}, end nodes {len(roads.end_node)}, key places {len(key_node)}, "
          f"distinct nodes {len(k_nodes)}, jobs {jobs}", flush=True)
    seconds, cpu, tables = {}, {}, {}
    with Parallel(n_jobs=int(jobs)) as par:
        for kind in KINDS:
            nodes, inv, acc = (k_nodes, k_inv, key_access) if kind in ("cc0", "nn0", "nc0") else (p_nodes, p_inv, key_access[:P])
            d, seconds[kind], cpu[kind] = node_hours(par, kind, roads.base_folder, roads.edge, nodes)
            diagonal = np.diag(d)[inv] if kind == "nc0" else None      # the wait at the place, with no access walk
            tables[kind] = expand(d, inv, acc, diagonal)
            fin = np.isfinite(tables[kind])
            print(f"{kind} {tables[kind].shape} wall {seconds[kind]:.1f} s, processor {cpu[kind]:.1f} s, "
                  f"infinite entries {int((~fin).sum())}, largest finite {tables[kind][fin].max():.2f} h", flush=True)
    t_save = time.perf_counter()
    fixed = {"CC0": tables["cc0"], "NN0": tables["nn0"], "NC0": tables["nc0"],
             "sec_drive": roads.drive, "sec_walk": roads.walk, "sec_edge": roads.edge,
             "sec_a": P + roads.end_a, "sec_b": P + roads.end_b, "end_node": roads.end_node,
             "key_node": key_node, "key_access": key_access, "key_road": keys["key_road"],
             "n_points": np.int64(P), "wait_hours": np.float64(WAIT_HOURS)}
    tmp = out / (FIXED_FILE + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **fixed)
    os.replace(tmp, out / FIXED_FILE)
    for name, kind in ((WALK_FILE, "walk"), (NODAMAGE_FILE, "nodamage")):
        tmp = out / (name + ".tmp")
        with open(tmp, "wb") as fh:
            np.save(fh, tables[kind].astype("float32"))
        os.replace(tmp, out / name)
    if (roads.base_folder / "points.parquet").resolve() != (out / "points.parquet").resolve():
        shutil.copyfile(roads.base_folder / "points.parquet", out / "points.parquet")
    roads.save_states(out)
    files = (FIXED_FILE, WALK_FILE, NODAMAGE_FILE, "points.parquet", R.STATES_FILE)
    meta = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "world_file": Path(roads.world_file).name,
            "base_param_hash": str(roads.base["param_hash"]), "jobs": int(jobs),
            "n_points": P, "sections": roads.count, "end_nodes": int(len(roads.end_node)), "key_places": int(len(key_node)),
            "distinct_nodes": int(len(k_nodes)), "wait_hours": WAIT_HOURS,
            "wall_seconds": {k: round(v, 1) for k, v in seconds.items()},
            "processor_seconds": {k: round(v, 1) for k, v in cpu.items()},
            "save_seconds": round(time.perf_counter() - t_save, 1),
            "total_wall_seconds": round(time.perf_counter() - t_all, 1),
            "file_bytes": {f: int((out / f).stat().st_size) for f in files}}
    (out / META_FILE).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1), flush=True)
    return meta


def load_fixed(folder=None) -> dict:
    """The arrays of fixed_w2.npz."""
    folder = Path(folder) if folder else R.load().folder
    with np.load(folder / FIXED_FILE, allow_pickle=False) as z:
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def load_walk(folder=None) -> np.ndarray:
    return np.load((Path(folder) if folder else R.load().folder) / WALK_FILE)


def load_nodamage(folder=None) -> np.ndarray:
    return np.load((Path(folder) if folder else R.load().folder) / NODAMAGE_FILE)


def min_plus(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """out[i, j] = the lowest a[i, k] + b[k, j] over k."""
    out = np.full((a.shape[0], b.shape[1]), np.inf)
    for k in range(a.shape[1]):
        np.minimum(out, a[:, k, None] + b[None, k, :], out=out)
    return out


def join_sections(t: np.ndarray, fixed: dict, sec_hours: np.ndarray, use=None) -> np.ndarray:
    """Hours between the points when each section of `use` is an edge with the hours sec_hours, in one travel state.

    `t` is CC0 or NN0. With sec_drive and each section this gives the car table of the state with no block.
    With sec_walk and each section it gives the walk table. The function is a check and a reference for step A3.
    """
    P = int(fixed["n_points"])
    a, b = fixed["sec_a"] - P, fixed["sec_b"] - P
    use = np.ones(len(a), dtype=bool) if use is None else np.asarray(use, dtype=bool)
    m = t[P:, P:].copy()
    np.minimum.at(m, (a[use], b[use]), sec_hours[use, 0])
    np.minimum.at(m, (b[use], a[use]), sec_hours[use, 1])
    for k in range(len(m)):                                             # lowest hours between each two end nodes
        np.minimum(m, m[:, k, None] + m[None, k, :], out=m)
    return np.minimum(t[:P, :P], min_plus(min_plus(t[:P, P:], m), t[P:, :P]))


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build"])
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    build(jobs=args.jobs)
    return 0


if __name__ == "__main__":
    import world2_cartables as _self      # the worker processes then import this module by its name
    raise SystemExit(_self.main())
