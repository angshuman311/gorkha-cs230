"""Random road states after the landslides and their travel tables."""

import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml

import world  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = world.config()                  # the legacy view of the world file (src/world.py), in the shape of config.yaml
PROCESSED = ROOT / CFG["paths"]["processed"]
RESULTS = ROOT / CFG["paths"]["results"]
CRS = CFG["study_area"]["crs"]
NET = CFG["network"]
RISK = NET["risk"]
SC = CFG["road_states"]
OUT = world.active().file("road_damage.folder")           # the folder of the cost tables (road_damage.folder)

WALK = world.active().get("walk")                          # Tobler numbers, grade limits, access walk, trail risk
GEN = world.active().get("road_damage.generator")          # the generator of the road damage
# Winter et al. (2014), Fig. 7: probability that a damage state is met or exceeded, read from the
# graph (approximate). The table road_damage.generator.curves_file holds the knots as log10 of the volume in m3
# (below 10 taken as 1, then 10 to 1,000,000) and one curve for each damage curve of the class table, with the rows
# limited, serious and destroyed.
LOG_VOLUME = np.array(world.active().curves["log_volume"], dtype="float64")
CURVES = {name: np.array(c, dtype="float64") for name, c in world.active().curves["curves"].items()}
if sorted(CURVES) != ["local", "major"]:
    raise SystemExit(f"STOP: the generator of the road damage of today needs the two curves local and major, the table has {sorted(CURVES)}")
_BASE = None


def piece_joins(xy: np.ndarray, part: np.ndarray, gap_m: float) -> pd.DataFrame:
    """Walking links that join the loose pieces of the network to their nearest neighbours (E13).

    In each round, each piece that is not the largest one looks for the nearest node of another piece.
    When the gap is `gap_m` or less, the two pieces join through one link. The links of a round apply in
    the sequence of their gap, and a link applies only when its two pieces are still separate. The rounds
    stop when a round adds no link. Columns of the result: a, b (node rows), m (gap in metres).
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(xy)
    comp = part.copy()
    k = min(64, len(xy))
    rows = []
    while True:
        sizes = np.bincount(comp)
        big = sizes.argmax()
        cand = []
        for c in np.nonzero(sizes)[0]:
            if c == big:
                continue
            members = np.nonzero(comp == c)[0]
            d, i = tree.query(xy[members], k=k)
            outside = np.where(comp[i] != c, d, np.inf)
            j = outside.argmin(axis=1)
            best = outside[np.arange(len(members)), j]
            a = int(best.argmin())
            if np.isfinite(best[a]):
                if best[a] <= gap_m:
                    cand.append((int(members[a]), int(i[a, j[a]]), float(best[a])))
            elif d[:, -1].min() < gap_m:
                # The k nearest nodes are all in the piece and all within the gap: search the other pieces.
                other = np.nonzero(comp != c)[0]
                d2, i2 = cKDTree(xy[other]).query(xy[members])
                a = int(d2.argmin())
                if d2[a] <= gap_m:
                    cand.append((int(members[a]), int(other[i2[a]]), float(d2[a])))
        cand.sort(key=lambda t: t[2])
        added = 0
        for a, b, m in cand:
            if comp[a] != comp[b]:
                rows.append((a, b, m))
                comp[comp == comp[a]] = comp[b]
                added += 1
        if added == 0:
            return pd.DataFrame(rows, columns=["a", "b", "m"])


def base() -> dict:
    """Edges, landslide crossings, and ward points. Loaded one time for each process."""
    global _BASE
    if _BASE is not None:
        return _BASE
    import igraph
    import shapely
    from scipy.spatial import cKDTree
    spec = world.active()
    nodes = pd.read_parquet(spec.file("network.nodes_file"))
    edges = gpd.read_parquet(spec.file("network.edges_file"))
    half = len(edges) // 2                                   # edge k and edge k + half are the two directions
    # The connected pieces of the graph before any landslide effect.
    ids = np.union1d(edges["u"].to_numpy(), edges["v"].to_numpy())
    pos = pd.Series(np.arange(len(ids)), index=ids)
    u, v = pos.loc[edges["u"]].to_numpy(), pos.loc[edges["v"]].to_numpy()
    part = np.array(igraph.Graph(n=len(ids), edges=np.column_stack([u, v]).tolist(), directed=False)
                    .connected_components().membership)

    # Each landslide that crosses an edge, with its volume from its area (V = a * A^g, Larsen et al. 2010;
    # the two numbers are from memory and are not verified).
    slides = gpd.read_file(spec.file("road_damage.generator.hazard_file")).to_crs(CRS)
    slides = slides[slides.geometry.notna() & ~slides.geometry.is_empty]
    slides["geometry"] = slides.geometry.make_valid()
    slides["volume"] = GEN["volume_a"] * slides.geometry.area ** GEN["volume_g"]
    one = edges.iloc[:half]
    hit = gpd.sjoin(one[["geometry"]], slides[["volume", "geometry"]], predicate="intersects", how="inner")
    cross_edge = hit.index.to_numpy()
    cross_logv = np.log10(np.maximum(hit["volume"].to_numpy(), 1.0))
    curve_of = dict(zip(spec.classes["class"], spec.classes["damage_curve"]))       # the damage curve of each road class
    major = (one["highway"].map(curve_of) == "major").to_numpy()
    # The damaged section of a crossed edge: its length inside the landslide polygons plus the margin
    length = edges["length_m"].to_numpy()
    inside = shapely.length(shapely.intersection(np.asarray(one.geometry.loc[cross_edge].values),
                                                 np.asarray(slides.geometry.loc[hit["index_right"]].values)))
    crossed_m = pd.Series(inside).groupby(cross_edge).sum()
    share = np.zeros(half)
    share[crossed_m.index.to_numpy()] = np.minimum(1.0, (crossed_m.to_numpy() + 2 * GEN["near_m"])
                                                   / np.maximum(length[crossed_m.index.to_numpy()], 1.0))

    grade = edges["grade"].to_numpy()
    tobler = lambda g: WALK["max_kmh"] * np.exp(-WALK["slope_factor"] * np.abs(g + WALK["offset"]))
    walk_kmh = tobler(grade)
    steep = np.clip(np.abs(grade) / WALK["steep_grade"], 0.0, 1.0)
    trail_risk = WALK["risk"] + (WALK["risk_steep"] - WALK["risk"]) * steep

    spec = world.active()
    wards = gpd.read_file(spec.file("area.units_file"))
    pt = wards.geometry.representative_point()
    # The units, then the ground point of each place with point = own, in the sequence of the own points
    # (world.own_place_order). The reference world has one own place: Kathmandu (85.324 E, 27.717 N).
    own = spec.places.iloc[world.own_place_order(spec)]
    k = gpd.GeoSeries.from_xy(own["lon"].to_numpy(), own["lat"].to_numpy(), crs=4326).to_crs(CRS)
    points = np.vstack([np.column_stack([pt.x, pt.y]), np.column_stack([k.x, k.y])])
    at = nodes.set_index("osmid").loc[ids]
    xy = at[["x", "y"]].to_numpy()
    elevation = at["elevation"].to_numpy()
    # OSM has many pieces of road and trail without a mapped connection to the main network. Each
    # piece gets one walking link to the nearest node of the main network (straight line x the detour
    # factor), so that a team walks on the mapped trails of the piece and not in a straight line.
    big = np.bincount(part).argmax()
    main_nodes = np.nonzero(part == big)[0]
    other = np.nonzero(part != big)[0]
    dist, near = cKDTree(xy[main_nodes]).query(xy[other])
    link = pd.DataFrame({"piece": part[other], "a": other, "b": main_nodes[near], "m": dist}).sort_values("m").drop_duplicates("piece")
    la, lb, lm = link["a"].to_numpy(), link["b"].to_numpy(), link["m"].to_numpy() * WALK["detour_factor"]
    # are mapping gaps between two trail ends. The join is a walking edge: straight line x the detour
    # factor, the Tobler speed on the grade between its two nodes, and the trail risk factor.
    join = piece_joins(xy, part, float(WALK["join_gap_m"]))
    ja, jb, jm = join["a"].to_numpy(), join["b"].to_numpy(), join["m"].to_numpy() * WALK["detour_factor"]
    jgrade = np.clip((elevation[jb] - elevation[ja]) / np.maximum(jm, WALK["min_grade_length_m"]), -WALK["max_grade"], WALK["max_grade"])
    lu, lv = np.concatenate([la, lb, ja, jb]), np.concatenate([lb, la, jb, ja])
    l_length = np.concatenate([lm, lm, jm, jm])
    l_kmh = np.concatenate([np.full(2 * len(la), float(WALK["link_kmh"])), tobler(jgrade), tobler(-jgrade)])
    n_link = len(lu)
    ext = lambda arr, val: np.concatenate([arr, val if np.ndim(val) else np.full(n_link, val)])
    u, v = np.concatenate([u, lu]), np.concatenate([v, lv])
    main = np.ones(len(u), dtype=bool)
    _BASE = {"n": len(ids), "u": u, "v": v, "main": main, "half": half, "n_link": n_link, "n_join": len(join),
             "hours": ext(edges["hours"].to_numpy(), l_length / 1000.0 / l_kmh),
             "risk": ext(edges["risk"].to_numpy(), WALK["risk"]), "length": ext(length, l_length),
             "vehicle": ext((edges["mode"] == "vehicle").to_numpy(), False), "walk_kmh": ext(walk_kmh, l_kmh),
             "trail_risk": ext(trail_risk, WALK["risk"]), "share": ext(np.concatenate([share, share]), 0.0),
             "cross_edge": cross_edge, "cross_logv": cross_logv, "cross_major": major[cross_edge], "points": points, "xy": xy,
             "n_units": len(wards)}
    return _BASE


def sample_states(rng, b: dict) -> np.ndarray:
    """Damage state of each edge (one direction): 0 none, 1 limited, 2 serious, 3 destroyed, 4 destroyed by an extreme landslide."""
    state = np.zeros(b["half"], dtype="int8")
    draw = rng.random(len(b["cross_edge"]))
    s = np.zeros(len(draw), dtype="int8")
    for kind, rows in (("major", b["cross_major"]), ("local", ~b["cross_major"])):
        p = np.stack([np.interp(b["cross_logv"][rows], LOG_VOLUME, c) for c in CURVES[kind]])
        s[rows] = (draw[rows][np.newaxis] < p).sum(axis=0)
    # Extreme case: a destroyed road under a very large landslide. Nobody can pass, also not on foot.
    s[(s == 3) & (b["cross_logv"] >= np.log10(GEN["extreme_volume_m3"]))] = 4
    np.maximum.at(state, b["cross_edge"], s)                 # the worst landslide on an edge decides
    if not GEN["extreme_blocks_trails"]:
        # around the debris on foot, at the cost of a destroyed edge.
        state[(state == 4) & ~b["vehicle"][: b["half"]]] = 3
    if not GEN["extreme_blocks_roads"]:
        # on roads on foot. A vehicle edge with the extreme draw is "destroyed" too (on foot around the
        # debris, factor 8). Nothing is blocked for all. The draws and the seeds are unchanged.
        state[state == 4] = 3
    return state


def cost_table(state: np.ndarray, b: dict) -> tuple:
    """Budget hours between all points (the units, then the own points of the places) for one road state."""
    import igraph
    from scipy.spatial import cKDTree
    none = np.zeros(b["n_link"], dtype="int8")
    st = np.concatenate([state, state, none])                # the two directions, then the walking links
    crossed = np.zeros(b["half"], dtype=bool)
    crossed[b["cross_edge"]] = True
    crossed = np.concatenate([crossed, crossed, none.astype(bool)])
    share = b["share"] if GEN["damage_on_section"] else np.ones(len(st))
    on_section = lambda factor: 1.0 + (factor - 1.0) * share
    cost = b["hours"] * b["risk"]
    # A crossed edge without damage is next to a landslide: the factor for "near a landslide" applies.
    cost = np.where(crossed & (st == 0), cost * on_section(GEN["near_factor"]), cost)
    cost = np.where(st == 1, b["hours"] * b["risk"] * on_section(GEN["limited_cost_factor"]), cost)
    # Serious damage: no vehicle. The team walks across. A walking edge stays a walking edge.
    walk_hours = b["length"] / 1000.0 / b["walk_kmh"]
    on_foot = np.where(b["vehicle"], walk_hours * b["trail_risk"], b["hours"] * b["risk"])
    cost = np.where(st == 2, on_foot * on_section(GEN["serious_cost_factor"]), cost)
    # Destroyed: no vehicle. A team can go around the damage on foot at a high cost. Only an extreme
    # landslide (state 4) blocks the edge for all. With extreme_blocks_roads false (decision 1c of the
    cost = np.where(st == 3, on_foot * on_section(GEN["destroyed_foot_factor"]), cost)
    keep = b["main"] & (st < 4)
    g = igraph.Graph(n=b["n"], edges=np.column_stack([b["u"][keep], b["v"][keep]]).tolist(), directed=True)
    g.es["cost"] = cost[keep].tolist()
    used = np.zeros(b["n"], dtype=bool)
    used[b["u"][keep]] = True
    # in an area that the extreme landslides cut off has no ground path (inf) and no straight-line walk out.
    main_nodes = np.nonzero(used)[0]
    dist, k = cKDTree(b["xy"][main_nodes]).query(b["points"])
    node = main_nodes[k]
    access = dist / 1000.0 * WALK["detour_factor"] / WALK["access_kmh"] * WALK["risk"]
    distinct, inverse = np.unique(node, return_inverse=True)
    d = np.array(g.distances(source=distinct.tolist(), target=distinct.tolist(), weights="cost", mode="out"))
    t = d[np.ix_(inverse, inverse)] + access[:, np.newaxis] + access[np.newaxis, :]
    np.fill_diagonal(t, 0.0)
    nu = b["n_units"]
    info = {"crossed_edges": int(len(np.unique(b["cross_edge"]))), "limited": int((state == 1).sum()),
            "serious": int((state == 2).sum()), "destroyed": int((state == 3).sum()), "blocked_for_all": int((state == 4).sum()),
            "walk_km_max": float(dist[:nu].max() / 1000.0), "walk_km_95": float(np.quantile(dist[:nu], 0.95) / 1000.0),
            "cost_median": float(np.median(t[:nu, :nu])), "cost_max": float(t[np.isfinite(t)].max()), "unreachable": int(np.isinf(t).sum())}
    return t.astype("float32"), info


def one(task: tuple) -> dict:
    kind, k = task
    b = base()
    rng = np.random.default_rng([CFG["seed"], GEN["seed_words"][kind], k])       # seed words: train 0, test 1
    t, info = cost_table(sample_states(rng, b), b)
    np.save(world.table_path(world.active(), kind, k), t)
    return {"set": kind, "scenario": k, **info}


def main() -> None:
    from joblib import Parallel, delayed
    OUT.mkdir(parents=True, exist_ok=True)
    states = world.active().get("road_damage.states")         # the kind obs comes from src/observed_roads.py
    tasks = [("train", k) for k in range(states["train"])] + [("test", k) for k in range(states["test"])]
    tasks = [t for t in tasks if not world.table_path(world.active(), *t).exists()]
    t0 = time.time()
    rows = Parallel(n_jobs=8)(delayed(one)(t) for t in tasks)
    if rows:
        log = pd.DataFrame(rows)
        log.to_csv(RESULTS / "road_states.csv", index=False)
        print(f"{len(rows)} road states in {(time.time() - t0) / 60:.1f} min")
        print(log.drop(columns=["set", "scenario"]).describe().loc[["mean", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
