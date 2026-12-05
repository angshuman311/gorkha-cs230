"""Travel cost tables for each road state."""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "gorkha-cost-tables/1"
STATE_NAMES = ("none", "limited", "serious", "destroyed", "closed")
LONG_LINK_RULES = {"keep_all": None, "keep_if_needed": 1000.0}     # rule name: straight gap in m above which a link is "long"
CLOSURE_STREAM_WORD = 1
STATE_CODE = {"none": 0, "limited": 1, "serious": 2, "destroyed": 3}
_REQUIRED = object()


def log(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


# =====================================================================================================
# S1. The adapter, the class table, the grade and Tobler's rule
# =====================================================================================================

def _get(world: dict, key: str, default=_REQUIRED):
    cur = world
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            if default is _REQUIRED:
                raise SystemExit(f"STOP: the world file has no key {key}")
            return default
        cur = cur[part]
    return cur


def _resolve(path, root: Path, search=()) -> str:
    """Absolute path of a file of the world. A relative path is relative to the project root.

    The folders of `search` come first. A staging copy uses them for its own world tables.
    """
    p = Path(str(path))
    if p.is_absolute():
        return str(p)
    for folder in list(search):
        if (Path(folder) / p).exists():
            return str(Path(folder) / p)
    return str(Path(root) / p)


def set_key(world: dict, key: str, value) -> None:
    """Change one dotted key of a world dictionary (for --set and for the tests)."""
    parts = key.split(".")
    cur = world
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def read_class_table(path: str) -> list:
    t = pd.read_csv(path, dtype={"class": str, "mode": str, "damage_curve": str})
    for col in ("class", "mode", "speed_kmh", "damage_curve"):
        if col not in t.columns:
            raise SystemExit(f"STOP: the class table {path} has no column {col}")
    if t["class"].duplicated().any():
        raise SystemExit(f"STOP: the class table {path} has the class {t.loc[t['class'].duplicated(), 'class'].iloc[0]} two times")
    rows = []
    for r in t.to_dict("records"):
        if r["mode"] not in ("drive", "walk"):
            raise SystemExit(f"STOP: the class {r['class']} of {path} has the mode {r['mode']!r}; valid: drive, walk")
        speed = float(r["speed_kmh"]) if r["mode"] == "drive" else None
        if r["mode"] == "drive" and not (speed and speed > 0):
            raise SystemExit(f"STOP: the class {r['class']} of {path} has the mode drive and no speed")
        rows.append({"class": r["class"], "mode": r["mode"], "speed_kmh": speed, "damage_curve": r["damage_curve"]})
    return rows


def read_curves(path: str) -> tuple:
    """The knots (log10 of the volume) and the curves of the damage states (appendix 2.5 of the step 1 plan)."""
    t = pd.read_csv(path)
    k = [c for c in t.columns if c.startswith("k")]
    knots = t.loc[t["curve"] == "log10_volume", k]
    if len(knots) != 1:
        raise SystemExit(f"STOP: the curve file {path} must have one row with curve = log10_volume")
    curves = {}
    for name, g in t[t["curve"] != "log10_volume"].groupby("curve", sort=False):
        g = g.set_index("state")
        missing = [s for s in ("limited", "serious", "destroyed") if s not in g.index]
        if missing:
            raise SystemExit(f"STOP: the curve {name} of {path} has no row for {missing}")
        curves[name] = g.loc[["limited", "serious", "destroyed"], k].to_numpy(dtype="float64").tolist()
    return knots.to_numpy(dtype="float64")[0].tolist(), curves


def table_params(world: dict, root=None, seed=None, search=()) -> dict:
    """The flat parameter dictionary of the build, from the plain dictionary of a world file (format 2).

    This adapter is the only reader of the key names of the world file (appendix A of the step 1 plan). After
    step 1 it reads the world object of src/world.py in the same way. `seed` is the key `seed` of config.yaml
    (rule 5 of appendix A). If it is None, the adapter reads config.yaml of the project root.
    """
    root = Path(root) if root is not None else ROOT
    if hasattr(world, "raw"):                         # a WorldSpec of src/world.py: its parsed file after the overrides
        world = world.raw
    r = lambda key, default=_REQUIRED: _get(world, key, default)
    path = lambda key, default=_REQUIRED: _resolve(r(key, default), root, search)
    risk_in_clock = bool(r("road_damage.risk_in_clock"))
    route_weight = r("road_damage.route_weight", "risk_weighted" if risk_in_clock else "hours")
    if risk_in_clock:
        raise SystemExit("STOP: road_damage.risk_in_clock is true. Its tables are the old folder data/processed/scenarios "
                         "(src/scenarios.py). This build makes the tables of the clock with no risk factor only")
    if route_weight != "hours":
        raise SystemExit(f"STOP: road_damage.route_weight is {route_weight!r}. Only 'hours' is built. The value "
                         "'risk_weighted' is built when step 9 asks for the sensitivity test (plan, section 3.4, item 6)")
    rule = r("walk.long_link_rule", "keep_all")
    if rule not in LONG_LINK_RULES:
        raise SystemExit(f"STOP: walk.long_link_rule is {rule!r}; valid: {', '.join(LONG_LINK_RULES)}")
    draw = r("road_damage.generator.draw", "crossing")
    if draw not in ("crossing", "landslide"):
        raise SystemExit(f"STOP: road_damage.generator.draw is {draw!r}; valid: crossing, landslide")
    if seed is None:
        import yaml
        seed = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))["seed"]
    class_file = path("network.class_table")
    curves_file = path("road_damage.generator.curves_file")
    knots, curves = read_curves(curves_file)
    classes = read_class_table(class_file)
    bad = sorted({c["damage_curve"] for c in classes} - set(curves))
    if bad:
        raise SystemExit(f"STOP: the class table names the damage curve(s) {bad}, and the curve file has no such curve")
    places_file = path("places.file")
    places = pd.read_csv(places_file, dtype=str, keep_default_na=False).to_dict("records")
    states = {str(k): int(v) for k, v in r("road_damage.states").items()}
    p = {
        "format": FORMAT,
        "root": str(root),
        "world_name": r("name", ""),
        "crs": r("area.crs"),
        "network.edges_file": path("network.edges_file"),
        "network.nodes_file": path("network.nodes_file"),
        "network.added_edges_file": (path("network.added_edges_file") if r("network.added_edges_file", None) else None),
        "class_table_file": class_file,
        "class_table": classes,
        "walk.max_kmh": float(r("walk.max_kmh")),
        "walk.slope_factor": float(r("walk.slope_factor")),
        "walk.offset": float(r("walk.offset")),
        "walk.max_grade": float(r("walk.max_grade")),
        "walk.min_grade_length_m": float(r("walk.min_grade_length_m")),
        "walk.access_kmh": float(r("walk.access_kmh")),
        "walk.link_kmh": float(r("walk.link_kmh")),
        "walk.detour_factor": float(r("walk.detour_factor")),
        "walk.join_gap_m": float(r("walk.join_gap_m")),
        "walk.trail_time_factor": float(r("walk.trail_time_factor", 1.0)),
        "walk.long_link_rule": rule,
        "road_damage.hazard_file": path("road_damage.generator.hazard_file"),
        "road_damage.volume_a": float(r("road_damage.generator.volume_a")),
        "road_damage.volume_g": float(r("road_damage.generator.volume_g")),
        "road_damage.curves_file": curves_file,
        "road_damage.log_volume": knots,
        "road_damage.curves": curves,
        "road_damage.near_m": float(r("road_damage.generator.near_m")),
        "road_damage.near_factor": float(r("road_damage.generator.near_factor")),
        "road_damage.crossed_none_factor": float(r("road_damage.generator.crossed_none_factor")),
        "road_damage.limited_factor": float(r("road_damage.generator.limited_cost_factor")),
        "road_damage.serious_factor": float(r("road_damage.generator.serious_cost_factor")),
        "road_damage.destroyed_factor": float(r("road_damage.generator.destroyed_foot_factor")),
        "road_damage.extreme_volume_m3": float(r("road_damage.generator.extreme_volume_m3")),
        "road_damage.extreme_blocks_trails": bool(r("road_damage.generator.extreme_blocks_trails")),
        "road_damage.extreme_blocks_roads": bool(r("road_damage.generator.extreme_blocks_roads")),
        "road_damage.damage_on_section": bool(r("road_damage.generator.damage_on_section")),
        "road_damage.draw": draw,
        "road_damage.seed_words": {str(k): int(v) for k, v in r("road_damage.generator.seed_words").items()},
        "road_damage.seed": int(seed),
        "road_damage.states": states,
        "road_damage.observed_edges_file": path("road_damage.observed.edges_file", "data/processed/observed_blocked_edges.npy"),
        "road_damage.table_folder": path("road_damage.folder"),
        "road_damage.file_pattern": r("road_damage.file_pattern"),
        "road_damage.route_weight": route_weight,
        "road_damage.risk_in_clock": risk_in_clock,
        "road_damage.max_units_without_ground_path": _count_rule(r("road_damage.max_units_without_ground_path", 0),
                                                                 "road_damage.max_units_without_ground_path"),
        "road_damage.max_landing_rows_without_ground_path": _count_rule(r("road_damage.max_landing_rows_without_ground_path", 0),
                                                                        "road_damage.max_landing_rows_without_ground_path"),
        "road_damage.closure": read_closure(world, root, search),
        "units.file": path("area.units_file"),
        "units.id": r("area.unit_id"),
        "units.group": r("area.group_id"),
        "units.group_name": r("area.group_name"),
        "places_file": places_file,
        "places": places,
        "access_rules": [{"name": a.get("name", ""), "units": [int(u) for u in a["units"]],
                          "min_ground_hours": float(a["min_ground_hours"]), "source": a.get("source", "")}
                         for a in r("access_rules")],
        "check_trips": list(r("check_trips", [])),
    }
    for kind in states:
        if kind != "obs" and kind not in p["road_damage.seed_words"]:
            raise SystemExit(f"STOP: road_damage.states has the kind {kind}, and generator.seed_words has no word for it")
    cl = p["road_damage.closure"]
    if cl is not None:
        if cl["belief_seed_word"] in p["road_damage.seed_words"].values():
            raise SystemExit("STOP: road_damage.closure.fixed_landing.belief_seed_word is also a word of generator.seed_words. "
                             "A belief draw must never be a true road state")
        ids = {str(x["place_id"]) for x in places}
        for pid in cl["vehicle_bases"] + [c["place"] for c in cl["crew_bases"]]:
            if pid not in ids:
                raise SystemExit(f"STOP: the closure model names the place {pid!r}, and the place table has no such place")
    for key in ("road_damage.max_units_without_ground_path", "road_damage.max_landing_rows_without_ground_path"):
        if p[key] == "closures" and cl is None:
            raise SystemExit(f"STOP: {key} is 'closures', and the world has no closure model")
    return p


def _count_rule(value, key: str):
    """The permitted count of T10 or T11: an integer, or 'closures' (an infinite entry is permitted only where the
    closed edges of its road state cut the network; E31, rule 9)."""
    if isinstance(value, str):
        if value != "closures":
            raise SystemExit(f"STOP: {key} is {value!r}; valid: an integer or 'closures'")
        return value
    return int(value)


# value is a world key with a source label).
CLOSURE_KEYS = ("event_date", "deposit_states", "crew_bases", "clearing.setup_days", "clearing.rate_m_per_day",
                "clearing.serious_share", "clearing.cleared_state", "vehicle_bases", "trail_closure_chance",
                "bridge_damage.edge_flags_file", "bridge_damage.modes", "bridge_damage.hazard_grids",
                "bridge_damage.hazard_field", "bridge_damage.ramp_low", "bridge_damage.ramp_high", "bridge_damage.rate",
                "bridge_damage.impassable_share", "ground_path_from_role", "fixed_landing.belief_seed_word",
                "fixed_landing.belief_draws", "gate_start_hour")


def read_closure(world: dict, root, search=()) -> dict | None:
    """The keys of the closure model of E31 (road_damage.closure), as one flat dictionary, or None.

    Each key of CLOSURE_KEYS must exist and must have a source label in road_damage.closure.sources. The campaign
    day of rule 4 is the number of days from event_date to clock.start_date (D6 of E30: day 21).
    """
    import datetime as dt
    c = _get(world, "road_damage.closure", None)
    if not isinstance(c, dict) or not c.get("enabled", False):
        return None
    g = lambda key: _get(world, "road_damage.closure." + key)
    src = c.get("sources") or {}
    missing = [k for k in CLOSURE_KEYS if not str(src.get(k, "")).strip()]
    if missing:
        raise SystemExit(f"STOP: road_damage.closure.sources has no source label for the key(s) {', '.join(missing)}")
    event = dt.date.fromisoformat(str(g("event_date")))
    start = dt.date.fromisoformat(str(_get(world, "clock.start_date")))
    if start < event:
        raise SystemExit("STOP: clock.start_date is before road_damage.closure.event_date")
    crews = []
    for row in g("crew_bases"):
        if row.get("count") is not None or row.get("speed_kmh") is not None:
            raise SystemExit("STOP: a crew base has a crew count or a crew speed. The finite crew queue of E31 J7 is a "
                             "sensitivity test that this build does not have. Give count: null and speed_kmh: null")
        crews.append({"place": str(row["place"]), "start_day": float(row.get("start_day", 0.0))})
    if not crews:
        raise SystemExit("STOP: road_damage.closure.crew_bases is empty")

    def code(name, key):
        if name not in STATE_CODE:
            raise SystemExit(f"STOP: {key} has the state {name!r}; valid: {', '.join(STATE_CODE)}")
        return STATE_CODE[name]

    deposit = sorted({code(x, "road_damage.closure.deposit_states") for x in g("deposit_states")})
    if any(x < 2 for x in deposit):
        raise SystemExit("STOP: road_damage.closure.deposit_states may hold only 'serious' and 'destroyed'")
    q = float(g("trail_closure_chance"))
    if not 0.0 <= q <= 1.0:
        raise SystemExit("STOP: road_damage.closure.trail_closure_chance must be in 0 to 1 (a closed trail crossing is "
                         "a part of the state 'destroyed')")
    modes = [str(m) for m in g("bridge_damage.modes")]
    if set(modes) - {"walk", "drive"}:
        raise SystemExit(f"STOP: road_damage.closure.bridge_damage.modes is {modes}; valid: walk, drive")
    lo, hi = float(g("bridge_damage.ramp_low")), float(g("bridge_damage.ramp_high"))
    if not hi > lo:
        raise SystemExit("STOP: road_damage.closure.bridge_damage.ramp_high must be above ramp_low")
    role = str(g("ground_path_from_role"))
    if role not in ("reference", "team_start"):
        raise SystemExit(f"STOP: road_damage.closure.ground_path_from_role is {role!r}; valid: reference, team_start")
    gate = float(g("gate_start_hour"))
    if gate != 0.0:
        raise SystemExit("STOP: road_damage.closure.gate_start_hour is not 0. The state of the campaign start holds for the "
                         "full campaign (E31 rule 10). A later start or opening is a switch that this build does not have")
    res = lambda p_: _resolve(p_, root, search)
    out = {"on": True, "event_date": event.isoformat(), "campaign_start": start.isoformat(),
           "campaign_day": float((start - event).days), "deposit_codes": deposit, "crew_bases": crews,
           "setup_days": float(g("clearing.setup_days")), "rate_m_per_day": float(g("clearing.rate_m_per_day")),
           "serious_share": float(g("clearing.serious_share")),
           "cleared_state": code(str(g("clearing.cleared_state")), "road_damage.closure.clearing.cleared_state"),
           "vehicle_bases": [str(x) for x in g("vehicle_bases")], "trail_closure_chance": q,
           "bridge_flags_file": res(g("bridge_damage.edge_flags_file")), "bridge_modes": modes,
           "hazard_grids": [res(x) for x in g("bridge_damage.hazard_grids")], "hazard_field": str(g("bridge_damage.hazard_field")),
           "ramp_low": lo, "ramp_high": hi, "bridge_rate": float(g("bridge_damage.rate")),
           "impassable_share": float(g("bridge_damage.impassable_share")), "ground_path_from_role": role,
           "belief_seed_word": int(g("fixed_landing.belief_seed_word")), "belief_draws": int(g("fixed_landing.belief_draws")),
           "gate_start_hour": gate, "sources": {k: str(src[k]) for k in CLOSURE_KEYS}}
    if out["rate_m_per_day"] <= 0 or out["setup_days"] < 0 or not 0.0 <= out["serious_share"] <= 1.0:
        raise SystemExit("STOP: road_damage.closure.clearing needs rate_m_per_day > 0, setup_days >= 0 and serious_share in 0 to 1")
    if not 0.0 <= out["impassable_share"] <= 1.0 or out["bridge_rate"] < 0:
        raise SystemExit("STOP: road_damage.closure.bridge_damage needs rate >= 0 and impassable_share in 0 to 1")
    return out


# The keys that change the network arrays of base.npz. Each other key leaves the base valid.
_BASE_KEYS = ("crs", "network.edges_file", "network.nodes_file", "network.added_edges_file", "class_table", "walk.max_kmh", "walk.slope_factor",
              "walk.offset", "walk.max_grade", "walk.min_grade_length_m", "walk.access_kmh", "walk.link_kmh",
              "walk.detour_factor", "walk.join_gap_m", "walk.trail_time_factor", "walk.long_link_rule",
              "road_damage.hazard_file", "road_damage.volume_a", "road_damage.volume_g", "road_damage.near_m",
              "units.file", "units.id", "units.group", "places", "road_damage.closure")


def params_hash(params: dict, keys=_BASE_KEYS) -> str:
    """The hash of the base: the keys of _BASE_KEYS. A file key enters with the hash of its content (file_sha).

    With the closure model the base also holds the landing rows of J3, which come from the belief draws. Thus the
    hash then also holds the hash of the tables (each key that changes a draw).
    """
    sub = {k: _hash_value(k, params.get(k)) for k in keys}
    if params.get("road_damage.closure"):
        sub["_tables"] = tables_hash(params)
    return hashlib.sha256(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()


def _hash_value(key: str, value):
    """The value of a key for a hash: the content hash for a file key and for the files of the closure model."""
    if key in _FILE_KEYS:
        return file_sha(value)
    if key == "road_damage.closure" and value:
        v = dict(value)
        v["bridge_flags_file"] = file_sha(v["bridge_flags_file"])
        v["hazard_grids"] = [file_sha(f) for f in v["hazard_grids"]]
        v.pop("sources", None)                      # a source label does not change a table
        return v
    return value


# The keys that do not change the content of a raw table. The hash of the tables leaves them out:
# the folder and the root (a copy on the pod has the same tables), the names and the counts of the tables (table k
# of a set has its own seed), and the keys that only the loader or the checks read (the access minimum is not in
# the file). Each other key of table_params is in the hash.
_NOT_IN_TABLES = ("root", "world_name", "road_damage.table_folder", "road_damage.file_pattern", "road_damage.states",
                  "access_rules", "check_trips", "road_damage.max_units_without_ground_path",
                  "road_damage.max_landing_rows_without_ground_path")
# The keys that hold a file path. The hash of the tables uses the SHA-256 of the file content, not the path.
_FILE_KEYS = ("network.edges_file", "network.nodes_file", "network.added_edges_file", "class_table_file", "road_damage.hazard_file",
              "road_damage.curves_file", "road_damage.observed_edges_file", "units.file", "places_file")
_SHA_CACHE: dict = {}


def file_sha(path) -> str | dict | None:
    """SHA-256 of a file (of each part of a shapefile), or "missing". The result stays in memory for the same file.
    No path (None): None."""
    if path is None:
        return None
    p = Path(str(path))
    if p.suffix == ".shp":
        return {q.name: _one_file_sha(q) for q in sorted(p.parent.glob(p.stem + ".*"))
                if q.suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg")}
    return _one_file_sha(p)


def _one_file_sha(p: Path) -> str:
    if not p.exists():
        return "missing"
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _SHA_CACHE:
        _SHA_CACHE[key] = _sha256(p)
    return _SHA_CACHE[key]


def tables_hash(params: dict) -> str:
    """The hash of the parameters of the tables: each key of table_params except _NOT_IN_TABLES.

    A file key enters with the hash of its content. Thus a change of each world value that changes a table (the
    trail time factor, the near factor, the curves, the seed, the damage factors, an input file) changes the hash.
    The build and verify compare this hash with the record of the folder (plan, sections 4.2 and 6.4).
    """
    sub = {k: _hash_value(k, v) for k, v in params.items() if k not in _NOT_IN_TABLES}
    return hashlib.sha256(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()


def class_arrays(highway, params: dict) -> tuple:
    """Vehicle flag, vehicle speed (km/h, NaN for a walking edge) and the flag "major damage curve" of each edge.

    The function stops if a class of the edge file has no row in the class table, and names the class.
    """
    rows = {c["class"]: c for c in params["class_table"]}
    cls = pd.Series(np.asarray(highway, dtype=object))
    missing = sorted(set(cls.unique()) - set(rows))
    if missing:
        raise SystemExit(f"STOP: the class table {params.get('class_table_file', '')} has no row for the class(es) "
                         f"{', '.join(map(str, missing))} of the edge file")
    vehicle = cls.map({k: c["mode"] == "drive" for k, c in rows.items()}).to_numpy(dtype=bool)
    speed = cls.map({k: (c["speed_kmh"] if c["mode"] == "drive" else np.nan) for k, c in rows.items()}).to_numpy(dtype="float64")
    major = cls.map({k: c["damage_curve"] == "major" for k, c in rows.items()}).to_numpy(dtype=bool)
    return vehicle, speed, major


def tobler(grade, params: dict) -> np.ndarray:
    """Walking speed in km/h from the grade (Tobler's rule with the parameters of the world)."""
    return params["walk.max_kmh"] * np.exp(-params["walk.slope_factor"] * np.abs(np.asarray(grade) + params["walk.offset"]))


def edge_grade(elev_u, elev_v, length_m, params: dict) -> np.ndarray:
    """Grade of an edge: rise over length, with a minimum length and a limit (src/network.py, line 58)."""
    g = (np.asarray(elev_v, dtype="float64") - np.asarray(elev_u, dtype="float64")) / np.maximum(
        np.asarray(length_m, dtype="float64"), params["walk.min_grade_length_m"])
    return np.clip(g, -params["walk.max_grade"], params["walk.max_grade"])


# =====================================================================================================
# S2. The network arrays (base.npz)
# =====================================================================================================

_FACTS: dict = {}


def _network_facts(params: dict) -> dict:
    """The parts of the base that do not depend on the speeds: the edges, the pieces, the crossings, the links.

    The result stays in the memory of the process for the same files, volume rule, near distance and gap.
    """
    key = json.dumps([params[k] for k in ("crs", "network.edges_file", "network.nodes_file", "road_damage.hazard_file",
                                          "road_damage.volume_a", "road_damage.volume_g", "road_damage.near_m",
                                          "walk.join_gap_m")] + [file_sha(params.get("network.added_edges_file"))])
    if key in _FACTS:
        return _FACTS[key]
    import geopandas as gpd
    import igraph
    import shapely
    from scipy.spatial import cKDTree
    from scenarios import piece_joins                 # read only; scenarios.py does not change (plan, open point 3)
    t0 = time.perf_counter()
    nodes = pd.read_parquet(params["network.nodes_file"], columns=["osmid", "x", "y", "elevation"])
    edges = gpd.read_parquet(params["network.edges_file"], columns=["u", "v", "highway", "length_m", "geometry"])
    if len(edges) % 2:
        raise SystemExit("STOP: the edge file has an odd number of rows. Edge k and edge k + half must be the two directions")
    n_added = 0
    if params.get("network.added_edges_file"):
        edges, n_added = add_edges(edges, params["network.added_edges_file"], params["crs"])
    half = len(edges) // 2
    ids = np.union1d(edges["u"].to_numpy(), edges["v"].to_numpy())
    pos = pd.Series(np.arange(len(ids)), index=ids)
    u = pos.loc[edges["u"]].to_numpy()
    v = pos.loc[edges["v"]].to_numpy()
    part = np.array(igraph.Graph(n=len(ids), edges=np.column_stack([u, v]).tolist(), directed=False)
                    .connected_components().membership)
    at = nodes.set_index("osmid").loc[ids]
    xy = at[["x", "y"]].to_numpy(dtype="float64")
    elevation = at["elevation"].to_numpy(dtype="float64")
    length = edges["length_m"].to_numpy(dtype="float64")

    # The crossings: each pair of an edge (one direction) and a landslide polygon that touch (plan, section 3.3).
    slides = gpd.read_file(params["road_damage.hazard_file"]).to_crs(params["crs"])
    slides = slides[slides.geometry.notna() & ~slides.geometry.is_empty]
    slides["geometry"] = slides.geometry.make_valid()
    slides["volume"] = params["road_damage.volume_a"] * slides.geometry.area ** params["road_damage.volume_g"]
    one = edges.iloc[:half]
    hit = gpd.sjoin(one[["geometry"]], slides[["volume", "geometry"]], predicate="intersects", how="inner")
    cross_edge = hit.index.to_numpy()
    cross_logv = np.log10(np.maximum(hit["volume"].to_numpy(), 1.0))
    poly_rows, cross_poly = np.unique(hit["index_right"].to_numpy(), return_inverse=True)   # polygons in row sequence
    inside = shapely.length(shapely.intersection(np.asarray(one.geometry.loc[cross_edge].values),
                                                 np.asarray(slides.geometry.loc[hit["index_right"]].values)))
    crossed_m = pd.Series(inside).groupby(cross_edge).sum()
    near_m = params["road_damage.near_m"]
    share = np.zeros(half)
    rows = crossed_m.index.to_numpy()
    share[rows] = np.minimum(1.0, (crossed_m.to_numpy() + 2 * near_m) / np.maximum(length[rows], 1.0))
    crossed = np.zeros(half, dtype=bool)
    crossed[cross_edge] = True
    # The flag "near": within near_m of a polygon and not crossed (src/network.py, lines 78 to 80).
    zone = gpd.GeoDataFrame(geometry=slides.geometry.buffer(near_m), crs=params["crs"])
    nh = gpd.sjoin(one[["geometry"]], zone, predicate="intersects", how="inner")
    near = np.zeros(half, dtype=bool)
    near[np.unique(nh.index.to_numpy())] = True
    near &= ~crossed
    mid = shapely.line_interpolate_point(np.asarray(one.geometry.values), 0.5, normalized=True)
    mid_ll = gpd.GeoSeries(mid, crs=edges.crs).to_crs(4326)

    # Links (area A07): one piece link from each loose piece to the main piece, and the joins between pieces.
    big = np.bincount(part).argmax()
    main_nodes = np.nonzero(part == big)[0]
    other = np.nonzero(part != big)[0]
    dist, nearest = cKDTree(xy[main_nodes]).query(xy[other])
    link = (pd.DataFrame({"piece": part[other], "a": other, "b": main_nodes[nearest], "m": dist})
            .sort_values("m").drop_duplicates("piece"))
    join = piece_joins(xy, part, float(params["walk.join_gap_m"]))
    # The group of a node: its connected part through the mapped edges and the joins (results/world_build/
    # measure_walking/measure_walking.py, lines 405 to 413). A piece link is "needed" if its piece is not in the
    # group of the main piece: without the link the group has no ground path to the main network.
    ja, jb = join["a"].to_numpy(), join["b"].to_numpy()
    group = np.array(igraph.Graph(n=len(ids), edges=np.column_stack([np.concatenate([u, ja]), np.concatenate([v, jb])]).tolist(),
                                  directed=False).connected_components().membership)
    main_group = np.bincount(group).argmax()
    facts = {"half": half, "n": len(ids), "u": u.astype("int64"), "v": v.astype("int64"), "length": length,
             "highway": edges["highway"].to_numpy(dtype=object), "xy": xy, "elevation": elevation,
             "cross_edge": cross_edge.astype("int64"), "cross_poly": cross_poly.astype("int64"), "cross_logv": cross_logv,
             "cross_m": np.asarray(inside, dtype="float64"), "node_id": ids,
             "mid_lonlat": np.column_stack([mid_ll.x.to_numpy(), mid_ll.y.to_numpy()]),
             "poly_rows": poly_rows.astype("int64"), "share": share, "crossed": crossed, "near": near,
             "link_a": link["a"].to_numpy(), "link_b": link["b"].to_numpy(), "link_m": link["m"].to_numpy(),
             "link_needed": group[link["a"].to_numpy()] != main_group,
             "join_a": ja, "join_b": jb, "join_m": join["m"].to_numpy(), "n_slides": int(len(slides)),
             "n_added_edges": int(n_added)}
    _FACTS[key] = facts
    log(f"network facts: {len(ids):,} nodes, {2 * half:,} directed edges, {len(cross_edge):,} crossings, "
        f"{len(link):,} piece links, {len(join):,} joins ({time.perf_counter() - t0:.0f} s)")
    return facts


def add_edges(edges, path, crs) -> tuple:
    """The edge table with the new edges of the road map repair (E31 J9, E31c G1), and the count of new edges.

    The table `path` has one row for each new edge in one direction: u and v (node ids of the edge file), highway,
    length_m and geometry_wkt (a line in the CRS of the world, from u to v). The result has the rows
    [old edges of one direction, new edges, old reverse edges, new reverse edges], so the row number of each old edge
    of the first half stays the same. A new edge needs no new node: each end must be a node of the edge file.
    """
    import geopandas as gpd
    import shapely
    t = pd.read_csv(path)
    for col in ("u", "v", "highway", "length_m", "geometry_wkt"):
        if col not in t.columns:
            raise SystemExit(f"STOP: the added edge table {path} has no column {col}")
    ids = np.union1d(edges["u"].to_numpy(), edges["v"].to_numpy())
    bad = ~(np.isin(t["u"].to_numpy(), ids) & np.isin(t["v"].to_numpy(), ids))
    if bad.any():
        raise SystemExit(f"STOP: {int(bad.sum())} rows of the added edge table {path} have an end that is not a node of the edge file")
    if (t["u"] == t["v"]).any() or not (t["length_m"].to_numpy() > 0).all():
        raise SystemExit(f"STOP: the added edge table {path} has an edge with the same two ends or with no length")
    geo = shapely.from_wkt(t["geometry_wkt"].to_numpy())
    fwd = gpd.GeoDataFrame({"u": t["u"].to_numpy(), "v": t["v"].to_numpy(), "highway": t["highway"].astype(str).to_numpy(),
                            "length_m": t["length_m"].to_numpy(dtype="float64")}, geometry=geo, crs=crs).to_crs(edges.crs)
    rev = fwd.copy()
    rev["u"], rev["v"] = fwd["v"].to_numpy(), fwd["u"].to_numpy()
    rev = rev.set_geometry(shapely.reverse(np.asarray(fwd.geometry.values)))
    half = len(edges) // 2
    cols = ["u", "v", "highway", "length_m", "geometry"]
    out = pd.concat([edges.iloc[:half][cols], fwd[cols], edges.iloc[half:][cols], rev[cols]], ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=edges.crs)
    for c in ("u", "v"):
        out[c] = out[c].astype(edges[c].dtype)
    return out, len(t)


def build_base(params: dict, folder=None) -> dict:
    """The network arrays of the plan, section 4.3, with no points. `folder` is not used (the build saves the base)."""
    f = _network_facts(params)
    half, n = f["half"], f["n"]
    u, v, length = f["u"], f["v"], f["length"]
    ttf = params["walk.trail_time_factor"]
    detour = params["walk.detour_factor"]
    vehicle_e, speed_e, major_e = class_arrays(f["highway"], params)
    grade_e = edge_grade(f["elevation"][u], f["elevation"][v], length, params)
    walk_kmh_e = tobler(grade_e, params)
    w_e = length / 1000.0 / walk_kmh_e * ttf
    hi_e = np.where(vehicle_e, length / 1000.0 / np.where(vehicle_e, speed_e, 1.0), w_e)

    limit = LONG_LINK_RULES[params["walk.long_link_rule"]]
    keep = np.ones(len(f["link_a"]), dtype=bool) if limit is None else (f["link_m"] <= limit) | f["link_needed"]
    la, lb = f["link_a"][keep], f["link_b"][keep]
    lm = f["link_m"][keep] * detour
    ja, jb, jm = f["join_a"], f["join_b"], f["join_m"] * detour
    elev = f["elevation"]
    jgrade = edge_grade(elev[ja], elev[jb], jm, params)
    lu, lv = np.concatenate([la, lb, ja, jb]), np.concatenate([lb, la, jb, ja])
    l_length = np.concatenate([lm, lm, jm, jm])
    l_kmh = np.concatenate([np.full(2 * len(la), params["walk.link_kmh"]), tobler(jgrade, params), tobler(-jgrade, params)])
    n_link = len(lu)
    w_l = l_length / 1000.0 / l_kmh * ttf
    zl = np.zeros(n_link, dtype=bool)
    b = {
        "param_hash": params_hash(params), "n": n, "half": half, "n_link": n_link, "n_join": len(ja),
        "n_piece_link": len(la), "n_piece_link_removed": int((~keep).sum()), "n_poly": int(len(f["poly_rows"])),
        "n_added_edges": int(f.get("n_added_edges", 0)),
        "u": np.concatenate([u, lu]).astype("int32"), "v": np.concatenate([v, lv]).astype("int32"),
        "length_m": np.concatenate([length, l_length]),
        "hi": np.concatenate([hi_e, w_l]),               # intact hours, with the trail time factor, with no near factor
        "w": np.concatenate([w_e, w_l]),                 # walking hours (Tobler x trail time factor; a link: its own hours)
        "walk_kmh": np.concatenate([walk_kmh_e, l_kmh]),
        "vehicle": np.concatenate([vehicle_e, zl]),
        "near": np.concatenate([f["near"], f["near"], zl]),
        "crossed": np.concatenate([f["crossed"], f["crossed"], zl]),
        "share": np.concatenate([f["share"], f["share"], np.zeros(n_link)]),
        "kind": np.concatenate([np.zeros(2 * half, dtype="int8"), np.full(2 * len(la), 1, dtype="int8"),
                                np.full(2 * len(ja), 2, dtype="int8")]),      # 0 mapped edge, 1 piece link, 2 join
        "cross_edge": f["cross_edge"], "cross_poly": f["cross_poly"], "cross_logv": f["cross_logv"],
        "cross_major": major_e[f["cross_edge"]], "xy": f["xy"],
        "cross_m": f.get("cross_m", np.zeros(len(f["cross_edge"]))),
    }
    if params.get("road_damage.closure"):
        b.update(closure_base(params, f, vehicle_e))
    return b


def shake_grid(path) -> tuple:
    """One field of a ShakeMap grid file (USGS grid.xml): array (rows from north to south, columns from west to east),
    lon of the west column, lat of the north row, dx, dy, the event id. The field name is the key hazard_field."""
    import xml.etree.ElementTree as ET
    ns = {"s": "http://earthquake.usgs.gov/eqcenter/shakemap"}
    root = ET.parse(path).getroot()
    spec = root.find("s:grid_specification", ns).attrib
    names = [f.attrib["name"] for f in root.findall("s:grid_field", ns)]
    n_lon, n_lat = int(spec["nlon"]), int(spec["nlat"])
    data = np.array(root.find("s:grid_data", ns).text.split(), dtype="float64").reshape(n_lat, n_lon, len(names))
    dx = (float(spec["lon_max"]) - float(spec["lon_min"])) / (n_lon - 1)
    dy = (float(spec["lat_max"]) - float(spec["lat_min"])) / (n_lat - 1)
    return data, names, float(spec["lon_min"]), float(spec["lat_max"]), dx, dy, root.attrib.get("event_id", "")


def hazard_at(paths, field: str, lon, lat) -> np.ndarray:
    """The largest value of the field over the grid files at each point (the nearest grid cell; E31 rule 8, J10)."""
    out = np.full(len(lon), -np.inf)
    for path in paths:
        data, names, lon0, lat0, dx, dy, _ = shake_grid(path)
        if field not in names:
            raise SystemExit(f"STOP: the grid file {path} has no field {field}; fields: {', '.join(names)}")
        a = data[:, :, names.index(field)]
        col = np.clip(np.rint((np.asarray(lon) - lon0) / dx).astype(np.int64), 0, a.shape[1] - 1)
        row = np.clip(np.rint((lat0 - np.asarray(lat)) / dy).astype(np.int64), 0, a.shape[0] - 1)
        out = np.maximum(out, a[row, col])
    return out


def _place_nodes(params: dict, f: dict, place_ids: list, edge_mask: np.ndarray) -> tuple:
    """The nearest node of an edge in `edge_mask` (one direction) for each place of `place_ids`, and the metres."""
    import geopandas as gpd
    from scipy.spatial import cKDTree
    half = f["half"]
    nodes = np.unique(np.concatenate([f["u"][:half][edge_mask], f["v"][:half][edge_mask]]))
    by_id = {str(x["place_id"]): x for x in params["places"]}
    rows = [by_id[p] for p in place_ids]
    g = gpd.GeoSeries.from_xy([float(x["lon"]) for x in rows], [float(x["lat"]) for x in rows], crs=4326).to_crs(params["crs"])
    d, k = cKDTree(f["xy"][nodes]).query(np.column_stack([g.x.to_numpy(), g.y.to_numpy()]))
    return nodes[k].astype("int64"), d


def closure_base(params: dict, f: dict, vehicle_e: np.ndarray) -> dict:
    """The fixed arrays of the closure model of E31 (part of base.npz).

    - The bridges of rule 8: the edges of the flag file with a class mode of bridge_damage.modes. A bridge is one
      group of connected flagged edges. Its hazard value is the largest value of the hazard field at the middle of its
      edges (the larger of the grid files).
    - The vehicle bases of rule 5 and the crew bases of rule 3: the nearest node of a vehicle edge to each place.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    cl = params["road_damage.closure"]
    half = f["half"]
    veh = np.asarray(vehicle_e[:half], dtype=bool)
    t = pd.read_csv(cl["bridge_flags_file"])
    for col in ("edge", "u", "v"):
        if col not in t.columns:
            raise SystemExit(f"STOP: the bridge flag file {cl['bridge_flags_file']} has no column {col}")
    e = t["edge"].to_numpy(dtype="int64")
    if len(e) and (e.min() < 0 or e.max() >= half):
        raise SystemExit("STOP: a row of the bridge flag file is outside the edge table (one direction)")
    if "node_id" in f:
        ok = (f["node_id"][f["u"][e]] == t["u"].to_numpy()) & (f["node_id"][f["v"][e]] == t["v"].to_numpy())
        if not ok.all():
            raise SystemExit(f"STOP: {int((~ok).sum())} rows of the bridge flag file have other end nodes than the edge file")
    mode = np.where(veh, "drive", "walk")
    be = np.unique(e[np.isin(mode[e], cl["bridge_modes"])])
    if len(be):
        bu, bv = f["u"][be], f["v"][be]
        g = csr_matrix((np.ones(len(be)), (bu, bv)), shape=(f["n"], f["n"]))
        _, lab = connected_components(g, directed=False)
        obj = pd.factorize(lab[bu])[0].astype("int64")
        ll = f["mid_lonlat"][be]
        hz = hazard_at(cl["hazard_grids"], cl["hazard_field"], ll[:, 0], ll[:, 1])
        obj_hz = pd.Series(hz).groupby(obj).max().to_numpy()
    else:
        obj, obj_hz = np.zeros(0, dtype="int64"), np.zeros(0)
    vb, vb_m = _place_nodes(params, f, cl["vehicle_bases"], veh)
    cb, cb_m = _place_nodes(params, f, [c["place"] for c in cl["crew_bases"]], veh)
    return {"bridge_edge": be.astype("int64"), "bridge_obj": obj, "bridge_hazard": obj_hz, "n_bridge": int(len(obj_hz)),
            "vehicle_base_node": vb, "vehicle_base_snap_m": vb_m, "crew_base_node": cb, "crew_base_snap_m": cb_m,
            "crew_start_day": np.array([c["start_day"] for c in cl["crew_bases"]], dtype="float64")}


def save_base(base: dict, folder) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "base.npz.tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, **{k: np.asarray(v) for k, v in base.items()})
    os.replace(tmp, folder / "base.npz")
    return folder / "base.npz"


def load_base(folder, params: dict | None = None) -> dict:
    """The base of base.npz. With `params` the function stops if the base belongs to other parameters."""
    with np.load(Path(folder) / "base.npz", allow_pickle=False) as z:
        b = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    if params is not None and b["param_hash"] != params_hash(params):
        raise SystemExit(f"STOP: {folder}/base.npz belongs to other parameters. Delete it and build again")
    return b


# =====================================================================================================
# S3. The points
# =====================================================================================================

def _roles(text: str) -> set:
    return {x.strip() for x in str(text).split(";") if x.strip()}


def build_points(params: dict, base: dict) -> pd.DataFrame:
    """The points of a table: the units, then the own points of the places (group rule, appendix B of the step 1 plan).

    It adds the snap of the state with no damage to `base` (point_node, point_snap_m, point_access_hours, point_xy).
    """
    import geopandas as gpd
    crs = params["crs"]
    uid, gid = params["units.id"], params["units.group"]
    units = gpd.read_file(params["units.file"], columns=[uid, gid, params["units.group_name"]]).to_crs(crs)
    pt = units.geometry.representative_point()
    unit_rows = pd.DataFrame({"point_id": units[uid].astype(str).to_numpy(), "name": units[uid].astype(str).to_numpy(),
                              "is_unit": True, "is_team_start": False, "is_landing_place": False, "is_fuel_place": False,
                              "is_reference_place": False, "in_main_world": True, "x": pt.x.to_numpy(), "y": pt.y.to_numpy(),
                              "unit": units[uid].to_numpy(), "group": units[gid].to_numpy()})
    places = pd.DataFrame(params["places"])
    if places["place_id"].duplicated().any():
        raise SystemExit(f"STOP: the place {places.loc[places['place_id'].duplicated(), 'place_id'].iloc[0]} occurs two times")
    roles = places["roles"].map(_roles)
    main = places["in_main_world"].str.lower().isin(["true", "1", "yes"])
    own = places["point"].str.lower() == "own"
    # Group rule: team start, landing rows of the main world, landing rows outside the main world, each other row.
    grp = np.where(roles.map(lambda r: "team_start" in r), 0,
                   np.where(roles.map(lambda r: "landing" in r) & main, 1, np.where(roles.map(lambda r: "landing" in r), 2, 3)))
    order = places.assign(_g=grp, _i=np.arange(len(places)))[own.to_numpy()].sort_values(["_g", "_i"])
    if (~own).any():
        log(f"{int((~own).sum())} places use the point of their unit; they get no own point")
    gxy = gpd.GeoSeries.from_xy(order["lon"].astype(float), order["lat"].astype(float), crs=4326).to_crs(crs)
    r = roles.loc[order.index]
    place_rows = pd.DataFrame({"point_id": order["place_id"].to_numpy(), "name": order["name"].to_numpy(), "is_unit": False,
                               "is_team_start": r.map(lambda s: "team_start" in s).to_numpy(),
                               "is_landing_place": r.map(lambda s: "landing" in s).to_numpy(),
                               "is_fuel_place": r.map(lambda s: "fuel" in s).to_numpy(),
                               "is_reference_place": r.map(lambda s: "reference" in s).to_numpy(),
                               "in_main_world": main.loc[order.index].to_numpy(), "x": gxy.x.to_numpy(), "y": gxy.y.to_numpy()})
    j = gpd.sjoin(gpd.GeoDataFrame(geometry=gxy.values, crs=crs), units[[uid, gid, "geometry"]], predicate="within", how="left")
    j = j[~j.index.duplicated()]
    place_rows["unit"] = j[uid].to_numpy()
    place_rows["group"] = j[gid].to_numpy()
    pts = pd.concat([unit_rows, place_rows], ignore_index=True)
    pts.insert(0, "point", np.arange(len(pts)))
    pts["unit"] = pd.array(pts["unit"], dtype="Int64")
    pts["group"] = pd.array(pts["group"], dtype="Int64")
    ll = gpd.GeoSeries.from_xy(pts["x"], pts["y"], crs=crs).to_crs(4326)
    pts["lon"], pts["lat"] = ll.x.to_numpy(), ll.y.to_numpy()
    xy = pts[["x", "y"]].to_numpy(dtype="float64")
    node, dist = snap(base, xy)
    pts["node"] = node
    pts["snap_m"] = dist
    pts["access_hours"] = access_hours(dist, params)
    base["point_xy"] = xy
    base["point_node"] = node.astype("int64")
    base["point_snap_m"] = dist
    base["point_access_hours"] = pts["access_hours"].to_numpy()
    cols = ["point", "point_id", "name", "is_unit", "is_team_start", "is_landing_place", "is_fuel_place",
            "is_reference_place", "in_main_world", "lon", "lat", "x", "y", "unit", "group", "node", "snap_m", "access_hours"]
    return pts[cols]


def snap(base: dict, xy: np.ndarray, open_edge=None) -> tuple:
    """Nearest node that has an open edge, for each point (plan, section 3.4, items 2 and 5). Returns node, metres."""
    from scipy.spatial import cKDTree
    used = np.zeros(int(base["n"]), dtype=bool)
    used[base["u"] if open_edge is None else base["u"][open_edge]] = True
    nodes = np.nonzero(used)[0]
    dist, k = cKDTree(base["xy"][nodes]).query(np.asarray(xy, dtype="float64"))
    return nodes[k], dist


def access_hours(dist_m, params: dict) -> np.ndarray:
    """Hours of the walk from a point to its node: straight distance x detour factor at the access speed x trail time factor."""
    return (np.asarray(dist_m) / 1000.0 * params["walk.detour_factor"] / params["walk.access_kmh"]
            * params["walk.trail_time_factor"])


# =====================================================================================================
# S4 and S5. The road state, the edge hours and the table
# =====================================================================================================

@dataclass
class Closures:
    """The closures of one road state (entry E31). Each edge mask has one value for each mapped edge in one direction."""
    all_closed: np.ndarray | None = None          # closed for each person: the edge leaves the graph (rules 7 and 8)
    vehicle_closed: np.ndarray | None = None      # a deposit that is not open at the campaign start (rule 4)
    cleared: np.ndarray | None = None             # a deposit that is open at the campaign start: the state cleared_state
    no_vehicle: np.ndarray | None = None          # a vehicle edge with no open road path to a vehicle base (rule 5)
    trail_closed: np.ndarray | None = None        # the part of all_closed from rule 7 (trail crossings)
    deposit: np.ndarray | None = None             # each deposit of the event date (rule 2)
    open_day: np.ndarray | None = None            # the day on which a deposit opens (infinity: never), 0 for no deposit
    lost_bridge: np.ndarray | None = None         # one value for each bridge: closed for all (rule 8)
    damaged_bridge: np.ndarray | None = None      # one value for each bridge: damaged (rule 8)
    gate_start_hour: float = 0.0                  # each closure holds from this hour for the full campaign (rule 10)

    def empty(self) -> bool:
        return not any(m is not None and m.any() for m in (self.all_closed, self.vehicle_closed, self.cleared, self.no_vehicle))


@dataclass
class RoadState:
    damage: np.ndarray                            # int8, one value for each mapped edge in one direction: 0 to 4
    closures: Closures = field(default_factory=Closures)
    label: str = ""


def no_damage(base: dict, params: dict | None = None) -> RoadState:
    """The state with no damage. With the closure model of E31 in `params`, rule 5 also applies with no damage: a
    vehicle edge with no road path to a vehicle base has no vehicle. With no `params`: no closure (a diagnostic)."""
    return RoadState(np.zeros(int(base["half"]), dtype="int8"), base_closures(base, params), "no damage")


def base_closures(base: dict, params: dict | None, removed=None) -> Closures:
    """E31 rule 5 alone: the vehicle edges with no open road path to a vehicle base when no vehicle passes the edges
    of `removed` (none if None). No closure model in `params`: no closure."""
    if not params or not params.get("road_damage.closure"):
        return Closures()
    half = int(base["half"])
    rem = np.zeros(half, dtype=bool) if removed is None else np.asarray(removed, dtype=bool)
    veh = base["vehicle"][:half]
    return Closures(no_vehicle=veh & ~rem & ~vehicle_home(base, rem), vehicle_closed=veh & rem,
                    gate_start_hour=params["road_damage.closure"]["gate_start_hour"])


def as_state(state) -> RoadState:
    return state if isinstance(state, RoadState) else RoadState(np.asarray(state, dtype="int8"))


def crossing_chances(base: dict, params: dict) -> np.ndarray:
    """The chance of the states limited or more, serious or more and destroyed for each crossing (3, crossings)."""
    knots = np.asarray(params["road_damage.log_volume"])
    curves = params["road_damage.curves"]
    p = np.zeros((3, len(base["cross_edge"])))
    for kind, rows in (("major", base["cross_major"]), ("local", ~base["cross_major"])):
        if rows.any():
            p[:, rows] = np.stack([np.interp(base["cross_logv"][rows], knots, c) for c in np.asarray(curves[kind])])
    return p


def crossing_numbers(rng, base: dict, params: dict) -> np.ndarray:
    """The random number of each crossing: one number for each landslide (E31 rule 1), or one for each crossing."""
    if params["road_damage.draw"] == "landslide":
        return rng.random(int(base["n_poly"]))[base["cross_poly"]]     # each crossing of one polygon reads the same number
    return rng.random(len(base["cross_edge"]))


def sample_states(rng, base: dict, params: dict, closure_rng=None) -> RoadState:
    """One random road state (plan, section 3.3) with the closures of E31 (closure_rng: the stream [seed, set, k, 1])."""
    half = int(base["half"])
    u = crossing_numbers(rng, base, params)
    p = crossing_chances(base, params)
    s = (u[np.newaxis] < p).sum(axis=0).astype("int8")
    s[(s == 3) & (base["cross_logv"] >= np.log10(params["road_damage.extreme_volume_m3"]))] = 4
    state = np.zeros(half, dtype="int8")
    np.maximum.at(state, base["cross_edge"], s)                  # the worst crossing of an edge decides
    veh = base["vehicle"][:half]
    # The two extreme switches act separately (review finding 5): one for the walking edges, one for the roads.
    if not params["road_damage.extreme_blocks_trails"]:
        state[(state == 4) & ~veh] = 3
    if not params["road_damage.extreme_blocks_roads"]:
        state[(state == 4) & veh] = 3
    # An extreme state (a switch, off in the main world) is closed for all too, also for rule 5.
    return RoadState(state, sample_closures(closure_rng, base, params, s, u, p, state == 4))


# =====================================================================================================
# =====================================================================================================

def sample_closures(rng, base: dict, params: dict, s_cross=None, u_cross=None, p_cross=None, extra_closed=None) -> Closures:
    """The closures of one road state (E31). No closure model in the world: no closure.

    `s_cross`, `u_cross` and `p_cross` are the state, the random number and the chances of each crossing of the damage
    draw (rule 1: the same number of the polygon also decides rule 7). `rng` is the separate stream of the bridges
    (seed [seed, set, k, 1]), so the damage draw does not change. A missing stream stops the build (review finding 10).
    """
    if not params.get("road_damage.closure"):
        return Closures()
    if rng is None:
        raise SystemExit("STOP: the world has the closure model of E31, and sample_states got no closure_rng "
                         "(give the stream numpy.random.default_rng([seed, set, k, 1]))")
    u_bridge = rng.random(int(base["n_bridge"]))
    return closures_from_numbers(base, params, s_cross, u_cross, p_cross, u_bridge, extra_closed)


def bridge_chance(base: dict, cl: dict) -> np.ndarray:
    """Rule 8 (J10): the damage chance of each bridge = rate x ramp(hazard), ramp 0 at ramp_low and 1 at ramp_high."""
    ramp = np.clip((np.asarray(base["bridge_hazard"]) - cl["ramp_low"]) / (cl["ramp_high"] - cl["ramp_low"]), 0.0, 1.0)
    return np.minimum(cl["bridge_rate"] * ramp, 1.0)


def clearing_days(base: dict, work: np.ndarray, cl: dict) -> np.ndarray:
    """Rule 3: the day on which the crews reach each node: the lowest sum of work days on a vehicle path from a crew
    base, plus the start day of the base. Crews have no count limit and no travel time. Parallel edges: the lowest work."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    half, n = int(base["half"]), int(base["n"])
    e = np.nonzero(base["vehicle"][:half])[0]
    w = work[e] + 1.0e-9                                           # a zero weight is not an edge in a sparse matrix
    a = np.concatenate([base["u"][e], base["v"][e]]).astype("int64")
    z = np.concatenate([base["v"][e], base["u"][e]]).astype("int64")
    ww = np.concatenate([w, w])
    key = a * n + z
    order = np.lexsort((ww, key))                                  # the lowest work of parallel edges comes first
    first = np.unique(key[order], return_index=True)[1]
    sel = order[first]
    g = csr_matrix((ww[sel], (a[sel], z[sel])), shape=(n, n))
    d = dijkstra(g, directed=True, indices=np.asarray(base["crew_base_node"], dtype="int64"))
    d = np.atleast_2d(d) + np.asarray(base["crew_start_day"], dtype="float64")[:, np.newaxis]
    return d.min(axis=0)


def vehicle_home(base: dict, removed: np.ndarray) -> np.ndarray:
    """Rule 5: the vehicle edges (one direction) that have an open road path to a vehicle base, when no vehicle passes
    the edges of `removed`."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    half, n = int(base["half"]), int(base["n"])
    keep = base["vehicle"][:half] & ~removed
    g = csr_matrix((np.ones(int(keep.sum())), (base["u"][:half][keep], base["v"][:half][keep])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    is_home = np.zeros(lab.max() + 1, dtype=bool)
    is_home[lab[np.asarray(base["vehicle_base_node"], dtype="int64")]] = True
    return keep & is_home[lab[base["u"][:half]]]


def closures_from_numbers(base: dict, params: dict, s_cross, u_cross, p_cross, u_bridge, extra_closed=None) -> Closures:
    """Rules 2 to 8 of E31 for one road state, from the numbers of the crossings and of the bridges.

    `extra_closed` (optional) is a mask of edges that are closed for all for another reason (the extreme state)."""
    cl = params["road_damage.closure"]
    half = int(base["half"])
    ce = base["cross_edge"]
    veh = base["vehicle"][:half]
    vc = veh[ce]
    s_cross = np.asarray(s_cross)
    # Rule 7: a trail crossing closes for all when the number of its polygon is below q x P(destroyed).
    t_c = ~vc & (np.asarray(u_cross) < cl["trail_closure_chance"] * p_cross[2])
    trail_closed = np.zeros(half, dtype=bool)
    trail_closed[ce[t_c]] = True
    # Rule 8: bridges. One number for each bridge: damaged below the chance, closed for all below chance x share.
    chance = bridge_chance(base, cl)
    damaged = u_bridge < chance
    lost = u_bridge < chance * cl["impassable_share"]
    all_closed = trail_closed.copy()
    all_closed[base["bridge_edge"][lost[base["bridge_obj"]]]] = True
    if extra_closed is not None:
        all_closed |= np.asarray(extra_closed, dtype=bool)
    # Rules 2 and 3: a road crossing with a deposit state holds a deposit. Work = setup + buried metres / rate
    # (a "serious" deposit: serious_share of the metres). A deposit opens after the work of each deposit on the path
    # from a crew base with the lowest sum of work, its own work included.
    dep_c = vc & np.isin(np.minimum(s_cross, 3), cl["deposit_codes"])
    metres = base["cross_m"] * np.where(s_cross >= 3, 1.0, cl["serious_share"])
    work_c = cl["setup_days"] + metres / cl["rate_m_per_day"]
    work = np.zeros(half)
    np.add.at(work, ce[dep_c], work_c[dep_c])
    deposit = np.zeros(half, dtype=bool)
    deposit[ce[dep_c]] = True
    if deposit.any():
        day = clearing_days(base, work, cl)
        u, v = base["u"][:half], base["v"][:half]
        open_day = np.where(deposit, np.minimum(day[u], day[v]) + work, 0.0)
    else:
        open_day = np.zeros(half)
    # Rule 4: a deposit that is not open at the campaign start closes the road for vehicles.
    vehicle_closed = deposit & (open_day > cl["campaign_day"])
    cleared = deposit & ~vehicle_closed
    # Rule 5: a vehicle edge has a vehicle only if an open road path joins it to a vehicle base.
    removed = vehicle_closed | all_closed
    no_vehicle = veh & ~removed & ~vehicle_home(base, removed)
    return Closures(all_closed=all_closed, vehicle_closed=vehicle_closed, cleared=cleared, no_vehicle=no_vehicle,
                    trail_closed=trail_closed, deposit=deposit, open_day=open_day, lost_bridge=lost,
                    damaged_bridge=damaged, gate_start_hour=cl["gate_start_hour"])


def apply_closures(h: np.ndarray, foot: np.ndarray, st: np.ndarray, state: RoadState, base: dict, params: dict) -> np.ndarray:
    """The effect of the closures on the hours of each directed edge (E31 rules 5, 6 and 7 to 9).

    A road with no vehicle (rule 5) or closed for a vehicle (rule 4): a team walks it. A damaged section keeps its foot
    hours with the factor of its state (rule 6, already in `h` for the states 2 and 3). An edge with the state 0 or 1
    gets the foot hours with the factor of its state (the factor crossed_none_factor on a crossed edge with no damage,
    the limited factor) if they are higher than the hours of `h`. An edge closed for all gets infinite hours (it leaves the graph).
    """
    c = state.closures
    if c is None or c.empty():
        return h
    n_link = int(base["n_link"])
    two = lambda m: np.concatenate([m, m, np.zeros(n_link, dtype=bool)])
    walked = np.zeros(int(base["half"]), dtype=bool)
    for m in (c.no_vehicle, c.vehicle_closed):
        if m is not None:
            walked |= m
    if walked.any():
        share = base["share"] if params["road_damage.damage_on_section"] else np.where(base["kind"] == 0, 1.0, 0.0)
        f = np.where(base["crossed"] & (st == 0), params["road_damage.crossed_none_factor"],
                     np.where(st == 1, params["road_damage.limited_factor"], 1.0))
        on = two(walked) & (st < 2)
        h = np.where(on, np.maximum(h, foot * (1.0 + (f - 1.0) * share)), h)
    if c.all_closed is not None and c.all_closed.any():
        h = np.where(two(c.all_closed), np.inf, h)
    return h


def components_without(base: dict, all_closed=None) -> np.ndarray:
    """The label of the connected part of each node in the network (edges and links) with no edge of `all_closed`."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    n, half, n_link = int(base["n"]), int(base["half"]), int(base["n_link"])
    keep = np.ones(len(base["u"]), dtype=bool)
    if all_closed is not None:
        keep &= ~np.concatenate([all_closed, all_closed, np.zeros(n_link, dtype=bool)])
    g = csr_matrix((np.ones(int(keep.sum())), (base["u"][keep], base["v"][keep])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def expected_infinite(base: dict, node: np.ndarray, all_closed=None) -> np.ndarray:
    """The entries that must be infinite: the two points are in two different parts of the network with no closed edge."""
    lab = components_without(base, all_closed)[np.asarray(node, dtype="int64")]
    return lab[:, np.newaxis] != lab[np.newaxis, :]


def ground_path_rows(pts: pd.DataFrame, role: str) -> np.ndarray:
    """The points from which a unit must have a ground path (E31 rule 9): the reference places or the team start."""
    col = "is_reference_place" if role == "reference" else "is_team_start"
    return np.nonzero(pts[col].to_numpy(dtype=bool))[0]


def fixed_landing_units(params: dict, base: dict, pts: pd.DataFrame) -> tuple:
    """J3: the units with no ground path from the rows of ground_path_from_role in one belief draw or more.

    The belief draws are road states of their own set (seed [seed, belief_seed_word, k], closure stream
    [seed, belief_seed_word, k, 1]). They are never a true state. Returns the unit points and the count of each draw.
    """
    cl = params["road_damage.closure"]
    units = np.nonzero(pts["is_unit"].to_numpy(dtype=bool))[0]
    ref = ground_path_rows(pts, cl["ground_path_from_role"])
    node = base["point_node"]
    cut = np.zeros(len(units), dtype=bool)
    counts = []
    for k in range(cl["belief_draws"]):
        seed = [params["road_damage.seed"], cl["belief_seed_word"], k]
        rs = sample_states(np.random.default_rng(seed), base, params, np.random.default_rng(seed + [CLOSURE_STREAM_WORD]))
        lab = components_without(base, rs.closures.all_closed)
        miss = ~np.isin(lab[node[units]], lab[node[ref]])
        cut |= miss
        counts.append(int(miss.sum()))
    return units[cut], counts


def add_fixed_landing(params: dict, base: dict, pts: pd.DataFrame) -> tuple:
    """J3: add one landing row at the point of each unit of fixed_landing_units. The row is a landing row of the main
    world. It comes after the other landing rows of the main world, in the sequence of the units. Its node and its
    access walk are those of its unit. Returns the new points and a record for fixed_landing.json."""
    rows, counts = fixed_landing_units(params, base, pts)
    rec = {"rule": "E31 J3: each unit with no ground path in one belief draw or more gets a landing row at its point",
           "belief_draws": int(params["road_damage.closure"]["belief_draws"]),
           "belief_seed_word": int(params["road_damage.closure"]["belief_seed_word"]),
           "units": pts.loc[rows, "point_id"].tolist(), "count": int(len(rows)),
           "units_with_no_ground_path_in_each_draw": counts}
    if not len(rows):
        return pts, rec
    new = pts.loc[rows].copy()
    new["point_id"] = ["j3_" + str(x) for x in new["point_id"]]
    new["name"] = ["landing at unit " + str(x) + " (E31 J3)" for x in pts.loc[rows, "point_id"]]
    new["is_unit"] = False
    new["is_team_start"] = False
    new["is_landing_place"] = True
    new["is_fuel_place"] = False
    new["is_reference_place"] = False
    new["in_main_world"] = True
    land_main = np.nonzero((pts["is_landing_place"] & pts["in_main_world"]).to_numpy(dtype=bool))[0]
    at = int(land_main.max()) + 1 if len(land_main) else int(np.nonzero(~pts["is_unit"].to_numpy(dtype=bool))[0][0]) + 1
    out = pd.concat([pts.iloc[:at], new, pts.iloc[at:]], ignore_index=True)
    out["point"] = np.arange(len(out))
    base["point_xy"] = out[["x", "y"]].to_numpy(dtype="float64")
    base["point_node"] = out["node"].to_numpy(dtype="int64")
    base["point_snap_m"] = out["snap_m"].to_numpy(dtype="float64")
    base["point_access_hours"] = out["access_hours"].to_numpy(dtype="float64")
    return out, rec


def observed_state(base: dict, params: dict) -> RoadState:
    """The observed state of 28 April 2015: state 3 on the stored edges, state 0 on each other edge (plan, section 3.5)."""
    rows = np.load(params["road_damage.observed_edges_file"])
    if len(rows) and (rows.min() < 0 or rows.max() >= int(base["half"])):
        raise SystemExit("STOP: an observed edge row is outside the edge table (one direction)")
    state = np.zeros(int(base["half"]), dtype="int8")
    state[rows] = 3
    # and a vehicle edge with no open road path to a vehicle base has no vehicle (a choice of this build).
    return RoadState(state, base_closures(base, params, state == 3), "observed")


def edge_hours(state, base: dict, params: dict) -> np.ndarray:
    """Hours of each directed edge and link in one road state (plan, section 3.2). Infinity = the edge is closed."""
    rs = as_state(state)
    n_link = int(base["n_link"])
    dmg = rs.damage
    c = rs.closures
    if c is not None and c.cleared is not None and c.cleared.any():
        cl = params.get("road_damage.closure") or {}
        dmg = dmg.copy()
        dmg[c.cleared] = cl.get("cleared_state", STATE_CODE["limited"])
    st = np.concatenate([dmg, dmg, np.zeros(n_link, dtype="int8")])
    share = base["share"] if params["road_damage.damage_on_section"] else np.where(base["kind"] == 0, 1.0, 0.0)
    on = lambda factor: 1.0 + (factor - 1.0) * share
    hi = base["hi"]
    near_f = params["road_damage.near_factor"]
    h = np.where(base["near"], hi * near_f, hi)                   # within near_m and not crossed: on the full edge
    h = np.where(base["crossed"] & (st == 0), hi * on(params["road_damage.crossed_none_factor"]), h)
    h = np.where(st == 1, hi * on(params["road_damage.limited_factor"]), h)
    foot = np.where(base["vehicle"], base["w"], hi)
    h = np.where(st == 2, foot * on(params["road_damage.serious_factor"]), h)
    h = np.where(st == 3, foot * on(params["road_damage.destroyed_factor"]), h)
    h = np.where(st >= 4, np.inf, h)
    return apply_closures(h, foot, st, rs, base, params)


_GRAPH: dict = {}


def graph(base: dict):
    """One igraph graph of all edges and links for each process and base."""
    import igraph
    key = (base["param_hash"], int(base["n"]), len(base["u"]))
    if _GRAPH.get("key") != key:
        _GRAPH["g"] = igraph.Graph(n=int(base["n"]), edges=np.column_stack([base["u"], base["v"]]).tolist(), directed=True)
        _GRAPH["key"] = key
    return _GRAPH["g"]


def state_graph(base: dict, h: np.ndarray) -> tuple:
    """The graph, the weight list and the snap of the points for the edge hours `h` of one state.

    A point keeps its node of the network with no damage in each state (E31 rule 9; step 3 plan, S3-6 item 3). Thus a
    point whose edges are all closed has no ground path. It does not move to another node.
    """
    import igraph
    keep = np.isfinite(h)
    node, access = base.get("point_node"), base.get("point_access_hours")
    if keep.all():
        return graph(base), h.tolist(), node, access, keep
    g = igraph.Graph(n=int(base["n"]), edges=np.column_stack([base["u"][keep], base["v"][keep]]).tolist(), directed=True)
    return g, h[keep].tolist(), node, access, keep


def cost_table(state, base: dict, params: dict) -> tuple:
    """The raw table of one road state (plan, section 3.4) and a dictionary of counts."""
    rs = as_state(state)
    t0 = time.perf_counter()
    h = edge_hours(rs, base, params)
    g, weights, node, access, keep = state_graph(base, h)
    distinct, inverse = np.unique(node, return_inverse=True)
    d = np.array(g.distances(source=distinct.tolist(), target=distinct.tolist(), weights=weights, mode="out"))
    t = d[np.ix_(inverse, inverse)] + access[:, np.newaxis] + access[np.newaxis, :]
    np.fill_diagonal(t, 0.0)
    nu = int(base.get("n_units", 0)) or len(node)
    ts = int(base.get("team_start", -1))
    fin = np.isfinite(t)
    c = rs.closures
    cnt = lambda m: int(m.sum()) if m is not None else 0
    half = int(base["half"])
    km = base["length_m"][:half] / 1000.0
    info = {"limited": int((rs.damage == 1).sum()), "serious": int((rs.damage == 2).sum()),
            "destroyed": int((rs.damage == 3).sum()), "closed": int((rs.damage == 4).sum()),
            "closed_for_all": cnt(c.all_closed), "closed_trail_crossings": cnt(c.trail_closed),
            "lost_bridges": cnt(c.lost_bridge), "damaged_bridges": cnt(c.damaged_bridge),
            "deposits": cnt(c.deposit), "deposits_open": cnt(c.cleared), "closed_for_vehicle": cnt(c.vehicle_closed),
            "km_with_no_vehicle": round(float(km[(c.no_vehicle if c.no_vehicle is not None else False)
                                                 | (c.vehicle_closed if c.vehicle_closed is not None else False)].sum()), 3)
            if not c.empty() else 0.0,
            "median_hours_between_units": float(np.median(t[:nu, :nu][fin[:nu, :nu]])),
            "largest_hours": float(t[fin].max()), "entries_not_finite": int((~fin).sum()),
            "points_with_no_ground_path_from_team_start": int((~fin[ts]).sum()) if ts >= 0 else -1,
            "seconds_table": round(time.perf_counter() - t0, 1)}
    ref = base.get("ground_path_points")
    if ref is not None and len(ref):
        units = np.arange(nu)
        nopath = ~fin[np.asarray(ref)][:, units].any(axis=0)
        land = base.get("landing_points", np.zeros(0, dtype="int64"))
        by_air = fin[np.asarray(land)][:, units].any(axis=0) if len(land) else np.zeros(nu, dtype=bool)
        info["units_with_no_ground_path"] = int(nopath.sum())
        info["units_with_no_access"] = int((nopath & ~by_air).sum())       # no ground path and no landing row in the piece
    return t.astype("float32"), info, {"node": node, "access_hours": access}


def path_hours(base: dict, h: np.ndarray, src_node: int, dst_node: int) -> tuple:
    """One explicit path: the sum of the hours on its edges, the route km and the driven km."""
    g, weights, _, _, keep = state_graph(base, h)
    rows = np.nonzero(keep)[0]
    p = g.get_shortest_paths(int(src_node), to=int(dst_node), weights=weights, mode="out", output="epath")[0]
    if not p and src_node != dst_node:
        return np.inf, np.nan, np.nan
    e = rows[np.asarray(p, dtype=int)] if len(p) else np.zeros(0, dtype=int)
    return float(h[e].sum()), float(base["length_m"][e].sum() / 1000.0), float(base["length_m"][e][base["vehicle"][e]].sum() / 1000.0)


# =====================================================================================================
# The table tests T10 to T13 and the physical lower limit (plan, section 6.2)
# =====================================================================================================

def check_form(t: np.ndarray, pts: pd.DataFrame, access=None, max_units=0, expected_inf=None) -> dict:
    """T10. The form of one raw table.

    `max_units` is the permitted count of units with no ground path from the team start, or 'closures' (E31). With
    'closures' the infinite entries must be exactly the entries of `expected_inf` (the two points are in two parts of
    the network that the closed edges of the state cut apart). Thus each infinite entry has a cause in the closures, and
    no entry across a cut is finite. The list of units with no ground path is printed in each case.
    """
    P = len(pts)
    acc = pts["access_hours"].to_numpy() if access is None else np.asarray(access)
    off = ~np.eye(P, dtype=bool)
    fin = np.isfinite(t)
    low = (acc[:, None] + acc[None, :]).astype("float32")
    below_access = int((fin & off & (t < low * np.float32(1 - 1e-6) - np.float32(1e-6))).sum())
    ts = int(np.nonzero(pts["is_team_start"].to_numpy())[0][0])
    units = np.nonzero(pts["is_unit"].to_numpy())[0]
    no_path = units[~(fin[ts, units] & fin[units, ts])]
    one_way = int((fin != fin.T).sum())
    r = {"shape": list(t.shape), "dtype": str(t.dtype), "nan": int(np.isnan(t).sum()), "negative": int((t < 0).sum()),
         "diagonal_not_0": int((np.diag(t) != 0).sum()), "entries_below_the_two_access_walks": below_access,
         "units_with_no_ground_path_from_team_start": int(len(no_path)),
         "list_units_with_no_ground_path": pts["point_id"].to_numpy()[no_path].tolist(),
         "pairs_finite_in_one_direction_only": one_way, "entries_not_finite": int((~fin).sum())}
    if max_units == "closures":
        if expected_inf is None:
            raise SystemExit("STOP: T10 with the rule 'closures' needs the expected infinite entries of the state")
        r["entries_infinite_with_no_closed_edge_as_cause"] = int((~fin & ~expected_inf).sum())
        r["entries_finite_across_a_closure_cut"] = int((fin & expected_inf).sum())
        count_ok = r["entries_infinite_with_no_closed_edge_as_cause"] == 0 and r["entries_finite_across_a_closure_cut"] == 0
    else:
        count_ok = len(no_path) <= int(max_units)
    r["passed"] = bool(tuple(t.shape) == (P, P) and t.dtype == np.float32 and r["nan"] == 0 and r["negative"] == 0
                       and r["diagonal_not_0"] == 0 and below_access == 0 and count_ok and one_way == 0)
    return r


def check_landing(t: np.ndarray, pts: pd.DataFrame, max_rows=0, expected_inf=None) -> dict:
    """T11. Each landing row has a ground path to each unit of its group (to each unit for a row with no unit).

    Reading with the closures of E31 (review finding 12): in a state with no closure each landing row of the main world
    must pass. With `max_rows` = 'closures' a landing row of the main world may have no ground path to a unit of its
    group only where the closed edges of the state cut the two apart (`expected_inf`). A landing row of J3 is by design
    in a part of the network that a belief draw cuts off, so the rule is necessary. The rows are listed in each case.
    """
    is_unit = pts["is_unit"].to_numpy()
    units = np.nonzero(is_unit)[0]
    group = pts["group"].to_numpy(dtype="float64", na_value=np.nan)
    unit_point = pd.Series(units, index=pts.loc[is_unit, "unit"].astype("int64").to_numpy())
    rows, bad_main, bad_unexplained, longest = [], [], [], 0.0
    for r_ in np.nonzero(pts["is_landing_place"].to_numpy())[0]:
        w = units if np.isnan(group[r_]) else units[group[units] == group[r_]]
        vals = np.concatenate([t[r_, w], t[w, r_]])
        ok = bool(np.isfinite(vals).all())
        u_ = pts.at[r_, "unit"]
        own = float(t[r_, unit_point[int(u_)]]) if not pd.isna(u_) else None
        lng = float(vals[np.isfinite(vals)].max()) if np.isfinite(vals).any() else np.inf
        explained = True
        if not ok and expected_inf is not None:
            inf_w = ~np.isfinite(vals)
            exp_w = np.concatenate([expected_inf[r_, w], expected_inf[w, r_]])
            explained = bool(np.array_equal(inf_w, exp_w))
        rows.append({"point": int(r_), "point_id": pts.at[r_, "point_id"], "in_main_world": bool(pts.at[r_, "in_main_world"]),
                     "all_finite": ok, "longest_hours": round(lng, 2), "hours_to_own_unit": None if own is None else round(own, 2),
                     "explained_by_closures": explained})
        if bool(pts.at[r_, "in_main_world"]):
            longest = max(longest, lng)
            if not ok:
                bad_main.append(pts.at[r_, "point_id"])
                if not explained:
                    bad_unexplained.append(pts.at[r_, "point_id"])
    if max_rows == "closures":
        if expected_inf is None:
            raise SystemExit("STOP: T11 with the rule 'closures' needs the expected infinite entries of the state")
        passed = not bad_unexplained
    else:
        passed = len(bad_main) <= int(max_rows)
    return {"landing_rows": len(rows), "main_world_rows_with_no_ground_path": bad_main,
            "main_world_rows_with_no_ground_path_not_explained_by_closures": bad_unexplained,
            "rows_outside_main_world_with_no_ground_path": [x["point_id"] for x in rows if not x["in_main_world"] and not x["all_finite"]],
            "longest_trip_hours": round(longest, 2), "rows": rows, "passed": bool(passed)}


def triangle_excess(t: np.ndarray) -> dict:
    """T12. The largest t[i, j] - t[i, k] - t[k, j] over all i, j, k, with the rule for infinity (plan, section 0, item 6)."""
    m = t.astype("float64")
    fin = np.isfinite(m)
    worst, broken = -np.inf, 0
    if fin.all():
        for k in range(len(m)):
            worst = max(worst, float((m - (m[:, k, None] + m[None, k, :])).max()))
    else:
        x = np.where(fin, m, np.nan)
        for k in range(len(m)):
            via = x[:, k, None] + x[None, k, :]                      # NaN if one of the two legs is infinite
            broken += int((~fin & np.isfinite(via)).sum())           # a path through k exists, and t[i, j] is infinite
            e = x - via
            if np.isfinite(e).any():
                worst = max(worst, float(np.nanmax(e)))
    return {"largest_excess_hours": worst, "pairs_infinite_with_a_finite_path_through_k": broken}


def check_minimum(t: np.ndarray, loaded: np.ndarray, sets: list) -> dict:
    """T13. No trip across the limit of an access set below the minimum, and no other entry changed."""
    r = {"sets": []}
    passed = True
    across_any = np.zeros(t.shape, dtype=bool)
    for mask, minimum in sets:
        cross = mask[:, None] != mask[None, :]
        across_any |= cross
        low = float(loaded[cross].min()) if cross.any() else np.inf
        r["sets"].append({"points_in_set": int(mask.sum()), "minimum": minimum, "pairs_across": int(cross.sum()),
                          "lowest_loaded_across": round(low, 3), "lowest_raw_across": round(float(t[cross].min()), 3),
                          "pairs_changed": int((cross & (loaded != t)).sum())})
        passed &= low >= minimum - 1e-6
    same = bool(np.array_equal(t[~across_any], loaded[~across_any]))
    r["inside_and_outside_pairs_equal_raw"] = same
    r["passed"] = bool(passed and same)
    return r


def check_lower_limit(t: np.ndarray, pts: pd.DataFrame, params: dict) -> dict:
    """No entry below 0.99 x straight km / the highest speed of the class table (plan, section 6.2)."""
    top = max(c["speed_kmh"] for c in params["class_table"] if c["mode"] == "drive")
    xy = pts[["x", "y"]].to_numpy()
    km = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]) / 1000.0
    off = ~np.eye(len(t), dtype=bool)
    n = int((t[off] < 0.99 * km[off] / top).sum())
    return {"pairs_below_the_limit": n, "highest_speed_kmh": top, "passed": n == 0}


# =====================================================================================================
# S6. The build
# =====================================================================================================

def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def table_name(params: dict, kind: str, number: int) -> str:
    return params["road_damage.file_pattern"].format(kind=kind, number=number)


def all_tasks(params: dict) -> list:
    return [(kind, k) for kind, n in params["road_damage.states"].items() for k in range(int(n))]


def road_state_of(task: tuple, base: dict, params: dict) -> RoadState:
    kind, k = task
    if kind == "obs":
        return observed_state(base, params)
    word = params["road_damage.seed_words"][kind]
    rng = np.random.default_rng([params["road_damage.seed"], word, k])
    closure_rng = np.random.default_rng([params["road_damage.seed"], word, k, CLOSURE_STREAM_WORD])
    rs = sample_states(rng, base, params, closure_rng)
    rs.label = f"{kind} {k}"
    return rs


_BASE_OF_FOLDER: dict = {}
_MASKS = ("all_closed", "vehicle_closed", "cleared", "no_vehicle", "trail_closed", "deposit")


def save_closures(path: Path, c: Closures, base: dict) -> None:
    """The closures of one table beside it (E31; read by verify, by step 4 and by step 10). Edge masks as bits."""
    half = int(base["half"])
    z = lambda m: np.zeros(half, dtype=bool) if m is None else np.asarray(m, dtype=bool)
    arrays = {m: np.packbits(z(getattr(c, m))) for m in _MASKS}
    nb = int(base.get("n_bridge", 0))
    arrays["lost_bridge"] = np.packbits(np.zeros(nb, dtype=bool) if c.lost_bridge is None else c.lost_bridge)
    arrays["damaged_bridge"] = np.packbits(np.zeros(nb, dtype=bool) if c.damaged_bridge is None else c.damaged_bridge)
    arrays["open_day"] = (np.zeros(half) if c.open_day is None else c.open_day).astype("float32")
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, half=half, n_bridge=nb, gate_start_hour=float(c.gate_start_hour), **arrays)
    os.replace(tmp, path)


def load_closures(path: Path) -> Closures:
    """The closures of one table from its file (see save_closures)."""
    with np.load(path) as z:
        half, nb = int(z["half"]), int(z["n_bridge"])
        kw = {m: np.unpackbits(z[m])[:half].astype(bool) for m in _MASKS}
        return Closures(**kw, open_day=z["open_day"].astype("float64"),
                        lost_bridge=np.unpackbits(z["lost_bridge"])[:nb].astype(bool),
                        damaged_bridge=np.unpackbits(z["damaged_bridge"])[:nb].astype(bool),
                        gate_start_hour=float(z["gate_start_hour"]))


def one(task: tuple, params: dict, folder: str, triangle: bool = True) -> dict:
    """Build one table and write it under a temporary name, then rename it."""
    folder = Path(folder)
    # The key holds the folder and the parameter hash of the base. A reused worker process (joblib) with other
    # parameters thus loads base.npz again, and load_base stops if the file belongs to other parameters.
    key = (str(folder), params_hash(params))
    if _BASE_OF_FOLDER.get("key") != key:
        _BASE_OF_FOLDER["base"] = load_base(folder, params)
        _BASE_OF_FOLDER["key"] = key
    b = _BASE_OF_FOLDER["base"]
    kind, k = task
    t0 = time.perf_counter()
    rs = road_state_of(task, b, params)
    t, info, snapinfo = cost_table(rs, b, params)
    name = table_name(params, kind, k)
    tmp = folder / (name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, t)
    os.replace(tmp, folder / name)
    if not rs.closures.empty():
        save_closures(folder / (Path(name).stem + "_closures.npz"), rs.closures, b)
    row = {"set": kind, "number": k, "file": name, **info}
    if triangle:
        tri = triangle_excess(t)
        row["triangle_excess_raw"] = tri["largest_excess_hours"]
        row["triangle_broken_pairs"] = tri["pairs_infinite_with_a_finite_path_through_k"]
    row["seconds"] = round(time.perf_counter() - t0, 1)
    return row


def _parse_only(text: str | None, params: dict) -> list:
    if not text:
        return all_tasks(params)
    out = []
    for item in text.split(","):
        kind, rng_ = item.split(":")
        a, _, b = rng_.partition("-")
        out += [(kind, k) for k in range(int(a), int(b or a) + 1)]
    return out


def prepare(params: dict, folder) -> tuple:
    """The base and the points of a folder: load them if they are valid, build them if not."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "base.npz").exists() and (folder / "points.parquet").exists():
        b = load_base(folder)
        if b["param_hash"] == params_hash(params):
            return b, pd.read_parquet(folder / "points.parquet")
        log("base.npz belongs to other parameters: build it again")
    t0 = time.perf_counter()
    b = build_base(params)
    pts = build_points(params, b)
    b["n_units"] = int(pts["is_unit"].sum())
    pts = finish_points(params, b, pts, folder)
    save_base(b, folder)
    pts.to_parquet(folder / "points.parquet", index=False)
    log(f"base and {len(pts)} points ready ({time.perf_counter() - t0:.0f} s)")
    return b, pts


def finish_points(params: dict, b: dict, pts: pd.DataFrame, folder=None) -> pd.DataFrame:
    """The landing rows of J3 (closure model only), then the point lists of the base: team start, the rows of the
    ground path rule (E31 rule 9) and the landing rows. With `folder` it writes fixed_landing.json."""
    cl = params.get("road_damage.closure")
    if cl:
        b["team_start"] = int(np.nonzero(pts["is_team_start"].to_numpy())[0][0])
        b["ground_path_points"] = ground_path_rows(pts, cl["ground_path_from_role"]).astype("int64")
        pts, rec = add_fixed_landing(params, b, pts)
        if folder is not None:
            (Path(folder) / "fixed_landing.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        log(f"J3: {rec['count']} units get a landing row ({rec['belief_draws']} belief draws)")
    b["team_start"] = int(np.nonzero(pts["is_team_start"].to_numpy())[0][0])
    role = cl["ground_path_from_role"] if cl else "reference"
    b["ground_path_points"] = ground_path_rows(pts, role).astype("int64")
    b["landing_points"] = np.nonzero((pts["is_landing_place"] & pts["in_main_world"]).to_numpy(dtype=bool))[0].astype("int64")
    return pts


STAMP = "build_params.json"          # the parameter hash of each table of the folder (written before the first table)


def check_folder(folder: Path, params: dict, h: str, rebuild: bool = False) -> None:
    """Make sure that each table of the folder belongs to the parameters with the hash `h`.

    The build skips a table that exists (to continue a stopped build). It may do so only if the stamp of the
    folder has the same hash. If a table exists and the stamp has another hash (or no stamp exists), the build
    stops. With `rebuild` it removes the old tables, their snap files, road_states.csv and manifest.json, and builds
    again. The function writes the stamp with the hash `h` before the first table is built.
    """
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / STAMP
    old_h = json.loads(stamp.read_text(encoding="utf-8")).get("params_hash_of_tables") if stamp.exists() else None
    names = sorted(set(table_name(params, *t) for t in all_tasks(params)))
    existing = [n for n in names if (folder / n).exists()]
    if existing and old_h != h:
        why = "has no stamp " + STAMP if old_h is None else f"belongs to other parameters (hash {old_h[:12]}, now {h[:12]})"
        if not rebuild:
            raise SystemExit(f"STOP: the folder {folder} holds {len(existing)} table(s), and the folder {why}. "
                             "Use an empty folder, or give --rebuild to remove the old tables and build them again")
        for n in existing:
            (folder / n).unlink()
            for extra in ("_snap.npz", "_closures.npz"):
                sn = folder / (Path(n).stem + extra)
                if sn.exists():
                    sn.unlink()
        for f in ("road_states.csv", "manifest.json"):
            if (folder / f).exists():
                (folder / f).unlink()
        log(f"--rebuild: removed {len(existing)} old table(s) of the folder ({why})")
    if old_h != h or not stamp.exists():
        tmp = folder / (STAMP + ".tmp")
        tmp.write_text(json.dumps({"params_hash_of_tables": h, "date": _dt.datetime.now().isoformat(timespec="seconds")},
                                  indent=1), encoding="utf-8")
        os.replace(tmp, stamp)


def build(world_file, jobs: int = 8, overrides: dict | None = None, only: str | None = None, root=None,
          search=(), seed=None, check_trip_states: int = 10, rebuild: bool = False) -> Path:
    """The parallel build (S6): base, points, tables, road_states.csv, manifest.json, check_trips.json."""
    import yaml
    from joblib import Parallel, delayed
    world = yaml.safe_load(Path(world_file).read_text(encoding="utf-8"))
    for key, value in (overrides or {}).items():
        set_key(world, key, value)
    params = table_params(world, root=root, seed=seed, search=search)
    folder = Path(params["road_damage.table_folder"])
    h = tables_hash(params)
    check_folder(folder, params, h, rebuild)
    base, pts = prepare(params, folder)
    tasks = [t for t in _parse_only(only, params) if not (folder / table_name(params, *t)).exists()]
    log(f"{len(tasks)} tables to build with {jobs} worker processes")
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=jobs)(delayed(one)(t, params, str(folder)) for t in tasks) if tasks else []
    log(f"tables done ({(time.perf_counter() - t0) / 60:.1f} min)")
    csv = folder / "road_states.csv"
    old = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    new = pd.DataFrame(rows)
    if len(new):
        new["params_hash"] = h
        keep_old = old[~old["file"].isin(new["file"])] if len(old) else old
        pd.concat([keep_old, new], ignore_index=True).sort_values(["set", "number"]).to_csv(csv, index=False)
    trips = check_trips(base, params, pts, folder, n_states=check_trip_states)
    (folder / "check_trips.json").write_text(json.dumps(trips, indent=1, default=float), encoding="utf-8")
    write_manifest(folder, params, world_file, overrides, h)
    return folder


def write_manifest(folder: Path, params: dict, world_file, overrides, h: str | None = None) -> dict:
    files = sorted(set(table_name(params, *t) for t in all_tasks(params)))
    tables = [{"name": n, "sha256": _sha256(folder / n), "label": "use only after its check" if n.startswith("obs") else "main world"}
              for n in files if (folder / n).exists()]
    m = {"format": FORMAT, "date": _dt.datetime.now().isoformat(timespec="seconds"),
         "world_file": str(world_file), "world_sha256": _sha256(world_file), "overrides": overrides or {},
         "params": {k: v for k, v in params.items() if k not in ("places", "class_table")},
         "params_hash_of_base": params_hash(params),
         "params_hash_of_tables": h or tables_hash(params),
         "keys_not_in_the_hash_of_tables": list(_NOT_IN_TABLES),
         "code_sha256": _sha256(Path(__file__)),
         "inputs_sha256": {"edges": file_sha(params["network.edges_file"]), "nodes": file_sha(params["network.nodes_file"]),
                           "added_edges": file_sha(params.get("network.added_edges_file")),
                           "hazard": file_sha(params["road_damage.hazard_file"]), "class_table": file_sha(params["class_table_file"]),
                           "places": file_sha(params["places_file"]), "curves": file_sha(params["road_damage.curves_file"]),
                           **({"bridge_flags": file_sha(params["road_damage.closure"]["bridge_flags_file"]),
                               "hazard_grids": [file_sha(x) for x in params["road_damage.closure"]["hazard_grids"]]}
                              if params.get("road_damage.closure") else {})},
         "access_minimum_in_file": False, "risk_in_clock": False, "route_weight": params["road_damage.route_weight"],
         "points": int(len(pd.read_parquet(folder / "points.parquet"))), "tables": tables,
         "tables_expected": len(files)}
    b = load_base(folder)
    m["counts"] = {k: int(b[k]) for k in ("n", "half", "n_link", "n_join", "n_piece_link", "n_piece_link_removed", "n_poly")}
    m["counts"]["added_edges"] = int(b.get("n_added_edges", 0))
    m["counts"]["crossings"] = int(len(b["cross_edge"]))
    if "n_bridge" in b:
        m["counts"]["bridges"] = int(b["n_bridge"])
        m["counts"]["bridge_edges"] = int(len(b["bridge_edge"]))
    fl = folder / "fixed_landing.json"
    if fl.exists():
        m["fixed_landing_J3"] = json.loads(fl.read_text(encoding="utf-8"))
    (folder / "manifest.json").write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")
    return m


# =====================================================================================================
# S7. The loader
# =====================================================================================================

def points(folder) -> pd.DataFrame:
    return pd.read_parquet(Path(folder) / "points.parquet")


def access_sets(pts: pd.DataFrame, access_rules: list) -> list:
    """One (mask, minimum) for each access rule: a point is in the set if its unit is in the unit list (area A12, rule 2)."""
    out = []
    unit = pts["unit"].to_numpy(dtype="float64", na_value=np.nan)
    for rule in access_rules:
        mask = np.isin(unit, np.asarray(rule["units"], dtype="float64"))
        if not mask.any():
            raise SystemExit(f"STOP: no point is in a unit of the access rule {rule.get('name', '')}")
        for other, _ in out:
            if (other & mask).any():
                raise SystemExit(f"STOP: two access sets share a point (rule {rule.get('name', '')})")
        out.append((mask, float(rule["min_ground_hours"])))
    return out


def apply_access(t: np.ndarray, sets: list) -> np.ndarray:
    """For a pair with exactly one end in a set: max(hours, minimum). Two sets in sequence give both minimums."""
    for mask, minimum in sets:
        i, o = np.nonzero(mask)[0], np.nonzero(~mask)[0]
        t[np.ix_(i, o)] = np.maximum(t[np.ix_(i, o)], minimum)
        t[np.ix_(o, i)] = np.maximum(t[np.ix_(o, i)], minimum)
    return t


def load_costs(folder, kind: str, ids, access_rules: list, dtype="float32",
               file_pattern: str = "{kind}_{number:03d}.npy") -> np.ndarray:
    """The tables (B, P, P) of a folder with the access rules applied. An empty rule list gives the raw tables."""
    folder = Path(folder)
    pts = points(folder)
    P = len(pts)
    sets = access_sets(pts, access_rules)
    ids = list(ids)
    out = np.empty((len(ids), P, P), dtype=dtype)
    for b, k in enumerate(ids):
        t = np.load(folder / file_pattern.format(kind=kind, number=int(k)))
        if t.shape != (P, P):
            raise SystemExit(f"STOP: {kind} {k} has the shape {t.shape}, and points.parquet has {P} points")
        out[b] = t
        apply_access(out[b], sets)
    return out


# =====================================================================================================
# S8. The check trips and verify
# =====================================================================================================

def _end(spec, pts: pd.DataFrame) -> dict:
    """A trip end: a point of the table (place id or unit id) or a [lon, lat] pair outside the table."""
    if isinstance(spec, (list, tuple)):
        return {"lonlat": [float(spec[0]), float(spec[1])]}
    hit = np.nonzero(pts["point_id"].astype(str).to_numpy() == str(spec))[0]
    if not len(hit):
        raise SystemExit(f"STOP: the check trip end {spec!r} is not a point of the table")
    return {"point": int(hit[0])}


def check_trips(base: dict, params: dict, pts: pd.DataFrame, folder=None, n_states: int = 10) -> list:
    """The printed check trips (plan, section 6.7). No pass limit (area A06).

    For each trip: the hours with no damage, with no damage and both factors near a landslide 1.0, the median and the range over the
    first `n_states` states of the set train, the route km and the driven km. A trip between two points of the table
    also reads each table of the folder that exists, as a cross check of the table.
    """
    import geopandas as gpd
    trips = [dict(t) for t in params["check_trips"]]
    ts_id = pts.loc[pts["is_team_start"], "point_id"].iloc[0]
    named = {(str(t["from"]), str(t["to"])) for t in trips}
    for pid in pts.loc[pts["is_reference_place"] & ~pts["is_team_start"], "point_id"]:
        if (str(ts_id), str(pid)) not in named:
            trips.append({"name": f"team start to {pid}", "from": ts_id, "to": pid, "reference": "no known time"})
    variants = [("no damage", no_damage(base, params), params),
                ("no damage, near_factor 1.0", no_damage(base, params), {**params, "road_damage.near_factor": 1.0,
                                                                         "road_damage.crossed_none_factor": 1.0})]
    kinds = [k for k in params["road_damage.states"] if k != "obs"]
    first = "train" if "train" in kinds else kinds[0]
    for k in range(min(n_states, int(params["road_damage.states"][first]))):
        variants.append((f"{first} {k}", road_state_of((first, k), base, params), params))
    ends = {}

    def end_of(spec):
        key = json.dumps(spec)
        if key not in ends:
            e = _end(spec, pts)
            if "lonlat" in e:
                g = gpd.GeoSeries.from_xy([e["lonlat"][0]], [e["lonlat"][1]], crs=4326).to_crs(params["crs"])
                e["xy"] = np.array([[g.x.iloc[0], g.y.iloc[0]]])
            ends[key] = e
        return ends[key]

    def node_access(e, keep):
        if "point" in e:
            return int(base["point_node"][e["point"]]), float(base["point_access_hours"][e["point"]])
        nd, dist = snap(base, e["xy"])
        return int(nd[0]), float(access_hours(dist, params)[0])

    out = []
    for trip in trips:
        a, z = end_of(trip["from"]), end_of(trip["to"])
        row = {"name": trip.get("name", ""), "from": trip["from"], "to": trip["to"], "reference": trip.get("reference", "")}
        values = {}
        for label, rs, prm in variants:
            h = edge_hours(rs, base, prm)
            g, weights, _, _, keep = state_graph(base, h)
            na, aa = node_access(a, keep)
            nz, az = node_access(z, keep)
            d = g.distances(source=[na], target=[nz], weights=weights, mode="out")[0][0]
            values[label] = float(d + aa + az)
            if label == "no damage":
                _, km, km_drive = path_hours(base, h, na, nz)
                row["route_km"], row["driven_km"] = round(km, 1), round(km_drive, 1)
        rnd = np.array([v for k, v in values.items() if not k.startswith("no damage")])
        row["hours_no_damage"] = round(values["no damage"], 2)
        row["hours_no_damage_near_factor_1"] = round(values["no damage, near_factor 1.0"], 2)
        if len(rnd):
            row[f"hours_{first}_states"] = len(rnd)
            row["states_with_no_ground_path"] = int((~np.isfinite(rnd)).sum())
            row["hours_median"] = round(float(np.median(rnd)), 2)
            row["hours_min"], row["hours_max"] = round(float(rnd.min()), 2), round(float(rnd.max()), 2)
        if folder is not None and "point" in a and "point" in z:
            table_vals = {}
            for k in range(int(params["road_damage.states"][first])):
                f = Path(folder) / table_name(params, first, k)
                if f.exists():
                    table_vals[f"{first} {k}"] = float(np.load(f, mmap_mode="r")[a["point"], z["point"]])
            if table_vals:
                diff = [0.0 if table_vals[k] == values[k] else abs(table_vals[k] - values[k]) for k in table_vals if k in values]
                row["tables_read"] = len(table_vals)
                row["largest_difference_to_tables_hours"] = round(max(diff), 6) if diff else None
        out.append(row)
    return out


def verify(folder, params: dict | None = None, world_file=None, write_report: bool = True) -> tuple:
    """All table tests on all files of a folder (T10 to T13, the lower limit, T16 parts). Returns (exit code, results)."""
    folder = Path(folder)
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    res = {"manifest": {}, "tables": [], "loader": {}}
    ok = True
    if world_file is not None and _sha256(world_file) != m["world_sha256"]:
        res["manifest"]["world_hash_equal"] = False
        ok = False
    for tb in m["tables"]:
        if _sha256(folder / tb["name"]) != tb["sha256"]:
            res["manifest"].setdefault("tables_with_a_different_hash", []).append(tb["name"])
            ok = False
    # The parameters of the tables (plan, section 6.4). With `params` (the world file and the --set changes of
    # this call), the hash must equal the hash of the manifest. Each table must have a row of road_states.csv
    # with the same hash.
    m_h = m.get("params_hash_of_tables")
    if m_h is None:
        res["manifest"]["params_hash_of_tables"] = "missing in manifest.json"
        ok = False
    elif params is not None:
        now = tables_hash(params)
        res["manifest"]["params_hash_equal"] = now == m_h
        if now != m_h:
            res["manifest"]["params_hash_now"], res["manifest"]["params_hash_of_manifest"] = now, m_h
            ok = False
    csv = folder / "road_states.csv"
    rs = pd.read_csv(csv) if csv.exists() else pd.DataFrame(columns=["file", "params_hash"])
    rs_h = dict(zip(rs["file"], rs["params_hash"])) if "params_hash" in rs.columns else {}
    other = [tb["name"] for tb in m["tables"] if rs_h.get(tb["name"]) != m_h]
    if other:
        res["manifest"]["tables_with_no_road_states_row_of_the_same_hash"] = other
        ok = False
    if params is None:
        params = {**m["params"]}
        params["class_table"] = read_class_table(params["class_table_file"])
    pts = points(folder)
    sets = access_sets(pts, params["access_rules"])
    base = load_base(folder)
    node = pts["node"].to_numpy(dtype="int64")
    for tb in m["tables"]:
        t = np.load(folder / tb["name"])
        sn = folder / (Path(tb["name"]).stem + "_snap.npz")
        acc = np.load(sn)["access_hours"] if sn.exists() else None
        cf = folder / (Path(tb["name"]).stem + "_closures.npz")
        closed = load_closures(cf).all_closed if cf.exists() else None
        exp = expected_infinite(base, node, closed)
        r = {"name": tb["name"], "label": tb["label"], "closure_file": cf.exists()}
        r["T10"] = check_form(t, pts, acc, params["road_damage.max_units_without_ground_path"], exp)
        r["T11"] = check_landing(t, pts, params["road_damage.max_landing_rows_without_ground_path"], exp)
        loaded = apply_access(t.copy(), sets)
        tri_raw, tri_loaded = triangle_excess(t), triangle_excess(loaded)
        r["T12"] = {"raw": tri_raw, "loaded": tri_loaded,
                    "passed": all(x["largest_excess_hours"] <= 1e-3 and x["pairs_infinite_with_a_finite_path_through_k"] == 0
                                  for x in (tri_raw, tri_loaded))}
        r["T13"] = check_minimum(t, loaded, sets)
        r["lower_limit"] = check_lower_limit(t, pts, params)
        r["passed"] = all(r[k]["passed"] for k in ("T10", "T11", "T12", "T13", "lower_limit"))
        ok &= r["passed"]
        res["tables"].append(r)
        log(f"verify {tb['name']}: {'PASS' if r['passed'] else 'FAIL'}")
    if m["tables"]:
        res["loader"] = loader_checks(folder, m, params)
        ok &= res["loader"]["passed"]
    res["passed"] = bool(ok)
    if write_report:
        write_build_report(folder, m, res)
    return (0 if ok else 1), res


def loader_checks(folder: Path, m: dict, params: dict) -> dict:
    """T16 on the first table of the folder: the empty rule list, the rule of the world, and a rule with 37.5 hours."""
    name = m["tables"][0]["name"]
    kind, num = Path(name).stem.rsplit("_", 1)
    raw = np.load(folder / name)
    r = {"table": name}
    empty = load_costs(folder, kind, [int(num)], [], file_pattern=params["road_damage.file_pattern"])
    r["empty_rules_equal_raw"] = bool(np.array_equal(empty[0], raw))
    pts = points(folder)
    res_ok = r["empty_rules_equal_raw"]
    for label, rules in (("world rule", params["access_rules"]),
                         ("37.5 hours", [{**a, "min_ground_hours": 37.5} for a in params["access_rules"]])):
        lo = load_costs(folder, kind, [int(num)], rules, file_pattern=params["road_damage.file_pattern"])
        c = check_minimum(raw, lo[0], access_sets(pts, rules))
        r[label] = {"passed": c["passed"], "dtype": str(lo.dtype), "shape": list(lo.shape), "sets": c["sets"]}
        res_ok &= c["passed"] and lo.dtype == np.float32 and lo.shape == (1, len(pts), len(pts))
    lo64 = load_costs(folder, kind, [int(num)], params["access_rules"], dtype="float64", file_pattern=params["road_damage.file_pattern"])
    r["float64_dtype"] = str(lo64.dtype)
    r["infinite_entries_stay_infinite"] = bool((np.isinf(lo64[0]) == np.isinf(raw)).all())
    res_ok &= lo64.dtype == np.float64 and r["infinite_entries_stay_infinite"]
    r["passed"] = bool(res_ok)
    return r


def write_build_report(folder: Path, m: dict, res: dict) -> None:
    L = [f"# Build report of the cost tables: {folder}", "",
         f"Date of the check: {_dt.datetime.now().isoformat(timespec='seconds')}. World file: `{m['world_file']}` "
         f"(sha256 {m['world_sha256'][:12]}). Code sha256 {m['code_sha256'][:12]}. Tables: {len(m['tables'])} of "
         f"{m['tables_expected']}. Result: {'PASS' if res['passed'] else 'FAIL'}.", "",
         "| Table | T10 form | T11 landing | T12 triangle (raw, loaded h) | T13 minimum | Lower limit |", "|---|---|---|---|---|---|"]
    pf = lambda x: "PASS" if x else "FAIL"
    for r in res["tables"]:
        L.append(f"| {r['name']} | {pf(r['T10']['passed'])} ({r['T10']['entries_not_finite']} not finite) | "
                 f"{pf(r['T11']['passed'])} (longest {r['T11']['longest_trip_hours']} h) | {pf(r['T12']['passed'])} "
                 f"({r['T12']['raw']['largest_excess_hours']:.2e}, {r['T12']['loaded']['largest_excess_hours']:.2e}) | "
                 f"{pf(r['T13']['passed'])} ({sum(s['pairs_changed'] for s in r['T13']['sets'])} pairs changed) | "
                 f"{pf(r['lower_limit']['passed'])} |")
    if res.get("loader"):
        L += ["", f"Loader (T16 on {res['loader']['table']}): {pf(res['loader']['passed'])}."]
    if res["manifest"]:
        L += ["", f"Manifest check: {json.dumps(res['manifest'])}"]
    ct = folder / "check_trips.json"
    if ct.exists():
        L += ["", "## Check trips (no pass limit, area A06)", "",
              "| Trip | Reference | No damage, near factor 1.0 | No damage | Random states: median (min to max) | Route km | Driven km |",
              "|---|---|---|---|---|---|---|"]
        for t in json.loads(ct.read_text(encoding="utf-8")):
            rnd = f"{t.get('hours_median', '')} ({t.get('hours_min', '')} to {t.get('hours_max', '')})" if "hours_median" in t else ""
            L.append(f"| {t['name']} | {t['reference']} | {t['hours_no_damage_near_factor_1']} | {t['hours_no_damage']} | "
                     f"{rnd} | {t.get('route_km', '')} | {t.get('driven_km', '')} |")
    (folder / "build_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (folder / "verify.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


# =====================================================================================================
# Command line
# =====================================================================================================

def _overrides(items) -> dict:
    import yaml
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build and verify the cost tables of a world (build step 3).")
    ap.add_argument("command", choices=["build", "verify"])
    ap.add_argument("--world", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", default=None, help="for example train:0-1,obs:0")
    ap.add_argument("--set", action="append", default=[], help="key=value: change one dotted key of the world file")
    ap.add_argument("--root", default=None)
    ap.add_argument("--search", action="append", default=[], help="a folder to search first for a relative path")
    ap.add_argument("--check-trip-states", type=int, default=10)
    ap.add_argument("--rebuild", action="store_true",
                    help="remove the tables of the folder that belong to other parameters, and build them again")
    a = ap.parse_args(argv)
    if a.command == "build":
        build(a.world, a.jobs, _overrides(a.set), a.only, a.root, a.search, check_trip_states=a.check_trip_states,
              rebuild=a.rebuild)
        return 0
    import yaml
    world = yaml.safe_load(Path(a.world).read_text(encoding="utf-8"))
    for key, value in _overrides(a.set).items():
        set_key(world, key, value)
    params = table_params(world, root=a.root, search=a.search)
    code, res = verify(params["road_damage.table_folder"], params, a.world)
    print(f"verify: {'PASS' if code == 0 else 'FAIL'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
