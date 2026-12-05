"""Loader for the world file (worlds/*.yaml)."""

import copy
import csv
import hashlib
import io
import json
import os
import re
import string
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORLD = "worlds/nepal_2015_base.yaml"
WORLD_FORMATS = ("gorkha-world/1", "gorkha-world/2")
METHOD_FORMAT = "gorkha-method/1"
ROLES = ("team_start", "aircraft_base", "landing", "fuel", "reference")
POINT_KINDS = ("unit", "own")
REGISTER_LABELS = ("before hour 0", "stand-in", "later data", "not verified", "truth", "simulated")
REGISTER_KINDS = ("map_input", "world_quantity")
PLACE_COLUMNS = ["place_id", "name", "region", "lon", "lat", "air_lon", "air_lat", "point", "roles", "source", "in_main_world"]
CLASS_COLUMNS = ["class", "mode", "speed_kmh", "risk", "damage_curve"]
CURVE_COLUMNS = ["curve", "state", "k0", "k1", "k2", "k3", "k4", "k5", "k6"]
CURVE_STATES = ("limited", "serious", "destroyed")
REGISTER_COLUMNS = ["name", "kind", "count", "state_date", "availability_date", "source", "label"]
MODES = {"drive": "vehicle", "walk": "walking"}          # the mode names of the class table and of the edge file


def stop(file, key: str, reason: str):
    """Stop the process with a message that names the file, the key and the reason."""
    raise SystemExit(f"STOP: world loader: file {file}: key {key}: {reason}")


# ----------------------------------------------------------------------------------------------------------------------
# The key table (appendix A of the plan). A leaf is (status, default, new in format 2).

N, O, C = "necessary", "optional", "conditional"


class Leaf:
    def __init__(self, status: str, default=None, new: bool = False):
        self.status, self.default, self.new = status, default, new


class Rows:
    """A list of mappings. Each mapping has the keys of `keys`."""

    def __init__(self, keys: dict, status: str = N, new: bool = False):
        self.keys, self.status, self.new = keys, status, new


def _n(*names):
    return {k: Leaf(N) for k in names}


SCHEMA = {
    **_n("format", "name", "note"),
    "area": _n("crs", "units_file", "unit_id", "group_id", "group_name", "region", "houses", "inputs_file",
               "input_prefixes", "point_columns", "input_groups_file", "input_register_file", "build_config"),
    "maps": _n("train", "validation", "truth"),
    "network": {**_n("edges_file", "nodes_file", "class_table", "region_margin_km"),
                "added_edges_file": Leaf(O, None, new=True)},
    "walk": {**_n("max_kmh", "slope_factor", "offset", "max_grade", "min_grade_length_m", "access_kmh", "link_kmh",
                  "detour_factor", "join_gap_m"),
             "risk": Leaf(C), "risk_steep": Leaf(C), "steep_grade": Leaf(C),
             "trail_time_factor": Leaf(O, 1.0, new=True),
             "long_link_rule": Leaf(O, "keep_all", new=True)},
    "road_damage": {**_n("folder", "file_pattern", "states", "split", "risk_in_clock"),
                    "route_weight": Leaf(O, None, new=True),
                    "max_units_without_ground_path": Leaf(O, 0, new=True),
                    "max_landing_rows_without_ground_path": Leaf(O, 0, new=True),
                    "closure": Leaf(O, None, new=True),
                    "generator": {**_n("hazard_file", "seed_words", "volume_a", "volume_g", "curves_file", "near_m",
                                       "near_factor", "limited_cost_factor", "serious_cost_factor",
                                       "destroyed_foot_factor", "extreme_volume_m3", "extreme_blocks_trails",
                                       "damage_on_section", "extreme_blocks_roads"),
                                  "draw": Leaf(O, "crossing", new=True),
                                  "crossed_none_factor": Leaf(O, None, new=True)},
                    "observed": {**_n("impassable_file", "match_m", "min_share"),
                                 "edges_file": Leaf(O, "data/processed/observed_blocked_edges.npy", new=True)}},
    "access_rules": Rows(_n("name", "units", "min_ground_hours", "source")),
    "places": {"file": Leaf(N), "landing_source": _n("file", "types"),
               "use_rows_outside_main_world": Leaf(O, False, new=True)},          # switch M3 (step 5, S5-13)
    "teams": {**_n("count", "start_sets", "main_start"), "persons": Leaf(C, None, new=True)},
    "clock": _n("budget_hours", "work_hours_per_day", "start_date"),
    "survey": _n("hours_per_house", "hours_per_root_area", "min_hours", "max_hours", "heavy_grades"),
    "aircraft": {"rows": Rows({**_n("name", "start_place", "speed_kmh"),
                               "team_fixed_hours": Leaf(C), "risk_factor": Leaf(C),
                               "start_hour": Leaf(C, 0.0, new=True), "tank_hours": Leaf(C, None, new=True),
                               "reserve_hours": Leaf(C, None, new=True), "seats": Leaf(C, None, new=True),
                               "ground_hours": Leaf(C, None, new=True)}),
                 "helicopter_hours": Leaf(N),
                 "refuel_hours": Leaf(C, None, new=True)},
    "standard_behaviours": {"min_saving_hours": Leaf(C),
                            "faster_flights_only": Leaf(O, False, new=True),
                            "equal_hours_tolerance": Leaf(O, 0.01, new=True),
                            "shared_flights": Leaf(O, True, new=True),            # step 5, S5-4
                            "second_landing_row": Leaf(O, False, new=True),       # step 5, S5-8 (result C5 of step 4)
                            "hold_at_booking": Leaf(O, False, new=True),
                            "deadline_slack_hours": Leaf(O, None, new=True)},     # result C4 of step 4 (A15 item e, step 12)
    "score": {**_n("under_factor", "report_factors", "community_share", "unknown_share", "unseen_mode",
                   "unseen_seen_share", "isolation_exponent", "isolation_floor_hours"),
              "no_ground_path_access_hours": Leaf(O, None, new=True)},
    "report": {"sets": Rows(_n("name", "groups")), "route_map_region": Leaf(N)},
    "machine": _n("memory_limit_gb", "batch_campaigns"),
    "check_trips": Rows(_n("name", "from", "to", "reference"), status=O, new=True),
}
OLD_RULE_KEYS = ("team_fixed_hours", "risk_factor")
NEW_RULE_KEYS = ("tank_hours", "reserve_hours", "seats", "ground_hours")       # start_hour has the default 0.0
WALK_RISK_KEYS = ("risk", "risk_steep", "steep_grade")


def _has_necessary(schema) -> bool:
    if isinstance(schema, Leaf):
        return schema.status == N
    if isinstance(schema, Rows):
        return schema.status == N
    return any(_has_necessary(v) for v in schema.values())


def _check_keys(node, schema, prefix: str, fmt: int, file) -> None:
    """Check 1 of the load check: a key is absent, or the file has a key that is not known."""
    if not isinstance(node, dict):
        stop(file, prefix or "(top)", f"a mapping is necessary here, the file has {type(node).__name__}")
    for key in node:
        if key not in schema:
            stop(file, f"{prefix}{key}", "the key is not known (appendix A of the plan of step 1 lists each key)")
    for key, sub in schema.items():
        name = f"{prefix}{key}"
        present = key in node
        if present and getattr(sub, "new", False) and fmt == 1:
            stop(file, name, "the key is a key of format 2; this file has the format gorkha-world/1")
        if isinstance(sub, Leaf):
            if sub.status == N and not present:
                stop(file, name, "the key is absent")
        elif isinstance(sub, Rows):
            if not present:
                if sub.status == N:
                    stop(file, name, "the key is absent")
                continue
            if not isinstance(node[key], list):
                stop(file, name, "a list is necessary")
            for i, row in enumerate(node[key]):
                _check_keys(row, sub.keys, f"{name}[{i}].", fmt, file)
        else:
            if not present:
                if _has_necessary(sub):
                    stop(file, name, "the key is absent")
                continue
            _check_keys(node[key], sub, f"{name}.", fmt, file)


def _dotted(node, dotted: str):
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


def _schema_leaf(dotted: str):
    sub = SCHEMA
    for part in dotted.split("."):
        if not isinstance(sub, dict) or part not in sub:
            return None
        sub = sub[part]
    return sub


def _set_dotted(node: dict, dotted: str, value, file) -> None:
    if _schema_leaf(dotted) is None:
        stop(file, dotted, "an override names a key that is not known")
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            stop(file, dotted, "an override names a key inside a value that is not a mapping")
    node[parts[-1]] = value


def parse_set(text: str, name: str) -> dict:
    """Parse key=value,key=value (each value in YAML form) into a dictionary."""
    items = [p for p in (text or "").split(",") if p.strip()]
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"STOP: {name} is {text!r}; the form is key=value,key=value")
        key, value = item.split("=", 1)
        out[key.strip()] = yaml.safe_load(value)
    return out


def _number(text: str, file, key: str):
    """A number of a table: an int if the text is an integer, a float if not. Exact for each value of repr()."""
    t = text.strip()
    if re.fullmatch(r"[+-]?\d+", t):
        return int(t)
    try:
        return float(t)
    except ValueError:
        stop(file, key, f"the value {text!r} is not a number")


def _read_table(path: Path, columns: list, key: str) -> tuple:
    """Read a CSV table as text. The order and the names of the columns must be equal to `columns`."""
    if not path.exists():
        stop(path, key, "the table does not exist")
    text = path.read_text(encoding="utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or rows[0] != columns:
        stop(path, key, f"the columns must be {columns}, the file has {rows[0] if rows else []}")
    body = [r for r in rows[1:] if any(c.strip() for c in r)]
    for i, r in enumerate(body):
        if len(r) != len(columns):
            stop(path, key, f"row {i + 1} has {len(r)} values, the table has {len(columns)} columns")
    return [dict(zip(columns, r)) for r in body], text


# ----------------------------------------------------------------------------------------------------------------------
# The world


class WorldSpec:
    """One world: the parsed file after the overrides, the four tables and the hash. Frozen after the load."""

    def __init__(self, path: Path, raw: dict):
        object.__setattr__(self, "_frozen", False)
        self.path, self.raw = path, raw
        self.fmt = int(str(raw.get("format", "")).rsplit("/", 1)[-1]) if str(raw.get("format", "")) in WORLD_FORMATS else 0
        self.places = self.classes = self.register = self.units = None
        self.curves = {}
        self.n_inputs = None
        self.hash = ""
        self.table_texts = {}
        self.attached = False

    def __setattr__(self, key, value):
        if self._frozen and key != "attached":
            raise AttributeError(f"WorldSpec is frozen after the load; use world.set_value() for {key}")
        object.__setattr__(self, key, value)

    def file(self, key: str) -> Path:
        """The path of a file key. A relative path is relative to the project root."""
        return ROOT / str(self.get(key))

    def get(self, dotted: str):
        """The value of a dotted key, or the default of appendix A if the file does not have the key."""
        try:
            return _dotted(self.raw, dotted)
        except KeyError:
            pass
        if dotted == "road_damage.route_weight":
            return "risk_weighted" if self.get("road_damage.risk_in_clock") else "hours"
        leaf = _schema_leaf(dotted)
        if isinstance(leaf, Leaf) and leaf.status in (O, C):
            return leaf.default
        if isinstance(leaf, Rows) and leaf.status == O:
            return []
        raise KeyError(f"the world {self.path} has no key {dotted}")

    def aircraft_rule(self, row: dict) -> str:
        return "old" if all(k in row for k in OLD_RULE_KEYS) else "new"


def _canonical(raw: dict) -> bytes:
    return json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")


def _load_places(spec: WorldSpec):
    import pandas as pd
    path = spec.file("places.file")
    rows, text = _read_table(path, PLACE_COLUMNS, "places.file")
    out = []
    for i, r in enumerate(rows):
        key = f"places.file row {i + 1} ({r['place_id']})"
        if not r["place_id"].strip() or " " in r["place_id"]:
            stop(path, key, "a place_id is necessary, with no blank")
        roles = [x.strip() for x in r["roles"].split(";") if x.strip()]
        if not roles:
            stop(path, key, "the place has no role")
        for role in roles:
            if role not in ROLES:
                stop(path, key, f"the role {role!r} is not in the list {list(ROLES)}")
        if r["point"] not in POINT_KINDS:
            stop(path, key, f"the column point must be one of {list(POINT_KINDS)}")
        if r["in_main_world"] not in ("true", "false"):
            stop(path, key, "the column in_main_world must be true or false")
        if (r["air_lon"].strip() == "") != (r["air_lat"].strip() == ""):
            stop(path, key, "air_lon and air_lat must both have a value or both be empty")
        air = r["air_lon"].strip() != ""
        out.append({"place_id": r["place_id"], "name": r["name"], "region": r["region"],
                    "lon": float(_number(r["lon"], path, key)), "lat": float(_number(r["lat"], path, key)),
                    "air_lon": float(_number(r["air_lon"], path, key)) if air else float("nan"),
                    "air_lat": float(_number(r["air_lat"], path, key)) if air else float("nan"),
                    "point": r["point"], "roles": roles, "source": r["source"], "in_main_world": r["in_main_world"] == "true"})
    df = pd.DataFrame(out, columns=PLACE_COLUMNS)
    df["roles"] = pd.Series([r["roles"] for r in out], dtype=object)
    for col in ("place_id", "name"):
        dup = df[col][df[col].duplicated()].tolist()
        if dup:
            stop(path, f"places.file column {col}", f"a place name occurs two times: {dup[:5]}")
    return df, text


def _load_classes(spec: WorldSpec):
    import pandas as pd
    path = spec.file("network.class_table")
    rows, text = _read_table(path, CLASS_COLUMNS, "network.class_table")
    out = []
    for i, r in enumerate(rows):
        key = f"network.class_table row {i + 1} ({r['class']})"
        if r["mode"] not in MODES:
            stop(path, key, f"the mode must be one of {list(MODES)}")
        if r["mode"] == "drive":
            speed = _number(r["speed_kmh"], path, key)
            if not speed > 0:
                stop(path, key, "a drive class needs a speed above 0")
            risk = _number(r["risk"], path, key)
        else:
            if r["speed_kmh"].strip():
                stop(path, key, "a walk class has no speed (the walking speed comes from the block walk)")
            speed = None
            risk = r["risk"].strip()
            if risk != "walk":
                risk = _number(risk, path, key)
        if r["damage_curve"] not in spec.curves.get("curves", {}):
            stop(path, key, f"the damage curve {r['damage_curve']!r} is not in the curve table")
        out.append({"class": r["class"], "mode": r["mode"], "speed_kmh": speed, "risk": risk, "damage_curve": r["damage_curve"]})
    df = pd.DataFrame(out, columns=CLASS_COLUMNS, dtype=object)       # object: an int stays an int
    if df["class"].duplicated().any():
        stop(path, "network.class_table", f"a class occurs two times: {df['class'][df['class'].duplicated()].tolist()}")
    return df, text


def _load_curves(spec: WorldSpec):
    import numpy as np
    path = spec.file("road_damage.generator.curves_file")
    rows, text = _read_table(path, CURVE_COLUMNS, "road_damage.generator.curves_file")
    if not rows or rows[0]["curve"] != "log10_volume":
        stop(path, "road_damage.generator.curves_file", "the first row must have curve = log10_volume")
    knots = CURVE_COLUMNS[2:]
    log_volume = np.array([float(_number(rows[0][k], path, "log10_volume")) for k in knots])
    if not (np.diff(log_volume) > 0).all():
        stop(path, "road_damage.generator.curves_file", "the log volumes must increase")
    found = {}
    for r in rows[1:]:
        key = f"road_damage.generator.curves_file row {r['curve']}, {r['state']}"
        if r["state"] not in CURVE_STATES:
            stop(path, key, f"the state must be one of {list(CURVE_STATES)}")
        if (r["curve"], r["state"]) in found:
            stop(path, key, "the row occurs two times")
        found[(r["curve"], r["state"])] = [float(_number(r[k], path, key)) for k in knots]
    curves = {}
    for name in dict.fromkeys(c for c, _ in found):
        if any((name, s) not in found for s in CURVE_STATES):
            stop(path, f"road_damage.generator.curves_file curve {name}", f"each curve needs the 3 states {list(CURVE_STATES)}")
        curves[name] = np.array([found[(name, s)] for s in CURVE_STATES])
    return {"log_volume": log_volume, "curves": curves}, text


def _load_register(spec: WorldSpec):
    import pandas as pd
    path = spec.file("area.input_register_file")
    rows, text = _read_table(path, REGISTER_COLUMNS, "area.input_register_file")
    out = []
    for i, r in enumerate(rows):
        key = f"area.input_register_file row {i + 1} ({r['name']})"
        if r["kind"] not in REGISTER_KINDS:
            stop(path, key, f"the kind must be one of {list(REGISTER_KINDS)}")
        if r["label"] not in REGISTER_LABELS:
            stop(path, key, f"the label must be one of {list(REGISTER_LABELS)}")
        count = _number(r["count"], path, key) if r["count"].strip() else None
        if r["kind"] == "map_input" and not isinstance(count, int):
            stop(path, key, "a map input row needs an integer count")
        out.append({**r, "count": count})
    df = pd.DataFrame(out, columns=REGISTER_COLUMNS, dtype=object)
    if df["name"].duplicated().any():
        stop(path, "area.input_register_file", f"a row name occurs two times: {df['name'][df['name'].duplicated()].tolist()}")
    return df, text


def _read_units(spec: WorldSpec):
    """The unit table: the id, group, group name, region and house columns and the area of each unit (m2).

    None if the units file does not exist (for example in the data build before the file exists)."""
    path = spec.file("area.units_file")
    if not path.exists():
        return None
    import geopandas as gpd
    cols = [spec.get(f"area.{k}") for k in ("unit_id", "group_id", "group_name", "region", "houses")]
    g = gpd.read_file(path, columns=cols)
    missing = [c for c in cols if c not in g.columns]
    if missing:
        stop(path, "area", f"the units file has no column {missing}")
    g["area_m2"] = g.geometry.area.to_numpy()
    return g.drop(columns="geometry")


def _n_inputs(spec: WorldSpec):
    path = spec.file("area.inputs_file")
    if not path.exists():
        return None
    import pyarrow.parquet as pq
    prefixes = tuple(spec.get("area.input_prefixes"))
    return sum(1 for c in pq.read_schema(path).names if c.startswith(prefixes))


def _build(path: Path, raw: dict, check: bool = True, network: bool = False) -> WorldSpec:
    if not isinstance(raw, dict):
        stop(path, "(top)", "the file is not a YAML mapping")
    fmt = str(raw.get("format", ""))
    if fmt not in WORLD_FORMATS:
        stop(path, "format", f"the format must be one of {list(WORLD_FORMATS)}, the file has {fmt!r}")
    spec = WorldSpec(path, raw)
    _check_keys(raw, SCHEMA, "", spec.fmt, path)
    spec.curves, t_curves = _load_curves(spec)
    spec.places, t_places = _load_places(spec)
    spec.classes, t_classes = _load_classes(spec)
    spec.register, t_register = _load_register(spec)
    spec.table_texts = {"places": t_places, "classes": t_classes, "curves": t_curves, "register": t_register}
    spec.n_inputs = _n_inputs(spec)
    spec.units = _read_units(spec)
    h = hashlib.sha256(_canonical(raw))
    for name in ("places", "classes", "curves", "register"):
        h.update(b"\0" + name.encode() + b"\0" + spec.table_texts[name].encode("utf-8"))
    spec.hash = h.hexdigest()
    if check:
        check_form(spec, network=network)
    object.__setattr__(spec, "_frozen", True)
    return spec


def load(path=None, overrides: dict = None, check: bool = True, network: bool = False) -> WorldSpec:
    """Load a world file. `overrides` maps dotted keys to values. The function does not change the active world."""
    p = Path(path) if path else Path(os.environ.get("GORKHA_WORLD", "").strip() or DEFAULT_WORLD)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        stop(p, "(file)", "the world file does not exist")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    for key, value in (overrides or {}).items():
        _set_dotted(raw, key, value, p)
    return _build(p, raw, check=check, network=network)


# ----------------------------------------------------------------------------------------------------------------------
# The load check (section 2.8 of the plan)


def _pattern_regex(pattern: str, kind: str):
    parts = []
    for literal, field, spec_, _conv in string.Formatter().parse(pattern):
        parts.append(re.escape(literal))
        if field == "kind":
            parts.append(re.escape(kind))
        elif field == "number":
            parts.append(r"\d+")
        elif field is not None:
            return None
    return re.compile("".join(parts) + r"\Z")


def check_form(spec: WorldSpec, network: bool = False) -> None:
    """The checks of section 2.8 that need no cost table. Each failure stops with the file, the key and the reason."""
    import numpy as np
    f = spec.path
    raw = spec.raw
    # 1. Keys.
    _check_keys(raw, SCHEMA, "", spec.fmt, f)
    # Conditions of appendix A.
    need_risk = bool(spec.get("road_damage.risk_in_clock")) or spec.get("road_damage.route_weight") == "risk_weighted"
    for k in WALK_RISK_KEYS:
        present = k in raw["walk"]
        if need_risk and not present:
            stop(f, f"walk.{k}", "the key is necessary when road_damage.risk_in_clock is true or route_weight is risk_weighted")
        if not need_risk and present:
            stop(f, f"walk.{k}", "the key must be absent when the risk factor is in no hour and in no route weight")
    if spec.get("road_damage.route_weight") not in ("risk_weighted", "hours"):
        stop(f, "road_damage.route_weight", "the value must be risk_weighted or hours")
    rows = raw["aircraft"]["rows"]
    rules = []
    for i, row in enumerate(rows):
        old = [k for k in OLD_RULE_KEYS if k in row]
        new = [k for k in NEW_RULE_KEYS + ("start_hour",) if k in row]
        if old and new:
            stop(f, f"aircraft.rows[{i}]", "a row has the keys of the old flight rule or of the new flight rule, not of the two rules")
        if old and len(old) != len(OLD_RULE_KEYS):
            stop(f, f"aircraft.rows[{i}]", f"the old flight rule needs the keys {list(OLD_RULE_KEYS)}")
        if not old and any(k not in row for k in NEW_RULE_KEYS):
            stop(f, f"aircraft.rows[{i}]", f"the new flight rule needs the keys {list(NEW_RULE_KEYS)}")
        rules.append("old" if old else "new")
    sb = raw.get("standard_behaviours") or {}
    if "old" in rules and "min_saving_hours" not in sb:
        stop(f, "standard_behaviours.min_saving_hours", "the key is necessary with the old flight rule")
    if "old" not in rules and "min_saving_hours" in sb:
        stop(f, "standard_behaviours.min_saving_hours", "the key must be absent with no row of the old flight rule")
    if "new" in rules and "refuel_hours" not in raw["aircraft"]:
        stop(f, "aircraft.refuel_hours", "the key is necessary with the new flight rule")
    if any("seats" in r for r in rows) and "persons" not in raw["teams"]:
        stop(f, "teams.persons", "the key is necessary when an aircraft row has the key seats")
    # 2. Places (the table form is checked at the read).
    pl = spec.places
    ids = set(pl["place_id"])
    roles_of = dict(zip(pl["place_id"], pl["roles"]))
    # 5. Teams.
    teams = raw["teams"]
    if not isinstance(teams["count"], int) or isinstance(teams["count"], bool) or teams["count"] < 1:
        stop(f, "teams.count", "the team count must be an integer of 1 or more")
    labels = []
    for i, s in enumerate(teams["start_sets"]):
        if not isinstance(s, dict) or set(s) != {"label", "places"} or not s["places"]:
            stop(f, f"teams.start_sets[{i}]", "a start set has the keys label and places (a list with 1 place or more)")
        for p in s["places"]:
            if p not in ids:
                stop(f, f"teams.start_sets[{i}].places", f"the start place {p!r} is not a place of {spec.file('places.file').name}")
        labels.append(s["label"])
    if len(set(labels)) != len(labels):
        stop(f, "teams.start_sets", "a label occurs two times")
    if teams["main_start"] not in labels:
        stop(f, "teams.main_start", f"the value {teams['main_start']!r} is not a label of teams.start_sets")
    # 6. Aircraft.
    for i, row in enumerate(rows):
        if row["start_place"] not in ids:
            stop(f, f"aircraft.rows[{i}].start_place", f"{row['start_place']!r} is not a place")
        if "landing" not in roles_of[row["start_place"]]:
            stop(f, f"aircraft.rows[{i}].start_place", f"the place {row['start_place']!r} has no role landing")
    # Road damage: the form of the states, the split and the seed words.
    rd = raw["road_damage"]
    states = rd["states"]
    if not isinstance(states, dict) or not all(isinstance(v, int) and v >= 0 for v in states.values()):
        stop(f, "road_damage.states", "a mapping from a kind to a count of 0 or more is necessary")
    split = rd["split"]
    if not isinstance(split, dict) or set(split) != {"training", "validation", "test"}:
        stop(f, "road_damage.split", "the keys must be training, validation and test")
    for name, part in split.items():
        if not isinstance(part, dict) or set(part) != {"kind", "first", "last"}:
            stop(f, f"road_damage.split.{name}", "the keys must be kind, first and last")
        if part["kind"] not in states or not 0 <= part["first"] <= part["last"] < states[part["kind"]]:
            stop(f, f"road_damage.split.{name}", f"the states {part['first']} to {part['last']} of the kind {part['kind']!r} do not exist")
    for kind in rd["generator"]["seed_words"]:
        if kind not in states:
            stop(f, "road_damage.generator.seed_words", f"the kind {kind!r} is not in road_damage.states")
    # 10. The register (form and the groups of the inputs).
    _check_register(spec)
    # Checks that need the unit table.
    u = spec.units
    groups_ok = None
    if u is not None:
        uid, gid = spec.get("area.unit_id"), spec.get("area.group_id")
        # 3. A unit has no group.
        empty = u[gid].isna() | (u[gid].astype(str).str.strip() == "")
        if empty.any():
            stop(spec.file("area.units_file"), "area.group_id", f"{int(empty.sum())} units have no group, first unit {u.loc[empty, uid].iloc[0]}")
        units = set(u[uid].tolist())
        groups_ok = set(u[gid].tolist())
        # 7. Access rules.
        seen = {}
        for i, rule in enumerate(raw["access_rules"]):
            for unit in rule["units"]:
                if unit not in units:
                    stop(f, f"access_rules[{i}].units", f"the unit {unit} is not in the unit table")
                if unit in seen and seen[unit] != i:
                    stop(f, f"access_rules[{i}].units", f"the unit {unit} is also in access_rules[{seen[unit]}]")
                seen[unit] = i
        # 8. Report groups.
        for i, s in enumerate(raw["report"]["sets"]):
            for g in s["groups"]:
                if g not in groups_ok:
                    stop(f, f"report.sets[{i}].groups", f"the group {g} is not in the unit table")
        # 11. The survey rates against the stored survey hours.
        stored = spec.file("area.units_file").parent / "survey_hours.npy"
        if stored.exists():
            hours = survey_hours(spec)
            ref = np.load(stored).astype("float32")
            bad = np.nonzero(hours.astype("float32") != ref)[0]
            if len(bad):
                stop(f, "survey.hours_per_house, survey.hours_per_root_area",
                     f"the two rates do not give {stored.name} in float32 for {len(bad)} units (first row {int(bad[0])})")
    # 4. The road classes of the edge file (only on request: the file is large).
    if network:
        check_edge_classes(spec)
    # 9. The scenario folder and its manifest.
    _check_scenarios(spec)


def survey_hours(spec: WorldSpec):
    """Survey hours of each unit from the two rates and the two limits (float64)."""
    import numpy as np
    u = spec.units
    if u is None:
        stop(spec.file("area.units_file"), "area.units_file", "the units file does not exist")
    s = spec.raw["survey"]
    n = u[spec.get("area.houses")].to_numpy().astype("float64")
    hours = s["hours_per_house"] * n + s["hours_per_root_area"] * np.sqrt(u["area_m2"].to_numpy())
    return np.clip(hours, s["min_hours"], s["max_hours"])


def check_edge_classes(spec: WorldSpec) -> None:
    """Check 4: each road class of the edge file has a row in the class table (reads the column highway only)."""
    path = spec.file("network.edges_file")
    if not path.exists():
        stop(path, "network.edges_file", "the edge file does not exist")
    import pyarrow.parquet as pq
    present = set(pq.read_table(path, columns=["highway"]).column("highway").to_pylist())
    missing = sorted(present - set(spec.classes["class"]))
    if missing:
        stop(spec.file("network.class_table"), "network.class_table", f"the classes {missing} of the edge file have no row")


def _check_register(spec: WorldSpec) -> None:
    reg = spec.register
    path = spec.file("area.input_register_file")
    groups_file = spec.file("area.input_groups_file")
    if not groups_file.exists():
        return
    import pandas as pd
    g = pd.read_csv(groups_file)
    counts = g.groupby("group", sort=False)["column"].size().to_dict()
    rows = reg[reg["kind"] == "map_input"]
    have = dict(zip(rows["name"], rows["count"]))
    for group, count in counts.items():
        if group not in have:
            stop(path, "area.input_register_file", f"the input group {group!r} of {groups_file.name} has no row")
        if have[group] != count:
            stop(path, "area.input_register_file", f"the row {group!r} has the count {have[group]}, the group has {count} inputs")
    for name in have:
        if name not in counts:
            stop(path, "area.input_register_file", f"the map input row {name!r} is not a group of {groups_file.name}")
    if spec.n_inputs is not None and sum(counts.values()) != spec.n_inputs:
        stop(path, "area.input_register_file", f"the groups have {sum(counts.values())} inputs, the inputs file has {spec.n_inputs}")


_NOTES = set()


def _note(text: str) -> None:
    if text not in _NOTES:
        _NOTES.add(text)
        print(f"world loader: {text}", file=sys.stderr, flush=True)


def _check_scenarios(spec: WorldSpec) -> None:
    rd = spec.raw["road_damage"]
    folder = spec.file("road_damage.folder")
    if not folder.exists():
        _note(f"the table folder {folder} does not exist: no check of the file counts")
        return
    names = [p.name for p in folder.iterdir()]
    for kind, count in rd["states"].items():
        rx = _pattern_regex(rd["file_pattern"], kind)
        if rx is None:
            stop(spec.path, "road_damage.file_pattern", "the pattern can have only the fields {kind} and {number}")
        found = sum(1 for n in names if rx.match(n))
        if found != count:
            stop(spec.path, f"road_damage.states.{kind}", f"the folder {folder} has {found} files of the kind {kind}, the world file says {count}")
        for k in range(count):
            if not (folder / rd["file_pattern"].format(kind=kind, number=k)).exists():
                stop(spec.path, f"road_damage.states.{kind}", f"the file {rd['file_pattern'].format(kind=kind, number=k)} is absent")
    manifest = folder / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        if "risk_in_clock" not in m or bool(m["risk_in_clock"]) != bool(rd["risk_in_clock"]):
            stop(spec.path, "road_damage.risk_in_clock",
                 f"the value {rd['risk_in_clock']} disagrees with the entry risk_in_clock = {m.get('risk_in_clock')} of {manifest}")
    else:
        _note(f"the table folder {folder} has no manifest.json: no check of road_damage.risk_in_clock")


# ----------------------------------------------------------------------------------------------------------------------
# The place arrays (section 2.3 and appendix B). attach() of change C4 puts them on the StudyArea.


def own_place_order(spec: WorldSpec) -> list:
    """The rows of the place table with point = own, in the sequence of their points after the units (section 2.3).

    Four groups: the team starts, the landing rows of the main world, the other landing rows, each other row. Inside
    a group the sequence is the sequence of the place table. The own point number j is the cost row n_units + j."""
    import numpy as np
    pl = spec.places
    has = lambda role: pl["roles"].map(lambda r: role in r).to_numpy()
    is_start, is_land = has("team_start"), has("landing")
    main = pl["in_main_world"].to_numpy()
    own = (pl["point"] == "own").to_numpy()
    group = np.where(is_start, 0, np.where(is_land & main, 1, np.where(is_land, 2, 3)))
    return [i for g in range(4) for i in range(len(pl)) if own[i] and group[i] == g]


def reference_units(spec: WorldSpec):
    """The rows of the place table with the role reference and point = unit (the headquarters of the old world)."""
    pl = spec.places
    return pl[(pl["point"] == "unit") & pl["roles"].map(lambda r: "reference" in r)]


def split_states(spec: WorldSpec, part: str) -> tuple:
    """The road states of one part of road_damage.split (training, validation or test): (kind, int64 array of numbers)."""
    import numpy as np
    s = spec.get(f"road_damage.split.{part}")
    return s["kind"], np.arange(s["first"], s["last"] + 1)


def table_path(spec: WorldSpec, kind: str, number) -> Path:
    """The file of one cost table: road_damage.folder / road_damage.file_pattern."""
    return spec.file("road_damage.folder") / spec.get("road_damage.file_pattern").format(kind=kind, number=number)


def attach(area) -> None:
    """Put the place arrays of the active world on a StudyArea (section 2.7 of the plan) and mark the world as in use.

    Attributes: world, place, places, landing, point_xy_km, base_slot, start_rows, access_sets, report_sets, n_units,
    n_points. After this call set_value() stops for each changed value, because the area uses the world."""
    spec = active()
    a = place_arrays(spec, area.wards, area.xy_km)
    a = points_file_arrays(spec, area.wards, a)
    area.world = spec
    for key in ("place", "places", "landing", "point_xy_km", "base_slot", "start_rows", "access_sets", "report_sets",
                "n_units", "n_points"):
        setattr(area, key, a[key])
    # with it). None for a world with no such file.
    area.point_ids = a.get("point_ids")
    spec.attached = True


def points_file_arrays(spec: WorldSpec, units_gdf, a: dict) -> dict:
    """Change S9 of build step 3: the point arrays of a table folder with the file points.parquet (src/cost_tables.py).

    With no such file in road_damage.folder the arrays `a` of place_arrays stay. With the file:
    - n_points is the row count of the file, and point_xy_km has one row for each point.
    - The access sets have masks of the size n_points: a point is in a set if its column `unit` is in the unit list
      of the rule (area A12, rule 2). Thus a landing row inside Chumanubri is inside the set.
    - A place with point = own and a row of the same id in the file gets the cost row of the file. A place with no
      such row keeps its cost row (the mixed world of the plan: the reference world with a new folder, where row
      n_units is the team start).
    - If each own place of the place table has a row in the file (the folder belongs to this place table), the
      landing rows of the main world in the file with no place row (the rows of E31 J3) are landing rows too.
    The function stops if the units of the file differ from the unit table in an id or in the sequence."""
    folder = spec.file("road_damage.folder")
    f = folder / "points.parquet"
    if not f.exists():
        return a
    import numpy as np
    import pandas as pd
    pts = pd.read_parquet(f)
    n, p = a["n_units"], len(pts)
    uid = units_gdf[spec.get("area.unit_id")].astype(str).to_numpy()
    is_unit = pts["is_unit"].to_numpy(dtype=bool)
    if int(is_unit.sum()) != n or not is_unit[:n].all() or not np.array_equal(pts["point_id"].astype(str).to_numpy()[:n], uid):
        stop(f, "road_damage.folder", "the units of points.parquet differ from the unit table in an id or in the sequence")
    place = a["place"].copy()
    pl = spec.places
    row_of = dict(zip(pts["point_id"].astype(str), pts["point"].astype("int64")))
    own = (pl["point"] == "own").to_numpy()
    cost_row = place["cost_row"].to_numpy().copy()
    found = np.zeros(len(pl), dtype=bool)
    for i, pid in enumerate(pl["place_id"].astype(str)):
        if own[i] and pid in row_of:
            cost_row[i] = row_of[pid]
            found[i] = True
            if bool(pts.at[row_of[pid], "is_team_start"]) != bool(place.at[i, "is_team_start"]):
                stop(f, f"places.file row {pid}", "the role team_start of the place table and of points.parquet differ")
    if (cost_row >= p).any():
        stop(f, "road_damage.folder", f"a place has a cost row of {int(cost_row.max())}, points.parquet has {p} points")
    place["cost_row"] = cost_row
    point_xy = pts[["x", "y"]].to_numpy(dtype="float64") / 1000.0
    for i in np.nonzero(own)[0]:
        point_xy[cost_row[i]] = [place.at[i, "x_km"], place.at[i, "y_km"]]
    is_land, main = place["is_landing"].to_numpy(), place["in_main_world"].to_numpy()
    landing = set(cost_row[is_land & main].tolist())
    if found[own].all():
        extra = pts["is_landing_place"].to_numpy(dtype=bool) & pts["in_main_world"].to_numpy(dtype=bool) & ~is_unit
        extra &= ~pts["point_id"].astype(str).isin(set(pl["place_id"].astype(str))).to_numpy()
        landing |= set(pts.loc[extra, "point"].astype("int64").tolist())
    landing = np.array(sorted(landing), dtype="int64")
    index = dict(zip(pl["place_id"], range(len(pl))))
    base_slot = [int(np.nonzero(landing == int(cost_row[index[row["start_place"]]]))[0][0]) for row in spec.raw["aircraft"]["rows"]]
    k = int(spec.raw["teams"]["count"])
    start_rows = {}
    for s_ in spec.raw["teams"]["start_sets"]:
        rows_ = [int(cost_row[index[q]]) for q in s_["places"]]
        start_rows[s_["label"]] = np.array([rows_[i % len(rows_)] for i in range(k)], dtype="int64")
    unit_col = pts["unit"].to_numpy(dtype="float64", na_value=np.nan)
    access_sets = []
    for rule in spec.raw["access_rules"]:
        mask = np.isin(unit_col, np.asarray(rule["units"], dtype="float64"))
        access_sets.append((mask, float(rule["min_ground_hours"])))
    out = dict(a)
    out.update({"place": place, "places": cost_row[place["is_reference"].to_numpy()].astype("int64"), "landing": landing,
                "point_xy_km": point_xy, "base_slot": base_slot, "start_rows": start_rows, "access_sets": access_sets,
                "n_points": p, "point_ids": pts["point_id"].astype(str).to_numpy()})   # point_ids: step 5 (the fleet)
    return out


def place_arrays(spec: WorldSpec, units_gdf, unit_xy_km) -> dict:
    """The place table and the point table of a world.

    `units_gdf`: the unit table with its geometry, in the sequence of the units. `unit_xy_km`: (N, 2) the unit points in km.
    Result: place (DataFrame of appendix B), places, landing, point_xy_km, base_slot, start_rows, access_sets,
    report_sets, n_units, n_points."""
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    pl = spec.places.copy()
    n = len(units_gdf)
    crs = units_gdf.crs
    ground = gpd.GeoDataFrame({"k": np.arange(len(pl))}, crs=4326,
                              geometry=gpd.points_from_xy(pl["lon"].to_numpy(), pl["lat"].to_numpy())).to_crs(crs)
    poly = units_gdf[["geometry"]].reset_index(drop=True)
    hit = gpd.sjoin(ground, poly, predicate="within", how="left")
    right = hit["index_right"]
    right = right[~right.index.duplicated(keep="first")].reindex(ground.index)
    unit_row = right.fillna(-1).astype(int).to_numpy()
    pl["unit_row"] = unit_row
    has = lambda role: pl["roles"].map(lambda r: role in r).to_numpy()
    is_start, is_land, is_ref, is_fuel, is_base = has("team_start"), has("landing"), has("reference"), has("fuel"), has("aircraft_base")
    main = pl["in_main_world"].to_numpy()
    own = (pl["point"] == "own").to_numpy()
    order = own_place_order(spec)
    cost_row = np.where(own, -1, unit_row).astype("int64")
    for j, i in enumerate(order):
        cost_row[i] = n + j
    bad = np.nonzero(~own & (unit_row < 0))[0]
    if len(bad):
        stop(spec.file("places.file"), f"places.file row {pl['place_id'].iloc[bad[0]]}", "a place with point = unit is in no unit")
    pl["cost_row"] = cost_row
    # The point of a place: its air point if it has one, its ground point if not (km, project coordinates).
    has_air = pl["air_lon"].notna().to_numpy()
    lon = np.where(has_air, pl["air_lon"].to_numpy(), pl["lon"].to_numpy())
    lat = np.where(has_air, pl["air_lat"].to_numpy(), pl["lat"].to_numpy())
    pts = gpd.GeoSeries.from_xy(lon, lat, crs=4326).to_crs(crs)
    pl["x_km"], pl["y_km"] = pts.x.to_numpy() / 1000.0, pts.y.to_numpy() / 1000.0
    point_xy = np.vstack([np.asarray(unit_xy_km, dtype="float64")] +
                         [[[pl["x_km"].iloc[i], pl["y_km"].iloc[i]]] for i in order]) if order else np.asarray(unit_xy_km, dtype="float64")
    places = cost_row[is_ref]
    landing = np.array(sorted(set(cost_row[is_land & main].tolist())), dtype="int64")
    index = dict(zip(pl["place_id"], range(len(pl))))
    base_slot = []
    for row in spec.raw["aircraft"]["rows"]:
        r = int(cost_row[index[row["start_place"]]])
        base_slot.append(int(np.nonzero(landing == r)[0][0]))
    k = int(spec.raw["teams"]["count"])
    start_rows = {}
    for s in spec.raw["teams"]["start_sets"]:
        rows_ = [int(cost_row[index[p]]) for p in s["places"]]
        start_rows[s["label"]] = np.array([rows_[i % len(rows_)] for i in range(k)], dtype="int64")
    uid = units_gdf[spec.get("area.unit_id")].to_numpy()
    gid = units_gdf[spec.get("area.group_id")].to_numpy()
    p = n + len(order)
    access_sets = []
    for rule in spec.raw["access_rules"]:
        mask = np.zeros(p, dtype=bool)
        mask[:n] = np.isin(uid, rule["units"])
        unit_of_place = pl["unit_row"].to_numpy()
        for i in order:                                       # an own point is in the set if its unit is in the set
            if unit_of_place[i] >= 0 and mask[unit_of_place[i]]:
                mask[cost_row[i]] = True
        access_sets.append((mask, float(rule["min_ground_hours"])))
    report_sets = {s["name"]: np.isin(gid, s["groups"]) for s in spec.raw["report"]["sets"]}
    place = pd.DataFrame({"place_id": pl["place_id"], "name": pl["name"], "cost_row": pl["cost_row"], "unit_row": pl["unit_row"],
                          "x_km": pl["x_km"], "y_km": pl["y_km"], "is_team_start": is_start, "is_landing": is_land,
                          "is_fuel": is_fuel, "is_base": is_base, "is_reference": is_ref, "in_main_world": main})
    return {"place": place, "places": places.astype("int64"), "landing": landing, "point_xy_km": point_xy, "base_slot": base_slot,
            "start_rows": start_rows, "access_sets": access_sets, "report_sets": report_sets, "n_units": n, "n_points": p}


# ----------------------------------------------------------------------------------------------------------------------
# The method files


METHOD_KEYS = {
    "learned_planner": ["format", "name", "kind", "learned_parts", "map_model", "network", "priors", "switches",
                        "input_scales", "training", "validation", "rules"],
    "fixed_plan": ["format", "name", "kind", "learned_parts", "plans", "map_model", "standard_behaviours"],
}
# of the planner (open point O3 of the step 7 plan). planner_inputs.yaml has no such key.
METHOD_OPTIONAL_KEYS = {"learned_planner": ["standard_behaviours"], "fixed_plan": []}
FROM_WORLD_SOURCE = {"charge_units": "groups"}
# The keys of the block map_model of a fixed plan method (the G-DIF map, src/gdif.py and src/kriging.py).
MAP_MODEL_KEYS = ("kind", "min_surveys_for_trend", "max_vif", "min_surveys_for_variogram", "max_neighbours", "cover_min",
                  "variogram_lags", "inputs_inside", "inputs_outside", "prior_file", "prior_maps_file")
FROM_WORLD = "from_world"
# The flat key names of the planner (the dictionary PL of src/planner.py) that differ from the method file.
FLAT_RENAME = {("training", "helicopter_hours_range"): "pool_range"}
FLAT_BLOCKS = ("network", "priors", "switches", "training", "validation", "rules")


class MethodSpec:
    """One method file."""

    def __init__(self, path: Path, raw: dict):
        self.path, self.raw = path, raw
        self.hash = hashlib.sha256(_canonical(raw)).hexdigest()

    def get(self, dotted: str):
        return _dotted(self.raw, dotted)

    def scales(self, world_values: dict = None) -> dict:
        """The block input_scales with the `from_world` values resolved from `world_values`."""
        out = {}
        for key, value in self.raw["input_scales"].items():
            if value == FROM_WORLD:
                name = FROM_WORLD_SOURCE.get(key, key)
                if not world_values or name not in world_values:
                    stop(self.path, f"input_scales.{key}", f"the value comes from the world ({name}), and the caller gave no value")
                out[key] = world_values[name]
            else:
                out[key] = value
        return out

    def flat(self) -> dict:
        """The old flat key names of the planner settings (src/planner.py, PL)."""
        if self.raw.get("kind") != "learned_planner":
            stop(self.path, "kind", "flat() is only for a learned planner")
        out = {}
        for block in FLAT_BLOCKS:
            for key, value in self.raw[block].items():
                out[FLAT_RENAME.get((block, key), key)] = copy.deepcopy(value)
        out["house_scale"] = self.raw["input_scales"]["house_scale"]
        # version 5 has neither, so its flat dictionary does not change (test T11 of step 1).
        if "transport" in (self.raw.get("learned_parts") or {}):
            out["transport"] = self.raw["learned_parts"]["transport"]
        for key, value in (self.raw.get("standard_behaviours") or {}).items():
            out[key] = copy.deepcopy(value)
        return out


def _check_method(path: Path, raw: dict) -> None:
    if not isinstance(raw, dict):
        stop(path, "(top)", "the file is not a YAML mapping")
    if raw.get("format") != METHOD_FORMAT:
        stop(path, "format", f"the format must be {METHOD_FORMAT}")
    kind = raw.get("kind")
    if kind not in METHOD_KEYS:
        stop(path, "kind", f"the kind must be one of {list(METHOD_KEYS)}")
    for key in raw:
        if key not in METHOD_KEYS[kind] and key not in METHOD_OPTIONAL_KEYS[kind]:
            stop(path, key, "the key is not known")
    for key in METHOD_KEYS[kind]:
        if key not in raw:
            stop(path, key, "the key is absent")
    if kind == "learned_planner":
        for key, value in raw["input_scales"].items():
            if value != FROM_WORLD and not isinstance(value, float):
                stop(path, f"input_scales.{key}", f"a scale must be a float or {FROM_WORLD!r}, the file has {value!r}")
        sb = raw.get("standard_behaviours")
        if sb is not None and (not isinstance(sb, dict) or set(sb) != {"min_saving_hours"}
                               or not isinstance(sb["min_saving_hours"], (int, float))):
            stop(path, "standard_behaviours", "the block of a learned planner has the one key min_saving_hours (a number)")
        transport = (raw.get("learned_parts") or {}).get("transport")
        if transport is not None and transport not in ("learned", "flight_or_ground", "standard"):
            stop(path, "learned_parts.transport", "the value must be learned, flight_or_ground or standard")
    if kind == "fixed_plan":
        sb = raw["standard_behaviours"]
        # min_saving_hours is necessary. max_hours_to_boarding (the booking limit of step 5, S5-7, result C1 of step 4)
        # is optional: no key gives no limit.
        if not isinstance(sb, dict) or "min_saving_hours" not in sb or not set(sb) <= {"min_saving_hours", "max_hours_to_boarding"}:
            stop(path, "standard_behaviours", "the block has the key min_saving_hours and the optional key max_hours_to_boarding")
        for key in sb:
            if not isinstance(sb[key], dict) or set(sb[key]) != set(raw["plans"]):
                stop(path, f"standard_behaviours.{key}", "the block needs one value for each plan of `plans`")
        for plan, value in (sb.get("max_hours_to_boarding") or {}).items():
            if value is not None and (not isinstance(value, (int, float)) or value < 0):
                stop(path, f"standard_behaviours.max_hours_to_boarding.{plan}", "the value is a number of 0 or more, or null (no limit)")
        mm = raw["map_model"]
        for key in MAP_MODEL_KEYS:
            if key not in mm:
                stop(path, f"map_model.{key}", "the key is absent")
        for key in mm:
            if key not in MAP_MODEL_KEYS:
                stop(path, f"map_model.{key}", "the key is not known")


def load_method(path) -> MethodSpec:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        stop(p, "(file)", "the method file does not exist")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    _check_method(p, raw)
    return MethodSpec(p, raw)


# ----------------------------------------------------------------------------------------------------------------------
# The active world of the process, the overrides and the legacy view

_ACTIVE = None
_METHODS = {}
_LEGACY = None
_SET = []                   # the keys that set_value() and set_method_value() changed in this process


def active() -> WorldSpec:
    """The world of this process: loaded at the first call from GORKHA_WORLD and GORKHA_WORLD_SET."""
    global _ACTIVE
    if _ACTIVE is None:
        _ACTIVE = load(overrides=parse_set(os.environ.get("GORKHA_WORLD_SET", ""), "GORKHA_WORLD_SET"))
    return _ACTIVE


def method(name: str) -> MethodSpec:
    """A method file: GORKHA_METHOD_<NAME> or methods/<name>.yaml."""
    if name not in _METHODS:
        env = os.environ.get(f"GORKHA_METHOD_{name.upper()}", "").strip()
        m = load_method(env or f"methods/{name}.yaml")
        if m.raw["name"] != name:
            stop(m.path, "name", f"the file has the name {m.raw['name']!r}, the caller asked for {name!r}")
        _METHODS[name] = m
    return _METHODS[name]


def set_value(dotted: str, value) -> None:
    """An override of the active world before the area is built. It changes `raw`, the hash and the legacy view."""
    global _ACTIVE, _LEGACY
    spec = active()
    try:
        same = _same(_dotted(spec.raw, dotted), value)
    except KeyError:
        same = False
    if same:                                   # the world has this value already: no change (also after attach)
        return
    if spec.attached:
        stop(spec.path, dotted, "set_value() after attach(): the area uses the world already; set the value before the first import")
    raw = copy.deepcopy(spec.raw)
    _set_dotted(raw, dotted, value, spec.path)
    _ACTIVE = _build(spec.path, raw)
    _LEGACY = None
    _SET.append(dotted)


def _same(a, b) -> bool:
    """Equal values of equal types (an int 200 and a float 200.0 are not the same value)."""
    return type(a) is type(b) and a == b


def set_method_value(name: str, dotted: str, value) -> None:
    """An override of a method file of this process. It changes `raw`, the hash and the legacy view."""
    global _LEGACY
    m = method(name)
    raw = copy.deepcopy(m.raw)
    parts = dotted.split(".")
    node = raw
    for part in parts[:-1]:
        node = node[part]
    if parts[-1] not in node:
        stop(m.path, dotted, "an override names a key that is not known")
    if _same(node[parts[-1]], value):
        return
    node[parts[-1]] = value
    _SET.append(f"{name}:{dotted}")
    _check_method(m.path, raw)
    _METHODS[name] = MethodSpec(m.path, raw)
    _LEGACY = None


# The old override keys of GORKHA_MULTI_OVERRIDES and --config-override (keys of the block multi_team).
OLD_KEY_MAP = {"unseen_mode": "score.unseen_mode", "unseen_seen_share": "score.unseen_seen_share",
               "isolation_exponent": "score.isolation_exponent", "isolation_floor_hours": "score.isolation_floor_hours",
               "community_share": "score.community_share", "unknown_share": "score.unknown_share",
               "budget_hours": "clock.budget_hours", "teams": "teams.count",
               "under_factor": "score.under_factor", "report_factors": "score.report_factors"}


def set_old_value(key: str, value) -> bool:
    """Apply one old override key. Result: True if the key has a place in the new files, False if not."""
    if key in OLD_KEY_MAP:
        set_value(OLD_KEY_MAP[key], value)
        return True
    if key == "tnp_checkpoint":
        processed = _base_config(active()).get("paths", {}).get("processed", "data/processed")
        set_method_value("planner_inputs", "map_model.checkpoint", f"{processed}/{value}")
        return True
    return False


def _base_config(spec: WorldSpec) -> dict:
    path = spec.file("area.build_config")
    if not path.exists():
        stop(spec.path, "area.build_config", f"the file {path} does not exist")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _put(cfg: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def legacy_items(spec: WorldSpec, planner: MethodSpec, fixed: MethodSpec, base: dict) -> dict:
    """Each key of the old config.yaml that has a new place, with its value from the new files (dotted key: value)."""
    raw = spec.raw
    walk, gen, rd = raw["walk"], raw["road_damage"]["generator"], raw["road_damage"]
    pl, cl = spec.places, spec.classes
    out = {}
    out["study_area.crs"] = raw["area"]["crs"]
    hq = pl[(pl["point"] == "unit") & pl["roles"].map(lambda r: "reference" in r) & (pl["region"] != "")]
    out["study_area.hq_towns"] = dict(zip(hq["region"], hq["name"]))
    out["study_area.hq_points"] = {r: [float(lon), float(lat)] for r, lon, lat in zip(hq["region"], hq["lon"], hq["lat"])}
    out["survey.severe_grades"] = list(raw["survey"]["heavy_grades"])
    out["campaign.survey_time.min_hours"] = raw["survey"]["min_hours"]
    out["campaign.survey_time.max_hours"] = raw["survey"]["max_hours"]
    out["network.region_margin_km"] = raw["network"]["region_margin_km"]
    out["network.max_grade"] = walk["max_grade"]
    drive = cl[cl["mode"] == "drive"]
    out["network.vehicle_speed_kmh"] = dict(zip(drive["class"], drive["speed_kmh"]))
    out["network.tobler"] = {"max_kmh": walk["max_kmh"], "slope_factor": walk["slope_factor"], "offset": walk["offset"]}
    out["network.risk.major_types"] = cl.loc[cl["damage_curve"] == "major", "class"].tolist()
    for name, curve in (("major_road", "major"), ("small_road", "local")):
        values = sorted(set(drive.loc[drive["damage_curve"] == curve, "risk"]))
        if len(values) != 1:
            stop(spec.file("network.class_table"), "network.class_table", f"the legacy key network.risk.{name} needs one risk for the drive classes with the curve {curve}, the table has {values}")
        out[f"network.risk.{name}"] = values[0]
    if all(k in walk for k in WALK_RISK_KEYS):
        out["network.risk.trail"] = walk["risk"]
        out["network.risk.trail_steep"] = walk["risk_steep"]
        out["network.risk.steep_grade"] = walk["steep_grade"]
    out["network.risk.landslide_near_m"] = gen["near_m"]
    out["network.risk.near_landslide_factor"] = gen["near_factor"]
    out["network.access_detour_factor"] = walk["detour_factor"]
    out["network.access_speed_kmh"] = walk["access_kmh"]
    out["road_states.n_train"] = rd["states"]["train"]
    out["road_states.n_test"] = rd["states"]["test"]
    for key in ("volume_a", "volume_g", "limited_cost_factor", "serious_cost_factor", "destroyed_foot_factor",
                "extreme_volume_m3", "extreme_blocks_trails", "damage_on_section", "extreme_blocks_roads"):
        out[f"road_states.{key}"] = gen[key]
    out["road_states.join_gap_m"] = walk["join_gap_m"]
    out["multi_team.teams"] = raw["teams"]["count"]
    out["multi_team.budget_hours"] = raw["clock"]["budget_hours"]
    for key in ("under_factor", "community_share", "unknown_share", "unseen_mode", "unseen_seen_share",
                "isolation_exponent", "isolation_floor_hours", "report_factors"):
        out[f"multi_team.{key}"] = copy.deepcopy(raw["score"][key])
    ck = Path(str(planner.get("map_model.checkpoint")))
    processed = Path(base.get("paths", {}).get("processed", "data/processed"))
    out["multi_team.tnp_checkpoint"] = ck.relative_to(processed).as_posix() if not ck.is_absolute() and ck.parts[:len(processed.parts)] == processed.parts else str(ROOT / ck)
    val = rd["split"]["validation"]
    if val["kind"] != "train" or val["last"] != rd["states"]["train"] - 1:
        stop(spec.path, "road_damage.split.validation", "the legacy view needs the validation states at the end of the train states")
    out["multi_team.policy.val_road_states"] = val["last"] - val["first"] + 1
    for key in ("min_surveys_for_trend", "max_vif", "min_surveys_for_variogram", "max_neighbours"):
        out[f"gdif.{key}"] = fixed.get(f"map_model.{key}")
    for key in ("impassable_file", "match_m", "min_share"):
        out[f"observed_roads.{key}"] = rd["observed"][key]
    rows = raw["aircraft"]["rows"]
    out["helicopter.pool_hours"] = raw["aircraft"]["helicopter_hours"]
    if len(rows) == 1 and spec.aircraft_rule(rows[0]) == "old":
        row = rows[0]
        out["helicopter.fixed_hours"] = row["team_fixed_hours"]
        out["helicopter.speed_kmh"] = row["speed_kmh"]
        out["helicopter.risk_factor"] = row["risk_factor"]
        out["helicopter.min_saving_hours"] = raw["standard_behaviours"]["min_saving_hours"]
        base_place = pl[pl["place_id"] == row["start_place"]].iloc[0]
        if base_place["air_lon"] == base_place["air_lon"]:            # not NaN
            out["helicopter.base_lon_lat"] = [float(base_place["air_lon"]), float(base_place["air_lat"])]
        else:
            out["helicopter.base_lon_lat"] = [float(base_place["lon"]), float(base_place["lat"])]
    out["helicopter.landing_types"] = list(raw["places"]["landing_source"]["types"])
    if spec.units is not None:
        uid, gname = spec.get("area.unit_id"), spec.get("area.group_name")
        access = []
        for i, rule in enumerate(raw["access_rules"]):
            names = sorted(set(spec.units.loc[spec.units[uid].isin(rule["units"]), gname]))
            if len(names) != 1:
                stop(spec.path, f"access_rules[{i}].units", f"the legacy view needs the units of one group, the units are in {names}")
            access.append({"municipality": names[0], "min_ground_hours": rule["min_ground_hours"], "source": rule["source"]})
        out["documented_access"] = access
    out["planner"] = planner.flat()
    return out


# Keys of the old config.yaml that the legacy view takes from area.build_config, although the plan gives them a new
# place: the new files hold the rule in another form, and the old form cannot be computed from it.
FROM_BUILD_CONFIG = ("campaign.survey_hours", "campaign.survey_time.building_share")


def legacy_view(spec: WorldSpec, planner: MethodSpec, fixed: MethodSpec, base: dict) -> dict:
    """The legacy view: `base` (the parsed config.yaml) with each moved key from the new files."""
    cfg = copy.deepcopy(base)
    for key, value in legacy_items(spec, planner, fixed, base).items():
        _put(cfg, key, value)
    return cfg


def config() -> dict:
    """The legacy view of the active world: a new copy at each call (a caller can change its copy)."""
    global _LEGACY
    if _LEGACY is None:
        spec = active()
        base = _base_config(spec)
        view = legacy_view(spec, method("planner_inputs"), method("fixed_plans"), base)
        overrides = list(_SET) + list(parse_set(os.environ.get("GORKHA_WORLD_SET", ""), "GORKHA_WORLD_SET"))
        diff = [k for k, v in legacy_items(spec, method("planner_inputs"), method("fixed_plans"), base).items()
                if _has(base, k) and _get(base, k) != v]
        if overrides:
            _note(f"the overrides of this process change the world: {overrides}")
        elif diff:
            _note(f"{spec.file('area.build_config').name} and the world files differ at {diff}: the world files apply")
        _LEGACY = view
    return copy.deepcopy(_LEGACY)


def _has(cfg: dict, dotted: str) -> bool:
    try:
        _dotted(cfg, dotted)
        return True
    except KeyError:
        return False


def _get(cfg: dict, dotted: str):
    return _dotted(cfg, dotted)


def legacy_keys() -> list:
    """The dotted keys of the old config.yaml that the legacy view takes from the new files."""
    spec = active()
    return list(legacy_items(spec, method("planner_inputs"), method("fixed_plans"), _base_config(spec)))
