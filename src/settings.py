"""Process setup and the constants of the campaign world."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "premeasure"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import setup_base as SB           # noqa: E402  constants and the prelude state. It imports no world

WORLD_FILE = ROOT / "worlds" / "nepal_2015_score.yaml"
WORLD_NAME = "nepal_2015_score"
METHOD_FILE = ROOT / "methods" / "planner.yaml"
METHOD_NAME = "planner"
METHOD_FORMAT = "gorkha-method/1"
OUT = ROOT / "results" / "gorkha"

CLOCK = SB.CLOCK                    # 280 hours (rule C1)
DEADLINES = SB.DEADLINES            # hours 130, 260 and 280 (rule C1)
A = SB.A                            # weight of the damage deadline at hour 130
B = SB.B                            # weight of the damage deadline at hour 260
K_UNSAFE = SB.K_UNSAFE              # weight of the unsafe term
LAMBDA = SB.LAMBDA                  # mean overstatement of a phone report (rule U2)
T_PHONE = SB.T_PHONE                # time scale of the phone reports, in hours
QUAKE_HOUR = SB.QUAKE_HOUR
PHONE_SEED = SB.PHONE_SEED

TEAM_COUNTS = (11, 5)               # rule C2
SAMPLE = 20
BUILDING_HOURS = 1.0 / 3.0
WALK_RATE = 0.8
HELICOPTERS = 1                     # rule H1
HELICOPTER_HOURS = 50.0             # flight hours of one campaign (rule H1, plan choice A10)
LANDING_HOURS = 0.5                 # hours on the ground at each landing (rule H7)
ACCURACY_RANGE = (0.6, 0.8)         # range of the keep chance of the report (rule T5, plan choice A3)
SAMPLE_SEED = 20261125              # first part of the seed of the survey samples of a campaign
ACCURACY_SEED = 20261126            # first part of the seed of the report accuracy of a campaign
REPORT_SEED = 20261127              # first part of the seed of the report draw of a campaign

# Files of the build. The table folder is road_damage.folder of the world file.
TABLE_FOLDER = ROOT / "data" / "processed" / "key_tables"
BASE_FOLDER = ROOT / "data" / "processed" / "cost_tables_base"
BASE_TABLE_FOLDER = ROOT / "data" / "processed" / "cost_tables_road"   # source of nodamage_car.npy (plan D5)
BELIEF_FOLDER = ROOT / "data" / "processed" / "travel_tables"
BELIEF_FILE = BELIEF_FOLDER / "travel_tables.npz"
STATES_FILE = "road_states.npz"
NODAMAGE_FILE = "nodamage_car.npy"
MAP_MODEL_FILE = ROOT / "data" / "processed" / "tnp_map.pt"
FOLDER_RECORD = "folder.json"
MARKER_SHAPE = (1, 1)               # shape of a marker file. A real table has the shape (points, points)

_STATE = {"prelude": False, "area": False, "world": None, "method": None}


def gpu_wanted() -> bool:
    """True if GORKHA_GPU or GORKHA_GPU is 1. The GPU then stays visible. The default is the CPU."""
    return os.environ.get("GORKHA_GPU", "") == "1" or os.environ.get("GORKHA_GPU", "") == "1"


def thread_env(argv=None, default: int = 8) -> int:
    """Limit the threads of the numeric libraries to the value of --threads. Call it before the import of numpy."""
    return SB.thread_env(argv, default)


# ----------------------------------------------------------------------------------------------------------------------
# The rules of the survey


def sample_size(houses):
    """Buildings in the sample of each ward. m = min(20, houses of the ward) (rule S2, orders fix 8)."""
    import numpy as np
    return np.minimum(SAMPLE, np.asarray(houses, dtype="float64")).astype("int64")


def survey_hours(area_km2, houses=None):
    """Survey hours of each ward (rule S4, plan choice A5). m x 20 minutes + 0.8 x sqrt(area in km2).

    `houses` gives the sample m = min(20, houses). With no `houses` the sample is 20."""
    import numpy as np
    m = SAMPLE if houses is None else sample_size(houses)
    return m * BUILDING_HOURS + WALK_RATE * np.sqrt(np.asarray(area_km2, dtype="float64"))


# ----------------------------------------------------------------------------------------------------------------------
# The method file


def load_method(path: Path = None) -> dict:
    """The content of methods/planner.yaml. The file is read one time for each process."""
    if path is None and _STATE["method"] is not None:
        return _STATE["method"]
    import yaml
    p = METHOD_FILE if path is None else Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("format") != METHOD_FORMAT or raw.get("name") != METHOD_NAME:
        raise SystemExit(f"STOP. {p} is not a method file of the campaign world ({METHOD_FORMAT}, {METHOD_NAME})")
    for key in ("base_method", "base_scales", "decision", "tuned_rule", "input_scales", "campaign", "training",
                "validation", "test"):
        if key not in raw:
            raise SystemExit(f"STOP. {p} has no key {key}")
    for block in ("base_scales", "input_scales"):
        for key, value in raw[block].items():
            if not isinstance(value, float):
                raise SystemExit(f"STOP. {p}: {block}.{key} must be a float, the file has {value!r}")
    if path is None:
        _STATE["method"] = raw
    return raw


# ----------------------------------------------------------------------------------------------------------------------
# The table folder


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _world_raw() -> dict:
    import yaml
    return yaml.safe_load(WORLD_FILE.read_text(encoding="utf-8"))


def table_folder() -> Path:
    """The folder road_damage.folder of the world file."""
    return ROOT / str(_world_raw()["road_damage"]["folder"])


def make_folder(verbose: bool = True) -> dict:
    """Make the table folder of the A second call changes no file. Returns the record.

    The loader of src/world.py needs three things in road_damage.folder.
        points.parquet       The points of each table. A copy of the file of study 1 (cost_tables_base).
        one file for each road state   The loader counts them. the campaign world has no table of hours for each
                             road state (plan D3). Each file is a marker of the shape (1, 1) with the value NaN.
                             A reader of a real table stops on the shape.
        manifest.json        The entry risk_in_clock for the check of the loader.
    The function also copies nodamage_car.npy from the folder of the base world if that file is there (plan D5).
    It never replaces a file that differs. It stops in that case."""
    import shutil
    import numpy as np
    rd = _world_raw()["road_damage"]
    folder = ROOT / str(rd["folder"])
    if folder.resolve() in (BASE_FOLDER.resolve(), BASE_TABLE_FOLDER.resolve()):
        raise SystemExit(f"STOP. road_damage.folder is {folder}. the campaign world needs its own folder")
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    src = BASE_FOLDER / "points.parquet"
    dst = folder / "points.parquet"
    if not src.exists():
        raise SystemExit(f"STOP. {src} does not exist. the campaign world needs the points of study 1")
    if not dst.exists():
        shutil.copyfile(src, dst)
        made.append(dst.name)
    if _sha(dst) != _sha(src):
        raise SystemExit(f"STOP. {dst} differs from {src}")
    nd_src, nd_dst = BASE_TABLE_FOLDER / NODAMAGE_FILE, folder / NODAMAGE_FILE
    if nd_src.exists() and not nd_dst.exists():
        shutil.copyfile(nd_src, nd_dst)
        made.append(nd_dst.name)
    if nd_src.exists() and _sha(nd_src) != _sha(nd_dst):
        raise SystemExit(f"STOP. {nd_dst} differs from {nd_src}")
    marker = np.full(MARKER_SHAPE, np.nan, dtype="float32")
    count = 0
    for kind, n in rd["states"].items():
        for k in range(int(n)):
            f = folder / str(rd["file_pattern"]).format(kind=kind, number=k)
            if f.exists():
                if np.load(f, mmap_mode="r").shape != MARKER_SHAPE:
                    raise SystemExit(f"STOP. {f} is not a marker file of the This command replaces no file")
            else:
                np.save(f, marker)
                made.append(f.name)
            count += 1
    record = {"format": "gorkha-gorkha-folder/1", "world": WORLD_NAME, "risk_in_clock": bool(rd["risk_in_clock"]),
              "note": "the campaign world has no table of hours for each road state. Each file <kind>_<number>.npy is a "
                      "marker of the shape (1, 1). The road state is a set of section bits (src/roads.py).",
              "points_sha256": _sha(dst), "marker_files": count, "marker_shape": list(MARKER_SHAPE),
              "nodamage_car": nd_dst.exists(),
              "nodamage_car_sha256": _sha(nd_dst) if nd_dst.exists() else None}
    text = json.dumps(record, indent=1)
    for name in ("manifest.json", FOLDER_RECORD):
        f = folder / name
        if not f.exists() or f.read_text(encoding="utf-8") != text:
            f.write_text(text, encoding="utf-8")
            made.append(name)
    if verbose:
        print(f"table folder {folder}. {count} marker files, points.parquet, nodamage_car.npy "
              f"{'present' if nd_dst.exists() else 'absent'}. New or changed files in this call: {len(made)}")
    return {**record, "folder": str(folder), "made": made}


def folder_ready() -> bool:
    """True if the table folder has points.parquet, the manifest and each marker file."""
    rd = _world_raw()["road_damage"]
    folder = ROOT / str(rd["folder"])
    if not (folder / "points.parquet").exists() or not (folder / "manifest.json").exists():
        return False
    return all((folder / str(rd["file_pattern"]).format(kind=kind, number=k)).exists()
               for kind, n in rd["states"].items() for k in range(int(n)))


# ----------------------------------------------------------------------------------------------------------------------
# The start of a process


def _env_prelude(gpu=None, keep_argv=None):
    """Set the world file, the clock and the base scales. Returns src/world."""
    if _STATE["prelude"]:
        import world
        return world
    if SB._STATE["prelude"]:
        raise SystemExit("STOP. this process already uses another world file. settings must start the process, "
                         "before setup_base and before sim")
    if "multi" in sys.modules or "planner" in sys.modules:
        raise SystemExit("STOP. settings.prelude() must run before the first import of multi or planner")
    if "world" in sys.modules and getattr(sys.modules["world"], "_ACTIVE", None) is not None:
        raise SystemExit("STOP. this process already loaded a world file. settings.prelude() must run first")
    if not folder_ready():
        raise SystemExit(f"STOP. the table folder {table_folder()} is not complete. Run "
                         "'python src/settings.py folder' one time on this machine")
    gpu = gpu_wanted() if gpu is None else bool(gpu)
    keep_argv = (os.environ.get("GORKHA_KEEP_ARGV", "") == "1") if keep_argv is None else bool(keep_argv)
    if gpu:
        os.environ["GORKHA_GPU"] = "1"                     # setup_base.gpu_wanted() then gives the same answer
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"             # the default. The process does not use a GPU
    os.environ["GORKHA_WORLD"] = WORLD_FILE.as_posix()
    if not keep_argv:
        sys.argv = [sys.argv[0]]                              # src/planner.py reads the command line at import
    import world
    world.set_value("clock.budget_hours", CLOCK)              # the form of sim.prelude
    if world.active().raw["name"] != WORLD_NAME:
        raise SystemExit(f"STOP. the active world is {world.active().raw['name']}, not {WORLD_NAME}")
    method = load_method()
    for key, value in method["base_scales"].items():
        world.set_method_value(str(method["base_method"]), f"input_scales.{key}", float(value))
    SB._STATE["prelude"] = True                               # setup_base.start_area() then keeps this world
    _STATE["prelude"] = True
    return world


def _patch_area(multi):
    """Set the survey hours of rule S4 and the helicopter switches of rule H7 on the area of the process."""
    import numpy as np
    area = multi.get_area()
    if _STATE["area"]:
        return area
    spec = area.world
    if spec.raw["name"] != WORLD_NAME:
        raise SystemExit(f"STOP. the area uses the world {spec.raw['name']}, not {WORLD_NAME}")
    units = spec.units
    uid = spec.get("area.unit_id")
    if not np.array_equal(units[uid].to_numpy(), area.ward_id):
        raise SystemExit("STOP. the unit table of the world and the wards of the area have another sequence")
    km2 = units["area_m2"].to_numpy().astype("float64") / 1e6
    area.area_km2 = km2
    area.sample = sample_size(area.n)                                     # (N,) m = min(20, houses)
    area.survey_w2 = np.array(area.survey, dtype="float64")               # the hours of the world file, for reference
    area.survey = survey_hours(km2, area.n)
    fleet = area.fleet
    if fleet is None or fleet.H != HELICOPTERS:
        raise SystemExit(f"STOP. the campaign world has {HELICOPTERS} helicopter, the fleet has "
                         f"{None if fleet is None else fleet.H}")
    fleet.hold_out = False                                                # rule H7. heli.cut_points reads it at each call
    area.campaign_ready = True
    _STATE["area"] = True
    check_area(area, multi)
    return area


def check_area(area, multi) -> dict:
    """Stop if the area of the process is not the area of the Returns the checked values."""
    import numpy as np
    fleet = area.fleet
    bad = []
    if not getattr(area, "campaign_ready", False):
        bad.append("the area has no survey hours of the campaign world (settings did not start the process)")
    if area.world.raw["name"] != WORLD_NAME:
        bad.append(f"world name {area.world.raw['name']}")
    if float(multi.T) != CLOCK:
        bad.append(f"clock {multi.T}")
    if fleet.H != HELICOPTERS:
        bad.append(f"{fleet.H} helicopters")
    if fleet.hold_out:
        bad.append("fleet.hold_out is true")
    if fleet.hold_at_booking:
        bad.append("fleet.hold_at_booking is true")
    if fleet.shared:
        bad.append("shared flights are on")
    if not fleet.faster_only:
        bad.append("faster_flights_only is off")
    if float(area.world.get("aircraft.helicopter_hours")) != HELICOPTER_HOURS:
        bad.append(f"helicopter hours {area.world.get('aircraft.helicopter_hours')}")
    if not np.allclose(fleet.ground, LANDING_HOURS):
        bad.append(f"ground hours {fleet.ground}")
    if getattr(area, "campaign_ready", False) and not np.allclose(area.survey, survey_hours(area.area_km2, area.n), atol=1e-9):
        bad.append("area.survey is not the survey time of rule S4")
    if bad:
        raise SystemExit("STOP. settings.check_area: " + "; ".join(bad))
    return {"world": area.world.raw["name"], "clock": float(multi.T), "helicopters": int(fleet.H),
            "helicopter_hours": float(area.world.get("aircraft.helicopter_hours")), "hold_out": bool(fleet.hold_out),
            "shared": bool(fleet.shared), "hold_at_booking": bool(fleet.hold_at_booking),
            "faster_only": bool(fleet.faster_only), "landing_rows": int(fleet.L), "fuel_rows": int(fleet.F)}


def prelude(gpu=None, keep_argv=None):
    """Start the campaign world in this process. Run it before the first import of multi or planner.

    It sets the world file worlds/nepal_2015_score.yaml and the clock, loads the area, and then sets area.survey to
    the hours of rule S4 and fleet.hold_out to False. It also marks the prelude of setup_base as done. Thus
    setup_base.start_area() and the reused modules of the base world keep this world and this area.
    `gpu` keeps the GPU visible. `keep_argv` keeps the command line for src/planner.py. Returns src/world."""
    world = _env_prelude(gpu=gpu, keep_argv=keep_argv)
    if not _STATE["area"]:
        import multi
        multi.T = CLOCK
        _patch_area(multi)
    return world


def start_area():
    """The light start for tests with no map model. Returns (multi, area)."""
    prelude()
    import multi
    assert multi.T == CLOCK and (multi.DEVICE == "cpu" or gpu_wanted())
    return multi, multi.get_area()


def planner():
    """Import src/planner.py after the prelude. Returns the module."""
    start_area()
    import planner as P
    return P


def check_scales(world_obj) -> None:
    """Stop if the world object does not hold the input scales of methods/planner.yaml (base_scales)."""
    for key, value in load_method()["base_scales"].items():
        if float(world_obj.sc[key]) != float(value):
            raise SystemExit(f"STOP. the input scale {key} is {world_obj.sc[key]}, methods/planner.yaml has {value}")


def start(threads: int = 8, cls=None):
    """Start one process of the Returns (P, multi, world).

    `world` is an object of the class map_world.World (build stage 3). `cls` replaces the class (tests).
    A second call returns the same object."""
    multi, _ = start_area()
    P = planner()
    import torch
    torch.set_num_threads(int(threads))
    if _STATE["world"] is None:
        if cls is None:
            import map_world
            cls = map_world.World
        w = cls()
        assert str(w.device) == "cpu" or gpu_wanted(), f"the device is {w.device}, not the CPU"
        check_scales(w)
        _STATE["world"] = w
        if hasattr(w, "set_view"):
            SB._STATE["world"] = w                            # setup_base.start() then gives the same object
    return P, multi, _STATE["world"]


def check_process(world_obj=None) -> dict:
    """The check for a rollout process. It stops if this process is not a process of the """
    if not (_STATE["prelude"] and _STATE["area"]):
        raise SystemExit("STOP. settings did not start this process")
    import multi
    out = check_area(multi.get_area(), multi)
    world_obj = _STATE["world"] if world_obj is None else world_obj
    if world_obj is not None:
        check_scales(world_obj)
        out["scales"] = {key: float(world_obj.sc[key]) for key in load_method()["base_scales"]}
    return out


def val_maps(world_or_area):
    """The simulated validation maps (500, 945), read one time for each process."""
    return SB.val_maps(world_or_area)


def main(argv) -> int:
    cmd = argv[1] if len(argv) > 1 else "show"
    if cmd == "folder":
        make_folder()
        return 0
    if cmd == "show":
        multi, area = start_area()
        print(json.dumps(check_area(area, multi), indent=1))
        print(f"survey hours. min {area.survey.min():.3f}, max {area.survey.max():.3f}, sum {area.survey.sum():.1f}")
        return 0
    print("use: python src/settings.py folder | show")
    return 2


if __name__ == "__main__":
    sys.exit(main(list(sys.argv)))
