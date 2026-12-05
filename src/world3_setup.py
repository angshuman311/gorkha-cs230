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

import world2_setup as W2           # noqa: E402  constants and the prelude state. It imports no world

WORLD_FILE = ROOT / "worlds" / "nepal_2015_v3.yaml"
WORLD_NAME = "nepal_2015_v3"
METHOD_FILE = ROOT / "methods" / "planner_w3.yaml"
METHOD_NAME = "planner_w3"
METHOD_FORMAT = "gorkha-method-w3/1"
OUT = ROOT / "results" / "world3"

CLOCK = W2.CLOCK                    # 280 hours (rule C1)
DEADLINES = W2.DEADLINES            # hours 130, 260 and 280 (rule C1)
A = W2.A                            # weight of the damage deadline at hour 130
B = W2.B                            # weight of the damage deadline at hour 260
K_UNSAFE = W2.K_UNSAFE              # weight of the unsafe term
LAMBDA = W2.LAMBDA                  # mean overstatement of a phone report (rule U2)
T_PHONE = W2.T_PHONE                # time scale of the phone reports, in hours
QUAKE_HOUR = W2.QUAKE_HOUR
PHONE_SEED = W2.PHONE_SEED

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
TABLE_FOLDER = ROOT / "data" / "processed" / "cost_tables_w3"
BASE_FOLDER = ROOT / "data" / "processed" / "cost_tables_v2"
W2_TABLE_FOLDER = ROOT / "data" / "processed" / "cost_tables_w2"   # source of nodamage_car.npy (plan D5)
BELIEF_FOLDER = ROOT / "data" / "processed" / "belief_w3"
BELIEF_FILE = BELIEF_FOLDER / "belief_w3.npz"
STATES_FILE = "road_states_w3.npz"
NODAMAGE_FILE = "nodamage_car.npy"
MAP_MODEL_FILE = ROOT / "data" / "processed" / "tnp_full_v3n.pt"
FOLDER_RECORD = "folder_w3.json"
MARKER_SHAPE = (1, 1)               # shape of a marker file. A real table has the shape (points, points)

_STATE = {"prelude": False, "area": False, "world": None, "method": None}


def gpu_wanted() -> bool:
    """True if GORKHA_W3_GPU or GORKHA_W2_GPU is 1. The GPU then stays visible. The default is the CPU."""
    return os.environ.get("GORKHA_W3_GPU", "") == "1" or os.environ.get("GORKHA_W2_GPU", "") == "1"


def thread_env(argv=None, default: int = 8) -> int:
    """Limit the threads of the numeric libraries to the value of --threads. Call it before the import of numpy."""
    return W2.thread_env(argv, default)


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
    """The content of methods/planner_w3.yaml. The file is read one time for each process."""
    if path is None and _STATE["method"] is not None:
        return _STATE["method"]
    import yaml
    p = METHOD_FILE if path is None else Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("format") != METHOD_FORMAT or raw.get("name") != METHOD_NAME:
        raise SystemExit(f"STOP. {p} is not a method file of the third world ({METHOD_FORMAT}, {METHOD_NAME})")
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
    """Make the table folder of the third world. A second call changes no file. Returns the record.

    The loader of src/world.py needs three things in road_damage.folder.
        points.parquet       The points of each table. A copy of the file of study 1 (cost_tables_v2).
        one file for each road state   The loader counts them. The third world has no table of hours for each
                             road state (plan D3). Each file is a marker of the shape (1, 1) with the value NaN.
                             A reader of a real table stops on the shape.
        manifest.json        The entry risk_in_clock for the check of the loader.
    The function also copies nodamage_car.npy from the folder of the second world if that file is there (plan D5).
    It never replaces a file that differs. It stops in that case."""
    import shutil
    import numpy as np
    rd = _world_raw()["road_damage"]
    folder = ROOT / str(rd["folder"])
    if folder.resolve() in (BASE_FOLDER.resolve(), W2_TABLE_FOLDER.resolve()):
        raise SystemExit(f"STOP. road_damage.folder is {folder}. The third world needs its own folder")
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    src = BASE_FOLDER / "points.parquet"
    dst = folder / "points.parquet"
    if not src.exists():
        raise SystemExit(f"STOP. {src} does not exist. The third world needs the points of study 1")
    if not dst.exists():
        shutil.copyfile(src, dst)
        made.append(dst.name)
    if _sha(dst) != _sha(src):
        raise SystemExit(f"STOP. {dst} differs from {src}")
    nd_src, nd_dst = W2_TABLE_FOLDER / NODAMAGE_FILE, folder / NODAMAGE_FILE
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
                    raise SystemExit(f"STOP. {f} is not a marker file of the third world. This command replaces no file")
            else:
                np.save(f, marker)
                made.append(f.name)
            count += 1
    record = {"format": "gorkha-world3-folder/1", "world": WORLD_NAME, "risk_in_clock": bool(rd["risk_in_clock"]),
              "note": "The third world has no table of hours for each road state. Each file <kind>_<number>.npy is a "
                      "marker of the shape (1, 1). The road state is a set of section bits (src/world3_roads.py).",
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
    if W2._STATE["prelude"]:
        raise SystemExit("STOP. this process already uses another world file. world3_setup must start the process, "
                         "before world2_setup and before world2_sim")
    if "multi" in sys.modules or "planner" in sys.modules:
        raise SystemExit("STOP. world3_setup.prelude() must run before the first import of multi or planner")
    if "world" in sys.modules and getattr(sys.modules["world"], "_ACTIVE", None) is not None:
        raise SystemExit("STOP. this process already loaded a world file. world3_setup.prelude() must run first")
    if not folder_ready():
        raise SystemExit(f"STOP. the table folder {table_folder()} is not complete. Run "
                         "'python src/world3_setup.py folder' one time on this machine")
    gpu = gpu_wanted() if gpu is None else bool(gpu)
    keep_argv = (os.environ.get("GORKHA_W3_KEEP_ARGV", "") == "1") if keep_argv is None else bool(keep_argv)
    if gpu:
        os.environ["GORKHA_W2_GPU"] = "1"                     # world2_setup.gpu_wanted() then gives the same answer
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"             # the default. The process does not use a GPU
    os.environ["GORKHA_WORLD"] = WORLD_FILE.as_posix()
    if not keep_argv:
        sys.argv = [sys.argv[0]]                              # src/planner.py reads the command line at import
    import world
    world.set_value("clock.budget_hours", CLOCK)              # the form of world2_sim.prelude
    if world.active().raw["name"] != WORLD_NAME:
        raise SystemExit(f"STOP. the active world is {world.active().raw['name']}, not {WORLD_NAME}")
    method = load_method()
    for key, value in method["base_scales"].items():
        world.set_method_value(str(method["base_method"]), f"input_scales.{key}", float(value))
    W2._STATE["prelude"] = True                               # world2_setup.start_area() then keeps this world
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
        raise SystemExit(f"STOP. the third world has {HELICOPTERS} helicopter, the fleet has "
                         f"{None if fleet is None else fleet.H}")
    fleet.hold_out = False                                                # rule H7. heli.cut_points reads it at each call
    area.w3 = True
    _STATE["area"] = True
    check_area(area, multi)
    return area


def check_area(area, multi) -> dict:
    """Stop if the area of the process is not the area of the third world. Returns the checked values."""
    import numpy as np
    fleet = area.fleet
    bad = []
    if not getattr(area, "w3", False):
        bad.append("the area has no survey hours of the third world (world3_setup did not start the process)")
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
    if getattr(area, "w3", False) and not np.allclose(area.survey, survey_hours(area.area_km2, area.n), atol=1e-9):
        bad.append("area.survey is not the survey time of rule S4")
    if bad:
        raise SystemExit("STOP. world3_setup.check_area: " + "; ".join(bad))
    return {"world": area.world.raw["name"], "clock": float(multi.T), "helicopters": int(fleet.H),
            "helicopter_hours": float(area.world.get("aircraft.helicopter_hours")), "hold_out": bool(fleet.hold_out),
            "shared": bool(fleet.shared), "hold_at_booking": bool(fleet.hold_at_booking),
            "faster_only": bool(fleet.faster_only), "landing_rows": int(fleet.L), "fuel_rows": int(fleet.F)}


def prelude(gpu=None, keep_argv=None):
    """Start the third world in this process. Run it before the first import of multi or planner.

    It sets the world file worlds/nepal_2015_v3.yaml and the clock, loads the area, and then sets area.survey to
    the hours of rule S4 and fleet.hold_out to False. It also marks the prelude of world2_setup as done. Thus
    world2_setup.start_area() and the reused modules of the second world keep this world and this area.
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
    """Stop if the world object does not hold the input scales of methods/planner_w3.yaml (base_scales)."""
    for key, value in load_method()["base_scales"].items():
        if float(world_obj.sc[key]) != float(value):
            raise SystemExit(f"STOP. the input scale {key} is {world_obj.sc[key]}, methods/planner_w3.yaml has {value}")


def start(threads: int = 8, cls=None):
    """Start one process of the third world. Returns (P, multi, world).

    `world` is an object of the class world3_model.World (build stage 3). `cls` replaces the class (tests).
    A second call returns the same object."""
    multi, _ = start_area()
    P = planner()
    import torch
    torch.set_num_threads(int(threads))
    if _STATE["world"] is None:
        if cls is None:
            import world3_model
            cls = world3_model.World
        w = cls()
        assert str(w.device) == "cpu" or gpu_wanted(), f"the device is {w.device}, not the CPU"
        check_scales(w)
        _STATE["world"] = w
        if hasattr(w, "set_view"):
            W2._STATE["world"] = w                            # world2_setup.start() then gives the same object
    return P, multi, _STATE["world"]


def check_process(world_obj=None) -> dict:
    """The check for a rollout process. It stops if this process is not a process of the third world."""
    if not (_STATE["prelude"] and _STATE["area"]):
        raise SystemExit("STOP. world3_setup did not start this process")
    import multi
    out = check_area(multi.get_area(), multi)
    world_obj = _STATE["world"] if world_obj is None else world_obj
    if world_obj is not None:
        check_scales(world_obj)
        out["scales"] = {key: float(world_obj.sc[key]) for key in load_method()["base_scales"]}
    return out


def val_maps(world_or_area):
    """The simulated validation maps (500, 945), read one time for each process."""
    return W2.val_maps(world_or_area)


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
    print("use: python src/world3_setup.py folder | show")
    return 2


if __name__ == "__main__":
    sys.exit(main(list(sys.argv)))
