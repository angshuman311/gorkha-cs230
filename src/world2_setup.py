"""Process setup shared by all scripts."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUT = ROOT / "results" / "world_build" / "pretest"

# Constants of the main world (docs/world_v2_rules.md, sections 3, 10, 11 and 12).
CLOCK = 280.0                       # hours of the campaign
MARK = 10.0                         # hours between two update marks
DEADLINES = (130.0, 260.0, 280.0)   # the three deadlines
A = 1.0                             # weight of the damage deadline at hour 130
B = 1.0                             # weight of the damage deadline at hour 260
K_UNSAFE = 1.0                      # weight of the unsafe term
T_PHONE = 300.0                     # time scale of the phone reports, in hours
LAMBDA = 0.2                        # mean overstatement of a phone report
QUAKE_HOUR = -210.0                 # hour of the earthquake on the campaign clock
PHONE_SEED = 20261121               # first part of the seed of the phone reports of a campaign
SEARCH_SEED = 20261122              # first part of the seed of the search samples

_STATE = {"prelude": False, "world": None}


def gpu_wanted() -> bool:
    """The device setting of the process. True if the environment variable GORKHA_W2_GPU is 1. The GPU then stays
    visible, and the map model and the policy run on it if the machine has one. The default is the CPU.
    src/world2_train.py sets the variable from its option --device before the first import."""
    return os.environ.get("GORKHA_W2_GPU", "") == "1"


def thread_env(argv=None, default: int = 8) -> int:
    """Limit the threads of the numeric libraries of this process to the value of --threads.

    Call it before the first import of numpy. A value that the shell exports stays. Returns the thread count."""
    argv = sys.argv if argv is None else argv
    n = int(default)
    for i, word in enumerate(argv):
        if word == "--threads" and i + 1 < len(argv):
            n = int(argv[i + 1])
        elif word.startswith("--threads="):
            n = int(word.partition("=")[2])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, str(n))
    return n


def prelude():
    """Set the environment and the clock. The first call must come before the import of multi. Returns src/world."""
    if _STATE["prelude"]:
        import world
        return world
    if "multi" in sys.modules or "planner" in sys.modules:
        raise SystemExit("STOP. world2_setup.prelude() must run before the first import of multi or planner")
    if not gpu_wanted():
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"             # the default. The process does not use a GPU
    os.environ["GORKHA_WORLD"] = (ROOT / "worlds" / "nepal_2015.yaml").as_posix()
    for p in (SRC, SRC / "premeasure"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    sys.argv = [sys.argv[0]]                                  # src/planner.py reads the command line at import
    import world
    world.set_value("clock.budget_hours", CLOCK)              # the form of src/planner.py, lines 2262 to 2264
    _STATE["prelude"] = True
    return world


def start_area():
    """The light start for tests with no map model. Returns (multi, area)."""
    prelude()
    import multi
    multi.T = CLOCK
    assert multi.T == CLOCK and (multi.DEVICE == "cpu" or gpu_wanted())
    return multi, multi.get_area()


def planner():
    """Import src/planner.py after the prelude. Returns the module."""
    start_area()
    import planner as P
    return P


def start(threads: int = 8):
    """Start one process of the pretest. Returns (P, multi, world).

    `world` is a World2 object with each constant of the tuned rule at 0 (rule S), if src/world2_rule.py is present.
    If that file is absent, `world` is a small subclass of P.World with the method set_view only.
    A second call returns the same objects."""
    multi, _ = start_area()
    P = planner()
    import torch
    torch.set_num_threads(int(threads))
    if _STATE["world"] is None:
        try:
            import world2_rule
            w = world2_rule.World2()
        except ImportError:
            class World2Base(P.World):
                """P.World with a store for the view of the last mark. Its decisions are those of rule S."""

                view, view_mark = None, None

                def set_view(self, view, mark=None):
                    self.view, self.view_mark = view, mark

            w = World2Base()
        assert str(w.device) == "cpu" or gpu_wanted(), f"the device is {w.device}, not the CPU"
        assert hasattr(w, "set_view")
        _STATE["world"] = w
    return P, multi, _STATE["world"]


def val_maps(world_or_area):
    """The simulated validation maps (500, 945), read one time for each process."""
    area = getattr(world_or_area, "area", world_or_area)
    if "maps" not in _STATE:
        import numpy as np
        _STATE["maps"] = np.load(area.world.file("maps.validation"))
    return _STATE["maps"]


def make_env(world, pairs, teams: int = 11):
    """A batch of campaigns of 280 hours for the pairs (validation map, road state). All maps are below 336."""
    import numpy as np
    P = planner()
    import multi
    assert multi.T == CLOCK
    pairs = [(int(m), int(k)) for m, k in pairs]
    P.guard_pairs(pairs, "train")
    y = val_maps(world)[[m for m, _ in pairs]].astype("float64")
    env = world.campaign([k for _, k in pairs], y, teams=int(teams), kind="train")
    assert env.T == CLOCK
    return env
