"""Road states and road reports."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

WORLD_FILE = ROOT / "worlds" / "nepal_2015_v2.yaml"
REPORT_STREAM_WORD = 2
ALPHAS = (1.0, 0.8, 0.6)            # values of the report accuracy (rules section 7)
BLOCK_STATE = 1                     # row of the curve table. 0 limited or more, 1 serious or more, 2 destroyed
STATES_FILE = "road_states_w2.npz"

_ROADS: dict = {}


def base_folder() -> Path:
    """Folder of the network arrays of study 1. The variable GORKHA_W2_BASE replaces the default."""
    text = os.environ.get("GORKHA_W2_BASE", "").strip()
    return Path(text) if text else ROOT / "data" / "processed" / "cost_tables_v2"


class Roads:
    """The sections of the second world and the draws of the road state."""

    def __init__(self, world_file=None, folder=None):
        import yaml
        import cost_tables as CT
        self.world_file = Path(world_file) if world_file else WORLD_FILE
        world = yaml.safe_load(self.world_file.read_text(encoding="utf-8"))
        self.params = CT.table_params(world, root=ROOT)
        if self.params.get("road_damage.closure"):
            raise SystemExit("STOP: the world file has the closure model of study 1. The second world has no such model")
        if self.params["road_damage.draw"] != "landslide":
            raise SystemExit("STOP: the second world needs road_damage.generator.draw = landslide")
        self.base_folder = Path(folder) if folder else base_folder()
        self.folder = Path(self.params["road_damage.table_folder"])
        self.base = b = CT.load_base(self.base_folder)
        half = int(b["half"])
        self.half, self.n_poly = half, int(b["n_poly"])
        veh = np.asarray(b["vehicle"][:half], dtype=bool)
        ce = np.asarray(b["cross_edge"], dtype="int64")
        on_road = veh[ce]
        edge = np.unique(ce[on_road])                                   # rows of the edge table, one direction
        u, v = np.asarray(b["u"], dtype="int64"), np.asarray(b["v"], dtype="int64")
        if not (np.array_equal(u[edge + half], v[edge]) and np.array_equal(v[edge + half], u[edge])):
            raise SystemExit("STOP: the row edge + half of base.npz is not the reverse edge of a section")
        self.edge = edge
        self.node_u, self.node_v = u[edge], v[edge]
        self.end_node = np.unique(np.concatenate([self.node_u, self.node_v]))
        self.end_a = np.searchsorted(self.end_node, self.node_u)        # index of the end u in end_node
        self.end_b = np.searchsorted(self.end_node, self.node_v)        # index of the end v in end_node
        # Hours of each section. Column 0 is the direction u to v. Column 1 is the direction v to u.
        self.drive = np.column_stack([b["hi"][edge], b["hi"][edge + half]]).astype("float64")
        self.walk = np.column_stack([b["w"][edge], b["w"][edge + half]]).astype("float64")
        self.length_m = np.asarray(b["length_m"][edge], dtype="float64")
        # The crossings on vehicle edges. Each crossing has a section, a landslide and a chance of a block.
        knots = np.asarray(self.params["road_damage.log_volume"], dtype="float64")
        curve = np.asarray(self.params["road_damage.curves"]["local"], dtype="float64")[BLOCK_STATE]
        self.c_sec = np.searchsorted(edge, ce[on_road])
        self.c_poly = np.asarray(b["cross_poly"], dtype="int64")[on_road]
        self.c_p = np.interp(np.asarray(b["cross_logv"], dtype="float64")[on_road], knots, curve)
        # One row for each pair of section and landslide. Its chance is the largest chance of its crossings.
        pair, inv = np.unique(self.c_sec * self.n_poly + self.c_poly, return_inverse=True)
        self.pair_sec, self.pair_poly = pair // self.n_poly, pair % self.n_poly
        self.pair_p = np.zeros(len(pair))
        np.maximum.at(self.pair_p, inv, self.c_p)

    @property
    def count(self) -> int:
        return int(len(self.edge))

    def sections(self) -> dict:
        """The fixed arrays of the sections. The sequence is the sequence of the edge rows."""
        return {"edge": self.edge, "node_u": self.node_u, "node_v": self.node_v, "end_node": self.end_node,
                "end_a": self.end_a, "end_b": self.end_b, "drive": self.drive, "walk": self.walk,
                "length_m": self.length_m}

    def seed(self, kind: str, k: int) -> list:
        return [int(self.params["road_damage.seed"]), int(self.params["road_damage.seed_words"][kind]), int(k)]

    def numbers(self, seed) -> np.ndarray:
        """One random number for each landslide from the seed list."""
        return np.random.default_rng(list(seed)).random(self.n_poly)

    def bits(self, numbers: np.ndarray) -> np.ndarray:
        """The blocked sections for the numbers of the landslides. The worst crossing of a section decides."""
        out = np.zeros(self.count, dtype=bool)
        np.logical_or.at(out, self.c_sec, numbers[self.c_poly] < self.c_p)
        return out

    def truth_numbers(self, kind: str, k: int) -> np.ndarray:
        return self.numbers(self.seed(kind, k))

    def report_numbers(self, kind: str, k: int, alpha: float, draw: int = 0) -> np.ndarray:
        """The numbers of the landslides in the report. A landslide keeps its true number with the chance alpha.
        Else it gets a new number. One stream gives the keep draw and the new number for each value of alpha.
        Thus a landslide with a new number at alpha 0.8 also has that number at alpha 0.6.
        `draw` selects the report of one true state. Draw 0 is the stream [seed, word, k, 2]. A draw d above 0
        uses the stream [seed, word, k, 2, d] (surprise world, a new report for each training instance)."""
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError("alpha must be in 0 to 1")
        if int(draw) < 0:
            raise ValueError("the report draw must be 0 or more")
        words = [REPORT_STREAM_WORD] if int(draw) == 0 else [REPORT_STREAM_WORD, int(draw)]
        rng = np.random.default_rng(self.seed(kind, k) + words)
        keep = rng.random(self.n_poly) < float(alpha)
        new = rng.random(self.n_poly)
        return np.where(keep, self.truth_numbers(kind, k), new)

    def truth_bits(self, kind: str, k: int) -> np.ndarray:
        """The true road state k of the kind train or test."""
        return self.bits(self.truth_numbers(kind, k))

    def report_bits(self, kind: str, k: int, alpha: float, draw: int = 0) -> np.ndarray:
        """The reported road state. With alpha = 1.0 it is the true state. `draw` as in report_numbers."""
        return self.bits(self.report_numbers(kind, k, alpha, draw))

    def block_chance(self) -> np.ndarray:
        """The chance of a block for each section. The landslides are independent."""
        open_chance = np.ones(self.count)
        np.multiply.at(open_chance, self.pair_sec, 1.0 - self.pair_p)
        return 1.0 - open_chance

    def landslide_chance(self) -> tuple:
        """The landslides on a road, and for each one the chance that it blocks one section or more."""
        poly, inv = np.unique(self.pair_poly, return_inverse=True)
        p = np.zeros(len(poly))
        np.maximum.at(p, inv, self.pair_p)
        return poly, p

    def states(self) -> list:
        """Each road state of the world file as (kind, k)."""
        return [(kind, k) for kind, n in self.params["road_damage.states"].items() for k in range(int(n))]

    def save_states(self, folder=None) -> Path:
        """Write the sections and the bits of each road state to one file."""
        folder = Path(folder) if folder else self.folder
        folder.mkdir(parents=True, exist_ok=True)
        out = {"sec_" + k: v for k, v in self.sections().items()}
        out["block_chance"] = self.block_chance()
        for kind, n in self.params["road_damage.states"].items():
            out[f"truth_{kind}"] = np.stack([self.truth_bits(kind, k) for k in range(int(n))])
            for alpha in ALPHAS[1:]:
                name = f"report{int(round(alpha * 100)):03d}_{kind}"
                out[name] = np.stack([self.report_bits(kind, k, alpha) for k in range(int(n))])
        tmp = folder / (STATES_FILE + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, **out)
        os.replace(tmp, folder / STATES_FILE)
        return folder / STATES_FILE


def load(world_file=None, folder=None) -> Roads:
    """The Roads object of this process. A second call with the same files returns the same object."""
    key = (str(world_file or WORLD_FILE), str(folder or base_folder()))
    if key not in _ROADS:
        _ROADS[key] = Roads(world_file, folder)
    return _ROADS[key]


def sections() -> dict:
    return load().sections()


def truth_bits(kind: str, k: int) -> np.ndarray:
    return load().truth_bits(kind, k)


def report_bits(kind: str, k: int, alpha: float, draw: int = 0) -> np.ndarray:
    return load().report_bits(kind, k, alpha, draw)


def block_chance() -> np.ndarray:
    return load().block_chance()


def stored_states(folder=None) -> dict:
    """The arrays of road_states_w2.npz. This read needs no network file."""
    folder = Path(folder) if folder else ROOT / "data" / "processed" / "cost_tables_w2"
    with np.load(folder / STATES_FILE, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] != ["build"]:
        print("use: python src/world2_roads.py build")
        return 2
    t0 = time.perf_counter()
    r = load()
    path = r.save_states()
    truth = np.concatenate([r.truth_bits(kind, k)[None] for kind, k in r.states()])
    print(f"sections {r.count}, end nodes {len(r.end_node)}, road states {len(truth)}, "
          f"mean blocked {truth.sum(axis=1).mean():.1f}")
    print(f"wrote {path} ({path.stat().st_size} bytes, {time.perf_counter() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
