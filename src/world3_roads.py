"""Road states and road reports on roads and trails."""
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

import world2_roads as R2           # noqa: E402  the parent class. It loads no world
import world3_setup as W3           # noqa: E402  constants only. The import starts no world

WORLD_FILE = W3.WORLD_FILE
BASE_FOLDER = W3.BASE_FOLDER
STATES_FILE = W3.STATES_FILE        # road_states_w3.npz
BLOCK_STATE = 2                     # row of the curve table. 2 is "destroyed" (rule T2)
ACCURACY_RANGE = W3.ACCURACY_RANGE  # (0.6, 0.8), rule T5
ACCURACY_SEED = W3.ACCURACY_SEED    # first word of the stream of the accuracy draw

_ROADS: dict = {}


class Roads3(R2.Roads):
    """The sections of the third world (roads and trails) and the draws of the road state.

    Fields that the parent does not have. is_road (S,) bool, true for a section on a vehicle edge.
    hours (S, 2) float64, the base hours of each section. Column 0 is the direction u to v.
    The field `drive` is equal to `hours`. It keeps the name of the parent for the reused code.
    """

    def __init__(self, world_file=None, folder=None):
        # The parent constructor keeps only vehicle edges and reads row 1 of the curve. This constructor
        # replaces it. It does not call the parent constructor.
        import yaml
        import cost_tables as CT
        self.world_file = Path(world_file) if world_file else WORLD_FILE
        world = yaml.safe_load(self.world_file.read_text(encoding="utf-8"))
        if world.get("name") != W3.WORLD_NAME:
            raise SystemExit(f"STOP: Roads3 needs the world file of the third world, not {self.world_file}")
        self.params = CT.table_params(world, root=ROOT)
        if self.params.get("road_damage.closure"):
            raise SystemExit("STOP: the world file has the closure model of study 1. The third world has no such model")
        if self.params["road_damage.draw"] != "landslide":
            raise SystemExit("STOP: the third world needs road_damage.generator.draw = landslide")
        self.base_folder = Path(folder) if folder else BASE_FOLDER
        self.folder = Path(self.params["road_damage.table_folder"])
        self.base = b = CT.load_base(self.base_folder)
        half = int(b["half"])
        self.half, self.n_poly = half, int(b["n_poly"])
        veh = np.asarray(b["vehicle"][:half], dtype=bool)
        ce = np.asarray(b["cross_edge"], dtype="int64")
        if len(ce) and (ce.min() < 0 or ce.max() >= half):
            raise SystemExit("STOP: a crossing of base.npz is not on an edge row below `half`")
        edge = np.unique(ce)                                            # each crossed edge, road or trail
        u, v = np.asarray(b["u"], dtype="int64"), np.asarray(b["v"], dtype="int64")
        if not (np.array_equal(u[edge + half], v[edge]) and np.array_equal(v[edge + half], u[edge])):
            raise SystemExit("STOP: the row edge + half of base.npz is not the reverse edge of a section")
        self.edge = edge
        self.is_road = veh[edge]
        self.node_u, self.node_v = u[edge], v[edge]
        if (self.node_u == self.node_v).any():
            raise SystemExit("STOP: a section starts and ends at one node")
        self.end_node = np.unique(np.concatenate([self.node_u, self.node_v]))
        self.end_a = np.searchsorted(self.end_node, self.node_u)        # index of the end u in end_node
        self.end_b = np.searchsorted(self.end_node, self.node_v)        # index of the end v in end_node
        # Hours of each section. Column 0 is the direction u to v. Column 1 is the direction v to u.
        self.hours = np.column_stack([b["hi"][edge], b["hi"][edge + half]]).astype("float64")
        self.drive = self.hours
        self.walk = np.column_stack([b["w"][edge], b["w"][edge + half]]).astype("float64")
        self.length_m = np.asarray(b["length_m"][edge], dtype="float64")
        # Each crossing has a section, a landslide and a chance of a block.
        knots = np.asarray(self.params["road_damage.log_volume"], dtype="float64")
        curve = np.asarray(self.params["road_damage.curves"]["local"], dtype="float64")[BLOCK_STATE]
        self.c_sec = np.searchsorted(edge, ce)
        self.c_poly = np.asarray(b["cross_poly"], dtype="int64")
        self.c_p = np.interp(np.asarray(b["cross_logv"], dtype="float64"), knots, curve)
        # One row for each pair of section and landslide. Its chance is the largest chance of its crossings.
        pair, inv = np.unique(self.c_sec * self.n_poly + self.c_poly, return_inverse=True)
        self.pair_sec, self.pair_poly = pair // self.n_poly, pair % self.n_poly
        self.pair_p = np.zeros(len(pair))
        np.maximum.at(self.pair_p, inv, self.c_p)

    def sections(self) -> dict:
        """The fixed arrays of the sections. The sequence is the sequence of the edge rows."""
        out = super().sections()
        out["hours"] = self.hours
        out["is_road"] = self.is_road
        return out

    # ---- the report of one campaign ----

    @staticmethod
    def draw_accuracy(accuracy_seed) -> float:
        """The report accuracy of one campaign, uniform on 0.6 to 0.8 (rule T5, plan choice A3).

        `accuracy_seed` is an integer or a list of integers. The same seed gives the same value.
        Only the campaign factory and the tests call this function. No planner input may hold the result."""
        words = [int(accuracy_seed)] if np.isscalar(accuracy_seed) else [int(x) for x in accuracy_seed]
        if any(x < 0 for x in words):
            raise ValueError("each word of the accuracy seed must be 0 or more")
        lo, hi = ACCURACY_RANGE
        return float(lo + (hi - lo) * np.random.default_rng([ACCURACY_SEED] + words).random())

    def campaign_bits(self, kind: str, k: int, accuracy_seed, draw: int = 0) -> tuple:
        """The true bits and the reported bits of one campaign. Returns (truth, report), each (S,) bool.

        kind, k         The true road state.
        accuracy_seed   The seed of the accuracy draw of this campaign (see draw_accuracy).
        draw            The report draw of this true state, as in report_numbers of the parent.
        The function does not return the accuracy. The caller gets the two bit arrays only."""
        alpha = self.draw_accuracy(accuracy_seed)
        return self.truth_bits(kind, k), self.report_bits(kind, k, alpha, draw)

    # ---- the file of the road states ----

    def save_states(self, folder=None) -> Path:
        """Write the sections and the true bits of each road state to road_states_w3.npz.

        The file holds no report. The report of a campaign depends on the accuracy draw of that campaign."""
        folder = Path(folder) if folder else self.folder
        folder.mkdir(parents=True, exist_ok=True)
        out = {"sec_" + k: v for k, v in self.sections().items()}
        out["block_chance"] = self.block_chance()
        for kind, n in self.params["road_damage.states"].items():
            out[f"truth_{kind}"] = np.stack([self.truth_bits(kind, k) for k in range(int(n))])
        tmp = folder / (STATES_FILE + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, **out)
        os.replace(tmp, folder / STATES_FILE)
        return folder / STATES_FILE


def load(world_file=None, folder=None) -> Roads3:
    """The Roads3 object of this process. A second call with the same files returns the same object."""
    key = (str(world_file or WORLD_FILE), str(folder or BASE_FOLDER))
    if key not in _ROADS:
        _ROADS[key] = Roads3(world_file, folder)
    return _ROADS[key]


def stored_states(folder=None) -> dict:
    """The arrays of road_states_w3.npz. This read needs no network file."""
    folder = Path(folder) if folder else W3.TABLE_FOLDER
    with np.load(folder / STATES_FILE, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] != ["build"]:
        print("use: python src/world3_roads.py build")
        return 2
    t0 = time.perf_counter()
    r = load()
    path = r.save_states()
    truth = np.concatenate([r.truth_bits(kind, k)[None] for kind, k in r.states()])
    print(f"sections {r.count} ({int(r.is_road.sum())} road, {int((~r.is_road).sum())} trail), "
          f"end nodes {len(r.end_node)}, road states {len(truth)}, mean blocked {truth.sum(axis=1).mean():.1f} "
          f"(road {truth[:, r.is_road].sum(axis=1).mean():.1f}, trail {truth[:, ~r.is_road].sum(axis=1).mean():.1f})")
    print(f"wrote {path} ({path.stat().st_size} bytes, {time.perf_counter() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
