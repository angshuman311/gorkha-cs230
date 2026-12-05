"""Run the test campaigns with the 2015 damage map as the hidden truth.

    python src/evaluate_real_map.py --policy PATH --out results/test_real/run1
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
ROOT = SRC.parent
EDA = ROOT / "results" / "world_build" / "eda_wards" / "ward_eda.parquet"

import evaluate_planner as E  # noqa: E402

_DONE = {"real": False}


def install(area) -> None:
    """Put the real map in the rows of the test maps, and the real unsafe share in the test unsafe rows."""
    import numpy as np
    import pandas as pd
    import setup_base as SB
    import settings as ST
    import surveys as SV
    d = pd.read_parquet(EDA, columns=["ward_id", "n", "damage", "unsafe_slide"]).set_index("ward_id")
    assert d.index.is_unique
    d = d.reindex(area.ward_id)
    assert not d.isna().any().any(), "ward_eda.parquet does not have each ward of the area"
    assert np.allclose(d["n"].to_numpy("float64"), np.asarray(area.n, dtype="float64")), "house counts differ"
    y = d["damage"].to_numpy("float64")
    s = d["unsafe_slide"].to_numpy("float64")
    assert ((y >= 0) & (y <= 1)).all() and ((s >= 0) & (s <= 1)).all()
    t = ST.load_method()["test"]
    first_map, first_row, count = int(t["first_map"]), int(t["first_unsafe_row"]), int(t["campaigns"])
    maps = np.array(ST.val_maps(area), copy=True)
    maps[first_map:first_map + count] = y.astype(maps.dtype)
    SB._STATE["maps"] = maps
    assert ST.val_maps(area) is maps
    orig = SV.unsafe_truth

    def real_unsafe(rows):
        out = orig(rows)
        for i, r in enumerate(rows):
            assert first_row <= int(r) < first_row + count, "a real-map run reads only the test unsafe rows"
            out[i] = s
        return out

    SV.unsafe_truth = real_unsafe
    _DONE["real"] = True
    print(f"real map installed. house-weighted mean damage {np.average(y, weights=area.n):.4f}, "
          f"mean unsafe share {s.mean():.4f}", flush=True)


_make_batch = E.make_batch


def make_batch(M, world, name, pairs, teams):
    if not _DONE["real"]:
        install(world.area)
    return _make_batch(M, world, name, pairs, teams)


E.make_batch = make_batch


def main() -> int:
    argv = sys.argv[1:]
    if "--out" not in argv:
        raise SystemExit("STOP. a real-map run needs its own --out folder")
    out = Path(argv[argv.index("--out") + 1]).resolve()
    if out == (ROOT / "results" / "gorkha" / "test").resolve():
        raise SystemExit("STOP. the real-map run must not write into results/gorkha/test")
    code = E.main(["--set", "test"] + argv)
    assert _DONE["real"], "the real map was never installed"
    return code


if __name__ == "__main__":
    sys.exit(main())
