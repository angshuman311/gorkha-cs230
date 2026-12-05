"""Compare the TNP with G-DIF on 300 fresh simulated maps and on the 2015 damage map.

Each map gets one random order of the 945 wards. The first 0, 25, 50, 100, 200 and 400 wards of the order are
surveyed exactly. The error is the house-weighted mean absolute error on the wards with no survey.

    python src/compare_gdif.py            (all 300 maps, a few hours on 8 CPU cores)
    python src/compare_gdif.py --maps 2   (quick check)
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402
import torch                # noqa: E402
from joblib import Parallel, delayed   # noqa: E402

import simulated_maps           # noqa: E402
import map_model as MM   # noqa: E402
from env import StudyArea   # noqa: E402

SIZES = [0, 25, 50, 100, 200, 400]
SEED_MAPS = 20261010
ORDERS = ROOT / "results" / "comparison_table" / "map_against_map_orders_fresh.npy"
WARD_DAMAGE = ROOT / "results" / "world_build" / "eda_wards" / "ward_eda.parquet"


def mae(y, mean, n, open_w):
    return float((np.abs(y - mean) * open_w * n).sum() / (open_w * n).sum())


def gdif_maps(ys, orders):
    import gdif
    import multi
    area = multi.get_area()
    est = gdif.GDIF(area, np.load(multi.PROCESSED / "kriging_prior.npy"))
    n = area.n.astype("float64")
    out = []
    for y, order in zip(ys, orders):
        for size in SIZES:
            rev = np.sort(order[:size])
            est.params = est.prior.copy()
            mean, _ = est.predict(rev, y[rev])
            open_w = np.ones(len(y), dtype=bool)
            open_w[rev] = False
            out.append(mae(y, mean, n, open_w))
    return out


@torch.no_grad()
def tnp_maps(bel, ys, orders, n):
    rank = np.argsort(orders, axis=1)
    out = np.zeros((len(ys), len(SIZES)))
    for j, size in enumerate(SIZES):
        known = rank < size
        kt = torch.as_tensor(known)
        m, _ = bel.belief(torch.as_tensor(ys, dtype=torch.float32), kt, torch.zeros_like(kt, dtype=torch.int64))
        m = m.numpy().astype("float64")
        out[:, j] = [mae(ys[i], m[i], n, ~known[i]) for i in range(len(ys))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "compare_gdif.csv"))
    args = ap.parse_args()

    area = StudyArea()
    n = area.n.astype("float64")
    orders = np.load(ORDERS).astype("int64")[:args.maps]
    fresh = np.concatenate([simulated_maps.chunk((SEED_MAPS, k, 150)) for k in range(2)]).astype("float64")[:args.maps]
    d = pd.read_parquet(WARD_DAMAGE, columns=["ward_id", "damage"]).set_index("ward_id").reindex(area.ward_id)
    real = np.repeat(d["damage"].to_numpy("float64")[None], len(orders), 0)
    bel = MM.NoiseBelief(area.x, area.n)

    rows = []
    for name, ys in (("simulated", fresh), ("2015 map", real)):
        parts = [(ys[i:i + 10], orders[i:i + 10]) for i in range(0, len(ys), 10)]
        g = np.concatenate([np.array(r).reshape(-1, len(SIZES))
                            for r in Parallel(n_jobs=args.jobs)(delayed(gdif_maps)(y, o) for y, o in parts)])
        t = tnp_maps(bel, ys, orders, n)
        for j, size in enumerate(SIZES):
            rows.append({"maps": name, "surveyed": size, "gdif_mae": g[:, j].mean(), "tnp_mae": t[:, j].mean(),
                         "tnp_vs_gdif_pct": (t[:, j].mean() / g[:, j].mean() - 1) * 100,
                         "tnp_wins": int((t[:, j] < g[:, j]).sum()), "maps_count": len(ys)})
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
