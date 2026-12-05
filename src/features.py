"""Fragility curves, the engineering forecast and the ward inputs."""

from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
import yaml
from rasterio.warp import Resampling, reproject, transform_bounds

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
RAW = ROOT / CFG["paths"]["raw"]
PROCESSED = ROOT / CFG["paths"]["processed"]
RESULTS = ROOT / CFG["paths"]["results"]
CRS = CFG["study_area"]["crs"]
CLASSES = CFG["survey"]["classes"]
PIXEL = CFG["imagery"]["resolution_m"]
TILE = CFG["imagery"]["tile_pixels"]

FEATURES = ["forecast_f", "mmi", "pga", "elevation", "slope", "log_n", "log_area", "lon", "lat"]


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    t = df.reset_index() if index else df
    rows = ["| " + " | ".join(str(c) for c in t.columns) + " |", "|" + "---|" * len(t.columns)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(rows)


def load_wards() -> gpd.GeoDataFrame:
    return gpd.read_file(PROCESSED / "wards.gpkg")


# ---------------------------------------------------------------------------
# Fragility
# ---------------------------------------------------------------------------

def fragility_params() -> pd.DataFrame:
    """Median (g) and dispersion of GEM damage state DS3 for the four structural classes."""
    g = pd.read_csv(ROOT / CFG["sources"]["fragility_file"]).set_index("Taxonomy")
    ds = CFG["fragility"]["damage_state"]
    rows = []
    for k in CLASSES:
        code = CFG["fragility"]["gem_class_codes"].get(k)
        if code not in g.index:
            raise SystemExit(f"STOP: the GEM class code {code!r} for {k} is not in the fragility file")
        rows.append({"class": k, "gem_code": code, "theta": g.at[code, f"Median_{ds}"], "beta": g.at[code, f"Beta_{ds}"]})
    return pd.DataFrame(rows).set_index("class")




# ---------------------------------------------------------------------------
# Rasters on one reference grid (EPSG:32645, 30 m)
# ---------------------------------------------------------------------------















# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------



