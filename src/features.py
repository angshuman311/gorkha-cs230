"""Fragility curves, the engineering forecast and the ward inputs."""

import xml.etree.ElementTree as ET
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from affine import Affine
from rasterio import features as rio_features
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject, transform_bounds
from scipy.stats import norm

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


def p_severe(pga_g, theta, beta):
    """Probability of GEM damage state DS3 or worse at the PGA `pga_g` (in g)."""
    return norm.cdf((np.log(pga_g) - np.log(theta)) / beta)


# ---------------------------------------------------------------------------
# Rasters on one reference grid (EPSG:32645, 30 m)
# ---------------------------------------------------------------------------

def reference_grid(wards: gpd.GeoDataFrame) -> tuple:
    """Transform, height, and width of the 30 m grid that contains all wards.

    The grid is a whole number of image tiles (32 x 32 pixels). A margin of two tiles is on
    each side. The pixel edges are at 15 m plus a multiple of 30 m, as in Landsat scenes.
    """
    size = PIXEL * TILE
    x0, y0, x1, y1 = wards.total_bounds
    left = np.floor(x0 / size) * size - 2 * size - PIXEL / 2
    top = np.ceil(y1 / size) * size + 2 * size + PIXEL / 2
    n_cols = int(np.ceil((x1 + 2 * size - left) / size))
    n_rows = int(np.ceil((top - (y0 - 2 * size)) / size))
    return Affine(PIXEL, 0, left, 0, -PIXEL, top), n_rows * TILE, n_cols * TILE


def ward_labels(wards: gpd.GeoDataFrame, transform, height: int, width: int) -> np.ndarray:
    """Raster of the ward row number plus 1. The value 0 is outside all wards."""
    shapes = [(geom, i + 1) for i, geom in enumerate(wards.geometry)]
    return rio_features.rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, dtype="int32")


def zonal_mean(values: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    """Mean of `values` in each ward. NaN pixels are not counted."""
    ok = (labels > 0) & np.isfinite(values)
    total = np.bincount(labels[ok], weights=values[ok].astype("float64"), minlength=n + 1)[1:]
    count = np.bincount(labels[ok], minlength=n + 1)[1:]
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def shakemap_grids() -> tuple:
    """MMI and PGA (in g) of the ShakeMap on its own longitude and latitude grid."""
    ns = {"s": "http://earthquake.usgs.gov/eqcenter/shakemap"}
    root = ET.parse(ROOT / CFG["sources"]["shakemap_grid"]).getroot()
    if root.attrib["event_id"] != CFG["sources"]["shakemap_event"]:
        raise SystemExit(f"STOP: the ShakeMap grid is for event {root.attrib['event_id']}")
    spec = root.find("s:grid_specification", ns).attrib
    names = [f.attrib["name"] for f in root.findall("s:grid_field", ns)]
    units = {f.attrib["name"]: f.attrib["units"] for f in root.findall("s:grid_field", ns)}
    if units["PGA"] != "%g":
        raise SystemExit(f"STOP: the PGA unit of the ShakeMap is {units['PGA']}, not %g")
    n_lon, n_lat = int(spec["nlon"]), int(spec["nlat"])
    data = np.array(root.find("s:grid_data", ns).text.split(), dtype="float64").reshape(n_lat, n_lon, len(names))
    dx = (float(spec["lon_max"]) - float(spec["lon_min"])) / (n_lon - 1)
    dy = (float(spec["lat_max"]) - float(spec["lat_min"])) / (n_lat - 1)
    # The first row of the grid data is the north edge. Each value is at a grid point.
    transform = Affine(dx, 0, float(spec["lon_min"]) - dx / 2, 0, -dy, float(spec["lat_max"]) + dy / 2)
    info = {"version": root.attrib.get("shakemap_version"), "process_timestamp": root.attrib.get("process_timestamp"),
            "originator": root.attrib.get("shakemap_originator"), "map_status": root.attrib.get("map_status")}
    return data[:, :, names.index("MMI")], data[:, :, names.index("PGA")] / 100.0, transform, info


def to_grid(src: np.ndarray, src_transform, src_crs, transform, height: int, width: int) -> np.ndarray:
    """Bilinear resampling of a raster to the reference grid."""
    out = np.full((height, width), np.nan, dtype="float32")
    reproject(src.astype("float32"), out, src_transform=src_transform, src_crs=src_crs, dst_transform=transform,
              dst_crs=CRS, resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    return out


def download_dem(bounds_lonlat) -> Path:
    """Copernicus DEM GLO-30 tiles from the Planetary Computer, merged into one file."""
    out = RAW / "dem" / "glo30_mosaic.tif"
    if out.exists():
        return out
    import planetary_computer
    import pystac_client
    import requests
    out.parent.mkdir(parents=True, exist_ok=True)
    catalog = pystac_client.Client.open(CFG["sources"]["stac_api"], modifier=planetary_computer.sign_inplace)
    items = list(catalog.search(collections=[CFG["sources"]["dem_collection"]], bbox=list(bounds_lonlat)).items())
    if not items:
        raise SystemExit("STOP: the Planetary Computer returned no Copernicus DEM GLO-30 tile")
    files = []
    for item in items:
        dest = out.parent / f"{item.id}.tif"
        if not dest.exists():
            with requests.get(item.assets["data"].href, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(dest.with_suffix(".part"), "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            dest.with_suffix(".part").replace(dest)
        print(f"DEM tile {item.id}: {dest.stat().st_size / 1e6:.1f} MB", flush=True)
        files.append(dest)
    data, transform = merge(files, bounds=tuple(bounds_lonlat))
    with rasterio.open(files[0]) as src:
        profile = src.profile
    profile.update(driver="GTiff", height=data.shape[1], width=data.shape[2], transform=transform, compress="deflate",
                   predictor=3, tiled=True, bigtiff="IF_SAFER")
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(data)
    return out


def terrain(wards: gpd.GeoDataFrame, transform, height: int, width: int) -> tuple:
    """Elevation (m) and slope (degrees) on the reference grid."""
    left, top = transform.c, transform.f
    west, south, east, north = transform_bounds(CRS, "EPSG:4326", left, top - height * PIXEL, left + width * PIXEL, top)
    bounds = (west - 0.05, south - 0.05, east + 0.05, north + 0.05)
    with rasterio.open(download_dem(bounds)) as src:
        dem = to_grid(src.read(1), src.transform, src.crs, transform, height, width)
    dz_dy, dz_dx = np.gradient(dem, PIXEL)
    slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype("float32")
    return dem, slope


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def milestone_3() -> None:
    wards = load_wards()
    n = len(wards)
    frag = fragility_params()
    district_mix = pd.read_parquet(PROCESSED / "district_mix.parquet")

    transform, height, width = reference_grid(wards)
    labels = ward_labels(wards, transform, height, width)
    print(f"reference grid: {width} x {height} pixels of {PIXEL} m; ward pixels {int((labels > 0).sum()):,}", flush=True)

    mmi, pga, sm_transform, sm_info = shakemap_grids()
    t = pd.DataFrame({"ward_id": wards["ward_id"], "district": wards["district"]})
    t["mmi"] = zonal_mean(to_grid(mmi, sm_transform, "EPSG:4326", transform, height, width), labels, n)
    t["pga"] = zonal_mean(to_grid(pga, sm_transform, "EPSG:4326", transform, height, width), labels, n)
    dem, slope = terrain(wards, transform, height, width)
    t["elevation"] = zonal_mean(dem, labels, n)
    t["slope"] = zonal_mean(slope, labels, n)
    del dem, slope

    # Forecast f: district class mix times the fragility curve at the ward PGA.
    mix = district_mix.loc[t["district"], CLASSES].to_numpy()
    p = np.stack([p_severe(t["pga"].to_numpy(), frag.at[k, "theta"], frag.at[k, "beta"]) for k in CLASSES], axis=1)
    t["forecast_f"] = (mix * p).sum(axis=1)

    t["log_n"] = np.log(wards["n"].to_numpy())
    t["log_area"] = np.log(wards.geometry.area.to_numpy() / 1e6)
    point = wards.geometry.representative_point()
    lonlat = point.to_crs(4326)
    t["lon"], t["lat"] = lonlat.x.to_numpy(), lonlat.y.to_numpy()
    t["point_x"], t["point_y"] = point.x.to_numpy(), point.y.to_numpy()
    if t[FEATURES].isna().any().any():
        raise SystemExit(f"STOP: features with missing values:\n{t[FEATURES].isna().sum()}")

    # Standard score over all wards. The features have no label.
    for c in FEATURES:
        t[f"z_{c}"] = (t[c] - t[c].mean()) / t[c].std(ddof=0)
    t[["ward_id", "district", "point_x", "point_y"] + FEATURES + [f"z_{c}" for c in FEATURES]].to_parquet(
        PROCESSED / "features.parquet", index=False)
    frag.to_csv(PROCESSED / "fragility_params.csv")

    summary = t[FEATURES].describe().T[["min", "25%", "50%", "mean", "75%", "max", "std"]].round(4)
    by_district = t.groupby("district")[["pga", "mmi", "forecast_f", "elevation", "slope"]].mean().round(3)
    by_district = by_district.reindex(CFG["study_area"]["districts"])
    curve = pd.DataFrame({f"p at {a} g": [round(float(p_severe(a, frag.at[k, 'theta'], frag.at[k, 'beta'])), 3)
                                           for k in CLASSES] for a in (0.1, 0.2, 0.3, 0.4, 0.6, 0.8)}, index=CLASSES)
    lines = [
        "# Milestone 3: GEM fragility, forecast f, non-image features",
        "",
        "## Chosen GEM class codes (PGA fragility file, damage state DS3)",
        "",
        "The GEM file has no token for the mortar type and no token for \"low-rise\". The user approved this "
        "selection on 2026-10-08: the resistance level is equal to the code level, no roof token, and the "
        "number of storeys is the most frequent number of storeys of the class in the survey.",
        "",
        md_table(frag.round(4)),
        "",
        "Probability of DS3 or worse:",
        "",
        md_table(curve),
        "",
        "## ShakeMap",
        "",
        f"- Event `{CFG['sources']['shakemap_event']}`, grid version {sm_info['version']}, "
        f"processed {sm_info['process_timestamp']}, originator `{sm_info['originator']}`, status {sm_info['map_status']}.",
        "- The PGA unit in the file is %g. The features use g.",
        "",
        f"## Feature summary ({n} wards, values before the standard score)",
        "",
        md_table(summary),
        "",
        "Units: mmi (MMI), pga (g), elevation (m), slope (degrees), log_n (log of buildings), "
        "log_area (log of km2), lon and lat (degrees).",
        "",
        "## Mean for each district",
        "",
        md_table(by_district),
        "",
        "## Number of dimensions",
        "",
        f"The fixed list of README Section 3 has {len(FEATURES)} non-image features. With the "
        f"{CFG['imagery']['pca_dim']} image features, the ward vector x has "
        f"{len(FEATURES) + CFG['imagery']['pca_dim']} dimensions. README Section 6.1 says 42.",
    ]
    (RESULTS / "m03_features.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    milestone_3()
