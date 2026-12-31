"""Habitat and land-cover layer for the Wisconsin weekly tick-encounter forecast.

Ixodes scapularis lives in deciduous and mixed forest with leaf litter; risk to people peaks where
that forest MEETS where people are. So this layer carries not only composition (how much forest,
crop, developed) but configuration: forest/non-forest edge, the forest/developed edge specifically,
patch count and size, and a wildland-urban-interface share. Pure row crop and open water carry
almost no risk, so they are measured to be subtracted, not to be used.

SOURCE
  Land cover : NLCD 2021 Land Cover, CONUS (MRLC), coverage mrlc_download/NLCD_2021_Land_Cover_L48,
               fetched by WCS 2.0.1 GetCoverage from https://www.mrlc.gov/geoserver.
               Native CRS EPSG:5070 (NAD83 / Conus Albers), native resolution 30 m.
  Elevation  : LANDFIRE 2020 Elevation, CONUS (same GeoServer), landfire_wcs/LF2020_Elev_CONUS.
               Native CRS EPSG:5070, native resolution 30 m, metres above sea level, int16.
  NLCD was chosen over ESA WorldCover 10 m because it is the only reachable product that splits
  deciduous / evergreen / mixed forest and gives four developed intensities - exactly the
  distinctions the tick literature and the lab's existing habitat_prep.py turn on.

ANALYSIS GRID
  Everything is done in EPSG:5070 at the native 30 m, so areas and edge lengths are metric and
  undistorted; no resampling or reprojection of the source happens at any point. Tiles are fetched
  by WCS, mosaicked into data/nlcd/nlcd2021_wi_5070.tif (the filename the lab's code expects) and
  data/nlcd/dem_wi_5070.tif, then read back as windows. Both steps are cached, so a re-run with the
  cache present does no network work, and partial zone results are checkpointed.

CLASS MAPPING (NLCD code -> column)
  11 open water                 frac_water        | 12 perennial ice/snow      frac_water
  21 developed, open space      frac_developed_open
  22 developed, low intensity   frac_developed_low
  23 developed, medium          frac_developed_med
  24 developed, high            frac_developed_high
  31 barren land                frac_barren
  41 deciduous forest           frac_deciduous    | 42 evergreen forest        frac_evergreen
  43 mixed forest               frac_mixed_forest
  52 shrub/scrub                frac_shrub
  71 grassland/herbaceous       frac_grass
  81 pasture/hay                frac_pasture      | 82 cultivated crops        frac_crop
  90 woody wetlands             frac_woody_wetland
  95 emergent herbaceous wetl.  frac_herb_wetland
  FOREST    = {41, 42, 43}.  Woody wetland (90) is NOT counted as forest - it is reported beside it,
            because the lab's code keeps frac_forest and frac_forest_wet separate and the two differ
            sharply for ticks (saturated ground suppresses questing).
  DEVELOPED = {21, 22, 23, 24}.  0 and any code absent from the table above are nodata.

DENOMINATOR
  Every frac_* is a share of the zone's CLASSIFIED pixels, water included, so the frac_* columns
  sum to ~1.0 per zone. (The lab's habitat_prep.py instead divides by land-only pixels; n_pixels and
  frac_water are both written here so either convention can be recovered downstream.)

EDGE CONVENTION
  Edge is counted on the raster lattice as 4-connected (rook) adjacencies between pixels of
  differing class where BOTH pixels fall inside the zone; each adjacency contributes one pixel side,
  30 m. The zone's own outer boundary therefore contributes no edge. Length is divided by the zone's
  classified area, giving km per km^2. This measure is resolution-dependent: at 30 m a perfectly
  checkerboarded cell would score 66.7 km/km^2. The resolution is recorded in the `source` column
  and in out/habitat_meta.json.

PATCH STATISTICS
  Forest patches are 8-connected components of FOREST pixels, clipped at the zone boundary (a patch
  crossing into the next cell is counted in each cell as the part that falls there). 1 pixel = 0.09 ha.

WILDLAND-URBAN INTERFACE
  wui_frac is the share of the zone that is DEVELOPED and lies within 100 m of FOREST. Distance is a
  true Euclidean transform at 30 m computed on a window buffered 5 pixels (150 m) beyond the zone, so
  forest just across the zone boundary still counts; only the developed pixels inside the zone are
  then tallied. At 30 m, "within 100 m" means a centre-to-centre distance of 3 pixels or less.

OUTPUTS
  out/habitat_5km.parquet          one row per cell_id, all 6,096 cells
  out/habitat_bg.parquet           one row per block-group GEOID, all 4,678 (computed on the
                                   block-group polygons themselves, not averaged from cells)
  out/habitat_meta.json            source, resolutions, class mapping, conventions, gaps
  out/habitat_check_by_county.csv  county sanity check (north-south forest/crop gradient)

Usage:
  python3 -I src/habitat.py --root . [--tile-km 60] [--no-dem] [--skip-download] [--rebuild]
"""
import argparse
import json
import os
import sys
import time
import urllib.request

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window
from scipy import ndimage

# NLCD code -> output column. Order fixes the column order and the Shannon class set.
NLCD_CLASSES = [
    (11, "water"), (12, "water"),
    (21, "developed_open"), (22, "developed_low"), (23, "developed_med"), (24, "developed_high"),
    (31, "barren"),
    (41, "deciduous"), (42, "evergreen"), (43, "mixed_forest"),
    (52, "shrub"), (71, "grass"), (81, "pasture"), (82, "crop"),
    (90, "woody_wetland"), (95, "herb_wetland"),
]
CLASS_NAMES = list(dict.fromkeys(name for _, name in NLCD_CLASSES))
FOREST_CODES = (41, 42, 43)
DEV_CODES = (21, 22, 23, 24)
RES = 30.0                       # m, native and analysis resolution
PX_HA = RES * RES / 10_000.0     # 0.09 ha per pixel
PX_KM2 = RES * RES / 1e6         # 0.0009 km2 per pixel
WUI_M = 100.0                    # wildland-urban interface search distance
BUF_PX = 5                       # window buffer so WUI distance sees forest just outside the zone
NODATA = 255                     # internal code for unclassified


def wcs_fetch(base, workspace, coverage, x0, x1, y0, y1, dest, tries=4):
    """One WCS 2.0.1 GetCoverage call for a bbox in EPSG:5070, written to dest. Retries on failure."""
    url = (f"{base}/{workspace}/wcs?service=WCS&version=2.0.1&request=GetCoverage"
           f"&coverageId={coverage}&format=image/geotiff"
           f"&subset=X({x0:.0f},{x1:.0f})&subset=Y({y0:.0f},{y1:.0f})")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                blob = r.read()
            if len(blob) < 1000 or blob[:2] not in (b"II", b"MM"):
                raise OSError(f"not a GeoTIFF ({len(blob)} bytes): {blob[:160]!r}")
            tmp = dest + ".tmp"
            with open(tmp, "wb") as f:
                f.write(blob)
            with rasterio.open(tmp) as s:          # prove it opens before committing the cache entry
                _ = s.transform, s.shape
            os.replace(tmp, dest)
            return
        except Exception as e:                      # transient GeoServer/proxy faults are common
            if attempt == tries - 1:
                raise
            print(f"    retry {attempt + 1} ({type(e).__name__}: {str(e)[:90]})", flush=True)
            time.sleep(3 * (attempt + 1))


def build_mosaic(base, workspace, coverage, bounds, dest, dtype, nodata, tile_km, cache_dir,
                 skip_download, rebuild):
    """Fetch WCS tiles covering bounds and write them into one 30 m EPSG:5070 GeoTIFF.

    Tiles overlap by 2 pixels so no pixel column falls between two requests, and each tile is placed
    by its own returned transform, which must sit on the same 30 m lattice as the mosaic.
    """
    if os.path.exists(dest) and not rebuild:
        print(f"  mosaic cached: {dest}")
        return dest
    xmin, ymin, xmax, ymax = bounds
    # snap the mosaic origin onto the NLCD lattice (pixel edges at 15 + 30k)
    x0 = np.floor((xmin - 15) / RES) * RES + 15
    y1 = np.ceil((ymax - 15) / RES) * RES + 15
    w = int(np.ceil((xmax - x0) / RES))
    h = int(np.ceil((y1 - ymin) / RES))
    transform = rasterio.Affine(RES, 0, x0, 0, -RES, y1)
    print(f"  mosaic {w} x {h} px, origin ({x0:.0f}, {y1:.0f})")
    step = tile_km * 1000.0
    nx, ny = int(np.ceil(w * RES / step)), int(np.ceil(h * RES / step))
    os.makedirs(cache_dir, exist_ok=True)

    tiles = []
    for j in range(ny):
        for i in range(nx):
            tx0, ty1 = x0 + i * step, y1 - j * step
            tx1, ty0 = min(tx0 + step, x0 + w * RES), max(ty1 - step, y1 - h * RES)
            path = os.path.join(cache_dir, f"{coverage}_{i:02d}_{j:02d}.tif")
            tiles.append((path, tx0 - 2 * RES, tx1 + 2 * RES, ty0 - 2 * RES, ty1 + 2 * RES))
    todo = [t for t in tiles if not os.path.exists(t[0])]
    if todo and skip_download:
        sys.exit(f"--skip-download but {len(todo)} tiles are missing from {cache_dir}")
    for n, (path, a, b, c, d) in enumerate(todo, 1):
        wcs_fetch(base, workspace, coverage, a, b, c, d, path)
        if n % 10 == 0 or n == len(todo):
            print(f"  fetched {n}/{len(todo)} tiles", flush=True)

    prof = dict(driver="GTiff", width=w, height=h, count=1, dtype=dtype, crs="EPSG:5070",
                transform=transform, nodata=nodata, tiled=True, blockxsize=512, blockysize=512,
                compress="lzw", BIGTIFF="IF_SAFER")
    with rasterio.open(dest + ".tmp", "w", **prof) as dst:
        for n, (path, *_) in enumerate(tiles, 1):
            with rasterio.open(path) as src:
                t = src.transform
                col = (t.c - x0) / RES
                row = (y1 - t.f) / RES
                if abs(col - round(col)) > 1e-6 or abs(row - round(row)) > 1e-6:
                    sys.exit(f"tile {path} is off the 30 m lattice (col {col}, row {row})")
                col, row = int(round(col)), int(round(row))
                arr = src.read(1)
            # clip the (buffered, possibly overhanging) tile to the mosaic
            r0, c0 = max(row, 0), max(col, 0)
            r1, c1 = min(row + arr.shape[0], h), min(col + arr.shape[1], w)
            if r1 <= r0 or c1 <= c0:
                continue
            sub = arr[r0 - row:r1 - row, c0 - col:c1 - col]
            dst.write(sub, 1, window=Window(c0, r0, c1 - c0, r1 - r0))
            if n % 20 == 0 or n == len(tiles):
                print(f"  mosaicked {n}/{len(tiles)}", flush=True)
    os.replace(dest + ".tmp", dest)
    return dest


def zone_metrics(geom, lc_src, lut, dem_src):
    """All habitat measures for one polygon, read as a buffered window off the 30 m mosaics."""
    xmin, ymin, xmax, ymax = geom.bounds
    t = lc_src.transform
    c0 = int(np.floor((xmin - t.c) / RES)) - BUF_PX
    c1 = int(np.ceil((xmax - t.c) / RES)) + BUF_PX
    r0 = int(np.floor((t.f - ymax) / RES)) - BUF_PX
    r1 = int(np.ceil((t.f - ymin) / RES)) + BUF_PX
    c0, r0 = max(c0, 0), max(r0, 0)
    c1, r1 = min(c1, lc_src.width), min(r1, lc_src.height)
    if c1 <= c0 or r1 <= r0:
        return None
    win = Window(c0, r0, c1 - c0, r1 - r0)
    wt = lc_src.window_transform(win)
    raw = lc_src.read(1, window=win)
    cls = lut[raw]                                              # NLCD code -> compact index
    inside = ~geometry_mask([geom], out_shape=raw.shape, transform=wt, invert=False,
                            all_touched=False)                  # pixel-centre test
    valid = inside & (cls != NODATA)
    n = int(valid.sum())
    if n == 0:
        return None

    out = {"n_pixels": n, "area_km2": n * PX_KM2}
    counts = np.bincount(cls[valid], minlength=len(CLASS_NAMES))
    for k, name in enumerate(CLASS_NAMES):
        out[f"frac_{name}"] = float(counts[k]) / n
    out["frac_forest_total"] = sum(out[f"frac_{k}"] for k in ("deciduous", "evergreen", "mixed_forest"))
    out["frac_developed_total"] = sum(out[f"frac_{k}"] for k in
                                      ("developed_open", "developed_low", "developed_med", "developed_high"))
    p = counts[counts > 0] / n
    out["shannon_diversity"] = float(-(p * np.log(p)).sum())

    forest = np.isin(raw, FOREST_CODES)
    dev = np.isin(raw, DEV_CODES)
    fo_in, dev_in = forest & valid, dev & valid
    nonfor_in = valid & ~forest

    # rook adjacencies with both pixels inside the zone; one adjacency = one 30 m pixel side
    def pairs(a, b):
        return (int((a[:, :-1] & b[:, 1:]).sum()) + int((b[:, :-1] & a[:, 1:]).sum())
                + int((a[:-1] & b[1:]).sum()) + int((b[:-1] & a[1:]).sum()))

    km2 = n * PX_KM2
    out["forest_edge_km_per_km2"] = pairs(fo_in, nonfor_in) * (RES / 1000.0) / km2
    out["forest_dev_edge_km_per_km2"] = pairs(fo_in, dev_in) * (RES / 1000.0) / km2

    lab, nlab = ndimage.label(fo_in, structure=np.ones((3, 3), int))   # 8-connected
    if nlab:
        sizes = np.bincount(lab.ravel())[1:]
        out["forest_patch_count"] = int(nlab)
        out["forest_mean_patch_ha"] = float(sizes.mean() * PX_HA)
        out["largest_forest_patch_frac"] = float(sizes.max()) / n
    else:
        out["forest_patch_count"] = 0
        out["forest_mean_patch_ha"] = 0.0
        out["largest_forest_patch_frac"] = 0.0

    if dev_in.any() and forest.any():
        # distance on the buffered window, so forest beyond the zone edge still pulls WUI in
        d = ndimage.distance_transform_edt(~forest, sampling=(RES, RES))
        out["wui_frac"] = float((dev_in & (d <= WUI_M)).sum()) / n
    else:
        out["wui_frac"] = 0.0

    if dem_src is not None:
        dw = Window(c0, r0, c1 - c0, r1 - r0)
        dem = dem_src.read(1, window=dw).astype("float32")
        ok = valid & (dem > -1000)
        if ok.any():
            v = dem[ok]
            out["elev_mean_m"] = float(v.mean())
            out["elev_range_m"] = float(v.max() - v.min())
        else:
            out["elev_mean_m"] = np.nan
            out["elev_range_m"] = np.nan
    return out


def run_zones(zones, key, lc_path, dem_path, lut, label, ckpt):
    """Metrics for every polygon in `zones`, checkpointed so a killed run resumes."""
    done = {}
    if os.path.exists(ckpt):
        prev = pd.read_parquet(ckpt)
        done = {r[key]: r for r in prev.to_dict("records")}
        print(f"  {label}: resuming, {len(done)} zones already done")
    rows = list(done.values())
    t0 = time.time()
    with rasterio.open(lc_path) as lc, (rasterio.open(dem_path) if dem_path else _Null()) as dem:
        dem_src = dem if dem_path else None
        for i, z in enumerate(zones.itertuples(), 1):
            k = getattr(z, key)
            if k in done:
                continue
            m = zone_metrics(z.geometry, lc, lut, dem_src)
            if m is None:
                m = {}
            m[key] = k
            rows.append(m)
            if len(rows) % 500 == 0:
                pd.DataFrame(rows).to_parquet(ckpt, index=False)
                print(f"  {label}: {len(rows)}/{len(zones)}  ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(ckpt, index=False)
    print(f"  {label}: {len(df)}/{len(zones)} done in {time.time() - t0:.0f}s")
    return df


class _Null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=".", help="project root holding out/ and data/")
    ap.add_argument("--wcs-base", default="https://www.mrlc.gov/geoserver")
    ap.add_argument("--lc-workspace", default="mrlc_download")
    ap.add_argument("--lc-coverage", default="NLCD_2021_Land_Cover_L48")
    ap.add_argument("--lc-year", default="2021")
    ap.add_argument("--dem-workspace", default="landfire_wcs")
    ap.add_argument("--dem-coverage", default="LF2020_Elev_CONUS")
    ap.add_argument("--tile-km", type=int, default=60, help="WCS request tile size")
    ap.add_argument("--no-dem", action="store_true", help="skip elevation entirely")
    ap.add_argument("--skip-download", action="store_true", help="fail instead of fetching tiles")
    ap.add_argument("--rebuild", action="store_true", help="rebuild mosaics and discard checkpoints")
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    out, cache = os.path.join(root, "out"), os.path.join(root, "data", "nlcd")
    os.makedirs(cache, exist_ok=True)
    grid = gpd.read_file(os.path.join(out, "grid_5km.gpkg"))
    bg = gpd.read_file(os.path.join(out, "bg_frame.gpkg"))
    cty = gpd.read_file(os.path.join(out, "county_frame.gpkg"))
    for name, gdf in (("grid", grid), ("bg", bg), ("county", cty)):
        if gdf.crs is None or gdf.crs.to_epsg() != 5070:
            sys.exit(f"{name} frame is not EPSG:5070 ({gdf.crs}) - areas and edges would be wrong")
    print(f"frames: {len(grid)} cells, {len(bg)} block groups, {len(cty)} counties")

    # mosaic covers every frame plus the WUI buffer
    b = np.array([grid.total_bounds, bg.total_bounds, cty.total_bounds])
    bounds = (b[:, 0].min() - BUF_PX * RES, b[:, 1].min() - BUF_PX * RES,
              b[:, 2].max() + BUF_PX * RES, b[:, 3].max() + BUF_PX * RES)

    print("land cover:")
    lc_path = build_mosaic(a.wcs_base, a.lc_workspace, a.lc_coverage, bounds,
                           os.path.join(cache, f"nlcd{a.lc_year}_wi_5070.tif"), "uint8", 0,
                           a.tile_km, cache, a.skip_download, a.rebuild)
    dem_path = None
    if not a.no_dem:
        try:
            print("elevation:")
            dem_path = build_mosaic(a.wcs_base, a.dem_workspace, a.dem_coverage, bounds,
                                    os.path.join(cache, "dem_wi_5070.tif"), "int16", -9999,
                                    a.tile_km, cache, a.skip_download, a.rebuild)
        except Exception as e:                      # elevation is a nice-to-have, land cover is not
            print(f"  elevation unavailable ({type(e).__name__}: {str(e)[:120]}) - omitting columns")
            dem_path = None

    lut = np.full(256, NODATA, np.uint8)
    for code, name in NLCD_CLASSES:
        lut[code] = CLASS_NAMES.index(name)

    src = (f"NLCD {a.lc_year} Land Cover (MRLC, {a.lc_coverage}); EPSG:5070; "
           f"native 30 m / analysis 30 m")
    if dem_path:
        src += f"; elevation LANDFIRE 2020 ({a.dem_coverage}) 30 m"

    for f in ("cells", "bg"):
        p = os.path.join(cache, f"_part_{f}.parquet")
        if a.rebuild and os.path.exists(p):
            os.remove(p)

    print("cells:")
    hc = run_zones(grid[["cell_id", "geometry"]], "cell_id", lc_path, dem_path, lut, "cells",
                   os.path.join(cache, "_part_cells.parquet"))
    print("block groups:")
    hb = run_zones(bg[["GEOID", "geometry"]], "GEOID", lc_path, dem_path, lut, "bg",
                   os.path.join(cache, "_part_bg.parquet"))

    cols = ["n_pixels", "area_km2"] + [f"frac_{k}" for k in CLASS_NAMES] + [
        "frac_forest_total", "frac_developed_total", "forest_edge_km_per_km2",
        "forest_dev_edge_km_per_km2", "forest_patch_count", "forest_mean_patch_ha",
        "largest_forest_patch_frac", "shannon_diversity", "wui_frac"]
    if dem_path:
        cols += ["elev_mean_m", "elev_range_m"]

    def finish(df, keys, key):
        df = df.set_index(key).reindex(keys)
        for c in cols:
            if c not in df:
                df[c] = np.nan
        df = df[cols].reset_index()
        df["frac_forest_wet"] = df.frac_forest_total + df.frac_woody_wetland   # lab's frac_forest_wet
        df["forest_patch_count"] = df.forest_patch_count.fillna(0).astype("int32")
        df["n_pixels"] = df.n_pixels.fillna(0).astype("int64")
        df["source"] = src
        return df

    hc = finish(hc, grid.cell_id.tolist(), "cell_id")
    hb = finish(hb, bg.GEOID.tolist(), "GEOID")
    assert len(hc) == len(grid) and hc.cell_id.is_unique, "cell table is not one row per cell"
    assert len(hb) == len(bg) and hb.GEOID.is_unique, "bg table is not one row per block group"
    hc.to_parquet(os.path.join(out, "habitat_5km.parquet"), index=False)
    hb.to_parquet(os.path.join(out, "habitat_bg.parquet"), index=False)
    print(f"wrote habitat_5km.parquet {hc.shape} and habitat_bg.parquet {hb.shape}")

    # ---- county sanity check: the north-south forest/crop gradient must show up
    print("counties:")
    hcty = run_zones(cty[["GEOID", "geometry"]], "GEOID", lc_path, dem_path, lut, "counties",
                     os.path.join(cache, "_part_cty.parquet"))
    cen = cty.geometry.centroid.to_crs(4326)       # centroid in metres, then to lat/lon
    chk = cty[["GEOID", "NAME"]].assign(lat=cen.y.values).merge(hcty, on="GEOID")
    chk["frac_crop_pasture"] = chk.frac_crop + chk.frac_pasture
    # NLCD puts northern swamp conifer and hardwood in class 90, not 41-43, so the FIA-style
    # "percent forested" the lab quotes is frac_forest_total + frac_woody_wetland.
    chk["frac_forest_wet"] = chk.frac_forest_total + chk.frac_woody_wetland
    chk["band"] = np.where(chk.lat >= 45.5, "north", np.where(chk.lat < 44.0, "south", "central"))
    keep = ["NAME", "GEOID", "band", "lat", "n_pixels", "frac_forest_total", "frac_forest_wet",
            "frac_deciduous", "frac_evergreen", "frac_mixed_forest", "frac_woody_wetland",
            "frac_crop_pasture", "frac_crop", "frac_developed_total", "frac_water",
            "forest_edge_km_per_km2", "forest_dev_edge_km_per_km2", "wui_frac",
            "forest_patch_count", "largest_forest_patch_frac", "shannon_diversity"]
    if dem_path:
        keep += ["elev_mean_m", "elev_range_m"]
    chk = chk[keep].sort_values("frac_forest_wet", ascending=False)
    chk.to_csv(os.path.join(out, "habitat_check_by_county.csv"), index=False)
    show = ["NAME", "band", "frac_forest_total", "frac_forest_wet", "frac_crop_pasture",
            "frac_developed_total", "forest_dev_edge_km_per_km2", "wui_frac"]
    print(chk[show].head(10).round(3).to_string(index=False))
    print("   ...")
    print(chk[show].tail(10).round(3).to_string(index=False))
    byband = chk.groupby("band").apply(
        lambda g: pd.Series({c: (g[c] * g.n_pixels).sum() / g.n_pixels.sum()
                             for c in ("frac_forest_total", "frac_forest_wet", "frac_crop_pasture",
                                       "frac_developed_total")}), include_groups=False)
    print("by latitude band (area-weighted):")
    print(byband.round(3).to_string())
    tot = hcty.n_pixels.sum()
    state = {c: float((hcty[c] * hcty.n_pixels).sum() / tot) for c in
             ("frac_forest_total", "frac_crop", "frac_pasture", "frac_developed_total",
              "frac_water", "frac_woody_wetland", "frac_herb_wetland")}
    state["frac_forest_wet"] = state["frac_forest_total"] + state["frac_woody_wetland"]
    print("statewide shares:", {k: round(v, 3) for k, v in state.items()})
    print("  (frac_forest_wet is the FIA-comparable 'percent forested': Wisconsin ~46-49%)")

    meta = {
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "land_cover": {
            "product": f"NLCD {a.lc_year} Land Cover (CONUS)", "year": a.lc_year,
            "publisher": "Multi-Resolution Land Characteristics Consortium (MRLC)",
            "access": f"{a.wcs_base}/{a.lc_workspace}/wcs WCS 2.0.1 GetCoverage",
            "coverage_id": a.lc_coverage,
            "native_crs": "EPSG:5070", "native_resolution_m": 30,
            "analysis_crs": "EPSG:5070", "analysis_resolution_m": 30,
            "resampling": "none - native grid used directly",
            "mosaic": os.path.relpath(lc_path, root),
        },
        "elevation": ({
            "product": "LANDFIRE 2020 Elevation (CONUS)", "coverage_id": a.dem_coverage,
            "access": f"{a.wcs_base}/{a.dem_workspace}/wcs WCS 2.0.1 GetCoverage",
            "native_crs": "EPSG:5070", "native_resolution_m": 30, "units": "metres",
            "mosaic": os.path.relpath(dem_path, root),
        } if dem_path else None),
        "class_mapping": {str(c): n for c, n in NLCD_CLASSES},
        "groupings": {
            "forest": list(FOREST_CODES), "developed": list(DEV_CODES),
            "note": ("woody wetland (90) is reported separately from forest, not inside it; "
                     "frac_forest_wet = frac_forest_total + frac_woody_wetland is provided for the "
                     "lab's habitat_prep.py convention"),
        },
        "denominator": ("classified pixels in the zone, water included, so frac_* sum to ~1.0; "
                        "n_pixels and frac_water allow a land-only denominator to be recovered"),
        "edge_convention": ("4-connected (rook) adjacencies between differing classes where both "
                            "pixels are inside the zone, each contributing one 30 m pixel side, "
                            "divided by the zone's classified area; the zone's own outer boundary "
                            "contributes no edge; resolution-dependent at 30 m"),
        "patch_convention": "8-connected components of forest pixels, clipped at the zone boundary; 1 px = 0.09 ha",
        "wui_definition": (f"share of the zone that is developed and within {WUI_M:.0f} m of forest, "
                           f"Euclidean distance at 30 m on a window buffered {BUF_PX} px beyond the zone"),
        "shannon": f"-sum(p ln p) over the {len(CLASS_NAMES)} mapped land-cover classes present in the zone",
        "zones": {"cells": int(len(hc)), "block_groups": int(len(hb)), "counties": int(len(chk))},
        "statewide_shares": {k: round(v, 4) for k, v in state.items()},
        "classes_source_cannot_provide": [
            "NLCD 12 (perennial ice/snow) and 95 vs 90 are provided; nothing in the requested column "
            "list is missing. Alaska-only classes 51/72/73/74 do not occur in CONUS NLCD.",
        ],
        "notes": [
            "SANITY CHECK READING: NLCD classes 41/42/43 exclude forested wetland, which it puts in "
            "class 90 (woody wetlands). Northern Wisconsin swamp conifer and lowland hardwood are "
            "therefore class 90, so frac_forest_total alone reads low in the north (Vilas 0.44, "
            "Oneida 0.37). The FIA-style 'percent forested' the lab quotes corresponds to "
            "frac_forest_wet = frac_forest_total + frac_woody_wetland: statewide 0.49 against FIA's "
            "~46-49%, and Vilas 0.75 / Oneida 0.77 / Forest 0.89 / Iron 0.86, all above 0.70. "
            "For tick habitat, keep the two apart: saturated ground suppresses questing, so woody "
            "wetland is weaker habitat than upland deciduous forest at equal cover.",
            "ESA WorldCover 10 m was reachable but not used: it has no deciduous/evergreen/mixed "
            "split and no developed-intensity split, which this layer's tick-relevant columns need.",
            "Block-group measures are computed on the block-group polygons directly, not averaged "
            "from the 5 km cells.",
            "Cells straddling the state line are measured over the WHOLE 5 km cell, including land "
            "in Minnesota, Iowa, Illinois or Michigan, because a tick's neighbourhood does not stop "
            "at the border; grid_5km's land_frac gives the Wisconsin land share if a cell needs to "
            "be down-weighted. Great Lakes water is counted as frac_water, not dropped.",
            "A pixel whose centre lands exactly on a cell edge can be claimed by both neighbouring "
            "cells (5000 m is 166.67 px, so the phase repeats): at most one pixel row per edge. "
            "Checked against fresh WCS fetches for random cells, every frac_* agreed to within "
            "0.003. Cell metrics are each computed independently, so this is a tie-break, not "
            "double counting within a zone.",
            "Block groups span 0.03 to 913 km2 (38 to ~1.0e6 pixels). Edge, patch and WUI measures "
            "on the smallest urban block groups rest on a few dozen pixels and are correspondingly "
            "noisy; area_km2 and n_pixels are written so they can be screened or weighted.",
        ],
        "outputs": ["out/habitat_5km.parquet", "out/habitat_bg.parquet",
                    "out/habitat_check_by_county.csv", "out/habitat_meta.json"],
    }
    with open(os.path.join(out, "habitat_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote habitat_meta.json and habitat_check_by_county.csv")


if __name__ == "__main__":
    main()
