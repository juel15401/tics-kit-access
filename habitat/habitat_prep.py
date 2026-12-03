"""Habitat, public-land and seasonal-housing measures for the TICS submission models.

Three things the kit-volume summary listed as not done:
  1. forest cover in place of latitude       NLCD 2021 land cover (30 m), share of each block group's land by class
  2. public land                             PAD-US 3.0 fee lands (USGS), classed by who manages them and for what
  3. seasonal-housing denominator            2020 Census DHC table H5, units "for seasonal, recreational or occasional use"

Outputs (out/habitat/):
  bg_habitat.csv        one row per Wisconsin block group: land-cover shares, public-land shares, seasonal units
  record_public.csv     one row per TICS record picked up in Wisconsin: public-land class of the pickup location
                        (no coordinates are written)
  site_seasonal.csv     one row per collection site: residents and seasonal units within 7.5 miles (block centroids)
  public_land_classes.csv  acres and share of Wisconsin land by public-land class

Rasters are handled with Pillow and numpy only (no GDAL): block groups and public lands are burned onto the NLCD grid
and cross-tabulated.

Usage: python -I habitat_prep.py <with_population.xlsx> <nlcd_wi_5070.tif> <extent.txt> <cb_bg55.shp> <padus.geojson>
                                 <dhc_bg.csv> <dhc_block.csv> <tabblock20.shp> <outdir>
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

XLSX, NLCD, EXTENT, BG_SHP, PADUS, DHC_BG, DHC_BLOCK, BLOCK_SHP, OUT = sys.argv[1:10]
Image.MAX_IMAGE_PIXELS = None
CELL = 30.0
XMIN, YMIN, XMAX, YMAX = map(float, open(EXTENT).read().split())
BUFFER_M = 7.5 * 1609.344

# NLCD classes -> compact codes
LC = {"water": [11, 12], "developed": [21, 22, 23, 24], "barren": [31], "forest_deciduous": [41], "forest_evergreen": [42],
      "forest_mixed": [43], "shrub": [52], "grassland": [71], "pasture": [81], "crops": [82], "woody_wetland": [90],
      "herb_wetland": [95]}
LC_NAMES = list(LC)
# public-land classes (management and main public use). Order = precedence when polygons overlap is by area, not class.
PUB_NAMES = ["none", "public_forest", "wildlife_natural", "park_recreation", "other_public", "tribal", "private_or_closed"]


def pub_class(r):
    """Class a PAD-US fee polygon by who manages it and what it is managed for."""
    if r.Mang_Type == "TRIB":
        return "tribal"
    if r.Mang_Type in ("PVT",) or r.Pub_Access == "XA" or r.Des_Tp == "MIL":
        return "private_or_closed"
    d, loc = r.Des_Tp, (r.Loc_Ds or "")
    if d == "NF" or (d == "LCA" and r.Mang_Type == "LOC") or d == "SRMA" or "Forest" in loc:
        return "public_forest"            # national, state and county forests: multiple use, open to hunting
    if d in ("SCA", "NWR", "RMA", "PCON", "SHCA", "LCA") or any(k in loc for k in ("Wildlife", "Natural Area", "Fish", "WPA")):
        return "wildlife_natural"         # wildlife, fishery and natural areas, refuges: hunting and angling, few facilities
    if d in ("SP", "SREC", "LP", "LREC", "NLS", "WSR", "NCA", "REC", "PPRK", "PREC", "REA", "NP", "NM", "NRA"):
        return "park_recreation"          # parks, recreation areas, trails, lakeshore and riverways: visitor use
    return "other_public"


def to_pix(xs, ys):
    return (np.asarray(xs) - XMIN) / CELL, (YMAX - np.asarray(ys)) / CELL


def burn(arr, geoms, values):
    """Burn polygons into arr, largest first so smaller units overwrite; interior rings are respected."""
    H, W = arr.shape
    order = np.argsort([-g.area for g in geoms])
    for i in order:
        g, v = geoms[i], values[i]
        for poly in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            px, py = to_pix(*poly.exterior.coords.xy)
            x0, x1 = max(int(np.floor(px.min())), 0), min(int(np.ceil(px.max())) + 1, W)
            y0, y1 = max(int(np.floor(py.min())), 0), min(int(np.ceil(py.max())) + 1, H)
            if x1 <= x0 or y1 <= y0:
                continue
            im = Image.new("L", (x1 - x0, y1 - y0), 0)
            dr = ImageDraw.Draw(im)
            dr.polygon(list(zip(px - x0, py - y0)), fill=1)
            for ring in poly.interiors:
                hx, hy = to_pix(*ring.coords.xy)
                dr.polygon(list(zip(hx - x0, hy - y0)), fill=0)
            m = np.asarray(im, dtype=bool)
            arr[y0:y1, x0:x1][m] = v


# ---------------------------------------------------------------- land cover
im = Image.open(NLCD)
print("NLCD", im.size, im.mode)
lc_raw = np.asarray(im)
assert lc_raw.shape == (round((YMAX - YMIN) / CELL), round((XMAX - XMIN) / CELL)), lc_raw.shape
lut = np.full(256, 255, np.uint8)
for i, k in enumerate(LC_NAMES):
    lut[LC[k]] = i
lc = lut[lc_raw]
del lc_raw
H, W = lc.shape

# ---------------------------------------------------------------- block groups and public lands on the same grid
bg = gpd.read_file(BG_SHP)[["GEOID", "ALAND", "geometry"]].to_crs(5070).reset_index(drop=True)
zone = np.zeros((H, W), np.uint16)
burn(zone, list(bg.geometry), list(range(1, len(bg) + 1)))
pad = gpd.read_file(PADUS)
pad["pclass"] = pad.apply(pub_class, axis=1)
pad5070 = pad.to_crs(5070)
pub = np.zeros((H, W), np.uint8)
burn(pub, list(pad5070.geometry), [PUB_NAMES.index(c) for c in pad5070.pclass])

NL, NP_ = len(LC_NAMES) + 1, len(PUB_NAMES)
counts = np.zeros((len(bg) + 1) * NL * NP_, np.int64)
for r0 in range(0, H, 1000):
    z, l, p = zone[r0:r0 + 1000].astype(np.int64), lc[r0:r0 + 1000].astype(np.int64), pub[r0:r0 + 1000].astype(np.int64)
    l[l == 255] = NL - 1                                          # nodata / unclassed
    counts += np.bincount((z * NL * NP_ + l * NP_ + p).ravel(), minlength=counts.size)
counts = counts.reshape(len(bg) + 1, NL, NP_)[1:]                 # drop zone 0 (outside Wisconsin block groups)
water = LC_NAMES.index("water")
land = counts.sum(axis=(1, 2)) - counts[:, water, :].sum(axis=1) - counts[:, NL - 1, :].sum(axis=1)
h = pd.DataFrame({"GEOID": bg.GEOID, "land_pixels": land})
for i, k in enumerate(LC_NAMES):
    if k != "water":
        h[f"frac_{k}"] = counts[:, i, :].sum(axis=1) / np.maximum(land, 1)
h["frac_forest"] = h.frac_forest_deciduous + h.frac_forest_evergreen + h.frac_forest_mixed
h["frac_forest_wet"] = h.frac_forest + h.frac_woody_wetland
landmask = np.ones(NL, bool); landmask[[water, NL - 1]] = False
for j, k in enumerate(PUB_NAMES):
    if k != "none":
        h[f"frac_{k}"] = counts[:, landmask, j].sum(axis=1) / np.maximum(land, 1)
h["frac_public"] = h.frac_public_forest + h.frac_wildlife_natural + h.frac_park_recreation + h.frac_other_public
h["frac_public_hunt"] = h.frac_public_forest + h.frac_wildlife_natural
fo = [LC_NAMES.index(k) for k in ("forest_deciduous", "forest_evergreen", "forest_mixed")]
h["frac_forest_public"] = counts[:, fo, 1:5].sum(axis=(1, 2)) / np.maximum(land, 1)      # forest that is public

# seasonal housing
dhc = pd.read_csv(DHC_BG, dtype={"GEOID": str})
h = h.merge(dhc[["GEOID", "housing_units", "occupied", "vacant", "seasonal"]], on="GEOID", how="left")
h.to_csv(f"{OUT}/bg_habitat.csv", index=False)
tot_land = land.sum()
pc = pd.DataFrame({"class": PUB_NAMES[1:], "acres": [counts[:, landmask, j].sum() * CELL * CELL / 4046.8564 for j in range(1, NP_)]})
pc["pct_of_wisconsin_land"] = pc.acres / (tot_land * CELL * CELL / 4046.8564) * 100
pc.to_csv(f"{OUT}/public_land_classes.csv", index=False)
print(f"block groups {len(h)}; statewide land shares: forest {counts[:, fo, :].sum() / tot_land:.1%}, "
      f"woody wetland {counts[:, LC_NAMES.index('woody_wetland'), :].sum() / tot_land:.1%}")
print(pc.round(1).to_string())
print(h[["frac_forest", "frac_woody_wetland", "frac_developed", "frac_crops", "frac_public", "seasonal"]].describe().round(3).T)
del zone, lc, pub

# ---------------------------------------------------------------- pickup locations: on public land?
main = pd.read_excel(XLSX, sheet_name=0, dtype={"Block": str})
rec = main[(main.block_state == "WI")].dropna(subset=["geocode_X", "geocode_Y"]).copy()
pts = gpd.GeoDataFrame(rec[["record_id", "loc_id"]], geometry=gpd.points_from_xy(rec.geocode_X, rec.geocode_Y), crs=4269).to_crs(5070)
pad5070["poly_acres"] = pad5070.area / 4046.8564
j = gpd.sjoin(pts, pad5070[["pclass", "Mang_Type", "Mang_Name", "Des_Tp", "Unit_Nm", "Pub_Access", "poly_acres", "geometry"]],
              predicate="within", how="left")
j = j.sort_values("poly_acres").drop_duplicates("record_id")          # smallest unit where polygons overlap
j["pclass"] = j.pclass.fillna("none")
out = rec[["record_id", "loc_id", "collected_year", "collected_month", "confirmed_species", "tick_life_stage", "Block"]] \
    .merge(j[["record_id", "pclass", "Mang_Type", "Mang_Name", "Des_Tp", "Unit_Nm", "Pub_Access"]], on="record_id")
out["GEOID"] = out.Block.str[:12]
out["lat_band"] = pd.cut(rec.set_index("record_id").geocode_Y.reindex(out.record_id).values, [0, 44, 45.5, 90],
                         labels=["South (below 44°N)", "Central", "North (above 45.5°N)"])
out.drop(columns="Block").to_csv(f"{OUT}/record_public.csv", index=False)
print("records", len(out), out.pclass.value_counts().to_dict())

# ---------------------------------------------------------------- seasonal units within 7.5 miles of each collection site
blk = pyogrio.read_dataframe(BLOCK_SHP, columns=["GEOID20", "INTPTLAT20", "INTPTLON20", "POP20", "HOUSING20"], read_geometry=False)
sb = pd.read_csv(DHC_BLOCK, dtype={"GEOID20": str})
blk = blk.merge(sb[["GEOID20", "seasonal", "occupied"]], on="GEOID20", how="left").fillna({"seasonal": 0, "occupied": 0})
bxy = gpd.GeoSeries(gpd.points_from_xy(blk.INTPTLON20.astype(float), blk.INTPTLAT20.astype(float)), crs=4269).to_crs(3071)
tree = cKDTree(np.c_[bxy.x, bxy.y])
loc = main.dropna(subset=["loc_id", "geocode_X"]).drop_duplicates("loc_id")
loc = loc[loc.block_state == "WI"]
lxy = gpd.GeoSeries(gpd.points_from_xy(loc.geocode_X, loc.geocode_Y), crs=4269).to_crs(3071)
pop, seas, occ = blk.POP20.values.astype(float), blk.seasonal.values.astype(float), blk.occupied.values.astype(float)
rows = []
for lid, x, y in zip(loc.loc_id, lxy.x, lxy.y):
    idx = tree.query_ball_point([x, y], BUFFER_M)
    rows.append((lid, pop[idx].sum(), seas[idx].sum(), occ[idx].sum()))
pd.DataFrame(rows, columns=["loc_id", "wi_residents_7p5mi", "wi_seasonal_units_7p5mi", "wi_occupied_units_7p5mi"]) \
    .to_csv(f"{OUT}/site_seasonal.csv", index=False)
print("collection sites with seasonal counts:", len(rows), "| blocks", len(blk), "| seasonal units", int(seas.sum()))
