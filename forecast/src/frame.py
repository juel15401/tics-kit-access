"""Build the authoritative Wisconsin spatial frame: 4,674 Census block groups and the 5 km risk grid.

Everything downstream joins on `cell_id` (5 km grid) or `GEOID` (block group). This script is the
single source of truth for both. Writes to out/.

Usage: python -I src/frame.py <data_dir> <out_dir>
"""
import io, os, sys, zipfile
import numpy as np, pandas as pd, requests
import geopandas as gpd
from shapely.geometry import box

DATA, OUT = sys.argv[1:3]
ALBERS = "EPSG:5070"          # CONUS Albers, metres -> exact 5 km cells
CELL_M = 5000
TIGER = "https://www2.census.gov/geo/tiger/GENZ2024/shp"
CENPOP = "https://www2.census.gov/geo/docs/reference/cenpop2020/blkgrp/CenPop2020_Mean_BG{}.txt"
NEIGHBOURS = ("55", "26", "27", "17", "19")     # WI + MI, MN, IL, IA (demand side for kit access)


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    open(dest, "wb").write(r.content)
    return dest


def shp(name):
    """Download a TIGER cartographic-boundary zip and read the shapefile inside."""
    z = fetch(f"{TIGER}/{name}.zip", f"{DATA}/{name}.zip")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(f"{DATA}/{name}")
    return gpd.read_file(f"{DATA}/{name}/{name}.shp")


# ---------------------------------------------------------------- block groups
bg = shp("cb_2024_55_bg_500k").to_crs(ALBERS)
bg["GEOID"] = bg.GEOID.astype(str)
print(f"block groups from TIGER: {len(bg):,}")

# 2020 population-weighted centroids (the repo's demand side, and our population offset)
pops = []
for fips in NEIGHBOURS:
    p = pd.read_csv(fetch(CENPOP.format(fips), f"{DATA}/CenPop2020_Mean_BG{fips}.txt"),
                    dtype=str, encoding="utf-8-sig")
    p = p.assign(pop=p.POPULATION.astype(float), lat=p.LATITUDE.astype(float), lon=p.LONGITUDE.astype(float))
    p["GEOID"] = p.STATEFP + p.COUNTYFP + p.TRACTCE + p.BLKGRPCE
    pops.append(p[["GEOID", "STATEFP", "COUNTYFP", "pop", "lat", "lon"]])
pops = pd.concat(pops, ignore_index=True)
pops.to_csv(f"{OUT}/bg_pop_centroids_5state.csv", index=False)

wi = pops[pops.STATEFP == "55"].copy()
bg = bg.merge(wi[["GEOID", "pop", "lat", "lon"]], on="GEOID", how="left", validate="1:1")
bg["pop"] = bg["pop"].fillna(0.0)
bg["area_sqmi"] = bg.ALAND / 2.589988e6
bg["density"] = np.where(bg.area_sqmi > 0, bg["pop"] / bg.area_sqmi, 0.0)
# a block group with no population centre (water-only) still needs a location for joins
miss = bg.lat.isna()
if miss.any():
    c = bg.loc[miss].to_crs("EPSG:4326").geometry.representative_point()
    bg.loc[miss, "lon"] = c.x.values; bg.loc[miss, "lat"] = c.y.values
print(f"WI block groups: {len(bg):,}; population {bg['pop'].sum():,.0f}; "
      f"{int(miss.sum())} without a 2020 population centre")

bg[["GEOID", "STATEFP", "COUNTYFP", "TRACTCE", "BLKGRPCE", "pop", "density", "area_sqmi", "lat", "lon", "ALAND", "AWATER"]] \
    .to_csv(f"{OUT}/bg_frame.csv", index=False)
bg[["GEOID", "COUNTYFP", "pop", "density", "lat", "lon", "geometry"]].to_file(f"{OUT}/bg_frame.gpkg", driver="GPKG")

# ---------------------------------------------------------------- 5 km grid
state = shp("cb_2024_us_state_500k")
wi_poly = state[state.STATEFP == "55"].to_crs(ALBERS)
minx, miny, maxx, maxy = wi_poly.total_bounds
x0, y0 = np.floor(minx / CELL_M) * CELL_M, np.floor(miny / CELL_M) * CELL_M
xs = np.arange(x0, maxx + CELL_M, CELL_M)
ys = np.arange(y0, maxy + CELL_M, CELL_M)
cells = [{"ix": i, "iy": j, "geometry": box(x, y, x + CELL_M, y + CELL_M)}
         for j, y in enumerate(ys) for i, x in enumerate(xs)]
grid = gpd.GeoDataFrame(cells, crs=ALBERS)
# keep cells that touch Wisconsin land, and record how much of each is in-state
wiu = wi_poly.geometry.union_all()
grid["land_frac"] = grid.geometry.intersection(wiu).area / grid.geometry.area
grid = grid[grid.land_frac > 0.001].reset_index(drop=True)
grid["cell_id"] = [f"WI5K-{r.ix:03d}-{r.iy:03d}" for r in grid.itertuples()]
cen = grid.geometry.centroid
grid["x_albers"], grid["y_albers"] = cen.x, cen.y
cen_ll = gpd.GeoSeries(cen, crs=ALBERS).to_crs("EPSG:4326")
grid["lon"], grid["lat"] = cen_ll.x.values, cen_ll.y.values
print(f"5 km cells covering Wisconsin: {len(grid):,} "
      f"({grid.land_frac.sum() * 25:,.0f} km2 of land, Wisconsin is ~169,600 km2)")

grid[["cell_id", "ix", "iy", "lon", "lat", "x_albers", "y_albers", "land_frac"]].to_csv(f"{OUT}/grid_5km.csv", index=False)
grid.to_file(f"{OUT}/grid_5km.gpkg", driver="GPKG")

# ---------------------------------------------------------------- crosswalk: block group <-> 5 km cell
# Area-weighted both ways, so a forecast on either frame can be mapped to the other.
inter = gpd.overlay(bg[["GEOID", "pop", "geometry"]], grid[["cell_id", "geometry"]], how="intersection")
inter["area"] = inter.geometry.area
inter["w_bg"] = inter.area / inter.groupby("GEOID").area.transform("sum")      # share of a BG inside a cell
inter["w_cell"] = inter.area / inter.groupby("cell_id").area.transform("sum")  # share of a cell inside a BG
inter["pop_in_piece"] = inter["pop"] * inter.w_bg
inter[["GEOID", "cell_id", "area", "w_bg", "w_cell", "pop_in_piece"]].to_csv(f"{OUT}/xwalk_bg_cell.csv", index=False)
cp = inter.groupby("cell_id").pop_in_piece.sum().rename("pop").reset_index()
cp.to_csv(f"{OUT}/cell_pop.csv", index=False)
print(f"crosswalk rows: {len(inter):,}; population re-assembled on the grid: {cp['pop'].sum():,.0f}")

# ---------------------------------------------------------------- counties (for the DHS Lyme check)
cty = shp("cb_2024_us_county_500k")
cty = cty[cty.STATEFP == "55"].to_crs(ALBERS)
cty[["GEOID", "COUNTYFP", "NAME", "ALAND", "geometry"]].to_file(f"{OUT}/county_frame.gpkg", driver="GPKG")
cty.drop(columns="geometry").to_csv(f"{OUT}/county_frame.csv", index=False)
print(f"counties: {len(cty)}")
