"""Kit-volume effort measures for the TICS submission models (2025 kit-tracking data).

An earlier model used distance to the NEAREST kit site and counted every site equally,
because only kit totals were known. The tracking file gives kits sent to each of 36 physical locations in 2025
(25 Marshfield Clinic sites, 7 parks, 4 community boxes; places with at least 10 kits). This script turns those counts
into per-block-group and per-collection-site measures of kit access:

  kit access (gravity)   A_i = sum_j K_j * w(d_ij)            kits within reach, down-weighted by distance
  site access (unweighted) S_i = sum_j w(d_ij)                the same kernel with every site counted equally
  kits per resident (E2SFCA) C_i = sum_j [K_j / sum_k P_k w(d_kj)] * w(d_ij) * 1000
                                                               kits per 1,000 residents competing for them

K_j = kits sent to site j, d = great-circle miles (floored at 1 mile, as in the October model), w = a power or
half-distance kernel (a grid of each is written; the model script picks by AIC). P_k = 2020 block-group population;
the E2SFCA demand side includes block groups in MI, MN, IL and IA so border sites (MMC-Dickinson is in Iron Mountain,
Michigan) are not credited with too few residents.

Block groups, tick counts and the October distances are read from the October 21 model input, so every model in the
comparison uses the same 4,674 block groups and the same outcome.

Usage: python -I kit_volume_prep.py <with_population.xlsx> <tracking.csv> <oct21 distribution_sites.csv>
                                    <new_site_coordinates.csv> <oct21 bg_model_input.csv> <census_dir> <outdir>
"""
import sys

import numpy as np
import pandas as pd

XLSX, TRACK, OLD_SITES, NEW_COORDS, BG_IN, CENSUS, OUT = sys.argv[1:8]
MCRI = (-90.1718, 44.6688)
# tracking-file names that differ from the site-coordinate file
CROSSWALK = {"MMC-WI Rapids": "MMC-Wisconsin Rapids", "MMC-Colby/Abbotsford": "MMC-Colby Abbotsford",
             "MMC-Cornell Center": "MMC-Cornell", "MMC-Eagle River Center": "MMC-Eagle River",
             "MMC-Rhinelander Center": "MMC-Rhinelander"}
TYPE = {"Clinic": "Marshfield Clinic", "Parks_and_Rec": "Park", "Community_box": "Community box"}
POWERS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]          # w = d^-b
HALVES = [5, 7.5, 10, 15, 20, 30, 50]             # w = 2^(-d/h), h in miles
D0 = 1.0                                          # distance floor, miles


def miles(lon, lat, lon0, lat0):
    lon, lat, lon0, lat0 = map(np.radians, (lon, lat, lon0, lat0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


def dmat(lon, lat, sites):
    """n x n_sites matrix of miles, floored at D0."""
    return np.maximum(np.column_stack([miles(np.asarray(lon), np.asarray(lat), x, y)
                                       for x, y in zip(sites.lon, sites.lat)]), D0)


KERNELS = {f"pow{str(b).replace('.', 'p')}": (lambda d, b=b: d ** -b) for b in POWERS}
KERNELS |= {f"half{str(h).replace('.', 'p')}": (lambda d, h=h: 2.0 ** (-d / h)) for h in HALVES}

# ---------------------------------------------------------------- site table
t = pd.read_csv(TRACK)
t["site"] = t.Location.str.strip()
t["geocode_name"] = t.site.replace(CROSSWALK)
old = pd.read_csv(OLD_SITES).rename(columns={"site": "geocode_name"})
old["coord_source"] = np.where(old["type"] == "Marshfield Clinic", "MCRI site coordinates",
                               "OpenStreetMap Nominatim, 2026-10-21")
new = pd.read_csv(NEW_COORDS).rename(columns={"site": "geocode_name"})
coords = pd.concat([old[["geocode_name", "lon", "lat", "coord_source"]],
                    new[["geocode_name", "lon", "lat", "coord_source"]]])
assert not coords.geocode_name.duplicated().any()
sites = t.merge(coords, on="geocode_name", how="left", validate="1:1")
assert sites.lon.notna().all(), sites[sites.lon.isna()].site.tolist()
clin_old = set(old.loc[old["type"] == "Marshfield Clinic", "geocode_name"])
assert clin_old == set(sites.loc[sites.Type == "Clinic", "geocode_name"]), "clinic lists differ"
sites["type"] = sites.Type.map(TYPE)
sites["kits"] = sites.Kits_sent.astype(int)
sites["d_mcri"] = miles(sites.lon, sites.lat, *MCRI)
sites["in_wisconsin"] = ~sites.site.eq("MMC-Dickinson")       # Iron Mountain, Michigan
sites = sites[["site", "geocode_name", "type", "kits", "lon", "lat", "d_mcri", "in_wisconsin", "coord_source"]]
sites.to_csv(f"{OUT}/kit_sites_2025.csv", index=False)
print(f"sites: {len(sites)}; kits located: {sites.kits.sum():,}")
print(sites.groupby("type").kits.agg(["size", "sum"]))
K = sites.kits.values.astype(float)

# ---------------------------------------------------------------- block groups (October 21 model input)
bg = pd.read_csv(BG_IN, dtype={"GEOID": str, "STATEFP": str, "COUNTYFP": str, "TRACTCE": str, "BLKGRPCE": str})
Dbg = dmat(bg.lon, bg.lat, sites)
bg["d_any"] = Dbg.min(axis=1)
bg["nearest_site"] = sites.site.values[Dbg.argmin(axis=1)]
bg["nearest_site_kits"] = K[Dbg.argmin(axis=1)]

# demand side for kits per resident: Wisconsin plus neighboring states' block-group population centers
dem = [bg[["pop", "lat", "lon"]]]
for fips in ("26", "27", "17", "19"):
    n = pd.read_csv(f"{CENSUS}/CenPop2020_Mean_BG{fips}.txt", dtype=str, encoding="utf-8-sig")
    n = n.assign(pop=n.POPULATION.astype(float), lat=n.LATITUDE.astype(float), lon=n.LONGITUDE.astype(float))
    dem.append(n.loc[n["pop"] > 0, ["pop", "lat", "lon"]])
dem = pd.concat(dem, ignore_index=True)
Ddem = dmat(dem.lon, dem.lat, sites)
print(f"demand block groups: {len(dem):,} ({len(bg):,} in Wisconsin)")

# ---------------------------------------------------------------- collection sites (7.5-mile buffer rates)
main = pd.read_excel(XLSX, sheet_name=0, dtype={"Block": str})
xy = main.dropna(subset=["loc_id"]).drop_duplicates("loc_id").set_index("loc_id")[["geocode_X", "geocode_Y"]]
b = pd.read_excel(XLSX, sheet_name="By_7.5mi_buffer", header=2).set_index("loc_id").join(xy)
b = b[(b.state == "WI") & (b.buffer_pop >= 1000)].dropna(subset=["geocode_X"]).copy()
b["rate_all"] = b.n_ticks_per_1000_pop
b["rate_2025"] = b.buf_n_2025 / b.buffer_pop * 1000
b["rate_2024"] = b.buf_n_2024 / b.buffer_pop * 1000
Db = dmat(b.geocode_X, b.geocode_Y, sites)
b["d_any"] = Db.min(axis=1)
b["d_mcri"] = miles(b.geocode_X, b.geocode_Y, *MCRI)

P = dem["pop"].values
keep = sites.in_wisconsin.values
site_rows = []
for name, w in KERNELS.items():
    Wbg, Wb, Wdem = w(Dbg), w(Db), w(Ddem)
    demand = (P[:, None] * Wdem).sum(axis=0)                          # weighted residents competing at each site
    R = K / demand                                                    # kits per weighted resident, by site
    for df, W in ((bg, Wbg), (b, Wb)):
        df[f"ak_{name}"] = W @ K                                      # kit access (gravity)
        df[f"as_{name}"] = W.sum(axis=1)                              # site access, every site equal
        df[f"ac_{name}"] = W @ R * 1000                               # kits per 1,000 residents (E2SFCA)
        df[f"sc_{name}"] = W @ (1 / demand) * 1e6                     # sites per million residents: E2SFCA with K = 1
    # sensitivity: MMC-Dickinson (Iron Mountain, Michigan) dropped as a source
    bg[f"acwi_{name}"] = Wbg[:, keep] @ R[keep] * 1000
    site_rows.append(pd.DataFrame({"kernel": name, "site": sites.site, "weighted_residents": demand,
                                   "kits_per_1000_weighted_residents": R * 1000}))
pd.concat(site_rows).to_csv(f"{OUT}/site_demand_by_kernel.csv", index=False)

# population potential around each block group / collection site (same kernels), in chunks to bound memory
def potential(lon, lat):
    out = {k: np.empty(len(lon)) for k in KERNELS}
    lon, lat = np.asarray(lon), np.asarray(lat)
    for i in range(0, len(lon), 400):
        D = np.maximum(miles(lon[i:i + 400, None], lat[i:i + 400, None], dem.lon.values[None, :], dem.lat.values[None, :]), D0)
        for k, w in KERNELS.items():
            out[k][i:i + 400] = w(D) @ P
    return out
for df, (lo, la) in ((bg, (bg.lon, bg.lat)), (b, (b.geocode_X, b.geocode_Y))):
    for k, v in potential(lo, la).items():
        df[f"pp_{k}"] = v

bg.to_csv(f"{OUT}/bg_kit_input.csv", index=False)
keepcols = ["buffer_pop", "buffer_pop_per_sqmi_land", "buf_n_ticks", "buf_n_2024", "buf_n_2025", "rate_all", "rate_2025",
            "rate_2024", "geocode_Y", "d_any", "d_mcri"] + [c for c in b.columns if c[:3] in ("ak_", "as_", "ac_", "sc_", "pp_")]
b.reset_index()[["loc_id"] + keepcols].to_csv(f"{OUT}/site_kit_input.csv", index=False)
print(f"block groups {len(bg):,}; ticks 2025 {bg.n_2025.sum():,}, 2024 {bg.n_2024.sum():,}; "
      f"collection sites with >= 1,000 residents in buffer {len(b):,}")
