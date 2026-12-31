"""Weekly weather covariates for the Wisconsin tick-encounter forecast, on the 5 km frame.

Daymet V4 (1 km daily, ORNL) is the only weather source reachable from this container, and only
through its single-pixel API: one HTTP request per point. 6,096 requests against a public research
API is out of the question, so this script queries a 25 km lattice (one request each, all years in
one call, every response cached under <daymet_dir>) and interpolates the WEEKLY aggregates to the
6,096 cell centroids. That is defensible because the fields the tick model needs -- degree days,
vapour-pressure deficit, trailing moisture -- vary smoothly at tens of kilometres; Daymet's own 1 km
detail is topographic, and Wisconsin has little relief. The lattice is extended one 25 km step past
the state so no cell sits outside the convex hull (any that still do get a nearest-neighbour value).
Interpolating weekly means rather than daily series cuts the work by a factor of seven with no
practical loss, since every daily nonlinearity (growing degree days, warm days, frost days, days
with precipitation below freezing) is evaluated at the lattice points BEFORE aggregation.

Leap years: Daymet uses a 365-day year and drops 31 December in leap years, so 2024 arrives with
yday 1..365 ending on 30 December. Dates are rebuilt as 1 January + (yday - 1) days, which places
every other day correctly, and the missing 31 December is filled by carrying 30 December forward.
That one duplicated day is recorded in out/weather_meta.json.

Coverage: Daymet stops at 2025-12-31 (the API silently ignores a later end date and dumps 1980
onwards instead, so the script probes for the real end and clamps to it). Weeks not fully covered by
Daymet are written as NaN rather than averaged over a partial week, and the trailing-28-day columns
are NaN for the first three weeks of 2024, whose window reaches back before the data starts. Nothing
is extrapolated or filled.

Usage: python -I src/weather.py <out_dir> <daymet_dir> [--start 2024-01-01] [--end 2026-12-31]
                               [--step-m 25000] [--margin-m 30000] [--workers 4] [--refresh]
       --refresh re-downloads every lattice point instead of reusing the cache.
"""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import geopandas as gpd
import requests
from scipy.spatial import Delaunay, cKDTree
from scipy.interpolate import LinearNDInterpolator

API = "https://daymet.ornl.gov/single-pixel/api/data"
VARS = "tmax,tmin,prcp,vp,dayl"
ALBERS = "EPSG:5070"
GDD_BASE = 10.0           # degrees C; adult Ixodes scapularis quest above ~10 C
QUEST_TMAX = 10.0         # warm_days threshold
TRAIL_DAYS = 28           # trailing window for the lagged moisture/heat columns
# weekly columns, in output order; every one is interpolated from the lattice to the cells
FIELDS = ["tmax_c", "tmin_c", "tmean_c", "prcp_mm", "vp_pa", "vpd_kpa", "gdd_week", "gdd_cum",
          "warm_days", "frost_days", "dayl_s", "prcp_28d", "vpd_28d", "tmean_28d", "snow_cover_proxy"]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("out_dir")
p.add_argument("daymet_dir")
p.add_argument("--start", default="2024-01-01")
p.add_argument("--end", default="2026-12-31")
p.add_argument("--step-m", type=float, default=25000.0)
p.add_argument("--margin-m", type=float, default=30000.0)   # keep lattice points within this of any cell
p.add_argument("--workers", type=int, default=4)            # be polite: this is a public research API
p.add_argument("--refresh", action="store_true")
a = p.parse_args()
OUT, DAY = a.out_dir, a.daymet_dir
START, END = pd.Timestamp(a.start), pd.Timestamp(a.end)


def iso_keys(d):
    """ISO year / week / Monday-of-week, the convention shared by the whole project."""
    ic = d.dt.isocalendar()
    return pd.DataFrame({"iso_year": ic.year.to_numpy(), "iso_week": ic.week.to_numpy(),
                         "week_start": (d - pd.to_timedelta(d.dt.weekday, "D")).dt.strftime("%Y-%m-%d")})


def get(lat, lon, start, end, cache=True):
    """One single-pixel series. Cached per point so the script is restartable."""
    f = f"{DAY}/{lat:.4f}_{lon:.4f}.csv"
    if cache and not a.refresh:
        try:
            txt = open(f).read()
            if "year,yday" in txt:
                return txt
        except FileNotFoundError:
            pass
    last = None
    for attempt in range(4):
        try:
            r = requests.get(API, params={"lat": f"{lat:.4f}", "lon": f"{lon:.4f}", "vars": VARS,
                                          "start": start, "end": end}, timeout=120)
            if r.status_code == 200 and "year,yday" in r.text:
                if cache:
                    open(f, "w").write(r.text)
                return r.text
            last = f"HTTP {r.status_code}: {r.text[:120]}"
        except requests.RequestException as e:
            last = str(e)
        time.sleep(2 ** attempt)
    print(f"  no data at {lat:.4f},{lon:.4f} -- {last}")
    return None


def parse(txt):
    """CSV body after the citation preamble -> daily frame, leap-year 31 December restored."""
    head = txt.index("year,yday")
    d = pd.read_csv(pd.io.common.StringIO(txt[head:]))
    d.columns = [c.split(" ")[0] for c in d.columns]
    d["date"] = pd.to_datetime(d.year.astype(str) + "-01-01") + pd.to_timedelta(d.yday - 1, "D")
    d = d[(d.date >= START) & (d.date <= END)].sort_values("date")
    # Daymet drops 31 December of a leap year; carry 30 December forward so the week is not short
    for y in sorted({t.year for t in d.date} & {y for y in range(START.year, END.year + 1)
                                                if pd.Timestamp(f"{y}-12-31").is_leap_year}):
        dec31 = pd.Timestamp(f"{y}-12-31")
        if dec31 <= END and dec31 not in set(d.date) and pd.Timestamp(f"{y}-12-30") in set(d.date):
            row = d[d.date == pd.Timestamp(f"{y}-12-30")].copy()
            row["date"], row["yday"] = dec31, 366
            d = pd.concat([d, row])
    return d.sort_values("date").reset_index(drop=True)


def weekly(d):
    """Daily derived quantities at one lattice point, aggregated to ISO weeks."""
    d = d.set_index("date")
    t = (d.tmax + d.tmin) / 2.0
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))                 # Tetens saturation vp, kPa
    day = pd.DataFrame({
        "tmax_c": d.tmax, "tmin_c": d.tmin, "tmean_c": t, "prcp_mm": d.prcp, "vp_pa": d.vp,
        "vpd_kpa": np.maximum(es - d.vp / 1000.0, 0.0),
        "gdd_week": np.maximum(t - GDD_BASE, 0.0),
        "warm_days": (d.tmax >= QUEST_TMAX).astype(float),
        "frost_days": (d.tmin <= 0.0).astype(float),
        "dayl_s": d.dayl,
        "snow_day_mm": np.where(d.tmax <= 0.0, d.prcp, 0.0),      # precipitation that fell frozen
    }, index=d.index)
    # growing degree days accumulated from 1 January of the day's own calendar year
    day["gdd_cum"] = day.groupby(day.index.year).gdd_week.cumsum()
    # trailing 28-day windows, evaluated daily; min_periods keeps the first weeks honest (NaN)
    roll = day.rolling(f"{TRAIL_DAYS}D", min_periods=TRAIL_DAYS)
    day["prcp_28d"] = roll.prcp_mm.sum()
    day["vpd_28d"] = roll.vpd_kpa.mean()
    day["tmean_28d"] = roll.tmean_c.mean()
    day["snow_cover_proxy"] = roll.snow_day_mm.sum()

    k = iso_keys(pd.Series(day.index)).set_index(day.index)
    g = day.join(k).groupby(["iso_year", "iso_week"], sort=True)
    w = pd.concat([
        g[["tmax_c", "tmin_c", "tmean_c", "vp_pa", "vpd_kpa", "dayl_s"]].mean(),
        g[["prcp_mm", "gdd_week", "warm_days", "frost_days"]].sum(),
        # end-of-week state: cumulative and trailing columns are read on the week's last observed day
        g[["gdd_cum", "prcp_28d", "vpd_28d", "tmean_28d", "snow_cover_proxy"]].last(),
        g.size().rename("n_days"),
    ], axis=1)
    return w


# ---------------------------------------------------------------- lattice
grid = pd.read_csv(f"{OUT}/grid_5km.csv")
step, lo = a.step_m, a.margin_m
xs = np.arange(np.floor((grid.x_albers.min() - step) / step) * step,
               np.ceil((grid.x_albers.max() + step) / step) * step + step, step)
ys = np.arange(np.floor((grid.y_albers.min() - step) / step) * step,
               np.ceil((grid.y_albers.max() + step) / step) * step + step, step)
XY = np.column_stack([v.ravel() for v in np.meshgrid(xs, ys)])
cell_xy = np.column_stack([grid.x_albers, grid.y_albers])
XY = XY[cKDTree(cell_xy).query(XY)[0] <= lo]                      # bbox corners far from any cell are waste
ll = gpd.GeoSeries(gpd.points_from_xy(XY[:, 0], XY[:, 1]), crs=ALBERS).to_crs("EPSG:4326")
lat_lon = list(zip(np.round(ll.y.values, 4), np.round(ll.x.values, 4)))
print(f"lattice: {len(lat_lon)} points at {step / 1000:.0f} km over Wisconsin + {lo / 1000:.0f} km margin; "
      f"{len(grid):,} cells to fill")

# ---------------------------------------------------------------- how far does Daymet actually run?
probe = parse(get(float(np.median(ll.y)), float(np.median(ll.x)), a.start, a.end, cache=False))
last_avail = probe.date.max()
if last_avail < END:
    print(f"Daymet ends {last_avail.date()}; {END.date()} requested -- later weeks stay NaN")
fetch_end = min(END, last_avail).strftime("%Y-%m-%d")

# ---------------------------------------------------------------- fetch + reduce each lattice point
def one(i_latlon):
    i, (lat, lon) = i_latlon
    txt = get(lat, lon, a.start, fetch_end)
    if txt is None:
        return None
    return i, weekly(parse(txt))


with ThreadPoolExecutor(max_workers=a.workers) as ex:
    done = list(ex.map(one, enumerate(lat_lon)))
ok = [d for d in done if d is not None]
keep = np.array([i for i, _ in ok])
print(f"lattice points with data: {len(ok)} of {len(lat_lon)}")
assert len(ok) >= 100, "too few lattice points returned data"

# every point shares the same calendar, so one week index and one triangulation serve all of them
wk_index = ok[0][1].index
for _, w in ok:
    assert w.index.equals(wk_index), "lattice points disagree on weeks"
n_days = ok[0][1].n_days.to_numpy()
# (n_weeks, n_points, n_fields); weeks Daymet does not fully cover are blanked, never averaged short
cube = np.stack([w[FIELDS].to_numpy(float) for _, w in ok], axis=1)
cube[n_days < 7] = np.nan
print(f"weeks with a complete 7 days of Daymet: {int((n_days >= 7).sum())} of {len(wk_index)}")

# ---------------------------------------------------------------- interpolate weekly fields to cells
pts = XY[keep]
tri = Delaunay(pts)
nn = cKDTree(pts).query(cell_xy)[1]                               # cells outside the hull fall back to nearest
weeks = iso_keys(pd.Series(pd.date_range(START, END, freq="D"))).drop_duplicates()
weeks = weeks.sort_values(["iso_year", "iso_week"]).reset_index(drop=True)
print(f"weeks in the forecast period: {len(weeks)} "
      f"({weeks.week_start.iloc[0]} .. {weeks.week_start.iloc[-1]})")

by_week = {(y, w): i for i, (y, w) in enumerate(wk_index)}
blocks = []
for row in weeks.itertuples():
    j = by_week.get((row.iso_year, row.iso_week))
    if j is None:
        v = np.full((len(grid), len(FIELDS)), np.nan)             # after Daymet's end: no values invented
    else:
        v = LinearNDInterpolator(tri, cube[j])(cell_xy)
        gap = np.isnan(v) & ~np.isnan(cube[j][nn])
        v[gap] = cube[j][nn][gap]
    b = pd.DataFrame(v, columns=FIELDS)
    b.insert(0, "cell_id", grid.cell_id.to_numpy())
    b.insert(1, "iso_year", row.iso_year); b.insert(2, "iso_week", row.iso_week)
    b.insert(3, "week_start", row.week_start)
    blocks.append(b)
wx = pd.concat(blocks, ignore_index=True)
# linear interpolation over an all-zero field leaves ~1e-15 negatives; clip so log/sqrt stay safe
NONNEG = ["prcp_mm", "vp_pa", "vpd_kpa", "gdd_week", "gdd_cum", "warm_days", "frost_days", "dayl_s",
          "prcp_28d", "vpd_28d", "snow_cover_proxy"]
wx[NONNEG] = wx[NONNEG].clip(lower=0.0)
wx["warm_days"] = wx.warm_days.round(2); wx["frost_days"] = wx.frost_days.round(2)
wx.to_parquet(f"{OUT}/weather_5km_weekly.parquet", index=False)
print(f"wrote {OUT}/weather_5km_weekly.parquet: {len(wx):,} rows, "
      f"{wx.cell_id.nunique():,} cells x {len(weeks)} weeks")

# ---------------------------------------------------------------- counties, population-weighted
# Each cell goes to the county holding most of its area (the frame's own crosswalk), then counties
# average their cells by population; a county whose cells carry no population falls back to land area.
xw = pd.read_csv(f"{OUT}/xwalk_bg_cell.csv", dtype={"GEOID": str})
xw["GEOID_cty"] = xw.GEOID.str[:5]
share = xw.groupby(["cell_id", "GEOID_cty"], as_index=False).area.sum()
assign = share.sort_values("area").drop_duplicates("cell_id", keep="last")[["cell_id", "GEOID_cty"]]
w = (assign.merge(pd.read_csv(f"{OUT}/cell_pop.csv"), on="cell_id", validate="1:1")
           .merge(grid[["cell_id", "land_frac"]], on="cell_id", validate="1:1"))
tot = w.groupby("GEOID_cty")["pop"].transform("sum")
w["wt"] = np.where(tot > 0, w["pop"], w.land_frac)                # fallback keeps unpopulated counties usable
assert (w.groupby("GEOID_cty").wt.sum() > 0).all()

cw = wx.merge(w[["cell_id", "GEOID_cty", "wt"]], on="cell_id", validate="m:1")
for c in FIELDS:
    cw[c] *= cw.wt
agg = cw.groupby(["GEOID_cty", "iso_year", "iso_week", "week_start"], as_index=False)[FIELDS + ["wt"]].sum(
    min_count=1)
for c in FIELDS:
    agg[c] /= agg.wt
cty = pd.read_csv(f"{OUT}/county_frame.csv", dtype={"GEOID": str, "COUNTYFP": str})
agg = (agg.drop(columns="wt").rename(columns={"GEOID_cty": "GEOID"})
          .merge(cty[["GEOID", "COUNTYFP", "NAME"]], on="GEOID", validate="m:1"))
agg = agg[["GEOID", "COUNTYFP", "NAME", "iso_year", "iso_week", "week_start"] + FIELDS]
agg.sort_values(["GEOID", "iso_year", "iso_week"]).to_parquet(f"{OUT}/weather_county_weekly.parquet", index=False)
print(f"wrote {OUT}/weather_county_weekly.parquet: {len(agg):,} rows, {agg.GEOID.nunique()} counties")

# ---------------------------------------------------------------- provenance
json.dump({
    "source": "Daymet V4 R1 single-pixel API (ORNL DAAC), 1 km daily, North America",
    "source_url": API,
    "citation": "Thornton, M.M., R. Shrestha, Y. Wei, P.E. Thornton, S-C. Kao, B.E. Wilson. 2022. "
                "Daymet: Daily Surface Weather Data on a 1-km Grid for North America, Version 4 R1. "
                "ORNL DAAC. https://doi.org/10.3334/ORNLDAAC/2129",
    "variables_fetched": VARS.split(","),
    "lattice_points_requested": len(lat_lon),
    "lattice_points_with_data": len(ok),
    "lattice_spacing_m": step,
    "lattice_margin_beyond_state_m": lo,
    "lattice_crs": ALBERS,
    "requested_period": [a.start, a.end],
    "daymet_coverage_obtained": [a.start, fetch_end],
    "last_available_daymet_date": str(last_avail.date()),
    "weeks_in_period": int(len(weeks)),
    "weeks_with_complete_daymet": int((n_days >= 7).sum()),
    "interpolation": "scipy LinearNDInterpolator on a single Delaunay triangulation of the lattice "
                     "(equivalent to griddata method='linear'), with a nearest-lattice-point pass for "
                     "cells outside the convex hull; weekly aggregates are interpolated, not daily series",
    "leap_year_handling": "Daymet omits 31 December in leap years (365-day year). Dates are rebuilt as "
                          "1 Jan + (yday-1) days and 31 Dec of a leap year is filled by carrying 30 Dec "
                          "forward; affects 2024-12-31 in this period.",
    "missing_value_policy": "Weeks not fully covered by Daymet (fewer than 7 observed days) and all weeks "
                            "after the last available date are NaN. prcp_28d / vpd_28d / tmean_28d / "
                            "snow_cover_proxy are NaN for weeks whose 28-day window reaches before "
                            + a.start + " (the first three ISO weeks of 2024).",
    "gdd_base_c": GDD_BASE, "warm_day_tmax_c": QUEST_TMAX, "trailing_window_days": TRAIL_DAYS,
    "vpd_method": "Tetens saturation vapour pressure at daily mean temperature minus Daymet vp, "
                  "floored at 0, averaged over the week",
    "county_weights": "cell assigned to the county holding most of its area (out/xwalk_bg_cell.csv), "
                      "weighted by out/cell_pop.csv, falling back to grid land_frac where a county's "
                      "cells carry no population",
}, open(f"{OUT}/weather_meta.json", "w"), indent=2)
print(f"wrote {OUT}/weather_meta.json")
