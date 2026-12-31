"""Near-real-time weekly weather for the Wisconsin tick-encounter forecast, on the 5 km frame.

WHY A SECOND WEATHER LAYER
--------------------------
src/weather.py builds out/weather_5km_weekly.parquet from Daymet V4 (ORNL). Daymet is an archive
product released about a year in arrears: as of this writing it stops at 2025-12-31 and contains no
2026 at all. It is the right thing to TRAIN on (2024-2025) and useless for scoring the held-out 2026
season or for running a live weekly forecast. This script builds the operational replacement on the
identical grid, week convention and column set, so the two layers concatenate.

SOURCE CHOSEN: gridMET / METDATA (Abatzoglou 2013, University of Idaho), 1/24 degree (~4 km) daily
CONUS surface meteorology, updated to within a few days of real time.
  * 4 km matches the project's 5 km cells almost exactly -- no resolution compromise, unlike the
    ~50 km fallbacks.
  * Reached over plain HTTPS at https://www.northwestknowledge.net/metdata/data/<var>_<year>.nc.
    Their THREDDS/OPeNDAP server on port 8080 is unreachable from this container, but the plain
    files honour HTTP range requests, so netCDF4 opened with the "#mode=bytes" byte-range driver
    pulls ONLY the HDF5 chunks covering Wisconsin. Each file is ~150 MB for all of CONUS; the
    Wisconsin window (124 x 161 of 585 x 1386 cells) costs a few MB and about six seconds. No whole
    file is ever downloaded -- the container has a limited disk allowance.
  * Variables used: tmmx (K), tmmn (K), pr (mm), rmax (%), rmin (%).

SOURCES REJECTED
  * gridMET THREDDS/OPeNDAP on port 8080: connection refused from this container.
  * NASA POWER: reachable and genuinely near-real-time (2-3 day lag), but ~0.5 degree (~50 km)
    native resolution, which would have to be interpolated up to 5 km -- a 10x downscale invented
    out of nothing. Kept only as the documented fallback; gridMET works, so it is not used.
  * Open-Meteo archive (ERA5): daily request limit already exhausted on this shared address.
  * Open-Meteo forecast: works, but only 16 days ahead -- no use for 2026 history. It IS used for
    the forward-looking file (see --forecast below), subject to the same rate limit.

DERIVED FIELDS: identical formulas to src/weather.py so the layers mean the same thing.
  * vp_pa: gridMET carries relative humidity, not vapour pressure. Actual vapour pressure follows
    FAO-56 eq. 17, ea = (es(tmin)*rmax/100 + es(tmax)*rmin/100) / 2, then converted to Pa.
  * vpd_kpa: Tetens saturation vapour pressure at the daily mean temperature minus ea, floored at 0,
    averaged over the week -- exactly the Daymet layer's definition, NOT gridMET's own `vpd`
    variable, which is defined differently.
  * dayl_s: gridMET has no daylength. It is astronomy, not weather, so it is computed from the CBM
    model (Forsythe et al. 1995, 0.8333 deg refraction) at each pixel latitude and then put through
    the same bias correction as everything else; the overlap check confirms it lands within a few
    seconds of Daymet's own column.
  * Everything nonlinear in daily values (growing degree days, warm days, frost days, frozen
    precipitation, the trailing 28-day windows) is evaluated at the native 4 km pixels BEFORE any
    spatial aggregation, then the WEEKLY fields are interpolated to the 6,096 cell centroids
    (bilinear on the regular lat/lon grid, valid-neighbour renormalised over the Great Lakes, with a
    nearest-valid-pixel fallback for cells whose whole stencil is water).

BIAS CORRECTION (the point of the job)
--------------------------------------
Daymet and gridMET are different instruments. A model trained on Daymet and scored on raw gridMET
would carry a step change that no dashboard would show. So the two products are overlapped on the
SAME cells and weeks over 2024-2025, and a per-variable, per-calendar-month correction is fitted on
that overlap and applied to the near-real-time rows:
  * additive (corrected = raw - monthly mean bias) for the temperatures, vapour pressure, VPD,
    daylength, degree days, warm/frost day counts and tmean_28d;
  * multiplicative (corrected = raw * monthly mean ratio) for precipitation, prcp_28d and the snow
    proxy, so zeros stay zero and nothing goes negative;
  * gdd_cum is NOT corrected directly -- gdd_week is corrected, then gdd_cum is rebuilt as the
    cumulative sum of corrected gdd_week within the calendar year of each week's last day. That
    keeps it monotone and internally consistent. (Note the Daymet layer's own warning: gdd_cum is
    read on the week's last day in THAT day's calendar year, so it resets across the New Year and
    must never be differenced across the boundary.)
Both are written: the bias-corrected value under the Daymet column name, the uncorrected gridMET
value under the same name with a `_raw` suffix. The fitted table goes to out/weather_nrt_meta.json.

MISSING DATA: a week not fully covered by the source (fewer than 7 observed days) is NaN, never
averaged over a short week. Weeks after the source's last date are NaN. Nothing is invented.

OUTPUTS
  out/weather_nrt_5km_weekly.parquet       near-real-time weeks, Daymet columns + _raw + wx_source +
                                           wx_lag_days
  out/weather_combined_5km_weekly.parquet  Daymet (training years) then corrected gridMET (target
                                           year), one column set, wx_source on every row
  out/weather_forecast_5km_weekly.parquet  forward-looking weeks from Open-Meteo, same columns,
                                           plus issued_on                       (--forecast)
  out/weather_nrt_meta.json                source, resolution, lag, coverage, overlap bias table,
                                           correction applied

USAGE
  python -I src/weather_nrt.py <out_dir> <cache_dir>
        [--years 2024 2025 2026] [--target-years 2026] [--overlap-years 2024 2025]
        [--daymet out/weather_5km_weekly.parquet] [--run-date YYYY-MM-DD]
        [--forecast] [--forecast-step-m 40000] [--forecast-days 16] [--no-nrt] [--refresh]
  Windowed gridMET reads are cached as .npz under <cache_dir>, so the script is restartable; pass
  --refresh to re-read them.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import sparse
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- constants shared with weather.py
GDD_BASE = 10.0            # degrees C
QUEST_TMAX = 10.0          # warm_days threshold, degrees C
TRAIL_DAYS = 28            # trailing window for the lagged moisture/heat columns
FIELDS = ["tmax_c", "tmin_c", "tmean_c", "prcp_mm", "vp_pa", "vpd_kpa", "gdd_week", "gdd_cum",
          "warm_days", "frost_days", "dayl_s", "prcp_28d", "vpd_28d", "tmean_28d", "snow_cover_proxy"]
NONNEG = ["prcp_mm", "vp_pa", "vpd_kpa", "gdd_week", "gdd_cum", "warm_days", "frost_days", "dayl_s",
          "prcp_28d", "vpd_28d", "snow_cover_proxy"]
# how each field's bias is removed; gdd_cum is rebuilt from corrected gdd_week instead
MULTIPLICATIVE = {"prcp_mm", "prcp_28d", "snow_cover_proxy"}
REBUILT = {"gdd_cum"}
COUNT_FIELDS = {"warm_days", "frost_days"}

GRIDMET_BASE = "https://www.northwestknowledge.net/metdata/data"
GRIDMET_VARS = {"tmmx": "air_temperature", "tmmn": "air_temperature", "pr": "precipitation_amount",
                "rmax": "relative_humidity", "rmin": "relative_humidity"}
GRIDMET_SOURCE = "gridMET / METDATA (University of Idaho), 1/24 deg (~4 km) daily CONUS"
OM_SOURCE = ("Open-Meteo forecast API -- api.open-meteo.com/v1/forecast, falling back to the "
             "GFS-ensemble control member from ensemble-api.open-meteo.com/v1/ensemble when "
             "the deterministic quota is spent")
OM_URL = "https://api.open-meteo.com/v1/forecast"
OM_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
OM_DAILY = ("temperature_2m_max,temperature_2m_min,precipitation_sum,"
            "relative_humidity_2m_max,relative_humidity_2m_min")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("out_dir")
p.add_argument("cache_dir")
p.add_argument("--years", type=int, nargs="+", default=[2024, 2025, 2026],
               help="calendar years to read from gridMET (must be contiguous)")
p.add_argument("--target-years", type=int, nargs="+", default=[2026],
               help="years written to the near-real-time layer and spliced into the combined layer")
p.add_argument("--overlap-years", type=int, nargs="+", default=[2024, 2025],
               help="years used to fit the Daymet-vs-gridMET bias correction")
p.add_argument("--daymet", default=None, help="Daymet weekly parquet (default <out_dir>/weather_5km_weekly.parquet)")
p.add_argument("--run-date", default=None, help="run date for the lag calculation (default: today, UTC)")
p.add_argument("--pad-deg", type=float, default=0.25, help="latitude/longitude padding around the frame")
p.add_argument("--reject-c", type=float, default=2.0,
               help="overlap weeks whose state-mean tmean_c differs from Daymet by more than this "
                    "are treated as a source defect and left out of the bias fit")
p.add_argument("--reject-mm", type=float, default=3.0,
               help="with --reject-ratio, the weekly precipitation difference that also rejects a week")
p.add_argument("--reject-ratio", type=float, default=2.0,
               help="weekly precipitation ratio (either direction) that rejects a week")
p.add_argument("--power-points", type=int, default=9,
               help="NASA POWER points used as an independent referee on the gridMET series (0 to skip)")
p.add_argument("--forecast", action="store_true", help="also build the Open-Meteo forward-looking layer")
p.add_argument("--no-nrt", action="store_true", help="skip the gridMET layers (forecast only)")
p.add_argument("--forecast-step-m", type=float, default=40000.0, help="forecast lattice spacing")
p.add_argument("--forecast-days", type=int, default=16)
p.add_argument("--forecast-past-days", type=int, default=35, help="history pulled so the 28-day windows are real")
p.add_argument("--forecast-sleep", type=float, default=1.2, help="seconds between Open-Meteo requests")
p.add_argument("--refresh", action="store_true")
a = p.parse_args()

OUT = Path(a.out_dir)
CACHE = Path(a.cache_dir)
CACHE.mkdir(parents=True, exist_ok=True)
DAYMET_PQ = Path(a.daymet) if a.daymet else OUT / "weather_5km_weekly.parquet"
RUN_DATE = pd.Timestamp(a.run_date) if a.run_date else pd.Timestamp.utcnow().normalize().tz_localize(None)


def iso_keys(d):
    """ISO year / week / Monday-of-week, the convention shared by the whole project."""
    ic = d.dt.isocalendar()
    return pd.DataFrame({"iso_year": ic.year.to_numpy().astype("int64"),
                         "iso_week": ic.week.to_numpy().astype("int64"),
                         "week_start": (d - pd.to_timedelta(d.dt.weekday, "D")).dt.strftime("%Y-%m-%d")})


def tetens_kpa(t_c):
    """Saturation vapour pressure, kPa -- the same Tetens form src/weather.py uses."""
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def daylength_s(lat_deg, doy):
    """Daylength in seconds, CBM model (Forsythe et al. 1995) with the 0.8333 deg refraction
    coefficient, i.e. sunrise-to-sunset over a flat horizon. Pure astronomy; verified against
    Daymet's own dayl column on the overlap years."""
    lat = np.deg2rad(np.asarray(lat_deg, float))
    theta = 0.2163108 + 2.0 * np.arctan(0.9671396 * np.tan(0.00860 * (np.asarray(doy, float) - 186.0)))
    phi = np.arcsin(0.39795 * np.cos(theta))                      # solar declination proxy
    num = np.sin(np.deg2rad(0.8333)) + np.sin(lat) * np.sin(phi)
    den = np.cos(lat) * np.cos(phi)
    return (24.0 - (24.0 / np.pi) * np.arccos(np.clip(num / den, -1.0, 1.0))) * 3600.0


# ================================================================ gridMET windowed reads
def gridmet_window(var, year, lat_lo, lat_hi, lon_lo, lon_hi):
    """Wisconsin window of one gridMET variable-year, via HTTP range reads. Cached as .npz."""
    import netCDF4                                                # only needed for the fetch path

    f = CACHE / f"gridmet_{var}_{year}.npz"
    if f.exists() and not a.refresh:
        z = np.load(f, allow_pickle=False)
        return z["vals"], z["lat"], z["lon"], pd.to_datetime(z["dates"])
    url = f"{GRIDMET_BASE}/{var}_{year}.nc#mode=bytes"
    last = None
    for attempt in range(4):
        try:
            ds = netCDF4.Dataset(url)
            lat = np.asarray(ds.variables["lat"][:], float)
            lon = np.asarray(ds.variables["lon"][:], float)
            i = np.where((lat >= lat_lo) & (lat <= lat_hi))[0]
            j = np.where((lon >= lon_lo) & (lon <= lon_hi))[0]
            day = np.asarray(ds.variables["day"][:], float)
            dates = pd.Timestamp("1900-01-01") + pd.to_timedelta(day, "D")
            v = ds.variables[GRIDMET_VARS[var]]
            arr = v[:, i.min():i.max() + 1, j.min():j.max() + 1]
            # netCDF4 masks the Great Lakes fill BEFORE unpacking scale_factor/add_offset, so the
            # mask must be carried across explicitly -- np.asarray() on a masked array silently
            # returns the raw packed fill value (32767) instead of a gap.
            vals = np.ma.getdata(arr).astype("float32")
            vals[np.ma.getmaskarray(arr)] = np.nan
            lat_w, lon_w = lat[i.min():i.max() + 1], lon[j.min():j.max() + 1]
            ds.close()
            np.savez_compressed(f, vals=vals, lat=lat_w, lon=lon_w,
                                dates=dates.values.astype("datetime64[D]"))
            return vals, lat_w, lon_w, dates
        except Exception as e:                                     # transient proxy / server faults
            last = f"{type(e).__name__}: {e}"
            time.sleep(2 ** attempt)
    raise RuntimeError(f"gridMET {var}_{year} unreadable -- {last}")


def bilinear_weights(cell_lat, cell_lon, lat, lon, valid):
    """Sparse (n_cells x n_pixels) bilinear operator on the regular gridMET lat/lon grid.

    Weights over water (gridMET is land-only, so the Great Lakes are fill) are dropped and the row
    renormalised; a cell whose whole 2x2 stencil is water falls back to its nearest valid pixel.
    """
    nlat, nlon = len(lat), len(lon)
    dlat = float(lat[1] - lat[0])                                  # negative: gridMET lat descends
    dlon = float(lon[1] - lon[0])
    fi = np.clip((np.asarray(cell_lat) - lat[0]) / dlat, 0, nlat - 1.0000001)
    fj = np.clip((np.asarray(cell_lon) - lon[0]) / dlon, 0, nlon - 1.0000001)
    i0, j0 = np.floor(fi).astype(int), np.floor(fj).astype(int)
    wi, wj = fi - i0, fj - j0
    rows, cols, wts = [], [], []
    n = len(fi)
    for di, dj, w in ((0, 0, (1 - wi) * (1 - wj)), (1, 0, wi * (1 - wj)),
                      (0, 1, (1 - wi) * wj), (1, 1, wi * wj)):
        ii, jj = np.minimum(i0 + di, nlat - 1), np.minimum(j0 + dj, nlon - 1)
        flat = ii * nlon + jj
        ok = valid.ravel()[flat] & (w > 0)
        rows.append(np.arange(n)[ok]); cols.append(flat[ok]); wts.append(w[ok])
    W = sparse.csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, nlat * nlon))
    tot = np.asarray(W.sum(axis=1)).ravel()
    bad = tot <= 0
    if bad.any():                                                  # all-water stencil -> nearest land pixel
        vi, vj = np.where(valid)
        tree = cKDTree(np.column_stack([lat[vi], lon[vj]]))
        k = tree.query(np.column_stack([np.asarray(cell_lat)[bad], np.asarray(cell_lon)[bad]]))[1]
        extra = sparse.csr_matrix((np.ones(bad.sum()),
                                   (np.arange(n)[bad], vi[k] * nlon + vj[k])), shape=W.shape)
        W = W + extra
        tot = np.asarray(W.sum(axis=1)).ravel()
    W = sparse.diags(1.0 / tot) @ W
    return W.tocsr(), int(bad.sum())


def gridmet_weekly_pixels(years, lat_lo, lat_hi, lon_lo, lon_hi):
    """Daily gridMET over the window -> derived daily fields -> ISO-weekly fields, per pixel."""
    parts = {}
    for var in GRIDMET_VARS:
        chunks = []
        for y in years:
            vals, lat, lon, dates = gridmet_window(var, y, lat_lo, lat_hi, lon_lo, lon_hi)
            chunks.append((vals, dates))
            print(f"  {var}_{y}: {vals.shape[0]} days {dates.min().date()}..{dates.max().date()}")
        parts[var] = (np.concatenate([c[0] for c in chunks], axis=0),
                      pd.DatetimeIndex(np.concatenate([c[1].values for c in chunks])))
        if var == "tmmx":
            lat_w, lon_w = lat, lon
    dates = parts["tmmx"][1]
    n = min(len(parts[v][1]) for v in parts)                       # variables can lag each other by a day
    dates = dates[:n]
    assert (np.diff(dates.values).astype("timedelta64[D]").astype(int) == 1).all(), \
        "gridMET dates are not contiguous -- a year is missing"
    nlat, nlon = len(lat_w), len(lon_w)
    stack = {v: parts[v][0][:n].reshape(n, nlat * nlon) for v in parts}
    valid = np.isfinite(stack["tmmx"]).all(axis=0).reshape(nlat, nlon)
    print(f"  window {nlat} x {nlon} pixels, {int(valid.sum())} with land data, {n} days "
          f"{dates.min().date()}..{dates.max().date()}")

    tmax = stack["tmmx"] - 273.15
    tmin = stack["tmmn"] - 273.15
    prcp = stack["pr"]
    tmean = (tmax + tmin) / 2.0
    # FAO-56 eq. 17 actual vapour pressure from the daily humidity extremes
    ea = (tetens_kpa(tmin) * stack["rmax"] / 100.0 + tetens_kpa(tmax) * stack["rmin"] / 100.0) / 2.0
    vpd = np.maximum(tetens_kpa(tmean) - ea, 0.0)
    lat_pix = np.repeat(lat_w, nlon)
    doy = dates.dayofyear.to_numpy()
    dayl = daylength_s(lat_pix[None, :], doy[:, None])

    day = {
        "tmax_c": tmax, "tmin_c": tmin, "tmean_c": tmean, "prcp_mm": prcp, "vp_pa": ea * 1000.0,
        "vpd_kpa": vpd, "gdd_week": np.maximum(tmean - GDD_BASE, 0.0),
        "warm_days": (tmax >= QUEST_TMAX).astype("float32"),
        "frost_days": (tmin <= 0.0).astype("float32"),
        "dayl_s": dayl.astype("float32"),
    }
    snow_day = np.where(tmax <= 0.0, prcp, 0.0)

    # growing degree days from 1 January of the day's own calendar year
    yr = dates.year.to_numpy()
    gdd_cum = np.empty_like(day["gdd_week"])
    for y in np.unique(yr):
        m = yr == y
        gdd_cum[m] = np.nancumsum(day["gdd_week"][m], axis=0)
    day["gdd_cum"] = gdd_cum

    # trailing 28-day windows, evaluated daily; the first 27 days stay NaN, as in the Daymet layer
    def trail(x, how):
        c = np.vstack([np.zeros((1, x.shape[1]), "float64"), np.nancumsum(x, axis=0)])
        s = c[TRAIL_DAYS:] - c[:-TRAIL_DAYS]
        out = np.full(x.shape, np.nan, "float32")
        out[TRAIL_DAYS - 1:] = (s / TRAIL_DAYS if how == "mean" else s).astype("float32")
        return out

    day["prcp_28d"] = trail(prcp, "sum")
    day["vpd_28d"] = trail(vpd, "mean")
    day["tmean_28d"] = trail(tmean, "mean")
    day["snow_cover_proxy"] = trail(snow_day, "sum")

    # ---- ISO weeks: contiguous blocks of days, so reduceat does the aggregation
    k = iso_keys(pd.Series(dates))
    key = k.iso_year.to_numpy() * 100 + k.iso_week.to_numpy()
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)] - 1
    n_days = ends - starts + 1
    wk = pd.DataFrame({"iso_year": k.iso_year.to_numpy()[starts], "iso_week": k.iso_week.to_numpy()[starts],
                       "week_start": k.week_start.to_numpy()[starts], "n_days": n_days})
    MEAN = ["tmax_c", "tmin_c", "tmean_c", "vp_pa", "vpd_kpa", "dayl_s"]
    SUM = ["prcp_mm", "gdd_week", "warm_days", "frost_days"]
    LAST = ["gdd_cum", "prcp_28d", "vpd_28d", "tmean_28d", "snow_cover_proxy"]
    weekly = {}
    for c in MEAN:
        weekly[c] = np.add.reduceat(day[c], starts, axis=0) / n_days[:, None]
    for c in SUM:
        weekly[c] = np.add.reduceat(day[c], starts, axis=0)
    for c in LAST:
        weekly[c] = day[c][ends]
    short = n_days < 7                                             # never average over a partial week
    for c in FIELDS:
        weekly[c] = weekly[c].astype("float32")
        weekly[c][short] = np.nan
    print(f"  weeks with a complete 7 days: {int((~short).sum())} of {len(wk)}")
    return wk, weekly, lat_w, lon_w, valid, dates.max()


# ================================================================ build the near-real-time layer
grid = pd.read_csv(OUT / "grid_5km.csv")
print(f"frame: {len(grid):,} cells, lat {grid.lat.min():.2f}..{grid.lat.max():.2f}, "
      f"lon {grid.lon.min():.2f}..{grid.lon.max():.2f}")
meta = {"run_date": str(RUN_DATE.date()), "frame": str(OUT / "grid_5km.csv"), "n_cells": int(len(grid))}

nrt = None
if not a.no_nrt:
    print(f"gridMET: reading {len(GRIDMET_VARS)} variables x {len(a.years)} years over the Wisconsin window")
    wk, weekly_pix, lat_w, lon_w, valid, last_date = gridmet_weekly_pixels(
        sorted(a.years), grid.lat.min() - a.pad_deg, grid.lat.max() + a.pad_deg,
        grid.lon.min() - a.pad_deg, grid.lon.max() + a.pad_deg)
    W, n_fallback = bilinear_weights(grid.lat.to_numpy(), grid.lon.to_numpy(), lat_w, lon_w, valid)
    print(f"  interpolation: bilinear on the 4 km grid; {n_fallback} cells fell back to nearest land pixel")

    # (n_weeks x n_cells) per field, then long form
    cells = {}
    for c in FIELDS:
        m = np.nan_to_num(weekly_pix[c], nan=0.0)
        cells[c] = np.asarray(W @ m.T).T.astype("float32")         # (n_weeks, n_cells)
        cells[c][np.isnan(weekly_pix[c]).all(axis=1)] = np.nan     # blanked weeks stay blank
    nw, nc = cells[FIELDS[0]].shape
    nrt = pd.DataFrame({
        "cell_id": np.tile(grid.cell_id.to_numpy(), nw),
        "iso_year": np.repeat(wk.iso_year.to_numpy(), nc),
        "iso_week": np.repeat(wk.iso_week.to_numpy(), nc),
        "week_start": np.repeat(wk.week_start.to_numpy(), nc),
    })
    for c in FIELDS:
        nrt[c] = cells[c].reshape(-1).astype("float64")
    nrt[NONNEG] = nrt[NONNEG].clip(lower=0.0)
    meta["gridmet_last_date"] = str(pd.Timestamp(last_date).date())
    meta["gridmet_lag_days"] = int((RUN_DATE - pd.Timestamp(last_date)).days)
    meta["gridmet_window_pixels"] = [int(len(lat_w)), int(len(lon_w))]
    meta["gridmet_land_pixels"] = int(valid.sum())
    meta["cells_nearest_pixel_fallback"] = n_fallback

    # ------------------------------------------------------------ independent referee: NASA POWER
    # POWER is ~0.5 degree, far too coarse to BUILD the layer, but it is an independent instrument
    # with a 2-3 day lag, so it is the right thing to ask when gridMET and Daymet disagree.
    if a.power_points > 0:
        q = pd.read_csv(OUT / "grid_5km.csv")
        side = int(np.ceil(np.sqrt(a.power_points)))
        plat = np.quantile(q.lat, np.linspace(0.1, 0.9, side))
        plon = np.quantile(q.lon, np.linspace(0.1, 0.9, side))
        ppts = [(round(float(la), 2), round(float(lo), 2)) for la in plat for lo in plon][:a.power_points]
        s, e = f"{min(a.years)}0101", pd.Timestamp(last_date).strftime("%Y%m%d")
        got = []
        for la, lo in ppts:
            f = CACHE / f"power_{la:.2f}_{lo:.2f}_{s}_{e}.json"
            d = None
            if f.exists() and not a.refresh:
                try:
                    d = json.load(open(f))
                except json.JSONDecodeError:
                    d = None
            if d is None:
                try:
                    r = requests.get(POWER_URL, params={"parameters": "T2M,PRECTOTCORR",
                                                        "community": "AG", "longitude": f"{lo:.2f}",
                                                        "latitude": f"{la:.2f}", "start": s, "end": e,
                                                        "format": "JSON"}, timeout=120)
                    if r.status_code == 200 and "properties" in r.text:
                        d = r.json()
                        json.dump(d, open(f, "w"))
                except requests.RequestException:
                    d = None
            if d is None:
                continue
            pr_ = pd.DataFrame(d["properties"]["parameter"]).replace(-999.0, np.nan)
            pr_.index = pd.to_datetime(pr_.index)
            i = int(np.argmin(abs(lat_w - la))); jx = int(np.argmin(abs(lon_w - lo)))
            if not valid[i, jx]:
                vi, vj = np.where(valid)
                k = int(cKDTree(np.column_stack([lat_w[vi], lon_w[vj]])).query([la, lo])[1])
                i, jx = int(vi[k]), int(vj[k])
            fl = i * len(lon_w) + jx
            gt = (weekly_pix["tmean_c"][:, fl]).astype(float)
            gp = (weekly_pix["prcp_mm"][:, fl]).astype(float)
            kk = iso_keys(pd.Series(pr_.index))
            pr_ = pr_.assign(week_start=kk.week_start.to_numpy())
            pw = pr_.groupby("week_start").agg(p_t=("T2M", "mean"), p_p=("PRECTOTCORR", "sum"),
                                               n=("T2M", "size"))
            pw = pw[(pw.n == 7) & pw.p_t.notna()]
            gw = pd.DataFrame({"week_start": wk.week_start.to_numpy(), "g_t": gt, "g_p": gp}).dropna()
            got.append(pw.join(gw.set_index("week_start"), how="inner").assign(lat=la, lon=lo))
        if got:
            pc = pd.concat(got).reset_index()
            pc["dt"] = pc.g_t - pc.p_t
            pc["dp"] = pc.g_p - pc.p_p
            pc["yr"] = pd.to_datetime(pc.week_start).dt.isocalendar().year
            per_year = pc.groupby("yr").agg(n_week_points=("dt", "size"), bias_tmean_c=("dt", "mean"),
                                            rmse_tmean_c=("dt", lambda x: float(np.sqrt((x ** 2).mean()))),
                                            bias_prcp_mm=("dp", "mean"),
                                            weeks_over_threshold=("dt", lambda x: int((x.abs() > a.reject_c).sum())))
            print(f"\nNASA POWER referee ({len(set(zip(pc.lat, pc.lon)))} points, "
                  f"{len(pc):,} point-weeks): gridMET minus POWER")
            print(per_year.round(3).to_string())
            flag = (pc.groupby("week_start").dt.mean().abs() > a.reject_c)
            if flag.any():
                print("  weeks where gridMET departs from POWER by more than "
                      f"{a.reject_c} C on average: {sorted(flag.index[flag])}")
            meta["independent_check_nasa_power"] = {
                "source": "NASA POWER daily point API (power.larc.nasa.gov), ~0.5 deg",
                "role": "independent referee only -- never used to build any output",
                "points": [list(x) for x in sorted(set(zip(pc.lat.tolist(), pc.lon.tolist())))],
                "per_year": {int(k): {kk: (float(vv) if not isinstance(vv, (int, np.integer)) else int(vv))
                                      for kk, vv in v.items()}
                             for k, v in per_year.to_dict("index").items()},
                "weeks_gridmet_departs_from_power": sorted(flag.index[flag].tolist()),
            }

# ================================================================ overlap with Daymet, bias, correction
def screen_weeks(j):
    """Find overlap weeks where the two products disagree far beyond any instrument offset.

    gridMET's archive carries a bad patch (Wisconsin, 2025-01-06 to 2025-02-24: weekly mean
    temperature up to 5.8 C too warm and weekly precipitation up to 5x too high), confirmed against
    NASA POWER, which sides with Daymet there. Fitting a monthly offset on weeks like that would
    poison the January and February corrections, so they are identified and dropped from the fit --
    and reported, never silently removed.
    """
    w = j.groupby("week_start_g").agg(g_t=("tmean_c_g", "mean"), d_t=("tmean_c_d", "mean"),
                                      g_p=("prcp_mm_g", "mean"), d_p=("prcp_mm_d", "mean"))
    w["bias_tmean_c"] = w.g_t - w.d_t
    w["bias_prcp_mm"] = w.g_p - w.d_p
    w["prcp_ratio"] = np.where(w.d_p > 0, w.g_p / w.d_p, np.where(w.g_p > 0, np.inf, 1.0))
    bad_t = w.bias_tmean_c.abs() > a.reject_c
    bad_p = (w.bias_prcp_mm.abs() > a.reject_mm) & ((w.prcp_ratio > a.reject_ratio) |
                                                   (w.prcp_ratio < 1.0 / a.reject_ratio))
    w["rejected"] = bad_t | bad_p
    return w


def build_join(nrt_df, daymet_df, years):
    """One row per cell-week present in both products over the overlap years."""
    lhs = nrt_df[nrt_df.iso_year.isin(years)]
    rhs = daymet_df[daymet_df.iso_year.isin(years)]
    return lhs.merge(rhs, on=["cell_id", "iso_year", "iso_week"], suffixes=("_g", "_d"), validate="1:1")


def overlap_bias(join, reject=None):
    """Per-variable bias / correlation on the shared cells and weeks, overall and per calendar month."""
    j = join if reject is None or not len(reject) else join[~join.week_start_g.isin(reject)]
    j = j.copy()
    j["month"] = pd.to_datetime(j.week_start_g).dt.month
    table, monthly = {}, {}
    for c in FIELDS:
        g, d = j[f"{c}_g"], j[f"{c}_d"]
        ok = g.notna() & d.notna()
        gg, dd = g[ok], d[ok]
        table[c] = {
            "n": int(ok.sum()),
            "mean_daymet": float(dd.mean()), "mean_gridmet": float(gg.mean()),
            "bias_gridmet_minus_daymet": float((gg - dd).mean()),
            "mae": float((gg - dd).abs().mean()),
            "rmse": float(np.sqrt(((gg - dd) ** 2).mean())),
            "pearson_r": float(np.corrcoef(gg, dd)[0, 1]) if ok.sum() > 2 and gg.std() > 0 else float("nan"),
            "ratio_daymet_over_gridmet": float(dd.sum() / gg.sum()) if gg.sum() > 0 else float("nan"),
        }
        sub = j.loc[ok, ["month"]].assign(g=gg.to_numpy(), d=dd.to_numpy())
        gm = sub.groupby("month").agg(g=("g", "sum"), d=("d", "sum"), gm=("g", "mean"),
                                      dm=("d", "mean"), n=("g", "size"))
        monthly[c] = {int(m): {"bias": float(r.gm - r.dm),
                               "ratio": float(r.d / r.g) if r.g > 0 else 1.0,
                               "n": int(r.n)} for m, r in gm.iterrows()}
    return table, monthly, len(j)


def apply_correction(df, monthly):
    """Return df with `_raw` columns added and the Daymet-named columns bias-corrected."""
    out = df.copy()
    month = pd.to_datetime(out.week_start).dt.month.to_numpy()
    for c in FIELDS:
        out[f"{c}_raw"] = out[c]
    for c in FIELDS:
        if c in REBUILT:
            continue
        if c in MULTIPLICATIVE:
            f = np.array([monthly[c].get(int(m), {"ratio": 1.0})["ratio"] for m in month])
            out[c] = out[f"{c}_raw"] * f
        else:
            b = np.array([monthly[c].get(int(m), {"bias": 0.0})["bias"] for m in month])
            out[c] = out[f"{c}_raw"] - b
    out["gdd_week"] = out.gdd_week.clip(lower=0.0)
    for c in COUNT_FIELDS:
        out[c] = out[c].clip(lower=0.0, upper=7.0)
    out[NONNEG] = out[NONNEG].clip(lower=0.0)
    # gdd_cum rebuilt from corrected gdd_week, accumulating within the calendar year of the week's
    # last day -- the same convention the Daymet column carries, and monotone by construction
    we = pd.to_datetime(out.week_start) + pd.Timedelta(days=6)
    out["_yr"] = we.dt.year
    out = out.sort_values(["cell_id", "_yr", "week_start"], kind="stable")
    out["gdd_cum"] = out.groupby(["cell_id", "_yr"], sort=False).gdd_week.cumsum()
    out.loc[out.gdd_week.isna(), "gdd_cum"] = np.nan
    return out.drop(columns="_yr").sort_values(["cell_id", "iso_year", "iso_week"]).reset_index(drop=True)


if nrt is not None:
    daymet = pd.read_parquet(DAYMET_PQ)
    dm_ok = daymet.dropna(subset=["tmean_c"])
    meta["daymet_coverage"] = [str(dm_ok.week_start.min()), str(dm_ok.week_start.max())]
    print(f"Daymet layer: {len(dm_ok):,} non-empty rows, {dm_ok.week_start.min()}..{dm_ok.week_start.max()}")

    ov_years = [y for y in a.overlap_years if y in set(dm_ok.iso_year)]
    join = build_join(nrt, dm_ok, ov_years)
    wk_diag = screen_weeks(join)
    rejected = sorted(wk_diag.index[wk_diag.rejected])
    if rejected:
        print(f"\noverlap screening: {len(rejected)} of {len(wk_diag)} weeks rejected from the bias fit "
              f"(|tmean bias| > {a.reject_c} C, or |precip bias| > {a.reject_mm} mm with a ratio "
              f"beyond {a.reject_ratio}x) -- a source defect, not an offset:")
        print(wk_diag.loc[rejected, ["d_t", "g_t", "bias_tmean_c", "d_p", "g_p", "bias_prcp_mm"]]
              .round(2).to_string())
    bias_all, _, n_all = overlap_bias(join)
    bias_table, monthly, n_overlap = overlap_bias(join, rejected)
    print(f"\noverlap {ov_years}: {n_overlap:,} of {n_all:,} cell-weeks used for the bias fit")
    print(f"{'field':<17}{'daymet':>10}{'gridMET':>10}{'bias':>10}{'rmse':>9}{'r':>7}{'ratio':>8}"
          f"{'bias(all wk)':>14}")
    for c in FIELDS:
        t = bias_table[c]
        print(f"{c:<17}{t['mean_daymet']:>10.3f}{t['mean_gridmet']:>10.3f}"
              f"{t['bias_gridmet_minus_daymet']:>10.3f}{t['rmse']:>9.3f}{t['pearson_r']:>7.3f}"
              f"{t['ratio_daymet_over_gridmet']:>8.3f}"
              f"{bias_all[c]['bias_gridmet_minus_daymet']:>14.3f}")
    meta["overlap_weeks_rejected"] = rejected
    meta["overlap_week_diagnostics"] = {k: {kk: (None if pd.isna(vv) else float(vv))
                                            for kk, vv in v.items() if kk != "rejected"}
                                        for k, v in wk_diag.round(4).to_dict("index").items()}
    meta["overlap_bias_table_all_weeks"] = bias_all
    meta["overlap_cell_weeks_all"] = int(n_all)
    meta["overlap_screening"] = {
        "reject_tmean_c": a.reject_c, "reject_prcp_mm": a.reject_mm, "reject_prcp_ratio": a.reject_ratio,
        "note": "gridMET's Wisconsin archive is defective from 2025-01-06 to 2025-02-24 (weekly mean "
                "temperature up to 5.8 C too warm, weekly precipitation up to 5x too high). NASA "
                "POWER, queried independently, agrees with Daymet over that window, so the defect is "
                "gridMET's. Those weeks are excluded from the bias fit and listed above; they are "
                "NOT removed from any output file.",
    }

    nrt_t = nrt[nrt.iso_year.isin(a.target_years)].reset_index(drop=True)
    nrt_c = apply_correction(nrt_t, monthly)
    nrt_c["wx_source"] = GRIDMET_SOURCE
    nrt_c["wx_lag_days"] = meta["gridmet_lag_days"]
    cols = ["cell_id", "iso_year", "iso_week", "week_start"] + FIELDS + [f"{c}_raw" for c in FIELDS] \
        + ["wx_source", "wx_lag_days"]
    nrt_c = nrt_c[cols]
    nrt_c.to_parquet(OUT / "weather_nrt_5km_weekly.parquet", index=False)
    got = nrt_c.dropna(subset=["tmean_c"])
    print(f"\nwrote {OUT}/weather_nrt_5km_weekly.parquet: {len(nrt_c):,} rows, "
          f"{nrt_c.cell_id.nunique():,} cells, weeks {nrt_c.week_start.min()}..{nrt_c.week_start.max()} "
          f"({got.week_start.nunique()} with data)")
    meta["nrt_coverage_obtained"] = [str(got.week_start.min()), str(got.week_start.max())]
    meta["nrt_weeks_written"] = int(nrt_c.week_start.nunique())
    meta["nrt_weeks_with_data"] = int(got.week_start.nunique())
    meta["nrt_weeks_all_nan"] = sorted(set(nrt_c.week_start) - set(got.week_start))
    meta["overlap_years"] = ov_years
    meta["overlap_cell_weeks"] = int(n_overlap)
    meta["overlap_bias_table"] = bias_table
    meta["monthly_correction"] = {c: monthly[c] for c in FIELDS}

    # ---- combined: Daymet for the training years, corrected gridMET for the target years
    dm = dm_ok[~dm_ok.iso_year.isin(a.target_years)].copy()
    for c in FIELDS:
        dm[f"{c}_raw"] = dm[c]                                     # Daymet is the reference; nothing removed
    dm["wx_source"] = meta.setdefault("daymet_source", "Daymet V4 R1 single-pixel API (ORNL DAAC), 1 km daily")
    dm["wx_lag_days"] = int((RUN_DATE - pd.Timestamp(dm_ok.week_start.max())).days)
    comb = pd.concat([dm[cols], nrt_c[cols]], ignore_index=True)
    comb = comb.sort_values(["cell_id", "iso_year", "iso_week"]).reset_index(drop=True)
    comb.to_parquet(OUT / "weather_combined_5km_weekly.parquet", index=False)
    print(f"wrote {OUT}/weather_combined_5km_weekly.parquet: {len(comb):,} rows, "
          f"{comb.week_start.min()}..{comb.week_start.max()}, sources "
          f"{comb.groupby('wx_source').size().to_dict()}")
    meta["combined_rows"] = int(len(comb))
    meta["combined_coverage"] = [str(comb.week_start.min()), str(comb.week_start.max())]

# ================================================================ forward-looking layer (Open-Meteo)
if a.forecast:
    import geopandas as gpd

    step = a.forecast_step_m
    xs = np.arange(grid.x_albers.min(), grid.x_albers.max() + step, step)
    ys = np.arange(grid.y_albers.min(), grid.y_albers.max() + step, step)
    XY = np.column_stack([v.ravel() for v in np.meshgrid(xs, ys)])
    cell_xy = np.column_stack([grid.x_albers, grid.y_albers])
    XY = XY[cKDTree(cell_xy).query(XY)[0] <= step]                 # drop lattice points far from any cell
    ll = gpd.GeoSeries(gpd.points_from_xy(XY[:, 0], XY[:, 1]), crs="EPSG:5070").to_crs("EPSG:4326")
    pts = list(zip(np.round(ll.y.values, 4), np.round(ll.x.values, 4)))
    print(f"\nforecast lattice: {len(pts)} points at {step / 1000:.0f} km")

    # Two Open-Meteo endpoints, tried in order. The deterministic one is the first choice; its daily
    # quota is routinely exhausted on this shared address, and the ensemble endpoint has its own
    # quota and the same daily variables, so it is the working fallback.
    ENDPOINTS = [("open-meteo deterministic forecast", OM_URL, {}),
                 ("open-meteo GFS ensemble (control member)", OM_ENSEMBLE_URL, {"models": "gfs025"})]
    served_by = {}

    def om_point(lat, lon):
        f = CACHE / f"om_{lat:.4f}_{lon:.4f}_{RUN_DATE.date()}.json"
        if f.exists() and not a.refresh:
            try:
                d = json.load(open(f))
                served_by[d.get("_endpoint", "cache")] = served_by.get(d.get("_endpoint", "cache"), 0) + 1
                return d
            except json.JSONDecodeError:
                pass
        limited = []
        for name, url, extra in ENDPOINTS:
            for attempt in range(3):
                try:
                    r = requests.get(url, params={
                        "latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "daily": OM_DAILY,
                        "timezone": "UTC", "past_days": a.forecast_past_days,
                        "forecast_days": a.forecast_days, **extra}, timeout=90)
                    if r.status_code == 200 and "daily" in r.text:
                        d = r.json()
                        d["_endpoint"] = name
                        json.dump(d, open(f, "w"))
                        served_by[name] = served_by.get(name, 0) + 1
                        return d
                    if r.status_code == 429:
                        limited.append(name)
                        break                                      # quota, not a blip: next endpoint
                except requests.RequestException:
                    pass
                time.sleep(1.5 * (attempt + 1))
        return {"_error": "rate_limited" if limited else "unavailable", "_limited": limited}

    rows, errs = [], []
    consecutive = 0
    for n, (lat, lon) in enumerate(pts):
        d = om_point(lat, lon)
        if "_error" in d:
            errs.append(d["_error"])
            consecutive += 1
            if consecutive >= 5:
                print(f"  Open-Meteo unavailable on every endpoint after {n} points "
                      f"({d['_error']}) -- keeping what was obtained")
                break
            continue
        consecutive = 0
        rows.append((lat, lon, pd.DataFrame({k: v for k, v in d["daily"].items()
                                             if "member" not in k})))
        time.sleep(a.forecast_sleep)
    print(f"  lattice points obtained: {len(rows)} of {len(pts)}"
          + (f" ({len(errs)} failed: {sorted(set(errs))})" if errs else "")
          + (f"; served by {served_by}" if served_by else ""))
    meta["forecast_points_requested"] = len(pts)
    meta["forecast_points_obtained"] = len(rows)
    meta["forecast_errors"] = sorted(set(errs))
    meta["forecast_served_by"] = served_by

    if len(rows) >= 4:
        dates = pd.to_datetime(rows[0][2]["time"])
        assert all(pd.to_datetime(r[2]["time"]).equals(dates) for r in rows), "forecast calendars differ"
        nd = len(dates)
        tmax = np.column_stack([r[2]["temperature_2m_max"].to_numpy(float) for r in rows])
        tmin = np.column_stack([r[2]["temperature_2m_min"].to_numpy(float) for r in rows])
        prcp = np.column_stack([r[2]["precipitation_sum"].to_numpy(float) for r in rows])
        rmax = np.column_stack([r[2]["relative_humidity_2m_max"].to_numpy(float) for r in rows])
        rmin = np.column_stack([r[2]["relative_humidity_2m_min"].to_numpy(float) for r in rows])
        plat = np.array([r[0] for r in rows])
        tmean = (tmax + tmin) / 2.0
        ea = (tetens_kpa(tmin) * rmax / 100.0 + tetens_kpa(tmax) * rmin / 100.0) / 2.0
        vpd = np.maximum(tetens_kpa(tmean) - ea, 0.0)
        fday = {
            "tmax_c": tmax, "tmin_c": tmin, "tmean_c": tmean, "prcp_mm": prcp, "vp_pa": ea * 1000.0,
            "vpd_kpa": vpd, "gdd_week": np.maximum(tmean - GDD_BASE, 0.0),
            "warm_days": (tmax >= QUEST_TMAX).astype(float), "frost_days": (tmin <= 0.0).astype(float),
            "dayl_s": daylength_s(plat[None, :], dates.dayofyear.to_numpy()[:, None]),
        }
        snow_day = np.where(tmax <= 0.0, prcp, 0.0)

        def ftrail(x, how):
            c = np.vstack([np.zeros((1, x.shape[1])), np.nancumsum(x, axis=0)])
            s = c[TRAIL_DAYS:] - c[:-TRAIL_DAYS]
            out = np.full(x.shape, np.nan)
            out[TRAIL_DAYS - 1:] = s / TRAIL_DAYS if how == "mean" else s
            return out

        fday["prcp_28d"] = ftrail(prcp, "sum")
        fday["vpd_28d"] = ftrail(vpd, "mean")
        fday["tmean_28d"] = ftrail(tmean, "mean")
        fday["snow_cover_proxy"] = ftrail(snow_day, "sum")
        yr = dates.year.to_numpy()
        gc = np.empty_like(fday["gdd_week"])
        for y in np.unique(yr):                                    # resets on 1 January, like Daymet
            m = yr == y
            gc[m] = np.nancumsum(fday["gdd_week"][m], axis=0)
        fday["gdd_cum"] = gc

        k = iso_keys(pd.Series(dates))
        key = k.iso_year.to_numpy() * 100 + k.iso_week.to_numpy()
        st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        en = np.r_[st[1:], nd] - 1
        ndays = en - st + 1
        fwk = pd.DataFrame({"iso_year": k.iso_year.to_numpy()[st], "iso_week": k.iso_week.to_numpy()[st],
                            "week_start": k.week_start.to_numpy()[st], "n_days": ndays})
        fw = {}
        for c in ["tmax_c", "tmin_c", "tmean_c", "vp_pa", "vpd_kpa", "dayl_s"]:
            fw[c] = np.add.reduceat(fday[c], st, axis=0) / ndays[:, None]
        for c in ["prcp_mm", "gdd_week", "warm_days", "frost_days"]:
            fw[c] = np.add.reduceat(fday[c], st, axis=0)
        for c in ["gdd_cum", "prcp_28d", "vpd_28d", "tmean_28d", "snow_cover_proxy"]:
            fw[c] = fday[c][en]
        short = ndays < 7
        for c in FIELDS:
            fw[c] = fw[c].astype(float); fw[c][short] = np.nan

        # lattice -> cells: inverse-distance over the three nearest lattice points
        lat_pts = np.column_stack([plat, [r[1] for r in rows]])
        pxy = gpd.GeoSeries(gpd.points_from_xy(lat_pts[:, 1], lat_pts[:, 0]),
                            crs="EPSG:4326").to_crs("EPSG:5070")
        pxy = np.column_stack([pxy.x.values, pxy.y.values])
        dist, idx = cKDTree(pxy).query(cell_xy, k=min(3, len(rows)))
        wgt = 1.0 / np.maximum(dist, 1.0) ** 2
        wgt = wgt / wgt.sum(axis=1, keepdims=True)
        nc = len(grid)
        fc = {c: np.einsum("ck,wck->wc", wgt, fw[c][:, idx]) for c in FIELDS}
        fdf = pd.DataFrame({
            "cell_id": np.tile(grid.cell_id.to_numpy(), len(fwk)),
            "iso_year": np.repeat(fwk.iso_year.to_numpy(), nc),
            "iso_week": np.repeat(fwk.iso_week.to_numpy(), nc),
            "week_start": np.repeat(fwk.week_start.to_numpy(), nc)})
        for c in FIELDS:
            fdf[c] = fc[c].reshape(-1)
        for c in FIELDS:
            fdf[f"{c}_raw"] = fdf[c]                               # no bias model for a forecast product
        fdf[NONNEG] = fdf[NONNEG].clip(lower=0.0)
        fdf = fdf[fdf.week_start >= str(RUN_DATE.date() - pd.Timedelta(days=RUN_DATE.weekday()))]
        fdf["wx_source"] = OM_SOURCE
        fdf["wx_lag_days"] = 0
        fdf["issued_on"] = str(RUN_DATE.date())
        fcols = ["cell_id", "iso_year", "iso_week", "week_start"] + FIELDS + [f"{c}_raw" for c in FIELDS] \
            + ["wx_source", "wx_lag_days", "issued_on"]
        fdf[fcols].to_parquet(OUT / "weather_forecast_5km_weekly.parquet", index=False)
        print(f"wrote {OUT}/weather_forecast_5km_weekly.parquet: {len(fdf):,} rows, weeks "
              f"{sorted(fdf.week_start.unique())}")
        meta["forecast_coverage"] = sorted(fdf.week_start.unique().tolist())
        meta["forecast_lattice_step_m"] = step
    else:
        print("  too few forecast points to interpolate -- no forecast file written")
        meta["forecast_coverage"] = []

# ================================================================ provenance
meta.update({
    "nrt_source": GRIDMET_SOURCE,
    "nrt_source_url": f"{GRIDMET_BASE}/<var>_<year>.nc",
    "nrt_access": "netCDF4 with the '#mode=bytes' HTTP byte-range driver; only the HDF5 chunks "
                  "covering the Wisconsin window are transferred (their THREDDS/OPeNDAP server on "
                  "port 8080 is unreachable from this container)",
    "nrt_resolution": "1/24 degree (~4 km) daily, CONUS, land only",
    "nrt_variables": sorted(GRIDMET_VARS),
    "nrt_citation": "Abatzoglou, J.T. 2013. Development of gridded surface meteorological data for "
                    "ecological applications and modelling. Int. J. Climatol. 33:121-131. "
                    "https://doi.org/10.1002/joc.3413",
    "sources_rejected": {
        "gridMET THREDDS/OPeNDAP (port 8080)": "unreachable from this container",
        "NASA POWER": "reachable and near-real-time (2-3 day lag) but ~0.5 deg (~50 km) native "
                      "resolution; would need a 10x downscale to the 5 km frame. Documented "
                      "fallback only -- not used, because gridMET works at 4 km.",
        "Open-Meteo archive (ERA5)": "daily request limit already exhausted on this shared address",
    },
    "vp_method": "FAO-56 eq. 17 from gridMET rmax/rmin and tmmx/tmmn: "
                 "ea = (es(tmin)*rmax/100 + es(tmax)*rmin/100)/2, converted to Pa",
    "vpd_method": "Tetens saturation vapour pressure at the daily mean temperature minus ea, "
                  "floored at 0, averaged over the week -- identical to the Daymet layer, NOT "
                  "gridMET's own `vpd` variable",
    "daylength_method": "CBM model (Forsythe et al. 1995) with the 0.8333 deg refraction "
                        "coefficient, evaluated at each pixel latitude, then bias-corrected like "
                        "every other field",
    "interpolation": "daily nonlinearities evaluated at the native 4 km pixels, then weekly fields "
                     "interpolated bilinearly on the regular lat/lon grid to the 6,096 cell "
                     "centroids; weights over Great Lakes fill are dropped and the row renormalised, "
                     "with a nearest-valid-pixel fallback where the whole stencil is water",
    "gdd_base_c": GDD_BASE, "warm_day_tmax_c": QUEST_TMAX, "trailing_window_days": TRAIL_DAYS,
    "correction": {
        "fitted_on": "the overlap of gridMET and Daymet over the same cells and ISO weeks",
        "form": "per-variable, per-calendar-month; additive (corrected = raw - monthly bias) for "
                + ", ".join(c for c in FIELDS if c not in MULTIPLICATIVE | REBUILT)
                + "; multiplicative (corrected = raw * monthly Daymet/gridMET ratio) for "
                + ", ".join(sorted(MULTIPLICATIVE))
                + "; gdd_cum is not corrected directly but rebuilt as the cumulative sum of "
                  "corrected gdd_week within the calendar year of each week's last day",
        "clipping": "gdd_week and all non-negative columns floored at 0; warm_days and frost_days "
                    "clipped to [0, 7]",
        "columns": "the Daymet-named column carries the corrected value; `<col>_raw` carries the "
                   "uncorrected source value. Daymet rows in the combined layer have `_raw` equal "
                   "to the value, since Daymet is the reference.",
    },
    "missing_value_policy": "a week with fewer than 7 observed days is NaN, never averaged over a "
                            "short week; weeks after the source's last date are NaN; the trailing "
                            "28-day columns are NaN until 28 days of history exist. Nothing is "
                            "extrapolated or filled.",
    "week_convention": "ISO year / ISO week / Monday week_start, from pandas isocalendar -- the "
                       "same convention as out/weather_meta.json",
    "warning_gdd_cum": "gdd_cum resets on 1 January; do not difference it across the New Year.",
})
json.dump(meta, open(OUT / "weather_nrt_meta.json", "w"), indent=2, default=str)
print(f"wrote {OUT}/weather_nrt_meta.json")
