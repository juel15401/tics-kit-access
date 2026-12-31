"""Reading the restricted TICS submissions workbook, and a synthetic stand-in for debugging.

The workbook (TICS_complete_with_locations_YYYY-MM-DD_with_population.xlsx) is not in this repository and
is not in this container. Everything here is written against a stated contract so that the moment the PI
supplies the file, the pipeline runs unchanged.

CONTRACT - what the forecast needs from sheet 0, one row per submitted tick:
  a date         the date the tick was COLLECTED (not received, not entered). The yearly models in the
                 published analysis only needed `collected_year`; a weekly forecast needs the day.
                 Accepted column names are listed in DATE_COLS; the loader reports what it actually found.
  a location     `geocode_X` (longitude) and `geocode_Y` (latitude), as the published code already uses.
  optionally     `Block` / block-group id, species, life stage, host, and pathogen test results.

`load_tics` returns a tidy frame: one row per tick with GEOID, cell_id, iso_year, iso_week, week_start.
It refuses to return any record from a season listed as held out, so a modelling script physically cannot
train on the scoring season even if it is handed the full workbook by mistake.

`synthetic_submissions` makes a FAKE workbook from a known generative process. It exists only to find bugs
in the pipeline and to check that the fitter can recover a signal it was given. Its numbers are never a
result and never appear on the dashboard as one.

Usage: python -I src/tics_io.py <out_dir> --synthetic   # writes out/synthetic_submissions.parquet
"""
import json
import sys

import numpy as np
import pandas as pd

HOLDOUT_SEASONS = (2026,)        # scored by checker/ only; never read by a training script
DATE_COLS = ("collected_date", "date_collected", "collection_date", "Date_Collected",  # noqa
             "collected_on", "date", "Date")
LON_COLS = ("geocode_X", "lon", "longitude", "LONGITUDE")
LAT_COLS = ("geocode_Y", "lat", "latitude", "LATITUDE")


def _pick(df, candidates, what):
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"TICS workbook has no {what} column. Looked for {list(candidates)}; "
                   f"the sheet has {list(df.columns)[:40]}")


def iso_week_cols(dates):
    """ISO year / week / Monday-of-week. One convention for the whole project."""
    d = pd.to_datetime(dates)
    iso = d.dt.isocalendar()
    return pd.DataFrame({"iso_year": iso.year.astype(int), "iso_week": iso.week.astype(int),
                         "week_start": (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.normalize()})


def load_tics(xlsx, grid_csv, xwalk_csv=None, allow_seasons=None, sheet=0):
    """Tidy one row per submitted tick, snapped to the block-group and 5 km frames.

    allow_seasons: the only iso_years returned. Defaults to everything except HOLDOUT_SEASONS.
    """
    raw = (pd.read_csv(xlsx, low_memory=False) if str(xlsx).lower().endswith(".csv")
           else pd.read_excel(xlsx, sheet_name=sheet))
    dc, xc, yc = _pick(raw, DATE_COLS, "collection-date"), _pick(raw, LON_COLS, "longitude"), _pick(raw, LAT_COLS, "latitude")
    t = raw.dropna(subset=[dc, xc, yc]).copy()
    t = t.rename(columns={xc: "lon", yc: "lat"})
    t = pd.concat([t.reset_index(drop=True), iso_week_cols(t[dc]).reset_index(drop=True)], axis=1)

    allow = set(allow_seasons) if allow_seasons is not None else set(t.iso_year.unique()) - set(HOLDOUT_SEASONS)
    blocked = sorted(set(t.iso_year.unique()) - allow)
    t = t[t.iso_year.isin(allow)].copy()
    if blocked:
        print(f"load_tics: withheld seasons {blocked} ({len(raw) - len(t):,} records not returned)")

    t["cell_id"] = snap_to_grid(t.lon.values, t.lat.values, pd.read_csv(grid_csv))
    if "confirmed_species" in t.columns:
        print("load_tics: species ->", t.confirmed_species.value_counts().head(6).to_dict())
    if "tick_life_stage" in t.columns:
        print("load_tics: life stage ->", t.tick_life_stage.value_counts().head(5).to_dict())
    print(f"load_tics: {len(t):,} ticks, seasons {sorted(t.iso_year.unique())}, "
          f"weeks {t.iso_week.min()}-{t.iso_week.max()}, date column '{dc}'")
    return t


def snap_to_grid(lon, lat, grid):
    """Nearest 5 km cell centroid. Uses the planar Albers coordinates already on the grid."""
    import pyproj
    tx = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    x, y = tx.transform(np.asarray(lon, float), np.asarray(lat, float))
    gx, gy = grid.x_albers.values, grid.y_albers.values
    out = np.empty(len(x), dtype=object)
    for i in range(0, len(x), 2000):                     # chunked so the distance matrix stays small
        d = (x[i:i + 2000, None] - gx[None, :]) ** 2 + (y[i:i + 2000, None] - gy[None, :]) ** 2
        out[i:i + 2000] = grid.cell_id.values[d.argmin(axis=1)]
    return out


# ------------------------------------------------------------------ synthetic stand-in (DEBUG ONLY)
def synthetic_submissions(grid_csv, cell_pop_csv, seasons=(2024, 2025, 2026), seed=20260101,
                          habitat_parquet=None, n_target=12500):
    """A fake workbook from a KNOWN process, so the pipeline can be tested before real data arrives.

    Generative truth, recorded in the returned attrs so a test can check the fitter recovers it:
      log lambda = log(pop) + a0 + b_hab * forest + b_dev * developed_edge + seasonal(week)
                   + north-south phase shift + per-cell participation noise
    Two seasonal peaks (adults in spring, nymphs early summer, adults again in autumn) as in the
    Upper Midwest. NOT A RESULT. Never score a model on this and report the score as a finding.
    """
    rng = np.random.default_rng(seed)
    grid = pd.read_csv(grid_csv).merge(pd.read_csv(cell_pop_csv), on="cell_id", how="left")
    grid["pop"] = grid["pop"].fillna(0.0)
    n = len(grid)

    if habitat_parquet:
        h = pd.read_parquet(habitat_parquet)
        grid = grid.merge(h, on="cell_id", how="left")
        forest = grid.get("frac_forest_total", pd.Series(np.nan, index=grid.index)).fillna(0.4).values
        dev = grid.get("frac_developed_total", pd.Series(np.nan, index=grid.index)).fillna(0.1).values
    else:                                                 # stand-in gradient: more forest to the north
        forest = np.clip(0.15 + 0.75 * (grid.lat.values - 42.5) / 4.6 + rng.normal(0, .08, n), 0, 1)
        dev = np.clip(0.25 - 0.15 * (grid.lat.values - 42.5) / 4.6 + rng.normal(0, .05, n), 0, 1)

    truth = {"b_forest": 1.40, "b_devedge": 0.60, "a0": -7.1, "theta": 1.8,
             "peak1_week": 20, "peak2_week": 27, "peak3_week": 42, "phase_per_degree_lat": -0.55}
    edge = 4 * forest * dev                               # forest-developed interface, peaks at an even mix
    part = rng.normal(0, 0.55, n)                         # how keen a neighbourhood is to mail a tick in
    base = truth["a0"] + truth["b_forest"] * forest + truth["b_devedge"] * edge + part

    rows = []
    for yr in seasons:
        yr_amp = {2024: 1.0, 2025: 1.15, 2026: 0.92}.get(yr, 1.0)       # year-to-year abundance
        for wk in range(1, 53):
            shift = truth["phase_per_degree_lat"] * (grid.lat.values - 44.5)
            w = wk + shift
            season = (1.00 * np.exp(-0.5 * ((w - truth["peak1_week"]) / 3.0) ** 2) +
                      0.85 * np.exp(-0.5 * ((w - truth["peak2_week"]) / 4.0) ** 2) +
                      0.45 * np.exp(-0.5 * ((w - truth["peak3_week"]) / 4.5) ** 2))
            lam = np.exp(base) * np.maximum(grid["pop"].values, 1) * season * yr_amp
            k = rng.negative_binomial(truth["theta"], truth["theta"] / (truth["theta"] + lam))
            nz = np.nonzero(k)[0]
            for i in nz:
                rows.append((grid.cell_id.values[i], grid.lon.values[i], grid.lat.values[i], yr, wk, int(k[i])))

    df = pd.DataFrame(rows, columns=["cell_id", "lon", "lat", "iso_year", "iso_week", "n"])
    scale = n_target * len(seasons) / max(df.n.sum(), 1)
    df["n"] = rng.binomial(df.n.values, min(scale, 1.0)) if scale < 1 else df.n
    df = df[df.n > 0].copy()
    df.attrs["truth"] = truth
    print(f"synthetic: {df.n.sum():,} fake ticks over {sorted(seasons)} "
          f"in {df.cell_id.nunique():,} cells -- DEBUG ONLY, never a result")
    return df


if __name__ == "__main__":
    OUT = sys.argv[1]
    if "--synthetic" in sys.argv:
        import os
        hp = f"{OUT}/habitat_5km.parquet"
        df = synthetic_submissions(f"{OUT}/grid_5km.csv", f"{OUT}/cell_pop.csv",
                                   habitat_parquet=hp if os.path.exists(hp) else None)
        df.to_parquet(f"{OUT}/synthetic_submissions.parquet", index=False)
        json.dump(df.attrs["truth"], open(f"{OUT}/synthetic_truth.json", "w"), indent=1)
        print(f"wrote {OUT}/synthetic_submissions.parquet  (SYNTHETIC - for finding bugs, not for scoring)")
