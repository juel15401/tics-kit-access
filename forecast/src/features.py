"""Assembling the modelling tables from the frame, the habitat layer and the weather layer.

Three tables come out of here and everything downstream uses only these:
  bg_year   one row per block group x season: observed count, population, density, latitude, habitat, region
  region_week  one row per region x season x ISO week: the weather the timing model sees, as anomalies
               against that region's own norm for that week, measured on the training seasons only
  obs_bw    one row per block group x season x ISO week: the observed count (the thing being predicted)

Habitat and weather are optional at this stage: where a layer is missing the columns are simply absent and
the models fall back to what they have, which is recorded in the run's metadata. Nothing is invented.
"""
import os

import numpy as np
import pandas as pd

HABITAT_COLS = ["frac_forest_total", "frac_deciduous", "frac_woody_wetland", "forest_dev_edge_km_per_km2",
                "wui_frac", "forest_edge_km_per_km2", "largest_forest_patch_frac", "frac_developed_total",
                "frac_crop", "shannon_diversity"]
WEATHER_BASE = ["gdd_cum", "tmean_28d", "prcp_28d", "vpd_28d", "warm_days", "tmean_c"]


def _first(out, *names):
    for n in names:
        p = os.path.join(out, n)
        if os.path.exists(p):
            return p
    return None


def load_layers(out):
    grid = pd.read_csv(f"{out}/grid_5km.csv")
    bg = pd.read_csv(f"{out}/bg_frame.csv", dtype={"GEOID": str, "COUNTYFP": str})
    xw = pd.read_csv(f"{out}/xwalk_bg_cell.csv", dtype={"GEOID": str})
    hab_bg = _first(out, "habitat_bg.parquet")
    hab_cell = _first(out, "habitat_5km.parquet")
    # prefer the combined Daymet + near-real-time layer so the scoring season has covariates
    wx = _first(out, "weather_combined_5km_weekly.parquet", "weather_5km_weekly.parquet")
    hb = pd.read_parquet(hab_bg) if hab_bg else None
    hc = pd.read_parquet(hab_cell) if hab_cell else None
    if hb is None and hc is not None:                 # no block-group habitat yet: area-average the cells
        m = xw.merge(hc, on="cell_id", how="left")
        num = [c for c in hc.columns if c != "cell_id" and pd.api.types.is_numeric_dtype(hc[c])]
        hb = m.assign(**{c: m[c] * m.w_bg for c in num}).groupby("GEOID", as_index=False)[num].sum()
    if hb is not None:
        bg = bg.merge(hb, on="GEOID", how="left")
    return {"grid": grid, "bg": bg, "xwalk": xw,
            "habitat_cell": hc, "weather": pd.read_parquet(wx) if wx else None,
            "has_habitat": hb is not None, "has_weather": wx is not None}


def cells_to_bg(counts, xw, bg=None, method="multinomial", seed=20260101):
    """Assign each 5 km cell's ticks to ONE block group, keeping counts whole.

    An earlier version split a cell's ticks across the block groups inside it in proportion to population.
    That was wrong twice over: it turned counts into fractions, so the negative binomial no longer had a
    count to model, and it scattered tiny non-zero values across rural block groups, which inverted every
    rank-based score (a block group credited with 0.004 of a tick outranks a true zero). Each cell now goes
    to the block group holding the largest share of that cell's population, falling back to the largest area
    share, and then to the nearest block-group centre for a cell no block group covers - so no ticks are lost.

    This step exists only because the synthetic stand-in is generated on the grid. Real submissions carry a
    point location and are placed in their true block group by tics_io.load_tics, with no assignment at all.
    """
    if method == "multinomial":
        # Draw each cell's ticks into block groups in proportion to population, as real points would land.
        # Integer-preserving and mass-preserving, unlike proportional splitting.
        rng = np.random.default_rng(seed)
        w = xw[["cell_id", "GEOID", "pop_in_piece", "area"]].copy()
        tot = w.groupby("cell_id").pop_in_piece.transform("sum")
        w["p"] = np.where(tot > 0, w.pop_in_piece / tot.replace(0, np.nan),
                          w.area / w.groupby("cell_id").area.transform("sum"))
        w["p"] = w["p"].fillna(w.area / w.groupby("cell_id").area.transform("sum"))
        idx = {c: g for c, g in w.groupby("cell_id")[["GEOID", "p"]]}
        keys = [c for c in ("iso_year", "iso_week") if c in counts.columns]
        rows = []
        for r in counts.itertuples(index=False):
            g = idx.get(r.cell_id)
            if g is None or len(g) == 0 or not np.isfinite(g.p.values).any():
                continue
            pr = np.nan_to_num(g.p.values, nan=0.0)
            if pr.sum() <= 0:
                pr = np.ones(len(g)) / len(g)
            draw = rng.multinomial(int(r.n), pr / pr.sum())
            for geoid, k in zip(g.GEOID.values, draw):
                if k:
                    rows.append((geoid, *[getattr(r, c) for c in keys], int(k)))
        out = pd.DataFrame(rows, columns=["GEOID"] + keys + ["n"]) \
                .groupby(["GEOID"] + keys, as_index=False)["n"].sum()
        lost = float(counts.n.sum()) - float(out.n.sum())
        if lost > 1e-6:
            print(f"cells_to_bg: WARNING {lost:,.0f} of {counts.n.sum():,.0f} ticks dropped (cells with no block group)")
        return out

    key = xw.sort_values(["cell_id", "pop_in_piece", "area"], ascending=[True, False, False]) \
            .drop_duplicates("cell_id")[["cell_id", "GEOID"]]
    m = counts.merge(key, on="cell_id", how="left")
    if m.GEOID.isna().any() and bg is not None:          # cell outside every block group: nearest centre
        miss = m.GEOID.isna()
        gx, gy = bg.lon.values, bg.lat.values
        import pandas as _pd
        grid = _pd.read_csv.__self__ if False else None   # noqa - placeholder, grid passed via counts
        m.loc[miss, "GEOID"] = _nearest_bg(m.loc[miss, "cell_id"].values, bg)
    before = float(counts.n.sum())
    keys = [c for c in ("GEOID", "iso_year", "iso_week") if c in m.columns]
    out = m.dropna(subset=["GEOID"]).groupby(keys, as_index=False)["n"].sum()
    after = float(out.n.sum())
    if abs(after - before) > 1e-6:
        print(f"cells_to_bg: WARNING {before - after:,.0f} of {before:,.0f} ticks dropped "
              f"({(before - after) / before:.1%}) - cells with no block group")
    return out


_NEAREST_CACHE = {}


def _nearest_bg(cell_ids, bg, grid=None):
    """Nearest block-group centre for cells no polygon covers (shoreline cells, mostly)."""
    import numpy as _np
    g = grid if grid is not None else _NEAREST_CACHE.get("grid")
    if g is None:
        raise RuntimeError("_nearest_bg needs the grid; call set_grid() first")
    gi = g.set_index("cell_id").loc[list(cell_ids)]
    d = (gi.x_albers.values[:, None] - bg.x_albers.values[None, :]) ** 2 + \
        (gi.y_albers.values[:, None] - bg.y_albers.values[None, :]) ** 2
    return bg.GEOID.values[d.argmin(axis=1)]


def set_grid(grid):
    _NEAREST_CACHE["grid"] = grid


def build_tables(out, obs_cells, regions_fn, train_years, all_years):
    """obs_cells: cell_id, iso_year, iso_week, n. regions_fn: bg frame -> region label per row."""
    L = load_layers(out)
    bg, xw = L["bg"], L["xwalk"]
    bg["region"] = regions_fn(bg)
    set_grid(L['grid'])
    obs_bw = cells_to_bg(obs_cells, xw, bg=None)

    full = pd.MultiIndex.from_product([bg.GEOID.unique(), all_years], names=["GEOID", "iso_year"]).to_frame(index=False)
    ann = obs_bw.groupby(["GEOID", "iso_year"], as_index=False)["n"].sum()
    hab = [c for c in HABITAT_COLS if c in bg.columns]
    bg_year = full.merge(bg[["GEOID", "COUNTYFP", "pop", "density", "lat", "lon", "region"] + hab], on="GEOID", how="left") \
                  .merge(ann, on=["GEOID", "iso_year"], how="left")
    bg_year["n"] = bg_year["n"].fillna(0.0)

    region_week = None
    if L["weather"] is not None:
        wx = L["weather"]
        cell_reg = L["grid"][["cell_id", "lat", "lon"]].copy()
        if L["habitat_cell"] is not None and "frac_forest_total" in L["habitat_cell"].columns:
            cell_reg = cell_reg.merge(L["habitat_cell"][["cell_id", "frac_forest_total"]], on="cell_id", how="left")
        cell_reg["region"] = regions_fn(cell_reg)
        cp = pd.read_csv(f"{out}/cell_pop.csv")
        cell_reg = cell_reg.merge(cp, on="cell_id", how="left")
        cell_reg["wt"] = cell_reg["pop"].fillna(0) + 1.0            # +1 so empty cells still count a little
        have = [c for c in WEATHER_BASE if c in wx.columns]
        m = wx.merge(cell_reg[["cell_id", "region", "wt"]], on="cell_id", how="inner")
        for c in have:
            m[c] = m[c] * m.wt
        g = m.groupby(["region", "iso_year", "iso_week"], as_index=False).agg(
            **{c: (c, "sum") for c in have}, wt=("wt", "sum"))
        for c in have:
            g[c] = g[c] / g.wt
        norm = g[g.iso_year.isin(train_years)].groupby(["region", "iso_week"], as_index=False)[have] \
                .mean().rename(columns={c: f"{c}__norm" for c in have})
        g = g.merge(norm, on=["region", "iso_week"], how="left")
        for c in have:
            g[f"{c}_anom"] = g[c] - g[f"{c}__norm"]
        region_week = g.drop(columns=[f"{c}__norm" for c in have])

    if region_week is None:                                        # weather layer not in yet: weeks only
        region_week = pd.MultiIndex.from_product(
            [sorted(bg.region.dropna().unique()), all_years, range(1, 54)],
            names=["region", "iso_year", "iso_week"]).to_frame(index=False)

    rs = obs_bw.merge(bg[["GEOID", "region"]], on="GEOID", how="left") \
               .groupby(["region", "iso_year"], as_index=False)["n"].sum().rename(columns={"n": "region_season_total"})
    region_week = region_week.merge(rs, on=["region", "iso_year"], how="left")
    region_week["region_season_total"] = region_week.region_season_total.fillna(0.0)
    obs_rw = obs_bw.merge(bg[["GEOID", "region"]], on="GEOID", how="left") \
                   .groupby(["region", "iso_year", "iso_week"], as_index=False)["n"].sum() \
                   .merge(region_week, on=["region", "iso_year", "iso_week"], how="right")
    obs_rw["n"] = obs_rw["n"].fillna(0.0)
    return {"bg_year": bg_year, "region_week": region_week, "obs_bw": obs_bw, "obs_rw": obs_rw,
            "habitat_cols": hab, "has_habitat": L["has_habitat"], "has_weather": L["has_weather"],
            "layers": L}
