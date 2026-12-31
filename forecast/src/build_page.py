"""Pack the layers into one JSON file for the dashboard, quantised so the page stays small.

The 5 km grid is a true lattice, so a map is just a value per (ix, iy): the page draws rectangles on a
canvas rather than carrying 6,096 polygons. Each weekly field is scaled to 0-255 against its own maximum
across the season and base64-encoded, which is about 8 KB a week instead of 100.
"""
import base64
import json
import sys

import numpy as np
import pandas as pd

OUT, PAGE = sys.argv[1], sys.argv[2]
YEAR = int(sys.argv[3]) if len(sys.argv) > 3 else 2026        # season drawn on the map
SCORE_YEAR = int(sys.argv[4]) if len(sys.argv) > 4 else 2025  # season the scorecard was validated on

grid = pd.read_csv(f"{OUT}/grid_5km.csv")
hz = pd.read_parquet(f"{OUT}/hazard_5km_weekly.parquet")
hab = pd.read_parquet(f"{OUT}/habitat_5km.parquet")
cal = json.load(open(f"{OUT}/timing_calibration.json"))
hmeta = json.load(open(f"{OUT}/habitat_meta.json"))
wmeta = json.load(open(f"{OUT}/weather_meta.json"))
import os
VARIANTS = {"all": f"{OUT}/scorecard_holdout_real_{SCORE_YEAR}.csv",
            "scapularis": f"{OUT}/scorecard_holdout_real_Ixodes_scapularis_{SCORE_YEAR}.csv"}
cards = {k: pd.read_csv(v) for k, v in VARIANTS.items() if os.path.exists(v)}
card_is_real = bool(cards)
card = cards.get("all") if cards else pd.read_csv(f"{OUT}/scorecard_synthetic_{SCORE_YEAR}.csv")
state = pd.read_csv(f"{OUT}/lyme_state_year.csv")
cty = pd.read_csv(f"{OUT}/lyme_county_year.csv", dtype={"GEOID": str})
mon = pd.read_csv(f"{OUT}/lyme_finer_state_month.csv")

order = grid.sort_values(["iy", "ix"]).reset_index(drop=True)
idx = {c: i for i, c in enumerate(order.cell_id)}
n = len(order)


def pack(series_by_cell, vmax=None):
    a = np.zeros(n, dtype=float)
    for c, v in series_by_cell.items():
        i = idx.get(c)
        if i is not None and np.isfinite(v):
            a[i] = v
    vmax = vmax if vmax is not None else (np.nanmax(a) if np.isfinite(a).any() else 1.0)
    q = np.clip(np.round(255 * a / max(vmax, 1e-12)), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode(), float(vmax)


# the fitted forecast lives on block groups; spread it onto the grid for the map, by population
fc_layers, fc_max = {}, None
fcp = f"{OUT}/predictions_real_{YEAR}.parquet"
if os.path.exists(fcp):
    fc = pd.read_parquet(fcp)
    pick = "Forecast: place + season + weather"
    fc = fc[fc.model == pick] if (fc.model == pick).any() else fc[fc.model == fc.model.iloc[0]]
    xw = pd.read_csv(f"{OUT}/xwalk_bg_cell.csv", dtype={"GEOID": str})
    tot = xw.groupby("GEOID").pop_in_piece.transform("sum")
    xw["share"] = np.where(tot > 0, xw.pop_in_piece / tot.replace(0, np.nan), xw.w_bg)
    xw["share"] = xw["share"].fillna(xw.w_bg).fillna(0)
    j = fc[["GEOID", "iso_week", "pred"]].merge(xw[["GEOID", "cell_id", "share"]], on="GEOID", how="inner")
    j["v"] = j.pred * j.share
    cellwk = j.groupby(["iso_week", "cell_id"], as_index=False)["v"].sum()
    fc_max = float(cellwk.v.max())
    for wkk, gg in cellwk.groupby("iso_week"):
        b, _ = pack(dict(zip(gg.cell_id, gg.v)), fc_max)
        fc_layers[int(wkk)] = b
    print(f"forecast layers: {len(fc_layers)} weeks, max cell value {fc_max:.3f}")

h = hz[hz.iso_year == YEAR]
weeks = sorted(h.iso_week.unique())
gmax_h = float(h.hazard.max())
gmax_e = float(h.expected_encounters.max())
layers = {}
for wk in weeks:
    g = h[h.iso_week == wk]
    b1, _ = pack(dict(zip(g.cell_id, g.hazard)), gmax_h)
    b2, _ = pack(dict(zip(g.cell_id, g.expected_encounters)), gmax_e)
    layers[int(wk)] = {"hazard": b1, "enc": b2, **({"forecast": fc_layers[int(wk)]} if int(wk) in fc_layers else {}),
                       "week_start": str(pd.to_datetime(g.week_start.iloc[0]).date()),
                       "activity": float(g.activity.mean())}

hab_b, hab_max = pack(dict(zip(hab.cell_id, hab.frac_forest_total)))
hi_vals = dict(zip(hab.cell_id, hz.drop_duplicates("cell_id").set_index("cell_id").habitat_index.reindex(hab.cell_id).values))
hidx_b, hidx_max = pack(hi_vals)
pop_b, pop_max = pack(dict(zip(hz.drop_duplicates("cell_id").cell_id, hz.drop_duplicates("cell_id")["pop"])))

wk_state = hz[hz.iso_year == YEAR].groupby("iso_week", as_index=False).agg(
    hazard=("hazard", "mean"), nymph=("activity_nymph", "mean"), adult=("activity_adult", "mean"))
obs_curve = None
tp = f"{OUT}/tics_real_ticks.parquet"
if os.path.exists(tp):
    tt = pd.read_parquet(tp)
    oc = tt.groupby(["iso_year", "iso_week"], as_index=False).size().rename(columns={"size": "n"})
    piv = oc.pivot_table(index="iso_week", columns="iso_year", values="n", aggfunc="sum").reindex(range(1, 53)).fillna(0)
    isc = tt[tt.confirmed_species.astype(str).str.contains("scapularis", case=False, na=False)]
    ic = isc.groupby("iso_week", as_index=False).size().rename(columns={"size": "n"}) \
            .set_index("iso_week").reindex(range(1, 53)).fillna(0)
    obs_curve = {"week": list(range(1, 53)),
                 "all": {str(c): [int(v) for v in piv[c].tolist()] for c in piv.columns},
                 "scapularis": [int(v) for v in ic.n.tolist()],
                 "total": int(tt.shape[0]), "n_scapularis": int(len(isc))}

m = mon[mon.year >= 2022].groupby("month_num", as_index=False).cases.sum()
m["share"] = m.cases / m.cases.sum()

show = ["model", "spearman_places_season", "spearman_within_week_median", "capture_top20_places",
        "capture_top20_cellweeks", "peak_week_pred", "peak_week_obs", "coverage_80_live_cells",
        "poisson_deviance", "total_bias"]
doc = {
    "built_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    "year": YEAR,
    "score_year": SCORE_YEAR,
    "grid": {"n": n, "ix": order.ix.tolist(), "iy": order.iy.tolist(),
             "ix_max": int(order.ix.max()), "iy_max": int(order.iy.max()),
             "land": [round(v, 3) for v in order.land_frac.tolist()]},
    "weeks": layers, "week_list": [int(w) for w in weeks],
    "scales": {"hazard": gmax_h, "enc": gmax_e, "forest": hab_max, "habitat_index": hidx_max,
               "pop": pop_max, **({"forecast": fc_max} if fc_max else {})},
    "has_forecast": bool(fc_layers),
    "card_is_real": bool(card_is_real),
    "static": {"forest": hab_b, "habitat_index": hidx_b, "pop": pop_b},
    "curve": {"week": wk_state.iso_week.tolist(),
              "hazard": [round(v, 4) for v in wk_state.hazard.tolist()],
              "nymph": [round(v, 4) for v in wk_state.nymph.tolist()],
              "adult": [round(v, 4) for v in wk_state.adult.tolist()]},
    "obs_curve": obs_curve,
    "lyme_month": {"month": m.month_num.tolist(), "share": [round(v, 4) for v in m.share.tolist()]},
    "lyme_state": state[["year", "cases", "incidence_per_100k", "case_definition_era"]].tail(12).to_dict("records"),
    "lyme_top_counties": (cty[cty.year == cty.year.max()].nlargest(12, "incidence_per_100k")
                          [["county", "cases", "incidence_per_100k", "year"]].to_dict("records")),
    "calibration": cal,
    "effort_confound": (json.load(open(f"{OUT}/effort_confound.json"))
                        if os.path.exists(f"{OUT}/effort_confound.json") else None),
    "scorecard": card[[c for c in show if c in card.columns]].round(3).to_dict("records"),
    "scorecards": {k: v[[c for c in show if c in v.columns]].round(3).to_dict("records")
                   for k, v in cards.items()},
    "provenance": {
        "landcover": hmeta.get("land_cover", {}),
        "weather": {k: wmeta.get(k) for k in list(wmeta)[:12]},
        "grid": "US Census TIGER cartographic boundaries 2024; CONUS Albers EPSG:5070; 5,000 m cells",
        "population": "2020 Census block-group population-weighted centroids",
    },
}
json.dump(doc, open(f"{PAGE}/data.json", "w"), separators=(",", ":"))
import os
print(f"wrote {PAGE}/data.json  {os.path.getsize(f'{PAGE}/data.json')/1e6:.2f} MB; "
      f"{len(weeks)} weeks, {n:,} cells, hazard max {gmax_h:.3f}")
