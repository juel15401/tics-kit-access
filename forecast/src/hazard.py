"""A 5 km weekly tick-encounter HAZARD layer, from habitat and weather, before any submission data exists.

This is a mechanistic prior, not a fitted model. It exists so the lab has a working statewide weekly map
on day one, and so the fitted forecast has something to be compared against once the TICS workbook arrives.
It is labelled as uncalibrated everywhere it appears, because nothing in it has yet seen a single tick.

Three multiplied parts, each defensible on its own:

  HABITAT   where Ixodes scapularis can persist. Deciduous and mixed forest with leaf litter, plus woody
            wetland, carry the ticks; the forest/developed edge and the wildland-urban interface are where
            people meet them; row crop and open water carry almost none. Combined on a 0-1 scale.
  ACTIVITY  whether ticks are questing this week. Adults quest whenever the ground is clear and daily
            maxima pass about 4-10 C, giving the spring and autumn peaks; nymphs emerge on accumulated
            warmth and drive the early-summer peak, which is the one that matters most for human disease.
            Nymphal timing is keyed to growing degree days base 10 C, with a dry-weather penalty because
            nymphs desiccate.
  EXPOSURE  how many people are there to meet them, from the 2020 block-group population on the grid.

  hazard             = habitat x activity                (risk per person-visit: the public risk map)
  expected_encounters = hazard x population               (what a submission forecast would look like)

The GDD windows and temperature thresholds are from the published Ixodes scapularis phenology literature
for the Upper Midwest and are recorded in PARAMS so the lab can change them; they are a starting point to
be replaced by fitted values, not a claim about Wisconsin specifically.

Usage: python -I src/hazard.py <out_dir>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

OUT = sys.argv[1]

PARAMS = {
    # habitat weights: relative contribution to tick persistence and to human contact
    "w_deciduous": 1.00, "w_mixed": 0.85, "w_evergreen": 0.35, "w_woody_wetland": 0.70,
    "w_forest_dev_edge": 0.60, "w_wui": 0.50, "w_crop": -0.25, "w_developed_high": -0.40,
    # adult questing: logistic in weekly mean daily maximum, centred near 7 C
    "adult_t50_c": 7.0, "adult_slope": 0.45,
    # nymph emergence: growing degree days base 10 C, a window over the accumulated total
    "nymph_gdd_start": 100.0, "nymph_gdd_peak": 200.0, "nymph_gdd_end": 1100.0,
    # desiccation: nymphal activity is cut when the trailing month has been dry
    "vpd_penalty_kpa": 0.85, "vpd_penalty_strength": 0.50,
    # snow shuts questing down
    "snow_block_mm": 20.0,
    # how much of a season's human encounters are nymphal rather than adult
    "nymph_share": 0.75,
}


def habitat_index(h):
    """0-1 suitability per cell. Missing classes are dropped, not guessed, and the weights renormalised."""
    g = lambda c: h[c].fillna(0.0).values if c in h.columns else None
    parts, used = [], []
    for col, key in [("frac_deciduous", "w_deciduous"), ("frac_mixed_forest", "w_mixed"),
                     ("frac_evergreen", "w_evergreen"), ("frac_woody_wetland", "w_woody_wetland"),
                     ("frac_crop", "w_crop"), ("frac_developed_high", "w_developed_high")]:
        v = g(col)
        if v is not None:
            parts.append(PARAMS[key] * v); used.append(col)
    if not any(c.startswith("frac_deciduous") for c in used) and "frac_forest_total" in h.columns:
        parts.append(PARAMS["w_deciduous"] * h.frac_forest_total.fillna(0).values)   # no split available
        used.append("frac_forest_total")
    for col, key in [("forest_dev_edge_km_per_km2", "w_forest_dev_edge"), ("wui_frac", "w_wui")]:
        v = g(col)
        if v is not None:
            v = v / max(np.nanpercentile(v, 99), 1e-9)                               # scale to its own top percentile
            parts.append(PARAMS[key] * np.clip(v, 0, 1.5)); used.append(col)
    if not parts:
        raise SystemExit("hazard.py: no habitat columns found - run src/habitat.py first")
    s = np.sum(parts, axis=0)
    lo, hi = np.nanpercentile(s, 2), np.nanpercentile(s, 98)
    return np.clip((s - lo) / max(hi - lo, 1e-9), 0, 1), used


def activity(w):
    """0-1 questing activity per cell-week, split into an adult and a nymphal component."""
    tmax = w.tmax_c.values
    adult = 1 / (1 + np.exp(-PARAMS["adult_slope"] * (tmax - PARAMS["adult_t50_c"])))
    gdd = w.gdd_cum.values
    a, p, b = PARAMS["nymph_gdd_start"], PARAMS["nymph_gdd_peak"], PARAMS["nymph_gdd_end"]
    nymph = np.where(gdd < a, 0.0, np.where(gdd <= p, (gdd - a) / (p - a),
                     np.where(gdd <= b, np.clip((b - gdd) / (b - p), 0, 1), 0.0)))
    vpd = w.vpd_28d.values
    dry = 1 - PARAMS["vpd_penalty_strength"] * np.clip((vpd - PARAMS["vpd_penalty_kpa"]) / PARAMS["vpd_penalty_kpa"], 0, 1)
    nymph = nymph * dry
    snow = np.where(w.snow_cover_proxy.values > PARAMS["snow_block_mm"], 0.0, 1.0)
    k = PARAMS["nymph_share"]
    act = (k * nymph + (1 - k) * adult) * snow
    return np.clip(act, 0, 1), np.clip(nymph, 0, 1), np.clip(adult * snow, 0, 1)


if __name__ == "__main__":
    hp = f"{OUT}/habitat_5km.parquet"
    if not os.path.exists(hp):
        raise SystemExit(f"hazard.py: {hp} not found - the habitat layer has not been built yet")
    h = pd.read_parquet(hp)
    comb = f"{OUT}/weather_combined_5km_weekly.parquet"
    wx = pd.read_parquet(comb if os.path.exists(comb) else f"{OUT}/weather_5km_weekly.parquet")
    wx = wx[wx.tmean_c.notna()].copy()
    pop = pd.read_csv(f"{OUT}/cell_pop.csv")
    grid = pd.read_csv(f"{OUT}/grid_5km.csv")

    hi, used = habitat_index(h)
    hidx = pd.DataFrame({"cell_id": h.cell_id.values, "habitat_index": hi})
    print(f"habitat index from {len(used)} layers: {used}")

    d = wx.merge(hidx, on="cell_id", how="left").merge(pop, on="cell_id", how="left")
    d["pop"] = d["pop"].fillna(0.0)
    d["habitat_index"] = d.habitat_index.fillna(d.habitat_index.median())
    act, nym, adu = activity(d)
    d["activity"], d["activity_nymph"], d["activity_adult"] = act, nym, adu
    d["hazard"] = d.habitat_index * d.activity
    d["expected_encounters"] = d.hazard * d["pop"]

    keep = ["cell_id", "iso_year", "iso_week", "week_start", "habitat_index", "activity",
            "activity_nymph", "activity_adult", "hazard", "pop", "expected_encounters"]
    d[keep].to_parquet(f"{OUT}/hazard_5km_weekly.parquet", index=False)

    wk = d.groupby(["iso_year", "iso_week"], as_index=False).agg(
        hazard=("hazard", "mean"), nymph=("activity_nymph", "mean"), adult=("activity_adult", "mean"),
        enc=("expected_encounters", "sum"))
    wk.to_csv(f"{OUT}/hazard_weekly_statewide.csv", index=False)
    peak = wk.loc[wk.hazard.idxmax()]
    print(f"statewide hazard peaks in ISO week {int(peak.iso_week)} of {int(peak.iso_year)}")
    print(wk[wk.iso_year == wk.iso_year.min()].set_index("iso_week")[["hazard", "nymph", "adult"]]
          .iloc[::4].round(3).to_string())
    json.dump({"params": PARAMS, "habitat_layers_used": used, "uncalibrated": True,
               "note": "mechanistic prior; has not seen any tick submission data"},
              open(f"{OUT}/hazard_meta.json", "w"), indent=1)
    print(f"wrote {OUT}/hazard_5km_weekly.parquet  (UNCALIBRATED hazard prior)")
