"""The only script that opens the held-out season. Scores every model's prediction against it.

Separated from the fitting code on purpose. The building scripts call tics_io.load_tics, which refuses to
return a season listed in HOLDOUT_SEASONS, so a modelling run physically cannot see the season it will be
judged on - even if someone hands it the whole workbook. This script is handed the season deliberately,
scores what the models already committed to in writing, and writes the scorecard.

Usage: TICS_FILE=<workbook-or-csv> python -I checker/score_holdout.py <out_dir> <season> [species]
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import features, model, score                                      # noqa: E402
from tics_io import load_tics                                      # noqa: E402

OUT, SEASON = sys.argv[1], int(sys.argv[2])
SPECIES = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("TICS_SPECIES")
FILE = os.environ.get("TICS_FILE") or os.environ.get("TICS_XLSX")
if not FILE:
    sys.exit("set TICS_FILE to the submissions workbook or csv")

tag = "real" + (("_" + SPECIES) if SPECIES else "")
pred = pd.read_parquet(f"{OUT}/predictions_{tag}_{SEASON}.parquet")
universe = pd.read_parquet(f"{OUT}/universe_{tag}_{SEASON}.parquet")

t = load_tics(FILE, f"{OUT}/grid_5km.csv", allow_seasons={SEASON})   # deliberately handed the holdout
if SPECIES:
    t = t[t.confirmed_species.astype(str).str.contains(SPECIES, case=False, na=False)]
    print(f"checker: filtered to '{SPECIES}': {len(t):,} ticks")
obs_cells = t.groupby(["cell_id", "iso_year", "iso_week"], as_index=False).size().rename(columns={"size": "n"})

L = features.load_layers(OUT)
features.set_grid(L["grid"])
obs = features.cells_to_bg(obs_cells, L["xwalk"])
print(f"checker: season {SEASON} holds {obs.n.sum():,.0f} ticks in {obs.GEOID.nunique():,} block groups")

entries = {m: g.drop(columns="model") for m, g in pred.groupby("model")}
card, detail = score.scorecard(entries, obs, universe=universe)
pd.set_option("display.width", 260, "display.max_columns", 40)
show = ["model", "spearman_all", "spearman_within_week_median", "spearman_places_season",
        "capture_top20_places", "capture_top20_cellweeks", "peak_week_pred", "peak_week_obs",
        "coverage_80_live_cells", "poisson_deviance", "total_bias"]
print(f"\nHELD-OUT SCORECARD - season {SEASON}, {len(entries)} models, "
      f"{len(universe):,} block-group weeks\n")
print(card[[c for c in show if c in card.columns]].round(3).to_string(index=False))
card.to_csv(f"{OUT}/scorecard_holdout_{tag}_{SEASON}.csv", index=False)

wk = obs.groupby("iso_week", as_index=False).n.sum().rename(columns={"n": "observed"})
for m, g in entries.items():
    wk = wk.merge(g.groupby("iso_week", as_index=False).pred.sum().rename(columns={"pred": m}),
                  on="iso_week", how="outer")
wk.fillna(0).to_csv(f"{OUT}/weekly_curve_holdout_{tag}_{SEASON}.csv", index=False)
best = card.model.iloc[0]
detail[best]["cells"].to_parquet(f"{OUT}/holdout_cells_{tag}_{SEASON}.parquet", index=False)
json.dump({"season": SEASON, "species": SPECIES or "all", "best": best,
           "ticks": float(obs.n.sum()), "models": list(entries)},
          open(f"{OUT}/holdout_meta_{tag}_{SEASON}.json", "w"), indent=1)
print(f"\nwrote {OUT}/scorecard_holdout_{SEASON}.csv")
