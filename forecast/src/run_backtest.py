"""Fit on earlier seasons, forecast an unseen one, score it against both baselines, write the dashboard data.

Protocol with the real workbook: TRAIN on 2024 and 2025, SCORE on 2026. The 2026 season is never read here -
tics_io.load_tics refuses to return a held-out season, and the 2026 scoring is done by checker/score_holdout.py,
which is the only script that opens it.

Run with --synthetic to exercise the whole machine on fake data: it trains on 2024 and scores 2025, which is
the same shape of problem one year earlier. Those scores are a test that the code works, never a finding.

Usage: python -I src/run_backtest.py <out_dir> --synthetic [--train 2024] [--test 2025] [--no-weather]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features, model, score                                       # noqa: E402
from baselines import (fit_yearly_nb, baseline_yearly_weekly, baseline_last_year,  # noqa: E402
                       seasonal_share)

OUT = sys.argv[1]
SYN = "--synthetic" in sys.argv
NOWX = "--no-weather" in sys.argv


def arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


# --train takes a comma-separated list and is honoured on every run. An earlier version ignored it unless
# --synthetic was passed and silently used [2024, 2025], so asking it to train on 2024 and score 2025 trained
# on 2025 as well and then scored itself on it. The assertion below makes that impossible to repeat.
TRAIN = sorted({int(y) for y in str(arg("--train", "2024" if SYN else "2024,2025")).split(",")})
TEST = int(arg("--test", 2025 if SYN else 2026))
if TEST in TRAIN:
    sys.exit(f"refusing to run: season {TEST} is in the training set {TRAIN}. A model cannot be scored on a "
             f"season it was fitted on.")
ALL = sorted(set(TRAIN + [TEST]))
print(f"train {TRAIN} -> score {TEST}")

if SYN:
    obs_cells = pd.read_parquet(f"{OUT}/synthetic_submissions.parquet")[["cell_id", "iso_year", "iso_week", "n"]]
    print(f"SYNTHETIC RUN - fake ticks, for checking the pipeline. train {TRAIN} -> score {TEST}")
else:
    from tics_io import load_tics
    xl = os.environ.get("TICS_XLSX")
    if not xl:
        sys.exit("set TICS_XLSX to the restricted workbook, or pass --synthetic")
    species = os.environ.get("TICS_SPECIES")           # e.g. Ixodes_scapularis; default is every species
    t = load_tics(xl, f"{OUT}/grid_5km.csv", allow_seasons=set(TRAIN))
    if species:
        t = t[t.confirmed_species.astype(str).str.contains(species, case=False, na=False)]
        print(f"filtered to species matching '{species}': {len(t):,} ticks")
    obs_cells = t.groupby(["cell_id", "iso_year", "iso_week"], as_index=False).size().rename(columns={"size": "n"})

T = features.build_tables(OUT, obs_cells, model.climate_regions, TRAIN, ALL)
bgy, rw, obs_bw, obs_rw = T["bg_year"], T["region_week"], T["obs_bw"], T["obs_rw"]
print(f"habitat layer: {'yes' if T['has_habitat'] else 'NOT YET'}; weather layer: {'yes' if T['has_weather'] else 'NOT YET'}; "
      f"habitat terms {T['habitat_cols']}")

tr_bgy, te_bgy = bgy[bgy.iso_year.isin(TRAIN)], bgy[bgy.iso_year == TEST]
tr_rw, te_rw = obs_rw[obs_rw.iso_year.isin(TRAIN)], rw[rw.iso_year == TEST]
tr_obs, te_obs = obs_bw[obs_bw.iso_year.isin(TRAIN)], obs_bw[obs_bw.iso_year == TEST]
te_rw = te_rw.merge(te_bgy.groupby("region", as_index=False).size()[["region"]], on="region", how="inner")
# the target season's region totals are unknown at forecast time; the place model supplies them
te_rw = te_rw.assign(region_season_total=1.0)

# ---------------------------------------------------------------- our model, with and without weather
preds, meta = {}, {}
place = model.fit_place(tr_bgy, T["habitat_cols"])
variants = [("Forecast: place + season", False)] + ([] if NOWX or not T["has_weather"] else
                                                    [("Forecast: place + season + weather", True)])
for label, usewx in variants:
    tm = model.fit_timing(tr_rw, use_weather=usewx)
    f = model.forecast(place, tm, te_bgy, te_rw)
    preds[label] = f
    meta[label] = {"weather_terms": tm["weather"], "place_terms": place.design, "theta": place.theta}

# ---------------------------------------------------------------- baselines
yb = fit_yearly_nb(tr_bgy.groupby(["GEOID", "iso_year"], as_index=False).agg(
    n=("n", "sum"), pop=("pop", "first"), density=("density", "first"), lat=("lat", "first")))
share, _ = seasonal_share(tr_obs)
preds["Baseline 1: yearly 'Kits per resident' model"] = baseline_yearly_weekly(yb, te_bgy, share)
preds["Baseline 2: last year, same place and week"] = baseline_last_year(obs_bw, TEST, smooth_weeks=0)
preds["Baseline 2b: last year, 3-week smoothed"] = baseline_last_year(obs_bw, TEST, smooth_weeks=1)

# ---------------------------------------------------------------- score
# every model is scored on the same complete block-group x week grid for the season
universe = pd.MultiIndex.from_product(
    [te_bgy.GEOID.unique(), [TEST], range(1, 54)], names=["GEOID", "iso_year", "iso_week"]).to_frame(index=False)

tag = ("synthetic" if SYN else "real") + (("_" + os.environ["TICS_SPECIES"]) if os.environ.get("TICS_SPECIES") else "")
# On a real run the scoring season was never loaded, so there is nothing here to score against. Write the
# predictions and stop: checker/score_holdout.py is the only script that opens the held-out season.
if te_obs.n.sum() <= 0:
    allp = pd.concat([p.assign(model=k) for k, p in preds.items()], ignore_index=True)
    allp.to_parquet(f"{OUT}/predictions_{tag}_{TEST}.parquet", index=False)
    universe.to_parquet(f"{OUT}/universe_{tag}_{TEST}.parquet", index=False)
    json.dump({"synthetic": SYN, "train_years": TRAIN, "test_year": TEST,
               "has_habitat": bool(T["has_habitat"]), "has_weather": bool(T["has_weather"]),
               "habitat_terms": T["habitat_cols"], "baseline1_variant": yb.variant, "variants": meta,
               "models": list(preds), "place_irr": place.irr().to_dict("records")},
              open(f"{OUT}/run_meta_{tag}_{TEST}.json", "w"), indent=1, default=float)
    print(f"\n{len(preds)} models fitted on {TRAIN}; predictions for {TEST} written to "
          f"{OUT}/predictions_{tag}_{TEST}.parquet")
    print(f"season {TEST} was never loaded here. Score it with:\n"
          f"  python -I checker/score_holdout.py {OUT} {TEST}")
    sys.exit(0)

card, detail = score.scorecard(preds, te_obs, universe=universe)
pd.set_option("display.width", 260, "display.max_columns", 40)
show = ["model", "spearman_all", "spearman_within_week_median", "spearman_places_season",
        "capture_top20_places", "capture_top20_cellweeks", "peak_week_pred", "peak_week_obs",
        "coverage_80", "poisson_deviance", "total_bias"]
print("\n" + ("SYNTHETIC " if SYN else "") + f"SCORECARD - season {TEST} held out\n")
print(card[show].round(3).to_string(index=False))

card.to_csv(f"{OUT}/scorecard_{tag}_{TEST}.csv", index=False)
best = card.model.iloc[0]
detail[best]["cells"].to_parquet(f"{OUT}/pred_cells_{tag}_{TEST}.parquet", index=False)
preds[best].to_parquet(f"{OUT}/forecast_{tag}_{TEST}.parquet", index=False)
wk = te_obs.groupby("iso_week", as_index=False).n.sum().merge(
    preds[best].groupby("iso_week", as_index=False).pred.sum(), on="iso_week", how="outer").fillna(0)
wk.to_csv(f"{OUT}/weekly_curve_{tag}_{TEST}.csv", index=False)
json.dump({"synthetic": SYN, "train_years": TRAIN, "test_year": TEST, "best_model": best,
           "has_habitat": bool(T["has_habitat"]), "has_weather": bool(T["has_weather"]),
           "habitat_terms": T["habitat_cols"], "baseline1_variant": yb.variant, "variants": meta,
           "place_irr": place.irr().to_dict("records")},
          open(f"{OUT}/run_meta_{tag}_{TEST}.json", "w"), indent=1, default=float)
print(f"\nwrote {OUT}/scorecard_{tag}_{TEST}.csv and {OUT}/forecast_{tag}_{TEST}.parquet")
if SYN:
    print("REMINDER: these numbers come from fake ticks. They show the pipeline runs; they are not a result.")
