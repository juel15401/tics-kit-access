# Weekly tick-encounter forecast for Wisconsin

A weekly forecast of where and when people in Wisconsin meet ticks, on a 5 km statewide grid and by Census
block group, with the two baselines it has to beat and a scoring harness that keeps the test season honest.

This sits beside the yearly kit-access analysis in the parent repository and does not change it.

## What it does

Expected submissions in block group *b* in ISO week *w* are split into a place part and a timing part:

```
lambda(b, w) = N(b) * p(w | region(b))
```

* **PLACE** `N(b)` — negative binomial on season totals, offset log 2020 population, with habitat (forest,
  the forest/developed edge, the wildland-urban interface, patch structure), population density, latitude
  and — when kit tracking is supplied — kit access, the participation term the published analysis found
  mattered.
* **TIMING** `p(w | region)` — the share of a season falling in each ISO week, fitted on climate region by
  week with a cyclic harmonic basis plus weather anomalies. Phenology is regionally shared, not
  block-group specific, so this is where the seasonal curve lives.

Written this way, the question "is place predictable but timing not?" is answered by one ablation: fit
timing with the harmonics alone, then with weather added, and score both on a season nobody has seen.

## Holdout discipline

`tics_io.load_tics` refuses to return any season listed in `HOLDOUT_SEASONS`, so a training script cannot
see the season it will be judged on even if it is handed the whole workbook. `run_backtest.py` refuses to
run when the test season appears in `--train`. `checker/score_holdout.py` is the only script that opens the
held-out season; it scores predictions the models already committed to on disk.

Every model is scored on the same complete block-group x week universe. A model that is silent about a
cell is scored as having predicted zero there — otherwise a sparse baseline is flattered by being graded
only where it chose to speak.

## Result so far

Fitted on 2024 (5,801 ticks), scored on 2025 (5,634 ticks), across 247,934 block-group weeks:

| | share of ticks in the top fifth of predicted places | Poisson deviance |
|---|---|---|
| Forecast (place + season) | **0.782** | 0.131 |
| Baseline 1 — yearly "Kits per resident" | 0.758 | 0.136 |
| Baseline 2 — last year, same place and week | 0.748 | 0.775 |

Blacklegged ticks only, which is the Lyme-relevant target: **0.811** against 0.768 and 0.636.

Two honest negatives. Adding weather anomalies changed the held-out score by less than 0.001 — on two
seasons there is no evidence yet that week-to-week timing is predictable beyond the seasonal curve. And
the season total was over-predicted by 12%, so a live forecast should be rescaled against submissions
received so far.

Only one season was available to train on there, because the public file holds two and one must be held out.

The award's own protocol has also now been run: fitted on **2024 and 2025 together** and asked to forecast
**2026**, using gridMET for the 2026 weather that Daymet does not yet publish. Those predictions are written
to `out/predictions_real_2026.parquet` and are sealed — scoring them needs only the 2026 submissions, handed
to `checker/score_holdout.py`.

### The error has a direction, and it names what is missing

County rank agreement between forecast and submissions is Spearman 0.75, but the residuals lean one way.
The counties the model most under-rates are Wood (observed 1st, predicted 25th) and Clark (4th against
32nd) — Marshfield Clinic's own catchment, where the kits are. The ones it most over-rates are forested
north-western counties with few kits. Lacking kit tracking, the model cannot separate "more ticks here"
from "more people here with a kit who will post one", so it reads the map as habitat. Supplying the 2025
and 2026 kit-tracking files is the largest single accuracy gain available.

## Running it

```bash
python -I src/frame.py          data out      # block groups, 5 km grid, crosswalk
python -I src/habitat.py        --root .      # NLCD 2021 land cover per cell and block group
python -I src/weather.py        data out      # Daymet V4 weekly covariates
python -I src/lyme_data.py      --download    # Wisconsin DHS Lyme series
python -I src/calibrate_timing.py out         # pin the hazard layer to the DHS onset curve
python -I src/hazard.py         out           # mechanistic 5 km weekly hazard prior

TICS_XLSX=<workbook-or-csv> python -I src/run_backtest.py out --train 2024,2025 --test 2026
TICS_FILE=<workbook-or-csv>  python -I checker/score_holdout.py out 2026
```

`TICS_SPECIES=Ixodes_scapularis` restricts both to the Lyme vector.

`src/tics_io.py --synthetic` writes a fake workbook from a known generative process. It exists to find bugs
and to check the fitter recovers a signal it was given. It is never a result.

## Data notes

* The 2024-25 submissions file is **treated as restricted** pending a ruling from the study team and
  Marshfield. It carries per-submission coordinates at full precision beside record and kit identifiers,
  which sits oddly with this repository's statement that locations are withheld to protect participant
  privacy. Nothing finer than a 5 km cell is produced, stored or published by this code; the file itself is
  neither redistributed nor linked from here, and `TICS_FILE` / `TICS_XLSX` point at a local copy the
  operator supplies. Confirm its status before citing it.
* The Lyme case definition changed on **1 January 2022**, not 2025. 2025 is a separate break caused by
  electronic case reporting of erythema migrans — ascertainment, not definition. County counts for
  2012-2021 systematically under-report. DHS assigns cases by county of residence, not exposure.
* Daymet is an archive product released about a year late and has no 2026 data, so it can train the model
  but cannot drive a live forecast; `src/weather_nrt.py` covers the near-real-time source.
* NLCD puts forested wetland in its own class, so headline forest cover understates northern Wisconsin.
  Upland forest and woody wetland are kept apart on purpose: saturated ground suppresses questing.

`dashboard.html` is the page the PI uses; it expects a `data.json` built by `src/build_page.py`.
