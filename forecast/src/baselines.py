"""The two things the weekly forecast has to beat.

Baseline 1 - "Kits per resident", the model in the published analysis
  (kit_access/kit_volume_models.py): negative binomial on ANNUAL block-group tick counts,
  offset log 2020 population, covariates log2 kits per 1,000 residents within reach, log2 population
  density and latitude. It has no weather and no week. To score it weekly at all it has to be given a
  weekly allocation, so its annual prediction is spread across weeks using the statewide seasonal share
  measured on the TRAINING years only. That is the most generous reading of a yearly model, and it is
  stated on the dashboard: the yearly model is not being handicapped, it is being extended.
  Where kit tracking is unavailable the same model runs without the kit term, and the variant that ran
  is recorded in the output.

Baseline 2 - "Last year, same place, same week": the count in the same block group in the same ISO week
  of the previous season. Block-group weeks are mostly zero, so a raw lag is extremely sparse; the
  smoothed variant averages the previous season over a 3-week window centred on the same week, which is
  a stronger and fairer opponent. Both are scored.

Neither baseline has ever been scored on an unseen season. That is the point of this harness.

Usage: imported by model.py and checker/score_holdout.py
"""
import numpy as np
import pandas as pd

from nbfit import fit_nb


def seasonal_share(train, week_col="iso_week", n_col="n"):
    """Statewide share of a season's ticks falling in each ISO week, from the training years only."""
    s = train.groupby(week_col)[n_col].sum()
    s = s.reindex(range(1, 54), fill_value=0).astype(float)
    tot = s.sum()
    yrs = train[["iso_year"]].drop_duplicates().shape[0]
    return (s / tot) if tot > 0 else pd.Series(1 / 53, index=range(1, 54)), yrs


def fit_yearly_nb(bg_year, kit_col="kits_per_1000"):
    """The published yearly model on annual block-group totals. bg_year needs n, pop, density, lat."""
    d = bg_year[bg_year["pop"] > 0].copy()
    L = lambda v: np.log2(np.maximum(v, 1))
    cols = {"intercept": 1.0, "log2_density": L(d.density.values), "lat": d.lat.values}
    variant = "density + latitude (no kit tracking supplied)"
    if kit_col in d.columns and d[kit_col].notna().any():
        cols = {"intercept": 1.0, "log2_kits_per_1000": L(d[kit_col].fillna(d[kit_col].median()).values),
                "log2_density": L(d.density.values), "lat": d.lat.values}
        variant = "kits per resident + density + latitude (as published)"
    X = np.column_stack([np.full(len(d), v) if np.isscalar(v) else v for v in cols.values()])
    fit = fit_nb(d.n.values, X, np.log(d["pop"].values), names=list(cols))
    fit.variant = variant
    fit.design = list(cols)
    print(f"baseline 1 'Kits per resident': {variant}; theta {fit.theta:.3f}; n {len(d):,}")
    return fit


def predict_yearly_nb(fit, bg_year):
    d = bg_year.copy()
    L = lambda v: np.log2(np.maximum(v, 1))
    src = {"intercept": np.ones(len(d)), "log2_density": L(d.density.values), "lat": d.lat.values}
    if "log2_kits_per_1000" in fit.design:
        src["log2_kits_per_1000"] = L(d.get("kits_per_1000", pd.Series(1.0, index=d.index)).fillna(1.0).values)
    X = np.column_stack([src[c] for c in fit.design])
    return fit.predict(X, np.log(np.maximum(d["pop"].values, 1e-9)))


def baseline_yearly_weekly(fit, bg_year_target, share):
    """Annual prediction per block group x statewide weekly share -> a weekly prediction."""
    ann = predict_yearly_nb(fit, bg_year_target)
    out = bg_year_target[["GEOID", "iso_year"]].copy()
    out["annual_pred"] = ann
    wk = pd.DataFrame({"iso_week": share.index, "share": share.values})
    out = out.merge(wk, how="cross")
    out["pred"] = out.annual_pred * out.share
    return out[["GEOID", "iso_year", "iso_week", "pred"]]


def baseline_last_year(obs, target_year, smooth_weeks=0):
    """Count in the same block group and ISO week last season. smooth_weeks=1 averages weeks w-1..w+1."""
    prev = obs[obs.iso_year == target_year - 1][["GEOID", "iso_week", "n"]].copy()
    if prev.empty:
        raise ValueError(f"no season {target_year - 1} available to lag from")
    if smooth_weeks:
        wide = prev.pivot_table(index="GEOID", columns="iso_week", values="n", aggfunc="sum") \
                   .reindex(columns=range(1, 54), fill_value=0).fillna(0)
        k = 2 * smooth_weeks + 1
        sm = wide.T.rolling(k, center=True, min_periods=1).mean().T
        prev = sm.stack().rename("n").reset_index()
    prev = prev.rename(columns={"n": "pred"})
    prev["iso_year"] = target_year
    return prev[["GEOID", "iso_year", "iso_week", "pred"]]
