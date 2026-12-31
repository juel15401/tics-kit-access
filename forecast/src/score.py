"""Scoring a weekly tick forecast against the ticks people actually mailed in.

The three measures the award promises, plus one that makes timing answerable on its own:

  rank agreement        Spearman correlation between predicted and actual counts. Reported three ways,
                        because they ask different questions: across every block-group-week together;
                        within each week across block groups (can it pick the PLACES this week?); and
                        within each block group across weeks (can it pick the WEEKS for this place?).
  capture at the top    share of all ticks that fell in the top fifth of predicted areas. This is the
                        number a health department actually uses - if we send warnings to a fifth of the
                        state, what fraction of encounters do we cover?
  interval coverage     how often the stated 80 per cent range contained the truth. A forecast that says
                        80 per cent and delivers 55 is not calibrated, however good its ranking.
  peak-week error       weeks between the predicted and the observed peak of the season, per region.
                        A seasonal curve alone will usually get this close; the test of the weather terms
                        is whether they get it closer in a season nobody had seen.

Ties in the prediction are broken by rank-averaging, so a baseline that predicts the same number everywhere
scores zero rather than being flattered by the ordering of the rows.

Usage: imported by run_backtest.py and checker/score_holdout.py
"""
import numpy as np
import pandas as pd
from scipy import stats


def _align(pred, obs, keys=("GEOID", "iso_year", "iso_week"), universe=None):
    """Put every model on the SAME grid of block-group weeks before scoring.

    An earlier version joined the observed counts onto whatever cells a model happened to predict. That
    quietly rigged the comparison: "last year, same place and week" only produces a row where last year had
    a tick, so it was scored on a few thousand cells that were guaranteed to be interesting, while the
    forecast was scored on all quarter-million. It came top on that footing. Every model is now evaluated on
    the full block-group x week universe for the season; a cell a model is silent about counts as a
    prediction of zero, which is what silence means.
    """
    keys = list(keys)
    p = pred.groupby(keys, as_index=False)["pred"].sum()
    o = obs.groupby(keys, as_index=False)["n"].sum()
    if universe is None:
        universe = pd.concat([p[keys], o[keys]]).drop_duplicates()
    d = universe[keys].drop_duplicates().merge(p, on=keys, how="left").merge(o, on=keys, how="left")
    d["pred"] = d["pred"].fillna(0.0)
    d["n"] = d["n"].fillna(0.0)
    return d


def spearman(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(stats.spearmanr(a, b).statistic)


def capture_at_top(pred, actual, frac=0.2):
    """Share of actual ticks inside the highest-predicted `frac` of units."""
    if actual.sum() <= 0:
        return np.nan
    k = max(int(np.ceil(frac * len(pred))), 1)
    top = np.argsort(-np.asarray(pred, float), kind="stable")[:k]
    return float(actual[top].sum() / actual.sum())


def score(pred, obs, label, interval=("lo80", "hi80"), nominal=0.80,
          keys=("GEOID", "iso_year", "iso_week"), universe=None):
    """One row of the scorecard."""
    d = _align(pred, obs, keys, universe)
    has_int = all(c in pred.columns for c in interval)
    if has_int:
        iv = pred.groupby(list(keys), as_index=False)[list(interval)].sum()
        d = d.merge(iv, on=list(keys), how="left")

    per_week = d.groupby("iso_week").apply(lambda g: spearman(g.pred.values, g.n.values), include_groups=False)
    busy = d.groupby("GEOID").n.sum()
    busy = busy[busy >= 5].index                       # a block group needs some ticks before its timing can be ranked
    per_bg = d[d.GEOID.isin(busy)].groupby("GEOID").apply(
        lambda g: spearman(g.pred.values, g.n.values), include_groups=False)

    ann = d.groupby("GEOID", as_index=False).agg(pred=("pred", "sum"), n=("n", "sum"))
    wk = d.groupby("iso_week", as_index=False).agg(pred=("pred", "sum"), n=("n", "sum"))
    pk_pred = int(wk.loc[wk.pred.idxmax(), "iso_week"]) if wk.pred.sum() > 0 else -1
    pk_obs = int(wk.loc[wk.n.idxmax(), "iso_week"]) if wk.n.sum() > 0 else -1

    row = {
        "model": label,
        "n_cells": int(len(d)), "ticks_observed": float(d.n.sum()), "ticks_predicted": float(d.pred.sum()),
        "spearman_all": spearman(d.pred.values, d.n.values),
        "spearman_within_week_median": float(np.nanmedian(per_week)) if len(per_week) else np.nan,
        "spearman_within_bg_median": float(np.nanmedian(per_bg)) if len(per_bg) else np.nan,
        "spearman_places_season": spearman(ann.pred.values, ann.n.values),
        "capture_top20_cellweeks": capture_at_top(d.pred.values, d.n.values, .2),
        "capture_top20_places": capture_at_top(ann.pred.values, ann.n.values, .2),
        "capture_top5_places": capture_at_top(ann.pred.values, ann.n.values, .05),
        "peak_week_pred": pk_pred, "peak_week_obs": pk_obs,
        "peak_week_error": abs(pk_pred - pk_obs) if pk_pred > 0 and pk_obs > 0 else np.nan,
        "total_bias": float(d.pred.sum() / d.n.sum()) if d.n.sum() > 0 else np.nan,
    }
    if has_int:
        inside = (d.n >= d[interval[0]] - 1e-9) & (d.n <= d[interval[1]] + 1e-9)
        row[f"coverage_{int(nominal * 100)}"] = float(inside.mean())
        # Coverage over every block-group week is close to meaningless: in a quiet week 99 per cent of them
        # are zero and an interval of [0, something] contains the truth for free. The number a forecast can
        # be held to is coverage where something was actually predicted to happen, and coverage once weeks
        # are added up to a county, where counts are large enough for an interval to be a real claim.
        live = d[d.pred >= 0.1]
        row["coverage_80_live_cells"] = float(((live.n >= live[interval[0]] - 1e-9) &
                                               (live.n <= live[interval[1]] + 1e-9)).mean()) if len(live) else np.nan
        row["n_live_cells"] = int(len(live))
        row["coverage_nominal"] = nominal
    else:
        row[f"coverage_{int(nominal * 100)}"] = np.nan
        row["coverage_80_live_cells"], row["n_live_cells"], row["coverage_nominal"] = np.nan, 0, nominal
    # how much of the ranking is decided by ties - a forecast that is flat cannot be ranked
    row["pred_ties_frac"] = float(1 - d.pred.round(10).nunique() / max(len(d), 1))
    row["obs_zero_frac"] = float((d.n <= 0).mean())
    # mean Poisson deviance: a proper score, so a model cannot win on ranking while being badly wrong in level
    mu = np.maximum(d.pred.values, 1e-9); y = d.n.values
    row["poisson_deviance"] = float(2 * np.mean(np.where(y > 0, y * np.log(y / mu), 0.0) - (y - mu)))
    return row, d, per_week, per_bg


def scorecard(entries, obs, universe=None, **kw):
    """entries: {label: pred_frame}. Returns the comparison table, best first by capture at the top.

    `universe` is the full set of block-group weeks every model is scored on. Pass it: without it the
    universe is the union of what the models predicted, which still favours whichever model was broadest.
    """
    if universe is None:
        print("scorecard: WARNING no universe given - models are being compared on the union of their own "
              "predictions, which is not a like-for-like comparison")
    kw = dict(kw, universe=universe)
    rows, detail = [], {}
    for label, pred in entries.items():
        r, d, pw, pb = score(pred, obs, label, **kw)
        rows.append(r); detail[label] = {"cells": d, "per_week": pw, "per_bg": pb}
    t = pd.DataFrame(rows)
    return t.sort_values("capture_top20_places", ascending=False, na_position="last").reset_index(drop=True), detail
