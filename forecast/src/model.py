"""The weekly forecast: where ticks meet people in Wisconsin, by 5 km cell / block group and ISO week.

A submission needs three things at once - a tick, a person in the same place, and the willingness to post
it. The published yearly model folds all three into one coefficient. This model separates them, because
only then can "more ticks" be told apart from "more people who post ticks":

  PLACE   N_b   expected submissions from block group b over a whole season.
                Negative binomial, offset log population, with habitat (forest, the forest-developed edge,
                wildland-urban interface), population density, latitude, and - when the PI supplies kit
                tracking - kit access, which is the participation term the published analysis showed matters.
  TIMING  p_w|r share of a season's submissions falling in ISO week w, for climate region r.
                Phenology is regionally shared, not block-group specific, so timing is fitted on
                region x week with a cyclic harmonic basis plus weather anomalies (growing-degree-day
                accumulation relative to the region's own norm, trailing 28-day precipitation and vapour
                pressure deficit). Regions are latitude bands crossed with a forest/urban split.

  forecast  lambda_bw = N_b * p_w|region(b)

Written this way the honest question the brief poses - is place predictable but timing not, beyond the
seasonal curve? - is answered by one ablation: fit TIMING with the harmonics alone, then with the weather
terms added, and score both on the unseen season. If weather does not help, the model says so.

Prediction intervals come from the negative binomial at the fitted theta, so interval coverage is a real
claim that the scoring harness checks rather than an assumption.

Usage: python -I src/model.py <out_dir> [--synthetic] [--no-weather]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbfit import fit_nb                                          # noqa: E402
from baselines import (fit_yearly_nb, baseline_yearly_weekly, baseline_last_year,   # noqa: E402
                       seasonal_share)

HARMONICS = 4          # pairs of sin/cos over a 52.18-week year; 4 resolves spring, summer and autumn peaks
WEATHER_TERMS = ["gdd_cum_anom", "tmean_28d_anom", "prcp_28d_anom", "vpd_28d_anom", "warm_days"]


# ------------------------------------------------------------------ design helpers
def harmonic_basis(week, k=HARMONICS):
    w = 2 * np.pi * np.asarray(week, float) / 52.1775
    return np.column_stack([f(j * w) for j in range(1, k + 1) for f in (np.sin, np.cos)]), \
why_names(k)


def why_names(k):
    return [f"{f}{j}" for j in range(1, k + 1) for f in ("sin", "cos")]


def climate_regions(bg):
    """Latitude bands x a forest/settled split. Phenology differs north to south; participation differs
    between woodland and town. Six to nine regions keeps each one large enough to fit a weekly curve."""
    band = pd.cut(bg.lat, [0, 43.6, 44.6, 45.6, 90], labels=["S", "C", "NC", "N"])
    forest = bg.get("frac_forest_total", pd.Series(0.4, index=bg.index)).fillna(0.4)
    kind = np.where(forest >= 0.45, "wooded", "settled")
    return pd.Series([f"{b}-{k}" for b, k in zip(band.astype(str), kind)], index=bg.index)


def standardise(df, cols, stats=None):
    """Centre and scale on the TRAINING statistics, carried forward to the scoring season unchanged."""
    stats = stats or {c: (float(df[c].mean()), float(df[c].std() or 1.0)) for c in cols}
    out = df.copy()
    for c in cols:
        m, s = stats[c]
        out[c] = (df[c] - m) / (s if s else 1.0)
    return out, stats


# ------------------------------------------------------------------ the two parts
def fit_place(bg_year, habitat_cols):
    """Season totals per block group. Returns the fit and the standardising statistics."""
    d = bg_year[bg_year["pop"] > 0].copy()
    d["log2_density"] = np.log2(np.maximum(d.density, 1))
    use = ["log2_density", "lat"] + [c for c in habitat_cols if c in d.columns]
    if "kits_per_1000" in d.columns and d.kits_per_1000.notna().any():
        d["log2_kits_per_1000"] = np.log2(np.maximum(d.kits_per_1000.fillna(d.kits_per_1000.median()), 1))
        use = ["log2_kits_per_1000"] + use
    d[use] = d[use].fillna(d[use].median())
    ds, stats = standardise(d, use)
    X = np.column_stack([np.ones(len(ds))] + [ds[c].values for c in use])
    fit = fit_nb(d.n.values, X, np.log(d["pop"].values), names=["intercept"] + use)
    fit.design, fit.stats = use, stats
    print(f"PLACE: {len(d):,} block-group-seasons, theta {fit.theta:.3f}, terms {use}")
    return fit


def predict_place(fit, bg_year):
    d = bg_year.copy()
    d["log2_density"] = np.log2(np.maximum(d.density, 1))
    if "log2_kits_per_1000" in fit.design:
        d["log2_kits_per_1000"] = np.log2(np.maximum(d.get("kits_per_1000", pd.Series(1.0, index=d.index)).fillna(1.0), 1))
    for c in fit.design:
        if c not in d.columns:
            d[c] = 0.0
    d[fit.design] = d[fit.design].fillna(0.0)
    ds, _ = standardise(d, fit.design, fit.stats)
    X = np.column_stack([np.ones(len(ds))] + [ds[c].values for c in fit.design])
    return fit.predict(X, np.log(np.maximum(d["pop"].values, 1e-9)))


def fit_timing(obs_rw, use_weather=True):
    """Weekly counts by region. Poisson with a region offset makes this the conditional multinomial
    share model: region totals are absorbed, so only the SHAPE of each region's season is fitted."""
    import statsmodels.api as sm
    d = obs_rw.copy()
    H, hn = harmonic_basis(d.iso_week.values)
    cols = {n: H[:, i] for i, n in enumerate(hn)}
    terms = list(hn)
    if use_weather:
        have = [c for c in WEATHER_TERMS if c in d.columns and d[c].notna().any()]
        for c in have:
            d[c] = d[c].fillna(0.0)
        ds, stats = standardise(d, have) if have else (d, {})
        for c in have:
            cols[c] = ds[c].values
        terms += have
    else:
        have, stats = [], {}
    reg = pd.get_dummies(d.region, prefix="r", drop_first=False).astype(float)
    # Region-specific phase: each region gets its own first two harmonics, so its season can shift and
    # stretch. The GLOBAL first two harmonics are then dropped - with one dummy per region the region
    # interactions already span them, and keeping both made the design rank-deficient (statsmodels warned
    # and the coefficients were not identified). Harmonics 3 and up stay global: they sharpen the shape of
    # the peaks, which is shared, and there is not enough data per region to fit them separately.
    shared = [t for t in terms if t not in ("sin1", "cos1", "sin2", "cos2")]
    inter = []
    for r in reg.columns:
        for h in ("sin1", "cos1", "sin2", "cos2"):
            cols[f"{r}:{h}"] = reg[r].values * cols[h]
            inter.append(f"{r}:{h}")
    terms = shared + inter
    X = np.column_stack([reg.values] + [cols[c] for c in terms])
    names = list(reg.columns) + terms
    offset = np.log(np.maximum(d.region_season_total.values, 1e-9))
    res = sm.GLM(d.n.values, X, family=sm.families.Poisson(), offset=offset).fit(maxiter=300)
    print(f"TIMING: {len(d):,} region-weeks, {len(names)} terms, weather={'yes: ' + ', '.join(have) if have else 'no'}")
    return {"params": res.params, "names": names, "terms": terms, "stats": stats, "weather": have,
            "regions": list(reg.columns)}


def predict_timing(tm, rw):
    """Weekly shares per region-season, normalised to sum to one across the weeks supplied."""
    d = rw.copy()
    H, hn = harmonic_basis(d.iso_week.values)
    cols = {n: H[:, i] for i, n in enumerate(hn)}
    for c in tm["weather"]:
        v = d[c].fillna(0.0) if c in d.columns else pd.Series(0.0, index=d.index)
        m, s = tm["stats"][c]
        cols[c] = ((v - m) / (s if s else 1.0)).values
    reg = pd.DataFrame({r: (d.region.values == r.replace("r_", "", 1)).astype(float) for r in tm["regions"]})
    for r in tm["regions"]:
        for h in ("sin1", "cos1", "sin2", "cos2"):
            cols[f"{r}:{h}"] = reg[r].values * cols[h]
    for c in tm["terms"]:
        if c not in cols:
            raise KeyError(f"predict_timing is missing design column {c}")
    X = np.column_stack([reg.values] + [cols[c] for c in tm["terms"]])
    eta = X @ tm["params"]
    d["raw"] = np.exp(eta - eta.max())
    d["share"] = d.raw / d.groupby(["region", "iso_year"]).raw.transform("sum")
    return d[["region", "iso_year", "iso_week", "share"]]


# ------------------------------------------------------------------ assembling a forecast
def forecast(place_fit, tm, bg_year_target, weather_rw_target):
    """lambda for every block group x week of the target season, with negative binomial intervals."""
    bg = bg_year_target.copy()
    bg["annual_pred"] = predict_place(place_fit, bg)
    sh = predict_timing(tm, weather_rw_target)
    out = bg[["GEOID", "iso_year", "region", "annual_pred"]].merge(sh, on=["region", "iso_year"], how="left")
    out["pred"] = out.annual_pred * out.share.fillna(0.0)
    th = place_fit.theta
    mu = out.pred.values
    var = mu + mu ** 2 / th
    out["lo80"] = np.maximum(mu - 1.2816 * np.sqrt(var), 0)
    out["hi80"] = mu + 1.2816 * np.sqrt(var)
    out["theta"] = th
    return out[["GEOID", "iso_year", "iso_week", "region", "annual_pred", "share", "pred", "lo80", "hi80", "theta"]]
