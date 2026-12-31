"""Pin the hazard layer's seasonal timing to Wisconsin's own Lyme disease onset curve.

The questing windows in hazard.py started as literature values keyed to growing degree days, and they put
the statewide peak in ISO week 30 - late July. That is too late: Wisconsin reports most Lyme onsets in
July, and a tick bite precedes onset by roughly one to four weeks (erythema migrans appears 3-30 days
after the bite, and reporting adds more), so the BITE peak has to sit in June.

Rather than hand-tune, the nymphal degree-day window, the nymph share and the bite-to-onset lag are fitted
by grid search so that the lagged statewide hazard curve best matches the monthly share of Lyme cases that
Wisconsin DHS actually publishes. Only five numbers are fitted, against twelve monthly shares, on public
aggregate data - this is a prior being pointed in the right direction, not a model being trained.

WHAT THIS DOES NOT DO, and the lab should know it: Lyme cases measure INFECTIONS, and infections come
overwhelmingly from nymphs. TICS submissions measure ENCOUNTERS, and people notice and post the much
larger adults more readily. So the submission season may well be shaped differently - more weight in the
spring and autumn adult peaks than the Lyme curve implies. Calibrating to Lyme fixes the gross timing
error; only the TICS workbook can settle the shape of the submission season, and that is exactly the
question the fitted model answers once it arrives.

Usage: python -I src/calibrate_timing.py <out_dir>
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import hazard as H                                                      # noqa: E402

OUT = sys.argv[1]
ERA_FROM = 2022            # the lab-based case definition era: comparable years only


def monthly_target(out):
    m = pd.read_csv(f"{out}/lyme_finer_state_month.csv")
    m = m[m.year >= ERA_FROM]
    g = m.groupby("month_num", as_index=False).cases.sum().sort_values("month_num")
    g["share"] = g.cases / g.cases.sum()
    return g.set_index("month_num")["share"].reindex(range(1, 13)).fillna(0.0).values


def hazard_monthly(wx, hidx, params, lag_weeks):
    """Statewide mean hazard by calendar month, after shifting the curve forward by the bite-to-onset lag."""
    saved = {k: H.PARAMS[k] for k in params}
    H.PARAMS.update(params)
    try:
        act, nym, adu = H.activity(wx)
    finally:
        H.PARAMS.update(saved)
    d = pd.DataFrame({"iso_year": wx.iso_year.values, "iso_week": wx.iso_week.values,
                      "hz": hidx * act, "pop": wx["pop"].values})
    w = d.groupby(["iso_year", "iso_week"], as_index=False).apply(
        lambda g: pd.Series({"hz": np.average(g.hz, weights=np.maximum(g["pop"], 1))}), include_groups=False)
    w = w.assign(iso_year=d.groupby(["iso_year", "iso_week"]).size().reset_index().iso_year,
                 iso_week=d.groupby(["iso_year", "iso_week"]).size().reset_index().iso_week)
    w["shift_week"] = w.iso_week + lag_weeks
    w = w[(w.shift_week >= 1) & (w.shift_week <= 52)]
    # ISO week -> calendar month of that week's Thursday, the standard ISO assignment
    mon = pd.to_datetime(w.iso_year.astype(str) + "-W" + w.shift_week.astype(int).astype(str).str.zfill(2) + "-4",
                         format="%G-W%V-%u").dt.month
    g = w.assign(month=mon.values).groupby("month", as_index=False).hz.mean()
    s = g.set_index("month")["hz"].reindex(range(1, 13)).fillna(0.0).values
    return s / max(s.sum(), 1e-12)


if __name__ == "__main__":
    wx = pd.read_parquet(f"{OUT}/weather_5km_weekly.parquet")
    wx = wx[wx.tmean_c.notna() & wx.gdd_cum.notna()].copy()
    hab = pd.read_parquet(f"{OUT}/habitat_5km.parquet")
    pop = pd.read_csv(f"{OUT}/cell_pop.csv")
    hi, used = H.habitat_index(hab)
    hidx_map = dict(zip(hab.cell_id.values, hi))
    wx = wx.merge(pop, on="cell_id", how="left")
    wx["pop"] = wx["pop"].fillna(0.0)
    hidx = np.array([hidx_map.get(c, np.nanmedian(hi)) for c in wx.cell_id.values])

    target = monthly_target(OUT)
    print("Wisconsin Lyme onset, share by month (2022 on, lab-based definition):")
    print("  " + "  ".join(f"{m:>2d}:{v:.3f}" for m, v in zip(range(1, 13), target)))

    grid = {
        "nymph_gdd_start": [60, 100, 140, 180],
        "nymph_gdd_peak":  [200, 280, 360, 450],
        "nymph_gdd_end":   [700, 900, 1100, 1400],
        "nymph_share":     [0.45, 0.62, 0.75, 0.88],
    }
    lags = [1, 2, 3, 4]
    best = None
    for vals in itertools.product(*grid.values()):
        p = dict(zip(grid, vals))
        if not (p["nymph_gdd_start"] < p["nymph_gdd_peak"] < p["nymph_gdd_end"]):
            continue
        for lag in lags:
            s = hazard_monthly(wx, hidx, p, lag)
            loss = float(np.sum((s - target) ** 2))
            if best is None or loss < best[0]:
                best = (loss, p, lag, s)
    loss, p, lag, s = best
    print(f"\nbest fit  loss {loss:.5f}  lag {lag} weeks  {p}")
    print("fitted hazard, share by month (lagged to onset):")
    print("  " + "  ".join(f"{m:>2d}:{v:.3f}" for m, v in zip(range(1, 13), s)))

    H.PARAMS.update(p)
    act, nym, adu = H.activity(wx)
    d = pd.DataFrame({"iso_year": wx.iso_year, "iso_week": wx.iso_week, "hz": hidx * act})
    wkc = d.groupby("iso_week", as_index=False).hz.mean()
    pk = int(wkc.loc[wkc.hz.idxmax(), "iso_week"])
    print(f"\nfitted BITE-season peak: ISO week {pk} "
          f"(onset would then peak about week {pk + lag}, which is "
          f"{pd.to_datetime(f'2025-W{min(pk + lag, 52):02d}-4', format='%G-W%V-%u'):%B})")
    json.dump({"fitted": p, "bite_to_onset_lag_weeks": lag, "loss": loss,
               "target_source": "Wisconsin DHS monthly Lyme onset, 2022 on",
               "bite_peak_iso_week": pk,
               "caveat": "Lyme cases are nymph-driven infections; TICS submissions are encounters and "
                         "people post adults more readily, so the submission season may be shaped "
                         "differently. Timing only is calibrated here."},
              open(f"{OUT}/timing_calibration.json", "w"), indent=1)
    # rewrite hazard.py's defaults so the layer rebuilds with the fitted values
    src = open(f"{sys.path[0]}/hazard.py").read()
    for k, v in p.items():
        import re
        src = re.sub(rf'"{k}": [0-9.]+', f'"{k}": {float(v)}', src)
    open(f"{sys.path[0]}/hazard.py", "w").write(src)
    print(f"wrote {OUT}/timing_calibration.json and updated hazard.py PARAMS")
