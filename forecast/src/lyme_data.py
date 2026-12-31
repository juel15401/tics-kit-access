#!/usr/bin/env python3
"""
Collect public human Lyme disease surveillance data for Wisconsin.

This is the independent epidemiological check on the weekly tick-encounter
forecast (Uelmen Disease Ecology Lab, UW-Madison). It touches only public,
aggregate, de-identified surveillance data.

PRIMARY SOURCES
---------------
1. WI DHS, "Lyme Disease: Wisconsin Data"
   https://www.dhs.wisconsin.gov/tick/lyme-data.htm
   Statewide narrative + chart images (PNG only, no underlying data table).

2. WI DHS Environmental Public Health Tracking (EPHT), "Lyme Disease"
   https://www.dhs.wisconsin.gov/epht/lyme.htm
   The machine-readable source. Carries the authoritative DHS wording on the
   surveillance/case-definition breaks (2008, 2012, 2022, 2025).
   Downloads:
     https://www.dhs.wisconsin.gov/epht/lyme-county.csv   (county x year, 1991-)
     https://www.dhs.wisconsin.gov/epht/lyme-state.csv    (state x year, plus
                                                           month / sex / age)

3. WI DHS, "Lyme Disease Trends in Wisconsin", P-01295 (rev. 09/2020)
   https://www.dhs.wisconsin.gov/publications/p01295.pdf

4. WI DHS, "Lyme Disease Case Reporting and Investigation Protocol (EpiNet)",
   P-01735
   https://www.dhs.wisconsin.gov/publications/p01735.pdf

5. WI DHS, "Tickborne Diseases" landing page
   https://www.dhs.wisconsin.gov/tickborne/index.htm

CASE-DEFINITION / SURVEILLANCE ERAS  (DHS's own breakpoints; see EPHT page)
--------------------------------------------------------------------------
  1991-2007  confirmed cases only.
  2008-2011  confirmed + probable (probable added to the case definition).
  2012-2021  confirmed + probable + STATISTICALLY ESTIMATED cases, because
             many local/tribal health departments moved to "Partial
             Surveillance" and could not investigate every suspect report.
             Estimated cases exist ONLY at state level -- county counts in
             this era are acknowledged by DHS to under-report.
  2022-2024  current CSTE/CDC case definition, implemented 2022-01-01. It
             "relies largely on laboratory data alone", so a positive lab
             result alone can be counted as a Probable case regardless of
             clinical presentation. DHS states counts from 2022 on are NOT
             directly comparable with 2021 and earlier.
  2025-      same case definition, but electronic case reporting (eCR) for
             provider-diagnosed erythema migrans rash went live in WEDSS.
             DHS states the 2024->2025 increase "can largely be explained by
             this surveillance change". Visible as confirmed cases jumping
             419 (2024) -> 2,390 (2025).

NOTE ON THE BRIEF'S PREMISE: the "positive lab result alone counts" change is
a 2022 change, not a 2025 change. The 2025 discontinuity is an ascertainment
change (eCR), not a case-definition change. Both are comparability breaks.

NATIONAL / REGIONAL SOURCES (Task 2)
------------------------------------
6. CDC, "Lyme Disease Surveillance and Data"
   https://www.cdc.gov/lyme/data-research/facts-stats/index.html
   Carries both national figures: ">80,000 reported each year" and the
   insurance-claims estimate of ~476,000 diagnosed and treated per year.

7. CDC dashboard data files (national counts/rates by year, state,
   region, age, sex, race, month and week of onset)
   https://www.cdc.gov/lyme/data-research/facts-stats/surveillance-data-1.html

8. CDC public-use county-level surveillance files (data.cdc.gov, SODA API)
   https://data.cdc.gov/d/qtbi-xd4i   aggregated with geography, 2008-2021
   https://data.cdc.gov/d/x5j9-wybp   aggregated with geography, 2022-2023
   Fields: year, state, fips, case_status, sex, age_cat_yrs, frequency.
   County FIPS is "Suppressed" for small cells (5.5% of rows nationally,
   1.5% of Wisconsin rows).

9. Kugeler KJ et al. Estimating the Frequency of Lyme Disease Diagnoses,
   United States, 2010-2018. Emerg Infect Dis 2021;27(2):616-619.
   doi:10.3201/eid2702.202731   -- source of the 476,000 estimate.

10. Hook SA et al. Economic Burden of Reported Lyme Disease in
    High-Incidence Areas, United States, 2014-2016. Emerg Infect Dis
    2022;28(6):1170-1179. doi:10.3201/eid2806.211335
    -- mean societal cost ~$2,000/case (median $700), 2016 USD.

11. Adrion ER et al. Health Care Costs, Utilization and Patterns of Care
    following Lyme Disease. PLoS ONE 2015;10(2):e0116767.
    doi:10.1371/journal.pone.0116767
    -- excess direct medical cost $2,968/12 months (~2010 USD); PTLDS.

OUTPUTS (all county files carry GEOID, joinable to out/county_frame.csv)
------------------------------------------------------------------------
  out/lyme_county_year.csv            WI, 72 counties x 1991-2025
  out/lyme_state_year.csv             WI statewide 1991-2025
  out/lyme_finer_state_month.csv      WI by month of illness onset
  out/lyme_finer_state_age.csv        WI by 5-year age group
  out/lyme_finer_state_sex.csv        WI by sex
  out/cdc_lyme_county_year_um_ne.csv  CDC county counts, 21 Upper Midwest
                                      and Northeast states, 2008-2023
  out/epi_context.json                every Task-2 figure with its source
  out/epi_context.md                  readable brief
  out/tics_public_footprint.md        Task 3

Run:  python3 -I src/lyme_data.py              (rebuild from data/)
      python3 -I src/lyme_data.py --download   (re-fetch everything first)
"""
from __future__ import annotations

import io
import json
import pathlib
import sys
from datetime import date

import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dhs"
OUT = ROOT / "out"

RETRIEVED = "2026-12-31"  # UTC date these files were downloaded

SOURCES = {
    "county_csv": "https://www.dhs.wisconsin.gov/epht/lyme-county.csv",
    "state_csv": "https://www.dhs.wisconsin.gov/epht/lyme-state.csv",
    "epht_page": "https://www.dhs.wisconsin.gov/epht/lyme.htm",
    "dhs_lyme_data": "https://www.dhs.wisconsin.gov/tick/lyme-data.htm",
    "tickborne": "https://www.dhs.wisconsin.gov/tickborne/index.htm",
    "brief_p01295": "https://www.dhs.wisconsin.gov/publications/p01295.pdf",
    "protocol_p01735": "https://www.dhs.wisconsin.gov/publications/p01735.pdf",
}

# CDC public-use county-level files, pulled through the SODA API. The
# rows.csv?accessType=DOWNLOAD endpoint now returns HTTP 410 (deprecated by
# Socrata), so use /resource/<id>.csv with an explicit $limit.
CDC_COUNTY_SODA = {
    "qtbi-xd4i": "https://data.cdc.gov/resource/qtbi-xd4i.csv",  # 2008-2021
    "x5j9-wybp": "https://data.cdc.gov/resource/x5j9-wybp.csv",  # 2022-2023
}
CDC_OTHER = {
    "LD_Case_Counts_by_County_2023_updated.csv":
        "https://www.cdc.gov/lyme/media/files/2025/02/"
        "LD_Case_Counts_by_County_2023_updated.csv",
    "2023_CaseIncid-Lyme-Disease-Overall-Cases-by-Year.csv":
        "https://www.cdc.gov/lyme/media/files/2025/02/"
        "2023_CaseIncid-Lyme-Disease-Overall-Cases-by-Year.csv",
    "2023_CaseIncid-Lyme-Disease-Cases-by-State-or-Locality.csv":
        "https://www.cdc.gov/lyme/media/files/2025/02/"
        "2023_CaseIncid-Lyme-Disease-Cases-by-State-or-Locality.csv",
    "www.cdc.gov_lyme_facts-stats_index.html":
        "https://www.cdc.gov/lyme/data-research/facts-stats/index.html",
    "www.cdc.gov_lyme_facts-stats_surveillance-data-1.html":
        "https://www.cdc.gov/lyme/data-research/facts-stats/"
        "surveillance-data-1.html",
}

UPPER_MIDWEST = ["WI", "MN", "MI", "IA", "IL", "IN", "OH"]
NORTHEAST = ["ME", "NH", "VT", "MA", "RI", "CT", "NY", "NJ", "PA",
             "MD", "DE", "VA", "WV", "DC"]


def era(year: int) -> str:
    """DHS surveillance/case-definition era for a given onset year."""
    if year <= 2007:
        return "1991-2007_confirmed_only"
    if year <= 2011:
        return "2008-2011_confirmed_plus_probable"
    if year <= 2021:
        return "2012-2021_partial_surveillance_with_state_estimation"
    if year <= 2024:
        return "2022-2024_lab-based_case_definition"
    return "2025-_lab-based_case_definition_plus_eCR_EM_reporting"


def fetch(url: str, dest: pathlib.Path) -> pathlib.Path:
    """Download url to dest, preserving the raw bytes for later audit."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def download_all() -> None:
    for key, url in SOURCES.items():
        name = url.rsplit("/", 1)[-1]
        if key in ("epht_page", "dhs_lyme_data", "tickborne"):
            name = url.replace("https://", "").replace("/", "_")
        fetch(url, DATA / name)
        print(f"  fetched {url}", file=sys.stderr)


def download_cdc() -> None:
    cdc = ROOT / "data" / "cdc"
    for did, url in CDC_COUNTY_SODA.items():
        r = requests.get(url, params={"$limit": 500000}, timeout=300)
        r.raise_for_status()
        (cdc / f"lyme_puf_geo_{did}.csv").parent.mkdir(parents=True,
                                                       exist_ok=True)
        (cdc / f"lyme_puf_geo_{did}.csv").write_bytes(r.content)
        print(f"  fetched {url}", file=sys.stderr)
    for name, url in CDC_OTHER.items():
        fetch(url, cdc / name)
        print(f"  fetched {url}", file=sys.stderr)


def build_cdc_county() -> pd.DataFrame:
    """County-level CDC counts for the Upper Midwest and Northeast.

    Lets the forecast be extended beyond Wisconsin later. Note the 2022
    national case-definition break and that `fips` is "Suppressed" for
    small cells.
    """
    cdc = ROOT / "data" / "cdc"
    parts = [pd.read_csv(cdc / f"lyme_puf_geo_{d}.csv", dtype=str)
             for d in ("qtbi-xd4i", "x5j9-wybp")]
    d = pd.concat(parts, ignore_index=True)
    d["frequency"] = pd.to_numeric(d.frequency, errors="coerce")
    d = d[d.state.isin(UPPER_MIDWEST + NORTHEAST)].copy()
    d["region"] = d.state.map(
        lambda s: "Upper Midwest" if s in UPPER_MIDWEST else "Northeast")

    g = (d.groupby(["region", "state", "fips", "year", "case_status"],
                   dropna=False)
           .frequency.sum()
           .unstack("case_status", fill_value=0)
           .reset_index())
    for c in ("Confirmed", "Probable"):
        if c not in g:
            g[c] = 0
    g = g.rename(columns={"fips": "GEOID",
                          "Confirmed": "cases_confirmed",
                          "Probable": "cases_probable"})
    g["cases"] = g.cases_confirmed + g.cases_probable
    g["fips_suppressed"] = g.GEOID.eq("Suppressed")
    g["case_definition_era"] = g.year.astype(int).map(
        lambda y: "2008-2011_confirmed_plus_probable" if y <= 2011
        else ("2012-2021_pre-2022_definition" if y <= 2021
              else "2022-_lab-based_case_definition"))
    g["source_url"] = ("https://data.cdc.gov/d/qtbi-xd4i (2008-2021); "
                       "https://data.cdc.gov/d/x5j9-wybp (2022-2023)")
    g["retrieved_date"] = RETRIEVED
    cols = ["region", "state", "GEOID", "year", "cases", "cases_confirmed",
            "cases_probable", "fips_suppressed", "case_definition_era",
            "source_url", "retrieved_date"]
    return g[cols].sort_values(["region", "state", "GEOID", "year"])


def build_county() -> pd.DataFrame:
    raw = pd.read_csv(DATA / "lyme-county.csv", dtype={"Fips": str})
    frame = pd.read_csv(OUT / "county_frame.csv", dtype={"GEOID": str})

    counts = (
        raw[(raw.Topic == "Cases") & (raw["Sub-topic"] == "Counts")]
        .loc[:, ["Fips", "County", "Year", "Number Confirmed",
                 "Number Probable", "Number Total"]]
        .rename(columns={"Number Confirmed": "cases_confirmed",
                         "Number Probable": "cases_probable",
                         "Number Total": "cases"})
    )
    inc = (
        raw[raw.Topic == "Incidence"]
        .loc[:, ["Fips", "Year", "Crude Rate"]]
        .rename(columns={"Crude Rate": "incidence_per_100k"})
    )
    df = counts.merge(inc, on=["Fips", "Year"], how="outer")

    # Join to the project frame on FIPS == GEOID. DHS spells one county
    # "Saint Croix" where the Census frame says "St. Croix"; FIPS resolves it,
    # and we keep the frame's NAME as the canonical `county`.
    df = df.merge(frame[["GEOID", "NAME"]], left_on="Fips",
                  right_on="GEOID", how="left")
    unmatched = df[df.GEOID.isna()].Fips.unique()
    if len(unmatched):
        raise SystemExit(f"unmatched county FIPS: {unmatched}")

    df["county"] = df["NAME"]
    df["dhs_county_name"] = df["County"]
    df["year"] = df["Year"].astype(int)
    df["case_definition_era"] = df["year"].map(era)
    df["source_url"] = SOURCES["county_csv"]
    df["retrieved_date"] = RETRIEVED

    # DHS publishes crude rates but not the population denominators. Back out
    # an implied denominator where both cases and rate are present; it is a
    # derived figure, not a published one.
    df["population_implied"] = (
        df["cases"] / df["incidence_per_100k"] * 1e5
    ).round(0)

    cols = ["GEOID", "county", "dhs_county_name", "year", "cases",
            "cases_confirmed", "cases_probable", "incidence_per_100k",
            "population_implied", "case_definition_era", "source_url",
            "retrieved_date"]
    return df[cols].sort_values(["GEOID", "year"]).reset_index(drop=True)


def build_state() -> pd.DataFrame:
    raw = pd.read_csv(DATA / "lyme-state.csv")
    yr = "Select a year"

    counts = (
        raw[(raw.Topic == "Cases") & (raw["Sub Topic"] == "Counts (All)")]
        .loc[:, [yr, "Number Confirmed", "Number Probable",
                 "Number Estimated", "Number Total"]]
        .rename(columns={yr: "year",
                         "Number Confirmed": "cases_confirmed",
                         "Number Probable": "cases_probable",
                         "Number Estimated": "cases_estimated",
                         "Number Total": "cases"})
    )
    inc = raw[(raw.Topic == "Incidence")
              & (raw["Sub Topic"] == "Crude Rates per 100,000")
              & raw.Month.isna()
              & (raw.Sex.isna() | (raw.Sex == "All"))
              & (raw["Age Category"].isna() | (raw["Age Category"] == "All Ages"))]
    inc = (inc.loc[:, [yr, "Crude Rate", "Lower Limit", "Upper Limit"]]
              .rename(columns={yr: "year",
                               "Crude Rate": "incidence_per_100k",
                               "Lower Limit": "incidence_ci_lower",
                               "Upper Limit": "incidence_ci_upper"})
              .drop_duplicates("year"))

    df = counts.merge(inc, on="year", how="left")
    df["year"] = df["year"].astype(int)
    df["population_implied"] = (
        df["cases"] / df["incidence_per_100k"] * 1e5
    ).round(0)
    df["case_definition_era"] = df["year"].map(era)
    df["source_url"] = SOURCES["state_csv"]
    df["retrieved_date"] = RETRIEVED
    return df.sort_values("year").reset_index(drop=True)


def build_finer() -> dict[str, pd.DataFrame]:
    """State-level breakdowns finer than the annual county counts."""
    raw = pd.read_csv(DATA / "lyme-state.csv")
    yr = "Select a year"
    byvar = raw[(raw.Topic == "Cases")
                & (raw["Sub Topic"] == "Counts (By Variable)")]

    MONTHS = {m: i for i, m in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"], start=1)}

    out = {}

    m = byvar[byvar.Month.notna()].copy()
    m["month_num"] = m.Month.map(MONTHS)
    out["month"] = (m.rename(columns={yr: "year", "Month": "month",
                                      "Number Total": "cases",
                                      "Number Confirmed": "cases_confirmed",
                                      "Number Probable": "cases_probable"})
                     .loc[:, ["year", "month", "month_num", "cases",
                              "cases_confirmed", "cases_probable"]]
                     .sort_values(["year", "month_num"]))

    a = byvar[byvar["Age Category"].notna() & byvar.Month.isna()
              & byvar.Sex.isna()].copy()
    out["age"] = (a.rename(columns={yr: "year", "Age Category": "age_group",
                                    "Number Total": "cases",
                                    "Number Confirmed": "cases_confirmed",
                                    "Number Probable": "cases_probable"})
                   .loc[:, ["year", "age_group", "cases", "cases_confirmed",
                            "cases_probable"]]
                   .sort_values(["year", "age_group"]))

    s = byvar[byvar.Sex.notna() & byvar.Month.isna()
              & byvar["Age Category"].isna()].copy()
    out["sex"] = (s.rename(columns={yr: "year", "Sex": "sex",
                                    "Number Total": "cases",
                                    "Number Confirmed": "cases_confirmed",
                                    "Number Probable": "cases_probable"})
                   .loc[:, ["year", "sex", "cases", "cases_confirmed",
                            "cases_probable"]]
                   .sort_values(["year", "sex"]))

    for k, d in out.items():
        d["year"] = d["year"].astype(int)
        d["case_definition_era"] = d["year"].map(era)
        d["source_url"] = SOURCES["state_csv"]
        d["retrieved_date"] = RETRIEVED
    return out


def main() -> None:
    if "--download" in sys.argv:
        print("downloading raw sources ...", file=sys.stderr)
        download_all()
        download_cdc()

    OUT.mkdir(parents=True, exist_ok=True)

    county = build_county()
    county.to_csv(OUT / "lyme_county_year.csv", index=False)
    print(f"out/lyme_county_year.csv  {len(county)} rows, "
          f"{county.GEOID.nunique()} counties, "
          f"{county.year.min()}-{county.year.max()}")

    state = build_state()
    state.to_csv(OUT / "lyme_state_year.csv", index=False)
    print(f"out/lyme_state_year.csv   {len(state)} rows, "
          f"{state.year.min()}-{state.year.max()}")

    for key, d in build_finer().items():
        p = OUT / f"lyme_finer_state_{key}.csv"
        d.to_csv(p, index=False)
        print(f"{p.relative_to(ROOT)}  {len(d)} rows")

    cdc = build_cdc_county()
    cdc.to_csv(OUT / "cdc_lyme_county_year_um_ne.csv", index=False)
    print(f"out/cdc_lyme_county_year_um_ne.csv  {len(cdc)} rows, "
          f"{cdc.state.nunique()} states, "
          f"{cdc[~cdc.fips_suppressed].GEOID.nunique()} identified counties, "
          f"{cdc.year.min()}-{cdc.year.max()}")

    # Consistency check: county sums vs published statewide totals.
    chk = (county.groupby("year")["cases"].sum()
           .to_frame("county_sum")
           .join(state.set_index("year")["cases"].rename("state_total")))
    chk["diff"] = chk.county_sum - chk.state_total
    bad = chk[(chk["diff"].abs() > 2) & (chk.index >= 2022)]
    if len(bad):
        print("WARNING county/state mismatch in current era:\n", bad)
    print("\ncounty-sum vs state-total, last 8 years:")
    print(chk.tail(8).to_string())


if __name__ == "__main__":
    main()
