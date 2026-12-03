"""Forest cover in place of latitude, public land and seasonal housing in the TICS block-group models.

Builds on the kit-volume models (kit_volume_models.py): every model keeps kits per resident and population density.
Outcome: 2025 ticks per Wisconsin block group unless noted; negative binomial; offset log 2020 population unless noted.

Questions:
  1. Does forest cover (NLCD 2021) explain what latitude was standing in for?
  2. Is the share of a block group in public land (by management class) associated with submissions?
  3. Does seasonal housing (2020 Census) explain submissions, as a covariate or as part of the denominator?
  4. Is county visitor spending (Wisconsin Department of Tourism, 2024) associated with submissions?
Then descriptive tables: ticks picked up on public land by class, region and season; block groups by seasonal-housing
share; regional median rates with seasonal residents added to the denominator.

Usage: python -I habitat_models.py <kit_volume_dir> <habitat_dir> <tourism_county.csv>
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

KD, HD, TOUR = sys.argv[1:4]
PERSONS_PER_SEASONAL_UNIT = 2.4      # Wisconsin persons per occupied housing unit, 2020 Census (5,893,718 / 2,428,361)
PUBLIC = ["public_forest", "wildlife_natural", "park_recreation"]
PUB_LABEL = {"public_forest": "Public forests (national, state, county)", "wildlife_natural": "Wildlife, fishery and natural areas",
             "park_recreation": "Parks, recreation areas and trails", "not_public": "Not public land"}

# ---------------------------------------------------------------- model input
bg = pd.read_csv(f"{KD}/bg_kit_input.csv", dtype={"GEOID": str, "COUNTYFP": str})
best = pd.read_csv(f"{KD}/kit_nb.csv").kernel.iloc[0]
h = pd.read_csv(f"{HD}/bg_habitat.csv", dtype={"GEOID": str})
rec = pd.read_csv(f"{HD}/record_public.csv", dtype={"GEOID": str})
rec["pub"] = rec.pclass.where(rec.pclass.isin(PUBLIC), "not_public")
tour = pd.read_csv(TOUR, dtype={"COUNTYFP": str})
d = bg[["GEOID", "COUNTYFP", "pop", "lat", "lon", "density", "d_mcri", "n_ticks", "n_2024", "n_2025", f"ac_{best}"]] \
    .rename(columns={f"ac_{best}": "kits_per_1000"}).merge(h, on="GEOID", how="left", validate="1:1")
assert d.frac_forest.notna().all()
cnt = lambda m, name: rec[m].groupby("GEOID").size().rename(name)
d = d.join(cnt((rec.collected_year == 2025) & (rec["pub"] == "not_public"), "n_2025_offpub"), on="GEOID") \
     .join(cnt(rec.confirmed_species == "Ixodes_scapularis", "n_ixsc"), on="GEOID") \
     .join(cnt(rec.confirmed_species == "Dermacentor_variabilis", "n_deva"), on="GEOID")
d[["n_2025_offpub", "n_ixsc", "n_deva"]] = d[["n_2025_offpub", "n_ixsc", "n_deva"]].fillna(0).astype(int)
cpop = d.groupby("COUNTYFP")["pop"].sum().rename("county_pop")
tour = tour.join(cpop, on="COUNTYFP")
tour["visitor_spend_per_resident"] = tour.visitor_spending_2024_musd * 1e6 / tour.county_pop
d = d.merge(tour[["COUNTYFP", "visitor_spend_per_resident"]], on="COUNTYFP", how="left")
d["peak_pop"] = d["pop"] + PERSONS_PER_SEASONAL_UNIT * d.seasonal
d["seasonal_share"] = d.seasonal / d.housing_units.clip(lower=1)
d.to_csv(f"{HD}/bg_habitat_model_input.csv", index=False)

R = r'''
suppressMessages({library(MASS); library(spdep); library(mgcv)})
args <- commandArgs(TRUE)
d <- read.csv(args[1], colClasses = c(GEOID = "character", COUNTYFP = "character"))
d$x <- log2(d$kits_per_1000); d$lp <- log2(d$density)
d$f10 <- d$frac_forest * 10; d$w10 <- d$frac_woody_wetland * 10            # per 10 percentage points of land
d$pf10 <- d$frac_public_forest * 10; d$wl10 <- d$frac_wildlife_natural * 10; d$pk10 <- d$frac_park_recreation * 10
d$lseas <- log2(d$peak_pop / d$pop)                                          # per doubling of peak-season / resident population
d$tour <- log2(d$visitor_spend_per_resident)                                 # per doubling, county level
fit <- function(f, data = d, off = "pop")
  glm.nb(update(f, as.formula(paste(". ~ . + offset(log(", off, "))"))), data = data, control = glm.control(maxit = 200))
f <- list(
  "Latitude (kit-volume main model)"            = list(n_2025 ~ x + lp + lat, "pop"),
  "Neither latitude nor forest"                 = list(n_2025 ~ x + lp, "pop"),
  "Forest"                                      = list(n_2025 ~ x + lp + f10, "pop"),
  "Forest + woody wetland"                      = list(n_2025 ~ x + lp + f10 + w10, "pop"),
  "Forest + woody wetland + latitude"           = list(n_2025 ~ x + lp + f10 + w10 + lat, "pop"),
  "+ public land by class"                      = list(n_2025 ~ x + lp + f10 + w10 + pf10 + wl10 + pk10, "pop"),
  "+ seasonal housing"                          = list(n_2025 ~ x + lp + f10 + w10 + lseas, "pop"),
  "+ county visitor spending"                   = list(n_2025 ~ x + lp + f10 + w10 + tour, "pop"),
  "+ public land, seasonal housing, visitor spending" = list(n_2025 ~ x + lp + f10 + w10 + pf10 + wl10 + pk10 + lseas + tour, "pop"),
  "Latitude + seasonal housing"                 = list(n_2025 ~ x + lp + lat + lseas, "pop"),
  "Latitude, peak-season population offset"     = list(n_2025 ~ x + lp + lat, "peak_pop"),
  "Forest + woody wetland, peak-season population offset" = list(n_2025 ~ x + lp + f10 + w10, "peak_pop"),
  "Forest + woody wetland + county fixed effects" = list(n_2025 ~ x + lp + f10 + w10 + factor(COUNTYFP), "pop"),
  "Forest + woody wetland + public land + county fixed effects" = list(n_2025 ~ x + lp + f10 + w10 + pf10 + wl10 + pk10 + factor(COUNTYFP), "pop"),
  "Forest + woody wetland, 2024 ticks"          = list(n_2024 ~ x + lp + f10 + w10, "pop"),
  "Forest + woody wetland, 2024-2025 ticks"     = list(n_ticks ~ x + lp + f10 + w10, "pop"),
  "Forest + woody wetland + latitude, 2024-2025 ticks" = list(n_ticks ~ x + lp + f10 + w10 + lat, "pop"),
  "Latitude, 2024-2025 ticks"                   = list(n_ticks ~ x + lp + lat, "pop"),
  "+ public land by class, 2024-2025 ticks"     = list(n_ticks ~ x + lp + f10 + w10 + pf10 + wl10 + pk10, "pop"),
  "Forest + woody wetland, ticks not on public land" = list(n_2025_offpub ~ x + lp + f10 + w10, "pop"),
  "Blacklegged ticks, latitude"                 = list(n_ixsc ~ x + lp + lat, "pop"),
  "Blacklegged ticks, forest + woody wetland"   = list(n_ixsc ~ x + lp + f10 + w10, "pop"),
  "Blacklegged ticks, forest + woody wetland + latitude" = list(n_ixsc ~ x + lp + f10 + w10 + lat, "pop"),
  "American dog ticks, latitude"                = list(n_deva ~ x + lp + lat, "pop"),
  "American dog ticks, forest + woody wetland"  = list(n_deva ~ x + lp + f10 + w10, "pop"),
  "American dog ticks, forest + woody wetland + latitude" = list(n_deva ~ x + lp + f10 + w10 + lat, "pop"))
terms <- c("x", "lp", "lat", "f10", "w10", "pf10", "wl10", "pk10", "lseas", "tour")
res <- list(); fits <- list()
for (nm in names(f)) {
  m <- fit(f[[nm]][[1]], d, f[[nm]][[2]]); fits[[nm]] <- m
  co <- summary(m)$coefficients; keep <- intersect(rownames(co), terms)
  ci <- exp(confint.default(m)[keep, , drop = FALSE])
  res[[nm]] <- data.frame(model = nm, term = keep, IRR = exp(co[keep, 1]), lo = ci[, 1], hi = ci[, 2], p = co[keep, 4],
                          aic = AIC(m), theta = m$theta, n = nrow(d), n_ticks = sum(m$y), offset = f[[nm]][[2]])
}
g <- gam(n_2025 ~ x + lp + f10 + w10 + s(lon, lat, k = 100) + offset(log(pop)), family = nb(), data = d, method = "REML")
sg <- summary(g); k <- c("x", "lp", "f10", "w10"); b <- sg$p.coeff[k]; se <- sg$se[k]
gn <- "Forest + woody wetland + smooth spatial surface"
res[[gn]] <- data.frame(model = gn, term = k, IRR = exp(b), lo = exp(b - 1.96 * se), hi = exp(b + 1.96 * se), p = sg$p.pv[k],
                        aic = AIC(g), theta = g$family$getTheta(TRUE), n = nrow(d), n_ticks = sum(d$n_2025), offset = "pop")
r <- do.call(rbind, res)
nb6 <- knn2nb(knearneigh(cbind(d$lon, d$lat), k = 6, longlat = TRUE)); lw <- nb2listw(nb6, style = "W")
r$moran_I <- NA; r$moran_p <- NA
for (nm in c("Latitude (kit-volume main model)", "Forest + woody wetland", "Forest + woody wetland + county fixed effects")) {
  t <- moran.test(residuals(fits[[nm]], type = "pearson"), lw)
  r$moran_I[r$model == nm] <- unname(t$estimate[1]); r$moran_p[r$model == nm] <- t$p.value
}
t <- moran.test(residuals(g, type = "pearson"), lw)
r$moran_I[r$model == gn] <- unname(t$estimate[1]); r$moran_p[r$model == gn] <- t$p.value
write.csv(r, args[2], row.names = FALSE)
cc <- function(a, b) sprintf("%.2f", cor(a, b))
cat("correlations across block groups: latitude~forest", cc(d$lat, d$frac_forest), "| latitude~forest+woody wetland",
    cc(d$lat, d$frac_forest + d$frac_woody_wetland), "| latitude~seasonal share", cc(d$lat, d$seasonal_share),
    "| forest~log density", cc(d$frac_forest, d$lp), "| seasonal share~forest+woody wetland",
    cc(d$seasonal_share, d$frac_forest + d$frac_woody_wetland), "| kit access~forest", cc(d$x, d$frac_forest), "\n")
'''
open(f"{HD}/habitat_nb.R", "w").write(R)
run = subprocess.run(["Rscript", f"{HD}/habitat_nb.R", f"{HD}/bg_habitat_model_input.csv", f"{HD}/habitat_nb.csv"],
                     check=True, capture_output=True, text=True)
print(run.stdout)
r = pd.read_csv(f"{HD}/habitat_nb.csv")
pd.set_option("display.width", 250, "display.max_rows", 300)
print(r.drop(columns=["theta", "n", "offset"]).round(3).to_string())

# ---------------------------------------------------------------- public land: land versus ticks
band = lambda lat: pd.cut(lat, [0, 44, 45.5, 90], labels=["South (below 44°N)", "Central", "North (above 45.5°N)"])
d["region"] = band(d.lat)
rows = []
for reg, sub_bg, sub_rec in [("Wisconsin", d, rec)] + [(k, d[d.region == k], rec[rec.lat_band == k]) for k in d.region.cat.categories]:
    for c in PUBLIC:
        land = (sub_bg[f"frac_{c}"] * sub_bg.land_pixels).sum() / sub_bg.land_pixels.sum() * 100
        ticks = (sub_rec["pub"] == c).mean() * 100
        rows.append(dict(region=reg, pclass=c, label=PUB_LABEL[c], pct_land=land, pct_ticks=ticks, n_ticks=int((sub_rec["pub"] == c).sum()),
                         ratio=ticks / land))
    land = (sub_bg.frac_public * sub_bg.land_pixels).sum() / sub_bg.land_pixels.sum() * 100
    ticks = (sub_rec["pub"] != "not_public").mean() * 100
    rows.append(dict(region=reg, pclass="all_public", label="All public land", pct_land=land, pct_ticks=ticks,
                     n_ticks=int((sub_rec["pub"] != "not_public").sum()), ratio=ticks / land))
pl = pd.DataFrame(rows)
pl.to_csv(f"{HD}/public_land_vs_ticks.csv", index=False)
print(pl.round(2).to_string())
season = {"Mar": "March–May", "Apr": "March–May", "May": "March–May", "Jun": "June–August", "Jul": "June–August",
          "Aug": "June–August", "Sep": "September–November", "Oct": "September–November", "Nov": "September–November"}
rec["season"] = rec.collected_month.map(season)
ps = (pd.crosstab(rec.season, rec["pub"], normalize="index") * 100).reindex(["March–May", "June–August", "September–November"])
ps["n"] = rec.groupby("season").size()
ps.reset_index().to_csv(f"{HD}/public_land_by_season.csv", index=False)
print(ps.round(1).to_string())
units = rec[rec["pub"] != "not_public"].groupby(["Unit_Nm", "pub"]).agg(ticks=("record_id", "size"), collection_sites=("loc_id", "nunique")) \
    .sort_values("ticks", ascending=False).reset_index()
units.to_csv(f"{HD}/public_units_by_ticks.csv", index=False)

# ---------------------------------------------------------------- seasonal housing
d["seasonal_group"] = pd.cut(d.seasonal_share, [-1, 0.05, 0.25, 2], labels=["Under 5%", "5–25%", "Over 25%"])
sg = d.groupby("seasonal_group", observed=False).agg(block_groups=("GEOID", "size"), residents=("pop", "sum"),
                                                     seasonal_units=("seasonal", "sum"), ticks=("n_ticks", "sum"))
sg["pct_residents"] = sg.residents / sg.residents.sum() * 100
sg["pct_ticks"] = sg.ticks / sg.ticks.sum() * 100
sg["rate_per_1000_residents"] = sg.ticks / sg.residents * 1000
sg["rate_per_1000_peak"] = sg.ticks / (sg.residents + PERSONS_PER_SEASONAL_UNIT * sg.seasonal_units) * 1000
sg.reset_index().to_csv(f"{HD}/seasonal_groups.csv", index=False)
print(sg.round(2).to_string())
regs = d.groupby("region", observed=True).agg(residents=("pop", "sum"), seasonal_units=("seasonal", "sum"), housing_units=("housing_units", "sum"))
regs["seasonal_pct_of_units"] = regs.seasonal_units / regs.housing_units * 100
regs["peak_increase_pct"] = PERSONS_PER_SEASONAL_UNIT * regs.seasonal_units / regs.residents * 100
for c in ("frac_forest", "frac_woody_wetland", "frac_public"):
    regs[c.replace("frac_", "pct_land_")] = (d[c] * d.land_pixels).groupby(d.region, observed=True).sum() / d.land_pixels.groupby(d.region, observed=True).sum() * 100
regs.reset_index().to_csv(f"{HD}/regions_context.csv", index=False)
print(regs.round(1).to_string())

s = pd.read_csv(f"{KD}/site_kit_adjusted.csv").merge(pd.read_csv(f"{HD}/site_seasonal.csv"), on="loc_id", validate="1:1")
s["seasonal_ratio"] = PERSONS_PER_SEASONAL_UNIT * s.wi_seasonal_units_7p5mi / s.wi_residents_7p5mi.clip(lower=1)
for occ, nm in ((0.5, "half"), (1.0, "full")):
    s[f"rate_{nm}"] = s.rate_all / (1 + occ * s.seasonal_ratio)
    s[f"adj_{nm}"] = s.adj_rate_all / (1 + occ * s.seasonal_ratio)
s[["loc_id", "region", "rate_all", "adj_rate_all", "seasonal_ratio", "rate_half", "rate_full", "adj_half", "adj_full"]] \
    .to_csv(f"{HD}/site_seasonal_rates.csv", index=False)
rm = s.groupby("region").agg(sites=("loc_id", "size"), seasonal_ratio=("seasonal_ratio", "median"), obs=("rate_all", "median"),
                             obs_half=("rate_half", "median"), obs_full=("rate_full", "median"), adj=("adj_rate_all", "median"),
                             adj_half=("adj_half", "median"), adj_full=("adj_full", "median"))
rm = rm.reindex(["South (below 44°N)", "Central", "North (above 45.5°N)"])
rm.reset_index().to_csv(f"{HD}/regional_medians_seasonal.csv", index=False)
print(rm.round(2).to_string())

pubc = pd.read_csv(f"{HD}/public_land_classes.csv")
facts = {"persons_per_seasonal_unit": PERSONS_PER_SEASONAL_UNIT, "n_records_wi": int(len(rec)),
         "pct_ticks_public": float((rec["pub"] != "not_public").mean() * 100),
         "statewide_seasonal_units": int(d.seasonal.sum()), "statewide_peak_increase_pct": float(PERSONS_PER_SEASONAL_UNIT * d.seasonal.sum() / d["pop"].sum() * 100),
         "land_pct": {"forest": float((d.frac_forest * d.land_pixels).sum() / d.land_pixels.sum() * 100),
                      "woody_wetland": float((d.frac_woody_wetland * d.land_pixels).sum() / d.land_pixels.sum() * 100)},
         "public_acres": pubc.set_index("class").acres.round(0).to_dict(), "log": run.stdout.strip()}
json.dump(facts, open(f"{HD}/facts.json", "w"), ensure_ascii=False, indent=1, default=float)
