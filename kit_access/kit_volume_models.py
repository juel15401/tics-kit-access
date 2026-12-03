"""Block-group models of TICS submissions using the 2025 per-site kit counts, and effort-standardized rates.

Reads the measures built by kit_volume_prep.py. Outcome: 2025 ticks picked up in each Wisconsin block group (kits were
tracked in 2025 only); offset log 2020 population; negative binomial (MASS::glm.nb), population density and latitude in
every model unless county fixed effects replace latitude.

Questions, in order:
  1. Which effort measure fits best: nearest-site distances (October model), kit access, site access with every site
     counted equally, or kits per resident?  -> kernel_profile.csv, kit_nb.csv
  2. Do the kit COUNTS add information beyond where the sites are?  -> "Site access + kits per site" model
  3. Does distance to MCRI still matter once kit access is in the model?
  4. Robustness: county fixed effects, 2024 ticks, pooled years, Marshfield area excluded, MMC-Dickinson dropped as a
     source, a smooth spatial surface (mgcv), residual Moran's I.
Then: effort-standardized buffer rates (site_kit_adjusted.csv) and ticks per kit by distribution area (area_yield.csv).

Usage: python -I kit_volume_models.py <with_population.xlsx> <kit_volume_dir> <census_dir>
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

XLSX, OUT, CENSUS = sys.argv[1:4]
AREA_LINK_MI = 10      # sites within this distance of each other form one distribution area
AREA_REACH_MI = 15     # ticks and residents within this distance of an area's nearest site are assigned to it

R = r'''
suppressMessages({library(MASS); library(spdep); library(mgcv)})
args <- commandArgs(TRUE)
d <- read.csv(args[1], colClasses = c(GEOID = "character", COUNTYFP = "character"))
L <- function(x) log2(pmax(x, 1))
d$lm <- L(d$d_mcri); d$lc <- L(d$d_clinic); d$lk <- L(d$d_park); d$la <- L(d$d_any); d$lp <- log2(d$density)
fit <- function(f, data = d) glm.nb(update(f, . ~ . + offset(log(pop))), data = data, control = glm.control(maxit = 200))

# ---- 1. kernel profile, 2025 ticks: one effort term + density + latitude
kern <- sub("^ac_", "", grep("^ac_", names(d), value = TRUE))
fam <- c(ac = "Kits per resident", sc = "Site access per resident (sites equal)", ak = "Kit access (not per resident)",
         as = "Site access (sites equal, not per resident)")
prof <- do.call(rbind, lapply(kern, function(k) do.call(rbind, lapply(names(fam), function(p) {
  d$x <- log2(d[[paste0(p, "_", k)]]); m <- fit(n_2025 ~ x + lp + lat, d); ci <- exp(confint.default(m)["x", ])
  data.frame(kernel = k, measure = fam[[p]], prefix = p, IRR = exp(coef(m)[["x"]]), lo = ci[1], hi = ci[2], aic = AIC(m))
}))))
write.csv(prof, args[3], row.names = FALSE)
best <- prof$kernel[prof$prefix == "ac"][which.min(prof$aic[prof$prefix == "ac"])]
cat("kernel chosen for kits per resident:", best, "\n")
d$x  <- log2(d[[paste0("ac_", best)]])                      # kits per 1,000 residents within reach
d$xs <- log2(d[[paste0("sc_", best)]])                      # site access per resident, every site equal
d$xr <- d$x - d$xs                                          # log2 kits per accessible site
d$xw <- log2(d[[paste0("acwi_", best)]])                    # kits per resident without MMC-Dickinson

f <- list(
  "No effort term"                               = list(n_2025 ~ lp + lat, d),
  "Distance to MCRI"                             = list(n_2025 ~ lm + lp + lat, d),
  "October model: three nearest-site distances"  = list(n_2025 ~ lm + lc + lk + lp + lat, d),
  "Nearest of the 36 sites"                      = list(n_2025 ~ la + lp + lat, d),
  "Site access per resident (sites equal)"       = list(n_2025 ~ xs + lp + lat, d),
  "Kits per resident"                            = list(n_2025 ~ x + lp + lat, d),
  "Site access + kits per site"                  = list(n_2025 ~ xs + xr + lp + lat, d),
  "Kits per resident + distance to MCRI"         = list(n_2025 ~ x + lm + lp + lat, d),
  "Kits per resident + three distances"          = list(n_2025 ~ x + lm + lc + lk + lp + lat, d),
  "Kits per resident + county fixed effects"     = list(n_2025 ~ x + lp + factor(COUNTYFP), d),
  "October model + county fixed effects"         = list(n_2025 ~ lm + lc + lk + lp + factor(COUNTYFP), d),
  "Kits per resident, 2024 ticks"                = list(n_2024 ~ x + lp + lat, d),
  "Kits per resident, 2024-2025 ticks"           = list(n_ticks ~ x + lp + lat, d),
  "Kits per resident, collection sites 2024-2025" = list(n_sites ~ x + lp + lat, d),
  "Kits per resident, 25+ mi from MCRI"          = list(n_2025 ~ x + lp + lat, d[d$d_mcri >= 25, ]),
  "Kits per resident, MMC-Dickinson dropped"     = list(n_2025 ~ xw + lp + lat, d))
terms <- c("x", "xs", "xr", "xw", "lm", "lc", "lk", "la", "lp", "lat")
res <- list(); fits <- list()
for (nm in names(f)) {
  m <- fit(f[[nm]][[1]], f[[nm]][[2]]); fits[[nm]] <- m
  co <- summary(m)$coefficients; keep <- intersect(rownames(co), terms)
  ci <- exp(confint.default(m)[keep, , drop = FALSE])
  res[[nm]] <- data.frame(model = nm, term = keep, IRR = exp(co[keep, 1]), lo = ci[, 1], hi = ci[, 2], p = co[keep, 4],
                          aic = AIC(m), theta = m$theta, n = nrow(f[[nm]][[2]]), n_ticks = sum(m$y), kernel = best)
}
# smooth spatial surface: does the kit effect survive when broad geography is modeled flexibly?
g <- gam(n_2025 ~ x + lp + s(lon, lat, k = 100) + offset(log(pop)), family = nb(), data = d, method = "REML")
sg <- summary(g); b <- sg$p.coeff[c("x", "lp")]; se <- sg$se[c("x", "lp")]
res[["Kits per resident + smooth spatial surface"]] <- data.frame(
  model = "Kits per resident + smooth spatial surface", term = c("x", "lp"), IRR = exp(b), lo = exp(b - 1.96 * se),
  hi = exp(b + 1.96 * se), p = sg$p.pv[c("x", "lp")], aic = AIC(g), theta = g$family$getTheta(TRUE), n = nrow(d),
  n_ticks = sum(d$n_2025), kernel = best)
r <- do.call(rbind, res)
# residual spatial autocorrelation, 6 nearest block-group population centers
nb6 <- knn2nb(knearneigh(cbind(d$lon, d$lat), k = 6, longlat = TRUE)); lw <- nb2listw(nb6, style = "W")
r$moran_I <- NA; r$moran_p <- NA
for (nm in c("October model: three nearest-site distances", "Kits per resident", "Kits per resident + county fixed effects")) {
  t <- moran.test(residuals(fits[[nm]], type = "pearson"), lw)
  r$moran_I[r$model == nm] <- unname(t$estimate[1]); r$moran_p[r$model == nm] <- t$p.value
}
t <- moran.test(residuals(g, type = "pearson"), lw)
r$moran_I[r$model == "Kits per resident + smooth spatial surface"] <- unname(t$estimate[1])
r$moran_p[r$model == "Kits per resident + smooth spatial surface"] <- t$p.value
# likelihood-ratio tests for the two nested questions
lr <- function(a, b) { s <- 2 * (logLik(fits[[b]]) - logLik(fits[[a]])); c(chisq = as.numeric(s), p = pchisq(as.numeric(s), 1, lower.tail = FALSE)) }
cat("LR: kits per site added to site access:", round(lr("Site access per resident (sites equal)", "Site access + kits per site"), 4), "\n")
cat("LR: equal slopes (kits per resident) vs separate:", round(lr("Kits per resident", "Site access + kits per site"), 4), "\n")
cat("LR: MCRI distance added to kits per resident:", round(lr("Kits per resident", "Kits per resident + distance to MCRI"), 4), "\n")
write.csv(r, args[2], row.names = FALSE)
# is the kits-per-site estimate stable across distance weightings?
vol <- do.call(rbind, lapply(kern, function(k) {
  d$s1 <- log2(d[[paste0("sc_", k)]]); d$s2 <- log2(d[[paste0("ac_", k)]]) - d$s1
  m <- fit(n_2025 ~ s1 + s2 + lp + lat, d); m0 <- fit(n_2025 ~ s1 + lp + lat, d); ci <- exp(confint.default(m)[c("s1", "s2"), ])
  data.frame(kernel = k, site_IRR = exp(coef(m)[["s1"]]), site_lo = ci[1, 1], site_hi = ci[1, 2],
             kits_per_site_IRR = exp(coef(m)[["s2"]]), kps_lo = ci[2, 1], kps_hi = ci[2, 2],
             lr_p = pchisq(as.numeric(2 * (logLik(m) - logLik(m0))), 1, lower.tail = FALSE), aic = AIC(m), aic_site_only = AIC(m0))
}))
write.csv(vol, args[4], row.names = FALSE)
'''
open(f"{OUT}/kit_nb.R", "w").write(R)
run = subprocess.run(["Rscript", f"{OUT}/kit_nb.R", f"{OUT}/bg_kit_input.csv", f"{OUT}/kit_nb.csv", f"{OUT}/kernel_profile.csv",
                      f"{OUT}/kits_per_site_by_kernel.csv"],
                     check=True, capture_output=True, text=True)
log = "\n".join(l for l in run.stdout.splitlines())
print(log)
open(f"{OUT}/kit_nb_log.txt", "w").write(log + "\n")
r = pd.read_csv(f"{OUT}/kit_nb.csv")
prof = pd.read_csv(f"{OUT}/kernel_profile.csv")
pd.set_option("display.width", 250, "display.max_rows", 200)
print(r.drop(columns=["kernel", "theta"]).round(3).to_string())
print(prof.pivot(index="kernel", columns="prefix", values="aic").round(1))
best = r.kernel.iloc[0]

# ---------------------------------------------------------------- effort-standardized buffer rates
# Divide each collection site's rate by its kit-access factor relative to the population-weighted median block group:
# the rate expected if the site had typical access to kits. Density and latitude are left in as signal.
bg = pd.read_csv(f"{OUT}/bg_kit_input.csv", dtype={"GEOID": str})
s = pd.read_csv(f"{OUT}/site_kit_input.csv")

def wmedian(v, w):
    o = np.argsort(v); c = np.cumsum(w[o]); return v[o][np.searchsorted(c, c[-1] / 2)]

ref = wmedian(np.log2(bg[f"ac_{best}"]).values, bg["pop"].values)
irr = {k: r[(r.model == m) & (r.term == "x")].IRR.iloc[0] for k, m in
       [("all", "Kits per resident, 2024-2025 ticks"), ("2025", "Kits per resident"), ("2024", "Kits per resident, 2024 ticks")]}
s["kits_per_1000"] = s[f"ac_{best}"]
s["log2_access_vs_typical"] = np.log2(s[f"ac_{best}"]) - ref
for k, v in irr.items():
    s[f"effort_factor_{k}"] = v ** s.log2_access_vs_typical
    s[f"adj_rate_{k}"] = s[f"rate_{k}"] / s[f"effort_factor_{k}"]
s["region"] = pd.cut(s.geocode_Y, [0, 44, 45.5, 90], labels=["South (below 44°N)", "Central", "North (above 45.5°N)"])
s[["loc_id", "geocode_Y", "region", "buffer_pop", "buffer_pop_per_sqmi_land", "d_any", "d_mcri", "kits_per_1000",
   "log2_access_vs_typical"] + [c for c in s.columns if c.startswith(("rate_", "effort_factor_", "adj_rate_"))]] \
    .to_csv(f"{OUT}/site_kit_adjusted.csv", index=False)
reg = s.groupby("region", observed=True).agg(
    sites=("loc_id", "size"), obs_all=("rate_all", "median"), adj_all=("adj_rate_all", "median"),
    obs_2025=("rate_2025", "median"), adj_2025=("adj_rate_2025", "median"),
    kits_per_1000=("kits_per_1000", "median"), factor=("effort_factor_all", "median"))      # unrounded: rounded once, at reporting
print(f"reference kit access (population-weighted median block group): {2 ** ref:.3f} kits per 1,000 residents")
print(reg.round(2))
reg.reset_index().to_csv(f"{OUT}/regional_medians.csv", index=False)

# ---------------------------------------------------------------- who has kit access: residents vs ticks
bg["la"] = np.log2(bg[f"ac_{best}"])
o = bg.sort_values("la")
cum = o["pop"].cumsum() / o["pop"].sum()
o["fifth"] = pd.cut(cum, [0, .2, .4, .6, .8, 1.0000001], labels=["Lowest", "Second", "Middle", "Fourth", "Highest"])
fifth = o.groupby("fifth", observed=True).agg(pop=("pop", "sum"), ticks_2025=("n_2025", "sum"), ticks_all=("n_ticks", "sum"),
                                             access_lo=(f"ac_{best}", "min"), access_hi=(f"ac_{best}", "max"))
fifth["pop_share"] = fifth["pop"] / fifth["pop"].sum() * 100
fifth["tick_share_2025"] = fifth.ticks_2025 / fifth.ticks_2025.sum() * 100
fifth["tick_share_all"] = fifth.ticks_all / fifth.ticks_all.sum() * 100
fifth["rate_2025_per_1000"] = fifth.ticks_2025 / fifth["pop"] * 1000
print(fifth.round(2))
fifth.reset_index().to_csv(f"{OUT}/access_fifths.csv", index=False)
near = bg.d_any < 15
near_facts = {"pop_share_within_15mi_any_site": float(bg["pop"][near].sum() / bg["pop"].sum() * 100),
              "tick2025_share_within_15mi_any_site": float(bg.n_2025[near].sum() / bg.n_2025.sum() * 100),
              "tickall_share_within_15mi_any_site": float(bg.n_ticks[near].sum() / bg.n_ticks.sum() * 100)}
print(near_facts)

# ---------------------------------------------------------------- ticks per kit by distribution area
sites = pd.read_csv(f"{OUT}/kit_sites_2025.csv")

def miles(lon, lat, lon0, lat0):
    lon, lat, lon0, lat0 = map(np.radians, (lon, lat, lon0, lat0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))

# single-linkage areas: sites within AREA_LINK_MI of each other
n = len(sites)
D = np.array([[miles(sites.lon[i], sites.lat[i], sites.lon[j], sites.lat[j]) for j in range(n)] for i in range(n)])
lab = np.arange(n)
changed = True
while changed:
    changed = False
    for i in range(n):
        for j in range(n):
            if D[i, j] <= AREA_LINK_MI and lab[i] != lab[j]:
                lab[lab == max(lab[i], lab[j])] = min(lab[i], lab[j]); changed = True
sites["area_id"] = lab
big = sites.sort_values("kits", ascending=False).groupby("area_id").site.first()        # name by the largest site
sites["area"] = sites.area_id.map(big).str.replace("MMC-", "", regex=False).str.replace(r" \(.*\)$", "", regex=True)
# multi-site areas get a place name rather than the name of their largest site
RENAME = {"Mead Wildlife Area": ("Wausau–Mosinee–Mead", "MMC-Wausau"), "Eau Claire": ("Eau Claire–Chippewa Falls", "MMC-Chippewa"),
          "WI Rapids": ("Wisconsin Rapids", "McMillan Memorial Library (WI Rapids)")}
for old_name, (new_name, must_contain) in RENAME.items():
    members = sites.loc[sites.area == old_name, "site"].tolist()
    assert must_contain in members, (old_name, members)
    sites.loc[sites.area == old_name, "area"] = new_name
sites["area"] = sites.area.replace({"Cornell Center": "Cornell", "Eagle River Center": "Eagle River",
                                    "Rhinelander Center": "Rhinelander"})
sites.to_csv(f"{OUT}/kit_sites_2025.csv", index=False)

def nearest_area(lon, lat):
    d = np.column_stack([miles(np.asarray(lon), np.asarray(lat), x, y) for x, y in zip(sites.lon, sites.lat)])
    return np.where(d.min(axis=1) <= AREA_REACH_MI, sites.area.values[d.argmin(axis=1)], None)

main = pd.read_excel(XLSX, sheet_name=0)
t = main[(main.collected_year == 2025)].dropna(subset=["geocode_X", "geocode_Y"]).copy()
t["area"] = nearest_area(t.geocode_X, t.geocode_Y)
t24 = main[(main.collected_year == 2024)].dropna(subset=["geocode_X", "geocode_Y"]).copy()
t24["area"] = nearest_area(t24.geocode_X, t24.geocode_Y)
dem = []
for fips in ("55", "26", "27", "17", "19"):
    c = pd.read_csv(f"{CENSUS}/CenPop2020_Mean_BG{fips}.txt", dtype=str, encoding="utf-8-sig")
    dem.append(c.assign(pop=c.POPULATION.astype(float), lat=c.LATITUDE.astype(float), lon=c.LONGITUDE.astype(float)))
dem = pd.concat(dem, ignore_index=True)
dem = dem[(dem.lat.between(42, 47.6)) & (dem.lon.between(-93.6, -86.2))].copy()
dem["area"] = nearest_area(dem.lon, dem.lat)
area = sites.groupby("area").agg(sites=("site", "size"), kits=("kits", "sum"),
                                 site_list=("site", lambda v: "; ".join(v))).reset_index()
area = area.merge(t.groupby("area").size().rename("ticks_2025"), on="area", how="left") \
           .merge(t24.groupby("area").size().rename("ticks_2024"), on="area", how="left") \
           .merge(dem.groupby("area")["pop"].sum().rename("residents"), on="area", how="left").fillna({"ticks_2025": 0, "ticks_2024": 0})
area["ticks_per_100_kits"] = area.ticks_2025 / area.kits * 100
area["kits_per_1000_residents"] = area.kits / area.residents * 1000
area["ticks_per_1000_residents"] = area.ticks_2025 / area.residents * 1000
area = area.sort_values("kits", ascending=False)
area.to_csv(f"{OUT}/area_yield.csv", index=False)
print(area.drop(columns="site_list").round(2).to_string())
from scipy import stats
rho_k = stats.spearmanr(area.kits, area.ticks_2025)
rho_pc = stats.spearmanr(area.kits_per_1000_residents, area.ticks_per_1000_residents)
in_reach_2025 = t.area.notna().mean() * 100
print(f"areas {len(area)}; Spearman kits vs ticks {rho_k.statistic:.2f} (p={rho_k.pvalue:.3g}); "
      f"per resident {rho_pc.statistic:.2f} (p={rho_pc.pvalue:.3g}); "
      f"2025 ticks within {AREA_REACH_MI} mi of a site: {in_reach_2025:.1f}% of {len(t):,}")

M = lambda model: r[r.model == model].set_index("term")
facts = {"kernel": best, "reference_kits_per_1000": float(2 ** ref), "irr_used": irr, "near": near_facts,
         "regional": reg.reset_index().astype({"region": str}).to_dict("records"),
         "fifths": fifth.reset_index().astype({"fifth": str}).round(3).to_dict("records"),
         "areas": {"n": int(len(area)), "rho_kits_ticks": float(rho_k.statistic), "p_kits_ticks": float(rho_k.pvalue),
                   "rho_per_resident": float(rho_pc.statistic), "p_per_resident": float(rho_pc.pvalue),
                   "ticks_2025_total": int(len(t)), "pct_ticks_within_reach": float(in_reach_2025),
                   "link_mi": AREA_LINK_MI, "reach_mi": AREA_REACH_MI},
         "kits_located": int(sites.kits.sum()), "n_sites": int(len(sites)),
         "lr_log": [l for l in log.splitlines() if l.startswith("LR:")]}
json.dump(facts, open(f"{OUT}/facts.json", "w"), ensure_ascii=False, indent=1, default=float)
