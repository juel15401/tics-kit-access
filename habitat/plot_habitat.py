"""Forest cover, seasonal housing and public land in the TICS submission analysis.
Manuscript style: bare panel letters, no titles or notes inside the figure.

A  map: share of block-group land in forest or woody wetland (NLCD 2021)
B  map: share of housing units that are seasonal (2020 Census)
C  map: public land by management class (PAD-US 3.0), tribal lands shown separately
D  rate ratios: latitude before and after forest cover; forest; woody wetland; public land by class; seasonal
   housing; county visitor spending; kits per resident
E  share of land versus share of ticks picked up on each class of public land, by region
F  regional median rates: observed, standardized for kit access, and with seasonal residents in the denominator

Usage: python -I plot_habitat.py <habitat_dir> <cb_bg55.shp> <cb_state.shp> <cb_county.shp> <padus.geojson> <out_stem>
"""
import json
import sys

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

matplotlib.use("Agg")
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "Arial", "svg.hashsalt": "tics-habitat",
                     "axes.spines.top": False, "axes.spines.right": False})
HD, BG_SHP, STATES, COUNTIES, PADUS, OUT = sys.argv[1:7]
CRS = 3071
INK, INK2, MUTED, LINE, SURFACE = "#182019", "#425044", "#6b7a6d", "#d3dbd2", "#ffffff"
TEAL, RUST, INDIGO = "#008c7e", "#b4451c", "#3f4fa0"                          # categorical palette
GREEN = ["#e9f1da", "#bfd89b", "#8db768", "#54903e", "#1d5720"]
PURPLE = ["#efedf5", "#d0c8e5", "#a999d0", "#806bb5", "#584294", "#2e1f5c"]
F_BREAKS, F_LABELS = [0, .10, .25, .50, .75, 1.01], ["< 10%", "10–25%", "25–50%", "50–75%", "75%+"]
S_BREAKS, S_LABELS = [0, .02, .05, .15, .30, .50, 1.01], ["< 2%", "2–5%", "5–15%", "15–30%", "30–50%", "50%+"]
PCOL = {"public_forest": TEAL, "wildlife_natural": INDIGO, "park_recreation": RUST}
PLAB = {"public_forest": "Public forests", "wildlife_natural": "Wildlife and natural areas", "park_recreation": "Parks and recreation areas"}

sys.path.insert(0, "")
d = pd.read_csv(f"{HD}/bg_habitat_model_input.csv", dtype={"GEOID": str})
r = pd.read_csv(f"{HD}/habitat_nb.csv")
pl = pd.read_csv(f"{HD}/public_land_vs_ticks.csv")
rm = pd.read_csv(f"{HD}/regional_medians_seasonal.csv")
bg = gpd.read_file(BG_SHP)[["GEOID", "geometry"]].to_crs(CRS)
bg["geometry"] = bg.simplify(300)
bg = bg.merge(d[["GEOID", "frac_forest_wet", "seasonal_share", "housing_units"]], on="GEOID", how="inner")
st = gpd.read_file(STATES)
wi = st[st.STUSPS == "WI"].to_crs(CRS)
cty = gpd.read_file(COUNTIES)
cty = cty[cty.STUSPS == "WI"].to_crs(CRS)
cty["geometry"] = cty.simplify(300)


def pub_class(x):                                              # same rules as habitat_prep.py
    if x.Mang_Type == "TRIB":
        return "tribal"
    if x.Mang_Type == "PVT" or x.Pub_Access == "XA" or x.Des_Tp == "MIL":
        return "private_or_closed"
    dd, loc = x.Des_Tp, (x.Loc_Ds or "")
    if dd == "NF" or (dd == "LCA" and x.Mang_Type == "LOC") or dd == "SRMA" or "Forest" in loc:
        return "public_forest"
    if dd in ("SCA", "NWR", "RMA", "PCON", "SHCA", "LCA") or any(k in loc for k in ("Wildlife", "Natural Area", "Fish", "WPA")):
        return "wildlife_natural"
    if dd in ("SP", "SREC", "LP", "LREC", "NLS", "WSR", "NCA", "REC", "PPRK", "PREC", "REA", "NP", "NM", "NRA"):
        return "park_recreation"
    return "other_public"


pad = gpd.read_file(PADUS)
pad["pclass"] = pad.apply(pub_class, axis=1)
pad = pad[pad.pclass.isin(list(PCOL) + ["tribal"])].to_crs(CRS)
pad["geometry"] = pad.buffer(0)
pad = pad.dissolve("pclass").reset_index()
pad["geometry"] = pad.simplify(150)


def style(ax):
    ax.set_facecolor(SURFACE)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8.5)


def letter(ax, t, x=-0.02, y=1.03):
    ax.text(x, y, t, transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK, ha="right", va="bottom").set_gid(f"panel_{t}")


def basemap(ax, tag):
    cty.boundary.plot(ax=ax, color="white", linewidth=0.3, zorder=5); ax.collections[-1].set_gid(f"{tag}_counties")
    wi.boundary.plot(ax=ax, color=INK2, linewidth=0.8, zorder=6); ax.collections[-1].set_gid(f"{tag}_wi_outline")
    b = wi.total_bounds
    ax.set_xlim(b[0] - 8000, b[2] + 8000); ax.set_ylim(b[1] - 8000, b[3] + 8000); ax.set_axis_off(); ax.set_aspect("equal")


fig = plt.figure(figsize=(13.5, 11.2))
fig.patch.set_facecolor(SURFACE)
gs = fig.add_gridspec(2, 3, left=0.02, right=0.985, top=0.965, bottom=0.07, wspace=0.06, hspace=0.30, height_ratios=[1.2, 1])
aA, aB, aC = (fig.add_subplot(gs[0, i]) for i in range(3))
gs2 = gs[1, :].subgridspec(1, 3, wspace=0.62, width_ratios=[1, 1, 1])
aD, aE, aF = (fig.add_subplot(gs2[0, i]) for i in range(3))
facts = {}

# ---- A: forest + woody wetland
bg.plot(ax=aA, column="frac_forest_wet", cmap=ListedColormap(GREEN), norm=BoundaryNorm(F_BREAKS, len(GREEN)), edgecolor="none", zorder=3)
aA.collections[-1].set_gid("A_block_groups_forest")
basemap(aA, "A"); letter(aA, "A", x=0.06, y=0.96)
aA.legend(handles=[Patch(facecolor=c, edgecolor=LINE, label=l) for c, l in zip(GREEN, F_LABELS)], title="Forest or woody wetland,\nshare of land",
          loc="upper left", bbox_to_anchor=(0.0, 0.02), ncol=3, fontsize=8, title_fontsize=8.5, frameon=False, alignment="left",
          columnspacing=1.0, handlelength=1.4).set_gid("A_legend")

# ---- B: seasonal housing
has = bg[bg.housing_units > 0]
has.plot(ax=aB, column="seasonal_share", cmap=ListedColormap(PURPLE), norm=BoundaryNorm(S_BREAKS, len(PURPLE)), edgecolor="none", zorder=3)
aB.collections[-1].set_gid("B_block_groups_seasonal")
none = bg[bg.housing_units == 0]
handles = [Patch(facecolor=c, edgecolor=LINE, label=l) for c, l in zip(PURPLE, S_LABELS)]
if len(none):
    none.plot(ax=aB, facecolor=SURFACE, edgecolor=MUTED, hatch="////", linewidth=0, zorder=4)
    aB.collections[-1].set_gid("B_no_housing_units")
    handles.append(Patch(facecolor=SURFACE, edgecolor=MUTED, hatch="////", label="No housing units"))
basemap(aB, "B"); letter(aB, "B", x=0.06, y=0.96)
aB.legend(handles=handles, title="Seasonal homes,\nshare of housing units", loc="upper left", bbox_to_anchor=(0.0, 0.02), ncol=3,
          fontsize=8, title_fontsize=8.5, frameon=False, alignment="left", columnspacing=1.0, handlelength=1.4).set_gid("B_legend")

# ---- C: public land by class
wi.plot(ax=aC, facecolor="#f2f4f1", edgecolor="none", zorder=1); aC.collections[-1].set_gid("C_wi_fill")
trib = pad[pad.pclass == "tribal"]
trib.plot(ax=aC, facecolor="none", edgecolor=MUTED, hatch="....", linewidth=0.4, zorder=2); aC.collections[-1].set_gid("C_tribal")
for k, col in PCOL.items():
    pad[pad.pclass == k].plot(ax=aC, facecolor=col, edgecolor="none", zorder=3); aC.collections[-1].set_gid(f"C_{k}")
basemap(aC, "C"); letter(aC, "C", x=0.06, y=0.96)
aC.collections[-2].set_edgecolor(LINE)                       # county lines visible on the pale fill
aC.legend(handles=[Patch(facecolor=PCOL[k], edgecolor="none", label=PLAB[k]) for k in PCOL]
          + [Patch(facecolor="none", edgecolor=MUTED, hatch="....", label="Tribal lands")],
          title="Public land", loc="upper left", bbox_to_anchor=(0.0, 0.02), ncol=2, fontsize=8, title_fontsize=8.5, frameon=False,
          alignment="left", columnspacing=1.0, handlelength=1.4).set_gid("C_legend")

# ---- D: rate ratios
rows = [("Latitude, per degree north:\nlatitude model", "Latitude (kit-volume main model)", "lat", MUTED),
        ("Latitude, per degree north:\nwith forest cover", "Forest + woody wetland + latitude", "lat", MUTED),
        ("Forest, per 10 points of land", "Forest + woody wetland", "f10", "#54903e"),
        ("Woody wetland, per 10 points", "Forest + woody wetland", "w10", "#54903e"),
        ("Public forests, per 10 points", "+ public land by class", "pf10", TEAL),
        ("Wildlife and natural areas,\nper 10 points", "+ public land by class", "wl10", INDIGO),
        ("Parks and recreation areas,\nper 10 points", "+ public land by class", "pk10", RUST),
        ("Seasonal housing, per doubling", "+ seasonal housing", "lseas", "#806bb5"),
        ("County visitor spending,\nper doubling", "+ county visitor spending", "tour", "#806bb5"),
        ("Kits per resident, per doubling", "Forest + woody wetland", "x", INK2)]
gaps = {2, 4, 7, 9}
y, ys, D = 0.0, [], {}
for i, (lab, model, term, col) in enumerate(rows):
    y -= 1 + (0.45 if i in gaps else 0)
    ys.append(y)
    m = r[(r.model == model) & (r.term == term)].iloc[0]
    aD.hlines(y, m.lo, m.hi, color=col, lw=1.6).set_gid(f"D_ci_{i}")
    aD.scatter([m.IRR], [y], color=col, s=32, zorder=3).set_gid(f"D_point_{i}")
    D[lab.replace("\n", " ")] = {"IRR": round(m.IRR, 2), "lo": round(m.lo, 2), "hi": round(m.hi, 2), "p": float(m.p)}
aD.vlines(1, min(ys) - 0.7, max(ys) + 0.7, color=INK2, lw=0.8, ls=(0, (3, 3))).set_gid("D_reference_1")
aD.set_xscale("log"); aD.set_xlim(0.72, 1.6)
aD.xaxis.set_major_locator(FixedLocator([0.8, 1.0, 1.2, 1.4, 1.6])); aD.xaxis.set_minor_locator(NullLocator())
aD.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
aD.set_yticks(ys, [x[0] for x in rows]); aD.set_ylim(min(ys) - 0.7, max(ys) + 0.7)
aD.tick_params(axis="y", labelsize=7.8)
aD.set_xlabel("Rate ratio (95% CI)", color=INK2, fontsize=9.5)
style(aD); letter(aD, "D")
facts["D_rows"] = D

# ---- E: public land, share of land vs share of ticks
regions = [("South (below 44°N)", "South"), ("Central", "Central"), ("North (above 45.5°N)", "North")]
yy, labs, y = [], [], 0.0
for reg, short in regions:
    for k in PCOL:
        row = pl[(pl.region == reg) & (pl.pclass == k)].iloc[0]
        y -= 1
        aE.hlines(y, row.pct_land, row.pct_ticks, color=LINE, lw=3, zorder=1)
        aE.scatter(row.pct_land, y, s=46, facecolor="white", edgecolor=PCOL[k], lw=1.5, zorder=3)
        aE.scatter(row.pct_ticks, y, s=46, color=PCOL[k], zorder=3)
        yy.append(y); labs.append(f"{short}: {PLAB[k].lower()}")
    y -= 0.6
aE.set_xscale("log"); aE.set_xlim(0.4, 60)
aE.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50])); aE.xaxis.set_minor_locator(NullLocator())
aE.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
aE.set_yticks(yy, labs); aE.tick_params(axis="y", labelsize=7.8)
aE.set_ylim(min(yy) - 2.4, max(yy) + 0.7)
aE.set_xlabel("Percent (log scale)", color=INK2, fontsize=9.5)
aE.legend(handles=[Line2D([], [], marker="o", ls="", ms=6.5, mfc="white", mec=INK2, mew=1.5, label="Share of the region's land"),
                   Line2D([], [], marker="o", ls="", ms=6.5, color=INK2, label="Share of the region's ticks")],
          fontsize=8, frameon=False, loc="lower right").set_gid("E_legend")
style(aE); letter(aE, "E")
facts["E_rows"] = pl.round(2).to_dict("records")

# ---- F: regional medians under alternative denominators
series = [("obs", "Observed", dict(facecolor="white", edgecolor=INK2, lw=1.5)), ("adj", "Standardized for kit access", dict(color=RUST)),
          ("adj_half", "… and seasonal homes half occupied", dict(color="#806bb5")),
          ("adj_full", "… and seasonal homes fully occupied", dict(color="#2e1f5c"))]
yc = np.arange(len(rm))[::-1].astype(float)
aF.hlines(yc, rm[["obs", "adj", "adj_half", "adj_full"]].min(axis=1), rm[["obs", "adj", "adj_half", "adj_full"]].max(axis=1),
          color=LINE, lw=3, zorder=1).set_gid("F_connectors")
for key, lab, kw in series:
    aF.scatter(rm[key], yc, s=56, zorder=3, label=lab, **kw).set_gid(f"F_{key}")
for yv, (_, row) in zip(yc, rm.iterrows()):
    aF.text(max(row.obs, row.adj) * 1.22, yv, f"n = {int(row.sites):,}", va="center", fontsize=7.5, color=MUTED)
aF.set_xscale("log"); aF.set_xlim(0.4, 45)
aF.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20])); aF.xaxis.set_minor_locator(NullLocator())
aF.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
aF.set_yticks(yc, rm.region.str.replace(" (", "\n(", regex=False)); aF.set_ylim(-1.75, len(rm) - 0.5)
aF.set_xlabel("Median ticks per 1,000 people within 7.5 mi\n(log scale)", color=INK2, fontsize=9.5)
aF.legend(fontsize=7.8, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, -0.02), alignment="left").set_gid("F_legend")
style(aF); letter(aF, "F")
facts["F_rows"] = rm.round(2).to_dict("records")
facts["n_block_groups_mapped"] = int(len(bg)); facts["n_no_housing_units"] = int(len(none))

for ext in ("svg", "png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.08)
json.dump(facts, open(f"{OUT}_caption_facts.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(D, indent=0)[:1200]); print("block groups", len(bg), "without housing units", len(none))
