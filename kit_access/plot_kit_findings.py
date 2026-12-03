"""Charts of the kit-access findings. Manuscript style: bare panel letters, no titles or
notes inside the figure.

A  rate ratios per doubling: kits per resident across models; site access and kits per site entered separately;
   distance to MCRI once kits per resident is in the model
B  share of 2025 ticks by fifth of Wisconsin residents ranked on kit access
C  regional median rates before and after standardizing for kit access
D  distribution areas: kits per 1,000 residents against 2025 ticks per 1,000 residents

Everything a reader needs beyond legends, axes and data labels is saved to <out_stem>_caption_facts.json.
Usage: python -I plot_kit_findings.py <kit_volume_dir> <out_stem>
"""
import json
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

matplotlib.use("Agg")
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "Arial",
                     "svg.hashsalt": "tics-kit-findings", "axes.spines.top": False, "axes.spines.right": False})
KD, OUT = sys.argv[1:3]
INK, INK2, MUTED, LINE, SURFACE = "#182019", "#425044", "#6b7a6d", "#d3dbd2", "#ffffff"
TEAL, RUST, INDIGO = "#008c7e", "#b4451c", "#3f4fa0"                      # categorical palette
rng = np.random.default_rng(20261111)

r = pd.read_csv(f"{KD}/kit_nb.csv")
e = pd.read_csv(f"{KD}/site_kit_adjusted.csv")
fifth = pd.read_csv(f"{KD}/access_fifths.csv")
area = pd.read_csv(f"{KD}/area_yield.csv")


def boot_ci(v, b=2000):
    v = np.asarray(v)
    return np.percentile(np.median(rng.choice(v, (b, len(v))), axis=1), [2.5, 97.5])


def style(ax):
    ax.set_facecolor(SURFACE)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8.5)


def letter(ax, t, x=-0.02):
    ax.text(x, 1.04, t, transform=ax.transAxes, fontsize=13, fontweight="bold", color=INK, ha="right",
            va="bottom").set_gid(f"panel_{t}")


fig = plt.figure(figsize=(13, 10))
fig.patch.set_facecolor(SURFACE)
gs = fig.add_gridspec(2, 2, left=0.19, right=0.98, top=0.95, bottom=0.08, wspace=0.40, hspace=0.36)
aA, aB, aC, aD = (fig.add_subplot(gs[i, j]) for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)])
facts = {}

# ---- A: forest plot
rows = [("Main model (2025 ticks)", "Kits per resident", "x", RUST),
        ("County fixed effects", "Kits per resident + county fixed effects", "x", RUST),
        ("Smooth spatial surface", "Kits per resident + smooth spatial surface", "x", RUST),
        ("25 or more miles from MCRI", "Kits per resident, 25+ mi from MCRI", "x", RUST),
        ("2024 ticks", "Kits per resident, 2024 ticks", "x", RUST),
        ("Site access (sites counted equally)", "Site access + kits per site", "xs", INDIGO),
        ("Kits per site", "Site access + kits per site", "xr", INDIGO),
        ("Distance to MCRI", "Kits per resident + distance to MCRI", "lm", MUTED)]
gaps = {5: 0.5, 7: 1.0}                                   # extra space before the indigo and gray groups
y, ys, A = 0.0, [], {}
for i, (lab, model, term, col) in enumerate(rows):
    y -= 1 + (0.5 if i in gaps else 0)
    ys.append(y)
    m = r[(r.model == model) & (r.term == term)].iloc[0]
    aA.hlines(y, m.lo, m.hi, color=col, lw=1.6).set_gid(f"A_ci_{i}")
    aA.scatter([m.IRR], [y], color=col, s=34, zorder=3).set_gid(f"A_point_{i}")
    A[lab] = {"IRR": round(m.IRR, 2), "lo": round(m.lo, 2), "hi": round(m.hi, 2), "p": float(m.p), "aic": round(m.aic)}
aA.vlines(1, min(ys) - 0.7, -0.35, color=INK2, lw=0.8, ls=(0, (3, 3))).set_gid("A_reference_1")   # stops below the legend
aA.set_xscale("log"); aA.set_xlim(0.78, 1.55)
aA.xaxis.set_major_locator(FixedLocator([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5])); aA.xaxis.set_minor_locator(NullLocator())
aA.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
aA.set_yticks(ys, [x[0] for x in rows])
aA.set_ylim(min(ys) - 0.7, 2.4)                           # headroom above the top row for the legend
aA.set_xlabel("Rate ratio per doubling (95% CI)", color=INK2, fontsize=9.5)
aA.legend(handles=[Line2D([], [], marker="o", ls="-", color=RUST, ms=5.5, label="Kits per resident"),
                   Line2D([], [], marker="o", ls="-", color=INDIGO, ms=5.5, label="Site access and kits per site, entered separately"),
                   Line2D([], [], marker="o", ls="-", color=MUTED, ms=5.5, label="Distance to MCRI, added to the main model")],
          fontsize=8, frameon=False, loc="upper left", alignment="left").set_gid("A_legend")
style(aA); letter(aA, "A", x=-0.02)
facts["A_rows"] = A

# ---- B: share of 2025 ticks by fifth of residents ranked on kit access
x = np.arange(len(fifth))
bars = aB.bar(x, fifth.tick_share_2025, 0.62, color=RUST)
[p.set_gid("B_bars_ticks") for p in bars]
for bar, v in zip(bars, fifth.tick_share_2025):
    aB.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, color=INK2)
aB.axhline(20, color=INK2, lw=0.8, ls=(0, (3, 3))).set_gid("B_reference_20")
aB.text(-0.42, 21.2, "20% of residents in each group", fontsize=8, color=INK2, va="bottom", ha="left")
aB.set_xticks(x, fifth.fifth)
aB.set_xlabel("Fifth of Wisconsin residents, ranked by kit access", color=INK2, fontsize=9.5)
aB.set_ylabel("Percent of 2025 ticks", color=INK2, fontsize=9.5)
aB.set_ylim(0, 80)
style(aB); letter(aB, "B", x=-0.09)
facts["B_fifths"] = fifth.round(3).to_dict("records")

# ---- C: observed vs standardized, by region
e["region"] = pd.Categorical(e.region, ["South (below 44°N)", "Central", "North (above 45.5°N)"], ordered=True)
crow = []
for reg, d in e.groupby("region", observed=True):
    lo_o, hi_o = boot_ci(d.rate_all); lo_a, hi_a = boot_ci(d.adj_rate_all)
    crow.append(dict(region=str(reg), n=len(d), obs=d.rate_all.median(), obs_lo=lo_o, obs_hi=hi_o,
                     adj=d.adj_rate_all.median(), adj_lo=lo_a, adj_hi=hi_a))
c = pd.DataFrame(crow)
yc = np.arange(len(c))[::-1]
aC.hlines(yc, c.adj, c.obs, color=LINE, lw=3, zorder=1).set_gid("C_connectors")
aC.hlines(yc + 0.1, c.obs_lo, c.obs_hi, color=INK2, lw=1).set_gid("C_ci_observed")
aC.hlines(yc - 0.1, c.adj_lo, c.adj_hi, color=RUST, lw=1).set_gid("C_ci_adjusted")
aC.scatter(c.obs, yc + 0.1, s=60, facecolor="white", edgecolor=INK2, lw=1.5, zorder=3, label="Observed").set_gid("C_obs")
aC.scatter(c.adj, yc - 0.1, s=60, color=RUST, zorder=3, label="Standardized for kit access").set_gid("C_adj")
for yy, (_, row) in zip(yc, c.iterrows()):
    aC.text(max(row.obs_hi, row.adj_hi) * 1.12, yy, f"n = {row.n:,}", va="center", fontsize=7.5, color=MUTED)
aC.set_xscale("log"); aC.set_xlim(0.4, 40)
aC.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20])); aC.xaxis.set_minor_locator(NullLocator())
aC.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
aC.set_yticks(yc, c.region.str.replace(" (", "\n(", regex=False)); aC.set_ylim(-0.6, len(c) - 0.4)
aC.set_xlabel("Median ticks per 1,000 residents within 7.5 mi (log scale)", color=INK2, fontsize=9.5)
aC.legend(fontsize=8.5, frameon=False, loc="lower right").set_gid("C_legend")
style(aC); letter(aC, "C", x=-0.02)
facts["C_regions"] = c.round(2).to_dict("records")

# ---- D: distribution areas, kits per 1,000 residents vs 2025 ticks per 1,000 residents
SHORT = {"Governor Thompson State Park": "Gov. Thompson SP", "1000 Islands Environmental Center": "1000 Islands EC",
         "Aldo Leopold Nature Center": "Aldo Leopold NC", "Riveredge Nature Center": "Riveredge NC",
         "North Lakeland Discovery Center": "North Lakeland DC", "Eau Claire–Chippewa Falls": "Eau Claire–Chippewa",
         "Wausau–Mosinee–Mead": "Wausau–Mead", "Wisconsin Rapids": "Wis. Rapids"}
# label offsets in points (dx, dy, ha); default is to the right of the point
OFF = {"Marshfield": (-6, 0, "right"), "North Lakeland Discovery Center": (-6, 0, "right"),
       "Dickinson": (0, -10, "center"), "Park Falls": (-6, 0, "right"), "Phillips": (-6, 3, "right"),
       "Eagle River": (-7, 0, "right"), "Wisconsin Rapids": (7, 1, "left"), "Cornell": (6, -3, "left"),
       "Merrill": (6, 2, "left"), "Ladysmith": (-5, -8, "right"), "Wittenberg": (-6, 3, "right"),
       "Stevens Point": (-6, 0, "right"), "Colby/Abbotsford": (6, -3, "left"), "Hayward": (-6, 0, "right")}
multi = area.sites > 1
aD.scatter(area.kits_per_1000_residents[~multi], area.ticks_per_1000_residents[~multi], s=30, color=TEAL, zorder=3,
           label="One kit site").set_gid("D_points_single")
aD.scatter(area.kits_per_1000_residents[multi], area.ticks_per_1000_residents[multi], s=42, facecolor="white",
           edgecolor=TEAL, lw=1.6, zorder=3, label="Two to five kit sites").set_gid("D_points_multi")
for _, a in area.iterrows():
    dx, dy, ha = OFF.get(a.area, (6, 0, "left"))
    aD.annotate(SHORT.get(a.area, a.area), (a.kits_per_1000_residents, a.ticks_per_1000_residents), xytext=(dx, dy),
                textcoords="offset points", fontsize=6.8, color=INK2, ha=ha, va="center")
aD.set_xscale("log"); aD.set_yscale("log"); aD.set_xlim(0.12, 60); aD.set_ylim(0.05, 30)
for ax_, ticks in ((aD.xaxis, [0.2, 0.5, 1, 2, 5, 10, 20, 50]), (aD.yaxis, [0.1, 0.2, 0.5, 1, 2, 5, 10, 20])):
    ax_.set_major_locator(FixedLocator(ticks)); ax_.set_minor_locator(NullLocator())
    ax_.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
aD.set_xlabel("Kits distributed per 1,000 residents within 15 mi, 2025 (log scale)", color=INK2, fontsize=9.5)
aD.set_ylabel("Ticks picked up per 1,000 residents\nwithin 15 mi, 2025 (log scale)", color=INK2, fontsize=9.5)
aD.legend(title="Distribution area", fontsize=8, title_fontsize=8.5, frameon=False, loc="lower right",
          alignment="left").set_gid("D_legend")
style(aD); letter(aD, "D", x=-0.09)
facts["D_areas"] = area.drop(columns="site_list").round(2).to_dict("records")

for ext in ("svg", "png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.08)
json.dump(facts, open(f"{OUT}_caption_facts.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(facts["A_rows"], indent=0)); print(c.round(2))
