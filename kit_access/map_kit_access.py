"""Kit-access map: TICS buffer rates before and after standardizing for kit access, with the 36 kit
sites drawn as symbols sized by the number of kits each handed out in 2025.

Panel A = observed rate (ticks per 1,000 residents within 7.5 mi, 2024-2025); panel B = the same rate divided by each
collection site's kit-access factor from the block-group model (kits per resident, kit_volume_models.py), i.e. the rate
expected at typical access to kits. 10-km hexagon medians; collection sites themselves are never drawn.

Manuscript style: bare panel letters, no title, subtitle or notes inside the figure (all of that is in the caption).
Usage: python -I map_kit_access.py <with_population.xlsx> <kit_volume_dir> <cb_state.shp> <cb_county.shp> <out_stem>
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
from shapely.geometry import Polygon, box

matplotlib.use("Agg")
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "Arial", "svg.hashsalt": "tics-kit-map"})
XLSX, KD, STATES, COUNTIES, OUT = sys.argv[1:6]
CRS = 3071
HEX_KM = 10
BREAKS = [0, 1, 5, 10, 25, 50, np.inf]
LABELS = ["< 1", "1–5", "5–10", "10–25", "25–50", "50+"]
RAMP = ["#f0e6d2", "#e8c894", "#dcaa61", "#c9873b", "#aa5f20", "#7d3311"]   # sequential ramp, 6 steps
SLATE = "#a2b4c8"
INK, INK2, MUTED, LINE, SURFACE, PAPER = "#182019", "#425044", "#6b7a6d", "#d3dbd2", "#fbfcfa", "#f2f4f1"
STYLE = {"Marshfield Clinic": ("s", "#3f4fa0"), "Park": ("^", "#008c7e"), "Community box": ("D", INK2)}   # categorical palette
MCRI = (-90.1718, 44.6688)
WINDOW = (-93.0, 42.4, -86.7, 47.15)
size = lambda kits: 14 + 0.30 * np.asarray(kits, dtype=float)          # marker area (pt^2), proportional to kits

main = pd.read_excel(XLSX, sheet_name=0)
xy = main.dropna(subset=["loc_id"]).drop_duplicates("loc_id").set_index("loc_id")[["geocode_X", "geocode_Y"]]
s = pd.read_csv(f"{KD}/site_kit_adjusted.csv").drop(columns="geocode_Y").set_index("loc_id").join(xy).dropna(subset=["geocode_X"])
pts = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s.geocode_X, s.geocode_Y), crs=4269).to_crs(CRS)
allsites = main[main.block_state == "WI"].drop_duplicates("loc_id").dropna(subset=["geocode_X"])
allpts = gpd.GeoDataFrame(allsites, geometry=gpd.points_from_xy(allsites.geocode_X, allsites.geocode_Y), crs=4269).to_crs(CRS)
sites = pd.read_csv(f"{KD}/kit_sites_2025.csv").sort_values("kits", ascending=False)
sites = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.lon, sites.lat), crs=4269).to_crs(CRS)
win = gpd.GeoSeries([box(*WINDOW)], crs=4269).to_crs(CRS).iloc[0]

w = HEX_KM * 1000
rr = w / np.sqrt(3)
minx, miny, maxx, maxy = win.bounds
ang = np.radians(np.arange(6) * 60 + 30)
hexes = [Polygon(np.c_[cx + rr * np.cos(ang), cy + rr * np.sin(ang)])
         for j, cy in enumerate(np.arange(miny, maxy + 1.5 * rr, 1.5 * rr))
         for cx in np.arange(minx, maxx + w, w) + (w / 2 if j % 2 else 0)]
grid = gpd.GeoDataFrame(geometry=hexes, crs=CRS)
grid["hid"] = np.arange(len(grid))
j = gpd.sjoin(pts, grid, predicate="within")
grid = grid.join(j.groupby("hid")[["rate_all", "adj_rate_all"]].median(), on="hid")
any_sub = gpd.sjoin(allpts, grid[["hid", "geometry"]], predicate="within").hid.unique()
insuff = grid[grid.hid.isin(any_sub) & grid.adj_rate_all.isna()]     # submissions, but every buffer < 1,000 residents
val = grid.dropna(subset=["adj_rate_all"])

st = gpd.read_file(STATES).to_crs(CRS)
st = st[st.intersects(win)]
wi = st[st.STUSPS == "WI"]
cty = gpd.read_file(COUNTIES).to_crs(CRS)
cty = cty[cty.STUSPS == "WI"]
mcri = gpd.GeoSeries(gpd.points_from_xy([MCRI[0]], [MCRI[1]]), crs=4269).to_crs(CRS)
cmap, norm = ListedColormap(RAMP), BoundaryNorm(BREAKS[:-1] + [1e9], len(RAMP))


def panel(ax, col, letter, tag):
    ax.set_facecolor(SURFACE)
    st.plot(ax=ax, color=PAPER, edgecolor=LINE, linewidth=0.6, zorder=1); ax.collections[-1].set_gid(f"{tag}_states")
    wi.plot(ax=ax, facecolor=SURFACE, edgecolor="none", zorder=2); ax.collections[-1].set_gid(f"{tag}_wi_fill")
    wi.plot(ax=ax, facecolor="none", edgecolor=SLATE, hatch="////", linewidth=0, zorder=2)
    ax.collections[-1].set_gid(f"{tag}_no_submissions_hatch")
    insuff.plot(ax=ax, color=SLATE, edgecolor="white", linewidth=0.2, zorder=3)
    ax.collections[-1].set_gid(f"{tag}_hexes_too_few_residents")
    val.plot(ax=ax, column=col, cmap=cmap, norm=norm, edgecolor="white", linewidth=0.2, zorder=4)
    ax.collections[-1].set_gid(f"{tag}_hexes_rate")
    cty.boundary.plot(ax=ax, color="white", linewidth=0.35, zorder=5); ax.collections[-1].set_gid(f"{tag}_counties")
    wi.boundary.plot(ax=ax, color=INK2, linewidth=0.8, zorder=6); ax.collections[-1].set_gid(f"{tag}_wi_outline")
    for typ, (mk, colr) in STYLE.items():                      # hollow symbols, white halo, area proportional to kits
        c = sites[sites["type"] == typ]
        ax.scatter(c.geometry.x, c.geometry.y, marker=mk, s=size(c.kits), facecolor="none", edgecolor="white", lw=2.8,
                   zorder=7).set_gid(f"{tag}_{typ.replace(' ', '_')}_halo")
        ax.scatter(c.geometry.x, c.geometry.y, marker=mk, s=size(c.kits), facecolor="none", edgecolor=colr, lw=1.3,
                   zorder=8).set_gid(f"{tag}_{typ.replace(' ', '_')}_sites")
    ax.scatter(mcri.x, mcri.y, marker="*", s=70, color=INK, edgecolor="white", lw=0.5, zorder=9).set_gid(f"{tag}_MCRI")
    ax.set_xlim(minx, maxx); ax.set_ylim(miny, maxy); ax.set_axis_off(); ax.set_aspect("equal")
    ax.set_title(letter, loc="left", fontsize=13, color=INK, fontweight="bold")


fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7.6))
fig.patch.set_facecolor(SURFACE)
panel(a1, "rate_all", "A", "A")
panel(a2, "adj_rate_all", "B", "B")
LEGEND_TITLE = "Ticks per 1,000 residents"
handles = [Patch(facecolor=c, edgecolor=LINE, label=l) for c, l in zip(RAMP, LABELS)]
handles += [Patch(facecolor=SLATE, edgecolor="white", label="Submissions, but < 1,000 residents in buffer"),
            Patch(facecolor=SURFACE, edgecolor=SLATE, hatch="////", label="No submissions (not 'no ticks')")]
leg1 = a1.legend(handles=handles, title=LEGEND_TITLE, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=4, fontsize=8,
                 title_fontsize=8.5, frameon=False, alignment="left", columnspacing=1.2, handlelength=1.6)
n_type = sites["type"].value_counts()
type_handles = [Line2D([], [], marker=mk, ls="", ms=7, mfc="none", mec=colr, mew=1.3, label=f"{typ} ({n_type[typ]})")
                for typ, (mk, colr) in STYLE.items()]
type_handles.append(Line2D([], [], marker="*", ls="", ms=9, color=INK, mec="white", label="MCRI (Marshfield)"))
leg2 = a2.legend(handles=type_handles, title="2025 kit sites", loc="upper left", bbox_to_anchor=(0, -0.01), ncol=2,
                 fontsize=8, title_fontsize=8.5, frameon=False, alignment="left", columnspacing=1.2)
a2.add_artist(leg2)
SIZE_KEY = [25, 100, 500, 1000]
size_handles = [Line2D([], [], marker="o", ls="", ms=np.sqrt(size(k)), mfc="none", mec=MUTED, mew=1.1, label=f"{k:,}")
                for k in SIZE_KEY]
leg3 = a2.legend(handles=size_handles, title="Kits distributed", loc="upper left", bbox_to_anchor=(0.50, -0.01), ncol=4,
                 fontsize=8, title_fontsize=8.5, frameon=False, alignment="left", columnspacing=1.6, handletextpad=0.9,
                 labelspacing=1.2, borderpad=0.9)
leg1.set_gid("legend_rate"); leg2.set_gid("legend_site_types"); leg3.set_gid("legend_site_sizes")
plt.subplots_adjust(left=0.005, right=0.995, top=0.96, bottom=0.14, wspace=0.03)
for ext in ("svg", "png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.08,
                bbox_extra_artists=[leg1, leg2, leg3])
json.dump({"panel_a": "A", "panel_b": "B", "legend_rate_title": LEGEND_TITLE,
           "legend_rate": [t.get_text() for t in leg1.get_texts()],
           "legend_site_types_title": "2025 kit sites", "legend_site_types": [t.get_text() for t in leg2.get_texts()],
           "legend_site_sizes_title": "Kits distributed", "legend_site_sizes": [t.get_text() for t in leg3.get_texts()],
           "n_collection_sites": int(len(pts)), "hexes_with_rate": int(len(val)), "hexes_too_few_residents": int(len(insuff))},
          open(f"{OUT}_text.json", "w"), ensure_ascii=False, indent=1)
print(f"collection sites {len(pts):,}; hexes with value {len(val)}, too few residents {len(insuff)}")
