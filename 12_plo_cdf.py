import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np


# Load regions
color_map = {
    "A": "#FFB3BA",  # pastel red
    "B": "#FFDFBA",  # pastel orange
    "C": "#FFFFBA",  # pastel yellow
    "D": "#BAFFC9",  # pastel green
    "E": "#BAE1FF",  # pastel blue/green
    "F": "#E0E0E0",  # light grey
}
regions = gpd.read_file(f"geoglows/geopackages/regions13.gpkg")
regions["color"] = regions["path"].map(color_map)



region_names = [
    "north_america",
    "south_america",
    "central_america",
    "europe",
    "africa",
    "australia",
    "islands",
    "central_asia",
    "east_asia",
    "south_asia",
    "west_asia",
    "middle_east",
    "japan",
]
class_names = ["A", "B", "A", "C", "D", "F", "F", "E", "E", "E", "E", "E", "E"]
data_dir="comparison/geoglows_bc_comparison"
all_data = []

for region, class_ in zip(region_names, class_names):
    path = f"{data_dir}/{region}.csv"
    df = pd.read_csv(path)
    df["class"] = class_
    all_data.append(df)

kge_data = pd.concat(all_data, ignore_index=True)


def compute_cdf(data):
    x = np.sort(data)
    y = np.arange(1, len(x)+1) / len(x)
    return x, y


fig = plt.figure(figsize=(10, 10))
gs = gridspec.GridSpec(
    3, 3,
    height_ratios=[1, 1, 1],
    wspace=0.3,
    hspace=0.4,
)

ax_map = fig.add_subplot(gs[0, 0:2], projection=ccrs.PlateCarree())
ax_A   = fig.add_subplot(gs[0, 2])
ax_B = fig.add_subplot(gs[1, 0])
ax_C = fig.add_subplot(gs[1, 1])
ax_D = fig.add_subplot(gs[1, 2])
ax_E = fig.add_subplot(gs[2, 0])
ax_F = fig.add_subplot(gs[2, 1])
ax_G = fig.add_subplot(gs[2, 2])



# Region Map
ax_map.set_extent([-180, 180, -60, 80], crs=ccrs.PlateCarree())
ax_map.coastlines()
ax_map.add_feature(cfeature.BORDERS, linewidth=0.1)
ax_map.add_feature(cfeature.LAND, alpha=0.1)
ax_map.add_feature(cfeature.OCEAN, alpha=0.1)

regions.plot(
    ax=ax_map,
    color=regions["color"],
    edgecolor=regions["color"],
    linewidth=0.05,
    transform=ccrs.PlateCarree(),
)

ax_map.text(
    -100, 38, "A", 
    transform=ccrs.PlateCarree(),
    fontsize=14,
    fontweight="bold",
    ha="center",
    va="center"
)
ax_map.text(
    -61, -10, "B", 
    transform=ccrs.PlateCarree(),
    fontsize=14,
    fontweight="bold",
    ha="center",
    va="center"
)
ax_map.text(
    22, 48, "C", 
    transform=ccrs.PlateCarree(),
    fontsize=14,
    fontweight="bold",
    ha="center",
    va="center"
) 
ax_map.text(
    24, 4, "D", 
    transform=ccrs.PlateCarree(),
    fontsize=14,
    fontweight="bold",
    ha="center",
    va="center"
)
ax_map.text(
    86, 36, "E", 
    transform=ccrs.PlateCarree(),
    fontsize=14,
    fontweight="bold",
    ha="center",
    va="center"
)
ax_map.text(
    133, -25, "F", 
    transform=ccrs.PlateCarree(),
    fontsize=14,
    fontweight="bold",
    ha="center",
    va="center"
)


x1, y1 = compute_cdf(kge_data["kge_org"].dropna())
x2, y2 = compute_cdf(kge_data["kge_rbc"].dropna())
x3, y3 = compute_cdf(kge_data["kge_mdfc"].dropna())

ax_A.plot(x1, y1, color="royalblue",  lw=2.0, label="Baseline model")
ax_A.plot(x2, y2, color="darkorange", lw=2.0, label="Runoff bias-corrected model")
ax_A.plot(x3, y3, color="seagreen",   lw=2.0, label="MFDC-QM model")
ax_A.set_xticks(np.arange(-1, 1.01, 0.5))
ax_A.set_yticks(np.arange(0, 1.01, 0.2))
ax_A.set_xlim(-1, 1)
ax_A.set_ylim(0, 1)
ax_A.set_title("Global", fontweight="bold")
ax_A.set_xlabel("KGE")
ax_A.set_ylabel("CDF")
ax_A.axvline(x=-0.41, color="purple", lw=1, ls="--")
number_of_points = len(kge_data["class"])
text = f"n = {number_of_points}"
ax_A.text(
    0.95, 0.05, text,
    transform=ax_A.transAxes,
    fontsize=10,
    color="black",
    ha="right",
    va="bottom",
)


labels = ["A","B","C","D","E","F"]
for ax, label in zip([ax_B, ax_C, ax_D, ax_E, ax_F, ax_G], labels):
    df = kge_data[kge_data["class"] == label]
    x1, y1 = compute_cdf(df["kge_org"].dropna())
    x2, y2 = compute_cdf(df["kge_rbc"].dropna())
    x3, y3 = compute_cdf(df["kge_mdfc"].dropna())
    ax.plot(x1, y1, color="royalblue",  lw=2.0, label="Baseline model")
    ax.plot(x2, y2, color="darkorange", lw=2.0, label="Runoff bias-corrected model")
    ax.plot(x3, y3, color="seagreen",   lw=2.0, label="MFDC-QM model")
    ax.set_xticks(np.arange(-1, 1.01, 0.5))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1)
    ax.set_title(label, fontweight="bold")
    ax.set_xlabel("KGE")
    ax.set_ylabel("CDF")
    ax.axvline(x=-0.41, color="purple", lw=1, ls="--")
    number_of_points = len(df["class"])
    text = f"n = {number_of_points}"
    ax.text(
        0.95, 0.05, text,
        transform=ax.transAxes,
        fontsize=10,
        color="black",
        ha="right",
        va="bottom",
    )




legend_elements = [
    Line2D([0], [0], color="royalblue", lw=2.0, label="Baseline model"),
    Line2D([0], [0], color="darkorange", lw=2.0, label="Runoff bias-corrected model"),
    Line2D([0], [0], color="seagreen", lw=2.0, label="MFDC-QM model"),
    Line2D([0], [0], color="purple",lw=1.5, ls="--",
           label="KGE = -0.41"),
]
plt.tight_layout(rect=[0, 0.1, 1, 1])
fig.legend(
    handles=legend_elements,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.02),
    ncol=4,
    frameon=False,
)

fig.savefig("cdf.png", dpi=300, bbox_inches="tight")
plt.close(fig)
