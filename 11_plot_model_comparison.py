import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patches as mpatches


REGIONS = [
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

def classify_kge(kge):
    if pd.isna(kge):
        return "No data"
    if kge < -0.41:
        return "< -0.41"
    elif -0.41 <= kge < 0.0:
        return "-0.41 - 0.00"
    elif 0.0 <= kge < 0.5:
        return "0.00 - 0.50"
    elif 0.5 <= kge < 0.75:
        return "0.50 - 0.75"
    else:
        return "≥ 0.75"


color_map = {
    "< -0.41": "red",
    "-0.41 - 0.00": "orange",
    "0.00 - 0.50": "yellow",
    "0.50 - 0.75": "lightgreen",
    "≥ 0.75": "green",
    "No data": "lightgrey",
}

def load_kge_data(regions=REGIONS, data_dir="comparison/geoglows_bc_comparison"):
    all_data = []
    for region in regions:
        path = f"{data_dir}/{region}.csv"
        df = pd.read_csv(path)
        all_data.append(df)

    kge_data = pd.concat(all_data, ignore_index=True)

    kge_data = gpd.GeoDataFrame(
        kge_data,
        geometry=gpd.points_from_xy(
            kge_data["longitude"],
            kge_data["latitude"],
        ),
        crs="EPSG:4326",
    )
    return kge_data




def plot_kge_models(
    var_list,
    titles=None,
    regions=REGIONS,
    data_dir="comparison/geoglows_bc_comparison",
    output_path="kge_models.png",
):
    # Títulos por defecto
    if titles is None:
        titles = var_list

    # Tamaño de la figura en cm -> pulgadas
    width_cm, height_cm = 25, 33
    width_in = width_cm / 2.54
    height_in = height_cm / 2.54

    base_gdf = load_kge_data(regions=regions, data_dir=data_dir)
    n = len(var_list)

    fig, axes = plt.subplots(
        n, 1,
        figsize=(width_in, height_in),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )

    if n == 1:
        axes = [axes]
    
    number_of_points = []
    median_kge = []
    p25 = []
    p75 = []

    for ax, var, title in zip(axes, var_list, titles):
        gdf = base_gdf.copy()
        gdf[var] = gdf[var]
        gdf["kge_class"] = gdf[var].apply(classify_kge)
        gdf["color"] = gdf["kge_class"].map(color_map)
        gdf = gdf.sort_values(var)

        kge_values = gdf[var]
        number_of_points.append(len(kge_values))
        kge_values = kge_values.dropna()
        median_kge.append(round(np.median(kge_values), 2))
        p25.append(round(np.percentile(kge_values, 25), 2))
        p75.append(round(np.percentile(kge_values, 75), 2))

        ax.set_extent([-180, 180, -60, 80], crs=ccrs.PlateCarree())
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS, linewidth=0.5)
        ax.add_feature(cfeature.LAND, alpha=0.1)
        ax.add_feature(cfeature.OCEAN, alpha=0.1)

        gdf.plot(
            ax=ax,
            color=gdf["color"],
            edgecolor=gdf["color"],
            markersize=5,
            linewidth=0.05,
            transform=ccrs.PlateCarree(),
        )
        ax.set_title(title, fontsize=14, loc="left")

    # Leyenda (misma para todos los paneles)
    legend_patches = [
        mpatches.Patch(color="red",        label="< -0.41"),
        mpatches.Patch(color="orange",     label="-0.41 - 0.00"),
        mpatches.Patch(color="yellow",     label="0.00 - 0.50"),
        mpatches.Patch(color="lightgreen", label="0.50 - 0.75"),
        mpatches.Patch(color="green",      label="0.75 - 1.00"),
    ]
    
    for i in range(3):
        axes[i].legend(
            handles=legend_patches,
            title="KGE",
            loc="lower left",
            frameon=True,
        )
        text = f"n: {number_of_points[i]}\nMedian KGE: {median_kge[i]}\nIQR KGE: ({p25[i]}, {p75[i]})"
        axes[i].text(-35, -55, text, fontsize=10, color='white', bbox=dict(facecolor='black', alpha=0.5), transform=ccrs.PlateCarree())

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)




var_list = ["kge_org", "kge_rbc", "kge_mdfc"]
titles = [
    "(a) Baseline model",
    "(b) Runoff bias-corrected model",
    "(c) MFDC-QM model",
]

plot_kge_models(var_list, titles=titles)
