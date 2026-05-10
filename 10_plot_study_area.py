import pandas as pd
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

var = "kge_org"

all_data = []
all_basins = []

for region in REGIONS:
    data = pd.read_csv(f"comparison/geoglows_bc_comparison/{region}.csv")
    all_data.append(data)
    gdf = gpd.read_file(f"geoglows/geopackages/{region}/basins.gpkg")
    all_basins.append(gdf)

all_data = pd.concat(all_data, ignore_index=True)
all_data = gpd.GeoDataFrame(
    all_data,
    geometry=gpd.points_from_xy(
        all_data["longitude"],  # o "lon"
        all_data["latitude"],   # o "lat"
    ),
    crs="EPSG:4326",
)

all_basins = gpd.GeoDataFrame(
    pd.concat(all_basins, ignore_index=True),
    geometry="geometry",
    crs="EPSG:4326",
)



fig, ax = plt.subplots(
    figsize=(10, 8),
    subplot_kw={"projection": ccrs.PlateCarree()},
)

ax.set_extent([-180, 180, -60, 80], crs=ccrs.PlateCarree())
ax.coastlines()
ax.add_feature(cfeature.BORDERS, linewidth=0.5)
ax.add_feature(cfeature.LAND, alpha=0.1)
ax.add_feature(cfeature.OCEAN, alpha=0.1)

all_basins.plot(
    ax=ax,
    color="lightgreen",
    edgecolor="lightgreen",
    linewidth=0.05,
    transform=ccrs.PlateCarree(),
)
all_data.plot(
    ax=ax,
    color="blue",
    edgecolor="blue",
    markersize=5,
    linewidth=0.05,
    transform=ccrs.PlateCarree(),
)

plt.tight_layout()
plt.show()