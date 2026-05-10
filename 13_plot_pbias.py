import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np
import xarray as xr
import matplotlib.colors as mcolors

FDC_SIM_ZARR = "gridded_data/fdc/fdc_era5.zarr"
FDC_OBS_ZARR = "gridded_data/fdc/fdc_gscd.zarr"

# -------------------------------
# Read data
# -------------------------------
fdc_sim = xr.open_zarr(FDC_SIM_ZARR, consolidated=False)
fdc_obs = xr.open_zarr(FDC_OBS_ZARR, consolidated=False)
p = np.linspace(0.01, 0.99, 99)
fdc_obs = fdc_obs.rename({"flow_distribution": "flow_duration"})
fdc_obs = fdc_obs.assign_coords(percentile_new=("percentile_new", p))
fdc_obs = fdc_obs.rename({"percentile_new": "percentile"})


# -------------------------------
# Compute PBIAS
# -------------------------------
sim = fdc_sim["flow_duration"]       # (percentile, latitude, longitude)
obs = fdc_obs["flow_duration"]       # (latitude, longitude, percentile)
sim = sim.transpose("latitude", "longitude", "percentile")
sim, obs = xr.align(sim, obs, join="inner")
sim = sim.where(obs.notnull())
sim_sum = sim.sum(dim="percentile")
obs_sum = obs.sum(dim="percentile")
pbias_data = 100.0 * (sim_sum - obs_sum) / obs_sum



# -------------------------------
# Format data
# -------------------------------
p = 0.5
fdc_sim_50 = fdc_sim.sel(percentile=p, method="nearest")
fdc_obs_50 = fdc_obs.sel(percentile=p, method="nearest")
sim_data = fdc_sim_50["flow_duration"].where(fdc_obs_50["flow_duration"].notnull())
obs_data = fdc_obs_50["flow_duration"]



# -------------------------------
# Plot data
# -------------------------------
width_cm, height_cm = 30, 33
width_in = width_cm / 2.54
height_in = height_cm / 2.54
fig, axes = plt.subplots(
    3, 1,
    figsize=(width_in, height_in),
    subplot_kw={"projection": ccrs.PlateCarree()}
)


# Color ramp and normalization 1
cmap = mcolors.LinearSegmentedColormap.from_list(
    "blue_red",
    ["#2b83ba", "#abdda4", "#ffffbf", "#fdae61", "#d7191c"]
)
cmap = cmap.copy()
cmap.set_bad(alpha=0)
norm = mcolors.Normalize(vmin=0, vmax=5, clip=True)

# Color ramp and normalization 1
cmap2 = mcolors.LinearSegmentedColormap.from_list(
    "blue_red",
    ["#2b83ba", "#abdda4", "#ffffff", "#fdae61", "#d7191c"]
)
cmap2 = cmap2.copy()
cmap2.set_bad(alpha=0)
norm2 = mcolors.Normalize(vmin=-150, vmax=150, clip=True)

# ERA5 Runoff data
mesh = axes[0].pcolormesh(
    fdc_sim_50["longitude"],
    fdc_sim_50["latitude"],
    sim_data * 1000,
    transform=ccrs.PlateCarree(),
    cmap=cmap,
    norm=norm
)
axes[0].set_extent([-180, 180, -60, 80], crs=ccrs.PlateCarree())
axes[0].coastlines()
axes[0].add_feature(cfeature.BORDERS, linewidth=0.5)
axes[0].add_feature(cfeature.LAND, alpha=0.1)
axes[0].add_feature(cfeature.OCEAN, alpha=0.1)
cb = plt.colorbar(mesh, ax=axes[0], shrink=0.8, pad=0.05)
cb.set_label("Runoff (mm/day)")
axes[0].set_title("(a) ERA5 Runoff Data (Mean)", fontsize=14, loc="left")


# Corrected runoff data 
mesh = axes[1].pcolormesh(
    fdc_obs_50["longitude"],
    fdc_obs_50["latitude"],
    obs_data * 1000,
    transform=ccrs.PlateCarree(),
    cmap=cmap,
    norm=norm
)
axes[1].set_extent([-180, 180, -60, 80], crs=ccrs.PlateCarree())
axes[1].coastlines()
axes[1].add_feature(cfeature.BORDERS, linewidth=0.5)
axes[1].add_feature(cfeature.LAND, alpha=0.1)
axes[1].add_feature(cfeature.OCEAN, alpha=0.1)
cb = plt.colorbar(mesh, ax=axes[1], shrink=0.8, pad=0.05)
cb.set_label("Runoff (mm/day)")
axes[1].set_title("(b) Bias corrected Runoff Data (Mean)", fontsize=14, loc="left")


# Pbias
mesh = axes[2].pcolormesh(
    fdc_obs_50["longitude"],
    fdc_obs_50["latitude"],
    pbias_data, #Este es el raster a exportar
    transform=ccrs.PlateCarree(),
    cmap=cmap2,
    norm=norm2
)
axes[2].set_extent([-180, 180, -60, 80], crs=ccrs.PlateCarree())
axes[2].coastlines()
axes[2].add_feature(cfeature.BORDERS, linewidth=0.5)
axes[2].add_feature(cfeature.LAND, alpha=0.1)
axes[2].add_feature(cfeature.OCEAN, alpha=0.1)
cb = plt.colorbar(mesh, ax=axes[2], shrink=0.8, pad=0.05)
cb.set_label("PBIAS (%)")
axes[2].set_title("(c) Comparison runoff data (Percent BIAS)", fontsize=14, loc="left")

plt.tight_layout()
fig.savefig(f"plot_p_{p*100}.png", dpi=300, bbox_inches="tight")
plt.close(fig)
#plt.show()







# -------------------------------
# Area by PBIAS class (km2)
# -------------------------------
R_km = 6371.0088  # mean Earth radius in km

lat = pbias_data["latitude"].values
lon = pbias_data["longitude"].values

# Grid spacing in radians (works for regular/near-regular lat/lon grids)
dlat = np.deg2rad(np.abs(np.gradient(lat)))
dlon = np.deg2rad(np.abs(np.gradient(lon)))
lat_rad = np.deg2rad(lat)

# Cell area (km2): R^2 * dlat * dlon * cos(lat)
cell_area = (R_km**2) * dlat[:, None] * dlon[None, :] * np.cos(lat_rad)[:, None]

cell_area = xr.DataArray(
    cell_area,
    coords={"latitude": pbias_data["latitude"], "longitude": pbias_data["longitude"]},
    dims=("latitude", "longitude"),
)

valid = pbias_data.notnull()

area_1 = float(cell_area.where(
    (pbias_data >= -50) & (pbias_data <= 50) & valid
).sum())

area_2 = float(cell_area.where((pbias_data > 50) & valid).sum())
area_3 = float(cell_area.where((pbias_data < -50) & valid).sum())

total = float(cell_area.where(valid).sum())

df_pbias_area = pd.DataFrame({
    "class": ["-50% ≤ PBIAS ≤ 50%", "PBIAS > 50%", "PBIAS < -50%", "TOTAL"],
    "area_km2": [area_1, area_2, area_3, total],
})
df_pbias_area["area_Mkm2"] = df_pbias_area["area_km2"] / 1e6
df_pbias_area["share_pct"] = 100.0 * df_pbias_area["area_km2"] / total

print(df_pbias_area)
