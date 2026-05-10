"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Compute GEOGLOWS performance metrics and map KGE classes globally.

This script:
1) Loops over target regions and opens original/API GEOGLows Qout
   datasets.
2) For each COMID, aligns time series and computes NSE, KGE (2009),
   KGE (2012), RMSE and PBIAS using HydroStats and a custom function.
3) Saves one CSV per region with all metrics.
4) Reads basin GeoPackages, joins metrics by COMID, and builds a
   global GeoDataFrame.
5) Classifies KGE (2009) into categorical classes and maps them on a
   global map using Cartopy and GeoPandas.

Notes:
- COMID field name in GeoPackages differs for Africa and Central
  America, so a switch is used.
- CRS is forced to EPSG:4326 before plotting for consistent maps.
- Legend is ordered from lower KGE (worse) to higher KGE (better).

Author: Juseth E. Chancay
Date: 2025-11-22
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

import numpy as np
import xarray as xr
import pandas as pd
import hydrostats as hs
import geopandas as gpd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patches as mpatches


# Regions (projects) to process. Comment or uncomment as needed.
PROJECTS = [
    #"north_america",
    #"south_america",
    #"central_america",
    #"europe",
    #"africa",
    #"australia",
    #"islands",
    #"central_asia",
    #"east_asia",
    #"south_asia",
    #"west_asia",
    #"middle_east",
    #"japan",
]

# Color map used to represent KGE classes in the final map.
COLOR_MAP = {
    "< -0.41": "red",
    "-0.41 - 0.00": "orange",
    "0.00 - 0.50": "yellow",
    "0.50 - 0.75": "lightgreen",
    "≥ 0.75": "green",
    "No data": "lightgrey",
}

# Selected metric
METRIC = "KGE (2012)"



def pbias(sim, obs) -> float:
    """
    Compute percent bias (PBIAS) between simulated and observed series.

    Parameters
    ----------
     - sim (array-like): Simulated values.
     - obs (array-like): Observed values.

    Returns
    -------
     - float: Percent bias in percent (%).
    """
    sim = np.asarray(sim, dtype=float)
    obs = np.asarray(obs, dtype=float)
    mask = np.isfinite(sim) & np.isfinite(obs)
    sim = sim[mask]
    obs = obs[mask]
    return 100.0 * np.sum(obs - sim) / np.sum(obs)



def join_metrics(region:str) -> gpd.GeoDataFrame:
    """
    Join basin geometries with metrics for a given region.

    This function:
    1) Reads the GeoPackage of basins for the region.
    2) Reads the CSV of precomputed metrics for that region.
    3) Joins them by COMID (or DrainLnID) and returns a GeoDataFrame
       with COMID, KGE (2009) and geometry in EPSG:4326.

    Parameters
    ----------
     - region (str): Region name (must match folder and CSV names).

    Returns
    -------
     - geopandas.GeoDataFrame: GeoDataFrame with COMID, KGE and geometry.
    """
    gpkg_path = f"geoglows/geopackages/{region}/basins.gpkg"
    metrics_path = f"comparison/geoglows_run_comparison/{region}.csv"

    # Read basins and metrics.
    gdf = gpd.read_file(gpkg_path)
    df_metrics = pd.read_csv(metrics_path)

    # Africa and Central America use DrainLnID instead of COMID.
    basin_idx = (
        "DrainLnID" if region in ("africa", "central_america") else "COMID"
    )
    metric_idx = "COMID"

    # Ensure join columns are integers.
    gdf[basin_idx] = gdf[basin_idx].astype(int)
    df_metrics[metric_idx] = df_metrics[metric_idx].astype(int)

    # Join and keep only COMID, KGE (2009) and geometry.
    gdf_join = gdf.merge(
        df_metrics,
        left_on=basin_idx,
        right_on=metric_idx,
        how="left",
    )[["COMID", METRIC, "geometry"]]

    # Sort by COMID for deterministic ordering.
    gdf_join = gdf_join.sort_values("COMID").reset_index(drop=True)

    # Ensure WGS84 CRS (EPSG:4326).
    if gdf_join.crs is None:
        gdf_join.set_crs(epsg=4326, inplace=True)
    else:
        gdf_join = gdf_join.to_crs(epsg=4326)

    return gdf_join



def classify_kge(kge:float) -> str:
    """
    Classify KGE value into qualitative performance classes.

    Parameters
    ----------
     - kge (float): KGE value.

    Returns
    -------
     - str: Class label describing KGE performance.
    """
    if pd.isna(kge):
        return "No data"
    if kge < -0.41:
        return "< -0.41"
    if -0.41 <= kge < 0.0:
        return "-0.41 - 0.00"
    if 0.0 <= kge < 0.5:
        return "0.00 - 0.50"
    if 0.5 <= kge < 0.75:
        return "0.50 - 0.75"
    return "≥ 0.75"




# ---------------------------------------------------------------------------
# 1) Compute metrics for each region and save them to CSV.
# ---------------------------------------------------------------------------

for project in PROJECTS:
    # Open original and API GEOGLOWS simulations for the region.
    go = xr.open_dataset(
        f"geoglows/version1_original/{project}/Qout.nc"
    )
    ga = xr.open_dataset(
        f"geoglows/version1_api/{project}/Qout.nc"
    )

    out_list = []
    error_comids = []

    # Loop over all COMIDs (rivid) in the original dataset.
    for comid in go.rivid.values:
        print(comid)
        try:
            # Select time series for this COMID from both simulations.
            qgo = go["Qout"].sel(rivid=comid)
            # Shift original series by one day to match API timing.
            qgo = qgo.assign_coords(time=qgo.time + np.timedelta64(1, "D"))
            qga = ga["Qout"].sel(rivid=comid)

            # Align time indexes (inner join on common timestamps).
            qgo, qga = xr.align(qgo, qga, join="inner")

            # Build a DataFrame and drop missing values.
            df = pd.DataFrame(
                {
                    "ga": qga.to_series(),  # reference (API)
                    "go": qgo.to_series(),  # model (original)
                }
            ).dropna()

            # Metrics to compute with HydroStats.
            metrics_list = [
                "NSE",
                "KGE (2009)",
                "KGE (2012)",
                "RMSE",
            ]

            # HydroStats returns a short table with these metrics.
            metrics = hs.make_table(
                merged_dataframe=df,
                metrics=metrics_list,
            )

            # Compute PBIAS with original as sim and API as obs.
            metrics["PBIAS"] = pbias(
                df["go"].values,
                df["ga"].values,
            )
            # Store COMID as integer.
            metrics["COMID"] = int(comid)

            out_list.append(metrics)
        except Exception as exc:
            # Store COMIDs that failed for later inspection.
            print(f"Error for COMID {comid}: {exc}")
            error_comids.append(int(comid))

    # Concatenate metrics for all COMIDs and save to CSV.
    out = pd.concat(out_list, ignore_index=True)
    out.to_csv(
        f"comparison/geoglows_run_comparison/{project}.csv",
        index=False,
    )

    print("COMIDs with errors:", error_comids)



# ---------------------------------------------------------------------------
# 2) Join metrics with geometry for all regions.
# ---------------------------------------------------------------------------

north_america = join_metrics("north_america")
central_america = join_metrics("central_america")
south_america = join_metrics("south_america")
africa = join_metrics("africa")
australia = join_metrics("australia")
europe = join_metrics("europe")
islands = join_metrics("islands")
japan = join_metrics("japan")
central_asia = join_metrics("central_asia")
east_asia = join_metrics("east_asia")
west_asia = join_metrics("west_asia")
south_asia = join_metrics("south_asia")
middle_east = join_metrics("middle_east")


# Combine all regions into a single global GeoDataFrame.
all_basins = gpd.GeoDataFrame(
    pd.concat(
        [
            north_america,
            central_america,
            south_america,
            africa,
            australia,
            europe,
            islands,
            japan,
            central_asia,
            east_asia,
            west_asia,
            south_asia,
            middle_east
        ],
        ignore_index=True,
    ),
    geometry="geometry",
    crs=north_america.crs,
)



# ---------------------------------------------------------------------------
# 3) Classify KGE and assign colors.
# ---------------------------------------------------------------------------

all_basins["kge_class"] = all_basins[METRIC].apply(classify_kge)
all_basins["color"] = all_basins["kge_class"].map(COLOR_MAP)



# ---------------------------------------------------------------------------
# 4) Plot KGE map with Cartopy.
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(10, 8),
    subplot_kw={"projection": ccrs.PlateCarree()},
)

# Set global extent.
ax.set_extent(
    [-180, 180, -60, 80],
    crs=ccrs.PlateCarree(),
)

# Basic background features.
ax.coastlines()
ax.add_feature(cfeature.BORDERS, linewidth=0.5)
ax.add_feature(cfeature.LAND, alpha=0.1)
ax.add_feature(cfeature.OCEAN, alpha=0.1)

# Plot basins using the color assigned to each KGE class.
all_basins.plot(
    ax=ax,
    color=all_basins["color"],
    edgecolor=all_basins["color"],
    linewidth=0.05,
    transform=ccrs.PlateCarree(),
)

# Build legend patches ordered from worst to best KGE.
legend_patches = [
    mpatches.Patch(color="red", label="< -0.41"),
    mpatches.Patch(color="orange", label="-0.41 - 0.00"),
    mpatches.Patch(color="yellow", label="0.00 - 0.50"),
    mpatches.Patch(color="lightgreen", label="0.50 - 0.75"),
    mpatches.Patch(color="green", label="0.75 - 1.00"),
]

ax.legend(
    handles=legend_patches,
    title=METRIC,
    loc="lower left",
)

plt.tight_layout()
plt.show()
