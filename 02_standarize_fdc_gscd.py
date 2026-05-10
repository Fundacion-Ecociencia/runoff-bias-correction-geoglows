"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Convert observed streamflow percentiles in a NetCDF file to a standardized
structure for Flow Duration Curve (FDC) analysis.

This script:
1) Reads specific quantile variables (e.g., Q99, Q95, etc.) from an
   observed dataset, stacks them along a new 'percentile' dimension, and
2) Exports a new NetCDF file with a unified structure for comparison with 
   simulated FDC datasets.

Author: Juseth E. Chancay
Date: 2025-08-06
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

import xarray as xr
import numpy as np

# Mapping between percentile values and variable names in observed NetCDF
percentiles = [0.01, 0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95, 0.99]
var_names = ['Q1', 'Q5', 'Q10', 'Q20', 'Q50', 'Q80', 'Q90', 'Q95', 'Q99']


# Open the observed NetCDF file (update path as needed)
ds_obs = xr.open_dataset('data/gscd/GSCD_v2.0.nc')


# Extract latitude and longitude coordinates from the observed dataset
lat_obs = ds_obs['latitude']
lon_obs = ds_obs['longitude']


# Create an empty array for the FDC variable
#    Shape: (percentile, latitude, longitude)
flow_duration_obs = np.empty(
    (len(percentiles), len(lat_obs), len(lon_obs)), dtype=np.float32
)


# Fill the array with data for each percentile from the given variable
for i, var in enumerate(var_names):
    data = ds_obs[var].values / 1000 # From mm/day to m/day
    # Transpose if dimensions are (longitude, latitude)
    if ds_obs[var].dims == ('longitude', 'latitude'):
        data = data.T
    flow_duration_obs[i, :, :] = data
flow_duration_obs = np.sort(flow_duration_obs, axis=0)


# Create a new xarray.Dataset with unified structure and metadata
ds_out = xr.Dataset(
    {
        'flow_duration': (
            ['percentile', 'latitude', 'longitude'], flow_duration_obs
        )
    },
    coords={
        'percentile': percentiles,
        'latitude': lat_obs,
        'longitude': lon_obs
    },
    attrs={
        'title': 'Flow Duration Curve',
        'Conventions': 'CF-1.6'
    }
)
ds_out.flow_duration.attrs["units"] = "m"


# Save the new dataset to NetCDF
output_path = 'data/fdc/gscd.nc'
ds_out.to_netcdf(output_path)
print(f"Standardized FDC NetCDF file saved at: {output_path}")
