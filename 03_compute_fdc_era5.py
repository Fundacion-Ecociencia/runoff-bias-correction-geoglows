"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Compute the Flow Duration Curve (FDC) from daily ERA5 runoff NetCDF files.

This script:
1) Reads a time series of daily runoff files and stacks them along time.
2) Converts units from m/day to mm/day for easier hydrologic interpretation.
3) Computes FDC values at specified percentiles over the full time period.
4) Saves the result as a compressed NetCDF with CF-compliant metadata.

Notes:
- Input: daily ERA5 runoff on a regular lat/lon grid (one file per day).
- Output: an FDC dataset with dimensions (percentile, latitude, longitude).
- Units: 1 m/day = 1000 mm/day (simple scalar conversion).
- Ensure the input directory and output path exist before running.

Author: Juseth E. Chancay
Date: 2025-08-06
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

import os
import glob
import xarray as xr
import pandas as pd
import numpy as np


def open_nc(fp, time):
    """
    Open a single NetCDF file and expand its dimensions to include time.

    Parameters
    ----------
     - fp (str): Path to the NetCDF file.
     - time (datetime): Timestamp to assign to this data slice.

    Returns
    -------
     - xarray.DataArray: The 'ro' variable with an added time dimension.
    """
    ds = xr.open_dataset(fp, chunks={"lat": 256, "lon": 256})
    da = ds["ro"].expand_dims({"time": [time]})
    return da




# Define the directory containing the daily NetCDF files
data_dir = "data/era5"
pattern = os.path.join(data_dir, "*.nc")
file_list = sorted(glob.glob(pattern))
print(f"Total files found: {len(file_list)}")


# Generate a corresponding time index based on file count and start date
start_date = "1979-01-01"
n_times = len(file_list)
times = pd.date_range(start=start_date, periods=n_times, freq="D")


# Load all NetCDF files as DataArrays, each with an associated time
da_list = [open_nc(fp, t) for fp, t in zip(file_list, times)]
print("List of DataArrays created...")


# Concatenate along the 'time' dimension to form a single DataArray
runoff = xr.concat(da_list, dim="time")


# Define the percentiles for the FDC (Flow Duration Curve)
#percentiles = [0.01, 0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95, 0.99]
percentiles = np.linspace(0.01, 0.99, 99)
qs = percentiles


# Calculate the quantile (FDC) for each pixel over the time dimension
#    This operation uses Dask for parallel chunked processing if available
fdc = runoff.quantile(q=qs, dim="time", method="linear")
print("FDC calculated...")


# Rename the 'quantile' dimension to 'percentile' for clarity,
#    and assign the corresponding coordinate values
fdc = fdc.rename({'quantile': 'percentile'})
fdc = fdc.assign_coords(percentile=('percentile', percentiles))


# Convert the DataArray to a Dataset and set a descriptive variable name
ds = fdc.to_dataset(name="flow_duration")
print("Dataset for NetCDF created...")


# Set the same resolution and extent of GSCD
obs = xr.open_dataset('data/fdc/gscd.nc')
ds = ds.interp(
    latitude=obs.latitude,
    longitude=obs.longitude,
    method='nearest'
)


# Add CF-compliant and descriptive metadata
ds.attrs["title"] = "Flow Duration Curve"
ds.attrs["Conventions"] = "CF-1.6"
ds = ds.rio.write_crs("EPSG:4326")  # Write CRS if using rioxarray
ds.flow_duration.attrs["long_name"] = "Flow duration curve"
ds.flow_duration.attrs["units"] = runoff.attrs.get("units", "mm/d")


# Define compression and data type options for NetCDF export
encoding = {
    "flow_duration": {"zlib": True, "complevel": 4, "dtype": "float32"},
    "latitude": {"dtype": "float32"},
    "longitude": {"dtype": "float32"},
}
ds = ds.chunk({
    "percentile": ds.sizes["percentile"],
    "latitude": 180,
    "longitude": 360
})


# Export the Dataset to ZARR
output_store = "data/fdc/fdc_era5.zarr"
ds.to_zarr(
    output_store,
    mode="w",
    consolidated=False,
    zarr_format=2
)
print(f"ZARR file saved at: {output_store}")
