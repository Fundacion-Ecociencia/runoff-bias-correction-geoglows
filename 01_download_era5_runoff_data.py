"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Download ERA5 hourly runoff with CDSAPI and aggregate to daily NetCDF files.

This script:
1) Downloads, year by year (1979-2025), ERA5 hourly runoff from the CDS.
2) Opens each yearly NetCDF, normalizes the time dimension name to 'time' if
   needed, and sums the 24 hourly steps to daily totals.
3) Writes each day to an individual NetCDF named YYYYMMDD.nc.
4) Convert longitude coordinates from 0...360° to -180..180°C

Notes:
- Dataset: "reanalysis-era5-single-levels"; variable: "runoff".
- Units: ERA5 runoff is typically an accumulation per time step (m per hour).
  Daily totals are obtained by summing the 24 hourly steps.
- Requires a valid ~/.cdsapirc with your CDS URL and API key.
- Ensure output folders exist or let the code create them.

Author: Juseth E. Chancay
Date: 2025-11-09
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

import os
import cdsapi
import xarray as xr
import pandas as pd
from pathlib import Path

# Ensure output folders exist (safe to run multiple times).
os.makedirs("data/era5_hourly", exist_ok=True)
os.makedirs("data/era5_daily", exist_ok=True)

# Initialize the Climate Data Store (CDS) client.
#   Make sure ~/.cdsapirc is set with URL and API key.
client = cdsapi.Client()

# Loop over target years (inclusive range: 1979–2024).
for year in range(1979, 2026):
    print(f"Processing year: {year}")

    # Define dataset and request: full grid, 12 months, all days, 24 hours.
    dataset = "reanalysis-era5-single-levels"
    request = {
        "product_type": ["reanalysis"],
        "variable": ["runoff"],
        "year": [str(year)],
        "month": [
            "01", "02", "03", "04", "05", "06",
            "07", "08", "09", "10", "11", "12",
        ],
        "day": [
            "01", "02", "03", "04", "05", "06", "07",
            "08", "09", "10", "11", "12", "13", "14",
            "15", "16", "17", "18", "19", "20", "21",
            "22", "23", "24", "25", "26", "27", "28",
            "29", "30", "31",
        ],
        "time": [
            "00:00", "01:00", "02:00", "03:00", "04:00", "05:00",
            "06:00", "07:00", "08:00", "09:00", "10:00", "11:00",
            "12:00", "13:00", "14:00", "15:00", "16:00", "17:00",
            "18:00", "19:00", "20:00", "21:00", "22:00", "23:00",
        ],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }

    # Download yearly hourly NetCDF.
    hourly_path = f"data/era5_hourly/era5_hourly_runoff_{year}.nc"
    #client.retrieve(dataset, request).download(target=hourly_path)

    # Open the hourly NetCDF and decode time coordinates.
    ds = xr.open_dataset(hourly_path, decode_times=True)

    # Some ERA5 returns use 'valid_time' instead of 'time'.
    if "valid_time" in ds.variables and "time" not in ds.variables:
        ds = ds.rename({"valid_time": "time"})

    # Resample to daily totals (sum of the 24 hourly accumulation steps).
    ds_daily = ds.resample(time="1D").sum()

    # Export each day to its own NetCDF named YYYYMMDD.nc.
    for t in ds_daily.time.values:
        date_str = pd.to_datetime(t).strftime("%Y%m%d")
        ds_day = ds_daily.sel(time=t)
        daily_path = f"data/era5_daily/{date_str}.nc"
        ds_day.to_netcdf(daily_path)

    # Close dataset (explicit close is good practice).
    ds.close()



# Ensure output folders exist
IN_DIR = Path("data/era5_daily")
OUT_DIR = Path("data/era5")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Tranform longitude coordinates from 0...360° to -180...180°
for in_nc in sorted(IN_DIR.glob("*.nc")):
    out_nc = OUT_DIR / in_nc.name
    try:
        ds = xr.open_dataset(in_nc)
        lon = ds["longitude"]
        lon_attrs = dict(ds["longitude"].attrs)
        lon_180 = ((lon + 180) % 360) - 180
        ds2 = ds.assign_coords({"longitude": lon_180}).sortby("longitude")
        ds2["longitude"].attrs = lon_attrs
        ds2.to_netcdf(out_nc)
        ds.close()
        ds2.close()
        print(f"OK  -> {out_nc.name}")
    except Exception as e:
        print(f"ERR -> {in_nc.name}: {e}")



