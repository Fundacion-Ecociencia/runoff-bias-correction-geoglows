# GEOGLOWS Pre-routing Runoff Bias Correction

This repository contains a workflow for downloading, preparing, and correcting biases in ERA5 runoff data prior to hydrologic routing using RAPID/GEOGLOWS. The aim is to evaluate whether bias-correcting gridded runoff prior to routing improves the simulation of global and regional flows. The workflow combines ERA5 runoff data, flow duration curves derived from GSCD, bias correction based on FDC/CDF, RAPID simulations, and statistical evaluation against observations and reference methods.


## Repository structure

| Script | Description |
|---|---|
| `01_download_era5_runoff_data.py` | Downloads ERA5 hourly runoff from CDS, aggregates it to daily totals, writes one NetCDF per day, and converts longitudes from `0–360°` to `-180–180°`. |
| `02_standarize_fdc_gscd.py` | Converts GSCD percentile variables (`Q1`, `Q5`, ..., `Q99`) into a standardized FDC NetCDF with dimensions `percentile`, `latitude`, and `longitude`. |
| `03_compute_fdc_era5.py` | Computes ERA5 runoff FDCs from daily NetCDF files and writes the result as a Zarr dataset. |
| `04_compute_fdc_gscd.py` | Fits parametric FDC/CDF curves per pixel from the standardized GSCD data and exports a Zarr dataset. |
| `05_bias_correction.py` | Applies the pre-routing runoff bias correction to daily ERA5 runoff files using ERA5 and GSCD FDCs. |
| `06_run_rapid_original.py` | Generates RAPID inputs and runs the original GEOGLOWS/RAPID simulation using uncorrected ERA5 runoff. |
| `07_run_rapid_bias_corrected.py` | Generates RAPID inputs and runs the GEOGLOWS/RAPID simulation using bias-corrected runoff. |
| `08_model_comparison.py` | Compares original GEOGLOWS outputs against reference/API outputs and maps KGE classes. |
| `09_error_metrics.py` | Computes KGE values for original, API/reference, runoff bias-corrected, and MFDC-QM simulations using station observations. |
| `10_plot_study_area.py` | Plots the global study area, regional basins, and station locations. |
| `11_plot_model_comparison.py` | Creates global maps comparing KGE classes across model configurations. |
| `12_plot_cdf.py` | Plots empirical cumulative distribution functions of KGE by global/regional classes. |
| `13_plot_pbias.py` | Maps ERA5/GSCD runoff FDC comparison and computes PBIAS classes by area. |
| `14_wilcoxon_test.R` | Runs paired Wilcoxon and t-tests comparing original and runoff bias-corrected KGE values. |
| `env.yml` | Conda environment with the main Python dependencies. |

## Main methodological components

### 1. ERA5 runoff preparation

ERA5 hourly runoff is downloaded year by year from the CDS API for 1979–2025. Hourly accumulation steps are summed to produce daily runoff totals, which are saved as individual NetCDF files named `YYYYMMDD.nc`. Longitudes are then converted from `0–360°` to `-180–180°` to maintain consistency with global geospatial datasets.

Expected outputs:

```text
data/era5_hourly/era5_hourly_runoff_<year>.nc
data/era5_daily/YYYYMMDD.nc
data/era5/YYYYMMDD.nc
```

> Note: the download command in `01_download_era5_runoff_data.py` may need to be uncommented before the first execution, depending on whether the yearly ERA5 files already exist locally.

### 2. GSCD FDC standardization

The GSCD dataset provides runoff/streamflow quantiles as separate variables. These are reorganized into a unified FDC structure with a common `flow_duration` variable and a `percentile` dimension.

Expected input:

```text
data/gscd/GSCD_v2.0.nc
```

Expected output:

```text
data/fdc/gscd.nc
```

### 3. ERA5 and GSCD FDC generation

The workflow computes ERA5 FDCs from the daily ERA5 runoff archive and interpolates them to the GSCD grid. The GSCD FDCs are then smoothed by fitting candidate parametric distributions per pixel, including Weibull, lognormal, and gamma distributions.

Expected outputs:

```text
data/fdc/fdc_era5.zarr
data/fdc/fdc_gscd.zarr
```

### 4. Pre-routing runoff bias correction

The correction is applied at the grid-cell level before river routing. For each daily ERA5 runoff value, the method:

1. Estimates its percentile position using the simulated ERA5 FDC.
2. Retrieves the equivalent GSCD/reference value at that percentile.
3. Computes a correction coefficient as the ratio between reference and simulated FDC values.
4. Applies the coefficient to the daily ERA5 runoff value.

The implementation is block-wise and tile-based to improve memory stability for global-scale processing.

Expected output:

```text
data/era5_bc/YYYYMMDD.nc
```

### 5. RAPID/GEOGLOWS routing

The original and bias-corrected runoff products are routed through RAPID using GEOGLOWS drainage and basin GeoPackages. The scripts prepare connectivity files, river-basin ID files, COMID coordinate tables, Muskingum parameter files, weight tables, and volume files before executing RAPID.

Expected input structure:

```text
geoglows/geopackages/<region>/drainage.gpkg
geoglows/geopackages/<region>/basins.gpkg
rapid/rapid/src/rapid
```

Expected output structure:

```text
geoglows/version1_original/<region>/Qout.nc
geoglows/version1_bias_corrected/<region>/Qout.nc
```

### 6. Model evaluation

The repository evaluates streamflow simulations using station observations and multiple model configurations:

- `kge_org`: original GEOGLOWS/RAPID simulation.
- `kge_api`: GEOGLOWS API/reference simulation.
- `kge_rbc`: runoff bias-corrected simulation.
- `kge_mdfc`: discharge-based MFDC-QM correction.

The main metric is Kling-Gupta Efficiency (KGE, 2012), supported by additional diagnostics such as PBIAS, CDFs, global maps, and paired statistical tests.

Expected outputs:

```text
comparison/geoglows_bc_comparison/<region>.csv
comparison/geoglows_run_comparison/<region>.csv
```

## Requirements

Create the Python environment with:

```bash
conda env create -f env.yml
conda activate era5
```

The main dependencies include:

- Python 3.11
- `numpy`, `pandas`, `scipy`
- `xarray`, `dask`, `zarr`, `netcdf4`, `h5netcdf`
- `cdsapi`
- `rasterio`, `rioxarray`, `geopandas`, `cartopy`
- `matplotlib`
- `hydrostats`

Additional tools required by some scripts:

- A valid CDS API configuration file: `~/.cdsapirc`
- A compiled RAPID executable, expected at `rapid/rapid/src/rapid`
- `RAPIDpy` for RAPID preprocessing and execution
- R for `14_wilcoxon_test.R`

## Recommended execution order

```bash
# 1. Create environment
conda env create -f env.yml
conda activate era5

# 2. Download and prepare ERA5 runoff
python 01_download_era5_runoff_data.py

# 3. Standardize GSCD FDC data
python 02_standarize_fdc_gscd.py

# 4. Compute ERA5 FDCs
python 03_compute_fdc_era5.py

# 5. Fit/smooth GSCD FDCs
python 04_compute_fdc_gscd.py

# 6. Apply pre-routing runoff bias correction
python 05_bias_correction.py

# 7. Run RAPID with original runoff
python 06_run_rapid_original.py

# 8. Run RAPID with bias-corrected runoff
python 07_run_rapid_bias_corrected.py

# 9. Compare model outputs and compute metrics
python 08_model_comparison.py
python 09_error_metrics.py

# 10. Generate plots and statistical tests
python 10_plot_study_area.py
python 11_plot_model_comparison.py
python 12_plot_cdf.py
python 13_plot_pbias.py
Rscript 14_wilcoxon_test.R
```

## Expected directory layout

The scripts use hard-coded paths. Before running the workflow, the repository should follow a structure similar to:

```text
.
├── data/
│   ├── era5_hourly/
│   ├── era5_daily/
│   ├── era5/
│   ├── era5_bc/
│   ├── gscd/
│   │   └── GSCD_v2.0.nc
│   └── fdc/
│       ├── gscd.nc
│       ├── fdc_era5.zarr/
│       └── fdc_gscd.zarr/
├── geoglows/
│   ├── geopackages/
│   │   └── <region>/
│   │       ├── drainage.gpkg
│   │       └── basins.gpkg
│   ├── version1_original/
│   ├── version1_bias_corrected/
│   └── version1_api/
├── observed_data/
│   ├── world_stations.xlsx
│   └── <folder>/<source>/<station_code>_Q.csv
├── comparison/
│   ├── geoglows_bc_comparison/
│   └── geoglows_run_comparison/
├── rapid/
│   └── rapid/src/rapid
├── *.py
├── *.R
└── env.yml
```

## Regions included

Most scripts are configured to process the following GEOGLOWS regions:

```text
north_america
south_america
central_america
europe
africa
australia
islands
central_asia
east_asia
south_asia
west_asia
middle_east
japan
```

Some scripts use special basin identifiers for specific regions. For example, Africa and Central America use `DrainLnID` in some basin GeoPackages, while most other regions use `COMID`.


## Dev Team

Contributors names and contact info:

- Juseth Chancay
  [@jusethCS](https://github.com/jusethCS)

- Jorge Luis Sánchez
  [@jorgessanchez7](https://github.com/jorgessanchez7)



## Citation

This workflow is supported by the publication associated with the development and evaluation of the pre-routing runoff bias-correction approach for the GEOGLOWS River Forecast System:

> **Juseth E. Chancay**, Jorge Luis Sanchez-Lozano, Bryan G. Valencia, Mario Germán Trujillo-Vela, E. James Nelson, Riley C. Hales, and Angelica L. Gutierrez. (2025)
**Enhancing GEOGLOWS River Forecast System with a High-Resolution Pre-Processing Approach for Runoff Bias Correction.** Hydrology, 13(5), 128. [https://doi.org/10.3390/hydrology13050128](https://www.mdpi.com/2306-5338/13/5/128)

If this repository, workflow, or scripts are used in a publication, technical report, or derived analysis, please cite the above article together with the corresponding GEOGLOWS, ERA5, GSCD, RAPID, and methodological references relevant to the analysis.
