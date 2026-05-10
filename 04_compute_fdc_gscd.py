"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Fit parametric FDC curves per pixel and write a Zarr dataset.

This script:
1) Spins up a local Dask cluster (16 workers, 1 thread each, 4 GB per worker).
2) Opens an input FDC NetCDF with dimensions
   (percentile, latitude, longitude).
3) For each pixel, fits a parametric CDF to the available FDC quantiles using
   non-linear least squares, testing several candidate distributions.
4) Evaluates the fitted distribution at new percentiles (0.01..0.99) to obtain
   a smooth, monotonic quantile curve per pixel.
5) Writes the resulting 3D field to Zarr with sensible chunking and metadata.

Method:
- For each pixel vector q (FDC quantiles at given percentiles), the code tries
  three SciPy distributions: "weibull_min", "lognorm", and "gamma".
- It fits shape and scale (loc fixed to 0) by minimizing the sum of squared
  errors between the observed q and dist.ppf(orig_p, params).
- The best fit by SSE is chosen. If fitting fails or data are all NaN, the
  pixel output is filled with NaNs.

Notes:
- The cluster memory limit is per worker (here 4 GB). Adjust n_workers,
  threads_per_worker, and memory_limit to match your machine.
- Ensure the input file exists and its chunking matches your resources.
- The script removes any existing Zarr output path before writing.

Author: Juseth E. Chancay
Date: 2025-08-06
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

from multiprocessing import freeze_support

def main():
    from dask.distributed import Client, LocalCluster
    import xarray as xr
    import numpy as np
    import scipy.stats as stats
    from scipy.optimize import least_squares
    import os

    # -------------------------------------------------------------------------
    # 0) Local cluster with per-worker RAM control
    #    - n_workers: parallelism level
    #    - threads_per_worker: 1 avoids GIL contention here
    #    - memory_limit: hard cap per worker (string or bytes)
    # -------------------------------------------------------------------------
    cluster = LocalCluster(
        n_workers=16,
        threads_per_worker=1,
        memory_limit='4GB'
    )
    client = Client(cluster)
    print("🔵 Dask dashboard:", client.dashboard_link)

    # -------------------------------------------------------------------------
    # Open NetCDF with spatial and percentile chunks
    #    - Chunk percentiles fully (9) for per-pixel vector ops
    #    - Spatial chunks balance memory and scheduling overhead
    # -------------------------------------------------------------------------
    ds = xr.open_dataset(
        "data/fdc/gscd.nc",
        chunks={"latitude": 100, "longitude": 100, "percentile": 9}
    )
    flow = ds["flow_duration"]
    orig_p = ds["percentile"].values
    new_p  = np.linspace(0.01, 0.99, 99)

    # -------------------------------------------------------------------------
    # Fitting functions
    #    fit_best_quantiles(q):
    #      - q: array of quantiles at probabilities orig_p
    #      - tries several distributions and keeps the min-SSE fit
    #    compute_pixel(q):
    #      - returns interpolated quantiles at new_p using best fit
    # -------------------------------------------------------------------------
    def fit_best_quantiles(q):
        best_sse = np.inf
        best = (None, None)
        for name in ("weibull_min", "lognorm", "gamma"):
            dist = getattr(stats, name)
            # Residuals between model PPF at orig_p and observed q.
            # loc=0 is enforced by passing 0 as the third argument.
            def res(p): return dist.ppf(orig_p, p[0], 0, p[1]) - q
            # Initial guess: shape ~ 1.0, scale ~ mean(q).
            p0 = [1.0, np.nanmean(q)]
            try:
                sol = least_squares(res, p0,
                                    bounds=([1e-6, 1e-6], [np.inf, np.inf]))
                sse = np.sum(sol.fun**2)
                if sse < best_sse:
                    best_sse, best = sse, (dist, sol.x)
            except Exception:
                # If a distribution fails to fit, skip it.
                pass
        return best

    def compute_pixel(q):
        # Handle empty/invalid pixels gracefully
        if np.all(np.isnan(q)):
            return np.full(new_p.shape, np.nan, dtype=np.float32)
        dist, params = fit_best_quantiles(q)
        if dist is None or params is None:
            return np.full(new_p.shape, np.nan, dtype=np.float32)
        # Evaluate fitted PPF at the target probabilities new_p
        return dist.ppf(new_p, params[0], 0, params[1]).astype(np.float32)

    # -------------------------------------------------------------------------
    # Apply fitting pixelwise with Dask
    #    - vectorize=True applies compute_pixel over non-core dims
    #    - input_core_dims: percentile vector is fed as a 1D core
    #    - output_core_dims: returns a new 1D 'percentile_new' vector
    #    - dask='parallelized' turns this ufunc into a Dask graph
    # -------------------------------------------------------------------------
    result = xr.apply_ufunc(
        compute_pixel, flow,
        input_core_dims=[['percentile']],
        output_core_dims=[['percentile_new']],
        vectorize=True,
        dask='parallelized',
        output_dtypes=[np.float32],
        dask_gufunc_kwargs={'output_sizes': {'percentile_new': new_p.size}}
    )

    # -------------------------------------------------------------------------
    # Build output dataset with metadata and chunking
    #    - Chunk so that percentile_new is contiguous per block
    #    - Keep spatial chunks aligned with input for efficiency
    # -------------------------------------------------------------------------
    ds_out = result.to_dataset(name="flow_distribution")
    ds_out.attrs.update({
        "title": "Fitted FDC quantiles",
        "Conventions": "CF-1.6"
    })

    ds_out = ds_out.chunk({
        "percentile_new": new_p.size,
        "latitude": 100,
        "longitude": 100
    })

    # -------------------------------------------------------------------------
    # Write Zarr (clean existing path, then write)
    #    - consolidated=False to avoid creating a consolidated
    #      metadata file; adjust if you plan multi-store catalogs
    #    - zarr_format=2 is the stable classic layout
    # -------------------------------------------------------------------------
    output_zarr = "data/fdc/fdc_gscd.zarr"
    if os.path.exists(output_zarr):
        import shutil
        shutil.rmtree(output_zarr)

    ds_out.to_zarr(
        output_zarr,
        consolidated=False,
        compute=True,
        mode="w",
        zarr_format=2  # Use this, not `zarr_version`
    )
    print("✅ Zarr guardado correctamente:", output_zarr)

if __name__ == "__main__":
    freeze_support()
    main()
