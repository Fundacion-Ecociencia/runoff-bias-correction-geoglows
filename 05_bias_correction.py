"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Block-wise bias correction replicating the original logic:
  1) p_x = invF(q_sim)(x)   (x -> percentile)
  2) qobs_px = F_obs(p_x)   (interpolation on percentile axis)
  3) qsim_px = F_sim(p_x)   (interpolation on percentile axis)
  4) coef = 0 if qsim_px <= EPS; otherwise coef = qobs_px / qsim_px
  5) ro_bc = x * coef

Implemented as a block-wise vectorized algorithm (no apply_ufunc) to be
fast and memory-stable.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

from pathlib import Path
import numpy as np
import xarray as xr
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

################################################################################
#                                CONFIGURATION                                 #
################################################################################
ERA5_DIR = Path("data/era5")
OUT_DIR = Path("data/era5_bc")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FDC_SIM_ZARR = "data/fdc/fdc_era5.zarr"
FDC_OBS_ZARR = "data/fdc/fdc_gscd.zarr"
VAR_IN = "ro"
VAR_OUT = "ro"
EPS = 1e-12
TILE_Y = 256   # tile size in latitude
TILE_X = 256   # tile size in longitude
YEAR = "1979"  # year of daily ERA5 files to process



################################################################################
#                                   HELPERS                                    #
################################################################################

def _interp_in_p(y_lo, y_hi, t):
    """
    Linear interpolation helper along the percentile axis.

    Parameters
    ----------
    y_lo : ndarray
        Lower-end values of the interval.
    y_hi : ndarray
        Upper-end values of the interval.
    t : ndarray
        Fraction in [0, 1] between y_lo and y_hi.

    Returns
    -------
    ndarray
        Interpolated values y_lo + t * (y_hi - y_lo).
    """
    return y_lo + t * (y_hi - y_lo)


def _correct_tile_inverse(ro_tile, qsim_p_tile, qobs_p_tile, pvec, eps=EPS):
    """
    Correct a runoff tile (H, W) using FDCs defined over percentiles.

    Parameters
    ----------
    ro_tile : ndarray, shape (H, W)
        Runoff values to be bias-corrected for this tile.
    qsim_p_tile : ndarray, shape (P, H, W)
        Simulated FDC values F_sim(p) for this tile.
    qobs_p_tile : ndarray, shape (P, H, W)
        Observed/reference FDC values F_obs(p) for this tile.
    pvec : ndarray, shape (P,)
        Percentile vector, sorted ascending (e.g., 0.01..0.99).
    eps : float, optional
        Small threshold; if qsim_px <= eps, correction coefficient is 0.

    Returns
    -------
    ndarray, shape (H, W)
        Bias-corrected runoff tile with the original algorithm logic.

    Notes
    -----
    Steps implemented per element x:
      1) p_x = invF_sim(x) using monotone F_sim in p.
      2) qobs_px = F_obs(p_x) by interpolation in p.
      3) qsim_px = F_sim(p_x) by interpolation in p.
      4) coef = 0 if qsim_px <= eps; else qobs_px / qsim_px.
      5) x_corrected = x * coef.
    """
    H, W = ro_tile.shape
    P = qsim_p_tile.shape[0]
    M = H * W

    x = ro_tile.reshape(M)                      # (M,)
    qs = qsim_p_tile.reshape(P, M)             # (P, M) F_sim(p)
    qo = qobs_p_tile.reshape(P, M)             # (P, M) F_obs(p)

    # Valid columns: at least 2 finite values in both qs and qo.
    valid = (np.isfinite(qs).sum(axis=0) >= 2) & \
            (np.isfinite(qo).sum(axis=0) >= 2)

    out = np.full(M, np.nan, dtype=np.float32)

    # Fast rule: if x <= eps -> 0 (consistent with original treatment).
    zero_mask = np.isfinite(x) & (x <= eps)
    out[zero_mask] = 0.0

    # Work only on finite, non-zero x and valid FDC columns.
    work = (~zero_mask) & valid & np.isfinite(x)
    if not np.any(work):
        return out.reshape(H, W)

    xi = x[work]           # (K,)
    qsi = qs[:, work]      # (P, K) F_sim(p) per working column
    qoi = qo[:, work]      # (P, K) F_obs(p) per working column

    # Enforce monotonic non-decreasing F_sim(p) along p for stability.
    qsi = np.maximum.accumulate(qsi, axis=0)

    # --- Step 1: p_x = invF_sim(x) -----------------------------------------
    # Find first index where qsi > xi (right-hand side crossing).
    # idx in [0..P]; clip to [1..P-1] to always have a valid segment.
    idx = np.sum(qsi <= xi[None, :], axis=0)
    idx = np.clip(idx, 1, P - 1)

    j_hi = idx
    j_lo = idx - 1
    cols = np.arange(xi.size)

    qs_lo = qsi[j_lo, cols]
    qs_hi = qsi[j_hi, cols]

    # Interpolate in flow space to get p_x between p[j_lo], p[j_hi].
    p_lo = pvec[j_lo]
    p_hi = pvec[j_hi]

    span_q = qs_hi - qs_lo
    flat = ~(np.isfinite(span_q)) | (span_q <= 0)
    span_q = np.where(flat, 1.0, span_q)

    t_q = (xi - qs_lo) / span_q
    t_q = np.clip(t_q, 0.0, 1.0)

    # p_x within [p_lo, p_hi], clipped to [0.01, 0.99].
    p_x = p_lo + t_q * (p_hi - p_lo)
    p_x = np.clip(p_x, 0.01, 0.99)

    # --- Steps 2 and 3: qobs_px and qsim_px = F_obs(p_x), F_sim(p_x) -------
    # Since pvec is uniform (0.01..0.99), we interpolate in p by index.
    p0 = pvec[0]
    dp = pvec[1] - pvec[0]
    gi = (p_x - p0) / dp  # fractional index in percentile axis

    j2 = np.floor(gi).astype(np.int64)
    j2 = np.clip(j2, 0, P - 2)
    t_p = gi - j2          # fraction within [j2, j2 + 1]

    qo_lo = qoi[j2, cols]
    qo_hi = qoi[j2 + 1, cols]
    qs_lo_p = qsi[j2, cols]
    qs_hi_p = qsi[j2 + 1, cols]

    qobs_px = _interp_in_p(qo_lo, qo_hi, t_p)
    qsim_px = _interp_in_p(qs_lo_p, qs_hi_p, t_p)

    # --- Step 4: compute correction coefficient ----------------------------
    # Rules:
    #   - If FDCobs is NaN -> coef is NaN.
    #   - If qsim_px <= eps and qobs_px is finite -> coef = 0.
    #   - If both finite and qsim_px > eps -> coef = qobs_px / qsim_px.
    coef = np.full_like(qobs_px, np.nan, dtype=np.float32)
    nan_obs = ~np.isfinite(qobs_px)            # FDCobs NaN -> coef NaN
    finite_sim = np.isfinite(qsim_px)

    # Coefficient = 0 where qsim_px <= eps and obs is finite.
    zero_mask = (~nan_obs) & finite_sim & (qsim_px <= eps)
    coef[zero_mask] = 0.0

    # Coefficient = qobs / qsim where both finite and qsim > eps.
    ratio_mask = (~nan_obs) & finite_sim & (qsim_px > eps)
    coef[ratio_mask] = (
        qobs_px[ratio_mask] / qsim_px[ratio_mask]
    ).astype(np.float32)

    # --- Step 5: apply correction ------------------------------------------
    out[work] = (xi * coef).astype(np.float32)
    return out.reshape(H, W)


################################################################################
#                                   MODULES                                    #
################################################################################

def correct_day(nc_path, qsim_da, qobs_da, pvec, out_dir=OUT_DIR):
    """
    Apply bias correction to a single daily ERA5 runoff file.

    Parameters
    ----------
    nc_path : str or Path
        Path to the daily ERA5 NetCDF file to correct.
    qsim_da : xarray.DataArray
        Simulated FDC data array, shape (percentile, lat, lon).
    qobs_da : xarray.DataArray
        Observed/reference FDC data array, same shape as qsim_da.
    pvec : ndarray
        Percentile vector corresponding to the FDCs.
    out_dir : Path, optional
        Directory where the corrected NetCDF will be written.

    Returns
    -------
    Path
        Path to the written bias-corrected NetCDF file.
    """
    ds = xr.open_dataset(nc_path)
    da = ds[VAR_IN]

    # Drop singleton dimensions (time/number of length 1).
    for dim in ("time", "number"):
        if dim in da.dims and da.sizes[dim] == 1:
            da = da.isel({dim: 0}, drop=True)

    # Align runoff field with the FDC grid (nearest-neighbor in lat/lon).
    if not (da.latitude.identical(qsim_da.latitude)
            and da.longitude.identical(qsim_da.longitude)):
        da = da.interp(
            latitude=qsim_da.latitude,
            longitude=qsim_da.longitude,
            method="nearest",
        )

    da = da.astype("float32")
    nlat = qsim_da.sizes["latitude"]
    nlon = qsim_da.sizes["longitude"]

    # Output array for this day (full domain).
    out_arr = np.full((nlat, nlon), np.nan, dtype=np.float32)

    # Process the domain in tiles to control memory usage.
    for y0 in range(0, nlat, TILE_Y):
        y1 = min(y0 + TILE_Y, nlat)
        for x0 in range(0, nlon, TILE_X):
            x1 = min(x0 + TILE_X, nlon)

            islc = dict(latitude=slice(y0, y1), longitude=slice(x0, x1))

            # Extract FDC tiles and daily runoff tile.
            qsim_tile = qsim_da.isel(islc).astype("float32").values
            qobs_tile = qobs_da.isel(islc).astype("float32").values
            ro_tile = da.isel(islc).values

            # Skip tiles with no finite runoff.
            if not np.isfinite(ro_tile).any():
                continue

            # Apply inverse-FDC correction to the tile.
            out_tile = _correct_tile_inverse(
                ro_tile, qsim_tile, qobs_tile, pvec, eps=EPS
            )

            # Enforce NaN where the observed FDC does not exist or is
            # insufficient in the pixel.
            # Strict option: all FDCobs percentiles NaN -> bad pixel.
            obs_all_nan = ~np.isfinite(qobs_tile).any(axis=0)
            # Robust option: require at least 2 finite points in FDCobs.
            obs_insuf = (np.isfinite(qobs_tile).sum(axis=0) < 2)
            mask_bad_obs = obs_all_nan | obs_insuf
            out_tile[mask_bad_obs] = np.nan

            out_arr[y0:y1, x0:x1] = out_tile

    # Build DataArray for corrected runoff.
    ro_bc = xr.DataArray(
        out_arr,
        coords={"latitude": da.latitude, "longitude": da.longitude},
        dims=("latitude", "longitude"),
        name=VAR_OUT,
        attrs=da.attrs,
    )

    # Chunk for efficient writing and later reading.
    ro_bc = ro_bc.chunk({"latitude": TILE_Y, "longitude": TILE_X})
    enc = {
        VAR_OUT: {
            "dtype": "float32",
            "zlib": True,
            "complevel": 2,
            "shuffle": True,
            "chunksizes": (TILE_Y, TILE_X),
            "fletcher32": False,
        }
    }
    out_path = out_dir / (Path(nc_path).stem + ".nc")
    ro_bc.to_netcdf(out_path.as_posix(), encoding=enc)
    ds.close()
    return out_path


################################################################################
#                                     MAIN                                     #
################################################################################
def main():
    """
    Main entry point.

    Loads simulated and observed FDC Zarr stores, normalizes the
    percentile axis, and applies the bias-correction procedure to all
    daily ERA5 files for the configured YEAR.
    """
    # Open FDC Zarr stores and normalize percentile axes.
    fdc_sim = xr.open_zarr(FDC_SIM_ZARR, consolidated=False)
    fdc_obs = xr.open_zarr(FDC_OBS_ZARR, consolidated=False)

    # Fix the observed FDC percentile coordinate to match 0.01..0.99.
    p = np.linspace(0.01, 0.99, 99)
    fdc_obs = fdc_obs.assign_coords(
        percentile_new=("percentile_new", p)
    )
    fdc_obs = fdc_obs.rename({"percentile_new": "percentile"})

    # Ensure percentiles are strictly increasing in both FDC datasets.
    if not np.all(np.diff(fdc_sim["percentile"].values) > 0):
        fdc_sim = fdc_sim.sortby("percentile")
    if not np.all(np.diff(fdc_obs["percentile"].values) > 0):
        fdc_obs = fdc_obs.sortby("percentile")

    # Transpose to (percentile, latitude, longitude) for both FDCs.
    qsim_da = fdc_sim["flow_duration"].transpose(
        "percentile", "latitude", "longitude"
    )
    qobs_da = fdc_obs["flow_distribution"].transpose(
        "percentile", "latitude", "longitude"
    )

    # Percentiles as a vector (P,).
    pvec = qsim_da["percentile"].values.astype(np.float64)

    # List daily ERA5 runoff files for the selected YEAR.
    nc_paths = sorted(ERA5_DIR.glob(f"{YEAR}*.nc"))

    # Apply bias correction file by file.
    for pth in nc_paths:
        out = correct_day(pth, qsim_da, qobs_da, pvec, out_dir=OUT_DIR)
        print(f"OK -> Saved: {out}")


if __name__ == "__main__":
    main()
