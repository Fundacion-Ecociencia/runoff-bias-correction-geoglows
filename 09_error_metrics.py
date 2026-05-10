import math
import pandas as pd
import xarray as xr
import numpy as np
import hydrostats.data as hd
from scipy import interpolate
import warnings
import statistics
from scipy.stats import pearsonr
from typing import Optional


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


def correct_historical(
    simulated_data: pd.DataFrame,
    observed_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Correct biases in a historical simulated flow series on a monthly
    basis.

    Parameters
    ----------
     - simulated_data (pandas.DataFrame): DataFrame with a datetime index and 
        one column of simulated streamflow values.
     - observed_data (pandas.DataFrame): DataFrame with a datetime index and 
        one column of observed streamflow values.

    Returns
    -------
     - pandas.DataFrame: DataFrame with datetime index and one column of 
        corrected streamflow values.
    """
    # Unique months in the simulation (usually 1 to 12).
    unique_simulation_months = sorted(
        set(simulated_data.index.strftime("%m"))
    )
    dates = []
    values = []

    for month in unique_simulation_months:
        # Filter simulated data for the current month.
        monthly_simulated = simulated_data[
            simulated_data.index.month == int(month)
        ].dropna()
        to_prob = _flow_and_probability_mapper(
            monthly_simulated,
            to_probability=True,
        )

        # Filter observed data for the current month.
        monthly_observed = observed_data[
            observed_data.index.month == int(month)
        ].dropna()
        to_flow = _flow_and_probability_mapper(
            monthly_observed,
            to_flow=True,
        )

        dates += monthly_simulated.index.to_list()
        value = to_flow(to_prob(monthly_simulated.values))
        values += value.tolist()

    corrected = pd.DataFrame(
        data=values,
        index=dates,
        columns=["Corrected Simulated Streamflow"],
    )
    corrected.sort_index(inplace=True)
    return corrected


def _flow_and_probability_mapper(
    monthly_data: pd.DataFrame,
    to_probability: bool = False,
    to_flow: bool = False,
    extrapolate: bool = False,
) -> interpolate.interp1d:
    """
    Create mapping between flow values and cumulative probability.

    Depending on flags, returns a function for flow->probability or
    probability->flow. The mapping is based on the empirical CDF of
    monthly_data.

    Parameters
    ----------
    monthly_data : pandas.DataFrame
        DataFrame with monthly values of streamflow.
    to_probability : bool, optional
        If True, return a function mapping flow to probability.
    to_flow : bool, optional
        If True, return a function mapping probability to flow.
    extrapolate : bool, optional
        If True, allow extrapolation beyond data range.

    Returns
    -------
    scipy.interpolate.interp1d
        Interpolation function implementing the desired mapping.
    """
    if not to_flow and not to_probability:
        raise ValueError(
            "You need to specify either to_probability or to_flow as True"
        )

    # Get min and max values to bound the histogram.
    max_val = math.ceil(np.max(monthly_data.max()))
    min_val = math.floor(np.min(monthly_data.min()))

    if max_val == min_val:
        warnings.warn(
            "The observational data has the same max and min value. "
            "You may get unanticipated results."
        )
        max_val += 0.1

    # Determine required number of histogram bins.
    number_of_points = len(monthly_data.values)
    number_of_classes = math.ceil(
        1 + (3.322 * math.log10(number_of_points))
    )

    # Histogram bin width (in streamflow units).
    step_width = (max_val - min_val) / number_of_classes

    # Histogram bins.
    bins = np.arange(
        -np.min(step_width),
        max_val + 2 * np.min(step_width),
        np.min(step_width),
    )

    if bins[0] == 0:
        bins = np.concatenate((-bins[1], bins))
    elif bins[0] > 0:
        bins = np.concatenate((-bins[0], bins))

    # Histogram of monthly data.
    counts, bin_edges = np.histogram(monthly_data, bins=bins)

    # Shift bin_edges to their centers (upper edge of each bin).
    bin_edges = bin_edges[1:]

    # Normalize counts to get probabilities.
    counts = counts.astype(float) / monthly_data.size

    # Empirical CDF.
    cdf = np.cumsum(counts)

    # Flow to probability mapping.
    if to_probability:
        if extrapolate:
            return interpolate.interp1d(
                bin_edges,
                cdf,
                fill_value="extrapolate",
            )
        return interpolate.interp1d(bin_edges, cdf)

    # Probability to flow mapping.
    if to_flow:
        if extrapolate:
            return interpolate.interp1d(
                cdf,
                bin_edges,
                fill_value="extrapolate",
            )
        return interpolate.interp1d(cdf, bin_edges)

    # This point should not be reached if arguments are valid.
    raise ValueError("Invalid mapper configuration.")



def format_data(serie_data, name):
    df = serie_data.to_frame(name=name)
    df[df < 0] = 0
    df = df.groupby(df.index.strftime("%Y-%m-%d")).mean()
    df.index = pd.to_datetime(df.index)
    df.index = df.index.to_series().dt.strftime("%Y-%m-%d")
    df.index = pd.to_datetime(df.index)
    return df


def compute_KGE(observed_df: pd.DataFrame, simulated_df: pd.DataFrame) -> float:
    """
    Compute the Kling-Gupta Efficiency (KGE, 2012) between observed and
    simulated streamflow series.

    KGE is defined as:
        KGE = 1 - sqrt((r - 1)^2 + (β - 1)^2 + (γ - 1)^2)

    where:
        - r  : Pearson correlation coefficient between simulated and observed.
        - β  : Bias ratio = mean(sim) / mean(obs).
        - γ  : Variability ratio =
               (std(sim) / mean(sim)) / (std(obs) / mean(obs)).

    Parameters
    ----------
     - observed_df (pandas.DataFrame): DataFrame with a datetime index and one 
        column containing the observed streamflow series.
     - simulated_df (pandas.DataFrame): DataFrame with a datetime index and one 
        column containing the simulated streamflow series.

    Returns
    -------
     - float: Kling-Gupta Efficiency (KGE, 2012) value.

    """
    # Merge observed and simulated series on their common datetime index.
    # The helper `hd.merge_data` is assumed to:
    #   - align both series in time,
    #   - drop rows with NaN in either observed or simulated values.
    merged_df = hd.merge_data(
        obs_df=observed_df,
        sim_df=simulated_df,
    )

    # Extract simulated and observed values as NumPy arrays.
    # Here we assume the merged DataFrame has two columns:
    #   - first column: simulated values
    #   - second column: observed values
    sim_array = merged_df.iloc[:, 0].values
    obs_array = merged_df.iloc[:, 1].values

    # Compute means of simulated and observed series.
    sim_mean = statistics.mean(sim_array)
    obs_mean = statistics.mean(obs_array)

    # Compute standard deviations of simulated and observed series.
    sim_std = statistics.stdev(sim_array)
    obs_std = statistics.stdev(obs_array)

    # Bias ratio β: compares mean simulated vs mean observed.
    bias = sim_mean / obs_mean

    # Variability ratio γ: compares the coefficient of variation of the
    # simulated series to that of the observed series.
    variability = (sim_std / sim_mean) / (obs_std / obs_mean)

    # Pearson correlation coefficient between observed and simulated.
    r, _ = pearsonr(obs_array, sim_array)

    # KGE formulation.
    kge = 1 - ((r-1) ** 2 + (bias-1) ** 2 + (variability-1) ** 2) ** (1 / 2)
    return kge



def safe_compute_kge(obs: pd.Series, sim: pd.Series) -> float:
    """
    Compute KGE in a safe way. If `compute_KGE` fails, return a fallback
    value (NaN by default) and print a short warning.

    Parameters
    ----------
     - obs (pandas.Series): Observed streamflow series.
     - sim (pandas.Series): Simulated (or corrected) streamflow series.

    Returns
    -------
     - float: KGE value, or `fallback` if an exception occurred.
    """
    fallback = np.nan
    try:
        return compute_KGE(obs, sim)
    except ValueError as exc:
        print(f"KGE not computed: {exc}")
        return fallback
    except Exception as exc:
        print(f"Unexpected error computing KGE: {exc}")
        return fallback





for region in REGIONS:
    # Original simulation
    go_path = f"geoglows/version1_original/{region}/Qout.nc"
    go = xr.open_dataset(go_path)

    # API simulation
    ga_path = f"geoglows/version1_api/{region}/Qout.nc"
    ga = xr.open_dataset(ga_path)

    # Bias corrected simulation
    gbc_path = f"geoglows/version1_bias_corrected/{region}/Qout.nc"
    gbc = xr.open_dataset(gbc_path)

    # Stations metadata
    stations = pd.read_excel(
        "observed_data/world_stations.xlsx",
        sheet_name="final_stations",
    )
    stations = stations[stations["comid"].isin(go.rivid.values)].reset_index()
    stations = stations[stations["streamflow"] == "YES"].reset_index(drop=True)

    out_list = []
    for i in range(len(stations)):
        folder = stations["folder"].iloc[i]
        source = stations["source"].iloc[i]
        filename = stations["station_code"].iloc[i]
        comid = stations["comid"].iloc[i]
        latitude = stations["latitude"].iloc[i]
        longitude = stations["longitude"].iloc[i]

        # Valores por defecto (por si algo falla luego)
        kge_go = np.nan
        kge_ga = np.nan
        kge_mbc = np.nan
        kge_mdfc = np.nan

        try:
            # Original simulation (Geoglows v1 by Juseth)
            qgo = go["Qout"].sel(rivid=comid)
            qgo = qgo.assign_coords(time=qgo.time + np.timedelta64(1, "D"))
            s_go = qgo.to_series().rename("go")
            s_go = format_data(s_go, "original")

            # API simulation (Geoglows v1)
            qga = ga["Qout"].sel(rivid=comid)
            s_ga = qga.to_series().rename("ga")
            s_ga = format_data(s_ga, "api")

            # Runoff Bias correction simulation
            qbc = gbc["Qout"].sel(rivid=comid)
            qbc = qbc.assign_coords(time=qbc.time + np.timedelta64(1, "D"))
            s_bc = qbc.to_series().rename("bc")
            s_bc = format_data(s_bc, "rbc")

            # Observed data
            obs_path = f"observed_data/{folder}/{source}/{filename}_Q.csv"
            try:
                qobs = pd.read_csv(obs_path)
            except FileNotFoundError:
                print(f"[{comid}] Observations file not found: {obs_path}")
                continue

            qobs["Datetime"] = pd.to_datetime(qobs["Datetime"])
            qobs = qobs.rename(columns={"Streamflow (m3/s)": "obs"})
            qobs = qobs.set_index("Datetime")
            qobs.index.name = "time"
            s_obs = qobs["obs"]
            s_obs = format_data(s_obs, "obs")

            # MDFC bias correction
            s_mdfc: Optional[pd.Series] = None
            try:
                s_mdfc = correct_historical(
                    s_ga.dropna(),
                    s_obs.dropna(),
                )
            except Exception as exc:
                print(
                    f"[{comid}] MDFC correction failed "
                    f"(station {filename}): {exc}"
                )

            # Compute KGE
            kge_go = safe_compute_kge(s_obs, s_go)
            kge_ga = safe_compute_kge(s_obs, s_ga)
            kge_mbc = safe_compute_kge(s_obs, s_bc)
            if s_mdfc is not None:
                kge_mdfc = safe_compute_kge(s_obs, s_mdfc)
            else:
                kge_mdfc = np.nan

        except Exception as exc:
            print(
                f"[{comid}] Unexpected error processing station "
                f"{filename}: {exc}"
            )

        metrics_row = {
            "comid": int(comid),
            "latitude": float(latitude),
            "longitude": float(longitude),
            "kge_org": round(float(kge_go), 3),
            "kge_api": round(float(kge_ga), 3),
            "kge_rbc": round(float(kge_mbc), 3),
            "kge_mdfc": round(float(kge_mdfc), 3),
        }
        out_list.append(metrics_row)
        print(metrics_row)
    
    # Save data
    out = pd.DataFrame(out_list)
    out.to_csv(f"comparison/geoglows_bc_comparison/{region}.csv", index=False)


