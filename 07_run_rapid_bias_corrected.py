import pandas as pd
import xarray as xr
import geopandas as gpd
from RAPIDpy import RAPID
from datetime import datetime
from RAPIDpy.gis.network import CreateNetworkConnectivity
from RAPIDpy.gis.network import CreateSubsetFile
from RAPIDpy.gis.centroid import FlowlineToPoint
from RAPIDpy.gis.muskingum import CreateMuskingumXFileFromDranageLine
from RAPIDpy.gis.weight import CreateWeightTableLDAS
from RAPIDpy.inflow.lsm_rapid_process import run_lsm_rapid_process



GKPKDIR = "geoglows/geopackages"
WORKDIR = "geoglows/version1_bias_corrected"
INPUT_PATH = "data/era5_bc"
TYPE = "ldas"
PROJECTS = [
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
    "west_asia"
    "middle_east",
    "japan",
]
RIVID = "COMID"
BASID = "COMID"
BASID2 = "DrainLnID"
DOWNID = "NextDownID"
XID = "Musk_x"
KID = "Musk_k"

for project in PROJECTS:
    print(project)
    basin_idx = BASID2 if project in ("africa", "central_america") else BASID
    
    # Rapid Connect
    CreateNetworkConnectivity(
        in_drainage_line=f'{GKPKDIR}/{project}/drainage.gpkg',
        river_id=RIVID,
        next_down_id=DOWNID,
        out_connectivity_file=f'{WORKDIR}/{project}/rapid_connect.csv',
    )

    # River basin ID
    CreateSubsetFile(
        in_drainage_line=f'{GKPKDIR}/{project}/drainage.gpkg',
        river_id=RIVID,
        out_riv_bas_id_file=f'{WORKDIR}/{project}/riv_bas_id.csv',
    )

    # Comid coordinates
    FlowlineToPoint(
        in_drainage_line=f'{GKPKDIR}/{project}/drainage.gpkg',
        river_id=RIVID,
        out_csv_file=f'{WORKDIR}/{project}/comid_lat_lon_z.csv',
    )
    
    # Muskingum Parameter Files
    df = pd.read_csv(f'{WORKDIR}/{project}/rapid_connect.csv', header=None)
    df = df.rename(columns={0: RIVID})
    gdf = gpd.read_file(f'{GKPKDIR}/{project}/drainage.gpkg')
    gdf = gdf[[RIVID, XID, KID]]
    merged = df.merge(gdf, how="left")
    pathx = f"{WORKDIR}/{project}/x.csv"
    merged[[XID]].to_csv(pathx, index=False, header=False)
    pathk = f"{WORKDIR}/{project}/k.csv"
    merged[[KID]].to_csv(pathk, index=False, header=False)

    # weight table
    CreateWeightTableLDAS(
        in_ldas_nc=f'{INPUT_PATH}/19790101.nc',
        in_nc_lon_var='longitude',
        in_nc_lat_var='latitude',
        in_catchment_shapefile=f'{GKPKDIR}/{project}/basins.gpkg',
        river_id=basin_idx,
        in_connectivity_file=f'{WORKDIR}/{project}/rapid_connect.csv',
        out_weight_table=f'{WORKDIR}/{project}/weight_{TYPE}.csv'
    )
    
    # Volume Files
    run_lsm_rapid_process(
        rapid_executable_location="rapid/rapid/src/rapid",
        lsm_data_location=INPUT_PATH,
        rapid_input_location=f'{WORKDIR}/{project}',
        rapid_output_location=f'{WORKDIR}/{project}',
        simulation_start_datetime=datetime(1979, 1, 1),
        simulation_end_datetime=datetime(2025, 11, 4),
        file_datetime_pattern="%Y%m%d",
        file_datetime_re_pattern=r"(?<!\d)(\d{8})(?!\d)",
        expected_time_step=86400,
        generate_rapid_namelist_file=False,
        run_rapid_simulation=False,
        use_all_processors=True,
    )

    # Run RAPID
    input_file = f'{WORKDIR}/{project}/m3_riv.nc'
    n_days = xr.open_dataset(input_file).sizes['time']

    rapid = RAPID(
        rapid_executable_location='rapid/rapid/src/rapid',
        use_all_processors=True,
    )

    rapid.update_parameters(
        rapid_connect_file=f'{WORKDIR}/{project}/rapid_connect.csv',
        Vlat_file=input_file,
        riv_bas_id_file=f'{WORKDIR}/{project}/riv_bas_id.csv',
        k_file=f'{WORKDIR}/{project}/k.csv',
        x_file=f'{WORKDIR}/{project}/x.csv',
        Qout_file=f'{WORKDIR}/{project}/Qout.nc',
    )

    rapid.ZS_TauR = 24*3600    # forzante diario
    rapid.ZS_dtR  = 15*60      # 15 min
    rapid.ZS_dtM  = 24*3600    # paso del "main" = diario
    rapid.ZS_TauM = n_days * 24*3600  # duración total

    rapid.update_reach_number_data()
    rapid.update_simulation_runtime()

    nl_path = f'{WORKDIR}/{project}/rapid_namelist'
    rapid.generate_namelist_file(nl_path) 
    rapid.run(rapid_namelist_file=nl_path)
