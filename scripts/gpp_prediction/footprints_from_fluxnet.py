import argparse
import glob
import os
import re
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from tqdm import tqdm

from calc_footprint_FFP_climatology import FFP_climatology

##############################################################
# Parse arguments
##############################################################

parser = argparse.ArgumentParser(
    description='Options for calculating daily flux footprint climatologies from '
                'downloaded AmeriFlux FLUXNET and BASE data.')

# Directory containing one subfolder per site of AmeriFlux FLUXNET exports
# (AMF_<SITE>_FLUXNET_*).
parser.add_argument('--fluxnet_dir', '-f', action='store', default='../../Data/AmeriFlux')

# Directory containing one subfolder per site of AmeriFlux BASE-BADM exports
# (AMF_<SITE>_BASE-BADM_*), used only for the V_SIGMA (lateral wind std. dev.)
# variable, which FLUXNET does not provide.
parser.add_argument('--base_dir', '-a', action='store', default='../../Data/AmeriFlux')

# Directory to write one footprint file per site into.
parser.add_argument('--out_dir', '-o', action='store',
                     default='../../Data/AmeriFlux/footprints')

# Site IDs to process (e.g. US-Ha1 CA-TPD). Default: every site found in fluxnet_dir.
parser.add_argument('--sites', '-s', action='store', nargs='+', default=None)

# First and last day of year (inclusive) to compute footprints for, each year.
# Defaults to roughly May 1 - Oct 31 (growing season).
parser.add_argument('--start_doy', '-D', action='store', type=int, default=121)
parser.add_argument('--end_doy', '-E', action='store', type=int, default=304)

# First and last calendar years (inclusive) to compute footprints for.
# Default: every year in the site's record.
parser.add_argument('--start_year', '-Y', action='store', type=int, default=None)
parser.add_argument('--end_year', '-Z', action='store', type=int, default=None)

# Source area contours (fractions of total footprint weight) to extract each day.
parser.add_argument('--rs', '-r', action='store', nargs='+', type=float,
                     default=[0.5, 0.6, 0.7, 0.8])

# Half-width of the square footprint domain, in meters.
parser.add_argument('--domain', '-x', action='store', type=float, default=500)

# Footprint grid cell size, in meters.
parser.add_argument('--cellsize', '-c', action='store', type=float, default=5)

# Fixed boundary-layer height assumed for daytime (unstable/convective) and
# nighttime (stable) half-hours, in meters. FLUXNET/BASE do not include a
# measured or modeled boundary-layer height, so a simple fixed day/night
# scheme is used instead, following the site's own NIGHT flag.
parser.add_argument('--day_blh', action='store', type=float, default=1500.)
parser.add_argument('--night_blh', action='store', type=float, default=200.)

# Minimum number of valid half-hours required to compute a given day's
# footprint climatology. Days with fewer valid half-hours are skipped.
parser.add_argument('--min_halfhours', action='store', type=int, default=10)

# AmeriFlux's global measurement-height (instrument height) summary, as
# downloaded by download_site_data.py. Used as a fallback for sites whose
# FLUXNET export has no BIFVARINFO file (the data_download API does not
# return one, unlike the website's own per-site download). Default: look for
# one AMF_*HEIGHT*.csv file directly inside --fluxnet_dir.
parser.add_argument('--height_file', action='store', default=None)

args = parser.parse_args()

RD = 287.05   # J/(kg K), specific gas constant for dry air
CP = 1004.0   # J/(kg K), specific heat of air at constant pressure
K = 0.4       # von Karman constant
G = 9.81      # m/s2
DEG_M = 111320.   # meters per degree of latitude


##############################################################
# Site discovery and metadata
##############################################################

def find_file(directory, pattern):
    """Find exactly one file in a directory matching a glob pattern.

    Parameters:
    directory (str): Directory to search in.
    pattern (str): Glob pattern to match files against.

    Returns:
    str: Path of the single matching file.
    """
    matches = glob.glob(os.path.join(directory, pattern))
    assert len(matches) == 1, (
        f"Expected exactly one file matching '{pattern}' in {directory}, "
        f"found {len(matches)}.")
    return matches[0]


def discover_sites(fluxnet_dir, base_dir, sites=None):
    """Find FLUXNET and BASE-BADM directories for each requested site.

    Parameters:
    fluxnet_dir (str): Directory containing one subfolder per site of
        AmeriFlux FLUXNET exports.
    base_dir (str): Directory containing one subfolder per site of AmeriFlux
        BASE-BADM exports.
    sites (list, optional): Site IDs to restrict to. Default: every site
        found in fluxnet_dir.

    Returns:
    dict: Mapping of site ID to a dict with keys 'fluxnet_dir' and 'base_dir'.
    """
    fluxnet_site_dirs = glob.glob(os.path.join(fluxnet_dir, 'AMF_*_FLUXNET_*'))
    site_info = {}
    for site_dir in fluxnet_site_dirs:
        name = os.path.basename(site_dir)
        site = name.split('_FLUXNET_')[0][len('AMF_'):]
        if sites is not None and site not in sites:
            continue
        base_site_dir = find_file(base_dir, f'AMF_{site}_BASE-BADM_*')
        site_info[site] = {'fluxnet_dir': site_dir, 'base_dir': base_site_dir}

    if sites is not None:
        missing = set(sites) - set(site_info)
        assert not missing, f"Could not find FLUXNET data for site(s): {missing}"
    return site_info


def parse_site_location(bif_path):
    """Parse a site's latitude and longitude from its BIF metadata file.

    Parameters:
    bif_path (str): Path to the site's FLUXNET BIF csv.

    Returns:
    tuple: (latitude, longitude) in decimal degrees.
    """
    bif = pd.read_csv(bif_path)
    loc = bif[bif['VARIABLE_GROUP'] == 'LOCATION'].set_index('VARIABLE')['DATAVALUE']
    return float(loc['LOCATION_LAT']), float(loc['LOCATION_LONG'])


def parse_canopy_height(bif_path):
    """Parse a site's canopy height from its BIF metadata file.

    Prefers an entry whose HEIGHTC_STATISTIC is 'Mean'; falls back to the
    last reported HEIGHTC value otherwise.

    Parameters:
    bif_path (str): Path to the site's FLUXNET BIF csv.

    Returns:
    float: Canopy height, in meters.
    """
    bif = pd.read_csv(bif_path)
    heightc = bif[(bif['VARIABLE_GROUP'] == 'HEIGHTC') & (bif['VARIABLE'] == 'HEIGHTC')]
    assert len(heightc) > 0, f"No HEIGHTC entry found in {bif_path}."
    heights = heightc.set_index('GROUP_ID')['DATAVALUE'].astype(float)

    stats = bif[(bif['VARIABLE_GROUP'] == 'HEIGHTC') & (bif['VARIABLE'] == 'HEIGHTC_STATISTIC')]
    mean_groups = stats.loc[stats['DATAVALUE'] == 'Mean', 'GROUP_ID']
    mean_groups = [g for g in mean_groups if g in heights.index]

    if mean_groups:
        return heights[mean_groups[0]]
    return heights.iloc[-1]


def parse_instrument_height(bifvarinfo_path, varname='USTAR'):
    """Parse the measurement height of an instrument/variable from a site's
    BIFVARINFO metadata file.

    Parameters:
    bifvarinfo_path (str): Path to the site's AmeriFlux BIFVARINFO csv.
    varname (str): AmeriFlux variable name to look up the instrument height for.

    Returns:
    float: Instrument height above ground, in meters.
    """
    info = pd.read_csv(bifvarinfo_path)
    varname_rows = info[(info['VARIABLE'] == 'VAR_INFO_VARNAME')
                         & (info['DATAVALUE'] == varname)]
    assert len(varname_rows) > 0, (
        f"No variable info found for '{varname}' in {bifvarinfo_path}.")
    group_id = varname_rows['GROUP_ID'].iloc[0]

    height_rows = info[(info['GROUP_ID'] == group_id) & (info['VARIABLE'] == 'VAR_INFO_HEIGHT')]
    assert len(height_rows) > 0, (
        f"No instrument height found for '{varname}' in {bifvarinfo_path}.")
    return float(height_rows['DATAVALUE'].iloc[0])


def parse_instrument_height_global(height_file, site, varname='USTAR'):
    """Parse the measurement height of an instrument/variable from
    AmeriFlux's global measurement-height summary (downloaded over FTP by
    download_site_data.py), used when a site's FLUXNET export has no
    BIFVARINFO file of its own.

    Parameters:
    height_file (str): Path to the global measurement-height csv.
    site (str): Site ID.
    varname (str): AmeriFlux variable name to look up the instrument height for.

    Returns:
    float: Most recently reported instrument height above ground, in meters.
    """
    info = pd.read_csv(height_file)
    info['Variable'] = info['Variable'].str.replace('_PI_PI', '_PI', regex=False)
    rows = info[(info['Site_ID'] == site) & (info['Variable'] == varname)]
    assert len(rows) > 0, (
        f"No instrument height found for '{varname}' at site {site} in "
        f"{height_file}.")
    return float(rows.sort_values('Start_Date')['Height'].iloc[-1])


def load_site_metadata(site_dir, site, height_file=None):
    """Load the static site metadata (location, canopy height, measurement
    height) needed to run FFP_climatology.

    Parameters:
    site_dir (str): Path to the site's AmeriFlux export directory.
    site (str): Site ID.
    height_file (str, optional): Path to AmeriFlux's global
        measurement-height csv, used only if site_dir has no BIFVARINFO file.

    Returns:
    dict: Keys 'lat', 'lon', 'canopy_height', 'tower_height', 'zm'.
    """
    bif_path = find_file(site_dir, f'AMF_{site}_FLUXNET_BIF_*.csv')
    bifvarinfo_matches = glob.glob(
        os.path.join(site_dir, f'AMF_{site}_FLUXNET_BIFVARINFO_H?_*.csv'))

    lat, lon = parse_site_location(bif_path)
    canopy_height = parse_canopy_height(bif_path)
    if bifvarinfo_matches:
        tower_height = parse_instrument_height(bifvarinfo_matches[0], varname='USTAR')
    else:
        assert height_file is not None, (
            f"Site {site}: no FLUXNET BIFVARINFO file found in {site_dir}, "
            f"and no --height_file fallback was given.")
        tower_height = parse_instrument_height_global(height_file, site, varname='USTAR')

    # Displacement height, estimated as 2/3 of canopy height (a standard
    # approximation used when it has not been measured directly).
    displacement_height = 0.67 * canopy_height
    zm = tower_height - displacement_height
    assert zm > 0, (
        f"Site {site}: measurement height ({tower_height} m) is below the "
        f"estimated displacement height ({displacement_height:.1f} m).")

    return {'lat': lat, 'lon': lon, 'canopy_height': canopy_height,
            'tower_height': tower_height, 'zm': zm}


##############################################################
# Half-hourly data loading
##############################################################

def load_fluxmet(site_dir, site):
    """Load the half-hourly (or hourly) FLUXNET meteorological/flux data
    needed to compute footprint inputs.

    Parameters:
    site_dir (str): Path to the site's FLUXNET export directory.
    site (str): Site ID.

    Returns:
    pd.DataFrame: Indexed by timestamp, with columns TA_F, PA_F, WS_F, WD,
        USTAR, NIGHT, H (H_CORR with H_F_MDS used to fill gaps).
    """
    path = find_file(site_dir, f'AMF_{site}_FLUXNET_FLUXMET_H?_*.csv')
    cols = ['TIMESTAMP_START', 'TA_F', 'PA_F', 'WS_F', 'WD', 'USTAR', 'NIGHT',
            'H_CORR', 'H_F_MDS']
    df = pd.read_csv(path, usecols=cols, na_values=[-9999])
    df['TIMESTAMP_START'] = pd.to_datetime(df['TIMESTAMP_START'], format='%Y%m%d%H%M')
    df['H'] = df['H_CORR'].fillna(df['H_F_MDS'])
    df = df.set_index('TIMESTAMP_START').drop(columns=['H_CORR', 'H_F_MDS'])
    return df


def load_base_sigmav(base_dir, site):
    """Load the half-hourly lateral wind standard deviation (V_SIGMA) from a
    site's BASE data, since FLUXNET does not provide it.

    Parameters:
    base_dir (str): Path to the site's BASE-BADM export directory.
    site (str): Site ID.

    Returns:
    pd.DataFrame: Indexed by timestamp, with a single column V_SIGMA.
    """
    path = find_file(base_dir, f'AMF_{site}_BASE_H?_*.csv')
    header = pd.read_csv(path, skiprows=2, nrows=0).columns
    sigma_cols = [c for c in header if re.fullmatch(r'V_SIGMA(_\d+_\d+_\d+)?', c)]
    assert sigma_cols, f"No V_SIGMA variable found in {path}."

    df = pd.read_csv(path, skiprows=2, usecols=['TIMESTAMP_START'] + sigma_cols,
                      na_values=[-9999])
    df['TIMESTAMP_START'] = pd.to_datetime(df['TIMESTAMP_START'], format='%Y%m%d%H%M')
    df = df.set_index('TIMESTAMP_START')
    df['V_SIGMA'] = df[sigma_cols].bfill(axis=1).iloc[:, 0]
    return df[['V_SIGMA']]


##############################################################
# Footprint inputs
##############################################################

def compute_obukhov_length(df):
    """Compute the Obukhov length from friction velocity, sensible heat flux,
    air temperature and pressure, using Monin-Obukhov similarity theory.
    FLUXNET/BASE do not provide the Obukhov length directly.

    Parameters:
    df (pd.DataFrame): Must contain columns TA_F (deg C), PA_F (kPa), USTAR
        (m/s) and H (sensible heat flux, W/m2).

    Returns:
    pd.Series: Obukhov length, in meters.
    """
    t_k = df['TA_F'] + 273.15
    rho = (df['PA_F'] * 1000.) / (RD * t_k)
    with np.errstate(divide='ignore', invalid='ignore'):
        ol = -(df['USTAR'] ** 3 * rho * CP * t_k) / (K * G * df['H'])
    return ol


def build_footprint_inputs(df, zm, day_blh, night_blh):
    """Assemble and validate the per-half-hour inputs FFP_climatology needs,
    dropping half-hours with missing or physically invalid values.

    Parameters:
    df (pd.DataFrame): Half-hourly data, with FLUXNET columns joined to
        V_SIGMA from BASE.
    zm (float): Measurement height above the displacement height, in meters.
    day_blh (float): Boundary-layer height assumed for daytime half-hours.
    night_blh (float): Boundary-layer height assumed for nighttime half-hours.

    Returns:
    pd.DataFrame: Indexed by timestamp, with columns ustar, sigmav, umean,
        wind_dir, ol, h - one row per valid half-hour.
    """
    ol = compute_obukhov_length(df)
    h = np.where(df['NIGHT'] == 1, night_blh, day_blh)

    required = df[['TA_F', 'PA_F', 'H', 'USTAR', 'WD', 'WS_F']].notna().all(axis=1)
    valid = (
        required
        & df['V_SIGMA'].notna()
        & (df['V_SIGMA'] > 0)
        & (df['USTAR'] > 0.1)
        & (df['WS_F'] > 0)
        & df['WD'].between(0, 360)
        & (ol != 0)
        & ((zm / ol) > -15.5)
    )

    inputs = pd.DataFrame({
        'ustar': df['USTAR'], 'sigmav': df['V_SIGMA'], 'umean': df['WS_F'],
        'wind_dir': df['WD'], 'ol': ol, 'h': h,
    }, index=df.index)
    return inputs[valid]


##############################################################
# Daily footprint climatology
##############################################################

def local_xy_to_lonlat(x, y, lat0, lon0):
    """Convert local east/north offsets from a tower (in meters) to
    longitude/latitude, using a flat-earth approximation valid at the
    sub-kilometer scale of a flux footprint.

    Parameters:
    x (array-like): Eastward offsets from the tower, in meters.
    y (array-like): Northward offsets from the tower, in meters.
    lat0 (float): Tower latitude, in decimal degrees.
    lon0 (float): Tower longitude, in decimal degrees.

    Returns:
    tuple: (longitudes, latitudes), in decimal degrees.
    """
    lat = lat0 + np.asarray(y) / DEG_M
    lon = lon0 + np.asarray(x) / (DEG_M * np.cos(np.radians(lat0)))
    return lon, lat


def compute_daily_footprints(day_inputs, zm, rs, domain, cellsize, lat0, lon0):
    """Compute one day's footprint climatology and extract its source-area
    contours as georeferenced polygons.

    Parameters:
    day_inputs (pd.DataFrame): Output of build_footprint_inputs, restricted
        to a single day's valid half-hours.
    zm (float): Measurement height above the displacement height, in meters.
    rs (list): Source area contours to extract (fractions of 1).
    domain (float): Half-width of the square footprint domain, in meters.
    cellsize (float): Footprint grid cell size, in meters.
    lat0 (float): Tower latitude, in decimal degrees.
    lon0 (float): Tower longitude, in decimal degrees.

    Returns:
    list: One dict per successfully extracted contour, with keys 'rs',
        'n_halfhours', 'area_m2', 'geometry' (shapely Polygon, EPSG:4326).
    """
    result = FFP_climatology(
        zm=zm, z0=None, umean=list(day_inputs['umean']),
        h=list(day_inputs['h']), ol=list(day_inputs['ol']),
        sigmav=list(day_inputs['sigmav']), ustar=list(day_inputs['ustar']),
        wind_dir=list(day_inputs['wind_dir']),
        domain=[-domain, domain, -domain, domain], dx=cellsize, dy=cellsize,
        rs=rs, crop=True, fig=False, verbosity=0)

    rows = []
    for level, xr, yr in zip(result['rs'], result['xr'], result['yr']):
        if xr is None:
            continue
        local_poly = Polygon(zip(xr, yr))
        lon, lat = local_xy_to_lonlat(xr, yr, lat0, lon0)
        rows.append({'rs': level, 'n_halfhours': result['n'],
                     'area_m2': local_poly.area,
                     'geometry': Polygon(zip(lon, lat))})
    return rows


def process_site(site, site_info, args):
    """Compute daily footprint climatologies for every valid day within the
    requested growing-season window, across a site's full record.

    Parameters:
    site (str): Site ID.
    site_info (dict): Dict with keys 'fluxnet_dir' and 'base_dir'.
    args (argparse.Namespace): Parsed command-line arguments.

    Returns:
    gpd.GeoDataFrame: One row per site-day-contour, in EPSG:4326.
    """
    meta = load_site_metadata(site_info['fluxnet_dir'], site, args.height_file)
    fluxmet = load_fluxmet(site_info['fluxnet_dir'], site)
    sigmav = load_base_sigmav(site_info['base_dir'], site)

    df = fluxmet.join(sigmav, how='left')
    df = df[df.index.dayofyear.to_series(index=df.index).between(
        args.start_doy, args.end_doy)]
    if args.start_year is not None:
        df = df[df.index.year >= args.start_year]
    if args.end_year is not None:
        df = df[df.index.year <= args.end_year]

    inputs = build_footprint_inputs(df, meta['zm'], args.day_blh, args.night_blh)
    daily_counts = inputs.groupby(inputs.index.date).size()
    valid_days = daily_counts[daily_counts >= args.min_halfhours].index

    records = []
    for date in tqdm(valid_days, desc=site):
        day_inputs = inputs[inputs.index.date == date]
        try:
            day_rows = compute_daily_footprints(
                day_inputs, meta['zm'], args.rs, args.domain, args.cellsize,
                meta['lat'], meta['lon'])
        except Exception as e:
            warnings.warn(f"{site} {date}: footprint calculation failed ({e}).")
            continue
        for row in day_rows:
            row.update({'site': site, 'date': pd.Timestamp(date)})
            records.append(row)

    gdf = gpd.GeoDataFrame(records, geometry='geometry', crs='EPSG:4326')
    return gdf[['site', 'date', 'rs', 'n_halfhours', 'area_m2', 'geometry']]


if __name__ == '__main__':
    os.makedirs(args.out_dir, exist_ok=True)
    site_info = discover_sites(args.fluxnet_dir, args.base_dir, args.sites)

    if args.height_file is None:
        height_matches = glob.glob(os.path.join(args.fluxnet_dir, 'AMF_*HEIGHT*.csv'))
        if len(height_matches) == 1:
            args.height_file = height_matches[0]
            print(f'Using measurement-height fallback file: {args.height_file}')

    for site, info in site_info.items():
        gdf = process_site(site, info, args)
        out_path = os.path.join(args.out_dir, f'{site}_daily_footprints.gpkg')
        gdf.to_file(out_path, driver='GPKG')
        print(f"Wrote {len(gdf)} footprint polygons for {site} to {out_path}")
