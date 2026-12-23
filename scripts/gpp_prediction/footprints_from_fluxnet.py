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

# Minimum number of valid near-neutral half-hours required, within a given
# year, to trust that year's aerodynamic canopy height estimate (used only
# as a fallback for sites missing a measured HEIGHTC in their BIF).
parser.add_argument('--min_canopy_halfhours', action='store', type=int, default=200)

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
        Sites missing any required file (BIF, BIFVARINFO, FLUXNET FLUXMET or
        BASE-BADM/BASE) are skipped, with a warning.
    """
    fluxnet_site_dirs = glob.glob(os.path.join(fluxnet_dir, 'AMF_*_FLUXNET_*'))
    site_info = {}
    incomplete = []
    for site_dir in fluxnet_site_dirs:
        name = os.path.basename(site_dir)
        site = name.split('_FLUXNET_')[0][len('AMF_'):]
        if sites is not None and site not in sites:
            continue

        bif = glob.glob(os.path.join(site_dir, f'AMF_{site}_FLUXNET_BIF_*.csv'))
        bifvarinfo = glob.glob(os.path.join(site_dir, f'AMF_{site}_FLUXNET_BIFVARINFO_H?_*.csv'))
        fluxmet = glob.glob(os.path.join(site_dir, f'AMF_{site}_FLUXNET_FLUXMET_H?_*.csv'))
        base_site_dirs = glob.glob(os.path.join(base_dir, f'AMF_{site}_BASE-BADM_*'))
        if (len(bif) != 1 or len(bifvarinfo) != 1 or len(fluxmet) != 1
                or len(base_site_dirs) != 1):
            incomplete.append(site)
            continue

        base = glob.glob(os.path.join(base_site_dirs[0], f'AMF_{site}_BASE_H?_*.csv'))
        if len(base) != 1:
            incomplete.append(site)
            continue

        site_info[site] = {'fluxnet_dir': site_dir, 'base_dir': base_site_dirs[0]}

    if incomplete:
        warnings.warn(
            f"Skipping site(s) missing required BIF/BIFVARINFO/FLUXNET/"
            f"BASE-BADM files: {sorted(incomplete)}.")

    if sites is not None:
        missing = set(sites) - set(site_info)
        assert not missing, f"Could not find complete FLUXNET/BASE data for site(s): {missing}"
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
    bifvarinfo_path (str): Path to the site's FLUXNET BIFVARINFO csv.
    varname (str): FLUXNET variable name to look up the instrument height for.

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


def load_site_metadata(site_dir, site):
    """Load the static site metadata (location, measurement height) needed to
    run FFP_climatology. Canopy height (and the resulting zm) is resolved
    separately, by resolve_canopy_heights, since it may vary by year.

    Parameters:
    site_dir (str): Path to the site's FLUXNET export directory.
    site (str): Site ID.

    Returns:
    dict: Keys 'lat', 'lon', 'tower_height'.
    """
    bif_path = find_file(site_dir, f'AMF_{site}_FLUXNET_BIF_*.csv')
    bifvarinfo_path = find_file(site_dir, f'AMF_{site}_FLUXNET_BIFVARINFO_H?_*.csv')

    lat, lon = parse_site_location(bif_path)
    tower_height = parse_instrument_height(bifvarinfo_path, varname='USTAR')

    return {'lat': lat, 'lon': lon, 'tower_height': tower_height}


def estimate_aerodynamic_canopy_height(fluxmet, tower_height, min_halfhours,
                                        alpha1=0.1, alpha2=0.6):
    """Estimate aerodynamic canopy height per year from half-hourly wind and
    turbulence data, following Pennypacker and Baldocchi (2015, Boundary-
    Layer Meteorology 158(2), 165-182). Used as a fallback for sites with no
    measured canopy height in their BIF metadata.

    The method rearranges the near-neutral Monin-Obukhov logarithmic wind
    profile, with roughness length z0 = alpha1*ha and displacement height
    d = alpha2*ha, to solve directly for the aerodynamic canopy height ha:

        ha = lambda_rs * z / (lambda_rs*alpha2 + alpha1*exp(k*Uz/u*))

    lambda_rs (1.25 vs. 1.00) depends on whether the tower is close to the
    canopy top (z <= 1.5*ha), which is resolved with a two-pass estimate: a
    first pass assuming lambda_rs=1.0 picks lambda_rs for the final pass.

    Parameters:
    fluxmet (pd.DataFrame): Half-hourly data with columns TA_F, PA_F, H,
        USTAR, WS_F (as loaded by load_fluxmet).
    tower_height (float): Measurement height above ground, in meters.
    min_halfhours (int): Minimum valid near-neutral half-hours required
        within a year to trust that year's estimate.
    alpha1 (float): z0/ha ratio (classical model default 0.1).
    alpha2 (float): d/ha ratio (classical model default 0.6).

    Returns:
    dict: Mapping of year to estimated aerodynamic canopy height, in meters,
        for years with at least min_halfhours valid half-hours.
    """
    ol = compute_obukhov_length(fluxmet)
    valid = (
        fluxmet['USTAR'].notna() & (fluxmet['USTAR'] > 0.1)
        & fluxmet['WS_F'].notna() & (fluxmet['WS_F'] > 0)
        & ol.notna() & (ol != 0)
        & ((tower_height / ol).abs() < 0.1)
    )
    uz = fluxmet.loc[valid, 'WS_F']
    ustar = fluxmet.loc[valid, 'USTAR']
    exponent = np.exp(K * uz / ustar)

    def solve(lambda_rs):
        return lambda_rs * tower_height / (lambda_rs * alpha2 + alpha1 * exponent)

    heights = {}
    for year, exponent_year in exponent.groupby(exponent.index.year):
        if len(exponent_year) < min_halfhours:
            warnings.warn(
                f"Only {len(exponent_year)} valid near-neutral half-hours in "
                f"{year} (need {min_halfhours}); skipping aerodynamic canopy "
                f"height estimate for that year.")
            continue
        first_pass = solve(1.0)[exponent_year.index]
        lambda_rs = 1.25 if tower_height <= 1.5 * first_pass.median() else 1.00
        heights[year] = solve(lambda_rs)[exponent_year.index].median()

    return heights


def resolve_canopy_heights(site_dir, site, fluxmet, tower_height, min_halfhours):
    """Resolve a site's canopy height for each year of its record, preferring
    the measured HEIGHTC value from BIF metadata and falling back to the
    aerodynamic estimate of Pennypacker and Baldocchi (2015) when it is
    missing.

    Parameters:
    site_dir (str): Path to the site's FLUXNET export directory.
    site (str): Site ID.
    fluxmet (pd.DataFrame): Half-hourly data, as loaded by load_fluxmet.
    tower_height (float): Measurement height above ground, in meters.
    min_halfhours (int): Minimum valid near-neutral half-hours required
        within a year to trust an aerodynamic estimate for that year.

    Returns:
    dict: Mapping of year to canopy height, in meters.
    """
    bif_path = find_file(site_dir, f'AMF_{site}_FLUXNET_BIF_*.csv')
    try:
        canopy_height = parse_canopy_height(bif_path)
        return {year: canopy_height for year in fluxmet.index.year.unique()}
    except AssertionError:
        warnings.warn(
            f"{site}: no HEIGHTC entry in BIF metadata; falling back to "
            f"aerodynamic canopy height estimates (Pennypacker & Baldocchi, "
            f"2015).")
        heights = estimate_aerodynamic_canopy_height(
            fluxmet, tower_height, min_halfhours)
        assert heights, (
            f"{site}: could not estimate aerodynamic canopy height for any "
            f"year (insufficient near-neutral half-hours).")
        return heights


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

def compute_air_density(df):
    """Compute dry-air density from temperature and pressure.

    Parameters:
    df (pd.DataFrame): Must contain columns TA_F (deg C) and PA_F (kPa).

    Returns:
    pd.Series: Air density, in kg/m3.
    """
    t_k = df['TA_F'] + 273.15
    return (df['PA_F'] * 1000.) / (RD * t_k)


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
    rho = compute_air_density(df)
    with np.errstate(divide='ignore', invalid='ignore'):
        ol = -(df['USTAR'] ** 3 * rho * CP * t_k) / (K * G * df['H'])
    return ol


def estimate_sigmav(df, h):
    """Estimate the lateral wind standard deviation (sigma_v) from similarity
    theory, following the AERMOD formulation (Cimorelli et al., 2005). Used
    as a fallback for sites whose BASE data has no V_SIGMA variable at all.

    Combines a mechanical (shear-driven) term that scales with friction
    velocity under Monin-Obukhov surface-layer similarity, and a convective
    term that scales with the Deardorff (1970) convective velocity scale w*,
    derived from free-convection similarity using the kinematic sensible heat
    flux and boundary-layer height:

        sigma_v^2 = 3.6*u*^2 + 0.35*w*^2
        w* = (g/T * (H/(rho*Cp)) * zi)^(1/3)   [H > 0, i.e. unstable; else 0]

    The result is clipped to AERMOD's own default minimum of 0.2 m/s.

    Parameters:
    df (pd.DataFrame): Half-hourly data with columns TA_F (deg C), PA_F (kPa),
        USTAR (m/s), H (sensible heat flux, W/m2).
    h (array-like): Assumed boundary-layer height for each half-hour (e.g.
        day_blh for unstable/daytime, night_blh for stable/nighttime), in
        meters, indexed like df.

    Returns:
    pd.Series: Estimated lateral wind standard deviation, in m/s.
    """
    t_k = df['TA_F'] + 273.15
    rho = compute_air_density(df)
    kinematic_h = df['H'] / (rho * CP)
    w_star_cubed = (G / t_k) * kinematic_h * h
    w_star = np.where(w_star_cubed > 0, np.cbrt(w_star_cubed), 0.0)
    sigma_v = np.sqrt(3.6 * df['USTAR'] ** 2 + 0.35 * w_star ** 2)
    return pd.Series(sigma_v, index=df.index).clip(lower=0.2)


def build_footprint_inputs(df, zm, day_blh, night_blh):
    """Assemble and validate the per-half-hour inputs FFP_climatology needs,
    dropping half-hours with missing or physically invalid values.

    Parameters:
    df (pd.DataFrame): Half-hourly data, with FLUXNET columns joined to
        V_SIGMA from BASE when available. If V_SIGMA is absent entirely
        (site's BASE data has no such variable), it is estimated via
        similarity theory (see estimate_sigmav).
    zm (pd.Series): Measurement height above the displacement height, in
        meters, indexed like df (may vary by year when canopy height is
        resolved per year).
    day_blh (float): Boundary-layer height assumed for daytime half-hours.
    night_blh (float): Boundary-layer height assumed for nighttime half-hours.

    Returns:
    pd.DataFrame: Indexed by timestamp, with columns ustar, sigmav, umean,
        wind_dir, ol, h, zm - one row per valid half-hour.
    """
    ol = compute_obukhov_length(df)
    h = np.where(df['NIGHT'] == 1, night_blh, day_blh)

    if 'V_SIGMA' not in df.columns:
        df = df.assign(V_SIGMA=estimate_sigmav(df, h))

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
        'wind_dir': df['WD'], 'ol': ol, 'h': h, 'zm': zm,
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
    meta = load_site_metadata(site_info['fluxnet_dir'], site)
    fluxmet = load_fluxmet(site_info['fluxnet_dir'], site)
    try:
        sigmav = load_base_sigmav(site_info['base_dir'], site)
    except AssertionError:
        warnings.warn(
            f"{site}: no V_SIGMA variable in BASE data; falling back to a "
            f"similarity-theory estimate of lateral wind standard deviation "
            f"(AERMOD formulation, Cimorelli et al., 2005).")
        sigmav = None

    canopy_heights = resolve_canopy_heights(
        site_info['fluxnet_dir'], site, fluxmet, meta['tower_height'],
        args.min_canopy_halfhours)

    # Displacement height, estimated as 2/3 of canopy height (a standard
    # approximation used when it has not been measured directly), applied
    # per year since canopy height (and thus zm) may vary by year when it is
    # estimated aerodynamically.
    zm_by_year = {}
    for year, canopy_height in canopy_heights.items():
        zm = meta['tower_height'] - 0.67 * canopy_height
        if zm <= 0:
            warnings.warn(
                f"{site} {year}: measurement height ({meta['tower_height']} m) "
                f"is below the estimated displacement height; skipping year.")
            continue
        zm_by_year[year] = zm
    assert zm_by_year, f"{site}: no year has a usable canopy height/zm."

    df = fluxmet.join(sigmav, how='left') if sigmav is not None else fluxmet.copy()
    df = df[df.index.year.isin(zm_by_year)]
    df = df[df.index.dayofyear.to_series(index=df.index).between(
        args.start_doy, args.end_doy)]
    if args.start_year is not None:
        df = df[df.index.year >= args.start_year]
    if args.end_year is not None:
        df = df[df.index.year <= args.end_year]

    zm_series = pd.Series(df.index.year, index=df.index).map(zm_by_year)
    inputs = build_footprint_inputs(df, zm_series, args.day_blh, args.night_blh)
    daily_counts = inputs.groupby(inputs.index.date).size()
    valid_days = daily_counts[daily_counts >= args.min_halfhours].index

    records = []
    for date in tqdm(valid_days, desc=site):
        day_inputs = inputs[inputs.index.date == date]
        try:
            day_rows = compute_daily_footprints(
                day_inputs, day_inputs['zm'].iloc[0], args.rs, args.domain,
                args.cellsize, meta['lat'], meta['lon'])
        except Exception as e:
            warnings.warn(f"{site} {date}: footprint calculation failed ({e}).")
            continue
        for row in day_rows:
            row.update({'site': site, 'date': pd.Timestamp(date)})
            records.append(row)

    assert records, (
        f"{site}: no days produced a successful footprint calculation (found "
        f"{len(valid_days)} day(s) with >= {args.min_halfhours} half-hours of "
        f"required variables, but every footprint calculation on those days "
        f"failed; see warnings above).")

    gdf = gpd.GeoDataFrame(records, geometry='geometry', crs='EPSG:4326')
    return gdf[['site', 'date', 'rs', 'n_halfhours', 'area_m2', 'geometry']]


if __name__ == '__main__':
    os.makedirs(args.out_dir, exist_ok=True)
    site_info = discover_sites(args.fluxnet_dir, args.base_dir, args.sites)

    for site, info in site_info.items():
        try:
            gdf = process_site(site, info, args)
        except AssertionError as e:
            warnings.warn(f"{site}: skipping site ({e}).")
            continue
        out_path = os.path.join(args.out_dir, f'{site}_daily_footprints.gpkg')
        gdf.to_file(out_path, driver='GPKG')
        print(f"Wrote {len(gdf)} footprint polygons for {site} to {out_path}")
