import argparse
import glob
import os
import re
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.mask
from tqdm import tqdm

##############################################################
# Parse arguments
##############################################################

parser = argparse.ArgumentParser(
    description='Options for computing daily footprint-weighted NIRvP from '
                'HLS NIRv/Fmask rasters, MODIS PAR, and flux footprint '
                'climatologies.')

# Directory containing one subfolder per site of downloaded HLS NIRv/Fmask
# rasters and MODIS PAR, as written by download_nirvp.py.
parser.add_argument('--nirvp_dir', '-n', action='store',
                     default='../../Data/AmeriFlux/nirv_par')

# Directory containing one footprint file per site (<SITE>_daily_footprints.gpkg),
# as written by footprints_from_fluxnet.py.
parser.add_argument('--footprints_dir', '-f', action='store',
                     default='../../Data/AmeriFlux/footprints')

# Directory to write one footprint-weighted NIRvP CSV per site into.
parser.add_argument('--out_dir', '-o', action='store',
                     default='../../Data/AmeriFlux/nirvp_footprint_series')

# Site IDs to process (e.g. US-Ha1 CA-TPD). Default: every site with both
# downloaded NIRv/PAR data and a footprint file.
parser.add_argument('--sites', '-s', action='store', nargs='+', default=None)

# First and last day of year (inclusive) to compute footprint-weighted NIRvP
# for, each year. Defaults to roughly May 1 - Oct 31 (growing season),
# matching footprints_from_fluxnet.py and download_nirvp.py.
parser.add_argument('--start_doy', '-D', action='store', type=int, default=121)
parser.add_argument('--end_doy', '-E', action='store', type=int, default=304)

# First and last calendar years (inclusive) to compute footprint-weighted
# NIRvP for. Default: every year available in each site's footprint file.
parser.add_argument('--start_year', '-Y', action='store', type=int, default=None)
parser.add_argument('--end_year', '-Z', action='store', type=int, default=None)

# HLS Fmask bits treated as invalid/masked: 0=cirrus, 1=cloud,
# 2=adjacent to cloud/shadow, 3=cloud shadow, 4=snow/ice. Bit 5 (water) and
# bits 6-7 (aerosol level) are left unmasked by default.
parser.add_argument('--fmask_invalid_bits', action='store', nargs='+', type=int,
                     default=[0, 1, 2, 3, 4])

args = parser.parse_args()


##############################################################
# Site discovery
##############################################################

def discover_sites(nirvp_dir, footprints_dir, sites=None):
    """Find sites with both downloaded NIRv/PAR data and a footprint file.

    Parameters:
    nirvp_dir (str): Directory containing one subfolder per site of
        downloaded HLS NIRv/Fmask rasters and MODIS PAR.
    footprints_dir (str): Directory containing one footprint file per site.
    sites (list, optional): Site IDs to restrict to. Default: every site
        found with both inputs present.

    Returns:
    dict: Mapping of site ID to a dict with keys 'nirvp_dir' and
        'footprints_path'.
    """
    nirvp_site_dirs = {
        os.path.basename(d): d
        for d in glob.glob(os.path.join(nirvp_dir, '*'))
        if os.path.isdir(d)
    }
    site_info = {}
    for site, site_dir in nirvp_site_dirs.items():
        if sites is not None and site not in sites:
            continue
        footprints_path = os.path.join(footprints_dir, f'{site}_daily_footprints.gpkg')
        if not os.path.exists(footprints_path):
            continue
        site_info[site] = {'nirvp_dir': site_dir, 'footprints_path': footprints_path}

    if sites is not None:
        missing = set(sites) - set(site_info)
        if missing != set():
            print(f"Could not find both NIRv/PAR data and a footprint file for site(s): {missing}")
    return site_info


##############################################################
# Input loading
##############################################################

def discover_nirv_files(site_dir):
    """Group a site's downloaded HLS NIRv/Fmask rasters by acquisition date.

    Parameters:
    site_dir (str): Directory of downloaded HLS rasters for one site, as
        written by download_nirvp.py.

    Returns:
    dict: Mapping of date (pd.Timestamp, normalized) to a list of raster
        paths acquired that date (usually one, more if multiple
        granules/tiles covered the domain that day).
    """
    dated = {}
    for path in glob.glob(os.path.join(site_dir, '*.tif')):
        match = re.search(r'(\d{8})T\d{6}', os.path.basename(path))
        if not match:
            warnings.warn(f"Could not parse acquisition date from {path}; skipping.")
            continue
        date = pd.Timestamp(match.group(1)).normalize()
        dated.setdefault(date, []).append(path)
    return dated


def load_par(site_dir, site):
    """Load a site's daily MODIS PAR time series.

    Parameters:
    site_dir (str): Directory of downloaded HLS/PAR data for one site.
    site (str): Site ID.

    Returns:
    pd.Series: PAR indexed by date (normalized timestamp).
    """
    path = os.path.join(site_dir, f'{site}_par.csv')
    df = pd.read_csv(path, parse_dates=['date'])
    df['date'] = df['date'].dt.normalize()
    return df.set_index('date')['PAR']


def load_footprints(footprints_path):
    """Load a site's daily footprint climatology contours.

    Parameters:
    footprints_path (str): Path to the site's <SITE>_daily_footprints.gpkg.

    Returns:
    gpd.GeoDataFrame: Columns date, rs, geometry (one row per
        site-day-contour), in EPSG:4326.
    """
    gdf = gpd.read_file(footprints_path)
    gdf['date'] = pd.to_datetime(gdf['date']).dt.normalize()
    return gdf


def filter_footprints(gdf, start_doy, end_doy, start_year, end_year):
    """Restrict a site's footprint rows to the requested day-of-year window
    and calendar year range.

    Parameters:
    gdf (gpd.GeoDataFrame): Output of load_footprints.
    start_doy (int): First day of year (inclusive) to keep.
    end_doy (int): Last day of year (inclusive) to keep.
    start_year (int, optional): First calendar year (inclusive) to keep.
        Default: no lower bound.
    end_year (int, optional): Last calendar year (inclusive) to keep.
        Default: no upper bound.

    Returns:
    gpd.GeoDataFrame: Filtered rows.
    """
    keep = gdf['date'].dt.dayofyear.between(start_doy, end_doy)
    if start_year is not None:
        keep &= gdf['date'].dt.year >= start_year
    if end_year is not None:
        keep &= gdf['date'].dt.year <= end_year
    return gdf[keep]


##############################################################
# Footprint-weighted NIRvP
##############################################################

def compute_annulus_geometries(day_gdf):
    """Split a day's nested footprint contours into non-overlapping annuli,
    each carrying the incremental share of total footprint weight between
    consecutive contours.

    Parameters:
    day_gdf (gpd.GeoDataFrame): One site-day's footprint rows (columns rs,
        geometry), one row per contour level available that day.

    Returns:
    list: (weight, geometry) pairs - weight is the fraction of total
        footprint weight held by that annulus (e.g. 0.1 for the ring between
        the 50% and 60% contours), geometry is the annulus itself (in
        EPSG:4326).
    """
    polys = dict(zip(day_gdf['rs'], day_gdf['geometry']))
    annuli = []
    prev_geom, prev_rs = None, 0.0
    for rs in sorted(polys):
        geom = polys[rs]
        annulus = geom if prev_geom is None else geom.difference(prev_geom)
        if not annulus.is_empty:
            annuli.append((rs - prev_rs, annulus))
        prev_geom, prev_rs = geom, rs
    return annuli


def fmask_valid(fmask, invalid_bits):
    """Build a boolean validity mask from raw HLS Fmask values.

    Parameters:
    fmask (np.ndarray): Raw Fmask byte values.
    invalid_bits (list): Bit positions that mark a pixel invalid if set.

    Returns:
    np.ndarray: Boolean array, True where the pixel is valid.
    """
    fmask = fmask.astype(np.uint8)
    invalid = np.zeros(fmask.shape, dtype=bool)
    for bit in invalid_bits:
        invalid |= ((fmask >> bit) & 1).astype(bool)
    return ~invalid


def annulus_mean_nirv(tif_paths, geom_4326, invalid_bits):
    """Compute the mean valid NIRv value within an annulus, across however
    many rasters (granules/tiles) cover a given day.

    Parameters:
    tif_paths (list): Paths to that day's NIRv/Fmask rasters (band 1 NIRv,
        band 2 Fmask), in their own native projections.
    geom_4326 (shapely geometry): Annulus geometry, in EPSG:4326.
    invalid_bits (list): Fmask bit positions that mark a pixel invalid.

    Returns:
    tuple: (mean NIRv, number of valid pixels contributing to it). Mean is
        NaN and count is 0 if no valid pixels were found.
    """
    total_sum, total_count = 0.0, 0
    for path in tif_paths:
        with rasterio.open(path) as src:
            geom_proj = gpd.GeoSeries([geom_4326], crs='EPSG:4326').to_crs(src.crs).iloc[0]
            if geom_proj.is_empty:
                continue
            try:
                out_image = rasterio.mask.mask(src, [geom_proj], crop=True, filled=False)[0]
            except ValueError:
                continue  # annulus does not overlap this raster

            nirv, fmask = out_image[0], out_image[1]
            valid = (fmask_valid(np.ma.filled(fmask, 255), invalid_bits)
                     & ~np.ma.getmaskarray(fmask) & ~np.ma.getmaskarray(nirv))
            vals = np.ma.filled(nirv, np.nan)[valid]
            vals = vals[np.isfinite(vals)]
            total_sum += vals.sum()
            total_count += vals.size

    if total_count == 0:
        return np.nan, 0
    return total_sum / total_count, total_count


def compute_day_footprint_nirvp(tif_paths, par_value, annuli, invalid_bits):
    """Compute one day's footprint-weighted NIRvP.

    Each annulus contributes its share of total footprint weight (e.g. 0.1
    for the 50-60% ring) times the mean NIRv within it; these are summed
    across annuli and multiplied by the day's PAR (assumed uniform over the
    small footprint domain) to give NIRvP.

    Parameters:
    tif_paths (list): That day's NIRv/Fmask raster paths.
    par_value (float): That day's mean PAR.
    annuli (list): Output of compute_annulus_geometries.
    invalid_bits (list): Fmask bit positions that mark a pixel invalid.

    Returns:
    float: Footprint-weighted NIRvP, or NaN if no annulus had valid pixels.
    """
    if pd.isna(par_value) or not tif_paths or not annuli:
        return np.nan

    weighted_nirv, any_valid = 0.0, False
    for weight, geom in annuli:
        mean_nirv, n = annulus_mean_nirv(tif_paths, geom, invalid_bits)
        if n == 0:
            continue
        weighted_nirv += weight * mean_nirv
        any_valid = True

    return weighted_nirv * par_value if any_valid else np.nan


##############################################################
# Per-site processing
##############################################################

def process_site(site, site_info, args):
    """Compute the daily footprint-weighted NIRvP time series for one site.

    Parameters:
    site (str): Site ID.
    site_info (dict): Dict with keys 'nirvp_dir' and 'footprints_path'.
    args (argparse.Namespace): Parsed command-line arguments.

    Returns:
    pd.DataFrame: Columns date, NIRvP - one row per day with a usable
        footprint-weighted estimate.
    """
    nirv_by_date = discover_nirv_files(site_info['nirvp_dir'])
    par = load_par(site_info['nirvp_dir'], site)
    footprints = load_footprints(site_info['footprints_path'])
    footprints = filter_footprints(
        footprints, args.start_doy, args.end_doy, args.start_year, args.end_year)

    records = []
    for date, day_gdf in tqdm(footprints.groupby('date'), desc=site):
        tif_paths = nirv_by_date.get(date)
        if not tif_paths or date not in par.index or pd.isna(par.loc[date]):
            continue

        annuli = compute_annulus_geometries(day_gdf)
        value = compute_day_footprint_nirvp(
            tif_paths, par.loc[date], annuli, args.fmask_invalid_bits)
        if pd.isna(value):
            continue
        records.append({'date': date, 'NIRvP': value})

    return pd.DataFrame(records, columns=['date', 'NIRvP']).sort_values('date')


if __name__ == '__main__':
    os.makedirs(args.out_dir, exist_ok=True)
    site_info = discover_sites(args.nirvp_dir, args.footprints_dir, args.sites)

    for site, info in site_info.items():
        df = process_site(site, info, args)
        out_path = os.path.join(args.out_dir, f'{site}_nirvp_footprint.csv')
        df.to_csv(out_path, index=False)
        print(f"Wrote {len(df)} daily footprint-weighted NIRvP values for {site} to {out_path}")
