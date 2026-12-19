import argparse
import glob
import os

import ee
import pandas as pd
import requests
from tqdm import tqdm

##############################################################
# Parse arguments
##############################################################

parser = argparse.ArgumentParser(
    description='Options for downloading HLS NIRv/Fmask and MODIS PAR '
                 'aligned to AmeriFlux flux tower locations.')

# The project to run Earth Engine requests under. You may be prompted to
# authenticate the first time.
parser.add_argument('--project', '-p', action='store', required=True)

# Directory containing one subfolder per site of AmeriFlux FLUXNET exports
# (AMF_<SITE>_FLUXNET_*), used only to read each site's BIF metadata for its
# tower location.
parser.add_argument('--fluxnet_dir', '-f', action='store', default='../../Data/AmeriFlux')

# Directory to write one subfolder per site of downloaded rasters/PAR into.
parser.add_argument('--out_dir', '-o', action='store',
                     default='../../Data/AmeriFlux/nirv_par')

# Site IDs to process (e.g. US-Ha1 CA-TPD). Default: every site found in
# fluxnet_dir.
parser.add_argument('--sites', '-s', action='store', nargs='+', default=None)

# First and last day of year (inclusive) to download data for, each year.
# Defaults to roughly May 1 - Oct 31 (growing season), matching
# footprints_from_fluxnet.py.
parser.add_argument('--start_doy', '-D', action='store', type=int, default=121)
parser.add_argument('--end_doy', '-E', action='store', type=int, default=304)

# First and last calendar years (inclusive) to download data for.
parser.add_argument('--start_year', '-Y', action='store', type=int, required=True)
parser.add_argument('--end_year', '-Z', action='store', type=int, required=True)

# Half-width of the square domain around each tower to extract, in meters.
# Matches the --domain argument of footprints_from_fluxnet.py, so the two
# scripts can be aligned to the same extent around a tower.
parser.add_argument('--radius', '-r', action='store', type=float, default=500)

# MODIS PAR collection/bands averaged over the tower domain. MCD18C2 reports
# instantaneous PAR at several GMT times rather than a true daily total, so
# the bands matching --par_bands are averaged together as an approximation
# of daily mean PAR; pass a different collection/bands to use another
# product.
parser.add_argument('--par_collection', action='store', default='MODIS/061/MCD18C2')
parser.add_argument('--par_bands', action='store', nargs='+', default=[
    'GMT_0000_PAR', 'GMT_0300_PAR', 'GMT_0600_PAR', 'GMT_0900_PAR',
    'GMT_1200_PAR', 'GMT_1500_PAR', 'GMT_1800_PAR', 'GMT_2100_PAR'])

args = parser.parse_args()


##############################################################
# Site discovery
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


def discover_sites(fluxnet_dir, sites=None):
    """Find FLUXNET export directories for each requested site.

    Parameters:
    fluxnet_dir (str): Directory containing one subfolder per site of
        AmeriFlux FLUXNET exports.
    sites (list, optional): Site IDs to restrict to. Default: every site
        found in fluxnet_dir.

    Returns:
    dict: Mapping of site ID to its FLUXNET export directory.
    """
    fluxnet_site_dirs = glob.glob(os.path.join(fluxnet_dir, 'AMF_*_FLUXNET_*'))
    site_dirs = {}
    for site_dir in fluxnet_site_dirs:
        name = os.path.basename(site_dir)
        site = name.split('_FLUXNET_')[0][len('AMF_'):]
        if sites is not None and site not in sites:
            continue
        site_dirs[site] = site_dir

    if sites is not None:
        missing = set(sites) - set(site_dirs)
        assert not missing, f"Could not find FLUXNET data for site(s): {missing}"
    return site_dirs


def parse_site_location(site_dir, site):
    """Parse a site's latitude and longitude from its BIF metadata file.

    Parameters:
    site_dir (str): Path to the site's FLUXNET export directory.
    site (str): Site ID.

    Returns:
    tuple: (latitude, longitude) in decimal degrees.
    """
    bif_path = find_file(site_dir, f'AMF_{site}_FLUXNET_BIF_*.csv')
    bif = pd.read_csv(bif_path)
    loc = bif[bif['VARIABLE_GROUP'] == 'LOCATION'].set_index('VARIABLE')['DATAVALUE']
    return float(loc['LOCATION_LAT']), float(loc['LOCATION_LONG'])


##############################################################
# Earth Engine data access
##############################################################

def build_domain(lat, lon, radius):
    """Build the square domain around a tower to extract data for.

    The bounding box of a circular buffer of a given radius is exactly a
    square of side 2*radius, so this gives the same square half-width
    'radius' domain used by footprints_from_fluxnet.py's --domain argument.

    Parameters:
    lat (float): Tower latitude, in decimal degrees.
    lon (float): Tower longitude, in decimal degrees.
    radius (float): Half-width of the square domain, in meters.

    Returns:
    ee.Geometry: Square domain, in EPSG:4326.
    """
    return ee.Geometry.Point([lon, lat]).buffer(radius).bounds()


def get_hls_collection(domain, start_date, end_date, start_doy, end_doy):
    """Build a merged HLS L30/S30 collection with NIRv and Fmask bands.

    NIRv is computed as NDVI * NIR reflectance. Fmask is passed through
    unmasked/undecoded so it can be interpreted downstream.

    Parameters:
    domain (ee.Geometry): Square domain to restrict images to.
    start_date (str): First date (inclusive), as 'YYYY-MM-DD'.
    end_date (str): Day after the last date to include, as 'YYYY-MM-DD'.
    start_doy (int): First day of year (inclusive) to include.
    end_doy (int): Last day of year (inclusive) to include.

    Returns:
    ee.ImageCollection: Images with bands NIRv and Fmask.
    """
    def add_nirv(bands):
        def wrapped(image):
            image = image.select(bands, ['RED', 'NIR', 'Fmask'])
            nirv = ee.Image().expression(
                '((NIR - RED) / (NIR + RED)) * NIR', {
                    'NIR': image.select('NIR'), 
                    'RED': image.select('RED')
                }).rename('NIRv')
            return (ee.Image([nirv, image.select('Fmask')])
                      .copyProperties(image, ['system:time_start']))
        return wrapped

    def filtered(collection):
        return (collection
                .filterBounds(domain)
                .filterDate(start_date, end_date)
                .filter(ee.Filter.dayOfYear(start_doy, end_doy)))

    L30 = filtered(ee.ImageCollection("NASA/HLS/HLSL30/v002")).map(
        add_nirv(['B4', 'B5', 'Fmask']))
    S30 = filtered(ee.ImageCollection("NASA/HLS/HLSS30/v002")).map(
        add_nirv(['B4', 'B8A', 'Fmask']))
    return L30.merge(S30)


def get_par_collection(domain, start_date, end_date, start_doy, end_doy,
                        par_collection, par_bands):
    """Build a MODIS PAR collection averaged to a single PAR band.

    Parameters:
    domain (ee.Geometry): Square domain to restrict images to.
    start_date (str): First date (inclusive), as 'YYYY-MM-DD'.
    end_date (str): Day after the last date to include, as 'YYYY-MM-DD'.
    start_doy (int): First day of year (inclusive) to include.
    end_doy (int): Last day of year (inclusive) to include.
    par_collection (str): Earth Engine ID of the PAR image collection.
    par_bands (list): Band names to average into a single 'PAR' band.

    Returns:
    ee.ImageCollection: Images with a single band, PAR.
    """
    def add_par(image):
        par = image.select(par_bands).reduce(ee.Reducer.mean()).rename('PAR')
        return par.copyProperties(image, ['system:time_start'])

    return (ee.ImageCollection(par_collection)
              .filterBounds(domain)
              .filterDate(start_date, end_date)
              .filter(ee.Filter.dayOfYear(start_doy, end_doy))
              .map(add_par))


def download_image(image, domain, out_path):
    """Download a single Earth Engine image, clipped to a domain, to disk,
    using the image's own native projection.

    Parameters:
    image (ee.Image): Image to download. Must have a band named 'Fmask',
        whose native projection is used for the download grid.
    domain (ee.Geometry): Region to clip/export the image to.
    out_path (str): Destination file path (format inferred from extension).
    """
    proj = image.select('Fmask').projection().getInfo()
    # getInfo() gives a 'crs' (EPSG code) key for well-known projections, but
    # falls back to a 'wkt' key for ones (e.g. some UTM zones here) that
    # aren't matched to a registered EPSG code.
    crs = proj.get('crs', proj.get('wkt'))
    url = image.getDownloadURL({
        'region': domain, 'crs': crs, 'crsTransform': proj['transform'],
        'format': 'GEO_TIFF'})
    response = requests.get(url)
    response.raise_for_status()
    with open(out_path, 'wb') as f:
        f.write(response.content)


##############################################################
# Per-site processing
##############################################################

def process_site(site, site_dir, args):
    """Download daily HLS NIRv/Fmask rasters and MODIS PAR for one site.

    Parameters:
    site (str): Site ID.
    site_dir (str): Path to the site's FLUXNET export directory.
    args (argparse.Namespace): Parsed command-line arguments.
    """
    lat, lon = parse_site_location(site_dir, site)
    domain = build_domain(lat, lon, args.radius)

    start_date = f'{args.start_year}-01-01'
    end_date = f'{args.end_year + 1}-01-01'

    site_out_dir = os.path.join(args.out_dir, site)
    os.makedirs(site_out_dir, exist_ok=True)

    ##########################################################
    # HLS NIRv/Fmask
    ##########################################################

    hls = get_hls_collection(domain, start_date, end_date,
                              args.start_doy, args.end_doy)
    hls_ids = hls.aggregate_array('system:index').getInfo()
    hls = hls.toList(hls.size())

    for i, image_id in enumerate(tqdm(hls_ids, desc=f'{site} HLS')):
        out_path = os.path.join(site_out_dir, f'{site}_{image_id}_nirv.tif')
        if os.path.exists(out_path):
            continue
        image = ee.Image(hls.get(i))
        try:
            download_image(image, domain, out_path)
        except Exception as e:
            print(f"{site} {image_id}: HLS download failed ({e}).")

    ##########################################################
    # MODIS PAR
    ##########################################################

    par = get_par_collection(domain, start_date, end_date,
                              args.start_doy, args.end_doy,
                              args.par_collection, args.par_bands)

    # Use the PAR product's own native projection, rather than a scale in
    # EPSG:4326, so reduceRegion samples its actual grid instead of an
    # implicitly reprojected/resampled one. Assumes the (small) domain stays
    # within a single native tile/grid across the record.
    par_proj = (ee.ImageCollection(args.par_collection)
                  .filterBounds(domain)
                  .select(args.par_bands[0])
                  .first()
                  .projection())

    def reduce_par(image):
        value = image.reduceRegion(
            reducer=ee.Reducer.mean(), geometry=domain,
            crs=par_proj.crs(), crsTransform=par_proj.transform()
        ).get('PAR')
        return ee.Feature(None, {
            'date': image.date().format('YYYY-MM-dd'), 'PAR': value})

    par_records = par.map(reduce_par).aggregate_array('properties').getInfo()
    par_df = pd.DataFrame(par_records)
    par_df.to_csv(os.path.join(site_out_dir, f'{site}_par.csv'), index=False)


if __name__ == '__main__':
    try:
        ee.Initialize(project=args.project)
    except Exception:
        # need to authenticate with your credential the first time
        ee.Authenticate()
        ee.Initialize(project=args.project)

    os.makedirs(args.out_dir, exist_ok=True)
    site_dirs = discover_sites(args.fluxnet_dir, args.sites)

    for site, site_dir in site_dirs.items():
        process_site(site, site_dir, args)
