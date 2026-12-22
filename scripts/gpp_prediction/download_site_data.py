import argparse
import io
import os
import zipfile

import pandas as pd
import requests

##############################################################
# Parse arguments
##############################################################

parser = argparse.ArgumentParser(
    description='Search for AmeriFlux sites within a bounding box and set of '
                 'IGBP vegetation types, then download their BASE-BADM and '
                 'FLUXNET data products.')

# AmeriFlux account credentials. The data download API ties every request to
# a registered AmeriFlux user, and emails the request to each site's PI, so
# these must belong to a real account (https://ameriflux.lbl.gov/).
parser.add_argument('--user_id', action='store', required=True,
                     help='Numeric AmeriFlux account user ID.')
parser.add_argument('--user_email', action='store', required=True,
                     help='Email address of the AmeriFlux account above.')

# Bounding box of site search (decimal degrees).
parser.add_argument('--min_lon', action='store', type=float, default=-94.0)
parser.add_argument('--max_lon', action='store', type=float, default=-61.3)
parser.add_argument('--min_lat', action='store', type=float, default=36.5)
parser.add_argument('--max_lat', action='store', type=float, default=50.5)

# IGBP vegetation types to keep: Evergreen Needleleaf Forest, Deciduous
# Broadleaf Forest, Mixed Forest.
parser.add_argument('--igbp', action='store', nargs='+',
                     default=['ENF', 'DBF', 'MF'])

# Only keep sites with at least --min_active_years of BASE data (any
# variable) somewhere within [--min_active_year, --max_active_year].
parser.add_argument('--min_active_year', action='store', type=int, default=2017)
parser.add_argument('--max_active_year', action='store', type=int, default=2025)
parser.add_argument('--min_active_years', action='store', type=int, default=1)

# Only keep sites with at least --min_active_years of BASE data for every one
# of these turbulence-statistics variables (within the same year range as
# above). WD (wind direction) and V_SIGMA (lateral wind std. dev.) are the
# variables footprints_from_fluxnet.py needs that are not guaranteed to be
# measured at every AmeriFlux site. Pass an empty list to disable this filter.
parser.add_argument('--required_turbulence_vars', action='store', nargs='+',
                     default=['WD', 'V_SIGMA', 'HEIGHTC'])

# Site IDs to download. Default: every site found by the search above
# (bypasses the IGBP/bounding-box/active-year filters).
parser.add_argument('--sites', action='store', nargs='+', default=None)

parser.add_argument('--fluxnet_variant', action='store', default='FULLSET',
                     choices=['FULLSET', 'SUBSET'])

parser.add_argument('--out_dir', action='store', default='../../Data/AmeriFlux')

args = parser.parse_args()

##############################################################
# AmeriFlux API
##############################################################

SITEMAP_URL = 'https://amfcdn.lbl.gov/api/v1/site_display/AmeriFlux'
DATA_DOWNLOAD_URL = 'https://amfcdn.lbl.gov/api/v1/data_download'
VARIABLE_AVAILABILITY_URL = (
    'https://raw.githubusercontent.com/chuhousen/amerifluxr/master/'
    'data-summary/AMF_AA-Flx_BASE_VARIABLE-AVAILABILITY_LATEST.csv')


def search_sites(min_lon, max_lon, min_lat, max_lat, igbp):
    """Find AmeriFlux site IDs within a bounding box and set of IGBP types.

    Parameters:
    min_lon (float): Minimum longitude, in decimal degrees.
    max_lon (float): Maximum longitude, in decimal degrees.
    min_lat (float): Minimum latitude, in decimal degrees.
    max_lat (float): Maximum latitude, in decimal degrees.
    igbp (list): IGBP vegetation type codes to keep (e.g. 'ENF').

    Returns:
    list: Matching site IDs.
    """
    response = requests.get(SITEMAP_URL, timeout=60)
    response.raise_for_status()
    sites = response.json()

    matches = []
    for site in sites:
        if site.get('IGBP') not in igbp:
            continue
        loc = site.get('GRP_LOCATION') or {}
        if loc.get('LOCATION_LAT') is None or loc.get('LOCATION_LONG') is None:
            continue
        lat, lon = float(loc['LOCATION_LAT']), float(loc['LOCATION_LONG'])
        if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
            matches.append(site['SITE_ID'])
    return matches


def filter_by_active_years(site_ids, min_year, max_year, min_years):
    """Keep only sites with BASE data in enough years of a range.

    A site qualifies if, summed over all its BASE variables, at least
    min_years of the years from min_year to max_year (inclusive) have any
    nonzero data-coverage fraction.

    Parameters:
    site_ids (list): Candidate AmeriFlux site IDs.
    min_year (int): First year (inclusive) of the range to check.
    max_year (int): Last year (inclusive) of the range to check.
    min_years (int): Minimum number of years with data required.

    Returns:
    list: Subset of site_ids that qualify.
    """
    response = requests.get(VARIABLE_AVAILABILITY_URL, timeout=60)
    response.raise_for_status()
    # First line is a 'create_date:...' comment, not part of the CSV header.
    csv_text = response.text.split('\n', 1)[1]
    availability = pd.read_csv(io.StringIO(csv_text))

    year_cols = [f'Y{year}' for year in range(min_year, max_year + 1)
                 if f'Y{year}' in availability.columns]
    years_with_data = (availability.groupby('SITE_ID')[year_cols]
                       .max().gt(0).sum(axis=1))
    qualifying = set(years_with_data[years_with_data >= min_years].index)
    return [site for site in site_ids if site in qualifying]


def filter_by_turbulence_availability(site_ids, min_year, max_year, min_years,
                                      required_vars):
    """Keep only sites with BASE data for every required turbulence variable.

    A site qualifies if, for each variable in required_vars, at least
    min_years of the years from min_year to max_year (inclusive) have any
    nonzero data-coverage fraction.

    Parameters:
    site_ids (list): Candidate AmeriFlux site IDs.
    min_year (int): First year (inclusive) of the range to check.
    max_year (int): Last year (inclusive) of the range to check.
    min_years (int): Minimum number of years with data required, per variable.
    required_vars (list): BASENAME values (e.g. 'WD', 'V_SIGMA') that must
        each meet the min_years requirement.

    Returns:
    list: Subset of site_ids that qualify.
    """
    if not required_vars:
        return site_ids

    response = requests.get(VARIABLE_AVAILABILITY_URL, timeout=60)
    response.raise_for_status()
    # First line is a 'create_date:...' comment, not part of the CSV header.
    csv_text = response.text.split('\n', 1)[1]
    availability = pd.read_csv(io.StringIO(csv_text))
    availability = availability[availability['BASENAME'].isin(required_vars)]

    year_cols = [f'Y{year}' for year in range(min_year, max_year + 1)
                 if f'Y{year}' in availability.columns]
    years_with_data = (availability.groupby(['SITE_ID', 'BASENAME'])[year_cols]
                       .max().gt(0).sum(axis=1))
    qualifying_vars = years_with_data[years_with_data >= min_years]
    var_counts = qualifying_vars.groupby('SITE_ID').size()
    qualifying = set(var_counts[var_counts >= len(required_vars)].index)
    return [site for site in site_ids if site in qualifying]


def request_download_urls(site_ids, data_product, user_id, user_email,
                          data_variant=None):
    """Request download links for a data product for a set of sites.

    Parameters:
    site_ids (list): AmeriFlux site IDs to request data for.
    data_product (str): 'BASE-BADM' or 'FLUXNET'.
    user_id (str): Registered AmeriFlux account user ID.
    user_email (str): Email address of that account.
    data_variant (str, optional): 'FULLSET' or 'SUBSET', for FLUXNET only.

    Returns:
    list: Download URLs, one per site (data product dependent).
    """
    payload = {
        'user_id': user_id,
        'user_email': user_email,
        'data_product': data_product,
        'data_policy': 'CCBY4.0',
        'site_ids': site_ids,
        'intended_use': 'Research - Remote sensing',
        'description': 'Mapping GPP impacts of biotic disturbances',
        'is_test': '',
    }
    if data_variant is not None:
        payload['data_variant'] = data_variant

    response = requests.post(DATA_DOWNLOAD_URL, json=payload, timeout=60)
    response.raise_for_status()
    result = response.json()
    return [entry['url'] for entry in result.get('data_urls', [])]


def download_and_extract(url, out_dir):
    """Download a zipped AmeriFlux data product and extract it.

    The archive is extracted into a subdirectory of out_dir named after the
    zip file itself (matching how previously downloaded sites are laid out,
    e.g. AMF_<SITE>_BASE-BADM_<v>-<v>/ or AMF_<SITE>_FLUXNET_<years>_<v>/).

    Parameters:
    url (str): Download URL for the zip archive.
    out_dir (str): Directory to extract the archive's subdirectory into.
    """
    response = requests.get(url, timeout=300)
    response.raise_for_status()

    filename = url.split('/')[-1].split('?')[0]
    name, _ = os.path.splitext(filename)
    dest_dir = os.path.join(out_dir, name)

    if os.path.isdir(dest_dir):
        print(f'{name}: already extracted, skipping')
        return

    os.makedirs(dest_dir, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        archive.extractall(dest_dir)
    print(f'{name}: downloaded and extracted to {dest_dir}')


##############################################################
# Search for sites, then download BASE-BADM and FLUXNET for each
##############################################################

if args.sites is not None:
    site_ids = args.sites
else:
    site_ids = search_sites(args.min_lon, args.max_lon, args.min_lat,
                             args.max_lat, args.igbp)
    site_ids = filter_by_active_years(
        site_ids, args.min_active_year, args.max_active_year,
        args.min_active_years)
    site_ids = filter_by_turbulence_availability(
        site_ids, args.min_active_year, args.max_active_year,
        args.min_active_years, args.required_turbulence_vars)

assert site_ids, 'No sites matched the search criteria.'
print(f'Found {len(site_ids)} site(s): {", ".join(site_ids)}')

os.makedirs(args.out_dir, exist_ok=True)

base_urls = request_download_urls(
    site_ids, 'BASE-BADM', args.user_id, args.user_email)

fluxnet_urls = request_download_urls(
    site_ids, 'FLUXNET', args.user_id, args.user_email,
    data_variant=args.fluxnet_variant)

for url in base_urls + fluxnet_urls:
    download_and_extract(url, args.out_dir)
