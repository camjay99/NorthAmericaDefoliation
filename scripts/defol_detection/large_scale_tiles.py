import argparse
import csv
import json

import ee

import utils.geometries as geometries
import utils.preprocessing as preprocessing
import utils.submission as submission


##############################################################
# Parse arguments
##############################################################

parser = argparse.ArgumentParser(
    description='Rescale a year of HLS imagery to a 0.05-degree grid and '
                 'export daily EVI composites as bands of a single image.')

# The script will ONLY submit the run when -s or --submit is included.
parser.add_argument('--submit', '-s', action='store_true')

# The script will ONLY create image manifests when -m or --create_manifests is included.
parser.add_argument('--create_manifests', '-i', action='store_true')

# Whether to export results to a cloud storage bucket. If true,
# `bucket` must also be set.
parser.add_argument('--cloudstorage', '-C', action='store_true')

# Cloud storage bucket to save results in.
parser.add_argument('--bucket', '-b', action='store', default=None)

# The project to submit the code in.
# You may be prompted to to authenticate.
parser.add_argument('--project', '-p', action='store',
                    default=None, required=True)

# The range of years (inclusive) of imagery to rescale and export.
parser.add_argument('--start_year', '-y', action='store', type=int, default=2021)
parser.add_argument('--end_year', '-Y', action='store', type=int, default=2021)

# The site to calculate daily EVI within.
# A list of valid geometries are available in utils/geometries.py
parser.add_argument('--geometry', '-g', action='store',
                    required=True, choices=geometries.site_names)
parser.add_argument('--defol_year', '-d', action='store', type=int,
                    required=True)

# The size of the low-resolution grid cells, in degrees. Must match the
# rescaling resolution used by preprocessing.preprocess_HLS's sif_compare.
parser.add_argument('--grid_scale', action='store', type=float, default=0.05)

# Day of year window to filter the input collection to.
parser.add_argument('--start_doy', '-D', action='store', type=int, default=0)
parser.add_argument('--end_doy', '-e', action='store', type=int, default=365)

# A CSV file of dates ('YYYY-MM-DD', one per row) to rerun jobs for, e.g. dates
# whose export tasks previously failed. When set, only these dates are
# (re)submitted/manifested, instead of discovering every date in the
# start_year-end_year range.
parser.add_argument('--retry_dates_csv', '-r', action='store', default=None)

# Parse arguments provided to script
args = parser.parse_args()


def read_retry_dates(path):
    with open(path, newline='') as f:
        return [row[0] for row in csv.reader(f) if row]


##############################################################
# Initialize Google Earth Engine API
##############################################################

try:
    ee.Initialize(project=args.project)
except:
    # need to authenticate with your credential at the first time
    ee.Authenticate()
    ee.Initialize(project=args.project)


##################################################################
# Specify base names and load geometry
##################################################################

geometry = geometries.get_geometry(args.geometry, args.defol_year)

if args.cloudstorage:
    assert (args.bucket is not None), "Must specify bucket if exporting to cloud storage."
    file_name_prefix = f'large_scale_tiles_{args.geometry}_defol_{args.defol_year}'
assetID = f'projects/{args.project}/assets/large_scale_tiles_{args.geometry}_defol_{args.defol_year}'

# The image is already reprojected to a geographic 0.05-degree grid by
# sif_compare, so export using that grid's own transform rather than
# resampling again via a scale in meters.
sif_proj = ee.Projection('EPSG:4326').scale(args.grid_scale, args.grid_scale)
crs_transform = sif_proj.getInfo()['transform']

if args.create_manifests:
    image_manifests = {}

if args.retry_dates_csv:
    # Rerun only the given dates (e.g. ones whose export tasks previously
    # failed), grouping them by year so each year's jobs still get the
    # correct description_base/year metadata without rediscovering dates.
    retry_dates = read_retry_dates(args.retry_dates_csv)
    dates_by_year = {}
    for date in retry_dates:
        dates_by_year.setdefault(int(date[:4]), []).append(date)
else:
    dates_by_year = {}
    for year in range(args.start_year, args.end_year + 1):

        ##################################################################
        # Compute large scale tiles
        ##################################################################

        start_date = ee.Date.fromYMD(year, 1, 1)
        end_date = ee.Date.fromYMD(year + 1, 1, 1)

        # sif_compare rescales each image to a 0.05-degree grid cell by taking the
        # weighted mean of unmasked (cloud-free) pixels, then computes EVI from the
        # rescaled reflectance bands.
        col = preprocessing.preprocess_HLS(start_date,
                                            end_date,
                                            geometry,
                                            args.start_doy,
                                            args.end_doy,
                                            adddoy=False,
                                            aerosol_mask=3,
                                            sif_compare=True,
                                            sif_compare_scale=args.grid_scale)
        col = col.select('EVI')

        # HLS can image the same location more than once a day (overlapping tiles,
        # or both L30 and S30 acquisitions); average same-day images into a single
        # daily composite before stacking them into bands.
        dates = (col.map(lambda image: image.set('date', image.date().format('YYYY-MM-dd')))
                    .aggregate_array('date')
                    .distinct()
                    .sort())

        # Pull the distinct dates client-side so each one can be exported as its
        # own image, rather than stacking every date into a single multi-band image.
        dates_by_year[year] = dates.getInfo()

for year, date_list in dates_by_year.items():
    description_base = f'{args.geometry}_defol_{args.defol_year}_LargeScaleTiles_{year}'


    #################################
    # Submit batch job
    #################################

    for date in date_list:
        day_start = ee.Date(date)
        day_end = day_start.advance(1, 'day')

        # Build the preprocessed collection for just this one day, rather than
        # filtering the full-year collection, so each export task only pays the
        # preprocessing cost (join, masking, reduceResolution/reproject) for the
        # images it actually needs.
        daily = preprocessing.preprocess_HLS(day_start,
                                              day_end,
                                              geometry,
                                              args.start_doy,
                                              args.end_doy,
                                              adddoy=False,
                                              aerosol_mask=3,
                                              sif_compare=True,
                                              sif_compare_scale=args.grid_scale).select('EVI')

        daily_image = (daily.mean().rename('EVI')
                             .set('source', 'HLS')
                             .set('year', year)
                             .set('start_doy', args.start_doy)
                             .set('end_doy', args.end_doy)
                             .set('date', date))

        if args.submit:
            submission.submit_job(
                image=daily_image,
                assetID=assetID,
                file_name_prefix=file_name_prefix,
                description_base=description_base,
                year=year,
                crs='EPSG:4326',
                crsTransform=crs_transform,
                region=geometry,
                cloudstorage=args.cloudstorage,
                bucket=args.bucket,
                i=date,
            )

        if args.create_manifests:
            image_manifests[date] = submission.create_manifest(
                assetID=assetID,
                file_name_prefix=file_name_prefix,
                description_base=description_base,
                year=year,
                properties={
                    'source': 'HLS',
                    'year': year,
                    'start_doy': args.start_doy,
                    'end_doy': args.end_doy,
                    'date': date,
                },
                bucket=args.bucket,
                i=date,
            )

if args.create_manifests:
    with open("image_manifests.json", 'w') as f:
        json.dump(image_manifests, f)

