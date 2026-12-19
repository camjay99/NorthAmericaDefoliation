import argparse
import json

import ee

import utils.geometries as geometries
import utils.preprocessing as preprocessing
import utils.submission as submission


##############################################################
# Parse arguments
##############################################################

parser = argparse.ArgumentParser(
    description='Options for calculating QA metrics')

# The script will ONLY submit the run when -s or --submit is included.
parser.add_argument('--submit', '-s', action='store_true')

# The script will ONLY create image manifests when -i or --create_manifests is included.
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

# The first and last years to compute QA metrics for.
parser.add_argument('--start', '-S', action='store', type=int, default=2017)
parser.add_argument('--end', '-E', action='store', type=int, default=2025)

# The data source to use for calculating QA metrics.
parser.add_argument('--data', '-d', action='store',
                    default='HLS', choices=preprocessing.sources)

# The geomtry to calculate QA metrics within.
# A list of valid geometries are available in scripts/geometries.py
parser.add_argument('--geometry', '-g', action='store',
                    default=None, choices=geometries.site_names)

# State to calculate QA metrics within.
parser.add_argument('--state', '-x', action='store',
                    default=None)

# Use total Spongy Moth Range to calculate QA metrics within.
parser.add_argument('--range', '-R', action='store_true')

# The CRS to output the resulting layers in.
parser.add_argument('--crs', '-c', action='store', default='epsg:5070')

# The width/length of grid cells to use for computation (in lat/lon degrees)
parser.add_argument('--width', '-w', action='store', type=float, default=0.75)
parser.add_argument('--length', '-l', action='store', type=float, default=0.75)

# Day of year after which to start counting valid observations.
parser.add_argument('--start_doy', '-D', action='store', type=int, default=1)

# Day of year after which to stop counting valid observations.
parser.add_argument('--end_doy', '-F', action='store', type=int, default=365)

# Parse arguments provided to script
args = parser.parse_args()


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
# Specify base names
##################################################################

num_not_specified = (args.geometry is None) + (args.state is None) + (not args.range)
assert num_not_specified != 3, "Must specify at least one of geometry, state, or range."
assert num_not_specified > 1, "Only one of geometry, state, and range can be specified at a time."

if args.geometry:
    name = args.geometry
    geometry = geometries.get_geometry(args.geometry)
elif args.state:
    name = args.state.replace(" ", "_")
    geometry = geometries.get_state(args.state)
else:
    name = "North_America"
    geometry = geometries.get_range()

if args.cloudstorage:
    assert (args.bucket is not None), "Must specify bucket if exporting to cloud storage."
    file_name_prefix = f'qa_metrics_{name}/qa_metrics_v1_{args.data}'
    image_manifests = {}
assetID = f'projects/{args.project}/assets/qa_metrics_{name}/qa_metrics_v1_{args.data}'
description_base = f'{name}_QAMetrics_{args.data}'

##################################################################
# Split study regions into grid cells of specified size.
##################################################################

#Specify grid size in projection, x and y units (based on projection).
projection = 'EPSG:4326'; # WGS84 lat lon

# Make grid and visualize.
proj = ee.Projection(projection).scale(args.width, args.length)
grid = geometry.coveringGrid(proj)

gridSize = grid.size().getInfo()
gridList = grid.toList(gridSize)

for i in range(gridSize):
    gridCell = ee.Feature(gridList.get(i)).geometry()

    ##################################################################
    # Compute valid observation counts
    ##################################################################

    years = list(range(args.start, args.end + 1))

    for year in years:
        start_date = ee.Date.fromYMD(year, 1, 1)
        end_date = ee.Date.fromYMD(year + 1, 1, 1)

        if args.data == 'HLS':
            col = preprocessing.preprocess_HLS(start_date,
                                                end_date,
                                                gridCell,
                                                args.start_doy,
                                                args.end_doy,
                                                phenology=None,
                                                adddoy=False,
                                                aerosol_mask=3)

        ######################################
        # Count valid (non-masked) observations
        ######################################

        valid_obs_count = col.select('EVI').count().rename('valid_obs_count')
        valid_obs_count = (valid_obs_count.set('source', args.data)
                                           .set('year', year)
                                           .set('start_doy', args.start_doy)
                                           .set('end_doy', args.end_doy)
                                           .set('project', 'NorthAmerica')
                                           .set('metric', 'valid_obs_count'))
        valid_obs_count = valid_obs_count.uint16()


        #################################
        # Submit batch job
        #################################

        if args.submit:
            submission.submit_job(
                image=valid_obs_count,
                assetID=assetID,
                file_name_prefix=file_name_prefix,
                description_base=description_base,
                year=year,
                scale=preprocessing.resolutions[args.data],
                crs=args.crs,
                region=gridCell,
                cloudstorage=args.cloudstorage,
                bucket=args.bucket,
                i=i
            )
        if args.create_manifests:
            image_manifests[f"{year}_{i}"] = submission.create_manifest(
                assetID=assetID,
                file_name_prefix=file_name_prefix,
                description_base=description_base,
                year=year,
                properties={
                    'source':args.data,
                    'year':year,
                    'start_doy':args.start_doy,
                    'end_doy':args.end_doy,
                    'project':'NorthAmerica',
                    'metric':'valid_obs_count'
                },
                bucket=args.bucket,
                i=i
            )
if args.cloudstorage:
    with open("image_manifests.json", 'w')  as f:
        json.dump(image_manifests, f)
