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
    description='Options for upscaling defoliated/forest area to the Daymet grid')

# The script will ONLY submit the run when -s or --submit is included.
parser.add_argument('--submit', '-s', action='store_true')

# Whether to export results to a cloud storage bucket. If true,
# `bucket` must also be set.
parser.add_argument('--cloudstorage', '-C', action='store_true')

# Cloud storage bucket to save results in.
parser.add_argument('--bucket', '-b', action='store', default=None)

# The project to submit the code in.
# You may be prompted to to authenticate.
parser.add_argument('--project', '-p', action='store',
                    default=None, required=True)

# The first and last years to upscale forest status for.
parser.add_argument('--start', '-S', action='store', type=int, default=2019)
parser.add_argument('--end', '-E', action='store', type=int, default=2023)

# The first and last years of the baseline model used to generate the
# forest status layers being upscaled.
parser.add_argument('--model_start', '-n', action='store', type=int, default=2019)
parser.add_argument('--model_end', '-N', action='store', type=int, default=2023)

# The data source used to generate the forest status layers being upscaled.
parser.add_argument('--data', '-d', action='store',
                    default='HLS', choices=preprocessing.sources)

# The width/length of grid cells to use for computation (in lat/lon degrees)
parser.add_argument('--width', '-w', action='store', type=float, default=1)
parser.add_argument('--length', '-l', action='store', type=float, default=2)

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
# Specify base names and load previous results
##################################################################

if args.cloudstorage:
    assert (args.bucket is not None), "Must specify bucket if exporting to cloud storage."
    file_name_prefix = f'upscaled_defoliation_area/upscaled_defoliation_area'
    image_manifests = {}
description_base = f'UpscaledDefoliationArea'
assetID = f'projects/{args.project}/assets/upscaled_defoliation_area/upscaled_defoliation_area'


##################################################################
# Determine the Daymet grid/resolution to upscale results onto
##################################################################

daymet_proj = ee.ImageCollection('NASA/ORNL/DAYMET_V4').first().select(0).projection()
daymet_info = daymet_proj.getInfo()
daymet_crs = daymet_info['wkt']
daymet_transform = daymet_info['transform']


##################################################################
# Prepare imagery
##################################################################

forest_status_col = (
    ee.ImageCollection(f'projects/{args.project}/assets/forest_status_North_America')
        .filter(ee.Filter.eq('source', args.data))
        .filter(ee.Filter.eq('start', args.model_start))
        .filter(ee.Filter.eq('end', args.model_end))
        .filter(ee.Filter.eq('project', 'NorthAmerica')))

defol_score_col = (
    ee.ImageCollection(
        f'projects/{args.project}/assets/defoliation_score_North_America')
        .filter(ee.Filter.eq('source', args.data))
        .filter(ee.Filter.eq('start', args.model_start))
        .filter(ee.Filter.eq('end', args.model_end))
        .filter(ee.Filter.eq('project', 'NorthAmerica'))
        .filter(ee.Filter.eq('method', 'Theil-Sen SWIR1')))

landcover = ee.Image("USGS/NLCD_RELEASES/2020_REL/NALCMS")
forest_mask = landcover.lte(6)

# Native crs/transform the forest status layers were exported in, used so
# that pixel areas are reprojected consistently before aggregating.
native_crs = 'EPSG:5070'
native_transform = [30, 0, 1130610, 0, -30, 2032620]


##################################################################
# Prepare mesh for processing many image tiles
##################################################################

#Specify grid size in projection, x and y units (based on projection).
projection = 'EPSG:4326'; # WGS84 lat lon

# Make grid and visualize.
proj = ee.Projection(projection).scale(args.width, args.length)
grid = geometries.get_range().coveringGrid(proj)

gridSize = grid.size().getInfo()
gridList = grid.toList(gridSize)

for i in range(1, gridSize):
    gridCell = ee.Feature(gridList.get(i)).geometry()

    for year in range(args.start, args.end + 1):
        # status = (forest_status_col
        #           .filterBounds(gridCell)
        #           .filter(ee.Filter.eq('year', year))
        #           .max())

        # defol_mask = status.eq(2).Or(status.eq(3))

        defol_score = (defol_score_col
                       .filterBounds(gridCell)
                       .filter(ee.Filter.eq('year', year))
                       .max())
        defol_mask = defol_score.lte((-0.1+1)/2*65_535).And(forest_mask)

        forest_area = (ee.Image.pixelArea()
                       .multiply(forest_mask)
                       .rename('forest_area'))
        defol_area = (ee.Image.pixelArea()
                      .multiply(forest_mask)
                      .multiply(defol_mask)
                      .rename('defoliated_area'))

        area_image = ee.Image.cat([defol_area, forest_area])

        upscaled = area_image.reduceResolution(
            ee.Reducer.sum(), 
            False, 
            65535)

        ##################################################
        # Export results
        ##################################################
        if args.submit:
            submission.submit_job(
                image=upscaled,
                assetID=assetID,
                file_name_prefix=file_name_prefix,
                description_base=description_base,
                year=year,
                crs=daymet_crs,
                crsTransform=daymet_transform,
                region=gridCell,
                cloudstorage=args.cloudstorage,
                bucket=args.bucket,
                i=i
            )
