import argparse

import ee

##############################################################
# Parse arguments
##############################################################

parser = argparse.ArgumentParser(
    description='Options for searching the ECOSTRESS archive (via Google '
                'Earth Engine) for scenes intersecting a feature collection '
                'of geometries, during June-July of each geometry\'s "year" '
                'property. Results are written to a CSV in Google Drive via '
                'an EE batch export task.')

# EE FeatureCollection asset ID (e.g. 'users/you/aois' or
# 'projects/your-project/assets/aois'), with one feature per geometry of
# interest. Must have a 'year' property.
parser.add_argument('--input', '-i', action='store', required=True)

# Property used to label each geometry in the output CSV. Falls back to the
# feature's system:index if the property is missing.
parser.add_argument('--name_field', '-n', action='store', default='name')

# EE ImageCollection ID to search. Defaults to the Level-2 tiled
# LST&Emissivity product, which carries per-pixel 'LST' and 'cloud' bands.
parser.add_argument('--collection', '-c', action='store',
                     default='NASA/ECOSTRESS/L2T_LSTE/V2')

# Nominal pixel scale (m) to use when summarizing coverage/cloud cover.
# Native ECOSTRESS resolution is ~70m; raise this for faster, coarser
# estimates over large geometries.
parser.add_argument('--scale', action='store', type=int, default=70)

# The project to run Earth Engine computations under.
# You may be prompted to authenticate.
parser.add_argument('--project', '-p', action='store', required=True)

# Google Drive folder to save the result CSV in.
parser.add_argument('--folder', '-f', action='store', default='Defoliation')

# Base name for the task and output CSV (without extension).
parser.add_argument('--file_prefix', '-o', action='store',
                     default='ecostress_scenes')

# The script will ONLY submit the export task when -s or --submit is included.
parser.add_argument('--submit', '-s', action='store_true')

args = parser.parse_args()


##############################################################
# Initialize Google Earth Engine API
##############################################################

try:
    ee.Initialize(project=args.project)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=args.project)


##############################################################
# Per-geometry search
##############################################################

def find_scenes_for_geometry(geom, name, year, collection, scale):
    """Build a FeatureCollection of ECOSTRESS scenes intersecting a geometry
    during June-July of a given year, with each scene's cloud cover and the
    fraction of the geometry it covers with valid data.

    Cloud cover and coverage are both computed from the scene's 'LST' and
    'cloud' bands.
    - coverage_pct: % of the geometry with valid (unmasked) LST data.
    - cloud_cover_pct: % of that valid data flagged cloudy; null when the
      scene has no valid data over the geometry.

    Parameters:
    geom (ee.Geometry): Geometry to search.
    name (ee.ComputedObject or str): Label to attach to each resulting
        feature as 'geometry_name'.
    year (ee.Number or int): Year to search June-July of.
    collection (str): EE ImageCollection ID of the ECOSTRESS product.
    scale (int): Nominal pixel scale (m) for the coverage/cloud reduction.

    Returns:
    ee.FeatureCollection: One (null-geometry) feature per intersecting
        scene, with properties 'image_id', 'geometry_name',
        'cloud_cover_pct', 'coverage_pct'.
    """
    ee_geom = geom
    year = ee.Number(year)
    start = ee.Date.fromYMD(year, 6, 1)
    end = ee.Date.fromYMD(year, 8, 1)

    images = (ee.ImageCollection(collection)
              .filterBounds(ee_geom)
              .filterDate(start, end))

    def summarize(image):
        image = ee.Image(image)
        valid_mask = image.select('LST').mask()
        coverage_band = valid_mask.unmask(0, sameFootprint=False).rename('coverage')
        cloud_band = image.select('cloud').updateMask(valid_mask).rename('cloud')

        stats = coverage_band.addBands(cloud_band).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=ee_geom,
            scale=scale,
            bestEffort=True,
            maxPixels=1e13,
            tileScale=4,
        )

        # 'cloud' comes back null (not absent) when the geometry has no
        # valid LST pixels (nothing for the mean to reduce over). Checking
        # null equality (rather than truthiness) keeps a true 0 (fully
        # clear) from being mistaken for missing data.
        cloud_val = stats.get('cloud')
        cloud_pct = ee.Algorithms.If(
            ee.Algorithms.IsEqual(cloud_val, None),
            None,
            ee.Number(cloud_val).multiply(100))

        return ee.Feature(None, {
            'image_id': image.get('system:index'),
            'geometry_name': name,
            'cloud_cover_pct': cloud_pct,
            'coverage_pct': ee.Number(stats.get('coverage', 0)).multiply(100),
        })

    return ee.FeatureCollection(images.map(summarize))


if __name__ == '__main__':
    input_fc = ee.FeatureCollection(args.input)

    first_props = ee.Feature(input_fc.first()).propertyNames().getInfo()
    assert 'year' in first_props, "Input feature collection must have a 'year' property."
    print(f'{input_fc.size().getInfo()} geometries in input collection: '
          'queuing ECOSTRESS search')

    def accumulate(feature):
        """Fold one input geometry's ECOSTRESS scenes into the running
        FeatureCollection. Used with ee.FeatureCollection.iterate() as a
        server-side flat-map, since .map() can only return one Feature per
        input feature, not a whole FeatureCollection.
        """
        feature = ee.Feature(feature)
        name = ee.Algorithms.If(
            feature.propertyNames().contains(args.name_field),
            feature.get(args.name_field),
            feature.id())
        scenes_fc = find_scenes_for_geometry(
            feature.geometry(), name, feature.get('year'),
            args.collection, args.scale)
        return scenes_fc

    scenes = input_fc.map(accumulate).flatten()

    task = ee.batch.Export.table.toDrive(
        collection=scenes,
        description=args.file_prefix,
        folder=args.folder,
        fileNamePrefix=args.file_prefix,
        fileFormat='CSV',
        selectors=['image_id', 'geometry_name', 'cloud_cover_pct', 'coverage_pct'],
    )

    if args.submit:
        task.start()
        print(f'Submitted task "{task.id}": will write {args.file_prefix}.csv '
              f'to the "{args.folder}" folder in Google Drive.')
    else:
        print('Dry run (pass --submit to actually run): would export to '
              f'"{args.folder}/{args.file_prefix}.csv" in Google Drive.')
