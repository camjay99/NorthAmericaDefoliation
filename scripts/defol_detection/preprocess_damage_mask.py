"""Precompute buffered, per-year spongy moth / forest tent caterpillar damage
masks from the US (CONUS_Region9_AllYears.gdb) and Canada
(FOREST_INSECT_DAMAGE_EVENT.shp) damage surveys.

Buffering and unioning the raw survey polygons (especially the ~300k-feature
Canada shapefile) is expensive, so this is done once here. To keep peak
memory bounded, only one year's polygons are ever loaded at a time (via an
attribute filter pushed down to the file read), and each year's buffered
mask is written out to its own file as soon as it's computed, before the
next year is loaded. make_defoliation_gif.py loads these files directly.
"""

import argparse
import os

import geopandas as gpd
import pandas as pd
import pyogrio

# The Canada shapefile's polygons are often encoded as hundreds of flat,
# unordered rings, which otherwise makes GDAL's default ring-organizing
# logic (to figure out which rings are holes in which shell) extremely slow
# and memory-hungry. ONLY_CCW trusts the (standard) convention that exterior
# rings are wound counter-clockwise and skips that expensive reconstruction.
pyogrio.set_gdal_config_options({'OGR_ORGANIZE_POLYGONS': 'ONLY_CCW'})

US_DAMAGE_GDB = r'c:\Users\camer\NorthAmericaDefoliation\Data\CONUS_Region9_AllYears.gdb'
US_DAMAGE_LAYER = 'DAMAGE_AREAS_FLAT_AllYears_CONUS_Rgn9'
US_DAMAGE_PESTS = ['spongy moth', 'forest tent caterpillar']
US_YEAR_FIELD = 'SURVEY_YEAR'

CANADA_DAMAGE_SHP = r'c:\Users\camer\NorthAmericaDefoliation\Data\Canada_Surveys\FOREST_INSECT_DAMAGE_EVENT.shp'
# Canada's survey predates the "spongy moth" renaming and still uses "gypsy moth".
CANADA_DAMAGE_PESTS = ['gypsy moth', 'forest tent caterpillar']
CANADA_YEAR_FIELD = 'EVENT_YEAR'

MASK_BUFFER_M = 50_000
MASK_CRS = 'EPSG:5070'
# Simplify polygons before buffering by this much (meters). Harmless given
# the 50 km buffer, but sharply cuts vertex counts (and therefore memory) on
# the Canada survey's overly-detailed polygons.
SIMPLIFY_TOLERANCE_M = 1_000

# Only the upscaled imagery years (2017-2025) need a damage mask.
MIN_YEAR = 2017
MAX_YEAR = 2025

OUT_DIR = r'c:\Users\camer\NorthAmericaDefoliation\Data\Processed\damage_mask_buffered'

parser = argparse.ArgumentParser(description='Precompute the buffered yearly damage mask.')
parser.add_argument('--us-damage-gdb', default=US_DAMAGE_GDB)
parser.add_argument('--canada-damage-shp', default=CANADA_DAMAGE_SHP)
parser.add_argument('--out-dir', default=OUT_DIR)
parser.add_argument('--min-year', type=int, default=MIN_YEAR)
parser.add_argument('--max-year', type=int, default=MAX_YEAR)
args = parser.parse_args()


def _pest_where(field, pests):
    # Survey values are consistently lowercase (confirmed by inspection), and
    # the FileGDB/shapefile SQL dialects used by the `where` pushdown don't
    # support UPPER()/LOWER() in a WHERE clause, so match the literal values.
    values = ', '.join(f"'{p}'" for p in pests)
    return f'{field} IN ({values})'


def get_damage_years(us_gdb_path, canada_shp_path, min_year, max_year):
    """Return the sorted set of years in [min_year, max_year] with qualifying
    damage polygons in either survey, reading only the attribute columns (no
    geometry)."""
    # The field referenced by `where` must also be in `columns`, or pyogrio
    # silently applies the filter against a dropped field and returns zero
    # rows.
    us_where = (f'{_pest_where("DCA_COMMON_NAME", US_DAMAGE_PESTS)} '
                f'AND {US_YEAR_FIELD} BETWEEN {min_year} AND {max_year}')
    us = gpd.read_file(us_gdb_path, layer=US_DAMAGE_LAYER, where=us_where,
                        columns=[US_YEAR_FIELD, 'DCA_COMMON_NAME'], ignore_geometry=True)
    canada_where = (f'{_pest_where("INSECT", CANADA_DAMAGE_PESTS)} '
                     f'AND {CANADA_YEAR_FIELD} BETWEEN {min_year} AND {max_year}')
    canada = gpd.read_file(canada_shp_path, where=canada_where,
                            columns=[CANADA_YEAR_FIELD, 'INSECT'], ignore_geometry=True)
    return sorted(set(us[US_YEAR_FIELD]) | set(canada[CANADA_YEAR_FIELD]))


def build_year_mask(year, us_gdb_path, canada_shp_path):
    """Load just this year's qualifying damage polygons from both surveys,
    buffer by MASK_BUFFER_M, and dissolve into one (multi)polygon in
    MASK_CRS. Returns a one-row GeoDataFrame with columns [year, geometry].
    """
    us_where = f'{_pest_where("DCA_COMMON_NAME", US_DAMAGE_PESTS)} AND {US_YEAR_FIELD} = {year}'
    us = gpd.read_file(us_gdb_path, layer=US_DAMAGE_LAYER, where=us_where)[['geometry']]

    canada_where = f'{_pest_where("INSECT", CANADA_DAMAGE_PESTS)} AND {CANADA_YEAR_FIELD} = {year}'
    canada = gpd.read_file(canada_shp_path, where=canada_where)[['geometry']]

    combined = pd.concat([us.to_crs(MASK_CRS), canada.to_crs(MASK_CRS)], ignore_index=True)
    simplified = combined.geometry.simplify(SIMPLIFY_TOLERANCE_M, preserve_topology=False)
    # resolution=2 (geopandas' name for shapely's quad_segs) approximates
    # buffered corners with far fewer vertices than the default of 8, which
    # otherwise blows up memory.
    buffered = simplified.buffer(MASK_BUFFER_M, resolution=2)
    return gpd.GeoDataFrame({'year': [year], 'geometry': [buffered.union_all()]}, crs=MASK_CRS)


def main():
    print('Finding years with qualifying damage polygons...')
    years = get_damage_years(args.us_damage_gdb, args.canada_damage_shp, args.min_year, args.max_year)
    print(f'Found years: {years}')

    os.makedirs(args.out_dir, exist_ok=True)
    for year in years:
        out_path = os.path.join(args.out_dir, f'damage_mask_{year}.gpkg')
        print(f'Building mask for {year}...')
        mask = build_year_mask(year, args.us_damage_gdb, args.canada_damage_shp)
        mask.to_file(out_path, driver='GPKG')
        print(f'  wrote {out_path}')

    print('Done.')


if __name__ == '__main__':
    main()
