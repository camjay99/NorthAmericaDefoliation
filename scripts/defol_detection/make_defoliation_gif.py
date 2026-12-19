"""Build an animated GIF of yearly imagery from the upscaled tiles.

For each year, mosaics all `upscaled__<year>_tile_*.tif` tiles, decodes the
pixel values (linearly compressed into 0-65535 but actually spanning -1 to 1),
and renders a map frame using ultraplot/cartopy in the same Daymet Lambert
Conformal Conic projection as the input rasters. Frames are combined into a
GIF with each year visible for 1 second.
"""

import argparse
import glob
import os
import re

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import numpy as np
import rasterio
import ultraplot as uplt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import geometry_mask
from rasterio.merge import merge

YEAR_LABEL_FONT = ImageFont.truetype(
    font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight='bold')), size=30)
YEAR_LABEL_MARGIN = 20


def draw_year_label(frame_path, year):
    """Burn the year label directly into the saved PNG at a fixed pixel
    offset, instead of drawing it with matplotlib. ultraplot/proplot crop
    each saved figure to a tight bbox around its content by default, so the
    exact pixel size of the PNG shifts slightly between frames (e.g. with
    colorbar tick-label digit count); a label placed via matplotlib's axes or
    figure coordinates then lands at a different absolute pixel each time.
    Drawing it post-hoc onto the final raster sidesteps that entirely."""
    image = Image.open(frame_path).convert('RGB')
    draw = ImageDraw.Draw(image)
    text = str(year)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=YEAR_LABEL_FONT)
    x, y = YEAR_LABEL_MARGIN, YEAR_LABEL_MARGIN
    pad = 8
    draw.rectangle([x + left - pad, y + top - pad, x + right + pad, y + bottom + pad],
                    fill='white', outline='black')
    draw.text((x, y), text, font=YEAR_LABEL_FONT, fill='black')
    image.save(frame_path)

TILE_DIR = r'c:\Users\camer\NorthAmericaDefoliation\Data\Upscaled\upscaled_imagery'
OUT_DIR = r'c:\Users\camer\NorthAmericaDefoliation\Figures'
OUT_GIF = os.path.join(OUT_DIR, 'defoliation_area_by_year.gif')

# Directory of per-year damage_mask_<year>.gpkg files produced by
# preprocess_damage_mask.py.
DAMAGE_MASK_DIR = r'c:\Users\camer\NorthAmericaDefoliation\Data\Processed\damage_mask_buffered'

# Matches the native CRS of the upscaled tiles (the Daymet V4 grid's Lambert
# Conformal Conic projection): WGS84 ellipsoid, lat_0=42.5, lon_0=-100,
# standard parallels 25/60, false easting/northing 0.
DATA_CRS = ccrs.LambertConformal(
    central_longitude=-100,
    central_latitude=42.5,
    standard_parallels=(25, 60),
    false_easting=0,
    false_northing=0,
    globe=ccrs.Globe(ellipse='WGS84'),
)

# Pixel values are linearly compressed into the 0-65535 range but actually
# vary between -1 and 1.
RAW_MIN, RAW_MAX = 0, 65535
VALUE_MIN, VALUE_MAX = -1, 1

parser = argparse.ArgumentParser(description='Create a yearly imagery GIF from upscaled tiles.')
parser.add_argument('--tile-dir', default=TILE_DIR)
parser.add_argument('--out', default=OUT_GIF)
parser.add_argument('--vmin', type=float, default=-0.3, help='Min value for the color scale.')
parser.add_argument('--vmax', type=float, default=0.0, help='Max value for the color scale.')
parser.add_argument('--mask-damage', action='store_true',
                     help='Zero out areas outside the buffered spongy moth / forest tent '
                          'caterpillar damage mask (see preprocess_damage_mask.py) for that year.')
parser.add_argument('--damage-mask-dir', default=DAMAGE_MASK_DIR,
                     help='Directory of per-year damage masks from preprocess_damage_mask.py.')
args = parser.parse_args()


def get_years(tile_dir):
    pattern = re.compile(r'upscaled__(\d{4})_tile_\d+\.tif$')
    years = sorted({int(m.group(1)) for f in os.listdir(tile_dir)
                     if (m := pattern.match(f))})
    return years


def mosaic_year(tile_dir, year):
    files = glob.glob(os.path.join(tile_dir, f'upscaled__{year}_tile_*.tif'))
    datasets = [rasterio.open(f) for f in files]
    # Tiles overlap heavily (bounding boxes of adjacent 1-degree grid cells
    # overlap a lot after reprojection), and areas outside a tile's real
    # coverage are NaN, but the files don't declare a nodata value. Without
    # telling merge to treat NaN as nodata, it gets copied over a
    # neighboring tile's real data wherever that tile happens to be scanned
    # first, leaving large gaps. Passing nodata=nan fixes that.
    mosaic, out_transform = merge(datasets, indexes=[1], nodata=np.nan)
    for ds in datasets:
        ds.close()
    raw = mosaic[0]
    values = raw / RAW_MAX * (VALUE_MAX - VALUE_MIN) + VALUE_MIN
    return values, out_transform


def load_damage_mask(mask_dir):
    """Load the precomputed per-year buffered damage masks (see
    preprocess_damage_mask.py), one file per year.

    Returns a dict {year: shapely geometry}.
    """
    pattern = re.compile(r'damage_mask_(\d{4})\.gpkg$')
    damage_by_year = {}
    for f in os.listdir(mask_dir):
        m = pattern.match(f)
        if not m:
            continue
        mask = gpd.read_file(os.path.join(mask_dir, f))
        damage_by_year[int(m.group(1))] = mask['geometry'].iloc[0]
    return damage_by_year


def apply_damage_mask(values, transform, damage_geom):
    if damage_geom is None or damage_geom.is_empty:
        return np.zeros_like(values)
    outside = geometry_mask([damage_geom], out_shape=values.shape, transform=transform, invert=False)
    return np.where(outside, 0, values)


def main():
    years = get_years(args.tile_dir)
    print(f'Found years: {years}')

    damage_by_year = {}
    if args.mask_damage:
        print('Loading damage mask...')
        damage_by_year = load_damage_mask(args.damage_mask_dir)

    year_data = {}
    for year in years:
        print(f'Mosaicking {year}...')
        values, transform = mosaic_year(args.tile_dir, year)
        if args.mask_damage:
            values = apply_damage_mask(values, transform, damage_by_year.get(year))
        year_data[year] = (values, transform)

    print(f'Using color scale {args.vmin}-{args.vmax}')

    os.makedirs(OUT_DIR, exist_ok=True)
    frame_paths = []
    for year in years:
        values, transform = year_data[year]
        height, width = values.shape
        left, top = transform * (0, 0)
        right, bottom = transform * (width, height)

        fig, ax = uplt.subplots(figsize=(8, 4.8), proj=DATA_CRS)
        ax.set_extent([-94, -68, 37, 48], crs=ccrs.PlateCarree())
        # GIF frames can't have real per-pixel transparency (imageio/PIL
        # quantize each frame to a palette, so NaN pixels rendered via the
        # colormap's transparent "bad" color end up filled with an arbitrary
        # solid color instead, e.g. appearing yellow). Render NaN as an
        # explicit solid color instead of relying on alpha.
        cmap = uplt.Colormap('reds1_r')
        cmap.set_bad('white')
        im = ax.imshow(np.ma.masked_invalid(values), extent=[left, right, bottom, top],
                        transform=DATA_CRS, cmap=cmap, vmin=args.vmin, vmax=args.vmax, origin='upper')
        # Mask out water bodies by painting them white on top of the image,
        # rather than rasterizing ocean/lake geometries against the pixel
        # grid (imshow's zorder keeps this cheap and resolution-independent).
        ax.add_feature(cfeature.OCEAN, facecolor='white', edgecolor='none', zorder=2)
        ax.add_feature(cfeature.LAKES, facecolor='white', edgecolor='none', zorder=2)
        ax.coastlines(color='gray5', lw=0.5, zorder=3)
        ax.add_feature(cfeature.STATES, edgecolor='gray7', lw=0.3, zorder=3)
        fig.colorbar(im, loc='r', label='EVI Decline',
                     labelsize=15, ticklabelsize=12, space=0.5, length=0.95)

        frame_path = os.path.join(OUT_DIR, f'_defoliation_frame_{year}.png')
        fig.savefig(frame_path, dpi=120, facecolor='white', transparent=False)
        uplt.close(fig)
        draw_year_label(frame_path, year)
        frame_paths.append(frame_path)

    print(f'Writing GIF to {args.out}')
    # imageio's default GIF quantization (FASTOCTREE, with dithering) blends
    # the figure's true white background with the colormap's near-white
    # shades, leaving a faint warm/yellow tint. Quantizing each frame
    # ourselves with MEDIANCUT and no dithering keeps the background exactly
    # white.
    frames = [Image.open(p).convert('RGB') for p in frame_paths]
    quantized = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
                 for f in frames]
    quantized[0].save(args.out, save_all=True, append_images=quantized[1:],
                       duration=1000, loop=0, disposal=2)

    for frame_path in frame_paths:
        os.remove(frame_path)

    print('Done.')


if __name__ == '__main__':
    main()
