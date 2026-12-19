"""Build an animated GIF of yearly predicted "risk map" intensity rasters.

For each year, loads the `risk_map_<year>_<variable>_ws<window_start>_wl<window_length>.tif`
raster produced by the `predict_intensity_raster`/`save_risk_map` functions in
`Notebooks/climate_anomaly_correlation.ipynb`, decodes the predicted value back into the
same -1 to 1 defoliation-intensity scale as the upscaled imagery (the regression was fit
against the raw, un-decoded upscaled pixel values, so its predictions live on that same
raw scale), and renders a map frame using ultraplot/cartopy in the same Daymet Lambert
Conformal Conic projection as the input rasters. Frames are combined into a GIF with each
year visible for 1 second.
"""

import argparse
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


RISK_MAPS_DIR = r'c:\Users\camer\NorthAmericaDefoliation\Data\Risk Maps'
OUT_DIR = r'c:\Users\camer\NorthAmericaDefoliation\Figures'
OUT_GIF = os.path.join(OUT_DIR, 'risk_map_by_year.gif')

# Directory of per-year damage_mask_<year>.gpkg files produced by
# preprocess_damage_mask.py.
DAMAGE_MASK_DIR = r'c:\Users\camer\NorthAmericaDefoliation\Data\Processed\damage_mask_buffered'

# Matches the native CRS of the risk map rasters (the Daymet V4 grid's Lambert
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

# The regression behind the risk maps was fit against the upscaled imagery's raw
# pixel values, which are linearly compressed into the 0-65535 range but actually
# vary between -1 and 1. The predicted values live on that same raw scale, so they
# need the same decoding before display.
RAW_MAX = 65535
VALUE_MIN, VALUE_MAX = -1, 1

parser = argparse.ArgumentParser(description='Create a yearly risk map GIF from predicted intensity rasters.')
parser.add_argument('--risk-maps-dir', default=RISK_MAPS_DIR)
parser.add_argument('--variable', required=True,
                     help='Climate variable the risk maps were predicted from, e.g. prcp/tmin/tmax.')
parser.add_argument('--window-start', type=int, required=True,
                     help='window_start used to generate the risk maps (months before May of the year).')
parser.add_argument('--window-length', type=int, required=True,
                     help='window_length (in months) used to generate the risk maps.')
parser.add_argument('--out', default=OUT_GIF)
parser.add_argument('--vmin', type=float, default=0, help='Min value for the color scale.')
parser.add_argument('--vmax', type=float, default=65535, help='Max value for the color scale.')
parser.add_argument('--mask-damage', action='store_true',
                     help='Zero out areas outside the buffered spongy moth / forest tent '
                          'caterpillar damage mask (see preprocess_damage_mask.py) for that year.')
parser.add_argument('--damage-mask-dir', default=DAMAGE_MASK_DIR,
                     help='Directory of per-year damage masks from preprocess_damage_mask.py.')
args = parser.parse_args()


def risk_map_filename(year, variable, window_start, window_length):
    return f'risk_map_{year}_{variable}_ws{window_start}_wl{window_length}.tif'


def get_years(risk_maps_dir, variable, window_start, window_length):
    pattern = re.compile(
        rf'risk_map_(\d{{4}})_{re.escape(variable)}_ws{window_start}_wl{window_length}\.tif$')
    years = sorted({int(m.group(1)) for f in os.listdir(risk_maps_dir) if (m := pattern.match(f))})
    return years


def load_risk_map(risk_maps_dir, year, variable, window_start, window_length):
    path = os.path.join(risk_maps_dir, risk_map_filename(year, variable, window_start, window_length))
    with rasterio.open(path) as ds:
        raw = ds.read(1)
        transform = ds.transform
    values = raw #* (VALUE_MAX - VALUE_MIN) / RAW_MAX + VALUE_MIN
    return values, transform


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
    years = get_years(args.risk_maps_dir, args.variable, args.window_start, args.window_length)
    print(f'Found years: {years}')
    if not years:
        raise FileNotFoundError(
            f'No risk maps found in {args.risk_maps_dir} for variable={args.variable!r}, '
            f'window_start={args.window_start}, window_length={args.window_length}.')

    damage_by_year = {}
    if args.mask_damage:
        print('Loading damage mask...')
        damage_by_year = load_damage_mask(args.damage_mask_dir)

    year_data = {}
    for year in years:
        print(f'Loading {year}...')
        values, transform = load_risk_map(args.risk_maps_dir, year, args.variable,
                                           args.window_start, args.window_length)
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
        cb = fig.colorbar(im, loc='r', label='Predicted Defoliation Intensity',
                          ticks=[args.vmin, args.vmax],
                          labelsize=15, ticklabelsize=12, space=0.5, length=0.95)
        cb.set_ticklabels(['Higher', 'Lower'])
        cb.ax.invert_yaxis()

        frame_path = os.path.join(OUT_DIR, f'_risk_map_frame_{year}.png')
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
