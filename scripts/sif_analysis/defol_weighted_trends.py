"""Compute a daily, defoliation-area-weighted average of TROPOMI SIF.

For a given outbreak region, each day's TROPOMI SIF observations (footprint
polygons in Data/SIF/0_10_mask) are averaged together, weighting each
observation by the area of defoliated forest (Data/OutbreakMasks/0_10) its
footprint overlaps. Observations whose footprint overlaps too little
defoliated area can optionally be dropped before averaging via
--min-overlap-m2.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds, transform as window_transform

REPO_ROOT = Path(__file__).resolve().parents[2]
SIF_DIR = REPO_ROOT / "Data" / "SIF" / "0_10_mask"
MASK_DIR = REPO_ROOT / "Data" / "OutbreakMasks" / "0_10"

SIF_PKL_PREFIX = "SingleObs_Poly_TROPOMISIF743daily_743ErrorSmaller10_SIFin-2to5_"
SIF_PKL_SUFFIX = "_0_10_US_2019_2025_WTOA_new.pkl"


def available_regions():
    """Region names with both a SIF footprint pickle and a defoliation mask."""
    pattern = re.compile(f"^{re.escape(SIF_PKL_PREFIX)}(.+){re.escape(SIF_PKL_SUFFIX)}$")
    regions = []
    for path in sorted(SIF_DIR.glob(f"{SIF_PKL_PREFIX}*{SIF_PKL_SUFFIX}")):
        match = pattern.match(path.name)
        if match and (MASK_DIR / f"{match.group(1)}.tif").exists():
            regions.append(match.group(1))
    return regions


def load_footprints(region):
    """Load a region's TROPOMI SIF footprint GeoDataFrame (EPSG:4326)."""
    path = SIF_DIR / f"{SIF_PKL_PREFIX}{region}{SIF_PKL_SUFFIX}"
    if not path.exists():
        raise FileNotFoundError(
            f"No SIF footprint file for region '{region}' (looked for {path}). "
            f"Available regions: {', '.join(available_regions())}"
        )
    return pd.read_pickle(path)


def load_defoliation_mask(region):
    """Load a region's binary defoliation mask raster (band, transform, CRS,
    native (equal-area) CRS pixel area in m^2)."""
    path = MASK_DIR / f"{region}.tif"
    if not path.exists():
        raise FileNotFoundError(f"No defoliation mask for region '{region}' (looked for {path})")

    with rasterio.open(path) as src:
        band = src.read(1)
        transform = src.transform
        crs = src.crs
    pixel_area_m2 = abs(transform.a * transform.e)
    return band, transform, crs, pixel_area_m2


def compute_defoliated_overlap_area(footprints, mask_band, mask_transform, mask_crs, pixel_area_m2):
    """Area (m^2) of defoliated forest each footprint polygon overlaps.

    Footprints are reprojected into the mask's (equal-area) CRS. Each
    footprint's defoliated-pixel count is found by rasterizing it into just
    the small raster window its bounding box covers, rather than vectorizing
    the whole mask or intersecting it against the mask polygon-by-polygon
    (both far too slow at hundreds of thousands of footprints).
    """
    footprints_proj = footprints.geometry.to_crs(mask_crs)
    height, width = mask_band.shape

    areas = np.zeros(len(footprints_proj))
    for i, geom in enumerate(footprints_proj.values):
        win = from_bounds(*geom.bounds, transform=mask_transform).round_offsets().round_lengths()
        col_off = max(0, int(win.col_off))
        row_off = max(0, int(win.row_off))
        col_end = min(width, int(win.col_off + win.width))
        row_end = min(height, int(win.row_off + win.height))
        if col_end <= col_off or row_end <= row_off:
            continue

        mask_window = mask_band[row_off:row_end, col_off:col_end]
        if not mask_window.any():
            continue

        win_transform = window_transform(
            rasterio.windows.Window(col_off, row_off, col_end - col_off, row_end - row_off),
            mask_transform,
        )
        footprint_window = rasterize(
            [(geom, 1)], out_shape=mask_window.shape, transform=win_transform, fill=0, dtype="uint8"
        )
        areas[i] = np.count_nonzero((footprint_window == 1) & (mask_window == 1)) * pixel_area_m2
    return areas


def daily_weighted_average(observations, sif_column, weight_column, min_overlap_m2):
    """Daily defoliation-area-weighted average of a SIF column.

    Observations with weight below min_overlap_m2 are dropped entirely
    before averaging.
    """
    df = observations.dropna(subset=[sif_column, weight_column]).copy()
    df = df[df[weight_column] >= min_overlap_m2]

    df["date"] = pd.to_datetime(dict(year=df["Year"], month=df["Month"], day=df["Day"]))
    df["_weighted_value"] = df[sif_column] * df[weight_column]

    daily = df.groupby("date").agg(
        n_obs=("_weighted_value", "size"),
        total_weight_m2=(weight_column, "sum"),
        weighted_sum=("_weighted_value", "sum"),
    )
    daily["weighted_mean"] = daily["weighted_sum"] / daily["total_weight_m2"]
    return daily[["n_obs", "total_weight_m2", "weighted_mean"]].reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", "-r", default=None,
                         help="Region name shared by the SIF pickle and defoliation mask "
                              "filenames, e.g. Adirondacks1_2021. Required unless "
                              "--list-regions is given.")
    parser.add_argument("--sif-column", default="SIF_743",
                         help="SIF column to average (default: SIF_743)")
    parser.add_argument("--min-overlap-m2", type=float, default=0.0,
                         help="Exclude observations whose footprint overlaps less than "
                              "this much defoliated area (in m^2) before averaging")
    parser.add_argument("--output", "-o", default=None,
                         help="Output CSV path (default: Data/SIF/0_10_mask/"
                              "daily_defol_weighted_sif_<region>.csv)")
    parser.add_argument("--list-regions", action="store_true",
                         help="List available regions and exit")
    args = parser.parse_args()

    if args.list_regions:
        for region in available_regions():
            print(region)
        return

    if args.region is None:
        parser.error("--region is required unless --list-regions is given")

    footprints = load_footprints(args.region)
    if args.sif_column not in footprints.columns:
        raise ValueError(
            f"'{args.sif_column}' is not a column in the SIF data for region '{args.region}'. "
            f"Available columns: {', '.join(footprints.columns)}"
        )

    mask_band, mask_transform, mask_crs, pixel_area_m2 = load_defoliation_mask(args.region)
    footprints["defol_overlap_m2"] = compute_defoliated_overlap_area(
        footprints, mask_band, mask_transform, mask_crs, pixel_area_m2
    )

    daily = daily_weighted_average(
        footprints, args.sif_column, "defol_overlap_m2", args.min_overlap_m2
    )

    output_path = Path(args.output) if args.output else SIF_DIR / f"daily_defol_weighted_sif_{args.region}.csv"
    daily.to_csv(output_path, index=False)
    print(f"Wrote {len(daily)} daily records to {output_path}")


if __name__ == "__main__":
    main()
