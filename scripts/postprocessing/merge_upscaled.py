import os
import re
from collections import defaultdict
from glob import glob

import numpy as np
import rasterio
from rasterio.merge import merge

upscaled_dir = "../../Data/Upscaled/upscaled_imagery"
tile_paths = glob(f"{upscaled_dir}/upscaled__*_tile_*.tif")

# Group tiles by year
tiles_by_year = defaultdict(list)
for path in tile_paths:
    match = re.search(r"upscaled__(\d{4})_tile_\d+\.tif$", path)
    tiles_by_year[match.group(1)].append(path)

merged_dir = "../../Data/Upscaled/merged_imagery"
os.makedirs(merged_dir, exist_ok=True)

merged_rasters = {}
for year, paths in sorted(tiles_by_year.items()):
    datasets = [rasterio.open(path) for path in paths]
    mosaic_array, mosaic_transform = merge(datasets, nodata=np.nan)

    out_meta = datasets[0].meta.copy()
    out_meta.update({
        "height": mosaic_array.shape[1],
        "width": mosaic_array.shape[2],
        "transform": mosaic_transform,
    })

    out_path = f"{merged_dir}/upscaled_{year}.tif"
    with rasterio.open(out_path, "w", **out_meta) as dest:
        dest.write(mosaic_array)

    for dataset in datasets:
        dataset.close()

    merged_rasters[year] = out_path
    print(f"Merged {len(paths)} tiles for {year} -> {out_path}")