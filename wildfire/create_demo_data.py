"""Generates realistic synthetic Sentinel-2 13-channel GeoTIFF composites and reference data.

Enables out-of-the-box pipeline execution and testing without needing live NASA FIRMS API keys
or Google Earth Engine authentication.
"""
import csv
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from .config import RASTERS, RAW, OUT, BANDS, INDICES, CHANNELS, REGIONS, PATCH_SIZE


def generate_synthetic_raster(region_name, bbox, width=256, height=256, seed=42):
    """Creates a 13-channel multi-spectral GeoTIFF with realistic spectral signatures:
    - Forest background (high NIR, low Red, positive NDVI, high NBR)
    - Active fire zone (extremely high SWIR2/B12, high Red, negative NBR, high NDFI)
    - Smoke plume (hazy visual bands B2, B3, B4, moderate SWIR penetration)
    - Puffy clouds (high reflectance across all optical bands B2-B8)
    """
    rng = np.random.RandomState(seed)
    w, s, e, n = bbox
    transform = from_bounds(w, s, e, n, width, height)

    # Initialize 10 raw Sentinel-2 bands in reflectance scale [0, 1]
    # Channels: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12
    bands_data = np.zeros((len(BANDS), height, width), dtype='float32')

    # Base forest terrain (Chir Pine / Oak)
    bands_data[0] = rng.uniform(0.02, 0.05, (height, width))  # B2 Blue
    bands_data[1] = rng.uniform(0.04, 0.08, (height, width))  # B3 Green
    bands_data[2] = rng.uniform(0.03, 0.07, (height, width))  # B4 Red
    bands_data[3] = rng.uniform(0.08, 0.14, (height, width))  # B5 Red Edge 1
    bands_data[4] = rng.uniform(0.18, 0.28, (height, width))  # B6 Red Edge 2
    bands_data[5] = rng.uniform(0.24, 0.36, (height, width))  # B7 Red Edge 3
    bands_data[6] = rng.uniform(0.30, 0.45, (height, width))  # B8 NIR
    bands_data[7] = rng.uniform(0.32, 0.46, (height, width))  # B8A Narrow NIR
    bands_data[8] = rng.uniform(0.12, 0.22, (height, width))  # B11 SWIR 1
    bands_data[9] = rng.uniform(0.06, 0.14, (height, width))  # B12 SWIR 2

    # Add topography gradient
    y_coords, x_coords = np.mgrid[0:height, 0:width]
    topo = np.sin(x_coords / 30.0) * 0.02 + np.cos(y_coords / 40.0) * 0.02
    bands_data += topo

    # Create distinct patches for the 4 classes:
    # 1. Fire patch (at row: 64..128, col: 64..128)
    fire_mask = ((x_coords - 96)**2 + (y_coords - 96)**2) < 22**2
    bands_data[2, fire_mask] = rng.uniform(0.35, 0.60, np.sum(fire_mask))  # High Red
    bands_data[6, fire_mask] = rng.uniform(0.20, 0.30, np.sum(fire_mask))  # Depressed NIR
    bands_data[8, fire_mask] = rng.uniform(0.60, 0.85, np.sum(fire_mask))  # Extreme SWIR1
    bands_data[9, fire_mask] = rng.uniform(0.70, 0.95, np.sum(fire_mask))  # Extreme SWIR2

    # 2. Smoke patch (at row: 64..128, col: 128..192)
    smoke_mask = ((x_coords - 160)**2 / 1.5 + (y_coords - 96)**2) < 25**2
    bands_data[0, smoke_mask] += rng.uniform(0.15, 0.30, np.sum(smoke_mask))  # Elevated Blue
    bands_data[1, smoke_mask] += rng.uniform(0.12, 0.25, np.sum(smoke_mask))  # Elevated Green
    bands_data[2, smoke_mask] += rng.uniform(0.10, 0.20, np.sum(smoke_mask))  # Elevated Red
    bands_data[6, smoke_mask] *= 0.85  # Partially attenuated NIR

    # 3. Cloud patch (at row: 128..192, col: 64..128)
    cloud_mask = ((x_coords - 96)**2 + (y_coords - 160)**2) < 28**2
    for b_idx in range(len(BANDS)):
        bands_data[b_idx, cloud_mask] = rng.uniform(0.65, 0.95, np.sum(cloud_mask))

    # 4. Clear forest patch (at row: 0..64, col: 0..64) - baseline forest

    # Clip to valid reflectance range
    bands_data = np.clip(bands_data, 0.001, 1.0)

    # Calculate 3 Spectral Fire Indices:
    # NDFI = (SWIR2 - Red) / (SWIR2 + Red)
    red = bands_data[2]
    nir = bands_data[6]
    swir2 = bands_data[9]
    eps = 1e-6

    ndfi = (swir2 - red) / np.maximum(swir2 + red, eps)
    nbr = (nir - swir2) / np.maximum(nir + swir2, eps)
    ndvi = (nir - red) / np.maximum(nir + red, eps)

    # Stack all 13 channels
    all_channels = np.concatenate([bands_data, ndfi[None], nbr[None], ndvi[None]], axis=0)

    # Save to GeoTIFF
    out_path = RASTERS / f'{region_name}_composite.tif'
    with rasterio.open(
        out_path, 'w',
        driver='GTiff',
        height=height,
        width=width,
        count=13,
        dtype=all_channels.dtype,
        crs='EPSG:32644',
        transform=transform
    ) as dst:
        for i in range(13):
            dst.write(all_channels[i], i + 1)
            dst.set_band_description(i + 1, CHANNELS[i])

    print(f"Generated synthetic 13-channel raster: {out_path}")
    return out_path


def generate_all_demo_data():
    """Generates synthetic composites for Garhwal, Kumaon, and Terai."""
    print("Generating synthetic Sentinel-2 composites for demonstration...")
    for region_name, bbox in REGIONS.items():
        generate_synthetic_raster(region_name, bbox, width=256, height=256, seed=42 + len(region_name))

    # Also generate mock FIRMS detection CSV
    firms_dir = RAW / 'firms'
    firms_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {'latitude': 30.15, 'longitude': 79.25, 'brightness': 345.2, 'scan': 0.38, 'track': 0.36, 'acq_date': '2023-05-15', 'acq_time': 730, 'satellite': 'N', 'confidence': 'nominal', 'version': '2.0NRT', 'bright_t31': 295.4, 'frp': 24.8, 'daynight': 'D', 'region': 'garhwal'},
        {'latitude': 29.80, 'longitude': 79.60, 'brightness': 358.7, 'scan': 0.40, 'track': 0.37, 'acq_date': '2023-05-18', 'acq_time': 815, 'satellite': 'N', 'confidence': 'high', 'version': '2.0NRT', 'bright_t31': 301.2, 'frp': 38.6, 'daynight': 'D', 'region': 'kumaon'},
        {'latitude': 29.10, 'longitude': 79.15, 'brightness': 338.4, 'scan': 0.39, 'track': 0.36, 'acq_date': '2023-05-20', 'acq_time': 745, 'satellite': 'N', 'confidence': 'nominal', 'version': '2.0NRT', 'bright_t31': 292.0, 'frp': 18.2, 'daynight': 'D', 'region': 'terai'}
    ]
    with (firms_dir / 'all_regions_latest.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("Saved sample FIRMS detections to data/raw/firms/all_regions_latest.csv")


def auto_label_demo_patches():
    """Auto-labels generated demo patches into outputs/labels.csv based on synthetic layout."""
    ip = OUT / 'patch_index.csv'
    if not ip.exists():
        print("Run python -m wildfire.make_patches first before auto-labeling.")
        return

    import pandas as pd
    df = pd.read_csv(ip)
    labels = []
    for r in df.itertuples():
        row, col = r.row, r.col
        # Matching our synthetic patch placement (64x64 grids inside 256x256):
        if row == 64 and col == 64:
            lbl = 'fire'
        elif row == 64 and col == 128:
            lbl = 'smoke'
        elif row == 128 and col == 64:
            lbl = 'cloud'
        else:
            lbl = 'clear'
        labels.append({'patch_id': r.patch_id, 'label': lbl, 'review_notes': 'Auto-assigned demo label'})

    label_df = pd.DataFrame(labels)
    label_df.to_csv(OUT / 'labels.csv', index=False)
    print(f"Auto-labeled {len(label_df)} patches in outputs/labels.csv for demonstration.")


def main():
    generate_all_demo_data()


if __name__ == '__main__':
    main()
