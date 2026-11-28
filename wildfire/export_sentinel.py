"""Export manageable regional Sentinel-2 composites to GeoTIFF for pipeline testing.
For final fire/smoke experiments, export individual scenes near event dates: composites can erase transient fires/smoke.
"""
import ee
import geemap
from .config import GEE_PROJECT, REGIONS, START_DATE, END_DATE, RASTERS, BANDS


def init_ee():
    try:
        ee.Initialize(project=GEE_PROJECT) if GEE_PROJECT else ee.Initialize()
        print(f"Initialized Earth Engine with project: {GEE_PROJECT}")
    except Exception as exc:
        raise RuntimeError(f"Earth Engine initialization error: {exc}") from exc


def add_features(img):
    x = img.select(BANDS).multiply(0.0001)
    red, nir, swir1, swir2 = x.select('B4'), x.select('B8'), x.select('B11'), x.select('B12')
    eps = 1e-6
    ndfi = swir2.subtract(red).divide(swir2.add(red).max(eps)).rename('NDFI')
    nbr = nir.subtract(swir2).divide(nir.add(swir2).max(eps)).rename('NBR')
    ndvi = nir.subtract(red).divide(nir.add(red).max(eps)).rename('NDVI')
    return x.addBands([ndfi, nbr, ndvi])


# Representative wildfire focus centers for manageable multi-spectral downloads
REGION_CENTERS = {
    'garhwal': [78.85, 30.15],  # Pauri / Tehri Garhwal pine division
    'kumaon': [79.55, 29.50],   # Almora / Nainital hill division
    'terai': [79.15, 29.00]     # Terai plains / foothills buffer
}

def main():
    init_ee()
    for name, center in REGION_CENTERS.items():
        # Focus on representative ~18 km x 18 km fire division
        geom = ee.Geometry.Rectangle([center[0]-0.08, center[1]-0.08, center[0]+0.08, center[1]+0.08])
        col = (
            ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(geom)
            .filterDate('2023-04-01', '2023-05-31')  # Peak pre-monsoon wildfire season
            .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 30))
            .map(add_features)
        )
        count = col.size().getInfo()
        print(f"{name}: found {count} real Sentinel-2 candidate scenes in peak fire season.")
        if count == 0:
            continue
        image = col.median().clip(geom)
        out = RASTERS / f'{name}_composite.tif'
        print(f"Downloading real 13-channel Sentinel-2 composite for {name}...")
        geemap.ee_export_image(
            image.select(BANDS + ['NDFI', 'NBR', 'NDVI']),
            filename=str(out),
            scale=30,
            region=geom,
            crs='EPSG:32644',
            file_per_band=False
        )
        print(f"Successfully saved real satellite composite: {out}")


if __name__ == '__main__':
    main()
