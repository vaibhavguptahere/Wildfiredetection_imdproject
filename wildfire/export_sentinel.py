"""Export manageable regional Sentinel-2 composites to GeoTIFF for pipeline testing.
For final fire/smoke experiments, export individual scenes near event dates: composites can erase transient fires/smoke.
"""
import ee
import geemap
from .config import GEE_PROJECT, REGIONS, START_DATE, END_DATE, RASTERS, BANDS


def init_ee():
    try:
        import json
        from pathlib import Path
        sa_candidates = [
            Path(__file__).resolve().parents[1] / 'service_account.json',
            Path.home() / 'Downloads' / 'imdai-516108-e8aa4e48821f.json'
        ]
        sa_path = next((p for p in sa_candidates if p.exists()), None)
        if sa_path:
            with open(sa_path) as f:
                data = json.load(f)
            creds = ee.ServiceAccountCredentials(data['client_email'], str(sa_path))
            ee.Initialize(creds, project=GEE_PROJECT or data.get('project_id', ''))
            return
        ee.Initialize(project=GEE_PROJECT) if GEE_PROJECT else ee.Initialize()
    except Exception as exc:
        raise RuntimeError(f'Earth Engine initialization error: {exc}') from exc


def add_features(img):
    x = img.select(BANDS).multiply(0.0001)
    red, nir, swir1, swir2 = x.select('B4'), x.select('B8'), x.select('B11'), x.select('B12')
    eps = 1e-6
    ndfi = swir2.subtract(red).divide(swir2.add(red).max(eps)).rename('NDFI')
    nbr = nir.subtract(swir2).divide(nir.add(swir2).max(eps)).rename('NBR')
    ndvi = nir.subtract(red).divide(nir.add(red).max(eps)).rename('NDVI')
    return x.addBands([ndfi, nbr, ndvi])


def main():
    init_ee()
    for name, bbox in REGIONS.items():
        geom = ee.Geometry.Rectangle(bbox)
        col = (
            ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(geom)
            .filterDate(START_DATE, END_DATE)
            .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 80))
            .map(add_features)
        )
        count = col.size().getInfo()
        print(name, 'candidate scenes:', count)
        if count == 0:
            continue
        image = col.median().clip(geom)
        out = RASTERS / f'{name}_composite.tif'
        geemap.ee_export_image(
            image.select(BANDS + ['NDFI', 'NBR', 'NDVI']),
            filename=str(out),
            scale=20,
            region=geom,
            crs='EPSG:32644',
            file_per_band=False
        )
        print('Saved', out)


if __name__ == '__main__':
    main()
