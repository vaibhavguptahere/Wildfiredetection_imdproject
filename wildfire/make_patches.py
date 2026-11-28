"""Split exported multi-band GeoTIFFs into 64x64 NumPy patches and RGB previews."""
import csv
import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image
from .config import RASTERS, PATCHES, OUT, PATCH_SIZE, CHANNELS


def preview(x):
    rgb = x[:, :, [2, 1, 0]].astype('float32')
    result = np.zeros(rgb.shape, dtype=np.uint8)
    for c in range(3):
        a = rgb[:, :, c]
        valid = np.isfinite(a)
        if valid.any():
            lo, hi = np.percentile(a[valid], [2, 98])
            result[:, :, c] = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype('uint8')
    return result


def main():
    rasters = list(RASTERS.glob('*.tif'))
    if not rasters:
        raise SystemExit(f'No GeoTIFFs in {RASTERS}. Run export_sentinel first.')
    rows = []
    for raster in rasters:
        with rasterio.open(raster) as src:
            if src.count != len(CHANNELS):
                print('Skip wrong band count:', raster, src.count)
                continue
            for row in range(0, src.height - PATCH_SIZE + 1, PATCH_SIZE):
                for col in range(0, src.width - PATCH_SIZE + 1, PATCH_SIZE):
                    win = Window(col, row, PATCH_SIZE, PATCH_SIZE)
                    a = np.moveaxis(src.read(window=win).astype('float32'), 0, -1)
                    if not np.isfinite(a).all() or np.mean(np.all(a == 0, axis=-1)) > 0.25:
                        continue
                    pid = f'{raster.stem}_{row}_{col}'
                    np.save(PATCHES / f'{pid}.npy', a)
                    Image.fromarray(preview(a)).save(PATCHES / f'{pid}.png')
                    b = rasterio.windows.bounds(win, src.transform)
                    rows.append({
                        'patch_id': pid,
                        'region': raster.stem.split('_')[0],
                        'raster': raster.name,
                        'row': row,
                        'col': col,
                        'left': b[0],
                        'bottom': b[1],
                        'right': b[2],
                        'top': b[3]
                    })
    if not rows:
        raise SystemExit('No patches created; check GeoTIFFs and their 13-band order.')
    with (OUT / 'patch_index.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    label_path = OUT / 'labels.csv'
    if not label_path.exists():
        with label_path.open('w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f, fieldnames=['patch_id', 'label', 'review_notes'])
            w.writeheader()
            for r in rows:
                w.writerow({'patch_id': r['patch_id'], 'label': '', 'review_notes': ''})
    print('Created', len(rows), 'patches. Review PNG previews and fill outputs/labels.csv with clear/smoke/cloud/fire or exclude.')


if __name__ == '__main__':
    main()
