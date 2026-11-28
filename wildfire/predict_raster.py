"""Patch-level prediction GeoJSON for a 13-band GeoTIFF in the same channel order."""
import argparse
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from shapely.geometry import box, mapping
import tensorflow as tf
from .config import PATCH_SIZE, MODELS, CLASSES


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--output', default='outputs/predictions.geojson')
    args = p.parse_args()
    modelpath = MODELS / 'best_model.keras'
    if not modelpath.exists():
        modelpath = MODELS / 'final_model.keras'
    if not modelpath.exists() or not (MODELS / 'normalization.npz').exists():
        raise SystemExit('Model/normalization missing; train first.')
    model = tf.keras.models.load_model(modelpath)
    norm = np.load(MODELS / 'normalization.npz')
    mean, std = norm['mean'], norm['std']
    features = []
    with rasterio.open(args.input) as src:
        if src.count != 13:
            raise SystemExit(f'Expected 13 channels, got {src.count}.')
        for row in range(0, src.height - PATCH_SIZE + 1, PATCH_SIZE):
            for col in range(0, src.width - PATCH_SIZE + 1, PATCH_SIZE):
                win = Window(col, row, PATCH_SIZE, PATCH_SIZE)
                x = np.moveaxis(src.read(window=win).astype('float32'), 0, -1)
                if not np.isfinite(x).all() or np.mean(np.all(x == 0, axis=-1)) > 0.25:
                    continue
                probs = model.predict(((x[None] - mean) / std).astype('float32'), verbose=0)[0]
                idx = int(probs.argmax())
                b = rasterio.windows.bounds(win, src.transform)
                features.append({
                    'type': 'Feature',
                    'geometry': mapping(box(b[0], b[1], b[2], b[3])),
                    'properties': {
                        'class': CLASSES[idx],
                        'confidence': float(probs[idx]),
                        **{f'prob_{CLASSES[i]}': float(probs[i]) for i in range(4)}
                    }
                })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'type': 'FeatureCollection', 'features': features}, indent=2))
    print('Wrote', len(features), 'patch predictions to', out)


if __name__ == '__main__':
    main()
