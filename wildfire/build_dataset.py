"""Build arrays with a geographic Terai holdout and training-only normalization."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import PATCHES, OUT, MODELS, CLASSES, CLASS_TO_ID, PATCH_SIZE, CHANNELS, SEED


def main():
    ip, lp = OUT / 'patch_index.csv', OUT / 'labels.csv'
    if not ip.exists() or not lp.exists():
        raise SystemExit('Run make_patches first.')
    index = pd.read_csv(ip)
    labels = pd.read_csv(lp).fillna('')
    df = index.merge(labels[['patch_id', 'label']], on='patch_id', how='left')
    df['label'] = df.label.astype(str).str.strip().str.lower()
    df = df[df.label.isin(CLASSES)].copy()
    if df.empty:
        raise SystemExit('No valid labels. Fill labels.csv after inspecting each preview.')
    test = df[df.region == 'terai']
    dev = df[df.region != 'terai']
    if test.empty:
        raise SystemExit('No labeled Terai patches; geographic test cannot be created.')
    if dev.label.nunique() < 2:
        raise SystemExit('Need at least two classes in Garhwal/Kumaon development set.')
    train, val = train_test_split(dev, test_size=0.2, random_state=SEED, stratify=dev.label)

    def load(frame):
        xs = []
        ys = []
        for r in frame.itertuples():
            p = PATCHES / f'{r.patch_id}.npy'
            if p.exists():
                xs.append(np.load(p).astype('float32'))
                ys.append(CLASS_TO_ID[r.label])
        if not xs:
            return np.empty((0, PATCH_SIZE, PATCH_SIZE, len(CHANNELS)), dtype='float32'), np.array([], dtype='int64')
        return np.stack(xs), np.asarray(ys, dtype='int64')

    sets = {name: load(frame) for name, frame in [('train', train), ('val', val), ('test', test)]}
    if any(len(y) == 0 for x, y in sets.values()):
        raise SystemExit('One split is empty. Add reviewed labels to each required region/class.')
    mean = sets['train'][0].mean((0, 1, 2), keepdims=True)
    std = sets['train'][0].std((0, 1, 2), keepdims=True)
    std[std < 1e-6] = 1
    for name, (x, y) in sets.items():
        np.save(OUT / f'X_{name}.npy', ((x - mean) / std).astype('float32'))
        np.save(OUT / f'y_{name}.npy', y)
    np.savez(MODELS / 'normalization.npz', mean=mean, std=std)
    (MODELS / 'class_names.json').write_text(json.dumps(CLASSES, indent=2))
    print('Split sizes:', {k: len(v[1]) for k, v in sets.items()}, '(test is Terai)')


if __name__ == '__main__':
    main()
