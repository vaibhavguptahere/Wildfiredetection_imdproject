import json
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from .config import OUT, MODELS, SEED
from .model import build_model


def main():
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    needed = [OUT / f'{n}.npy' for n in ('X_train', 'y_train', 'X_val', 'y_val')]
    if not all(p.exists() for p in needed):
        raise SystemExit('Run python -m wildfire.build_dataset first.')
    Xtr = np.load(OUT / 'X_train.npy')
    ytr = np.load(OUT / 'y_train.npy')
    Xv = np.load(OUT / 'X_val.npy')
    yv = np.load(OUT / 'y_val.npy')
    model = build_model(Xtr.shape[1:])
    present = np.unique(ytr)
    weights = compute_class_weight('balanced', classes=present, y=ytr)
    cw = {int(c): float(w) for c, w in zip(present, weights)}
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(MODELS / 'best_model.keras', monitor='val_loss', save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=3, factor=0.5, min_lr=1e-6),
        tf.keras.callbacks.CSVLogger(OUT / 'training_log.csv')
    ]
    model.summary()
    history = model.fit(
        Xtr, ytr,
        validation_data=(Xv, yv),
        epochs=50,
        batch_size=32,
        class_weight=cw,
        callbacks=callbacks
    )
    model.save(MODELS / 'final_model.keras')
    (OUT / 'history.json').write_text(
        json.dumps({k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=2)
    )
    print('Training complete.')


if __name__ == '__main__':
    main()
