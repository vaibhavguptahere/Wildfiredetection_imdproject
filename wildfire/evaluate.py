import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from .config import OUT, MODELS, CLASSES


def main():
    path = MODELS / 'best_model.keras'
    if not path.exists():
        path = MODELS / 'final_model.keras'
    if not path.exists():
        raise SystemExit('Train a model first.')
    X = np.load(OUT / 'X_test.npy')
    y = np.load(OUT / 'y_test.npy')
    model = tf.keras.models.load_model(path)
    probs = model.predict(X, verbose=1)
    pred = probs.argmax(1)
    print(classification_report(y, pred, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0))
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(OUT / 'terai_confusion_matrix.csv')
    report = classification_report(
        y, pred, labels=range(len(CLASSES)), target_names=CLASSES, output_dict=True, zero_division=0
    )
    (OUT / 'terai_report.json').write_text(json.dumps(report, indent=2))
    pd.DataFrame({
        'true_class': [CLASSES[i] for i in y],
        'predicted_class': [CLASSES[i] for i in pred],
        **{f'prob_{CLASSES[i]}': probs[:, i] for i in range(len(CLASSES))}
    }).to_csv(OUT / 'terai_predictions.csv', index=False)


if __name__ == '__main__':
    main()
