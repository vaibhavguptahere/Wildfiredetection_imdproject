"""Geographic Domain Adaptation & Transfer Learning for Terai Plains.

Implements the domain adaptation pipeline described in Section V-B of the IEEE paper:
- Garhwal and Kumaon mountain-trained feature extractors are frozen.
- Upper classification layers are fine-tuned on a small set of local Terai patches.
- Evaluates adaptation gain on Terai geographic holdout.
"""
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from .config import OUT, MODELS, CLASSES, SEED


def adapt_to_terai(fine_tune_epochs=15, fine_tune_lr=1e-4):
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    model_path = MODELS / 'best_model.keras'
    if not model_path.exists():
        model_path = MODELS / 'final_model.keras'
    if not model_path.exists():
        raise SystemExit("Train base model first before running domain adaptation.")

    X_test = np.load(OUT / 'X_test.npy')
    y_test = np.load(OUT / 'y_test.npy')

    if len(y_test) < 4:
        raise SystemExit("Not enough Terai patches to split into adaptation and evaluation sets.")

    # Split Terai holdout: 30% for adaptation fine-tuning, 70% for holdout evaluation
    n_adapt = max(2, int(0.3 * len(y_test)))
    perm = np.random.permutation(len(y_test))
    adapt_idx, eval_idx = perm[:n_adapt], perm[n_adapt:]

    X_adapt, y_adapt = X_test[adapt_idx], y_test[adapt_idx]
    X_eval, y_eval = X_test[eval_idx], y_test[eval_idx]

    # Load pre-trained model
    base_model = tf.keras.models.load_model(model_path)

    # Initial evaluation on Terai eval set before adaptation
    init_preds = base_model.predict(X_eval, verbose=0).argmax(axis=1)
    report_before = classification_report(
        y_eval, init_preds, labels=range(len(CLASSES)), target_names=CLASSES, output_dict=True, zero_division=0
    )

    # Freeze convolutional feature extraction layers
    for layer in base_model.layers:
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.BatchNormalization)):
            layer.trainable = False
        else:
            layer.trainable = True

    # Re-compile with smaller learning rate for fine-tuning
    base_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print(f"Fine-tuning on {n_adapt} Terai patches with frozen conv backbone...")
    base_model.fit(
        X_adapt, y_adapt,
        epochs=fine_tune_epochs,
        batch_size=min(16, n_adapt),
        verbose=1
    )

    # Final evaluation after domain adaptation
    final_preds = base_model.predict(X_eval, verbose=0).argmax(axis=1)
    report_after = classification_report(
        y_eval, final_preds, labels=range(len(CLASSES)), target_names=CLASSES, output_dict=True, zero_division=0
    )

    # Save adapted model and metrics
    adapted_model_path = MODELS / 'adapted_terai_model.keras'
    base_model.save(adapted_model_path)

    comparison = {
        'terai_eval_samples': len(y_eval),
        'terai_adapt_samples': len(y_adapt),
        'accuracy_before': report_before['accuracy'],
        'accuracy_after': report_after['accuracy'],
        'report_before': report_before,
        'report_after': report_after
    }
    (OUT / 'domain_adaptation_results.json').write_text(json.dumps(comparison, indent=2))
    print(f"Domain adaptation complete! Accuracy before: {report_before['accuracy']:.4f} -> after: {report_after['accuracy']:.4f}")
    print(f"Saved adapted model to {adapted_model_path}")
    return comparison


if __name__ == '__main__':
    adapt_to_terai()
