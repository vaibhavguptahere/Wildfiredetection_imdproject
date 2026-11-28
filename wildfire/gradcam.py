"""Explainable AI (Grad-CAM) for Uttarakhand Wildfire CNN.

Computes Gradient-weighted Class Activation Mapping (Grad-CAM) heatmaps
to eliminate black-box opacity and verify whether fire alerts trigger on
real thermal/smoke anomalies or harmless surface artifacts.
Described in Section V-C of the IEEE paper.
"""
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.cm as cm
from .config import CLASSES, MODELS, OUT
from .make_patches import preview


def find_last_conv_layer(model):
    """Finds the last 4D convolutional layer in the Keras model."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    for layer in reversed(model.layers):
        if 'conv' in layer.name.lower():
            return layer.name
    raise ValueError("No 4D convolutional layer found in model.")


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """Generates a Grad-CAM heatmap for a single image array of shape (1, H, W, C)."""
    # Create sub-model that maps input to last conv layer output and predictions
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    # Gradient of the output class score w.r.t. the last conv layer feature map
    grads = tape.gradient(class_channel, last_conv_layer_output)

    # Channel-wise mean of gradients (importance weights alpha_k)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weighted combination of feature maps
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Apply ReLU to retain only features that contribute positively to the class
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()


def overlay_gradcam(rgb_image, heatmap, alpha=0.4, colormap='jet'):
    """Overlays Grad-CAM heatmap on RGB preview image (H, W, 3) uint8."""
    # Resize heatmap to match image size
    heatmap_resized = Image.fromarray(np.uint8(255 * heatmap)).resize(
        (rgb_image.shape[1], rgb_image.shape[0]), Image.Resampling.BILINEAR
    )
    heatmap_arr = np.array(heatmap_resized) / 255.0

    # Colorize heatmap
    try:
        import matplotlib
        color_map = matplotlib.colormaps[colormap]
    except Exception:
        color_map = cm.get_cmap(colormap)
    colored_heatmap = color_map(heatmap_arr)[:, :, :3]
    colored_heatmap = np.uint8(255 * colored_heatmap)

    # Superimpose heatmap on RGB image
    superimposed = np.uint8(rgb_image * (1.0 - alpha) + colored_heatmap * alpha)
    return superimposed, colored_heatmap


def explain_patch(patch_npy_path, target_class='fire', output_path=None):
    """Generates and saves Grad-CAM explanation for a patch file."""
    model_path = MODELS / 'best_model.keras'
    if not model_path.exists():
        model_path = MODELS / 'final_model.keras'
    if not model_path.exists() or not (MODELS / 'normalization.npz').exists():
        raise SystemExit("Model or normalization missing. Train model first.")

    model = tf.keras.models.load_model(model_path)
    norm = np.load(MODELS / 'normalization.npz')
    mean, std = norm['mean'], norm['std']

    patch = np.load(patch_npy_path).astype('float32')
    rgb = preview(patch)

    norm_patch = ((patch[None] - mean) / std).astype('float32')
    preds = model.predict(norm_patch, verbose=0)[0]

    class_idx = CLASSES.index(target_class) if target_class in CLASSES else int(preds.argmax())
    last_conv = find_last_conv_layer(model)

    heatmap = make_gradcam_heatmap(norm_patch, model, last_conv, pred_index=class_idx)
    overlay, _ = overlay_gradcam(rgb, heatmap)

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(out_p)
        print(f"Saved Grad-CAM overlay to {out_p}")

    return {
        'rgb': rgb,
        'heatmap': heatmap,
        'overlay': overlay,
        'predicted_class': CLASSES[int(preds.argmax())],
        'confidence': float(preds.max()),
        'probabilities': {CLASSES[i]: float(preds[i]) for i in range(len(CLASSES))}
    }


def main():
    p = argparse.ArgumentParser(description="Generate Grad-CAM explanation for a patch.")
    p.add_argument('--patch', required=True, help="Path to .npy patch")
    p.add_argument('--class_name', default='fire', choices=CLASSES, help="Target class to explain")
    p.add_argument('--output', default='outputs/gradcam_explanation.png', help="Output overlay PNG path")
    args = p.parse_args()
    explain_patch(args.patch, target_class=args.class_name, output_path=args.output)


if __name__ == '__main__':
    main()
