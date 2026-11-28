"""Test suite for Uttarakhand Wildfire Detection System."""
import unittest
import numpy as np

from wildfire.config import (
    BANDS, INDICES, CHANNELS, CLASSES, PATCH_SIZE
)
from wildfire.make_patches import preview


class TestWildfireConfig(unittest.TestCase):
    def test_channels_count(self):
        self.assertEqual(len(BANDS), 10)
        self.assertEqual(len(INDICES), 3)
        self.assertEqual(len(CHANNELS), 13)
        self.assertEqual(len(CLASSES), 4)

    def test_classes_order(self):
        self.assertListEqual(CLASSES, ['clear', 'smoke', 'cloud', 'fire'])


class TestModelArchitecture(unittest.TestCase):
    def test_cnn_build_and_forward(self):
        try:
            import tensorflow as tf
            from wildfire.model import build_model
        except ImportError:
            self.skipTest("TensorFlow not installed")

        model = build_model((PATCH_SIZE, PATCH_SIZE, len(CHANNELS)))
        self.assertEqual(model.output_shape, (None, 4))

        dummy_input = np.random.randn(2, PATCH_SIZE, PATCH_SIZE, len(CHANNELS)).astype('float32')
        output = model(dummy_input, training=False)
        self.assertEqual(output.shape, (2, 4))
        sums = np.sum(output.numpy(), axis=1)
        np.testing.assert_allclose(sums, [1.0, 1.0], atol=1e-5)

    def test_unet_build_and_forward(self):
        try:
            import tensorflow as tf
            from wildfire.unet import build_unet, dice_coef, dice_loss
        except ImportError:
            self.skipTest("TensorFlow not installed")

        unet = build_unet((PATCH_SIZE, PATCH_SIZE, len(CHANNELS)))
        self.assertEqual(unet.output_shape, (None, PATCH_SIZE, PATCH_SIZE, 1))

        dummy_input = np.random.randn(1, PATCH_SIZE, PATCH_SIZE, len(CHANNELS)).astype('float32')
        output = unet(dummy_input, training=False)
        self.assertEqual(output.shape, (1, PATCH_SIZE, PATCH_SIZE, 1))

        # Test dice coefficient
        y_true = np.ones((1, 64, 64, 1), dtype='float32')
        y_pred = np.ones((1, 64, 64, 1), dtype='float32')
        score = dice_coef(y_true, y_pred).numpy()
        self.assertAlmostEqual(score, 1.0, places=4)


class TestPatchProcessing(unittest.TestCase):
    def test_preview_generation(self):
        # 64x64 patch with 13 spectral channels
        patch = np.random.uniform(0.01, 0.8, (PATCH_SIZE, PATCH_SIZE, 13)).astype('float32')
        rgb = preview(patch)
        self.assertEqual(rgb.shape, (PATCH_SIZE, PATCH_SIZE, 3))
        self.assertEqual(rgb.dtype, np.uint8)

    def test_spectral_indices_computation(self):
        red = 0.05
        nir = 0.40
        swir2 = 0.80

        # NDFI = (SWIR2 - Red) / (SWIR2 + Red)
        ndfi = (swir2 - red) / (swir2 + red)
        self.assertGreater(ndfi, 0.8)

        # NBR = (NIR - SWIR2) / (NIR + SWIR2)
        nbr = (nir - swir2) / (nir + swir2)
        self.assertLess(nbr, 0.0)

        # NDVI = (NIR - Red) / (NIR + Red)
        ndvi = (nir - red) / (nir + red)
        self.assertGreater(ndvi, 0.7)


class TestExplainableAI(unittest.TestCase):
    def test_gradcam_generation(self):
        try:
            import tensorflow as tf
            from wildfire.model import build_model
            from wildfire.gradcam import find_last_conv_layer, make_gradcam_heatmap, overlay_gradcam
        except ImportError:
            self.skipTest("TensorFlow not installed")

        model = build_model((PATCH_SIZE, PATCH_SIZE, len(CHANNELS)))
        last_conv = find_last_conv_layer(model)
        self.assertTrue(last_conv is not None)

        sample = np.random.uniform(0.0, 1.0, (1, PATCH_SIZE, PATCH_SIZE, len(CHANNELS))).astype('float32')
        heatmap = make_gradcam_heatmap(sample, model, last_conv, pred_index=3)
        self.assertEqual(heatmap.shape, (16, 16))
        self.assertTrue(np.all(np.isfinite(heatmap)))
        self.assertTrue(np.all(heatmap >= 0.0) and np.all(heatmap <= 1.0))

        # Test overlay
        rgb_dummy = np.random.randint(0, 255, (PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
        overlaid, colored_heatmap = overlay_gradcam(rgb_dummy, heatmap)
        self.assertEqual(overlaid.shape, (PATCH_SIZE, PATCH_SIZE, 3))
        self.assertEqual(colored_heatmap.shape, (PATCH_SIZE, PATCH_SIZE, 3))


if __name__ == '__main__':
    unittest.main()
