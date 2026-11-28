"""Test suite for the Uttarakhand Wildfire Detection System."""
import unittest
import numpy as np
from pathlib import Path

from wildfire.config import (
    ROOT, RASTERS, PATCHES, OUT, MODELS, CLASSES,
    BANDS, INDICES, CHANNELS, PATCH_SIZE
)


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
            self.skipTest("TensorFlow not installed yet")

        model = build_model((PATCH_SIZE, PATCH_SIZE, len(CHANNELS)))
        self.assertEqual(model.output_shape, (None, 4))
        
        # Test forward pass with dummy batch
        dummy_input = np.random.randn(2, 64, 64, 13).astype('float32')
        output = model(dummy_input, training=False)
        self.assertEqual(output.shape, (2, 4))
        # Ensure softmax sums to 1
        sums = np.sum(output.numpy(), axis=1)
        np.testing.assert_allclose(sums, [1.0, 1.0], atol=1e-5)

    def test_unet_build_and_forward(self):
        try:
            import tensorflow as tf
            from wildfire.unet import build_unet
        except ImportError:
            self.skipTest("TensorFlow not installed yet")

        unet = build_unet((PATCH_SIZE, PATCH_SIZE, len(CHANNELS)))
        self.assertEqual(unet.output_shape, (None, 64, 64, 1))

        dummy_input = np.random.randn(1, 64, 64, 13).astype('float32')
        output = unet(dummy_input, training=False)
        self.assertEqual(output.shape, (1, 64, 64, 1))


class TestSyntheticDataAndPatches(unittest.TestCase):
    def test_synthetic_raster_and_patches(self):
        try:
            import rasterio
            from wildfire.create_demo_data import generate_synthetic_raster
            from wildfire.make_patches import preview
        except ImportError:
            self.skipTest("rasterio not installed yet")

        test_raster = RASTERS / 'test_composite.tif'
        generate_synthetic_raster('test', [79.0, 29.0, 79.5, 29.5], width=128, height=128)
        self.assertTrue(test_raster.exists())

        with rasterio.open(test_raster) as src:
            self.assertEqual(src.count, 13)
            self.assertEqual(src.width, 128)
            self.assertEqual(src.height, 128)
            patch = src.read()
            rgb = preview(np.moveaxis(patch, 0, -1))
            self.assertEqual(rgb.shape, (128, 128, 3))
            self.assertEqual(rgb.dtype, np.uint8)

        if test_raster.exists():
            test_raster.unlink()


if __name__ == '__main__':
    unittest.main()
