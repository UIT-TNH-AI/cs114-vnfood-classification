import unittest

import numpy as np
from PIL import Image

from app.preprocess import (
    apply_real_world_preprocess,
    auto_contrast,
    center_crop_ratio,
    gray_world_white_balance,
    image_diagnostics,
    model_input_crop,
    sharpen_light,
)


class PreprocessTests(unittest.TestCase):
    def test_center_crop_ratio(self):
        img = Image.new("RGB", (200, 100), (120, 120, 120))
        cropped = center_crop_ratio(img, 0.80)
        self.assertEqual(cropped.size, (160, 80))

    def test_gray_world_reduces_warm_tint(self):
        arr = np.full((64, 64, 3), [180, 130, 90], dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        before = image_diagnostics(img)["warmth"]
        balanced = gray_world_white_balance(img)
        after = image_diagnostics(balanced)["warmth"]
        self.assertLess(abs(after - 1.0), abs(before - 1.0))

    def test_gray_world_handles_black_image(self):
        img = Image.new("RGB", (32, 32), (0, 0, 0))
        out = gray_world_white_balance(img)
        self.assertEqual(out.size, (32, 32))

    def test_auto_contrast_and_sharpen_preserve_dimensions(self):
        arr = np.linspace(60, 140, 64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
        img = Image.fromarray(arr, mode="RGB")
        stretched = auto_contrast(img)
        self.assertGreater(image_diagnostics(stretched)["contrast"], image_diagnostics(img)["contrast"])
        sharp = sharpen_light(stretched)
        self.assertEqual(sharp.size, (64, 64))

    def test_pipeline_order_and_steps(self):
        img = Image.new("RGB", (100, 100), (150, 110, 80))
        out, steps = apply_real_world_preprocess(
            img, tight_crop=True, white_balance=True, contrast=True, sharpen=True
        )
        self.assertEqual(out.size, (80, 80))
        self.assertEqual(len(steps), 4)

    def test_model_input_crop_exact_size(self):
        img = Image.new("RGB", (640, 480), (100, 120, 130))
        self.assertEqual(model_input_crop(img, 288).size, (288, 288))
        self.assertEqual(model_input_crop(img, 224).size, (224, 224))

    def test_diagnostics_flags_dim_and_warm(self):
        dim = Image.new("RGB", (100, 100), (40, 40, 40))
        self.assertTrue(any("tối" in h for h in image_diagnostics(dim)["hints"]))
        warm = Image.new("RGB", (100, 100), (200, 150, 90))
        self.assertTrue(any("ám vàng" in h for h in image_diagnostics(warm)["hints"]))
