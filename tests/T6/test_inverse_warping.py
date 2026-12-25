"""Unit tests for the NumPy-only T6 inverse warping implementation."""

from __future__ import annotations

import ast
import inspect
import unittest
from pathlib import Path

import numpy as np

from src.T6.inverse_warping import warp_bilinear


class TestInverseWarping(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(30, dtype=np.uint8).reshape(5, 6)

    def test_identity_uint8_is_exact(self):
        result = warp_bilinear(self.image, np.eye(3), (6, 5))
        np.testing.assert_array_equal(result, self.image)

    def test_integer_translation_with_constant_border(self):
        H = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
        result = warp_bilinear(self.image, H, (6, 5), border_value=0)
        expected = np.zeros_like(self.image)
        expected[1:, 2:] = self.image[:-1, :-2]
        np.testing.assert_array_equal(result, expected)

    def test_fractional_translation_bilinear_value(self):
        source = np.array([[0.0, 10.0], [20.0, 30.0]], dtype=np.float64)
        # Destination (0,0) samples source (0.5,0.5).
        H = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]])
        result = warp_bilinear(source, H, (1, 1), border_value=0)
        self.assertAlmostEqual(float(result[0, 0]), 15.0, places=12)

    def test_grayscale_and_color_are_supported(self):
        gray = warp_bilinear(self.image, np.eye(3), (6, 5))
        color = np.stack([self.image, self.image + 1, self.image + 2], axis=-1)
        color_result = warp_bilinear(color, np.eye(3), (6, 5))
        self.assertEqual(gray.shape, (5, 6))
        self.assertEqual(color_result.shape, (5, 6, 3))
        np.testing.assert_array_equal(color_result, color)

    def test_partial_constant_border_interpolation(self):
        source = np.array([[100.0, 100.0], [100.0, 100.0]])
        # Destination (0,0) maps to source x=-0.5, y=0.5: half border, half image.
        H = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        result = warp_bilinear(source, H, (1, 1), border_value=0)
        self.assertAlmostEqual(float(result[0, 0]), 50.0, places=12)

    def test_per_channel_border_value(self):
        source = np.ones((2, 2, 3), dtype=np.float32) * 100
        H = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        result = warp_bilinear(source, H, (1, 1), border_value=(10, 20, 30))
        np.testing.assert_allclose(result[0, 0], [55, 60, 65], atol=1e-6)

    def test_last_row_and_column_identity(self):
        result = warp_bilinear(self.image, np.eye(3), (6, 5))
        self.assertEqual(int(result[-1, -1]), int(self.image[-1, -1]))
        np.testing.assert_array_equal(result[-1, :], self.image[-1, :])
        np.testing.assert_array_equal(result[:, -1], self.image[:, -1])

    def test_support_and_interior_masks(self):
        _, support, interior = warp_bilinear(
            self.image, np.eye(3), (6, 5), return_masks=True
        )
        self.assertTrue(support.all())
        self.assertEqual(int(interior.sum()), (5 - 1) * (6 - 1))

    def test_float_dtype_is_preserved(self):
        source = self.image.astype(np.float32) / 255.0
        result = warp_bilinear(source, np.eye(3), (6, 5))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, source, atol=1e-7)

    def test_block_processing_matches_single_block(self):
        H = np.array([[0.98, 0.03, 0.7], [-0.02, 1.01, 0.4], [0.0005, -0.0003, 1.0]])
        whole = warp_bilinear(self.image, H, (8, 7), block_rows=None)
        chunked = warp_bilinear(self.image, H, (8, 7), block_rows=2)
        np.testing.assert_array_equal(whole, chunked)

    def test_perspective_transform_returns_expected_shape_and_finite_values(self):
        H = np.array([[1.0, 0.02, 1.0], [0.01, 1.0, 0.5], [0.001, -0.0005, 1.0]])
        result = warp_bilinear(self.image, H, (9, 8), border_value=7)
        self.assertEqual(result.shape, (8, 9))
        self.assertTrue(np.isfinite(result).all())

    def test_singular_homography_is_rejected(self):
        singular = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=float)
        with self.assertRaises(ValueError):
            warp_bilinear(self.image, singular, (6, 5))

    def test_invalid_output_size_is_rejected(self):
        with self.assertRaises(ValueError):
            warp_bilinear(self.image, np.eye(3), (0, 5))
        with self.assertRaises(ValueError):
            warp_bilinear(self.image, np.eye(3), (6.5, 5))

    def test_invalid_image_is_rejected(self):
        with self.assertRaises(ValueError):
            warp_bilinear(np.zeros((0, 3)), np.eye(3), (3, 3))
        with self.assertRaises(ValueError):
            warp_bilinear(np.array([[np.nan]]), np.eye(3), (1, 1))

    def test_invalid_border_value_is_rejected(self):
        with self.assertRaises(ValueError):
            warp_bilinear(np.zeros((2, 2, 3)), np.eye(3), (2, 2), border_value=(1, 2))

    def test_source_module_has_no_opencv_import_or_calls(self):
        source_path = Path(inspect.getsourcefile(warp_bilinear))
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        self.assertFalse(any(name == "cv2" or name.startswith("cv2.") for name in imported))


class TestOpenCVReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cv2
        except ImportError:
            cls.cv2 = None
        else:
            cls.cv2 = cv2

    @unittest.skipUnless(__import__("importlib").util.find_spec("cv2"), "OpenCV not installed; external comparison is run separately")
    def test_fractional_perspective_matches_opencv_with_small_interpolation_difference(self):
        rng = np.random.default_rng(20261224)
        source = rng.integers(0, 256, size=(90, 120, 3), dtype=np.uint8).astype(np.float32)
        H = np.array([[0.98, 0.025, 3.2], [-0.018, 1.01, 2.4], [0.00035, -0.00022, 1.0]])
        scratch = warp_bilinear(source, H, (120, 90), border_value=(0, 0, 0))
        reference = self.cv2.warpPerspective(
            source, H, (120, 90), flags=self.cv2.INTER_LINEAR,
            borderMode=self.cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
        )
        difference = np.abs(scratch.astype(np.float64) - reference.astype(np.float64))
        self.assertLess(float(difference.mean()), 1.0)
        self.assertLessEqual(float(np.quantile(difference, 0.999)), 5.0)


if __name__ == "__main__":
    unittest.main()
