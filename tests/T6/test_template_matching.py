import unittest

import numpy as np

from src.T6.template_matching import best_match, ncc_map, ncc_score


class TestNCCScore(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261224)
        self.image = self.rng.normal(100.0, 25.0, size=(32, 32))

    def test_identical_images_score_one(self):
        self.assertAlmostEqual(ncc_score(self.image, self.image), 1.0, places=12)

    def test_positive_brightness_shift_invariance(self):
        shifted = self.image + 47.0
        self.assertAlmostEqual(ncc_score(self.image, shifted), 1.0, places=12)

    def test_positive_contrast_scaling_invariance(self):
        transformed = 1.8 * self.image + 23.0
        self.assertAlmostEqual(ncc_score(self.image, transformed), 1.0, places=12)

    def test_negative_contrast_gives_negative_one(self):
        transformed = -self.image + 255.0
        self.assertAlmostEqual(ncc_score(self.image, transformed), -1.0, places=12)

    def test_constant_inputs_follow_zero_policy(self):
        constant = np.full((8, 8), 42, dtype=np.uint8)
        self.assertEqual(ncc_score(constant, constant), 0.0)
        self.assertEqual(ncc_score(self.image, np.ones_like(self.image)), 0.0)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            ncc_score(np.zeros((4, 4)), np.zeros((4, 5)))

    def test_invalid_dimensions_raise(self):
        with self.assertRaises(ValueError):
            ncc_score(np.zeros((4, 4, 3)), np.zeros((4, 4, 3)))

    def test_non_finite_values_raise(self):
        bad = np.zeros((4, 4), dtype=float)
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            ncc_score(bad, np.ones((4, 4)))


class TestNCCMap(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12345)
        self.image = self.rng.integers(0, 256, size=(48, 61), dtype=np.uint8)
        self.template = self.image[13:25, 27:39].copy()

    def test_exact_template_location(self):
        scores = ncc_map(self.image, self.template, block_rows=5)
        y, x = np.unravel_index(np.argmax(scores), scores.shape)
        self.assertEqual((x, y), (27, 13))
        self.assertAlmostEqual(float(scores[y, x]), 1.0, places=12)

    def test_best_match_returns_xy_and_score(self):
        location, score = best_match(self.image, self.template, block_rows=7)
        self.assertEqual(location, (27, 13))
        self.assertAlmostEqual(score, 1.0, places=12)

    def test_block_sizes_are_equivalent(self):
        a = ncc_map(self.image, self.template, block_rows=1)
        b = ncc_map(self.image, self.template, block_rows=16)
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)

    def test_constant_template_returns_zero_map(self):
        template = np.full((5, 5), 17, dtype=np.uint8)
        scores = ncc_map(self.image, template)
        self.assertTrue(np.all(scores == 0.0))

    def test_constant_patches_receive_zero(self):
        image = np.zeros((12, 12), dtype=np.uint8)
        image[4:8, 4:8] = np.arange(16, dtype=np.uint8).reshape(4, 4)
        template = np.arange(16, dtype=np.uint8).reshape(4, 4)
        scores = ncc_map(image, template, block_rows=3)
        self.assertEqual(scores[0, 0], 0.0)
        self.assertAlmostEqual(scores[4, 4], 1.0, places=12)

    def test_template_larger_than_image_raises(self):
        with self.assertRaises(ValueError):
            ncc_map(np.zeros((5, 5)), np.zeros((6, 6)))

    def test_invalid_block_rows_raise(self):
        with self.assertRaises(ValueError):
            ncc_map(self.image, self.template, block_rows=0)

    def test_non_finite_values_raise(self):
        bad = self.image.astype(float)
        bad[0, 0] = np.inf
        with self.assertRaises(ValueError):
            ncc_map(bad, self.template)


class TestOpenCVReference(unittest.TestCase):

    def test_scratch_module_has_no_opencv_import_or_calls(self):
        import ast
        from pathlib import Path

        source_path = Path(__file__).resolve().parents[2] / "src" / "T6" / "template_matching.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module.split(".")[0])
        self.assertNotIn("cv2", imported)
        self.assertNotIn("scipy", imported)
        self.assertNotIn("skimage", imported)
    def test_score_matches_opencv_for_non_degenerate_inputs(self):
        import cv2

        rng = np.random.default_rng(77)
        a = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
        b = np.clip(a.astype(np.float64) * 1.15 + 18.0, 0, 255).astype(np.uint8)
        scratch = ncc_score(a, b)
        reference = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
        self.assertAlmostEqual(scratch, reference, delta=1e-5)

    def test_score_map_matches_opencv(self):
        import cv2

        rng = np.random.default_rng(88)
        image = rng.integers(0, 256, size=(55, 63), dtype=np.uint8)
        template = image[17:31, 22:36].copy()
        scratch = ncc_map(image, template, block_rows=7)
        reference = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        np.testing.assert_allclose(scratch, reference, atol=1e-5, rtol=1e-5)

    def test_constant_image_patch_matches_opencv_zero_policy(self):
        import cv2

        image = np.full((10, 10), 123, dtype=np.uint8)
        template = np.arange(9, dtype=np.uint8).reshape(3, 3)
        scratch = ncc_map(image, template)
        reference = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        self.assertTrue(np.all(scratch == 0.0))
        self.assertTrue(np.allclose(reference, 0.0))

    def test_constant_template_policy_is_documented_difference(self):
        import cv2

        image = np.arange(100, dtype=np.uint8).reshape(10, 10)
        template = np.full((3, 3), 127, dtype=np.uint8)
        scratch = ncc_map(image, template)
        reference = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        self.assertTrue(np.all(scratch == 0.0))
        # OpenCV's special-case result is 1.0 for a constant template.
        self.assertTrue(np.allclose(reference, 1.0))


if __name__ == "__main__":
    unittest.main()
