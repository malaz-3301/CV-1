"""Unit tests for T6.4; OpenCV appears only as an external reference."""
from __future__ import annotations

import ast
import inspect
import unittest
from pathlib import Path

import numpy as np

from src.T6 import morphology as morph
from src.T6.connected_components import connected_components, component_mask


class TestBinaryMorphology(unittest.TestCase):
    def setUp(self):
        self.kernel3 = np.ones((3, 3), dtype=np.uint8)
        self.cross3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

    def test_erosion_shrinks_foreground(self):
        image = np.zeros((7, 7), dtype=bool)
        image[1:6, 1:6] = True
        result = morph.erode(image, self.kernel3)
        expected = np.zeros_like(image)
        expected[2:5, 2:5] = True
        np.testing.assert_array_equal(result, expected)

    def test_dilation_expands_foreground(self):
        image = np.zeros((5, 5), dtype=bool)
        image[2, 2] = True
        result = morph.dilate(image, self.kernel3)
        expected = np.zeros_like(image)
        expected[1:4, 1:4] = True
        np.testing.assert_array_equal(result, expected)

    def test_opening_removes_isolated_noise(self):
        image = np.zeros((9, 9), dtype=bool)
        image[2:7, 2:7] = True
        image[0, 0] = True
        result = morph.opening(image, self.kernel3)
        self.assertFalse(result[0, 0])
        self.assertTrue(result[4, 4])

    def test_closing_fills_small_hole(self):
        image = np.ones((9, 9), dtype=bool)
        image[4, 4] = False
        result = morph.closing(image, self.kernel3)
        self.assertTrue(result[4, 4])

    def test_cross_and_rectangular_kernels(self):
        image = np.zeros((7, 7), dtype=bool)
        image[3, 3] = True
        cross = morph.dilate(image, self.cross3)
        self.assertEqual(int(cross.sum()), 5)
        rectangle = morph.dilate(image, np.ones((3, 5), dtype=np.uint8))
        self.assertEqual(int(rectangle.sum()), 15)

    def test_five_by_five_cross_kernel(self):
        image = np.zeros((11, 11), dtype=bool)
        image[5, 5] = True
        cross5 = np.zeros((5, 5), dtype=np.uint8)
        cross5[2, :] = 1
        cross5[:, 2] = 1
        result = morph.dilate(image, cross5)
        self.assertEqual(int(result.sum()), 9)

    def test_iterations(self):
        image = np.zeros((11, 11), dtype=bool)
        image[5, 5] = True
        once = morph.dilate(image, self.kernel3, iterations=1)
        twice = morph.dilate(image, self.kernel3, iterations=2)
        self.assertEqual(int(once.sum()), 9)
        self.assertEqual(int(twice.sum()), 25)

    def test_default_border_matches_opencv_erosion_and_dilation(self):
        import cv2
        rng = np.random.default_rng(42)
        image = (rng.random((17, 19)) > 0.55).astype(np.uint8) * 255
        for operation, cv_function in (
            (morph.erode, cv2.erode),
            (morph.dilate, cv2.dilate),
        ):
            actual = operation(image, self.kernel3)
            expected = cv_function(image, self.kernel3)
            np.testing.assert_array_equal(actual.astype(np.uint8) * 255, expected)

    def test_opening_and_closing_match_opencv(self):
        import cv2
        rng = np.random.default_rng(43)
        image = (rng.random((21, 18)) > 0.6).astype(np.uint8) * 255
        for operation, code in (
            (morph.opening, cv2.MORPH_OPEN),
            (morph.closing, cv2.MORPH_CLOSE),
        ):
            actual = operation(image, self.cross3)
            expected = cv2.morphologyEx(image, code, self.cross3)
            np.testing.assert_array_equal(actual.astype(np.uint8) * 255, expected)

    def test_iterations_match_opencv(self):
        import cv2
        rng = np.random.default_rng(44)
        image = (rng.random((23, 25)) > 0.5).astype(np.uint8) * 255
        actual = morph.opening(image, self.kernel3, iterations=2)
        expected = cv2.morphologyEx(image, cv2.MORPH_OPEN, self.kernel3, iterations=2)
        np.testing.assert_array_equal(actual.astype(np.uint8) * 255, expected)

    def test_custom_border_matches_opencv(self):
        import cv2
        rng = np.random.default_rng(45)
        image = (rng.random((13, 14)) > 0.5).astype(np.uint8) * 255
        for border in (0, 255):
            for operation, cv_function in ((morph.erode, cv2.erode), (morph.dilate, cv2.dilate)):
                actual = operation(image, self.kernel3, border_value=bool(border))
                expected = cv_function(image, self.kernel3, borderType=cv2.BORDER_CONSTANT,
                                       borderValue=border)
                np.testing.assert_array_equal(actual.astype(np.uint8) * 255, expected)

    def test_anchor_matches_opencv(self):
        import cv2
        rng = np.random.default_rng(46)
        image = (rng.random((13, 14)) > 0.5).astype(np.uint8) * 255
        kernel = np.ones((2, 3), dtype=np.uint8)
        anchor = (0, 1)
        actual = morph.dilate(image, kernel, anchor=anchor)
        expected = cv2.dilate(image, kernel, anchor=anchor)
        np.testing.assert_array_equal(actual.astype(np.uint8) * 255, expected)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            morph.erode(np.ones((4, 4)), np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            morph.dilate(np.ones((4, 4)), iterations=0)
        with self.assertRaises(ValueError):
            morph.opening(np.ones((4, 4)), anchor=(9, 9))
        with self.assertRaises(ValueError):
            morph.closing(np.ones((4, 4, 1)))


class TestConnectedComponents(unittest.TestCase):
    def test_empty_foreground(self):
        labels, stats = connected_components(np.zeros((5, 7), dtype=np.uint8))
        self.assertEqual(labels.dtype, np.int32)
        self.assertEqual(int(labels.max()), 0)
        self.assertEqual(stats, [])

    def test_single_pixel_statistics(self):
        image = np.zeros((5, 6), dtype=np.uint8)
        image[3, 4] = 255
        labels, stats = connected_components(image, connectivity=8)
        self.assertEqual(len(stats), 1)
        self.assertEqual(stats[0]["area"], 1)
        self.assertEqual(stats[0]["bbox"], (4, 3, 1, 1))
        self.assertEqual(stats[0]["centroid"], (4.0, 3.0))
        self.assertEqual(int(labels[3, 4]), 1)

    def test_multiple_components_and_statistics(self):
        image = np.zeros((8, 10), dtype=np.uint8)
        image[1:3, 1:4] = 1
        image[5:7, 7:9] = 1
        labels, stats = connected_components(image, connectivity=4)
        self.assertEqual(len(stats), 2)
        self.assertEqual([item["area"] for item in stats], [6, 4])
        self.assertEqual(stats[0]["bbox"], (1, 1, 3, 2))
        self.assertEqual(stats[0]["centroid"], (2.0, 1.5))
        self.assertEqual(stats[1]["bbox"], (7, 5, 2, 2))

    def test_diagonal_connectivity_differs(self):
        image = np.eye(4, dtype=np.uint8)
        _, stats4 = connected_components(image, connectivity=4)
        _, stats8 = connected_components(image, connectivity=8)
        self.assertEqual(len(stats4), 4)
        self.assertEqual(len(stats8), 1)

    def test_full_foreground_and_border_touching(self):
        image = np.ones((4, 6), dtype=np.uint8)
        labels, stats = connected_components(image, connectivity=8)
        self.assertEqual(len(stats), 1)
        self.assertEqual(stats[0]["area"], 24)
        self.assertEqual(stats[0]["bbox"], (0, 0, 6, 4))
        self.assertEqual(stats[0]["centroid"], (2.5, 1.5))
        self.assertTrue(np.all(labels == 1))

    def test_component_mask(self):
        image = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.uint8)
        labels, stats = connected_components(image, connectivity=4)
        self.assertEqual(len(stats), 2)
        np.testing.assert_array_equal(component_mask(labels, 2), labels == 2)

    def test_invalid_connectivity_raises(self):
        with self.assertRaises(ValueError):
            connected_components(np.ones((3, 3)), connectivity=6)

    def test_partition_and_statistics_match_opencv(self):
        import cv2
        rng = np.random.default_rng(47)
        for connectivity in (4, 8):
            image = (rng.random((35, 41)) > 0.72).astype(np.uint8) * 255
            scratch_labels, scratch_stats = connected_components(image, connectivity=connectivity)
            count, cv_labels, cv_stats, cv_centroids = cv2.connectedComponentsWithStats(
                image, connectivity=connectivity, ltype=cv2.CV_32S
            )
            self.assertEqual(len(scratch_stats), count - 1)

            # Verify partition equivalence without relying on numeric label IDs.
            for s_label in range(1, len(scratch_stats) + 1):
                mask = scratch_labels == s_label
                cv_ids = np.unique(cv_labels[mask])
                self.assertEqual(len(cv_ids), 1)
                self.assertNotEqual(int(cv_ids[0]), 0)
            for cv_label in range(1, count):
                mask = cv_labels == cv_label
                scratch_ids = np.unique(scratch_labels[mask])
                self.assertEqual(len(scratch_ids), 1)
                self.assertNotEqual(int(scratch_ids[0]), 0)

            scratch_sorted = sorted(
                (s["area"], *s["bbox"], *s["centroid"]) for s in scratch_stats
            )
            cv_sorted = sorted(
                (int(cv_stats[i, cv2.CC_STAT_AREA]),
                 int(cv_stats[i, cv2.CC_STAT_LEFT]),
                 int(cv_stats[i, cv2.CC_STAT_TOP]),
                 int(cv_stats[i, cv2.CC_STAT_WIDTH]),
                 int(cv_stats[i, cv2.CC_STAT_HEIGHT]),
                 float(cv_centroids[i, 0]), float(cv_centroids[i, 1]))
                for i in range(1, count)
            )
            self.assertEqual(len(scratch_sorted), len(cv_sorted))
            for actual, expected in zip(scratch_sorted, cv_sorted):
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


class TestScratchModulesDoNotImportOpenCV(unittest.TestCase):
    def test_no_opencv_scipy_or_skimage_imports_in_any_scratch_module(self):
        root = Path(__file__).resolve().parents[2] / "src" / "T6"
        forbidden = ("cv2", "scipy", "skimage")
        filenames = (
            "homography.py", "inverse_warping.py", "template_matching.py",
            "morphology.py", "connected_components.py",
        )
        for filename in filenames:
            tree = ast.parse((root / filename).read_text(encoding="utf-8"))
            imported = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.append(node.module)
            self.assertFalse(
                any(name == blocked or name.startswith(blocked + ".")
                    for name in imported for blocked in forbidden),
                msg=f"Forbidden dependency imported in {filename}: {imported}",
            )


if __name__ == "__main__":
    unittest.main()
