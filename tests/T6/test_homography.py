import unittest

import numpy as np

from src.T6.homography import (
    dlt_homography,
    is_degenerate_sample,
    normalize_points,
    project_points,
    reprojection_errors,
    ransac_homography,
    symmetric_transfer_errors,
)


class HomographyTests(unittest.TestCase):
    def setUp(self):
        self.source = np.array(
            [[0, 0], [120, 0], [120, 90], [0, 90], [30, 20], [90, 60]],
            dtype=np.float64,
        )
        self.H_true = np.array(
            [[1.12, 0.08, 35.0], [-0.04, 0.93, 18.0], [0.0007, -0.0003, 1.0]],
            dtype=np.float64,
        )
        self.destination = project_points(self.H_true, self.source)

    def assert_projectively_equivalent(self, actual, expected, points, atol=1e-8):
        np.testing.assert_allclose(
            project_points(actual, points),
            project_points(expected, points),
            atol=atol,
            rtol=atol,
        )

    def test_normalization_centroid_and_mean_radius(self):
        normalized, transform = normalize_points(self.source)
        np.testing.assert_allclose(normalized.mean(axis=0), [0, 0], atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(normalized, axis=1).mean(), np.sqrt(2), places=12)
        homogeneous = np.column_stack((self.source, np.ones(len(self.source))))
        mapped = homogeneous @ transform.T
        np.testing.assert_allclose(mapped[:, :2] / mapped[:, 2, None], normalized)

    def test_four_point_dlt(self):
        H = dlt_homography(self.source[:4], self.destination[:4])
        self.assert_projectively_equivalent(H, self.H_true, self.source, atol=1e-8)
        self.assertLess(reprojection_errors(H, self.source[:4], self.destination[:4]).max(), 1e-8)

    def test_overdetermined_dlt_with_small_noise(self):
        rng = np.random.default_rng(10)
        noisy = self.destination + rng.normal(0, 0.02, self.destination.shape)
        H = dlt_homography(self.source, noisy)
        self.assertLess(np.median(reprojection_errors(H, self.source, noisy)), 0.05)

    def test_identity(self):
        points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        H = dlt_homography(points, points)
        np.testing.assert_allclose(project_points(H, points), points, atol=1e-10)

    def test_translation(self):
        destination = self.source + np.array([17.5, -8.25])
        H = dlt_homography(self.source, destination)
        np.testing.assert_allclose(project_points(H, self.source), destination, atol=1e-8)

    def test_large_coordinate_stability_with_normalization(self):
        large = self.source * 1e5 + np.array([3e8, -2e8])
        expected = project_points(self.H_true, self.source)
        H = dlt_homography(large, expected)
        np.testing.assert_allclose(project_points(H, large), expected, atol=2e-5, rtol=1e-9)

    def test_homography_with_zero_bottom_right_element(self):
        H_true = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 2.0], [1.0, 0.0, 0.0]])
        src = np.array([[2, 1], [3, 1], [3, 2], [2, 2], [4, 3]], dtype=float)
        dst = project_points(H_true, src)
        estimated = dlt_homography(src, dst)
        np.testing.assert_allclose(project_points(estimated, src), dst, atol=1e-9)

    def test_collinear_points_are_rejected(self):
        src = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=float)
        dst = src + [5, 2]
        self.assertTrue(is_degenerate_sample(src))
        with self.assertRaises(ValueError):
            dlt_homography(src, dst)

    def test_near_collinear_points_are_rejected(self):
        src = np.array([[0, 0], [1, 0], [2, 1e-10], [3, 0]], dtype=float)
        self.assertTrue(is_degenerate_sample(src))
        with self.assertRaises(ValueError):
            dlt_homography(src, src + [4, 3])

    def test_duplicate_points_are_rejected(self):
        src = np.array([[0, 0], [1, 0], [1, 0], [0, 1]], dtype=float)
        with self.assertRaises(ValueError):
            dlt_homography(src, src + 2)

    def test_invalid_shapes_and_non_finite_points(self):
        with self.assertRaises(ValueError):
            dlt_homography([[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 0], [1, 1]])
        bad = self.source[:4].copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            dlt_homography(bad, self.destination[:4])

    def test_project_points_marks_points_at_infinity(self):
        H = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]], dtype=float)
        projected = project_points(H, [[0, 2], [1, 2]])
        self.assertTrue(np.isnan(projected[0]).all())
        np.testing.assert_allclose(projected[1], [1, 2])

    def test_symmetric_transfer_error(self):
        H = dlt_homography(self.source, self.destination)
        errors = symmetric_transfer_errors(H, self.source, self.destination)
        self.assertLess(errors.max(), 1e-8)

    def test_ransac_recovers_inliers_with_outliers(self):
        rng = np.random.default_rng(2026)
        source = rng.uniform([0, 0], [500, 400], size=(100, 2))
        true_H = np.array(
            [[0.98, 0.04, 25], [-0.03, 1.05, 14], [0.0002, -0.0001, 1]],
            dtype=float,
        )
        truth = project_points(true_H, source)
        observed = truth + rng.normal(0, 0.15, truth.shape)
        outlier_indices = rng.choice(len(source), 30, replace=False)
        observed[outlier_indices] += rng.uniform(-90, 90, size=(30, 2))
        truth_mask = np.ones(len(source), dtype=bool)
        truth_mask[outlier_indices] = False

        H, inliers, info = ransac_homography(
            source,
            observed,
            reprojection_threshold=1.0,
            max_trials=3000,
            confidence=0.999,
            seed=77,
            return_info=True,
        )
        precision = (inliers & truth_mask).sum() / max(inliers.sum(), 1)
        recall = (inliers & truth_mask).sum() / truth_mask.sum()
        self.assertGreaterEqual(precision, 0.98)
        self.assertGreaterEqual(recall, 0.98)
        self.assertLess(np.sqrt(np.mean(reprojection_errors(H, source[truth_mask], truth[truth_mask]) ** 2)), 0.25)
        self.assertLessEqual(info["trials_run"], 3000)
        self.assertLess(info["trials_run"], 3000)  # adaptive stopping was activated
        self.assertGreaterEqual(info["inlier_count"], 68)

    def test_ransac_reproducibility(self):
        rng = np.random.default_rng(4)
        src = rng.uniform(0, 100, size=(30, 2))
        H_true = np.array([[1, .1, 5], [-.05, 1, 3], [.0005, .0002, 1]], dtype=float)
        dst = project_points(H_true, src) + rng.normal(0, .05, (30, 2))
        dst[:5] += 50
        H1, mask1, info1 = ransac_homography(src, dst, seed=123, return_info=True)
        H2, mask2, info2 = ransac_homography(src, dst, seed=123, return_info=True)
        np.testing.assert_array_equal(mask1, mask2)
        np.testing.assert_allclose(project_points(H1, src), project_points(H2, src), atol=1e-10)
        self.assertEqual(info1["trials_run"], info2["trials_run"])

    def test_ransac_parameter_validation(self):
        with self.assertRaises(ValueError):
            ransac_homography(self.source, self.destination, confidence=1.0)
        with self.assertRaises(ValueError):
            ransac_homography(self.source, self.destination, reprojection_threshold=0)


if __name__ == "__main__":
    unittest.main()
