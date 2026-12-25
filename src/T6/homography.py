"""NumPy-only homography estimation for the optional T6 assignment.

This module intentionally does not import or call OpenCV. OpenCV reference
comparisons belong in experiments/T6, outside the Scratch implementation.
Coordinates use (x, y) order and homographies map source -> destination.
"""

from __future__ import annotations

from itertools import combinations
from math import ceil, log
from typing import Any

import numpy as np

_EPS = np.finfo(np.float64).eps


def _as_points(points: Any, name: str, min_count: int = 0) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2).")
    if len(array) < min_count:
        raise ValueError(f"{name} must contain at least {min_count} points.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite coordinates.")
    return array


def normalize_points(points: Any) -> tuple[np.ndarray, np.ndarray]:
    """Hartley-normalize XY points to centroid zero and mean radius sqrt(2).

    Returns:
        normalized_points: (N, 2) float64 array.
        transform: 3x3 matrix T such that p_normalized ~ T @ p.
    """
    pts = _as_points(points, "points", min_count=1)
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    mean_distance = np.linalg.norm(centered, axis=1).mean()
    if not np.isfinite(mean_distance) or mean_distance <= 1e-14:
        raise ValueError("Cannot normalize coincident or numerically identical points.")

    scale = np.sqrt(2.0) / mean_distance
    transform = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return centered * scale, transform


def _normalization_scale(points: np.ndarray) -> float:
    """Return a characteristic squared spatial scale for degeneracy checks."""
    span = np.ptp(points, axis=0)
    diagonal = float(np.hypot(span[0], span[1]))
    return max(diagonal * diagonal, 1.0)


def is_degenerate_sample(points: Any, relative_area_tolerance: float = 1e-8) -> bool:
    """Return True if a four-point sample contains a collinear/near-collinear triple."""
    pts = _as_points(points, "points", min_count=4)
    if len(pts) != 4:
        raise ValueError("Degeneracy sampling check expects exactly four points.")
    if len(np.unique(pts, axis=0)) != 4:
        return True

    area_tolerance = relative_area_tolerance * _normalization_scale(pts)
    for i, j, k in combinations(range(4), 3):
        a, b, c = pts[i], pts[j], pts[k]
        twice_area = abs((b[0] - a[0]) * (c[1] - a[1]) -
                         (b[1] - a[1]) * (c[0] - a[0]))
        if twice_area <= area_tolerance:
            return True
    return False


def _build_dlt_matrix(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    zeros = np.zeros(len(src), dtype=np.float64)
    ones = np.ones(len(src), dtype=np.float64)

    matrix = np.empty((2 * len(src), 9), dtype=np.float64)
    matrix[0::2] = np.column_stack(
        (-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u)
    )
    matrix[1::2] = np.column_stack(
        (zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v)
    )
    return matrix


def _canonicalize_homography(matrix: np.ndarray) -> np.ndarray:
    """Choose a stable representative of the projective scale class."""
    H = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(H).all():
        raise ValueError("Estimated homography contains non-finite values.")
    norm = float(np.linalg.norm(H))
    if norm <= 1e-14:
        raise ValueError("Estimated homography has zero norm.")
    H = H / norm
    pivot = H.flat[int(np.argmax(np.abs(H)))]
    if pivot < 0:
        H = -H
    singular_values = np.linalg.svd(H, compute_uv=False)
    if singular_values[-1] <= singular_values[0] * 1e-14:
        raise ValueError("Estimated homography is singular or ill-conditioned.")
    return H


def dlt_homography(
    source_points: Any,
    destination_points: Any,
    *,
    normalize: bool = True,
    rank_tolerance: float = 1e-12,
) -> np.ndarray:
    """Estimate source-to-destination homography with (optionally) normalized DLT.

    At least four non-degenerate point correspondences are required. For exactly
    four correspondences A is 8x9; full SVD is essential to retain the 9-D
    right-singular null-space vector.
    """
    src = _as_points(source_points, "source_points", min_count=4)
    dst = _as_points(destination_points, "destination_points", min_count=4)
    if src.shape != dst.shape:
        raise ValueError("Source and destination arrays must have the same shape.")
    if rank_tolerance <= 0:
        raise ValueError("rank_tolerance must be positive.")

    if len(src) == 4 and (is_degenerate_sample(src) or is_degenerate_sample(dst)):
        raise ValueError("Degenerate four-point correspondence set.")

    if normalize:
        src_work, T_src = normalize_points(src)
        dst_work, T_dst = normalize_points(dst)
    else:
        src_work, dst_work = src, dst
        T_src = T_dst = np.eye(3, dtype=np.float64)

    A = _build_dlt_matrix(src_work, dst_work)
    # For 4 pairs A is 8x9; reduced SVD would omit the required null-space vector.
    full = A.shape[0] < A.shape[1]
    _, singular_values, Vt = np.linalg.svd(A, full_matrices=full)

    if len(singular_values) < 8:
        raise ValueError("Insufficient independent constraints for homography.")
    # For overdetermined noisy data, the smallest singular value is the residual;
    # the second-smallest must remain non-negligible for rank >= 8.
    rank_indicator = singular_values[-1] if A.shape[0] < 9 else singular_values[-2]
    if rank_indicator <= singular_values[0] * rank_tolerance:
        raise ValueError("Degenerate or near-degenerate point correspondences.")

    H_normalized = Vt[-1].reshape(3, 3)
    H = np.linalg.solve(T_dst, H_normalized @ T_src)
    return _canonicalize_homography(H)


def project_points(
    homography: Any,
    points: Any,
    *,
    denominator_epsilon: float = 1e-12,
) -> np.ndarray:
    """Project XY points; invalid points at infinity are returned as NaN."""
    H = np.asarray(homography, dtype=np.float64)
    pts = _as_points(points, "points", min_count=0)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError("homography must be a finite 3x3 matrix.")
    if denominator_epsilon <= 0:
        raise ValueError("denominator_epsilon must be positive.")

    homogeneous = np.column_stack((pts, np.ones(len(pts), dtype=np.float64)))
    mapped = homogeneous @ H.T
    denominator = mapped[:, 2]
    valid = np.isfinite(mapped).all(axis=1) & (np.abs(denominator) > denominator_epsilon)
    result = np.full((len(pts), 2), np.nan, dtype=np.float64)
    result[valid] = mapped[valid, :2] / denominator[valid, None]
    return result


def reprojection_errors(
    homography: Any,
    source_points: Any,
    destination_points: Any,
) -> np.ndarray:
    """Forward Euclidean reprojection error in destination-coordinate pixels."""
    src = _as_points(source_points, "source_points", min_count=0)
    dst = _as_points(destination_points, "destination_points", min_count=0)
    if src.shape != dst.shape:
        raise ValueError("Source and destination arrays must have the same shape.")
    projected = project_points(homography, src)
    errors = np.linalg.norm(projected - dst, axis=1)
    return np.where(np.isfinite(errors), errors, np.inf)


def symmetric_transfer_errors(
    homography: Any,
    source_points: Any,
    destination_points: Any,
) -> np.ndarray:
    """Symmetric transfer error (root-mean-square of forward/backward errors)."""
    H = np.asarray(homography, dtype=np.float64)
    try:
        H_inverse = np.linalg.inv(H)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Homography is not invertible.") from exc
    forward = reprojection_errors(H, source_points, destination_points)
    backward = reprojection_errors(H_inverse, destination_points, source_points)
    return np.sqrt((forward * forward + backward * backward) / 2.0)


def _adaptive_trial_limit(
    inlier_ratio: float,
    sample_size: int,
    confidence: float,
    maximum: int,
) -> int:
    if inlier_ratio <= 0:
        return maximum
    all_inlier_probability = min(max(inlier_ratio ** sample_size, 0.0), 1.0)
    if all_inlier_probability >= 1.0 - _EPS:
        return 1
    if all_inlier_probability <= _EPS:
        return maximum
    denominator = log(1.0 - all_inlier_probability)
    if denominator == 0.0:
        return maximum
    estimate = ceil(log(1.0 - confidence) / denominator)
    return max(1, min(maximum, estimate))


def ransac_homography(
    source_points: Any,
    destination_points: Any,
    *,
    reprojection_threshold: float = 2.5,
    max_trials: int = 2000,
    confidence: float = 0.995,
    seed: int = 42,
    refine_steps: int = 3,
    return_info: bool = False,
):
    """Estimate homography robustly with four-point NumPy RANSAC.

    Returns (H, inlier_mask). If return_info=True, also returns diagnostics.
    The inlier criterion is forward reprojection error <= reprojection_threshold.
    """
    src = _as_points(source_points, "source_points", min_count=4)
    dst = _as_points(destination_points, "destination_points", min_count=4)
    if src.shape != dst.shape:
        raise ValueError("Source and destination arrays must have the same shape.")
    if reprojection_threshold <= 0 or not np.isfinite(reprojection_threshold):
        raise ValueError("reprojection_threshold must be finite and positive.")
    if max_trials < 1 or refine_steps < 0:
        raise ValueError("max_trials must be >=1 and refine_steps must be >=0.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1.")

    rng = np.random.default_rng(seed)
    best_H = None
    best_mask = None
    best_key = (-1, np.inf)
    trial_limit = int(max_trials)
    trials_run = 0
    valid_samples = 0
    degenerate_samples = 0

    while trials_run < trial_limit:
        trials_run += 1
        sample_indices = rng.choice(len(src), size=4, replace=False)
        sample_src = src[sample_indices]
        sample_dst = dst[sample_indices]
        if is_degenerate_sample(sample_src) or is_degenerate_sample(sample_dst):
            degenerate_samples += 1
            continue
        try:
            candidate = dlt_homography(sample_src, sample_dst)
        except (ValueError, np.linalg.LinAlgError):
            degenerate_samples += 1
            continue

        valid_samples += 1
        errors = reprojection_errors(candidate, src, dst)
        mask = errors <= reprojection_threshold
        count = int(mask.sum())
        if count < 4:
            continue
        median_error = float(np.median(errors[mask]))
        key = (count, median_error)
        if count > best_key[0] or (count == best_key[0] and median_error < best_key[1]):
            best_H, best_mask, best_key = candidate, mask, key
            ratio = count / len(src)
            trial_limit = min(
                trial_limit,
                _adaptive_trial_limit(ratio, 4, confidence, max_trials),
            )

    if best_H is None or best_mask is None:
        raise ValueError("RANSAC failed to find a valid consensus set.")

    # Refit on consensus points and update the consensus set. Keep the best
    # verified candidate if a refinement step makes the score worse.
    for _ in range(refine_steps):
        if int(best_mask.sum()) < 4:
            break
        try:
            refined_H = dlt_homography(src[best_mask], dst[best_mask])
        except (ValueError, np.linalg.LinAlgError):
            break
        refined_errors = reprojection_errors(refined_H, src, dst)
        refined_mask = refined_errors <= reprojection_threshold
        refined_count = int(refined_mask.sum())
        refined_median = float(np.median(refined_errors[refined_mask])) if refined_count else np.inf
        if (refined_count > best_key[0] or
                (refined_count == best_key[0] and refined_median <= best_key[1])):
            unchanged = np.array_equal(refined_mask, best_mask)
            best_H, best_mask = refined_H, refined_mask
            best_key = (refined_count, refined_median)
            if unchanged:
                break
        else:
            break

    info = {
        "trials_run": int(trials_run),
        "adaptive_trial_limit": int(trial_limit),
        "valid_samples": int(valid_samples),
        "degenerate_samples": int(degenerate_samples),
        "inlier_count": int(best_mask.sum()),
        "inlier_ratio": float(best_mask.mean()),
        "reprojection_threshold": float(reprojection_threshold),
        "confidence": float(confidence),
        "seed": int(seed),
    }
    if return_info:
        return best_H, best_mask, info
    return best_H, best_mask
