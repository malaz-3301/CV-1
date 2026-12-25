"""Reproducible cross-algorithm benchmark for optional T6.

Run from repository root:
    python -m experiments.T6.benchmark

All pairs receive the same input and settings. Scratch algorithms are NumPy-only;
OpenCV is imported only here as an external reference. Timing excludes file I/O,
image loading, thresholding, and plotting.
"""
from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.T6.homography import dlt_homography, project_points, ransac_homography
from src.T6.inverse_warping import warp_bilinear
from src.T6.template_matching import ncc_score, ncc_map
from src.T6.morphology import erode, dilate, opening, closing
from src.T6.connected_components import connected_components

ROOT = Path(__file__).resolve().parents[2]
T3 = ROOT / "data" / "T3"
SNAPSHOTS = ROOT / "data" / "snapshots" / "live_testing"
OUT = ROOT / "outputs" / "T6"
METRICS = OUT / "metrics"
FIGURES = OUT / "figures"

WARMUPS = 3
DEFAULT_REPEATS = 15


def _time_stats(fn, repeats=DEFAULT_REPEATS, warmups=WARMUPS):
    for _ in range(warmups):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "repeats": int(repeats),
        "warmups": int(warmups),
    }


def _peak_traced_bytes(fn):
    tracemalloc.start()
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return int(peak)


def _record(rows, algorithm, shape, dtype, scratch_fn, opencv_fn,
            error_metric, error_value, tolerance, status, repeats=DEFAULT_REPEATS,
            extra=None):
    scratch_t = _time_stats(scratch_fn, repeats=repeats)
    cv_t = _time_stats(opencv_fn, repeats=repeats)
    scratch_mem = _peak_traced_bytes(scratch_fn)
    cv_mem = _peak_traced_bytes(opencv_fn)
    row = {
        "algorithm": algorithm,
        "input_shape": str(tuple(shape)),
        "dtype": str(dtype),
        "numpy_median_ms": scratch_t["median_ms"],
        "numpy_mean_ms": scratch_t["mean_ms"],
        "numpy_std_ms": scratch_t["std_ms"],
        "numpy_p95_ms": scratch_t["p95_ms"],
        "opencv_median_ms": cv_t["median_ms"],
        "opencv_mean_ms": cv_t["mean_ms"],
        "opencv_std_ms": cv_t["std_ms"],
        "opencv_p95_ms": cv_t["p95_ms"],
        "numpy_over_opencv_time_ratio": (
            scratch_t["median_ms"] / cv_t["median_ms"] if cv_t["median_ms"] else None
        ),
        "numpy_tracemalloc_peak_bytes": scratch_mem,
        "opencv_tracemalloc_peak_bytes": cv_mem,
        "error_metric": error_metric,
        "error_value": float(error_value) if isinstance(error_value, (int, float, np.number)) else error_value,
        "tolerance": tolerance,
        "status": status,
        "warmup_runs": WARMUPS,
        "timed_runs": repeats,
    }
    if extra:
        row.update(extra)
    rows.append(row)


def _binary_from_cell(cell):
    _, mask = cv2.threshold(np.ascontiguousarray(cell), 0, 255,
                            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return mask != 0


def _partition_match(labels_a, labels_b):
    if np.any((labels_a > 0) != (labels_b > 0)):
        return False
    fg = labels_a > 0
    if not fg.any():
        return True
    pairs = np.unique(np.column_stack((labels_a[fg], labels_b[fg])), axis=0)
    return (len(np.unique(pairs[:, 0])) == len(pairs)
            and len(np.unique(pairs[:, 1])) == len(pairs))


def _build_homography_data():
    rng = np.random.default_rng(20261224)
    source = rng.uniform(0, 320, size=(100, 2))
    H_true = np.array([
        [1.04, 0.035, 12.0],
        [-0.025, 0.97, 8.0],
        [0.00018, -0.00011, 1.0],
    ], dtype=np.float64)
    destination_clean = project_points(H_true, source)
    destination = destination_clean + rng.normal(0, 0.35, destination_clean.shape)
    outlier_indices = rng.choice(len(source), size=25, replace=False)
    true_inliers = np.ones(len(source), dtype=bool)
    true_inliers[outlier_indices] = False
    destination[outlier_indices] = rng.uniform(0, 320, size=(len(outlier_indices), 2))
    validation = rng.uniform(0, 320, size=(40, 2))
    validation_true = project_points(H_true, validation)
    return source, destination, true_inliers, validation, validation_true


def run_benchmark():
    METRICS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows = []

    # Homography: overdetermined DLT, using known inlier correspondences.
    source, destination, true_inliers, validation, validation_true = _build_homography_data()
    src_in = source[true_inliers]
    dst_in = destination[true_inliers]
    H_scratch = dlt_homography(src_in, dst_in)
    H_cv, _ = cv2.findHomography(src_in, dst_in, method=0)
    dlt_scratch_error = float(np.mean(np.linalg.norm(project_points(H_scratch, validation) - validation_true, axis=1)))
    dlt_cv_points = cv2.perspectiveTransform(validation.astype(np.float64).reshape(-1, 1, 2), H_cv).reshape(-1, 2)
    dlt_cv_error = float(np.mean(np.linalg.norm(dlt_cv_points - validation_true, axis=1)))
    _record(
        rows, "Normalized DLT", src_in.shape, src_in.dtype,
        lambda: dlt_homography(src_in, dst_in),
        lambda: cv2.findHomography(src_in, dst_in, method=0),
        "validation mean reprojection error (px)", dlt_scratch_error,
        "Report scratch and OpenCV errors separately; both use same held-out points",
        "PASS" if np.isfinite(dlt_scratch_error) and np.isfinite(dlt_cv_error) else "FAIL",
        extra={"opencv_error_value": dlt_cv_error, "correspondences": len(src_in)},
    )

    # Robust homography with 25% controlled outliers.
    def scratch_ransac():
        return ransac_homography(
            source, destination, reprojection_threshold=2.5,
            max_trials=2000, confidence=0.995, seed=2026,
        )
    def cv_ransac():
        return cv2.findHomography(
            source, destination, cv2.RANSAC, 2.5, maxIters=2000, confidence=0.995
        )
    H_r, mask_r = scratch_ransac()
    H_cv_r, mask_cv_r = cv_ransac()
    mask_r = np.asarray(mask_r, dtype=bool).reshape(-1)
    mask_cv_r = np.asarray(mask_cv_r, dtype=bool).reshape(-1)
    precision = float(np.mean(true_inliers[mask_r])) if mask_r.any() else 0.0
    recall = float(np.sum(mask_r & true_inliers) / np.sum(true_inliers))
    mask_agreement = float(np.mean(mask_r == mask_cv_r))
    ransac_error = float(np.mean(np.linalg.norm(project_points(H_r, validation) - validation_true, axis=1)))
    cv_ransac_points = cv2.perspectiveTransform(validation.astype(np.float64).reshape(-1, 1, 2), H_cv_r).reshape(-1, 2)
    cv_ransac_error = float(np.mean(np.linalg.norm(cv_ransac_points - validation_true, axis=1)))
    _record(
        rows, "RANSAC Homography", source.shape, source.dtype,
        scratch_ransac, cv_ransac,
        "scratch inlier precision / recall", f"{precision:.6f} / {recall:.6f}",
        "Precision=1.0 and Recall=1.0 on controlled 25% outlier test",
        "PASS" if precision == 1.0 and recall == 1.0 else "FAIL",
        repeats=7,
        extra={
            "opencv_validation_mean_error_px": cv_ransac_error,
            "numpy_validation_mean_error_px": ransac_error,
            "opencv_inlier_mask_agreement": mask_agreement,
            "outlier_ratio": 0.25,
        },
    )

    # Inverse warping on a real project photo, same H/output size for both.
    image_path = T3 / "raw" / "computer_vision.webp"
    source_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    source_image = cv2.resize(source_image, (320, 320), interpolation=cv2.INTER_AREA)
    H_warp = np.array([
        [0.94, 0.035, 7.0],
        [-0.025, 0.93, 9.0],
        [0.00015, -0.00012, 1.0],
    ], dtype=np.float64)
    warped_np = warp_bilinear(source_image, H_warp, (320, 320))
    warped_cv = cv2.warpPerspective(
        source_image, H_warp, (320, 320), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    warp_delta = np.abs(warped_np.astype(np.float64) - warped_cv.astype(np.float64))
    warp_mae = float(warp_delta.mean())
    _record(
        rows, "Vectorized Inverse Warping", source_image.shape, source_image.dtype,
        lambda: warp_bilinear(source_image, H_warp, (320, 320)),
        lambda: cv2.warpPerspective(
            source_image, H_warp, (320, 320), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        ),
        "full-image MAE (intensity)", warp_mae, "MAE <= 1.0; max difference <= 8.0",
        "PASS" if warp_mae <= 1.0 and float(warp_delta.max()) <= 8.0 else "FAIL",
        extra={"max_abs_difference": float(warp_delta.max()), "p99_abs_difference": float(np.percentile(warp_delta, 99))},
    )

    # NCC score and sliding-window map.
    bank = np.load(T3 / "templates" / "letter_templates.npz", allow_pickle=False)["images"]
    template = np.ascontiguousarray(bank[0, ord("E") - ord("A")], dtype=np.uint8)
    query = np.ascontiguousarray(bank[1, ord("E") - ord("A")], dtype=np.uint8)
    ncc_np = ncc_score(query, template)
    ncc_cv = float(cv2.matchTemplate(query, template, cv2.TM_CCOEFF_NORMED)[0, 0])
    _record(
        rows, "NCC single-patch score", query.shape, query.dtype,
        lambda: ncc_score(query, template),
        lambda: cv2.matchTemplate(query, template, cv2.TM_CCOEFF_NORMED),
        "absolute NCC score difference", abs(ncc_np - ncc_cv), "<= 1e-5",
        "PASS" if abs(ncc_np - ncc_cv) <= 1e-5 else "FAIL",
        extra={"numpy_score": ncc_np, "opencv_score": ncc_cv},
    )
    rng = np.random.default_rng(606)
    search = rng.integers(0, 256, size=(128, 144), dtype=np.uint8)
    search[43:75, 58:90] = template
    score_np = ncc_map(search, template, block_rows=16)
    score_cv = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    score_mae = float(np.mean(np.abs(score_np - score_cv)))
    _record(
        rows, "NCC sliding-window map", search.shape, search.dtype,
        lambda: ncc_map(search, template, block_rows=16),
        lambda: cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED),
        "score-map MAE", score_mae, "<= 1e-6",
        "PASS" if score_mae <= 1e-6 else "FAIL",
        extra={"score_map_shape": list(score_np.shape), "best_location_numpy": [int(v) for v in np.unravel_index(np.argmax(score_np), score_np.shape)[::-1]]},
    )

    # Morphology on a real T3 cell.
    cells = np.load(T3 / "fixtures" / "computer_vision" / "cells.npz", allow_pickle=False)["cell_images"]
    binary_cell = _binary_from_cell(cells[0, 0])
    kernel = np.ones((3, 3), dtype=np.uint8)
    for name, scratch_fn, cv_fn in (
        ("Erosion", erode, cv2.erode),
        ("Dilation", dilate, cv2.dilate),
        ("Opening", opening, None),
        ("Closing", closing, None),
    ):
        def reference_fn(fn_name=name):
            src = binary_cell.astype(np.uint8) * 255
            if fn_name == "Erosion":
                return cv2.erode(src, kernel)
            if fn_name == "Dilation":
                return cv2.dilate(src, kernel)
            code = cv2.MORPH_OPEN if fn_name == "Opening" else cv2.MORPH_CLOSE
            return cv2.morphologyEx(src, code, kernel)
        scratch_result = scratch_fn(binary_cell, kernel)
        reference_result = reference_fn() != 0
        agreement = float(np.mean(scratch_result == reference_result))
        _record(
            rows, f"Morphology {name}", binary_cell.shape, binary_cell.dtype,
            lambda f=scratch_fn: f(binary_cell, kernel),
            reference_fn,
            "pixel agreement", agreement, "== 1.0",
            "PASS" if agreement == 1.0 else "FAIL",
        )

    # CCL on the same real cell and a saved-camera mask (320x180).
    labels_np, stats_np = connected_components(binary_cell, connectivity=8)
    def cv_ccl_cell():
        return cv2.connectedComponentsWithStats(binary_cell.astype(np.uint8) * 255, connectivity=8)
    count_cv, labels_cv, stats_cv, centroids_cv = cv_ccl_cell()
    partition_ok = _partition_match(labels_np, labels_cv)
    _record(
        rows, "Connected Components 48x48", binary_cell.shape, binary_cell.dtype,
        lambda: connected_components(binary_cell, connectivity=8),
        cv_ccl_cell,
        "partition equivalence", 1.0 if partition_ok and len(stats_np) == count_cv - 1 else 0.0,
        "exact partition and component count",
        "PASS" if partition_ok and len(stats_np) == count_cv - 1 else "FAIL",
        repeats=10,
        extra={"numpy_component_count": len(stats_np), "opencv_component_count": int(count_cv - 1)},
    )

    snapshot_path = SNAPSHOTS / "run_20261215_104936" / "T08_left_shadow.jpg"
    snapshot = cv2.imread(str(snapshot_path), cv2.IMREAD_GRAYSCALE)
    snapshot = cv2.resize(snapshot, (320, 180), interpolation=cv2.INTER_AREA)
    binary_snapshot = _binary_from_cell(snapshot)
    labels_np_large, stats_np_large = connected_components(binary_snapshot, connectivity=8)
    count_cv_large, labels_cv_large, _, _ = cv2.connectedComponentsWithStats(
        binary_snapshot.astype(np.uint8) * 255, connectivity=8
    )
    large_partition_ok = _partition_match(labels_np_large, labels_cv_large)
    _record(
        rows, "Connected Components 320x180 snapshot", binary_snapshot.shape, binary_snapshot.dtype,
        lambda: connected_components(binary_snapshot, connectivity=8),
        lambda: cv2.connectedComponentsWithStats(binary_snapshot.astype(np.uint8) * 255, connectivity=8),
        "partition equivalence", 1.0 if large_partition_ok and len(stats_np_large) == count_cv_large - 1 else 0.0,
        "exact partition and component count",
        "PASS" if large_partition_ok and len(stats_np_large) == count_cv_large - 1 else "FAIL",
        repeats=5,
        extra={"numpy_component_count": len(stats_np_large), "opencv_component_count": int(count_cv_large - 1)},
    )

    # Save the benchmark table and metadata.
    csv_path = METRICS / "t6_6_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "stage": "T6.6 Full Benchmark",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
        },
        "protocol": {
            "warmups": WARMUPS,
            "default_timed_runs": DEFAULT_REPEATS,
            "clock": "time.perf_counter",
            "reported_statistics": ["median", "mean", "standard deviation", "P95", "min", "max"],
            "memory_metric": "tracemalloc peak Python-traced allocations; may not include every native allocation",
            "input_loading_and_visualization_excluded": True,
        },
        "rows": rows,
        "comparison_count": len(rows),
        "passed": sum(row["status"] == "PASS" for row in rows),
        "failed": sum(row["status"] == "FAIL" for row in rows),
        "speed_ratio_definition": "numpy_over_opencv_time_ratio = NumPy median ms / OpenCV median ms; values >1 mean OpenCV was faster.",
        "notes": [
            "Each Scratch and OpenCV pair uses the same in-memory input and settings.",
            "The DLT validation points are independent from the estimation correspondences.",
            "RANSAC uses controlled synthetic correspondences with 25% outliers.",
            "The image-warp comparison uses a real T3 project photo resized to 320x320 before timing.",
            "NCC uses real glyph templates from the T3 four-font bank; the sliding map uses a fixed synthetic search canvas containing that real template.",
            "Morphology and CCL use real T3 cell masks; a second CCL benchmark uses a saved camera snapshot resized to 320x180.",
            "Timing values are specific to this execution environment and are not a live-camera FPS claim.",
        ],
    }
    (METRICS / "t6_6_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Comparison chart (median milliseconds, log scale due to different algorithm costs).
    labels = [r["algorithm"] for r in rows]
    numpy_times = [r["numpy_median_ms"] for r in rows]
    cv_times = [r["opencv_median_ms"] for r in rows]
    positions = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(13, 6), constrained_layout=True)
    ax.bar(positions - 0.18, numpy_times, width=0.36, label="NumPy Scratch")
    ax.bar(positions + 0.18, cv_times, width=0.36, label="OpenCV Reference")
    ax.set_yscale("log")
    ax.set_xticks(positions, labels, rotation=35, ha="right")
    ax.set_ylabel("Median execution time (ms, log scale)")
    ax.set_title("T6.6 NumPy Scratch vs OpenCV benchmark")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(FIGURES / "t6_6_benchmark_comparison.png", dpi=180)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    result = run_benchmark()
    print(json.dumps({
        "comparison_count": result["comparison_count"],
        "passed": result["passed"],
        "failed": result["failed"],
        "rows": [
            {k: row[k] for k in ("algorithm", "numpy_median_ms", "opencv_median_ms",
                                 "numpy_over_opencv_time_ratio", "status")}
            for row in result["rows"]
        ],
    }, indent=2))
