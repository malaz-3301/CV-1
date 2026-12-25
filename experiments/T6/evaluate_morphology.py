"""External T6.4 evaluation: NumPy Scratch vs OpenCV on real project images.

Run from repository root:
    python -m experiments.T6.evaluate_morphology

The Scratch implementations are in src/T6/morphology.py and
src/T6/connected_components.py and import NumPy only. OpenCV is used only in
this experiment for thresholding, image loading/resizing, and reference
comparisons.
"""
from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.T6.morphology import erode, dilate, opening, closing
from src.T6.connected_components import connected_components

ROOT = Path(__file__).resolve().parents[2]
T3_ROOT = ROOT / "data" / "T3"
SNAPSHOT_ROOT = ROOT / "data" / "snapshots" / "live_testing"
OUTPUT_ROOT = ROOT / "outputs" / "T6"
METRICS_ROOT = OUTPUT_ROOT / "metrics"
FIGURES_ROOT = OUTPUT_ROOT / "figures"

DATASETS = ("computer_vision", "nature", "card_games", "board_games", "music")
OPERATIONS = {
    "erosion": (erode, cv2.erode),
    "dilation": (dilate, cv2.dilate),
    "opening": (opening, None),
    "closing": (closing, None),
}
KERNELS = {
    "rect_3x3": np.ones((3, 3), dtype=np.uint8),
    "cross_3x3": np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8),
    "rect_5x5": np.ones((5, 5), dtype=np.uint8),
    "cross_5x5": np.array([
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [1, 1, 1, 1, 1],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
    ], dtype=np.uint8),
}
ACCEPTANCE = {
    "morphology_pixel_agreement": 1.0,
    "morphology_iou": 1.0,
    "ccl_partition_equivalence": 1.0,
    "ccl_component_count_agreement": 1.0,
    "ccl_area_bbox_centroid_agreement": 1.0,
    "centroid_absolute_tolerance_pixels": 1e-12,
}
WARMUP_RUNS = 2
TIMED_RUNS = 10


def _otsu_binary(gray: np.ndarray) -> np.ndarray:
    """External preprocessing only: dark ink becomes foreground True."""
    _, mask = cv2.threshold(
        np.ascontiguousarray(gray, dtype=np.uint8),
        0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )
    return mask != 0


def _opencv_morph(binary: np.ndarray, operation: str, kernel: np.ndarray, iterations: int = 1):
    source = binary.astype(np.uint8) * 255
    if operation == "erosion":
        result = cv2.erode(source, kernel, iterations=iterations)
    elif operation == "dilation":
        result = cv2.dilate(source, kernel, iterations=iterations)
    elif operation == "opening":
        result = cv2.morphologyEx(source, cv2.MORPH_OPEN, kernel, iterations=iterations)
    elif operation == "closing":
        result = cv2.morphologyEx(source, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    else:
        raise ValueError(operation)
    return result != 0


def _morph_metrics(scratch: np.ndarray, reference: np.ndarray) -> dict:
    same = scratch == reference
    intersection = np.count_nonzero(scratch & reference)
    union = np.count_nonzero(scratch | reference)
    return {
        "pixel_agreement": float(np.mean(same)),
        "iou": float(intersection / union) if union else 1.0,
        "different_pixels": int(np.count_nonzero(~same)),
        "foreground_scratch": int(scratch.sum()),
        "foreground_opencv": int(reference.sum()),
    }


def _partition_equivalent(a: np.ndarray, b: np.ndarray) -> bool:
    """Check one-to-one component correspondence, independent of label IDs."""
    foreground = (a > 0) | (b > 0)
    if np.any((a > 0) != (b > 0)):
        return False
    pairs = np.column_stack((a[foreground], b[foreground]))
    if pairs.size == 0:
        return True
    unique_pairs = np.unique(pairs, axis=0)
    # Every label in either partition maps to exactly one label in the other.
    return (
        len(np.unique(unique_pairs[:, 0])) == len(unique_pairs)
        and len(np.unique(unique_pairs[:, 1])) == len(unique_pairs)
    )


def _component_stats_match(scratch_stats: list[dict], cv_stats: np.ndarray,
                            cv_centroids: np.ndarray, count: int) -> bool:
    if len(scratch_stats) != count - 1:
        return False
    scratch_rows = sorted(
        (s["area"], *s["bbox"], *s["centroid"]) for s in scratch_stats
    )
    cv_rows = sorted(
        (
            int(cv_stats[i, cv2.CC_STAT_AREA]),
            int(cv_stats[i, cv2.CC_STAT_LEFT]),
            int(cv_stats[i, cv2.CC_STAT_TOP]),
            int(cv_stats[i, cv2.CC_STAT_WIDTH]),
            int(cv_stats[i, cv2.CC_STAT_HEIGHT]),
            float(cv_centroids[i, 0]),
            float(cv_centroids[i, 1]),
        )
        for i in range(1, count)
    )
    if len(scratch_rows) != len(cv_rows):
        return False
    for actual, expected in zip(scratch_rows, cv_rows):
        if actual[:5] != expected[:5]:
            return False
        if not np.allclose(actual[5:], expected[5:], atol=1e-12, rtol=0):
            return False
    return True


def _timed(function, warmups=WARMUP_RUNS, repeats=TIMED_RUNS) -> dict:
    for _ in range(warmups):
        function()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        values.append((time.perf_counter() - start) * 1000.0)
    arr = np.asarray(values, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "runs": int(repeats),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _make_real_cell_figures() -> dict:
    cells = np.load(
        T3_ROOT / "fixtures" / "computer_vision" / "cells.npz",
        allow_pickle=False,
    )["cell_images"]
    selected = None
    for index, cell in enumerate(cells.reshape(-1, *cells.shape[-2:])):
        binary = _otsu_binary(cell)
        labels, stats = connected_components(binary, connectivity=8)
        if 2 <= len(stats) <= 35 and 0.02 <= binary.mean() <= 0.45:
            selected = (index, cell, binary, labels, stats)
            break
    if selected is None:
        index = 0
        cell = cells.reshape(-1, *cells.shape[-2:])[index]
        binary = _otsu_binary(cell)
        labels, stats = connected_components(binary, connectivity=8)
        selected = (index, cell, binary, labels, stats)

    index, cell, binary, labels, stats = selected
    kernel = KERNELS["rect_3x3"]
    results = {
        "erosion": erode(binary, kernel),
        "dilation": dilate(binary, kernel),
        "opening": opening(binary, kernel),
        "closing": closing(binary, kernel),
    }

    fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
    axes = axes.ravel()
    axes[0].imshow(cell, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original T3 cell")
    axes[1].imshow(binary, cmap="gray")
    axes[1].set_title("Otsu binary foreground")
    for ax, name in zip(axes[2:6], ("erosion", "dilation", "opening", "closing")):
        ax.imshow(results[name], cmap="gray")
        ax.set_title(name.capitalize())
    color_map = np.zeros((*labels.shape, 3), dtype=np.uint8)
    rng = np.random.default_rng(20261224)
    colors = rng.integers(40, 256, size=(len(stats) + 1, 3), dtype=np.uint8)
    for stat in stats:
        color_map[labels == stat["label"]] = colors[stat["label"]]
    axes[6].imshow(color_map)
    axes[6].set_title(f"CCL 8-connectivity ({len(stats)} components)")
    axes[7].axis("off")
    largest = sorted(stats, key=lambda item: item["area"], reverse=True)[:6]
    lines = ["Largest components:"]
    for item in largest:
        lines.append(
            f'L{item["label"]}: area={item["area"]}, bbox={item["bbox"]}, '
            f'centroid=({item["centroid"][0]:.2f}, {item["centroid"][1]:.2f})'
        )
    axes[7].text(0.02, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=8)
    for ax in axes[:7]:
        ax.axis("off")
    fig.suptitle(f"T6.4 real T3 cell example | fixture index {index}", fontsize=14)
    fig.savefig(FIGURES_ROOT / "t6_4_real_cell_morphology_ccl.png", dpi=180)
    plt.close(fig)
    return {
        "fixture": "computer_vision",
        "cell_flat_index": int(index),
        "ground_truth_letter": "".join(
            (T3_ROOT / "fixtures" / "computer_vision" / "ground_truth.txt")
            .read_text(encoding="utf-8").split()
        )[index],
        "foreground_pixels": int(binary.sum()),
        "components_8": int(len(stats)),
        "component_stats": stats,
    }


def _make_snapshot_figure(snapshot_rows: list[dict]) -> None:
    chosen_names = ("T04_clockwise_20.jpg", "T08_left_shadow.jpg", "T10_low_light.jpg")
    rows = []
    for name in chosen_names:
        match = next((r for r in snapshot_rows if r["filename"] == name), None)
        if match is None:
            continue
        path = Path(match["path"])
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape
        scale = min(512 / max(h, w), 1.0)
        if scale < 1:
            gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        binary = _otsu_binary(gray)
        rows.append((name, gray, binary, opening(binary), closing(binary)))
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 4, figsize=(14, 3.8 * len(rows)), squeeze=False,
                             constrained_layout=True)
    for row_index, (name, gray, binary, opened, closed) in enumerate(rows):
        for col_index, (image, title) in enumerate((
            (gray, f"{name}\nGrayscale"),
            (binary, "Otsu foreground"),
            (opened, "Opening 3×3"),
            (closed, "Closing 3×3"),
        )):
            axes[row_index, col_index].imshow(image, cmap="gray")
            axes[row_index, col_index].set_title(title, fontsize=9)
            axes[row_index, col_index].axis("off")
    fig.suptitle("Saved camera snapshots: morphology examples (no live camera required)")
    fig.savefig(FIGURES_ROOT / "t6_4_saved_snapshot_morphology.png", dpi=160)
    plt.close(fig)


def run_evaluation() -> dict:
    METRICS_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)

    morphology_rows = []
    ccl_rows = []
    dataset_summary = []

    for dataset in DATASETS:
        fixture = T3_ROOT / "fixtures" / dataset
        cells = np.load(fixture / "cells.npz", allow_pickle=False)["cell_images"]
        ground_truth = "".join((fixture / "ground_truth.txt").read_text(encoding="utf-8").split()).upper()
        if len(ground_truth) != cells.shape[0] * cells.shape[1]:
            raise ValueError(f"Ground-truth length mismatch for {dataset}")

        for flat_index, cell in enumerate(cells.reshape(-1, *cells.shape[-2:])):
            binary = _otsu_binary(cell)
            row_index, col_index = divmod(flat_index, cells.shape[1])

            for kernel_name, kernel in KERNELS.items():
                for operation, scratch_fn in (
                    ("erosion", erode), ("dilation", dilate),
                    ("opening", opening), ("closing", closing),
                ):
                    scratch = scratch_fn(binary, kernel)
                    reference = _opencv_morph(binary, operation, kernel)
                    metrics = _morph_metrics(scratch, reference)
                    morphology_rows.append({
                        "dataset": dataset,
                        "split": "development" if dataset in ("computer_vision", "nature", "card_games") else "holdout",
                        "row": row_index,
                        "col": col_index,
                        "ground_truth": ground_truth[flat_index],
                        "kernel": kernel_name,
                        "operation": operation,
                        **metrics,
                        "status": "PASS" if metrics["pixel_agreement"] == 1.0 else "FAIL",
                    })

            for connectivity in (4, 8):
                scratch_labels, scratch_stats = connected_components(binary, connectivity=connectivity)
                count, cv_labels, cv_stats, cv_centroids = cv2.connectedComponentsWithStats(
                    binary.astype(np.uint8) * 255,
                    connectivity=connectivity,
                    ltype=cv2.CV_32S,
                )
                partition_ok = _partition_equivalent(scratch_labels, cv_labels)
                stats_ok = _component_stats_match(scratch_stats, cv_stats, cv_centroids, count)
                ccl_rows.append({
                    "dataset": dataset,
                    "split": "development" if dataset in ("computer_vision", "nature", "card_games") else "holdout",
                    "row": row_index,
                    "col": col_index,
                    "ground_truth": ground_truth[flat_index],
                    "connectivity": connectivity,
                    "scratch_component_count": len(scratch_stats),
                    "opencv_component_count": int(count - 1),
                    "partition_equivalent": bool(partition_ok),
                    "statistics_equivalent": bool(stats_ok),
                    "status": "PASS" if partition_ok and stats_ok else "FAIL",
                })

        dataset_morph = [r for r in morphology_rows if r["dataset"] == dataset]
        dataset_ccl = [r for r in ccl_rows if r["dataset"] == dataset]
        dataset_summary.append({
            "dataset": dataset,
            "split": "development" if dataset in ("computer_vision", "nature", "card_games") else "holdout",
            "cells": int(cells.shape[0] * cells.shape[1]),
            "morphology_comparisons": len(dataset_morph),
            "morphology_passes": sum(r["status"] == "PASS" for r in dataset_morph),
            "morphology_min_pixel_agreement": float(min(r["pixel_agreement"] for r in dataset_morph)),
            "morphology_min_iou": float(min(r["iou"] for r in dataset_morph)),
            "ccl_comparisons": len(dataset_ccl),
            "ccl_passes": sum(r["status"] == "PASS" for r in dataset_ccl),
        })

    # Evaluate all 10 saved camera snapshots, resizing only to bound CCL runtime.
    snapshot_rows = []
    for path in sorted(SNAPSHOT_ROOT.rglob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        original_h, original_w = gray.shape
        scale = min(640 / max(original_h, original_w), 1.0)
        if scale < 1:
            gray_eval = cv2.resize(
                gray, (max(1, round(original_w * scale)), max(1, round(original_h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            gray_eval = gray
        binary = _otsu_binary(gray_eval)
        snapshot_operation_rows = []
        for operation, scratch_fn in (
            ("erosion", erode), ("dilation", dilate),
            ("opening", opening), ("closing", closing),
        ):
            scratch = scratch_fn(binary, KERNELS["rect_3x3"])
            reference = _opencv_morph(binary, operation, KERNELS["rect_3x3"])
            metrics = _morph_metrics(scratch, reference)
            snapshot_operation_rows.append({
                "operation": operation,
                **metrics,
                "status": "PASS" if metrics["pixel_agreement"] == 1.0 else "FAIL",
            })
        scratch_labels, scratch_stats = connected_components(binary, connectivity=8)
        count, cv_labels, cv_stats, cv_centroids = cv2.connectedComponentsWithStats(
            binary.astype(np.uint8) * 255, connectivity=8, ltype=cv2.CV_32S
        )
        partition_ok = _partition_equivalent(scratch_labels, cv_labels)
        stats_ok = _component_stats_match(scratch_stats, cv_stats, cv_centroids, count)
        snapshot_rows.append({
            "filename": path.name,
            "path": str(path.relative_to(ROOT)),
            "original_width": int(original_w),
            "original_height": int(original_h),
            "evaluation_width": int(gray_eval.shape[1]),
            "evaluation_height": int(gray_eval.shape[0]),
            "scale": float(scale),
            "foreground_pixels": int(binary.sum()),
            "ccl_components_numpy": len(scratch_stats),
            "ccl_components_opencv": int(count - 1),
            "ccl_partition_equivalent": bool(partition_ok),
            "ccl_statistics_equivalent": bool(stats_ok),
            "morphology": snapshot_operation_rows,
            "status": "PASS" if partition_ok and stats_ok and all(x["status"] == "PASS" for x in snapshot_operation_rows) else "FAIL",
        })

    # Small benchmark on representative real masks; full benchmarking is T6.6.
    bench_image = _otsu_binary(
        np.load(T3_ROOT / "fixtures" / "computer_vision" / "cells.npz", allow_pickle=False)["cell_images"][0, 0]
    )
    benchmark_rows = []
    for operation, scratch_fn in (
        ("erosion", erode), ("dilation", dilate), ("opening", opening), ("closing", closing)
    ):
        kernel = KERNELS["rect_3x3"]
        scratch_time = _timed(lambda: scratch_fn(bench_image, kernel))
        cv_time = _timed(lambda: _opencv_morph(bench_image, operation, kernel))
        benchmark_rows.append({
            "operation": operation,
            "image_shape": list(bench_image.shape),
            "numpy_median_ms": scratch_time["median_ms"],
            "numpy_mean_ms": scratch_time["mean_ms"],
            "numpy_std_ms": scratch_time["std_ms"],
            "numpy_p95_ms": scratch_time["p95_ms"],
            "opencv_median_ms": cv_time["median_ms"],
            "opencv_mean_ms": cv_time["mean_ms"],
            "opencv_std_ms": cv_time["std_ms"],
            "opencv_p95_ms": cv_time["p95_ms"],
            "speed_ratio_opencv_over_numpy": (
                scratch_time["median_ms"] / cv_time["median_ms"] if cv_time["median_ms"] else None
            ),
        })

    # Visualizations from a real T3 cell and three saved camera snapshots.
    real_cell_example = _make_real_cell_figures()
    _make_snapshot_figure(snapshot_rows)

    _write_csv(METRICS_ROOT / "t6_4_morphology_real_cells.csv", morphology_rows)
    _write_csv(METRICS_ROOT / "t6_4_ccl_real_cells.csv", ccl_rows)
    _write_csv(METRICS_ROOT / "t6_4_snapshot_comparison.csv", [
        {
            "filename": row["filename"],
            "original_width": row["original_width"],
            "original_height": row["original_height"],
            "evaluation_width": row["evaluation_width"],
            "evaluation_height": row["evaluation_height"],
            "ccl_components_numpy": row["ccl_components_numpy"],
            "ccl_components_opencv": row["ccl_components_opencv"],
            "ccl_partition_equivalent": row["ccl_partition_equivalent"],
            "ccl_statistics_equivalent": row["ccl_statistics_equivalent"],
            "morphology_all_pass": all(item["status"] == "PASS" for item in row["morphology"]),
            "status": row["status"],
        } for row in snapshot_rows
    ])
    _write_csv(METRICS_ROOT / "t6_4_benchmark_preview.csv", benchmark_rows)

    summary = {
        "stage": "T6.4 Morphology and Connected Components",
        "implementation": {
            "scratch_dependencies": ["NumPy"],
            "opencv_imported_in_scratch_modules": False,
            "morphology_method": "vectorized sliding_window_view + boolean reductions",
            "ccl_method": "Flood Fill / DFS",
            "foreground_definition": "non-zero pixels",
            "background_label": 0,
            "default_border": "neutral OpenCV morphologyDefaultBorderValue semantics",
        },
        "acceptance_criteria": ACCEPTANCE,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
        },
        "t3_dataset_summary": dataset_summary,
        "morphology": {
            "comparisons": len(morphology_rows),
            "passes": sum(r["status"] == "PASS" for r in morphology_rows),
            "pixel_agreement_min": float(min(r["pixel_agreement"] for r in morphology_rows)),
            "iou_min": float(min(r["iou"] for r in morphology_rows)),
            "different_pixels_total": int(sum(r["different_pixels"] for r in morphology_rows)),
            "kernels": list(KERNELS),
            "operations": list(OPERATIONS),
        },
        "connected_components": {
            "comparisons": len(ccl_rows),
            "passes": sum(r["status"] == "PASS" for r in ccl_rows),
            "partition_equivalent_all": all(r["partition_equivalent"] for r in ccl_rows),
            "statistics_equivalent_all": all(r["statistics_equivalent"] for r in ccl_rows),
            "connectivities": [4, 8],
        },
        "saved_camera_snapshots": snapshot_rows,
        "snapshot_count": len(snapshot_rows),
        "snapshot_passes": sum(r["status"] == "PASS" for r in snapshot_rows),
        "real_cell_visual_example": real_cell_example,
        "benchmark_preview": benchmark_rows,
        "notes": [
            "The 5 T3 fixtures are real project photos and retain their Development/Holdout split.",
            "All 10 saved camera snapshots were tested; no live camera session was opened.",
            "Snapshot images were downscaled to a maximum dimension of 640 pixels for manageable CCL evaluation; original and evaluation sizes are recorded.",
            "Otsu thresholding and image resizing occur only in this external evaluation script, not in the Scratch morphology/CCL modules.",
            "Full benchmark campaign is reserved for T6.6.",
        ],
    }
    (METRICS_ROOT / "t6_4_morphology_ccl_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Compact chart: per-operation minimum agreement across all T3 cells.
    op_names = ["erosion", "dilation", "opening", "closing"]
    min_agreement = [
        min(r["pixel_agreement"] for r in morphology_rows if r["operation"] == op)
        for op in op_names
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.bar(op_names, min_agreement)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Minimum pixel agreement")
    ax.set_title("NumPy Scratch vs OpenCV across all real T3 cells")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FIGURES_ROOT / "t6_4_morphology_pixel_agreement.png", dpi=180)
    plt.close(fig)

    return summary


if __name__ == "__main__":
    result = run_evaluation()
    print(json.dumps({
        "morphology": result["morphology"],
        "connected_components": result["connected_components"],
        "snapshot_count": result["snapshot_count"],
        "snapshot_passes": result["snapshot_passes"],
    }, indent=2))
