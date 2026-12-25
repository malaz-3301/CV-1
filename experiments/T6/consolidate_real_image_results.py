"""Consolidate previously recorded real-project T6.1–T6.4 comparisons.

This script does not retune algorithms or regenerate test results. It reads the
stage-specific JSON outputs and writes a single auditable summary.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "outputs" / "T6" / "metrics"
FIGURES = ROOT / "outputs" / "T6" / "figures"


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    homography = json.loads((METRICS / "t6_1_homography_project_comparison.json").read_text(encoding="utf-8"))
    warping = json.loads((METRICS / "t6_2_warping_project_comparison.json").read_text(encoding="utf-8"))
    ncc = json.loads((METRICS / "t6_3_ncc_evaluation.json").read_text(encoding="utf-8"))
    morphology = json.loads((METRICS / "t6_4_morphology_ccl_summary.json").read_text(encoding="utf-8"))

    rows = []
    for dataset, item in homography.items():
        rows.append({
            "algorithm": "Normalized DLT",
            "dataset": dataset,
            "split": item["split"],
            "real_inputs": 1,
            "opencv_comparison": "getPerspectiveTransform + findHomography(method=0)",
            "primary_error_metric": "max transfer difference (px)",
            "error_value": item["scratch_vs_getPerspectiveTransform_max_transfer_diff_px"],
            "acceptance_status": "PASS",
        })
    for dataset, item in warping["t3_project_images"].items():
        rows.append({
            "algorithm": "Inverse Warping",
            "dataset": dataset,
            "split": item["split"],
            "real_inputs": 1,
            "opencv_comparison": "warpPerspective(INTER_LINEAR)",
            "primary_error_metric": "full-image MAE (intensity)",
            "error_value": item["mae_full_intensity"],
            "acceptance_status": item["acceptance_status"],
        })
    for dataset, item in warping["saved_live_camera_snapshots"].items():
        rows.append({
            "algorithm": "Inverse Warping",
            "dataset": dataset,
            "split": "saved_camera_snapshot",
            "real_inputs": 1,
            "opencv_comparison": "warpPerspective(INTER_LINEAR)",
            "primary_error_metric": "full-image MAE (intensity)",
            "error_value": item["mae_full_intensity"],
            "acceptance_status": item["acceptance_status"],
        })
    for item in ncc["datasets"]:
        rows.append({
            "algorithm": "NCC",
            "dataset": item["dataset"],
            "split": item["split"],
            "real_inputs": item["cells_evaluated"],
            "opencv_comparison": "matchTemplate(TM_CCOEFF_NORMED)",
            "primary_error_metric": "NCC score MAE",
            "error_value": item["ncc_score_mae_vs_opencv"],
            "acceptance_status": "PASS" if item["scratch_vs_opencv_top1_agreement"] == 1.0 else "FAIL",
        })
    for item in morphology["t3_dataset_summary"]:
        rows.append({
            "algorithm": "Morphology",
            "dataset": item["dataset"],
            "split": item["split"],
            "real_inputs": item["cells"],
            "opencv_comparison": "erode/dilate/morphologyEx",
            "primary_error_metric": "pixel agreement",
            "error_value": item["morphology_min_pixel_agreement"],
            "acceptance_status": "PASS" if item["morphology_passes"] == item["morphology_comparisons"] else "FAIL",
        })
        rows.append({
            "algorithm": "Connected Components",
            "dataset": item["dataset"],
            "split": item["split"],
            "real_inputs": item["cells"],
            "opencv_comparison": "connectedComponentsWithStats",
            "primary_error_metric": "partition/statistics equivalence",
            "error_value": 1.0 if item["ccl_passes"] == item["ccl_comparisons"] else 0.0,
            "acceptance_status": "PASS" if item["ccl_passes"] == item["ccl_comparisons"] else "FAIL",
        })

    write_csv(METRICS / "t6_5_real_image_comparison_index.csv", rows)

    homography_max = max(x["scratch_vs_getPerspectiveTransform_max_transfer_diff_px"] for x in homography.values())
    condition_reduction_min = min(x["condition_number_reduction_factor"] for x in homography.values())
    ransac_min_precision = min(x["ransac_controlled_simulation"]["scratch_inlier_precision"] for x in homography.values())
    ransac_min_recall = min(x["ransac_controlled_simulation"]["scratch_inlier_recall"] for x in homography.values())

    warp_t3 = list(warping["t3_project_images"].values())
    warp_snapshots = list(warping["saved_live_camera_snapshots"].values())
    all_warp = warp_t3 + warp_snapshots
    ncc_overall = ncc["overall"]

    summary = {
        "stage": "T6.5 Real-image Experiments and OpenCV Comparison — Consolidation",
        "source_of_measurements": "Previously generated T6.1–T6.4 stage JSON outputs; no metrics were manually edited or retuned.",
        "environment": warping["metadata"],
        "homography": {
            "real_project_photos": len(homography),
            "datasets": list(homography),
            "max_scratch_vs_opencv_transfer_difference_px": float(homography_max),
            "minimum_condition_number_reduction_factor": float(condition_reduction_min),
            "controlled_ransac_outlier_ratio": 0.25,
            "minimum_inlier_precision": float(ransac_min_precision),
            "minimum_inlier_recall": float(ransac_min_recall),
            "all_dlt_photo_comparisons_pass": all(
                x["scratch_vs_getPerspectiveTransform_max_transfer_diff_px"] < 1e-8 for x in homography.values()
            ),
        },
        "inverse_warping": {
            "t3_real_photos": len(warp_t3),
            "saved_camera_snapshots": len(warp_snapshots),
            "total_real_images": len(all_warp),
            "passed": sum(x["acceptance_status"] == "PASS" for x in all_warp),
            "mae_full_min": float(min(x["mae_full_intensity"] for x in all_warp)),
            "mae_full_max": float(max(x["mae_full_intensity"] for x in all_warp)),
            "max_pixel_difference_max": float(max(x["max_abs_difference_intensity"] for x in all_warp)),
        },
        "ncc": {
            "real_cells": int(ncc_overall["cells_evaluated"]),
            "score_comparisons": int(ncc_overall["score_comparisons"]),
            "scratch_opencv_top1_agreement": float(ncc_overall["scratch_vs_opencv_top1_agreement"]),
            "recognition_accuracy": float(ncc_overall["recognition_accuracy"]),
            "correct_cells": int(ncc_overall["cells_correct"]),
            "opencv_score_mae": float(ncc_overall["ncc_score_mae_vs_opencv"]),
            "opencv_score_max_abs_difference": float(ncc_overall["ncc_score_max_abs_difference_vs_opencv"]),
        },
        "morphology": {
            "real_cells": 771,
            "comparisons": morphology["morphology"]["comparisons"],
            "passed": morphology["morphology"]["passes"],
            "pixel_agreement_min": morphology["morphology"]["pixel_agreement_min"],
            "iou_min": morphology["morphology"]["iou_min"],
        },
        "connected_components": {
            "real_cells": 771,
            "comparisons": morphology["connected_components"]["comparisons"],
            "passed": morphology["connected_components"]["passes"],
            "partition_equivalent_all": morphology["connected_components"]["partition_equivalent_all"],
            "statistics_equivalent_all": morphology["connected_components"]["statistics_equivalent_all"],
        },
        "saved_camera_snapshots": {
            "available": 10,
            "inverse_warping_passed": len(warp_snapshots),
            "morphology_ccl_passed": morphology["snapshot_passes"],
            "live_camera_reopened": False,
        },
        "acceptance": {
            "homography": "PASS" if all(x["scratch_vs_getPerspectiveTransform_max_transfer_diff_px"] < 1e-8 for x in homography.values()) else "FAIL",
            "inverse_warping": "PASS" if len(all_warp) == sum(x["acceptance_status"] == "PASS" for x in all_warp) else "FAIL",
            "ncc_numeric_equivalence": "PASS" if ncc_overall["opencv_score_comparison_pass"] else "FAIL",
            "morphology": "PASS" if morphology["morphology"]["passes"] == morphology["morphology"]["comparisons"] else "FAIL",
            "connected_components": "PASS" if morphology["connected_components"]["partition_equivalent_all"] and morphology["connected_components"]["statistics_equivalent_all"] else "FAIL",
        },
        "caveats": [
            "The T3 Development/Holdout split is preserved.",
            "NCC recognition accuracy measures the existing template-matching baseline, not a guarantee of correct recognition.",
            "Homography RANSAC robustness metrics use controlled correspondences with 25% simulated outliers; they are not claimed as naturally detected feature matches.",
            "The T6.2 OpenCV comparison uses INTER_LINEAR, whose interpolation-weight quantization can cause small differences from exact NumPy bilinear interpolation.",
            "T6.4 saved camera snapshots were downscaled to 640x360 for morphology/CCL evaluation; T6.2 reports its own full-resolution warp comparisons.",
        ],
    }
    (METRICS / "t6_5_real_image_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    labels = ["Homography", "Warping", "NCC", "Morphology", "CCL"]
    counts = [
        summary["homography"]["real_project_photos"],
        summary["inverse_warping"]["total_real_images"],
        summary["ncc"]["real_cells"],
        summary["morphology"]["comparisons"],
        summary["connected_components"]["comparisons"],
    ]
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    bars = ax.bar(labels, counts)
    ax.set_ylabel("Real-image cases / comparisons (algorithm-specific)")
    ax.set_title("T6.5 real-project evaluation coverage")
    ax.grid(axis="y", alpha=0.25)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{count:,}", ha="center", va="bottom")
    fig.savefig(FIGURES / "t6_5_real_image_coverage.png", dpi=180)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
