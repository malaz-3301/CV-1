"""External OpenCV reference evaluation for the NumPy-only T6.2 warper.

Run from the repository root:
    python -m experiments.T6.evaluate_warping

The Scratch implementation is in src/T6/inverse_warping.py and does not import
OpenCV. This script uses OpenCV only as an external reference implementation.
"""

from __future__ import annotations

import csv
import json
import platform
import statistics
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.T6.homography import dlt_homography
from src.T6.inverse_warping import warp_bilinear

ROOT = Path(__file__).resolve().parents[2]
T3_ROOT = ROOT / "data" / "T3"
SNAPSHOT_ROOT = ROOT / "data" / "snapshots" / "live_testing" / "run_20261215_104936"
OUTPUT_ROOT = ROOT / "outputs" / "T6"
METRICS_ROOT = OUTPUT_ROOT / "metrics"
FIGURES_ROOT = OUTPUT_ROOT / "figures"

# Frozen before this evaluation. Full-image metrics are always reported; the
# interior metrics are supplemental and never replace the full-image result.
ACCEPTANCE = {
    "synthetic_identity_exact": True,
    "synthetic_fractional_float_abs_error_max": 1e-10,
    "opencv_real_image_full_mae_intensity": 1.0,
    "opencv_real_image_p99_abs_difference_intensity": 3.0,
    "opencv_real_image_max_abs_difference_intensity": 8.0,
}
WARMUP_RUNS = 2
TIMED_RUNS = 7


def _canonical_corners(width: int, height: int) -> np.ndarray:
    return np.array(
        [[0.0, 0.0], [width - 1.0, 0.0],
         [width - 1.0, height - 1.0], [0.0, height - 1.0]],
        dtype=np.float64,
    )


def _metrics(reference: np.ndarray, candidate: np.ndarray, interior_mask: np.ndarray) -> dict:
    a = np.asarray(candidate, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    difference = np.abs(a - b)
    squared = (a - b) ** 2
    data_range = 255.0
    mse = float(np.mean(squared))
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10((data_range * data_range) / mse))

    if a.ndim == 3:
        pixel_abs = difference.mean(axis=2)
        pixel_sq = squared.mean(axis=2)
    else:
        pixel_abs = difference
        pixel_sq = squared

    interior = np.asarray(interior_mask, dtype=bool)
    interior_abs = pixel_abs[interior] if np.any(interior) else np.array([], dtype=float)
    interior_sq = pixel_sq[interior] if np.any(interior) else np.array([], dtype=float)
    interior_mse = float(interior_sq.mean()) if interior_sq.size else float("nan")
    interior_psnr = (
        float("inf") if interior_mse == 0 else
        float(10.0 * np.log10((data_range * data_range) / interior_mse))
        if np.isfinite(interior_mse) else float("nan")
    )
    return {
        "mae_full_intensity": float(pixel_abs.mean()),
        "rmse_full_intensity": float(np.sqrt(pixel_sq.mean())),
        "max_abs_difference_intensity": float(difference.max(initial=0.0)),
        "p99_abs_difference_intensity": float(np.quantile(pixel_abs, 0.99)),
        "psnr_full_db": psnr,
        "interior_pixel_count": int(interior.sum()),
        "mae_interior_intensity": float(interior_abs.mean()) if interior_abs.size else float("nan"),
        "rmse_interior_intensity": float(np.sqrt(interior_sq.mean())) if interior_sq.size else float("nan"),
        "psnr_interior_db": interior_psnr,
    }


def _benchmark(function, warmups: int = WARMUP_RUNS, repeats: int = TIMED_RUNS) -> dict:
    for _ in range(warmups):
        function()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        durations.append((time.perf_counter() - start) * 1000.0)
    return {
        "mean_ms": float(statistics.mean(durations)),
        "median_ms": float(statistics.median(durations)),
        "std_ms": float(statistics.pstdev(durations)),
        "p95_ms": float(np.quantile(durations, 0.95)),
        "runs": repeats,
        "warmup_runs": warmups,
    }


def _run_pair(image: np.ndarray, H: np.ndarray, output_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    source = np.asarray(image, dtype=np.float32)
    width, height = output_size

    scratch_function = lambda: warp_bilinear(
        source, H, output_size, border_value=0, block_rows=128, return_masks=True
    )
    opencv_function = lambda: cv2.warpPerspective(
        source, H, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )

    scratch_time = _benchmark(scratch_function)
    opencv_time = _benchmark(opencv_function)
    scratch, support, interior = scratch_function()
    reference = opencv_function()
    metrics = _metrics(reference, scratch, interior)
    metrics.update({
        "support_pixel_count": int(support.sum()),
        "output_width": int(width),
        "output_height": int(height),
        "channels": 1 if source.ndim == 2 else int(source.shape[2]),
        "dtype": str(source.dtype),
        "source_bytes": int(source.nbytes),
        "scratch_output_bytes": int(scratch.nbytes),
        "opencv_output_bytes": int(reference.nbytes),
    })
    return scratch, reference, interior, metrics, {"numpy": scratch_time, "opencv": opencv_time}


def _rotate_upright(image: np.ndarray, quarter_turns_ccw: int) -> np.ndarray:
    # T3 metadata explicitly defines cell_grid_corners in this upright coordinate
    # system. This matches experiments/T3/prepare_fixtures.py.
    return np.ascontiguousarray(np.rot90(image, int(quarter_turns_ccw)))


def _evaluate_t3_sheets() -> tuple[list[dict], dict, list[tuple[str, np.ndarray]]]:
    annotations = json.loads((T3_ROOT / "sheets.json").read_text(encoding="utf-8"))
    rows = []
    detail = {}
    visual_examples = []

    for name, metadata in annotations.items():
        path = T3_ROOT / "raw" / f"{name}.webp"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        upright = _rotate_upright(image, metadata["quarter_turns_ccw"])
        src_corners = np.asarray(metadata["cell_grid_corners"], dtype=np.float64)
        if src_corners.shape != (4, 2):
            raise ValueError(f"Invalid manual corners for {name}.")

        # Rectify the annotated grid to its actual row/column aspect ratio.
        # 48 pixels per cell matches the supplied T3 fixture resolution.
        width = int(metadata["cols"] * 48)
        height = int(metadata["rows"] * 48)
        dst_corners = _canonical_corners(width, height)
        H = dlt_homography(src_corners, dst_corners)
        scratch, reference, interior, metrics, timings = _run_pair(upright, H, (width, height))
        max_allowed = ACCEPTANCE["opencv_real_image_max_abs_difference_intensity"]
        p99_allowed = ACCEPTANCE["opencv_real_image_p99_abs_difference_intensity"]
        mae_allowed = ACCEPTANCE["opencv_real_image_full_mae_intensity"]
        status = (
            metrics["mae_full_intensity"] <= mae_allowed
            and metrics["p99_abs_difference_intensity"] <= p99_allowed
            and metrics["max_abs_difference_intensity"] <= max_allowed
        )

        row = {
            "dataset": name,
            "split": metadata["split"],
            "rows": int(metadata["rows"]),
            "cols": int(metadata["cols"]),
            "quarter_turns_ccw_applied": int(metadata["quarter_turns_ccw"]),
            "source_height": int(upright.shape[0]),
            "source_width": int(upright.shape[1]),
            **metrics,
            "numpy_median_ms": timings["numpy"]["median_ms"],
            "opencv_median_ms": timings["opencv"]["median_ms"],
            "numpy_over_opencv_time_ratio": timings["numpy"]["median_ms"] / max(timings["opencv"]["median_ms"], 1e-12),
            "acceptance_status": "PASS" if status else "REVIEW",
        }
        rows.append(row)
        detail[name] = {
            **row,
            "source_image": str(path.relative_to(ROOT)),
            "manual_source_corners_xy_upright": src_corners.tolist(),
            "destination_corners_xy": dst_corners.tolist(),
            "homography_source_to_destination": H.tolist(),
            "numpy_timing": timings["numpy"],
            "opencv_timing": timings["opencv"],
            "opencv_interpolation_note": "INTER_LINEAR uses quantized interpolation weights; small differences from exact float64 bilinear weights are expected.",
        }
        visual_examples.append((name, scratch))
        print(
            f"T3 {name:16s} | MAE={metrics['mae_full_intensity']:.4f} "
            f"P99={metrics['p99_abs_difference_intensity']:.3f} "
            f"MAX={metrics['max_abs_difference_intensity']:.3f} "
            f"NumPy={timings['numpy']['median_ms']:.2f}ms "
            f"OpenCV={timings['opencv']['median_ms']:.2f}ms | {row['acceptance_status']}"
        )
    return rows, detail, visual_examples


def _evaluate_saved_snapshots() -> tuple[list[dict], dict, dict]:
    rows = []
    detail = {}
    paths = sorted(SNAPSHOT_ROOT.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No saved live-testing images under {SNAPSHOT_ROOT}")

    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        height, width = image.shape[:2]
        source_corners = _canonical_corners(width, height)
        # A fixed mild projective transform exercises interpolation on actual
        # camera frames without inventing manual grid-corner annotations.
        destination_corners = np.array(
            [[12.0, 8.0], [width - 18.0, 0.0],
             [width - 1.0, height - 14.0], [0.0, height - 1.0]],
            dtype=np.float64,
        )
        H = dlt_homography(source_corners, destination_corners)
        scratch, reference, interior, metrics, timings = _run_pair(image, H, (width, height))
        status = (
            metrics["mae_full_intensity"] <= ACCEPTANCE["opencv_real_image_full_mae_intensity"]
            and metrics["p99_abs_difference_intensity"] <= ACCEPTANCE["opencv_real_image_p99_abs_difference_intensity"]
            and metrics["max_abs_difference_intensity"] <= ACCEPTANCE["opencv_real_image_max_abs_difference_intensity"]
        )
        row = {
            "dataset": path.stem,
            "split": "saved_live_camera_snapshot",
            "source_height": height,
            "source_width": width,
            **metrics,
            "numpy_median_ms": timings["numpy"]["median_ms"],
            "opencv_median_ms": timings["opencv"]["median_ms"],
            "numpy_over_opencv_time_ratio": timings["numpy"]["median_ms"] / max(timings["opencv"]["median_ms"], 1e-12),
            "acceptance_status": "PASS" if status else "REVIEW",
        }
        rows.append(row)
        detail[path.stem] = {
            **row,
            "source_image": str(path.relative_to(ROOT)),
            "source_corners_xy": source_corners.tolist(),
            "destination_corners_xy": destination_corners.tolist(),
            "homography_source_to_destination": H.tolist(),
            "numpy_timing": timings["numpy"],
            "opencv_timing": timings["opencv"],
            "interpretation": "Controlled mild projective warp on a saved live-camera frame. This tests real image interpolation, not grid-detection accuracy; no manual grid-corner ground truth is claimed.",
        }
        if path.stem in {"T04_clockwise_20", "T08_left_shadow", "T10_low_light"}:
            detail[path.stem]["visual_scratch"] = scratch
            detail[path.stem]["visual_opencv"] = reference
            detail[path.stem]["visual_interior_mask"] = interior
        print(
            f"Snapshot {path.stem:22s} | MAE={metrics['mae_full_intensity']:.4f} "
            f"P99={metrics['p99_abs_difference_intensity']:.3f} "
            f"MAX={metrics['max_abs_difference_intensity']:.3f} "
            f"| {row['acceptance_status']}"
        )
    return rows, detail, detail


def _save_project_figures(
    t3_detail: dict,
    t3_visual_examples: list[tuple[str, np.ndarray]],
    snapshot_detail: dict,
) -> None:
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)

    # T3 contact sheet: all five actual rectified outputs from the NumPy warper.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (name, image) in zip(axes.flat, t3_visual_examples):
        ax.imshow(cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_BGR2RGB))
        ax.set_title(f"{name} | NumPy warp")
        ax.axis("off")
    for ax in axes.flat[len(t3_visual_examples):]:
        ax.axis("off")
    fig.suptitle("T6.2 — All five real T3 project grids rectified with NumPy inverse warping")
    fig.tight_layout()
    fig.savefig(FIGURES_ROOT / "t6_2_t3_numpy_rectified_grids.png", dpi=160)
    plt.close(fig)

    # Detailed comparison on a real annotated T3 grid.
    name = "computer_vision"
    metadata = t3_detail[name]
    image = cv2.imread(str(T3_ROOT / "raw" / f"{name}.webp"), cv2.IMREAD_COLOR)
    image = _rotate_upright(image, metadata["quarter_turns_ccw_applied"])
    H = np.asarray(metadata["homography_source_to_destination"], dtype=np.float64)
    width, height = metadata["output_width"], metadata["output_height"]
    scratch = warp_bilinear(image.astype(np.float32), H, (width, height), block_rows=128)
    reference = cv2.warpPerspective(
        image.astype(np.float32), H, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    diff = np.abs(scratch.astype(np.float64) - reference.astype(np.float64)).mean(axis=2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); axes[0, 0].set_title("Original T3 project image (upright)")
    axes[0, 1].imshow(cv2.cvtColor(scratch.astype(np.uint8), cv2.COLOR_BGR2RGB)); axes[0, 1].set_title("NumPy Scratch — Bilinear")
    axes[1, 0].imshow(cv2.cvtColor(reference.astype(np.uint8), cv2.COLOR_BGR2RGB)); axes[1, 0].set_title("OpenCV — INTER_LINEAR")
    im = axes[1, 1].imshow(diff, cmap="inferno", vmin=0, vmax=max(1.0, float(np.quantile(diff, 0.999))))
    axes[1, 1].set_title("Absolute Difference Heatmap (intensity)")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("T6.2 — NumPy vs OpenCV on the Computer Vision project grid")
    fig.tight_layout()
    fig.savefig(FIGURES_ROOT / "t6_2_numpy_opencv_project_comparison.png", dpi=160)
    plt.close(fig)

    # Error histogram for all pixels in the representative real image.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(diff.ravel(), bins=60)
    ax.set_title("T6.2 — Full-image absolute interpolation error")
    ax.set_xlabel("Absolute intensity difference")
    ax.set_ylabel("Pixel count")
    fig.tight_layout()
    fig.savefig(FIGURES_ROOT / "t6_2_error_histogram.png", dpi=160)
    plt.close(fig)

    # Saved live camera snapshots: show three representative original/warp pairs.
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    for row_index, snapshot_name in enumerate(("T04_clockwise_20", "T08_left_shadow", "T10_low_light")):
        entry = snapshot_detail[snapshot_name]
        source = cv2.imread(str(ROOT / entry["source_image"]), cv2.IMREAD_COLOR)
        scratch_img = entry["visual_scratch"]
        ref_img = entry["visual_opencv"]
        for ax, img, title in zip(
            axes[row_index],
            (source, scratch_img, ref_img),
            ("Original", "NumPy Scratch", "OpenCV Reference"),
        ):
            ax.imshow(cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
            ax.set_title(f"{snapshot_name} — {title}")
            ax.axis("off")
    fig.suptitle("T6.2 — Saved live-camera snapshots (no new live capture)")
    fig.tight_layout()
    fig.savefig(FIGURES_ROOT / "t6_2_saved_camera_snapshots.png", dpi=160)
    plt.close(fig)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    METRICS_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)

    print("Environment:")
    print(" Python:", platform.python_version())
    print(" NumPy:", np.__version__)
    print(" OpenCV:", cv2.__version__)
    print(" Platform:", platform.platform())
    print(" Acceptance rules (frozen before evaluation):", ACCEPTANCE)

    t3_rows, t3_detail, t3_visuals = _evaluate_t3_sheets()
    snapshot_rows, snapshot_detail, _ = _evaluate_saved_snapshots()

    all_rows = t3_rows + snapshot_rows
    _write_csv(METRICS_ROOT / "t6_2_warping_project_comparison.csv", all_rows)
    json_safe_detail = {
        "metadata": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
            "warmup_runs": WARMUP_RUNS,
            "timed_runs": TIMED_RUNS,
            "acceptance": ACCEPTANCE,
            "note": "OpenCV INTER_LINEAR uses quantized interpolation weights; full-image and interior metrics are both reported.",
        },
        "t3_project_images": t3_detail,
        "saved_live_camera_snapshots": {
            name: {key: value for key, value in item.items() if not key.startswith("visual_")}
            for name, item in snapshot_detail.items()
        },
    }
    (METRICS_ROOT / "t6_2_warping_project_comparison.json").write_text(
        json.dumps(json_safe_detail, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _save_project_figures(t3_detail, t3_visuals, snapshot_detail)

    passed = sum(row["acceptance_status"] == "PASS" for row in all_rows)
    print(f"\nOpenCV real-image comparisons: {passed}/{len(all_rows)} passed")
    print("CSV:", METRICS_ROOT / "t6_2_warping_project_comparison.csv")
    print("JSON:", METRICS_ROOT / "t6_2_warping_project_comparison.json")
    print("Figures:", FIGURES_ROOT)
    if passed != len(all_rows):
        raise SystemExit("One or more real-image comparisons exceeded the frozen tolerance; inspect metrics before proceeding.")


if __name__ == "__main__":
    main()
