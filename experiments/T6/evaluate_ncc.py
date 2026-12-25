"""External evaluation for the NumPy-only T6.3 NCC implementation.

Run from the repository root:
    python -m experiments.T6.evaluate_ncc

The Scratch algorithm lives in src/T6/template_matching.py and imports only
NumPy. OpenCV is used here as an external reference and for the same T3 cell
preprocessing already used by the project (Otsu isolation + glyph normalization).
The preprocessing time is excluded from NCC matching benchmarks.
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

from src.T3.recognition import isolate_letter
from src.T3.templates import normalize_glyph
from src.T6.template_matching import best_match, ncc_map, ncc_score

ROOT = Path(__file__).resolve().parents[2]
T3_ROOT = ROOT / "data" / "T3"
OUTPUT_ROOT = ROOT / "outputs" / "T6"
METRICS_ROOT = OUTPUT_ROOT / "metrics"
FIGURES_ROOT = OUTPUT_ROOT / "figures"

# Frozen before evaluating development and holdout sets. Holdout is not used
# to select thresholds, fonts, preprocessing, or algorithm parameters.
PREPROCESSING = "Existing T3 Otsu foreground isolation + 32x32 normalize_glyph"
NCC_ACCEPTANCE = {
    "opencv_max_abs_score_difference": 1e-5,
    "opencv_score_map_mae": 1e-6,
    "top1_agreement": 1.0,
    "constant_template_policy": "scratch returns zero; OpenCV degenerate output excluded",
}
WARMUP_RUNS = 3
TIMED_RUNS = 20
DATASETS = ("computer_vision", "nature", "card_games", "board_games", "music")


def _read_ground_truth(path: Path) -> str:
    return "".join(path.read_text(encoding="utf-8").split()).upper()


def _template_scores(glyph: np.ndarray, bank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return font×letter scores for NumPy Scratch and OpenCV reference."""
    fonts, letters, _, _ = bank.shape
    scratch = np.empty((fonts, letters), dtype=np.float64)
    reference = np.empty((fonts, letters), dtype=np.float64)
    glyph = np.ascontiguousarray(glyph, dtype=np.uint8)
    for font_index in range(fonts):
        for letter_index in range(letters):
            template = np.ascontiguousarray(bank[font_index, letter_index], dtype=np.uint8)
            scratch[font_index, letter_index] = ncc_score(glyph, template)
            reference[font_index, letter_index] = float(
                cv2.matchTemplate(glyph, template, cv2.TM_CCOEFF_NORMED)[0, 0]
            )
    return scratch, reference


def _rank_letters(scores: np.ndarray) -> list[tuple[int, float]]:
    """Collapse four fonts by max score and return letter indices in rank order."""
    by_letter = np.max(scores, axis=0)
    order = np.argsort(-by_letter, kind="stable")
    return [(int(index), float(by_letter[index])) for index in order]


def _timed(function, warmups: int = WARMUP_RUNS, repeats: int = TIMED_RUNS) -> dict:
    for _ in range(warmups):
        function()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        values.append((time.perf_counter() - start) * 1000.0)
    array = np.asarray(values, dtype=np.float64)
    return {
        "median_ms": float(np.median(array)),
        "mean_ms": float(np.mean(array)),
        "std_ms": float(np.std(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "runs": repeats,
    }


def _ssd_mse(a: np.ndarray, b: np.ndarray) -> float:
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.mean(delta * delta))


def _cross_font_template_validation(bank: np.ndarray, letters: list[str], font_names: list[str]) -> list[dict]:
    """Leave-one-font-out template check, including the requested confusable pairs."""
    rows = []
    for source_font in range(bank.shape[0]):
        for true_index, true_letter in enumerate(letters):
            query = bank[source_font, true_index]
            candidate_scores = np.full(len(letters), -np.inf, dtype=np.float64)
            for candidate_index in range(len(letters)):
                scores = [
                    ncc_score(query, bank[other_font, candidate_index])
                    for other_font in range(bank.shape[0]) if other_font != source_font
                ]
                candidate_scores[candidate_index] = max(scores)
            order = np.argsort(-candidate_scores, kind="stable")
            predicted = letters[int(order[0])]
            rows.append({
                "source_font": font_names[source_font],
                "ground_truth": true_letter,
                "predicted": predicted,
                "correct": predicted == true_letter,
                "same_letter_score": float(candidate_scores[true_index]),
                "top_competitor": letters[int(order[1])],
                "top_competitor_score": float(candidate_scores[int(order[1])]),
            })
    return rows


def _synthetic_robustness(template: np.ndarray) -> list[dict]:
    # Move the binary template into a mid-range so affine intensity changes
    # are not clipped; this isolates NCC's theoretical brightness/contrast invariance.
    base = template.astype(np.float64) * 0.55 + 40.0
    rng = np.random.default_rng(20261224)
    variants = [
        ("Exact", base.copy()),
        ("Brightness +35", np.clip(base + 35.0, 0, 255)),
        ("Contrast ×1.35", np.clip((base - base.mean()) * 1.35 + base.mean(), 0, 255)),
        ("Gaussian noise σ=8", np.clip(base + rng.normal(0, 8, base.shape), 0, 255)),
        ("Gaussian blur 3×3", cv2.GaussianBlur(base.astype(np.uint8), (3, 3), 0).astype(np.float64)),
    ]
    rows = []
    for name, variant in variants:
        rows.append({
            "condition": name,
            "ncc": ncc_score(base, variant),
            "ssd_mse": _ssd_mse(base, variant),
        })
    return rows


def _make_sliding_demo(template: np.ndarray) -> dict:
    rng = np.random.default_rng(20261225)
    search = rng.normal(125.0, 22.0, size=(100, 112)).clip(0, 255).astype(np.uint8)
    # Paste a contrast/brightness-transformed copy at a known location.
    y, x = 37, 54
    patch = np.clip(template.astype(np.float64) * 0.88 + 24.0, 0, 255).astype(np.uint8)
    h, w = patch.shape
    search[y:y + h, x:x + w] = patch
    score_map = ncc_map(search, template, block_rows=8)
    cv_score_map = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    score_map_abs_diff = np.abs(score_map - cv_score_map)
    best_xy, best_score = best_match(search, template, block_rows=8)
    return {
        "search": search,
        "template": template,
        "score_map": score_map,
        "cv_score_map": cv_score_map,
        "score_map_mae_vs_opencv": float(np.mean(score_map_abs_diff)),
        "score_map_max_abs_diff_vs_opencv": float(np.max(score_map_abs_diff)),
        "expected_xy": (x, y),
        "best_xy": best_xy,
        "best_score": best_score,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation() -> dict:
    METRICS_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)

    archive = np.load(T3_ROOT / "templates" / "letter_templates.npz", allow_pickle=False)
    bank = archive["images"]
    letters = archive["letters"].tolist()
    font_names = archive["font_names"].tolist()
    if bank.shape != (4, 26, 32, 32):
        raise ValueError(f"Unexpected template bank shape: {bank.shape}")

    cross_font_rows = _cross_font_template_validation(bank, letters, font_names)
    cross_font_accuracy = sum(row["correct"] for row in cross_font_rows) / len(cross_font_rows)
    confusable_letters = {"O", "Q", "D", "I", "L"}
    confusable_rows = [row for row in cross_font_rows if row["ground_truth"] in confusable_letters]

    summary_rows: list[dict] = []
    cell_rows: list[dict] = []
    all_confusion = np.zeros((26, 26), dtype=np.int64)
    score_abs_differences: list[float] = []
    total_cells = 0
    total_correct = 0
    total_agreement = 0
    representative = None
    representative_error = None

    for dataset in DATASETS:
        fixture_dir = T3_ROOT / "fixtures" / dataset
        cells = np.load(fixture_dir / "cells.npz", allow_pickle=False)["cell_images"]
        ground_truth = _read_ground_truth(fixture_dir / "ground_truth.txt")
        if len(ground_truth) != cells.shape[0] * cells.shape[1]:
            raise ValueError(f"Ground-truth length mismatch for {dataset}")
        split = "development" if dataset in {"computer_vision", "nature", "card_games"} else "holdout"
        correct = 0
        agreement = 0
        processed = 0
        skipped = 0
        dataset_score_diffs: list[float] = []

        for flat_index, cell in enumerate(cells.reshape(-1, *cells.shape[-2:])):
            row, col = divmod(flat_index, cells.shape[1])
            true_letter = ground_truth[flat_index]
            foreground = isolate_letter(np.ascontiguousarray(cell), threshold="otsu")
            if foreground is None:
                skipped += 1
                cell_rows.append({
                    "dataset": dataset, "split": split, "row": row, "col": col,
                    "ground_truth": true_letter, "scratch_top1": "?", "opencv_top1": "?",
                    "scratch_score": "", "opencv_score": "", "top1_agreement": False,
                    "correct": False, "status": "no_foreground",
                })
                continue

            glyph = normalize_glyph(np.ascontiguousarray(foreground))
            scratch_scores, cv_scores = _template_scores(glyph, bank)
            diff = np.abs(scratch_scores - cv_scores)
            dataset_score_diffs.extend(diff.ravel().tolist())
            score_abs_differences.extend(diff.ravel().tolist())

            scratch_rank = _rank_letters(scratch_scores)
            cv_rank = _rank_letters(cv_scores)
            scratch_letter = letters[scratch_rank[0][0]]
            cv_letter = letters[cv_rank[0][0]]
            same = scratch_letter == cv_letter
            is_correct = scratch_letter == true_letter
            agreement += int(same)
            correct += int(is_correct)
            processed += 1
            total_cells += 1
            total_correct += int(is_correct)
            total_agreement += int(same)
            all_confusion[letters.index(true_letter), letters.index(scratch_letter)] += 1

            cell_rows.append({
                "dataset": dataset, "split": split, "row": row, "col": col,
                "ground_truth": true_letter, "scratch_top1": scratch_letter,
                "opencv_top1": cv_letter, "scratch_score": scratch_rank[0][1],
                "opencv_score": cv_rank[0][1], "top1_agreement": same,
                "correct": is_correct, "status": "evaluated",
            })

            if representative is None and dataset == "computer_vision" and true_letter == "E":
                representative = (cell.copy(), glyph.copy(), scratch_scores.copy(), cv_scores.copy(),
                                  true_letter, scratch_rank, cv_rank)
            if not is_correct and representative_error is None:
                representative_error = (cell.copy(), glyph.copy(), scratch_scores.copy(), cv_scores.copy(),
                                        true_letter, scratch_rank, cv_rank, dataset, row, col)

        summary_rows.append({
            "dataset": dataset,
            "split": split,
            "cells_total": int(cells.shape[0] * cells.shape[1]),
            "cells_evaluated": processed,
            "cells_without_foreground": skipped,
            "scratch_accuracy": correct / processed if processed else 0.0,
            "scratch_vs_opencv_top1_agreement": agreement / processed if processed else 0.0,
            "ncc_score_mae_vs_opencv": float(np.mean(dataset_score_diffs)) if dataset_score_diffs else None,
            "ncc_score_max_abs_diff_vs_opencv": float(np.max(dataset_score_diffs)) if dataset_score_diffs else None,
        })

    # Representative real-cell score matrix: 4 fonts × 26 letters.
    if representative is not None:
        cell, glyph, scratch_scores, cv_scores, true_letter, scratch_rank, cv_rank = representative
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
        axes[0].imshow(cell, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title(f"Original T3 cell (GT={true_letter})")
        axes[0].axis("off")
        axes[1].imshow(glyph, cmap="gray", vmin=0, vmax=255)
        axes[1].set_title("T3 Otsu + normalized 32×32 glyph")
        axes[1].axis("off")
        image = axes[2].imshow(scratch_scores, cmap="viridis", aspect="auto", vmin=-1, vmax=1)
        axes[2].set_xticks(range(26), letters)
        axes[2].set_yticks(range(4), font_names)
        axes[2].set_title(f"NumPy NCC scores | Top-1={letters[scratch_rank[0][0]]}")
        fig.colorbar(image, ax=axes[2], label="NCC score")
        fig.savefig(FIGURES_ROOT / "t6_3_real_cell_ncc_score_map.png", dpi=180)
        plt.close(fig)

    # Show a real recognition error if one exists, without hiding it.
    if representative_error is not None:
        cell, glyph, scratch_scores, cv_scores, true_letter, scratch_rank, cv_rank, ds, row, col = representative_error
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
        axes[0].imshow(cell, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title(f"Original cell: {ds} [{row},{col}] | GT={true_letter}")
        axes[0].axis("off")
        axes[1].imshow(glyph, cmap="gray", vmin=0, vmax=255)
        axes[1].set_title("Normalized glyph")
        axes[1].axis("off")
        axes[2].bar(range(3), [score for _, score in scratch_rank[:3]])
        axes[2].set_xticks(range(3), [letters[index] for index, _ in scratch_rank[:3]])
        axes[2].set_ylim(-1, 1)
        axes[2].set_title(f"Top-3: {letters[scratch_rank[0][0]]} / GT={true_letter}")
        axes[2].set_ylabel("NCC score")
        fig.savefig(FIGURES_ROOT / "t6_3_real_recognition_error_example.png", dpi=180)
        plt.close(fig)

    # Confusion matrix is based on the manually supplied T3 ground truth.
    fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
    image = ax.imshow(all_confusion, cmap="Blues")
    ax.set_xticks(range(26), letters)
    ax.set_yticks(range(26), letters)
    ax.set_xlabel("Predicted letter")
    ax.set_ylabel("Ground-truth letter")
    ax.set_title("T6.3 NumPy NCC – T3 real-cell confusion matrix")
    fig.colorbar(image, ax=ax, label="Cell count")
    fig.savefig(FIGURES_ROOT / "t6_3_real_confusion_matrix.png", dpi=180)
    plt.close(fig)

    # Robustness experiments: NCC should remain high under positive affine
    # intensity transforms; raw SSD/MSE should increase with brightness shift.
    robustness = _synthetic_robustness(bank[0, letters.index("E")])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    labels = [row["condition"] for row in robustness]
    axes[0].bar(range(len(labels)), [row["ncc"] for row in robustness])
    axes[0].set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    axes[0].set_ylim(0.95, 1.005)
    axes[0].set_ylabel("NCC score")
    axes[0].set_title("Zero-mean NCC")
    axes[1].bar(range(len(labels)), [row["ssd_mse"] for row in robustness])
    axes[1].set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    axes[1].set_ylabel("Mean squared pixel difference")
    axes[1].set_title("SSD / MSE (lower is better)")
    fig.savefig(FIGURES_ROOT / "t6_3_ncc_vs_ssd_robustness.png", dpi=180)
    plt.close(fig)

    # Controlled leave-one-font-out check for the specified similar-letter pairs.
    pair_labels = [f"{row['ground_truth']} ({row['source_font'].split()[0]})" for row in confusable_rows]
    same_scores = [row["same_letter_score"] for row in confusable_rows]
    competitor_scores = [row["top_competitor_score"] for row in confusable_rows]
    positions = np.arange(len(confusable_rows))
    fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    ax.bar(positions - 0.18, same_scores, width=0.36, label="Same-letter score")
    ax.bar(positions + 0.18, competitor_scores, width=0.36, label="Best competing-letter score")
    ax.set_xticks(positions, pair_labels, rotation=65, ha="right")
    ax.set_ylim(-1, 1.05)
    ax.set_ylabel("NCC score")
    ax.set_title("Leave-one-font-out NCC: O/Q/D and I/L")
    ax.legend()
    fig.savefig(FIGURES_ROOT / "t6_3_confusable_letter_pairs.png", dpi=180)
    plt.close(fig)

    # Sliding-window demonstration on a synthetic search image with known location.
    demo = _make_sliding_demo(bank[0, letters.index("E")])
    x, y = demo["best_xy"]
    h, w = demo["template"].shape
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    axes[0].imshow(demo["search"], cmap="gray", vmin=0, vmax=255)
    axes[0].add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="red", linewidth=2))
    axes[0].set_title("Search image + best-match box")
    axes[0].axis("off")
    axes[1].imshow(demo["template"], cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Template")
    axes[1].axis("off")
    heat = axes[2].imshow(demo["score_map"], cmap="magma", vmin=-1, vmax=1)
    axes[2].scatter([x], [y], c="cyan", marker="x", s=80)
    axes[2].set_title(f"Vectorized NCC map | score={demo['best_score']:.5f}")
    fig.colorbar(heat, ax=axes[2], label="NCC score")
    fig.savefig(FIGURES_ROOT / "t6_3_sliding_window_ncc_demo.png", dpi=180)
    plt.close(fig)

    # OpenCV parity for every real cell/template score has already been
    # collected. Benchmark only matching, excluding image preprocessing.
    sample_cell = np.load(T3_ROOT / "fixtures" / "computer_vision" / "cells.npz")["cell_images"][0, 0]
    sample_fg = isolate_letter(np.ascontiguousarray(sample_cell), threshold="otsu")
    sample_glyph = normalize_glyph(np.ascontiguousarray(sample_fg))

    def scratch_classification():
        for font_index in range(bank.shape[0]):
            for letter_index in range(bank.shape[1]):
                ncc_score(sample_glyph, bank[font_index, letter_index])

    def opencv_classification():
        for font_index in range(bank.shape[0]):
            for letter_index in range(bank.shape[1]):
                cv2.matchTemplate(sample_glyph, bank[font_index, letter_index], cv2.TM_CCOEFF_NORMED)

    benchmark = {
        "scope": "104 same-size 32x32 glyph/template comparisons; preprocessing excluded",
        "numpy_scratch": _timed(scratch_classification),
        "opencv_reference": _timed(opencv_classification),
    }
    benchmark["opencv_over_numpy_median_speed_ratio"] = (
        benchmark["numpy_scratch"]["median_ms"] / benchmark["opencv_reference"]["median_ms"]
        if benchmark["opencv_reference"]["median_ms"] else None
    )

    _write_csv(METRICS_ROOT / "t6_3_ncc_dataset_summary.csv", summary_rows)
    _write_csv(METRICS_ROOT / "t6_3_ncc_per_cell_results.csv", cell_rows)
    _write_csv(
        METRICS_ROOT / "t6_3_ncc_confusion_matrix.csv",
        [{"ground_truth": letters[i], **{letters[j]: int(all_confusion[i, j]) for j in range(26)}}
         for i in range(26)],
    )
    _write_csv(METRICS_ROOT / "t6_3_ncc_robustness.csv", robustness)
    _write_csv(METRICS_ROOT / "t6_3_ncc_cross_font_validation.csv", cross_font_rows)

    evaluated_rows = [row for row in cell_rows if row["status"] == "evaluated"]
    confusion_pairs = []
    for true_index, true_letter in enumerate(letters):
        for predicted_index, predicted_letter in enumerate(letters):
            count = int(all_confusion[true_index, predicted_index])
            if true_index != predicted_index and count:
                confusion_pairs.append({
                    "ground_truth": true_letter,
                    "predicted": predicted_letter,
                    "count": count,
                })
    confusion_pairs.sort(key=lambda item: (-item["count"], item["ground_truth"], item["predicted"]))

    metrics = {
        "stage": "T6.3 – Normalized Cross-Correlation",
        "algorithm": "Zero-mean Normalized Cross-Correlation (TM_CCOEFF_NORMED equivalent for non-degenerate inputs)",
        "scratch_module": "src/T6/template_matching.py",
        "scratch_dependencies": ["NumPy"],
        "opencv_usage": "External reference only in this experiment script; not imported by the Scratch module.",
        "real_project_preprocessing": PREPROCESSING,
        "template_bank_shape": list(bank.shape),
        "template_fonts": font_names,
        "datasets": summary_rows,
        "overall": {
            "cells_total": int(sum(row["cells_total"] for row in summary_rows)),
            "cells_evaluated": total_cells,
            "cells_correct": total_correct,
            "recognition_accuracy": total_correct / total_cells if total_cells else None,
            "scratch_vs_opencv_top1_agreement": total_agreement / total_cells if total_cells else None,
            "score_comparisons": len(score_abs_differences),
            "ncc_score_mae_vs_opencv": float(np.mean(score_abs_differences)) if score_abs_differences else None,
            "ncc_score_max_abs_difference_vs_opencv": float(np.max(score_abs_differences)) if score_abs_differences else None,
            "acceptance": NCC_ACCEPTANCE,
            "opencv_score_comparison_pass": bool(
                score_abs_differences
                and float(np.max(score_abs_differences)) <= NCC_ACCEPTANCE["opencv_max_abs_score_difference"]
            ),
            "top1_agreement_pass": bool(total_cells and total_agreement == total_cells),
        },
        "robustness_experiments": robustness,
        "cross_font_validation": {
            "method": "Leave one source font out; compare each source glyph against templates from the other three fonts.",
            "queries": len(cross_font_rows),
            "top1_accuracy": cross_font_accuracy,
            "confusable_letters": ["O", "Q", "D", "I", "L"],
            "confusable_pair_results": confusable_rows,
        },
        "sliding_window_demo": {
            "expected_xy": list(demo["expected_xy"]),
            "best_xy": list(demo["best_xy"]),
            "best_score": demo["best_score"],
            "location_exact": demo["expected_xy"] == demo["best_xy"],
            "score_map_mae_vs_opencv": demo["score_map_mae_vs_opencv"],
            "score_map_max_abs_diff_vs_opencv": demo["score_map_max_abs_diff_vs_opencv"],
            "score_map_comparison_pass": bool(
                demo["score_map_max_abs_diff_vs_opencv"] <= NCC_ACCEPTANCE["opencv_max_abs_score_difference"]
                and demo["score_map_mae_vs_opencv"] <= NCC_ACCEPTANCE["opencv_score_map_mae"]
            ),
        },
        "most_common_confusions": confusion_pairs[:15],
        "benchmark": benchmark,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "platform": platform.platform(),
        },
        "notes": [
            "Development datasets: computer_vision, nature, card_games.",
            "Holdout datasets: board_games, music; evaluated separately and not used for tuning.",
            "Ground truth comes from the repository's manually transcribed T3 fixture files.",
            "NCC Scratch module performs matching only; existing T3 Otsu isolation and glyph normalization are external input preparation.",
            "Constant-template and constant-patch scores are set to zero by Scratch policy because correlation is mathematically undefined; OpenCV constant-template special handling is not used for strict parity claims.",
            "Recognition accuracy is not the same as Scratch-vs-OpenCV agreement; both are reported separately.",
        ],
    }
    (METRICS_ROOT / "t6_3_ncc_evaluation.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return metrics


def main() -> None:
    metrics = run_evaluation()
    print(json.dumps(metrics["overall"], indent=2))
    print("Sliding-window demo:", metrics["sliding_window_demo"])
    print("Benchmark:", json.dumps(metrics["benchmark"], indent=2))
    print("Saved outputs under outputs/T6/metrics and outputs/T6/figures")


if __name__ == "__main__":
    main()
