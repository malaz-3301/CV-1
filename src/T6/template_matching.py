"""NumPy-only Zero-mean Normalized Cross-Correlation (ZNCC).

This module intentionally has no OpenCV, SciPy, or scikit-image dependency.
OpenCV comparisons and image preprocessing belong in experiments/T6, not here.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _as_float_image(array: np.ndarray, name: str) -> np.ndarray:
    """Validate a non-empty 2-D grayscale image and convert it to float64."""
    value = np.asarray(array)
    if value.ndim != 2:
        raise ValueError(f"{name} must be a 2-D grayscale array")
    if value.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.issubdtype(value.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    result = value.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def ncc_score(image_a: np.ndarray, image_b: np.ndarray, *, eps: float = 1e-12) -> float:
    """Return zero-mean NCC for two same-shaped grayscale arrays.

    Degenerate policy: if either input has effectively zero variance, return 0.0.
    This is an explicit, conservative policy because correlation is undefined
    when the denominator is zero. OpenCV TM_CCOEFF_NORMED has a special-case
    behavior for a constant template (often returning 1.0), so degenerate cases
    are intentionally excluded from strict OpenCV equivalence checks.
    """
    if eps < 0:
        raise ValueError("eps must be non-negative")
    a = _as_float_image(image_a, "image_a")
    b = _as_float_image(image_b, "image_b")
    if a.shape != b.shape:
        raise ValueError("image_a and image_b must have identical shapes")

    ac = a - np.mean(a, dtype=np.float64)
    bc = b - np.mean(b, dtype=np.float64)
    a_ss = float(np.sum(ac * ac, dtype=np.float64))
    b_ss = float(np.sum(bc * bc, dtype=np.float64))
    if a_ss <= eps or b_ss <= eps:
        return 0.0

    numerator = float(np.sum(ac * bc, dtype=np.float64))
    score = numerator / np.sqrt(a_ss * b_ss)
    return float(np.clip(score, -1.0, 1.0))


def ncc_map(
    image: np.ndarray,
    template: np.ndarray,
    *,
    block_rows: int = 16,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute a sliding-window zero-mean NCC score map using NumPy only.

    The output shape is (H-h+1, W-w+1). The computation is vectorized over
    all pixels in each row block; there are no Python loops over pixels.
    `block_rows` bounds temporary memory use for large search images.

    Degenerate policy: a constant template returns an all-zero score map;
    constant image patches receive score 0.0.
    """
    if block_rows < 1:
        raise ValueError("block_rows must be at least 1")
    if eps < 0:
        raise ValueError("eps must be non-negative")

    src = _as_float_image(image, "image")
    tpl = _as_float_image(template, "template")
    image_h, image_w = src.shape
    template_h, template_w = tpl.shape
    if template_h > image_h or template_w > image_w:
        raise ValueError("template must not be larger than image")

    template_centered = tpl - np.mean(tpl, dtype=np.float64)
    template_ss = float(np.sum(template_centered * template_centered, dtype=np.float64))
    out_h = image_h - template_h + 1
    out_w = image_w - template_w + 1
    result = np.zeros((out_h, out_w), dtype=np.float64)
    if template_ss <= eps:
        return result

    n = float(template_h * template_w)
    for row_start in range(0, out_h, block_rows):
        row_end = min(row_start + block_rows, out_h)
        # Include the rows needed to form all windows in this output block.
        source_block = src[row_start:row_end + template_h - 1, :]
        windows = sliding_window_view(source_block, (template_h, template_w))

        patch_sums = np.sum(windows, axis=(-2, -1), dtype=np.float64)
        patch_sq_sums = np.einsum("...ij,...ij->...", windows, windows, optimize=True)
        patch_ss = patch_sq_sums - (patch_sums * patch_sums / n)
        # Round-off can make a mathematically zero variance slightly negative.
        np.maximum(patch_ss, 0.0, out=patch_ss)

        numerator = np.einsum(
            "...ij,ij->...", windows, template_centered, optimize=True
        )
        denominator = np.sqrt(template_ss * patch_ss)
        valid = denominator > eps
        block_scores = np.zeros_like(denominator, dtype=np.float64)
        np.divide(numerator, denominator, out=block_scores, where=valid)
        np.clip(block_scores, -1.0, 1.0, out=block_scores)
        result[row_start:row_end] = block_scores

    return result


def best_match(
    image: np.ndarray,
    template: np.ndarray,
    *,
    block_rows: int = 16,
    eps: float = 1e-12,
) -> tuple[tuple[int, int], float]:
    """Return ((x, y), score) for the highest-scoring template location."""
    scores = ncc_map(image, template, block_rows=block_rows, eps=eps)
    flat_index = int(np.argmax(scores))
    y, x = np.unravel_index(flat_index, scores.shape)
    return (int(x), int(y)), float(scores[y, x])
