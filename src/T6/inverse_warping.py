"""NumPy-only inverse perspective warping with bilinear interpolation.

This module intentionally does not import or call OpenCV. OpenCV reference
comparisons belong in experiments/T6/evaluate_warping.py.

Coordinate convention:
    * Homographies map source (x, y) coordinates to destination (x, y).
    * output_size is (width, height), matching OpenCV's dsize convention.
    * Pixel centres are located at integer coordinates.

The implementation is vectorized over pixels. Optional row-block processing
uses a loop over image blocks (never a Python loop over individual pixels) to
limit temporary memory use on large images.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_EPS = 1e-12


def _validate_image(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError("image must be a 2-D grayscale or 3-D color array.")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError("image must have non-zero height and width.")
    if array.ndim == 3 and array.shape[2] < 1:
        raise ValueError("color image must contain at least one channel.")
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        raise TypeError("image must have a real numeric dtype.")
    if not np.isfinite(array).all():
        raise ValueError("image must contain only finite values.")
    return array


def _validate_homography(homography: Any) -> np.ndarray:
    matrix = np.asarray(homography, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("homography must be a finite 3x3 matrix.")
    scale = float(np.max(np.abs(matrix)))
    if scale <= _EPS:
        raise ValueError("homography must not be the zero matrix.")
    matrix = matrix / scale
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if singular_values[-1] <= singular_values[0] * 1e-14:
        raise ValueError("homography must be invertible and well-conditioned.")
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("homography must be invertible.") from exc
    if not np.isfinite(inverse).all():
        raise ValueError("inverse homography contains non-finite values.")
    return inverse


def _validate_output_size(output_size: Any) -> tuple[int, int]:
    if not isinstance(output_size, (tuple, list, np.ndarray)) or len(output_size) != 2:
        raise ValueError("output_size must be (width, height).")
    width, height = output_size
    if isinstance(width, (bool, np.bool_)) or isinstance(height, (bool, np.bool_)):
        raise ValueError("output dimensions must be positive integers.")
    if int(width) != width or int(height) != height or int(width) < 1 or int(height) < 1:
        raise ValueError("output dimensions must be positive integers.")
    return int(width), int(height)


def _validate_border_value(border_value: Any, image: np.ndarray) -> np.ndarray | float:
    value = np.asarray(border_value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError("border_value must be finite.")
    if image.ndim == 2:
        if value.ndim == 0:
            return float(value)
        if value.size == 1:
            return float(value.reshape(-1)[0])
        raise ValueError("grayscale border_value must be a scalar.")

    channels = image.shape[2]
    if value.ndim == 0:
        return np.full(channels, float(value), dtype=np.float64)
    value = value.reshape(-1)
    if value.size != channels:
        raise ValueError(f"color border_value must be scalar or contain {channels} values.")
    if not np.isfinite(value).all():
        raise ValueError("border_value must be finite.")
    return value


def _cast_output(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        limits = np.iinfo(dtype)
        values = np.rint(np.clip(values, limits.min, limits.max))
    return values.astype(dtype, copy=False)


def _warp_block(
    source: np.ndarray,
    inverse: np.ndarray,
    x_coordinates: np.ndarray,
    y_coordinates: np.ndarray,
    border: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp one vectorized row block and return pixels plus support masks."""
    source_height, source_width = source.shape[:2]
    xx, yy = np.meshgrid(x_coordinates, y_coordinates)

    denominator = inverse[2, 0] * xx + inverse[2, 1] * yy + inverse[2, 2]
    denominator_valid = np.isfinite(denominator) & (np.abs(denominator) > _EPS)
    safe_denominator = np.where(denominator_valid, denominator, 1.0)

    source_x = (inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]) / safe_denominator
    source_y = (inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]) / safe_denominator

    # Coordinates in (-1, width) x (-1, height) can receive a partial
    # contribution from in-bounds pixels and the constant border.
    support = (
        denominator_valid
        & np.isfinite(source_x)
        & np.isfinite(source_y)
        & (source_x > -1.0)
        & (source_x < float(source_width))
        & (source_y > -1.0)
        & (source_y < float(source_height))
    )

    safe_x = np.where(support, source_x, 0.0)
    safe_y = np.where(support, source_y, 0.0)
    x0 = np.floor(safe_x).astype(np.int64)
    y0 = np.floor(safe_y).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    dx = safe_x - x0
    dy = safe_y - y0

    x0_inside = (x0 >= 0) & (x0 < source_width)
    x1_inside = (x1 >= 0) & (x1 < source_width)
    y0_inside = (y0 >= 0) & (y0 < source_height)
    y1_inside = (y1 >= 0) & (y1 < source_height)

    # Clipped indices make advanced indexing safe. The masks below replace
    # out-of-image neighbours with the user-supplied constant border value.
    x0c = np.clip(x0, 0, source_width - 1)
    x1c = np.clip(x1, 0, source_width - 1)
    y0c = np.clip(y0, 0, source_height - 1)
    y1c = np.clip(y1, 0, source_height - 1)

    p00 = source[y0c, x0c].astype(np.float64, copy=False)
    p10 = source[y0c, x1c].astype(np.float64, copy=False)
    p01 = source[y1c, x0c].astype(np.float64, copy=False)
    p11 = source[y1c, x1c].astype(np.float64, copy=False)

    if source.ndim == 3:
        b = np.asarray(border, dtype=np.float64).reshape(1, 1, -1)
        m00 = (support & x0_inside & y0_inside)[..., None]
        m10 = (support & x1_inside & y0_inside)[..., None]
        m01 = (support & x0_inside & y1_inside)[..., None]
        m11 = (support & x1_inside & y1_inside)[..., None]
        p00 = np.where(m00, p00, b)
        p10 = np.where(m10, p10, b)
        p01 = np.where(m01, p01, b)
        p11 = np.where(m11, p11, b)
        w00 = ((1.0 - dx) * (1.0 - dy))[..., None]
        w10 = (dx * (1.0 - dy))[..., None]
        w01 = ((1.0 - dx) * dy)[..., None]
        w11 = (dx * dy)[..., None]
    else:
        p00 = np.where(support & x0_inside & y0_inside, p00, border)
        p10 = np.where(support & x1_inside & y0_inside, p10, border)
        p01 = np.where(support & x0_inside & y1_inside, p01, border)
        p11 = np.where(support & x1_inside & y1_inside, p11, border)
        w00 = (1.0 - dx) * (1.0 - dy)
        w10 = dx * (1.0 - dy)
        w01 = (1.0 - dx) * dy
        w11 = dx * dy

    warped = p00 * w00 + p10 * w10 + p01 * w01 + p11 * w11
    if source.ndim == 3:
        warped = np.where(support[..., None], warped, b)
    else:
        warped = np.where(support, warped, border)

    # Interior pixels have all four bilinear neighbours inside the source.
    # This mask is for diagnostic reporting only; the full image is never masked.
    interior = support & x0_inside & x1_inside & y0_inside & y1_inside
    return warped, support, interior


def warp_bilinear(
    image: Any,
    homography: Any,
    output_size: Any,
    *,
    border_value: Any = 0,
    block_rows: int | None = 128,
    return_masks: bool = False,
):
    """Apply source-to-destination homography using vectorized inverse warping.

    Args:
        image: Grayscale ``(H, W)`` or color ``(H, W, C)`` numeric image.
        homography: Finite, invertible 3x3 matrix mapping source -> destination.
        output_size: ``(width, height)`` destination dimensions.
        border_value: Constant value used for samples outside the source image.
            A scalar is accepted for all channels, or a per-channel vector.
        block_rows: Number of destination rows processed per vectorized block.
            Use ``None`` to process the whole destination in one block. The loop
            is over blocks, not individual pixels.
        return_masks: If True, also return support and fully-interior masks.

    Returns:
        Warped image with the same dtype and channel layout as the input.
        If ``return_masks`` is True, returns ``(warped, support_mask,
        interior_mask)``. ``support_mask`` includes partial constant-border
        interpolation; ``interior_mask`` requires all four samples in-bounds.

    Notes:
        OpenCV is deliberately not used here. The exact bilinear weights are
        calculated in float64; OpenCV's INTER_LINEAR may quantize interpolation
        weights, so small reference differences are expected.
    """
    source = _validate_image(image)
    inverse = _validate_homography(homography)
    width, height = _validate_output_size(output_size)
    border = _validate_border_value(border_value, source)

    if block_rows is not None:
        if isinstance(block_rows, (bool, np.bool_)) or int(block_rows) != block_rows or int(block_rows) < 1:
            raise ValueError("block_rows must be a positive integer or None.")
        block_rows = int(block_rows)
    else:
        block_rows = height

    if source.ndim == 2:
        output_float = np.empty((height, width), dtype=np.float64)
    else:
        output_float = np.empty((height, width, source.shape[2]), dtype=np.float64)
    support_mask = np.zeros((height, width), dtype=bool)
    interior_mask = np.zeros((height, width), dtype=bool)
    x_coordinates = np.arange(width, dtype=np.float64)

    for y_start in range(0, height, block_rows):
        y_stop = min(y_start + block_rows, height)
        y_coordinates = np.arange(y_start, y_stop, dtype=np.float64)
        block, support, interior = _warp_block(
            source, inverse, x_coordinates, y_coordinates, border
        )
        output_float[y_start:y_stop] = block
        support_mask[y_start:y_stop] = support
        interior_mask[y_start:y_stop] = interior

    output = _cast_output(output_float, source.dtype)
    if return_masks:
        return output, support_mask, interior_mask
    return output
