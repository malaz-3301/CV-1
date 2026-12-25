"""NumPy-only binary morphology for the optional T6 assignment.

Input: 2-D binary image; every non-zero value is foreground.
Output: bool array. This module deliberately does not import OpenCV.

Default border behavior matches OpenCV morphologyDefaultBorderValue:
erosion pads with True (neutral for AND/min); dilation pads with False
(neutral for OR/max). Anchor is (x, y), defaulting to floor-centre.
"""
from __future__ import annotations
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _validate_binary(binary):
    image = np.asarray(binary)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("binary image must be a non-empty 2-D array")
    if not (np.issubdtype(image.dtype, np.number) or image.dtype == np.bool_):
        raise TypeError("binary image must have a numeric or bool dtype")
    if np.issubdtype(image.dtype, np.floating) and not np.isfinite(image).all():
        raise ValueError("binary image must contain only finite values")
    return image != 0


def _validate_kernel(kernel):
    if kernel is None:
        return np.ones((3, 3), dtype=bool)
    se = np.asarray(kernel)
    if se.ndim != 2 or se.size == 0:
        raise ValueError("structuring element must be a non-empty 2-D array")
    if not (np.issubdtype(se.dtype, np.number) or se.dtype == np.bool_):
        raise TypeError("structuring element must be numeric or bool")
    if np.issubdtype(se.dtype, np.floating) and not np.isfinite(se).all():
        raise ValueError("structuring element must contain only finite values")
    se = se != 0
    if not se.any():
        raise ValueError("structuring element must contain at least one active element")
    return se


def _validate_iterations(iterations):
    if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, (int, np.integer)):
        raise TypeError("iterations must be a positive integer")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    return int(iterations)


def _validate_anchor(anchor, shape):
    kh, kw = shape
    if anchor is None:
        return kw // 2, kh // 2
    if len(anchor) != 2:
        raise ValueError("anchor must be (x, y)")
    ax, ay = anchor
    if int(ax) != ax or int(ay) != ay:
        raise ValueError("anchor coordinates must be integers")
    ax, ay = int(ax), int(ay)
    if not (0 <= ax < kw and 0 <= ay < kh):
        raise ValueError("anchor must lie inside the structuring element")
    return ax, ay


def _validate_border(border_value):
    if border_value is None:
        return None
    if border_value not in (0, 1, False, True):
        raise ValueError("border_value must be None, 0/False, or 1/True")
    return bool(border_value)


def _morph_once(image, kernel, operation, anchor, border_value):
    height, width = image.shape
    kh, kw = kernel.shape
    ax, ay = anchor
    if border_value is None:
        pad_value = operation == "erode"
    else:
        pad_value = border_value
    padded = np.pad(
        image,
        ((ay, kh - 1 - ay), (ax, kw - 1 - ax)),
        mode="constant",
        constant_values=pad_value,
    )
    windows = sliding_window_view(padded, (kh, kw))
    active = windows[..., kernel]
    if operation == "erode":
        return np.all(active, axis=-1)
    if operation == "dilate":
        return np.any(active, axis=-1)
    raise ValueError(f"unsupported operation: {operation}")


def erode(binary, kernel=None, *, iterations=1, anchor=None, border_value=None):
    """Erosion using vectorized sliding-window AND over active kernel entries."""
    image = _validate_binary(binary)
    se = _validate_kernel(kernel)
    count = _validate_iterations(iterations)
    point = _validate_anchor(anchor, se.shape)
    border = _validate_border(border_value)
    result = image
    for _ in range(count):
        result = _morph_once(result, se, "erode", point, border)
    return result


def dilate(binary, kernel=None, *, iterations=1, anchor=None, border_value=None):
    """Dilation using vectorized sliding-window OR over active kernel entries."""
    image = _validate_binary(binary)
    se = _validate_kernel(kernel)
    count = _validate_iterations(iterations)
    point = _validate_anchor(anchor, se.shape)
    border = _validate_border(border_value)
    result = image
    for _ in range(count):
        result = _morph_once(result, se, "dilate", point, border)
    return result


def opening(binary, kernel=None, *, iterations=1, anchor=None, border_value=None):
    """Opening: `iterations` erosions followed by the same number of dilations."""
    image = _validate_binary(binary)
    se = _validate_kernel(kernel)
    count = _validate_iterations(iterations)
    point = _validate_anchor(anchor, se.shape)
    border = _validate_border(border_value)
    result = image
    for _ in range(count):
        result = _morph_once(result, se, "erode", point, border)
    for _ in range(count):
        result = _morph_once(result, se, "dilate", point, border)
    return result


def closing(binary, kernel=None, *, iterations=1, anchor=None, border_value=None):
    """Closing: `iterations` dilations followed by the same number of erosions."""
    image = _validate_binary(binary)
    se = _validate_kernel(kernel)
    count = _validate_iterations(iterations)
    point = _validate_anchor(anchor, se.shape)
    border = _validate_border(border_value)
    result = image
    for _ in range(count):
        result = _morph_once(result, se, "dilate", point, border)
    for _ in range(count):
        result = _morph_once(result, se, "erode", point, border)
    return result
