"""NumPy-only connected components using flood fill / depth-first traversal.

Non-zero pixels are foreground; background has label 0. Components are
numbered in row-major discovery order. Label IDs need not match OpenCV IDs.
"""
from __future__ import annotations
import numpy as np


def connected_components(binary, *, connectivity=8):
    """Return (int32 label_map, component_stats).

    Each stats item has `label`, `area`, `bbox=(x,y,width,height)`,
    and `centroid=(x_mean,y_mean)`. Background is label 0 and is omitted
    from the stats list.
    """
    image = np.asarray(binary)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("binary image must be a non-empty 2-D array")
    if not (np.issubdtype(image.dtype, np.number) or image.dtype == np.bool_):
        raise TypeError("binary image must have a numeric or bool dtype")
    if np.issubdtype(image.dtype, np.floating) and not np.isfinite(image).all():
        raise ValueError("binary image must contain only finite values")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    foreground = image != 0
    height, width = foreground.shape
    labels = np.zeros((height, width), dtype=np.int32)
    if connectivity == 4:
        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        neighbors = (
            (-1, -1), (-1, 0), (-1, 1), (0, -1),
            (0, 1), (1, -1), (1, 0), (1, 1),
        )

    stats = []
    next_label = 0
    # Graph traversal is inherent to CCL; the allowed loops visit connected
    # foreground pixels and their neighbors, not image resampling coordinates.
    for seed_y in range(height):
        for seed_x in range(width):
            if not foreground[seed_y, seed_x] or labels[seed_y, seed_x] != 0:
                continue
            next_label += 1
            labels[seed_y, seed_x] = next_label
            stack = [(seed_y, seed_x)]
            area = sum_x = sum_y = 0
            min_x = max_x = seed_x
            min_y = max_y = seed_y
            while stack:
                y, x = stack.pop()
                area += 1
                sum_x += x
                sum_y += y
                min_x, max_x = min(min_x, x), max(max_x, x)
                min_y, max_y = min(min_y, y), max(max_y, y)
                for dy, dx in neighbors:
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < height and 0 <= nx < width
                            and foreground[ny, nx] and labels[ny, nx] == 0):
                        labels[ny, nx] = next_label
                        stack.append((ny, nx))
            stats.append({
                "label": next_label,
                "area": int(area),
                "bbox": (int(min_x), int(min_y), int(max_x-min_x+1), int(max_y-min_y+1)),
                "centroid": (float(sum_x / area), float(sum_y / area)),
            })
    return labels, stats


def component_mask(labels, label):
    """Return a bool mask for a positive component label."""
    label_map = np.asarray(labels)
    if label_map.ndim != 2:
        raise ValueError("labels must be a 2-D array")
    if isinstance(label, (bool, np.bool_)) or not isinstance(label, (int, np.integer)) or label <= 0:
        raise ValueError("label must be a positive integer")
    return label_map == int(label)
