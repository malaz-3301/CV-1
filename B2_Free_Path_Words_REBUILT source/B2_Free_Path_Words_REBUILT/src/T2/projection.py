import numpy as np


def smooth_projection(profile, window_size=7):
    if window_size < 1:
        raise ValueError("window_size must be positive.")
    return np.convolve(np.asarray(profile, dtype=np.float32),
                       np.ones(window_size, dtype=np.float32) / window_size, mode="same")


def intervals(mask):
    edges = np.diff(np.pad(np.asarray(mask, dtype=np.int8), (1, 1)))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def fill_small_gaps(mask, max_gap=8):
    result = np.asarray(mask, dtype=bool).copy()
    for start, end in intervals(~result):
        if start > 0 and end < len(result) and end - start <= max_gap:
            result[start:end] = True
    return result


def extract_projection_bands(profile, threshold_ratio=0.18, smoothing_window=7,
                             max_gap=8, min_band_width=8):
    if len(profile) == 0:
        raise ValueError("Projection profile is empty.")
    smoothed = smooth_projection(profile, min(smoothing_window, len(profile)))
    peak = float(np.max(smoothed))
    mask = fill_small_gaps(smoothed >= threshold_ratio * peak if peak > 0
                           else np.zeros_like(smoothed, dtype=bool), max_gap)
    bands = [(int(start), int(end)) for start, end in intervals(mask)
             if end - start >= min_band_width]
    return smoothed, mask, bands


def analyze_spacing(centers, max_cv=0.12, max_deviation=0.25):
    distances = np.diff(np.asarray(centers, dtype=np.float64))
    result = dict(valid=False, mean_spacing=None, std_spacing=None, cv=None,
                  max_deviation=None, distances=distances)
    if not len(distances) or not np.isfinite(distances).all() or np.any(distances <= 0):
        return result
    mean, std = float(distances.mean()), float(distances.std())
    cv = std / mean
    deviation = float(np.max(np.abs(distances - mean)) / mean)
    return dict(valid=cv <= max_cv and deviation <= max_deviation, mean_spacing=mean,
                std_spacing=std, cv=cv, max_deviation=deviation, distances=distances)


def validate_grid_structure(row_centers, column_centers, min_cells=8, max_cells=16,
                            max_cv=0.12, max_deviation=0.25):
    rows, columns = len(row_centers), len(column_centers)
    row_spacing = analyze_spacing(row_centers, max_cv, max_deviation)
    column_spacing = analyze_spacing(column_centers, max_cv, max_deviation)
    rows_valid, columns_valid = min_cells <= rows <= max_cells, min_cells <= columns <= max_cells
    return dict(valid=rows_valid and columns_valid and row_spacing["valid"] and column_spacing["valid"],
                rows=rows, columns=columns, rows_valid=rows_valid, columns_valid=columns_valid,
                row_spacing=row_spacing, column_spacing=column_spacing)


def projection_centers(ink):
    def centers(profile):
        length = len(profile)
        _, _, bands = extract_projection_bands(
            profile, threshold_ratio=0.18, smoothing_window=max(3, round(length * 0.013)),
            max_gap=max(3, round(length * 0.016)), min_band_width=max(4, round(length * 0.012)))
        return np.array([(start + end - 1) / 2 for start, end in bands], dtype=np.float32)

    return centers(ink.sum(axis=1)), centers(ink.sum(axis=0))
