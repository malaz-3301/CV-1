from dataclasses import dataclass
from time import perf_counter

import numpy as np

from src.T3.orientation import candidate_grid, detect_orientation
from src.T3.t2_bridge import CELL_SIZE, _pixel_edges, extract_grid, grid_dimensions
from .settings import (ILLUMINATION_BACKGROUND_KERNEL, ILLUMINATION_EPSILON,
                       ILLUMINATION_TARGET_BRIGHTNESS, MAX_STABLE_MOTION, MIN_BLUR_SCORE,
                       OCCLUSION_MIN_CELL_VISIBILITY, OCCLUSION_UNKNOWN_CHARACTER)


def protect_occluded_cells(matrix, cell_visibility):
    matrix, visibility = np.asarray(matrix), np.asarray(cell_visibility)
    if matrix.ndim != 2 or matrix.shape != visibility.shape:
        raise ValueError("Matrix and visibility shapes must match")
    if not np.isfinite(visibility).all() or np.any((visibility < 0) | (visibility > 1)):
        raise ValueError("Invalid cell visibility")
    protected = matrix.astype("<U1").copy()
    protected[visibility < OCCLUSION_MIN_CELL_VISIBILITY] = OCCLUSION_UNKNOWN_CHARACTER
    return protected


def validate_illumination_image(gray):
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or not gray.size or gray.dtype != np.uint8:
        raise ValueError("Expected a non-empty grayscale uint8 image")


def estimate_illumination_background(gray):
    import cv2

    validate_illumination_image(gray)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ILLUMINATION_BACKGROUND_KERNEL,) * 2)
    return cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel), (21, 21), 0)


def normalize_illumination(gray):
    background = estimate_illumination_background(gray)
    normalized = gray.astype(np.float32) / np.maximum(background.astype(np.float32), ILLUMINATION_EPSILON)
    return np.clip(normalized * ILLUMINATION_TARGET_BRIGHTNESS, 0, 255).astype(np.uint8)


def enhance_local_contrast(gray):
    import cv2

    validate_illumination_image(gray)
    return cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(gray)


def validate_t3_dynamic_geometry(geometry):
    if geometry is None:
        raise ValueError("Geometry is missing")
    rows, cols, width, height = grid_dimensions(geometry)
    if not 8 <= rows == cols <= 16:
        raise ValueError("Expected a square grid between 8 and 16")
    H = np.asarray(geometry["homography_matrix"], dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise ValueError("Invalid homography")
    _pixel_edges(geometry["row_boundaries"], rows, height, "row")
    _pixel_edges(geometry["column_boundaries"], cols, width, "column")
    return rows, cols, width, height, H


def prepare_dynamic_t3_grid(frame, geometry, normalize_lighting=False):
    validate_t3_dynamic_geometry(geometry)
    preprocess = (lambda gray: enhance_local_contrast(normalize_illumination(gray))) if normalize_lighting else None
    return extract_grid(frame, geometry, preprocess=preprocess)


class T4OrientationAdapter:
    def __init__(self, reader):
        self.reader = reader
        self.reset()

    def reset(self):
        self.invalidate()
        self.detection_count = self.successful_detections = 0
        self.last_detection_ms = None

    def invalidate(self):
        self.correction_degrees = self.grid_shape = self.last_result = None

    def is_resolved(self):
        return self.correction_degrees is not None

    def get_correction(self):
        return self.correction_degrees

    def resolve(self, grid, words, force=False, cancelled=None):
        shape = (grid.rows, grid.cols)
        if self.grid_shape == shape and self.is_resolved() and not force:
            return self.last_result
        self.invalidate()
        started = perf_counter()
        result = detect_orientation(grid.cell_images, words, grid.neighbors, self.reader.read,
                                    cancelled=cancelled)
        self.last_detection_ms = (perf_counter() - started) * 1000
        self.detection_count += 1
        self.last_result = result
        if result.winner is not None:
            self.correction_degrees = result.winner.correction_degrees_ccw
            self.grid_shape = shape
            self.successful_detections += 1
        return result

    def correct_cell(self, cell):
        if not self.is_resolved():
            raise RuntimeError("Orientation has not been resolved")
        return np.ascontiguousarray(np.rot90(cell, self.correction_degrees // 90))


@dataclass
class T4RecognitionResult:
    matrix: np.ndarray
    scores: np.ndarray
    candidates: tuple
    rows: int
    cols: int
    correction_degrees: int
    recognized_cells: int
    unknown_cells: int
    recognition_ratio: float
    mean_score: float
    processing_ms: float


class T4CharacterRecognitionAdapter:
    def __init__(self, reader, orientation_adapter):
        self.reader = reader
        self.orientation_adapter = orientation_adapter
        self.recognition_count = 0

    def recognize(self, grid, candidates=None, cancelled=None):
        rows, cols = grid.rows, grid.cols
        correction = self.orientation_adapter.get_correction()
        if correction is None or self.orientation_adapter.grid_shape != (rows, cols):
            raise RuntimeError("Orientation must match the current grid")
        if grid.cell_images.shape != (rows, cols, CELL_SIZE, CELL_SIZE) or grid.cell_images.dtype != np.uint8:
            raise ValueError("Invalid character cells")
        started = perf_counter()
        if candidates is None:
            flat = grid.cell_images.reshape(-1, CELL_SIZE, CELL_SIZE)
            rotated = np.rot90(flat, correction // 90, axes=(1, 2))
            ranked = (self.reader.read_many(rotated, cancelled) if hasattr(self.reader, "read_many")
                      else tuple(self.reader.read(np.ascontiguousarray(cell)) for cell in rotated))
            candidates = candidate_grid(ranked, rows, cols)
        matrix = np.array([[ranked[0].letter if ranked else "?" for ranked in row]
                           for row in candidates], dtype="<U1")
        scores = np.array([[ranked[0].score if ranked else 0. for ranked in row]
                           for row in candidates], dtype=np.float32)
        known = matrix != "?"
        count = int(known.sum())
        self.recognition_count += 1
        return T4RecognitionResult(matrix, scores, candidates, rows, cols, correction,
                                   count, matrix.size - count, count / matrix.size,
                                   float(scores[known].mean()) if count else 0.,
                                   (perf_counter() - started) * 1000)


def evaluate_recognition_gate(tracking, geometry):
    if tracking is None:
        return False, "Missing Tracking Result"
    for key, reason in (("initialized", "Tracker Not Initialized"), ("tracking_good", "Tracking Failure"),
                        ("geometry_valid", "Invalid Tracking Geometry")):
        if not tracking.get(key, False):
            return False, reason
    if geometry is None:
        return False, "Missing Geometry"
    try:
        validate_t3_dynamic_geometry(geometry)
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError):
        return False, "Invalid Recognition Geometry"
    blur, motion = tracking.get("blur_score"), tracking.get("motion_score")
    if blur is None or not np.isfinite(blur):
        return False, "Invalid Blur Score"
    if motion is None or not np.isfinite(motion):
        return False, "Invalid Motion Score"
    if blur < MIN_BLUR_SCORE:
        return False, "Motion Blur Detected"
    if motion > MAX_STABLE_MOTION:
        return False, "Excessive Motion"
    if not tracking.get("stable"):
        return False, "Unstable Frame"
    return True, "Recognition Allowed"


def h_calculate_cell_visibility(occlusion_mask, geometry):
    rows, cols, width, height, _ = validate_t3_dynamic_geometry(geometry)
    mask = np.asarray(occlusion_mask)
    if mask.shape != (height, width):
        raise ValueError("Expected rectified-grid occlusion mask")
    y = _pixel_edges(geometry["row_boundaries"], rows, height, "row")
    x = _pixel_edges(geometry["column_boundaries"], cols, width, "column")
    visible = mask[y[0]:y[-1], x[0]:x[-1]] == 0
    row_counts = np.add.reduceat(visible, y[:-1] - y[0], axis=0, dtype=np.int32)
    counts = np.add.reduceat(row_counts, x[:-1] - x[0], axis=1, dtype=np.int32)
    return (counts / (np.diff(y)[:, None] * np.diff(x)[None, :])).astype(np.float32)
