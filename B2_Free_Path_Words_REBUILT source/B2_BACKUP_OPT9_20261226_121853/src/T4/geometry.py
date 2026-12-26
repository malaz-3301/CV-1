import cv2
import numpy as np

from .settings import (GEOMETRY_EPSILON, GEOMETRY_FRAME_HEIGHT, GEOMETRY_FRAME_WIDTH,
                       MAX_GRID_DIMENSION, MIN_GRID_DIMENSION)


def validate_geometry_corners(corners):
    corners = np.asarray(corners, dtype=np.float32)
    if corners.shape not in ((4, 2), (4, 1, 2)):
        raise ValueError("Four grid corners are required")
    corners = corners.reshape(4, 2)
    if not np.isfinite(corners).all() or not cv2.isContourConvex(corners):
        raise ValueError("Invalid convex quadrilateral")
    if cv2.contourArea(corners) <= GEOMETRY_EPSILON:
        raise ValueError("Degenerate grid geometry")
    return corners


def _edges(corners):
    return dict(zip(("top", "right", "bottom", "left"),
                    map(float, np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1))))


def calculate_edge_lengths(corners):
    return _edges(validate_geometry_corners(corners))


def _distortion(edges):
    horizontal = min(edges["top"], edges["bottom"]) / max(edges["top"], edges["bottom"])
    vertical = min(edges["left"], edges["right"]) / max(edges["left"], edges["right"])
    return dict(horizontal_ratio=horizontal, vertical_ratio=vertical,
                distortion_score=1 - min(horizontal, vertical))


def calculate_perspective_distortion(corners):
    return _distortion(calculate_edge_lengths(corners))


def _rotation(corners):
    dx, dy = corners[1] - corners[0]
    return float(np.degrees(np.arctan2(float(dy), float(dx))))


def calculate_rotation_angle(corners):
    return _rotation(validate_geometry_corners(corners))


def _projected_sizes(corners, grid_size):
    if not isinstance(grid_size, (int, np.integer)) or not MIN_GRID_DIMENSION <= grid_size <= MAX_GRID_DIMENSION:
        raise ValueError("Unsupported grid size")
    ideal = np.array([[0, 0], [grid_size, 0], [grid_size, grid_size], [0, grid_size]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(ideal, corners)
    if not np.isfinite(H).all():
        raise ValueError("Invalid projected grid")
    coordinates = np.arange(grid_size + 1, dtype=np.float32)
    grid = np.stack(np.meshgrid(coordinates, coordinates), axis=-1)
    projected = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), H).reshape(grid.shape)
    if not np.isfinite(projected).all():
        raise ValueError("Invalid projected grid")
    horizontal = np.linalg.norm(np.diff(projected, axis=1), axis=-1)
    vertical = np.linalg.norm(np.diff(projected, axis=0), axis=-1)
    edges = np.concatenate((horizontal.ravel(), vertical.ravel()))
    return dict(min_cell_size=float(edges.min()), max_cell_size=float(edges.max()),
                mean_cell_size=float(edges.mean()), mean_cell_width=float(horizontal.mean()),
                mean_cell_height=float(vertical.mean()), projected_points=projected)


def calculate_projected_cell_sizes(corners, grid_size):
    return _projected_sizes(validate_geometry_corners(corners), grid_size)


def measure_grid_geometry(corners, grid_size, frame_width=GEOMETRY_FRAME_WIDTH,
                          frame_height=GEOMETRY_FRAME_HEIGHT):
    corners = validate_geometry_corners(corners)
    if min(frame_width, frame_height) <= 0:
        raise ValueError("Invalid frame dimensions")
    edges = _edges(corners)
    perspective = _distortion(edges)
    frame_polygon = np.array([[0, 0], [frame_width, 0], [frame_width, frame_height],
                              [0, frame_height]], dtype=np.float32)
    visible, _ = cv2.intersectConvexConvex(corners, frame_polygon)
    sizes = _projected_sizes(corners, grid_size)
    return dict(grid_size=grid_size, grid_width=(edges["top"] + edges["bottom"]) / 2,
                grid_height=(edges["left"] + edges["right"]) / 2,
                grid_area=float(cv2.contourArea(corners)), visible_grid_area=float(visible),
                rotation_angle=_rotation(corners), perspective_distortion=perspective["distortion_score"],
                horizontal_ratio=perspective["horizontal_ratio"], vertical_ratio=perspective["vertical_ratio"],
                frame_coverage=float(visible / (frame_width * frame_height)), **sizes)
