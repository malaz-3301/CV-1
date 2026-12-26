import cv2
import numpy as np

from src.T1.live_loop import prepare_detection_frame
from src.T1.thresholding import adaptive_gaussian_threshold
from .geometry import (calculate_quad_dimensions, calculate_cell_boundaries, convex_quad,
                       order_corners, validate_t2_geometry)
from .projection import projection_centers, validate_grid_structure


MIN_SIDE_LENGTH_RATIO = 0.12
MIN_AREA_RATIO = 0.008
MAX_AREA_RATIO = 0.9
APPROX_EPSILON_RATIO = 0.02
CELL_INSET_RATIO = 0.15
MIN_CELL_INK_RATIO = 0.008
MAX_CELL_INK_RATIO = 0.45
MIN_OCCUPIED_CELLS_RATIO = 0.8
MIN_ROW_COVERAGE = 0.75
MIN_COLUMN_COVERAGE = 0.75


def find_geometric_candidates(image):
    height, width = image.shape[:2]
    area = height * width
    min_side = int(MIN_SIDE_LENGTH_RATIO * min(height, width))
    binary = adaptive_gaussian_threshold(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    contours, _ = cv2.findContours(cv2.bitwise_not(binary), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    counts = dict(raw_contours=len(contours), area_pass=0, four_corner_pass=0,
                  convex_pass=0, final_candidates=0)
    candidates = []
    for index, contour in enumerate(contours):
        contour_area = cv2.contourArea(contour)
        ratio = contour_area / area
        if not MIN_AREA_RATIO <= ratio <= MAX_AREA_RATIO:
            continue
        counts["area_pass"] += 1
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        polygon = cv2.approxPolyDP(contour, APPROX_EPSILON_RATIO * perimeter, True)
        if len(polygon) != 4:
            continue
        counts["four_corner_pass"] += 1
        if not cv2.isContourConvex(polygon):
            continue
        counts["convex_pass"] += 1
        corners = polygon.reshape(4, 2).astype(np.float32)
        sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        if sides.min() < min_side:
            continue
        counts["final_candidates"] += 1
        candidates.append(dict(contour_index=index, area=contour_area, area_ratio=ratio,
                               corners=corners, side_lengths=sides.tolist()))
    candidates.sort(key=lambda candidate: candidate["area"], reverse=True)
    return counts, candidates


def warp_binary(binary, corners, width, height):
    destination = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1],
                            [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), destination)
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("Invalid perspective transformation.")
    warped = cv2.warpPerspective(binary, matrix, (width, height), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return warped, matrix, destination


def grid_region(warped):
    height, width = warped.shape
    mx, my = int(width * 0.035), int(height * 0.035)
    region = warped[my:height - my, mx:width - mx]
    ink = (region < 128).astype(np.uint8)
    rows, columns = projection_centers(ink)
    return region, ink, rows, columns, mx, my


def cell_occupancy(ink, rows, columns):
    y = calculate_cell_boundaries(rows, ink.shape[0])
    x = calculate_cell_boundaries(columns, ink.shape[1])
    ratios = np.zeros((len(rows), len(columns)), dtype=np.float32)
    for r, (y1, y2) in enumerate(zip(y[:-1], y[1:])):
        for c, (x1, x2) in enumerate(zip(x[:-1], x[1:])):
            ix, iy = (x2 - x1) * CELL_INSET_RATIO, (y2 - y1) * CELL_INSET_RATIO
            patch = ink[int(np.ceil(y1 + iy)):int(np.floor(y2 - iy)),
                        int(np.ceil(x1 + ix)):int(np.floor(x2 - ix))]
            if patch.size:
                ratios[r, c] = np.count_nonzero(patch) / patch.size
    occupied = (ratios >= MIN_CELL_INK_RATIO) & (ratios <= MAX_CELL_INK_RATIO)
    row_coverage, column_coverage = occupied.mean(axis=1), occupied.mean(axis=0)
    ratio = float(occupied.mean())
    row_mean, col_mean = float(row_coverage.mean()), float(column_coverage.mean())
    row_min, col_min = float(row_coverage.min()), float(column_coverage.min())
    occupancy_valid = ratio >= MIN_OCCUPIED_CELLS_RATIO
    rows_valid = row_mean >= MIN_ROW_COVERAGE and row_min >= 0.50
    cols_valid = col_mean >= MIN_COLUMN_COVERAGE and col_min >= 0.50
    accepted = occupancy_valid and rows_valid and cols_valid
    return dict(cell_ink_ratios=ratios, occupied_cells=occupied, occupied_cells_ratio=ratio,
                row_coverage=row_coverage, column_coverage=column_coverage,
                mean_row_coverage=row_mean, mean_column_coverage=col_mean,
                minimum_row_coverage=row_min, minimum_column_coverage=col_min,
                occupancy_valid=occupancy_valid, rows_content_valid=rows_valid,
                columns_content_valid=cols_valid, accepted=accepted,
                reason="Grid content accepted" if accepted else "Insufficient grid content")


def validate_grid_content(candidate, binary_image):
    try:
        corners = order_corners(candidate["corners"])
        if not convex_quad(corners):
            return dict(accepted=False, reason="Invalid corners")
        width, height = calculate_quad_dimensions(corners)
        if min(width, height) < 100:
            return dict(accepted=False, reason="Candidate too small")
        warped, _, _ = warp_binary(binary_image, corners, width, height)
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return dict(accepted=False, reason="Invalid perspective")
    region, ink, rows, columns, _, _ = grid_region(warped)
    structure = validate_grid_structure(rows, columns)
    result = dict(accepted=False, warp=warped, analysis_region=region,
                  grid_size=(len(rows), len(columns)), grid_validation=structure)
    if not structure["valid"]:
        return dict(result, reason="Grid structure is irregular")
    result.update(cell_occupancy(ink, rows, columns))
    return result


def refine_corners(image, corners):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    original = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    try:
        refined = cv2.cornerSubPix(gray, original.reshape(4, 1, 2).copy(), (5, 5), (-1, -1), criteria)
        if refined is None:
            return original, False, np.zeros(4, dtype=np.float32)
        refined = refined.reshape(4, 2)
        movement = np.linalg.norm(refined - original, axis=1)
        height, width = gray.shape
        inside = np.all((refined >= 0) & (refined < [width, height]))
        if inside and cv2.isContourConvex(np.round(refined).astype(np.int32)) and movement.max() <= 3:
            return refined, True, movement
        return original, False, movement
    except cv2.error:
        return original, False, np.zeros(4, dtype=np.float32)


def candidate_geometry(frame, binary, candidate):
    validation = validate_grid_content(candidate, binary)
    if not validation["accepted"]:
        return None
    rows, columns = validation["grid_size"]
    if rows != columns:
        return None
    corners, refined, _ = refine_corners(frame, order_corners(candidate["corners"]))
    width, height = calculate_quad_dimensions(corners)
    if min(width, height) < 100:
        return None
    size = int(round((width + height) / 2))
    try:
        warped, matrix, destination = warp_binary(binary, corners, size, size)
        _, _, row_centers, column_centers, mx, my = grid_region(warped)
        if not validate_grid_structure(row_centers, column_centers)["valid"]:
            return None
        if (len(row_centers), len(column_centers)) != (rows, columns):
            return None
        row_centers += my
        column_centers += mx
        geometry = dict(homography_matrix=matrix, inverse_homography_matrix=np.linalg.inv(matrix),
                        source_points=corners, destination_points=destination,
                        row_centers=row_centers, column_centers=column_centers,
                        row_boundaries=calculate_cell_boundaries(row_centers, size),
                        column_boundaries=calculate_cell_boundaries(column_centers, size),
                        grid_rows=rows, grid_columns=columns, warp_width=size, warp_height=size,
                        occupied_cells_ratio=validation["occupied_cells_ratio"],
                        corner_refined=bool(refined), candidate_area=candidate["area"])
        checks, _ = validate_t2_geometry(geometry)
        return geometry if all(checks.values()) else None
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return None


def detect_grid(frame, candidate_max_width=640):
    if frame is None or frame.size == 0:
        return None
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR frame.")
    if candidate_max_width is not None and candidate_max_width < 0:
        raise ValueError("candidate_max_width must be nonnegative.")
    binary = adaptive_gaussian_threshold(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    height, width = frame.shape[:2]
    sizes = [candidate_max_width, None] if candidate_max_width and width > candidate_max_width else [None]
    for max_width in sizes:
        image = prepare_detection_frame(frame, max_width) if max_width else frame
        _, candidates = find_geometric_candidates(image)
        scale = np.array([width / image.shape[1], height / image.shape[0]], dtype=np.float32)
        if max_width:
            for candidate in candidates:
                candidate["corners"] = (candidate["corners"] + 0.5) * scale - 0.5
                candidate["area"] *= float(np.prod(scale))
        geometries = [geometry for candidate in candidates
                      if (geometry := candidate_geometry(frame, binary, candidate)) is not None]
        if geometries:
            return max(geometries, key=lambda g: (g["occupied_cells_ratio"], g["candidate_area"]))
    return None
