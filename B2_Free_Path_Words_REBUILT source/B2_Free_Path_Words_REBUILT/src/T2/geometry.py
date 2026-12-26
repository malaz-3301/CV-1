import numpy as np


Cell = tuple[int, int]
NeighborMap = dict[Cell, tuple[Cell, ...]]
DIRECTIONS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def build_neighbor_map(rows, cols):
    return {
        (r, c): tuple((r + dr, c + dc) for dr, dc in DIRECTIONS
                      if 0 <= r + dr < rows and 0 <= c + dc < cols)
        for r in range(rows) for c in range(cols)
    }


def order_corners(points):
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != 4:
        raise ValueError("Expected four distinct finite corners.")
    sums = points.sum(axis=1)
    differences = points[:, 1] - points[:, 0]
    indices = [np.argmin(sums), np.argmin(differences), np.argmax(sums), np.argmax(differences)]
    if len(set(indices)) == 4:
        return points[indices]
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = np.lexsort((ordered[:, 0], ordered[:, 1], ordered.sum(axis=1)))[0]
    return np.roll(ordered, -start, axis=0)


def convex_quad(points):
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        return False
    edges = np.roll(points, -1, axis=0) - points
    next_edges = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
    return bool(np.all(cross > 1e-8) or np.all(cross < -1e-8))


def calculate_quad_dimensions(points):
    tl, tr, br, bl = points
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    return int(round(width)), int(round(height))


def calculate_cell_boundaries(centers, image_limit):
    centers = np.asarray(centers, dtype=np.float64)
    if len(centers) < 2 or not np.isfinite(centers).all() or np.any(np.diff(centers) <= 0):
        raise ValueError("Expected at least two strictly increasing centers.")
    if image_limit <= 1:
        raise ValueError("Invalid image limit.")
    boundaries = np.r_[centers[0] - (centers[1] - centers[0]) / 2,
                       (centers[:-1] + centers[1:]) / 2,
                       centers[-1] + (centers[-1] - centers[-2]) / 2]
    return np.clip(boundaries, 0, image_limit - 1)


def project_points(points, homography):
    points = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(homography, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or matrix.shape != (3, 3):
        raise ValueError("Expected XY points and a 3×3 homography.")
    projected = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    if not np.isfinite(projected).all() or np.any(np.abs(projected[:, 2]) <= 1e-10):
        raise ValueError("Invalid homogeneous projection.")
    return projected[:, :2] / projected[:, 2:]


def validate_t2_geometry(geometry):
    H, inverse = geometry["homography_matrix"], geometry["inverse_homography_matrix"]
    corners, destination = geometry["source_points"], geometry["destination_points"]
    rows, cols = geometry["grid_rows"], geometry["grid_columns"]
    width, height = geometry["warp_width"], geometry["warp_height"]
    y, x = geometry["row_boundaries"], geometry["column_boundaries"]
    tests = {
        "Homography Shape": H.shape == (3, 3),
        "Inverse Homography Shape": inverse.shape == (3, 3),
        "Finite Geometry Values": all(np.isfinite(v).all() for v in geometry.values()
                                      if isinstance(v, np.ndarray)),
        "Source Corners Shape": corners.shape == (4, 2),
        "Destination Corners Shape": destination.shape == (4, 2),
        "Valid Grid Dimensions": 8 <= rows == cols <= 16,
        "Valid Warp Dimensions": width > 0 and height > 0,
        "Row Boundaries Count": y.shape == (rows + 1,),
        "Column Boundaries Count": x.shape == (cols + 1,),
        "Increasing Row Boundaries": np.all(np.diff(y) > 0),
        "Increasing Column Boundaries": np.all(np.diff(x) > 0),
        "Boundaries Inside Warp": bool(y.size and x.size and y[0] >= 0 and y[-1] <= height
                                        and x[0] >= 0 and x[-1] <= width),
        "Valid Cell Centers": geometry["row_centers"].shape == (rows,)
                              and geometry["column_centers"].shape == (cols,),
    }
    if not all(tests.values()):
        return tests, None
    tests["Convex Source Grid"] = convex_quad(corners)
    identity = H @ inverse
    tests["Homography Inverse Consistency"] = (np.isfinite(identity).all() and
        abs(identity[2, 2]) > 1e-10 and np.allclose(identity / identity[2, 2], np.eye(3), atol=1e-5))
    try:
        error = float(np.linalg.norm(project_points(corners, H) - destination, axis=1).mean())
    except ValueError:
        error = float("inf")
    tests["Corner Reprojection Accuracy"] = np.isfinite(error) and error <= 1.0
    return tests, error


def build_cell_map(geometry):
    rows, cols = geometry["grid_rows"], geometry["grid_columns"]
    x, y = geometry["column_boundaries"], geometry["row_boundaries"]
    inverse = geometry["inverse_homography_matrix"]
    neighbors = build_neighbor_map(rows, cols)
    cells = {}
    for r, c in neighbors:
        polygon = np.array([[x[c], y[r]], [x[c + 1], y[r]],
                            [x[c + 1], y[r + 1]], [x[c], y[r + 1]]])
        center = polygon.mean(axis=0)
        cells[r, c] = dict(row=r, column=c, center_warp=center,
                           center_image=project_points(center[None], inverse)[0],
                           polygon_warp=polygon, polygon_image=project_points(polygon, inverse),
                           neighbors=neighbors[r, c])
    return cells
