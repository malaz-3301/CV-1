import numpy as np

from src.T2.geometry import project_points, validate_t2_geometry


def lift_geometry(geometry, reduced_shape, original_shape):
    rh, rw = reduced_shape[:2]
    h, w = original_shape[:2]
    sx, sy = w / rw, h / rh
    source_transform = np.array([[sx, 0, (sx - 1) / 2],
                                 [0, sy, (sy - 1) / 2], [0, 0, 1]])
    width, height = geometry["warp_width"], geometry["warp_height"]
    size = int(round((width + height) * (sx + sy) / 4))
    if min(width, height, size) <= 1:
        raise ValueError("Invalid reduced geometry")
    dx, dy = (size - 1) / (width - 1), (size - 1) / (height - 1)
    H = np.diag([dx, dy, 1]) @ geometry["homography_matrix"] @ np.linalg.inv(source_transform)
    H /= H[2, 2]
    result = dict(geometry, warp_width=size, warp_height=size,
                  homography_matrix=H, inverse_homography_matrix=np.linalg.inv(H),
                  source_points=project_points(geometry["source_points"], source_transform).astype(np.float32),
                  destination_points=(geometry["destination_points"] * [dx, dy]).astype(np.float32),
                  row_centers=geometry["row_centers"] * dy,
                  column_centers=geometry["column_centers"] * dx,
                  row_boundaries=geometry["row_boundaries"] * dy,
                  column_boundaries=geometry["column_boundaries"] * dx)
    if "candidate_area" in result:
        result["candidate_area"] *= sx * sy
    checks, _ = validate_t2_geometry(result)
    if not all(checks.values()):
        raise ValueError("Invalid lifted geometry")
    return result


def detect_fast(frame, max_width=800):
    import cv2
    from src.T2.detection import detect_grid, refine_corners
    from src.T1.live_loop import prepare_detection_frame

    reduced = prepare_detection_frame(frame, max_width) if frame.shape[1] > max_width else frame
    geometry = detect_grid(reduced, candidate_max_width=None)
    if geometry is None or reduced.shape == frame.shape:
        return geometry
    lifted = lift_geometry(geometry, reduced.shape, frame.shape)
    try:
        corners, refined, _ = refine_corners(frame, lifted["source_points"])
        if refined:
            H = cv2.getPerspectiveTransform(corners, lifted["destination_points"])
            candidate = dict(lifted, source_points=corners, homography_matrix=H,
                             inverse_homography_matrix=np.linalg.inv(H), corner_refined=True)
            checks, _ = validate_t2_geometry(candidate)
            if all(checks.values()):
                return candidate
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        pass
    return lifted
