from src.T2.detection import detect_grid as detect_live_t2_geometry
from src.T2.geometry import validate_t2_geometry
import cv2
import numpy as np
import time
from .settings import (
    FEATURE_PARAMS,
    INTEGRATED_DETECTION_INTERVAL,
    INTEGRATED_MIN_VISIBLE_RATIO,
    INTEGRATED_REFRESH_INTERVAL,
    INTEGRATED_REFRESH_THRESHOLD,
    LK_PARAMS,
    MAX_FB_ERROR,
    MAX_REPROJECTION_ERROR,
    MAX_STABLE_MOTION,
    MIN_BLUR_SCORE,
    MIN_HOMOGRAPHY_POINTS,
    MIN_INLIERS,
    MIN_INLIER_RATIO,
    MIN_TRACKED_POINTS,
    RANSAC_THRESHOLD
)
from .geometry import measure_grid_geometry


def create_grid_mask(gray, corners):
    p = np.asarray(corners, dtype=np.float32)
    if p.size != 8 or not np.isfinite(p).all():
        return None
    p = p.reshape(4, 2)
    if not cv2.isContourConvex(p) or cv2.contourArea(p) < 100:
        return None
    mask = np.zeros(gray.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(p).astype(np.int32), 255)
    return mask


def detect_tracking_points(gray, corners=None):
    mask = None if corners is None else create_grid_mask(gray, corners)
    if corners is not None and mask is None:
        return None
    return cv2.goodFeaturesToTrack(gray, mask=mask, **dict(FEATURE_PARAMS, maxCorners=150))


def track_points(prev_gray, curr_gray, prev_points):
    if prev_points is None or not len(prev_points):
        return (None, None)
    p = np.asarray(prev_points, np.float32).reshape(-1, 1, 2)
    # Crop both images to the same padded ROI. Points stay in original frame coordinates.
    # This avoids building optical-flow pyramids over the entire background.
    h,w=prev_gray.shape[:2]
    lo=np.floor(p.reshape(-1,2).min(0)).astype(int)-80
    hi=np.ceil(p.reshape(-1,2).max(0)).astype(int)+81
    x0,y0=np.maximum(lo,0); x1,y1=np.minimum(hi,(w,h))
    offset=np.array([x0,y0],np.float32).reshape(1,1,2)
    a=np.ascontiguousarray(prev_gray[y0:y1,x0:x1]); b=np.ascontiguousarray(curr_gray[y0:y1,x0:x1])
    p=p-offset
    q, s, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **LK_PARAMS)
    if q is None or s is None:
        return (None, None)
    valid = (s.ravel() == 1) & np.isfinite(q).all(axis=(1, 2))
    p, q = (p[valid], q[valid])
    if not len(p):
        return (None, None)
    back, s, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **LK_PARAMS)
    if back is None or s is None:
        return (None, None)
    valid = (s.ravel() == 1) & (np.linalg.norm((back - p).reshape(-1, 2), axis=1) <= MAX_FB_ERROR)
    p,q=p+offset,q+offset
    h, w = curr_gray.shape[:2]
    xy = q.reshape(-1, 2)
    valid &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    if not valid.any():
        return (None, None)
    return (p[valid], q[valid])


def estimate_homography(good_old, good_new):
    if good_old is None or good_new is None:
        return (None, None)
    if len(good_old) != len(good_new):
        return (None, None)
    if len(good_old) < MIN_HOMOGRAPHY_POINTS:
        return (None, None)
    H, mask = cv2.findHomography(good_old, good_new, cv2.RANSAC, RANSAC_THRESHOLD)
    if H is None or mask is None:
        return (None, None)
    if not np.isfinite(H).all():
        return (None, None)
    inlier_mask = mask.ravel().astype(bool)
    return (H, inlier_mask)


def evaluate_tracking_quality(
    H,
    tracked_count,
    inlier_count,
    inlier_ratio,
    reprojection_error,
    points=None,
    corners=None
):
    if H is None or not np.isfinite(H).all():
        return (False, 'Invalid Homography')
    if tracked_count < MIN_TRACKED_POINTS:
        return (False, 'Low Tracked Points')
    if inlier_count < MIN_INLIERS:
        return (False, 'Low Inliers')
    if inlier_ratio < MIN_INLIER_RATIO:
        return (False, 'Low Inlier Ratio')
    if reprojection_error is None or not np.isfinite(reprojection_error):
        return (False, 'Invalid Reprojection Error')
    if reprojection_error > MAX_REPROJECTION_ERROR:
        return (False, 'High Reprojection Error')
    if points is not None or corners is not None:
        if points is None or corners is None or (not spatial_distribution_ok(points, corners)):
            return (False, 'Poor Spatial Distribution')
    return (True, 'Tracking Good')


def spatial_distribution_ok(points, corners):
    p = np.asarray(points, np.float32).reshape(-1, 2)
    if len(p) < 4:
        return False
    dst = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(corners, np.float32).reshape(4, 2), dst)
    q = cv2.perspectiveTransform(p.reshape(-1, 1, 2), H).reshape(-1, 2)
    q = q[np.isfinite(q).all(axis=1) & (q >= 0).all(axis=1) & (q <= 1).all(axis=1)]
    if len(q) < 4:
        return False
    quadrants = np.unique((q >= 0.5).astype(int), axis=0)
    return len(quadrants) >= 3 and cv2.contourArea(cv2.convexHull(q)) >= 0.2


def calculate_blur_score(gray, corners=None):
    if corners is None:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    x, y, width, height = cv2.boundingRect(np.asarray(corners, np.float32))
    left, top = max(0, x - 3), max(0, y - 3)
    right, bottom = min(gray.shape[1], x + width + 3), min(gray.shape[0], y + height + 3)
    if right <= left or bottom <= top:
        return 0.0
    region = gray[top:bottom, left:right]
    mask = create_grid_mask(region, np.asarray(corners) - [left, top])
    if mask is None:
        return 0.0
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    values = cv2.Laplacian(region, cv2.CV_64F)[mask > 0]
    return float(values.var()) if values.size else 0.0


def evaluate_frame_stability(blur_score, motion_score):
    clear_frame = blur_score >= MIN_BLUR_SCORE
    low_motion = motion_score <= MAX_STABLE_MOTION
    return clear_frame and low_motion


def calculate_point_motion(good_old, good_new):
    if good_old is None or good_new is None:
        return float('inf')
    if len(good_old) == 0:
        return float('inf')
    if len(good_old) != len(good_new):
        return float('inf')
    old_points = good_old.reshape(-1, 2)
    new_points = good_new.reshape(-1, 2)
    displacement = np.linalg.norm(new_points - old_points, axis=1)
    return float(np.median(displacement))




def initialize_tracking_from_t2(frame, geometry):
    if frame is None or not frame.size:
        raise ValueError("Invalid reference frame")
    geometry = dict(geometry)
    geometry["source_points"] = np.asarray(geometry.get("source_points", geometry.get("corners")), np.float32)
    checks, _ = validate_t2_geometry(geometry)
    if not all(checks.values()):
        raise ValueError("Invalid T2 geometry")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
    corners = geometry["source_points"]
    points = detect_tracking_points(gray, corners)
    if points is None or len(points) < MIN_TRACKED_POINTS:
        raise RuntimeError("Insufficient tracking points inside T2 grid")
    if not spatial_distribution_ok(points, corners):
        raise RuntimeError("Poor spatial distribution")
    keys = ("homography_matrix", "inverse_homography_matrix", "grid_rows", "grid_columns",
            "warp_width", "warp_height", "destination_points", "row_centers", "column_centers",
            "row_boundaries", "column_boundaries")
    data = {key: geometry[key].copy() if isinstance(geometry[key], np.ndarray) else geometry[key]
            for key in keys}
    return dict(data, prev_gray=gray, prev_points=points, corners=corners.copy(), initialized=True)


def update_t2_tracking_geometry(tracking_data, H_motion):
    H_motion = np.asarray(H_motion, dtype=np.float64)
    if H_motion.shape != (3, 3) or not np.isfinite(H_motion).all() or np.linalg.matrix_rank(H_motion) < 3:
        raise ValueError("Invalid motion homography")
    H = tracking_data["homography_matrix"] @ np.linalg.inv(H_motion)
    if abs(H[2, 2]) < 1e-10:
        raise ValueError("Invalid updated homography")
    H /= H[2, 2]
    corners = cv2.perspectiveTransform(tracking_data["corners"].reshape(-1, 1, 2).astype(np.float32),
                                       H_motion).reshape(4, 2)
    if not np.isfinite(corners).all() or not cv2.isContourConvex(corners) or cv2.contourArea(corners) <= 1:
        raise ValueError("Invalid updated corners")
    return dict(tracking_data, corners=corners, homography_matrix=H,
                inverse_homography_matrix=np.linalg.inv(H))


class IntegratedT2T4Tracker:
    def __init__(self, detector=None):
        self.detector = detector
        self.reset()

    def reset(self):
        self.tracking_data = None
        self.initialized = False
        self.total_frames = self.successful_frames = self.failed_frames = 0
        self.consecutive_failures = self.full_detection_count = self.successful_detections = 0
        self.feature_refresh_count = self.tracking_attempts = self.tracking_losses = 0
        self.recovery_count = self.full_resolution_count = self.fast_detection_count = 0
        self.last_detection_frame = -1000
        self.last_refresh_frame = 0
        self.search_misses = self.anchor_misses = 0
        self.processing_times, self.detection_times, self.recovery_times = [], [], []
        self.recovery_start = self.last_result = None

    def _detect(self, frame, allow_full):
        from .fast_detection import detect_fast

        self.full_detection_count += 1
        self.last_detection_frame = self.total_frames
        started = time.perf_counter()
        try:
            if self.detector is not None:
                self.fast_detection_count += 1
                return self.detector(frame)
            if allow_full and frame.shape[1] > 800:
                self.full_resolution_count += 1
                return detect_live_t2_geometry(frame)
            self.fast_detection_count += 1
            return detect_fast(frame)
        except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError):
            return None
        finally:
            self.detection_times.append((time.perf_counter() - started) * 1000)

    def _seed(self, frame, geometry):
        try:
            data = initialize_tracking_from_t2(frame, geometry)
        except (ValueError, KeyError, RuntimeError, cv2.error, np.linalg.LinAlgError):
            return False
        self.tracking_data = data
        self.initialized = True
        self.consecutive_failures = self.search_misses = self.anchor_misses = 0
        self.last_detection_frame = self.last_refresh_frame = self.total_frames
        if self.recovery_start is not None:
            self.recovery_times.append((time.perf_counter() - self.recovery_start) * 1000)
            self.recovery_count += 1
            self.recovery_start = None
        return True

    def initialize(self, frame):
        geometry = self._detect(frame, allow_full=self.search_misses % 2 == 1)
        if geometry is not None and self._seed(frame, geometry):
            self.successful_detections += 1
            return True
        self.search_misses += 1
        return False

    def recover_from_geometry(self, frame, geometry):
        return not self.initialized and self._seed(frame, geometry)

    def update(self, frame):
        started = time.perf_counter()
        self.total_frames += 1
        result = dict(initialized=False, tracking_good=False, geometry_valid=False,
                      full_detection=False, feature_refreshed=False, tracked_count=0,
                      inlier_count=0, inlier_ratio=0., reprojection_error=None,
                      blur_score=None, motion_score=None, stable=False, reason="Searching",
                      drift_check="NOT_DUE")
        if frame is None or not frame.size:
            return self.register_failure(result, "Invalid Frame", started)
        if not self.initialized:
            # Back off only while no Arabic grid can be detected. The first
            # three attempts retain V3's cadence; cap latency at six frames.
            interval = (min(6, INTEGRATED_DETECTION_INTERVAL + max(0,self.search_misses-3))
                        if self.detector is not None else INTEGRATED_DETECTION_INTERVAL)
            if self.total_frames - self.last_detection_frame >= interval:
                result["full_detection"] = True
                if self.initialize(frame):
                    result.update(initialized=True, geometry_valid=True,
                                  tracked_count=len(self.tracking_data["prev_points"]), reason="Grid Initialized")
                else:
                    result["reason"] = "No Valid Grid"
            else:
                result["reason"] = "Waiting for Detection Retry"
            return self.finalize_result(result, started)

        self.tracking_attempts += 1
        try:
            data = self.tracking_data
            previous = data
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if gray.shape != data["prev_gray"].shape:
                return self.register_failure(result, "Frame Size Changed", started)
            old, new = track_points(data["prev_gray"], gray, data["prev_points"])
            if old is None or new is None or len(new) < MIN_TRACKED_POINTS:
                return self.register_failure(result, "Insufficient Optical Flow", started)
            result["tracked_count"] = len(new)
            H, inliers = estimate_homography(old, new)
            if H is None or inliers is None or not inliers.any():
                return self.register_failure(result, "Homography Failed", started)
            old, new = old[inliers], new[inliers]
            count = len(new)
            ratio = count / result["tracked_count"]
            projected = cv2.perspectiveTransform(old.astype(np.float32).reshape(-1, 1, 2), H)
            error = float(np.linalg.norm(projected.reshape(-1, 2) - new.reshape(-1, 2), axis=1).mean())
            result.update(inlier_count=count, inlier_ratio=ratio, reprojection_error=error)
            good, reason = evaluate_tracking_quality(H, result["tracked_count"], count, ratio,
                                                     error, old, data["corners"])
            # A marginal RANSAC ratio alone must not discard an otherwise
            # plausible pose. Confirm it independently with T2 AND appearance.
            if not good:
                if (reason != "Low Inlier Ratio" or ratio < .60 or count < 60
                        or error > 1.5 or not spatial_distribution_ok(old, data["corners"])):
                    return self.register_failure(result, reason, started)
                candidate = update_t2_tracking_geometry(data, H)
                result["full_detection"] = True
                corrected, drift = self.correct_drift(candidate, self._detect(frame, allow_full=False))
                result["drift_corner_error_px"] = drift
                result["drift_check"] = "MARGINAL_REJECTED"
                if (corrected is None or not spatial_distribution_ok(new, corrected["corners"])
                        or not self._appearance_matches(data, corrected, gray)):
                    return self.register_failure(result, reason, started)
                data = corrected
                result["drift_check"] = "MARGINAL_CONFIRMED"
                self.successful_detections += 1
            else:
                data = update_t2_tracking_geometry(data, H)
            data.update(prev_gray=gray, prev_points=new.reshape(-1, 1, 2).astype(np.float32))
            metrics, visible = self._metrics(data, gray)
            if visible < INTEGRATED_MIN_VISIBLE_RATIO:
                return self.register_failure(result, "Grid Outside Frame", started)
            blur = calculate_blur_score(gray, data["corners"])
            motion = calculate_point_motion(old, new)
            if result["drift_check"] == "MARGINAL_CONFIRMED":
                # Seed fresh features immediately after an independently checked pose.
                if self._refresh(data, gray):
                    result["feature_refreshed"] = True
                    self.feature_refresh_count += 1
            elif (count < min(INTEGRATED_REFRESH_THRESHOLD,90) and
                    self.total_frames - self.last_refresh_frame >= INTEGRATED_REFRESH_INTERVAL):
                if self._refresh(data, gray, minimum=count + 1):
                    result["feature_refreshed"] = True
                    self.feature_refresh_count += 1

            if self.total_frames - self.last_detection_frame >= 90:
                result["full_detection"] = True
                detected = self._detect(frame, allow_full=self.anchor_misses % 3 == 2)
                self.anchor_misses += 1
                try:
                    corrected, drift = self.correct_drift(data, detected)
                    result["drift_corner_error_px"] = drift
                    result["drift_check"] = "NO_COMPATIBLE_ANCHOR"
                    if corrected is not None and not self._anchor_appearance_ok(previous, data, corrected, gray):
                        # A geometrically plausible T2 rectangle can still be shifted
                        # several pixels. Do not disturb a good LK pose in that case.
                        result["drift_check"] = "APPEARANCE_REJECTED"
                        corrected = None
                    if corrected is not None:
                        corrected_metrics, corrected_visible = self._metrics(corrected, gray)
                        if corrected_visible >= INTEGRATED_MIN_VISIBLE_RATIO and self._refresh(corrected, gray):
                            data, metrics, visible = corrected, corrected_metrics, corrected_visible
                            result["drift_check"] = "CORRECTED"
                            self.anchor_misses = 0
                            self.successful_detections += 1
                except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError):
                    result["drift_check"] = "ANCHOR_ERROR" 
            self.tracking_data = data
            self.successful_frames += 1
            self.consecutive_failures = 0
            result.update(initialized=True, tracking_good=True, geometry_valid=True,
                          blur_score=blur, motion_score=motion, stable=evaluate_frame_stability(blur, motion),
                          visible_ratio=visible, rotation_angle=metrics["rotation_angle"],
                          min_cell_size=metrics["min_cell_size"], active_points=len(data["prev_points"]),
                          reason="Tracking Good")
            return self.finalize_result(result, started)
        except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError):
            return self.register_failure(result, "Invalid Updated Geometry", started)

    @staticmethod
    def _anchor_appearance_ok(previous, predicted, corrected, gray):
        from .recognition_stability import identity_agreement

        def aligned(image, geometry):
            w, h = geometry["warp_width"], geometry["warp_height"]
            H = np.diag([127 / (w - 1), 127 / (h - 1), 1.]) @ geometry["homography_matrix"]
            return cv2.warpPerspective(image, H, (128, 128))

        reference = aligned(previous["prev_gray"], previous)
        predicted_score = identity_agreement(reference, aligned(gray, predicted))
        corrected_score = identity_agreement(reference, aligned(gray, corrected))
        # Never accept a correction which substantially degrades the alignment.
        return corrected_score >= .92 and corrected_score >= predicted_score - .015625

    @staticmethod
    def _appearance_matches(previous, current, gray):
        from .recognition_stability import identity_agreement

        def aligned(image, geometry):
            w, h = geometry["warp_width"], geometry["warp_height"]
            H = np.diag([127 / (w - 1), 127 / (h - 1), 1.]) @ geometry["homography_matrix"]
            return cv2.warpPerspective(image, H, (128, 128))
        return identity_agreement(aligned(previous["prev_gray"], previous),
                                  aligned(gray, current)) >= .92

    def reanchor_verified_geometry(self, frame, geometry):
        """Replace a newly detected pose with an identity-verified canonical layout."""
        return self._seed(frame, geometry)

    def _metrics(self, data, gray):
        metrics = measure_grid_geometry(data["corners"], data["grid_rows"],
                                        frame_width=gray.shape[1], frame_height=gray.shape[0])
        return metrics, metrics["visible_grid_area"] / metrics["grid_area"]

    def _refresh(self, data, gray, minimum=MIN_TRACKED_POINTS):
        points = detect_tracking_points(gray, data["corners"])
        if points is None or len(points) < minimum or not spatial_distribution_ok(points, data["corners"]):
            return False
        data["prev_points"] = points
        self.last_refresh_frame = self.total_frames
        return True

    @staticmethod
    def correct_drift(data, detected):
        if detected is None or any(detected[k] != data[k] for k in ("grid_rows", "grid_columns")):
            return None, None
        predicted = np.asarray(data["corners"], np.float32).reshape(4, 2)
        observed = np.asarray(detected["source_points"], np.float32).reshape(4, 2)
        if not np.isfinite(observed).all() or not cv2.isContourConvex(observed):
            return None, None
        if cv2.contourArea(predicted, oriented=True) * cv2.contourArea(observed, oriented=True) <= 0:
            return None, None
        aligned = min((np.roll(observed, k, axis=0) for k in range(4)),
                      key=lambda q: float(np.linalg.norm(q - predicted, axis=1).mean()))
        errors = np.linalg.norm(aligned - predicted, axis=1)
        edge = np.linalg.norm(predicted - np.roll(predicted, 1, axis=0), axis=1).min()
        drift = float(errors.mean())
        if edge <= 0 or errors.max() > .1 * edge:
            return None, drift
        return update_t2_tracking_geometry(data, cv2.getPerspectiveTransform(predicted, aligned)), drift

    def register_failure(self, result, reason, start):
        if self.initialized:
            self.failed_frames += 1
            self.tracking_losses += 1
            self.initialized = False
            self.tracking_data = None
            self.consecutive_failures = self.search_misses = 0
            self.recovery_start = time.perf_counter()
            self.last_detection_frame = self.total_frames - INTEGRATED_DETECTION_INTERVAL
            reason = f"Tracking Lost: {reason}"
        result.update(reason=reason, initialized=False, geometry_valid=False, tracking_good=False)
        return self.finalize_result(result, start)

    def finalize_result(self, result, start):
        elapsed = (time.perf_counter() - start) * 1000
        self.processing_times.append(elapsed)
        result.update(processing_ms=elapsed, full_detection_count=self.full_detection_count,
                      feature_refresh_count=self.feature_refresh_count)
        self.last_result = result
        return result

    def get_geometry(self):
        if not self.initialized or not self.last_result or not self.last_result["geometry_valid"]:
            return None
        geometry = {key: value.copy() if isinstance(value, np.ndarray) else value
                    for key, value in self.tracking_data.items() if key not in {"prev_gray", "prev_points"}}
        geometry["source_points"] = geometry["corners"].copy()
        return geometry
