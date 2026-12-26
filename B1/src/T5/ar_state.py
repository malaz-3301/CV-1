from src.B1.alphabet import SUPPORTED
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .projection import project_points
from src.T4.settings import PARTIAL_MIN_KNOWN_RATIO


def aligned_grid(frame, geometry):
    import cv2 as cv
    w, h = geometry["warp_width"], geometry["warp_height"]
    scale = np.diag([127 / (w - 1), 127 / (h - 1), 1.])
    H = scale @ geometry["homography_matrix"]
    try:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        return cv.warpPerspective(gray, H, (128, 128), flags=cv.INTER_LINEAR)
    except cv.error as error:
        raise ValueError("Cannot align camera frame") from error


def _tiles(image):
    image = np.asarray(image, dtype=np.float32)
    if image.shape != (128, 128) or not np.isfinite(image).all():
        raise ValueError("Expected finite 128x128 aligned grayscale grid")
    tiles = image.reshape(8, 16, 8, 16).transpose(0, 2, 1, 3).reshape(64, 256)
    centered = tiles - tiles.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1)
    return centered / np.maximum(norm[:, None], 1e-6), norm / 16 >= 7


def _layout(geometry):
    values = tuple(np.asarray(geometry[key], float).ravel() for key in
                   ("destination_points", "row_centers", "column_centers",
                    "row_boundaries", "column_boundaries"))
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError("Invalid grid layout")
    w, h = int(geometry["warp_width"]), int(geometry["warp_height"])
    r, c = int(geometry["grid_rows"]), int(geometry["grid_columns"])
    if min(w, h) <= 1 or not (8 <= r <= 16 and 8 <= c <= 16):
        raise ValueError("Invalid grid dimensions")
    corners = np.asarray(geometry["corners"], float)
    dest = values[0].reshape(4, 2)
    if (corners.shape != (4, 2)
            or np.max(np.linalg.norm(project_points(geometry["homography_matrix"], corners)-dest, axis=1)) > 2
            or np.max(np.linalg.norm(project_points(geometry["inverse_homography_matrix"], dest)-corners, axis=1)) > 2):
        raise ValueError("Inconsistent current pose")
    return (r, c, w, h, *(tuple(v) for v in values))


@dataclass(frozen=True)
class ARDecision:
    solution: object = None
    status: str = "HIDDEN"
    identity_score: float | None = None
    request_redetection: bool = False


class ARSessionGate:
    GOOD_SEARCH = {"NOT_STARTED", "SEARCH_COMPLETED", "CACHE_REUSED",
                   "SEARCH_SKIPPED", "RETAINED_VERIFIED_SOLUTION"}
    HOLD_RECOGNITION = {"Excessive Motion", "Motion Blur Detected", "Unstable Frame",
                        "WORKER_BUSY", "READ_INTERVAL", "JOB_SUBMITTED", "NO_PENDING_JOB",
                        "CURRENT_FRAME_UNSTABLE", "RESULT_ACCEPTED", "STALE_RESULT",
                        "EXPIRED_RESULT", "RECOGNITION_FAILED", "WORKER_EXCEPTION",
                        "BLOCKED_BY_STATE_LOCK"}

    def __init__(self, *, align=aligned_grid, min_similarity=.65, min_agreement=.80,
                 max_gap=.5):
        self.align = align
        self.min_similarity = min_similarity
        self.min_agreement = min_agreement
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.session = self.solution = self.reference = self.layout = None
        self.blocked = self.suspended = False
        self.recovered = False
        self.contradicted = False
        self.last_time = self.last_frame = None
        self.anchor_recheck = False

    def _reject(self, status, *, redetect=False, score=None):
        self.solution = self.reference = self.layout = None
        self.blocked = True
        return ARDecision(status=status, identity_score=score,
                          request_redetection=redetect)

    @staticmethod
    def _valid_candidate(matrix, layout, partial):
        if matrix.shape != layout[:2] or not np.isin(matrix, list((SUPPORTED + "?"))).all():
            return False
        return float(np.mean(matrix != "?")) >= PARTIAL_MIN_KNOWN_RATIO if partial else not np.any(matrix == "?")

    def update(self, frame, output, timestamp, *, occlusion_mask=None, verify_identity=None):
        session_changed = output.session_id != self.session
        if session_changed:
            self.reset()
            self.session = output.session_id
        if self.blocked:
            return ARDecision(status="WAIT_NEW_SESSION")
        if not np.isfinite(timestamp):
            return self._reject("INVALID_TIMESTAMP", redetect=True)
        if self.last_frame is not None and (output.frame_id <= self.last_frame
                or timestamp <= self.last_time):
            return self._reject("STALE_FRAME", redetect=True)
        gap = self.solution is not None and self.last_time is not None and timestamp-self.last_time > self.max_gap
        self.last_time, self.last_frame = timestamp, output.frame_id

        if output.new_puzzle or output.search_status == "NEW_PUZZLE":
            if session_changed:
                return ARDecision(status="WAIT_NEW_SOLUTION")
            return self._reject("PUZZLE_CHANGED", redetect=True)
        if output.search_status == "CONFIRMING_NEW_PUZZLE":
            return self._reject("PUZZLE_CHANGED", redetect=True)
        reacquired = output.full_detection and not getattr(output, "periodic_anchor_check", False)
        if not output.geometry_valid or not output.tracking_good or reacquired:
            if self.solution is not None:
                return self._reject("TRACKING_LOST", redetect=True)
            return ARDecision(status="WAIT_TRACKING")
        if output.state not in {"READ", "TRACK"} and not (
                output.state == "LOCK" and self.recovered and self.solution is not None):
            return self._reject("INVALID_STATE", redetect=True) if self.solution is not None else ARDecision(status="WAIT_TRACKING")

        full_fresh = (output.solution_valid and output.solution is not None
                      and output.frame_stable and output.state == "TRACK"
                      and output.search_status in self.GOOD_SEARCH)
        preview = getattr(output, "partial_solution", None)
        existing_partial = self.solution is not None and self.solution.get("partial", False)
        # A partial preview never replaces an already verified full solution.
        partial_fresh = (not full_fresh and preview is not None
                         and preview.get("partial", False) and output.frame_stable
                         and output.state in {"READ", "TRACK"}
                         and (self.solution is None or existing_partial)
                         and output.search_status in {"NOT_STARTED", "WAITING_FOR_STABILITY"})
        candidate = output.solution if full_fresh else preview if partial_fresh else None
        fresh = candidate is not None
        if self.solution is None and not fresh:
            return ARDecision(status="WAIT_SOLUTION")

        try:
            layout = _layout(output.geometry)
            current, textured = _tiles(self.align(frame, output.geometry))
            if self.reference is None:
                if occlusion_mask is not None and np.any(occlusion_mask):
                    return ARDecision(status="WAIT_CLEAN_REFERENCE")
                matrix = np.asarray(candidate["matrix"])
                if not self._valid_candidate(matrix, layout, candidate.get("partial", False)):
                    return self._reject("INVALID_SOLUTION", redetect=True)
                if np.mean(textured) < .65:
                    return ARDecision(status="WEAK_REFERENCE")
                self.reference = current, textured
                self.layout = layout
                self.solution = deepcopy(candidate)
            elif self.layout != layout:
                return self._reject("GRID_LAYOUT_CHANGED", redetect=True)

            template, valid = self.reference
            if occlusion_mask is None:
                matches = textured & (np.sum(template * current, axis=1) >= self.min_similarity)
                agreement = float(np.mean(matches[valid]))
            else:
                visible = ~np.asarray(occlusion_mask, bool)
                if visible.shape != (128,128) or visible.mean() < .70:
                    return self._reject("EXCESSIVE_OCCLUSION", redetect=True)
                tiles = visible.reshape(8,16,8,16).transpose(0,2,1,3).reshape(64,256)
                usable = valid & (tiles.mean(axis=1) >= .5)
                if usable.sum() < .70 * valid.sum():
                    return self._reject("EXCESSIVE_OCCLUSION", redetect=True)
                def centered(x):
                    x = (x - (x*tiles).sum(axis=1,keepdims=True) /
                         np.maximum(tiles.sum(axis=1,keepdims=True),1))*tiles
                    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-6)
                score = np.sum(centered(template)*centered(current),axis=1)
                agreement = float(np.mean(score[usable] >= self.min_similarity))
            if agreement < self.min_agreement:
                # A periodic pose correction may momentarily disagree with the
                # reference. Hide (never draw an unverified pose), then allow
                # precisely one subsequent frame to verify the existing reference.
                if (getattr(output, "periodic_anchor_check", False)
                        and not self.anchor_recheck and agreement >= .60):
                    self.anchor_recheck = True
                    return ARDecision(status="ANCHOR_RECHECK", identity_score=agreement)
                return self._reject("IDENTITY_UNCERTAIN", redetect=True, score=agreement)
            self.anchor_recheck = False
        except (ValueError, KeyError, TypeError, np.linalg.LinAlgError):
            return self._reject("INVALID_GEOMETRY", redetect=True)

        # A long processing interval is not a geometric failure in itself.
        # Require the stronger, per-cell identity check before rendering again.
        def strict_identity():
            # A very small mask may be sensor noise, but the callback must
            # still verify every cell (including masked cells).
            return (verify_identity is not None
                    and (occlusion_mask is None or np.mean(occlusion_mask != 0) <= .02)
                    and agreement >= .92 and verify_identity())
        if gap and not strict_identity():
            return self._reject("TRACKING_GAP", redetect=True, score=agreement)

        if fresh:
            matrix = np.asarray(candidate["matrix"])
            old = np.asarray(self.solution["matrix"])
            partial = bool(candidate.get("partial", False))
            if not self._valid_candidate(matrix, self.layout, partial):
                return self._reject("INVALID_SOLUTION", redetect=True, score=agreement)
            if not np.array_equal(matrix, old):
                if not self.solution.get("partial", False):
                    # The same paper may have a better OCR reading after a pose
                    # change. Accept a correction only if the independent visual
                    # fingerprint verifies it AND every exact word path is unchanged.
                    # Never retain stale paths when the paper or solution changes.
                    def paths(solution):
                        return {item['word']: {tuple(tuple(cell) for cell in match['cells']) for match in item['matches']}
                                for item in solution['results']}
                    corrected = (not partial and agreement >= .97 and strict_identity()
                                 and float(np.mean(old != matrix)) <= .10
                                 and paths(self.solution) == paths(candidate))
                    if not corrected:
                        return self._reject("MATRIX_CHANGED", redetect=True, score=agreement)
                    self.solution = deepcopy(candidate)
                    self.suspended = self.contradicted = False
                    return ARDecision(self.solution, "VERIFIED", agreement)
                # Filling unknown cells or revoking weak cells is not a new
                # puzzle. The new exact paths must come from the new evidence.
                shared = (old != "?") & (matrix != "?")
                if shared.mean() < .80:
                    return self._reject("MATRIX_CHANGED", redetect=True, score=agreement)
                mismatch = float(np.mean(old[shared] != matrix[shared]))
                if mismatch > .02 or (mismatch > 0 and agreement < .92):
                    return self._reject("MATRIX_CHANGED", redetect=True, score=agreement)
                self.solution = deepcopy(candidate)
            elif self.solution.get("partial", False) != partial:
                self.solution = deepcopy(candidate)
            self.suspended = self.contradicted = False
            return ARDecision(self.solution, "PARTIAL_VERIFIED" if partial else "VERIFIED", agreement)

        # Do not keep displaying a preview if a new stable OCR observation
        # revoked its supporting consensus. Motion-only frames can still use
        # the existing geometric/image-identity gate below.
        if (self.solution.get("partial", False) and output.frame_stable
                and getattr(output, "recognition_accepted", False)):
            self.suspended = True
            return ARDecision(status="WAIT_FRESH_READING", identity_score=agreement)

        reading = getattr(output, "reading_matrix", None)
        reading_ok = reading is None
        consistent_reading = False
        mismatch = None
        if reading is not None:
            current_matrix = np.asarray(reading)
            cached_matrix = np.asarray(self.solution["matrix"])
            if current_matrix.shape == cached_matrix.shape:
                known = (current_matrix != "?") & (cached_matrix != "?")
                if known.any():
                    mismatch = float(np.mean(current_matrix[known] != cached_matrix[known]))
                if known.mean() >= .70:
                    consistent_reading = mismatch == 0
                    reading_ok = consistent_reading or (agreement >= .92 and mismatch <= .02)
                # A partial/noisy OCR result may not invalidate a verified pose.
                # A substantial contradiction is never dismissed this way.
                if (mismatch is None or mismatch <= .05) and not reading_ok and strict_identity():
                    reading_ok = True

        waiting = (output.search_status == "WAITING_FOR_STABILITY"
                   and reading_ok and (consistent_reading or agreement >= .92))
        search_ok = output.search_status in self.GOOD_SEARCH or waiting
        recognition_ok = (output.recognition_status in self.HOLD_RECOGNITION
                          or (occlusion_mask is not None and
                              output.recognition_status in {"AR Occlusion: Reading Deferred", "Excessive Occlusion"}))
        if mismatch is not None and mismatch > .05:
            self.contradicted = True
        if not reading_ok or not search_ok or not recognition_ok:
            self.suspended = True
        elif self.suspended and not self.contradicted and (consistent_reading or strict_identity()):
            # Restore after positive identity, not merely after a timer expires.
            self.suspended = False
        if self.suspended:
            return ARDecision(status="WAIT_FRESH_READING", identity_score=agreement)
        status = "PARTIAL_TRACKING_VERIFIED" if self.solution.get("partial", False) else "TRACKING_VERIFIED"
        return ARDecision(self.solution, status, agreement)
