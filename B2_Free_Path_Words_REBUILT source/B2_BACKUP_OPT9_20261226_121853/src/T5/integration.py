from dataclasses import dataclass
from time import perf_counter
from colorsys import hsv_to_rgb
import numpy as np

from .ar_state import ARSessionGate
from .recovery import FastRecovery
from .occlusion import OcclusionDetector, _warp
from .overlay import AROverlayBuilder, PALETTE
from .pose_smoothing import PoseSmoother
from .projection import ARProjector, project_points


def palette_for(count):
    colors = list(PALETTE)
    i = 0
    while len(colors) < count:
        rgb = hsv_to_rgb((i*.61803398875)%1, .7, .95)
        color = tuple(int(c*255) for c in rgb[::-1])
        if color not in colors:
            colors.append(color)
        i += 1
    return tuple(colors)


def _offline_align(frame, geometry):
    w,h = geometry["warp_width"],geometry["warp_height"]
    H = np.diag([127/(w-1),127/(h-1),1.]) @ geometry["homography_matrix"]
    gray = np.rint(frame @ np.array([.114,.587,.299])).astype(np.uint8)
    return _warp(gray,H,(128,128),"numpy")


def filter_occluded_points(points, geometry, mask):
    if points is None or not len(points):
        return points
    p = project_points(geometry["homography_matrix"],np.asarray(points).reshape(-1,2))
    h,w = mask.shape
    p *= [(w-1)/(geometry["warp_width"]-1),(h-1)/(geometry["warp_height"]-1)]
    x,y = np.rint(p).astype(int).T
    inside = (x>=0)&(x<w)&(y>=0)&(y<h)
    keep = inside.copy()
    keep[inside] &= ~mask[y[inside],x[inside]]
    return points[keep]


@dataclass
class ARFrame:
    image: np.ndarray
    output: object
    status: str
    words: tuple = ()
    identity: float | None = None
    occlusion: float | None = None
    pose_delta_px: float | None = None
    render_corners: object = None
    processing_ms: float = 0.
    redetected: bool = False
    overlay_builds: int = 0
    recovery_status: str = "NONE"
    recovery_ms: float | None = None
    recovery_prepare_ms: float | None = None
    overlay_build_ms: float | None = None


class ARPipeline:
    def __init__(self, words, *, runtime=None, backend="opencv", normalize_lighting=False):
        self.words = tuple(dict.fromkeys(str(w).strip().upper() for w in words if str(w).strip()))
        if not self.words or any(not w.isascii() or not w.isalpha() for w in self.words):
            raise ValueError("Provide at least one A-Z word")
        if runtime is None:
            from src.T4 import T4StatefulRuntime
            runtime = T4StatefulRuntime(self.words)
        self.runtime = runtime
        self.backend = backend
        self._errors = (ValueError, KeyError, TypeError, np.linalg.LinAlgError)
        if backend == "opencv":
            import cv2 as cv
            self._errors += (cv.error,)
        self.normalize_lighting = normalize_lighting
        self.gate = ARSessionGate(**({"align":_offline_align} if backend=="numpy" else {}))
        self.detector = OcclusionDetector(backend=backend)
        self.builder = AROverlayBuilder(palette=palette_for(len(self.words)))
        self.smoother = PoseSmoother(backend=backend)
        self.projector = ARProjector(backend=backend)
        self.redetection_count = 0
        self.recovery = (FastRecovery() if backend=="opencv"
                         and hasattr(runtime.tracker,"recover_from_geometry") else None)
        self._clear()

    def _clear(self):
        self.gate.reset()
        self.detector.reset()
        self.builder.clear()
        self.smoother.reset()
        self._overlay = self._solution = self._result = None
        self._session = None
        # B2_PATH_SELECTOR_LIVE
        selector = getattr(self, "b2_selector", None)
        if selector is not None:
            selector.source = None
            selector.display = None
            selector.paths = {}
            selector.selected = {}
        self.b2_can_cycle = False
        self._stable = self._weak = 0
        self._reference_error = False

    def reset(self, *, keep_recovery=False):
        if self.recovery is not None and not keep_recovery:
            self.recovery.clear()
        self.runtime.handle_tracking_loss()
        controller = self.runtime.state_controller
        controller.machine.reset()
        controller.stable_frames = controller.failed_frames = 0
        tracker = self.runtime.tracker
        if tracker.initialized and hasattr(tracker,"tracking_losses"):
            tracker.tracking_losses += 1
            tracker.recovery_start = perf_counter()
        tracker.initialized = False
        tracker.tracking_data = None
        tracker.consecutive_failures = 0
        tracker.last_detection_frame = -1000
        if hasattr(tracker, 'search_misses'):
            tracker.search_misses = 0
        self._clear()
        self.redetection_count += 1

    def close(self):
        if self.recovery is not None:
            self.recovery.close()
        self.runtime.close()

    def _current_mask(self, frame, geometry, session_id):
        if self.detector.reference is None or self.detector.session != session_id:
            return None, False
        try:
            self._result = self.detector.detect(frame,geometry,session_id=session_id)
            # ZERO_OCCLUSION_FAST_PATH
            if not self._result.mask.any():
                return None, False
            mask = self.detector.rectified_mask(self._result,geometry)
            return mask, self._result.ratio >= .02
        except self._errors:
            self._reference_error = True
            return np.full((geometry["warp_height"],geometry["warp_width"]),255,np.uint8),True

    def _try_recovery(self, frame, timestamp):
        rec = self.recovery
        if rec is not None:
            rec.poll()
        if rec is None or not rec.active(timestamp) or self.runtime.tracker.initialized:
            return
        try:
            geometry = rec.propose(frame,timestamp)
            if geometry is not None:
                rec.matched = self.runtime.tracker.recover_from_geometry(frame,geometry)
        except self._errors + (RuntimeError,):
            rec.matched = False

    def _restore_recovery(self, frame, out, timestamp):
        rec = self.recovery
        if rec is None or not rec.active(timestamp) or rec.key is None:
            return False
        if not out.geometry_valid or out.state not in {"LOCK", "READ", "TRACK"}:
            return False
        if out.new_puzzle or out.search_status in {"NEW_PUZZLE","CONFIRMING_NEW_PUZZLE"}:
            rec.clear()
            return False
        if (out.solution_valid and out.solution is not None
                and not np.array_equal(out.solution["matrix"], rec.key["solution"]["matrix"])):
            rec.clear()
            return False
        if timestamp - rec.last_verify_failure < rec.retry_interval:
            return False
        try:
            # Traditional T2 redetection is just a new pose candidate. Keep the
            # old reference and test the paper instead of throwing it away.
            if not out.tracking_good:
                canonical = rec.canonical_geometry(frame, out.geometry)
                if canonical is not None and hasattr(self.runtime.tracker, "reanchor_verified_geometry"):
                    rec.matched = self.runtime.tracker.reanchor_verified_geometry(frame, canonical)
                if not rec.matched:
                    rec.last_verify_failure = timestamp
                return False
            if not rec.verify(frame,out.geometry):
                if not rec.matched:
                    canonical = rec.canonical_geometry(frame, out.geometry)
                    if canonical is not None and hasattr(self.runtime.tracker, "reanchor_verified_geometry"):
                        rec.matched = self.runtime.tracker.reanchor_verified_geometry(frame, canonical)
                rec.last_verify_failure = timestamp
                return False
            key = rec.key
            self.gate.reset()
            self.gate.session = out.session_id
            self.gate.last_time = timestamp
            self.gate.solution = key["solution"]
            self.gate.reference = key["reference"]
            self.gate.layout = key["layout"]
            self.gate.recovered = True
            self.detector.reference = key["occlusion_reference"].copy()
            self.detector.layout = key["occlusion_layout"]
            self.detector.session = out.session_id
            self._result = self.detector.detect(frame,out.geometry,session_id=out.session_id)
            if self._result.ratio > .02:
                self.gate.reset()
                self.detector.reset()
                self._result = None
                rec.clear()
                return False
            self._solution = self.gate.solution
            self._overlay = key["overlay"]
            return True
        except self._errors:
            self.gate.reset()
            self.detector.reset()
            self._result = None
            self._solution = self._overlay = None
            rec.clear()
            return False

    def update(self, frame, timestamp=None):
        start = perf_counter()
        timestamp = start if timestamp is None else timestamp
        self._result = None
        self._reference_error = False
        self._try_recovery(frame,timestamp)
        out = self.runtime.update(frame,normalize_lighting=self.normalize_lighting,
                                  occlusion_provider=self._current_mask)
        if self._session != out.session_id:
            self._clear()
            self._session = out.session_id
            if self.recovery is not None and not self.recovery.active(timestamp):
                self.recovery.clear()
        rec = self.recovery
        if rec is not None:
            if out.new_puzzle or out.search_status in {"NEW_PUZZLE","CONFIRMING_NEW_PUZZLE"}:
                rec.clear()
        restored = self._restore_recovery(frame,out,timestamp)
        recovery_status = "SEARCHING" if rec is not None and rec.active(timestamp) else "NONE"
        recovery_ms = None
        result = self._result
        visible_mask = None if result is None or not result.mask.any() else self.detector.rectified_mask(result,out.geometry,size=128)
        trusted_before = self.gate.solution is not None and not self.gate.suspended
        def verify_identity():
            if rec is None or rec.key is None or rec.key["layout"] != self.gate.layout:
                return False
            try:
                return rec.verify(frame, out.geometry)
            except self._errors:
                return False
        decision = self.gate.update(frame,out,timestamp,occlusion_mask=visible_mask,
                                    verify_identity=verify_identity)
        self.b2_can_cycle = False
        overlay_build_ms = None
        view = frame
        rendered_words = ()
        pose = delta = None
        status = decision.status
        redetect = decision.request_redetection or self._reference_error

        try:
            if not out.geometry_valid or not out.tracking_good or out.new_puzzle:
                self.detector.reset()
                self._stable = 0
            elif result is not None:
                data = self.runtime.tracker.tracking_data
                if data is not None:
                    data["prev_points"] = filter_occluded_points(data["prev_points"],out.geometry,result.mask)

            if decision.solution is not None and not redetect:
                if self.detector.reference is None:
                    if out.frame_stable and (out.solution_valid or (
                            decision.solution.get("partial", False)
                            and getattr(out, "partial_solution", None) is not None)):
                        self._stable += 1
                    else:
                        self._stable = 0
                    if self._stable >= 3:
                        try:
                            self.detector.capture(frame,out.geometry,session_id=out.session_id)
                        except ValueError:
                            self._stable = 0
                            status = "WAIT_CLEAN_REFERENCE"
                        if self.detector.reference is not None:
                            result = self.detector.detect(frame,out.geometry,session_id=out.session_id)
                    else:
                        status = "WAIT_CLEAN_REFERENCE"
                if result is not None:
                    if self._weak >= 5:
                        redetect = True
                        status = "POSE_RECHECK"
                    else:
                        display_solution = decision.solution
                        selector = getattr(self, "b2_selector", None)

                        if selector is not None:
                            display_solution = selector.prepare(
                                decision.solution
                            )

                        if display_solution is not self._solution:
                            build_start = perf_counter()
                            self._overlay = self.builder.build(
                                out.geometry,
                                display_solution,
                                session_id=out.session_id
                            )
                            overlay_build_ms = (perf_counter()-build_start)*1000
                            self._solution = display_solution
                        pose = self.smoother.update(out.geometry,timestamp,session_id=out.session_id)
                        projected = self.projector.project(self._overlay,pose,frame.shape)
                        if result.mask.any():
                            projected = self.detector.mask_projection(result,projected,out.geometry)
                        view = self.projector.composite(frame,projected)
                        rendered_words = self._overlay.words
                        self.b2_can_cycle = True
                        delta = float(np.mean(np.linalg.norm(pose["corners"]-out.geometry["corners"],axis=1)))
                    weak = decision.identity_score is not None and decision.identity_score < .92
                    self._weak = self._weak+1 if weak and result.ratio < .02 and out.frame_stable else 0
            else:
                self.smoother.reset()
                self._stable = 0
            if decision.solution is None and not out.geometry_valid:
                self.builder.clear()
                self._solution = self._overlay = None
        except self._errors:
            redetect = True
            status = "INVALID_RENDER_GEOMETRY"
        if restored and not redetect and rendered_words:
            recovery_status = "VERIFIED"
            recovery_ms = (timestamp-rec.lost_at)*1000
            rec.successes += 1
            rec.lost_at = None
            rec.matched = False
            status = "FAST_RECOVERED"
        elif restored:
            redetect = True
            if rec is not None: rec.clear()
        # A partial reference is still a visual fingerprint of every cell.
        # Invalidate a stale snapshot when the accepted solution changes;
        # recovery must never resurrect revoked word paths.
        if (rec is not None and rec.has_reference and decision.solution is not None
                and not redetect and rec.solution_matrix is not None
                and not np.array_equal(rec.solution_matrix, decision.solution["matrix"])):
            rec.clear()
        if (rec is not None and not rec.has_reference and not redetect
                and decision.status in {"VERIFIED", "PARTIAL_VERIFIED"} and rendered_words
                and result is not None and result.ratio <= .01 and out.frame_stable):
            try:
                rec.request_capture(frame,out.geometry,self.gate,self.detector,self._overlay,timestamp)
            except self._errors:
                pass
        if redetect:
            self.b2_can_cycle = False
            view = frame
            rendered_words = ()
            keep = (rec is not None and rec.has_reference and trusted_before
                    and status in {"TRACKING_LOST","TRACKING_GAP","IDENTITY_UNCERTAIN",
                                   "EXCESSIVE_OCCLUSION","POSE_RECHECK"})
            if keep: rec.arm(timestamp)
            self.reset(keep_recovery=keep)
            pose = None
            delta = None
        return ARFrame(view.copy() if view is frame else view,out,status,rendered_words,decision.identity_score,
                       None if result is None else result.ratio,delta,
                       None if pose is None else pose["corners"],
                       (perf_counter()-start)*1000,redetect,self.builder.build_count,
                       recovery_status,recovery_ms,None if rec is None else rec.prepare_ms,overlay_build_ms)
