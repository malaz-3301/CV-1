from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event
from time import perf_counter

import numpy as np

from src.B1.recognition import reader_for
from .settings import G_MAX_RESULT_AGE_MS, G_MAX_WORKERS, G_MIN_READ_INTERVAL
from .recognition import (T4CharacterRecognitionAdapter, T4OrientationAdapter,
                          evaluate_recognition_gate, prepare_dynamic_t3_grid, validate_t3_dynamic_geometry)


@dataclass
class T4RecognitionJob:
    session_id: int
    generation_id: int
    frame_id: int
    frame: np.ndarray
    geometry: dict
    submitted_at: float
    normalize_lighting: bool = False
    orientation_generation: int | None = None
    cancel: Event = field(default_factory=Event)


@dataclass
class T4AsyncRecognitionResult:
    session_id: int
    generation_id: int
    frame_id: int
    success: bool
    recognition: object
    submitted_at: float
    completed_at: float
    extraction_ms: float
    orientation_ms: float
    recognition_ms: float
    total_ms: float
    error: str = ""


def create_recognition_job(frame, geometry, session_id, generation_id, frame_id,
                           normalize_lighting=False, orientation_generation=None):
    validate_t3_dynamic_geometry(geometry)
    keys = ("grid_rows", "grid_columns", "warp_width", "warp_height",
            "row_boundaries", "column_boundaries", "homography_matrix")
    snapshot = {key: geometry[key].copy() if isinstance(geometry[key], np.ndarray) else geometry[key]
                for key in keys}
    return T4RecognitionJob(session_id, generation_id, frame_id, frame.copy(), snapshot,
                            perf_counter(), normalize_lighting, orientation_generation)


class T4BackgroundRecognitionWorker:
    def __init__(self, words):
        self.words = tuple(words)
        self.reader = reader_for(self.words)
        self.orientation = T4OrientationAdapter(self.reader)
        self.recognizer = T4CharacterRecognitionAdapter(self.reader, self.orientation)
        self.active_identity = None

    def execute(self, job):
        started = perf_counter()
        extraction_ms = orientation_ms = recognition_ms = 0.
        recognition, error = None, ""
        cancelled = job.cancel.is_set
        try:
            if cancelled():
                raise RuntimeError("Recognition cancelled")
            identity = (job.session_id, job.generation_id if job.orientation_generation is None
                        else job.orientation_generation)
            if identity != self.active_identity:
                self.orientation.invalidate()
                self.active_identity = identity
            extraction_start = perf_counter()
            grid, _ = prepare_dynamic_t3_grid(job.frame, job.geometry, job.normalize_lighting)
            extraction_ms = (perf_counter() - extraction_start) * 1000
            if cancelled():
                raise RuntimeError("Recognition cancelled")
            orientation_start = perf_counter()
            needs_orientation = not self.orientation.is_resolved() or self.orientation.grid_shape != (grid.rows, grid.cols)
            trial = self.orientation.resolve(grid, self.words, cancelled=cancelled)
            orientation_ms = (perf_counter() - orientation_start) * 1000
            if trial.winner is None or cancelled():
                raise RuntimeError("Orientation unresolved or recognition cancelled")
            recognition_start = perf_counter()
            recognition = self.recognizer.recognize(grid, trial.winner.candidates if needs_orientation else None,
                                                    cancelled=cancelled)
            if cancelled():
                raise RuntimeError("Recognition cancelled")
            recognition_ms = (perf_counter() - recognition_start) * 1000
        except Exception as exc:
            recognition, error = None, str(exc)
        completed = perf_counter()
        return T4AsyncRecognitionResult(job.session_id, job.generation_id, job.frame_id,
                                         recognition is not None, recognition, job.submitted_at, completed,
                                         extraction_ms, orientation_ms, recognition_ms,
                                         (completed - started) * 1000, error)


class T4AsyncRecognitionController:
    def __init__(self, words, min_interval=G_MIN_READ_INTERVAL, max_age_ms=G_MAX_RESULT_AGE_MS, worker=None):
        self.worker = worker if worker is not None else T4BackgroundRecognitionWorker(words)
        self.executor = ThreadPoolExecutor(max_workers=G_MAX_WORKERS)
        self.future = self.job = self.active_session = None
        self.generation_id = self.orientation_generation = 0
        self.last_submitted_frame = self.last_accepted_frame = -1
        self.min_interval, self.max_age_ms = min_interval, max_age_ms
        self.closed = False
        self.cooldown_s = 0.0
        self.last_completed_at = -float("inf")
        self.stats = dict.fromkeys(("submission_attempts", "submitted_jobs", "busy_skips",
                                    "interval_skips", "gate_rejections", "inactive_rejections",
                                    "completed_jobs", "accepted_results", "stale_results", "expired_results",
                                    "failed_results", "unstable_result_rejections", "cancelled_jobs",
                                    "maximum_pending_jobs"), 0)
        self.worker_times, self.result_ages, self.submission_times = [], [], []

    def start_session(self, session_id):
        self.invalidate()
        self.active_session = session_id
        self.last_submitted_frame = self.last_accepted_frame = -1
        self.last_completed_at = -float("inf")

    def invalidate(self, preserve_orientation=False):
        self.generation_id += 1
        if not preserve_orientation:
            self.orientation_generation += 1
        if self.job is not None:
            self.job.cancel.set()
        if self.future is not None and self.future.cancel():
            self.stats["cancelled_jobs"] += 1
            self.future = self.job = None

    def tracking_lost(self):
        self.invalidate()
        self.active_session = None
        self.last_submitted_frame = self.last_accepted_frame = -1

    def is_busy(self):
        return self.future is not None

    def submit(self, frame, geometry, tracking_result, frame_id, normalize_lighting=False):
        started = perf_counter()
        self.stats["submission_attempts"] += 1
        if self.closed or self.active_session is None:
            self.stats["inactive_rejections"] += 1
            return False, "INACTIVE_SESSION"
        if self.is_busy():
            self.stats["busy_skips"] += 1
            return False, "WORKER_BUSY"
        if self.last_submitted_frame >= 0 and (frame_id <= self.last_submitted_frame or
                                               frame_id - self.last_submitted_frame < self.min_interval):
            self.stats["interval_skips"] += 1
            return False, "READ_INTERVAL"
        if started - self.last_completed_at < self.cooldown_s:
            self.stats["interval_skips"] += 1
            return False, "READ_INTERVAL"
        allowed, reason = evaluate_recognition_gate(tracking_result, geometry)
        if not allowed:
            self.stats["gate_rejections"] += 1
            return False, reason
        self.job = create_recognition_job(frame, geometry, self.active_session, self.generation_id,
                                          frame_id, normalize_lighting, self.orientation_generation)
        self.future = self.executor.submit(self.worker.execute, self.job)
        self.last_submitted_frame = frame_id
        self.stats["submitted_jobs"] += 1
        self.stats["maximum_pending_jobs"] = 1
        self.submission_times.append((perf_counter() - started) * 1000)
        return True, "JOB_SUBMITTED"

    def poll(self, current_stable=True):
        if self.future is None:
            return None, "NO_PENDING_JOB"
        if not self.future.done():
            return None, "WORKER_BUSY"
        future, self.future, self.job = self.future, None, None
        self.stats["completed_jobs"] += 1
        self.last_completed_at = perf_counter()
        try:
            result = future.result()
        except Exception:
            self.stats["failed_results"] += 1
            return None, "WORKER_EXCEPTION"
        if (self.active_session is None or result.session_id != self.active_session or
                result.generation_id != self.generation_id or result.frame_id <= self.last_accepted_frame):
            self.stats["stale_results"] += 1
            return None, "STALE_RESULT"
        if not result.success:
            self.stats["failed_results"] += 1
            return None, "RECOGNITION_FAILED"
        age = (perf_counter() - result.submitted_at) * 1000
        if age > self.max_age_ms:
            self.stats["expired_results"] += 1
            return None, "EXPIRED_RESULT"
        if not current_stable:
            self.stats["unstable_result_rejections"] += 1
            return None, "CURRENT_FRAME_UNSTABLE"
        self.last_accepted_frame = result.frame_id
        self.stats["accepted_results"] += 1
        self.worker_times.append(result.total_ms)
        self.result_ages.append(age)
        return result, "RESULT_ACCEPTED"

    def get_statistics(self):
        return dict(self.stats, median_worker_ms=_median(self.worker_times),
                    median_result_age_ms=_median(self.result_ages),
                    median_submission_ms=_median(self.submission_times))

    def close(self):
        if not self.closed:
            self.tracking_lost()
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.future = self.job = None
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _median(values):
    return float(np.median(values)) if values else None
