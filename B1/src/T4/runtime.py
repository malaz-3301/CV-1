from .partial_preview import PartialWordPreview
from .recognition_stability import ShortGapVotes
from .recognition_stability import grid_signature, identity_agreement
from dataclasses import dataclass, replace
from time import perf_counter
import copy
import cv2
import numpy as np
from .settings import (
    H_WORDS,
    SM_MAX_OCCLUSION
)
from src.B1.recognition import reader_for
from .state import (
    TrackingState,
    StateMachine,
    T4IntegratedStateController
)
from .geometry import (
    measure_grid_geometry,
    validate_geometry_corners,
    calculate_perspective_distortion,
    calculate_edge_lengths,
    calculate_projected_cell_sizes,
    calculate_rotation_angle
)
from .tracking import (
    create_grid_mask,
    detect_tracking_points,
    track_points,
    estimate_homography,
    evaluate_tracking_quality,
    spatial_distribution_ok,
    calculate_blur_score,
    evaluate_frame_stability,
    calculate_point_motion,
    initialize_tracking_from_t2,
    update_t2_tracking_geometry,
    IntegratedT2T4Tracker
)
from .recognition import (
    protect_occluded_cells,
    normalize_illumination,
    validate_illumination_image,
    estimate_illumination_background,
    enhance_local_contrast,
    validate_t3_dynamic_geometry,
    prepare_dynamic_t3_grid,
    T4OrientationAdapter,
    T4RecognitionResult,
    T4CharacterRecognitionAdapter,
    evaluate_recognition_gate,
    h_calculate_cell_visibility
)
from .stability import (
    TemporalVoter,
    MatrixStabilityMonitor,
    T4TemporalRecognitionController
)
from .session import (
    MatrixChangeDetector,
    is_e_complete_matrix,
    compare_e_matrices,
    T4PuzzleReplacementMonitor,
    T4PuzzleSessionManager,
    T4MatrixChangeController
)
from .search import (
    T4WordSearchAdapter,
    validate_search_matrix,
    T4SolutionCache,
    T4ConditionalWordSearch
)
from .async_recognition import (
    create_recognition_job,
    T4RecognitionJob,
    T4AsyncRecognitionResult,
    T4BackgroundRecognitionWorker,
    T4AsyncRecognitionController
)


@dataclass
class T4IntegratedOutput:
    frame_id: int
    session_id: int
    tracking_good: bool = False
    geometry_valid: bool = False
    frame_stable: bool = False
    recognition_submitted: bool = False
    recognition_accepted: bool = False
    consensus_available: bool = False
    matrix_stable: bool = False
    new_puzzle: bool = False
    geometry: object = None
    matrix: object = None
    confidence: object = None
    solution: object = None
    solution_valid: bool = False
    full_detection: bool = False
    occlusion_ratio: float = 0.0
    recognition_status: str = 'NOT_STARTED'
    search_status: str = 'NOT_STARTED'
    processing_ms: float = 0.0
    reason: str = ''
    reading_matrix: object = None
    periodic_anchor_check: bool = False
    vote_count: int = 0
    consensus_known_cells: int | None = None
    stability_count: int = 0
    vote_resume: str = 'NONE'
    state: str = 'SEARCH'
    partial_solution: object = None


class T4StatefulRuntime:
    def __init__(self, words=H_WORDS):
        self.words = tuple(words)
        from src.B1.alphabet import language_of_words
        self.language = language_of_words(self.words)
        if self.language == "ar":
            from src.B1.grid import detect_arabic_grid
            self.tracker = IntegratedT2T4Tracker(detector=detect_arabic_grid)
        else:
            self.tracker = IntegratedT2T4Tracker()
        self.temporal = T4TemporalRecognitionController(accumulate_arabic=self.language=="ar")
        self.partial = PartialWordPreview(self.words)
        self.orientation = T4OrientationAdapter(reader_for(self.words))
        self.change = T4MatrixChangeController(self.temporal, self.orientation)
        self.search = T4ConditionalWordSearch(self.words)
        self.async_reader = T4AsyncRecognitionController(self.words, max_age_ms=3500 if self.language == "ar" else 1500)
        self.frame_id = 0
        self.active = False
        self.solution = None
        self.stable_matrix = None
        self.confidence = None
        self.pending_visibility = None
        self.pending_signature = None
        self.last_output = None
        self.was_stable = False
        self.closed = False
        self.stats = {
            'total_frames': 0,
            'valid_geometry_frames': 0,
            'stable_frames': 0,
            'recognition_submissions': 0,
            'accepted_readings': 0,
            'consensus_results': 0,
            'stable_matrices': 0,
            'new_puzzles': 0,
            'session_starts': 0,
            'session_losses': 0,
            'search_requests': 0,
            'successful_searches': 0,
            'failed_searches': 0,
            'occlusion_protected_readings': 0,
            'illumination_submissions': 0
        }
        self.processing_times = []
        self._retention_started_at = None
        self.vote_evidence = ShortGapVotes()
        self.state_controller = T4IntegratedStateController()
        self.state_frame_counts = {state.name: 0 for state in TrackingState}
        self.state_records = []
        self.state_gate_rejections = 0

    @property
    def session_id(self):
        return self.change.session.session_id

    @property
    def current_state(self):
        return self.state_controller.state

    def clear_output(self):
        self._retention_started_at = None
        self.solution = None
        self.stable_matrix = None
        self.confidence = None

    def synchronize_session(self):
        self.partial.reset()
        self.vote_evidence.reset()
        self.async_reader.start_session(self.session_id)
        self.search.start_session(self.session_id)
        self.pending_visibility = None
        self.clear_output()
        self.active = True
        self.stats['session_starts'] += 1

    def start_session(self):
        if not self.change.session.active:
            self.change.handle_tracking_recovery()
        self.synchronize_session()

    def handle_tracking_loss(self):
        self.partial.reset()
        self.vote_evidence.reset()
        if not self.active:
            return
        self.change.handle_tracking_loss()
        self.async_reader.tracking_lost()
        self.search.tracking_lost()
        self.pending_visibility = None
        self.clear_output()
        self.was_stable = False
        self.active = False
        self.stats['session_losses'] += 1

    def handle_instability(self, preserve_votes=False):
        # A pause is not new OCR evidence. Preserve the preview only when
        # the same-paper short-gap vote gate can verify it on resumption.
        if not preserve_votes:
            self.partial.reset()
        if self.was_stable:
            self.async_reader.invalidate(preserve_orientation=preserve_votes)
            if preserve_votes:
                self.temporal.monitor.invalidate_candidate()
            else:
                self.temporal.reset()
            self.change.replacement.clear_candidate()
            self.pending_visibility = None
        self.was_stable = False

    def process_recognition(self, recognition, frame_id, session_id, output, cell_visibility=None):
        if not self.active:
            return
        if not self.change.session.accepts_result(session_id, frame_id):
            return
        if cell_visibility is not None:
            protected_matrix = protect_occluded_cells(recognition.matrix, cell_visibility)
            if np.any(protected_matrix != recognition.matrix):
                self.stats['occlusion_protected_readings'] += 1
            known = int(np.count_nonzero(protected_matrix != '?'))
            recognition = replace(
                recognition,
                matrix=protected_matrix,
                recognized_cells=known,
                unknown_cells=protected_matrix.size - known,
                recognition_ratio=known / protected_matrix.size
            )
        temporal = self.temporal.update(recognition, frame_id=frame_id, stable=True)
        if not temporal['accepted']:
            return
        output.recognition_accepted = True
        output.reading_matrix = recognition.matrix.copy()
        output.vote_count = self.temporal.voter.get_frame_count()
        output.stability_count = self.temporal.monitor.stable_count
        if temporal['consensus'] is not None:
            output.consensus_known_cells = int(np.count_nonzero(temporal['consensus'] != '?'))
        self.stats['accepted_readings'] += 1
        output.consensus_available = temporal['consensus_available']
        if temporal['consensus_available']:
            self.stats['consensus_results'] += 1
            output.confidence = temporal['confidence']
        matrix = temporal['stable_matrix']
        matrix_is_current = temporal['matrix_stable'] and matrix is not None and (temporal['consensus'] is not None) and np.array_equal(matrix, temporal['consensus'])
        output.matrix_stable = matrix_is_current
        if not matrix_is_current:
            self.partial.update(temporal['consensus'])
            self.change.replacement.clear_candidate()
            consensus = temporal['consensus']
            raw = recognition.matrix
            previous = self.stable_matrix
            retain = False
            if self.active and self.solution is not None and (previous is not None) and (consensus is not None) and (consensus.shape == previous.shape) and (raw.shape == previous.shape) and output.geometry_valid and output.tracking_good and output.frame_stable:
                retain = np.mean(consensus == previous) >= 0.98 and np.mean(raw == previous) >= 0.98
            now = perf_counter()
            if retain:
                if self._retention_started_at is None:
                    self._retention_started_at = now
                if now - self._retention_started_at <= 0.5:
                    output.search_status = 'RETAINED_VERIFIED_SOLUTION'
                    return
            self.clear_output()
            output.search_status = 'WAITING_FOR_STABILITY'
            return
        self.partial.reset()
        self._retention_started_at = None
        self.stats['stable_matrices'] += 1
        self.process_stable_matrix(matrix, frame_id, session_id, output)
        if not output.new_puzzle:
            self.confidence = temporal['confidence'].copy()

    def process_stable_matrix(self, matrix, frame_id, session_id, output):
        decision = self.change.update(matrix=matrix, frame_id=frame_id, session_id=session_id, stable=True)
        output.reason = decision['reason']
        if decision['new_puzzle']:
            self.stats['new_puzzles'] += 1
            self.synchronize_session()
            output.session_id = self.session_id
            output.new_puzzle = True
            output.matrix_stable = False
            output.consensus_available = False
            output.confidence = None
            output.search_status = 'NEW_PUZZLE'
            return
        if decision['reason'] == 'Confirming New Puzzle':
            self.clear_output()
            output.search_status = 'CONFIRMING_NEW_PUZZLE'
            return
        if decision['reason'] == 'Stale or Duplicate Result':
            output.search_status = 'STALE_RESULT'
            return
        if not is_e_complete_matrix(matrix):
            self.clear_output()
            output.search_status = 'INCOMPLETE_MATRIX'
            return
        if decision['should_search']:
            self.stats['search_requests'] += 1
        result = self.search.process(
            matrix=matrix,
            stable=True,
            should_search=decision['should_search'],
            session_id=session_id,
            frame_id=frame_id
        )
        output.search_status = result['status']
        if decision['should_search']:
            success = result['search_success']
            self.change.complete_search(session_id=session_id, request_id=decision['request_id'], success=success)
            if success:
                self.stats['successful_searches'] += 1
            else:
                self.stats['failed_searches'] += 1
        if result['solution'] is not None:
            self.solution = result['solution']
            self.stable_matrix = matrix.copy()
        else:
            self.clear_output()

    def update(self, frame, occlusion_mask=None, normalize_lighting=False, occlusion_provider=None):
        if self.closed:
            raise RuntimeError('Runtime is closed')
        start = perf_counter()
        self.frame_id += 1
        self.stats['total_frames'] += 1
        output = T4IntegratedOutput(frame_id=self.frame_id, session_id=self.session_id)
        tracking = self.tracker.update(frame)
        geometry = self.tracker.get_geometry()
        output.tracking_good = tracking['tracking_good']
        output.geometry_valid = tracking['geometry_valid']
        output.full_detection = tracking['full_detection']
        output.periodic_anchor_check = tracking.get('drift_check', 'NOT_DUE') != 'NOT_DUE'
        output.geometry = geometry
        output.reason = tracking['reason']
        defer_reading = False
        if occlusion_provider is not None and output.geometry_valid and output.tracking_good:
            occlusion_mask, defer_reading = occlusion_provider(frame, geometry, self.session_id)
        allowed, reason = evaluate_recognition_gate(tracking, geometry)
        visibility = None
        if occlusion_mask is not None and output.geometry_valid and (geometry is not None):
            visibility = h_calculate_cell_visibility(occlusion_mask, geometry)
            output.occlusion_ratio = float(np.mean(1.0 - visibility))
            if output.occlusion_ratio > SM_MAX_OCCLUSION:
                allowed = False
                reason = 'Excessive Occlusion'
        if defer_reading and allowed:
            allowed, reason = (False, 'AR Occlusion: Reading Deferred')
        output.frame_stable = allowed
        self.state_controller.begin_frame(
            geometry_valid=output.geometry_valid,
            tracking_good=output.tracking_good,
            stable=allowed,
            tracker_initialized=self.tracker.initialized
        )
        if not output.geometry_valid:
            self.vote_evidence.reset()
            self.handle_tracking_loss()
            self.clear_output()
            self.async_reader.poll(current_stable=False)
            output.recognition_status = 'INVALID_GEOMETRY'
            return self.finalize(output, start)
        self.stats['valid_geometry_frames'] += 1
        if not self.active:
            self.start_session()
        output.session_id = self.session_id
        state_allowed = self.state_controller.recognition_allowed()
        if not allowed or not state_allowed:
            preserve = state_allowed and output.tracking_good and (not output.full_detection or output.periodic_anchor_check) and (reason in {
                'Excessive Motion',
                'Motion Blur Detected',
                'Unstable Frame',
                'AR Occlusion: Reading Deferred',
                'Excessive Occlusion'
            }) and self.vote_evidence.pause(start, self.session_id)
            if not preserve and self.vote_evidence.paused_at is not None:
                self.async_reader.invalidate()
            self.handle_instability(preserve_votes=preserve)
            if not preserve:
                self.vote_evidence.reset()
                self.temporal.reset()
            output.vote_resume = 'PAUSED' if preserve else 'CLEARED'
            self.clear_output()
            self.async_reader.poll(current_stable=False)
            if not state_allowed:
                self.state_gate_rejections += 1
                output.recognition_status = 'BLOCKED_BY_STATE_' + self.current_state.name
            else:
                output.recognition_status = reason
            if self.current_state == TrackingState.TRACK:
                self.state_controller.finish_frame(solution_valid=False, stable=False)
            return self.finalize(output, start)
        if self.vote_evidence.paused_at is not None:
            try:
                signature = grid_signature(frame, geometry)
                keep = self.vote_evidence.resume(signature, start, self.session_id)
            except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError):
                keep = False
                self.vote_evidence.reset()
            output.vote_resume = 'RETAINED' if keep else 'CLEARED'
            if not keep:
                self.partial.reset()
                self.temporal.reset()
                self.async_reader.invalidate()
                self.pending_visibility = None
        self.was_stable = True
        self.stats['stable_frames'] += 1
        result, status = self.async_reader.poll(current_stable=True)
        output.recognition_status = status
        previous_matrix = self.stable_matrix.copy() if self.stable_matrix is not None else None
        if result is not None:
            snapshot_visibility = self.pending_visibility
            self.pending_visibility = None
            same_paper = True
            if self.language == "ar":
                try:
                    same_paper = self.pending_signature is not None and identity_agreement(self.pending_signature, grid_signature(frame, geometry)) >= .90
                except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError):
                    same_paper = False
            if not same_paper:
                self.handle_tracking_loss()
                self.tracker.initialized = False
                output.new_puzzle = True
                output.search_status = 'NEW_PUZZLE'
                return self.finalize(output, start)
            self.process_recognition(
                result.recognition,
                result.frame_id,
                result.session_id,
                output,
                cell_visibility=snapshot_visibility
            )
            if output.recognition_accepted and (not output.new_puzzle):
                if self.vote_evidence.reference is None or self.vote_evidence.session != self.session_id:
                    try:
                        self.vote_evidence.remember(grid_signature(frame, geometry), self.session_id)
                    except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError):
                        self.vote_evidence.reset()
            if output.new_puzzle:
                self.vote_evidence.reset()
        if not self.async_reader.is_busy():
            self.pending_visibility = None
        matrix_changed = previous_matrix is not None and self.stable_matrix is not None and (not np.array_equal(previous_matrix, self.stable_matrix))
        solution_available = self.solution is not None and self.stable_matrix is not None and self.active and (not output.new_puzzle)
        self.state_controller.finish_frame(
            solution_valid=solution_available,
            new_puzzle=output.new_puzzle,
            matrix_changed=matrix_changed,
            stable=allowed
        )
        if self.state_controller.recognition_allowed():
            # Keep initial READ responsive; reduce CPU contention once Arabic is solved.
            # Continue checking for a changed puzzle; do not disable recognition.
            if self.language == "ar":
                # Leave time for video processing while continuing to refresh evidence.
                self.async_reader.min_interval = (30 if solution_available and self.current_state == TrackingState.TRACK
                                                  else 18 if self.partial.solution is not None and self.partial.solution['found_words'] > 0
                                                  else 8)
                # Maintain fresh independent observations while reserving CPU
                # for LK and AR after a verified preview/full solution.
                self.async_reader.cooldown_s = .20 if solution_available or (self.partial.solution is not None and self.partial.solution['found_words'] > 0) else .05
            submitted, status = self.async_reader.submit(
                frame,
                geometry,
                tracking,
                frame_id=self.frame_id,
                normalize_lighting=normalize_lighting
            )
            output.recognition_submitted = submitted
            if submitted:
                self.pending_visibility = visibility.copy() if visibility is not None else None
                if self.language == "ar":
                    try:
                        self.pending_signature = grid_signature(frame, geometry)
                    except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError):
                        self.pending_signature = None
                self.stats['recognition_submissions'] += 1
                if normalize_lighting:
                    self.stats['illumination_submissions'] += 1
            if not output.recognition_accepted:
                output.recognition_status = status
        return self.finalize(output, start)

    def finalize(self, output, start):
        if self._retention_started_at is not None and perf_counter() - self._retention_started_at > 0.5:
            self.clear_output()
            self.state_controller.finish_frame(solution_valid=False, stable=output.frame_stable)
        output.session_id = self.session_id
        if self.active and output.geometry_valid and output.frame_stable and (self.solution is not None) and (self.stable_matrix is not None):
            output.solution = copy.deepcopy(self.solution)
            output.matrix = self.stable_matrix.copy()
            output.solution_valid = True
            if self.confidence is not None:
                output.confidence = self.confidence.copy()
        output.processing_ms = (perf_counter() - start) * 1000
        self.processing_times.append(output.processing_ms)
        self.last_output = output
        output.state = self.current_state.name
        if self.current_state != TrackingState.TRACK or not output.geometry_valid or (not output.frame_stable):
            output.solution = None
            output.matrix = None
            output.confidence = None
            output.solution_valid = False
        # A partial preview is intentionally separate from a complete,
        # session-confirmed solution; do not promote T4 to TRACK for it.
        if (self.active and output.geometry_valid and output.tracking_good
                and output.frame_stable and output.state in {'READ', 'TRACK'}
                and not output.solution_valid and not output.new_puzzle
                and output.search_status in {'NOT_STARTED', 'WAITING_FOR_STABILITY'}):
            output.partial_solution = copy.deepcopy(self.partial.solution)
        self.state_frame_counts[output.state] += 1
        self.state_records.append({
            'frame_id': output.frame_id,
            'session_id': output.session_id,
            'state': output.state,
            'geometry_valid': output.geometry_valid,
            'tracking_good': output.tracking_good,
            'frame_stable': output.frame_stable,
            'recognition_submitted': output.recognition_submitted,
            'recognition_accepted': output.recognition_accepted,
            'solution_valid': output.solution_valid,
            'new_puzzle': output.new_puzzle,
            'full_detection': output.full_detection,
            'processing_ms': output.processing_ms,
            'recognition_status': output.recognition_status,
            'search_status': output.search_status
        })
        return output

    def get_statistics(self):
        return {
            **self.stats,
            'actual_word_searches': self.search.executed_searches,
            'cached_solutions': self.search.reused_solutions,
            'skipped_searches': self.search.skipped_searches,
            'full_detection_count': self.tracker.full_detection_count,
            'full_detection_rate': self.tracker.full_detection_count / max(1, self.stats['total_frames']),
            'fast_detection_count': self.tracker.fast_detection_count,
            'full_resolution_count': self.tracker.full_resolution_count,
            'median_processing_ms': float(np.median(self.processing_times)) if self.processing_times else None,
            'asynchronous': self.async_reader.get_statistics(),
            'current_state': self.current_state.name,
            'state_frame_counts': self.state_frame_counts.copy(),
            'state_gate_rejections': self.state_gate_rejections,
            'state_transitions': len(self.state_controller.transition_history)
        }

    def close(self):
        if not self.closed:
            self.handle_tracking_loss()
            self.async_reader.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


T4IntegratedRuntime = T4StatefulRuntime
