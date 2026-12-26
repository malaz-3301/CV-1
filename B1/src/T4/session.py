from src.B1.alphabet import SUPPORTED
import numpy as np
from .settings import (
    E_NEW_PUZZLE_CHANGE_RATIO,
    E_NEW_PUZZLE_CONFIRMATIONS,
    MIN_CHANGED_CELLS,
    UNKNOWN_CHARACTER
)


class MatrixChangeDetector:

    def __init__(self, min_changed_cells=MIN_CHANGED_CELLS):
        if min_changed_cells < 1:
            raise ValueError('Invalid change threshold')
        self.min_changed_cells = min_changed_cells
        self.last_solved_matrix = None
        self.solve_count = 0

    def reset(self):
        self.last_solved_matrix = None
        self.solve_count = 0

    def validate_matrix(self, matrix):
        matrix = np.asarray(matrix, dtype=str)
        if matrix.ndim != 2:
            raise ValueError('Invalid matrix dimensions')
        rows, cols = matrix.shape
        if rows != cols or not 8 <= rows <= 16:
            raise ValueError('Invalid grid dimensions')
        matrix = np.char.upper(matrix)
        valid_characters = set((SUPPORTED + "?"))
        if not all((char in valid_characters for char in matrix.flat)):
            raise ValueError('Invalid character')
        return matrix

    def evaluate(self, matrix, stable=True):
        result = {
            'should_search': False,
            'changed': False,
            'changed_cells': 0,
            'change_ratio': 0.0,
            'reason': 'Unknown'
        }
        if matrix is None:
            result['reason'] = 'Missing Matrix'
            return result
        if not stable:
            result['reason'] = 'Unstable Matrix'
            return result
        matrix = self.validate_matrix(matrix)
        if np.any(matrix == UNKNOWN_CHARACTER):
            result['reason'] = 'Incomplete Matrix'
            return result
        if self.last_solved_matrix is None:
            result.update({'should_search': True, 'changed': True, 'reason': 'First Stable Matrix'})
            return result
        if matrix.shape != self.last_solved_matrix.shape:
            result.update({
                'should_search': True,
                'changed': True,
                'changed_cells': None,
                'change_ratio': None,
                'reason': 'Grid Size Changed'
            })
            return result
        difference = matrix != self.last_solved_matrix
        changed_cells = int(np.count_nonzero(difference))
        change_ratio = changed_cells / matrix.size
        changed = changed_cells >= self.min_changed_cells
        result.update({
            'should_search': changed,
            'changed': changed,
            'changed_cells': changed_cells,
            'change_ratio': float(change_ratio),
            'reason': 'Matrix Changed' if changed else 'Matrix Unchanged'
        })
        return result

    def mark_solved(self, matrix):
        matrix = self.validate_matrix(matrix)
        if np.any(matrix == UNKNOWN_CHARACTER):
            raise ValueError('Cannot save incomplete matrix')
        self.last_solved_matrix = matrix.copy()
        self.solve_count += 1

    def get_last_solved_matrix(self):
        if self.last_solved_matrix is None:
            return None
        return self.last_solved_matrix.copy()


def is_e_complete_matrix(matrix):
    if not isinstance(matrix, np.ndarray):
        return False
    if matrix.ndim != 2:
        return False
    rows, cols = matrix.shape
    if rows != cols or not 8 <= rows <= 16:
        return False
    return bool(np.all(np.isin(matrix, list(SUPPORTED))))


def compare_e_matrices(reference, current):
    result = {'valid': False, 'shape_changed': False, 'changed_cells': 0, 'change_ratio': None}
    if not is_e_complete_matrix(reference):
        return result
    if not is_e_complete_matrix(current):
        return result
    result['valid'] = True
    if reference.shape != current.shape:
        result['shape_changed'] = True
        return result
    changed_cells = int(np.count_nonzero(reference != current))
    result['changed_cells'] = changed_cells
    result['change_ratio'] = changed_cells / reference.size
    return result


class T4PuzzleReplacementMonitor:

    def __init__(self):
        self.reset()

    def reset(self):
        self.reference = None
        self.candidate = None
        self.confirmation_count = 0
        self.last_frame_id = None

    def set_reference(self, matrix):
        if not is_e_complete_matrix(matrix):
            raise ValueError('Invalid reference matrix')
        self.reference = matrix.copy()
        self.candidate = None
        self.confirmation_count = 0

    def clear_candidate(self):
        self.candidate = None
        self.confirmation_count = 0

    def update(self, matrix, frame_id, stable=True):
        result = {
            'candidate_detected': False,
            'new_puzzle': False,
            'confirmation_count': 0,
            'change_ratio': None,
            'shape_changed': False,
            'reason': None
        }
        if self.last_frame_id is not None and frame_id <= self.last_frame_id:
            result['reason'] = 'Duplicate or Old Frame'
            return result
        self.last_frame_id = frame_id
        if not stable:
            self.clear_candidate()
            result['reason'] = 'Unstable Observation'
            return result
        if not is_e_complete_matrix(matrix):
            self.clear_candidate()
            result['reason'] = 'Incomplete Matrix'
            return result
        if self.reference is None:
            result['reason'] = 'No Reference Puzzle'
            return result
        comparison = compare_e_matrices(self.reference, matrix)
        ratio = comparison['change_ratio']
        shape_changed = comparison['shape_changed']
        result['change_ratio'] = ratio
        result['shape_changed'] = shape_changed
        replacement_candidate = shape_changed or (ratio is not None and ratio >= E_NEW_PUZZLE_CHANGE_RATIO)
        if not replacement_candidate:
            self.clear_candidate()
            result['reason'] = 'Same Puzzle'
            return result
        result['candidate_detected'] = True
        if self.candidate is not None and np.array_equal(self.candidate, matrix):
            self.confirmation_count += 1
        else:
            self.candidate = matrix.copy()
            self.confirmation_count = 1
        result['confirmation_count'] = self.confirmation_count
        result['new_puzzle'] = self.confirmation_count >= E_NEW_PUZZLE_CONFIRMATIONS
        result['reason'] = 'New Puzzle Confirmed' if result['new_puzzle'] else 'Confirming New Puzzle'
        return result


class T4PuzzleSessionManager:

    def __init__(self, temporal_controller, orientation_adapter):
        self.temporal_controller = temporal_controller
        self.orientation_adapter = orientation_adapter
        self.session_id = 0
        self.active = False
        self.last_reason = 'Not Started'
        self.last_accepted_frame_id = None
        self.session_history = []

    def invalidate_orientation(self):
        self.orientation_adapter.correction_degrees = None
        self.orientation_adapter.grid_shape = None

    def start_session(self, reason='Initial Puzzle'):
        self.session_id += 1
        self.active = True
        self.last_reason = reason
        self.last_accepted_frame_id = None
        self.temporal_controller.reset()
        self.invalidate_orientation()
        self.session_history.append({'session_id': self.session_id, 'reason': reason})
        return self.session_id

    def invalidate_session(self, reason='Tracking Lost'):
        self.active = False
        self.last_reason = reason
        self.last_accepted_frame_id = None
        self.temporal_controller.reset()
        self.invalidate_orientation()

    def accepts_result(self, session_id, frame_id):
        if not self.active:
            return False
        if session_id != self.session_id:
            return False
        if self.last_accepted_frame_id is not None and frame_id <= self.last_accepted_frame_id:
            return False
        return True

    def mark_result_accepted(self, session_id, frame_id):
        if not self.accepts_result(session_id, frame_id):
            return False
        self.last_accepted_frame_id = frame_id
        return True


class T4MatrixChangeController:

    def __init__(self, temporal_controller, orientation_adapter):
        self.session = T4PuzzleSessionManager(temporal_controller, orientation_adapter)
        self.detector = MatrixChangeDetector()
        self.replacement = T4PuzzleReplacementMonitor()
        self.pending_matrix = None
        self.pending_request_id = None
        self.request_counter = 0
        self.last_frame_id = None
        self.search_requests = 0
        self.completed_searches = 0
        self.skipped_searches = 0
        self.new_puzzle_count = 0
        self.session.start_session()

    def clear_pending(self):
        self.pending_matrix = None
        self.pending_request_id = None

    def start_fresh_session(self, reason):
        self.clear_pending()
        self.detector = MatrixChangeDetector()
        self.replacement.reset()
        self.last_frame_id = None
        return self.session.start_session(reason)

    def handle_tracking_loss(self):
        self.clear_pending()
        self.detector = MatrixChangeDetector()
        self.replacement.reset()
        self.last_frame_id = None
        self.session.invalidate_session('Tracking Lost')

    def handle_tracking_recovery(self):
        return self.start_fresh_session('Tracking Recovered')

    def update(self, matrix, frame_id, session_id, stable=True):
        output = {
            'should_search': False,
            'new_puzzle': False,
            'session_id': self.session.session_id,
            'request_id': None,
            'matrix': None,
            'reason': None
        }
        if not self.session.accepts_result(session_id, frame_id):
            output['reason'] = 'Stale or Duplicate Result'
            return output
        self.session.mark_result_accepted(session_id, frame_id)
        if not stable:
            self.replacement.clear_candidate()
            self.skipped_searches += 1
            output['reason'] = 'Unstable Matrix'
            return output
        if not is_e_complete_matrix(matrix):
            self.replacement.clear_candidate()
            self.skipped_searches += 1
            output['reason'] = 'Incomplete Matrix'
            return output
        if self.replacement.reference is not None:
            replacement_result = self.replacement.update(matrix, frame_id, stable=True)
            if replacement_result['new_puzzle']:
                self.new_puzzle_count += 1
                new_session_id = self.start_fresh_session('New Puzzle Confirmed')
                output['new_puzzle'] = True
                output['session_id'] = new_session_id
                output['reason'] = 'New Puzzle - Fresh Readings Required'
                return output
            if replacement_result['candidate_detected']:
                self.skipped_searches += 1
                output['reason'] = 'Confirming New Puzzle'
                return output
        if self.pending_matrix is not None:
            self.skipped_searches += 1
            output['reason'] = 'Search Already Pending'
            return output
        decision = self.detector.evaluate(matrix, stable=True)
        if not decision['should_search']:
            self.skipped_searches += 1
            output['reason'] = decision['reason']
            return output
        self.request_counter += 1
        self.pending_request_id = self.request_counter
        self.pending_matrix = matrix.copy()
        self.search_requests += 1
        output.update({
            'should_search': True,
            'request_id': self.pending_request_id,
            'matrix': self.pending_matrix.copy(),
            'reason': decision['reason']
        })
        return output

    def complete_search(self, session_id, request_id, success):
        if not self.session.active:
            return False
        if session_id != self.session.session_id:
            return False
        if request_id != self.pending_request_id:
            return False
        if self.pending_matrix is None:
            return False
        if success:
            self.detector.mark_solved(self.pending_matrix)
            self.replacement.set_reference(self.pending_matrix)
            self.completed_searches += 1
        self.clear_pending()
        return True
