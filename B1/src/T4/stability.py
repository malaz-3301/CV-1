from src.B1.alphabet import SUPPORTED
from math import ceil
from collections import deque
import numpy as np
from .settings import (
    MATRIX_STABLE_FRAMES,
    MIN_KNOWN_CELLS_RATIO,
    MIN_VOTE_CONFIDENCE,
    MIN_VOTING_FRAMES,
    UNKNOWN_CHARACTER,
    VOTING_WINDOW_SIZE
)


class TemporalVoter:

    def __init__(
        self,
        window_size=VOTING_WINDOW_SIZE,
        min_frames=MIN_VOTING_FRAMES,
        min_confidence=MIN_VOTE_CONFIDENCE
    ):
        if not 1 <= min_frames <= window_size:
            raise ValueError('Invalid voting window')
        if not 0.5 < min_confidence <= 1.0:
            raise ValueError('Invalid confidence threshold')
        self.window_size = window_size
        self.min_frames = min_frames
        self.min_confidence = min_confidence
        self.history = deque(maxlen=window_size)
        self.matrix_shape = None

    def reset(self):
        self.history.clear()
        self.matrix_shape = None

    def add_matrix(self, matrix, stable=True):
        if not stable:
            return False
        matrix = np.asarray(matrix, dtype=str)
        if matrix.ndim != 2:
            raise ValueError('Matrix must be two-dimensional')
        rows, cols = matrix.shape
        if rows != cols or not 8 <= rows <= 16:
            raise ValueError('Invalid grid dimensions')
        matrix = np.char.upper(matrix)
        valid_characters = set((SUPPORTED + "?"))
        if not all((char in valid_characters for char in matrix.flat)):
            raise ValueError('Invalid character detected')
        if self.matrix_shape != matrix.shape:
            self.reset()
            self.matrix_shape = matrix.shape
        self.history.append(matrix.copy())
        return True

    def is_ready(self):
        return len(self.history) >= self.min_frames

    def get_frame_count(self):
        return len(self.history)

    def get_consensus(self):
        if not self.is_ready():
            return (None, None)
        frames = np.stack(self.history)
        alphabet = np.array(list(SUPPORTED))
        counts = (frames[..., None] == alphabet).sum(axis=0)
        known = counts.sum(axis=-1)
        best = counts.argmax(axis=-1)
        votes = counts.max(axis=-1)
        confidence = np.divide(votes, known, out=np.zeros(known.shape, dtype=np.float64), where=known > 0)
        supported = (votes >= ceil(self.min_frames * self.min_confidence)) & (confidence >= self.min_confidence)
        return np.where(supported, alphabet[best], UNKNOWN_CHARACTER), confidence.astype(np.float32)


class MatrixStabilityMonitor:

    def __init__(self, required_frames=MATRIX_STABLE_FRAMES, min_known_ratio=MIN_KNOWN_CELLS_RATIO):
        if required_frames < 1:
            raise ValueError('Invalid required frames')
        if not 0 < min_known_ratio <= 1:
            raise ValueError('Invalid known-cell ratio')
        self.required_frames = required_frames
        self.min_known_ratio = min_known_ratio
        self.previous_matrix = None
        self.accepted_matrix = None
        self.stable_count = 0
        self.known_ratio = 0.0
        self.stable = False

    def reset(self):
        self.previous_matrix = None
        self.accepted_matrix = None
        self.stable_count = 0
        self.known_ratio = 0.0
        self.stable = False

    def invalidate_candidate(self):
        self.previous_matrix = None
        self.stable_count = 0
        self.stable = False

    def calculate_known_ratio(self, matrix):
        known_cells = np.count_nonzero(matrix != UNKNOWN_CHARACTER)
        return float(known_cells / matrix.size)

    def update(self, matrix, frame_stable=True):
        if matrix is None or not frame_stable:
            self.invalidate_candidate()
            self.known_ratio = 0.0
            return False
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
        self.known_ratio = self.calculate_known_ratio(matrix)
        if self.known_ratio < self.min_known_ratio:
            self.invalidate_candidate()
            return False
        if self.previous_matrix is None:
            self.stable_count = 1
        elif np.array_equal(matrix, self.previous_matrix):
            self.stable_count += 1
        else:
            self.stable_count = 1
        self.previous_matrix = matrix.copy()
        self.stable = self.stable_count >= self.required_frames
        if self.stable:
            self.accepted_matrix = matrix.copy()
        return self.stable

    def is_stable(self):
        return self.stable

    def get_stable_matrix(self):
        if self.accepted_matrix is None:
            return None
        return self.accepted_matrix.copy()

    def get_status(self):
        return {
            'stable': self.stable,
            'stable_count': self.stable_count,
            'required_frames': self.required_frames,
            'known_ratio': self.known_ratio,
            'matrix_available': self.accepted_matrix is not None
        }


class T4TemporalRecognitionController:

    def __init__(self, accumulate_arabic=False):
        self.accumulate_arabic=accumulate_arabic
        self.reset()

    def reset(self):
        self.voter = TemporalVoter()
        self.monitor = MatrixStabilityMonitor()
        from .arabic_evidence import ArabicCellEvidence
        self.evidence = ArabicCellEvidence() if self.accumulate_arabic else None
        self.grid_shape = None
        self.last_frame_id = None
        self.accepted_readings = 0
        self.rejected_readings = 0
        self.consensus_count = 0
        self.last_consensus = None
        self.last_confidence = None

    def update(self, recognition_result, frame_id, stable=True):
        output = {
            'accepted': False,
            'consensus_available': False,
            'matrix_stable': False,
            'consensus': None,
            'confidence': None,
            'stable_matrix': None,
            'reason': None
        }
        if not stable:
            self.rejected_readings += 1
            self.monitor.update(None, frame_stable=False)
            output['reason'] = 'Unstable Reading'
            return output
        if recognition_result is None:
            self.rejected_readings += 1
            output['reason'] = 'Missing Recognition'
            return output
        if self.last_frame_id is not None and frame_id <= self.last_frame_id:
            self.rejected_readings += 1
            output['reason'] = 'Duplicate or Old Frame'
            return output
        matrix = recognition_result.matrix
        shape = matrix.shape
        if self.grid_shape is not None and self.grid_shape != shape:
            self.reset()
        self.grid_shape = shape
        accepted = self.voter.add_matrix(matrix, stable=True)
        if not accepted:
            self.rejected_readings += 1
            output['reason'] = 'Invalid Character Matrix'
            return output
        self.last_frame_id = frame_id
        self.accepted_readings += 1
        output['accepted'] = True
        consensus, confidence = self.voter.get_consensus()
        if self.evidence is not None:
            accumulated=self.evidence.update(matrix,consensus)
        if consensus is None:
            output['reason'] = 'Collecting Readings'
            return output
        if self.evidence is not None:
            consensus=accumulated
            # Expose confidence only for letters actually supported by the
            # recent raw vote; long-window historical evidence is not assigned
            # the short-window confidence of a different character.
            votes=np.stack(self.evidence.history)
            known=(votes!='?').sum(0)
            confidence=np.divide((votes==consensus).sum(0),known,out=np.zeros(consensus.shape,dtype=np.float32),where=known>0)
            confidence[consensus=='?']=0
        self.consensus_count += 1
        self.last_consensus = consensus.copy()
        self.last_confidence = confidence.copy()
        self.monitor.update(consensus, frame_stable=True)
        matrix_stable = self.monitor.is_stable()
        output.update({
            'consensus_available': True,
            'matrix_stable': matrix_stable,
            'consensus': consensus.copy(),
            'confidence': confidence.copy(),
            'stable_matrix': self.monitor.get_stable_matrix() if matrix_stable else None,
            'reason': 'Stable Matrix Available' if matrix_stable else 'Waiting for Matrix Stability'
        })
        return output
