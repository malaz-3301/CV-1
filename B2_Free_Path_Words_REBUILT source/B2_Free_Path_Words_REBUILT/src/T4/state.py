from enum import Enum
from enum import auto
from .settings import (
    SM_LOCK_STABLE_FRAMES,
    SM_MAX_TRACKING_FAILURES
)


class TrackingState(Enum):
    SEARCH = auto()
    LOCK = auto()
    READ = auto()
    TRACK = auto()
    LOST = auto()


class StateMachine:

    def __init__(self):
        self.state = TrackingState.SEARCH
        self.transitions = {
            TrackingState.SEARCH: {TrackingState.LOCK},
            TrackingState.LOCK: {TrackingState.READ, TrackingState.LOST},
            TrackingState.READ: {TrackingState.TRACK, TrackingState.LOST},
            TrackingState.TRACK: {TrackingState.READ, TrackingState.LOST},
            TrackingState.LOST: {TrackingState.SEARCH}
        }

    def transition(self, new_state):
        if new_state == self.state:
            return True
        if new_state not in self.transitions[self.state]:
            return False
        self.state = new_state
        return True

    def reset(self):
        self.state = TrackingState.SEARCH

    def get_state(self):
        return self.state


class T4IntegratedStateController:

    def __init__(self):
        self.machine = StateMachine()
        self.stable_frames = 0
        self.failed_frames = 0
        self.transition_history = []
        self.frame_id = 0

    @property
    def state(self):
        return self.machine.get_state()

    def transition(self, target, reason):
        previous = self.state
        if previous == target:
            return True
        success = self.machine.transition(target)
        if not success:
            raise RuntimeError(f'Invalid transition: {previous.name} -> {target.name}')
        self.transition_history.append({
            'frame_id': self.frame_id,
            'from_state': previous.name,
            'to_state': target.name,
            'reason': reason
        })
        self.stable_frames = 0
        self.failed_frames = 0
        return True

    def begin_frame(self, geometry_valid, tracking_good, stable, tracker_initialized):
        self.frame_id += 1
        if self.state == TrackingState.LOST:
            self.transition(TrackingState.SEARCH, 'Recovery Started')
        if self.state == TrackingState.SEARCH:
            if geometry_valid:
                self.transition(TrackingState.LOCK, 'Puzzle Detected')
            return self.state
        if not geometry_valid or not tracking_good:
            self.failed_frames += 1
            self.stable_frames = 0
            if self.failed_frames >= SM_MAX_TRACKING_FAILURES or not tracker_initialized:
                self.transition(TrackingState.LOST, 'Tracking Lost')
            return self.state
        self.failed_frames = 0
        if self.state == TrackingState.LOCK:
            if stable:
                self.stable_frames += 1
            else:
                self.stable_frames = 0
            if self.stable_frames >= SM_LOCK_STABLE_FRAMES:
                self.transition(TrackingState.READ, 'Stable Tracking Confirmed')
        return self.state

    def finish_frame(self, solution_valid=False, new_puzzle=False, matrix_changed=False, stable=False):
        if self.state == TrackingState.TRACK:
            if new_puzzle or matrix_changed or (not solution_valid):
                self.transition(TrackingState.READ, 'Fresh Stable Reading Required')
                return self.state
        if self.state == TrackingState.READ:
            if solution_valid and stable and (not new_puzzle):
                self.transition(TrackingState.TRACK, 'Valid Solution Available')
        return self.state

    def recognition_allowed(self):
        return self.state in {TrackingState.READ, TrackingState.TRACK}

    def get_statistics(self):
        return {
            'current_state': self.state.name,
            'total_frames': self.frame_id,
            'transition_count': len(self.transition_history),
            'stable_frames': self.stable_frames,
            'failed_frames': self.failed_frames
        }
