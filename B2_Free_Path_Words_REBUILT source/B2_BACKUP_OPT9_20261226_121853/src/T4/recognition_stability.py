from collections import Counter
from math import ceil
import numpy as np


def cell_consensus(votes, min_frames=5, confidence=.8):
    known = [str(v) for v in votes if v != "?"]
    if len(votes) < min_frames or not known:
        return "?", 0.
    letter, count = Counter(known).most_common(1)[0]
    score = count / len(known)
    supported = count >= ceil(min_frames * confidence) and score >= confidence
    return (letter if supported else "?"), score


def grid_signature(frame, geometry):
    import cv2
    w, h = geometry["warp_width"], geometry["warp_height"]
    scale = np.diag([127 / (w-1), 127 / (h-1), 1.])
    H = scale @ geometry["homography_matrix"]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.warpPerspective(gray, H, (128,128))


def identity_agreement(reference, current):
    def tiles(image):
        a = np.asarray(image, dtype=np.float32)
        if a.shape != (128,128) or not np.isfinite(a).all():
            raise ValueError("Invalid aligned grid")
        a = a.reshape(8,16,8,16).transpose(0,2,1,3).reshape(64,256)
        a -= a.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(a, axis=1)
        return a / np.maximum(norm[:,None], 1e-6), norm / 16 >= 7
    a, valid = tiles(reference)
    b, textured = tiles(current)
    if valid.mean() < .65:
        return 0.
    return float(np.mean((textured & ((a*b).sum(axis=1) >= .65))[valid]))


class ShortGapVotes:
    def __init__(self, max_gap=1.5, min_agreement=.92):
        self.max_gap, self.min_agreement = max_gap, min_agreement
        self.reset()

    def reset(self):
        self.reference = self.session = self.paused_at = None

    def remember(self, signature, session):
        if self.reference is None or self.session != session:
            self.reference = np.asarray(signature).copy()
            self.session = session

    def pause(self, now, session):
        if self.reference is None or self.session != session:
            return False
        if self.paused_at is None:
            self.paused_at = now
        return True

    def resume(self, signature, now, session):
        if self.paused_at is None:
            return None
        keep = (session == self.session and
                0 <= now-self.paused_at <= self.max_gap and
                identity_agreement(self.reference, signature) >= self.min_agreement)
        self.paused_at = None
        if not keep:
            self.reset()
        return keep
