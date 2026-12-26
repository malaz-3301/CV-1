"""Conservative, exact-only preview while the full matrix is being read."""
from src.B1.alphabet import SUPPORTED

from collections import deque

import numpy as np

from src.T2.geometry import build_neighbor_map
from src.T3.word_search import search_exact
from .settings import PARTIAL_MIN_KNOWN_RATIO, PARTIAL_REQUIRED_CONSENSUSES


class PartialWordPreview:
    def __init__(self, words, *, required_consensuses=PARTIAL_REQUIRED_CONSENSUSES,
                 min_known_ratio=PARTIAL_MIN_KNOWN_RATIO):
        self.words = tuple(words)
        self.required_consensuses = required_consensuses
        self.min_known_ratio = min_known_ratio
        self.neighbors = {}
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.required_consensuses)
        self.solution = None
        self.confirmed = self.age = self.conflicts = None

    def update(self, consensus):
        if consensus is None:
            self.reset()
            return None
        matrix = np.asarray(consensus)
        if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
                or not 8 <= matrix.shape[0] <= 16
                or not np.isin(matrix, list((SUPPORTED + "?"))).all()):
            self.reset()
            return None
        if self.history and self.history[-1].shape != matrix.shape:
            self.reset()
        self.history.append(matrix.copy())
        if len(self.history) < self.required_consensuses:
            self.solution = None
            return None

        # Each consensus is already a vote over multiple OCR reads. Only
        # letters agreed upon in all recent consensuses can enter a path.
        agreed = np.all(np.stack(self.history) == matrix, axis=0) & (matrix != "?")
        if self.confirmed is None:
            self.confirmed = np.full(matrix.shape, "?", dtype="<U1")
            self.age = np.zeros(matrix.shape, dtype=np.int16)
            self.conflicts = np.zeros(matrix.shape, dtype=np.int16)
        # A single overlapping vote window may fluctuate during small camera
        # movements. Require repeated known contradictions before revoking;
        # unknown evidence expires rather than being treated as a letter.
        conflict = (matrix != "?") & (self.confirmed != "?") & (matrix != self.confirmed)
        self.conflicts = np.where(conflict, self.conflicts + 1, 0)
        supported = (matrix == self.confirmed) & (matrix != "?")
        self.age = np.minimum(self.age + 1, 16)
        self.age[supported] = 0
        revoked = (self.conflicts >= 3) | (self.age > 12)
        self.confirmed[revoked] = "?"
        self.conflicts[revoked] = 0
        # An alternate letter still needs repeated agreement, even if old
        # evidence has expired. This is never a dictionary-forced correction.
        adopt = agreed & ((self.confirmed == "?") | supported)
        self.confirmed[adopt] = matrix[adopt]
        self.age[adopt] = 0
        stable = self.confirmed.copy()
        known = stable != "?"
        if known.mean() < self.min_known_ratio:
            self.solution = None
            return None
        if self.solution is not None and np.array_equal(self.solution["matrix"], stable):
            return self.solution

        rows, cols = stable.shape
        shape = (rows, cols)
        if shape not in self.neighbors:
            self.neighbors[shape] = build_neighbor_map(rows, cols)
        # Exact search's unread-cell representation is None, not a wildcard.
        letters = [[None if letter == "?" else str(letter) for letter in line]
                   for line in stable]
        results = []
        for match in search_exact(letters, self.words, self.neighbors[shape]):
            paths = [dict(cells=[list(cell) for cell in path.cells])
                     for path in match.matches]
            results.append(dict(word=match.word, found=bool(paths),
                                status="exact" if paths else "pending", matches=paths))
        self.solution = dict(partial=True, rows=rows, cols=cols, matrix=stable,
                             confirmed_cells=int(known.sum()), total_words=len(results),
                             found_words=sum(item["found"] for item in results),
                             results=results)
        return self.solution
