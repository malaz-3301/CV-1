"""Conservative, exact-only preview while the full matrix is being read."""
from collections import deque

import numpy as np

from src.T2.geometry import build_neighbor_map
from b2_engine.search import search_free_paths
from b2_engine.t4_adapter import to_t5_solution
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
        self.confirmed = self.age = None

    def update(self, consensus):
        if consensus is None:
            self.reset()
            return None
        matrix = np.asarray(consensus)
        if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
                or not 8 <= matrix.shape[0] <= 16
                or not np.isin(matrix, list("ABCDEFGHIJKLMNOPQRSTUVWXYZ?")).all()):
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
        # Missing evidence is not contradictory evidence. Keep previously
        # confirmed cells for a bounded number of consensuses, but immediately
        # revoke any cell contradicted by a new known consensus.
        conflict = (matrix != "?") & (self.confirmed != "?") & (matrix != self.confirmed)
        self.confirmed[conflict] = "?"
        self.age = np.minimum(self.age + 1, 8)
        supported = (matrix == self.confirmed) & (matrix != "?")
        self.age[supported] = 0
        self.confirmed[self.age > 7] = "?"
        self.confirmed[agreed] = matrix[agreed]
        self.age[agreed] = 0
        stable = self.confirmed.copy()
        known = stable != "?"
        if known.mean() < self.min_known_ratio:
            self.solution = None
            return None
        if self.solution is not None and np.array_equal(self.solution["matrix"], stable):
            return self.solution

        # B2_PARTIAL_PREVIEW
        rows, cols = stable.shape

        letters = [
            [None if letter == "?" else str(letter) for letter in row]
            for row in stable
        ]

        paths_by_word = search_free_paths(letters, self.words)

        solution = to_t5_solution(stable, paths_by_word)

        results = solution["results"]

        for item in results:
            if not item["found"]:
                item["status"] = "pending"

        self.solution = dict(partial=True, rows=rows, cols=cols, matrix=stable,
                             confirmed_cells=int(known.sum()), total_words=len(results),
                             found_words=sum(item["found"] for item in results),
                             results=results)
        return self.solution
