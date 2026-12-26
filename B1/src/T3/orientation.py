from dataclasses import dataclass

import numpy as np

from .recognition import Candidate, LetterReader
from .word_search import WordResult, search_exact


CellCandidates = tuple[Candidate, ...]
CandidateGrid = tuple[tuple[CellCandidates, ...], ...]


@dataclass(frozen=True)
class OrientationTrial:
    correction_degrees_ccw: int
    candidates: CandidateGrid
    words: tuple[WordResult, ...]

    @property
    def exact_word_count(self):
        return sum(result.found for result in self.words)


@dataclass(frozen=True)
class OrientationResult:
    trials: tuple[OrientationTrial, ...]
    winner: OrientationTrial | None


def rotate_cell_grid(cells, turns_ccw):
    return np.rot90(np.rot90(cells, turns_ccw, axes=(0, 1)), turns_ccw, axes=(2, 3))


def _grayscale_grid(cells):
    if cells.ndim not in (4, 5) or cells.dtype != np.uint8 or not cells.size:
        raise ValueError("Expected a non-empty uint8 grid of grayscale, BGR or BGRA cells")
    if cells.ndim == 4:
        return cells
    import cv2

    rows, cols, height, width, channels = cells.shape
    color_codes = {3: cv2.COLOR_BGR2GRAY, 4: cv2.COLOR_BGRA2GRAY}
    if channels not in color_codes:
        raise ValueError("Expected BGR or BGRA channels in the cell grid")
    strip = np.ascontiguousarray(cells).reshape(rows * cols * height, width, channels)
    return cv2.cvtColor(strip, color_codes[channels]).reshape(rows, cols, height, width)


def candidate_grid(ranked, rows, cols):
    return tuple(tuple(ranked[r * cols:(r + 1) * cols]) for r in range(rows))


def detect_orientation(cell_images, words, neighbors, read_cell, *, cancelled=None):
    cells = _grayscale_grid(cell_images)
    rows, cols = cells.shape[:2]
    flat = cells.reshape(-1, *cells.shape[2:])
    queries = (words,) if isinstance(words, str) else tuple(words)
    reader = getattr(read_cell, "__self__", None)
    batched = isinstance(reader, LetterReader)
    foregrounds = reader.foregrounds(flat, cancelled) if batched and reader.threshold == "otsu" else None
    trials = []
    for turns in range(4):
        if cancelled is not None and cancelled():
            raise RuntimeError("Recognition cancelled")
        if foregrounds is not None:
            rotated = [None if glyph is None else np.rot90(glyph, turns) for glyph in foregrounds]
            ranked = reader.read_foregrounds(rotated, cancelled)
        else:
            rotated = np.rot90(flat, turns, axes=(1, 2))
            ranked = (reader.read_many(rotated, cancelled) if hasattr(reader, "read_many")
                      else tuple(read_cell(np.ascontiguousarray(cell)) for cell in rotated))
        candidates = candidate_grid(ranked, rows, cols)
        letters = tuple(tuple(top[0].letter if top else None for top in row) for row in candidates)
        trials.append(OrientationTrial(turns * 90, candidates, search_exact(letters, queries, neighbors)))
    best_count = max(trial.exact_word_count for trial in trials)
    best = [trial for trial in trials if trial.exact_word_count == best_count]
    return OrientationResult(tuple(trials), best[0] if best_count and len(best) == 1 else None)
