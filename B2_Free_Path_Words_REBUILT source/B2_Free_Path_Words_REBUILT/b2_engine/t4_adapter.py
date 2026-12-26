"""Optimized B2 adapter for stable T4 letter grids."""

import numpy as np
from .search import search_free_paths


def is_turning(path):
    steps = [
        (b[0] - a[0], b[1] - a[1])
        for a, b in zip(path, path[1:])
    ]
    return len(set(steps)) > 1


class B2T4Adapter:
    def __init__(self, words):
        self.words = tuple(words)
        self.results = {}
        self.session_id = None
        self.last_signature = None

    def process(self, matrix, *, stable, session_id):
        if not stable or matrix is None:
            return None

        if self.session_id != session_id:
            self.reset()
            self.session_id = session_id

        grid = np.asarray(matrix)

        signature = (
            grid.shape,
            tuple(tuple(row) for row in grid)
        )

        if signature == self.last_signature:
            return self.results

        results = search_free_paths(matrix, self.words)

        self.results = results
        self.last_signature = signature

        return self.results

    def reset(self):
        self.results = {}
        self.session_id = None
        self.last_signature = None


def to_t5_solution(matrix, paths_by_word, *, selected=None):
    grid = np.asarray(matrix)

    if grid.ndim != 2:
        raise ValueError("Expected a 2D letter grid")

    rows, cols = grid.shape
    selected = {} if selected is None else selected
    results = []

    for word, paths in paths_by_word.items():
        paths = list(paths)

        turning_paths = [
            path for path in paths
            if is_turning(path)
        ]

        straight_paths = [
            path for path in paths
            if not is_turning(path)
        ]

        ordered_paths = turning_paths + straight_paths

        chosen = [
            ordered_paths[
                selected.get(word, 0) % len(ordered_paths)
            ]
        ] if ordered_paths else []

        results.append({
            "word": word,
            "found": bool(chosen),
            "status": "exact" if chosen else "not_found",
            "matches": [
                {
                    "cells": [tuple(cell) for cell in path],
                    "start": tuple(path[0]),
                    "end": tuple(path[-1]),
                }
                for path in chosen
            ],
        })

    return {
        "rows": rows,
        "cols": cols,
        "matrix": grid.copy(),
        "results": results,
    }
