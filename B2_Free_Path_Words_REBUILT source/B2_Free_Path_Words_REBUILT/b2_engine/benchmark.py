"""Deterministic 16x16 benchmark with ten guaranteed word paths."""

import random
import statistics
import time

from .search import search_free_paths

WORDS = [
    "CAT", "CAR", "DOG", "MUSIC", "NATURE",
    "PYTHON", "ROBOT", "VISION", "TRACK", "CAMERA",
]

SIZE = 16


def run():
    rng = random.Random(42)
    grid = [
        [rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(SIZE)]
        for _ in range(SIZE)
    ]

    # Each word has its own two-row region.
    # Paths alternate directions, producing genuine turns.
    expected_paths = {}

    for index, word in enumerate(WORDS):
        base_row = index
        start_col = 0 if index % 2 == 0 else 8

        path = []
        for i, letter in enumerate(word):
            row = base_row + (i % 2)
            col = start_col + i
            grid[row][col] = letter
            path.append((row, col))

        expected_paths[word] = tuple(path)

    grid = ["".join(row) for row in grid]

    # Warm-up
    search_free_paths(grid, WORDS)

    timings = []
    results = None

    for _ in range(100):
        start = time.perf_counter()
        results = search_free_paths(grid, WORDS)
        timings.append((time.perf_counter() - start) * 1000)

    counts = {word: len(results[word]) for word in WORDS}

    print("Grid: 16x16")
    print("Words:", len(WORDS))
    print("Matches:", counts)
    print(f"Average: {statistics.mean(timings):.3f} ms")
    print(f"Median: {statistics.median(timings):.3f} ms")
    print(f"Maximum: {max(timings):.3f} ms")
    print("30 FPS frame budget: 33.3 ms")

    for word, path in expected_paths.items():
        assert path in results[word], f"Missing planted path: {word}"

    print("All planted paths found: YES")


if __name__ == "__main__":
    run()
