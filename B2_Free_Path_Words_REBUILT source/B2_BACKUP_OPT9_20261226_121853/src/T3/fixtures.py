import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


from src.T2.geometry import Cell, NeighborMap, DIRECTIONS, build_neighbor_map


@dataclass(frozen=True)
class Fixture:
    rows: int
    cols: int
    cell_images: np.ndarray
    neighbors: NeighborMap
    words_path: Path


def load_neighbor_map(path: str | Path) -> tuple[int, int, NeighborMap]:
    metadata = json.loads(Path(path).read_text(encoding="utf-8"))
    rows, cols = metadata["rows"], metadata["cols"]
    neighbors = {
        tuple(map(int, key.split(","))): tuple(tuple(cell) for cell in adjacent)
        for key, adjacent in metadata["neighbors"].items()
    }
    return rows, cols, neighbors


def load_fixture(directory: str | Path) -> Fixture:
    directory = Path(directory)
    rows, cols, neighbors = load_neighbor_map(directory / "neighbors.json")
    with np.load(directory / "cells.npz", allow_pickle=False) as archive:
        cells = archive["cell_images"]
    if cells.ndim != 4 or cells.shape[:2] != (rows, cols) or cells.dtype != np.uint8:
        raise ValueError(f"{directory}: expected a uint8 array shaped (rows, cols, height, width)")

    if neighbors != build_neighbor_map(rows, cols):
        raise ValueError(f"{directory}: neighbors do not match the grid")

    words_path = directory / "words.txt"
    if not words_path.is_file():
        raise FileNotFoundError(words_path)
    return Fixture(rows, cols, cells, neighbors, words_path)
