import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .fixtures import NeighborMap, build_neighbor_map
from .pipeline import solve_grid


CELL_SIZE = 48


@dataclass(frozen=True)
class T2Grid:
    rows: int
    cols: int
    cell_images: np.ndarray
    neighbors: NeighborMap


def _pixel_edges(values, count, limit, axis):
    values = np.asarray(values)
    if values.shape != (count + 1,) or not np.isfinite(values).all():
        raise ValueError(f"T2 needs {count + 1} finite {axis} boundaries")
    bounds = np.rint(values).astype(int)
    if bounds[0] < 0 or bounds[-1] > limit or np.any(np.diff(bounds) <= 0):
        raise ValueError(f"T2 {axis} boundaries must define non-empty cells inside the warp")
    return bounds


def grid_dimensions(geometry):
    rows, cols = int(geometry["grid_rows"]), int(geometry["grid_columns"])
    width, height = int(geometry["warp_width"]), int(geometry["warp_height"])
    if min(rows, cols, width, height) <= 0:
        raise ValueError("T2 grid and warp dimensions must be positive")
    return rows, cols, width, height


def extract_grid(image, geometry, *, already_warped=False, preprocess=None):
    import cv2

    rows, cols, width, height = grid_dimensions(geometry)
    y = _pixel_edges(geometry["row_boundaries"], rows, height, "row")
    x = _pixel_edges(geometry["column_boundaries"], cols, width, "column")
    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("Expected a grayscale or BGR frame")
    if gray.dtype != np.uint8 or not gray.size:
        raise ValueError("Expected a non-empty uint8 frame")
    if already_warped:
        if gray.shape != (height, width):
            raise ValueError(f"Warped image must have shape {(height, width)}")
        warped = gray
    else:
        H = np.asarray(geometry["homography_matrix"], dtype=np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
            raise ValueError("T2 homography must be a finite nonsingular 3 × 3 matrix")
        warped = cv2.warpPerspective(gray, H, (width, height))
    if preprocess is not None:
        warped = preprocess(warped)
    cells = np.empty((rows, cols, CELL_SIZE, CELL_SIZE), dtype=np.uint8)
    for row, col in np.ndindex(rows, cols):
        crop = warped[y[row]:y[row + 1], x[col]:x[col + 1]]
        method = cv2.INTER_AREA if min(crop.shape) >= CELL_SIZE else cv2.INTER_CUBIC
        cells[row, col] = cv2.resize(crop, (CELL_SIZE, CELL_SIZE), interpolation=method)
    return T2Grid(rows, cols, cells, build_neighbor_map(rows, cols)), warped


def prepare_t2_grid(image, geometry_path, *, already_warped=False):
    with np.load(geometry_path, allow_pickle=False) as export:
        grid, _ = extract_grid(image, export, already_warped=already_warped)
        return grid


def main():
    import cv2

    parser = argparse.ArgumentParser(description="Solve a grid from a T2 perspective export")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--frame", type=Path)
    source.add_argument("--warped", type=Path)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--words", type=Path, required=True)
    args = parser.parse_args()
    path = args.frame or args.warped
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Could not decode {path}")
    grid = prepare_t2_grid(image, args.geometry, already_warped=args.warped is not None)
    solution = solve_grid(grid.rows, grid.cols, grid.cell_images, args.words, grid.neighbors)
    print(json.dumps({
        "cell_images_shape": grid.cell_images.shape,
        "correction_degrees_ccw": solution.correction_degrees_ccw,
        "exact_word_counts": {trial.correction_degrees_ccw: trial.exact_word_count
                              for trial in solution.orientation.trials},
        "words": None if solution.words is None else [asdict(word) for word in solution.words],
    }, indent=2))


if __name__ == "__main__":
    main()
