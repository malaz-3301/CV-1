from src.B1.alphabet import valid_word
from dataclasses import dataclass
from operator import index

import numpy as np


PALETTE = (
    (25, 190, 245), (190, 140, 25), (85, 180, 35), (185, 70, 235),
    (40, 100, 240), (220, 100, 85), (160, 205, 20), (35, 155, 250),
    (190, 60, 120), (90, 210, 175),
)


@dataclass(frozen=True)
class WordStyle:
    word: str
    status: str
    color_bgr: tuple[int, int, int] | None
    match_count: int


@dataclass(frozen=True)
class OverlayResult:
    bgra: np.ndarray
    words: tuple[WordStyle, ...]
    thickness: float


def _axis(geometry, name, count, limit):
    centers = np.asarray(geometry[name + "_centers"], dtype=np.float64)
    edges = np.asarray(geometry[name + "_boundaries"], dtype=np.float64)
    if centers.shape != (count,) or edges.shape != (count + 1,):
        raise ValueError(f"Invalid {name} geometry shape")
    if not np.isfinite(centers).all() or not np.isfinite(edges).all():
        raise ValueError(f"Invalid {name} coordinates")
    if edges[0] < 0 or edges[-1] > limit or np.any(np.diff(edges) <= 0):
        raise ValueError(f"Invalid {name} boundaries")
    if np.any(centers < edges[:-1]) or np.any(centers > edges[1:]):
        raise ValueError(f"{name} centers must be inside their cells")
    if np.any(centers < 0) or np.any(centers >= limit) or np.any(np.diff(centers) <= 0):
        raise ValueError(f"Invalid {name} center order")
    return centers, edges


def _normalize_matches(solution, rows, cols):
    if (index(solution["rows"]), index(solution["cols"])) != (rows, cols):
        raise ValueError("Solution dimensions do not match geometry")
    matrix = solution.get("matrix")
    if matrix is not None and np.asarray(matrix).shape != (rows, cols):
        raise ValueError("Solution matrix shape does not match geometry")
    normalized = []
    seen_words = set()
    for item in solution["results"]:
        word = item["word"]
        if not isinstance(word, str) or not valid_word(word):
            raise ValueError("Expected supported word")
        word = word.upper()
        if word in seen_words:
            raise ValueError(f"Duplicate word entry: {word}")
        seen_words.add(word)
        found = bool(item["found"])
        status = item.get("status", "exact" if found else "not_found")
        if status not in {"exact", "tolerant", "not_found", "pending"} or found != (status in {"exact", "tolerant"}):
            raise ValueError(f"Invalid result status: {word}")
        if solution.get("partial", False) and status not in {"exact", "pending"}:
            raise ValueError("Partial solutions must be exact or pending")
        if status == "pending" and not solution.get("partial", False):
            raise ValueError("Pending words require a partial solution")
        matches = []
        seen_paths = set()
        for match in item["matches"]:
            path = tuple((index(r), index(c)) for r, c in match["cells"])
            if len(path) != len(word) or not path:
                raise ValueError(f"Invalid path length for {word}")
            if any(not (0 <= r < rows and 0 <= c < cols) for r, c in path):
                raise ValueError(f"Cell outside grid for {word}")
            if len(path) > 1:
                steps = tuple((b[0]-a[0], b[1]-a[1]) for a, b in zip(path, path[1:]))
                dr, dc = steps[0]
                if (dr, dc) == (0, 0) or max(abs(dr), abs(dc)) != 1 or any(s != steps[0] for s in steps):
                    raise ValueError(f"Non-straight or non-adjacent match for {word}")
            for label, endpoint in (("start", path[0]), ("end", path[-1])):
                if label in match and tuple(match[label]) != endpoint:
                    raise ValueError(f"Incorrect {label} for {word}")
            if matrix is not None and status == "exact":
                letters = "".join(str(matrix[r][c]).upper() for r, c in path)
                if letters != word:
                    raise ValueError(f"Exact match letters do not match {word}")
            canonical = min(path, path[::-1])
            if canonical not in seen_paths:
                seen_paths.add(canonical)
                matches.append(path)
        if found != bool(matches):
            raise ValueError(f"Found flag disagrees with matches for {word}")
        normalized.append((word, status, tuple(sorted(matches))))
    return tuple(normalized)


def _capsule(mask, start, end, radius):
    ax, ay = start
    bx, by = end
    h, w = mask.shape
    x0 = max(0, int(np.floor(min(ax, bx) - radius - 1)))
    x1 = min(w, int(np.ceil(max(ax, bx) + radius + 1)) + 1)
    y0 = max(0, int(np.floor(min(ay, by) - radius - 1)))
    y1 = min(h, int(np.ceil(max(ay, by) + radius + 1)) + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / length_sq, 0, 1) if length_sq else 0
    distance = np.hypot(xx - (ax + t * dx), yy - (ay + t * dy))
    coverage = np.clip(radius + 0.5 - distance, 0, 1).astype(np.float32)
    region = mask[y0:y1, x0:x1]
    np.maximum(region, coverage, out=region)


class AROverlayBuilder:

    def __init__(self, alpha=0.35, thickness_ratio=0.60, palette=PALETTE):
        if not (0 < alpha < 1 and 0 < thickness_ratio <= 1):
            raise ValueError("Alpha must be in (0, 1), thickness ratio in (0, 1]")
        colors = tuple(tuple(index(c) for c in color) for color in palette)
        if not colors or any(len(c) != 3 or min(c) < 0 or max(c) > 255 for c in colors):
            raise ValueError("Invalid BGR palette")
        if len(set(colors)) != len(colors):
            raise ValueError("Palette colors must be distinct")
        self.alpha = float(alpha)
        self.thickness_ratio = float(thickness_ratio)
        self.palette = colors
        self.build_count = 0
        self.cache_hits = 0
        self.clear()

    def clear(self):
        self._key = None
        self._result = None

    def build(self, geometry, solution, *, session_id):
        try:
            if session_id is None:
                raise ValueError("A verified session ID is required")
            rows, cols = index(geometry["grid_rows"]), index(geometry["grid_columns"])
            width, height = index(geometry["warp_width"]), index(geometry["warp_height"])
            if not (8 <= rows <= 16 and 8 <= cols <= 16 and width > 0 and height > 0):
                raise ValueError("Invalid grid or canvas size")
            yc, ye = _axis(geometry, "row", rows, height)
            xc, xe = _axis(geometry, "column", cols, width)
            matches = _normalize_matches(solution, rows, cols)
            if len(matches) > len(self.palette):
                raise ValueError("Not enough unique colors for all words")
            key = (session_id, rows, cols, width, height,
                   tuple(yc), tuple(ye), tuple(xc), tuple(xe), matches,
                   self.alpha, self.thickness_ratio, self.palette)
            if self._key == key:
                self.cache_hits += 1
                return self._result

            diameter = self.thickness_ratio * float(min(np.diff(ye).min(), np.diff(xe).min()))
            canvas = np.zeros((height, width, 4), dtype=np.float32)
            styles = []
            for i, (word, status, paths) in enumerate(matches):
                if not paths:
                    styles.append(WordStyle(word, status, None, 0))
                    continue
                color = self.palette[i]
                styles.append(WordStyle(word, status, color, len(paths)))
                mask = np.zeros((height, width), dtype=np.float32)
                for path in paths:
                    points = [(xc[c], yc[r]) for r, c in path]
                    segments = zip(points, points[1:]) if len(points) > 1 else [(points[0], points[0])]
                    for start, end in segments:
                        _capsule(mask, start, end, diameter / 2)
                a = mask * (self.alpha * (0.65 if status == "tolerant" else 1.0))
                color01 = np.asarray(color, dtype=np.float32) / 255
                canvas[..., :3] *= (1 - a[..., None])
                canvas[..., :3] += a[..., None] * color01
                canvas[..., 3] *= (1 - a)
                canvas[..., 3] += a
            canvas.setflags(write=False)
            result = OverlayResult(canvas, tuple(styles), diameter)
            self._key, self._result = key, result
            self.build_count += 1
            return result
        except (ValueError, KeyError, TypeError, IndexError, OverflowError):
            self.clear()
            raise


def composite_preview(frame_bgr, overlay):
    canvas = overlay.bgra if isinstance(overlay, OverlayResult) else overlay
    frame = np.asarray(frame_bgr)
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected uint8 BGR frame")
    if canvas.shape != (*frame.shape[:2], 4):
        raise ValueError("Frame/overlay size mismatch")
    rgb = frame.astype(np.float32) / 255
    return np.rint(np.clip(rgb * (1 - canvas[..., 3:4]) + canvas[..., :3], 0, 1) * 255).astype(np.uint8)
