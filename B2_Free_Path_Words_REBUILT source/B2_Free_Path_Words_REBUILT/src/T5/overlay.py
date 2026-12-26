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
        if not isinstance(word, str) or not word.isascii() or not word.isalpha():
            raise ValueError("Expected English word")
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
                if any((dr, dc) == (0, 0) or max(abs(dr), abs(dc)) != 1
                       for dr, dc in steps):
                    raise ValueError(f"Non-adjacent match for {word}")
                if len(set(path)) != len(path):
                    raise ValueError(f"Repeated cell in path for {word}")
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
                # DIRTY_REGION_RENDERING
                all_points = [
                    (xc[c], yc[r])
                    for path in paths
                    for r, c in path
                ]

                radius = diameter / 2
                padding = radius + 2

                x0 = max(0, int(np.floor(
                    min(x for x, y in all_points) - padding
                )))

                y0 = max(0, int(np.floor(
                    min(y for x, y in all_points) - padding
                )))

                x1 = min(width, int(np.ceil(
                    max(x for x, y in all_points) + padding
                )) + 1)

                y1 = min(height, int(np.ceil(
                    max(y for x, y in all_points) + padding
                )) + 1)

                if x1 <= x0 or y1 <= y0:
                    continue

                mask = np.zeros(
                    (y1-y0, x1-x0),
                    dtype=np.float32
                )

                for path in paths:
                    points = [
                        (xc[c]-x0, yc[r]-y0)
                        for r, c in path
                    ]

                    segments = (
                        zip(points, points[1:])
                        if len(points) > 1
                        else [(points[0], points[0])]
                    )

                    for start, end in segments:
                        _capsule(
                            mask, start, end, radius
                        )

                a = mask * (
                    self.alpha *
                    (0.65 if status == "tolerant" else 1.0)
                )

                color01 = np.asarray(
                    color, dtype=np.float32
                ) / 255

                region = canvas[y0:y1, x0:x1]

                region[..., :3] *= (1-a[..., None])
                region[..., :3] += a[..., None] * color01
                region[..., 3] *= (1-a)
                region[..., 3] += a

            # B2_UINT8_ENDPOINTS B2_ALL_LETTER_NUMBERS
            import cv2

            cell = float(min(
                np.diff(ye).min(),
                np.diff(xe).min()
            ))

            # B2_COLLISION_FREE_NUMBERS
            from collections import Counter

            totals = Counter(
                position
                for _, _, paths in matches
                for path in paths
                for position in path
            )

            used = Counter()
            font = cv2.FONT_HERSHEY_SIMPLEX

            for i, (word, status, paths) in enumerate(matches):
                if not paths:
                    continue

                color = tuple(int(v) for v in self.palette[i])

                for path in paths:
                    endpoints = [
                        (position, str(number))
                        for number, position
                        in enumerate(path, start=1)
                    ]

                    for (r, c), label in endpoints:
                        count = totals[(r, c)]
                        slot = used[(r, c)]
                        used[(r, c)] += 1

                        if count <= 4:
                            slots = [
                                (-0.27, -0.27),
                                ( 0.27, -0.27),
                                (-0.27,  0.27),
                                ( 0.27,  0.27)
                            ]

                            dx, dy = slots[slot]
                            radius = max(3, int(cell * 0.21))

                        else:
                            angle = (
                                -3 * np.pi / 4
                                + 2 * np.pi * slot / count
                            )

                            dx = 0.36 * np.cos(angle)
                            dy = 0.36 * np.sin(angle)

                            radius = max(1, int(cell * min(
                                0.12,
                                0.30 * np.sin(np.pi / count)
                            )))

                        x = int(round(xc[c] + cell * dx))
                        y = int(round(yc[r] + cell * dy))

                        size = radius * 2 + 5
                        center = size // 2

                        marker = np.zeros(
                            (size, size, 4),
                            dtype=np.uint8
                        )

                        cv2.circle(
                            marker,
                            (center, center),
                            radius,
                            (*color, 255),
                            -1,
                            cv2.LINE_8
                        )

                        cv2.circle(
                            marker,
                            (center, center),
                            radius,
                            (20, 20, 20, 255),
                            1,
                            cv2.LINE_8
                        )

                        scale = max(0.30, radius / 11.0)

                        (tw, th), _ = cv2.getTextSize(
                            label, font, scale, 1
                        )

                        if tw > radius * 1.6:
                            scale *= radius * 1.6 / tw
                            (tw, th), _ = cv2.getTextSize(
                                label, font, scale, 1
                            )

                        cv2.putText(
                            marker,
                            label,
                            (center-tw//2, center+th//2),
                            font,
                            scale,
                            (255, 255, 255, 255),
                            2,
                            cv2.LINE_8
                        )

                        left = x - center
                        top = y - center

                        x0 = max(0, left)
                        y0 = max(0, top)
                        x1 = min(width, left + size)
                        y1 = min(height, top + size)

                        if x1 <= x0 or y1 <= y0:
                            continue

                        patch = marker[
                            y0-top:y1-top,
                            x0-left:x1-left
                        ]

                        target = canvas[y0:y1, x0:x1]
                        active = patch[..., 3] == 255

                        target[active] = (
                            patch[active].astype(np.float32)
                            / 255.0
                        )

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
