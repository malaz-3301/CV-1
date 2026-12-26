from dataclasses import dataclass
from string import ascii_uppercase

import numpy as np

from .templates import TEMPLATE_SIZE, normalize_glyph


@dataclass(frozen=True)
class Candidate:
    letter: str
    score: float


def isolate_letter(cell, threshold="otsu"):
    import cv2

    if cell.ndim != 2 or cell.dtype != np.uint8 or not cell.size:
        raise ValueError("Expected a grayscale uint8 cell")
    if threshold == "clahe_otsu":
        cell = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(cell)
    if threshold == "adaptive":
        block = min(25, min(cell.shape))
        block = max(3, block if block % 2 else block - 1)
        ink = cv2.adaptiveThreshold(cell, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, block, 7)
    else:
        _, ink = cv2.threshold(cell, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    height, width = cell.shape
    x, y, w, h, area = stats[1:].T
    valid = ((x + w / 2 >= width / 4) & (x + w / 2 <= 3 * width / 4) &
             (y + h / 2 >= height / 4) & (y + h / 2 <= 3 * height / 4) &
             (w < width - 1) & (h < height - 1))
    if not valid.any():
        # Perspective and rounded corners can leave a real glyph off-centre
        # in the cell. Only relax the centring test if no normal glyph exists;
        # avoid full-width/height border lines and tiny noise.
        valid = ((x + w / 2 >= .15 * width) & (x + w / 2 <= .85 * width)
                 & (y + h / 2 >= .15 * height) & (y + h / 2 <= .85 * height)
                 & (w < .9 * width) & (h < .85 * height)
                 & (h >= .18 * height) & (area >= .02 * width * height))
        if not valid.any():
            return None
    label = int(np.argmax(np.where(valid, area, -1))) + 1
    return (labels == label).astype(np.uint8) * 255


def lower_stroke_fraction(ink):
    import cv2

    _, y, _, height = cv2.boundingRect(ink.astype(np.uint8))
    lower = ink[y + (2 * height) // 3:y + height]
    previous = np.pad(lower[:, :-1], ((0, 0), (1, 0)))
    return float(np.mean(np.count_nonzero(lower & ~previous, axis=1) >= 2))


def _distance_to_ink(ink):
    import cv2

    return cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _disambiguate_round_letters(scores, glyph):
    """Use geometric stroke evidence to resolve close Chamfer alternatives.

    A short-crossbar G can resemble C/O; a D with a rounded right edge can
    resemble O. Only rescore an independently plausible alternate when the
    visible ink contradicts the primary shape. No word-list information is used.
    """
    import cv2

    g, c, o, d = (ascii_uppercase.index(letter) for letter in "GCOD")
    best = int(np.argmax(scores))
    possible_g = best in (c, o) and scores[g] >= .90 * scores[best]
    possible_d = best == o and scores[d] >= .90 * scores[best]
    if not (possible_g or possible_d):
        return scores
    mask = (glyph >= 128).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return scores
    tight = cv2.resize(mask[y:y+h, x:x+w], (32, 32), interpolation=cv2.INTER_NEAREST)
    if possible_g:
        # G has a right-side gap above its middle terminal; C has a larger
        # opening and O has no such gap.
        right = tight[:, 17:].sum(axis=1)
        upper, middle, lower = (right[a:b].mean() for a, b in ((10, 15), (15, 20), (20, 25)))
        if upper <= 1.0 and middle >= 3.0 and lower >= 3.0 and middle - upper >= 3.0:
            scores = scores.copy()
            scores[[c, o]] *= .88
            return scores
    if possible_d and tight[3:29].any(axis=1).all():
        # A D has a nearly straight left stem; the left contour of O bends
        # inward at both ends. Test the contour rather than the word spelling.
        left = np.argmax(tight > 0, axis=1)
        upper, middle, lower = (left[a:b].mean() for a, b in ((3, 8), (12, 20), (24, 29)))
        if np.std(left[4:28]) <= 1.1 and upper-middle <= 1.5 and lower-middle <= 1.5:
            scores = scores.copy()
            scores[o] *= .88
    return scores


class LetterReader:
    def __init__(self, bank, *, threshold="otsu", method="ncc"):
        if threshold not in ("otsu", "adaptive", "clahe_otsu"):
            raise ValueError(f"Unknown threshold: {threshold}")
        if method not in ("ncc", "iou", "chamfer", "ncc_strokes"):
            raise ValueError(f"Unknown matching method: {method}")
        self.threshold, self.method = threshold, method
        self.templates = bank.reshape(-1, TEMPLATE_SIZE, TEMPLATE_SIZE)
        if method in ("iou", "chamfer", "ncc_strokes"):
            self.template_ink = self.templates >= 128
        if method == "chamfer":
            self.template_areas = self.template_ink.sum(axis=(1, 2)).astype(np.float32)
            if np.any(self.template_areas == 0):
                raise ValueError("Empty template glyph")
            distances = np.stack([_distance_to_ink(ink) for ink in self.template_ink])
            self.distance_columns = np.ascontiguousarray(distances.reshape(len(distances), -1).T)
            self.ink_columns = np.ascontiguousarray(
                self.template_ink.reshape(len(distances), -1).T, dtype=np.float32)
        elif method == "ncc_strokes":
            self.template_strokes = np.array([lower_stroke_fraction(ink) for ink in self.template_ink])

    def _scores(self, glyph):
        import cv2

        ink = glyph >= 128
        if self.method == "chamfer":
            return self._chamfer_scores(glyph[None])[0]
        if self.method == "iou":
            shared = np.count_nonzero(self.template_ink & ink, axis=(1, 2))
            return shared / (self.template_ink.sum(axis=(1, 2)) + ink.sum() - shared)
        correlation = np.array([cv2.matchTemplate(glyph, template, cv2.TM_CCOEFF_NORMED)[0, 0]
                                for template in self.templates])
        if self.method == "ncc_strokes":
            shape = 1 - np.abs(lower_stroke_fraction(ink) - self.template_strokes)
            return 0.9 * correlation + 0.1 * shape
        return correlation

    def _chamfer_scores(self, glyphs):
        import cv2

        masks = glyphs >= 128
        ink = np.ascontiguousarray(masks.reshape(len(masks), -1), dtype=np.float32)
        distances = np.stack([_distance_to_ink(mask).ravel() for mask in masks])
        forward = cv2.gemm(ink, self.distance_columns, 1, None, 0) / ink.sum(axis=1, keepdims=True)
        reverse = cv2.gemm(distances, self.ink_columns, 1, None, 0) / self.template_areas
        return 1 / (1 + (forward + reverse) / 2)

    @staticmethod
    def _rank(scores, glyph=None):
        scores = scores.reshape(-1, len(ascii_uppercase)).max(axis=0)
        if glyph is not None:
            scores = _disambiguate_round_letters(scores, glyph)
        ranked = np.argsort(-scores, kind="stable")[:3]
        return tuple(Candidate(ascii_uppercase[i], float(scores[i])) for i in ranked)

    def read_foregrounds(self, foregrounds, cancelled=None):
        results = [()] * len(foregrounds)
        for start in range(0, len(foregrounds), 32):
            if cancelled is not None and cancelled():
                raise RuntimeError("Recognition cancelled")
            indices, glyphs = [], []
            for index in range(start, min(start + 32, len(foregrounds))):
                foreground = foregrounds[index]
                if foreground is None:
                    continue
                glyph = normalize_glyph(np.ascontiguousarray(foreground))
                if (glyph >= 128).any():
                    indices.append(index)
                    glyphs.append(glyph)
            if not glyphs:
                continue
            scores = (self._chamfer_scores(np.stack(glyphs)) if self.method == "chamfer"
                      else [self._scores(glyph) for glyph in glyphs])
            for index, row, glyph in zip(indices, scores, glyphs):
                results[index] = self._rank(row, glyph if self.method == "chamfer" else None)
        return tuple(results)

    def foregrounds(self, cells, cancelled=None):
        result = []
        for index, cell in enumerate(cells):
            if index % 32 == 0 and cancelled is not None and cancelled():
                raise RuntimeError("Recognition cancelled")
            result.append(isolate_letter(np.ascontiguousarray(cell), self.threshold))
        return result

    def read_many(self, cells, cancelled=None):
        return self.read_foregrounds(self.foregrounds(cells, cancelled), cancelled)

    def read(self, cell):
        return self.read_many([cell])[0]


def read_cell(cell, bank):
    return LetterReader(bank).read(cell)
