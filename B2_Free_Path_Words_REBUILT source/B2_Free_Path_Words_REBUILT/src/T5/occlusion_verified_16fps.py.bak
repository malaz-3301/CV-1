from dataclasses import dataclass
from functools import lru_cache


# B2_VALID_MASK_CACHE
@lru_cache(maxsize=4)
def _valid_source(shape):
    source = np.ones(shape, np.float32)
    source.setflags(write=False)
    return source

import numpy as np
from .projection import ProjectedOverlay, _warp_numpy, project_points


def _warp(image, H, size, backend):
    if backend == "opencv":
        import cv2 as cv
        return cv.warpPerspective(image, H, size, flags=cv.INTER_LINEAR)
    source = np.asarray(image, np.float32)
    channels = 1 if source.ndim == 2 else source.shape[2]
    packed = np.zeros((*source.shape[:2], 4), np.float32)
    packed[..., :channels] = source.reshape(*source.shape[:2], channels)
    result = _warp_numpy(packed, H, *size)
    return result[..., 0] if channels == 1 else result[..., :channels]


def _scale(geometry, size):
    w, h = int(geometry["warp_width"]), int(geometry["warp_height"])
    if min(w, h, size) <= 1:
        raise ValueError("Invalid grid dimensions")
    return np.diag([(size-1)/(w-1), (size-1)/(h-1), 1.])


def _aligned(frame, geometry, size, backend):
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected a raw uint8 BGR camera frame")
    H = _scale(geometry, size) @ geometry["homography_matrix"]
    inverse = geometry["inverse_homography_matrix"]
    dest = np.asarray(geometry["destination_points"], float)
    corners = np.asarray(geometry["corners"], float)
    if np.max(np.linalg.norm(project_points(inverse, dest)-corners, axis=1)) > 2:
        raise ValueError("Invalid camera pose")
    if np.max(np.linalg.norm(project_points(geometry["homography_matrix"], corners)-dest, axis=1)) > 2:
        raise ValueError("Invalid grid pose")
    image = _warp(frame, H, (size,size), backend).astype(np.float32, copy=False)
    valid = _warp(_valid_source(frame.shape[:2]), H, (size,size), backend) > .99
    return image, valid


def _blur(image, backend):
    if backend == "opencv":
        import cv2 as cv
        return cv.GaussianBlur(image, (3,3), 0, borderType=cv.BORDER_REFLECT_101)
    p = np.pad(image, ((1,1),(1,1),(0,0)), mode="reflect")
    weights = (1,2,1)
    h,w = image.shape[:2]
    return sum(weights[y]*weights[x]*p[y:y+h,x:x+w] for y in range(3) for x in range(3))/16


def _morph(mask, backend):
    if backend == "opencv":
        import cv2 as cv
        kernel = np.ones((3,3), np.uint8)
        m = mask.astype(np.uint8)
        neighbors = cv.filter2D(m, -1, kernel, borderType=cv.BORDER_CONSTANT)
        m = (m & (neighbors >= 3)).astype(np.uint8)
        closed = cv.morphologyEx(m, cv.MORPH_CLOSE, kernel)
        return cv.dilate(closed, kernel).astype(bool)
    def window(a, op, pad):
        p = np.pad(a,1,constant_values=pad)
        return op(np.lib.stride_tricks.sliding_window_view(p,(3,3)),axis=(-2,-1))
    m = mask & (window(mask,np.sum,False) >= 3)
    closed = window(window(m,np.any,False),np.all,True)
    return window(closed,np.any,False)


@dataclass(frozen=True)
class OcclusionResult:
    mask: np.ndarray
    difference: np.ndarray
    skin: np.ndarray
    ratio: float


class OcclusionDetector:
    def __init__(self, size=256, threshold=32, skin_threshold=20, *, backend="opencv"):
        if size < 64 or not 0 < skin_threshold <= threshold or backend not in ("opencv","numpy"):
            raise ValueError("Invalid occlusion configuration")
        self.size, self.threshold, self.skin_threshold, self.backend = size,threshold,skin_threshold,backend
        self.reset()

    def reset(self):
        self.reference = self.session = self.layout = None
        self._tone_reference = self._tone_groups = None
        self._clear_mask = None

    def capture(self, frame, geometry, *, session_id):
        self.reset()
        image,valid = _aligned(frame,geometry,self.size,self.backend)
        if session_id is None or valid.mean() < .98:
            raise ValueError("Reference must be a fully visible clean grid")
        self.reference = _blur(image,self.backend)
        self.session = session_id
        self.layout = self._layout(geometry)

    @staticmethod
    def _layout(g):
        return tuple(np.asarray(g[k]).ravel().tolist() for k in
            ("warp_width","warp_height","destination_points","row_boundaries","column_boundaries"))

    def detect(self, frame, geometry, *, session_id):
        if self.reference is None or session_id != self.session or self._layout(geometry) != self.layout:
            raise ValueError("No matching clean reference for this session")
        image, valid = _aligned(frame,geometry,self.size,self.backend)
        current = _blur(image,self.backend)
        if not valid.any():
            mask = np.ones(valid.shape,bool)
            return OcclusionResult(mask,np.zeros(valid.shape,np.float32),np.zeros_like(mask),1.)
        # B2_FULL_VISIBILITY_FAST_PATH
        fully_visible = bool(valid.all())

        if fully_visible and self._tone_reference is self.reference:
            dark, light, rlo, rhi = self._tone_groups
        else:
            intensity = self.reference.mean(axis=2)
            lo, hi = np.percentile(intensity[valid], [15, 70])
            dark, light = valid & (intensity <= lo), valid & (intensity >= hi)
            rlo, rhi = np.median(self.reference[dark], axis=0), np.median(self.reference[light], axis=0)
            if fully_visible:
                self._tone_reference = self.reference
                self._tone_groups = dark, light, rlo, rhi
        # B2_COMBINED_OCCLUSION_FAST
        if self.backend == "opencv":
            import cv2
            channels = cv2.split(current)
            clo = np.array([
                np.median(c[dark]) for c in channels
            ],dtype=np.float32)
            chi = np.array([
                np.median(c[light]) for c in channels
            ],dtype=np.float32)
        else:
            clo, chi = np.median(current[dark], axis=0), np.median(current[light], axis=0)
        span = rhi-rlo
        gain = np.clip((chi-clo)/np.maximum(span,1),.4,2.)
        gain = np.where(span>=30,gain,1.)
        delta = current - self.reference*gain
        if fully_visible:
            offset = np.median(
                delta.reshape(-1,3),axis=0
            )
        else:
            offset = np.median(delta[valid],axis=0)
        if self.backend == "opencv":
            absolute = cv2.absdiff(
                delta,
                tuple(float(x) for x in offset)+(0.,)
            )
            db,dg,dr = cv2.split(absolute)
            difference = cv2.max(
                cv2.max(db,dg),dr
            )
        else:
            difference = np.max(
                np.abs(delta-offset),axis=2
            )
        b,g,r = np.moveaxis(image,-1,0)
        y = .114*b+.587*g+.299*r
        cr,cb = 128+.713*(r-y),128+.564*(b-y)
        skin = (cr>=133)&(cr<=180)&(cb>=77)&(cb<=127)&(r-b>12)
        seed = (difference>=self.threshold) | (skin & (difference>=self.skin_threshold))
        mask = _morph(seed & valid,self.backend) | ~valid
        return OcclusionResult(mask,difference,skin,float(mask.mean()))

    def rectified_mask(self, result, geometry, *, size=None):
        w,h = (int(geometry["warp_width"]),int(geometry["warp_height"])) if size is None else (size,size)
        if not result.mask.any():
            if self._clear_mask is None or self._clear_mask.shape != (h, w):
                self._clear_mask = np.zeros((h, w), np.uint8)
                self._clear_mask.setflags(write=False)
            return self._clear_mask
        H = np.diag([(w-1)/(self.size-1),(h-1)/(self.size-1),1.])
        return (_warp(result.mask.astype(np.float32),H,(w,h),self.backend)>.1).astype(np.uint8)*255

    def mask_projection(self, result, projected, raw_geometry):
        x0,y0,x1,y1 = projected.roi
        if x1<=x0 or y1<=y0:
            return projected
        T = np.array([[1.,0,-x0],[0,1,-y0],[0,0,1.]])
        H = T @ raw_geometry["inverse_homography_matrix"] @ np.linalg.inv(_scale(raw_geometry,self.size))
        occluded = _warp(result.mask.astype(np.float32), H, (x1-x0,y1-y0),self.backend) > .1
        pixels = projected.bgra.copy()
        pixels[occluded] = 0
        return ProjectedOverlay(pixels,projected.roi)
