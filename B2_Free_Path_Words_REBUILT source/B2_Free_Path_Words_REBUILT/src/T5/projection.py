import cv2
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProjectedOverlay:
    bgra: np.ndarray
    roi: tuple[int, int, int, int]


def _matrix(value):
    m = np.asarray(value, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise ValueError("Expected finite 3x3 homography")
    scale = np.max(np.abs(m))
    if scale == 0:
        raise ValueError("Zero homography")
    m = m / scale
    if np.linalg.matrix_rank(m) != 3:
        raise ValueError("Singular homography")
    return m


def project_points(matrix, points):
    m = _matrix(matrix)
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite Nx2 points")
    q = np.column_stack((points, np.ones(len(points)))) @ m.T
    if np.any(np.abs(q[:, 2]) <= 1e-12):
        raise ValueError("Point projects to infinity")
    out = q[:, :2] / q[:, 2:3]
    if not np.isfinite(out).all():
        raise ValueError("Invalid projected points")
    return out


def _canvas(overlay):
    canvas = np.asarray(getattr(overlay, "bgra", overlay))
    if canvas.dtype != np.float32 or canvas.ndim != 3 or canvas.shape[2] != 4 or min(canvas.shape[:2]) < 1:
        raise ValueError("Expected nonempty float32 premultiplied BGRA canvas")
    if not np.isfinite(canvas).all() or canvas.min() < -1e-6 or canvas.max() > 1+1e-6:
        raise ValueError("Expected finite BGRA values in [0,1]")
    if np.any(canvas[..., :3] > canvas[..., 3:4] + 1e-6):
        raise ValueError("Expected premultiplied BGR not straight alpha")
    return canvas


def _roi_for_canvas(matrix, canvas_shape, frame_shape, use_roi):
    h, w = canvas_shape[:2]
    fh, fw = frame_shape[:2]
    corners = np.array([[-1,-1],[w,-1],[w,h],[-1,h]], dtype=np.float64)
    den = np.column_stack((corners, np.ones(4))) @ matrix[2]
    if np.min(np.abs(den)) <= 1e-12 or not (np.all(den > 0) or np.all(den < 0)):
        raise ValueError("Projective horizon intersects the canvas")
    p = project_points(matrix, corners)
    if not use_roi:
        return (0,0,fw,fh)
    lo = np.floor(p.min(axis=0))
    hi = np.ceil(p.max(axis=0)) + 1
    x0, y0 = np.clip(lo, [0,0], [fw,fh]).astype(int)
    x1, y1 = np.clip(hi, [0,0], [fw,fh]).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def _warp_numpy(source, matrix, width, height):
    inverse = np.linalg.inv(matrix)
    y, x = np.indices((height,width), dtype=np.float64)
    den = inverse[2,0]*x + inverse[2,1]*y + inverse[2,2]
    valid = np.abs(den) > 1e-12
    safe = np.where(valid,den,1)
    sx = (inverse[0,0]*x + inverse[0,1]*y + inverse[0,2]) / safe
    sy = (inverse[1,0]*x + inverse[1,1]*y + inverse[1,2]) / safe
    sh, sw = source.shape[:2]
    valid &= np.isfinite(sx) & np.isfinite(sy) & (sx > -1) & (sx < sw) & (sy > -1) & (sy < sh)
    sx, sy = np.where(valid,sx,0), np.where(valid,sy,0)
    ix, iy = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
    dx, dy = sx-ix, sy-iy
    output = np.zeros((height,width,4),dtype=np.float32)
    for ox, oy, weight in ((0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),
                           (0,1,(1-dx)*dy),(1,1,dx*dy)):
        cx, cy = ix+ox, iy+oy
        inside = valid & (cx>=0) & (cx<sw) & (cy>=0) & (cy<sh)
        output[inside] += (source[cy[inside],cx[inside]] * weight[inside,None]).astype(np.float32)
    return output


class ARProjector:
    def __init__(self, *, backend="opencv", use_roi=True):
        if backend not in ("opencv", "numpy"):
            raise ValueError("Unknown projection backend")
        self.backend = backend
        self.use_roi = bool(use_roi)
        self._validated_canvas = None

    def project(self, overlay, geometry, frame_shape):
        source = getattr(overlay, "bgra", overlay)
        if source is self._validated_canvas and not source.flags.writeable:
            canvas = source
        else:
            canvas = _canvas(overlay)
            self._validated_canvas = canvas if not canvas.flags.writeable else None
        fh, fw = int(frame_shape[0]), int(frame_shape[1])
        if min(fh,fw) <= 0:
            raise ValueError("Invalid frame shape")
        if canvas.shape[:2] != (int(geometry["warp_height"]), int(geometry["warp_width"])):
            raise ValueError("Overlay dimensions do not match current warp")
        inverse = _matrix(geometry["inverse_homography_matrix"])
        if "homography_matrix" in geometry:
            identity = _matrix(geometry["homography_matrix"]) @ inverse
            if abs(identity[2,2]) <= 1e-12 or not np.allclose(identity / identity[2,2], np.eye(3), atol=1e-5):
                raise ValueError("Forward/inverse homographies disagree")
        x0,y0,x1,y1 = _roi_for_canvas(inverse, canvas.shape, (fh,fw), self.use_roi)
        if x1<=x0 or y1<=y0:
            return ProjectedOverlay(np.zeros((0,0,4),np.float32),(x0,y0,x0,y0))
        translate = np.array([[1.,0.,-x0],[0.,1.,-y0],[0.,0.,1.]])
        local = translate @ inverse
        if self.backend == "opencv":
            import cv2
            pixels = cv2.warpPerspective(canvas, local, (x1-x0,y1-y0),
                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(0.,0.,0.,0.))
        else:
            pixels = _warp_numpy(canvas,local,x1-x0,y1-y0)
        return ProjectedOverlay(pixels,(x0,y0,x1,y1))

    @staticmethod
    def composite(frame, projected):
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected uint8 BGR frame")
        result = frame.copy()
        x0,y0,x1,y1 = projected.roi
        if not (0<=x0<=x1<=frame.shape[1] and 0<=y0<=y1<=frame.shape[0]):
            raise ValueError("ROI is outside frame")
        if projected.bgra.shape != (y1-y0,x1-x0,4):
            raise ValueError("Projected ROI size does not match pixels")
        if x1==x0 or y1==y0:
            return result
        canvas = projected.bgra
        # B2_TILED_ALPHA_BLEND
        tile = 128
        h,w = canvas.shape[:2]

        for y in range(0,h,tile):
            for x in range(0,w,tile):

                patch = canvas[y:y+tile,x:x+tile]

                if not np.any(patch):
                    continue

                ph,pw = patch.shape[:2]

                yy = y0+y
                xx = x0+x

                roi = frame[yy:yy+ph,xx:xx+pw]

                alpha = 1.0-patch[...,3]

                weights = cv2.merge(
                    (alpha,alpha,alpha)
                )

                rgb = cv2.multiply(
                    roi,weights,dtype=cv2.CV_32F
                )

                color = cv2.cvtColor(
                    patch,cv2.COLOR_BGRA2BGR
                )

                color = cv2.multiply(
                    color,(255.,255.,255.,0.)
                )

                result[yy:yy+ph,xx:xx+pw] = cv2.add(
                    rgb,color,dtype=cv2.CV_8U
                )

        return result

    def render(self, frame, overlay, geometry):
        return self.composite(frame,self.project(overlay,geometry,frame.shape))
