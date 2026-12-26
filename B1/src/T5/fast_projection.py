"""B1-only alpha blending; core geometry and occlusion remain unchanged."""
import numpy as np
from .projection import ARProjector

class FastARProjector(ARProjector):
    @staticmethod
    def composite(frame, projected):
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('Expected uint8 BGR frame')
        x0,y0,x1,y1 = projected.roi
        if not (0<=x0<=x1<=frame.shape[1] and 0<=y0<=y1<=frame.shape[0]):
            raise ValueError('ROI is outside frame')
        if projected.bgra.shape != (y1-y0,x1-x0,4):
            raise ValueError('Projected ROI size does not match pixels')
        result=frame.copy()
        if x1==x0 or y1==y0:
            return result
        canvas=projected.bgra
        # Identical premultiplied-alpha equation in byte scale. In-place
        # arithmetic avoids allocating several temporary full-size arrays.
        rgb=frame[y0:y1,x0:x1].astype(np.float32)
        rgb*=1-canvas[...,3:4]
        rgb+=canvas[...,:3]*255
        np.clip(rgb,0,255,out=rgb)
        np.rint(rgb,out=rgb)
        result[y0:y1,x0:x1]=rgb.astype(np.uint8)
        return result
