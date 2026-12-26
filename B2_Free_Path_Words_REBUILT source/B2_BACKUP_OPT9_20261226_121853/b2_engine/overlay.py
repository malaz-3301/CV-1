"""Transparent premultiplied BGRA polyline for NEW T5 ARProjector."""
import cv2
import numpy as np
from src.T5.projection import ARProjector

def make_overlay(geometry, path, *, color=(0,210,0), alpha=0.55):
    h,w=int(geometry['warp_height']),int(geometry['warp_width'])
    rows=np.asarray(geometry['row_centers']);cols=np.asarray(geometry['column_centers'])
    mask=np.zeros((h,w),np.uint8)
    if path:
        points=np.array([(round(float(cols[c])),round(float(rows[r]))) for r,c in path],np.int32)
        thickness=max(3,int(min(w/max(len(cols),1),h/max(len(rows),1))*.20))
        if len(points)>1:cv2.polylines(mask,[points],False,255,thickness,cv2.LINE_AA)
        cv2.circle(mask,tuple(points[0]),max(4,thickness//2),255,-1,cv2.LINE_AA)
        cv2.circle(mask,tuple(points[-1]),max(4,thickness//2),255,-1,cv2.LINE_AA)
    a=(mask.astype(np.float32)/255*alpha)
    canvas=np.zeros((h,w,4),np.float32)
    canvas[...,:3]=a[...,None]*(np.asarray(color,dtype=np.float32)/255)
    canvas[...,3]=a
    return canvas

def render_on_frame(frame,geometry,path):
    return ARProjector().render(frame,make_overlay(geometry,path),geometry)
