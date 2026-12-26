"""Arabic-specific fallback for periodic letters and optional internal cell lines."""
import cv2 as cv
import numpy as np
from src.T2.detection import find_geometric_candidates, refine_corners, warp_binary
from src.T2.geometry import order_corners, calculate_quad_dimensions, validate_t2_geometry
from src.T1.thresholding import adaptive_gaussian_threshold


def periodic_layout(warp):
    """Count cells by regular ink centres, after removing long grid lines."""
    ink=(warp<128).astype(np.uint8)
    size=ink.shape[0]; pad=max(2,round(size*.01))
    ink[:pad]=ink[-pad:]=0; ink[:,:pad]=ink[:,-pad:]=0
    # Long lines must span at least 40% of the square, unlike isolated glyphs.
    length=max(5,round(size*.4))
    lines=cv.morphologyEx(ink,cv.MORPH_OPEN,np.ones((1,length),np.uint8))|cv.morphologyEx(ink,cv.MORPH_OPEN,np.ones((length,1),np.uint8))
    ink[lines>0]=0
    y,x=np.nonzero(ink); yy=y+.5; xx=x+.5
    if len(xx)<size*size*.008:return None
    ranked=[]
    for n in range(8,17):
        step=size/n
        if step<16:continue
        # Real cell ink clusters around half-integer multiples of the period.
        px=xx/step; py=yy/step
        phase=np.cos(2*np.pi*(np.arange(size)+.5)/step)
        sx=-phase[x].mean(); sy=-phase[y].mean()
        central=(np.abs(px%1-.5)<.38)&(np.abs(py%1-.5)<.38)
        ids=np.minimum((py[central]).astype(int),n-1)*n+np.minimum((px[central]).astype(int),n-1)
        counts=np.bincount(ids,minlength=n*n).reshape(n,n)
        occupied=counts>=max(2,step*step*.006)
        occupancy=occupied.mean()
        if occupancy<.82 or min(occupied.mean(0).min(),occupied.mean(1).min())<.5:continue
        if min(sx,sy)<.16:continue
        ranked.append(((sx+sy)/2+.15*occupancy,n,occupancy))
    if not ranked:return None
    ranked.sort(reverse=True)
    if len(ranked)>1 and ranked[0][0]-ranked[1][0]<.035:return None
    return ranked[0]


def detect_arabic_grid(frame):
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY); h,w=gray.shape
    factor=min(1.,800/w); reduced=cv.resize(frame,None,fx=factor,fy=factor,interpolation=cv.INTER_AREA) if factor<1 else frame
    _,candidates=find_geometric_candidates(reduced)
    if not candidates:return None
    binary=adaptive_gaussian_threshold(gray); geometries=[]
    for candidate in candidates[:12]:
        try:
            corners=order_corners((candidate['corners']+.5)/factor-.5)
            corners,refined,_=refine_corners(frame,corners)
            ww,hh=calculate_quad_dimensions(corners); size=round((ww+hh)/2)
            if min(ww,hh)<100 or max(ww,hh)/min(ww,hh)>2.4:continue
            warped,H,dest=warp_binary(binary,corners,size,size)
            layout=periodic_layout(warped)
            if layout is None:continue
            score,n,occupancy=layout
            edges=np.linspace(0,size-1,n+1); centers=(edges[:-1]+edges[1:])/2
            g=dict(homography_matrix=H,inverse_homography_matrix=np.linalg.inv(H),source_points=corners,destination_points=dest,
                row_centers=centers.copy(),column_centers=centers.copy(),row_boundaries=edges.copy(),column_boundaries=edges.copy(),
                grid_rows=n,grid_columns=n,warp_width=size,warp_height=size,occupied_cells_ratio=occupancy,corner_refined=bool(refined),candidate_area=candidate['area']/factor**2)
            checks,_=validate_t2_geometry(g)
            if all(checks.values()):geometries.append((score,g))
        except (ValueError,cv.error,np.linalg.LinAlgError):continue
    return max(geometries,key=lambda x:x[0])[1] if geometries else None
