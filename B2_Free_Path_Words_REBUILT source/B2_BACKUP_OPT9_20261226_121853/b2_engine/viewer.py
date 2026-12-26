"""Synthetic grid demo; press N to cycle all paths, Q to quit."""
import cv2
import numpy as np
from .search import search_free_paths
from .overlay import make_overlay

def show_paths(grid,word,cell_size=90):
    word=word.strip().upper();paths=search_free_paths(grid,[word]).get(word,[])
    if not paths:print('Not found:',word);return
    rows,cols=len(grid),len(grid[0]);w=cols*cell_size;h=rows*cell_size
    geometry=dict(warp_height=h,warp_width=w,row_centers=np.arange(rows)*cell_size+cell_size/2,
                  column_centers=np.arange(cols)*cell_size+cell_size/2)
    i=0
    while True:
        image=np.full((h,w,3),255,np.uint8)
        for r in range(rows):
            for c in range(cols):
                cv2.rectangle(image,(c*cell_size,r*cell_size),((c+1)*cell_size,(r+1)*cell_size),(190,190,190),1)
                cv2.putText(image,str(grid[r][c]),(c*cell_size+cell_size//3,r*cell_size+cell_size//2+10),cv2.FONT_HERSHEY_SIMPLEX,.85,(0,0,0),2)
        overlay=make_overlay(geometry,paths[i]);image=(image.astype(np.float32)*(1-overlay[...,3:4])+overlay[...,:3]*255).clip(0,255).astype(np.uint8)
        footer=np.full((55,w,3),245,np.uint8)
        cv2.putText(footer,f'{word}: Path {i+1}/{len(paths)}',(10,20),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
        cv2.putText(footer,'N: next   Q: quit',(10,44),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
        cv2.imshow('B2 Free Path (new stability code)',np.vstack((image,footer)))
        key=cv2.waitKey(0)&255
        if key==ord('n'):i=(i+1)%len(paths)
        elif key in (ord('q'),27):break
    cv2.destroyAllWindows()

if __name__=='__main__':show_paths(['CAT','ARO','RDX'],'CAR')
