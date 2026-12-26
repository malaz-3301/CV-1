"""Offline camera simulation; reference truth only evaluates output."""
import json,time
from pathlib import Path
import cv2 as cv
import numpy as np
from src.B1.grid import detect_arabic_grid
from src.B1.recognition import ArabicReader
from src.T3.t2_bridge import extract_grid
from src.T3.orientation import detect_orientation
from src.T5.integration import ARPipeline
ROOT=Path(__file__).resolve().parents[2]
def load(n):
 p=ROOT/'data/B1/tests'/f'grid_{n}';truth=json.loads((p/'truth.json').read_text(encoding='utf-8'))
 return cv.imread(str(p/'grid.png'),0),np.array(truth['grid']),tuple((p/'words.txt').read_text(encoding='utf-8').split()),truth['words']
def render(im,size=500,dx=0,dy=0,angle=0,tilt=0,cover=False):
 a=cv.GaussianBlur(cv.resize(im,(size,size),interpolation=cv.INTER_AREA),(3,3),.65)
 src=np.float32([[0,0],[size-1,0],[size-1,size-1],[0,size-1]])
 t=np.deg2rad(angle);rot=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
 dst=(src-src.mean(0))@rot.T+[640+dx,360+dy];dst[1,0]-=tilt;dst[1,1]+=tilt*.5
 H=cv.getPerspectiveTransform(src,dst.astype(np.float32));f=cv.cvtColor(cv.warpPerspective(a,H,(1280,720),borderValue=205),cv.COLOR_GRAY2BGR)
 if cover:cv.rectangle(f,(int(640+dx),int(360+dy-90)),(int(640+dx+size*.30),int(360+dy+90)),(80,120,170),-1)
 return f
def recognition_tests():
 reader=ArabicReader();rows=[]
 for n in (8,10,12,16):
  im,truth,words,expected=load(n)
  for size,angle,tilt in [(500,0,0),(500,90,0),(500,12,35),(320,0,0)]:
   f=render(im,size,angle=angle,tilt=tilt);g=detect_arabic_grid(f);r=dict(n=n,board_px=size,angle=angle,tilt=tilt,detected=None,accuracy=None,found=[],false_positive=[])
   if g is not None:
    gr,_=extract_grid(f,g);t=time.perf_counter();o=detect_orientation(gr.cell_images,words,gr.neighbors,reader.read);r['orientation_ms']=round((time.perf_counter()-t)*1000,2);r['detected']=gr.rows
    if o.winner:
     m=np.array([[c[0].letter if c else '?' for c in row] for row in o.winner.candidates]);r['accuracy']=round(float(max((np.rot90(m,k)==truth).mean() for k in range(4))),4) if m.shape==truth.shape else 0
     r['found']=[w.word for w in o.winner.words if w.found];r['false_positive']=[w for w in r['found'] if not expected[w]]
   rows.append(r);print(r,flush=True)
 return rows
def live_sim():
 im,_,words,expected=load(16);other,_,_,_=load(8);p=ARPipeline(words);records=[]
 try:
  for name,count in [('static',180),('shift_rotate_tilt',45),('occlusion',30),('restore',150),('replacement',180)]:
   times=[];best=tracks=lost=0;found=set();false=set();final=[];sessions=set();dims=set();cover_ratio=[]
   for i in range(count):
    if name=='static':f=render(im)
    elif name=='shift_rotate_tilt':f=render(im,dx=i*.6,dy=i*.2,angle=i*.25,tilt=i*.35)
    elif name in ('occlusion','restore'):f=render(im,dx=26,dy=9,angle=11,tilt=15,cover=name=='occlusion')
    else:f=render(other)
    t=time.perf_counter();result=p.update(f);times.append(time.perf_counter()-t);out=result.output
    final=[w.word for w in result.words if w.match_count>0];found.update(final);false.update(w for w in final if not expected[w]);best=max(best,len(final));tracks+=out.state=='TRACK';lost+=not out.geometry_valid;sessions.add(out.session_id)
    if out.geometry_valid:dims.add(out.geometry['grid_rows'])
    if result.occlusion is not None:cover_ratio.append(result.occlusion)
    time.sleep(max(0,1/30-(time.perf_counter()-t)))
   r=dict(scenario=name,frames=count,track_frames=tracks,invalid_geometry_frames=lost,sessions=sorted(sessions),detected_sizes=sorted(dims),max_rendered=best,ever_rendered=sorted(found),last_rendered=final,false_positive=sorted(false),median_processing_fps=round(float(np.median(1/np.array(times))),2),minimum_processing_fps=round(1/max(times),2),max_occlusion=round(max(cover_ratio,default=0),3));records.append(r);print(r,flush=True)
 finally:p.close()
 return records
if __name__=='__main__':
 cv.setNumThreads(2);r={'recognition':recognition_tests()};(ROOT/'outputs/B1/regression_camera_sim.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');r['integrated']=live_sim();(ROOT/'outputs/B1/regression_camera_sim.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
