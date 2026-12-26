import cv2 as cv,numpy as np,time,json,sys
from pathlib import Path
from src.T5.integration import ARPipeline
from experiments.B1.regression_camera_sim import load,render
cv.setNumThreads(2)
im16,_,words,expected16=load(16);im8,_,_,expected8=load(8)
photo=cv.imread(str(Path(__file__).resolve().parents[2]/'outputs/B1/history_v31/refinement_v31/snapshots/snapshot_20261225_042842_892787.webp'))
blank=np.full((720,1280,3),205,np.uint8)
phases=[('photo_static',photo,240,expected16),('blank',blank,36,None),('8x8',render(im8),210,expected8),('16x16',render(im16),240,expected16)]
p=ARPipeline(words); outrows=[]
try:
 for name,f,n,expected in phases:
  fps=[];states={};maxwords=0;bad=0;found=set();sizes=set();known=0;searches=0;firsttrack=None;full=0
  for i in range(n):
   start=time.perf_counter(); res=p.update(f); o=res.output; elapsed=time.perf_counter()-start;fps.append(1/elapsed);states[o.state]=states.get(o.state,0)+1;full+=o.full_detection
   if o.geometry_valid:sizes.add(o.geometry['grid_rows'])
   if o.state=='TRACK' and firsttrack is None:firsttrack=i+1
   if o.consensus_known_cells:known=max(known,o.consensus_known_cells)
   if o.search_status=='SEARCH_COMPLETED':searches+=1
   w={z.word for z in res.words if z.match_count>0};found.update(w);maxwords=max(maxwords,len(w));bad+=int(any(not expected or not expected.get(z) for z in w))
   time.sleep(max(0,1/30-elapsed))
  row=dict(phase=name,frames=n,states=states,first_track_frame=firsttrack,median_processing_fps=float(np.median(fps)),full_detection_rate=full/n,detected_sizes=sorted(sizes),max_known=known,max_words=maxwords,words=sorted(found),frames_with_unexpected_word=bad,final_searches=searches)
  outrows.append(row);print(row,flush=True)
finally:p.close()
Path(sys.argv[1]).write_text(json.dumps(outrows,ensure_ascii=False,indent=2))
