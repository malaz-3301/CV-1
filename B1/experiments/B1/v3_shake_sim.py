import cv2 as cv,numpy as np,time,json
from experiments.B1.regression_camera_sim import load,render
from src.T5.integration import ARPipeline
from pathlib import Path
cv.setNumThreads(2);im,_,words,expected=load(16); other=load(8)[0];p=ARPipeline(words); results=[]
try:
 for label,n in [('static',190),('jitter',60),('brief_loss',4),('return',160),('replace',180)]:
  maxwords=0; states={}; last=[]; times=[]; recovery=[]; wrong=set(); geometries=set()
  for i in range(n):
   if label=='brief_loss':f=np.full((720,1280,3),205,np.uint8)
   elif label=='jitter': f=render(im,dx=9*np.sin(i*.5),dy=6*np.cos(i*.7),angle=2*np.sin(i*.4))
   elif label=='return':f=render(im,dx=35,dy=8,angle=5)
   elif label=='replace':f=render(other)
   else:f=render(im)
   t=time.perf_counter();r=p.update(f); times.append(time.perf_counter()-t);o=r.output;states[o.state]=states.get(o.state,0)+1;last=[w.word for w in r.words if w.match_count>0];maxwords=max(maxwords,len(last));wrong.update(w for w in last if not expected[w]);recovery.append(r.recovery_status)
   if o.geometry_valid: geometries.add(o.geometry['grid_rows'])
   time.sleep(max(0,1/30-(time.perf_counter()-t)))
  a=dict(scenario=label,frames=n,states=states,max_words=maxwords,last=last,false_words=sorted(wrong),recovered=recovery.count('VERIFIED'),sizes=sorted(geometries),median_processing_fps=round(float(np.median(1/np.array(times))),2),minimum_processing_fps=round(1/max(times),2));print(a,flush=True);results.append(a)
finally:p.close()
(Path(__file__).resolve().parents[2]/'outputs/B1/v3_shake_sim.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
