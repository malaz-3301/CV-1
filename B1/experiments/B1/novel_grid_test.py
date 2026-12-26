"""Optional offline generalization test. Supply an installed Arabic font path; no font shipped."""
import argparse,json
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from experiments.B1.generate_assets import board
from experiments.B1.regression_camera_sim import render,ROOT
from src.B1.recognition import ArabicReader
from src.B1.grid import detect_arabic_grid
from src.T3.t2_bridge import extract_grid
from src.T3.orientation import detect_orientation

def run(font):
 words=['نور','علم','فجر','ورد','صبر','خيل','حلم','طريق'];missing='مستحيل';r=ArabicReader();results=[]
 for n in (9,11,13,14,15,16):
  grid,_=board(n,words,missing,3842+n);truth=np.array(grid);cell=120;size=n*cell
  im=Image.new('L',(size,size),255);d=ImageDraw.Draw(im);f=ImageFont.truetype(font,89);d.rectangle((0,0,size-1,size-1),outline=0,width=7)
  for y,x in np.ndindex(n,n):
   ch=grid[y][x];a,b,c,e=d.textbbox((0,0),ch,font=f);d.text(((x+.5)*cell-(a+c)/2,(y+.5)*cell-(b+e)/2),ch,font=f,fill=0)
  frame=render(np.asarray(im),500,angle=180 if n%2 else 270);g=detect_arabic_grid(frame);out={'n':n,'font':Path(font).name,'detected':None,'accuracy':None,'found':[],'false_positive':[]}
  if g is not None:
   gr,_=extract_grid(frame,g);o=detect_orientation(gr.cell_images,words+[missing],gr.neighbors,r.read);out['detected']=gr.rows
   if o.winner:
    m=np.array([[z[0].letter if z else '?' for z in row] for row in o.winner.candidates]);out['accuracy']=round(float(max((np.rot90(m,k)==truth).mean() for k in range(4))),4) if m.shape==truth.shape else 0
    out['found']=[w.word for w in o.winner.words if w.found];out['false_positive']=[w for w in out['found'] if w==missing]
  results.append(out);print(out,flush=True)
 (ROOT/'outputs/B1/novel_grid_test.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--font',required=True);a=p.parse_args();cv.setNumThreads(2);run(a.font)
