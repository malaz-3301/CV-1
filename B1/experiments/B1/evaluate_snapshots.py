"""Offline evaluation of ORIGINAL camera snapshots (S), not rendered overlays.
Use the reference for the corresponding upright printed sheet only. No runtime input.
"""
import argparse,json,csv,glob
from pathlib import Path
from collections import Counter
import cv2 as cv
import numpy as np
from src.B1.recognition import ArabicReader,DOTS,split_cell
from src.B1.alphabet import ARABIC
from src.B1.grid import detect_arabic_grid
from src.T3.t2_bridge import extract_grid
from src.T4.geometry import calculate_projected_cell_sizes

def run(paths,truth_path,out):
    truth=np.array(json.loads(Path(truth_path).read_text(encoding='utf-8'))['grid']); reader=ArabicReader(); results=[];samples=[]
    for path in paths:
        frame=cv.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv.IMREAD_COLOR)
        if frame is None:raise ValueError(f'Cannot decode {path}')
        geometry=detect_arabic_grid(frame); row={'file':str(path),'frame_width':frame.shape[1],'frame_height':frame.shape[0],'detected':None,'min_cell_px':None,'accuracy':None,'dot_count_rate':None,'dot_signature_rate':None}
        if geometry is not None:
            grid,_=extract_grid(frame,geometry);row['detected']=grid.rows
            if (grid.rows,grid.cols)==truth.shape:
                dims=calculate_projected_cell_sizes(geometry['source_points'],grid.rows);row['min_cell_px']=float(dims['min_cell_size'])
                cells=grid.cell_images.reshape(-1,48,48); candidates=reader.read_many(cells); count=[];sig=[];correct=[]
                for i,(ch,cell,c) in enumerate(zip(truth.flat,cells,candidates)):
                    p=split_cell(cell);obs=p.signature if p else None; pred=c[0].letter if c else '?';exp=DOTS[ch];correct.append(pred==ch)
                    if sum(exp):count.append(obs is not None and sum(obs)==sum(exp));sig.append(obs==exp)
                    samples.append(dict(file=str(path),row=i//grid.cols,col=i%grid.cols,actual=ch,predicted=pred,expected_above=exp[0],expected_below=exp[1],observed_above=obs[0] if obs else '',observed_below=obs[1] if obs else ''))
                row.update(accuracy=float(np.mean(correct)),dot_count_rate=float(np.mean(count)),dot_signature_rate=float(np.mean(sig)))
        results.append(row)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'note':'Upright original frames only; no AR overlay, no ground truth used by the detector/reader. Minimum size is projected cell size, not resized 48px crop. No claim of universal threshold.','results':results},ensure_ascii=False,indent=2),encoding='utf-8')
    if samples:
        with out.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)
        counts=Counter((r['actual'],r['predicted']) for r in samples)
        with out.with_name(out.stem+'_confusion.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['actual',*ARABIC,'?']);w.writerows([[a,*[counts[a,b] for b in ARABIC+'?']] for a in ARABIC])
    print(out.read_text(encoding='utf-8'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--images',nargs='+',required=True);p.add_argument('--truth',required=True);p.add_argument('--output',type=Path,default=Path('outputs/B1/verification_v32/camera_snapshot_evaluation.json'));a=p.parse_args();cv.setNumThreads(2); paths=[]
    for pattern in a.images:
        matches=sorted(glob.glob(pattern))
        if not matches: p.error(f"No image matches: {pattern}")
        paths.extend(matches)
    run(list(dict.fromkeys(paths)),a.truth,a.output)
