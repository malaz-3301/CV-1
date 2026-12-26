"""B1 required AR/EN comparison and dot visibility under controlled sampling.
Synthetic isolated cells, not camera measurements. No fitting or runtime truth use.
"""
import argparse,csv,json
from collections import Counter
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import ImageFont
from src.B1.alphabet import ARABIC, ENGLISH
from src.B1.recognition import ArabicReader, DOTS, split_cell
from src.T3.pipeline import _default_reader
from experiments.B1.generate_assets import glyph

SIZES=(16,20,24,32,40,48,64,96)
CONDITIONS=('clean','gaussian','motion')

def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def cells_for(fontpath, alphabet, size, condition):
    font=ImageFont.truetype(str(fontpath),119)
    cells=[]; labels=[]
    for ch in alphabet:
        img=glyph(font,ch)
        for dx,dy in ((0,0),(3,-3),(-3,3)):
            shifted=cv.warpAffine(img,np.float32([[1,0,dx],[0,1,dy]]),(160,160))
            a=cv.resize(255-shifted,(size,size),interpolation=cv.INTER_AREA)
            if condition=='gaussian': a=cv.GaussianBlur(a,(5,5),.8)
            if condition=='motion': a=cv.filter2D(a,-1,np.ones((1,3),np.float32)/3)
            cells.append(a);labels.append(ch)
    return cells,labels

def evaluate(ar_fonts,en_fonts,out):
    out.mkdir(parents=True,exist_ok=True); cv.setNumThreads(2)
    raw=[]; summary=[]; mistakes=[]; matrices={}
    for language,alphabet,fonts,reader in [('ar',ARABIC,ar_fonts,ArabicReader()),('en',ENGLISH,en_fonts,_default_reader())]:
        for size in SIZES:
            for condition in CONDITIONS:
                subset=[]
                for font in fonts:
                    cells,labels=cells_for(font,alphabet,size,condition)
                    # Same sampled cell dimensions and degradations, then upscale to
                    # 48 px as a standardized recognition input. No new detail added.
                    inputs=[cv.resize(a,(48,48),interpolation=cv.INTER_CUBIC) for a in cells]
                    for ch,cell,candidates in zip(labels,inputs,reader.read_many(inputs)):
                        predicted=candidates[0].letter if candidates else '?'
                        p=split_cell(cell) if language=='ar' else None
                        expected=DOTS[ch] if language=='ar' else None
                        observed=p.signature if p else None
                        row=dict(language=language,font=Path(font).name,cell_px=size,condition=condition,actual=ch,predicted=predicted,correct=int(ch==predicted),expected_above=expected[0] if expected else '',expected_below=expected[1] if expected else '',observed_above=observed[0] if observed else '',observed_below=observed[1] if observed else '',dot_signature_correct=int(observed==expected) if expected and sum(expected)>0 else '',dot_count_correct=int(observed is not None and sum(observed)==sum(expected)) if expected and sum(expected)>0 else '')
                        raw.append(row);subset.append(row)
                dots=[r for r in subset if r['dot_signature_correct']!='']
                summary.append(dict(language=language,cell_px=size,condition=condition,n=len(subset),accuracy=sum(r['correct'] for r in subset)/len(subset),dotted_n=len(dots),dot_signature_rate=sum(r['dot_signature_correct'] for r in dots)/len(dots) if dots else '',dot_count_rate=sum(r['dot_count_correct'] for r in dots)/len(dots) if dots else ''))
                counts=Counter((r['actual'],r['predicted']) for r in subset)
                matrix=[{'actual':a,**{b:counts[a,b] for b in alphabet+'?'}} for a in alphabet]
                write_csv(out/f'confusion_{language}_{size}_{condition}.csv',matrix)
                if size==48 and condition=='clean': matrices[language]={'accuracy':summary[-1]['accuracy'],'samples':len(subset),'file':f'confusion_{language}_{size}_{condition}.csv'}
                if language=='ar':
                    for (a,b),count in counts.most_common():
                        if a!=b: mistakes.append(dict(cell_px=size,condition=condition,actual=a,predicted=b,count=count))
    write_csv(out/'samples.csv',raw);write_csv(out/'summary.csv',summary);write_csv(out/'arabic_errors.csv',mistakes)
    thresholds={}
    for condition in CONDITIONS:
        qualifying=[r['cell_px'] for r in summary if r['language']=='ar' and r['condition']==condition and r['dot_signature_rate']>=.95]
        thresholds[condition]=min(qualifying,default=None)
    count_thresholds={c:min((r['cell_px'] for r in summary if r['language']=='ar' and r['condition']==c and r['dot_count_rate']>=.95),default=None) for c in CONDITIONS}
    report=dict(method='Controlled synthetic isolated cells; two font variants per script in supplied run, three translations; same pixel sizes and blur conditions. Count and above/below signature compared with nominal Arabic dots; adjacent dots may merge even at high resolution. No camera inference. 95% signature rate is an experiment threshold, not a project grading rule.',fonts={'ar':[Path(x).name for x in ar_fonts],'en':[Path(x).name for x in en_fonts]},comparison_at_48px_clean=matrices,minimum_tested_cell_px_at_95pct_correct_dot_signature=thresholds,minimum_tested_cell_px_at_95pct_correct_dot_count=count_thresholds,summary=summary)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='summary'},ensure_ascii=False,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ar-fonts',nargs='+',required=True);p.add_argument('--en-fonts',nargs='+',required=True);p.add_argument('--output',type=Path,default=Path('outputs/B1/verification_v32/required_evaluation'));a=p.parse_args();evaluate(a.ar_fonts,a.en_fonts,a.output)
