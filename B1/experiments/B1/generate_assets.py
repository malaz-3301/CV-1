"""Offline typography only (Pillow, already used in T3); no fonts redistributed."""
import argparse, json, random
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from src.B1.alphabet import ARABIC
from src.B1.recognition import split_ink, normalize, BANK
from src.T3.fixtures import build_neighbor_map
from src.T3.word_search import search_exact


def glyph(font,c,size=160):
    a=Image.new('L',(size,size),0); d=ImageDraw.Draw(a)
    l,t,r,b=d.textbbox((0,0),c,font=font); d.text(((size-r+l)/2-l,(size-b+t)/2-t),c,font=font,fill=255)
    return np.asarray(a)


def make_bank(paths):
    # Render isolated glyphs, not puzzle cells; model camera sampling at four scales.
    from src.B1.recognition import split_cell
    records=[]
    for path in paths:
        f=ImageFont.truetype(str(path),119)
        for c in ARABIC:
            a=glyph(f,c)
            for res,sigma in ((64,0),(32,.45),(24,.6),(18,.65)):
                small=cv.resize(a,(res,res),interpolation=cv.INTER_AREA)
                if sigma: small=cv.GaussianBlur(small,(3,3),sigma)
                small=cv.resize(255-small,(48,48),interpolation=cv.INTER_CUBIC)
                p=split_cell(small)
                if p is not None:
                    records.append((c,p.body,p.dot_layout,p.aspect,p.signature,p.full,Path(path).name))
    BANK.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(BANK,**{k:np.asarray(v) for k,v in zip(('letters','bodies','layouts','aspects','signatures','full','fonts'),zip(*records))})


def board(n,words,missing,seed):
    rng=random.Random(seed); grid=[[None]*n for _ in range(n)]
    directions=[(0,-1),(1,0),(1,1),(-1,-1),(0,1),(-1,0),(1,-1),(-1,1)]
    for i,word in enumerate(words):
        dr,dc=directions[i%8]; options=[]
        for r in range(n):
            for c in range(n):
                path=[(r+j*dr,c+j*dc) for j in range(len(word))]
                if all(0<=y<n and 0<=x<n and grid[y][x] in (None,ch) for (y,x),ch in zip(path,word)): options.append(path)
        path=rng.choice(options)
        for (r,c),ch in zip(path,word):grid[r][c]=ch
    free=[(r,c) for r in range(n) for c in range(n) if grid[r][c] is None]; rng.shuffle(free)
    used={c for row in grid for c in row if c}; unused=[c for c in ARABIC if c not in used]
    for k,(r,c) in enumerate(free):grid[r][c]=unused[k] if k<len(unused) else rng.choice(ARABIC)
    results=search_exact(grid,words+[missing],build_neighbor_map(n,n))
    if results[-1].found or not all(r.found for r in results[:-1]): raise ValueError('Invalid puzzle')
    assert set(''.join(''.join(row) for row in grid))==set(ARABIC)
    return grid,results


def make_sheet(n,path,seed,words,missing,inner=False):
    grid,results=board(n,words,missing,seed)
    folder=Path('data/B1/tests')/f'grid_{n}'; folder.mkdir(parents=True,exist_ok=True)
    page=Image.new('L',(2480,3508),255); d=ImageDraw.Draw(page)
    start=240; y0=420; cell=2000//n; size=cell*n
    font=ImageFont.truetype(str(path),round(cell*.74))
    title=ImageFont.truetype(str(path),90); label=ImageFont.truetype(str(path),67)
    d.text((1240,190),f'اختبار الحروف العربية {n} × {n}',font=title,anchor='mm',fill=0)
    d.rectangle((start,y0,start+size,y0+size),outline=0,width=9)
    if inner:
        for i in range(1,n):
            d.line((start+i*cell,y0,start+i*cell,y0+size),fill=0,width=3)
            d.line((start,y0+i*cell,start+size,y0+i*cell),fill=0,width=3)
    for r in range(n):
        for c in range(n):
            ch=grid[r][c]; l,t,rr,b=d.textbbox((0,0),ch,font=font)
            d.text((start+(c+.5)*cell-(l+rr)/2,y0+(r+.5)*cell-(t+b)/2),ch,font=font,fill=0)
    d.text((1240,y0+size+145),'الكلمات المطلوبة',font=title,anchor='mm',fill=0)
    for i,w in enumerate(words+[missing]):d.text((1740 if i%2==0 else 740,y0+size+265+(i//2)*110),w,font=label,anchor='mm',fill=0)
    page.save(folder/'print.png',dpi=(300,300)); page.crop((start,y0,start+size,y0+size)).save(folder/'grid.png')
    (folder/'words.txt').write_text('\n'.join(words+[missing])+'\n',encoding='utf-8')
    (folder/'truth.json').write_text(json.dumps(dict(rows=n,cols=n,grid=grid,font=Path(path).name,words={r.word:[m.cells for m in r.matches] for r in results},coordinates='zero-based row/column from physical top-left'),ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--fonts',nargs='+',required=True); p.add_argument('--test-fonts',nargs=2,required=True); a=p.parse_args()
    make_bank(a.fonts)
    words=['كتاب','قلم','بيت','شمس','بحر','نجم','خريف','صديق']
    for n in (8,10,12,16):make_sheet(n,a.test_fonts[n%4==0],120+n,words[:min(8,n)],'مستحيل',inner=False)
if __name__=='__main__':main()
