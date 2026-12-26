"""Classical two-step Arabic recognition: body templates, then dot evidence."""
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
from time import perf_counter
import cv2 as cv
import numpy as np
from src.T3.recognition import Candidate
from .alphabet import ARABIC

GROUPS = ('ا','بتثني','جحخ','دذ','رز','سش','صض','طظ','عغ','فق','ك','ل','م','ه','و')
GROUP = {c:i for i,g in enumerate(GROUPS) for c in g}
# (above, below); ج has its dot inside the body's bowl, below its upper stroke.
DOTS = {c:(0,0) for c in ARABIC}
DOTS.update(dict(zip('بتثنيجخذزشضظغفق',[(0,1),(2,0),(3,0),(1,0),(0,2),(0,1),(1,0),(1,0),(1,0),(3,0),(1,0),(1,0),(1,0),(1,0),(2,0)])))
SIZE=24
BANK=Path(__file__).resolve().parents[2]/'data/B1/templates/arabic_templates.npz'

@dataclass
class Parts:
    body: np.ndarray
    dots: np.ndarray
    aspect: float
    signature: tuple
    dot_layout: np.ndarray
    full: np.ndarray
    component_signature: tuple | None = None


def normalize(mask):
    x,y,w,h=cv.boundingRect(mask)
    if not w or not h: return np.zeros((SIZE,SIZE),np.uint8)
    scale=20/max(w,h)
    a=cv.resize(mask[y:y+h,x:x+w],(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv.INTER_AREA if scale<1 else cv.INTER_LINEAR)
    out=np.zeros((SIZE,SIZE),np.uint8); h,w=a.shape; yy=(SIZE-h)//2; xx=(SIZE-w)//2
    out[yy:yy+h,xx:xx+w]=a
    return out


def hole_count(mask):
    _,hier=cv.findContours(mask.astype(np.uint8),cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
    return 0 if hier is None else int(np.sum(hier[0,:,3]>=0))

def count_dot_cores(mask):
    """Split touching dots only when erosion exposes distinct ink cores.

    This is a geometric estimate, not the count of the predicted letter.
    A fully merged, featureless blob may remain one component.
    """
    if min(mask.shape)<2 or max(mask.shape)<5:
        return 1
    distance=cv.distanceTransform(np.pad(mask.astype(np.uint8),1),cv.DIST_L2,5)[1:-1,1:-1]
    peak=float(distance.max())
    if peak<1.5:
        return 1
    best=1
    for fraction in (.65,.8):
        core=(distance>=peak*fraction).astype(np.uint8)
        n,_,stats,centers=cv.connectedComponentsWithStats(core,8)
        valid=[i for i in range(1,n) if stats[i,4]>=2]
        if 2<=len(valid)<=3 and all(np.linalg.norm(centers[i]-centers[j])>=max(2.,1.4*peak)
                                    for k,i in enumerate(valid) for j in valid[k+1:]):
            best=max(best,len(valid))
    return best


def split_ink(ink, *, measure_dot_cores=True):
    n,labels,stats,centers=cv.connectedComponentsWithStats(ink,8)
    h,w=ink.shape
    valid=[i for i in range(1,n) if stats[i,4]>=max(2,.0007*h*w) and stats[i,2]<.94*w and stats[i,3]<.94*h]
    if not valid: return None
    main=max(valid,key=lambda i:stats[i,4]); x,y,bw,bh,area=stats[main]
    if area<.007*h*w: return None
    body=(labels==main).astype(np.uint8)*255; dots=np.zeros_like(body)
    above=below=raw_above=raw_below=0
    for i in valid:
        if i==main: continue
        dx,dy,dw,dh,da=stats[i]; cx,cy=centers[i]
        if da>area*.70 or da<max(2,area*.012): continue
        if cx<x-.45*bw or cx>x+1.45*bw or cy<y-.8*max(bw,bh) or cy>y+bh+.8*max(bw,bh): continue
        dots[labels==i]=255
        # Inside the bowl (ج) belongs below; a dot clearly above the body is above.
        count=count_dot_cores(labels[dy:dy+dh,dx:dx+dw]==i) if measure_dot_cores else 1
        if cy < y+bh*.30:
            above+=count; raw_above+=1
        else:
            below+=count; raw_below+=1
    # Joint normalization preserves relative location of dots and body.
    union=body|dots; ux,uy,uw,uh=cv.boundingRect(union)
    scale=20/max(uw,uh); nw=max(1,round(uw*scale)); nh=max(1,round(uh*scale))
    layout=np.zeros((SIZE,SIZE),np.uint8)
    ly=(SIZE-nh)//2; lx=(SIZE-nw)//2
    layout[ly:ly+nh,lx:lx+nw]=cv.resize(dots[uy:uy+uh,ux:ux+uw],(nw,nh),interpolation=cv.INTER_AREA if scale<1 else cv.INTER_LINEAR)
    return Parts(normalize(body),dots,bw/bh,(above,below),layout,normalize(union),(raw_above,raw_below))


def split_cell(cell, *, measure_dot_cores=True):
    cell=np.asarray(cell)
    if cell.ndim!=2 or cell.dtype!=np.uint8 or min(cell.shape)<8: raise ValueError('Expected grayscale uint8 cell')
    # Estimate local paper brightness without smoothing away small dots.
    background=cv.morphologyEx(cell,cv.MORPH_CLOSE,np.ones((9,9),np.uint8))
    corrected=cv.divide(cell,np.maximum(background,1),scale=255)
    _,ink=cv.threshold(corrected,0,255,cv.THRESH_BINARY_INV|cv.THRESH_OTSU)
    # Remove long, edge-parallel rules only (outer frame or cell divider).
    # A thick perspective-warped rule can survive the 4.5% trim and be
    # mistaken for a glyph body, particularly in the four corner cells.
    edge=round(min(ink.shape)*.19)
    for axis in (0,1):
        a=ink if axis==0 else ink.T
        length=max(3,round(a.shape[1]*.62))
        rules=cv.morphologyEx(np.ascontiguousarray(a),cv.MORPH_OPEN,
                              np.ones((1,length),np.uint8))
        rules[edge:-edge]=0
        rules=cv.dilate(rules,np.ones((3,1),np.uint8))
        a[rules>0]=0
    # Trim edge/grid fragments, not small interior components.
    pad=max(1,round(min(cell.shape)*.045)); ink[:pad]=ink[-pad:]=0; ink[:,:pad]=ink[:,-pad:]=0
    return split_ink(ink, measure_dot_cores=measure_dot_cores)


@lru_cache(maxsize=1)
def _matrix_backend():
    """Choose a faster equivalent matrix product on this machine, or fall back.
    The probe uses fixed data, not a puzzle or word list.
    """
    rng=np.random.default_rng(17)
    a=rng.integers(0,2,(64,SIZE*SIZE)).astype(np.float32)
    b=rng.random((SIZE*SIZE,896),dtype=np.float32)
    try:
        reference=cv.gemm(a,b,1,None,0)
        test=a @ b
        if not np.allclose(reference,test,rtol=2e-5,atol=2e-4):
            return 'opencv'
        timings={}
        for name,fn in [('numpy',lambda:a@b),('opencv',lambda:cv.gemm(a,b,1,None,0))]:
            measured=[]
            for _ in range(4):
                t=perf_counter();fn();measured.append(perf_counter()-t)
            timings[name]=float(np.median(measured))
        return 'numpy' if timings['numpy'] < .80*timings['opencv'] else 'opencv'
    except (ValueError,RuntimeError,cv.error):
        return 'opencv'


class ArabicReader:
    def __init__(self,path=BANK):
        with np.load(path,allow_pickle=False) as d:
            self.letters=d['letters']; self.bodies=d['bodies']; self.layouts=d['layouts']; self.aspects=d['aspects']; self.signatures=d['signatures']; self.full=d['full']
        self.full_bits=self.full.reshape(len(self.letters),-1)>=100
        self.full_area=self.full_bits.sum(1)
        self.full_columns=np.ascontiguousarray(self.full_bits.T,dtype=np.float32)
        self.full_dist_columns=np.ascontiguousarray(np.stack([cv.distanceTransform((~m.reshape(SIZE,SIZE)).astype(np.uint8),cv.DIST_L2,3).ravel() for m in self.full_bits]).T)
        self.group_ids=np.array([GROUP[c] for c in self.letters])
        self.body_bits=self.bodies.reshape(len(self.letters),-1)>=100
        self.layout_bits=self.layouts.reshape(len(self.letters),-1)>=80
        self.body_area=self.body_bits.sum(1); self.layout_area=self.layout_bits.sum(1)
        self.body_float=np.ascontiguousarray(self.body_bits,dtype=np.float32)
        self.layout_float=np.ascontiguousarray(self.layout_bits,dtype=np.float32)
        self.body_dist=np.stack([cv.distanceTransform((~m.reshape(SIZE,SIZE)).astype(np.uint8),cv.DIST_L2,3).ravel() for m in self.body_bits])
        self.holes=np.array([hole_count(m.reshape(SIZE,SIZE)) for m in self.body_bits])
        self.body_columns=np.ascontiguousarray(self.body_float.T)
        self.distance_columns=np.ascontiguousarray(self.body_dist.T)
        self.layout_columns=np.ascontiguousarray(self.layout_float.T)
        self.group_indices=[np.flatnonzero(self.group_ids==i) for i in range(len(GROUPS))]
        self.letter_indices=[np.flatnonzero(self.letters==c) for c in ARABIC]

    @staticmethod
    def _product(vectors, columns):
        vectors=np.ascontiguousarray(vectors,dtype=np.float32)
        if _matrix_backend()=="numpy":
            return vectors @ columns
        return cv.gemm(vectors, columns, 1, None, 0)

    def read(self,cell):
        return self.read_many([cell])[0]

    def _rank_batch(self,parts):
        b=np.stack([p.body.ravel()>=100 for p in parts]); d=np.stack([p.dot_layout.ravel()>=80 for p in parts])
        areas=b.sum(1)[:,None]; dots=d.sum(1)[:,None]
        dist=np.stack([cv.distanceTransform((~m.reshape(SIZE,SIZE)).astype(np.uint8),cv.DIST_L2,3).ravel() for m in b])
        # Stage 1: body-only shape, aspect and holes, independent of dots.
        overlap=self._product(b,self.body_columns)
        iou=overlap/np.maximum(self.body_area+areas-overlap,1)
        chamfer=(self._product(b,self.distance_columns)/np.maximum(areas,1)+self._product(dist,self.body_columns)/self.body_area)/2
        aspect=np.array([p.aspect for p in parts])[:,None]
        body=.42*iou+.44*np.exp(-chamfer/2)+.14*np.exp(-np.abs(np.log(self.aspects/aspect)))
        holes=np.array([hole_count(m.reshape(SIZE,SIZE)) for m in b])[:,None]
        body*=np.where(self.holes==holes,1.,.86)
        groups=np.stack([body[:,ids].max(1) for ids in self.group_indices],axis=1)
        allowed=np.argsort(-groups,axis=1)[:,:4]
        # Stage 2: dot count, side and layout. The signatures are observed
        # components, not assumed true counts when adjacent dots have merged.
        shared=self._product(d,self.layout_columns)
        union=self.layout_area+dots-shared
        dot_iou=np.divide(shared,union,out=np.ones_like(union,dtype=float),where=union>0)
        delta=np.abs(self.signatures[None,:,:]-np.array([p.component_signature if p.component_signature is not None else p.signature for p in parts])[:,None,:]).sum(2)
        dot_score=.70*np.exp(-1.6*delta)+.30*dot_iou
        f=np.stack([p.full.ravel()>=100 for p in parts]); fa=f.sum(1)[:,None]
        
        overlap_f=self._product(f,self.full_columns)
        full_iou=overlap_f/np.maximum(self.full_area+fa-overlap_f,1)
        full_chamfer=self._product(f,self.full_dist_columns)/np.maximum(fa,1)
        full_score=.45*full_iou+.55*np.exp(-full_chamfer/1.6)
        # Whole-glyph comparison is a secondary shape consistency check, not a replacement for body and dots.
        # Bank signatures describe raw components, including merged dots.
        # Keep that comparable for classification; the refined geometric
        # signature is measured separately and is never inferred from labels.
        score=.42*body+.20*dot_score+.38*full_score
        score[~np.any(self.group_ids[None,:,None]==allowed[:,None,:],axis=2)]=0
        letters=np.stack([score[:,ids].max(1) for ids in self.letter_indices],axis=1)
        result=[]
        for scores in letters:
            ranks=np.argsort(-scores,kind='stable')[:3]
            result.append(tuple(Candidate(ARABIC[i],float(scores[i])) for i in ranks) if scores[ranks[0]]>=.43 else ())
        return result

    def read_many(self,cells,cancelled=None):
        # Chunked matrix multiplication keeps worker latency and memory bounded.
        result=[]
        for start in range(0,len(cells),64):
            if cancelled is not None and cancelled(): raise RuntimeError('Recognition cancelled')
            parts=[split_cell(np.ascontiguousarray(cell), measure_dot_cores=False) for cell in cells[start:start+64]]
            valid=[i for i,p in enumerate(parts) if p is not None]
            out=[() for _ in parts]
            if valid:
                ranked=self._rank_batch([parts[i] for i in valid])
                for i,r in zip(valid,ranked):out[i]=r
            result.extend(out)
        return tuple(result)

@lru_cache(maxsize=1)
def arabic_reader(): return ArabicReader()


def reader_for(words):
    from .alphabet import language_of_words
    if language_of_words(words)=='ar': return arabic_reader()
    from src.T3.pipeline import _default_reader
    return _default_reader()
