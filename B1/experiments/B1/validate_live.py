"""Summarize an actual live CLI CSV, without dropping slow or startup frames."""
import argparse,csv,json,statistics
from pathlib import Path

def summarize(csv_path,truth_path):
    with Path(csv_path).open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError('Empty capture')
    truth=json.loads(Path(truth_path).read_text(encoding='utf-8'))
    expected={w for w,paths in truth['words'].items() if paths}
    fps=[float(r['fps']) for r in rows]
    match=lambda r: set(r['rendered_word_names'].split())
    tracked=[r for r in rows if r['state']=='TRACK']
    complete=[r for r in tracked if match(r)==expected]
    false_positive=set().union(*(match(r)-expected for r in rows))
    last=next((r for r in reversed(tracked) if r.get('resolved_grid')),None)
    acc=None
    if last:
        actual=last['resolved_grid'].split('/'); reference=[''.join(r) for r in truth['grid']]
        if len(actual)==len(reference) and all(len(a)==len(b) for a,b in zip(actual,reference)):
            acc=sum(a==b for x,y in zip(actual,reference) for a,b in zip(x,y))/sum(map(len,reference))
    resolution=sorted({(int(r['width']),int(r['height'])) for r in rows})
    rolling=[statistics.median(fps[i:i+30]) for i in range(len(fps)-29)]
    return dict(frames=len(rows),resolution=resolution,median_fps=statistics.median(fps),min_fps=min(fps),
        frames_below_15=sum(f<15 for f in fps),min_rolling_median_30=min(rolling) if rolling else None,
        median_fps_pass=statistics.median(fps)>=15,strict_no_dip_pass=min(fps)>=15,resolution_pass=resolution==[(1280,720)],
        full_detection_rate=sum(int(r['full_detection']) for r in rows)/len(rows),track_frames=len(tracked),
        expected_found_words=sorted(expected),last_tracked_words=sorted(match(tracked[-1])) if tracked else [],
        all_words_correct_track_frames=len(complete),false_positive_words=sorted(false_positive),last_resolved_cell_accuracy=acc,
        note='Detection rate is a whole-run measure; use a static run to compare against the 20% requirement. CSV cannot prove visual overlay alignment.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--metrics',required=True);p.add_argument('--truth',required=True);a=p.parse_args()
    print(json.dumps(summarize(a.metrics,a.truth),ensure_ascii=False,indent=2))
