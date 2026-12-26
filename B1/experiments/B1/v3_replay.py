"""Replay recorded OCR matrices (not a camera benchmark). Truth is evaluator only."""
import argparse,csv,json
from pathlib import Path
from collections import Counter
import numpy as np
from src.T4.stability import TemporalVoter
from src.T4.partial_preview import PartialWordPreview

def replay(csv_path, truth_path):
    truth=json.loads(Path(truth_path).read_text(encoding='utf-8'))
    words=tuple(truth['words']); expected={(w,tuple(map(tuple,p))) for w,paths in truth['words'].items() for p in paths}
    voter=TemporalVoter(); preview=PartialWordPreview(words); session=None; hist=Counter(); wrong=0; count=0; first=None
    with open(csv_path,encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['session']!=session:
                voter.reset();preview.reset();session=row['session']
            if not row['reading_grid']:continue
            matrix=np.array([list(s) for s in row['reading_grid'].split('/')]); voter.add_matrix(matrix)
            consensus,_=voter.get_consensus(); solution=preview.update(consensus)
            paths={(i['word'],tuple(map(tuple,p['cells']))) for i in solution['results'] for p in i['matches']} if solution else set()
            found={w for w,p in paths&expected};hist[len(found)]+=1;wrong+=len(paths-expected);count+=1
            if paths==expected and first is None:first=int(row['frame'])
    return dict(readings=count,correct_word_count_histogram=dict(hist),wrong_path_observations=wrong,first_complete_preview_frame=first)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--csv',required=True);ap.add_argument('--truth',default='data/B1/tests/grid_16/truth.json');a=ap.parse_args();print(json.dumps(replay(a.csv,a.truth),ensure_ascii=False,indent=2))
