import csv
import json
from pathlib import Path
import numpy as np


SCENARIOS = {
    "stationary": "Clean, solved sheet held still for the entire measured interval.",
    "translation": "Move the solved sheet left/right and up/down.",
    "rotation": "Rotate the solved sheet in its plane, slowly then normally.",
    "perspective": "Tilt the solved sheet in both directions.",
    "distance": "Move the solved sheet nearer/farther; hold at each extreme.",
    "lighting": "Change illumination and cast a local shadow without covering letters.",
    "hand": "Cover roughly 10%, then 20–25% of grid with hand; uncover.",
    "pen": "Pass a pen across highlighted words, stop briefly, then remove.",
    "loss_recovery": "Remove the solved sheet completely; then return it.",
    "replacement": "Replace the solved sheet with a different printed puzzle; verify no old highlights.",
    "mirror_reset": "Toggle mirror, reset, and verify recovery on the same live sheet.",
}


def corner_error(predicted, annotated):
    p,a = np.asarray(predicted,float),np.asarray(annotated,float)
    if p.shape!=(4,2) or a.shape!=(4,2) or not np.isfinite(p).all() or not np.isfinite(a).all():
        raise ValueError("Four finite 2D corners required")
    for q in (p,a):
        edges=np.roll(q,-1,axis=0)-q
        cross=edges[:,0]*np.roll(edges,-1,axis=0)[:,1]-edges[:,1]*np.roll(edges,-1,axis=0)[:,0]
        if not (np.all(cross>0) or np.all(cross<0)):
            raise ValueError("Corners must form a convex quadrilateral in cyclic order")
    candidates=[np.roll(q,i,axis=0) for q in (a,a[::-1]) for i in range(4)]
    best=min(candidates,key=lambda q: float(np.sum((p-q)**2)))
    distances=np.linalg.norm(p-best,axis=1)
    return dict(mean_px=float(distances.mean()),rmse_px=float(np.sqrt(np.mean(distances**2))),
                max_px=float(distances.max()),per_corner_px=distances.tolist(),
                matched_annotation=best.tolist())


def occlusion_leakage(raw, masked, unmasked, ground_truth, tolerance=2):
    raw,masked,unmasked=map(np.asarray,(raw,masked,unmasked))
    gt=np.asarray(ground_truth,bool)
    if raw.shape!=masked.shape or raw.shape!=unmasked.shape or raw.ndim!=3 or raw.shape[2]!=3 or gt.shape!=raw.shape[:2]:
        raise ValueError("All images and ground truth must share camera coordinates")
    def changed(im):
        return np.max(np.abs(im.astype(np.int16)-raw.astype(np.int16)),axis=2)>tolerance
    crossing=gt & changed(unmasked)
    n=int(crossing.sum())
    leakage=int((crossing & changed(masked)).sum())
    return dict(overlay_crossing_pixels=n,leaked_pixels=leakage,
                protected_ratio=None if n==0 else 1-leakage/n)


def minimum_cell_side(annotated, rows, cols):
    from .pose_smoothing import _homography
    from .projection import project_points
    if not (8<=rows<=16 and 8<=cols<=16):
        raise ValueError("Expected 8–16 grid dimensions")
    src=np.array([[0,0],[cols,0],[cols,rows],[0,rows]],float)
    H=_homography(src,np.asarray(annotated,float),"numpy")
    y,x=np.indices((rows+1,cols+1))
    p=project_points(H,np.column_stack((x.ravel(),y.ravel()))).reshape(rows+1,cols+1,2)
    return float(min(np.linalg.norm(np.diff(p,axis=0),axis=-1).min(),
                     np.linalg.norm(np.diff(p,axis=1),axis=-1).min()))


def read_trial(folder):
    folder=Path(folder)
    meta=json.loads((folder/"trial.json").read_text(encoding="utf-8"))
    with (folder/"frames.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    return meta,rows


def summarize_trial(folder):
    meta,rows=read_trial(folder)
    if not rows:
        return dict(scenario=meta["scenario"],frames=0,fps_status="NOT_MEASURED",
                    detection_status="NOT_MEASURED")
    def nums(key):
        return np.array([float(r[key]) for r in rows if r.get(key) not in ("",None)],float)
    fps=nums("fps")
    reported=float(np.median(fps)) if len(fps) else None
    duration=float(rows[-1]["elapsed_s"])
    exact_res=all((int(r["width"]),int(r["height"]))==(1280,720) for r in rows)
    enough=duration>=5 and len(rows)>=30 and len(fps)>=29
    active=nums("ar_active")
    overlay_ratio=float(active.mean())
    detection=float(nums("full_detection").mean())
    tracked=float(nums("tracking_good").mean())
    fps_status=("PASS" if reported>=15 else "FAIL") if enough and exact_res else (
        "WRONG_RESOLUTION" if not exact_res else "INSUFFICIENT_SAMPLE")
    if meta["scenario"]!="stationary":
        detection_status="NOT_APPLICABLE"
    elif not enough:
        detection_status="INSUFFICIENT_SAMPLE"
    elif not meta.get("started_with_ar",False) or overlay_ratio<.9:
        detection_status="BASELINE_NOT_STABLE"
    else:
        detection_status="PASS" if detection<=.2 else "FAIL"
    return dict(scenario=meta["scenario"],frames=len(rows),duration_s=duration,
        resolution="1280x720" if exact_res else "OTHER",median_fps=reported,
        fps_status=fps_status,full_detection_ratio=detection,detection_status=detection_status,
        tracking_ratio=tracked,ar_active_ratio=overlay_ratio,
        median_pipeline_ms=float(np.median(nums("pipeline_ms"))),
        median_t4_ms=float(np.median(nums("t4_ms"))),
        new_overlay_builds=int(rows[-1]["overlay_builds"])-int(meta["overlay_builds_before"]),
        new_word_searches=int(rows[-1]["word_searches"])-int(meta["word_searches_before"]),
        recognition_submissions=int(nums("recognition_submitted").sum()),
        redetections=int(nums("redetection").sum()),
        evidence_note="Visual/corner/occlusion acceptance requires independent annotation and observation.")


def collect_corner_results(folder):
    results=[]
    for p in sorted(Path(folder).glob("snapshots/*/annotation.json")):
        d=json.loads(p.read_text(encoding="utf-8"))
        results.append(dict(snapshot=p.parent.name,**d))
    return results
