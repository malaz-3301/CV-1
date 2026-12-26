import numpy as np


def draw_status(result, words, fps, *, mirror=False, debug=False, paused=False):
    import cv2 as cv
    view = result.image.copy()
    out = result.output
    if out.geometry_valid and out.geometry is not None:
        raw = np.rint(out.geometry["corners"]).astype(np.int32)
        cv.polylines(view,[raw],True,(0,255,255),1,cv.LINE_AA)
        if debug and result.render_corners is not None:
            smooth = np.rint(result.render_corners).astype(np.int32)
            cv.polylines(view,[smooth],True,(255,255,0),1,cv.LINE_AA)
    if mirror:
        view = cv.flip(view,1)
    h,w = view.shape[:2]
    font = cv.FONT_HERSHEY_SIMPLEX
    scale = max(.28,min(.56,w/1800))
    line_h = max(17,round(34*scale))
    colors = {style.word:style for style in result.words}
    arabic = any(any("\u0600" <= ch <= "\u06ff" for ch in word) for word in words)
    if arabic:
        from src.B1.text import word_mask, draw_word
    arabic_size = max(12, line_h-3)

    def fit(text):
        fs=scale
        while fs>.18 and cv.getTextSize(text,font,fs,1)[0][0]>w-16:
            fs*=.85
        return fs

    rows=[[]]
    used=8
    for word in words:
        style=colors.get(word)
        if style is None or style.status == "pending":
            color=(190,190,190)
        elif style.status=="not_found":
            color=(95,95,255)
        else:
            color=style.color_bgr
        fs=fit(word)
        width=(word_mask(word,arabic_size).shape[1] if arabic else cv.getTextSize(word,font,fs,1)[0][0])+18
        if used+width>w and rows[-1]:
            rows.append([]);used=8
        rows[-1].append((used,word,color,fs))
        used+=width

    height=min(h, line_h*(len(rows)+1+2*int(debug))+8)
    y0=h-height
    bar=view[y0:]
    bar[:]=np.rint(bar.astype(np.float32)*.18).astype(np.uint8)
    state=f"State: {out.state} | AR: {result.status} | FPS: {fps:.1f}"
    if paused: state += " | PAUSED"
    cv.putText(view,state,(8,y0+line_h-3),font,fit(state),(255,255,255),1,cv.LINE_AA)
    for i,row in enumerate(rows):
        for x,word,color,fs in row:
            if arabic:
                draw_word(view,word,x,y0+line_h*(i+2)-3,arabic_size,color)
            else:
                cv.putText(view,word,(x,y0+line_h*(i+2)-3),font,fs,color,1,cv.LINE_AA)
    if debug:
        score="-" if result.identity is None else f"{100*result.identity:.0f}%"
        occlusion="-" if result.occlusion is None else f"{100*result.occlusion:.1f}%"
        delta="-" if result.pose_delta_px is None else f"{result.pose_delta_px:.2f}px"
        line=f"NCC {score} | Mask {occlusion} | Raw/smooth delta {delta} | Builds {result.overlay_builds} | {result.processing_ms:.1f}ms"
        cv.putText(view,line,(8,h-line_h-5),font,fit(line),(220,220,220),1,cv.LINE_AA)
        shape = "-" if out.geometry is None else f"{out.geometry['grid_rows']}x{out.geometry['grid_columns']}"
        recognition = f"Grid: {shape} | Read: {out.recognition_status} | Search: {out.search_status}"
        cv.putText(view,recognition,(8,h-5),font,fit(recognition),(220,220,220),1,cv.LINE_AA)
    return view
