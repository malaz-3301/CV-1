"""Arabic UI typography only. Cache glyph masks, never run OCR or ML."""
from functools import lru_cache
from pathlib import Path
import os
import numpy as np

@lru_cache(maxsize=32)
def _font(size):
    from PIL import ImageFont, features
    if not features.check_feature('raqm'):
        raise RuntimeError('Arabic status display requires Pillow with RAQM shaping support')
    windows = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    options = [os.environ.get('AR_WORDSEARCH_ARABIC_FONT'), str(windows/'arial.ttf'),
               str(windows/'tahoma.ttf'), '/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf',
               '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for path in options:
        if path and Path(path).is_file():
            return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
    raise RuntimeError('Set AR_WORDSEARCH_ARABIC_FONT to an installed Arabic font file')

@lru_cache(maxsize=256)
def word_mask(word, size):
    from PIL import Image, ImageDraw
    font = _font(size)
    l,t,r,b = font.getbbox(word, direction='rtl')
    image = Image.new('L', (max(1,r-l),max(1,b-t)),0)
    ImageDraw.Draw(image).text((-l,-t),word,font=font,fill=255,direction='rtl')
    return np.asarray(image)

def draw_word(view, word, x, baseline, size, color):
    mask = word_mask(word,size)
    top=max(0,baseline-mask.shape[0]); bottom=min(view.shape[0],top+mask.shape[0]); right=min(view.shape[1],x+mask.shape[1])
    if bottom<=top or right<=x: return
    region=view[top:bottom,x:right]; alpha=mask[:bottom-top,:right-x].astype(np.uint16)[...,None]
    region[:]=((region.astype(np.uint16)*(255-alpha)+np.array(color,dtype=np.uint16)*alpha)//255).astype(np.uint8)
