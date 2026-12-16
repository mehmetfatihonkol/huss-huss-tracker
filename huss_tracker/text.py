"""TrueType text for OpenCV frames (OpenCV's own fonts have no ş, ğ, ı, İ, ö, ü, ç).

Text is rendered once with Pillow and cached as a small BGR image + alpha map,
then alpha-blended onto the frame, so drawing the same label every frame is cheap.
"""
from collections import OrderedDict
from functools import lru_cache
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WINDIR = os.environ.get("WINDIR", "C:/Windows")
FONTS = {
    "regular": [f"{WINDIR}/Fonts/segoeui.ttf", f"{WINDIR}/Fonts/arial.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "bold": [f"{WINDIR}/Fonts/segoeuib.ttf", f"{WINDIR}/Fonts/arialbd.ttf",
             "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "impact": [f"{WINDIR}/Fonts/impact.ttf", "/System/Library/Fonts/Supplemental/Impact.ttf",
               f"{WINDIR}/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
}


@lru_cache(maxsize=64)
def font(kind, px):
    for path in FONTS[kind]:
        if os.path.isfile(path):
            return ImageFont.truetype(path, px)
    return ImageFont.load_default(size=px)


_cache = OrderedDict()


def render(text, px, color, kind="bold", stroke=0, stroke_color=(0, 0, 0)):
    """-> (bgr uint8 HxWx3, alpha float32 HxW). Colours are BGR like the rest of OpenCV."""
    key = (text, px, color, kind, stroke, stroke_color)
    hit = _cache.get(key)
    if hit is not None:
        _cache.move_to_end(key)
        return hit
    f = font(kind, px)
    left, top, right, bottom = f.getbbox(text, stroke_width=stroke)
    w, h = max(1, right - left + 2), max(1, bottom - top + 2)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((1 - left, 1 - top), text, font=f, fill=color[::-1] + (255,),
                             stroke_width=stroke, stroke_fill=stroke_color[::-1] + (255,))
    rgba = np.asarray(img)
    out = (np.ascontiguousarray(rgba[:, :, 2::-1]), rgba[:, :, 3].astype(np.float32) / 255.0)
    _cache[key] = out
    if len(_cache) > 400:
        _cache.popitem(last=False)
    return out


def size(text, px, kind="bold"):
    bgr, _ = render(text, px, (255, 255, 255), kind)
    return bgr.shape[1], bgr.shape[0]


def blend(frame, bgr, alpha, x, y, opacity=1.0):
    """Blend a rendered sprite with its top-left corner at (x, y); clips at the frame edges."""
    h, w = alpha.shape
    x, y = int(round(x)), int(round(y))
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x, None] * opacity
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + bgr[y0 - y:y1 - y, x0 - x:x1 - x] * a).astype(np.uint8)


def put(frame, text, x, y, px, color=(255, 255, 255), kind="bold", stroke=0, stroke_color=(0, 0, 0)):
    bgr, alpha = render(text, px, color, kind, stroke, stroke_color)
    blend(frame, bgr, alpha, x, y)
    return bgr.shape[1], bgr.shape[0]
