"""Filters drawn inside the two-hand frame, plus its glowing border and hand skeletons."""
import math

import cv2
import numpy as np

from . import text
from .hands import HAND_LINKS

# (key, label shown on screen). Each new frame shows the next one in this order, then it loops.
# Also available (add them here to use them): portal, psikedelik, cam, neon, piksel, negatif, gokkusagi
FILTERS = [("termal", "TERMAL"), ("kaleydoskop", "KALEYDOSKOP")]

# BGR colours of the psychedelic palette: magenta, purple, green, yellow, pink, cyan
_PSY_COLORS = np.array([(255, 0, 255), (200, 40, 120), (60, 255, 60), (0, 255, 230),
                        (150, 60, 255), (255, 255, 0)], np.float32)
_rng = np.random.default_rng()
_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))


def _psy_lut(shift):
    """256-entry colour ramp that runs through the palette once; shift animates it."""
    x = (np.arange(256) * len(_PSY_COLORS) / 256 + shift) % len(_PSY_COLORS)
    i = np.floor(x).astype(int)
    f = (x - i)[:, None]
    ramp = _PSY_COLORS[i] * (1 - f) + _PSY_COLORS[(i + 1) % len(_PSY_COLORS)] * f
    return ramp.astype(np.uint8).reshape(256, 1, 3)


def _psychedelic(roi, t):
    """Like the TouchDesigner reels: brightness mapped to a neon colour ramp, with film grain."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = _CLAHE.apply(gray)
    noise = _rng.normal(0, 9, gray.shape).astype(np.int16)
    gray = np.clip(gray.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    lut = _psy_lut((t * 0.8) % len(_PSY_COLORS))
    return cv2.LUT(cv2.merge((gray, gray, gray)), lut)


def _thermal(roi, t):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    shift = int(t * 90) % 256                                  # colours slowly flow
    lut = ((np.arange(256) + shift) % 256).astype(np.uint8)
    return cv2.applyColorMap(cv2.LUT(gray, lut), cv2.COLORMAP_TURBO)


def _glass(roi, t, center):
    """Magnified, slightly purple, with a little colour split at the edges (like a lens)."""
    h, w = roi.shape[:2]
    cx, cy = center
    m = cv2.getRotationMatrix2D((cx, cy), 0, 1.35)
    zoom = cv2.warpAffine(roi, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    b, g, r = cv2.split(zoom)
    shift = max(2, w // 160)
    r = np.roll(r, shift, axis=1)
    b = np.roll(b, -shift, axis=1)
    out = cv2.merge((b, g, r))
    tint = np.full_like(out, (255, 170, 200))
    out = cv2.addWeighted(out, 0.82, tint, 0.18, 12)
    return out


def _neon(roi, t):
    """Glowing edges in a colour that slowly cycles, on a darkened picture."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 110)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    glow = cv2.GaussianBlur(edges, (0, 0), 3).astype(np.float32) / 255.0 * 1.8
    light = np.maximum(glow, edges.astype(np.float32) / 255.0)[:, :, None]
    hue = np.uint8((t * 40) % 180)
    color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)
    out = roi.astype(np.float32) * 0.18 + light * color
    return np.clip(out, 0, 255).astype(np.uint8)


def _pixel(roi, t):
    h, w = roi.shape[:2]
    block = max(6, min(h, w) // 22)
    small = cv2.resize(roi, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _negative(roi, t):
    inv = 255 - roi
    hsv = cv2.cvtColor(inv, cv2.COLOR_BGR2HSV)
    hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int32) + int(t * 30) % 180) % 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _rainbow(roi, t):
    h, w = roi.shape[:2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    ramp = ((np.arange(w)[None, :] * 180 / max(w, 1) + np.arange(h)[:, None] * 60 / max(h, 1)
             + t * 60) % 180).astype(np.uint8)
    hsv[:, :, 0] = ramp
    hsv[:, :, 1] = np.maximum(hsv[:, :, 1], 170)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ---------- portal: another world inside, sparks around the edge ----------
_space_cache = {}


def _space(h, w):
    """Procedural night sky (nebula, stars, ringed planet), made once per frame size."""
    key = (h, w)
    if key in _space_cache:
        return _space_cache[key]
    rng = np.random.default_rng(7)
    clouds = rng.random((max(2, h // 60), max(2, w // 60), 3)).astype(np.float32)
    clouds = cv2.GaussianBlur(cv2.resize(clouds, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 25)
    clouds = (clouds - clouds.min()) / max(float(np.ptp(clouds)), 1e-6)
    sky = 25 + clouds * np.array([170, 50, 150], np.float32)                 # purple / blue nebula
    sky = np.clip(sky, 0, 255).astype(np.uint8)
    for _ in range(max(200, h * w // 1500)):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        v = int(rng.integers(150, 256))
        cv2.circle(sky, (x, y), int(rng.integers(1, 3)), (v, v, v), -1, cv2.LINE_AA)
    cx, cy, r = int(w * 0.62), int(h * 0.42), max(20, h // 9)
    yy, xx = np.mgrid[0:h, 0:w]
    light = np.clip(1 - np.hypot(xx - (cx - r * 0.4), yy - (cy - r * 0.4)) / (1.6 * r), 0, 1)
    planet = np.array([60, 120, 255], np.float32) * (0.25 + 0.95 * light[:, :, None])
    inside = (np.hypot(xx - cx, yy - cy) <= r)[:, :, None]
    sky = np.where(inside, np.clip(planet, 0, 255), sky).astype(np.uint8)
    cv2.ellipse(sky, (cx, cy), (int(r * 1.7), int(r * 0.45)), -15, 200, 340, (200, 220, 255), 3, cv2.LINE_AA)
    _space_cache.clear()
    _space_cache[key] = sky
    return sky


def _portal(frame_h, frame_w, x0, y0, x1, y1, t):
    sky = _space(frame_h, frame_w)
    drift = int(t * 12) % frame_w                                            # the sky slowly drifts
    return np.roll(sky, drift, axis=1)[y0:y1, x0:x1]


_spark_rng = np.random.default_rng()


def draw_portal_edge(frame, polygon, strength=1.0, sparks=160):
    """Glowing orange rim with sparks flying off it (drawn on a padded box around the frame)."""
    h, w = frame.shape[:2]
    pad = 50
    pts = np.asarray(polygon, float)
    x0, y0 = np.clip(pts.min(axis=0).astype(int) - pad, 0, [w - 1, h - 1])
    x1, y1 = np.clip(pts.max(axis=0).astype(int) + pad, 1, [w, h])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    local = pts - [x0, y0]
    glow = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    cv2.polylines(glow, [np.round(local).astype(np.int32)], True, (0, 140, 255), 12, cv2.LINE_AA)
    n = len(local)
    edges = _spark_rng.integers(0, n, sparks)
    along = _spark_rng.random(sparks)
    angles = _spark_rng.random(sparks) * 2 * np.pi
    lengths = _spark_rng.uniform(6, 34, sparks)
    for e, k, ang, ln in zip(edges, along, angles, lengths):
        a, b = local[e], local[(e + 1) % n]
        p = a + (b - a) * k
        q = p + ln * np.array([math.cos(ang), math.sin(ang)])
        color = (int(_spark_rng.integers(0, 90)), int(_spark_rng.integers(140, 235)), 255)
        cv2.line(glow, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), color, 2, cv2.LINE_AA)
    small = cv2.resize(glow, ((x1 - x0) // 4 + 1, (y1 - y0) // 4 + 1), interpolation=cv2.INTER_AREA)
    halo = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    glow = cv2.add(glow, halo)
    if strength < 1.0:
        glow = (glow * strength).astype(np.uint8)
    roi = frame[y0:y1, x0:x1]
    roi[:] = cv2.add(roi, glow)


# ---------- kaleidoscope ----------
def _kaleidoscope(roi, t, center, n=6):
    """Mirror wedges around the frame centre. Computed at half size (it's soft anyway) for speed."""
    full_h, full_w = roi.shape[:2]
    roi = cv2.resize(roi, (max(2, full_w // 2), max(2, full_h // 2)), interpolation=cv2.INTER_AREA)
    h, w = roi.shape[:2]
    cx, cy = center[0] * w / full_w, center[1] * h / full_h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx) + t * 0.6                                       # slowly turning
    seg = 2 * np.pi / n
    a = np.mod(ang, seg)
    a = np.where(a > seg / 2, seg - a, a)                                    # mirror inside each wedge
    mx = (cx + r * np.cos(a - 0.4)).astype(np.float32)
    my = (cy + r * np.sin(a - 0.4)).astype(np.float32)
    out = cv2.remap(roi, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.resize(out, (full_w, full_h), interpolation=cv2.INTER_LINEAR)


def draw_extras(frame, polygon, name, t, strength=1.0):
    """Anything a filter draws around the frame, not just inside it."""
    if name == "portal":
        draw_portal_edge(frame, polygon, strength)


def apply_filter(frame, polygon, name, t, strength=1.0):
    """Apply the filter inside the polygon (screen pixels). Works on the bounding box only."""
    h, w = frame.shape[:2]
    pts = np.round(polygon).astype(np.int32)
    x0, y0 = np.clip(pts.min(axis=0), 0, [w - 1, h - 1])
    x1, y1 = np.clip(pts.max(axis=0) + 1, 1, [w, h])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    roi = frame[y0:y1, x0:x1]
    local = pts - [x0, y0]
    if name == "portal":
        out = _portal(h, w, x0, y0, x1, y1, t)
    elif name == "kaleydoskop":
        out = _kaleidoscope(roi, t, local.mean(axis=0))
    elif name == "psikedelik":
        out = _psychedelic(roi, t)
    elif name == "termal":
        out = _thermal(roi, t)
    elif name == "cam":
        out = _glass(roi, t, local.mean(axis=0))
    elif name == "neon":
        out = _neon(roi, t)
    elif name == "piksel":
        out = _pixel(roi, t)
    elif name == "negatif":
        out = _negative(roi, t)
    else:
        out = _rainbow(roi, t)
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(mask, [local], 255, cv2.LINE_AA)
    if strength < 1.0:
        mask = (mask * strength).astype(np.uint8)
    a = mask[:, :, None].astype(np.float32) / 255.0
    roi[:] = (roi * (1 - a) + out * a).astype(np.uint8)


def draw_border(frame, polygon, t, strength=1.0, label=None):
    """Glowing white edge, corner dots and the filter name."""
    pts = np.round(polygon).astype(np.int32)
    k = max(0.0, min(1.0, strength))
    glow = frame.copy()
    cv2.polylines(glow, [pts], True, (255, 230, 255), 10, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35 * k, frame, 1 - 0.35 * k, 0, frame)
    cv2.polylines(frame, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)
    pulse = 6 + 2 * math.sin(t * 8)
    for p in pts:
        cv2.circle(frame, tuple(int(v) for v in p), int(pulse), (255, 255, 255), -1, cv2.LINE_AA)
    if label and k > 0.5:
        top = pts[np.argmin(pts[:, 1])]
        text.put(frame, label, int(top[0]) - 40, int(top[1]) - 42, 24, (255, 255, 255),
                 stroke=3, stroke_color=(40, 20, 60))


def draw_hand_skeletons(frame, hands, t=0.0):
    """Red bones and green joints, like the TouchDesigner hand-tracking reels."""
    h = frame.shape[0]
    bone = max(2, int(round(h / 240)))
    joint = max(3, int(round(h / 140)))
    for hand in hands:
        pts = np.round(hand).astype(int)
        for a, b in HAND_LINKS:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (40, 30, 235), bone, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, tuple(p), joint, (60, 230, 40), -1, cv2.LINE_AA)


def draw_ready(frame, point, t):
    """Pulsing glow where the fingertips touch: the frame is armed, pull your hands apart."""
    x, y = int(point[0]), int(point[1])
    k = 0.5 + 0.5 * math.sin(t * 10)
    glow = frame.copy()
    cv2.circle(glow, (x, y), int(26 + 10 * k), (255, 120, 255), -1, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35, frame, 0.65, 0, frame)
    cv2.circle(frame, (x, y), int(10 + 4 * k), (255, 255, 255), -1, cv2.LINE_AA)
