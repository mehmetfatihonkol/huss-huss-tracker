"""Tracking overlay: arm skeleton, hand boxes, stats panel and speed meter (Turkish labels)."""
import cv2
import numpy as np

from . import text
from .geometry import ELBOW, HAND, SHOULDER, SIDES, WRIST

WHITE = (250, 250, 250)
DIM = (175, 175, 175)
PANEL = (22, 18, 16)
SIDE_COLOR = {"L": (255, 190, 70), "R": (90, 120, 255)}     # blue-ish / red-ish
HOT = (60, 215, 255)                                        # dab highlight (amber)
GREEN = (90, 230, 140)
SIDE_NAME = {"L": "SOL EL", "R": "SAĞ EL"}


def chip(frame, label, x, y, accent, px=20, align="left"):
    """Dark rounded label with a coloured dot. Returns (w, h)."""
    tw, th = text.size(label, px)
    w, h = tw + 36, th + 16
    if align == "right":
        x -= w
    x = int(np.clip(x, 0, frame.shape[1] - w))
    y = int(np.clip(y, 0, frame.shape[0] - h))
    roi = frame[y:y + h, x:x + w]
    roi[:] = (roi * 0.25 + np.array(PANEL) * 0.75).astype(np.uint8)
    cv2.circle(frame, (x + 14, y + h // 2), 5, accent, -1, cv2.LINE_AA)
    text.put(frame, label, x + 26, y + 8, px, WHITE)
    return w, h


def draw_arms(frame, xy, vis, dab_side=None):
    """Thin skeleton for shoulders, elbows and wrists."""
    pts = xy.astype(int)
    l, r = SHOULDER["L"], SHOULDER["R"]
    if min(vis[l], vis[r]) > 0.5:
        cv2.line(frame, tuple(pts[l]), tuple(pts[r]), DIM, 2, cv2.LINE_AA)
    for side in SIDES:
        ids = (SHOULDER[side], ELBOW[side], WRIST[side])
        if min(vis[i] for i in ids) < 0.4:
            continue
        color = HOT if side == dab_side else SIDE_COLOR[side]
        for a, b in zip(ids, ids[1:]):
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 3, cv2.LINE_AA)
        for i in ids:
            cv2.circle(frame, tuple(pts[i]), 6, WHITE, -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(pts[i]), 6, color, 2, cv2.LINE_AA)


def draw_hand_boxes(frame, xy, vis, dab_side=None):
    """Bracket box around each hand with a label."""
    h, w = frame.shape[:2]
    shoulder_px = float(np.linalg.norm(xy[SHOULDER["L"]] - xy[SHOULDER["R"]]))
    for side in SIDES:
        ids = HAND[side]
        if vis[ids[0]] < 0.4:
            continue
        pts = xy[list(ids)].astype(float)
        centre = pts[0] + 0.85 * (pts[1:].mean(axis=0) - pts[0])
        half = max(1.5 * float(np.linalg.norm(pts - centre, axis=1).max()), 0.2 * shoulder_px, 30.0)
        x0, y0 = (int(max(centre[0] - half, 0)), int(max(centre[1] - half, 0)))
        x1, y1 = (int(min(centre[0] + half, w - 1)), int(min(centre[1] + half, h - 1)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        color = HOT if side == dab_side else SIDE_COLOR[side]
        arm = int(min(x1 - x0, y1 - y0) * 0.3)
        for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(frame, (cx, cy), (cx + arm * dx, cy), color, 4, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + arm * dy), color, 4, cv2.LINE_AA)
        cv2.circle(frame, (int(centre[0]), int(centre[1])), 3, color, -1, cv2.LINE_AA)
        label = SIDE_NAME[side] + ("  •  DAB" if side == dab_side else "")
        chip(frame, label, x0, y0 - 40 if y0 > 60 else y1 + 6, color, 18)


def draw_speed_meter(frame, speed, threshold, x, y, segments=18, seg_w=13, seg_h=18, gap=3):
    """Segmented meter. Full scale = 2x threshold; the white notch marks the threshold."""
    filled = int(round(segments * min(speed / (2 * threshold), 1.0)))
    for i in range(segments):
        sx = x + i * (seg_w + gap)
        k = i / (segments - 1)
        color = (int(120 * (1 - k)), int(230 - 120 * max(0, k - 0.5) * 2), int(80 + 175 * k))
        if i < filled:
            cv2.rectangle(frame, (sx, y), (sx + seg_w, y + seg_h), color, -1)
        else:
            cv2.rectangle(frame, (sx, y), (sx + seg_w, y + seg_h), (70, 64, 60), 1)
    mark = x + segments // 2 * (seg_w + gap) - gap // 2 - 1
    cv2.line(frame, (mark, y - 6), (mark, y + seg_h + 6), WHITE, 2)


def draw_panel(frame, stats, fps, status, recording, debug=False):
    h, w = frame.shape[:2]
    chip(frame, "HUSS DEDEKTÖRÜ", 18, 18, (80, 220, 255), 24)
    if debug:
        cam, pose_rate, pose_ms = stats.get("perf", (0.0, 0.0, 0.0))
        good = cam >= 24 and pose_rate >= 18
        hand_rate, hand_ms = stats.get("hand_perf", (0.0, 0.0))
        chip(frame, f"{fps:4.1f} FPS   KAMERA {cam:4.1f}   POZ {pose_rate:4.1f}/sn {pose_ms:3.0f}ms"
                    f"   EL {hand_rate:4.1f}/sn {hand_ms:3.0f}ms",
             w - 18, 18, GREEN if good else (60, 160, 255), 18, align="right")
    else:
        chip(frame, f"{fps:2.0f} FPS", w - 18, 18, GREEN if fps >= 24 else (60, 160, 255), 18, align="right")
    chip(frame, f"HUSS {stats['huss']:02d}    DAB {stats['dab']:02d}    REKOR HIZ {stats['top']:.1f}",
         18, 66, HOT, 20)
    if stats.get("combo", 0) >= 2:
        chip(frame, f"KOMBO x{stats['combo']}", 18, 112, (255, 90, 220), 26)
    if recording:
        chip(frame, "KAYIT", w - 18, 64, (40, 40, 255), 20, align="right")
    chip(frame, status, 18, h - 116, GREEN if status == "HAZIR" else HOT, 19)
    text.put(frame, "HIZ", 20, h - 66, 18, WHITE)
    draw_speed_meter(frame, stats["speed"], stats["threshold"], 70, h - 66)
    chip(frame, "Q çıkış   R kayıt   M ses   D detay   K kamera", w - 18, h - 54, DIM, 16,
         align="right")
