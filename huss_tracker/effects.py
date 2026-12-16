"""On-screen effects: HUSS pop-ups, particle bursts, edge flash and banners."""
from dataclasses import dataclass, field
import math
import random

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import text

# BGR colours
PALETTE = [(80, 220, 255), (255, 120, 60), (120, 90, 255), (90, 255, 150), (255, 90, 220), (60, 160, 255)]
WHITE = (255, 255, 255)
INK = (20, 16, 14)


def ease_out_back(x):
    """0 -> 1 with a little overshoot, for a bouncy pop."""
    c = 1.9
    x = min(max(x, 0.0), 1.0) - 1
    return 1 + (c + 1) * x ** 3 + c * x ** 2


@dataclass
class Popup:
    text: str
    x: float
    y: float
    drift_x: float
    angle: float
    size: float
    color: tuple
    born: float
    life: float = 1.1
    sprite: tuple = None      # cached render once the pop-in is over


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    color: tuple
    born: float
    life: float


@dataclass
class Banner:
    text: str
    color: tuple
    born: float
    life: float = 1.2
    sprite: tuple = None


def blend_sprite(frame, sprite, alpha, cx, cy):
    """Alpha-blend a BGR sprite (with 0..1 alpha map) centred at (cx, cy). Clips at the edges."""
    sh, sw = alpha.shape
    left, top = int(cx - sw / 2), int(cy - sh / 2)
    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(left + sw, frame.shape[1]), min(top + sh, frame.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    a = alpha[y0 - top:y1 - top, x0 - left:x1 - left, None]
    region = frame[y0:y1, x0:x1]
    region[:] = (region * (1 - a) + sprite[y0 - top:y1 - top, x0 - left:x1 - left] * a).astype(np.uint8)


@lru_cache(maxsize=256)
def _word(word, px, color, angle):
    font = text.font("impact", px)
    rim = max(4, px // 9)
    shadow = max(3, px // 14)
    left, top, right, bottom = font.getbbox(word, stroke_width=rim)
    pad = rim + shadow + 4
    w, h = right - left + 2 * pad, bottom - top + 2 * pad
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    org = (pad - left, pad - top)
    draw.text((org[0] + shadow, org[1] + shadow), word, font=font, fill=INK[::-1] + (200,),
              stroke_width=rim, stroke_fill=INK[::-1] + (200,))
    draw.text(org, word, font=font, fill=WHITE + (255,), stroke_width=rim, stroke_fill=color[::-1] + (255,))
    rgba = np.asarray(img)
    sprite = np.ascontiguousarray(rgba[:, :, 2::-1])
    mask = rgba[:, :, 3]
    if angle:
        side = int(math.hypot(w, h)) + 2
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        m[:, 2] += ((side - w) / 2, (side - h) / 2)
        sprite = cv2.warpAffine(sprite, m, (side, side))
        mask = cv2.warpAffine(mask, m, (side, side))
    return sprite, mask.astype(np.float32) / 255.0


def render_word(word, size, color, angle):
    """White word (Impact) with a thick coloured rim and a drop shadow, rotated.

    size is in "units" (1 unit ~ 40 px tall). Returns (sprite BGR, alpha 0..1).
    """
    px = max(12, int(round(size * 40 / 3)) * 3)          # step of 3 px so the cache gets hits
    return _word(word, px, tuple(int(c) for c in color), round(float(angle), 1))


@dataclass
class Effects:
    rng: random.Random = field(default_factory=random.Random)
    popups: list = field(default_factory=list)
    particles: list = field(default_factory=list)
    banners: list = field(default_factory=list)
    flash_until: float = -1.0
    flash_color: tuple = WHITE
    count: int = 0

    def huss(self, anchor, frame_size, now, big=False):
        """Spawn a HUSS near anchor (x, y in screen pixels) or near the top-middle if None."""
        w, h = frame_size
        color = PALETTE[self.count % len(PALETTE)]
        self.count += 1
        if anchor is None:
            anchor = (w * self.rng.uniform(0.35, 0.65), h * 0.4)
        x = anchor[0] + self.rng.uniform(-110, 110)
        y = anchor[1] - self.rng.uniform(40, 120)
        for _ in range(6):                                   # don't sit on top of a fresh one
            if all(math.hypot((x - p.x) / 2.2, y - p.y) > 70 for p in self.popups if now - p.born < 0.6):
                break
            y -= 70
            x += self.rng.uniform(-60, 60)
        x = float(np.clip(x, 0.12 * w, 0.88 * w))
        y = float(np.clip(y, 0.22 * h, 0.85 * h))
        size = self.rng.uniform(2.3, 2.9) if big else self.rng.uniform(1.6, 2.1)
        self.popups.append(Popup("HUSS!" if big else "HUSS", x, y, self.rng.uniform(-40, 40),
                                 self.rng.uniform(-16, 16), size, color, now))
        n = 26 if big else 14
        for _ in range(n):
            a = self.rng.uniform(0, 2 * math.pi)
            s = self.rng.uniform(220, 560 if big else 420)
            self.particles.append(Particle(anchor[0], anchor[1], s * math.cos(a), s * math.sin(a) - 150,
                                           self.rng.uniform(3, 7), color, now, self.rng.uniform(0.45, 0.8)))
        if big:
            self.flash_until, self.flash_color = now + 0.25, color

    def banner(self, text, color, now):
        self.banners = [Banner(text, color, now)]

    def draw(self, frame, now):
        h, w = frame.shape[:2]
        # edge flash
        if now < self.flash_until:
            k = (self.flash_until - now) / 0.25
            glow = frame.copy()
            cv2.rectangle(glow, (0, 0), (w - 1, h - 1), self.flash_color, 26)
            cv2.addWeighted(glow, 0.7 * k, frame, 1 - 0.7 * k, 0, frame)
        # particles
        alive = []
        for p in self.particles:
            age = now - p.born
            if age >= p.life:
                continue
            alive.append(p)
            x = p.x + p.vx * age
            y = p.y + p.vy * age + 0.5 * 900 * age * age      # gravity
            r = p.radius * (1 - age / p.life)
            if r >= 0.8:
                cv2.circle(frame, (int(x), int(y)), int(round(r)), p.color, -1, cv2.LINE_AA)
        self.particles = alive
        # popups
        alive = []
        for p in self.popups:
            age = now - p.born
            if age >= p.life:
                continue
            alive.append(p)
            opacity = min(1.0, (p.life - age) / 0.35)
            if age < 0.2:                                   # pop-in: size changes every frame
                sprite, alpha = render_word(p.text, p.size * (0.35 + 0.65 * ease_out_back(age / 0.2)),
                                            p.color, p.angle)
            else:                                           # settled: render once, reuse
                if p.sprite is None:
                    p.sprite = render_word(p.text, p.size, p.color, p.angle)
                sprite, alpha = p.sprite
            blend_sprite(frame, sprite, alpha * opacity, p.x + p.drift_x * age, p.y - 70 * age)
        self.popups = alive
        # banners (bottom centre)
        self.banners = [b for b in self.banners if now - b.born < b.life]
        for b in self.banners:
            age = now - b.born
            opacity = min(1.0, (b.life - age) / 0.3)
            if age < 0.3:
                wobble = 6 * math.sin(age * 40) * (1 - age / 0.3)   # quick shake
                sprite, alpha = render_word(b.text, 1.6, b.color, wobble)
            else:
                if b.sprite is None:
                    b.sprite = render_word(b.text, 1.6, b.color, 0.0)
                sprite, alpha = b.sprite
            blend_sprite(frame, sprite, alpha * opacity, w / 2, h - 170)
