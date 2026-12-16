"""Body-relative coordinates.

MediaPipe gives landmarks in image pixels. We move them into a frame that is
attached to the shoulders:

    origin  = midpoint between the shoulders
    x axis  = toward the person's own LEFT shoulder
    y axis  = up, toward the head
    1 unit  = one shoulder width

In this frame a gesture looks the same no matter where you stand, how far you
are from the camera or whether you lean a bit.
"""
from dataclasses import dataclass

import numpy as np

NOSE = 0
SHOULDER = {"L": 11, "R": 12}
ELBOW = {"L": 13, "R": 14}
WRIST = {"L": 15, "R": 16}
HAND = {"L": (15, 17, 19, 21), "R": (16, 18, 20, 22)}   # wrist, pinky, index, thumb
ARM_IDS = (11, 12, 13, 14, 15, 16)
SIDES = ("L", "R")
OTHER = {"L": "R", "R": "L"}
OUTWARD = {"L": 1.0, "R": -1.0}    # sign of "away from the body" along x


def joint_angle(a, b, c):
    """Angle at b (degrees) between b->a and b->c. 180 = perfectly straight."""
    v1, v2 = a - b, c - b
    norm = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if norm < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / norm, -1.0, 1.0))))


def segment_distance(p, a, b):
    """Distance from point p to the segment a-b."""
    ab = b - a
    k = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + k * ab)))


@dataclass
class Body:
    points: np.ndarray      # 33 x 2 in body units
    px_per_unit: float      # shoulder width in pixels
    head_visible: bool
    visibility: np.ndarray = None   # 33 values 0..1 (None = everything visible)

    def seen(self, *ids, level=0.4):
        return self.visibility is None or min(self.visibility[i] for i in ids) >= level

    def arm_seen(self, side):
        return self.seen(SHOULDER[side], ELBOW[side], WRIST[side])

    def arm(self, side):
        p = self.points
        return p[SHOULDER[side]], p[ELBOW[side]], p[WRIST[side]]

    @property
    def head(self):
        return self.points[NOSE] if self.head_visible else np.array([0.0, 0.6])

    @property
    def wrists(self):
        return np.stack([self.points[WRIST["L"]], self.points[WRIST["R"]]])


def to_body(xy, visibility=None, min_visibility=0.5):
    """Pixel landmarks -> Body, or None if the shoulders aren't clearly visible.

    Arms may be partly out of frame; check body.arm_seen() / body.seen() before using them.
    """
    xy = np.asarray(xy, float)[:, :2]
    if visibility is not None and min(visibility[SHOULDER["L"]], visibility[SHOULDER["R"]]) < min_visibility:
        return None
    left, right = xy[SHOULDER["L"]], xy[SHOULDER["R"]]
    across = left - right
    width = float(np.hypot(*across))
    if width < 1.0:
        return None
    x_axis = across / width
    y_axis = np.array([x_axis[1], -x_axis[0]])          # perpendicular, image-up when upright
    origin = (left + right) / 2
    head_visible = visibility is None or visibility[NOSE] >= 0.3
    if head_visible and np.dot(xy[NOSE] - origin, y_axis) < 0:
        y_axis = -y_axis
    rel = (xy - origin) / width
    vis = None if visibility is None else np.asarray(visibility, float)
    return Body(np.column_stack((rel @ x_axis, rel @ y_axis)), width, head_visible, vis)
