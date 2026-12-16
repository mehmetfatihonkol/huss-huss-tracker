"""Hand tracking (21 points per hand) and the two-hand "frame" gesture.

Make an L with each hand (thumb and index finger spread apart). The four
fingertips - both index fingers and both thumbs - become the corners of a
window, and the inside of that window gets a filter (see frame_fx.py).
"""
import math

import cv2
import numpy as np

from .pose import fetch_model

HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class HandTracker:
    """detect(frame_bgr, seconds) -> list of 21x2 pixel arrays (0, 1 or 2 hands)."""

    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=fetch_model("hand_landmarker.task", HAND_URL, "hand")),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_ms = -1

    def detect(self, frame_bgr, seconds, max_width=800):
        h, w = frame_bgr.shape[:2]
        small = frame_bgr
        if w > max_width:
            small = cv2.resize(frame_bgr, (max_width, int(round(h * max_width / w))), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ms = max(self.last_ms + 1, int(seconds * 1000))
        self.last_ms = ms
        result = self.landmarker.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        return [np.array([(m.x * (w - 1), m.y * (h - 1)) for m in marks]) for marks in result.hand_landmarks]

    def close(self):
        self.landmarker.close()


def palm_size(hand):
    """Rough hand scale in pixels: wrist to middle knuckle, and across the knuckles."""
    return max(float(np.linalg.norm(hand[MIDDLE_MCP] - hand[WRIST])),
               float(np.linalg.norm(hand[INDEX_MCP] - hand[PINKY_MCP])), 1.0)


def is_l_shape(hand):
    """Thumb and index finger spread apart (one corner of the frame)."""
    palm = palm_size(hand)
    spread = float(np.linalg.norm(hand[THUMB_TIP] - hand[INDEX_TIP]))
    index_out = float(np.linalg.norm(hand[INDEX_TIP] - hand[INDEX_MCP]))
    return spread >= 0.65 * palm and index_out >= 0.45 * palm


def untangle(corners):
    """corners = [left index, right index, right thumb, left thumb]. Return them in the order
    that draws an uncrossed shape (works for "both index fingers up" and the diagonal photo frame)."""
    a = corners
    b = corners[[0, 2, 1, 3]]
    area = lambda q: abs(float(cv2.contourArea(q.astype(np.float32))))
    return a if area(a) >= area(b) else b


def polygon_area(poly):
    """Area of the outline around the points (works for crossed/bow-tie shapes too)."""
    hull = cv2.convexHull(np.asarray(poly, np.float32))
    return float(cv2.contourArea(hull))


class FrameGesture:
    """Two-hand frame that you open on purpose.

        1. touch all four fingertips together (both thumbs and both index fingers)  -> armed
        2. pull the hands apart                                                       -> "open"
        3. touch the fingertips together again, or drop the hands                     -> "close"

    update(hands, now) -> "open", "close" or None. While open, .polygon holds the four
    fingertip corners (4x2 pixels, drawing order) and .strength (0..1) fades it in and out.
    While armed, .join_point is where the fingertips meet (for a little "ready" glow).
    """

    def __init__(self, frame_size, smoothing=0.45, join_frames=2, arm_time=2.0, close_after=0.25):
        self.w, self.h = frame_size
        self.smoothing = smoothing
        self.join_frames = join_frames   # fingertips must touch this many frames in a row
        self.arm_time = arm_time         # s you have to pull apart after touching
        self.close_after = close_after   # s without hands before an open frame closes
        self.state = "idle"              # idle -> armed -> open
        self.corners = None              # 4 smoothed fingertips: L index, R index, R thumb, L thumb
        self.polygon = None              # the same 4 points in drawing order
        self.join_point = None
        self.strength = 0.0
        self.opened_at = -math.inf
        self._joined_streak = 0
        self._armed_at = -math.inf
        self._last_seen = -math.inf
        self._last_time = None

    @property
    def active(self):
        return self.state == "open"

    @property
    def armed(self):
        return self.state == "armed"

    @staticmethod
    def _read(hands):
        """-> (corners, palm) for the two hands, or None."""
        if len(hands) < 2:
            return None
        left, right = sorted(hands[:2], key=lambda hand: hand[WRIST][0])
        corners = np.array([left[INDEX_TIP], right[INDEX_TIP], right[THUMB_TIP], left[THUMB_TIP]], float)
        return corners, (palm_size(left) + palm_size(right)) / 2

    @staticmethod
    def _joined(corners, palm):
        """All four fingertips close together."""
        spread = max(float(np.linalg.norm(a - b)) for i, a in enumerate(corners) for b in corners[i + 1:])
        return spread <= 1.3 * palm

    def _big_enough(self, corners, palm):
        area = polygon_area(corners)
        return area >= 0.01 * self.w * self.h and area >= (1.5 * palm) ** 2

    def update(self, hands, now):
        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now
        read = self._read(hands)
        event = None
        if read is not None:
            corners, palm = read
            self._last_seen = now
            joined = self._joined(corners, palm)
            self._joined_streak = self._joined_streak + 1 if joined else 0
            if self.state == "open":
                if joined:                                         # fingertips together again: close
                    self.state, event = "armed", "close"
                    self._armed_at = now
                else:
                    self.corners = self.smoothing * self.corners + (1 - self.smoothing) * corners
                    self.polygon = untangle(self.corners)
            elif self._joined_streak >= self.join_frames:
                if self.state == "idle":
                    self.state = "armed"
                self._armed_at = now
            elif self.state == "armed":
                if self._big_enough(corners, palm) and now - self._armed_at <= self.arm_time:
                    self.state, event, self.opened_at = "open", "open", now
                    self.corners = corners
                    self.polygon = untangle(corners)
                elif now - self._armed_at > self.arm_time:
                    self.state = "idle"
            self.join_point = corners.mean(axis=0) if self.state == "armed" else None
        else:
            self._joined_streak = 0
            self.join_point = None
            if self.state != "idle" and now - self._last_seen > self.close_after:
                if self.state == "open":
                    event = "close"
                self.state = "idle"
        goal = 1.0 if self.state == "open" else 0.0
        self.strength += (goal - self.strength) * min(1.0, dt / 0.12)
        if self.strength < 0.02 and self.state != "open":
            self.strength, self.corners, self.polygon = 0.0, None, None
        return event
