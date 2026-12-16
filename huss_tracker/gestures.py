"""Gesture recognition.

FLICK     (easy mode) one hand moves quickly in any direction, even a short distance.
          Only the shoulders and that hand need to be visible, so it works sitting
          close to a laptop camera.
HALF DAB  both wrists whip toward the same side.
DAB       one arm straight and raised diagonally out, the other folded so the
          forearm covers the face. Reported as "slow" if you eased into it.

Everything is measured in shoulder widths (see geometry.py), so moving your whole
body or sitting closer/further doesn't change anything.
"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .geometry import OTHER, OUTWARD, SIDES, WRIST, joint_angle, segment_distance

PRIORITY = {"flick": 0, "half": 1}


@dataclass
class Event:
    kind: str       # "dab", "slow", "half" or "flick"
    side: str       # dab: straight arm; half: side both arms went to; flick: the hand
    speed: float    # shoulder widths per second
    time: float


def dab_side(body):
    """Which arm is the straight one if this is a dab pose, else None."""
    if not (body.arm_seen("L") and body.arm_seen("R")):
        return None
    for side in SIDES:
        out = OUTWARD[side]
        shoulder, elbow, wrist = body.arm(side)
        reach = wrist - shoulder
        lift = math.degrees(math.atan2(reach[1], reach[0] * out))   # 0 = sideways, 90 = straight up
        straight = (joint_angle(shoulder, elbow, wrist) >= 135
                    and float(np.hypot(*reach)) >= 0.8
                    and 0 <= lift <= 85)
        if not straight:
            continue
        shoulder, elbow, wrist = body.arm(OTHER[side])
        folded = (joint_angle(shoulder, elbow, wrist) <= 120
                  and wrist[1] >= 0.0                      # hand up around the face
                  and elbow[1] >= -0.45                    # elbow lifted, not hanging
                  and wrist[0] * out >= -0.45              # hand crossed toward the straight arm
                  and segment_distance(body.head, elbow, wrist) <= 0.85)   # forearm near the face
        if folded:
            return side
    return None


class GestureDetector:
    """Feed one Body per frame (or None when nobody is seen); get a list of Events back."""

    memory = 0.45          # s of wrist history kept
    sweep_window = 0.35    # s a half-dab sweep may take
    flick_window = 0.25    # s a flick may take
    confirm_frames = 2     # dab pose must hold this many frames
    rearm_after = 0.3      # s out of the dab pose before another dab can count
    wait = 0.05            # s a flick/half waits at least, in case it turns into something bigger
    max_wait = 0.3         # s at most (fires earlier as soon as the hands slow down)
    cooldown = 0.18        # s between any two HUSSes from motion
    hand_cooldown = 0.3    # s before the same hand can flick again
    quiet_after_dab = 0.5  # s after a dab where arm drops are ignored
    max_gap = 0.25         # tracking gap that wipes the history

    def __init__(self, dab_speed=1.8, sweep_speed=1.5, sweep_distance=0.3,
                 flick_speed=2.0, flick_distance=0.3, flicks=True):
        self.dab_speed = dab_speed
        self.sweep_speed = sweep_speed
        self.sweep_distance = sweep_distance
        self.flick_speed = flick_speed
        self.flick_distance = flick_distance
        self.flicks = flicks
        self.track = deque()           # (time, wrists 2x2, wrists visible [bool, bool])
        self.speed = 0.0               # current wrist speed (for the meter)
        self.dab_pose = None           # straight arm if in dab pose this frame
        self.sweep_debug = None        # (side, distance, speed) of the best sweep candidate
        self._streak = 0
        self._armed = True
        self._pose_seen = -math.inf
        self._pending = None
        self._latched = None           # sweep direction already used, until the wrists stop
        self._hand_latched = {"L": False, "R": False}
        self._hand_last = {"L": -math.inf, "R": -math.inf}
        self._last_fire = -math.inf
        self._since = -math.inf        # motion before this time was already used for a HUSS
        self.suppress_until = -math.inf  # no flick / half-dab HUSS before this time (hand frame up)

    # ---- main entry ----
    def update(self, body, now):
        if body is None:
            self.track.clear()
            self.speed, self.dab_pose, self._streak, self.sweep_debug = 0.0, None, 0, None
            if now - self._pose_seen > self.rearm_after:
                self._armed = True
            return self._flush(now)

        if self.track and now - self.track[-1][0] > self.max_gap:
            self.track.clear()
        seen = np.array([body.seen(WRIST["L"]), body.seen(WRIST["R"])])
        self.track.append((now, body.wrists.copy(), seen))
        while now - self.track[0][0] > self.memory:
            self.track.popleft()
        self.speed = self._speed_now()

        side = dab_side(body)
        self._streak = self._streak + 1 if (side and side == self.dab_pose) else int(side is not None)
        self.dab_pose = side
        if side:
            self._pose_seen = now
        elif now - self._pose_seen > self.rearm_after:
            self._armed = True

        if side and self._armed and self._streak >= self.confirm_frames:
            self._armed = False
            self._pending = None               # the motion was the way into this dab
            self._latched = None
            self._last_fire = now
            self._since = now
            peak = self._peak_speed()
            return [Event("dab" if peak >= self.dab_speed else "slow", side, peak, now)]

        self._release_latches()
        if now < self.suppress_until:
            self._pending = None
            self._since = now
            self.sweep_debug = None
            return []
        quiet = (side is None and self._armed and now - self._pose_seen >= self.quiet_after_dab)
        if quiet and seen.all():
            sweep = self._find_sweep(now)
            if sweep:
                self._propose(Event("half", sweep[0], sweep[1], now))
        else:
            self.sweep_debug = None
        if quiet and self.flicks:
            flick = self._find_flick(now)
            if flick:
                self._propose(Event("flick", flick[0], flick[1], now))
        return self._flush(now)

    # ---- helpers ----
    def _propose(self, event):
        """Queue a motion HUSS; a bigger gesture in the waiting window replaces a smaller one."""
        if self._pending is not None:
            if PRIORITY[event.kind] > PRIORITY[self._pending.kind]:
                event.time = self._pending.time
                self._pending = event
                self._mark(event)
            return
        if event.time - self._last_fire < self.cooldown:
            return
        self._pending = event
        self._mark(event)
        self._last_fire = event.time

    def _mark(self, event):
        if event.kind == "half":
            self._latched = event.side
            self._hand_latched = {"L": True, "R": True}
        else:
            self._hand_latched[event.side] = True
        self._hand_last[event.side] = event.time

    @staticmethod
    def _velocity(a, b):
        return (b[1] - a[1]) / max(b[0] - a[0], 1e-3)

    def _speed_now(self):
        if len(self.track) < 2:
            return 0.0
        a, b = self.track[max(0, len(self.track) - 3)], self.track[-1]
        v = np.linalg.norm(self._velocity(a, b), axis=1)
        v[~(a[2] & b[2])] = 0.0
        return float(v.max())

    def _peak_speed(self):
        items = list(self.track)
        peak = 0.0
        for i in range(1, len(items)):
            a, b = items[max(0, i - 2)], items[i]
            v = np.linalg.norm(self._velocity(a, b), axis=1)
            v[~(a[2] & b[2])] = 0.0
            peak = max(peak, float(v.max()))
        return peak

    def _find_sweep(self, now):
        recent = [(t, w) for t, w, seen in self.track
                  if now - t <= self.sweep_window and t >= self._since and seen.all()]
        self.sweep_debug = None
        if len(recent) < 3:
            return None
        times = np.array([t for t, _ in recent])
        xs = np.array([w[:, 0] for _, w in recent])      # frames x wrists, + = person's left
        found = None
        for side, direction in (("L", 1.0), ("R", -1.0)):
            pos = xs * direction
            start = pos.argmin(axis=0)                    # where each wrist started its swing
            travel = pos[-1] - pos[start, [0, 1]]
            avg_speed = travel / np.maximum(now - times[start], 1e-3)
            dist, spd = float(travel.min()), float(avg_speed.min())
            if self.sweep_debug is None or dist > self.sweep_debug[1]:
                self.sweep_debug = (side, dist, spd)
            if side != self._latched and dist >= self.sweep_distance and spd >= self.sweep_speed:
                found = (side, spd)
        return found

    def _find_flick(self, now):
        """Fastest hand that just moved far enough, quickly enough: (side, speed) or None."""
        best = None
        for i, side in enumerate(SIDES):
            if self._hand_latched[side] or now - self._hand_last[side] < self.hand_cooldown:
                continue
            recent = []
            for t, w, seen in reversed(self.track):        # newest first, stop at a gap in visibility
                if now - t > self.flick_window or t < self._since or not seen[i]:
                    break
                recent.append((t, w[i]))
            if len(recent) < 3:
                continue
            t_now, p_now = recent[0]
            for t, p in recent[2:]:
                dist = float(np.linalg.norm(p_now - p))
                speed = dist / max(t_now - t, 1e-3)
                if dist >= self.flick_distance and speed >= self.flick_speed:
                    if best is None or speed > best[1]:
                        best = (side, speed)
                    break
        return best

    def _release_latches(self):
        if len(self.track) < 2:
            return
        a, b = self.track[max(0, len(self.track) - 3)], self.track[-1]
        vel = self._velocity(a, b)
        if self._latched is not None:
            direction = 1.0 if self._latched == "L" else -1.0
            if (vel[:, 0] * direction).max() < 0.4 * self.sweep_speed:
                self._latched = None
        speeds = np.linalg.norm(vel, axis=1)
        for i, side in enumerate(SIDES):
            if self._hand_latched[side] and (speeds[i] < 0.5 * self.flick_speed or not b[2][i]):
                self._hand_latched[side] = False

    def _flush(self, now):
        """Release a queued motion HUSS once the hands slow down (the 'snap'), or after max_wait.

        Waiting for the stop lets a dab that's still arriving replace the smaller HUSS.
        """
        if not self._pending:
            return []
        waited = now - self._pending.time
        if waited >= self.max_wait or (waited >= self.wait and self.speed < 0.7 * self.flick_speed):
            event, self._pending = self._pending, None
            event.time = now
            self._since = now
            return [event]
        return []
