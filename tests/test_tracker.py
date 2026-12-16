"""Camera-free tests.  Run:  python -m unittest discover -s tests -v"""
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from huss_tracker import app  # noqa: E402
from huss_tracker.effects import Effects  # noqa: E402
from huss_tracker.geometry import to_body  # noqa: E402
from huss_tracker.gestures import GestureDetector, dab_side  # noqa: E402
from huss_tracker.hud import draw_arms, draw_hand_boxes, draw_panel  # noqa: E402
from huss_tracker.frame_fx import (FILTERS, apply_filter, draw_border, draw_extras,  # noqa: E402
                                   draw_hand_skeletons, draw_ready)
from huss_tracker.hands import FrameGesture, is_l_shape  # noqa: E402

# Raw camera pixels, person facing the camera (their LEFT shoulder is on the image's right).
# Shoulder width = 200 px.
TORSO = {0: (640, 190), 11: (740, 300), 12: (540, 300), 23: (720, 600), 24: (560, 600)}
REST = {13: (750, 420), 15: (755, 530), 14: (530, 420), 16: (525, 530)}
DAB_L = {13: (860, 220), 15: (980, 140), 14: (440, 230), 16: (690, 160)}
T_POSE = {13: (860, 300), 15: (980, 300), 14: (420, 300), 16: (300, 300)}
HANDS_UP = {13: (820, 200), 15: (870, 80), 14: (460, 200), 16: (410, 80)}
SWEEP_L = {13: (860, 260), 15: (980, 220), 14: (600, 380), 16: (820, 330)}


def pose(arms):
    p = np.zeros((33, 2))
    for i, xy in {**TORSO, **arms}.items():
        p[i] = xy
    for elbow, wrist, fingers in ((13, 15, (17, 19, 21)), (14, 16, (18, 20, 22))):
        d = (p[wrist] - p[elbow]) / np.linalg.norm(p[wrist] - p[elbow])
        n = np.array([-d[1], d[0]])
        for f, off in zip(fingers, (-12, 0, 14)):
            p[f] = p[wrist] + 36 * d + off * n
    return p


def mirrored(points):
    """Same pose done with the other arm."""
    q = points * [-1, 1] + [1280, 0]
    for a, b in ((11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24)):
        q[[a, b]] = q[[b, a]]
    return q


def move(a, b, seconds, fps=30, hold=0.5, t0=0.0):
    steps = max(1, round(seconds * fps))
    frames = [(t0 + i / fps, a + (b - a) * i / steps) for i in range(steps + 1)]
    frames += [(t0 + (steps + i) / fps, b) for i in range(1, round(hold * fps))]
    return frames


def events(frames, detector=None, vis=None, flicks=False):
    det = detector or GestureDetector(flicks=flicks)
    vis = np.ones(33) if vis is None else vis
    return [e for t, p in frames for e in det.update(to_body(p, vis), t)]


def kinds(evs):
    return [(e.kind, e.side) for e in evs]


def hand_moved(dx, dy, side="R"):
    """REST pose with one hand moved by (dx, dy) pixels (shoulder width = 200 px)."""
    arms = dict(REST)
    wrist = 16 if side == "R" else 15
    arms[wrist] = (arms[wrist][0] + dx, arms[wrist][1] + dy)
    return pose(arms)


class PoseTests(unittest.TestCase):
    def test_dab_pose_both_sides(self):
        self.assertEqual(dab_side(to_body(pose(DAB_L))), "L")
        self.assertEqual(dab_side(to_body(mirrored(pose(DAB_L)))), "R")

    def test_not_dabs(self):
        for arms in (REST, T_POSE, HANDS_UP, SWEEP_L):
            self.assertIsNone(dab_side(to_body(pose(arms))), arms)

    def test_hidden_shoulder_gives_no_body(self):
        vis = np.ones(33)
        vis[11] = 0.1
        self.assertIsNone(to_body(pose(REST), vis))

    def test_hidden_wrist_still_gives_body_but_no_dab(self):
        vis = np.ones(33)
        vis[16] = 0.1
        body = to_body(pose(DAB_L), vis)
        self.assertIsNotNone(body)
        self.assertIsNone(dab_side(body))

    def test_scale_and_position_dont_matter(self):
        p = pose(DAB_L) * 0.5 + [300, 80]
        self.assertEqual(dab_side(to_body(p)), "L")


class GestureTests(unittest.TestCase):
    def test_fast_dab_fires_once(self):
        self.assertEqual(kinds(events(move(pose(REST), pose(DAB_L), 0.15, hold=1.0))), [("dab", "L")])

    def test_fast_dab_fires_once_with_flicks_on(self):
        ev = events(move(pose(REST), pose(DAB_L), 0.15, hold=1.0), flicks=True)
        self.assertEqual(kinds(ev), [("dab", "L")])

    def test_right_arm_dab(self):
        ev = events(move(mirrored(pose(REST)), mirrored(pose(DAB_L)), 0.15))
        self.assertEqual(kinds(ev), [("dab", "R")])

    def test_moderate_speed_dab_counts(self):
        ev = events(move(pose(REST), pose(DAB_L), 0.6))       # ~3.7 sw/s average: easy mode counts it
        self.assertEqual([e.kind for e in ev], ["dab"])

    def test_very_slow_dab(self):
        ev = events(move(pose(REST), pose(DAB_L), 2.0))
        self.assertEqual([e.kind for e in ev], ["slow"])

    def test_two_dabs_need_a_release(self):
        f = move(pose(REST), pose(DAB_L), 0.15, hold=0.4)
        f += move(pose(DAB_L), pose(REST), 0.15, hold=0.6, t0=f[-1][0] + 1 / 30)
        f += move(pose(REST), pose(DAB_L), 0.15, hold=0.4, t0=f[-1][0] + 1 / 30)
        self.assertEqual([e.kind for e in events(f)], ["dab", "dab"])

    def test_half_dab(self):
        self.assertEqual(kinds(events(move(pose(REST), pose(SWEEP_L), 0.15))), [("half", "L")])

    def test_half_dab_beats_flick(self):
        self.assertEqual(kinds(events(move(pose(REST), pose(SWEEP_L), 0.15), flicks=True)), [("half", "L")])

    def test_half_dab_other_way(self):
        ev = events(move(mirrored(pose(REST)), mirrored(pose(SWEEP_L)), 0.15))
        self.assertEqual(kinds(ev), [("half", "R")])

    def test_slow_sweep_is_nothing(self):
        self.assertEqual(events(move(pose(REST), pose(SWEEP_L), 1.5), flicks=True), [])

    def test_sweep_and_back_is_two_halves(self):
        f = move(pose(REST), pose(SWEEP_L), 0.15, hold=0.4)
        f += move(pose(SWEEP_L), pose(REST), 0.15, hold=0.4, t0=f[-1][0] + 1 / 30)
        self.assertEqual(kinds(events(f)), [("half", "L"), ("half", "R")])

    def test_dropping_arms_after_dab_is_not_a_half(self):
        f = move(pose(REST), pose(DAB_L), 0.15, hold=0.3)
        f += move(pose(DAB_L), pose(REST), 0.12, hold=0.6, t0=f[-1][0] + 1 / 30)
        self.assertEqual([e.kind for e in events(f)], ["dab"])

    def test_walking_is_not_a_gesture(self):
        p = pose(REST)
        self.assertEqual(events(move(p, p + [350, 0], 0.25), flicks=True), [])

    def test_lost_tracking_is_safe(self):
        det = GestureDetector()
        self.assertEqual(det.update(None, 0.0), [])
        self.assertEqual(det.speed, 0.0)


class FlickTests(unittest.TestCase):
    def test_small_quick_hand_move_is_a_huss(self):
        ev = events(move(pose(REST), hand_moved(-60, -40), 0.12), flicks=True)   # ~0.36 shoulder widths
        self.assertEqual(kinds(ev), [("flick", "R")])

    def test_jitter_is_not_a_huss(self):
        rng = np.random.default_rng(3)
        base = pose(REST)
        frames = [(i / 30, base + rng.normal(0, 3, base.shape)) for i in range(90)]    # ±3 px noise
        self.assertEqual(events(frames, flicks=True), [])

    def test_slow_drift_is_not_a_huss(self):
        self.assertEqual(events(move(pose(REST), hand_moved(-60, -40), 1.0), flicks=True), [])

    def test_waving_gives_several_hussess(self):
        a, b = pose(REST), hand_moved(-80, -60)
        f, t = [], 0.0
        for i in range(4):
            seg = move(a if i % 2 == 0 else b, b if i % 2 == 0 else a, 0.12, hold=0.25, t0=t)
            f += seg
            t = seg[-1][0] + 1 / 30
        self.assertEqual(len(events(f, flicks=True)), 4)

    def test_works_when_only_one_arm_is_visible(self):
        vis = np.ones(33)
        vis[[13, 15, 17, 19, 21]] = 0.05                   # left arm out of frame
        ev = events(move(pose(REST), hand_moved(-60, -40), 0.12), vis=vis, flicks=True)
        self.assertEqual(kinds(ev), [("flick", "R")])

    def test_hidden_hand_cannot_flick(self):
        vis = np.ones(33)
        vis[[16, 18, 20, 22]] = 0.05
        self.assertEqual(events(move(pose(REST), hand_moved(-60, -40), 0.12), vis=vis, flicks=True), [])


class DrawingTests(unittest.TestCase):
    def test_effects_and_hud_draw(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        fx = Effects(rng=random.Random(1))
        for i in range(5):
            fx.huss((640, 300), (1280, 720), i * 0.05, big=i % 2 == 0)
        fx.huss((5, 5), (1280, 720), 0.3)                 # near a corner: must clip, not crash
        fx.banner("DAHA HIZLI! şğıİöüç", (0, 200, 255), 0.3)
        fx.draw(frame, 0.35)
        self.assertGreater(int(frame.max()), 0)
        p = mirrored(pose(DAB_L)) * [1, 1]
        draw_arms(frame, p, np.ones(33), "L")
        draw_hand_boxes(frame, p, np.ones(33), "L")
        stats = {"huss": 5, "dab": 1, "half": 2, "flick": 2, "top": 9.1, "combo": 3, "speed": 4.0, "threshold": 3.0}
        draw_panel(frame, stats, 29.7, "READY", True)
        stats["perf"] = (30.0, 12.0, 70.0)
        draw_panel(frame, stats, 12.0, "HAZIR", False, debug=True)
        fx.draw(frame, 5.0)
        self.assertEqual((fx.popups, fx.particles, fx.banners), ([], [], []))


class AppTests(unittest.TestCase):
    def test_loop_plays_sound_per_huss_and_cleans_up(self):
        frames = move(pose(REST), pose(DAB_L), 0.15, hold=0.4)
        frames += move(pose(DAB_L), pose(REST), 0.15, hold=0.8, t0=frames[-1][0] + 1 / 30)
        frames += move(pose(REST), pose(SWEEP_L), 0.15, hold=0.4, t0=frames[-1][0] + 1 / 30)
        times = [t for t, _ in frames]
        image = np.zeros((720, 1280, 3), np.uint8)
        state = {"i": -1}

        def read():
            state["i"] += 1
            return True, image

        def detect(img, t):
            return frames[state["i"]][1], np.ones(33)

        tracker = SimpleNamespace(detect=detect, close=lambda: None)
        camera = SimpleNamespace(read=read, release=lambda: None)
        played = []
        sounds = SimpleNamespace(enabled=True, play_next=lambda: played.append(1), toggle=lambda: True)
        keys = iter([-1] * (len(frames) - 1) + [ord("q")])
        with patch.object(app, "PoseTracker", return_value=tracker), \
             patch.object(app, "open_camera", return_value=camera), \
             patch.object(app, "SoundBank", return_value=sounds), \
             patch("time.perf_counter", side_effect=lambda: times[max(0, min(state["i"], len(times) - 1))]), \
             patch.object(app.cv2, "namedWindow"), patch.object(app.cv2, "resizeWindow"), \
             patch.object(app.cv2, "imshow") as show, \
             patch.object(app.cv2, "waitKey", side_effect=lambda _: next(keys)), \
             patch.object(app.cv2, "getWindowProperty", return_value=1), \
             patch.object(app.cv2, "destroyAllWindows") as destroy, \
             patch("builtins.print"):
            self.assertEqual(app.run(["--no-threads", "--no-frame"]), 0)
        self.assertEqual(show.call_count, len(frames))
        self.assertEqual(len(played), 2)                 # one dab + one half dab
        destroy.assert_called_once()



class ThreadedTests(unittest.TestCase):
    def test_video_keeps_camera_rate_with_slow_model_and_dab_still_counts(self):
        import time as _time
        motion = move(pose(REST), pose(DAB_L), 0.15, hold=0.6, t0=0.3)
        start = {}

        def pose_at(t):
            rel = t - start["t"]
            current = pose(REST)
            for ft, p in motion:
                if ft <= rel:
                    current = p
            return current

        def read():
            _time.sleep(1 / 30)
            start.setdefault("t", _time.perf_counter())
            return True, np.zeros((720, 1280, 3), np.uint8)

        def detect(img, t):
            _time.sleep(0.045)                     # slow model: ~22 results/s at most
            return pose_at(t), np.ones(33)

        tracker = SimpleNamespace(detect=detect, close=lambda: None)
        camera = SimpleNamespace(read=read, release=lambda: None)
        played, shown = [], []
        sounds = SimpleNamespace(enabled=True, play_next=lambda: played.append(1), toggle=lambda: True)
        deadline = {}

        def wait_key(_):
            deadline.setdefault("t", _time.perf_counter() + 1.6)
            return ord("q") if _time.perf_counter() > deadline["t"] else -1

        with patch.object(app, "PoseTracker", return_value=tracker), \
             patch.object(app, "open_camera", return_value=camera), \
             patch.object(app, "SoundBank", return_value=sounds), \
             patch.object(app.cv2, "namedWindow"), patch.object(app.cv2, "resizeWindow"), \
             patch.object(app.cv2, "imshow", side_effect=lambda *a: shown.append(1)), \
             patch.object(app.cv2, "waitKey", side_effect=wait_key), \
             patch.object(app.cv2, "getWindowProperty", return_value=1), \
             patch.object(app.cv2, "destroyAllWindows"), \
             patch("builtins.print"):
            self.assertEqual(app.run(["--no-frame"]), 0)
        self.assertGreaterEqual(len(shown), 38)     # ~30 fps display for 1.6 s despite the slow model
        self.assertEqual(len(played), 1)            # the dab was still detected once


def make_hand(cx, cy, palm=60.0, index_dir=-1, thumb_dir=1, l_shape=True):
    """Synthetic 21-point hand in pixels. index_dir: -1 index points up; thumb_dir: +1 thumb points right."""
    p = np.zeros((21, 2))
    p[0] = (cx, cy - index_dir * palm)                       # wrist below (or above) the knuckles
    knuckles = {5: 0.3, 9: 0.0, 13: -0.3, 17: -0.55}
    for i, off in knuckles.items():
        p[i] = (cx + thumb_dir * off * palm, cy)
    for k in range(1, 4):                                    # index finger out
        p[5 + k] = p[5] + (0, index_dir * 0.55 * k * palm)
    for base in (9, 13, 17):                                 # other fingers folded
        for k in range(1, 4):
            p[base + k] = p[base] + (0, -index_dir * 0.15 * k * palm)
    tip = (cx + thumb_dir * 1.4 * palm, cy - index_dir * 0.2 * palm) if l_shape else p[8] + (5, 5)
    for k in range(1, 5):                                    # thumb from wrist towards its tip
        p[k] = p[0] + (np.array(tip) - p[0]) * k / 4
    return p


# classic "picture frame": left hand is the bottom-left corner, right hand the top-right corner
FRAME_HANDS = [make_hand(400, 470, 70, index_dir=-1, thumb_dir=1), make_hand(880, 250, 70, index_dir=1, thumb_dir=-1)]
# the reels' version: both index fingers up, thumbs pointing in towards each other
REEL_HANDS = [make_hand(380, 420, 70, index_dir=-1, thumb_dir=1), make_hand(900, 420, 70, index_dir=-1, thumb_dir=-1)]


# fingertips touching: each hand pinches and the two pinches touch in the middle
JOINED_HANDS = [make_hand(600, 420, 70, -1, 1, l_shape=False), make_hand(680, 420, 70, -1, -1, l_shape=False)]


def hands_path(a, b, seconds, t0=0.0, fps=30, hold=0.0):
    """Hands moving from pose a to pose b (then holding), as [(time, hands)]."""
    steps = max(1, round(seconds * fps))
    out = [(t0 + i / fps, [ha + (hb - ha) * i / steps for ha, hb in zip(a, b)]) for i in range(steps + 1)]
    out += [(t0 + (steps + i) / fps, b) for i in range(1, round(hold * fps))]
    return out


def open_sequence(target=REEL_HANDS):
    seq = hands_path(JOINED_HANDS, JOINED_HANDS, 0.2)                        # touch
    seq += hands_path(JOINED_HANDS, target, 0.3, t0=seq[-1][0] + 1 / 30, hold=0.3)   # pull apart
    return seq


def run_frame(seq, g=None):
    g = g or FrameGesture((1280, 720))
    return g, [e for t, hands in seq for e in [g.update(hands, t)] if e]


class FrameTests(unittest.TestCase):
    def test_l_shape(self):
        self.assertTrue(is_l_shape(make_hand(400, 300)))
        self.assertFalse(is_l_shape(make_hand(400, 300, l_shape=False)))

    def test_l_hands_alone_do_not_open(self):
        for hands in (FRAME_HANDS, REEL_HANDS):
            g, events = run_frame(hands_path(hands, hands, 1.5))
            self.assertEqual(events, [])
            self.assertFalse(g.active)

    def test_join_then_pull_apart_opens(self):
        g, events = run_frame(open_sequence())
        self.assertEqual(events, ["open"])
        self.assertTrue(g.active)
        self.assertEqual(g.polygon.shape, (4, 2))
        self.assertGreater(cv2.contourArea(g.polygon.astype(np.float32)), 0.02 * 1280 * 720)

    def test_touching_again_closes(self):
        seq = open_sequence()
        seq += hands_path(REEL_HANDS, JOINED_HANDS, 0.3, t0=seq[-1][0] + 1 / 30, hold=0.2)
        g, events = run_frame(seq)
        self.assertEqual(events, ["open", "close"])
        self.assertFalse(g.active)

    def test_dropping_hands_closes(self):
        seq = open_sequence()
        seq += [(seq[-1][0] + i / 30, []) for i in range(1, 15)]
        g, events = run_frame(seq)
        self.assertEqual(events, ["open", "close"])

    def test_short_dropout_keeps_frame_open(self):
        seq = open_sequence()
        seq += [(seq[-1][0] + 1 / 30, [])] + [(seq[-1][0] + (2 + i) / 30, REEL_HANDS) for i in range(5)]
        g, events = run_frame(seq)
        self.assertEqual(events, ["open"])
        self.assertTrue(g.active)

    def test_touch_expires_if_you_wait_too_long(self):
        half = [ha + (hb - ha) * 0.15 for ha, hb in zip(JOINED_HANDS, REEL_HANDS)]    # slightly apart
        seq = hands_path(JOINED_HANDS, JOINED_HANDS, 0.2)
        seq += hands_path(JOINED_HANDS, half, 0.1, t0=seq[-1][0] + 1 / 30, hold=2.5)
        seq += hands_path(half, REEL_HANDS, 0.3, t0=seq[-1][0] + 1 / 30, hold=0.3)
        g, events = run_frame(seq)
        self.assertEqual(events, [])

    def test_both_frame_styles_give_a_clean_shape(self):
        for hands in (FRAME_HANDS, REEL_HANDS):
            g, events = run_frame(open_sequence(hands))
            self.assertEqual(events, ["open"])
            convex = cv2.contourArea(cv2.convexHull(g.polygon.astype(np.float32)))
            self.assertAlmostEqual(abs(cv2.contourArea(g.polygon.astype(np.float32))), convex, delta=1.0)

    def test_one_hand_never_opens(self):
        g, events = run_frame([(t, hands[:1]) for t, hands in open_sequence()])
        self.assertEqual(events, [])

    def test_filters_only_change_the_inside(self):
        rng = np.random.default_rng(0)
        base = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        poly = np.array([[400, 200], [800, 220], [780, 500], [420, 480]], float)
        all_looks = FILTERS + [(k, k.upper()) for k in
                               ("portal", "psikedelik", "cam", "neon", "piksel", "negatif", "gokkusagi")]
        self.assertEqual([k for k, _ in FILTERS], ["termal", "kaleydoskop"])
        for name, label in all_looks:
            frame = base.copy()
            apply_filter(frame, poly, name, 7710.03)            # perf_counter after hours of uptime
            apply_filter(frame.copy(), poly, name, 1e6)
            self.assertTrue(np.array_equal(frame[:150], base[:150]), name)      # outside untouched
            self.assertFalse(np.array_equal(frame[300:400, 550:650], base[300:400, 550:650]), name)
            draw_border(frame, poly, 1.0, 1.0, label)
        apply_filter(base.copy(), np.array([[-50, -50], [100, -40], [90, 80], [-60, 70]], float), "cam", 0.0)
        draw_hand_skeletons(base, FRAME_HANDS, 0.5)
        draw_ready(base, (640, 360), 7710.0)
        frame = base.copy()
        draw_extras(frame, poly, "portal", 1.0, 0.5)              # sparks reach outside the frame
        self.assertFalse(np.array_equal(frame[170:200], base[170:200]))
        draw_extras(frame, np.array([[-30, -30], [60, -20], [50, 40], [-40, 30]], float), "portal", 1.0)


class FrameAppTests(unittest.TestCase):
    def test_frame_open_plays_sound_and_mutes_flicks(self):
        # hands make a frame while the right wrist flicks: only the frame-open sound should play
        frames = move(pose(REST), hand_moved(-60, -40), 0.12, hold=0.3)
        frames += move(hand_moved(-60, -40), pose(REST), 0.12, hold=0.3, t0=frames[-1][0] + 1 / 30)
        times = [t for t, _ in frames]
        image = np.zeros((720, 1280, 3), np.uint8)
        state = {"i": -1}

        def read():
            state["i"] += 1
            return True, image

        one = [hands for _, hands in open_sequence()]
        back = [hands for _, hands in hands_path(REEL_HANDS, JOINED_HANDS, 0.2, hold=0.1)]
        hand_seq = one + back + one                               # open, close, open again
        frames += [(frames[-1][0] + (i + 1) / 30, pose(REST)) for i in range(len(hand_seq) - len(frames) + 5)]
        times = [t for t, _ in frames]
        hand_seq += [hand_seq[-1]] * len(frames)

        def hands_now(img, t):                                   # the app mirrors them back
            return [h * [-1, 1] + [1279, 0] for h in hand_seq[state["i"]]]

        pose_tracker = SimpleNamespace(detect=lambda img, t: (frames[state["i"]][1], np.ones(33)),
                                       close=lambda: None)
        hand_tracker = SimpleNamespace(detect=hands_now, close=lambda: None)
        camera = SimpleNamespace(read=read, release=lambda: None)
        played = []
        sounds = SimpleNamespace(enabled=True, play_next=lambda: played.append(1), toggle=lambda: True)
        keys = iter([-1] * (len(frames) - 1) + [ord("q")])
        with patch.object(app, "PoseTracker", return_value=pose_tracker), \
             patch.object(app, "HandTracker", return_value=hand_tracker), \
             patch.object(app, "open_camera", return_value=camera), \
             patch.object(app, "SoundBank", return_value=sounds), \
             patch("time.perf_counter", side_effect=lambda: times[max(0, min(state["i"], len(times) - 1))]), \
             patch.object(app.cv2, "namedWindow"), patch.object(app.cv2, "resizeWindow"), \
             patch.object(app.cv2, "imshow"), \
             patch.object(app.cv2, "waitKey", side_effect=lambda _: next(keys)), \
             patch.object(app.cv2, "getWindowProperty", return_value=1), \
             patch.object(app.cv2, "destroyAllWindows"), \
             patch("builtins.print") as printed:
            self.assertEqual(app.run(["--no-threads"]), 0)
        self.assertEqual(len(played), 2)                          # one HUSS per frame opening
        opened = [c.args[0] for c in printed.call_args_list if c.args and str(c.args[0]).startswith("FRAME")]
        self.assertEqual(opened, ["FRAME: termal", "FRAME: kaleydoskop"])


class SoundTests(unittest.TestCase):
    def test_empty_sound_folder_gets_a_generated_huss(self):
        import tempfile
        import wave
        from huss_tracker.audio import make_fallback_huss
        with tempfile.TemporaryDirectory() as folder:
            path = make_fallback_huss(Path(folder) / "huss.wav")
            with wave.open(str(path)) as clip:
                seconds = clip.getnframes() / clip.getframerate()
            self.assertTrue(0.15 < seconds < 0.4)


if __name__ == "__main__":
    unittest.main()
