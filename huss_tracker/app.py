"""Main loop: camera -> pose -> gestures -> effects + sound -> window."""
import argparse
from datetime import datetime
import sys
import time

import cv2
import numpy as np

from . import text
from .audio import SoundBank
from .effects import Effects
from .frame_fx import FILTERS, apply_filter, draw_extras, draw_hand_skeletons, draw_ready
from .geometry import WRIST, to_body
from .gestures import GestureDetector
from .hands import FrameGesture, HandTracker
from .hud import HOT, draw_arms, draw_hand_boxes, draw_panel
from .pose import ROOT, FrameGrabber, PoseTracker, PoseWorker, RateMeter, open_camera, open_settings_dialog

WINDOW = "Huss Tracker"
COMBO_GAP = 1.5     # s between HUSSes that keeps a combo going


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Kameraya dab at, HUSS gelsin.")
    p.add_argument("--camera", type=int, default=0, help="camera index (try 1 for a second camera)")
    p.add_argument("--model", choices=("lite", "full", "heavy"), default="full",
                   help="lite = fastest, heavy = most accurate")
    p.add_argument("--dab-speed", type=float, default=1.8,
                   help="wrist speed a dab needs, in shoulder widths per second (lower = easier)")
    p.add_argument("--sweep-speed", type=float, default=1.5, help="speed a half-dab sweep needs")
    p.add_argument("--sweep-distance", type=float, default=0.3, help="how far both wrists must sweep")
    p.add_argument("--flick-speed", type=float, default=2.0,
                   help="hand flick speed for a HUSS in easy mode (lower = easier)")
    p.add_argument("--flick-distance", type=float, default=0.3,
                   help="how far a hand must move for a flick (lower = easier)")
    p.add_argument("--no-flick", action="store_true", help="hard mode: only real dabs / half dabs count")
    p.add_argument("--no-frame", action="store_true",
                   help="turn off the two-hand frame filter (saves CPU: no hand model)")
    p.add_argument("--exposure", type=float, default=None,
                   help="manual camera exposure, e.g. -5 (fixes low FPS in dim light; image gets darker)")
    p.add_argument("--probe-camera", action="store_true", help="re-test camera modes for the fastest one")
    p.add_argument("--no-mirror", action="store_true", help="don't mirror the picture")
    p.add_argument("--mute", action="store_true", help="start without sound")
    p.add_argument("--debug", action="store_true", help="show sweep numbers")
    p.add_argument("--no-threads", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


class Recorder:
    """Saves the window (with all effects) to recordings/*.mp4. Video only, no audio."""

    def __init__(self):
        self.writer = None
        self.path = None

    @property
    def on(self):
        return self.writer is not None

    def toggle(self, frame, fps):
        if self.writer:
            self.writer.release()
            print(f"Saved recording: {self.path}")
            self.writer = None
            return
        folder = ROOT / "recordings"
        folder.mkdir(exist_ok=True)
        self.path = folder / datetime.now().strftime("huss_%Y%m%d_%H%M%S.mp4")
        h, w = frame.shape[:2]
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                      max(10.0, min(fps, 60.0)), (w, h))
        print(f"Recording to {self.path} (press R again to stop)")

    def write(self, frame):
        if self.writer:
            self.writer.write(frame)

    def close(self):
        if self.writer:
            self.toggle(None, 0)


def run(argv=None):
    args = parse_args(argv)
    camera = pose = hand_worker = None
    recorder = Recorder()
    try:
        threaded = not args.no_threads
        pose = PoseWorker(PoseTracker(args.model), threaded)
        if not args.no_frame:
            hand_worker = PoseWorker(HandTracker(), threaded)
        sounds = SoundBank(ROOT / "sounds", enabled=not args.mute)
        camera = FrameGrabber(open_camera(args.camera, args.exposure, args.probe_camera), threaded)
        detector = GestureDetector(args.dab_speed, args.sweep_speed, args.sweep_distance,
                                   args.flick_speed, args.flick_distance, flicks=not args.no_flick)
        effects = Effects()
        stats = {"huss": 0, "dab": 0, "half": 0, "flick": 0, "top": 0.0, "combo": 0, "speed": 0.0,
                 "threshold": args.flick_speed if not args.no_flick else args.dab_speed}
        last_huss = -1e9
        display = RateMeter()
        found, body, arms_seen = None, None, False
        hands_screen, frame_gesture, filter_index = [], None, -1   # first frame opens as FILTERS[0]
        debug = args.debug
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 720)
        print("Ready! Flick a hand or dab for a HUSS. Touch all four fingertips, then pull apart for a frame. Q quits.")

        while True:
            ok, raw, shot = camera.read()
            if not ok:
                raise RuntimeError("Lost the camera.")
            h, w = raw.shape[:2]
            pose.submit(raw, shot)                       # model runs in the background
            fresh, (result, result_time) = pose.take()
            frame = raw.copy() if args.no_mirror else cv2.flip(raw, 1)
            now = time.perf_counter()

            if hand_worker is not None:                  # two-hand frame
                hand_worker.submit(raw, shot)
                fresh_hands, (hand_result, hand_time) = hand_worker.take()
                if frame_gesture is None:
                    frame_gesture = FrameGesture((w, h))
                if fresh_hands:
                    hands_screen = [hand.copy() for hand in (hand_result or [])]
                    if not args.no_mirror:
                        for hand in hands_screen:
                            hand[:, 0] = (w - 1) - hand[:, 0]
                    change = frame_gesture.update(hands_screen, hand_time)
                    if change == "open":                 # every new frame shows the next look
                        filter_index = (filter_index + 1) % len(FILTERS)
                        top = frame_gesture.polygon[np.argmin(frame_gesture.polygon[:, 1])]
                        effects.huss((float(top[0]), float(top[1])), (w, h), now)
                        sounds.play_next()
                        print(f"FRAME: {FILTERS[filter_index][0]}")
                if frame_gesture.state != "idle":        # moving hands in a frame isn't a HUSS
                    detector.suppress_until = now + 0.5

            events = []
            if fresh:                                    # gestures advance once per pose result
                found = result
                body = to_body(*found) if found else None
                events = detector.update(body, result_time)
                arms_seen = body is not None and (body.seen(WRIST["L"]) or body.seen(WRIST["R"]))
            screen = vis = None
            if found:
                xy, vis = found
                screen = xy.copy()
                if not args.no_mirror:
                    screen[:, 0] = (w - 1) - screen[:, 0]

            for event in events:
                if event.kind == "slow":
                    effects.banner("DAHA HIZLI!", HOT, now)
                    print(f"slow dab ({event.speed:.1f} shoulder widths/s)")
                    continue
                stats[event.kind] += 1
                stats["huss"] += 1
                stats["top"] = max(stats["top"], event.speed)
                stats["combo"] = stats["combo"] + 1 if now - last_huss <= COMBO_GAP else 1
                last_huss = now
                anchor = None
                wrist = WRIST[event.side]
                if screen is not None and vis[wrist] >= 0.4:
                    anchor = tuple(screen[wrist])
                effects.huss(anchor, (w, h), now, big=event.kind == "dab")
                sounds.play_next()
                label = {"dab": "DAB", "half": "HALF DAB", "flick": "FLICK"}[event.kind]
                print(f"{label}: {'left' if event.side == 'L' else 'right'} {event.speed:.1f} shoulder widths/s")
            if now - last_huss > COMBO_GAP:
                stats["combo"] = 0

            framing = frame_gesture is not None and frame_gesture.polygon is not None
            if framing:
                look = FILTERS[max(filter_index, 0)][0]
                apply_filter(frame, frame_gesture.polygon, look, now, frame_gesture.strength)
                draw_extras(frame, frame_gesture.polygon, look, now, frame_gesture.strength)
            if screen is not None and not framing:
                draw_arms(frame, screen, vis, detector.dab_pose)
                if not hands_screen:                     # the finger skeleton replaces the boxes
                    draw_hand_boxes(frame, screen, vis, detector.dab_pose)
            if hands_screen:
                draw_hand_skeletons(frame, hands_screen, now)
            if frame_gesture is not None and frame_gesture.armed and frame_gesture.join_point is not None:
                draw_ready(frame, frame_gesture.join_point, now)

            display.tick(now)
            stats["speed"] = detector.speed
            stats["perf"] = (camera.meter.rate, pose.meter.rate, pose.ms)
            if hand_worker is not None:
                stats["hand_perf"] = (hand_worker.meter.rate, hand_worker.ms)
            status = (f"ÇERÇEVE: {FILTERS[max(filter_index, 0)][1]}" if framing and frame_gesture.active
                      else "ŞİMDİ ELLERİNİ AYIR" if frame_gesture is not None and frame_gesture.armed
                      else "GÖRÜNMÜYORSUN, KADRAJA GİR" if found is None
                      else "OMUZLARIN GÖRÜNSÜN" if body is None
                      else "ELLERİN GÖRÜNSÜN" if not arms_seen
                      else "DAB POZU" if detector.dab_pose else "HAZIR")
            if not sounds.enabled:
                status += "  (SESSİZ)"
            draw_panel(frame, stats, display.rate, status, recorder.on, debug)
            effects.draw(frame, now)              # on top of the panel
            if debug and detector.sweep_debug:
                side, dist, spd = detector.sweep_debug
                text.put(frame, f"süpürme {side}  mesafe {dist:.2f}/{detector.sweep_distance:.2f}  "
                                f"hız {spd:.1f}/{detector.sweep_speed:.1f}", 20, 160, 18,
                         stroke=2, stroke_color=(0, 0, 0))

            recorder.write(frame)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return 0
            if key in (ord("r"), ord("R")):
                recorder.toggle(frame, camera.meter.rate or 30.0)
            elif key in (ord("m"), ord("M")):
                sounds.toggle()
            elif key in (ord("d"), ord("D")):
                debug = not debug
            elif key in (ord("k"), ord("K")):
                if not open_settings_dialog(camera.camera):
                    print("This camera driver has no settings window. Try the Windows Camera app "
                          "settings, or --exposure -5.")
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"Huss Tracker error: {error}", file=sys.stderr)
        return 1
    finally:
        recorder.close()
        if camera is not None:
            camera.release()
        if pose is not None:
            pose.close()
        if hand_worker is not None:
            hand_worker.close()
        cv2.destroyAllWindows()
