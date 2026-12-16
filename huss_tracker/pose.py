"""MediaPipe Pose Landmarker wrapper + webcam helper."""
import json
from pathlib import Path
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")
WINDOWS = sys.platform.startswith("win")


def fetch_model(filename, url, label):
    """Return model bytes. Downloaded once into models/, reused offline afterwards."""
    path = MODELS / filename
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path.read_bytes()
    print(f"Downloading the {label} model (first run only) ...", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    try:
        MODELS.mkdir(exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    except OSError:
        pass
    return data


def load_model(variant="full"):
    return fetch_model(f"pose_landmarker_{variant}.task", MODEL_URL.format(v=variant), f"pose ({variant})")


class PoseTracker:
    """detect(frame_bgr, seconds) -> (xy pixels 33x2, visibility 33) or None."""

    def __init__(self, variant="full"):
        import mediapipe as mp
        self.mp = mp
        vision = mp.tasks.vision
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=load_model(variant)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5)
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.last_ms = -1

    def detect(self, frame_bgr, seconds, max_width=640):
        """Run the model on a downscaled copy (much cheaper); landmarks come back in full-size pixels."""
        h, w = frame_bgr.shape[:2]
        small = frame_bgr
        if w > max_width:
            small = cv2.resize(frame_bgr, (max_width, int(round(h * max_width / w))), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ms = max(self.last_ms + 1, int(seconds * 1000))     # timestamps must keep increasing
        self.last_ms = ms
        result = self.landmarker.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        if not result.pose_landmarks:
            return None
        marks = result.pose_landmarks[0]
        xy = np.array([(m.x * (w - 1), m.y * (h - 1)) for m in marks])
        vis = np.array([m.visibility for m in marks])
        return xy, vis

    def close(self):
        self.landmarker.close()


class RateMeter:
    """Smoothed events-per-second."""

    def __init__(self):
        self.rate, self.last = 0.0, None

    def tick(self, now):
        if self.last is not None and now > self.last:
            inst = 1.0 / (now - self.last)
            self.rate = inst if self.rate == 0 else 0.9 * self.rate + 0.1 * inst
        self.last = now


class PoseWorker:
    """Runs the pose model on a background thread so the video never waits for it.

    submit() hands over the newest frame (older unprocessed frames are dropped);
    take() returns (is_new, (found, frame_time)) with the latest finished result.
    threaded=False runs everything inline (used by the tests).
    """

    def __init__(self, tracker, threaded=True):
        self.tracker = tracker
        self.threaded = threaded
        self.ms = 0.0                     # model time per frame
        self.meter = RateMeter()          # results per second
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._job = None
        self._result = (None, 0.0)
        self._fresh = False
        self._running = threaded
        self.error = None
        if threaded:
            self._thread = threading.Thread(target=self._loop, name="pose", daemon=True)
            self._thread.start()

    def submit(self, frame, t):
        if not self.threaded:
            self._process(frame, t)
            return
        with self._lock:
            self._job = (frame, t)
        self._wake.set()

    def take(self):
        if self.error:
            raise self.error
        with self._lock:
            fresh, self._fresh = self._fresh, False
            return fresh, self._result

    def _process(self, frame, t):
        start = time.perf_counter()
        found = self.tracker.detect(frame, t)
        done = time.perf_counter()
        with self._lock:
            self._result, self._fresh = (found, t), True
        self.ms = 0.9 * self.ms + 0.1 * (done - start) * 1000 if self.ms else (done - start) * 1000
        self.meter.tick(done)

    def _loop(self):
        while self._running:
            if not self._wake.wait(0.5):
                continue
            with self._lock:
                job, self._job = self._job, None
                self._wake.clear()
            if job is not None:
                try:
                    self._process(*job)
                except Exception as error:      # surface it on the main thread
                    self.error = error
                    return

    def close(self):
        self._running = False
        self._wake.set()
        if self.threaded:
            self._thread.join(timeout=2)
        self.tracker.close()


class FrameGrabber:
    """Reads the camera on a background thread and always hands out the newest frame.

    read() waits for a frame that hasn't been handed out yet, so the main loop
    runs at the camera's frame rate without busy-waiting.
    """

    def __init__(self, camera, threaded=True):
        self.camera = camera
        self.threaded = threaded
        self.meter = RateMeter()
        self._cond = threading.Condition()
        self._frame, self._time, self._seq, self._given = None, 0.0, 0, 0
        self._ok, self._running = True, threaded
        if threaded:
            self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
            self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.camera.read()
            now = time.perf_counter()
            with self._cond:
                self._ok = ok
                if ok:
                    self._frame, self._time, self._seq = frame, now, self._seq + 1
                    self.meter.tick(now)
                self._cond.notify_all()
            if not ok:
                return

    def read(self):
        """-> (ok, frame, capture_time)"""
        if not self.threaded:
            ok, frame = self.camera.read()
            now = time.perf_counter()
            self.meter.tick(now)
            return ok, frame, now
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._given or not self._ok, timeout=2.0)
            if not self._ok or self._seq == self._given:
                return False, None, 0.0
            self._given = self._seq
            return True, self._frame, self._time

    def release(self):
        self._running = False
        if self.threaded:
            self._thread.join(timeout=2)
        self.camera.release()


# (name, backend, fourcc, width, height) tried in this order on Windows
WINDOWS_MODES = [
    ("DSHOW MJPG 1280x720", "DSHOW", "MJPG", 1280, 720),
    ("MSMF 1280x720", "MSMF", None, 1280, 720),
    ("DSHOW MJPG 960x540", "DSHOW", "MJPG", 960, 540),
    ("MSMF 960x540", "MSMF", None, 960, 540),
    ("DSHOW 640x480", "DSHOW", None, 640, 480),
]
OTHER_MODES = [("MJPG 1280x720", "ANY", "MJPG", 1280, 720), ("640x480", "ANY", None, 640, 480)]
BACKENDS = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF, "ANY": cv2.CAP_ANY}
CAMERA_CACHE = MODELS / "camera.json"


def _open_mode(index, mode, exposure=None):
    name, backend, fourcc, width, height = mode
    cam = cv2.VideoCapture(index, BACKENDS[backend])
    if not cam.isOpened():
        cam.release()
        return None
    if fourcc:
        cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fourcc:                       # some drivers only accept the format after the size
        cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cam.set(cv2.CAP_PROP_FPS, 30)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if exposure is not None:
        cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)      # DirectShow: manual exposure
        cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)         # Media Foundation: manual exposure
        cam.set(cv2.CAP_PROP_EXPOSURE, exposure)
    return cam


def _measure(cam, frames=14, warmup=4):
    """Real frames per second and frame width (0, 0 if the camera gives nothing)."""
    width = 0
    for _ in range(warmup):
        ok, frame = cam.read()
        if not ok:
            return 0.0, 0
        width = frame.shape[1]
    start = time.perf_counter()
    for _ in range(frames):
        ok, _ = cam.read()
        if not ok:
            return 0.0, 0
    return frames / max(time.perf_counter() - start, 1e-6), width


def _load_cache():
    try:
        return json.loads(CAMERA_CACHE.read_text())
    except (OSError, ValueError):
        return {}


def _save_cache(data):
    try:
        MODELS.mkdir(exist_ok=True)
        CAMERA_CACHE.write_text(json.dumps(data, indent=2))
    except OSError:
        pass


def open_camera(index, exposure=None, probe=False):
    """Open the webcam in its fastest good mode.

    The first time (or with probe=True) each mode is tried and its real FPS measured;
    the winner is remembered in models/camera.json so later starts are quick.
    """
    modes = WINDOWS_MODES if WINDOWS else OTHER_MODES
    cache = _load_cache()
    key = str(index)
    if not probe and key in cache:
        mode = next((m for m in modes if m[0] == cache[key]), None)
        if mode:
            cam = _open_mode(index, mode, exposure)
            if cam is not None:
                fps, width = _measure(cam, frames=8, warmup=2)
                if fps >= 20 and width:
                    print(f"Camera: {mode[0]}  ~{fps:.0f} FPS", flush=True)
                    return cam
                cam.release()

    print("Testing camera modes (first run only) ...", flush=True)
    best = None                                       # (score, fps, mode, cam)
    for mode in modes:
        cam = _open_mode(index, mode, exposure)
        if cam is None:
            continue
        fps, width = _measure(cam)
        print(f"  {mode[0]:<22} -> {fps:5.1f} FPS  ({width} px)", flush=True)
        if not width:
            cam.release()
            continue
        score = (min(fps, 30) >= 24, min(fps, 30), width)  # 24+ FPS first, then speed, then size
        if best is None or score > best[0]:
            if best is not None:
                best[3].release()
            best = (score, fps, mode, cam)
        else:
            cam.release()
        if fps >= 24 and width >= 1280:
            break
    if best is None:
        hint = ("In Settings > Privacy & security > Camera allow desktop apps, and close "
                "Zoom/Teams/browser tabs using the camera" if WINDOWS else "allow camera access for your terminal")
        raise RuntimeError(f"Can't open camera {index}. {hint}. Or try --camera 1.")
    _, fps, mode, cam = best
    cache[key] = mode[0]
    _save_cache(cache)
    print(f"Camera: {mode[0]}  ~{fps:.0f} FPS", flush=True)
    if fps < 20:
        print("  The camera is slow, most likely because the room is dim and it uses long exposures.\n"
              "  Fix: add light, or press K in the window and turn off 'Low light compensation' /\n"
              "  auto exposure, or run with --exposure -5.", flush=True)
    return cam


def open_settings_dialog(cam):
    """Show the driver's own settings window (works with DirectShow on Windows)."""
    try:
        return bool(cam.set(cv2.CAP_PROP_SETTINGS, 1))
    except Exception:
        return False
