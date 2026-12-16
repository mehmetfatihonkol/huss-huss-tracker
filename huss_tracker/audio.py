"""Non-blocking sound playback that works on Windows, macOS and Linux."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np

WINDOWS = sys.platform.startswith("win")
EXTENSIONS = (".wav", ".ogg")


def make_fallback_huss(path, rate=22050):
    """Write a short whispered "huss" (breathy h + hissy ss) to `path`, for an empty sounds/ folder."""
    rng = np.random.default_rng(7)
    t = np.arange(int(0.24 * rate)) / rate
    noise = rng.standard_normal(t.size)
    breath = np.convolve(noise, np.ones(10) / 10, mode="same")      # soft, low "h"
    hiss = np.diff(noise, prepend=0.0)                               # bright "ss"
    attack = np.minimum(1.0, t / 0.012)
    signal = (0.9 * breath * np.exp(-t / 0.035)
              + 0.45 * hiss * attack * np.clip((t - 0.03) / 0.03, 0, 1) * np.exp(-(t - 0.03).clip(0) / 0.08))
    signal = signal * attack * np.minimum(1.0, (t[-1] - t) / 0.02)   # no clicks at either end
    pcm = (signal / (np.abs(signal).max() + 1e-9) * 0.8 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())
    return Path(path)


class SoundBank:
    """Plays the files in a folder one after another (1, 2, 3, ... then back to 1).

    With pygame, sounds can overlap when you HUSS quickly. Without it Windows
    falls back to winsound (a new sound cuts the previous one).
    """

    def __init__(self, folder, enabled=True):
        self.files = sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in EXTENSIONS)
        self.enabled = enabled and bool(self.files)
        self.index = 0
        self.mixer = None
        self.cache = {}
        self.command = None
        if not self.files:
            try:
                self.files = [make_fallback_huss(Path(tempfile.gettempdir()) / "huss_tracker_fallback.wav")]
                self.enabled = enabled
                print(f"No sounds in {folder}: using a generated huss (add your own .wav files there).")
            except OSError:
                print(f"No sounds found in {folder} (put .wav files there).", file=sys.stderr)
                return
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame
            pygame.mixer.pre_init(44100, -16, 2, 256)     # small buffer -> low latency
            pygame.mixer.init()
            pygame.mixer.set_num_channels(16)
            self.mixer = pygame.mixer
            for path in self.files:
                self.cache[path] = self.mixer.Sound(str(path))
        except Exception:
            self.mixer = None
        if self.mixer is None and not WINDOWS:
            self.command = next((c for c in ("afplay", "paplay", "aplay") if shutil.which(c)), None)

    def toggle(self):
        self.enabled = not self.enabled and bool(self.files)
        return self.enabled

    def play_next(self):
        if not self.enabled:
            return
        path = self.files[self.index % len(self.files)]
        self.index += 1
        try:
            if self.mixer is not None:
                self.cache[path].play()
            elif WINDOWS:
                import winsound
                if path.suffix.lower() == ".wav":
                    winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            elif self.command:
                subprocess.Popen([self.command, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as error:
            print(f"Sound error: {error}", file=sys.stderr)
