"""Start the Huss Tracker:  python run.py  (add --help for options, --verbose for library logs)."""
import faulthandler
import os
import sys


def silence_native_logs():
    """Hide C++ log spam from MediaPipe/TensorFlow Lite (e.g. its usage-statistics uploader
    printing 'Failed to send to clearcut'). Python's own messages and errors still show.

    Native libraries write straight to the process's stderr, so we point that at the null
    device and give Python a private copy of the real console stream.
    """
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        sys.stderr.flush()
        console = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
        if sys.platform.startswith("win"):
            # libraries with their own C runtime look up the stderr handle when they load
            import ctypes
            import msvcrt
            ctypes.windll.kernel32.SetStdHandle(-12, msvcrt.get_osfhandle(2))   # STD_ERROR_HANDLE
        sys.stderr = os.fdopen(console, "w", encoding=sys.stdout.encoding or "utf-8",
                               errors="replace", buffering=1)
    except Exception:
        pass                          # never block startup over log cosmetics


if "--verbose" in sys.argv:
    sys.argv.remove("--verbose")
else:
    silence_native_logs()
faulthandler.enable(file=sys.stderr)  # if a native library crashes, print where instead of exiting silently
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(errors="replace")
    except Exception:
        pass
print(f"Huss Tracker starting (Python {sys.version.split()[0]}, {sys.executable})", flush=True)

from huss_tracker.app import run  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run())
