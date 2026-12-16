"""Huss Tracker: dab at the webcam, get a HUSS."""
import os

# Opening a webcam with Media Foundation on Windows can take many seconds without this.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
