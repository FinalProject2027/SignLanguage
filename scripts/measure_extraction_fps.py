"""Measure how fast this laptop can read webcam frames and extract landmarks.

This is the first REAL number for the "at least 20 FPS" target. It uses
Person A's own extract_frame_landmarks() from scripts/live_camera.py, so
it measures the same work the live app does. No preview window is shown.

Stages timed for every frame:
  1. camera read          cv2 capture.read()
  2. landmark extraction  MediaPipe Holistic + normalization (the heavy part)
  3. jpeg + base64        what the Streamlit loop also does for every frame

Run from the project root, with your webcam free (close other camera apps):
    python scripts/measure_extraction_fps.py
Keep both hands moving in front of the camera for the ~10 seconds it runs,
so the numbers are realistic.
"""
import base64
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
# Some Windows laptops (Smart App Control or a college policy) block pandas'
# compiled files. live_camera -> extract_landmarks imports pandas, but the
# extraction functions never use it, so a placeholder is enough here.
try:
    import pandas  # noqa: F401
except ImportError:
    import types
    sys.modules["pandas"] = types.ModuleType("pandas")
from live_camera import MODEL_PATH, extract_frame_landmarks  # noqa: E402

CAMERA_INDEX = 0
WARMUP = 15        # first frames are slow (model start-up); not counted
FRAMES = 150       # frames that are measured
TARGET_FPS = 20.0


def row(name, ms):
    a = np.asarray(ms, dtype=float)
    print(f"{name:<20} | {a.mean():>8.1f} | {np.median(a):>9.1f} | "
          f"{np.percentile(a, 95):>7.1f} | {a.max():>7.1f}")


if not MODEL_PATH.is_file():
    sys.exit(f"MediaPipe model not found: {MODEL_PATH}")

options = vision.HolisticLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=VisionTaskRunningMode.IMAGE,
)

capture = cv2.VideoCapture(CAMERA_INDEX)
if not capture.isOpened():
    sys.exit(f"Could not open the webcam at index {CAMERA_INDEX}.")

read_ms, extract_ms, encode_ms = [], [], []
try:
    with vision.HolisticLandmarker.create_from_options(options) as detector:
        for k in range(WARMUP + FRAMES):
            t0 = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                print("Camera stopped giving frames; using what was measured.")
                break
            t1 = time.perf_counter()
            extract_frame_landmarks(frame, detector)
            t2 = time.perf_counter()
            ok, jpg = cv2.imencode(".jpg", frame)
            base64.b64encode(jpg).decode("ascii")
            t3 = time.perf_counter()
            if k >= WARMUP:
                read_ms.append((t1 - t0) * 1000)
                extract_ms.append((t2 - t1) * 1000)
                encode_ms.append((t3 - t2) * 1000)
finally:
    capture.release()

if not extract_ms:
    sys.exit("No frames were measured.")

total_ms = np.array(read_ms) + np.array(extract_ms) + np.array(encode_ms)
core_ms = np.array(read_ms) + np.array(extract_ms)

print(f"\nframes measured: {len(extract_ms)} (frame size {frame.shape[1]}x{frame.shape[0]})")
print()
print("stage                | mean (ms) | median (ms) | p95 (ms) | max (ms)")
print("---------------------|-----------|-------------|----------|---------")
row("camera read", read_ms)
row("landmark extraction", extract_ms)
row("jpeg + base64", encode_ms)
row("total per frame", total_ms)

fps_all = 1000.0 / total_ms.mean()
fps_core = 1000.0 / core_ms.mean()
print()
print(f"FPS, all three stages:          {fps_all:5.1f}   (target >= {TARGET_FPS:.0f}: "
      f"{'PASS' if fps_all >= TARGET_FPS else 'FAIL'})")
print(f"FPS, camera read + landmarks:   {fps_core:5.1f}   (target >= {TARGET_FPS:.0f}: "
      f"{'PASS' if fps_core >= TARGET_FPS else 'FAIL'})")